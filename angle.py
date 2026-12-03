"""
angle.py - webcam head-direction classifier for a 3-zone screen layout.

    run_face_direction_detector()  ->  generator yielding one of
        'SECONDARY LEFT' | 'SECONDARY RIGHT' | 'PRIMARY'

Pipeline
    MediaPipe FaceMesh -> 9-landmark solvePnP (temporal guess + reprojection check)
    -> forward-vector yaw / pitch (no Euler decomposition, no gimbal coupling)
    + nose-vs-cheek asymmetry (independent 2D cue)
    -> median(3) + One-Euro filter (time-aware, low lag on fast turns)
    -> nearest-anchor classifier in a calibrated feature space (open-ended at both ends,
       so there is no range gap / wrap-around)
    -> hysteresis (deadband) + adaptive dwell + transit gate before a switch is yielded.

Calibration (preview window keys; the preview window must have keyboard focus)
    C = guided 3-point calibration: look at the zone, press SPACE, keep looking at it
        for ~2.5 s (1.5 s countdown, then a stillness-gated capture); repeat per zone
    1 / 2 / 3 = (re)record SECONDARY LEFT / SECONDARY RIGHT / PRIMARY directly
    X = cancel calibration     R = reset to defaults (deletes the JSON)     Q / ESC = quit
Anchors are saved to head_calibration.json next to this file. Without that file,
yaw-only defaults (converted from the old hard-coded ranges) are used and the overlay
shows "DEFAULTS".

Best workflow: run `python angle.py --calibrate` once on its own (initialiser.py steals
window focus on every zone change, so key presses would not reach the preview), then
run initialiser.py.

Sign convention (image based): yaw > 0 = nose moves toward image-left (the user's right
for a non-mirrored webcam), pitch > 0 = looking up. Calibration makes the classifier
independent of this sign, so a driver-mirrored camera also works.
"""

from __future__ import annotations

import json
import math
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# ============================================================================
# Configuration
# ============================================================================
CAMERA_ID = 0
FRAME_W, FRAME_H = 1280, 720
TARGET_FPS = 20
HFOV_DEG = 65.0                      # assumed webcam horizontal FOV (calibration absorbs errors)
MIRROR_PREVIEW = False               # preview only (original showed the raw frame); detection always uses the raw frame
CAMERA_BACKEND = cv2.CAP_DSHOW       # fast open on Windows; set to None for OpenCV's default backend
USE_MJPG = True                      # MJPG gives full frame rate at 720p on most USB webcams
FACE_DETECT_CONF = 0.5
FACE_TRACK_CONF = 0.5                # original used 0.7; lower keeps tracking at large head turns
WINDOW_NAME = "Head Direction"
CALIBRATION_FILE = Path(__file__).with_name("head_calibration.json")

LABELS = ("SECONDARY LEFT", "SECONDARY RIGHT", "PRIMARY")   # physical order, left -> right
SHORT = {"SECONDARY LEFT": "SL", "SECONDARY RIGHT": "SR", "PRIMARY": "P"}
COLORS = {                                                   # BGR
    "SECONDARY LEFT": (0, 165, 255),
    "SECONDARY RIGHT": (255, 200, 0),
    "PRIMARY": (0, 220, 0),
}

# Feature order everywhere: (yaw_deg, pitch_deg, asym_pct)
# Uncalibrated fallback anchors (yaw only). Converted from the old RQDecomp ranges
# (SECONDARY RIGHT -56..-34, PRIMARY -35..-18) via a synthetic-face simulation, so they are
# only a ballpark - calibrate for real accuracy.
DEFAULT_ANCHORS = {
    "SECONDARY LEFT": (-62.0, 0.0, 0.0),
    "SECONDARY RIGHT": (-35.0, 0.0, 0.0),
    "PRIMARY": (-11.0, 0.0, 0.0),
}

# --- filtering -------------------------------------------------------------
MEDIAN_WINDOW = 3                    # kills single-frame spikes, costs ~1 frame
ONE_EURO_MIN_CUTOFF = 1.5            # Hz  - lower = steadier at rest
ONE_EURO_BETA = 0.08                 # higher = less lag during fast turns
ONE_EURO_D_CUTOFF = 1.0
NO_FACE_RESET_S = 0.6                # drop filter state after a face gap this long
REPROJ_REJECT = 0.15                 # reject pose if mean reprojection error > 15% of face height

# --- decision logic --------------------------------------------------------
W_DEFAULT = (1.0, 0.0, 0.0)          # feature weights, uncalibrated: yaw only
W_CAL = (1.0, 0.35, 0.6)             # calibrated: yaw, pitch, asymmetry
MIN_SCALE = (10.0, 8.0, 4.0)         # floor on per-feature scale (anchor span) in deg/deg/pct
HYST_FRAC = 0.35                     # deadband = 35% of the anchor spacing (+-17.5% around each boundary)
DWELL_MAX_S = 0.20                   # confirmation time for a marginal crossing
DWELL_MIN_S = 0.07                   # confirmation time for a decisive crossing
TRANSIT_DEG_S = 150.0                # faster than this = head is sweeping; don't start a switch
YAW_GATE_DEG = 45.0                  # calibrated only: yaw this far past the outer anchors = HOLD
PITCH_GATE_DEG = 25.0                # calibrated only: pitch this far outside anchors = HOLD (e.g. keyboard)

# --- calibration -----------------------------------------------------------
CAL_SAMPLES = 20                     # stable frames averaged (median) per anchor
CAL_DELAY_S = 1.5                    # after SPACE: time to settle your gaze before sampling starts
CAL_TIMEOUT_S = 6.0                  # max sampling time after the delay
CAL_MAX_SPEED = 25.0                 # deg/s; must hold still to record
MIN_ANCHOR_GAP_DEG = 5.0


# ============================================================================
# Signal filtering
# ============================================================================
class OneEuro:
    """One-Euro filter with real timestamps (robust to dropped frames / consumer stalls)."""

    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.x = None
        self.dx = 0.0
        self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.dx, self.t = x, 0.0, t
            return x
        dt = max(t - self.t, 1e-3)
        self.t = t
        self.dx += self._alpha(self.d_cutoff, dt) * ((x - self.x) / dt - self.dx)
        a = self._alpha(self.min_cutoff + self.beta * abs(self.dx), dt)
        self.x += a * (x - self.x)
        return self.x


class FeatureFilter:
    """median(3) -> One-Euro, per feature. `speed` is the filtered |d yaw/dt| in deg/s."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._med = [deque(maxlen=MEDIAN_WINDOW) for _ in range(3)]
        self._eu = [OneEuro(ONE_EURO_MIN_CUTOFF, ONE_EURO_BETA, ONE_EURO_D_CUTOFF) for _ in range(3)]
        self.speed = 0.0

    def update(self, raw, t):
        out = np.empty(3)
        for i, v in enumerate(raw):
            self._med[i].append(float(v))
            out[i] = self._eu[i](float(np.median(self._med[i])), t)
        self.speed = abs(self._eu[0].dx)
        return out


# ============================================================================
# Pose estimation
# ============================================================================
# Generic face model, mm, origin at nose tip. Camera-like axes: x = image right,
# y = down, z = away from the camera (into the head). Keys are FaceMesh indices.
_MODEL_POINTS = {
    1: (0.0, 0.0, 0.0),        # nose tip
    168: (0.0, -38.0, 17.0),   # nasion
    33: (-45.0, -40.0, 32.0),  # subject's right eye, outer corner (image-left)
    263: (45.0, -40.0, 32.0),  # subject's left eye, outer corner
    61: (-27.0, 38.0, 27.0),   # mouth corner (subject's right)
    291: (27.0, 38.0, 27.0),   # mouth corner (subject's left)
    152: (0.0, 80.0, 30.0),    # chin
    234: (-70.0, -8.0, 78.0),  # face edge, subject's right
    454: (70.0, -8.0, 78.0),   # face edge, subject's left
}
_IDX = tuple(_MODEL_POINTS)
_OBJ = np.array([_MODEL_POINTS[i] for i in _IDX], dtype=np.float64)
_POS = {idx: k for k, idx in enumerate(_IDX)}
_AXIS = np.array([[0, 0, 0], [0, 0, -90.0]], dtype=np.float64)   # forward arrow for the overlay
_FOREHEAD = 10


class Pose:
    __slots__ = ("yaw", "pitch", "asym", "rel_err", "pts", "axis")

    def __init__(self, yaw, pitch, asym, rel_err, pts, axis):
        self.yaw, self.pitch, self.asym, self.rel_err, self.pts, self.axis = yaw, pitch, asym, rel_err, pts, axis

    @property
    def raw(self):
        return (self.yaw, self.pitch, self.asym)


class PoseEstimator:
    def __init__(self):
        self._K = None
        self._size = None
        self._dist = np.zeros((4, 1))
        self._prev = None

    def reset(self):
        self._prev = None

    def _camera_matrix(self, w, h):
        if self._size != (w, h):
            f = (w / 2.0) / math.tan(math.radians(HFOV_DEG / 2.0))
            self._K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], dtype=np.float64)
            self._size = (w, h)
        return self._K

    def _solve(self, pts, K, guess):
        if guess is None:
            rv = tv = None
            use = False
        else:
            rv, tv, use = guess[0].copy(), guess[1].copy(), True
        ok, rv, tv = cv2.solvePnP(_OBJ, pts, K, self._dist, rvec=rv, tvec=tv,
                                  useExtrinsicGuess=use, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or tv[2, 0] <= 0:                      # behind the camera = flipped solution
            return None
        proj, _ = cv2.projectPoints(_OBJ, rv, tv, K, self._dist)
        err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - pts, axis=1)))
        return rv, tv, err

    def _frontal_seed(self, pts, K, face_h):
        """Initial guess: frontal head at the depth implied by its apparent size."""
        z = K[0, 0] * 180.0 / face_h
        nx, ny = pts[_POS[1]]
        tv = np.array([[(nx - K[0, 2]) * z / K[0, 0]], [(ny - K[1, 2]) * z / K[1, 1]], [z]], dtype=np.float64)
        return np.zeros((3, 1)), tv

    def estimate(self, lm, w, h):
        """lm: FaceMesh landmark list. Returns Pose or None if the fit is unusable."""
        pts = np.array([(lm[i].x * w, lm[i].y * h) for i in _IDX], dtype=np.float64)
        K = self._camera_matrix(w, h)
        face_h = max(math.hypot((lm[_FOREHEAD].x - lm[152].x) * w, (lm[_FOREHEAD].y - lm[152].y) * h), 1.0)

        guided = self._solve(pts, K, self._prev) if self._prev is not None else None
        others = [c for c in (self._solve(pts, K, self._frontal_seed(pts, K, face_h)),
                              self._solve(pts, K, None)) if c]
        best = min(others, key=lambda c: c[2]) if others else None
        if guided and best:
            sol = best if best[2] < 0.8 * guided[2] else guided      # prefer temporal continuity
        else:
            sol = guided or best
        if sol is None:
            self._prev = None
            return None

        rv, tv, err = sol
        rel_err = err / face_h
        if rel_err > REPROJ_REJECT:
            self._prev = None
            return None
        self._prev = (rv, tv)

        R, _ = cv2.Rodrigues(rv)
        fwd = -R[:, 2]                                   # face-forward vector in camera coords
        yaw = math.degrees(math.atan2(-fwd[0], -fwd[2]))  # monotonic, no Euler coupling
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, -fwd[1]))))

        mid_x = 0.5 * (pts[_POS[234], 0] + pts[_POS[454], 0])
        asym = 100.0 * (mid_x - pts[_POS[1], 0]) / face_h   # nose offset from cheek midline

        axis, _ = cv2.projectPoints(_AXIS, rv, tv, K, self._dist)
        return Pose(yaw, pitch, asym, rel_err, pts, axis.reshape(-1, 2))


# ============================================================================
# Calibration data + classifier model
# ============================================================================
def validate_anchors(anchors):
    """Return an error string, or None if the anchors are usable."""
    y = [anchors[l][0] for l in LABELS]
    d1, d2 = y[1] - y[0], y[2] - y[1]
    if d1 * d2 <= 0:
        return "yaw order SL->SR->P is not consistent"
    if min(abs(d1), abs(d2)) < MIN_ANCHOR_GAP_DEG:
        return "two zones are < %.0f deg apart" % MIN_ANCHOR_GAP_DEG
    return None


class Calibration:
    def __init__(self, anchors, calibrated):
        self.anchors = {l: tuple(float(v) for v in anchors[l]) for l in LABELS}
        self.calibrated = calibrated

    @classmethod
    def defaults(cls):
        return cls(DEFAULT_ANCHORS, False)

    @classmethod
    def load(cls):
        try:
            data = json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))
            anchors = {l: (data["anchors"][l]["yaw"], data["anchors"][l]["pitch"], data["anchors"][l]["asym"])
                       for l in LABELS}
            anchors = {l: tuple(float(v) for v in a) for l, a in anchors.items()}
            err = validate_anchors(anchors)
            if err:
                raise ValueError(err)
            return cls(anchors, True)
        except FileNotFoundError:
            return cls.defaults()
        except Exception as exc:                                  # corrupt / invalid file
            print(f"[head] ignoring {CALIBRATION_FILE.name}: {exc}")
            return cls.defaults()

    def save(self):
        payload = {
            "version": 1,
            "created": datetime.now().isoformat(timespec="seconds"),
            "hfov_deg": HFOV_DEG,
            "anchors": {l: {"yaw": a[0], "pitch": a[1], "asym": a[2]} for l, a in self.anchors.items()},
        }
        CALIBRATION_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class ScreenModel:
    """Nearest-anchor classifier in a standardized, weighted feature space."""

    def __init__(self, calib):
        self.calibrated = calib.calibrated
        self.A = np.array([calib.anchors[l] for l in LABELS], dtype=float)
        span = self.A.max(0) - self.A.min(0)
        self.scale = np.maximum(span, MIN_SCALE)
        self.w = np.array(W_CAL if calib.calibrated else W_DEFAULT, dtype=float)
        self._sw = np.sqrt(self.w) / self.scale                  # transform to the metric space
        self.P = self.A * self._sw                               # anchors in metric space
        self.sep = np.linalg.norm(self.P[:, None, :] - self.P[None, :, :], axis=2)

    def distances(self, f):
        return np.linalg.norm(np.asarray(f) * self._sw - self.P, axis=1)

    def coordinate(self, f):
        """Continuous position u along SL(0) -> SR(1) -> P(2); extrapolates beyond both ends."""
        x = np.asarray(f) * self._sw
        best = None
        for i in range(2):
            a, b = self.P[i], self.P[i + 1]
            ab = b - a
            t = float(np.dot(x - a, ab) / np.dot(ab, ab))
            tc = min(max(t, 0.0), 1.0)
            dist = float(np.linalg.norm(x - (a + tc * ab)))
            if best is None or dist < best[0]:
                u = i + t if (i == 0 and t < 0) or (i == 1 and t > 1) else i + tc
                best = (dist, u)
        return best[1]

    def is_away(self, f):
        if not self.calibrated:
            return False
        y, p = f[0], f[1]
        return (y < self.A[:, 0].min() - YAW_GATE_DEG or y > self.A[:, 0].max() + YAW_GATE_DEG or
                p < self.A[:, 1].min() - PITCH_GATE_DEG or p > self.A[:, 1].max() + PITCH_GATE_DEG)


# ============================================================================
# Decision logic (hysteresis + adaptive dwell + transit gate)
# ============================================================================
class Decider:
    def __init__(self):
        self.state = None            # index into LABELS
        self.status = "WAITING"
        self.cand = None
        self.cand_t = 0.0
        self.progress = 0.0

    def clear_candidate(self):
        self.cand, self.progress = None, 0.0

    def update(self, f, t, speed, model):
        if model.is_away(f):
            self.clear_candidate()
            self.status = "HOLD (outside range)"
            return self.state

        d = model.distances(f)
        best = int(np.argmin(d))

        if self.state is None:
            ratio = 1.0
        elif best == self.state:
            self.clear_candidate()
            self.status = "STABLE"
            return self.state
        else:
            ratio = (d[self.state] - d[best]) / max(model.sep[self.state, best], 1e-6)
            if ratio < HYST_FRAC:                                # inside the deadband
                self.clear_candidate()
                self.status = "STABLE (deadband)"
                return self.state

        if speed > TRANSIT_DEG_S:                                # sweeping through, not settling
            self.clear_candidate()
            self.status = "IN TRANSIT"
            return self.state

        if best != self.cand:
            self.cand, self.cand_t = best, t
        conf = min(max((ratio - HYST_FRAC) / (1.0 - HYST_FRAC), 0.0), 1.0)
        dwell = DWELL_MAX_S + (DWELL_MIN_S - DWELL_MAX_S) * conf
        self.progress = (t - self.cand_t) / dwell
        if self.progress >= 1.0:
            self.state = best
            self.clear_candidate()
            self.status = "SWITCHED"
        else:
            self.status = "CONFIRMING " + SHORT[LABELS[best]]
        return self.state


# ============================================================================
# Calibration session (guided + per-zone recording)
# ============================================================================
class CalibrationSession:
    def __init__(self, calib):
        self.base = dict(calib.anchors) if calib.calibrated else {}
        self.pending = dict(self.base)
        self.guided = False
        self.step = 0
        self.target = None
        self.samples = []
        self.t0 = 0.0
        self.t_go = 0.0
        self.notice = ""
        self.notice_until = 0.0

    @property
    def active(self):
        return self.guided or self.target is not None

    def _say(self, msg, now, secs=5.0):
        self.notice, self.notice_until = msg, now + secs
        print("[head]", msg)

    def start_guided(self, now):
        self.pending, self.guided, self.step, self.target = {}, True, 0, None
        self._say("Look at %s, hold still, press SPACE" % LABELS[0], now, 60)

    def cancel(self, now):
        self.pending = dict(self.base)
        self.guided, self.target = False, None
        self._say("Calibration cancelled", now, 3)

    def trigger(self, now, label=None):
        if label is None:
            if not self.guided:
                return
            label = LABELS[self.step]
        self.target, self.samples = label, []
        self.t_go = self.t0 = now + CAL_DELAY_S
        self._say("Recording %s - keep looking at it, hold still" % label, now, 10)

    def countdown(self, now):
        return max(0.0, self.t_go - now) if self.target else 0.0

    def progress(self):
        return len(self.samples) / float(CAL_SAMPLES) if self.target else 0.0

    def feed(self, feats, speed, now):
        """Call once per valid frame. Returns a new Calibration when a full set was saved."""
        if self.target is None or now < self.t_go:
            return None
        if now - self.t0 > CAL_TIMEOUT_S:
            self.target = None
            self._say("Timed out - hold your head still and try again", now, 4)
            return None
        if speed > CAL_MAX_SPEED:
            return None
        self.samples.append(np.array(feats, dtype=float))
        if len(self.samples) < CAL_SAMPLES:
            return None

        label = self.target
        self.pending[label] = tuple(float(v) for v in np.median(np.stack(self.samples), axis=0))
        self.target, self.samples = None, []
        if self.guided:
            self.step += 1
            if self.step >= len(LABELS):
                self.guided = False

        if len(self.pending) < len(LABELS):
            if self.guided:
                self._say("Got it. Now look at %s and press SPACE" % LABELS[self.step], now, 60)
            else:
                self._say("Recorded %s (%d/3)" % (label, len(self.pending)), now, 4)
            return None

        err = validate_anchors(self.pending)
        if err:
            self.pending, self.guided = dict(self.base), False
            self._say("Rejected: %s. Press C to redo" % err, now, 8)
            return None
        calib = Calibration(self.pending, True)
        try:
            calib.save()
            self._say("Calibration saved to %s" % CALIBRATION_FILE.name, now, 5)
        except OSError as exc:
            self._say("Calibrated, but saving failed: %s" % exc, now, 8)
        self.base = dict(calib.anchors)
        self.pending = dict(self.base)
        return calib


# ============================================================================
# Camera
# ============================================================================
class _LatestFrame:
    """Background grabber that always holds the newest frame, so a slow consumer never sees stale video."""

    def __init__(self, cap):
        self._cap = cap
        self._lock = threading.Lock()
        self._frame = None
        self._stamp = 0.0
        self._seq = 0
        self._run = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._run:
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame, self._stamp, self._seq = frame, time.monotonic(), self._seq + 1

    def latest(self, last_seq):
        with self._lock:
            if self._seq == last_seq or self._frame is None:
                return None
            return self._frame, self._stamp, self._seq

    def stop(self):
        self._run = False
        self._thread.join(timeout=1.0)


def _open_camera():
    cap = cv2.VideoCapture(CAMERA_ID, CAMERA_BACKEND) if CAMERA_BACKEND is not None else cv2.VideoCapture(CAMERA_ID)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(CAMERA_ID)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera %s" % CAMERA_ID)
    if USE_MJPG:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


# ============================================================================
# Overlay
# ============================================================================
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _put(img, text, org, scale=0.55, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, (org[0] + 1, org[1] + 1), _FONT, scale, (0, 0, 0), thick, cv2.LINE_AA)   # shadow
    cv2.putText(img, text, org, _FONT, scale, color, thick, cv2.LINE_AA)


def _panel(img, x0, y0, x1, y1, alpha=0.55):
    roi = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = cv2.addWeighted(roi, 1 - alpha, np.zeros_like(roi), alpha, 0)


def _draw_ruler(img, model, decider, u, x0, x1, y):
    lo, hi = -0.6, 2.6
    px = lambda v: int(x0 + (v - lo) / (hi - lo) * (x1 - x0))
    zones = ((lo, 0.5, 0), (0.5, 1.5, 1), (1.5, hi, 2))
    for a, b, k in zones:
        col = COLORS[LABELS[k]]
        cv2.rectangle(img, (px(a), y - 8), (px(b), y + 8), tuple(int(c * 0.35) for c in col), -1)
    for edge in (0.5, 1.5):                                       # hysteresis deadbands
        ov = img.copy()
        cv2.rectangle(ov, (px(edge - HYST_FRAC / 2), y - 14), (px(edge + HYST_FRAC / 2), y + 14), (255, 255, 255), -1)
        img[:] = cv2.addWeighted(ov, 0.35, img, 0.65, 0)
        cv2.line(img, (px(edge), y - 14), (px(edge), y + 14), (255, 255, 255), 1)
    for k, label in enumerate(LABELS):
        col = COLORS[label]
        cv2.line(img, (px(k), y - 12), (px(k), y + 12), col, 2)
        _put(img, "%s %+.0f" % (SHORT[label], model.A[k, 0]), (px(k) - 28, y + 32), 0.45, col)
    if u is not None:
        uc = min(max(u, lo), hi)
        tri = np.array([[px(uc), y - 10], [px(uc) - 8, y - 26], [px(uc) + 8, y - 26]], np.int32)
        cv2.fillPoly(img, [tri], (255, 255, 255))
    if decider.cand is not None:                                  # dwell progress toward the candidate
        k = decider.cand
        w = int(60 * min(decider.progress, 1.0))
        cv2.rectangle(img, (px(k) - 30, y - 40), (px(k) - 30 + w, y - 34), COLORS[LABELS[k]], -1)
        cv2.rectangle(img, (px(k) - 30, y - 40), (px(k) + 30, y - 34), (255, 255, 255), 1)


def _draw_overlay(img, ctx):
    H, W = img.shape[:2]
    decider, model, session = ctx["decider"], ctx["model"], ctx["session"]
    label = LABELS[decider.state] if decider.state is not None else "-"
    col = COLORS.get(label, (200, 200, 200))

    _panel(img, 8, 8, 560, 150)
    _put(img, label, (18, 48), 1.1, col, 2)
    _put(img, "status: " + ctx["status"], (18, 74), 0.55)
    f = ctx["feats"]
    if f is not None:
        _put(img, "yaw %+6.1f  pitch %+6.1f  asym %+6.1f  speed %3.0f deg/s" % (f[0], f[1], f[2], ctx["speed"]),
             (18, 98), 0.5)
        u = ctx["u"]
        d = model.distances(f)
        srt = np.sort(d)
        _put(img, "u %+.2f   nearest %s   margin to 2nd %.2f   fit err %.1f%%" % (
            u, SHORT[LABELS[int(np.argmin(d))]], srt[1] - srt[0], 100 * ctx["rel_err"]), (18, 120), 0.5)
    else:
        _put(img, "no face / unusable pose", (18, 98), 0.5, (80, 80, 255))
    if model.calibrated:
        _put(img, "CALIBRATED (%s)" % CALIBRATION_FILE.name, (18, 142), 0.5, (0, 220, 0))
    else:
        _put(img, "DEFAULTS (yaw only) - press C to calibrate", (18, 142), 0.5, (0, 165, 255))

    if session.guided or session.target:
        step = ("%d/3 " % (session.step + 1)) if session.guided else ""
        _put(img, "CALIBRATING " + step + (session.target or LABELS[min(session.step, 2)]), (W // 2 - 190, 40), 0.8,
             (0, 255, 255), 2)
        if session.target:
            wait = session.countdown(time.monotonic())
            if wait > 0:
                _put(img, "capturing in %.1f s - keep looking at the zone" % wait, (W // 2 - 190, 66), 0.6,
                     (0, 255, 255))
            else:
                cv2.rectangle(img, (W // 2 - 190, 54), (W // 2 + 190, 66), (255, 255, 255), 1)
                cv2.rectangle(img, (W // 2 - 190, 54), (W // 2 - 190 + int(380 * session.progress()), 66),
                              (0, 255, 255), -1)

    if time.monotonic() < session.notice_until:
        _put(img, session.notice, (18, H - 128), 0.6, (0, 255, 255), 1)
    _draw_ruler(img, model, decider, ctx["u"] if f is not None else None, 60, W - 60, H - 80)
    _put(img, "C calibrate | SPACE record | 1/2/3 SL/SR/P | X cancel | R reset | Q quit", (18, H - 14), 0.5,
         (200, 200, 200))


def _draw_landmarks(frame, pose):
    if pose is None:
        return
    for x, y in pose.pts:
        cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 255), -1, cv2.LINE_AA)
    (nx, ny), (ex, ey) = pose.axis
    cv2.arrowedLine(frame, (int(nx), int(ny)), (int(ex), int(ey)), (0, 0, 255), 3, cv2.LINE_AA, tipLength=0.25)


# ============================================================================
# Main generator
# ============================================================================
def run_face_direction_detector(start_calibration=False):
    """Yields 'SECONDARY LEFT' / 'SECONDARY RIGHT' / 'PRIMARY' once per processed frame
    (after the first confirmed zone). Press Q / ESC in the preview, or close the generator, to stop.
    start_calibration=True begins the guided calibration immediately (output stays frozen until done)."""
    try:
        import mediapipe as mp
        face_mesh_mod = mp.solutions.face_mesh
    except (ImportError, AttributeError) as exc:
        raise RuntimeError("angle.py needs the legacy MediaPipe API (mp.solutions.face_mesh), e.g. "
                           "`pip install mediapipe==0.10.14`") from exc

    calib = Calibration.load()
    model = ScreenModel(calib)
    session = CalibrationSession(calib)
    estimator, filt, decider = PoseEstimator(), FeatureFilter(), Decider()

    cap = _open_camera()
    grabber = _LatestFrame(cap)
    face_mesh = face_mesh_mod.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True,
                                       min_detection_confidence=FACE_DETECT_CONF,
                                       min_tracking_confidence=FACE_TRACK_CONF)
    print("[head] %s" % ("loaded %s" % CALIBRATION_FILE.name if calib.calibrated
                         else "no calibration file - using defaults; press C in the preview"))

    if start_calibration:
        session.start_guided(time.monotonic())

    last_seq, last_proc, last_face_t = 0, 0.0, None
    feats, speed, rel_err, u = None, 0.0, 0.0, 0.0
    shown, started, last_label = False, time.monotonic(), None
    min_dt = 0.9 / TARGET_FPS

    try:
        while True:
            item = grabber.latest(last_seq)
            if item is None and not shown and time.monotonic() - started > 8.0:
                raise RuntimeError("Camera produced no frames")

            if item is not None and item[1] - last_proc >= min_dt:
                frame, t, last_seq = item
                last_proc = t
                h, w = frame.shape[:2]

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                res = face_mesh.process(rgb)

                pose = None
                if res.multi_face_landmarks:
                    pose = estimator.estimate(res.multi_face_landmarks[0].landmark, w, h)

                if pose is not None:
                    last_face_t = t
                    feats = filt.update(pose.raw, t)
                    speed, rel_err, u = filt.speed, pose.rel_err, model.coordinate(feats)
                    new_calib = session.feed(feats, speed, time.monotonic())
                    if new_calib is not None:
                        calib, model = new_calib, ScreenModel(new_calib)
                        decider.clear_candidate()
                        u = model.coordinate(feats)
                    if session.active:
                        decider.clear_candidate()
                        status = "CALIBRATING (output frozen)"
                    else:
                        decider.update(feats, t, speed, model)
                        status = decider.status
                else:
                    decider.clear_candidate()
                    status = "NO FACE"
                    if last_face_t is not None and t - last_face_t > NO_FACE_RESET_S:
                        filt.reset()
                        estimator.reset()
                        feats = None

                _draw_landmarks(frame, pose)
                view = cv2.flip(frame, 1) if MIRROR_PREVIEW else frame
                _draw_overlay(view, {"decider": decider, "model": model, "session": session, "feats": feats,
                                     "speed": speed, "rel_err": rel_err, "u": u, "status": status})
                cv2.imshow(WINDOW_NAME, view)
                shown = True

                if decider.state is not None:
                    label = LABELS[decider.state]
                    if label != last_label:
                        print("[head] -> %s" % label)
                        last_label = label
                    yield label

            key = cv2.waitKey(1) & 0xFF
            now = time.monotonic()
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                session.start_guided(now)
            elif key == ord(" "):
                session.trigger(now)
            elif key in (ord("1"), ord("2"), ord("3")):
                session.trigger(now, LABELS[key - ord("1")])
            elif key == ord("x"):
                session.cancel(now)
            elif key == ord("r"):
                try:
                    CALIBRATION_FILE.unlink()
                except FileNotFoundError:
                    pass
                calib = Calibration.defaults()
                model, session = ScreenModel(calib), CalibrationSession(calib)
                decider.clear_candidate()
                session._say("Calibration reset to defaults", now, 4)
            if shown and cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
            if item is None:
                time.sleep(0.003)
    finally:
        grabber.stop()
        cap.release()
        face_mesh.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    # python angle.py              -> preview + classification
    # python angle.py --calibrate  -> start the guided 3-point calibration right away
    for _screen in run_face_direction_detector(start_calibration="--calibrate" in sys.argv):
        pass                                        # a generator only runs when iterated