
import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque, Counter


def run_face_direction_detector():

    # ---------------- CONFIGURATION ----------------

    TARGET_FPS = 20
    FRAME_INTERVAL = 1.0 / TARGET_FPS
    CAMERA_ID = 0

    MEDIAN_WINDOW = 5
    MIN_CUTOFF = 0.7
    BETA = 0.04
    DERIVATIVE_CUTOFF = 1.0

    VOTE_WINDOW = 5

    CHEEK_DEPTH_THRESHOLD = 0.015

    LANDMARK_IDS = [1, 152, 33, 263, 61, 291]

    FACE_3D = np.array([
        (0, 0, 0),
        (0, -330, -65),
        (-225, 170, -135),
        (225, 170, -135),
        (-150, -150, -125),
        (150, -150, -125)
    ], dtype=np.float64)

    RANGES = {
        "SECONDARY RIGHT": (-56, -34),
        "PRIMARY": (-35, -18)
    }

    CENTRES = {
        label: (low + high) / 2
        for label, (low, high) in RANGES.items()
    }

    COLORS = {
        "SECONDARY LEFT": (0, 0, 255),
        "SECONDARY RIGHT": (0, 255, 255),
        "PRIMARY": (255, 0, 0),
        "UNKNOWN": (0, 165, 255)
    }

    SUBJECT_LEFT_CHEEK = [
        454, 323, 361, 288, 397,
        365, 379, 378, 400, 377,
        425, 280, 347, 426, 436, 422
    ]

    SUBJECT_RIGHT_CHEEK = [
        234, 93, 132, 58, 172,
        136, 150, 149, 176, 148
    ]

    classification2pos = {
        'SECONDARY LEFT': (-7, 0),
        'SECONDARY RIGHT': (953, 0),
        'PRIMARY': (1913, -7)
    }

    # ---------------- HELPER FUNCTIONS ----------------

    def angle_difference(a, b):
        return (a - b + 180) % 360 - 180

    def alpha(cutoff, dt):
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    # ---------------- ONE EURO FILTER ----------------

    class OneEuroFilter:

        def __init__(self):
            self.previous_raw = None
            self.previous_filtered = None
            self.previous_derivative = 0.0
            self.previous_time = None

        def update(self, value, timestamp):

            if self.previous_filtered is None:
                self.previous_raw = value
                self.previous_filtered = value
                self.previous_time = timestamp
                return value

            dt = max(timestamp - self.previous_time, 0.001)

            derivative = angle_difference(
                value, self.previous_raw
            ) / dt

            derivative_alpha = alpha(
                DERIVATIVE_CUTOFF, dt
            )

            filtered_derivative = (
                derivative_alpha * derivative
                + (1 - derivative_alpha) * self.previous_derivative
            )

            cutoff = (
                MIN_CUTOFF
                + BETA * abs(filtered_derivative)
            )

            smoothing_alpha = alpha(cutoff, dt)

            difference = angle_difference(
                value, self.previous_filtered
            )

            filtered_value = (
                self.previous_filtered
                + smoothing_alpha * difference
            )

            filtered_value = (
                filtered_value + 180
            ) % 360 - 180

            self.previous_raw = value
            self.previous_filtered = filtered_value
            self.previous_derivative = filtered_derivative
            self.previous_time = timestamp

            return filtered_value

    # ---------------- MEDIAN FILTER ----------------

    def circular_median(values):

        values = np.array(values)
        reference = values[-1]

        differences = angle_difference(
            values, reference
        )

        return (
            reference + np.median(differences, axis=0)
        )

    # ---------------- CHEEK DETECTION ----------------

    def detect_secondary_left(landmarks):

        left_depth = np.median([
            landmarks[i].z
            for i in SUBJECT_LEFT_CHEEK
        ])

        right_depth = np.median([
            landmarks[i].z
            for i in SUBJECT_RIGHT_CHEEK
        ])

        depth_difference = right_depth - left_depth

        is_left_visible = (
            depth_difference > CHEEK_DEPTH_THRESHOLD
        )

        return is_left_visible, left_depth, right_depth

    # ---------------- CLASSIFICATION ----------------

    def classify_yaw(yaw):

        matching = [
            label
            for label, (low, high) in RANGES.items()
            if low <= yaw <= high
        ]

        if not matching:
            return "SECONDARY LEFT"

        return min(
            matching,
            key=lambda label: abs(yaw - CENTRES[label])
        )

    def classify_face(yaw, landmarks):

        left_visible, left_depth, right_depth = (
            detect_secondary_left(landmarks)
        )

        if left_visible:
            return "SECONDARY LEFT"

        return classify_yaw(yaw)

    # ---------------- FACE ANGLES ----------------

    def get_angles(frame, face_mesh):

        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        results = face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return None, None

        face = results.multi_face_landmarks[0]

        points_2d = np.array([
            (face.landmark[i].x * w,
             face.landmark[i].y * h)
            for i in LANDMARK_IDS
        ], dtype=np.float64)

        focal = w
        center = (w / 2, h / 2)

        camera_matrix = np.array([
            [focal, 0, center[0]],
            [0, focal, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)

        success, rvec, tvec = cv2.solvePnP(
            FACE_3D,
            points_2d,
            camera_matrix,
            np.zeros((4, 1)),
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return None, None

        rotation_matrix, _ = cv2.Rodrigues(rvec)

        angles = cv2.RQDecomp3x3(rotation_matrix)[0]

        return (
            np.array(angles, dtype=np.float64),
            face.landmark
        )

    # ---------------- INITIALIZATION ----------------

    mp_face_mesh = mp.solutions.face_mesh

    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )

    cap = cv2.VideoCapture(CAMERA_ID)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        face_mesh.close()
        raise RuntimeError("Could not open camera")

    history = deque(maxlen=MEDIAN_WINDOW)
    prediction_history = deque(maxlen=VOTE_WINDOW)

    filters = [
        OneEuroFilter(),
        OneEuroFilter(),
        OneEuroFilter()
    ]

    last_frame_time = 0

    # ---------------- MAIN LOOP ----------------

    try:

        while True:

            if time.time() - last_frame_time < FRAME_INTERVAL:
                time.sleep(0.001)
                continue

            last_frame_time = time.time()

            ret, frame = cap.read()

            if not ret:
                break

            raw, landmarks = get_angles(frame, face_mesh)

            if raw is not None:

                timestamp = time.perf_counter()

                history.append(raw)

                median_angles = circular_median(
                    np.array(history)
                )

                stable_angles = np.array([
                    filters[i].update(
                        median_angles[i], timestamp
                    )
                    for i in range(3)
                ])

                pitch, yaw, roll = stable_angles

                prediction = classify_face(
                    yaw, landmarks
                )

                prediction_history.append(prediction)

                final_prediction = Counter(
                    prediction_history
                ).most_common(1)[0][0]

                # Get corresponding screen position
                screen_position = classification2pos[
                    final_prediction
                ]

                print(
                    f"\rRAW YAW: {raw[1]:7.2f} | "
                    f"MEDIAN: {median_angles[1]:7.2f} | "
                    f"SMOOTH: {yaw:7.2f} | "
                    f"SCREEN: {final_prediction:18}",
                    end="",
                    flush=True
                )

                color = COLORS[final_prediction]

                cv2.putText(
                    frame,
                    final_prediction,
                    (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    f"Yaw: {yaw:.2f}",
                    (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Pitch: {pitch:.2f}",
                    (20, 125),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Roll: {roll:.2f}",
                    (20, 160),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            else:

                cv2.putText(
                    frame,
                    "FACE NOT DETECTED",
                    (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

            cv2.imshow("Face Direction Detector", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:

        print("\nStopping...")

        cap.release()
        face_mesh.close()
        cv2.destroyAllWindows()

    return None


# ---------------- ORCHESTRATOR USAGE ----------------

if __name__ == "__main__":
    run_face_direction_detector()
