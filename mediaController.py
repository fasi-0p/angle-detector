
import win32gui
import win32process
import psutil
import requests
import websocket
import json
import threading


DEBUGGING_PORT = 9222

# Stores whether a video was playing before Brave lost focus.
focus_playback_state = {}


def is_brave_window(hwnd):
    """Check whether the given HWND belongs to Brave."""

    if not win32gui.IsWindow(hwnd):
        return False

    try:
        pid = win32process.GetWindowThreadProcessId(hwnd)[1]
        process = psutil.Process(pid)

        return process.name().lower() == "brave.exe"

    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def get_youtube_tab(hwnd):
    """Find the active YouTube tab belonging to the Brave window."""

    if not is_brave_window(hwnd):
        return None

    try:
        pid = win32process.GetWindowThreadProcessId(hwnd)[1]

        # Identify the browser window title.
        window_title = win32gui.GetWindowText(hwnd)

        # Get tabs from Brave's debugging endpoint.
        tabs = requests.get(
            f"http://127.0.0.1:{DEBUGGING_PORT}/json",
            timeout=2
        ).json()

        for tab in tabs:
            if tab.get("type") != "page":
                continue

            if "youtube.com" not in tab.get("url", "").lower():
                continue

            # Match the tab against the HWND's title.
            tab_title = tab.get("title", "")

            if tab_title and tab_title in window_title:
                return tab

        return None

    except Exception as e:
        print("YouTube tab detection failed:", e)
        return None


def execute_js(tab, expression):
    """Execute JavaScript inside the YouTube tab."""

    try:
        ws = websocket.create_connection(
            tab["webSocketDebuggerUrl"],
            timeout=3,
            suppress_origin=True
        )

        ws.send(json.dumps({
            "id": 1,
            "method": "Runtime.evaluate",
            "params": {
                "expression": expression,
                "returnByValue": True
            }
        }))

        while True:
            response = json.loads(ws.recv())

            if response.get("id") == 1:
                ws.close()
                return response.get("result", {}).get(
                    "result", {}
                ).get("value")

    except Exception as e:
        print("JavaScript execution failed:", e)
        return None


def get_playback_state(tab):
    """Return True if playing, False if paused."""

    return execute_js(
        tab,
        """
        (() => {
            const video = document.querySelector('video');
            return video ? !video.paused : null;
        })()
        """
    )


def pause_video(tab):
    return execute_js(
        tab,
        """
        (() => {
            const video = document.querySelector('video');
            if (video) video.pause();
            return true;
        })()
        """
    )


def resume_video(tab):
    return execute_js(
        tab,
        """
        (() => {
            const video = document.querySelector('video');
            if (video) {
                video.play();
                return true;
            }
            return false;
        })()
        """
    )


# --------------------------------------------------
# PUBLIC FUNCTION 1: Toggle playback
# --------------------------------------------------

def toggle_playback(hwnd):

    tab = get_youtube_tab(hwnd)

    if not tab:
        return False

    playing = get_playback_state(tab)

    if playing is None:
        return False

    if playing:
        pause_video(tab)
        print("YouTube paused")
    else:
        resume_video(tab)
        print("YouTube resumed")

    return True


# --------------------------------------------------
# PUBLIC FUNCTION 2: Focus-based playback
# --------------------------------------------------

def focus_based_playback(hwnd, focused):

    if not is_brave_window(hwnd):
        return False

    tab = get_youtube_tab(hwnd)

    if not tab:
        return False

    key = hwnd

    if focused:

        # Resume only if this controller paused it.
        if focus_playback_state.get(key, False):
            resume_video(tab)
            focus_playback_state[key] = False
            print("YouTube resumed on focus")

    else:

        playing = get_playback_state(tab)

        if playing is True:
            pause_video(tab)
            focus_playback_state[key] = True
            print("YouTube paused on focus loss")

    return True
