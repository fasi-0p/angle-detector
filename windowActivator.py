import win32gui
import win32process
import win32con

def get_windows():
    windows = []

    def callback(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return

        title = win32gui.GetWindowText(hwnd)

        if not title.strip():
            return

        rect = win32gui.GetWindowRect(hwnd)
        x1, y1, x2, y2 = rect

        _, pid = win32process.GetWindowThreadProcessId(hwnd)

        windows.append({
            "hwnd": hwnd,
            "title": title,
            "pid": pid,
            "position": (x1, y1),
            "size": (x2 - x1, y2 - y1),
            "foreground": hwnd == win32gui.GetForegroundWindow(),
            "minimized": win32gui.IsIconic(hwnd),
            "maximized": win32gui.IsZoomed(hwnd),
            "cloaked": win32gui.IsWindowVisible(hwnd) and False
        })

    win32gui.EnumWindows(callback, None)

    return windows

