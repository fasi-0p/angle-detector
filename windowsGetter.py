
import win32gui
import win32con
import ctypes

DWMWA_CLOAKED = 14

dwmapi = ctypes.windll.dwmapi

def is_cloaked(hwnd):
    cloaked = ctypes.c_int(0)

    result = dwmapi.DwmGetWindowAttribute(
        hwnd,
        DWMWA_CLOAKED,
        ctypes.byref(cloaked),
        ctypes.sizeof(cloaked)
    )

    return result == 0 and cloaked.value != 0


def get_windows():
    windows = []

    def callback(hwnd, _):

        # Must be visible
        if not win32gui.IsWindowVisible(hwnd):
            return

        # Exclude minimized windows
        if win32gui.IsIconic(hwnd):
            return

        # Exclude cloaked windows
        if is_cloaked(hwnd):
            return

        # Exclude owned windows
        if win32gui.GetWindow(hwnd, win32con.GW_OWNER):
            return

        # Exclude tool windows
        ex_style = win32gui.GetWindowLong(
            hwnd, win32con.GWL_EXSTYLE
        )

        if ex_style & win32con.WS_EX_TOOLWINDOW:
            return

        # Require a title
        title = win32gui.GetWindowText(hwnd).strip()

        if not title:
            return

        # Require meaningful dimensions
        x1, y1, x2, y2 = win32gui.GetWindowRect(hwnd)

        width = x2 - x1
        height = y2 - y1

        if width < 100 or height < 100:
            return

        windows.append({
            "hwnd": hwnd,
            "title": title,
            "position": (x1, y1),
            "size": (width, height)
        })

    win32gui.EnumWindows(callback, None)

    return windows


pos2hwnd={}
for window in get_windows():
    # print(window)
    pos2hwnd[(window['position'][0], window['position'][1])]=window['hwnd']