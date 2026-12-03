
import win32gui
import win32process
import win32con
import win32api

def get_windows():
    windows = []

    def callback(hwnd, _):
        if win32gui.IsWindowVisible(hwnd):
            title = win32gui.GetWindowText(hwnd)

            if title.strip():
                rect = win32gui.GetWindowRect(hwnd)
                x1, y1, x2, y2 = rect

                _, pid = win32process.GetWindowThreadProcessId(hwnd)

                placement = win32gui.GetWindowPlacement(hwnd)
                state = {
                    1: "Normal",
                    2: "Minimized",
                    3: "Maximized"
                }.get(placement[1], "Unknown")

                windows.append({
                    "hwnd": hwnd,
                    "title": title,
                    # "pid": pid,
                    "position": (x1, y1),
                    # "size": (x2 - x1, y2 - y1),
                    # "state": state
                })

    win32gui.EnumWindows(callback, None)
    return windows

pos2hwnd={}

for window in get_windows():
    # print(window)
    pos2hwnd[(window['position'][0], window['position'][1])]=window['hwnd']

# print(pos2hwnd)