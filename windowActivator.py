import win32gui
import win32con
import win32api
import win32process


def activate_window(hwnd):

    if not win32gui.IsWindow(hwnd):
        print("Invalid HWND:", hwnd)
        return False

    current_thread = win32api.GetCurrentThreadId()

    foreground = win32gui.GetForegroundWindow()

    foreground_thread = None
    attached = False

    try:
        # Restore only if minimized
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)

        if foreground and foreground != hwnd:

            foreground_thread, _ = (
                win32process.GetWindowThreadProcessId(foreground)
            )

            if current_thread != foreground_thread:
                win32process.AttachThreadInput(
                    current_thread,
                    foreground_thread,
                    True
                )
                attached = True

        win32gui.SetForegroundWindow(hwnd)

    except Exception as e:
        print("Window activation failed:", e)
        return False

    finally:
        if attached:
            try:
                win32process.AttachThreadInput(
                    current_thread,
                    foreground_thread,
                    False
                )
            except Exception as e:
                print("Thread detach failed:", e)

    return win32gui.GetForegroundWindow() == hwnd