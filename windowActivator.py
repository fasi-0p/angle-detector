import win32gui
import win32con
import win32api
import win32process

def activate_window(hwnd):
    if not win32gui.IsWindow(hwnd):
        print("Invalid HWND")
        return False

    # Restore minimized window
    # win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)

    # Get current and target thread IDs
    current_thread = win32api.GetCurrentThreadId()
    target_thread, _ = win32process.GetWindowThreadProcessId(hwnd)

    foreground = win32gui.GetForegroundWindow()

    if foreground:
        foreground_thread, _ = win32process.GetWindowThreadProcessId(foreground)

        # Temporarily attach input threads
        win32process.AttachThreadInput(
            current_thread,
            foreground_thread,
            True
        )

    try:
        win32gui.BringWindowToTop(hwnd)
        win32gui.SetForegroundWindow(hwnd)
    finally:
        if foreground:
            win32process.AttachThreadInput(
                current_thread,
                foreground_thread,
                False
            )

    return win32gui.GetForegroundWindow() == hwnd