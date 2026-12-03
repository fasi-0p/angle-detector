from windowsGetter import get_windows, pos2hwnd
from angle import run_face_direction_detector
from windowActivator import activate_window
from mediaController import toggle_playback, focus_based_playback

classification2pos = {
    'SECONDARY LEFT': (-7, 0),
    'SECONDARY RIGHT': (953, 0),
    'PRIMARY': (1913, -7)
}

def orchestrator():

    # Preliminary check
    if len(get_windows()) < 3:
        return 'Not 3 tabs, open exactly 3 for this to work'

    last_screen = None

    for screen in run_face_direction_detector():

        if screen != last_screen:

            hwnd = pos2hwnd[classification2pos[screen]]
            activate_window(hwnd)

            if screen == 'SECONDARY RIGHT':
                toggle_playback(hwnd)

            if screen == 'PRIMARY':
                focus_based_playback(hwnd, True)
            elif last_screen == 'PRIMARY':
                focus_based_playback(pos2hwnd[classification2pos['PRIMARY']], False)

            last_screen = screen


if __name__ == '__main__':
    orchestrator()