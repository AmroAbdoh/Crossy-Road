"""Optional desktop helper retained for users of the original capture method."""


def getWindowsDetails(title="LDPlayer"):
    import pygetwindow
    windows = [w for w in pygetwindow.getWindowsWithTitle(title) if w.width > 0 and w.height > 0]
    if not windows:
        raise RuntimeError(f"No visible emulator window matching {title!r}")
    window = windows[0]
    return window.left, window.top, window.width, window.height
