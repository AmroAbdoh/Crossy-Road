"""Send commands to the emulator with ADB."""
import subprocess
from src.settings import (BACKWARD, DEVICE_ID, FORWARD, LEFT, RIGHT, SWIPE_LENGTH, SWIPE_MS,
                          TAP_POINT, WAIT)

SWIPES = {BACKWARD: (0, SWIPE_LENGTH), LEFT: (-SWIPE_LENGTH, 0), RIGHT: (SWIPE_LENGTH, 0)}


def run_adb(*command, timeout=10):
    """Run one ADB command and return its output."""
    try:
        result = subprocess.run(["adb", "-s", DEVICE_ID, *map(str, command)],
                                capture_output=True, timeout=timeout)
    except FileNotFoundError:
        raise RuntimeError("ADB was not found. Install it and add it to PATH.") from None
    except subprocess.TimeoutExpired:
        raise RuntimeError("The emulator is not answering. Restart LDPlayer.") from None
    if result.returncode:
        raise RuntimeError(f"ADB error: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout


def to_pixels(point, frame_shape):
    height, width = frame_shape[:2]
    return round(point[0] * width), round(point[1] * height)


def tap(point, frame_shape):
    run_adb("shell", "input", "tap", *to_pixels(point, frame_shape))


def do_action(action, frame_shape):
    if action == WAIT:
        return
    if action == FORWARD:
        tap(TAP_POINT, frame_shape)
        return
    dx, dy = SWIPES[action]
    end = (TAP_POINT[0] + dx, TAP_POINT[1] + dy)
    run_adb("shell", "input", "touchscreen", "swipe", *to_pixels(TAP_POINT, frame_shape),
            *to_pixels(end, frame_shape), SWIPE_MS)
