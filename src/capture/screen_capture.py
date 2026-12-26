"""Take a screenshot of the emulator."""
import gzip
import struct
import time
import cv2
import numpy as np
from src.control.adb_control import run_adb

use_fast_mode = True


def decode_raw(data):
    """Fast mode: Android sends a small header (width, height, format), then the RGBA pixels."""
    data = gzip.decompress(data)
    width, height, pixel_format = struct.unpack_from("<3I", data)
    header = len(data) - width * height * 4
    if pixel_format not in (1, 2) or header not in (12, 16):
        raise ValueError("Unknown screenshot format")
    pixels = np.frombuffer(data, np.uint8, offset=header).reshape(height, width, 4)
    return cv2.cvtColor(pixels, cv2.COLOR_RGBA2BGR)


def take_screenshot():
    global use_fast_mode
    if use_fast_mode:
        data = run_adb("exec-out", "screencap | gzip -1", timeout=15)
        try:
            return decode_raw(data)
        except (OSError, EOFError, ValueError, struct.error):
            print("Fast screenshots do not work here, using PNG instead.")
            use_fast_mode = False
    data = run_adb("exec-out", "screencap", "-p", timeout=15)
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if frame is None:
        raise RuntimeError("The emulator sent an empty screenshot.")
    return frame


def capture_frame(attempts=3):
    """A screenshot sometimes fails, so try a few times."""
    for attempt in range(1, attempts + 1):
        try:
            return take_screenshot()
        except RuntimeError as error:
            if attempt == attempts:
                raise SystemExit(f"No screenshot: {error}\nOpen LDPlayer and check 'adb devices'.")
            print(f"Screenshot failed, trying again: {error}")
            time.sleep(0.5)
