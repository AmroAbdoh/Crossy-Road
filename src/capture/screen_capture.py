"""Capture the Android framebuffer; viewport coordinates match ADB input."""
import cv2
import numpy as np
import logging
import time
import gzip
import io
import struct
import zlib
from src.config import ControlConfig
from src.control.adb_control import ADBCommandError, ADBTimeoutError


class ScreenshotCaptureError(RuntimeError):
    pass


def decode_gzip_frame(raw):
    """Android screencap raw header (12/16 bytes), then tightly packed pixels.

    AOSP source: frameworks/base/cmds/screencap/screencap.cpp. Native shape
    and colors are preserved, including old headers without a dataspace word.
    """
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
            data=stream.read(64*1024*1024+1)
    except (OSError,EOFError,zlib.error) as exc:
        raise ValueError("Invalid gzip framebuffer") from exc
    if len(data)<12 or len(data)>64*1024*1024:
        raise ValueError("Invalid framebuffer size")
    width,height,format_id=struct.unpack_from("<3I",data)
    channels={1:4,2:4,3:3,4:2,5:4}.get(format_id)
    if not channels or not 1<=width<=8192 or not 1<=height<=8192:
        raise ValueError("Unsupported framebuffer format or dimensions")
    header=len(data)-width*height*channels
    if header not in (12,16):
        raise ValueError("Truncated or padded framebuffer")
    pixels=np.frombuffer(data,dtype=np.uint8,offset=header).reshape(height,width,channels)
    conversion={1:cv2.COLOR_RGBA2BGR,2:cv2.COLOR_RGBA2BGR,3:cv2.COLOR_RGB2BGR,
                4:cv2.COLOR_BGR5652BGR,5:cv2.COLOR_BGRA2BGR}[format_id]
    return cv2.cvtColor(pixels,conversion)


class ScreenCapture:
    def __init__(self, client, *, config=None, sleeper=None, status_callback=None):
        self.client = client
        self.config = config or getattr(client, "config", None) or ControlConfig()
        self.sleep = sleeper or time.sleep
        self.status_callback = status_callback
        self.png_fallback = False

    def _png(self):
        raw=self.client.run("exec-out","screencap","-p",timeout=self.config.capture_timeout)
        frame=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR) if raw else None
        if frame is None or frame.size==0:
            raise ValueError("ADB returned an empty or invalid PNG screenshot")
        return frame

    def capture(self):
        for attempt in range(1, self.config.capture_attempts+1):
            try:
                # Screenshots are read-only and safe to retry. Movement commands
                # remain single-attempt because their execution may be ambiguous.
                if self.config.capture_format=="gzip" and not self.png_fallback:
                    # Constant read-only device pipeline; no interpolated shell
                    # text, touch commands, files, uploads, or resolution changes.
                    raw=self.client.run("exec-out","screencap | gzip -1",timeout=self.config.capture_timeout)
                    try:
                        return decode_gzip_frame(raw)
                    except (ValueError,cv2.error):
                        self.png_fallback=True
                        message="[capture] Compressed framebuffer unavailable; falling back to native PNG screenshots."
                        if self.status_callback:self.status_callback(message)
                        else:logging.getLogger(__name__).warning(message)
                return self._png()
            except (ADBTimeoutError, ADBCommandError, ValueError, cv2.error) as exc:
                if attempt == self.config.capture_attempts:
                    raise ScreenshotCaptureError(
                        f"Screenshot capture failed after {attempt} attempts: {exc}. "
                        "Restart LDPlayer and verify the device responds with "
                        f"'adb -s {self.config.device_id} shell echo connection-ok'. "
                        "A device listed by ADB can still have a stalled connection."
                    ) from exc
                message = f"[capture] Screenshot attempt {attempt}/{self.config.capture_attempts} failed; retrying in {self.config.capture_retry_seconds:g}s: {exc}"
                if self.status_callback is not None:
                    self.status_callback(message)
                else:
                    logging.getLogger(__name__).warning(message)
                self.sleep(self.config.capture_retry_seconds)

    def close(self):
        pass


def capture_frame():
    """Convenience for interactive use; importing this module has no side effects."""
    from src.control.adb_control import ADBClient
    return ScreenCapture(ADBClient()).capture()
