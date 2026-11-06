"""ADB commands use argument lists, acknowledgements, and bounded timeouts."""
import subprocess
from src.config import ControlConfig


class ADBError(RuntimeError):
    """A failed or unresponsive device transport."""


class ADBTimeoutError(ADBError):
    pass


class ADBCommandError(ADBError):
    pass


class ADBClient:
    def __init__(self, config=None, runner=None):
        self.config = config or ControlConfig()
        self.runner = runner or subprocess.run

    def run(self, *arguments, timeout=None):
        command = [self.config.adb_path, "-s", self.config.device_id, *map(str, arguments)]
        limit = self.config.command_timeout if timeout is None else timeout
        try:
            result = self.runner(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 timeout=limit, check=False)
        except FileNotFoundError as exc:
            raise ADBError("ADB was not found. Set control.adb_path in the configuration.") from exc
        except subprocess.TimeoutExpired as exc:
            raise ADBTimeoutError(f"ADB timed out after {limit:g}s for {self.config.device_id}. The emulator connection may be stalled.") from exc
        if result.returncode:
            message = result.stderr.decode(errors="replace") if isinstance(result.stderr, bytes) else result.stderr
            raise ADBCommandError(f"ADB failed for {self.config.device_id}: {message.strip()}")
        return result.stdout

    def close(self):
        pass


class ADBController:
    def __init__(self, client, config=None):
        self.client = client
        self.config = config or client.config
        self.size = None

    def set_frame_shape(self, shape):
        self.size = (int(shape[1]), int(shape[0]))

    def _point(self, normalized):
        if self.size is None:
            raise RuntimeError("Capture a native ADB frame before sending input")
        w, h = self.size
        return (max(0, min(w-1, round(normalized[0]*w))),
                max(0, min(h-1, round(normalized[1]*h))))

    def tap(self, normalized):
        self.client.run("shell", "input", "tap", *self._point(normalized))

    def restart(self, point):
        """Tap a replay control identified in the current frame, never a guess."""
        self.tap(point)

    def perform(self, action):
        if action not in range(5):
            raise ValueError("Action must be 0..4")
        if action == 4:
            return
        if self.config.input_mode == "keys":
            self.client.run("shell", "input", "keyevent", (19, 20, 21, 22)[action])
            return
        if action == 0:
            self.tap(self.config.tap_point)
            return
        start = self.config.tap_point
        d = self.config.swipe_distance
        offsets = {1: (0, d), 2: (-d, 0), 3: (d, 0)}
        dx, dy = offsets[action]
        end = (max(0.01, min(0.99, start[0]+dx)), max(0.01, min(0.99, start[1]+dy)))
        self.client.run("shell", "input", "touchscreen", "swipe", *self._point(start),
                        *self._point(end), self.config.swipe_duration_ms)

    def close(self):
        self.client.close()
