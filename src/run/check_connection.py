"""Read-only transport and screenshot checks; no game inputs or model loads."""
import argparse
import sys
import time
from src.config import load_config
from src.control.adb_control import ADBClient, ADBError
from src.capture.screen_capture import ScreenCapture, ScreenshotCaptureError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/default.json")
    parser.add_argument("--frames", type=int, default=3)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("frames must be positive")
    config = load_config(args.config)
    client = ADBClient(config.control)
    capture = ScreenCapture(client, status_callback=lambda message: print(message, flush=True))
    try:
        print(f"Checking {config.control.device_id} ...", flush=True)
        response = client.run("shell", "echo", "connection-ok").decode(errors="replace").strip()
        if response != "connection-ok":
            raise ADBError(f"Unexpected device response: {response!r}")
        print("Device commands respond.", flush=True)
        for index in range(args.frames):
            started = time.monotonic()
            frame = capture.capture()
            print(f"Screenshot {index+1}/{args.frames}: {frame.shape[1]}x{frame.shape[0]} in {time.monotonic()-started:.2f}s", flush=True)
        print("Connection check passed. You can start training.", flush=True)
        return 0
    except (ADBError, ScreenshotCaptureError) as exc:
        print(f"Connection check failed: {exc}", file=sys.stderr, flush=True)
        print("Restart LDPlayer, reopen the game, check the device ID, and rerun this check before training.", file=sys.stderr)
        return 2
    finally:
        capture.close()
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
