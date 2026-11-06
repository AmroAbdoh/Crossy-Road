"""Measure real capture/detection speed without sending any game inputs."""
import argparse
from dataclasses import replace
import json
import statistics
import time
from src.config import load_config,project_path
from src.runtime import configure_runtime


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="config/default.json")
    parser.add_argument("--frames",type=int,default=6)
    parser.add_argument("--compare-capture",action="store_true",help="Compare native PNG and compressed framebuffer capture")
    parser.add_argument("--output",help="Optional JSON diagnostic report")
    args=parser.parse_args()
    if not 2<=args.frames<=100:parser.error("frames must be from 2 to 100")
    config=load_config(args.config)
    configure_runtime(config)
    from src.control.adb_control import ADBClient
    from src.capture.screen_capture import ScreenCapture
    from src.perception.detector import Detector
    client=ADBClient(config.control)
    detector=Detector(config=config.perception)
    modes=("png","gzip") if args.compare_capture else (config.control.capture_format,)
    report={"cpu_threads":config.runtime.cpu_threads,"modes":{},"note":"Read-only capture/detection measurements. No gameplay inputs or performance claims."}
    for mode in modes:
        capture=ScreenCapture(client,config=replace(config.control,capture_format=mode))
        capture_times,detect_times=[],[]
        try:
            # Initial model/backend setup is excluded; steady-state latency
            # still varies with scene complexity and competing CPU load.
            detector.detect(capture.capture())
            for index in range(args.frames):
                started=time.perf_counter(); frame=capture.capture(); captured=time.perf_counter()
                detector.detect(frame); detected=time.perf_counter()
                capture_times.append(captured-started);detect_times.append(detected-captured)
                print(f"{mode} {index+1}/{args.frames}: capture {(captured-started)*1000:.0f} ms | detection {(detected-captured)*1000:.0f} ms",flush=True)
            report["modes"][mode]={"capture_median_ms":statistics.median(capture_times)*1000,
                                  "detection_median_ms":statistics.median(detect_times)*1000,
                                  "png_fallback":capture.png_fallback,"native_shape":list(frame.shape)}
        finally:capture.close()
    print(json.dumps(report,indent=2))
    if args.output:
        output=project_path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":main()
