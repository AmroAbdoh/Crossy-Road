"""Inspect existing images or live frames; no controls unless --probe-action is explicit."""
import argparse
import json
import time
import cv2
import numpy as np
from src.config import ACTION_NAMES, load_config, project_path
from src.perception.state_extractor import StateExtractor, foot
from src.perception.motion import CameraMotion
from src.perception.game_ui import inspect_game_ui


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/default.json")
    parser.add_argument("--image", help="Existing screenshot, relative to project root")
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--output", help="Optional annotated PNG; no new training data is collected")
    parser.add_argument("--probe-action", choices=ACTION_NAMES[:4], help="Explicitly send ONE live hop and measure it")
    args = parser.parse_args()
    if args.frames < 1 or (args.image and args.probe_action):
        parser.error("frames must be positive; probe-action requires live capture")
    config = load_config(args.config)
    from src.runtime import configure_runtime
    from src.control.hazard_planner import HazardPlanner
    configure_runtime(config)
    planner=HazardPlanner(config)
    from src.perception.detector import Detector
    detector = Detector(config=config.perception)
    extractor = StateExtractor(config.perception)
    motion = CameraMotion(config.perception.min_motion_tracks, config.perception.max_tracking_gap)
    capture = controller = None
    if not args.image:
        from src.control.adb_control import ADBClient, ADBController
        from src.capture.screen_capture import ScreenCapture
        client = ADBClient(config.control)
        capture, controller = ScreenCapture(client), ADBController(client, config.control)
    previous = None
    try:
        count = max(args.frames, 2 if args.probe_action else 1)
        for index in range(count):
            if args.image:
                frame = cv2.imread(str(project_path(args.image)))
                if frame is None:
                    raise FileNotFoundError(args.image)
            else:
                frame = capture.capture()
                controller.set_frame_shape(frame.shape)
            now = time.monotonic()
            detections = detector.detect(frame)
            ui = inspect_game_ui(frame)
            shift, known = motion.estimate(frame, detections, now)
            observation = extractor.observe(detections, frame.shape, now, shift, known)
            hazards=planner.assess(observation,frame,age_seconds=time.monotonic()-now)
            report = {"frame": index, "shape": list(frame.shape), "state_size": extractor.state_size,
                      "player_visible": observation.player is not None,
                      "player": observation.player, "on_log": observation.on_log, "on_lily": observation.on_lily,
                      "gameplay_hud": ui.playing, "game_over_screen": ui.game_over,
                      "replay_button": ui.restart_point,
                      "camera_motion_known": known, "camera_shift_pixels": shift.tolist(),
                      "detections_by_class": {str(cls): sum(d["class"]==cls for d in detections) for cls in range(5)}}
            report["hazards"]=hazards.to_dict()
            if previous and previous.player and observation.player and known:
                scale = np.array((frame.shape[1],frame.shape[0]))
                delta = (foot(observation.player["bbox"], config.perception.player_foot_fraction)
                         -foot(previous.player["bbox"], config.perception.player_foot_fraction)-shift)/scale
                report["camera_corrected_displacement"] = delta.tolist()
                report["calibration_note"] = "Subtract platform drift separately; use a clear grass hop to calibrate hop vectors."
            print(json.dumps(report), flush=True)
            annotated = frame.copy()
            for d in detections:
                x1,y1,x2,y2 = map(int,d["bbox"])
                color = (0,255,0) if d["class"]==2 else (0,180,255)
                cv2.rectangle(annotated,(x1,y1),(x2,y2),color,2)
                cv2.putText(annotated,f'{detector.model.names[d["class"]]} {d["conf"]:.2f}',
                            (x1,max(15,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,0.5,color,1)
            if observation.player:
                anchor = foot(observation.player["bbox"],config.perception.player_foot_fraction)
                for vector,color in [(config.perception.forward_vector,(255,0,255)),(config.perception.right_vector,(255,255,0))]:
                    end = anchor+np.array(vector)*np.array((frame.shape[1],frame.shape[0]))
                    cv2.arrowedLine(annotated,tuple(anchor.astype(int)),tuple(end.astype(int)),color,2)
                for name,risk in zip(ACTION_NAMES,hazards.actions):
                    if "destination" not in risk:continue
                    point=tuple(np.rint(np.array(risk["destination"])*np.array((frame.shape[1],frame.shape[0]))).astype(int))
                    color=(0,0,255) if risk["risk"]>=1 else (0,200,255) if risk["terrain"]=="unknown" else (0,220,0)
                    cv2.circle(annotated,point,8,color,2)
                    cv2.putText(annotated,f'{name}: {risk["terrain"]} {risk["risk"]:.1f}',
                                (point[0]+10,point[1]),cv2.FONT_HERSHEY_SIMPLEX,0.42,color,1)
            if args.output:
                output=project_path(args.output)
                output.parent.mkdir(parents=True,exist_ok=True)
                if not cv2.imwrite(str(output),annotated):
                    raise RuntimeError(f"Could not write {output}")
            if args.display:
                cv2.imshow("Crossy Road inspection",annotated)
                def mouse(event,x,y,flags,param):
                    if event==cv2.EVENT_LBUTTONDOWN:
                        print(f"Normalized point: ({x/frame.shape[1]:.4f}, {y/frame.shape[0]:.4f})",flush=True)
                cv2.setMouseCallback("Crossy Road inspection",mouse)
                if cv2.waitKey(0 if args.image else 1)&0xFF==27:
                    break
            previous=observation
            if args.probe_action and index==0:
                controller.perform(ACTION_NAMES.index(args.probe_action))
            if not args.image:
                time.sleep(max(0.5,config.control.step_seconds) if args.probe_action and index==0 else config.control.step_seconds)
    finally:
        if capture is not None:
            capture.close()
            controller.close()
        if args.display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
