"""See what the AI sees. It does not touch the game.

python -m src.run.test                                     (the emulator)
python -m src.run.test --image dataset/images/val/x.jpg    (a saved picture)
"""
import argparse
import cv2
import numpy as np
from src.agent.agent import DQNAgent
from src.capture.screen_capture import capture_frame
from src.control.safety import MOVES, SafetyCheck
from src.perception.detector import Detector
from src.perception.game_screen import find_replay_button, has_pause_button
from src.perception.state_extractor import StateExtractor, feet
from src.settings import ACTION_NAMES, CLASS_NAMES, HOPS_TO_SCREEN, PROJECT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", help="use a saved picture instead of the emulator")
    image = parser.parse_args().image
    frame = cv2.imread(image) if image else capture_frame()
    if frame is None:
        raise SystemExit(f"Cannot open {image}")

    detections = Detector().detect(frame)
    observation = StateExtractor().observe(detections, frame.shape, 0.0, np.zeros(2), False)
    risks = SafetyCheck().find_risks(observation, frame, 0.0, 0.5)
    screen = ("game over" if find_replay_button(frame) else
              "playing" if has_pause_button(frame) else "unknown")
    print(f"Screen: {screen} | objects: {len(detections)} | "
          f"player found: {observation.player is not None}")
    proposal = DQNAgent().act(observation.state, np.ones(5, dtype=bool))
    print(f"The agent wants: {ACTION_NAMES[proposal]}")

    for d in detections:
        x1, y1, x2, y2 = map(int, d["bbox"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 180, 255), 2)
        cv2.putText(frame, f"{CLASS_NAMES[d['class']]} {d['conf']:.2f}", (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 180, 255), 1)
    if observation.player:
        size = np.array([frame.shape[1], frame.shape[0]])
        for name, move, risk in zip(ACTION_NAMES, MOVES, risks):
            print(f"  {name:9} risk {risk:.2f}  {'DANGER' if risk >= 1 else 'ok'}")
            x, y = (feet(observation.player["bbox"]) + HOPS_TO_SCREEN @ move * size).astype(int)
            color = (0, 0, 255) if risk >= 1 else (0, 220, 0)
            cv2.circle(frame, (int(x), int(y)), 8, color, 2)
            cv2.putText(frame, name, (int(x) + 10, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    output = PROJECT / "output/test.jpg"
    output.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(output), frame)
    print(f"Picture saved: {output}")


if __name__ == "__main__":
    main()
