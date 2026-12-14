# Project Structure

The repository contains the runnable agent, its detector dataset, the current
detector weights, and the project reports. Generated runs and historical
intermediates remain on the developer's computer and are ignored by Git.

```text
Crossy Road Project/
├── src/                         Application code
│   ├── agent/                   Double DQN agent and replay memory
│   ├── capture/                 Android screen capture
│   ├── control/                 ADB controls and hazard planning
│   ├── environment/             Game state and rewards
│   ├── perception/              YOLO detection and state extraction
│   └── run/                     Train, play, inspect, and evaluate commands
├── dataset/
│   ├── images/{train,val,test}/ Labeled screenshots by split
│   ├── labels/{train,val,test}/ YOLO bounding-box annotations
│   └── split_manifest.json      Seed and image-to-split assignments
├── models/
│   ├── crossy_yolo.pt           Detector used by the application
│   └── pretrained/yolov8n.pt    Starting weights for detector training
├── scripts/
│   └── train_detector.py        Detector training entry point
├── config/default.json          Emulator, perception, and agent settings
├── data.yaml                    Dataset paths and class names
├── docs/                        Guides, research, and reports
├── tests/                       Offline behavior tests
├── ReadMe.md                    Project overview and quick start
├── TRAINING_PLAN.md             Step-by-step RL training plan
└── requirements.txt             Python dependencies
```

## Local-only files

`.gitignore` excludes generated `experiments/` and `output/` files, unlabeled
images and auto-label previews, the downloaded dataset archive, archived model
checkpoints, original legacy scripts, and the old file migration manifest.
Those files are preserved in the local working folder but are not needed to run
the current application. Only the labeled 112/14/14 image and label split is
included in the project dataset.

The legacy `models/crossy_dqn3.pt` checkpoint is not included: the current
Double DQN uses the separate `models/crossy_ddqn_v2.pt` path and requires that
agent to be trained locally. The current detector and pretrained YOLO weights
are included.
