# Crossy Road AI Agent

A survival-focused Crossy Road agent using the included YOLO detector and a
Double DQN policy. Generated training runs and legacy files stay local and are
excluded from Git.

The v2 code fixes player/death class IDs, makes observations independent of
YOLO result order, checks movement before rewarding progress, detects repeated
blocked actions, and separates training from evaluation.

Reset now recognizes the classic Android replay button, handles visible dead
bodies using the end-screen UI, and waits through ads/menus for up to 120 seconds.
Close persistent ads manually; the routine resumes when gameplay is ready.

## Start here

Follow [the step-by-step training plan](TRAINING_PLAN.md) for session lengths,
commands, checkpoints, evaluations, and troubleshooting.

Run commands from this folder using Python 3.10 or newer:

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Inspect an existing screenshot without controlling the game:

```powershell
python -m src.run.inspect --image dataset/images/train/100.jpg --display
```

Train the detector from the labeled 80/10/10 dataset split:

```powershell
python scripts/train_detector.py --epochs 50 --batch 16
```

The dataset has 112 training, 14 validation, and 14 test screenshots. The test
split should be used for final evaluation after model selection.

With LDPlayer running, check the device and inspect native Android frames:

```powershell
adb devices -l
python -m src.run.check_connection
python -m src.run.inspect --frames 20 --display
```

**Before training, calibrate the device ID, touch points, hop vectors, and
observation timing in [config/default.json](config/default.json).** The default
hop vectors are estimates, not measurements of your emulator. Follow the
[calibration and training guide](docs/TRAINING.md).

Train a new checkpoint, then evaluate it without random actions:

```powershell
python -m src.agent.train_rl --episodes 1000
python -m src.run.play_ai --episodes 20
```

The new agent saves to `models/crossy_ddqn_v2.pt`. That trained checkpoint is
generated locally and is not included in Git; train the agent before running
policy evaluation on a fresh checkout.

## What changed

The current default is assisted play: the DQN proposes moves and explicit
traffic/terrain checks can wait or escape. Start with
[the testing/report guide](docs/ASSISTED_PLAY.md). Use `--policy dqn` to measure
the learned network alone; assistance does not demonstrate learned intelligence.

- 159 default observation features: player position/confidence, nearby car/log/
  lily-pad/warning-light geometry, tracked object velocity, recent rail warning,
  visibility flags, stagnation time, and blocked-direction history.
- Progress rewards require an observed hop beyond the previously verified
  maximum row. Forward attempts, camera scrolling, and log drift do not earn
  progress by themselves.
- Repeated blocked moves incur penalties and temporarily disable that direction.
  Short waits and tactical retreats remain available.
- Double DQN with a frozen target network, soft target updates, Huber loss,
  gradient clipping, replay warm-up, and gradual step-based exploration.
- Native ADB screenshots and acknowledged, timed inputs replace desktop capture
  offsets and unacknowledged background-shell commands.
- Traffic prediction, classic-world water/platform checks, calibrated hop
  distances, fast wait polling, and compressed native capture with PNG fallback.
- Readable reports after deaths, including proposals versus executed actions,
  intervention reasons, timing, reward components and learning progress.
- Versioned atomic checkpoints including compressed replay memory, and JSON
  episode/segment metrics with action-bias diagnostics.
- Missing-player checks stay inside the preceding action, so confirmed deaths
  penalize that decision. Legacy forced-wait replay is repaired once when
  training resumes; existing weights and labeled data are preserved.

## Validation and limits

The offline behavioral tests cover rewards, state extraction, motion estimation,
blocked actions, terminal transitions, Double DQN targets, checkpoint handling,
and the complete training/evaluation runner using a simulated environment.

The detector was checked on 10 images from the earlier validation split before
the dataset was reshuffled. The current validation and test splits each contain
14 images, so their metrics remain preliminary. Train-light and lily-pad
detection remain weak. Trees, boulders, terrain, and trains are not explicit
classes in the detector.

The end-screen UI confirms game over; prolonged player disappearance is also
debounced as a fallback death inference. Progress is
estimated from camera-corrected movement; it is not OCR of the game's score.
Actual survival and score improvements need live calibration, training, and
measurement. No trained v2 policy is bundled.

## Reference

- [Calibration, training, metrics, and known limitations](docs/TRAINING.md)
- [Gameplay research](docs/GAMEPLAY_RESEARCH.md)
- [Project structure](docs/PROJECT_STRUCTURE.md)
- [Dataset split details](docs/DATASET_SPLIT.md)
- [Phase 1 dataset report](docs/reports/Phase_1_Dataset_Analysis_Amro_Abdo.pdf)
