# Crossy Road AI Agent

A survival-focused Crossy Road agent using the existing YOLO detector and a new
Double DQN policy. The original dataset and model weights are preserved.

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

The new agent saves to `models/crossy_ddqn_v2.pt`. The original three-feature
agent stays at `models/crossy_dqn3.pt`; its weights are incompatible with the
new observations and are never overwritten by the v2 agent.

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

The unchanged detector was also checked on the 10 existing validation images.
These images are a small calibration set, not proof of general detection quality
or improved gameplay. Train-light and lily-pad detection remain weak. Trees,
boulders, terrain, and trains are not explicit classes in the existing model.

The end-screen UI confirms game over; prolonged player disappearance is also
debounced as a fallback death inference. Progress is
estimated from camera-corrected movement; it is not OCR of the game's score.
Actual survival and score improvements need live calibration, training, and
measurement. No trained v2 policy is bundled.

## Reference

- [Calibration, training, metrics, and known limitations](docs/TRAINING.md)
- [Gameplay research](docs/GAMEPLAY_RESEARCH.md)
- [Project folders and archived experiments](docs/PROJECT_STRUCTURE.md)
- [Original file migration manifest](docs/migration-manifest.json)

The migration manifest records the earlier consolidation. Current `src/` code
has since been improved; the dataset, original checkpoints, archived scripts,
and original project folder remain preserved.
