# Calibrating and training the v2 agent

The default controller now includes explicit traffic/terrain assistance and
readable end-of-game reports. Start with [the assisted testing guide](ASSISTED_PLAY.md)
before another long run. Use `--policy dqn` when measuring the neural network
alone; assisted results measure the combined controller.

## Preserved resources

Use the existing `models/crossy_yolo.pt` and `dataset/`. No additional labeled
images are required for the new logic. All original weights, archived source,
and the original project folder remain available. The new input representation
requires training a new DQN policy; the old three-input checkpoint cannot be
loaded into the 159-input v2 network.

The model now defaults to `models/crossy_ddqn_v2.pt`. Checkpoints include both
networks, optimizer, exploration step count, episode/segment count, random
generator state, training settings, observation schema, and compressed replay
transitions. Saving uses an
atomic replacement. A missing model causes evaluation to fail rather than
silently evaluate random weights. Legacy checkpoints and incompatible schemas
are rejected. The legacy `crossy_dqn3.pt` checkpoint is not included in the
cleaned repository, and the current agent will not overwrite it if present
locally.

## 1. Check the existing detector

From the project folder:

```powershell
python -m src.run.inspect --image dataset/images/train/100.jpg --display
python -m src.run.evaluate_detector --split val --output experiments/diagnostics/detector_validation.json
```

Both commands use existing images and the unchanged YOLO weights. The second
computes fixed-threshold precision/recall at IoU 0.5, not mAP. It writes no
dataset caches or labels. YOLO itself may initialize its normal local settings.
For a project-local cache in PowerShell:

```powershell
New-Item -ItemType Directory -Force .cache | Out-Null
$env:YOLO_CONFIG_DIR = Join-Path (Get-Location) '.cache'
```

The small existing validation set was used to check confidence thresholds:
car `0.30`, log `0.50`, and initial player acquisition `0.60`. Platform support
requires confidence `0.60` as well as geometric overlap. These are starting
settings tuned on only ten images, not an independent demonstration of improved
gameplay. The sweep is in `experiments/diagnostics/confidence_sweep.json`.
Some detections unmatched to labels may reflect incomplete annotations.

In these images the player was matched in all ten frames. The train-light and
lily-pad examples were missed. A missing warning light or platform detection
must therefore not be interpreted as evidence that a move is safe.

## 2. Configure and inspect the emulator

Start the classic world with the chicken in landscape orientation. Keep the
character and orientation fixed initially; other worlds change the appearance
of hazards. Run:

```powershell
adb devices -l
python -m src.run.check_connection
python -m src.run.inspect --frames 30 --display
```

Set `control.device_id` in `config/default.json` to the connected device. Use
`control.adb_path` if ADB is not on PATH. The inspection command is read-only:
it does not send taps or swipes. ESC closes the preview. Clicking a preview
prints normalized coordinates and does not tap the Android device.

Capture uses native ADB framebuffer reads. The current configuration uses
`screencap | gzip -1`, with PNG fallback; `control.capture_format="png"` forces
`adb exec-out screencap -p`. These are native device frames, so
input coordinates and pixels share the same dimensions. Desktop window position
and decoration offsets are no longer involved. Inputs use bounded ADB commands
whose return codes are checked; failed inputs abort instead of becoming fake
training transitions.

`check_connection` performs a real shell round trip and decodes three native
screenshots without loading YOLO or sending game inputs. A device listed by ADB
may still have a stale or offline transport. If the check fails, restart
LDPlayer and reconnect before training.

Screenshot reads get up to three attempts with a separate 15-second timeout
and a 0.5-second retry delay. Adjust `control.capture_timeout`,
`capture_attempts`, and `capture_retry_seconds` if necessary. Empty/invalid PNGs
are also retried. Movement commands are never retried automatically, because a
timed-out command may already have executed. Persistent capture failure stops
the run; missing frames are not converted into made-up training transitions.

Calibrate these settings:

| Setting | Meaning |
| --- | --- |
| `control.tap_point` | A clear area of the game used for a forward tap |
| `control.restart_point` | Legacy setting retained for old configurations; automatic replay now uses the visually detected button |
| `control.swipe_distance` | Swipe distance as a screen fraction |
| `control.swipe_duration_ms` | Duration recognized as a directional swipe |
| `control.input_mode` | `swipe` for normal Android touch controls; `keys` only if the emulator/game accepts D-pad key events |
| `control.step_seconds` | Minimum time between action submission and acquisition of the next observation |
| `perception.forward_vector` | Normalized screen displacement of one forward hop after camera correction |
| `perception.right_vector` | Normalized screen displacement of one right hop after camera correction |
| `perception.max_tracking_gap` | Largest frame-to-frame time gap for trusted motion matching |

The tap default approximates the old script's coordinates at its reference
resolution. **Its correctness must be checked in this installation.**
Replay uses the large gold button with a white right-pointing triangle on the
classic Android end screen. The button is rechecked in a fresh screenshot just
before tapping. It also confirms game over even if the chicken's dead body is
still detected. Two consecutive end-screen observations confirm death.

The reset loop requires both a detected player and the normal blue pause HUD
before it resumes. A character card or a dead body is not sufficient. It waits
through ads/unknown menus for up to `control.reset_recovery_timeout` (120 seconds
by default), printing a status message after the normal 12-second reset period.
It sends at most `reset_max_attempts` visually verified replay taps, separated
by `reset_retry_seconds`, and never falls back to the old hard-coded coordinate.
Time spent waiting is excluded from replay transitions.

Close persistent ads or purchase/menu overlays manually. Automatic ad dismissal
and purchases are not implemented. Training resumes when gameplay returns. If
the recovery deadline expires, it saves the last screen under
`experiments/diagnostics/reset_failure_*.png` and stops with a useful error; the
training checkpoint is preserved. UI recognition is tailored to the classic
Android landscape controls and may need adaptation for other modes or versions.

## 3. Measure hops before training

On a clear grass area, this explicit command sends exactly one forward input:

```powershell
python -m src.run.inspect --probe-action forward --display
```

It captures before and after the action, reports camera-corrected displacement,
and draws the configured forward (magenta) and right (cyan) vectors. Repeat with
`--probe-action right` on a safe grass tile. Update the corresponding vectors
in `config/default.json`. Perform calibration away from moving logs, since a
log adds its own motion. Reposition manually between probes as needed.

`camera_motion_known` must often be true on normal gameplay frames for reliable
movement verification. Optical flow rejects sparse, inconsistent, or old tracks;
it deliberately reports unknown instead of assuming the camera is stationary.
If movement stays unknown, inspect the capture interval, background texture,
object masks, and `max_tracking_gap`. Raising that gap blindly can accept
incorrect matches. Inference and capture latency must be measured on the actual
computer, including between-step training work.

No forward progress is rewarded when movement is unknown. The agent also does
not call an uncertain action a collision with a wall. Low motion reliability
should be fixed before a long run, because it deprives learning of useful signals.

## 4. Reward and state behavior

Action IDs are `0=forward`, `1=backward`, `2=left`, `3=right`, `4=wait`.

The default observation has 159 features: 11 player/context values, four slots
per object class with nine values each, and four blocked-direction values.
Slots represent cars, logs, lily pads, and warning lights. Presence flags
distinguish an empty slot from an object at zero distance. Positions and extents
are normalized to the image. Signed velocities use consecutive, matched
detections after subtracting estimated camera translation. Unknown velocity has
its own flag. A short-lived rail-warning history is context, not a train-clear
timer or a guarantee of safety.

Player acquisition is confidence-based, with weaker nearby detections allowed
to maintain continuity. The player is selected before relative geometry is
computed. Invalid boxes and nonfinite observations are rejected. Log/lily
support checks use horizontal overlap and the estimated player foot point,
not vertical distance alone. Visual boxes are still imperfect physical surfaces.

For movement, the player's displacement is corrected for camera translation
and, where matchable, supporting-log motion. Displacement is resolved onto the
configured right/forward axes. A plausible successful directional hop advances
an estimated grid position. Reward goes only to a new verified maximum row;
backtracking then returning does not earn another progress reward. Unobserved
backward moves are conservatively accounted for to prevent reward farming.
This row count is a proxy, not score OCR, and can underestimate or misclassify
progress if camera compensation, hop geometry, or player boxes are inaccurate.

Default reward components:

- `+1` per newly verified maximum row.
- `-10` for a debounced player-missing death inference.
- `-0.15` per verified blocked attempt, increasing for repeats to a bounded cap.
- A small, capped, time-based survival reward while the player is visible and
  has recently progressed.
- A time-based stagnation penalty after three seconds without verified progress.

There is no coin reward or automatic backward-action penalty. Brief waits and
retreats can be useful. Two verified blocked attempts temporarily mask that
direction for three steps. A successful escape clears the local blocked history;
cooldowns expire, so a direction is never permanently forbidden. These masks
are used both when acting and when selecting Double DQN bootstrap actions.
The replay buffer records the action actually executed.

When the end screen is recognized, the reason is `game_over_screen` and
`death_inferred` is false. Otherwise four missed player frames and at least
1.2 seconds of continuous absence are
required for the default death inference. Reappearance clears the missing
history. The environment polls without sending another input during a dropout.
It returns the outcome in the same action transition, assigning a confirmed
death penalty to the preceding decision. A recovered dropout is treated as
uncertain movement, so it cannot invent progress or a blocked-move penalty.
Persistent disappearance
can still be an overlay or detector failure; a stationary detected dead sprite
may not be recognized as dead. These are known limitations of the existing
perception model. The explicit end-screen check addresses detected dead bodies
once the replay menu appears, but not every possible overlay or death animation.

Time, step, and no-progress limits are truncations, not death penalties. They
retain the final observation for bootstrapping. Because a live Android game has
not actually restarted at a truncation, the next segment continues without a
restart tap, preserving maximum-row and backtracking history. Only an episode
ending with a game-over screen or death inference enters the restart path. Logs distinguish segments from
completed games.

## 5. Train, resume, and evaluate

### Repairing the forward-only checkpoint

The checkpoint with 495 learning updates had all 258 saved deaths assigned to
forced waits after the player vanished. Forward actions never received a
terminal penalty. The corrected environment keeps that observation interval
inside the preceding action. Training automatically repairs chronological
legacy replay once, folding missing-player waits into the preceding visible
decision. It preserves weights, optimizer state, and action counters, and
records `credit_fix_updates` separately. These updates are needed to change
the policy; correcting replay alone does not change predictions.

The original 495-update checkpoint was backed up locally at
`models/archive/crossy_ddqn_v2_before_terminal_credit_fix.pt`. The archive is
excluded from the cleaned repository; this note records the earlier local
recovery process.
The repair recovered 1,984 decision transitions from 2,950 old frame
transitions, folding 966 forced waits, including all 258 deaths and 216
recovered visibility gaps. No labeled data or YOLO weights were changed.

To refine a **new candidate** from saved experience without emulator inputs:

```powershell
python -m src.agent.refine_replay --updates 300 --output models/my_credit_candidate.pt
```

The output must be a new filename. Existing source weights remain unchanged.
This reuses old RL experience; it does not collect more observations or prove
better gameplay. Its reports are in `experiments/rl/offline_credit_fix_*/`.
Raw action preferences in those reports are measured on training replay.
Further repeated updates can overfit it, so validate using several live games.

Two experimental candidates were generated during diagnosis:
`models/crossy_ddqn_credit_fixed.pt` (300 additional updates) and
`models/crossy_ddqn_credit_refined.pt` (2,300 additional updates in total).
On the 1,984 saved visible states, greedy forward preferences changed from
1,983 before repair training to 1,981 and then 1,915 respectively.
That is still a strong forward bias. Neither candidate has demonstrated better
live survival, and neither replaced `models/crossy_ddqn_v2.pt`.
Do not interpret their higher update counters as successful gameplay training.

After stopping evaluation, a short corrected-feedback run can resume the
original checkpoint:

```powershell
python -m src.agent.train_rl --episodes 50
```

Confirm that startup prints the replay-repair statistics and that subsequent
records show `credit_fix_updates`. After this bounded run, evaluate several
games and compare action counts and survival. If it still walks straight into
hazards, investigate perception and reward behavior before another long run.

The DQN's 159 inputs still have no explicit terrain segmentation. The assisted
controller separately checks classic-world color evidence for water/grass/road
and predicted vehicle/platform motion. Unknown colors remain unknown. These
checks preserve the existing network schema and weights; they do not mean the
network has learned terrain perception. Trees are still not explicitly mapped.

First do a short supervised run:

```powershell
python -m src.agent.train_rl --episodes 5
```

Check the screen and the reported `movement_known_fraction`, failed moves,
reward components (available from the environment API), and reset behavior.
Then extend training:

```powershell
python -m src.agent.train_rl --episodes 1000
```

The online network selects the next action; the independent target network
evaluates that action. Target parameters move toward online parameters with
`target_tau=0.005`. Replay uses batched Huber loss and gradient clipping. Training
starts after 1,000 transitions and occurs every four environment steps.
Exploration decreases over 20,000 environment steps rather than every replay
call. These settings are configurable starting points, not an optimal schedule.

The same command resumes the v2 checkpoint. New checkpoints include replay as
compressed NumPy arrays with pickle disabled, inside the same atomic model file.
All states, rewards, actions, terminal flags, and next-action masks are validated
before use. Partially filled replay continues filling; a full warm-up buffer
resumes updates immediately. Evaluation skips replay decompression entirely.

Older v2 files without replay still load their weights and optimizer, but need
a refill because the old transitions were not saved. The startup log and model
status show this explicitly. Architecture,
observation names, and training hyperparameters must match the saved checkpoint.
Perception/reward settings are recorded in each run's `config.json`; if their
meaning changes, choose a new model path instead of mixing incompatible training.

```powershell
python -m src.agent.train_rl --model models/another_experiment.pt --episodes 1000
python -m src.run.play_ai --model models/crossy_ddqn_v2.pt --episodes 20
```

Evaluation sets exploration to zero, performs no replay updates, and never
writes the policy checkpoint. The default `--policy assisted` checks the DQN
proposal before executing it. Use `--policy dqn` for unassisted greedy actions.
Calling `model.eval()` alone would not disable
epsilon-greedy exploration, so the action selector explicitly receives
`explore=False`.

Checkpoints with zero learning updates are rejected before the emulator is
opened. Such a network still has its initial weights and can repeatedly prefer
one direction; collecting fewer than the replay warm-up transitions has not
trained it yet.

Training autosaves the latest checkpoint every ten segments by default, plus
on interruption/errors if transitions were collected. `--save-every 1` restores
per-segment autosaving if desired. Less frequent writes reduce checkpoint pauses
now that compressed replay is included. Each run also keeps a best checkpoint, ranked by
verified forward extent and survival, not the shaped training return.

## Metrics and interpretation

With fewer than 100 learning updates, evaluation prints an early-checkpoint
warning rather than implying that the policy is trained. Even more updates do
not guarantee a useful policy. Summaries now include total action counts and
the dominant-direction fraction; an extreme preference is reported explicitly.

Runs write `config.json`, `episodes.jsonl`, and `summary.json` under a unique
`experiments/rl/` directory. Records include action counts, movement reliability,
visibility rate, latency, loss, blocked moves, survival, inferred deaths,
truncation reasons, estimated rows, and whether the segment continues a game.
Readable reports are printed and saved as `games.txt`; `decisions.jsonl`
records proposals, executed actions, intervention reasons and per-action risks.
`session.json` records the controller mode. Before/end screenshots are bounded
to the first five deaths per run and are never added to the labeled dataset.
Summaries aggregate completed games separately from artificial segment limits.
The game layout is not seeded through ADB, so multiple games are required for
a comparison. Prefer median and average progress and survival to a single best
run. Inferred death can contaminate those metrics; visually validate it first.

The repository tests run without YOLO or the emulator:

```powershell
python -m unittest discover -s tests -v
```

Initial implementation used offline checks because no emulator was connected.
The reset update was subsequently tested on the connected emulator: after a
manual ad dismissal, it detected replay, started a round, and reacquired both
the player and gameplay HUD. The recovery check completed in about 89 seconds,
including the ad wait. Details are in
`experiments/diagnostics/live_reset_check.json`.

This verifies reset recovery, not improved policy performance. A meaningful
gameplay benchmark still requires training and evaluation over multiple games.
