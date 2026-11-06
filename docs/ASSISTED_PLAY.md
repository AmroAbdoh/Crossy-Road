# Test before another long training run

Stop an existing run with **Ctrl+C once**, then wait for it to finish. Run only
one controller at a time. Use the classic chicken/world in landscape orientation.

```powershell
python -m src.run.play_ai --episodes 10
```

No extra training is required to try the new assistance. It reuses your existing
YOLO weights and DQN checkpoint. Evaluation changes neither weights nor replay.
Press **Ctrl+C** to stop evaluation early.

## What makes the decisions

The default is now **assisted** gameplay. The DQN proposes an action; explicit
rules check the detected scene before executing it:

- Predict car crossings during the hop and at its destination. Account for
  image age, input latency and the measured observation-loop delay.
- Wait on an unthreatened tile when traffic blocks the route. Accept a forward
  proposal again when the route passes the checks.
- Try an escape when waiting itself is threatened.
- Use classic-world color evidence for water, grass, road, or unknown terrain.
  Exclude detected sprites from color sampling.
- Reject water without a detected landing platform. Avoid entering a road when
  its forward exit is unsupported water. Try an available sidestep after a short
  river wait instead of waiting indefinitely.
- Respect blocked-direction masks and detected active rail warnings.

Assisted survival measures the combined controller; it does not show that the
DQN learned these rules. To measure the neural network alone:

```powershell
python -m src.run.play_ai --episodes 10 --policy dqn
```

Compare runs using the same controller mode, world and calibration. Unknown
terrain stays unknown. Trees, boulders, trains, occlusion and missed platforms
remain limitations of the original detector. Rail protection applies only to
warnings actually detected. If all actions have detected risk, the controller
reports a **least-risk fallback**, rather than calling that action safe.

## Reading the report after a death

The terminal shows a readable block after every death or segment limit:

| Field | Meaning |
| --- | --- |
| End | Confirmed game-over UI, inferred disappearance, or a segment limit |
| Survived / verified rows | Physical-game duration and motion-based progress; rows are not score OCR |
| Actions taken / DQN proposals | What executed versus what the network wanted |
| Assistance / last decisions | When and why a proposal changed |
| Last observed risks | Evidence before input; not a claimed cause of death |
| Reward | Separate progress, death, blocked, survival and stagnation totals |
| Speed | Full live loop time, excluding terminal debounce when nonterminal samples exist |
| Capture / detection / tracking | Component averages, including terminal observation polls |
| Observation | Player visibility, trusted movement and blocked moves |
| Learning | Updates this segment, total updates, replay, loss, exploration and warm-up |

Evaluation explicitly reports no exploration or learning. Positive shaped
reward or a falling loss does not prove better survival. A segment limit is
distinguished from death; its next segment continues the same physical game.

The printed report directory under `experiments/rl/` contains:

| File | Contents |
| --- | --- |
| `games.txt` | Readable end-of-game reports |
| `episodes.jsonl` | Per-segment metrics |
| `decisions.jsonl` | Each proposal, executed action, reason, terrain, risks and reward |
| `summary.json` | Completed-game averages and action counts |
| `session.json` | Controller mode, checkpoint and training/evaluation status |
| `config.json` | Exact settings used |
| `death_frames/` | Before-input and end-screen diagnostics for the first five deaths only |

Diagnostic images are never added to the training dataset. JSONL files are
always retained. For the original terminal JSON format:

```powershell
python -m src.run.play_ai --episodes 10 --log-format json
```

Use `--log-format both` to print both forms.

## Speed and hop calibration

Two clear-grass forward probes measured camera-corrected normalized offsets of
`(0.02197, -0.10673)` and `(0.02452, -0.11021)`: 1.52 and 1.58 times the old
assumed hop. Four settled side probes measured approximately `(0.072, 0.031)`
per right hop, with mirrored left hops.

The configured vectors are now forward `(0.02325, -0.1085)` and right
`(0.0725, 0.0315)`. Probe records are in
`experiments/diagnostics/assisted_hop_measurements.json`,
`assisted_side_hop_measurements.json` and `assisted_settled_side_hops.json`.
These are estimates from a few camera-corrected probes, not physical collision
geometry ground truth.

Short side probes produced inconsistent mid-animation measurements. Side/back
swipes therefore allow at least 0.42 seconds before observing the outcome.
Forward moves keep a 0.22-second minimum; urgent forward escapes use 0.14
seconds, and waits poll after 0.06 seconds. Each action still requires a fresh
observation. Capture and inference add latency; these minimum delays are not
claimed action rates.

Inference uses four PyTorch workers and one OpenCV worker. Compressed native
framebuffer capture preserves image size, colors and ADB input coordinates;
unsupported data falls back to PNG. Its header follows
[Android's screencap implementation](https://android.googlesource.com/platform/frameworks/base/+/d22b37f5fb77/cmds/screencap/screencap.cpp).

A four-frame local comparison measured median PNG capture of 510 ms versus
compressed framebuffer capture of 415 ms. Full live decisions are slower.
Measure current speed without sending game inputs:

```powershell
python -m src.run.profile_loop --frames 6 --compare-capture
```

Preview detections and landing checks without moving the chicken:

```powershell
python -m src.run.inspect --frames 50 --display
```

Green marks mean no detected hazard, yellow unknown terrain, and red a detected
risk. These are diagnostic checks, not safety guarantees.

## Training after the short test

If detection, waiting, controls and resets look sensible:

```powershell
python -m src.agent.train_rl --episodes 50
```

This resumes your checkpoint and replay. Assisted training stores the action
actually executed and the next-action mask from hazard checks. Checkpoint
metadata records the training controller. Stop with **Ctrl+C once** and let it
finish saving. Evaluate with the same controller mode.

Avoid another long run if short tests still fail on visible hazards. Use the
reports, trace and death frames to identify the failure first. Early live checks
confirmed waiting and escape interventions, but have not established consistent
survival improvement; the neural network still strongly prefers forward.
