# My Crossy Road training plan

**Current next step: test the assisted controller before more training.** It
adds traffic/water checks, corrected hop calibration, faster capture and readable
death reports while preserving your existing models. Follow
[the current testing and report guide](docs/ASSISTED_PLAY.md).

```powershell
python -m src.run.play_ai --episodes 10
```

This now tests assisted gameplay. Add `--policy dqn` to measure the learned
network alone. Do not mix the modes when comparing survival results.

Keep the existing dataset and YOLO model. Train the new agent in stages, check
whether its behavior improves, and save checkpoints for comparison.

**Start with a short check, then aim for 5,000 training steps before the first
serious evaluation. Continue toward 10,000 and 20,000 only if the setup works.**
These are experiment milestones, not a promise that a particular number of
steps will produce a good player. Check **learning updates**, not just actions:
seven updates is still extremely early. As a first practical comparison, aim
for roughly 500 updates, then assess gameplay; this is not a pass/fail threshold.

**Update after the forward-only evaluation:** a death-credit bug was found and
fixed. The old checkpoint assigned every saved death to an automatic wait after
the player disappeared. Training now repairs that saved replay once, and the
environment observes disappearances inside the preceding action. More details
and the offline candidate command are in
[the repair notes](docs/TRAINING.md#repairing-the-forward-only-checkpoint).
The previous 495 updates therefore do not demonstrate learning from correctly
assigned deaths. Check `credit_fix_updates` as well as the total update count.

## 1. Open the project and connect the emulator

Open PowerShell:

```powershell
cd "C:\Users\amroa\OneDrive\Desktop\ProgrammingTest\Crossy Road Project\Crossy Road github"
adb devices -l
```

The configured device should appear with the status `device`. If it does not:

```powershell
adb connect 127.0.0.1:5555
adb devices -l
```

Then check that the device actually answers commands and supplies screenshots:

```powershell
python -m src.run.check_connection
```

Wait for **Connection check passed** before training. A stale connection can
appear in `adb devices` while real device commands hang. If this check fails,
restart LDPlayer, reopen the game, and run the check again. Keep the network
settings unchanged while establishing a working connection.

If its ID differs from `emulator-5554`, update `control.device_id` in
[config/default.json](config/default.json).

- [ ] Open Crossy Road in LDPlayer.
- [ ] Use the normal chicken, classic world, and landscape orientation.
- [ ] Keep the character and display settings the same between runs.
- [ ] Close any purchase menus or ads.

## 2. Check detection and controls before a long run

Watch the detection preview:

```powershell
python -m src.run.inspect --frames 100 --display
```

Check that it detects the actual chicken while it is alive. Press **Esc** to
close the preview. This command does not move the chicken.

On a safe grass tile, test one forward hop:

```powershell
python -m src.run.inspect --probe-action forward --display
```

This sends one input. For hop-vector and timing calibration, follow
[the detailed guide](docs/TRAINING.md#3-measure-hops-before-training).

Then do a short training check:

```powershell
python -m src.agent.train_rl --episodes 5
```

- [ ] The chicken moves in response to commands.
- [ ] Game over is detected, including when the body remains visible.
- [ ] The replay button starts another round.
- [ ] Closing an ad lets the reset routine continue.
- [ ] `movement_known_fraction` is not consistently near zero.

This short run is a setup check. It may finish before the agent starts learning.

## 3. Train toward the first useful checkpoint

Run:

```powershell
python -m src.agent.train_rl --episodes 1000
```

Let this continue in the same process. Initially, watch it for several rounds.
Once controls and resets work, check the console periodically.

**Use `environment_steps` and `learning_steps` in the logs to judge progress.**
`--episodes 1000` is a limit on episode/segment loops for this invocation; it
does not mean 1,000 actions, and it does not stop exactly at a step milestone.
Time and stagnation limits can split one physical game into multiple segments.

Aim for these checkpoints:

| Total `environment_steps` | What to do |
| --- | --- |
| First 1,000 transitions in a new/older checkpoint without replay | Replay warm-up. Mostly random movement and `loss: null` are expected. New saves preserve this memory across restarts. |
| About 5,000 | Stop normally, save a snapshot, and evaluate. This is the first substantial check. |
| About 10,000 | Repeat the evaluation and compare with the earlier snapshot. |
| About 20,000 | Reassess whether training is helping. The scheduled exploration rate reaches its floor around here. |

The agent reports episode-level records, so the visible count can overshoot a
milestone. That is fine. Press **Ctrl+C once** to stop when ready, and let the
process finish saving.

### How long should I leave it?

Your first run averaged about **0.72 seconds per step** before learning updates
started. At that rate, the rough action-loop time is:

| Steps from scratch | Action-loop time only |
| --- | --- |
| 1,000 | About 12 minutes |
| 5,000 | About 1 hour |
| 10,000 | About 2 hours |
| 20,000 | About 4 hours |

**Actual wall-clock time will be longer:** these estimates exclude ad waits,
reset delays, between-step learning work, and other overhead. Start with a
30–60 minute supervised session, then check the step count and behavior instead
of committing to an overnight run immediately.

## 4. Stop, save a snapshot, and evaluate

Press **Ctrl+C** in the training terminal. The main checkpoint is saved to:

```text
models/crossy_ddqn_v2.pt
```

It is also autosaved every 10 completed segments by default. Avoid force-closing the terminal.
Use `--save-every 1` to save after every segment if desired; compressed replay
is included, so that causes more disk writes. Normal Ctrl+C and errors also
save the latest collected experience.
The older `crossy_dqn3.pt` checkpoint is incompatible with the current agent and
is kept locally only; it is not included in the cleaned repository.

After stopping, keep a snapshot at each milestone. For example, around 5,000
steps:

```powershell
New-Item -ItemType Directory -Force models/checkpoints | Out-Null
Copy-Item -LiteralPath models/crossy_ddqn_v2.pt -Destination models/checkpoints/after_5000_steps.pt
```

Use a different destination at each later milestone, such as
`after_10000_steps.pt`. Copy only after training has stopped, and keep existing
milestone files if you want to compare them later.

To evaluate the saved 5,000-step snapshot:

Evaluation rejects a checkpoint with **zero learning updates**. Collected steps
alone do not mean the network has learned: confirm `learning_steps > 0` first.

```powershell
python -m src.run.play_ai --model models/checkpoints/after_5000_steps.pt --episodes 20
```

To evaluate the latest main checkpoint instead:

```powershell
python -m src.run.play_ai --episodes 20
```

Evaluation disables random exploration and learning updates. It does not change
the model file. Start from the game-over screen so the first measured game
begins fresh. Do not control the chicken manually during training or evaluation;
closing ads or menus is fine.

`--episodes 20` can produce fewer than 20 completed games if there are many
truncations. Check `completed_games` in the summary. If it is low, repeat with
more segments, for example `--episodes 50`.

## 5. Read the results

To see exactly where the saved checkpoint ended, without starting the game:

```powershell
python -m src.run.model_status
```

This reports saved actions, learning updates, and episode/segment count. It
explicitly says when there have been no learning updates yet. After learning
starts, you can run evaluation; useful performance still takes more training.

Each run creates a directory under `experiments/rl/` containing:

| File | Purpose |
| --- | --- |
| `episodes.jsonl` | One record per completed segment, including reliability and behavior metrics |
| `summary.json` | Aggregated completed-game results |
| `config.json` | Settings used for this run |
| `best.pt` | A training run's best checkpoint according to estimated progress, then survival |

To display the most recent evaluation summary:

```powershell
$latestEvaluation = Get-ChildItem -Path experiments/rl -Directory -Filter 'evaluate_*' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
Get-Content -LiteralPath (Join-Path $latestEvaluation.FullName 'summary.json')
```

Compare these across evaluations with the same settings:

- `mean_game_survival_seconds`: is it surviving longer on average?
- `mean_game_verified_rows` and `median_game_verified_rows`: is it progressing
  while staying alive?
- `blocked_moves`: is it repeatedly pushing into obstacles? Compare runs with
  similar lengths, rather than just raw counts from very different runs.
- `movement_known_fraction`: can the system reliably judge movement?

`verified_rows` is a movement-based estimate, **not the displayed game score**.
Also watch the game and note actual scores. Waiting on a menu or standing still
should not be counted as better gameplay. If no games completed, summary game
metrics are `null`; that is not a successful evaluation.

### Console fields that may look confusing

| Field | Meaning |
| --- | --- |
| `epsilon: 1.0` | Full random exploration during replay warm-up |
| `loss: null` | No learning update occurred during that segment; normal early in training |
| `learning_steps` | Number of optimizer updates; this should grow after warm-up |
| `terminal_reason: game_over_screen` | The replay/end screen was recognized |
| `terminal_reason: player_missing_timeout` | Death was inferred from sustained player absence; check for false detections |
| `truncated: true` | A limit ended the segment; this does not itself mean the chicken died |
| `continuation: true` | This segment continues the same live game after a truncation |

## 6. Continue training if the setup is healthy

After evaluation, resume the main checkpoint with the same command:

```powershell
python -m src.agent.train_rl --episodes 1000
```

It continues saved weights, optimizer, step count, and **compressed replay
memory**. A new-format checkpoint with at least 1,000 saved transitions resumes
learning without another warm-up. Partially filled replay also survives, so
shorter sessions add up rather than starting that collection over each time.

Older v2 checkpoints saved before this fix have no replay data. Their weights
still load, but the previously discarded transitions cannot be recovered. They
need a refill once; subsequent saves preserve whatever has been collected.
Startup prints restored replay size and the warm-up remaining. Evaluation
does not need replay memory and does not modify it.

An early checkpoint can keep selecting the same direction during greedy
evaluation. The runner warns about very few learning updates and reports a
dominant-direction fraction; it does not add random actions to hide that bias.

Keep the training settings unchanged for the initial comparison. If changing
observation meanings, reward logic, or incompatible agent settings, start a
separate experiment instead of overwriting the working checkpoint:

```powershell
python -m src.agent.train_rl --model models/crossy_ddqn_experiment_2.pt --episodes 1000
```

For comparisons, evaluate the same saved snapshots with the same configuration.
The automatically saved `best.pt` is selected during exploratory training and
is not guaranteed to outperform every other snapshot in evaluation.

## When to stop and fix something

| Symptom | Action |
| --- | --- |
| Screenshot timeout or `device offline` | Restart LDPlayer and run `python -m src.run.check_connection`. Train only after it passes. |
| Ad or unfamiliar menu appears | Close it manually. Reset waits up to 120 seconds and should then resume. |
| Reset recovery times out | Close the overlay/start a round, inspect the saved `reset_failure_*.png` in `experiments/diagnostics/`, and rerun training. |
| Most movement is reported unknown | Stop and check hop vectors, timing, and camera-motion reliability before a long run. |
| Chicken is visibly alive but often reported missing | Inspect detections and death handling. More training will not fix incorrect observations. |
| It repeatedly attacks trees without blocked moves being recognized | Check movement calibration and detection continuity. |
| No learning updates after replay contains at least 1,000 transitions | Check the settings and logs; do not just leave it running. |
| Evaluations remain poor or flat around 10,000–20,000 steps | Review state, rewards, perception, and failed-game examples before committing more hours. |

There is no guaranteed score target or fixed number of hours that solves this.
The goal is an observable improvement across multiple completed games while
keeping the existing dataset and YOLO model.

## My immediate checklist

- [ ] Complete the short setup check.
- [ ] Train in one process toward 5,000 steps, confirming learning has started.
- [ ] Stop, save a milestone snapshot, and evaluate it.
- [ ] Compare survival, estimated progress, and observed game scores.
- [ ] Continue toward 10,000 and then 20,000 only while the signals are reliable.
- [ ] Keep earlier checkpoints so improvements can be verified.
