# Crossy Road gameplay research and implementation implications

Research date: 5 November 2026.

Implementation update: the code findings below describe the pre-v2 review.
See [the training guide](TRAINING.md) for the subsequent fixes, new observations,
and remaining live-validation requirements.

This report connects researched game mechanics to the current code review. It
does not claim an improvement in measured gameplay: the emulator has not been
benchmarked during this research.

## Target and evidence

The project controls an Android emulator through ADB. Its stored images show
the classic environment and chicken. Use that environment, one character, and a
fixed viewport as the initial development target. The exact installed game
version and timings still need local verification.

The developer's [Android listing](https://play.google.com/store/apps/details?id=com.yodo1.crossyroad&hl=en)
describes many worlds and special events. The
[Poki browser edition](https://poki.com/en/g/crossy-road) describes a different
selection of worlds and controls. Browser, arcade cabinet, and custom clone
rules should not be treated as a specification for this Android installation.
The [official classic press kit](https://www.crossyroad.com/crossy-road-classic-press-kit)
identifies the original game and its developers.

Source confidence varies: developer material establishes the product and broad
design; the developer interview provides design context; the community wiki
provides detailed mechanics that require confirmation in our installed version.
The GDC page lists a developer talk, but its video was not reviewed and is not
being used as evidence for specific rules.

## Mechanics that change the controller design

| Researched mechanic | Consequence for this project |
| --- | --- |
| Mobile movement uses forward taps and directional swipes; traffic and platforms keep moving between hops. [Browser edition controls and hazards](https://poki.com/en/g/crossy-road) | Calibrate Android inputs and timestamps. A frame describes the past by the time inference and ADB finish. |
| Score increases for newly reached forward rows; sideways moves and revisiting an earlier row do not add points. [Community scoring description](https://crossyroad.fandom.com/wiki/Crossy_Road) | Reward verified new progress. Do not reward a forward command, movement caused by the camera, or repeated back-and-forth hopping. |
| The developers describe a rotated camera and procedural level generation. [Developer interview](https://www.pocketgamer.biz/making-of-crossy-road/) | Estimate the projected lane and hop directions. Screen Y alone is not world progress, and memorizing a particular sequence is insufficient. |
| Road vehicles have different speeds; gaps must be timed. [Browser edition hazards](https://poki.com/en/g/crossy-road) | Track vehicle motion and predict collision risk through the jump interval, including input latency. Nearest vertical distance is insufficient. |
| Water requires support from logs or lily pads. Logs can carry the player outside the playable river region. [Community river mechanics](https://crossyroad.fandom.com/wiki/Rivers) | Predict the support position at landing, track the platform carrying the player, and estimate distance to the playable boundary. |
| Rail lights warn of a train. Community documentation also reports that lights can be off while a train passes. [Community railroad mechanics](https://crossyroad.fandom.com/wiki/Railroads) | Track rail state over time. A missing warning-light detection cannot certify a safe crossing. |
| Idling or retreating too far can lead to the eagle ending a run. [Developer interview](https://www.pocketgamer.biz/making-of-crossy-road/) | Allow short waits and tactical retreats, but track time without progress and camera position. Do not assume endless sideways motion avoids danger. |
| Trees and boulders block paths on grass. [Community grassland mechanics](https://crossyroad.fandom.com/wiki/Grasslands) | A move can fail without a collision or death. Verify completed hops and represent blocked or unknown destinations. |

Do not hard-code an eagle countdown, rail warning duration, hop duration,
speed-by-score rule, or a retreat limit from an online guide. These details are
not established for our installed build. Waiting, backtracking, and difficulty
also require testing under the selected character and mode.

## What the current implementation misses

These findings come from local source inspection and synthetic checks, rather
than the web sources above:

- `environment.py` checks class `0` for the player; `data.yaml` and the state
  extractor define player as class `2`. Synthetic tests showed a visible player
  being declared dead and a car preventing death detection.
- `state_extractor.py` calculates car/log relationships before necessarily
  finding the player. Reordering identical detections changed car distance
  from `0.1` to `0.6` in a normalized example.
- The observation has only three values. A car on the left and one on the right
  can produce identical observations. Velocity, lane type, support boundaries,
  and movement direction are absent.
- `on_log` only compares vertical centers. A horizontally separated log can be
  reported as supporting the player. Bounding boxes are visual extents, so even
  box intersection alone will need calibration against the player's ground
  contact point and the log surface.
- `TRAIN_LIGHT` and `LILY` constants exist, but neither contributes to the state.
  The current detector does not have explicit terrain, tree, boulder, or train
  classes. Absence of a detected car does not establish that a destination is
  safe or even walkable.
- Forward reward depends on increasing screen Y. Camera movement and the
  projected world axes invalidate that as a general progress measurement.
- Episode reset does not clear the missing-player counter, and terminal steps
  also tap to restart before the training loop calls reset again.
- Play uses training exploration. The stored agent checkpoint has epsilon
  approximately `0.04991`, so random actions remain enabled during evaluation.
- Capture bounds, action coordinates, and timings are fixed. Training time and
  inference time also let the real-time game advance between observations.

## Proposed implementation direction

This is an engineering proposal inferred from the mechanics and code review.
Its benefit must be established through tests and gameplay comparisons.

### 1. Establish a trustworthy control loop

Repair imports, make initialization explicit, configure the emulator and
viewport, and give reset sole responsibility for restarting. Confirm that each
requested direction produces the intended hop. Distinguish playing, uncertain
player visibility, confirmed game over, and menus. Do not equate one missed
detection with death.

Timestamp frames and inputs. Measure capture, inference, ADB, and hop latency.
Keep training work from silently changing the effective control interval.
Account for moving platforms and camera motion when checking whether a hop
completed.

### 2. Replace the three-number observation

First identify the player using confidence and temporal continuity. Then build
a local representation relative to the player's ground position and estimated
lane geometry. Candidate information includes:

- Relative positions, extents, directions, and speeds of nearby cars and logs.
- Confidence and age of each observation; explicit unknown or missing values.
- The current supporting platform, predicted landing support, and edge risk.
- Rail warnings and their recent history; lily-pad locations.
- Blocked destinations and an estimate of the nearby lane types.
- Time since verified progress and player position relative to the camera.

Use consecutive existing detector outputs to estimate motion. Separate camera
motion from world-object motion; otherwise camera scrolling can look like
traffic movement. Static terrain classification from colors and geometry is a
possible starting experiment in the classic world, but it is unvalidated and
will not automatically work across skins or modes.

### 3. Predict short sequences before selecting a move

Prototype a simple controller that evaluates a few candidate hops ahead using
the local representation. Check the swept collision region over time, not just
the final landing point. For rivers, project log motion and verify support at
arrival and an escape route where visible.

This controller provides an understandable baseline against which to compare
DQN. A later hybrid can let a learned policy choose among moves while rejecting
moves with strong evidence of imminent failure. Predictions are uncertain, so
such a filter is not a safety guarantee. Log interventions, and train on the
action actually executed if a proposed action is replaced.

### 4. Align rewards with the game objective

Prefer validated score increments or verified new maximum row progress.
Score OCR is a candidate because the stored images show a score display; it
must reject implausible jumps, menus, and unrelated counters. If progress is
unknown, do not invent a reward from screen displacement.

Use confirmed death as a terminal penalty. Treat waits and retreats according
to progress, elapsed time, and danger rather than automatically making them
bad actions. Tune any small stagnation penalty carefully so it does not favor
rushing into traffic. Compare game score separately from training return.

### 5. Stabilize and evaluate the learned agent

After observations and rewards are trustworthy, add the target network, batched
replay, robust loss, gradient clipping, and controlled exploration described in
the earlier code review. Changing input features requires a new compatible
checkpoint; preserve the existing agent as a baseline and keep the current
YOLO detector initially.

Evaluate without random exploration under the same character, viewport, and
emulator settings. Record game score, survival time, confirmed deaths, unknown
death reasons, failed actions, perception dropouts, and control latency. Use
multiple episodes and report median and average score, not just the best run.
Change one major component at a time to identify what actually helps.

## Work possible without gathering another labeled dataset

The existing images and labels support detector checks and offline image
processing experiments. Synthetic detections support tests of ordering,
geometry, rewards, and lifecycle behavior. Successive live frames can support
motion estimates without manually labeling more images.

Gameplay sessions are still necessary to calibrate controls and evaluate or
train an agent. They are different from gathering another labeled YOLO dataset.
Code changes cannot guarantee detection of objects or terrain the current
perception system cannot recognize. High scores remain an empirical target.
