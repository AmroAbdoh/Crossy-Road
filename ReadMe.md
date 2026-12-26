# Crossy Road AI

An AI that plays Crossy Road by itself in the LDPlayer emulator.

## How it works

```
screenshot -> YOLO finds the objects -> 159 numbers -> the agent proposes a move
           -> the safety check allows or changes it -> ADB sends the move
```

The **agent** is a neural network trained with reinforcement learning (Double DQN).
The **safety check** is normal code, not learning: it predicts if a car will hit the
player or if the next step is water. The results come from both working together.

## Files

| File | What it does |
|---|---|
| `src/settings.py` | All the settings |
| `src/capture/screen_capture.py` | Takes screenshots |
| `src/control/adb_control.py` | Sends taps and swipes |
| `src/control/safety.py` | Finds dangerous moves and changes them |
| `src/perception/detector.py` | Finds cars, logs, the player, train lights and lily pads (YOLO) |
| `src/perception/state_extractor.py` | Makes the 159 numbers for the agent |
| `src/perception/camera_motion.py` | Measures camera scrolling |
| `src/perception/terrain.py` | Tells water, grass and road apart by colour |
| `src/perception/game_screen.py` | Finds the pause and replay buttons |
| `src/environment/environment.py` | Starts a round and plays one action |
| `src/environment/rewards.py` | Gives the agent its rewards |
| `src/agent/agent.py` | The neural network: choose, learn, save |
| `src/agent/train_rl.py` | Command: train |
| `src/run/play_ai.py` | Command: play |
| `src/run/test.py` | Command: see what the AI sees |
| `src/run/game.py` | Plays one game (used by train and play) |

## Install

Install Python 3.10 or newer, ADB and LDPlayer. Turn on ADB debugging in LDPlayer, then:

```
python -m pip install -r requirements.txt
```

## Use

Open the game in LDPlayer (landscape), then run the commands from this folder:

```
python -m src.run.test                 # check the emulator; saves output/test.jpg
python -m src.run.play_ai --games 5    # let the trained agent play
python -m src.agent.train_rl           # train more; Ctrl+C stops and saves
```

If the emulator is not found, run `adb devices` and put its name in `DEVICE_ID` in
`src/settings.py`. If moves are missed, raise `STEP_SECONDS` and `SWIPE_MS` there.

Training changes `models/crossy_agent.pt`, so make a copy first if you want to keep it.

## Other commands

```
python scripts/train_detector.py       # train YOLO again on dataset/
python -m unittest discover -s tests   # tests, no emulator needed
```
