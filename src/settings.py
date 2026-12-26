"""All the numbers of the project in one place."""
from pathlib import Path
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]

# Emulator
DEVICE_ID = "emulator-5554"      # the name shown by "adb devices"
TAP_POINT = (0.47, 0.76)         # where we touch, as a fraction of the screen
SWIPE_LENGTH = 0.12
SWIPE_MS = 1
STEP_SECONDS = 0.001             # extra wait after a move; raise it if moves are missed

# YOLO. The class numbers are the same as in data.yaml
CAR, LOG, PLAYER, TRAIN_LIGHT, LILY = range(5)
CLASS_NAMES = ("car", "log", "player", "train_light_on", "lily_pad")
YOLO_MODEL = PROJECT / "models/crossy_yolo.pt"
MIN_CONFIDENCE = {CAR: 0.30, LOG: 0.50, PLAYER: 0.20, TRAIN_LIGHT: 0.20, LILY: 0.20}
PLAYER_CONFIDENCE = 0.60         # needed to find the player for the first time
PLATFORM_CONFIDENCE = 0.60       # needed to trust a log or lily pad with our life

# Actions
FORWARD, BACKWARD, LEFT, RIGHT, WAIT = range(5)
ACTION_NAMES = ("forward", "backward", "left", "right", "wait")

# The game is drawn at an angle. These say how far one hop moves on the screen.
RIGHT_HOP = np.array([0.0725, 0.0315])
FORWARD_HOP = np.array([0.02325, -0.1085])
HOPS_TO_SCREEN = np.column_stack([RIGHT_HOP, FORWARD_HOP])
SCREEN_TO_HOPS = np.linalg.inv(HOPS_TO_SCREEN)

MAX_GAP = 1.5                    # seconds; older frames are not used to measure speed

# Agent files
AGENT_MODEL = PROJECT / "models/crossy_agent.pt"
AGENT_MEMORY = PROJECT / "models/crossy_agent_memory.npz"
