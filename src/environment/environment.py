"""The game as the agent sees it: reset() starts a round, step() plays one action."""
import time
from src.capture.screen_capture import capture_frame
from src.control.adb_control import do_action, tap
from src.environment.rewards import MAX_IDLE_SECONDS, Progress
from src.perception.camera_motion import CameraMotion
from src.perception.detector import Detector
from src.perception.game_screen import find_replay_button, has_pause_button
from src.perception.state_extractor import BLOCKED, IDLE, StateExtractor
from src.settings import STEP_SECONDS

RESET_TIMEOUT = 120
MISSING_FRAMES = 4               # the player is dead after it is missing for 4 frames
MISSING_SECONDS = 1.2            # and at least this long


class CrossyEnv:
    def __init__(self):
        self.detector = Detector()
        self.camera = CameraMotion()
        self.extractor = StateExtractor()
        self.progress = Progress()
        self.observation = self.frame = self.replay_button = None
        self.game_over_frames = 0
        self.look_seconds = 0.0  # how long the last look() took
        self.died = True

    @property
    def action_mask(self):
        return self.progress.action_mask(self.observation.player is not None)

    @property
    def rows(self):
        return self.progress.best_row

    def look(self, starting=False):
        """Take a screenshot and understand it."""
        start = time.monotonic()
        self.frame = capture_frame()
        now = (start + time.monotonic()) / 2             # about when the picture was taken
        self.replay_button = find_replay_button(self.frame)
        self.game_over_frames = self.game_over_frames + 1 if self.replay_button else 0
        self.playing = not self.replay_button and has_pause_button(self.frame)
        # Menus and ads can show a chicken too, so do not search for the player there.
        skip = self.replay_button or (starting and not self.playing)
        detections = [] if skip else self.detector.detect(self.frame)
        shift, known = self.camera.estimate(self.frame, detections, now)
        self.observation = self.extractor.observe(detections, self.frame.shape, now, shift, known)
        self.look_seconds = time.monotonic() - start
        return self.observation

    def reset(self):
        """Press replay if the game is over, then wait until we can play."""
        self.extractor.reset()
        self.camera.reset()
        self.game_over_frames = 0
        start = time.monotonic()
        next_tap, next_message, ready_frames = start + 1.5, start + 5, 0
        while ready_frames < 2:
            self.look(starting=True)
            now = time.monotonic()
            ready = self.playing and self.observation.player is not None
            ready_frames = ready_frames + 1 if ready else 0
            if self.replay_button:
                self.died = True
                if now >= next_tap:
                    tap(self.replay_button, self.frame.shape)
                    self.extractor.reset()
                    self.camera.reset()
                    time.sleep(1.5)
                    next_tap = time.monotonic() + 1.5
            elif not ready and now >= next_message:
                print("Waiting for the game. Please close any ad or menu and start a round.")
                next_message = now + 10
            if now - start > RESET_TIMEOUT:
                raise RuntimeError("The game did not start. Open Crossy Road and try again.")
        # If the last episode stopped without dying, we are still in the same game.
        self.progress.reset(self.observation.time, keep_rows=not self.died)
        self.died = False
        return self.observation.state

    def step(self, action):
        """Play one action. Returns (state, reward, died, stopped)."""
        before = self.observation
        start = time.monotonic()
        do_action(action, self.frame.shape)
        time.sleep(max(0.0, STEP_SECONDS - (time.monotonic() - start)))
        after = self.look()

        # The player can be hidden for a moment. Look again before we call it dead.
        lost_sight = after.player is None
        lost_time, lost_frames = after.time, 1
        while after.player is None and self.game_over_frames < 2:
            if lost_frames >= MISSING_FRAMES and after.time - lost_time >= MISSING_SECONDS:
                break
            time.sleep(STEP_SECONDS)
            after = self.look()
            lost_frames += 1
        self.died = after.player is None

        reward = self.progress.update(before, after, action, self.frame.shape,
                                      self.died, lost_sight)
        after.state[IDLE] = min(1.0, self.progress.idle(after.time) / MAX_IDLE_SECONDS)
        after.state[BLOCKED] = self.progress.blocked()
        stopped = not self.died and self.progress.should_stop(after.time)
        return after.state, reward, self.died, stopped
