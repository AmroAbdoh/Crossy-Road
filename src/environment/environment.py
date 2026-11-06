"""Injectable, bounded game loop with explicit terminal/truncation semantics."""
import time
import numpy as np
from src.config import Config, project_path
from src.environment.rewards import EpisodeTracker
from src.perception.state_extractor import StateExtractor, clean_detections
from src.perception.motion import CameraMotion
from src.perception.game_ui import inspect_game_ui


class CrossyEnv:
    def __init__(self, config=None, *, controller=None, capture=None, detector=None,
                 motion=None, clock=None, sleep=None, ui_detector=None, status_callback=None):
        self.config = (config or Config()).validate()
        self.clock, self.sleep = clock or time.monotonic, sleep or time.sleep
        self.ui_detector = ui_detector or inspect_game_ui
        self.status_callback = status_callback
        self.ui_state = None
        self.game_over_frames = 0
        self.controller, self.capture, self.detector = controller, capture, detector
        # Hardware/model dependencies are created only on explicit construction.
        if self.controller is None or self.capture is None:
            from src.control.adb_control import ADBClient, ADBController
            from src.capture.screen_capture import ScreenCapture
            client = ADBClient(self.config.control)
            self.controller = self.controller or ADBController(client, self.config.control)
            self.capture = self.capture or ScreenCapture(client, status_callback=self._status)
        if self.detector is None:
            from src.perception.detector import Detector
            self.detector = Detector(config=self.config.perception)
        p = self.config.perception
        self.motion = motion if motion is not None else CameraMotion(p.min_motion_tracks, p.max_tracking_gap)
        self.extractor = StateExtractor(p)
        self.tracker = EpisodeTracker(self.config)
        self.observation = self.frame = None
        self.finished = True
        self.started = False
        self.last_end_reason = None
        self.game_start_time = 0.0
        self.game_index = 0

    @property
    def state_size(self):
        return self.extractor.state_size

    @property
    def feature_names(self):
        return self.extractor.names

    @property
    def action_mask(self):
        return self.tracker.action_mask(bool(self.observation and self.observation.player))

    def _observe(self, require_gameplay=False):
        began=self.clock()
        frame = self.capture.capture()
        captured=self.clock()
        # The PNG arrives after acquisition/encoding/transport. Approximate
        # acquisition in that interval rather than treating inference end as
        # a fresh image. This age is also used by traffic prediction.
        timestamp = began+(captured-began)/2
        self.ui_state = self.ui_detector(frame)
        self.game_over_frames = self.game_over_frames+1 if self.ui_state.game_over else 0
        # Do not mistake a dead chicken, a character card, or an ad for a
        # playable avatar. Skip expensive YOLO polling on unknown reset screens.
        raw = [] if self.ui_state.game_over or (require_gameplay and not self.ui_state.playing) else self.detector.detect(frame)
        detected=self.clock()
        detections = clean_detections(raw, frame.shape)
        self.controller.set_frame_shape(frame.shape)
        shift, known = self.motion.estimate(frame, detections, timestamp)
        observation = self.extractor.observe(detections, frame.shape, timestamp, shift, known,
            self.tracker.blocked_features(),
            (timestamp-self.tracker.last_progress_time)/self.config.environment.max_stagnation_seconds)
        self.frame = frame
        self.observation_timings={"capture":captured-began,"detection":detected-captured,
                                  "tracking":self.clock()-detected}
        return observation

    def _status(self, message):
        if self.status_callback is not None:
            self.status_callback(message)

    def _save_reset_snapshot(self):
        from datetime import datetime, timezone
        import cv2
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        path = project_path(f"experiments/diagnostics/reset_failure_{stamp}.png")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if self.frame is not None and cv2.imwrite(str(path), self.frame):
                return str(path)
        except (OSError, cv2.error):
            pass
        return "unavailable"

    def reset(self):
        if self.started and not self.finished:
            raise RuntimeError("Cannot reset an active episode; finish it or close the environment")
        # A time/stagnation limit does not put the live app on a game-over menu.
        # Continue that physical game without sending a bogus restart tap.
        continuation = self.started and self.last_end_reason not in {"player_missing_timeout", "game_over_screen"}
        position, furthest = self.tracker.forward_position, self.tracker.furthest_row
        missing_frames, missing_since = self.tracker.missing_frames, self.tracker.missing_since
        self.extractor.reset()
        self.motion.reset()
        self.tracker.reset(self.clock())
        self.game_over_frames = 0
        started = self.clock()
        control = self.config.control
        deadline = started+control.reset_recovery_timeout
        next_tap = started+control.reset_seconds
        visible_frames = attempts = 0
        recovery_message = False
        next_status = started
        observation = self._observe(require_gameplay=True)
        while self.clock() < deadline:
            now = self.clock()
            ready = observation.player is not None and self.ui_state.playing
            visible_frames = visible_frames+1 if ready else 0
            if visible_frames >= 2:
                break
            if self.ui_state.game_over:
                continuation = False
                if attempts < control.reset_max_attempts and now >= next_tap:
                    # Recheck immediately before input, since an interstitial
                    # can replace the end screen while YOLO is running.
                    latest = self.capture.capture()
                    latest_ui = self.ui_detector(latest)
                    if latest_ui.restart_point is not None:
                        self.controller.set_frame_shape(latest.shape)
                        self.controller.restart(latest_ui.restart_point)
                        attempts += 1
                        next_tap = self.clock()+control.reset_retry_seconds
                        self._status(f"Replay button found; starting the next round (attempt {attempts}).")
                        self.extractor.reset()
                        self.motion.reset()
                        self.sleep(control.reset_seconds)
            elif not ready and now >= next_status:
                self._status("Waiting for the game. Close any ad or purchase/menu overlay manually; training resumes when the player and gameplay HUD return.")
                next_status = now+10.0
            if now-started >= control.reset_timeout and not recovery_message:
                self._status(f"Reset is taking longer than {control.reset_timeout:g}s; waiting up to {control.reset_recovery_timeout:g}s without collecting training transitions.")
                recovery_message = True
            self.sleep(control.step_seconds)
            observation = self._observe(require_gameplay=True)
        else:
            snapshot = self._save_reset_snapshot()
            raise RuntimeError(f"Game did not become ready within {control.reset_recovery_timeout:g}s. Close the ad/menu and start a round, then rerun training to resume the saved checkpoint. Last screen: {snapshot}")
        self.tracker.reset(observation.timestamp)
        if continuation:
            self.tracker.forward_position, self.tracker.furthest_row = position, furthest
            if observation.player is None:
                self.tracker.missing_frames, self.tracker.missing_since = missing_frames, missing_since
        else:
            self.game_index += 1
            self.game_start_time = observation.timestamp
        observation.state[9] = 0
        observation.state[-4:] = 0
        self.observation = observation
        self.finished, self.started = False, True
        self.segment_start_row = self.tracker.furthest_row
        return observation.state.copy(), {"action_mask": self.action_mask.copy(),
            "player_visible": observation.player is not None, "continuation": bool(continuation),
            "game_index": self.game_index}

    def step(self, action, *, urgent=False):
        if self.finished or self.observation is None:
            raise RuntimeError("Call reset() before step(), including after an episode ends")
        if not isinstance(action, (int, np.integer)) or action not in range(5):
            raise ValueError("Action must be an integer from 0 to 4")
        if not self.action_mask[action]:
            raise ValueError("Action is temporarily unavailable; use the returned action_mask")
        previous = self.observation
        started = self.clock()
        self.controller.perform(int(action))
        interval = (self.config.control.wait_seconds if action==4 else
                    self.config.control.urgent_step_seconds if urgent else self.config.control.step_seconds)
        if action in (1,2,3):interval=max(interval,self.config.control.lateral_step_seconds)
        self.sleep(max(0.0, interval-(self.clock()-started)))
        current = self._observe()
        timings = dict(self.observation_timings)
        # A missing-player debounce is observation of this action's outcome,
        # not another policy decision. Otherwise every death penalty is taught
        # as a failure of the forced wait rather than the preceding move.
        visibility_polls = 0
        missing_timeout = False
        had_visibility_gap = current.player is None
        if had_visibility_gap:
            missing_since = current.timestamp
            missing_frames = 1
            while current.player is None and self.game_over_frames < 2:
                if (missing_frames >= self.config.environment.missing_player_frames
                        and current.timestamp-missing_since >= self.config.environment.missing_player_seconds):
                    missing_timeout = True
                    break
                self.sleep(self.config.control.wait_seconds)
                current = self._observe()
                for name,value in self.observation_timings.items():timings[name]+=value
                visibility_polls += 1
                missing_frames += 1
        reward, terminated, truncated, info = self.tracker.update(previous, current, int(action), self.frame.shape,
                                                               game_over=self.game_over_frames >= 2,
                                                               player_missing_timeout=missing_timeout,
                                                               movement_uncertain=had_visibility_gap)
        current.state[-4:] = self.tracker.blocked_features()
        current.state[9] = min(1.0, info["seconds_without_progress"]/self.config.environment.max_stagnation_seconds)
        self.observation = current
        self.finished = terminated or truncated
        self.last_end_reason = info["terminal_reason"]
        info.update({"executed_action": int(action), "action_mask": self.action_mask.copy(),
                     "player_visible": current.player is not None, "camera_motion_known": current.camera_known,
                     "step_seconds": self.clock()-started, "game_index": self.game_index,
                     "timings":timings,"requested_interval_seconds":interval,
                     "visibility_polls": visibility_polls,
                     "visibility_gap_resolved": bool(had_visibility_gap and current.player is not None),
                     "game_survival_seconds": current.timestamp-self.game_start_time,
                     "segment_verified_rows": info["verified_rows"]-self.segment_start_row})
        return current.state.copy(), reward, bool(terminated), bool(truncated), info

    def close(self):
        self.capture.close()
        self.controller.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
