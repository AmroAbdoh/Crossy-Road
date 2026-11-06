"""Tests of optical flow, episode lifecycle, and acknowledged ADB inputs."""
import subprocess
import unittest
from unittest.mock import Mock
from types import SimpleNamespace
import cv2
import numpy as np
from src.config import Config
from src.control.adb_control import ADBClient, ADBController, ADBError, ADBCommandError, ADBTimeoutError
from src.capture.screen_capture import ScreenCapture, ScreenshotCaptureError
from src.environment import CrossyEnv
from src.perception.motion import CameraMotion
from src.perception.game_ui import GameUI, inspect_game_ui


PLAYER = {"class": 2, "conf": 0.95, "bbox": (480, 470, 520, 530)}
CAR = {"class": 0, "conf": 0.95, "bbox": (100, 100, 200, 200)}


class Clock:
    def __init__(self):
        self.time = 0.0

    def __call__(self):
        return self.time

    def sleep(self, duration):
        self.time += duration


class Capture:
    def capture(self):
        return np.zeros((1000, 1000, 3), dtype=np.uint8)

    def close(self):
        pass


class Controller:
    def __init__(self):
        self.actions, self.restarts = [], 0

    def set_frame_shape(self, shape):
        self.shape = shape

    def perform(self, action):
        self.actions.append(action)

    def restart(self, point):
        self.restarts += 1
        self.restart_point = point
        if hasattr(self, "after_restart"):
            self.after_restart()

    def close(self):
        pass


class Detector:
    def __init__(self):
        self.detections = [PLAYER]

    def detect(self, frame):
        return self.detections


class Motion:
    def estimate(self, *args):
        return np.zeros(2), True

    def reset(self):
        pass


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.clock, self.controller, self.detector = Clock(), Controller(), Detector()
        self.config = Config()
        self.ui = GameUI(playing=True)
        self.env = CrossyEnv(self.config, capture=Capture(), controller=self.controller,
                            detector=self.detector, motion=Motion(), clock=self.clock,
                            sleep=self.clock.sleep, ui_detector=lambda frame: self.ui)
        self.env._save_reset_snapshot = lambda: "test-screen.png"

    def test_import_and_reset_do_not_send_unrequested_moves_in_live_game(self):
        state, info = self.env.reset()
        self.assertEqual(len(state), self.env.state_size)
        self.assertTrue(info["action_mask"].all())
        self.assertEqual(self.controller.actions, [])
        self.assertEqual(self.controller.restarts, 0)

    def test_terminal_step_does_not_restart_and_reset_clears_missing_history(self):
        self.env.reset()
        self.detector.detections = [CAR]
        terminated = False
        for _ in range(12):
            _, _, terminated, truncated, _ = self.env.step(4)
            if terminated or truncated:
                break
        self.assertTrue(terminated)
        self.assertEqual(self.controller.restarts, 0)
        with self.assertRaises(RuntimeError):
            self.env.step(4)
        self.detector.detections = [PLAYER]
        self.env.reset()
        # Manual recovery already returned to gameplay; do not send another tap.
        self.assertEqual(self.controller.restarts, 0)
        self.assertEqual(self.env.tracker.missing_frames, 0)
        self.assertTrue(self.env.action_mask.all())

    def test_brief_dropout_is_polled_inside_the_same_action(self):
        self.env.reset()
        self.detector.detect = Mock(side_effect=[[], [PLAYER]])
        _, _, terminated, _, info = self.env.step(0)
        self.assertFalse(terminated)
        self.assertTrue(info["visibility_gap_resolved"])
        self.assertEqual(info["visibility_polls"], 1)
        self.assertEqual(self.controller.actions, [0])
        self.assertEqual(info["executed_action"], 0)
        self.assertEqual(self.env.tracker.steps, 1)
        self.assertFalse(info["movement_known"])
        self.assertTrue(self.env.action_mask.all())

    def test_wait_polls_quickly_but_side_swipe_observations_allow_animation_to_settle(self):
        self.env.reset()
        _,_,_,_,waiting=self.env.step(4)
        self.assertAlmostEqual(waiting["requested_interval_seconds"],self.config.control.wait_seconds)
        _,_,_,_,sideways=self.env.step(3,urgent=True)
        self.assertGreaterEqual(sideways["requested_interval_seconds"],self.config.control.lateral_step_seconds)

    def test_disappearance_death_penalty_is_assigned_to_the_causing_move(self):
        self.env.reset()
        self.detector.detections = []
        _, reward, terminated, truncated, info = self.env.step(0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["executed_action"], 0)
        self.assertEqual(info["reward_components"]["death"], -10)
        self.assertEqual(info["terminal_reason"], "player_missing_timeout")
        self.assertGreater(info["visibility_polls"], 0)
        self.assertEqual(self.controller.actions, [0])
        self.assertEqual(self.env.tracker.steps, 1)

    def test_reset_failure_is_bounded(self):
        self.config.control.reset_timeout = 0.5
        self.config.control.reset_recovery_timeout = 0.5
        self.detector.detections = [CAR]
        with self.assertRaisesRegex(RuntimeError, "Last screen: test-screen.png"):
            self.env.reset()
        self.assertLess(self.clock.time, 3)

    def test_truncation_is_separate_from_death(self):
        self.config.environment.max_episode_steps = 1
        self.env.reset()
        _, reward, terminated, truncated, info = self.env.step(4)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["terminal_reason"], "step_limit")
        self.assertEqual(info["reward_components"]["death"], 0)

    def test_truncation_continues_live_game_without_a_restart_tap(self):
        self.config.environment.max_episode_steps = 1
        self.env.reset()
        self.env.step(4)
        self.env.tracker.forward_position = 2
        self.env.tracker.furthest_row = 4
        _, info = self.env.reset()
        self.assertTrue(info["continuation"])
        self.assertEqual(self.controller.restarts, 0)
        self.assertEqual(self.env.tracker.forward_position, 2)
        self.assertEqual(self.env.tracker.furthest_row, 4)

    def test_active_episode_cannot_be_reset_silently(self):
        self.env.reset()
        with self.assertRaisesRegex(RuntimeError, "active episode"):
            self.env.reset()

    def test_end_screen_detects_death_even_with_a_visible_dead_chicken(self):
        self.env.reset()
        self.ui = GameUI(restart_point=(0.49, 0.88))
        self.detector.detections = [PLAYER]
        _, reward, terminated, truncated, info = self.env.step(0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertFalse(info["death_inferred"])
        self.assertEqual(info["terminal_reason"], "game_over_screen")
        self.assertEqual(info["executed_action"], 0)
        self.assertEqual(info["reward_components"]["death"], -10)
        self.assertEqual(self.controller.actions, [0])
        self.assertEqual(self.controller.restarts, 0)

    def test_replay_uses_detected_button_then_verifies_gameplay(self):
        self.ui = GameUI(restart_point=(0.49, 0.88))
        self.controller.after_restart = lambda: setattr(self, "ui", GameUI(playing=True))
        self.env.reset()
        self.assertEqual(self.controller.restarts, 1)
        self.assertEqual(self.controller.restart_point, (0.49, 0.88))

    def test_ad_waits_beyond_old_timeout_without_blind_taps(self):
        self.ui = GameUI()
        self.config.control.reset_timeout = 0.5
        self.config.control.reset_recovery_timeout = 3
        self.env.ui_detector = lambda frame: GameUI(playing=self.clock.time >= 1.2)
        self.env.reset()
        self.assertGreaterEqual(self.clock.time, 1.2)
        self.assertEqual(self.controller.restarts, 0)

    def test_menu_chicken_cannot_end_reset_without_gameplay_hud(self):
        self.ui = GameUI()
        self.config.control.reset_timeout = 0.5
        self.config.control.reset_recovery_timeout = 0.5
        with self.assertRaises(RuntimeError):
            self.env.reset()
        self.assertEqual(self.controller.restarts, 0)

    def test_persistent_replay_button_has_bounded_retries(self):
        self.ui = GameUI(restart_point=(0.49, 0.88))
        self.config.control.reset_seconds = 0
        self.config.control.reset_retry_seconds = 0.3
        self.config.control.reset_timeout = 0.5
        self.config.control.reset_recovery_timeout = 2
        self.config.control.reset_max_attempts = 2
        with self.assertRaises(RuntimeError):
            self.env.reset()
        self.assertEqual(self.controller.restarts, 2)

    def test_screen_replaced_by_ad_before_tap_is_not_clicked(self):
        self.config.control.reset_seconds = 0
        self.env.ui_detector = Mock(side_effect=[GameUI(restart_point=(0.49,0.88)),
                                                GameUI(), GameUI(playing=True), GameUI(playing=True)])
        self.env.reset()
        self.assertEqual(self.controller.restarts, 0)


class GameUITests(unittest.TestCase):
    def end_screen(self):
        image = np.zeros((900, 1600, 3), dtype=np.uint8)
        cv2.rectangle(image, (610, 730), (960, 865), (55, 190, 250), -1)
        return image

    def test_white_triangle_in_large_gold_button_is_replay(self):
        image = self.end_screen()
        cv2.fillPoly(image, [np.array([[737, 748], [737, 843], [834, 796]])], (255, 255, 255))
        ui = inspect_game_ui(image)
        self.assertTrue(ui.game_over)
        self.assertFalse(ui.playing)
        self.assertAlmostEqual(ui.restart_point[0], 0.491, places=2)

    def test_price_text_on_gold_purchase_button_is_not_replay(self):
        image = self.end_screen()
        cv2.putText(image, "JOD 5.900", (630, 815), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 4)
        self.assertFalse(inspect_game_ui(image).game_over)

    def test_play_triangle_in_small_ad_button_is_not_replay(self):
        image = np.zeros((900,1600,3), dtype=np.uint8)
        cv2.rectangle(image,(1200,750),(1300,830),(55,190,250),-1)
        cv2.fillPoly(image,[np.array([[1220,765],[1220,815],[1280,790]])],(255,255,255))
        self.assertFalse(inspect_game_ui(image).game_over)

    def test_pause_button_confirms_gameplay(self):
        image = np.zeros((900,1600,3), dtype=np.uint8)
        cv2.rectangle(image,(1460,115),(1540,190),(245,190,65),-1)
        cv2.rectangle(image,(1478,135),(1490,173),(255,255,255),-1)
        cv2.rectangle(image,(1503,135),(1515,173),(255,255,255),-1)
        self.assertTrue(inspect_game_ui(image).playing)

    def test_pause_button_remains_detectable_when_cyan_fill_merges_with_river(self):
        image = np.zeros((900,1600,3), dtype=np.uint8)
        cv2.rectangle(image,(1360,70),(1599,240),(255,205,90),-1)
        cv2.rectangle(image,(1460,115),(1540,190),(245,190,65),-1)
        cv2.rectangle(image,(1478,139),(1495,168),(255,255,255),-1)
        cv2.rectangle(image,(1500,139),(1517,168),(255,255,255),-1)
        self.assertTrue(inspect_game_ui(image).playing)

    def test_white_bars_without_blue_button_are_not_gameplay(self):
        image = np.zeros((900,1600,3), dtype=np.uint8)
        cv2.rectangle(image,(1478,135),(1490,173),(255,255,255),-1)
        cv2.rectangle(image,(1503,135),(1515,173),(255,255,255),-1)
        self.assertFalse(inspect_game_ui(image).playing)


class MotionTests(unittest.TestCase):
    def test_estimates_camera_translation_from_static_texture(self):
        rng = np.random.default_rng(42)
        gray = rng.integers(0, 255, (360, 640), dtype=np.uint8)
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        shifted = cv2.warpAffine(frame, np.float32([[1, 0, 6], [0, 1, -4]]), (640, 360))
        motion = CameraMotion()
        self.assertFalse(motion.estimate(frame, [], 0)[1])
        shift, known = motion.estimate(shifted, [], 0.5)
        self.assertTrue(known)
        np.testing.assert_allclose(shift, [6, -4], atol=0.4)

    def test_textureless_scene_remains_unknown(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        motion = CameraMotion()
        motion.estimate(frame, [], 0)
        self.assertFalse(motion.estimate(frame, [], 0.5)[1])

    def test_long_capture_gap_invalidates_motion(self):
        frame = np.random.default_rng(42).integers(0, 255, (360, 640, 3), dtype=np.uint8)
        motion = CameraMotion(max_gap=1)
        motion.estimate(frame, [], 0)
        self.assertFalse(motion.estimate(frame, [], 5)[1])


class ADBTests(unittest.TestCase):
    def test_touch_coordinates_match_native_capture_and_wait_sends_nothing(self):
        commands = []
        def runner(command, **kwargs):
            commands.append(command)
            self.assertIn("timeout", kwargs)
            return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")
        config = Config().control
        client = ADBClient(config, runner)
        controller = ADBController(client)
        controller.set_frame_shape((900, 1600, 3))
        controller.perform(0)
        self.assertEqual(commands[-1][-2:], [str(round(1600*config.tap_point[0])), str(round(900*config.tap_point[1]))])
        controller.perform(2)
        self.assertIn("swipe", commands[-1])
        count = len(commands)
        controller.perform(4)
        self.assertEqual(len(commands), count)

    def test_adb_error_is_propagated_instead_of_learning_from_failed_input(self):
        runner = lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout=b"", stderr=b"device offline")
        client = ADBClient(runner=runner)
        with self.assertRaisesRegex(RuntimeError, "device offline"):
            client.run("shell", "input", "tap", 100, 100)

    def test_native_png_is_decoded_without_shell_newline_rewriting(self):
        image = np.full((32, 64, 3), 123, dtype=np.uint8)
        _, png = cv2.imencode(".png", image)
        client = SimpleNamespace(run=lambda *args, **kwargs: png.tobytes())
        np.testing.assert_array_equal(ScreenCapture(client).capture(), image)

    def test_timed_out_movement_is_never_automatically_repeated(self):
        runner = Mock(side_effect=subprocess.TimeoutExpired("adb", 10))
        controller = ADBController(ADBClient(runner=runner))
        controller.set_frame_shape((900,1600,3))
        with self.assertRaises(ADBTimeoutError):
            controller.perform(0)
        self.assertEqual(runner.call_count, 1)

    def test_screenshot_timeout_override_leaves_input_timeout_unchanged(self):
        runner = Mock(return_value=SimpleNamespace(returncode=0, stdout=b"ok", stderr=b""))
        client = ADBClient(runner=runner)
        client.run("exec-out", "screencap", "-p", timeout=15)
        self.assertEqual(runner.call_args.kwargs["timeout"], 15)
        client.run("shell", "input", "tap", 10, 10)
        self.assertEqual(runner.call_args.kwargs["timeout"], 10)


class CaptureRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((32,64,3),123,dtype=np.uint8)
        _, png = cv2.imencode(".png",self.image)
        self.png = png.tobytes()
        self.messages, self.delays = [], []

    def capture(self, response):
        client = SimpleNamespace(config=Config().control, run=Mock(side_effect=response))
        capture = ScreenCapture(client, sleeper=self.delays.append, status_callback=self.messages.append)
        return client, capture

    def test_timeout_then_valid_screenshot_recovers(self):
        client, capture = self.capture([ADBTimeoutError("slow"),self.png])
        np.testing.assert_array_equal(capture.capture(),self.image)
        self.assertEqual(client.run.call_count,2)
        self.assertEqual(self.delays,[0.5])
        self.assertIn("1/3",self.messages[0])
        self.assertEqual(client.run.call_args.kwargs["timeout"],15)

    def test_offline_error_then_reconnected_capture_recovers(self):
        client, capture = self.capture([ADBCommandError("device offline"),self.png])
        np.testing.assert_array_equal(capture.capture(),self.image)
        self.assertEqual(client.run.call_count,2)

    def test_empty_and_invalid_pngs_are_retried(self):
        client, capture = self.capture([b"",b"not-a-png",self.png])
        np.testing.assert_array_equal(capture.capture(),self.image)
        self.assertEqual(client.run.call_count,3)

    def test_retries_are_bounded_and_error_explains_connection_check(self):
        client, capture = self.capture(ADBTimeoutError("stalled"))
        with self.assertRaisesRegex(ScreenshotCaptureError,"after 3 attempts") as error:
            capture.capture()
        self.assertEqual(client.run.call_count,3)
        self.assertEqual(len(self.delays),2)
        self.assertIn("shell echo connection-ok",str(error.exception))

    def test_missing_adb_executable_is_not_retried(self):
        client, capture = self.capture(ADBError("ADB was not found"))
        with self.assertRaises(ADBError):
            capture.capture()
        self.assertEqual(client.run.call_count,1)
        self.assertEqual(self.delays,[])


if __name__ == "__main__":
    unittest.main()
