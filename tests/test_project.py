"""Tests that run without the emulator:  python -m unittest discover -s tests"""
from pathlib import Path
import gzip
import struct
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from src.agent.agent import DQNAgent
from src.agent import agent as agent_module
from src.capture.screen_capture import decode_raw
from src.control import adb_control
from src.control.safety import SafetyCheck
from src.environment import environment
from src.perception.state_extractor import STATE_SIZE, StateExtractor
from src.run.game import play_game
from src.settings import BACKWARD, CAR, FORWARD, LEFT, PLAYER, RIGHT, TRAIN_LIGHT, WAIT

ALL = np.ones(5, dtype=bool)
GRASS, ROAD, WATER = (60, 200, 130), (90, 90, 90), (220, 180, 60)     # BGR colours
CHICKEN = {"class": PLAYER, "conf": 0.9, "bbox": (770, 580, 830, 700)}


def picture(color):
    return np.full((900, 1600, 3), color, dtype=np.uint8)


def risks_for(frame, *objects):
    safety = SafetyCheck()
    observation = StateExtractor().observe([CHICKEN, *objects], frame.shape, 0.0, np.zeros(2), False)
    return safety, safety.find_risks(observation, frame, 0.1, 0.5)


class SafetyTests(unittest.TestCase):
    def test_empty_grass_is_safe(self):
        safety, risks = risks_for(picture(GRASS))
        self.assertTrue((risks < 1).all())
        self.assertEqual(safety.choose(FORWARD, risks, ALL, 0), FORWARD)

    def test_does_not_jump_into_water(self):
        safety, risks = risks_for(picture(WATER))
        self.assertGreaterEqual(risks[FORWARD], 3)

    def test_does_not_hop_in_front_of_a_car(self):
        car = {"class": CAR, "conf": 0.9, "bbox": (780, 480, 900, 610)}
        safety, risks = risks_for(picture(ROAD), car)
        self.assertGreaterEqual(risks[FORWARD], 2)
        self.assertNotEqual(safety.choose(FORWARD, risks, ALL, 0), FORWARD)

    def test_stops_for_a_train_light(self):
        light = {"class": TRAIN_LIGHT, "conf": 0.9, "bbox": (800, 480, 830, 600)}
        self.assertGreaterEqual(risks_for(picture(GRASS), light)[1][FORWARD], 3)

    def test_there_is_always_one_allowed_move(self):
        allowed = SafetyCheck().allowed(np.array([3, 2.5, 4, 4, 2.7]), ALL)
        self.assertEqual(np.flatnonzero(allowed).tolist(), [BACKWARD])


class SmallTests(unittest.TestCase):
    def test_state_has_159_numbers(self):
        state = StateExtractor().observe([CHICKEN], (900, 1600, 3), 0.0, np.zeros(2), False).state
        self.assertEqual((STATE_SIZE, state.shape), (159, (159,)))

    def test_fast_screenshot_colors(self):
        raw = gzip.compress(struct.pack("<4I", 2, 1, 1, 0) + bytes([255, 0, 0, 255, 0, 0, 255, 255]))
        self.assertEqual(decode_raw(raw).tolist(), [[[0, 0, 255], [255, 0, 0]]])

    def test_commands_for_each_action(self):
        with patch.object(adb_control, "run_adb") as run:
            for action in (FORWARD, BACKWARD, LEFT, RIGHT, WAIT):
                adb_control.do_action(action, (900, 1600, 3))
        kinds = [call.args[2] for call in run.call_args_list]
        self.assertEqual(kinds, ["tap", "touchscreen", "touchscreen", "touchscreen"])

    def test_trained_agent_loads(self):
        self.assertGreater(DQNAgent().updates, 2000)


class FakeGame:
    """A small pretend emulator. The chicken dies after a number of actions."""

    def __init__(self, lives):
        self.lives, self.left, self.over, self.replays = lives, lives, True, 0

    def screen(self):
        frame = picture(GRASS)
        if self.over:                                    # gold button with a white triangle
            cv2.rectangle(frame, (640, 700), (960, 840), (60, 190, 250), -1)
            cv2.fillPoly(frame, [np.array([(770, 725), (770, 815), (850, 770)])], (255, 255, 255))
        else:                                            # blue button with two white bars
            cv2.rectangle(frame, (1450, 90), (1550, 190), (230, 190, 70), -1)
            for x in (1478, 1504):
                cv2.rectangle(frame, (x, 118), (x + 16, 162), (255, 255, 255), -1)
        return frame

    def detect(self, frame):
        return [] if self.over else [CHICKEN]

    def action(self, action, shape):
        self.left -= 1
        self.over = self.left == 0

    def tap(self, point, shape):
        self.over, self.left = False, self.lives
        self.replays += 1


class GameTests(unittest.TestCase):
    def test_play_die_replay_train_and_save(self):
        game, folder = FakeGame(6), tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        with (patch.object(environment, "Detector", lambda: game),
              patch.object(environment, "capture_frame", game.screen),
              patch.object(environment, "do_action", game.action),
              patch.object(environment, "tap", game.tap),
              patch.object(agent_module, "WARMUP", 8), patch.object(agent_module, "BATCH_SIZE", 8)):
            files = Path(folder.name, "agent.pt"), Path(folder.name, "memory.npz")
            agent, env, safety = DQNAgent(*files), environment.CrossyEnv(), SafetyCheck()
            for _ in range(3):
                _, died = play_game(env, agent, safety, train=True)
                self.assertTrue(died)
        self.assertEqual((game.replays, agent.steps), (3, 18))
        self.assertGreater(agent.updates, 0)
        self.assertEqual([m[4] for m in agent.memory], ([False] * 5 + [True]) * 3)
        agent.save()
        again = DQNAgent(*files)
        again.load_memory()
        self.assertEqual((again.steps, again.updates, len(again.memory)), (18, agent.updates, 18))


if __name__ == "__main__":
    unittest.main()
