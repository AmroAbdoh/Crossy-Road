"""Exercise the actual training/evaluation runner without the real-time game."""
from contextlib import redirect_stdout
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from src.config import Config
from src.perception.state_extractor import feature_names, StateExtractor
from src.run.session import run_session, UntrainedCheckpointError


class ScriptedEnvironment:
    instances = []

    def __init__(self, config, **kwargs):
        self.state = np.zeros(len(feature_names(config.perception)), dtype=np.float32)
        self.extractor=StateExtractor(config.perception)
        self.frame=np.zeros((1000,1000,3),dtype=np.uint8)
        self.clock=time.monotonic
        self.observation=self.extractor.observe([],self.frame.shape,self.clock())
        self.closed = False
        self.game = 0
        self.instances.append(self)

    def reset(self):
        self.game += 1
        self.steps = 0
        return self.state.copy(), {"action_mask": np.ones(5, dtype=bool), "continuation": False}

    def step(self, action, *, urgent=False):
        self.steps += 1
        terminated = self.steps == 3
        info = {"executed_action": action, "action_mask": np.ones(5, dtype=bool),
                "movement_known": True, "player_visible": not terminated,
                "step_seconds": 0.25, "verified_rows": 1, "survival_seconds": self.steps*0.25,
                "blocked_moves": 0, "verified_moves": 1, "terminal_reason": "player_missing_timeout" if terminated else None,
                "death_inferred": terminated, "game_index": self.game,
                "game_survival_seconds": self.steps*0.25, "segment_verified_rows": 1}
        return self.state.copy(), -10.0 if terminated else 0.1, terminated, False, info

    def close(self):
        self.closed = True


class SessionTests(unittest.TestCase):
    def test_second_training_session_learns_immediately_from_restored_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = Config()
            config.agent.hidden_size = 8
            config.agent.learning_starts = config.agent.batch_size = 2
            config.agent.train_every = 1
            config.agent.model_path = str(root/"agent.pt")
            configuration = root/"config.json"
            configuration.write_text(json.dumps(asdict(config)),encoding="utf-8")
            args = SimpleNamespace(config=str(configuration),model=None,episodes=2,max_steps=None,output=str(root/"first"))
            with patch("src.environment.CrossyEnv",ScriptedEnvironment),redirect_stdout(io.StringIO()):
                run_session(args,training=True)
                args.episodes, args.output = 1, str(root/"second")
                run_session(args,training=True)
            records = [json.loads(line) for line in (root/"second/episodes.jsonl").read_text().splitlines()]
            self.assertEqual(records[0]["environment_steps"],9)
            self.assertEqual(records[0]["learning_steps"],8)
            self.assertEqual(records[0]["warmup_remaining"],0)
            self.assertEqual(records[0]["replay_size"],9)

    def test_zero_update_checkpoint_is_rejected_before_emulator_or_output_creation(self):
        from src.agent.agent import DQNAgent
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = Config()
            config.agent.hidden_size = 8
            config.agent.model_path = str(root/"untrained.pt")
            names = feature_names(config.perception)
            agent = DQNAgent(len(names),config=config.agent,observation_names=names)
            agent.environment_steps = 641
            agent.save()
            before = hashlib.sha256((root/"untrained.pt").read_bytes()).hexdigest()
            configuration = root/"config.json"
            configuration.write_text(json.dumps(asdict(config)),encoding="utf-8")
            args = SimpleNamespace(config=str(configuration),model=None,episodes=1,max_steps=None,output=str(root/"evaluation"))
            with patch("src.environment.CrossyEnv") as environment:
                with self.assertRaisesRegex(UntrainedCheckpointError,"641 collected steps but zero learning updates"):
                    run_session(args,training=False)
                environment.assert_not_called()
            self.assertFalse((root/"evaluation").exists())
            self.assertEqual(hashlib.sha256((root/"untrained.pt").read_bytes()).hexdigest(),before)

    def test_training_saves_resumable_model_and_evaluation_does_not_modify_it(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = Config()
            config.agent.hidden_size = 8
            config.agent.learning_starts = config.agent.batch_size = 2
            config.agent.train_every = 1
            config.agent.model_path = str(root/"agent.pt")
            configuration = root/"config.json"
            configuration.write_text(json.dumps(asdict(config)), encoding="utf-8")
            args = SimpleNamespace(config=str(configuration), model=None, episodes=2, max_steps=None, output=str(root/"train"))
            terminal=io.StringIO()
            with patch("src.environment.CrossyEnv", ScriptedEnvironment), redirect_stdout(terminal):
                run_session(args, training=True)
            self.assertIn("GAME ENDED",terminal.getvalue())
            self.assertIn("Actions taken:",terminal.getvalue())
            self.assertIn("DQN proposals:",terminal.getvalue())
            self.assertIn("death inferred; cause unknown",terminal.getvalue())
            self.assertTrue((root/"train/games.txt").is_file())
            decisions=[json.loads(line) for line in (root/"train/decisions.jsonl").read_text().splitlines()]
            self.assertEqual(len(decisions),6)
            self.assertTrue(all("reason" in decision and "proposed" in decision and "action" in decision for decision in decisions))
            self.assertTrue(ScriptedEnvironment.instances[-1].closed)
            records = [json.loads(line) for line in (root/"train/episodes.jsonl").read_text().splitlines()]
            self.assertEqual(len(records), 2)
            self.assertEqual(records[-1]["environment_steps"], 6)
            self.assertGreater(records[-1]["learning_steps"], 0)
            summary = json.loads((root/"train/summary.json").read_text())
            self.assertEqual(summary["completed_games"], 2)
            original = hashlib.sha256((root/"agent.pt").read_bytes()).hexdigest()
            args.output = str(root/"evaluate")
            with patch("src.environment.CrossyEnv", ScriptedEnvironment), redirect_stdout(io.StringIO()):
                run_session(args, training=False)
            self.assertEqual(hashlib.sha256((root/"agent.pt").read_bytes()).hexdigest(), original)
            evaluated = [json.loads(line) for line in (root/"evaluate/episodes.jsonl").read_text().splitlines()]
            self.assertTrue(all(record["epsilon"] == 0 for record in evaluated))
            self.assertTrue(all(record["environment_steps"] == 6 for record in evaluated))
            self.assertTrue(ScriptedEnvironment.instances[-1].closed)


if __name__ == "__main__":
    unittest.main()
