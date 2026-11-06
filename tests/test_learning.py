"""Behavioral regression checks. No emulator or YOLO inference is used."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from src.agent.agent import DQNAgent
from src.config import AgentConfig, Config, PerceptionConfig, load_config
from src.perception.state_extractor import StateExtractor, CAR, LOG, PLAYER, LILY, TRAIN_LIGHT
from src.environment.rewards import EpisodeTracker


SHAPE = (1000, 1000, 3)


def box(cls, x=500, y=500, width=40, height=60, conf=0.95):
    return {"class": cls, "conf": conf, "bbox": (x-width/2, y-height/2, x+width/2, y+height/2)}


def config():
    c = Config()
    c.perception.forward_vector = (0, -0.1)
    c.perception.right_vector = (0.1, 0)
    return c.validate()


class StateTests(unittest.TestCase):
    def test_detection_order_does_not_change_state(self):
        detections = [box(CAR, 300, 400), box(LOG, 600, 700), box(PLAYER), box(CAR, 800, 200)]
        a = StateExtractor().observe(detections, SHAPE, 0).state
        b = StateExtractor().observe(list(reversed(detections)), SHAPE, 0).state
        np.testing.assert_array_equal(a, b)

    def test_left_and_right_hazards_are_distinguishable(self):
        left = StateExtractor().observe([box(PLAYER), box(CAR, 300)], SHAPE, 0).state
        right = StateExtractor().observe([box(PLAYER), box(CAR, 700)], SHAPE, 0).state
        self.assertFalse(np.array_equal(left, right))

    def test_horizontally_separated_log_is_not_support(self):
        extractor = StateExtractor()
        obs = extractor.observe([box(PLAYER), box(LOG, 800, 525, width=100)], SHAPE, 0)
        self.assertFalse(obs.on_log)
        obs = extractor.observe([box(PLAYER), box(LOG, 500, 525, width=100)], SHAPE, 1)
        self.assertTrue(obs.on_log)

    def test_low_confidence_platform_is_not_treated_as_verified_support(self):
        obs = StateExtractor().observe([box(PLAYER), box(LOG, 500, 525, width=100, conf=0.4)], SHAPE, 0)
        self.assertFalse(obs.on_log)

    def test_lily_and_rail_warning_are_observed(self):
        extractor = StateExtractor()
        obs = extractor.observe([box(PLAYER), box(LILY, 500, 525, width=100), box(TRAIN_LIGHT)], SHAPE, 0)
        self.assertTrue(obs.on_lily)
        self.assertEqual(obs.state[10], 1)
        # A missed light in the next frame must not erase its recent history.
        later = extractor.observe([box(PLAYER)], SHAPE, 1)
        self.assertGreater(later.state[10], 0)
        extractor.reset()
        self.assertEqual(extractor.observe([box(PLAYER)], SHAPE, 2).state[10], 0)

    def test_camera_motion_is_removed_from_object_velocity(self):
        extractor = StateExtractor()
        extractor.observe([box(PLAYER), box(CAR, 300)], SHAPE, 0)
        obs = extractor.observe([box(PLAYER, 510), box(CAR, 330)], SHAPE, 0.5,
                                camera_shift=(10, 0), camera_known=True)
        car = next(d for d in obs.objects if d["class"] == CAR)
        self.assertTrue(car["velocity_known"])
        np.testing.assert_allclose(car["velocity"], (0.04, 0))

    def test_unknown_camera_does_not_invent_velocity(self):
        extractor = StateExtractor()
        extractor.observe([box(CAR, 300)], SHAPE, 0)
        obs = extractor.observe([box(CAR, 350)], SHAPE, 0.5)
        self.assertFalse(obs.objects[0]["velocity_known"])

    def test_car_in_another_row_cannot_supply_a_diagonal_velocity(self):
        extractor=StateExtractor()
        extractor.observe([box(PLAYER),box(CAR,300,400)],SHAPE,0)
        obs=extractor.observe([box(PLAYER),box(CAR,315,330)],SHAPE,0.5,camera_known=True)
        self.assertFalse(obs.objects[0]["velocity_known"])

    def test_invalid_boxes_are_ignored_and_absence_is_explicit(self):
        detections = [box(CAR), {"class": 2, "bbox": (0, 0, float("nan"), 10)},
                      {"class": 2, "bbox": (20, 20, 10, 10)}, {}]
        extractor = StateExtractor()
        obs = extractor.observe(detections, SHAPE, 0)
        self.assertIsNone(obs.player)
        self.assertEqual(obs.state[0], 0)
        self.assertTrue(np.isfinite(obs.state).all())
        self.assertEqual(len(obs.state), len(extractor.names))

    def test_resolution_change_discards_temporal_matching(self):
        extractor = StateExtractor()
        extractor.observe([box(CAR)], SHAPE, 0)
        obs = extractor.observe([box(CAR)], (500, 500, 3), 0.5, camera_known=True)
        self.assertFalse(obs.objects[0]["velocity_known"])


class RewardTests(unittest.TestCase):
    def setUp(self):
        self.config = config()
        self.extractor = StateExtractor(self.config.perception)
        self.tracker = EpisodeTracker(self.config)
        self.tracker.reset(0)
        self.previous = self.extractor.observe([box(PLAYER)], SHAPE, 0)

    def step(self, action=0, x=500, y=500, time=None, camera=(0, 0), known=True, detections=None):
        now = self.previous.timestamp+0.5 if time is None else time
        current = self.extractor.observe([box(PLAYER, x, y)] if detections is None else detections,
                                         SHAPE, now, camera, known)
        result = self.tracker.update(self.previous, current, action, SHAPE)
        self.previous = current
        return result

    def test_forward_attempt_against_wall_has_negative_reward(self):
        reward, terminated, truncated, info = self.step()
        self.assertLess(reward, 0)
        self.assertEqual(info["reward_components"]["progress"], 0)
        self.assertTrue(info["blocked"])
        self.assertFalse(terminated or truncated)

    def test_camera_scrolling_does_not_count_as_a_hop(self):
        _, _, _, info = self.step(y=400, camera=(0, -100))
        self.assertEqual(info["verified_rows"], 0)
        self.assertTrue(info["blocked"])

    def test_unknown_movement_does_not_create_progress_or_blocked_penalty(self):
        _, _, _, info = self.step(y=400, known=False)
        self.assertEqual(info["verified_rows"], 0)
        self.assertFalse(info["blocked"])
        self.assertFalse(info["movement_known"])

    def test_backward_forward_loop_cannot_farm_progress(self):
        a = self.step(0, y=400)[3]
        b = self.step(1, y=500)[3]
        c = self.step(0, y=400)[3]
        self.assertEqual([a["new_rows"], b["new_rows"], c["new_rows"]], [1, 0, 0])
        self.assertEqual(c["verified_rows"], 1)

    def test_unobserved_backward_move_cannot_farm_forward_rewards(self):
        self.step(0, y=400)
        self.step(1, y=500, known=False)
        result = self.step(0, y=400)[3]
        self.assertEqual(result["new_rows"], 0)

    def test_wall_direction_is_temporarily_masked_and_clears_after_escape(self):
        self.step()
        self.step()
        self.assertFalse(self.tracker.action_mask()[0])
        self.assertTrue(self.tracker.action_mask()[4])
        self.step(3, x=600)
        self.assertTrue(self.tracker.action_mask().all())

    def test_wall_mask_expires_instead_of_permanently_blocking_a_direction(self):
        self.step()
        self.step()
        for _ in range(self.config.environment.blocked_cooldown_steps):
            self.step(4)
        self.assertTrue(self.tracker.action_mask()[0])

    def test_log_drift_is_not_voluntary_progress(self):
        self.extractor.reset()
        self.previous = self.extractor.observe([box(PLAYER), box(LOG, 500, 525, width=160)], SHAPE, 0)
        _, _, _, info = self.step(4, detections=[box(PLAYER, 550), box(LOG, 550, 525, width=160)])
        self.assertEqual(info["new_rows"], 0)
        self.assertEqual(info["verified_moves"], 0)

    def test_cars_do_not_keep_a_missing_player_alive(self):
        done = False
        for index in range(5):
            _, done, _, info = self.step(4, time=(index+1)*0.5, detections=[box(CAR)])
        self.assertTrue(done)
        self.assertTrue(info["death_inferred"])
        self.assertEqual(info["reward_components"]["death"], -10)

    def test_visible_player_without_cars_remains_alive(self):
        for _ in range(5):
            _, done, _, _ = self.step(4)
            self.assertFalse(done)

    def test_brief_missed_player_is_tolerated_and_recovers(self):
        self.step(4, detections=[])
        self.step(4, detections=[])
        _, done, _, _ = self.step(4)
        self.assertFalse(done)
        self.assertEqual(self.tracker.missing_frames, 0)

    def test_short_wait_and_retreat_are_not_automatically_punished(self):
        wait = self.step(4)[3]["reward_components"]
        backward = self.step(1, y=600)[3]["reward_components"]
        self.assertEqual(wait["stagnation"], 0)
        self.assertEqual(backward["blocked"], 0)
        self.assertEqual(backward["progress"], 0)

    def test_step_limit_is_truncation_without_death_penalty(self):
        self.config.environment.max_episode_steps = 1
        _, terminated, truncated, info = self.step(4)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["reward_components"]["death"], 0)

    def test_stagnation_timeout_is_not_recorded_as_confirmed_death(self):
        _, terminated, truncated, info = self.step(4, time=13, known=False)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["terminal_reason"], "no_verified_progress")
        self.assertLess(info["reward_components"]["stagnation"], 0)


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary.name)/"agent.pt"
        self.config = AgentConfig(hidden_size=8, batch_size=2, learning_starts=4,
                                  replay_capacity=20, train_every=1)
        self.agent = DQNAgent(3, model_path=self.path, config=self.config)

    def tearDown(self):
        self.temporary.cleanup()

    def set_values(self, network, values):
        with torch.no_grad():
            for parameter in network.parameters():
                parameter.zero_()
            network[-1].bias.copy_(torch.tensor(values, dtype=torch.float32))

    def test_double_dqn_selects_online_but_evaluates_with_target(self):
        self.set_values(self.agent.model, [1, 3, 2, 0, 0])
        self.set_values(self.agent.target_model, [20, 5, 30, 0, 0])
        targets = self.agent.double_dqn_targets(torch.zeros((2, 3)), torch.ones(2),
                     torch.tensor([False, True]), torch.ones((2, 5), dtype=torch.bool))
        torch.testing.assert_close(targets, torch.tensor([1+self.config.gamma*5, 1]))

    def test_unavailable_actions_cannot_supply_bootstrap_value(self):
        self.set_values(self.agent.model, [1, 3, 2, 0, 0])
        self.set_values(self.agent.target_model, [20, 5, 30, 0, 0])
        mask = torch.tensor([[True, False, True, True, True]])
        target = self.agent.double_dqn_targets(torch.zeros((1, 3)), torch.ones(1), torch.tensor([False]), mask)
        torch.testing.assert_close(target, torch.tensor([1+self.config.gamma*30]))

    def test_evaluation_has_no_random_exploration_even_during_warmup(self):
        self.set_values(self.agent.model, [1, 3, 2, 0, 0])
        self.assertEqual({self.agent.act(np.zeros(3), explore=False) for _ in range(20)}, {1})
        self.assertEqual(self.agent.environment_steps, 0)

    def test_exploration_respects_mask_and_invalid_masks_fail(self):
        mask = [False, False, False, False, True]
        self.assertEqual({self.agent.act(np.zeros(3), action_mask=mask) for _ in range(20)}, {4})
        with self.assertRaises(ValueError):
            self.agent.act(np.zeros(3), action_mask=[False]*5)

    def test_replay_copies_input_and_rejects_nan(self):
        state = np.zeros(3)
        self.agent.remember(state, 0, 1, state, False)
        state[:] = 99
        np.testing.assert_array_equal(self.agent.memory[0][0], np.zeros(3))
        with self.assertRaises(ValueError):
            self.agent.remember([0, float("nan"), 0], 0, 1, np.zeros(3), False)

    def test_learning_waits_for_warmup_then_updates_only_online_and_soft_target(self):
        for _ in range(3):
            self.agent.remember(np.ones(3), 0, 1, np.zeros(3), False)
        self.assertIsNone(self.agent.replay())
        self.agent.remember(np.ones(3), 0, 1, np.zeros(3), True)
        before = [p.clone() for p in self.agent.target_model.parameters()]
        update = self.agent.replay()
        self.assertTrue(np.isfinite(update["loss"]))
        self.assertEqual(self.agent.learning_steps, 1)
        for old, target, online in zip(before, self.agent.target_model.parameters(), self.agent.model.parameters()):
            torch.testing.assert_close(target, old*(1-self.config.target_tau)+online*self.config.target_tau)
            self.assertIsNone(target.grad)

    def test_offline_update_ignores_action_frequency_without_fabricating_actions(self):
        self.config.train_every = 4
        self.assertIsNone(self.agent.replay(force=True))
        for _ in range(5):
            self.agent.remember(np.ones(3), 0, -1, np.zeros(3), True)
        self.assertIsNone(self.agent.replay())
        self.assertIsNotNone(self.agent.replay(force=True))
        self.assertEqual(self.agent.learning_steps, 1)
        self.assertEqual(self.agent.environment_steps, 5)
        self.assertEqual(len(self.agent.memory), 5)

    def test_checkpoint_round_trip_preserves_replay_and_avoids_another_warmup(self):
        for _ in range(4):
            self.agent.remember(np.ones(3), 0, 1, np.zeros(3), False)
        self.agent.replay()
        self.agent.save()
        restored = DQNAgent(3, model_path=self.path, config=self.config)
        self.assertEqual(restored.environment_steps, 4)
        self.assertEqual(restored.learning_steps, 1)
        self.assertEqual(restored.exploration_rate, restored.epsilon)
        self.assertEqual(restored.warmup_remaining, 0)
        self.assertEqual(len(restored.memory), 4)
        self.assertTrue(restored.replay_was_restored)
        for old, new in zip(self.agent.memory, restored.memory):
            for index in (0, 3, 5):
                np.testing.assert_array_equal(old[index], new[index])
            self.assertEqual(old[1:3], new[1:3])
            self.assertEqual(old[4], new[4])
        for a, b in zip(self.agent.model.parameters(), restored.model.parameters()):
            torch.testing.assert_close(a, b)

    def test_resumed_update_matches_uninterrupted_update(self):
        for action in range(4):
            self.agent.remember(np.full(3,action),action,float(action),np.ones(3),action==3)
        self.agent.replay()
        self.agent.save()
        restored = DQNAgent(3,model_path=self.path,config=self.config)
        for agent in (self.agent,restored):
            agent.remember(np.zeros(3),0,0.5,np.ones(3),False)
        original_update, resumed_update = self.agent.replay(), restored.replay()
        self.assertAlmostEqual(original_update["loss"],resumed_update["loss"],places=7)
        for a,b in zip(self.agent.model.parameters(),restored.model.parameters()):
            torch.testing.assert_close(a,b)

    def test_older_v2_without_replay_keeps_weights_and_reports_refill(self):
        for _ in range(4):
            self.agent.remember(np.ones(3),0,1,np.zeros(3),False)
        self.agent.replay()
        self.agent.save()
        checkpoint = torch.load(self.path,map_location="cpu",weights_only=True)
        checkpoint.pop("replay")
        torch.save(checkpoint,self.path)
        restored = DQNAgent(3,model_path=self.path,config=self.config)
        self.assertEqual(restored.learning_steps,1)
        self.assertEqual(len(restored.memory),0)
        self.assertEqual(restored.warmup_remaining,4)
        self.assertFalse(restored.replay_was_restored)
        for a,b in zip(self.agent.model.parameters(),restored.model.parameters()):
            torch.testing.assert_close(a,b)

    def test_evaluation_skips_replay_decode_and_cannot_overwrite_training_file(self):
        for _ in range(4):
            self.agent.remember(np.ones(3),0,1,np.zeros(3),False)
        self.agent.save()
        before = self.path.read_bytes()
        with patch("src.agent.agent.decode_replay",side_effect=AssertionError("Evaluation must not unpack replay")):
            evaluated = DQNAgent(3,model_path=self.path,config=self.config,require_checkpoint=True)
        self.assertEqual(evaluated.saved_replay_count,4)
        self.assertEqual(len(evaluated.memory),0)
        with self.assertRaisesRegex(RuntimeError,"Evaluation cannot save"):
            evaluated.save()
        self.assertEqual(self.path.read_bytes(),before)

    def test_corrupt_replay_is_rejected_instead_of_silently_used(self):
        self.agent.remember(np.ones(3),0,1,np.zeros(3),False)
        self.agent.save()
        checkpoint = torch.load(self.path,map_location="cpu",weights_only=True)
        checkpoint["replay"]["count"] = 2
        torch.save(checkpoint,self.path)
        with self.assertRaisesRegex(ValueError,"Invalid saved replay memory"):
            DQNAgent(3,model_path=self.path,config=self.config)

    def test_old_checkpoint_is_rejected_with_actionable_error(self):
        torch.save({"model": {}, "epsilon": 0.05}, self.path)
        with self.assertRaisesRegex(ValueError, "old/incompatible"):
            DQNAgent(3, model_path=self.path, config=self.config)

    def test_schema_and_training_configuration_changes_are_rejected(self):
        self.agent.save()
        with self.assertRaisesRegex(ValueError, "schema"):
            DQNAgent(4, model_path=self.path, config=self.config)
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            DQNAgent(3, model_path=self.path, config=replace(self.config, gamma=0.9))

    def test_fresh_agent_cannot_overwrite_existing_checkpoint(self):
        self.agent.save()
        with self.assertRaises(FileExistsError):
            DQNAgent(3, model_path=self.path, config=self.config, resume=False)


class ConfigTests(unittest.TestCase):
    def test_default_config_loads(self):
        self.assertEqual(load_config("config/default.json").perception.nearest_objects, 4)

    def test_degenerate_geometry_and_invalid_replay_settings_fail(self):
        c = Config()
        c.perception.right_vector = c.perception.forward_vector
        with self.assertRaises(ValueError):
            c.validate()
        c = Config()
        c.agent.learning_starts = 1
        with self.assertRaises(ValueError):
            c.validate()


if __name__ == "__main__":
    unittest.main()
