"""Regression tests for the real replay bug: deaths attached to forced waits."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from src.agent.agent import DQNAgent
from src.agent.credit import TRANSITION_VERSION, repair_visibility_credit
from src.config import AgentConfig


VISIBLE = np.array([1,0],dtype=np.float32)
MISSING_A = np.array([0,1],dtype=np.float32)
MISSING_B = np.array([0,2],dtype=np.float32)
DEAD = np.array([0,3],dtype=np.float32)
WAIT_ONLY = np.array([0,0,0,0,1],dtype=bool)
ALL_ACTIONS = np.ones(5,dtype=bool)


class CreditTests(unittest.TestCase):
    def chain(self):
        return [(VISIBLE,0,0.0,MISSING_A,False,WAIT_ONLY),
                (MISSING_A,4,0.0,MISSING_B,False,WAIT_ONLY),
                (MISSING_B,4,-10.0,DEAD,True,WAIT_ONLY)]

    def test_death_on_forced_wait_is_folded_into_forward_action(self):
        repaired,stats = repair_visibility_credit(self.chain())
        self.assertEqual(len(repaired),1)
        self.assertEqual(repaired[0][1],0)
        self.assertEqual(repaired[0][2],-10)
        self.assertTrue(repaired[0][4])
        np.testing.assert_array_equal(repaired[0][0],VISIBLE)
        np.testing.assert_array_equal(repaired[0][3],DEAD)
        self.assertEqual(stats["reassigned_deaths"],1)
        self.assertEqual(stats["folded_wait_frames"],2)

    def test_real_wait_when_player_is_visible_keeps_its_death_penalty(self):
        repaired,stats = repair_visibility_credit([(VISIBLE,4,-10.0,DEAD,True,WAIT_ONLY)])
        self.assertEqual(repaired[0][1],4)
        self.assertEqual(repaired[0][2],-10)
        self.assertEqual(stats["reassigned_deaths"],0)

    def test_temporary_occlusion_does_not_become_a_death(self):
        visible_next=np.array([1,5],dtype=np.float32)
        rows=[(VISIBLE,3,0.0,MISSING_A,False,WAIT_ONLY),
              (MISSING_A,4,0.01,visible_next,False,ALL_ACTIONS)]
        repaired,stats=repair_visibility_credit(rows)
        self.assertEqual(len(repaired),1)
        self.assertEqual(repaired[0][1],3)
        self.assertAlmostEqual(repaired[0][2],0.01)
        self.assertFalse(repaired[0][4])
        np.testing.assert_array_equal(repaired[0][5],ALL_ACTIONS)
        self.assertEqual(stats["recovered_visibility_gaps"],1)

    def test_incomplete_visibility_gap_is_not_given_a_fabricated_outcome(self):
        repaired,stats=repair_visibility_credit(self.chain()[:2])
        self.assertEqual(repaired,[])
        self.assertEqual(stats["dropped_incomplete_frames"],2)

    def test_episode_boundary_cannot_attach_a_different_games_death(self):
        unrelated=np.array([0,99],dtype=np.float32)
        rows=[self.chain()[0],(unrelated,4,-10.0,DEAD,True,WAIT_ONLY)]
        repaired,stats=repair_visibility_credit(rows)
        self.assertEqual(repaired,[])
        self.assertEqual(stats["reassigned_deaths"],0)

    def test_unanchored_forced_wait_is_discarded(self):
        repaired,stats=repair_visibility_credit(self.chain()[1:])
        self.assertEqual(repaired,[])
        self.assertEqual(stats["dropped_unanchored_frames"],2)

    def test_legacy_replay_is_migrated_once_and_weights_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"legacy.pt"
            config=AgentConfig(hidden_size=8,batch_size=2,learning_starts=4,replay_capacity=20)
            names=("player_visible","example")
            agent=DQNAgent(2,model_path=path,config=config,observation_names=names)
            for row in self.chain():agent.remember(*row)
            agent.learning_steps=20
            agent.save()
            checkpoint=torch.load(path,map_location="cpu",weights_only=True)
            checkpoint.pop("transition_version")
            torch.save(checkpoint,path)
            restored=DQNAgent(2,model_path=path,config=config,observation_names=names)
            self.assertEqual(len(restored.memory),1)
            self.assertEqual(restored.memory[0][1],0)
            self.assertEqual(restored.memory[0][2],-10)
            self.assertEqual(restored.credit_repair_started_at,20)
            for before,after in zip(agent.model.parameters(),restored.model.parameters()):
                torch.testing.assert_close(before,after)
            restored.save()
            self.assertEqual(torch.load(path,weights_only=True)["transition_version"],TRANSITION_VERSION)
            twice=DQNAgent(2,model_path=path,config=config,observation_names=names)
            self.assertIsNone(twice.replay_credit_repair)
            self.assertEqual(len(twice.memory),1)
            self.assertEqual(twice.credit_repair_started_at,20)


if __name__ == "__main__":
    unittest.main()
