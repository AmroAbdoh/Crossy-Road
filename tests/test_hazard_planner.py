"""Meaningful traffic/river cases absent from the forward-only replay."""
import unittest
import numpy as np
from src.config import Config
from src.control.hazard_planner import HazardPlanner,segment_hits_box
from src.perception.state_extractor import StateExtractor,CAR,LOG,TRAIN_LIGHT


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.config=Config()
        self.config.perception.forward_vector=(0,-0.1)
        self.config.perception.right_vector=(0.1,0)
        self.planner=HazardPlanner(self.config)
        self.frame=np.full((1000,1000,3),(70,190,125),dtype=np.uint8)
        self.player={"class":2,"conf":0.95,"bbox":(485,650,515,700)}
        self.base=np.ones(5,dtype=bool)

    def object(self,cls,r=0,f=1,width=80):
        x,y=500+r*100,695-f*100
        height=60
        return {"class":cls,"conf":0.95,"bbox":(x-width/2,y-height*0.88,x+width/2,y+height*0.12)}

    def assess(self,objects=(),velocities=None,age=0):
        obs=StateExtractor(self.config.perception).observe([self.player,*objects],self.frame.shape,0)
        for obj in obs.objects:
            if velocities is not None:
                obj["velocity"]=np.array(velocities,dtype=float)
                obj["velocity_known"]=True
        return self.planner.assess(obs,self.frame,age_seconds=age)

    def test_clear_forward_is_allowed(self):
        assessment=self.assess()
        result=self.planner.choose(0,assessment,self.base,now=0)
        self.assertEqual(result["action"],0)
        self.assertFalse(result["overridden"])
        self.assertEqual(assessment.actions[0]["terrain"],"grass")

    def test_car_in_forward_tile_causes_a_wait_on_safe_grass(self):
        assessment=self.assess([self.object(CAR)],velocities=(0,0))
        self.assertFalse(assessment.mask(self.base)[0])
        self.assertTrue(assessment.mask(self.base)[4])
        result=self.planner.choose(0,assessment,self.base,now=0)
        self.assertEqual(result["action"],4)
        self.assertEqual(result["reason"],"wait_for_traffic")

    def test_fast_car_is_detected_crossing_between_observation_endpoints(self):
        assessment=self.assess([self.object(CAR,r=3)],velocities=(-0.8,0))
        self.assertIn("predicted_car_collision",assessment.actions[0]["reasons"])
        self.assertFalse(assessment.mask(self.base)[0])
        self.assertTrue(assessment.mask(self.base)[4])

    def test_wait_is_overridden_when_traffic_is_approaching_current_tile(self):
        assessment=self.assess([self.object(CAR,r=1.8,f=0)],velocities=(-0.5,0))
        self.assertFalse(assessment.mask(self.base)[4])
        self.assertTrue(assessment.mask(self.base)[0])
        result=self.planner.choose(4,assessment,self.base,now=0)
        self.assertEqual(result["action"],0)
        self.assertTrue(result["urgent"])
        self.assertEqual(result["reason"],"escape_current_hazard")

    def test_car_in_another_row_does_not_make_safe_grass_unsafe(self):
        assessment=self.assess([self.object(CAR,f=3)],velocities=(-0.8,0))
        self.assertTrue(assessment.mask(self.base)[0])
        self.assertTrue(assessment.mask(self.base)[4])

    def test_noisy_forward_velocity_cannot_make_a_car_drive_between_rows(self):
        assessment=self.assess([self.object(CAR,f=3)],velocities=(0,0.5))
        self.assertTrue(assessment.mask(self.base)[0])
        self.assertTrue(assessment.mask(self.base)[4])

    def test_least_risk_fallback_prefers_short_exposure_escape_over_waiting(self):
        assessment=self.assess([self.object(CAR,r=0,f=0)],velocities=(0,0))
        self.assertGreater(assessment.actions[4]["risk"],assessment.actions[0]["risk"])
        result=self.planner.choose(4,assessment,self.base,now=0)
        self.assertNotEqual(result["action"],4)
        self.assertEqual(result["reason"],"no_safe_option_least_risk")

    def test_water_without_platform_is_rejected_but_waiting_on_bank_is_allowed(self):
        self.frame[:640]=(240,190,65)
        assessment=self.assess()
        self.assertEqual(assessment.actions[0]["terrain"],"water")
        self.assertFalse(assessment.mask(self.base)[0])
        result=self.planner.choose(0,assessment,self.base,now=0)
        self.assertEqual(result["action"],4)
        self.assertEqual(result["reason"],"wait_for_platform")

    def test_supported_water_tile_is_allowed(self):
        self.frame[:640]=(240,190,65)
        assessment=self.assess([self.object(LOG,width=150)],velocities=(0,0))
        self.assertTrue(assessment.actions[0]["platform"])
        self.assertTrue(assessment.mask(self.base)[0])

    def test_waiting_on_a_moving_log_accounts_for_player_drift(self):
        self.frame[:]=(240,190,65)
        assessment=self.assess([self.object(LOG,f=0,width=150)],velocities=(0.1,0))
        self.assertTrue(assessment.actions[4]["platform"])
        self.assertTrue(assessment.mask(self.base)[4])

    def test_after_car_clears_forward_is_allowed_again(self):
        blocked=self.assess([self.object(CAR)],velocities=(0,0))
        self.assertEqual(self.planner.choose(0,blocked,self.base,now=0)["action"],4)
        clear=self.assess([self.object(CAR,r=-4)],velocities=(-0.5,0))
        self.assertEqual(self.planner.choose(0,clear,self.base,now=1)["action"],0)

    def test_blocked_forward_can_escape_without_choosing_masked_direction(self):
        self.base[0]=False
        result=self.planner.choose(4,self.assess(),self.base,now=0)
        self.assertIn(result["action"],(1,2,3))
        self.assertEqual(result["reason"],"escape_blocked_path")

    def test_river_wait_does_not_continue_indefinitely_when_safe_sidesteps_exist(self):
        self.frame[:640]=(240,190,65)
        assessment=self.assess()
        self.planner.choose(0,assessment,self.base,now=0)
        result=self.planner.choose(0,assessment,self.base,now=2)
        self.assertIn(result["action"],(2,3))
        self.assertEqual(result["reason"],"search_for_platform")

    def test_unknown_terrain_is_explicit_and_not_reported_as_grass(self):
        self.frame[:]=0
        assessment=self.assess()
        self.assertEqual(assessment.actions[0]["terrain"],"unknown")
        self.assertIn("terrain_unknown",assessment.actions[0]["reasons"])

    def test_stale_frame_does_not_trigger_blind_forward_move(self):
        assessment=self.assess(age=2)
        result=self.planner.choose(0,assessment,self.base,now=2)
        self.assertEqual(result["action"],4)
        self.assertIn("stale_observation",assessment.actions[0]["reasons"])

    def test_all_hazardous_keeps_a_fallback_and_reports_that_it_is_unsafe(self):
        self.frame[:]=(240,190,65)
        assessment=self.assess()
        self.assertTrue(assessment.mask(self.base).any())
        result=self.planner.choose(0,assessment,self.base,now=0)
        self.assertEqual(result["reason"],"no_safe_option_least_risk")

    def test_sweep_detects_a_fast_crossing_but_not_parallel_other_lane(self):
        self.assertTrue(segment_hits_box((-3,0),(3,0),(0.5,0.5)))
        self.assertFalse(segment_hits_box((-3,1),(3,1),(0.5,0.5)))

    def test_prediction_covers_the_real_reaction_delay(self):
        objects=[self.object(CAR,r=4.5,f=0)]
        obs=StateExtractor(self.config.perception).observe([self.player,*objects],self.frame.shape,0)
        obs.objects[0].update(velocity=np.array((-0.5,0)),velocity_known=True)
        short=self.planner.assess(obs,self.frame)
        delayed=self.planner.assess(obs,self.frame,reaction_seconds=0.9)
        self.assertTrue(short.mask(self.base)[4])
        self.assertFalse(delayed.mask(self.base)[4])
        self.assertEqual(delayed.prediction_seconds,0.9)

    def test_waits_on_bank_before_entering_a_road_with_no_water_exit(self):
        self.frame[:550]=(240,190,65)
        self.frame[550:640]=(90,85,80)
        assessment=self.assess()
        self.assertIn("road_exit_is_unsupported_water",assessment.actions[0]["reasons"])
        result=self.planner.choose(0,assessment,self.base,now=0)
        self.assertEqual(result["action"],4)
        self.assertEqual(result["reason"],"wait_for_platform")

    def test_detected_rail_warning_blocks_entry_but_allows_escape_from_track(self):
        ahead=self.assess([self.object(TRAIN_LIGHT,r=-2,f=1)])
        self.assertFalse(ahead.mask(self.base)[0])
        self.assertTrue(ahead.mask(self.base)[4])
        current=self.assess([self.object(TRAIN_LIGHT,r=-2,f=0)])
        result=self.planner.choose(4,current,self.base,now=0)
        self.assertTrue(result["urgent"])
        self.assertEqual(result["action"],0)


if __name__=="__main__":unittest.main()
