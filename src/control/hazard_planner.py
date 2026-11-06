"""Explicit assistance for an imperfect DQN; this is not learned intelligence.

Uses existing YOLO objects, classic-world color evidence and calibrated hop
axes. Traffic checks sweep relative motion instead of checking only a final
box. All interventions and unknown terrain are exposed to the session logger.
"""
from dataclasses import dataclass
import numpy as np
from src.config import ACTION_NAMES
from src.perception.state_extractor import CAR, LOG, LILY, TRAIN_LIGHT, foot
from src.perception.terrain import TerrainInspector

DIRECTIONS = np.array(((0,1),(0,-1),(-1,0),(1,0),(0,0)), dtype=float)


def segment_hits_box(start, end, half_size):
    """Slab intersection for a moving point and an axis-aligned footprint."""
    return segment_box_interval(start,end,half_size) is not None


def segment_box_interval(start,end,half_size):
    """Return the occupied part of a relative-motion segment, or no overlap."""
    start,end,half_size = map(lambda value: np.asarray(value,dtype=float), (start,end,half_size))
    lower,upper = 0.0,1.0
    for coordinate,delta,extent in zip(start,end-start,half_size):
        if abs(delta)<1e-9:
            if abs(coordinate)>extent:
                return None
        else:
            a,b = sorted(((-extent-coordinate)/delta,(extent-coordinate)/delta))
            lower,upper = max(lower,a),min(upper,b)
            if lower>upper:
                return None
    return lower,upper


@dataclass
class Assessment:
    actions: list
    age_seconds: float
    prediction_seconds: float=0.4

    def mask(self, base_mask):
        base = np.asarray(base_mask,dtype=bool)
        mask = base & np.array([item["risk"]<1 for item in self.actions])
        if not mask.any():
            # No action is certified safe. Expose the least-danger fallback;
            # never manufacture an all-false Double DQN bootstrap mask.
            options = np.flatnonzero(base)
            best = min(options,key=lambda action:self.actions[action]["risk"])
            mask[best] = True
        return mask

    def to_dict(self):
        return {"frame_age_seconds":round(self.age_seconds,4),
                "prediction_seconds":round(self.prediction_seconds,4),
                "actions":{name:item for name,item in zip(ACTION_NAMES,self.actions)}}


class HazardPlanner:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.hazard_since = None
        self.escape_side = 2

    def _geometry(self, observation, frame):
        scale = np.array((frame.shape[1],frame.shape[0]),dtype=float)
        p = self.config.perception
        basis = np.column_stack((p.right_vector,p.forward_vector))
        inverse = np.linalg.inv(basis)
        origin = foot(observation.player["bbox"],p.player_foot_fraction)/scale
        return scale,basis,inverse,origin

    def _object(self, obj, scale, inverse, origin):
        box = np.asarray(obj["bbox"],dtype=float)/np.tile(scale,2)
        x1,y1,x2,y2 = box
        # Sprite height is above the road. Approximate its ground footprint
        # after removing the isometric slope across its width.
        right = self.config.perception.right_vector
        slope = abs(right[1]/right[0]) if abs(right[0])>1e-8 else 0.0
        center = np.array(((x1+x2)/2,y2-(x2-x1)*slope/2-(y2-y1)*0.12))
        position = inverse@(center-origin)
        velocity = inverse@np.asarray(obj.get("velocity",(0,0))) if obj.get("velocity_known",False) else np.zeros(2)
        if obj["class"] in (CAR,LOG):velocity[1]=0.0
        # Horizontal extent estimates length along a row, in hop units.
        half_length = max(0.2,(x2-x1)/max(abs(right[0]),0.01)/2)
        return position,velocity,half_length

    def assess(self, observation, frame, *, age_seconds=0.0, reaction_seconds=0.0):
        age = max(0.0,float(age_seconds))
        if observation.player is None:
            return Assessment([{"risk":3.0 if a<4 else 0.0,"reasons":["player_not_visible"],
                                "terrain":"unknown","platform":False} for a in range(5)],age)
        p,a = self.config.perception,self.config.assistance
        scale,basis,inverse,origin = self._geometry(observation,frame)
        terrain = TerrainInspector(frame,observation,p)
        objects = [(obj,*self._object(obj,scale,inverse,origin)) for obj in observation.objects]
        valid_velocity = age <= p.max_tracking_gap
        objects = [(obj,position,velocity if valid_velocity else np.zeros(2),length)
                   for obj,position,velocity,length in objects]
        # A waiting chicken drifts with its current platform.
        drift = np.zeros(2)
        for obj,position,velocity,length in objects:
            if (obj["class"] in (LOG,LILY) and obj["conf"]>=p.support_confidence
                    and abs(position[0])<length and abs(position[1])<0.48):
                drift = velocity
                break
        delay = age+a.input_latency_seconds
        arrival = delay+a.hop_seconds
        prediction=max(a.prediction_seconds,min(1.5,reaction_seconds))
        end_time = delay+prediction
        output=[]
        for action,direction in enumerate(DIRECTIONS):
            risk,reasons = 0.0,[]
            start = drift*delay
            destination = direction+drift*(end_time if action==4 else delay)
            point = origin+basis@destination
            if not (0.035<point[0]<0.965 and 0.23<point[1]<0.96):
                risk=4.0; reasons.append("viewport_edge")
            surface = terrain.classify(point)
            platform=False
            for obj,position,velocity,length in objects:
                if obj["class"] not in (LOG,LILY) or obj["conf"]<p.support_confidence:
                    continue
                future = position+velocity*(end_time if action==4 else arrival)
                if abs(destination[0]-future[0])<max(0.1,length-a.player_radius) and abs(destination[1]-future[1])<0.43:
                    platform=True
                    break
            if surface["kind"]=="water" and not platform:
                risk=max(risk,3.0); reasons.append("water_without_platform")
            # Do not step off a bank onto a road and then discover that the
            # only forward exit is unsupported water. Wait on the bank first.
            if action==0 and surface["kind"]=="road":
                exit_grid=destination+DIRECTIONS[0]
                exit_surface=terrain.classify(origin+basis@exit_grid)
                exit_platform=any(obj["class"] in (LOG,LILY) and obj["conf"]>=p.support_confidence
                    and abs((exit_grid-position-velocity*(end_time+a.hop_seconds))[0])<max(0.1,length-a.player_radius)
                    and abs((exit_grid-position-velocity*(end_time+a.hop_seconds))[1])<0.43
                    for obj,position,velocity,length in objects)
                if exit_surface["kind"]=="water" and not exit_platform:
                    risk=max(risk,1.4);reasons.append("road_exit_is_unsupported_water")
            if surface["kind"]=="unknown":
                risk=max(risk,0.15); reasons.append("terrain_unknown")
            for obj,position,velocity,length in objects:
                if obj["class"]==TRAIN_LIGHT and abs(destination[1]-position[1])<0.65:
                    risk=max(risk,3.2);reasons.append("active_rail_warning")
                if obj["class"] != CAR:
                    continue
                known = obj.get("velocity_known",False) and valid_velocity
                margin = 0.0 if known else a.unknown_car_margin+min(2.0,3.0*delay)
                half = np.array((length+a.player_radius+margin,0.42+a.player_radius))
                landing = destination if action<4 else drift*arrival
                # During a hop and then at the landing tile until the next
                # useful observation. Includes inference/frame/input latency.
                crossing = segment_box_interval(start-position-velocity*delay,
                                            landing-position-velocity*arrival,half)
                holding = segment_box_interval(landing-position-velocity*arrival,
                                           destination-position-velocity*end_time,half)
                if crossing is not None or holding is not None:
                    exposure=((crossing[1]-crossing[0])*(arrival-delay) if crossing is not None else 0.0)
                    exposure+=((holding[1]-holding[0])*(end_time-arrival) if holding is not None else 0.0)
                    # If every route is hazardous, distinguish a short escape
                    # from remaining in the vehicle's path for the full horizon.
                    risk=max(risk,(2.0 if known else 2.2)+min(0.7,exposure*0.75))
                    reasons.append("predicted_car_collision" if known else "nearby_car_motion_unknown")
            if age>p.max_tracking_gap and action<4:
                risk=max(risk,3.5); reasons.append("stale_observation")
            output.append({"risk":round(risk,3),"reasons":sorted(set(reasons)) or ["no_detected_hazard"],
                           "terrain":surface["kind"],"terrain_confidence":surface["confidence"],
                           "platform":platform,"destination":[round(float(v),4) for v in point]})
        return Assessment(output,age,prediction)

    def choose(self, proposed, assessment, base_mask, *, now):
        allowed=assessment.mask(base_mask)
        actions=assessment.actions
        forward_clear=bool(allowed[0] and actions[0]["risk"]<1)
        forward_blocked=not bool(base_mask[0])
        if forward_clear:
            self.hazard_since=None
        elif self.hazard_since is None:
            self.hazard_since=now
        urgent=actions[4]["risk"]>=1
        reason="dqn_proposal_allowed"
        chosen=int(proposed)
        if not allowed[proposed] or (proposed==4 and (urgent or forward_blocked)):
            if forward_clear:
                chosen,reason=0,"escape_current_hazard" if urgent else "forward_gap_clear"
            elif allowed[4] and not urgent and not forward_blocked:
                searched = self.hazard_since is not None and now-self.hazard_since>=self.config.assistance.river_search_seconds
                water = bool({"water_without_platform","road_exit_is_unsupported_water"}&set(actions[0]["reasons"]))
                sides = [side for side in (self.escape_side,5-self.escape_side) if allowed[side]]
                if water and searched and sides:
                    chosen,reason=sides[0],"search_for_platform"
                    self.escape_side=5-chosen
                    self.hazard_since=now
                else:
                    chosen=4
                    reason="wait_for_platform" if water else "wait_for_traffic"
            else:
                options=[index for index in (0,self.escape_side,5-self.escape_side,1,4) if allowed[index]]
                chosen=min(options,key=lambda index:actions[index]["risk"])
                reason="escape_blocked_path" if forward_blocked else "escape_current_hazard"
                if chosen in (2,3):self.escape_side=5-chosen
        if actions[chosen]["risk"]>=1:
            reason="no_safe_option_least_risk"
        elif chosen==4 and not forward_clear and not urgent:
            reason="wait_for_platform" if {"water_without_platform","road_exit_is_unsupported_water"}&set(actions[0]["reasons"]) else "wait_for_traffic"
            if "active_rail_warning" in actions[0]["reasons"]:reason="wait_for_train_warning"
        return {"proposed":int(proposed),"action":int(chosen),"reason":reason,
                "overridden":chosen!=proposed,"urgent":bool(urgent),
                "allowed_mask":allowed.tolist(),"hazards":assessment.to_dict()}
