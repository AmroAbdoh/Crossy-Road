"""Fold legacy forced visibility-wait frames into the preceding decision.

The old environment returned a new policy transition during death debounce,
although the only available action was wait. The corrected environment treats
that interval as observation of the preceding action's outcome. Rewards in
that interval are accumulated, just as in the new decision-level step.
"""
import numpy as np

TRANSITION_VERSION = "action_outcomes_v2"


def repair_visibility_credit(memory):
    rows = list(memory)
    repaired = []
    stats = {"original_transitions": len(rows), "repaired_transitions": 0,
             "folded_wait_frames": 0, "reassigned_deaths": 0,
             "recovered_visibility_gaps": 0, "dropped_unanchored_frames": 0,
             "dropped_incomplete_frames": 0}
    index = 0
    while index < len(rows):
        first = rows[index]
        if first[0][0] <= 0.5:
            # The causing action lies outside the saved replay window.
            stats["dropped_unanchored_frames"] += 1
            index += 1
            continue
        if first[4] or first[3][0] > 0.5:
            repaired.append(first)
            index += 1
            continue
        end = index
        reward = float(first[2])
        while not rows[end][4] and rows[end][3][0] <= 0.5 and end+1 < len(rows):
            following = rows[end+1]
            if (following[1] != 4 or following[0][0] > 0.5
                    or not np.array_equal(rows[end][3], following[0])):
                break
            end += 1
            reward += float(rows[end][2])
        last = rows[end]
        if last[4] or last[3][0] > 0.5:
            repaired.append((first[0].copy(), first[1], reward, last[3].copy(), last[4], last[5].copy()))
            stats["folded_wait_frames"] += end-index
            stats["reassigned_deaths"] += int(last[4] and end > index)
            stats["recovered_visibility_gaps"] += int(not last[4] and end > index)
        else:
            # No observed outcome: do not fabricate a reward across an episode
            # reset, interrupted recording, or an unrelated state sequence.
            stats["dropped_incomplete_frames"] += end-index+1
        index = end+1
    stats["repaired_transitions"] = len(repaired)
    return repaired, stats
