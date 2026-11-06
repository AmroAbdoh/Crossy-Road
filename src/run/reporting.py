"""Readable episode reports; structured detail remains in JSONL files."""
from src.config import ACTION_NAMES

END_REASONS={"game_over_screen":"Game-over screen confirmed",
             "player_missing_timeout":"Player disappeared (death inferred; cause unknown)",
             "no_verified_progress":"No verified progress; continuing the same game",
             "time_limit":"Time limit; continuing the same game",
             "step_limit":"Step limit; continuing the same game"}
DECISIONS={"dqn_proposal_allowed":"DQN choice passed the checks",
           "dqn_unassisted":"DQN without assistance",
           "wait_for_traffic":"wait for traffic to clear",
           "wait_for_platform":"wait for a landing platform",
           "wait_for_train_warning":"wait outside a detected active rail warning",
           "search_for_platform":"move sideways to look for a platform",
           "escape_current_hazard":"leave a threatened tile",
           "escape_blocked_path":"escape a blocked direction",
           "forward_gap_clear":"move through an observed gap",
           "no_safe_option_least_risk":"no safe option found; chose the least risk"}


def counts_text(counts):
    return "  ".join(f"{name}={count}" for name,count in zip(ACTION_NAMES,counts))


def episode_report(record, recent):
    title="GAME ENDED" if record["terminated"] else "SEGMENT ENDED"
    mode="TRAINING" if record["training"] else "EVALUATION"
    reason=END_REASONS.get(record["terminal_reason"],record["terminal_reason"])
    lines=["", "="*76,
           f"{title} | Game {record['game_index']} | Segment {record['episode']} | {mode}",
           f"End: {reason}",
           f"Survived: {record['game_survival_seconds']:.1f}s | Verified rows: {record['verified_rows']} (estimate) | Decisions: {record['steps']}",
           f"Controller: {record['policy_mode']} | Assistance changed {record['overrides']}/{record['steps']} choices",
           "Actions taken: "+counts_text(record["action_counts"]),
           "DQN proposals: "+counts_text(record["proposed_action_counts"])]
    reasons=record.get("decision_reasons",{})
    interventions=[f"{DECISIONS.get(name,name)}: {count}" for name,count in reasons.items()
                   if name not in {"dqn_proposal_allowed","dqn_unassisted"}]
    if interventions:lines.append("Assistance: "+"; ".join(interventions))
    if recent:
        trail=" | ".join(f"{ACTION_NAMES[item['proposed']]}->{ACTION_NAMES[item['action']]}" if item["overridden"]
                        else ACTION_NAMES[item["action"]] for item in recent[-8:])
        lines.append("Last decisions: "+trail)
        last=recent[-1]
        lines.append("Last decision: "+DECISIONS.get(last["reason"],last["reason"]))
        if last.get("hazards"):
            risks=last["hazards"]["actions"]
            lines.append("Last observed forward risk: "+", ".join(risks["forward"]["reasons"]))
            lines.append("Last observed waiting risk: "+", ".join(risks["wait"]["reasons"]))
    rewards=record.get("reward_components",{})
    lines.append(f"Reward: {record['return']:+.2f}"+(" | "+"  ".join(f"{key}={value:+.2f}" for key,value in rewards.items()) if rewards else ""))
    timing=record.get("mean_timings",{})
    active=record.get("mean_active_loop_seconds",record["mean_step_seconds"])
    lines.append(f"Speed: {active*1000:.0f} ms/live decision | "+
                 "  ".join(f"{key}={value*1000:.0f} ms" for key,value in timing.items()))
    lines.append(f"Observation: player visible {record['player_visible_fraction']:.0%} | motion verified {record['movement_known_fraction']:.0%} | blocked moves {record['blocked_moves']}")
    if record["training"]:
        loss="not started" if record["loss"] is None else f"{record['loss']:.4f}"
        lines.append(f"Learning: +{record['updates_this_segment']} updates this segment | Total {record['learning_steps']:,} | Replay {record['replay_size']:,} | Loss {loss}")
        lines.append(f"Exploration: {record['epsilon']:.0%} | Warm-up remaining: {record['warmup_remaining']:,}")
        if record.get("credit_fix_updates") is not None:
            lines.append(f"Updates since death-credit repair: {record['credit_fix_updates']:,}")
    else:lines.append("Evaluation: no exploration, no learning, checkpoint unchanged.")
    total=sum(record["proposed_action_counts"])
    if total>=8 and max(record["proposed_action_counts"])/total>0.9:
        direction=ACTION_NAMES[max(range(5),key=lambda index:record["proposed_action_counts"][index])]
        lines.append(f"CHECK: DQN proposed {direction} for more than 90% of decisions; learned policy remains biased.")
    if record["movement_known_fraction"]<0.3:
        lines.append("CHECK: little movement could be verified; row estimates and progress rewards may be unreliable.")
    if active>0.6:
        lines.append("CHECK: the observation loop is slow for fast traffic; inspect capture/detection timings.")
    lines.append("="*76)
    return "\n".join(lines)


def save_death_frames(output, game_index, before, after):
    """Bounded diagnostics: first five deaths per run, never training images."""
    import cv2
    directory=output/"death_frames"
    try:
        directory.mkdir(parents=True,exist_ok=True)
        for name,frame in (("before",before),("end",after)):
            if frame is not None:
                cv2.imwrite(str(directory/f"game_{game_index:03d}_{name}.png"),frame)
    except (OSError,cv2.error):
        pass  # Diagnostic failure must not discard gameplay or learning.


def summary_report(summary, output):
    def value(name,unit=""):
        result=summary[name]
        return "n/a" if result is None else f"{result:.1f}{unit}"
    return (f"\nSession finished | Games ended: {summary['completed_games']} | Segments: {summary['segments']}\n"
            f"Average survival: {value('mean_game_survival_seconds','s')} | Average verified rows: {value('mean_game_verified_rows')}\n"
            f"Controller: {summary['policy_mode']} | Assistance changes: {summary['overrides']}\n"
            f"Reports: {output}\n")
