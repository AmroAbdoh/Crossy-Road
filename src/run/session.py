"""Shared train/evaluation loop and machine-readable episode metrics."""
import argparse
from datetime import datetime, timezone
import json
import statistics
import time
from collections import Counter
from src.config import ACTION_NAMES, load_config, project_path
from src.control.hazard_planner import HazardPlanner
from src.run.reporting import episode_report, summary_report, save_death_frames


class UntrainedCheckpointError(ValueError):
    pass


def assess_hazards(env,planner):
    observed=sum(getattr(env,"observation_timings",{}).values())
    return planner.assess(env.observation,env.frame,
        age_seconds=max(0.0,env.clock()-env.observation.timestamp),
        reaction_seconds=observed+planner.config.control.step_seconds)


def parser(description):
    result = argparse.ArgumentParser(description=description)
    result.add_argument("--config", default="config/default.json")
    result.add_argument("--model", help="v2 checkpoint path, relative to the project root")
    result.add_argument("--episodes", type=int, default=100)
    result.add_argument("--max-steps", type=int, help="Override the configured per-episode step limit")
    result.add_argument("--output", help="Metrics directory relative to the project root")
    result.add_argument("--save-every", type=int, default=10, help="Autosave training every N segments; Ctrl+C also saves")
    result.add_argument("--policy", choices=("assisted","dqn"), default="assisted",
                        help="assisted checks traffic/terrain before acting; dqn measures the unassisted network")
    result.add_argument("--log-format", choices=("pretty","json","both"), default="pretty",
                        help="Terminal output; detailed JSONL files are always saved")
    return result


def run_session(args, training):
    from src.agent.agent import DQNAgent
    from src.environment import CrossyEnv
    config = load_config(args.config)
    from src.runtime import configure_runtime
    configure_runtime(config)
    policy_mode=getattr(args,"policy","assisted")
    log_format=getattr(args,"log_format","pretty")
    planner=HazardPlanner(config) if policy_mode=="assisted" else None
    if args.episodes < 1:
        raise ValueError("episodes must be positive")
    save_every = getattr(args, "save_every", 10)
    if save_every < 1:
        raise ValueError("save-every must be positive")
    if args.max_steps is not None:
        config.environment.max_episode_steps = args.max_steps
    if args.model:
        config.agent.model_path = args.model
    config.validate()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = project_path(args.output) if args.output else project_path(f"experiments/rl/{'train' if training else 'evaluate'}_{stamp}")
    # Construct the agent before hardware so an incompatible checkpoint fails early.
    from src.perception.state_extractor import feature_names
    names = feature_names(config.perception)
    agent = DQNAgent(len(names), config=config.agent, observation_names=names,
                     require_checkpoint=not training)
    if training:agent.behavior_mode=policy_mode
    if not training and agent.learning_steps == 0:
        raise UntrainedCheckpointError(
            f"The checkpoint has {agent.environment_steps} collected steps but zero learning updates. "
            "Its untrained predictions can repeat one direction. Run "
            "'python -m src.agent.train_rl --episodes 1000' and wait until learning_steps increases. "
            "New checkpoints preserve replay; older files without it require a one-time refill."
        )
    output.mkdir(parents=True, exist_ok=True)
    (output/"config.json").write_text(json.dumps(config.to_dict(), indent=2)+"\n", encoding="utf-8")
    (output/"session.json").write_text(json.dumps({"training":training,"policy_mode":policy_mode,
        "checkpoint":str(agent.model_path),"log_format":log_format},indent=2)+"\n",encoding="utf-8")
    print(f"[controller] {policy_mode} | CPU threads: {config.runtime.cpu_threads} | Reports: {output}",flush=True)
    if planner:
        print("[controller] Assisted gameplay: DQN proposals are checked against predicted traffic and classic-world water/platform evidence. "
              "Results measure the combined controller. Use --policy dqn for the network alone.",flush=True)
    if training:
        print(f"[agent] Saved actions: {agent.environment_steps}; learning updates: {agent.learning_steps}; "
              f"replay restored: {len(agent.memory)}; warm-up remaining: {agent.warmup_remaining}.", flush=True)
        if agent.replay_credit_repair is not None:
            print(f"[agent] Repaired legacy death credit: {json.dumps(agent.replay_credit_repair)}", flush=True)
        if agent.environment_steps and not agent.replay_was_restored:
            print("[agent] This older checkpoint has no saved experience. Its weights are kept; "
                  "new checkpoints will preserve the replay collected from now on.", flush=True)
    elif agent.learning_steps < 100:
        print(f"[evaluation] Early checkpoint: only {agent.learning_steps} learning updates. "
              "A positive count means training started, not that a useful policy was learned. "
              "Evaluation remains greedy and may strongly prefer one direction.", flush=True)
    if not training and agent.loaded_transition_version is None:
        print("[evaluation] This checkpoint predates the death-credit fix. Evaluation preserves its weights; "
              "it does not repair or retrain them. Its update count includes learning from incorrectly assigned deaths.", flush=True)
    records, best_key, env = [], None, None
    saved_death_games=0
    try:
        env = CrossyEnv(config, status_callback=lambda message: print(f"[reset] {message}", flush=True))
        for episode in range(args.episodes):
            state, reset_info = env.reset()
            mask = reset_info["action_mask"]
            if planner:planner.reset()
            updates_before=agent.learning_steps
            total_reward, losses, known_moves, visible_frames, steps = 0.0, [], 0, 0, 0
            latencies, action_counts = [], [0]*5
            active_latencies,loop_latencies=[],[]
            proposed_counts, recent, overrides = [0]*5, [], 0
            decision_reasons,reward_components,timing_totals=Counter(),Counter(),Counter()
            while True:
                decision_started=time.perf_counter()
                action = agent.act(state, explore=training, action_mask=mask)
                if planner:
                    assessment=assess_hazards(env,planner)
                    decision=planner.choose(action,assessment,mask,now=env.clock())
                else:
                    decision={"proposed":action,"action":action,"reason":"dqn_unassisted",
                              "overridden":False,"urgent":False,"hazards":None}
                decision_seconds=time.perf_counter()-decision_started
                before_frame=env.frame
                next_state, reward, terminated, truncated, info = env.step(decision["action"],urgent=decision["urgent"])
                executed = info["executed_action"]
                next_mask = info["action_mask"]
                if planner and not terminated:
                    next_assessment=assess_hazards(env,planner)
                    replay_mask=next_assessment.mask(next_mask)
                else:replay_mask=next_mask
                if training:
                    # Time limits are not deaths; bootstrap from the final observation.
                    agent.remember(state, executed, reward, next_state, terminated, replay_mask)
                    update = agent.replay()
                    if update is not None:
                        losses.append(update["loss"])
                total_reward += reward
                steps += 1
                action_counts[executed] += 1
                proposed_counts[action] += 1
                overrides+=int(decision["overridden"])
                decision_reasons[decision["reason"]]+=1
                reward_components.update(info.get("reward_components",{}))
                timing_totals.update(info.get("timings",{}))
                timing_totals["decision"]+=decision_seconds
                decision.update({"step":steps,"reward":reward,"terminated":terminated,
                                 "reward_components":info.get("reward_components",{}),
                                 "movement_known":bool(info["movement_known"]),
                                 "blocked":bool(info.get("blocked",False))})
                recent.append(decision)
                recent=recent[-8:]
                with (output/"decisions.jsonl").open("a",encoding="utf-8") as stream:
                    stream.write(json.dumps({"game":info["game_index"],"segment":episode+1,**decision},allow_nan=False)+"\n")
                known_moves += bool(info["movement_known"])
                visible_frames += bool(info["player_visible"])
                latencies.append(info["step_seconds"])
                elapsed=time.perf_counter()-decision_started
                loop_latencies.append(elapsed)
                if not terminated:active_latencies.append(elapsed)
                state, mask = next_state, next_mask
                if terminated or truncated:
                    if terminated and saved_death_games<5:
                        save_death_frames(output,info["game_index"],before_frame,env.frame)
                        saved_death_games+=1
                    break
            if training:
                agent.episodes += 1
            record = {"episode": agent.episodes if training else episode+1,
                      "training": training, "steps": steps, "return": total_reward,
                      "verified_rows": info["verified_rows"], "survival_seconds": info["survival_seconds"],
                      "blocked_moves": info["blocked_moves"], "verified_moves": info["verified_moves"],
                      "movement_known_fraction": known_moves/steps, "player_visible_fraction": visible_frames/steps,
                      "mean_step_seconds": statistics.mean(latencies), "action_counts": action_counts,
                      "terminated": terminated, "truncated": truncated, "terminal_reason": info["terminal_reason"],
                      "death_inferred": info["death_inferred"],
                      "continuation": reset_info["continuation"], "game_index": info["game_index"],
                      "game_survival_seconds": info["game_survival_seconds"],
                      "segment_verified_rows": info["segment_verified_rows"],
                      "epsilon": agent.exploration_rate if training else 0.0,
                      "loss": statistics.mean(losses) if losses else None,
                      "environment_steps": agent.environment_steps, "learning_steps": agent.learning_steps}
            record.update({"replay_size": len(agent.memory) if training else agent.saved_replay_count,
                           "policy_mode":policy_mode,"overrides":overrides,
                           "proposed_action_counts":proposed_counts,"decision_reasons":dict(decision_reasons),
                           "reward_components":dict(reward_components),
                           "mean_timings":{name:value/steps for name,value in timing_totals.items()},
                           "mean_loop_seconds":statistics.mean(loop_latencies),
                           "mean_active_loop_seconds":statistics.mean(active_latencies or loop_latencies),
                           "updates_this_segment":agent.learning_steps-updates_before,
                           "warmup_remaining": agent.warmup_remaining if training else 0,
                           "credit_fix_updates": (agent.learning_steps-agent.credit_repair_started_at)
                               if agent.credit_repair_started_at is not None else None})
            records.append(record)
            with (output/"episodes.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False)+"\n")
            report=episode_report(record,recent)
            with (output/"games.txt").open("a",encoding="utf-8") as stream:stream.write(report+"\n")
            if log_format in {"pretty","both"}:print(report,flush=True)
            if log_format in {"json","both"}:print(json.dumps(record, allow_nan=False), flush=True)
            if training:
                # Compressed replay is included; avoid rewriting a large buffer
                # after every short game. Interruption/errors also save below.
                if agent.episodes % save_every == 0:
                    agent.save()
                key = (info["verified_rows"], info["survival_seconds"])
                if best_key is None or key > best_key:
                    best_key = key
                    agent.save(output/"best.pt")
    finally:
        try:
            if training and agent.environment_steps:
                agent.save()
        finally:
            if env is not None:
                env.close()
        if records:
            complete_games = [r for r in records if r["terminated"]]
            summary = {"segments": len(records), "completed_games": len(complete_games),
                       "mean_game_verified_rows": statistics.mean(r["verified_rows"] for r in complete_games) if complete_games else None,
                       "median_game_verified_rows": statistics.median(r["verified_rows"] for r in complete_games) if complete_games else None,
                       "mean_game_survival_seconds": statistics.mean(r["game_survival_seconds"] for r in complete_games) if complete_games else None,
                       "mean_segment_survival_seconds": statistics.mean(r["survival_seconds"] for r in records),
                       "mean_return": statistics.mean(r["return"] for r in records),
                       "note": "verified_rows is a motion-based estimate, not OCR of the game's score"}
            totals = [sum(r["action_counts"][i] for r in records) for i in range(5)]
            directional = sum(totals[:4])
            dominant = max(range(4), key=lambda i: totals[i]) if directional else None
            fraction = totals[dominant]/directional if directional else None
            summary.update({"action_counts": dict(zip(ACTION_NAMES, totals)),
                            "policy_mode":policy_mode,"overrides":sum(record["overrides"] for record in records),
                            "dominant_direction": ACTION_NAMES[dominant] if dominant is not None else None,
                            "dominant_direction_fraction": fraction})
            proposals=[sum(record["proposed_action_counts"][index] for record in records) for index in range(5)]
            proposal_total=sum(proposals)
            proposal_dominant=max(range(5),key=lambda index:proposals[index])
            proposal_fraction=proposals[proposal_dominant]/proposal_total
            summary.update({"proposed_action_counts":dict(zip(ACTION_NAMES,proposals)),
                            "dominant_proposal":ACTION_NAMES[proposal_dominant],
                            "dominant_proposal_fraction":proposal_fraction})
            if not training and proposal_total>=20 and proposal_fraction>0.90:
                print(f"[evaluation] DQN proposed {ACTION_NAMES[proposal_dominant]} for {proposal_fraction:.0%} of decisions. "
                      f"Assistance changed {summary['overrides']} choices. The learned policy still has a strong preference.",flush=True)
            (output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
            if log_format in {"pretty","both"}:print(summary_report(summary,output),flush=True)
            if log_format in {"json","both"}:print(json.dumps(summary), flush=True)
    print(f"Metrics: {output}")
