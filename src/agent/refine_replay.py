"""Fine-tune a separate candidate on saved, repaired RL experience. No emulator."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import numpy as np
import torch
from src.agent.agent import DQNAgent
from src.config import ACTION_NAMES, load_config, project_path
from src.perception.state_extractor import feature_names


def raw_preferences(agent):
    states = [row[0] for row in agent.memory if row[0][0] > 0.5]
    counts = Counter()
    with torch.inference_mode():
        for start in range(0, len(states), 256):
            batch = torch.as_tensor(np.stack(states[start:start+256]), dtype=torch.float32, device=agent.device)
            counts.update(agent.model(batch).argmax(1).cpu().tolist())
    return {name: counts[index] for index, name in enumerate(ACTION_NAMES)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/default.json")
    parser.add_argument("--model", help="Source checkpoint; it is never overwritten")
    parser.add_argument("--output", default="models/crossy_ddqn_credit_fixed.pt")
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.updates < 1 or args.threads < 1:
        parser.error("updates and threads must be positive")
    config = load_config(args.config)
    source, output = project_path(args.model or config.agent.model_path), project_path(args.output)
    if not source.is_file():
        parser.error(f"Source checkpoint not found: {source}")
    if output.resolve() == source.resolve() or output.exists():
        parser.error("Choose a new output filename; source and existing candidates are preserved")
    torch.set_num_threads(args.threads)
    before_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    names = feature_names(config.perception)
    agent = DQNAgent(len(names), model_path=source, config=config.agent, observation_names=names)
    if agent.warmup_remaining:
        parser.error(f"Not enough saved experience: {len(agent.memory)} transitions; collect {agent.warmup_remaining} more before offline updates")
    report = {"source": str(source), "output": str(output), "replay_transitions": len(agent.memory),
              "credit_repair": agent.replay_credit_repair, "learning_updates_before": agent.learning_steps,
              "raw_preferences_before": raw_preferences(agent)}
    print(json.dumps(report), flush=True)
    completed, losses = 0, []
    try:
        for index in range(args.updates):
            result = agent.replay(force=True)
            if result is None:
                raise RuntimeError("Replay update unexpectedly skipped")
            completed += 1
            losses.append(result["loss"])
            if completed % 50 == 0:
                print(f"Offline update {completed}/{args.updates}; recent loss {np.mean(losses[-50:]):.4f}", flush=True)
    except KeyboardInterrupt:
        print("Stopped; saving the candidate's completed updates.", flush=True)
    if not completed:
        return
    agent.save(output)
    report.update({"updates_completed": completed, "learning_updates_after": agent.learning_steps,
                   "raw_preferences_after": raw_preferences(agent), "mean_loss": float(np.mean(losses)),
                   "source_unchanged": hashlib.sha256(source.read_bytes()).hexdigest() == before_hash,
                   "note": "These are training-replay diagnostics, not an independent test or gameplay result. The separate candidate needs live evaluation."})
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    directory = project_path(f"experiments/rl/offline_credit_fix_{stamp}")
    directory.mkdir(parents=True, exist_ok=True)
    (directory/"report.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    (directory/"config.json").write_text(json.dumps(config.to_dict(), indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report), flush=True)
    print(f"Candidate: {output}\nReport: {directory/'report.json'}", flush=True)


if __name__ == "__main__":
    main()
