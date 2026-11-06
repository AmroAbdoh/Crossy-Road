"""Show where a saved v2 training run ended, without opening the emulator."""
import argparse
import json
from src.config import load_config, project_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/default.json")
    parser.add_argument("--model", help="Optional checkpoint path")
    parser.add_argument("--json", action="store_true", help="Print machine-readable checkpoint metadata")
    args = parser.parse_args()
    config = load_config(args.config)
    path = project_path(args.model or config.agent.model_path)
    if not path.is_file():
        parser.exit(2, f"No saved checkpoint at {path}. Start training first.\n")
    import torch
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 2:
        parser.exit(2, "This is not a v2 checkpoint. The original three-feature model is separate.\n")
    saved_replay = checkpoint.get("replay")
    replay_count = int(saved_replay.get("count", 0)) if isinstance(saved_replay, dict) else 0
    report = {
        "checkpoint": str(path),
        "environment_steps": int(checkpoint.get("environment_steps", 0)),
        "learning_steps": int(checkpoint.get("learning_steps", 0)),
        "episodes": int(checkpoint.get("episodes", 0)),
        "has_learning_updates": int(checkpoint.get("learning_steps", 0)) > 0,
        "saved_replay_transitions": replay_count,
        "fresh_transitions_on_resume": max(0, checkpoint["agent_config"]["learning_starts"]-replay_count),
        "transition_version": checkpoint.get("transition_version", "legacy_visibility_steps"),
        "trained_controller":checkpoint.get("behavior_mode","dqn"),
        "credit_fix_updates": (int(checkpoint.get("learning_steps", 0))-checkpoint["credit_repair_started_at"])
            if checkpoint.get("credit_repair_started_at") is not None else None,
    }
    if args.json:
        print(json.dumps(report, indent=2))
        return
    print(f"Checkpoint: {path}")
    print(f"Saved actions: {report['environment_steps']:,}")
    print(f"Saved learning updates: {report['learning_steps']:,}")
    print(f"Saved episodes/segments: {report['episodes']:,}")
    print(f"Saved replay transitions: {report['saved_replay_transitions']:,}")
    print(f"Training controller: {report['trained_controller']}")
    if report["transition_version"] == "legacy_visibility_steps" and replay_count:
        print("Legacy death-credit replay: it will be repaired when training/refinement loads it.")
    if report["credit_fix_updates"] is not None:
        print(f"Learning updates after death-credit repair: {report['credit_fix_updates']:,}")
    if report["has_learning_updates"]:
        print("Learning has started. You can evaluate this model with the matching configuration.")
        print("Command: python -m src.run.play_ai --episodes 20" if args.model is None else
              f'Command: python -m src.run.play_ai --model "{path}" --episodes 20')
        print("A positive update count allows evaluation; it does not guarantee good gameplay.")
        print("Default evaluation uses assistance. Add --policy dqn to inspect the learned network alone.")
        if report["learning_steps"] < 100:
            print("EARLY CHECKPOINT: fewer than 100 updates. A repeated-direction policy is still possible.")
    else:
        print("NOT READY TO EVALUATE: the saved network has never received a learning update.")
        print("Resume training and wait for learning_steps to increase.")
    print(f"Fresh transitions needed before updates resume: {report['fresh_transitions_on_resume']:,}")
    if saved_replay is None and report["environment_steps"]:
        print("This older checkpoint has no replay data. Future saves now include replay memory.")


if __name__ == "__main__":
    main()
