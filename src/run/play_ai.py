"""Let the trained agent play:  python -m src.run.play_ai --games 5"""
import argparse
from src.agent.agent import DQNAgent
from src.control.safety import SafetyCheck
from src.environment.environment import CrossyEnv
from src.run.game import play_game


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=5)
    games = parser.parse_args().games

    agent = DQNAgent()
    if agent.updates == 0:
        raise SystemExit("There is no trained agent yet. Run: python -m src.agent.train_rl")
    print(f"Agent loaded: {agent.steps:,} moves of experience, {agent.updates:,} updates")
    env, safety, scores = CrossyEnv(), SafetyCheck(), []
    try:
        while len(scores) < games:
            rows, died = play_game(env, agent, safety)
            if died:                                     # otherwise the same game continues
                scores.append(rows)
    except KeyboardInterrupt:
        print("Stopped.")
    if scores:
        print(f"Games: {len(scores)} | average rows: {sum(scores) / len(scores):.1f} | "
              f"best: {max(scores)}")


if __name__ == "__main__":
    main()
