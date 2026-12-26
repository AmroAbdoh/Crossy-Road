"""Train the agent until you press Ctrl+C:  python -m src.agent.train_rl"""
from src.agent.agent import DQNAgent
from src.control.safety import SafetyCheck
from src.environment.environment import CrossyEnv
from src.run.game import play_game

SAVE_EVERY = 10


def main():
    agent = DQNAgent()
    agent.load_memory()
    env, safety = CrossyEnv(), SafetyCheck()
    print(f"Training from move {agent.steps:,}. Press Ctrl+C to stop and save.")
    try:
        while True:
            play_game(env, agent, safety, train=True)
            agent.games += 1
            print(f"Game {agent.games} | updates: {agent.updates:,} | "
                  f"random moves: {agent.epsilon:.0%}", flush=True)
            if agent.games % SAVE_EVERY == 0:
                agent.save()
    except KeyboardInterrupt:
        print("Stopping.")
    finally:
        agent.save()
        print("Agent saved.")


if __name__ == "__main__":
    main()
