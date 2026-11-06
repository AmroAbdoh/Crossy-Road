"""Train the v2 agent without replacing the original checkpoint."""
from src.run.session import parser, run_session


def main():
    args = parser("Train a survival-focused Crossy Road Double DQN agent").parse_args()
    try:
        run_session(args, training=True)
    except KeyboardInterrupt:
        print("Training interrupted; the latest model was saved if transitions were collected.")


if __name__ == "__main__":
    main()
