"""Evaluate a trained v2 policy with exploration completely disabled."""
from src.run.session import parser, run_session, UntrainedCheckpointError


def main():
    arguments = parser("Evaluate Crossy Road without random exploration or training")
    args = arguments.parse_args()
    try:
        run_session(args, training=False)
    except KeyboardInterrupt:
        print("Evaluation interrupted.")
    except UntrainedCheckpointError as exc:
        arguments.exit(2, f"Cannot evaluate: {exc}\n")


if __name__ == "__main__":
    main()
