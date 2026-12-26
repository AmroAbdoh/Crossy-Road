"""Play one game. Used by both play_ai.py and train_rl.py."""
import time
from src.settings import ACTION_NAMES


def play_game(env, agent, safety, train=False):
    state = env.reset()
    safety.reset()
    risks, mask = safety.check(env), env.action_mask
    start, total_reward, changed = time.monotonic(), 0.0, 0
    counts = [0] * len(ACTION_NAMES)
    died = stopped = False
    while not (died or stopped):
        proposal = agent.act(state, mask, explore=train)
        action = safety.choose(proposal, risks, mask, time.monotonic())
        next_state, reward, died, stopped = env.step(action)
        risks, mask = safety.check(env), env.action_mask
        if train:
            next_mask = mask if died else safety.allowed(risks, mask)
            agent.remember(state, action, reward, next_state, died, next_mask)
            agent.learn()
        state = next_state
        total_reward += reward
        counts[action] += 1
        changed += action != proposal
    moves = "  ".join(f"{name}={count}" for name, count in zip(ACTION_NAMES, counts))
    print(f"{'Died' if died else 'Stopped'} | rows: {env.rows} | "
          f"time: {time.monotonic() - start:.1f}s | reward: {total_reward:.1f} | {moves} | "
          f"changed by safety: {changed}/{sum(counts)}", flush=True)
    return env.rows, died
