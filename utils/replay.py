import numpy as np


def run_episode_tabular_greedy(env, policy):
    """Replay a single episode following a (deterministic) tabular policy greedily.
    Returns a list of (row, col) agent positions, one per step, including the start."""
    s = env.reset()
    trajectory = [env.rc(s)]
    done = False
    steps = 0
    while not done and steps < env.max_steps:
        a = int(policy[s])
        s, r, done, _ = env.step(a)
        trajectory.append(env.rc(s))
        steps += 1
    return trajectory


def run_episode_fa_greedy(env, W, tilecoder):
    """Replay a single episode following a greedy linear-FA policy.
    Returns a list of (x, y) positions."""
    from algorithms.function_approximation import greedy_action
    s = env.reset()
    trajectory = [tuple(env.pos.copy())]
    done = False
    steps = 0
    while not done and steps < env.max_steps:
        a, _ = greedy_action(W, tilecoder, s)
        s, r, done, _ = env.step(a)
        trajectory.append(tuple(env.pos.copy()))
        steps += 1
    return trajectory, (getattr(env, "obstacles", None))
