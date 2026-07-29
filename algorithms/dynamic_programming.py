"""
Dynamic Programming solvers for Room 1, where the full transition model
env.P[s][a] = [(prob, next_state, reward, done), ...] is known.
"""
import numpy as np


def q_from_v(env, V, gamma, s):
    values = []
    for a in range(env.n_actions):
        q = 0.0
        for prob, ns, r, done in env.P[s][a]:
            q += prob * (r + gamma * V[ns] * (0.0 if done else 1.0))
        values.append(q)
    return values


def value_iteration(env, gamma=0.99, theta=1e-6, max_iterations=10000):
    V = np.zeros(env.n_states)
    history = []
    goal_s = env.state_id(env.goal)
    for i in range(max_iterations):
        delta = 0.0
        for s in range(env.n_states):
            if s == goal_s:
                continue
            values = q_from_v(env, V, gamma, s)
            best = max(values)
            delta = max(delta, abs(best - V[s]))
            V[s] = best
        history.append(delta)
        if delta < theta:
            break
    policy = extract_policy(env, V, gamma)
    return V, policy, history


def extract_policy(env, V, gamma):
    policy = np.zeros(env.n_states, dtype=int)
    for s in range(env.n_states):
        values = q_from_v(env, V, gamma, s)
        policy[s] = int(np.argmax(values))
    return policy


def policy_evaluation(env, policy, gamma, theta=1e-6, max_iterations=10000):
    V = np.zeros(env.n_states)
    goal_s = env.state_id(env.goal)
    for _ in range(max_iterations):
        delta = 0.0
        for s in range(env.n_states):
            if s == goal_s:
                continue
            a = policy[s]
            v = 0.0
            for prob, ns, r, done in env.P[s][a]:
                v += prob * (r + gamma * V[ns] * (0.0 if done else 1.0))
            delta = max(delta, abs(v - V[s]))
            V[s] = v
        if delta < theta:
            break
    return V


def policy_iteration(env, gamma=0.99, theta=1e-6, max_iterations=200):
    rng = np.random.default_rng(0)
    policy = rng.integers(0, env.n_actions, size=env.n_states)
    history = []
    V = np.zeros(env.n_states)
    for i in range(max_iterations):
        V = policy_evaluation(env, policy, gamma, theta)
        stable = True
        max_change = 0.0
        for s in range(env.n_states):
            old_a = policy[s]
            values = q_from_v(env, V, gamma, s)
            new_a = int(np.argmax(values))
            if new_a != old_a:
                stable = False
            max_change = max(max_change, abs(values[new_a] - values[old_a]))
            policy[s] = new_a
        history.append(max_change)
        if stable:
            break
    return V, policy, history
