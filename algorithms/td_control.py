"""
Tabular TD control algorithms: SARSA (on-policy, Room 2) and
Q-Learning (off-policy, Room 3). Both only ever call env.reset()/env.step(),
i.e. they never see env.P - the model is genuinely unknown to them.
"""
import numpy as np


def epsilon_greedy(Q, s, epsilon, n_actions, rng):
    if rng.random() < epsilon:
        return int(rng.integers(0, n_actions))
    row = Q[s]
    return int(np.argmax(row))


def sarsa(env, episodes=500, alpha=0.1, gamma=0.99, epsilon=1.0,
          epsilon_min=0.01, epsilon_decay=0.995, seed=0, progress_cb=None):
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    rewards_history, steps_history, epsilon_history = [], [], []

    for ep in range(episodes):
        s = env.reset()
        a = epsilon_greedy(Q, s, epsilon, env.n_actions, rng)
        total_reward, steps, done = 0.0, 0, False
        while not done:
            ns, r, done, _ = env.step(a)
            na = epsilon_greedy(Q, ns, epsilon, env.n_actions, rng)
            target = r + gamma * Q[ns, na] * (0.0 if done else 1.0)
            Q[s, a] += alpha * (target - Q[s, a])
            s, a = ns, na
            total_reward += r
            steps += 1
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards_history.append(total_reward)
        steps_history.append(steps)
        epsilon_history.append(epsilon)
        if progress_cb is not None and ep % max(1, episodes // 100) == 0:
            progress_cb(ep, episodes)

    policy = np.argmax(Q, axis=1)
    history = {"rewards": rewards_history, "steps": steps_history, "epsilon": epsilon_history}
    return Q, policy, history


def q_learning(env, episodes=500, alpha=0.1, gamma=0.99, epsilon=1.0,
               epsilon_min=0.01, epsilon_decay=0.995, seed=0, progress_cb=None):
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    rewards_history, steps_history, epsilon_history = [], [], []

    for ep in range(episodes):
        s = env.reset()
        total_reward, steps, done = 0.0, 0, False
        while not done:
            a = epsilon_greedy(Q, s, epsilon, env.n_actions, rng)
            ns, r, done, _ = env.step(a)
            best_next = np.max(Q[ns])
            target = r + gamma * best_next * (0.0 if done else 1.0)
            Q[s, a] += alpha * (target - Q[s, a])
            s = ns
            total_reward += r
            steps += 1
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards_history.append(total_reward)
        steps_history.append(steps)
        epsilon_history.append(epsilon)
        if progress_cb is not None and ep % max(1, episodes // 100) == 0:
            progress_cb(ep, episodes)

    policy = np.argmax(Q, axis=1)
    history = {"rewards": rewards_history, "steps": steps_history, "epsilon": epsilon_history}
    return Q, policy, history
