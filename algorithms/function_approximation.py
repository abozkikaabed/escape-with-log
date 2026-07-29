"""
Linear function approximation for the continuous-state rooms (Room 4 and
the optional Room 5). Since the state includes continuous position (x, y),
a tabular Q-table is impossible - we use tile coding to turn the continuous
state into a large sparse binary feature vector, and learn a linear weight
per action on top of it (semi-gradient SARSA / semi-gradient Q-Learning).
"""
import numpy as np


class TileCoder:
    """Multiple overlapping grid tilings over an n-dimensional continuous space."""

    def __init__(self, low, high, tiles_per_dim, num_tilings=8):
        self.low = np.array(low, dtype=float)
        self.high = np.array(high, dtype=float)
        self.tiles_per_dim = np.array(tiles_per_dim, dtype=int)
        self.num_tilings = num_tilings
        self.dim = len(low)
        self.tile_width = (self.high - self.low) / self.tiles_per_dim
        # each tiling is offset by a different fraction of a tile width
        self.offsets = [self.tile_width * (i / num_tilings) for i in range(num_tilings)]
        self.tiles_per_tiling = int(np.prod(self.tiles_per_dim))
        self.n_features = self.tiles_per_tiling * num_tilings

    def get_indices(self, x):
        x = np.clip(np.array(x, dtype=float), self.low, self.high - 1e-9)
        indices = []
        for t in range(self.num_tilings):
            shifted = (x - self.low) + self.offsets[t]
            coords = np.floor(shifted / self.tile_width).astype(int)
            coords = np.clip(coords, 0, self.tiles_per_dim - 1)
            flat = 0
            mult = 1
            for d in range(self.dim):
                flat += int(coords[d]) * mult
                mult *= self.tiles_per_dim[d]
            indices.append(t * self.tiles_per_tiling + flat)
        return indices


def _make_epsilon_greedy(rng):
    def eps_greedy(q_values, epsilon, n_actions):
        if rng.random() < epsilon:
            return int(rng.integers(0, n_actions))
        return int(np.argmax(q_values))
    return eps_greedy


def semi_gradient_sarsa(env, tilecoder, episodes=300, alpha=0.1, gamma=0.99,
                         epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.98,
                         seed=0, progress_cb=None):
    rng = np.random.default_rng(seed)
    eps_greedy = _make_epsilon_greedy(rng)
    n_actions = env.n_actions
    W = np.zeros((tilecoder.n_features, n_actions))
    step_size = alpha / tilecoder.num_tilings

    def q_values(features):
        return W[features].sum(axis=0)

    rewards_history, steps_history, epsilon_history = [], [], []
    for ep in range(episodes):
        s = env.reset()
        feat = tilecoder.get_indices(s)
        q = q_values(feat)
        a = eps_greedy(q, epsilon, n_actions)
        total_r, steps, done = 0.0, 0, False
        while not done:
            ns, r, done, _ = env.step(a)
            nfeat = tilecoder.get_indices(ns)
            nq = q_values(nfeat)
            na = eps_greedy(nq, epsilon, n_actions)
            target = r + (0.0 if done else gamma * nq[na])
            td_error = target - q[a]
            W[feat, a] += step_size * td_error
            feat, a, q = nfeat, na, nq
            total_r += r
            steps += 1
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards_history.append(total_r)
        steps_history.append(steps)
        epsilon_history.append(epsilon)
        if progress_cb is not None and ep % max(1, episodes // 100) == 0:
            progress_cb(ep, episodes)

    history = {"rewards": rewards_history, "steps": steps_history, "epsilon": epsilon_history}
    return W, history


def semi_gradient_q_learning(env, tilecoder, episodes=300, alpha=0.1, gamma=0.99,
                              epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.98,
                              seed=0, progress_cb=None):
    rng = np.random.default_rng(seed)
    eps_greedy = _make_epsilon_greedy(rng)
    n_actions = env.n_actions
    W = np.zeros((tilecoder.n_features, n_actions))
    step_size = alpha / tilecoder.num_tilings

    def q_values(features):
        return W[features].sum(axis=0)

    rewards_history, steps_history, epsilon_history = [], [], []
    for ep in range(episodes):
        s = env.reset()
        feat = tilecoder.get_indices(s)
        total_r, steps, done = 0.0, 0, False
        while not done:
            q = q_values(feat)
            a = eps_greedy(q, epsilon, n_actions)
            ns, r, done, _ = env.step(a)
            nfeat = tilecoder.get_indices(ns)
            nq = q_values(nfeat)
            target = r + (0.0 if done else gamma * np.max(nq))
            td_error = target - q[a]
            W[feat, a] += step_size * td_error
            feat = nfeat
            total_r += r
            steps += 1
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards_history.append(total_r)
        steps_history.append(steps)
        epsilon_history.append(epsilon)
        if progress_cb is not None and ep % max(1, episodes // 100) == 0:
            progress_cb(ep, episodes)

    history = {"rewards": rewards_history, "steps": steps_history, "epsilon": epsilon_history}
    return W, history


def greedy_action(W, tilecoder, state):
    feat = tilecoder.get_indices(state)
    q = W[feat].sum(axis=0)
    return int(np.argmax(q)), q
