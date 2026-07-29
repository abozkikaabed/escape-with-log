"""
Room 5 (optional): continuous room with dynamic square obstacles (0.5m wide)
that the agent must avoid on the way to the exit.

The agent's observation extends the Room 4 state (x, y, vx, vy) with the
relative offset (dx, dy) to the nearest obstacle that is within a forward
"lookahead" window of `lookahead` meters. If no obstacle is within range,
the offset defaults to (lookahead, lookahead) so the feature space stays
bounded. Number and position of obstacles are randomised every episode
(dynamic), and a fresh random room can be generated at evaluation time to
test how well the learned policy generalises.
"""
import numpy as np
from .continuous_env import ContinuousRoom


class ObstacleRoom(ContinuousRoom):
    def __init__(self, num_obstacles=5, obstacle_width=0.5, lookahead=3.0,
                 collision_penalty=-100.0, seed=None, **kwargs):
        self.num_obstacles = num_obstacles
        self.obstacle_width = obstacle_width
        self.lookahead = lookahead
        self.collision_penalty = collision_penalty
        self._rng = np.random.default_rng(seed)
        self.obstacles = []
        super().__init__(**kwargs)  # calls self.reset(), which spawns obstacles

    def _spawn_obstacles(self):
        self.obstacles = []
        tries = 0
        while len(self.obstacles) < self.num_obstacles and tries < 200:
            tries += 1
            ox = self._rng.uniform(1.5, self.size - 1.5)
            oy = self._rng.uniform(1.5, self.size - 1.5)
            cand = np.array([ox, oy])
            if np.linalg.norm(cand - self.start) < 1.0:
                continue
            if np.linalg.norm(cand - self.goal_center) < 1.0:
                continue
            self.obstacles.append(cand)

    def reset(self):
        super().reset()
        self._spawn_obstacles()
        return self._state()

    def _nearest_obstacle_offset(self):
        rel = np.array([self.lookahead, self.lookahead])
        min_dist = self.lookahead + 1e-6
        for o in self.obstacles:
            d = o - self.pos
            dist = float(np.linalg.norm(d))
            if dist <= self.lookahead and dist < min_dist:
                min_dist = dist
                rel = d
        return rel

    def _state(self):
        base = np.array([self.pos[0], self.pos[1], self.vel[0], self.vel[1]])
        rel = self._nearest_obstacle_offset()
        return np.concatenate([base, rel])

    def step(self, action_idx):
        ns, r, done, info = super().step(action_idx)
        for o in self.obstacles:
            if np.linalg.norm(self.pos - o) < self.obstacle_width / 2:
                r = self.collision_penalty
                done = True
                info["collision"] = True
                break
        return self._state(), r, done, info

    def state_bounds(self):
        low = [0.0, 0.0, -1.0, -1.0, -self.lookahead, -self.lookahead]
        high = [self.size, self.size, 1.0, 1.0, self.lookahead, self.lookahead]
        return low, high
