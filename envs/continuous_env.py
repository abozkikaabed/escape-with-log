"""
Room 4: continuous-state escape room.

State: (x, y, vx, vy)
  - x, y in meters, room is 10x10 meters.
  - vx, vy are discrete velocities in {-1, 0, 1} m/s.
Action: choose the velocity for the next time-step -> 3*3 = 9 discrete actions.
Time step dt = 0.02s (configurable). Position integrates as x += vx*speed_scale*dt.

Because the state space is continuous in (x, y), a tabular Q-table is not
applicable here -> this room uses linear function approximation with tile
coding (see algorithms/function_approximation.py).
"""
import numpy as np


class ContinuousRoom:
    VELOCITIES = (-1, 0, 1)

    def __init__(self, size=10.0, dt=0.02, speed_scale=5.0,
                 start=(0.5, 0.5), goal_center=(9.5, 9.5), goal_radius=0.5,
                 step_reward=-0.1, goal_reward=200.0, max_steps=1500):
        self.size = size
        self.dt = dt
        # speed_scale lets the *effective* distance-per-step be tuned so
        # training is tractable; with speed_scale=1 a "1" velocity moves the
        # agent literally 1*dt=0.02m per step, exactly as specified.
        self.speed_scale = speed_scale
        self.start = np.array(start, dtype=float)
        self.goal_center = np.array(goal_center, dtype=float)
        self.goal_radius = goal_radius
        self.step_reward = step_reward
        self.goal_reward = goal_reward
        self.max_steps = max_steps

        self.actions = [(vx, vy) for vx in self.VELOCITIES for vy in self.VELOCITIES]
        self.n_actions = len(self.actions)
        self.reset()

    def reset(self):
        self.pos = self.start.copy()
        self.vel = np.array([0.0, 0.0])
        self.steps = 0
        return self._state()

    def _state(self):
        return np.array([self.pos[0], self.pos[1], self.vel[0], self.vel[1]])

    def step(self, action_idx):
        vx, vy = self.actions[action_idx]
        self.vel = np.array([float(vx), float(vy)])
        self.pos = self.pos + self.vel * self.speed_scale * self.dt
        self.pos = np.clip(self.pos, 0.0, self.size)
        self.steps += 1

        dist = float(np.linalg.norm(self.pos - self.goal_center))
        done = False
        reward = self.step_reward
        if dist <= self.goal_radius:
            reward = self.goal_reward
            done = True
        if self.steps >= self.max_steps:
            done = True
        return self._state(), reward, done, {}

    # bounds used by the tile coder: (x, y, vx, vy)
    def state_bounds(self):
        low = [0.0, 0.0, -1.0, -1.0]
        high = [self.size, self.size, 1.0, 1.0]
        return low, high
