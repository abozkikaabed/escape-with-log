"""
Grid Escape Room environment used by Room 1 (Dynamic Programming),
Room 2 (SARSA) and Room 3 (Q-Learning).

- 10x10 grid (configurable).
- Single start cell, single goal ("exit") cell.
- Optional "slippery" cells: when the agent is standing on one of these
  cells and picks an action, with probability `slip_prob` it slides
  sideways (perpendicular to the intended direction) instead of moving
  the intended way - similar in spirit to FrozenLake.
- Optional "hole" cells that end the episode with a penalty (used to
  make the task harder / more interesting, not required by the spec).
- The full transition model P[s][a] = [(prob, next_state, reward, done), ...]
  is built up-front, which is exactly what Dynamic Programming needs.
  Rooms 2 and 3 simply call `step()` and are never given access to `P`,
  which keeps them honest "model-free" learners even though, in this
  file, we happen to know the model.
"""
import numpy as np


class GridEscapeRoom:
    ACTION_NAMES = {0: "UP", 1: "DOWN", 2: "LEFT", 3: "RIGHT"}

    def __init__(self, size=10, slippery_cells=None, slip_prob=0.2,
                 start=(0, 0), goal=(9, 9), step_reward=-1.0,
                 goal_reward=100.0, hole_cells=None, hole_reward=-50.0,
                 max_steps=200, time_bonus_scale=0.0):
        self.size = size
        self.n_states = size * size
        self.n_actions = 4
        self.slippery_cells = set(slippery_cells or [])
        self.slip_prob = slip_prob
        self.start = tuple(start)
        self.goal = tuple(goal)
        self.step_reward = step_reward
        self.goal_reward = goal_reward
        self.hole_cells = set(hole_cells or [])
        self.hole_reward = hole_reward
        self.max_steps = max_steps
        # optional extra bonus for finishing quickly: goal_reward + time_bonus_scale*(max_steps-steps)
        self.time_bonus_scale = time_bonus_scale
        self._build_transition_model()
        self.reset()

    # ---------- helpers ----------
    def state_id(self, rc):
        r, c = rc
        return r * self.size + c

    def rc(self, s):
        return divmod(s, self.size)

    def in_bounds(self, r, c):
        return 0 <= r < self.size and 0 <= c < self.size

    def _move(self, rc, action):
        r, c = rc
        if action == 0:
            r -= 1
        elif action == 1:
            r += 1
        elif action == 2:
            c -= 1
        elif action == 3:
            c += 1
        if not self.in_bounds(r, c):
            r, c = rc
        return (r, c)

    def _perpendicular(self, a):
        if a in (0, 1):   # up/down -> slip left/right
            return (2, 3)
        return (0, 1)     # left/right -> slip up/down

    # ---------- model ----------
    def _build_transition_model(self):
        self.P = {s: {a: [] for a in range(self.n_actions)}
                  for s in range(self.n_states)}
        for s in range(self.n_states):
            rc = self.rc(s)
            if rc == self.goal:
                for a in range(self.n_actions):
                    self.P[s][a] = [(1.0, s, 0.0, True)]
                continue
            for a in range(self.n_actions):
                outcomes = {}

                def add(nrc, prob):
                    ns = self.state_id(nrc)
                    outcomes[ns] = outcomes.get(ns, 0.0) + prob

                if rc in self.slippery_cells:
                    perp = self._perpendicular(a)
                    add(self._move(rc, a), 1 - self.slip_prob)
                    add(self._move(rc, perp[0]), self.slip_prob / 2)
                    add(self._move(rc, perp[1]), self.slip_prob / 2)
                else:
                    add(self._move(rc, a), 1.0)

                for ns, prob in outcomes.items():
                    nrc = self.rc(ns)
                    if nrc == self.goal:
                        r_ = self.goal_reward
                        done = True
                    elif nrc in self.hole_cells:
                        r_ = self.hole_reward
                        done = True
                    else:
                        r_ = self.step_reward
                        done = False
                    self.P[s][a].append((prob, ns, r_, done))

    # ---------- gym-like API ----------
    def reset(self):
        self.agent_rc = self.start
        self.steps = 0
        return self.state_id(self.agent_rc)

    def step(self, action):
        s = self.state_id(self.agent_rc)
        outcomes = self.P[s][action]
        probs = [o[0] for o in outcomes]
        idx = np.random.choice(len(outcomes), p=probs)
        prob, ns, r, done = outcomes[idx]
        self.agent_rc = self.rc(ns)
        self.steps += 1
        if self.steps >= self.max_steps:
            done = True
        return ns, r, done, {}


# ---------- room presets ----------
def make_room1(size=10, slip_prob=0.2, max_steps=200):
    """Room 1: known model -> Dynamic Programming. A handful of slippery cells."""
    slippery = [(2, 2), (2, 3), (5, 5), (6, 5), (3, 7), (7, 2)]
    return GridEscapeRoom(size=size, slippery_cells=slippery, slip_prob=slip_prob,
                           start=(0, 0), goal=(size - 1, size - 1),
                           step_reward=-1.0, goal_reward=100.0, max_steps=max_steps)


def make_room2(size=10, slip_prob=0.2, max_steps=200):
    """Room 2: unknown model -> SARSA. Slippery cells + a couple of holes for extra challenge."""
    slippery = [(1, 4), (4, 1), (4, 4), (6, 6), (7, 7), (2, 8)]
    holes = [(5, 2), (3, 6)]
    return GridEscapeRoom(size=size, slippery_cells=slippery, slip_prob=slip_prob,
                           start=(0, 0), goal=(size - 1, size - 1),
                           step_reward=-1.0, goal_reward=100.0,
                           hole_cells=holes, hole_reward=-50.0, max_steps=max_steps)


def make_room3(size=10, slip_prob=0.15, max_steps=200):
    """Room 3: unknown model -> Q-Learning. Denser obstacles/holes, still solvable."""
    slippery = [(2, 5), (5, 8), (8, 2), (6, 3)]
    holes = [(1, 6), (3, 3), (5, 5), (7, 1), (4, 7)]
    return GridEscapeRoom(size=size, slippery_cells=slippery, slip_prob=slip_prob,
                           start=(0, 0), goal=(size - 1, size - 1),
                           step_reward=-1.0, goal_reward=150.0,
                           hole_cells=holes, hole_reward=-75.0, max_steps=max_steps)
