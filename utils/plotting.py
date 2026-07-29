import numpy as np
import matplotlib.pyplot as plt


def moving_average(x, window=20):
    x = np.array(x, dtype=float)
    if len(x) < window:
        return x
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="valid")


def plot_training_curves(history, window=20):
    """history: dict with keys among 'rewards', 'steps', 'epsilon'."""
    keys = [k for k in ("rewards", "steps", "epsilon") if k in history]
    fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 3.5))
    if len(keys) == 1:
        axes = [axes]
    titles = {"rewards": "Episode reward", "steps": "Steps to exit", "epsilon": "Epsilon"}
    for ax, k in zip(axes, keys):
        data = history[k]
        ax.plot(data, alpha=0.3, label="raw")
        if k != "epsilon" and len(data) >= window:
            ma = moving_average(data, window)
            ax.plot(range(window - 1, window - 1 + len(ma)), ma, label=f"moving avg ({window})")
        ax.set_title(titles[k])
        ax.set_xlabel("episode")
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig


def plot_dp_convergence(history):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(history)
    ax.set_yscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel("max value change (delta)")
    ax.set_title("Dynamic Programming convergence")
    fig.tight_layout()
    return fig


ARROW = {0: (0, 0.35), 1: (0, -0.35), 2: (-0.35, 0), 3: (0.35, 0)}


def render_grid(env, agent_rc=None, V=None, policy=None, title=None):
    size = env.size
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.set_xlim(0, size)
    ax.set_ylim(0, size)
    ax.set_xticks(range(size + 1))
    ax.set_yticks(range(size + 1))
    ax.grid(True, color="lightgray")
    ax.set_aspect("equal")
    ax.invert_yaxis()

    if V is not None:
        Vgrid = np.array(V).reshape(size, size)
        vmin, vmax = np.min(Vgrid), np.max(Vgrid)
        ax.imshow(Vgrid, extent=(0, size, size, 0), cmap="viridis",
                  vmin=vmin, vmax=vmax, alpha=0.55, zorder=0)

    for (r, c) in env.slippery_cells:
        ax.add_patch(plt.Rectangle((c, r), 1, 1, color="deepskyblue", alpha=0.5))
    for (r, c) in getattr(env, "hole_cells", set()):
        ax.add_patch(plt.Rectangle((c, r), 1, 1, color="firebrick", alpha=0.7))

    gr, gc = env.goal
    ax.add_patch(plt.Rectangle((gc, gr), 1, 1, color="limegreen", alpha=0.8))
    ax.text(gc + 0.5, gr + 0.5, "EXIT", ha="center", va="center", fontsize=8, weight="bold")

    sr, sc = env.start
    ax.add_patch(plt.Rectangle((sc, sr), 1, 1, fill=False, edgecolor="black", linewidth=2))

    if policy is not None:
        for s in range(env.n_states):
            r, c = env.rc(s)
            if (r, c) == env.goal:
                continue
            dx, dy = ARROW[int(policy[s])]
            ax.arrow(c + 0.5, r + 0.5, dx, dy, head_width=0.15, head_length=0.12,
                     fc="black", ec="black", alpha=0.6, length_includes_head=True)

    if agent_rc is not None:
        r, c = agent_rc
        ax.plot(c + 0.5, r + 0.5, marker="o", markersize=16, color="orange",
                markeredgecolor="black")

    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig


def render_continuous(env, trajectory=None, agent_pos=None, obstacles=None, title=None):
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.set_xlim(0, env.size)
    ax.set_ylim(0, env.size)
    ax.set_aspect("equal")
    ax.grid(True, color="lightgray")

    goal_circle = plt.Circle(env.goal_center, env.goal_radius, color="limegreen", alpha=0.7)
    ax.add_patch(goal_circle)
    ax.text(env.goal_center[0], env.goal_center[1], "EXIT", ha="center", va="center", fontsize=8)

    start_circle = plt.Circle(env.start, 0.15, fill=False, edgecolor="black", linewidth=2)
    ax.add_patch(start_circle)

    obs = obstacles if obstacles is not None else getattr(env, "obstacles", [])
    w = getattr(env, "obstacle_width", 0.5)
    for o in obs:
        ax.add_patch(plt.Rectangle((o[0] - w / 2, o[1] - w / 2), w, w, color="firebrick", alpha=0.8))

    if trajectory is not None and len(trajectory) > 1:
        traj = np.array(trajectory)
        ax.plot(traj[:, 0], traj[:, 1], color="steelblue", alpha=0.6, linewidth=1.5)

    if agent_pos is not None:
        ax.plot(agent_pos[0], agent_pos[1], marker="o", markersize=14, color="orange",
                markeredgecolor="black")

    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig
