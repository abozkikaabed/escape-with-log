import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
from envs.grid_env import make_room3
from algorithms.td_control import q_learning
from utils.plotting import render_grid, plot_training_curves
from utils.replay import run_episode_tabular_greedy
from utils.run_history import save_run, render_history_section

st.set_page_config(page_title="Room 3 - Q-Learning", page_icon="⚡", layout="wide")
st.title("⚡ Room 3 - Q-Learning")
st.caption("Off-policy TD control: the agent learns the greedy value function while exploring.")

with st.sidebar:
    st.header("Environment")
    slip_prob = st.slider("Slip probability", 0.0, 0.9, 0.15, 0.05)
    max_steps = st.number_input("Max steps per episode", 20, 1000, 200, 10)

    st.header("Algorithm (Q-Learning)")
    episodes = st.number_input("Training episodes", 10, 20000, 2500, 10)
    alpha = st.slider("Learning rate (alpha)", 0.01, 1.0, 0.15, 0.01)
    gamma = st.slider("Discount factor (gamma)", 0.5, 0.999, 0.99, 0.001)
    epsilon = st.slider("Initial epsilon", 0.0, 1.0, 1.0, 0.05)
    epsilon_min = st.slider("Minimum epsilon", 0.0, 0.5, 0.01, 0.01)
    epsilon_decay = st.slider("Epsilon decay per episode", 0.9, 0.9999, 0.995, 0.0001, format="%.4f")
    seed = st.number_input("Random seed", 0, 9999, 0)

    train_btn = st.button("Train agent", type="primary", use_container_width=True)

if "room3_env" not in st.session_state or train_btn:
    st.session_state.room3_env = make_room3(slip_prob=slip_prob, max_steps=max_steps)

env = st.session_state.room3_env

if train_btn:
    with st.spinner(f"Training Q-Learning for {episodes} episodes..."):
        Q, policy, history = q_learning(env, episodes=episodes, alpha=alpha, gamma=gamma,
                                         epsilon=epsilon, epsilon_min=epsilon_min,
                                         epsilon_decay=epsilon_decay, seed=seed)
    st.session_state.room3_result = {"Q": Q, "policy": policy, "history": history}

    last_n = history["steps"][-20:]
    fig_grid = render_grid(env, policy=policy, title="Greedy policy learned by Q-Learning")
    fig_curves = plot_training_curves(history)
    save_run(
        room_key="room3",
        algorithm="Q-Learning",
        params={
            "slip_prob": slip_prob, "max_steps": max_steps, "episodes": episodes,
            "alpha": alpha, "gamma": gamma, "epsilon": epsilon,
            "epsilon_min": epsilon_min, "epsilon_decay": epsilon_decay, "seed": seed,
        },
        summary={
            "episodes": episodes,
            "avg_steps_last20": round(sum(last_n) / len(last_n), 2),
            "final_epsilon": round(history["epsilon"][-1], 4) if history.get("epsilon") else None,
        },
        history=history,
        figures={"grid": fig_grid, "learning_curves": fig_curves},
    )

col1, col2 = st.columns([1, 1])
result = st.session_state.get("room3_result")

with col1:
    st.subheader("Grid")
    policy = result["policy"] if result else None
    fig = render_grid(env, policy=policy, title="Greedy policy learned by Q-Learning")
    st.pyplot(fig, use_container_width=True)
    st.caption("Blue = slippery cells. Red = traps (holes). Green = exit.")

with col2:
    st.subheader("Learning curves")
    if result:
        st.pyplot(plot_training_curves(result["history"]), use_container_width=True)
        last_n = result["history"]["steps"][-20:]
        st.metric("Avg steps to exit (last 20 episodes)", f"{sum(last_n)/len(last_n):.1f}")
    else:
        st.info("Click **Train agent** in the sidebar.")

st.divider()
st.subheader("Replay a single episode with the learned (greedy) policy")
if result:
    if st.button("Generate replay"):
        traj = run_episode_tabular_greedy(env, result["policy"])
        st.session_state.room3_traj = traj

    if "room3_traj" in st.session_state:
        traj = st.session_state.room3_traj
        frame = st.slider("Step", 0, len(traj) - 1, 0)
        fig2 = render_grid(env, agent_rc=traj[frame], policy=result["policy"],
                            title=f"Step {frame} / {len(traj) - 1}")
        st.pyplot(fig2, use_container_width=True)
        st.caption(f"Episode solved in **{len(traj) - 1} steps**.")
else:
    st.info("Train the agent first.")

render_history_section("room3")
