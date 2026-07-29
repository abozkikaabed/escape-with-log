import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
from envs.obstacle_env import ObstacleRoom
from algorithms.function_approximation import (
    TileCoder, semi_gradient_sarsa, semi_gradient_q_learning, greedy_action
)
from utils.plotting import render_continuous, plot_training_curves
from utils.replay import run_episode_fa_greedy
from utils.run_history import save_run, render_history_section

st.set_page_config(page_title="Room 5 - Obstacles (optional)", page_icon="🧱", layout="wide")
st.title("🧱 Room 5 (optional) - Dynamic Obstacles")
st.caption(
    "Extends Room 4: 0.5m-wide obstacles are randomly placed every episode. The agent's "
    "observation includes the relative offset to the nearest obstacle within a forward "
    "lookahead window (measured center-to-center)."
)

with st.sidebar:
    st.header("Environment")
    dt = st.select_slider("Time step dt (s)", options=[0.02, 0.05, 0.1, 0.2], value=0.02)
    speed_scale = st.slider("Speed scale (m/s per unit velocity)", 1.0, 10.0, 5.0, 0.5)
    max_steps = st.number_input("Max steps per episode", 100, 5000, 800, 50)
    num_obstacles = st.slider("Number of obstacles", 0, 15, 5, 1)
    lookahead = st.slider("Observation lookahead (m)", 0.5, 6.0, 3.0, 0.5)

    st.header("Algorithm")
    algo = st.radio("Method", ["Semi-gradient SARSA", "Semi-gradient Q-Learning"])
    episodes = st.number_input("Training episodes", 10, 3000, 250, 10)
    alpha = st.slider("Learning rate (alpha)", 0.01, 1.0, 0.2, 0.01)
    gamma = st.slider("Discount factor (gamma)", 0.5, 0.999, 0.99, 0.001)
    epsilon = st.slider("Initial epsilon", 0.0, 1.0, 1.0, 0.05)
    epsilon_min = st.slider("Minimum epsilon", 0.0, 0.5, 0.02, 0.01)
    epsilon_decay = st.slider("Epsilon decay per episode", 0.8, 0.999, 0.975, 0.001, format="%.3f")

    st.header("Tile coding")
    tiles_per_dim = st.slider("Tiles per dimension (x, y, rel-x, rel-y)", 4, 16, 8, 1)
    num_tilings = st.slider("Number of tilings", 1, 16, 8, 1)
    seed = st.number_input("Random seed", 0, 9999, 0)

    train_btn = st.button("Train agent", type="primary", use_container_width=True)
    eval_btn = st.button("Evaluate on a fresh random room", use_container_width=True)

if "room5_env" not in st.session_state or train_btn:
    st.session_state.room5_env = ObstacleRoom(
        num_obstacles=num_obstacles, lookahead=lookahead, dt=dt,
        speed_scale=speed_scale, max_steps=max_steps, seed=seed)

env = st.session_state.room5_env

if train_btn:
    low, high = env.state_bounds()
    tilecoder = TileCoder(low, high,
                           tiles_per_dim=(tiles_per_dim, tiles_per_dim, 3, 3,
                                          tiles_per_dim, tiles_per_dim),
                           num_tilings=num_tilings)
    with st.spinner(f"Training {algo} for {episodes} episodes..."):
        if algo == "Semi-gradient SARSA":
            W, history = semi_gradient_sarsa(env, tilecoder, episodes=episodes, alpha=alpha,
                                              gamma=gamma, epsilon=epsilon,
                                              epsilon_min=epsilon_min,
                                              epsilon_decay=epsilon_decay, seed=seed)
        else:
            W, history = semi_gradient_q_learning(env, tilecoder, episodes=episodes, alpha=alpha,
                                                   gamma=gamma, epsilon=epsilon,
                                                   epsilon_min=epsilon_min,
                                                   epsilon_decay=epsilon_decay, seed=seed)
    st.session_state.room5_result = {"W": W, "tilecoder": tilecoder, "history": history}

    last_n = history["steps"][-20:]
    fig_room = render_continuous(env, title="Room 5 (obstacles randomised every episode)")
    fig_curves = plot_training_curves(history)
    save_run(
        room_key="room5",
        algorithm=algo,
        params={
            "dt": dt, "speed_scale": speed_scale, "max_steps": max_steps,
            "num_obstacles": num_obstacles, "lookahead": lookahead,
            "episodes": episodes, "alpha": alpha, "gamma": gamma, "epsilon": epsilon,
            "epsilon_min": epsilon_min, "epsilon_decay": epsilon_decay,
            "tiles_per_dim": tiles_per_dim, "num_tilings": num_tilings, "seed": seed,
        },
        summary={
            "episodes": episodes,
            "avg_steps_last20": round(sum(last_n) / len(last_n), 2),
        },
        history=history,
        figures={"room": fig_room, "learning_curves": fig_curves},
    )

col1, col2 = st.columns([1, 1])
result = st.session_state.get("room5_result")

with col1:
    st.subheader("Room")
    fig = render_continuous(env, title="Room 5 (obstacles are randomised every episode)")
    st.pyplot(fig, use_container_width=True)

with col2:
    st.subheader("Learning curves")
    if result:
        st.pyplot(plot_training_curves(result["history"]), use_container_width=True)
        last_n = result["history"]["steps"][-20:]
        st.metric("Avg steps to exit (last 20 episodes)", f"{sum(last_n)/len(last_n):.1f}")
    else:
        st.info("Click **Train agent** in the sidebar.")

if eval_btn and result:
    fresh_env = ObstacleRoom(num_obstacles=num_obstacles, lookahead=lookahead, dt=dt,
                              speed_scale=speed_scale, max_steps=max_steps, seed=None)
    traj, obstacles = run_episode_fa_greedy(fresh_env, result["W"], result["tilecoder"])
    st.session_state.room5_eval_traj = traj
    st.session_state.room5_eval_env = fresh_env
    st.session_state.room5_eval_obstacles = obstacles

st.divider()
st.subheader("Replay")

tab1, tab2 = st.tabs(["Replay training-room episode", "Replay on a fresh random room"])

with tab1:
    if result:
        if st.button("Generate replay", key="replay_train"):
            traj, obstacles = run_episode_fa_greedy(env, result["W"], result["tilecoder"])
            st.session_state.room5_traj = traj
        if "room5_traj" in st.session_state:
            traj = st.session_state.room5_traj
            frame = st.slider("Step", 0, len(traj) - 1, 0, key="frame1")
            fig2 = render_continuous(env, trajectory=traj[:frame + 1], agent_pos=traj[frame],
                                      title=f"Step {frame} / {len(traj) - 1}")
            st.pyplot(fig2, use_container_width=True)
            st.caption(f"Episode ended after **{len(traj) - 1} steps**.")
    else:
        st.info("Train the agent first.")

with tab2:
    if "room5_eval_traj" in st.session_state:
        traj = st.session_state.room5_eval_traj
        eval_env = st.session_state.room5_eval_env
        obstacles = st.session_state.room5_eval_obstacles
        frame = st.slider("Step", 0, len(traj) - 1, 0, key="frame2")
        fig3 = render_continuous(eval_env, trajectory=traj[:frame + 1], agent_pos=traj[frame],
                                  obstacles=obstacles, title=f"Step {frame} / {len(traj) - 1}")
        st.pyplot(fig3, use_container_width=True)
        st.caption(f"Episode ended after **{len(traj) - 1} steps** on a brand-new random room.")
    else:
        st.info("Click **Evaluate on a fresh random room** in the sidebar (after training).")

render_history_section("room5")
