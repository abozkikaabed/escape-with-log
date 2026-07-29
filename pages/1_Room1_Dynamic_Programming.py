import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
from envs.grid_env import make_room1
from algorithms.dynamic_programming import value_iteration, policy_iteration
from utils.plotting import render_grid, plot_dp_convergence
from utils.replay import run_episode_tabular_greedy
from utils.run_history import save_run, render_history_section

st.set_page_config(page_title="Room 1 - Dynamic Programming", page_icon="🧮", layout="wide")
st.title("🧮 Room 1 - Dynamic Programming")
st.caption("The environment's transition model is fully known, so we solve it exactly with DP.")

with st.sidebar:
    st.header("Environment")
    slip_prob = st.slider("Slip probability on slippery cells", 0.0, 0.9, 0.2, 0.05)
    max_steps = st.number_input("Max steps per episode (for replay)", 20, 1000, 200, 10)

    st.header("Algorithm")
    method = st.radio("Method", ["Value Iteration", "Policy Iteration"])
    gamma = st.slider("Discount factor (gamma)", 0.5, 0.999, 0.99, 0.001)
    theta = st.select_slider("Convergence threshold (theta)",
                              options=[1e-2, 1e-3, 1e-4, 1e-5, 1e-6], value=1e-6)
    max_iterations = st.number_input("Max iterations", 10, 5000, 1000, 10)

    solve_btn = st.button("Solve room", type="primary", use_container_width=True)

if "room1_env" not in st.session_state or solve_btn:
    st.session_state.room1_env = make_room1(slip_prob=slip_prob, max_steps=max_steps)

env = st.session_state.room1_env

if solve_btn:
    with st.spinner("Running Dynamic Programming..."):
        if method == "Value Iteration":
            V, policy, history = value_iteration(env, gamma=gamma, theta=theta,
                                                   max_iterations=max_iterations)
        else:
            V, policy, history = policy_iteration(env, gamma=gamma, theta=theta,
                                                    max_iterations=max_iterations)
    st.session_state.room1_result = {"V": V, "policy": policy, "history": history, "method": method}

    # Auto-generate a greedy episode so we have a "steps to exit" headline metric,
    # then save everything (params, metrics, plots) to disk as a new run.
    traj_for_log = run_episode_tabular_greedy(env, policy)
    fig_grid = render_grid(env, V=V, policy=policy, title="Value function + greedy policy")
    fig_conv = plot_dp_convergence(history)
    save_run(
        room_key="room1",
        algorithm=method,
        params={
            "slip_prob": slip_prob, "max_steps": max_steps, "gamma": gamma,
            "theta": theta, "max_iterations": max_iterations,
        },
        summary={
            "iterations_to_converge": len(history),
            "steps_to_exit": len(traj_for_log) - 1,
        },
        history={"deltas": history},
        figures={"grid": fig_grid, "convergence": fig_conv},
    )

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Grid")
    result = st.session_state.get("room1_result")
    V = result["V"] if result else None
    policy = result["policy"] if result else None
    fig = render_grid(env, V=V, policy=policy,
                       title="Value function (color) + greedy policy (arrows)")
    st.pyplot(fig, use_container_width=True)
    st.caption("Blue cells = slippery. Green = exit. Black outline = start.")

with col2:
    st.subheader("Convergence")
    if st.session_state.get("room1_result"):
        history = st.session_state.room1_result["history"]
        st.pyplot(plot_dp_convergence(history), use_container_width=True)
        st.metric("Iterations to converge", len(history))
    else:
        st.info("Click **Solve room** in the sidebar to run Dynamic Programming.")

st.divider()
st.subheader("Replay a single episode with the learned policy")
if st.session_state.get("room1_result"):
    if st.button("Generate replay"):
        traj = run_episode_tabular_greedy(env, st.session_state.room1_result["policy"])
        st.session_state.room1_traj = traj

    if "room1_traj" in st.session_state:
        traj = st.session_state.room1_traj
        frame = st.slider("Step", 0, len(traj) - 1, 0)
        fig2 = render_grid(env, agent_rc=traj[frame],
                            policy=st.session_state.room1_result["policy"],
                            title=f"Step {frame} / {len(traj) - 1}")
        st.pyplot(fig2, use_container_width=True)
        st.caption(f"Episode solved in **{len(traj) - 1} steps**.")
else:
    st.info("Solve the room first.")

render_history_section("room1")
