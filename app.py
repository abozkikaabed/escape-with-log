import streamlit as st

from utils.run_history import list_runs, zip_all_runs, clear_runs, ROOM_LABELS

st.set_page_config(page_title="RL Escape Room", page_icon="🔒", layout="wide")

st.title("🔒 The Reinforcement Learning Escape Room")

st.markdown(
    """
Welcome! This app is a final-project escape room built to practice and compare
different reinforcement-learning algorithms and their hyperparameters.

Each room:

- Lets you configure the environment and every algorithm hyperparameter.
- Trains the agent live and plots learning-progress curves
  (episode reward, steps-to-exit, exploration rate / convergence).
- Lets you replay a single episode of the trained policy step-by-step,
  to see exactly what the agent learned.
- **Automatically saves every run** (parameters, metrics, and plots) to disk,
  so past training sessions can be reviewed or handed to a teacher without
  re-running anything.
    """
)

# --------------------------------------------------------------------------
# Direct navigation to every room
# --------------------------------------------------------------------------
st.subheader("🚪 Jump to a room")

room_pages = [
    ("pages/1_Room1_Dynamic_Programming.py", "🧮 Room 1 - Dynamic Programming",
     "Known model, 10x10 grid, slippery cells. Solved exactly with Value/Policy Iteration."),
    ("pages/2_Room2_SARSA.py", "🌀 Room 2 - SARSA",
     "Unknown model, 10x10 grid, slippery cells. On-policy TD control."),
    ("pages/3_Room3_Q_Learning.py", "⚡ Room 3 - Q-Learning",
     "Unknown model, 10x10 grid, slippery cells + traps. Off-policy TD control."),
    ("pages/4_Room4_Continuous_Control.py", "🎯 Room 4 - Continuous Control",
     "Unknown model, continuous (x, y, vx, vy) state. Linear function approximation."),
    ("pages/5_Room5_Obstacles_Optional.py", "🧱 Room 5 - Dynamic Obstacles (optional)",
     "Room 4 + randomised obstacles and a limited forward observation window."),
]

cols = st.columns(len(room_pages))
for col, (path, label, desc) in zip(cols, room_pages):
    with col:
        st.page_link(path, label=label, use_container_width=True)
        st.caption(desc)

st.markdown(
    """
### Summary

| Room | Environment | Model known? | Algorithm |
|---|---|---|---|
| 1 | 10x10 grid, slippery cells | ✅ Known | Dynamic Programming (Value / Policy Iteration) |
| 2 | 10x10 grid, slippery cells | ❌ Unknown | SARSA (on-policy TD control) |
| 3 | 10x10 grid, slippery cells + traps | ❌ Unknown | Q-Learning (off-policy TD control) |
| 4 | Continuous 10x10m room, state = (x, y, vx, vy) | ❌ Unknown | Linear function approximation |
| 5 *(optional)* | Room 4 + dynamic obstacles, limited forward observation | ❌ Unknown | Linear function approximation |

The faster the agent solves a room, the higher its reward - every room uses a
small per-step penalty combined with a large terminal reward at the exit, so
minimizing steps directly maximizes return.
    """
)

# --------------------------------------------------------------------------
# Cross-room run-history dashboard
# --------------------------------------------------------------------------
st.divider()
st.subheader("📊 All saved runs (across every room)")

all_runs = list_runs()

if not all_runs:
    st.info("No runs saved yet. Open a room above, train/solve it, and it will show up here.")
else:
    st.caption(f"{len(all_runs)} run(s) saved in total across all rooms.")

    # Per-room quick stats
    stat_cols = st.columns(len(ROOM_LABELS))
    for col, room_key in zip(stat_cols, ROOM_LABELS.keys()):
        room_runs = [r for r in all_runs if r["room_key"] == room_key]
        with col:
            st.metric(ROOM_LABELS[room_key].split(" - ")[0], len(room_runs))

    # Full table of every run, every room
    table_rows = []
    for r in all_runs:
        row = {
            "Room": r["room_label"],
            "Saved at": r["timestamp"].replace("T", " "),
            "Algorithm": r["algorithm"],
        }
        row.update(r.get("summary", {}))
        table_rows.append(row)
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    st.markdown(
        "Open any room from the links above to inspect a specific run's saved "
        "plots and parameters, or grab everything at once below."
    )

    dl_col, clear_col = st.columns(2)
    with dl_col:
        st.download_button(
            "⬇️ Download ALL run history (zip) - ready to show a teacher",
            data=zip_all_runs(),
            file_name="escape_room_runs.zip",
            mime="application/zip",
            use_container_width=True,
        )
    with clear_col:
        if st.button("🗑️ Clear ALL run history (every room)", use_container_width=True):
            clear_runs()
            st.rerun()

st.info("👈 Or use the sidebar to open any room directly.")
