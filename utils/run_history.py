"""
Persistent run-history for the RL Escape Room.

Every time an agent is trained/solved in a room, we save:
  - the hyperparameters used
  - summary metrics (steps to exit, episodes, convergence, etc.)
  - the learning-curve / grid plots (as PNG)
  - the raw curves (as JSON) in case they need to be re-plotted later

Everything lives on disk under `runs/<room_key>/<timestamp>_<run_id>/`, so the
folder can be committed to GitHub or zipped up and handed to a teacher without
needing to re-run any training live.

Note: on Streamlit Community Cloud the filesystem is ephemeral and is wiped on
redeploy/reboot, so for a permanent record you should periodically download
the zip (see `zip_all_runs`) and commit the `runs/` folder to your repo.
"""

import io
import json
import os
import uuid
import zipfile
from datetime import datetime
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_ROOT = PROJECT_ROOT / "runs"

ROOM_LABELS = {
    "room1": "Room 1 - Dynamic Programming",
    "room2": "Room 2 - SARSA",
    "room3": "Room 3 - Q-Learning",
    "room4": "Room 4 - Continuous Control",
    "room5": "Room 5 - Dynamic Obstacles",
}


def _room_dir(room_key: str) -> Path:
    d = RUNS_ROOT / room_key
    d.mkdir(parents=True, exist_ok=True)
    return d


def _to_jsonable(obj):
    """Best-effort conversion of numpy/other objects to JSON-safe python types."""
    try:
        import numpy as np
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:
        pass
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def save_run(room_key, algorithm, params, summary, history=None, figures=None):
    """
    Save one training/solve run to disk.

    room_key:   short id, e.g. "room1"
    algorithm:  string, e.g. "Q-Learning"
    params:     dict of hyperparameters / environment settings used
    summary:    dict of headline metrics, e.g. {"steps_to_exit": 14, "episodes": 2000}
    history:    optional dict of raw curves (rewards/steps/epsilon/deltas)
    figures:    optional dict[name -> matplotlib Figure] to save as PNG

    Returns the run record (dict) that was saved.
    """
    ts = datetime.now()
    run_id = uuid.uuid4().hex[:6]
    folder_name = f"{ts.strftime('%Y%m%d_%H%M%S')}_{run_id}"
    run_dir = _room_dir(room_key) / folder_name
    run_dir.mkdir(parents=True, exist_ok=True)

    record = {
        "run_id": run_id,
        "timestamp": ts.isoformat(timespec="seconds"),
        "room_key": room_key,
        "room_label": ROOM_LABELS.get(room_key, room_key),
        "algorithm": algorithm,
        "params": _to_jsonable(params),
        "summary": _to_jsonable(summary),
    }

    with open(run_dir / "meta.json", "w") as f:
        json.dump(record, f, indent=2)

    if history is not None:
        with open(run_dir / "history.json", "w") as f:
            json.dump(_to_jsonable(history), f)

    if figures:
        for name, fig in figures.items():
            fig.savefig(run_dir / f"{name}.png", dpi=130, bbox_inches="tight")

    record["_dir"] = str(run_dir)
    return record


def list_runs(room_key=None):
    """Return all saved run records (dicts), newest first."""
    records = []
    rooms = [room_key] if room_key else list(ROOM_LABELS.keys())
    for rk in rooms:
        rdir = RUNS_ROOT / rk
        if not rdir.exists():
            continue
        for run_folder in sorted(rdir.iterdir(), reverse=True):
            meta_path = run_folder / "meta.json"
            if meta_path.exists():
                try:
                    with open(meta_path) as f:
                        rec = json.load(f)
                    rec["_dir"] = str(run_folder)
                    records.append(rec)
                except (json.JSONDecodeError, OSError):
                    continue
    records.sort(key=lambda r: r["timestamp"], reverse=True)
    return records


def clear_runs(room_key=None):
    """Delete saved runs for one room (or all rooms if room_key is None)."""
    import shutil
    rooms = [room_key] if room_key else list(ROOM_LABELS.keys())
    for rk in rooms:
        rdir = RUNS_ROOT / rk
        if rdir.exists():
            shutil.rmtree(rdir)


def zip_all_runs():
    """Return in-memory zip bytes of the entire runs/ folder (for download)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        if RUNS_ROOT.exists():
            for path in RUNS_ROOT.rglob("*"):
                if path.is_file():
                    zf.write(path, path.relative_to(RUNS_ROOT.parent))
    buf.seek(0)
    return buf.getvalue()


def render_history_section(room_key, extra_columns=None):
    """
    Drop-in Streamlit section: shows a table of all saved runs for this room,
    lets the user open any past run's saved plots, and offers a clear button.
    Call this near the bottom of a room page.
    """
    st.divider()
    st.subheader("📁 Run history (saved to disk)")

    runs = list_runs(room_key)
    if not runs:
        st.info("No runs saved yet for this room. Train/solve the room above - "
                 "every run is saved automatically.")
        return

    table_rows = []
    for r in runs:
        row = {
            "Saved at": r["timestamp"].replace("T", " "),
            "Algorithm": r["algorithm"],
        }
        row.update(r.get("summary", {}))
        table_rows.append(row)

    st.caption(f"{len(runs)} run(s) saved for this room.")
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    labels = [f'{r["timestamp"].replace("T", " ")} - {r["algorithm"]} '
              f'({", ".join(f"{k}={v}" for k, v in list(r.get("summary", {}).items())[:2])})'
              for r in runs]
    idx = st.selectbox(
        "Open a past run to view its saved plots / parameters",
        options=list(range(len(runs))),
        format_func=lambda i: labels[i],
        key=f"{room_key}_history_select",
    )
    chosen = runs[idx]
    run_dir = Path(chosen["_dir"])

    with st.expander("Parameters used in this run", expanded=False):
        st.json(chosen.get("params", {}))

    png_files = sorted(run_dir.glob("*.png"))
    if png_files:
        cols = st.columns(len(png_files))
        for c, png in zip(cols, png_files):
            with c:
                st.image(str(png), caption=png.stem, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in run_dir.iterdir():
                zf.write(f, f.name)
        st.download_button(
            "⬇️ Download this run (zip)",
            data=zbuf.getvalue(),
            file_name=f"{room_key}_{chosen['run_id']}.zip",
            mime="application/zip",
            key=f"{room_key}_dl_{chosen['run_id']}",
        )
    with col_b:
        if st.button("🗑️ Clear all history for this room", key=f"{room_key}_clear"):
            clear_runs(room_key)
            st.rerun()
