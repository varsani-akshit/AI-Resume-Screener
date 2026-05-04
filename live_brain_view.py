#!/usr/bin/env python3
"""
Live candidate brain/score visualizer.

Reads live_state/current_candidate.json and refreshes a dashboard showing:
- Candidate identity + progress
- Skill Fit and breakdown
- TribeV2 Brain Score Akshit and breakdown
- Decision + final score
- Cortical surface map when brain_map is present; otherwise score summary only
"""

import json
import math
import os
import time
from pathlib import Path

import matplotlib as mpl

# Default matplotlib backend on Windows is often TkAgg, which requires Tcl/Tk.
# Broken/missing Tcl (common on some Python installs) raises TclError on startup.
# QtAgg uses PyQt6 and avoids Tcl. Override with MPLBACKEND if you prefer another backend.
if not os.environ.get("MPLBACKEND"):
    mpl.use("qtagg", force=True)

import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.animation import FuncAnimation
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
STATE_PATH = PROJECT_ROOT / "live_state" / "current_candidate.json"


def load_state():
    if not STATE_PATH.exists():
        return None
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def draw_dashboard(fig, state):
    fig.clf()
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1], height_ratios=[1, 1])
    ax_info = fig.add_subplot(gs[0, 0])
    ax_scores = fig.add_subplot(gs[1, 0])
    ax_brain = fig.add_subplot(gs[:, 1])

    ax_info.axis("off")
    ax_scores.axis("off")

    if not state:
        ax_info.text(0.02, 0.8, "Waiting for live state file ...", fontsize=12)
        ax_info.text(0.02, 0.65, str(STATE_PATH), fontsize=8, wrap=True)
        ax_info.text(0.02, 0.5, "Run --score from the same project folder, or use .venv311.", fontsize=10)
        return

    status = state.get("status", "unknown").upper()
    idx = state.get("index", 0)
    total = state.get("total", 0)
    cand = state.get("candidate", {}) or {}

    title = f"Live Screening Monitor | Status: {status} | {idx}/{total}"
    fig.suptitle(title, fontsize=14, fontweight="bold")

    name = cand.get("name", "-")
    email = cand.get("email", "-")
    decision = cand.get("decision", "-")
    final_score = cand.get("final_score", "-")

    ax_info.text(0.02, 0.88, f"Candidate: {name}", fontsize=12)
    ax_info.text(0.02, 0.76, f"Email: {email}", fontsize=10)
    ax_info.text(0.02, 0.62, f"Decision: {decision}", fontsize=11)
    ax_info.text(0.02, 0.50, f"Final Score: {final_score}", fontsize=11)

    skill = cand.get("skill_fit_score")
    brain = cand.get("tribev2_brain_score_akshit")
    diff = cand.get("brain_vs_skill_diff")
    ax_info.text(0.02, 0.34, f"Skill Fit Score: {skill}", fontsize=10)
    ax_info.text(0.02, 0.24, f"TribeV2 Brain Score Akshit: {brain}", fontsize=10)
    ax_info.text(0.02, 0.14, f"Brain vs Skill Diff: {diff}", fontsize=10)

    skill_break = cand.get("skill_breakdown", {}) or {}
    brain_break = cand.get("brain_breakdown", {}) or {}

    rows = [
        ["Degree Fit", f"{skill_break.get('degree_fit', '-')}"],
        ["ML Experience Fit", f"{skill_break.get('ml_experience_fit', '-')}"],
        ["Intent/Personalization Fit", f"{skill_break.get('intent_personalization_fit', '-')}"],
        ["Authenticity", f"{brain_break.get('authenticity', '-')}"],
        ["Clarity", f"{brain_break.get('clarity', '-')}"],
        ["Engagement", f"{brain_break.get('engagement', '-')}"],
        ["Prediction", f"{brain_break.get('prediction', '-')}"],
    ]
    table = ax_scores.table(
        cellText=rows,
        colLabels=["Metric", "Value"],
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.4)

    # Cortical map: prefer top-level brain_map from scorer (JSON), else parse tribe raw JSON.
    auth = float(brain_break.get("authenticity", 50) or 50)
    clarity = float(brain_break.get("clarity", 50) or 50)
    engage = float(brain_break.get("engagement", 50) or 50)
    raw_activity = brain_break.get("raw_activity")
    brain_map = None
    bm_top = cand.get("brain_map")
    if isinstance(bm_top, list) and len(bm_top) > 1000:
        brain_map = np.asarray(bm_top, dtype=float)
    elif isinstance(raw_activity, str):
        try:
            parsed = json.loads(raw_activity)
            if isinstance(parsed, dict) and isinstance(parsed.get("brain_map"), list):
                brain_map = np.asarray(parsed["brain_map"], dtype=float)
        except Exception:
            brain_map = None

    if brain_map is not None and brain_map.size > 1000:
        try:
            from nilearn import datasets, plotting
            from nilearn.surface import load_surf_mesh

            fsavg = datasets.fetch_surf_fsaverage(mesh="fsaverage5")
            coords_l, faces_l = load_surf_mesh(fsavg.pial_left)
            n_left = coords_l.shape[0]
            left = brain_map[:n_left]
            right = brain_map[n_left:n_left * 2]
            if right.size < n_left:
                right = np.pad(right, (0, n_left - right.size), mode="constant")

            # render two hemispheres in the same panel
            sub = gs[:, 1].subgridspec(1, 2)
            ax_l = fig.add_subplot(sub[0, 0], projection="3d")
            ax_r = fig.add_subplot(sub[0, 1], projection="3d")
            for ax in [ax_l, ax_r]:
                ax.set_axis_off()
            plotting.plot_surf_stat_map(
                fsavg.infl_left, left, hemi="left", view="lateral",
                bg_map=fsavg.sulc_left, cmap="hot", colorbar=False, axes=ax_l
            )
            plotting.plot_surf_stat_map(
                fsavg.infl_right, right, hemi="right", view="lateral",
                bg_map=fsavg.sulc_right, cmap="hot", colorbar=False, axes=ax_r
            )
            ax_l.set_title("Left Hemisphere", fontsize=10)
            ax_r.set_title("Right Hemisphere", fontsize=10)
            return
        except Exception:
            pass

    # No vertex-level brain_map in live JSON (or nilearn plot failed): show scores only.
    intensity = np.clip((auth * 0.3 + clarity * 0.4 + engage * 0.3) / 100.0, 0, 1)
    ax_brain.axis("off")
    ax_brain.set_title("TRIBE cortical mesh unavailable for this frame", pad=18, fontsize=11)
    ax_brain.text(
        0.05,
        0.82,
        (
            "Live file has no brain_map (or length too small for fsaverage5). "
            "After a successful --score, brain_map is written here.\n\n"
            f"Scores — Authenticity: {auth:.1f}, Clarity: {clarity:.1f}, "
            f"Engagement: {engage:.1f}, Combined intensity: {intensity:.2f}"
        ),
        transform=ax_brain.transAxes,
        fontsize=10,
        family="monospace",
        va="top",
    )


def main():
    plt.style.use("seaborn-v0_8-darkgrid")
    print(f"Live brain monitor reading: {STATE_PATH}")
    if not STATE_PATH.exists():
        print("(File not created yet — start ultimate_screener.py --score in this project.)")
    fig = plt.figure(figsize=(14, 8))

    def _tick(_frame):
        state = load_state()
        draw_dashboard(fig, state)

    anim = FuncAnimation(fig, _tick, interval=600, cache_frame_data=False)
    # Keep animation object alive for the full GUI session.
    _ = anim
    plt.tight_layout()
    plt.show(block=True)


if __name__ == "__main__":
    main()
