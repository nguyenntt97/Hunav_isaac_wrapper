#!/usr/bin/env python3
"""Plot per-policy joint angles (hip abduction) and debounced foot contacts from P8 joint telemetry.

Reads ``p8_go2_hunav.json`` and ``joints_telemetry.npz`` produced by ``p8_go2_hunav.py --log-joints``.
Outputs:
  - ``<out>/<prefix>_hip_and_contacts.png``: 4x2 grid (rows = yaw_pos_0p6, yaw_neg_0p6, straight_0p5,
    walk_turn_0p5_0p4; left = 4 hip joint angles [deg], right = 4-foot contact bars + debounced stats).
  - ``<out>/<prefix>_joint_rom_rms.png``: 2-panel bar chart of per-joint ROM [deg] and RMS velocity [rad/s]
    for yaw_pos_0p6, yaw_neg_0p6, and straight_0p5.

Usage (CPU only):
    python fb2_isaac/training/plot_joints_g3.py --p8-dir <dir> --name <label> --prefix <slug> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
LEG_COLORS = {
    "FL": "#2a78d6",
    "FR": "#eb6834",
    "RL": "#22a06b",
    "RR": "#8250df",
}
TRIALS = ["yaw_pos_0p6", "yaw_neg_0p6", "straight_0p5", "walk_turn_0p5_0p4"]
FEET = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]


def _style(ax, title: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def plot_hip_and_contacts(data: dict, npz: np.lib.npyio.NpzFile, name: str, path: str) -> None:
    fig, axes = plt.subplots(len(TRIALS), 2, figsize=(13.5, 9.2), facecolor=SURFACE, sharex="col")
    for r, tname in enumerate(TRIALS):
        t = npz[f"{tname}__t"]
        q_deg = np.rad2deg(npz[f"{tname}__q"])  # (N, 12); indices 0..3 = FL/FR/RL/RR hip
        ff = npz[f"{tname}__foot_forces_n"]  # (N, 4)
        trial_d = data["trials_200hz"][tname]
        hip_grp = trial_d["joint_metrics"]["steady"]["groups"]["hip"]
        sm = trial_d["stepping_metrics"]["per_foot"]

        # Left panel: 4 hip joint angles
        ax_l = axes[r, 0]
        _style(
            ax_l,
            f"{tname} ({name}) — hip angles [deg] | steady mean ROM {hip_grp['mean_rom_deg']:.1f} deg, "
            f"RMS vel {hip_grp['mean_rms_vel_radps']:.2f} rad/s",
        )
        for j, leg in enumerate(("FL", "FR", "RL", "RR")):
            ax_l.plot(t, q_deg[:, j], color=LEG_COLORS[leg], lw=1.3, label=f"{leg}_hip" if r == 0 else None)
        ax_l.axvline(2.0, color=INK, lw=0.8, ls="--")
        ax_l.set_ylabel("angle [deg]", fontsize=8, color=MUTED)

        # Right panel: 4-foot contact bars (f > 0.5 N) + debounced lift-offs & stance duty
        ax_r = axes[r, 1]
        lo_str = " ".join(f"{f[:2]}:{sm[f]['debounced_liftoffs']}" for f in FEET)
        du_str = " ".join(f"{f[:2]}:{sm[f]['stance_duty_factor']:.2f}" for f in FEET)
        _style(ax_r, f"{tname} ({name}) — foot contacts (>0.5 N) | liftoffs [{lo_str}] | duty [{du_str}]")
        ax_r.grid(False)
        for fi, fname in enumerate(FEET):
            leg = fname[:2]
            c = (ff[:, fi] > 0.5).astype(np.int8)
            edges = np.flatnonzero(np.diff(np.concatenate([[0], c, [0]])))
            spans = [(a * 0.005, (b - a) * 0.005) for a, b in zip(edges[::2], edges[1::2])]
            ax_r.broken_barh(spans, (fi - 0.38, 0.76), color=LEG_COLORS[leg], alpha=0.85)
        ax_r.set_yticks(range(4), FEET, fontsize=8)
        ax_r.invert_yaxis()
        ax_r.axvline(2.0, color=INK, lw=0.8, ls="--")

    axes[-1, 0].set_xlabel("time [s] (dashed = steady window t >= 2.0 s)", fontsize=8, color=MUTED)
    axes[-1, 1].set_xlabel("time [s] (dashed = steady window t >= 2.0 s)", fontsize=8, color=MUTED)
    axes[-1, 0].set_xlim(0.0, 6.05)
    axes[-1, 1].set_xlim(0.0, 6.05)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=4, fontsize=9, frameon=False, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {path}")


def plot_joint_rom_rms(data: dict, name: str, path: str) -> None:
    show_trials = ["yaw_pos_0p6", "yaw_neg_0p6", "straight_0p5"]
    colors = ["#2a78d6", "#eb6834", "#22a06b"]
    jnames = data["trials_200hz"]["straight_0p5"]["joint_metrics"]["joint_names"]
    short = [j.replace("_joint", "") for j in jnames]
    x = np.arange(len(jnames))
    w = 0.26

    fig, axes = plt.subplots(2, 1, figsize=(12.5, 6.8), facecolor=SURFACE, sharex=True)
    for idx_t, (tname, col) in enumerate(zip(show_trials, colors)):
        pj = data["trials_200hz"][tname]["joint_metrics"]["steady"]["per_joint"]
        roms = [pj[j]["rom_deg"] for j in jnames]
        vels = [pj[j]["rms_vel_radps"] for j in jnames]
        off = (idx_t - 1) * w
        axes[0].bar(x + off, roms, width=w, color=col, label=tname)
        axes[1].bar(x + off, vels, width=w, color=col, label=tname)

    _style(axes[0], f"{name} — Per-joint steady-state Range of Motion (t >= 2.0 s) [deg]")
    axes[0].set_ylabel("ROM [deg]", fontsize=8, color=MUTED)
    _style(axes[1], f"{name} — Per-joint steady-state RMS Velocity (t >= 2.0 s) [rad/s]")
    axes[1].set_ylabel("RMS vel [rad/s]", fontsize=8, color=MUTED)
    axes[1].set_xticks(x, short, fontsize=8, rotation=30, ha="right")
    axes[0].legend(loc="upper left", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {path}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--p8-dir", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--prefix", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.p8_dir, "p8_go2_hunav.json"), encoding="utf-8") as fh:
        data = json.load(fh)
    npz = np.load(os.path.join(args.p8_dir, "joints_telemetry.npz"))
    plot_hip_and_contacts(data, npz, args.name, os.path.join(args.out, f"{args.prefix}_hip_and_contacts.png"))
    plot_joint_rom_rms(data, args.name, os.path.join(args.out, f"{args.prefix}_joint_rom_rms.png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
