#!/usr/bin/env python3
"""Generate a 4-policy side-by-side comparison figure (HuNav, G2, G3a, G3b) from P8 JSONs (CPU only)."""

from __future__ import annotations

import argparse
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {
    "HuNav": "#eb6834",
    "G2": "#9a9893",
    "G3a": "#2a78d6",
    "G3b": "#22a06b",
}
FEET = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")


def _style(ax, title: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def _heading_trace(trial: dict) -> tuple[np.ndarray, np.ndarray]:
    tr = trial["rendered_trace"]
    t = np.array([s["t"] for s in tr])
    yaw = np.rad2deg(np.unwrap(np.deg2rad([s["base_rpy_deg"][2] for s in tr])))
    return t, yaw - yaw[0]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hunav", required=True)
    p.add_argument("--g2", required=True)
    p.add_argument("--g3a", required=True)
    p.add_argument("--g3b", required=True)
    p.add_argument("--hip-rom-thresh", type=float, required=True)
    p.add_argument("--hip-vel-limit", type=float, required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    policies = [
        ("HuNav", json.load(open(args.hunav, encoding="utf-8"))),
        ("G2", json.load(open(args.g2, encoding="utf-8"))),
        ("G3a", json.load(open(args.g3a, encoding="utf-8"))),
        ("G3b", json.load(open(args.g3b, encoding="utf-8"))),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.8), facecolor=SURFACE)

    # (a) Velocity tracking across key trials
    ax = axes[0, 0]
    _style(ax, "(a) Steady-state velocity tracking [% of command] (multiply friction)")
    items = [
        ("s03\nvx", "straight_0p3", "vx"),
        ("s05\nvx", "straight_0p5", "vx"),
        ("s08\nvx", "straight_0p8", "vx"),
        ("yaw+\nwz", "yaw_pos_0p6", "wz"),
        ("yaw-\nwz", "yaw_neg_0p6", "wz"),
        ("wt\nvx", "walk_turn_0p5_0p4", "vx"),
        ("wt\nwz", "walk_turn_0p5_0p4", "wz"),
    ]
    x = np.arange(len(items))
    w = 0.20
    for idx, (label, d) in enumerate(policies):
        vals = [d["trials_200hz"][t]["tracking_pct"][c] or 0.0 for _, t, c in items]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, color=COLORS[label], label=label)
    ax.axhline(100, color=MUTED, lw=0.9, ls=":")
    ax.plot([0.55, 2.45], [85, 85], color=INK, lw=1.1, ls="--")
    ax.plot([2.55, 4.45], [70, 70], color=INK, lw=1.1, ls="--")
    ax.set_xticks(x, [lbl for lbl, _, _ in items], fontsize=8)
    ax.set_ylabel("tracking [%]", fontsize=8, color=MUTED)

    # (b) Heading traces in yaw_pos_0p6 and yaw_neg_0p6
    ax = axes[0, 1]
    _style(ax, "(b) Unwrapped heading change in yaw_pos_0p6 & yaw_neg_0p6 [deg]")
    for label, d in policies:
        for i, tname in enumerate(("yaw_pos_0p6", "yaw_neg_0p6")):
            t, h = _heading_trace(d["trials_200hz"][tname])
            ls = "-" if i == 0 else "-"
            ax.plot(t, h, color=COLORS[label], lw=1.9, ls=ls, label=label if i == 0 else None)
            ax.annotate(
                f"{label}:{h[-1]:+.0f}°",
                (t[-1], h[-1]),
                xytext=(3, 0),
                textcoords="offset points",
                fontsize=7,
                color=COLORS[label],
                va="center",
            )
    tt = np.linspace(0, 6, 2)
    for s in (1, -1):
        ax.plot(tt, s * math.degrees(0.6) * tt, color=MUTED, lw=0.9, ls=":")
        ax.axhline(s * 90, color=INK, lw=0.9, ls="--")
    ax.set_xlim(0, 6.85)
    ax.set_xlabel("time [s]", fontsize=8, color=MUTED)
    ax.set_ylabel("heading [deg]", fontsize=8, color=MUTED)

    # (c) Hip ROM in yaw_pos/yaw_neg + straight_0p5 hip RMS velocity (dual metric bar)
    ax = axes[1, 0]
    _style(ax, f"(c) Steady mean hip ROM in yaw trials [deg] (gate >= {args.hip_rom_thresh:.2f}°, ref 8°)")
    cats = ["yaw_pos_0p6", "yaw_neg_0p6", "straight_0p5"]
    xc = np.arange(len(cats))
    for idx, (label, d) in enumerate(policies):
        vals = [d["trials_200hz"][t]["joint_metrics"]["steady"]["groups"]["hip"]["mean_rom_deg"] for t in cats]
        bars = ax.bar(xc + (idx - 1.5) * w, vals, width=w, color=COLORS[label], label=label)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.1f}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=6.8, color=MUTED)
    ax.axhline(args.hip_rom_thresh, color=INK, lw=1.1, ls="--", label=f"Step 1 gate ({args.hip_rom_thresh:.2f}°)")
    ax.axhline(8.0, color=MUTED, lw=0.9, ls=":", label="8.0° floor")
    ax.set_xticks(xc, cats, fontsize=8)
    ax.set_ylabel("mean hip ROM [deg]", fontsize=8, color=MUTED)

    # (d) Min per-foot debounced lift-offs in yaw_pos/yaw_neg & straight_0p5 hip RMS vel
    ax = axes[1, 1]
    _style(ax, "(d) Minimum per-foot debounced lift-offs in yaw trials (gate >= 6)")
    ycats = ["yaw_pos_0p6", "yaw_neg_0p6", "straight_0p5", "walk_turn_0p5_0p4"]
    xy = np.arange(len(ycats))
    for idx, (label, d) in enumerate(policies):
        vals = [
            min(d["trials_200hz"][t]["stepping_metrics"]["per_foot"][f]["debounced_liftoffs"] for f in FEET)
            for t in ycats
        ]
        bars = ax.bar(xy + (idx - 1.5) * w, vals, width=w, color=COLORS[label], label=label)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=7.2, color=MUTED)
    ax.axhline(6, color=INK, lw=1.1, ls="--")
    ax.annotate("gate >= 6", (3.35, 6.2), fontsize=7.5, color=INK, ha="right")
    ax.set_xticks(xy, ycats, fontsize=8)
    ax.set_ylabel("min lift-offs across 4 feet", fontsize=8, color=MUTED)

    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[lbl]) for lbl, _ in policies]
    handles.append(plt.Line2D([], [], color=INK, lw=1.1, ls="--"))
    fig.legend(
        handles,
        ["HuNav", "G2", "G3a", "G3b", "pre-declared gate"],
        loc="upper left",
        ncol=5,
        fontsize=9,
        frameon=False,
        labelcolor=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
