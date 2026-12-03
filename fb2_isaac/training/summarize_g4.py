#!/usr/bin/env python3
"""Evaluate Task G4 off-the-shelf Go2 policies against G3 (04611aa) gates and selection rule (CPU only)."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from summarize_g3 import FEET, eval_g3_gates, load_p8, step1_thresholds  # noqa: E402

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {
    "HuNav": "#eb6834",
    "G3b": "#22a06b",
    "A1 Flat": "#2a78d6",
    "A2 Rough": "#8b5cf6",
    "B HIMLoco": "#d97706",
}


def evaluate_selection_rule(
    label: str,
    g_mul: Dict[str, Any],
    data_mul: Dict[str, Any],
) -> Dict[str, Any]:
    """Apply the pre-declared §0 selection rule under multiply friction."""
    tr = data_mul["trials_200hz"]
    yaw_pos_wz = float(g_mul["c1_pos"]["wz_pct"] or -999.0)
    yaw_neg_wz = float(g_mul["c1_neg"]["wz_pct"] or -999.0)
    min_yaw_wz = min(yaw_pos_wz, yaw_neg_wz)
    dyaw_pos = float(g_mul["c1_pos"]["dyaw_signed_deg"])
    dyaw_neg = float(g_mul["c1_neg"]["dyaw_signed_deg"])
    min_dyaw = min(dyaw_pos, dyaw_neg)
    s03_vx = float(tr["straight_0p3"]["tracking_pct"]["vx"] or 0.0)

    eligible = (
        (not g_mul["any_fall"])
        and (g_mul["total_body_floor"] == 0)
        and (min_yaw_wz >= 70.0)
        and (min_dyaw >= 90.0)
    )
    return {
        "label": label,
        "eligible": eligible,
        "any_fall": bool(g_mul["any_fall"]),
        "total_body_floor": int(g_mul["total_body_floor"]),
        "min_yaw_wz_pct": min_yaw_wz,
        "min_dyaw_deg": min_dyaw,
        "n_pass": int(g_mul["n_pass"]),
        "s03_vx_pct": s03_vx,
        "is_g3b": label == "G3b",
    }


def pick_winner(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Select winner per §0 rules: eligibility -> n_pass -> min_yaw_wz -> s03_vx -> G3b tie win."""
    eligible = [r for r in records if r["eligible"]]
    if not eligible:
        return {"winner": "G3b", "reason": "No policy passed eligibility; fallback to G3b.", "ranked": []}

    def _key(r: Dict[str, Any]) -> Tuple[int, float, float, int]:
        return (
            int(r["n_pass"]),
            round(float(r["min_yaw_wz_pct"]), 6),
            round(float(r["s03_vx_pct"]), 6),
            1 if r["is_g3b"] else 0,
        )

    ranked = sorted(eligible, key=_key, reverse=True)
    return {
        "winner": ranked[0]["label"],
        "reason": (
            f"Winner={ranked[0]['label']} ({ranked[0]['n_pass']}/7 G3 checks, "
            f"min_yaw_wz={ranked[0]['min_yaw_wz_pct']:.2f}%, s03_vx={ranked[0]['s03_vx_pct']:.2f}%)"
        ),
        "ranked": ranked,
    }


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


def make_comparison_plot(
    policies: List[Tuple[str, Dict[str, Any]]],
    hip_rom_thresh: float,
    out_path: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.0), facecolor=SURFACE)
    n = len(policies)
    w = 0.80 / max(n, 1)

    # (a) Velocity tracking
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
    for idx, (label, d) in enumerate(policies):
        vals = [d["trials_200hz"][t]["tracking_pct"][c] or 0.0 for _, t, c in items]
        offset = (idx - (n - 1) / 2.0) * w
        ax.bar(x + offset, vals, width=w, color=COLORS.get(label, "#666666"), label=label)
    ax.axhline(100, color=MUTED, lw=0.9, ls=":")
    ax.plot([0.55, 2.45], [85, 85], color=INK, lw=1.1, ls="--")
    ax.plot([2.55, 4.45], [70, 70], color=INK, lw=1.1, ls="--")
    ax.set_xticks(x, [lbl for lbl, _, _ in items], fontsize=8)
    ax.set_ylabel("tracking [%]", fontsize=8, color=MUTED)

    # (b) Heading traces
    ax = axes[0, 1]
    _style(ax, "(b) Unwrapped heading change in yaw_pos_0p6 & yaw_neg_0p6 [deg]")
    for label, d in policies:
        col = COLORS.get(label, "#666666")
        for i, tname in enumerate(("yaw_pos_0p6", "yaw_neg_0p6")):
            t, h = _heading_trace(d["trials_200hz"][tname])
            ax.plot(t, h, color=col, lw=1.9, label=label if i == 0 else None)
            ax.annotate(
                f"{label}:{h[-1]:+.0f}°",
                (t[-1], h[-1]),
                xytext=(3, 0),
                textcoords="offset points",
                fontsize=6.8,
                color=col,
                va="center",
            )
    tt = np.linspace(0, 6, 2)
    for s in (1, -1):
        ax.plot(tt, s * math.degrees(0.6) * tt, color=MUTED, lw=0.9, ls=":")
        ax.axhline(s * 90, color=INK, lw=0.9, ls="--")
    ax.set_xlim(0, 7.1)
    ax.set_xlabel("time [s]", fontsize=8, color=MUTED)
    ax.set_ylabel("heading [deg]", fontsize=8, color=MUTED)

    # (c) Hip ROM
    ax = axes[1, 0]
    _style(ax, f"(c) Steady mean hip ROM [deg] (primary gate >= {hip_rom_thresh:.2f}°, secondary 8.0°)")
    cats = ["yaw_pos_0p6", "yaw_neg_0p6", "straight_0p5"]
    xc = np.arange(len(cats))
    for idx, (label, d) in enumerate(policies):
        vals = [d["trials_200hz"][t]["joint_metrics"]["steady"]["groups"]["hip"]["mean_rom_deg"] for t in cats]
        offset = (idx - (n - 1) / 2.0) * w
        bars = ax.bar(xc + offset, vals, width=w, color=COLORS.get(label, "#666666"), label=label)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.1f}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=6.5, color=MUTED)
    ax.axhline(hip_rom_thresh, color=INK, lw=1.1, ls="--")
    ax.axhline(8.0, color=MUTED, lw=0.9, ls=":")
    ax.set_xticks(xc, cats, fontsize=8)
    ax.set_ylabel("mean hip ROM [deg]", fontsize=8, color=MUTED)

    # (d) Min per-foot debounced lift-offs
    ax = axes[1, 1]
    _style(ax, "(d) Minimum per-foot debounced lift-offs across 4 feet (yaw gate >= 6)")
    ycats = ["yaw_pos_0p6", "yaw_neg_0p6", "straight_0p5", "walk_turn_0p5_0p4"]
    xy = np.arange(len(ycats))
    for idx, (label, d) in enumerate(policies):
        vals = [
            min(d["trials_200hz"][t]["stepping_metrics"]["per_foot"][f]["debounced_liftoffs"] for f in FEET)
            for t in ycats
        ]
        offset = (idx - (n - 1) / 2.0) * w
        bars = ax.bar(xy + offset, vals, width=w, color=COLORS.get(label, "#666666"), label=label)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=7.0, color=MUTED)
    ax.axhline(6, color=INK, lw=1.1, ls="--")
    ax.annotate("gate >= 6", (3.35, 6.2), fontsize=7.5, color=INK, ha="right")
    ax.set_xticks(xy, ycats, fontsize=8)
    ax.set_ylabel("min lift-offs across 4 feet", fontsize=8, color=MUTED)

    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS.get(lbl, "#666666")) for lbl, _ in policies]
    handles.append(plt.Line2D([], [], color=INK, lw=1.1, ls="--"))
    fig.legend(
        handles,
        [lbl for lbl, _ in policies] + ["pre-declared gate"],
        loc="upper left",
        ncol=len(policies) + 1,
        fontsize=9,
        frameon=False,
        labelcolor=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out_path}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mul", action="append", required=True, help="Label=path/to/multiply/p8_go2_hunav.json")
    p.add_argument("--avg", action="append", required=True, help="Label=path/to/default/p8_go2_hunav.json")
    p.add_argument("--hunav-label", default="HuNav")
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-plot", default=None)
    args = p.parse_args()

    mul_runs = [(item.split("=", 1)[0], load_p8(item.split("=", 1)[1])) for item in args.mul]
    avg_runs = [(item.split("=", 1)[0], load_p8(item.split("=", 1)[1])) for item in args.avg]
    mul_dict = dict(mul_runs)
    avg_dict = dict(avg_runs)

    th_mul = step1_thresholds(mul_dict[args.hunav_label], "steady")
    th_avg = step1_thresholds(avg_dict[args.hunav_label], "steady")

    hip_rom_primary = th_mul["fixed_hip_rom_threshold_deg"]  # 21.6539 deg
    hip_vel_primary = th_mul["fixed_straight_0p5_hip_quietness_limit_radps"]  # 1.0076 rad/s
    hip_rom_secondary = th_avg["fixed_hip_rom_threshold_deg"]  # 8.0000 deg

    out: Dict[str, Any] = {
        "thresholds_primary_multiply": th_mul,
        "thresholds_secondary_default": th_avg,
        "primary_multiply": {},
        "secondary_default": {},
        "secondary_hip_rom_8deg_multiply": {},
        "selection_records": [],
        "selection_result": {},
    }

    print(
        f"Thresholds: primary hip_rom>={hip_rom_primary:.4f} deg, hip_vel<={hip_vel_primary:.4f} rad/s | "
        f"secondary hip_rom>={hip_rom_secondary:.4f} deg"
    )

    print("\n=== PRIMARY (multiply friction, 04611aa yardstick) ===")
    sel_records: List[Dict[str, Any]] = []
    for label, data in mul_runs:
        g = eval_g3_gates(data, hip_rom_primary, hip_vel_primary)
        g_sec = eval_g3_gates(data, hip_rom_secondary, hip_vel_primary)
        out["primary_multiply"][label] = g
        out["secondary_hip_rom_8deg_multiply"][label] = g_sec
        rec = evaluate_selection_rule(label, g, data)
        sel_records.append(rec)
        print(
            f"  {label:10s}: {g['n_pass']}/7 (eligible={rec['eligible']}) | "
            f"C1={int(g['c1_inplace_yaw'])} C2={int(g['c2_straight_0p3_bf0'])} C3={int(g['c3_walk_height_ge_0p28'])} "
            f"C4={int(g['c4_no_fall_no_bf'])} C5={int(g['c5_walk_turn_ge_50'])} C6={int(g['c6_straight_ge_85'])} "
            f"C7={int(g['c7_anti_hacking'])} | "
            f"yaw+={g['c1_pos']['wz_pct']:.1f}%({g['c1_pos']['dyaw_signed_deg']:+.1f}°,LO={g['c1_pos']['min_liftoffs']},ROM={g['c1_pos']['hip_rom_deg']:.2f}°) "
            f"yaw-={g['c1_neg']['wz_pct']:.1f}%({g['c1_neg']['dyaw_signed_deg']:+.1f}°,LO={g['c1_neg']['min_liftoffs']},ROM={g['c1_neg']['hip_rom_deg']:.2f}°) "
            f"s03={rec['s03_vx_pct']:.1f}% s05={g['s05_vx_pct']:.1f}% s08={g['s08_vx_pct']:.1f}% "
            f"hipRMS={g['s05_hip_rms_vel']:.3f} pitch={g['s05_pitch_std']:.3f}° roll={g['s05_roll_std']:.3f}° "
            f"minZ={g['min_walk_z_m']:.4f}m bf={g['total_body_floor']} fell={g['any_fall']} | sec8deg={g_sec['n_pass']}/7"
        )

    out["selection_records"] = sel_records
    out["selection_result"] = pick_winner(sel_records)
    print("\n=== SELECTION RESULT ===")
    print(json.dumps(out["selection_result"], indent=2))

    print("\n=== SECONDARY (default/average friction, 04611aa yardstick) ===")
    for label, data in avg_runs:
        g = eval_g3_gates(data, hip_rom_primary, hip_vel_primary)
        out["secondary_default"][label] = g
        print(
            f"  {label:10s}: {g['n_pass']}/7 | "
            f"C1={int(g['c1_inplace_yaw'])} C2={int(g['c2_straight_0p3_bf0'])} C3={int(g['c3_walk_height_ge_0p28'])} "
            f"C4={int(g['c4_no_fall_no_bf'])} C5={int(g['c5_walk_turn_ge_50'])} C6={int(g['c6_straight_ge_85'])} "
            f"C7={int(g['c7_anti_hacking'])} | "
            f"yaw+={g['c1_pos']['wz_pct']:.1f}%({g['c1_pos']['dyaw_signed_deg']:+.1f}°,LO={g['c1_pos']['min_liftoffs']}) "
            f"yaw-={g['c1_neg']['wz_pct']:.1f}%({g['c1_neg']['dyaw_signed_deg']:+.1f}°,LO={g['c1_neg']['min_liftoffs']}) "
            f"s05={g['s05_vx_pct']:.1f}% s08={g['s08_vx_pct']:.1f}% "
            f"hipRMS={g['s05_hip_rms_vel']:.3f} pitch={g['s05_pitch_std']:.3f}° roll={g['s05_roll_std']:.3f}° "
            f"minZ={g['min_walk_z_m']:.4f}m bf={g['total_body_floor']} fell={g['any_fall']}"
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {args.out_json}")

    if args.out_plot:
        make_comparison_plot(mul_runs, hip_rom_primary, args.out_plot)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
