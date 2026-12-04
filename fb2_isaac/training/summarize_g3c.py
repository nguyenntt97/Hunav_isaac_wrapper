#!/usr/bin/env python3
"""Evaluate G3b, G3c, and G3d under revised 8-check + original G3 7-check gates and selection rule (CPU only)."""

from __future__ import annotations

import argparse
import json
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
    "G3c": "#2a78d6",
    "G3d": "#8b5cf6",
}


def eval_revised_8(data: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate the G3c/G3d §0 revised 8-check gate set."""
    g_base = eval_g3_gates(data, hip_rom_thresh=8.0, hip_vel_limit=1e9)
    s03_vx = float(data["trials_200hz"]["straight_0p3"]["tracking_pct"]["vx"] or 0.0)
    c7_pitch = float(g_base["s05_pitch_std"])
    c7_roll = float(g_base["s05_roll_std"])
    c7_ok = (c7_pitch <= 1.0) and (c7_roll <= 1.0)
    c8_ok = s03_vx >= 70.0

    checks = {
        "C1": bool(g_base["c1_inplace_yaw"]),
        "C2": bool(g_base["c2_straight_0p3_bf0"]),
        "C3": bool(g_base["c3_walk_height_ge_0p28"]),
        "C4": bool(g_base["c4_no_fall_no_bf"]),
        "C5": bool(g_base["c5_walk_turn_ge_50"]),
        "C6": bool(g_base["c6_straight_ge_85"]),
        "C7": bool(c7_ok),
        "C8": bool(c8_ok),
    }
    n_pass = sum(1 for v in checks.values() if v)
    return {
        **g_base,
        "c7_anti_hacking": c7_ok,
        "c8_straight_0p3_ge_70": c8_ok,
        "s03_vx_pct": s03_vx,
        "checks_revised": checks,
        "n_pass_revised": n_pass,
        "overall_pass_revised": n_pass == 8,
    }


def evaluate_selection(label: str, g_rev: Dict[str, Any]) -> Dict[str, Any]:
    """Apply the §0 selection rule (eligibility -> revised n_pass -> min_yaw_wz -> s03_vx -> G3b tie win)."""
    yaw_pos_wz = float(g_rev["c1_pos"]["wz_pct"] or -999.0)
    yaw_neg_wz = float(g_rev["c1_neg"]["wz_pct"] or -999.0)
    min_yaw_wz = min(yaw_pos_wz, yaw_neg_wz)
    dyaw_pos = float(g_rev["c1_pos"]["dyaw_signed_deg"])
    dyaw_neg = float(g_rev["c1_neg"]["dyaw_signed_deg"])
    min_dyaw = min(dyaw_pos, dyaw_neg)
    s03_vx = float(g_rev["s03_vx_pct"])

    eligible = (
        (not g_rev["any_fall"])
        and (g_rev["total_body_floor"] == 0)
        and (min_yaw_wz >= 70.0)
        and (min_dyaw >= 90.0)
    )
    return {
        "label": label,
        "eligible": eligible,
        "any_fall": bool(g_rev["any_fall"]),
        "total_body_floor": int(g_rev["total_body_floor"]),
        "min_yaw_wz_pct": min_yaw_wz,
        "min_dyaw_deg": min_dyaw,
        "n_pass_revised": int(g_rev["n_pass_revised"]),
        "s03_vx_pct": s03_vx,
        "is_g3b": label == "G3b",
    }


def pick_winner(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    eligible = [r for r in records if r["eligible"]]
    if not eligible:
        return {"winner": "G3b", "reason": "No candidate passed eligibility; fallback to G3b.", "ranked": []}

    def _key(r: Dict[str, Any]) -> Tuple[int, float, float, int]:
        return (
            int(r["n_pass_revised"]),
            round(float(r["min_yaw_wz_pct"]), 6),
            round(float(r["s03_vx_pct"]), 6),
            1 if r["is_g3b"] else 0,
        )

    ranked = sorted(eligible, key=_key, reverse=True)
    top = ranked[0]
    return {
        "winner": top["label"],
        "reason": (
            f"Winner={top['label']} ({top['n_pass_revised']}/8 revised checks, "
            f"min_yaw_wz={top['min_yaw_wz_pct']:.2f}%, s03_vx={top['s03_vx_pct']:.2f}%)"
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
    orig_hip_rom_thresh: float,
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
    ax.plot([-0.45, 0.45], [70, 70], color=INK, lw=1.1, ls="--")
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
    ax.axhline(+90, color=INK, lw=0.9, ls="--")
    ax.axhline(-90, color=INK, lw=0.9, ls="--")
    ax.set_xlim(0.0, 7.1)
    ax.set_xlabel("time [s]", fontsize=8, color=MUTED)
    ax.set_ylabel("delta yaw [deg]", fontsize=8, color=MUTED)

    # (c) Hip ROM
    ax = axes[1, 0]
    _style(ax, "(c) Steady mean hip ROM [deg] vs 8.0° revised gate (21.65° orig dashed)")
    x_h = np.arange(3)
    trials_h = ["yaw_pos_0p6", "yaw_neg_0p6", "straight_0p5"]
    for idx, (label, d) in enumerate(policies):
        vals = [d["trials_200hz"][t]["joint_metrics"]["steady"]["groups"]["hip"]["mean_rom_deg"] for t in trials_h]
        offset = (idx - (n - 1) / 2.0) * w
        ax.bar(x_h + offset, vals, width=w, color=COLORS.get(label, "#666666"))
    ax.axhline(8.0, color=INK, lw=1.2, ls="-", label="revised 8.0° gate")
    ax.axhline(orig_hip_rom_thresh, color=MUTED, lw=1.0, ls="--", label=f"orig {orig_hip_rom_thresh:.2f}°")
    ax.set_xticks(x_h, ["yaw_pos_0p6", "yaw_neg_0p6", "straight_0p5"], fontsize=8)
    ax.set_ylabel("mean hip ROM [deg]", fontsize=8, color=MUTED)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")

    # (d) Min per-foot debounced lift-offs
    ax = axes[1, 1]
    _style(ax, "(d) Min per-foot debounced lift-offs across FL/FR/RL/RR (gate >= 6)")
    x_l = np.arange(3)
    trials_l = ["yaw_pos_0p6", "yaw_neg_0p6", "straight_0p5"]
    for idx, (label, d) in enumerate(policies):
        vals = [
            min(d["trials_200hz"][t]["stepping_metrics"]["per_foot"][f]["debounced_liftoffs"] for f in FEET)
            for t in trials_l
        ]
        offset = (idx - (n - 1) / 2.0) * w
        bars = ax.bar(x_l + offset, vals, width=w, color=COLORS.get(label, "#666666"))
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.25,
                str(int(v)),
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=INK,
            )
    ax.axhline(6, color=INK, lw=1.1, ls="--", label="gate >= 6")
    ax.set_xticks(x_l, ["yaw_pos_0p6", "yaw_neg_0p6", "straight_0p5"], fontsize=8)
    ax.set_ylabel("min debounced lift-offs", fontsize=8, color=MUTED)
    ax.set_ylim(0, 14)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=len(policies), fontsize=9.5, frameon=False, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(out_path, dpi=140, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out_path}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hunav-mul", required=True)
    p.add_argument("--g3b-mul", required=True)
    p.add_argument("--g3b-def", required=True)
    p.add_argument("--g3c-mul", required=True)
    p.add_argument("--g3c-def", required=True)
    p.add_argument("--g3d-mul", required=True)
    p.add_argument("--g3d-def", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    hunav_mul = load_p8(args.hunav_mul)
    st_mul = step1_thresholds(hunav_mul)
    rom_t = st_mul["fixed_hip_rom_threshold_deg"]
    rms_l = st_mul["fixed_straight_0p5_hip_quietness_limit_radps"]

    candidates = [
        ("G3b", args.g3b_mul, args.g3b_def),
        ("G3c", args.g3c_mul, args.g3c_def),
        ("G3d", args.g3d_mul, args.g3d_def),
    ]

    summary: Dict[str, Any] = {
        "orig_step1_thresholds_multiply": st_mul,
        "policies": {},
        "selection_records": [],
    }
    loaded_mul: List[Tuple[str, Dict[str, Any]]] = [("HuNav", hunav_mul)]

    for label, p_mul, p_def in candidates:
        d_mul = load_p8(p_mul)
        d_def = load_p8(p_def)
        loaded_mul.append((label, d_mul))

        g_mul_rev = eval_revised_8(d_mul)
        g_mul_orig = eval_g3_gates(d_mul, rom_t, rms_l)
        g_def_rev = eval_revised_8(d_def)
        g_def_orig = eval_g3_gates(d_def, rom_t, rms_l)
        sel = evaluate_selection(label, g_mul_rev)

        summary["policies"][label] = {
            "multiply_revised_8": g_mul_rev,
            "multiply_orig_7": g_mul_orig,
            "default_revised_8": g_def_rev,
            "default_orig_7": g_def_orig,
            "selection": sel,
        }
        summary["selection_records"].append(sel)
        print(
            f"{label:4s} | eligible={str(sel['eligible']):5s} | "
            f"mul_rev={g_mul_rev['n_pass_revised']}/8 mul_orig={g_mul_orig['n_pass']}/7 | "
            f"def_rev={g_def_rev['n_pass_revised']}/8 def_orig={g_def_orig['n_pass']}/7 | "
            f"min_yaw={sel['min_yaw_wz_pct']:.2f}% s03={sel['s03_vx_pct']:.2f}%"
        )

    winner = pick_winner(summary["selection_records"])
    summary["winner"] = winner
    print(f"\nSELECTION RESULT: {winner['reason']}")

    out_json = os.path.join(args.out_dir, "g3c_summary.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"wrote {out_json}")

    out_png = os.path.join(args.out_dir, "p8_g3c_4policy_comparison.png")
    make_comparison_plot(loaded_mul, rom_t, out_png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
