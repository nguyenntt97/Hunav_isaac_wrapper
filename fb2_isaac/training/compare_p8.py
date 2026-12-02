#!/usr/bin/env python3
"""Compare two P8 result files (scripts/probe_step0/p8_go2_hunav.py): new policy vs reference (plain Python, no GPU).

Prints a Markdown per-trial table and writes ``p8_summary.png`` (tracking, base height, heading of the yaw trials) and, if
the new file has the opt-in foot-contact data, ``p8_foot_contacts.png`` (which feet touch the floor over time).

Usage: python compare_p8.py --ref <p8 json> --new <p8 json> --out <dir> [--ref-name HuNav] [--new-name "G2 (ours)"]
"""

import argparse
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C_NEW, C_REF = "#2a78d6", "#eb6834"  # categorical slots 1 and 2 (colour follows the policy in every panel)

TRIALS = [
    ("straight_0p3", "vx"), ("straight_0p5", "vx"), ("straight_0p8", "vx"), ("yaw_pos_0p6", "wz"),
    ("yaw_neg_0p6", "wz"), ("strafe_pos_0p3", "vy"), ("strafe_neg_0p3", "vy"), ("sudden_stop_0p8", "vx"),
    ("walk_turn_0p5_0p4", "vx"), ("walk_turn_0p5_0p4", "wz"),
]


def fmt(v, spec="+.3f", none="-"):
    return none if v is None else format(v, spec)


def style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def heading_trace(trial):
    tr = trial["rendered_trace"]
    t = np.array([s["t"] for s in tr])
    yaw = np.rad2deg(np.unwrap(np.deg2rad([s["base_rpy_deg"][2] for s in tr])))
    return t, yaw - yaw[0]


def table(ref, new, ref_name, new_name):
    lines = [
        f"| Trial | policy | vx / vy / wz (steady mean) | tracking % | base z mean (ptp) [m] | dyaw [deg] "
        f"| 4-feet contact (steady steps) | foot-floor events | max frame disp [cm] | body-floor | fell |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in dict.fromkeys(t for t, _ in TRIALS):
        for label, data in ((ref_name, ref), (new_name, new)):
            m = data["trials_200hz"][name]
            track = ", ".join(f"{k} {v:.1f}" for k, v in m["tracking_pct"].items() if v is not None)
            four = m.get("feet_contact", {}).get("steady_physics_steps", {}).get("four_feet_fraction")
            four_s = "-" if four is None else f"{100 * four:.1f} %"
            lines.append(
                f"| `{name}` | {label} | {m['vx_body_mps']['mean']:+.3f} / {m['vy_body_mps']['mean']:+.3f} / "
                f"{m['wz_body_radps']['mean']:+.3f} | {track} | {m['base_height_m']['mean']:.4f} "
                f"({m['base_height_m']['ptp']:.4f}) | {m['heading']['total_heading_change_deg']:+.1f} | {four_s} | "
                f"{m['contacts']['foot_floor_events_filtered']} | "
                f"{100 * m['frame_displacement']['max_frame_disp_3d_m']:.2f} | {m['body_floor_contacts']} | {m['fell']} |"
            )
    for label, data in ((ref_name, ref), (new_name, new)):
        w = data["wall_contact"]
        lines.append(
            f"| `wall_contact_0p3` | {label} | pre-contact vx {fmt(w['pre_contact_vx_mean_mps'])} | "
            f"{fmt(100 * w['pre_contact_vx_mean_mps'] / 0.3, '.1f')} | {fmt(w['pre_contact_base_z_mean_m'], '.4f')} | "
            f"{w['heading']['total_heading_change_deg']:+.1f} | - | {w['foot_floor_events_filtered']} | "
            f"{100 * w['frame_displacement']['max_frame_disp_3d_m']:.2f} | {w['body_floor_events']} | {w['fell']} |"
        )
    lines.append("")
    lines.append(f"| Quantity | {ref_name} | {new_name} |")
    lines.append("|---|---|---|")
    quantities = [
        ("h_stand [m]", lambda d: d["camera_mount"]["verified_standing_base_z_m"]),
        ("h_walk (0.5 m/s) [m]", lambda d: d["camera_mount"]["measured_walking_base_z_m"]),
        ("calibrated mount z [m]", lambda d: d["camera_mount"]["calibrated_mount_z_on_base_m"]),
        ("camera height standing [m]", lambda d: d["camera_mount"]["verified_standing_cam_z_m"]),
        ("camera height walking 0.5 m/s [m]", lambda d: d["camera_mount"]["verified_walking_straight_0p5_cam_z_m"]),
        ("camera world pitch walking [deg]", lambda d: d["camera_mount"]["verified_walking_straight_0p5_cam_pitch_up_deg"]),
        ("camera pitch std walking 0.5 m/s [deg]", lambda d: d["trials_200hz"]["straight_0p5"]["cam_pitch_up_deg"]["std"]),
        ("camera roll std walking 0.5 m/s [deg]", lambda d: d["trials_200hz"]["straight_0p5"]["cam_roll_deg"]["std"]),
        ("stop distance from 0.8 m/s [m]", lambda d: d["trials_200hz"]["sudden_stop_0p8"].get("stop_distance_m")),
        ("stop time from 0.8 m/s [s]", lambda d: d["trials_200hz"]["sudden_stop_0p8"].get("stop_time_s")),
        ("XY drift, yaw +0.6 [m]", lambda d: d["trials_200hz"]["yaw_pos_0p6"]["heading"]["max_xy_drift_from_start_m"]),
        ("XY drift, yaw -0.6 [m]", lambda d: d["trials_200hz"]["yaw_neg_0p6"]["heading"]["max_xy_drift_from_start_m"]),
    ]
    for label, get in quantities:
        lines.append(f"| {label} | {fmt(get(ref), '.4f')} | {fmt(get(new), '.4f')} |")
    return "\n".join(lines)


def plot_summary(ref, new, ref_name, new_name, path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.4), facecolor=SURFACE)
    x = np.arange(len(TRIALS))
    labels = [f"{t}\n{c}" for t, c in TRIALS]

    ax = axes[0, 0]
    style(ax, "(a) Velocity tracking, steady state [% of the command]")
    for off, data, color, label in ((-0.21, ref, C_REF, ref_name), (0.21, new, C_NEW, new_name)):
        v = [data["trials_200hz"][t]["tracking_pct"][c] or 0.0 for t, c in TRIALS]
        ax.bar(x + off, v, width=0.38, color=color, label=label)
        for xi, vi in zip(x + off, v):
            ax.annotate(f"{vi:.0f}", (xi, max(vi, 0)), ha="center", va="bottom", fontsize=7, color=MUTED)
    ax.axhline(100, color=MUTED, lw=1)
    ax.plot([2.55, 4.45], [70, 70], color=INK, lw=1.2, ls="--")
    ax.annotate("70 %", (3.5, 71), ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(x, labels, fontsize=6.5, rotation=40, ha="right")

    ax = axes[0, 1]
    style(ax, "(b) Heading change in the in-place yaw trials [deg]")
    for data, color, label in ((ref, C_REF, ref_name), (new, C_NEW, new_name)):
        for i, name in enumerate(("yaw_pos_0p6", "yaw_neg_0p6")):
            t, h = heading_trace(data["trials_200hz"][name])
            ax.plot(t, h, color=color, lw=2, label=label if i == 0 else None)
            ax.annotate(f"{h[-1]:+.0f}", (t[-1], h[-1]), xytext=(4, 0), textcoords="offset points", fontsize=8,
                        color=MUTED, va="center")
    tt = np.linspace(0, 6, 2)
    for s in (1, -1):
        ax.plot(tt, s * math.degrees(0.6) * tt, color=MUTED, lw=1, ls=":")
        ax.axhline(s * 90, color=INK, lw=0.8, ls="--")
    ax.annotate("check 1: 90 deg", (6.05, 93), fontsize=7, color=INK, ha="right")
    ax.set_xlabel("time [s]", fontsize=8, color=MUTED)

    ax = axes[1, 0]
    style(ax, "(c) Base height, steady-state mean [m]")
    names = list(dict.fromkeys(t for t, _ in TRIALS))
    xn = np.arange(len(names))
    for off, data, color, label in ((-0.21, ref, C_REF, ref_name), (0.21, new, C_NEW, new_name)):
        v = [data["trials_200hz"][t]["base_height_m"]["mean"] for t in names]
        ax.bar(xn + off, v, width=0.38, color=color, label=label)
        for xi, vi in zip(xn + off, v):
            ax.annotate(f"{vi:.3f}", (xi, vi), ha="center", va="bottom", fontsize=6.5, color=MUTED)
    ax.axhline(0.28, color=INK, lw=1.2, ls="--")
    ax.annotate("0.28", (len(names) - 0.45, 0.282), fontsize=7, color=INK, ha="left", va="bottom")
    ax.set_xlim(-0.6, len(names) - 0.1)
    ax.set_ylim(0, 0.46)
    ax.set_xticks(xn, names, fontsize=6.5, rotation=40, ha="right")

    ax = axes[1, 1]
    style(ax, "(d) Yaw rate in the in-place yaw trials [rad/s], mean of 10 frames")
    for data, color, label in ((ref, C_REF, ref_name), (new, C_NEW, new_name)):
        for i, name in enumerate(("yaw_pos_0p6", "yaw_neg_0p6")):
            tr = data["trials_200hz"][name]["rendered_trace"]
            t = np.array([s["t"] for s in tr])
            w = np.convolve([s["ang_vel_body"][2] for s in tr], np.ones(10) / 10, mode="valid")
            ax.plot(t[9:], w, color=color, lw=2, label=label if i == 0 else None)
    for s in (1, -1):
        ax.axhline(s * 0.6, color=MUTED, lw=1, ls=":")
        ax.axhline(s * 0.42, color=INK, lw=0.8, ls="--")
    ax.annotate("command 0.6", (0.35, 0.615), fontsize=7, color=MUTED)
    ax.annotate("0.42", (5.9, 0.435), fontsize=7, color=INK)
    ax.set_xlabel("time [s]", fontsize=8, color=MUTED)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (C_REF, C_NEW)]
    handles.append(plt.Line2D([], [], color=MUTED, lw=1, ls=":"))
    handles.append(plt.Line2D([], [], color=INK, lw=1.2, ls="--"))
    fig.legend(handles, [ref_name, new_name, "command (b, d)", "pre-declared pass limit"], loc="upper left", ncol=4,
               fontsize=9, frameon=False, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    print(f"wrote {path}")


def plot_feet(new, new_name, path):
    names = ["yaw_pos_0p6", "yaw_neg_0p6", "straight_0p5", "walk_turn_0p5_0p4"]
    if "feet_contact" not in new["trials_200hz"][names[0]]:
        return
    fig, axes = plt.subplots(len(names), 1, figsize=(12, 7.2), facecolor=SURFACE, sharex=True)
    for ax, name in zip(axes, names):
        fc = new["trials_200hz"][name]["feet_contact"]
        grid = np.array([[int(c) for c in step] for step in fc["contact_pattern"].split(" ")]).T
        four = fc["steady_physics_steps"]["four_feet_fraction"]
        style(ax, f"{name} ({new_name}): blue = foot on the floor; all four feet on the floor on "
                  f"{100 * four:.1f} % of the steady steps (t >= 2 s)")
        ax.grid(False)
        for i, row in enumerate(grid):
            edges = np.flatnonzero(np.diff(np.concatenate([[0], row, [0]])))
            spans = [(a * 0.005, (b - a) * 0.005) for a, b in zip(edges[::2], edges[1::2])]
            ax.broken_barh(spans, (i - 0.4, 0.8), color=C_NEW)
        ax.set_yticks(range(4), fc["feet_order"], fontsize=8)
        ax.invert_yaxis()
        ax.axvline(2.0, color=INK, lw=0.8, ls="--")
    axes[-1].set_xlabel("time [s]", fontsize=8, color=MUTED)
    axes[-1].set_xlim(0, 6.05)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--new", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ref-name", default="HuNav")
    parser.add_argument("--new-name", default="G2 (ours)")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open(args.ref, encoding="utf-8") as fh:
        ref = json.load(fh)
    with open(args.new, encoding="utf-8") as fh:
        new = json.load(fh)
    text = table(ref, new, args.ref_name, args.new_name)
    with open(os.path.join(args.out, "p8_table.md"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)
    print(json.dumps(new["pass_fail"], indent=1))
    plot_summary(ref, new, args.ref_name, args.new_name, os.path.join(args.out, "p8_summary.png"))
    plot_feet(new, args.new_name, os.path.join(args.out, "p8_foot_contacts.png"))


if __name__ == "__main__":
    main()
