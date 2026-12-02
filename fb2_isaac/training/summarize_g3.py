#!/usr/bin/env python3
"""Summarize Step 1 and Step 3 P8 joint/stepping/pass-fail metrics for Task G3 (CPU only)."""

from __future__ import annotations

import argparse
import json
import os
import numpy as np

FEET = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
HIPS = ("FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint")
TRIALS_9 = (
    "straight_0p3",
    "straight_0p5",
    "straight_0p8",
    "yaw_pos_0p6",
    "yaw_neg_0p6",
    "strafe_pos_0p3",
    "strafe_neg_0p3",
    "sudden_stop_0p8",
    "walk_turn_0p5_0p4",
)


def load_p8(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def hip_summary(data: dict, trial: str, win: str = "steady") -> tuple[float, float]:
    grp = data["trials_200hz"][trial]["joint_metrics"][win]["groups"]["hip"]
    return float(grp["mean_rom_deg"]), float(grp["mean_rms_vel_radps"])


def step1_thresholds(hunav_data: dict, win: str = "steady") -> dict:
    yp_rom, yp_vel = hip_summary(hunav_data, "yaw_pos_0p6", win)
    yn_rom, yn_vel = hip_summary(hunav_data, "yaw_neg_0p6", win)
    mean_yaw_hip_rom = 0.5 * (yp_rom + yn_rom)
    hip_rom_thresh = max(8.0, 2.0 * mean_yaw_hip_rom)

    s05_rom, s05_vel = hip_summary(hunav_data, "straight_0p5", win)
    hip_vel_limit = 1.5 * s05_vel
    return {
        "window": win,
        "hunav_yaw_pos_mean_hip_rom_deg": yp_rom,
        "hunav_yaw_neg_mean_hip_rom_deg": yn_rom,
        "hunav_yaw_mean_hip_rom_deg": mean_yaw_hip_rom,
        "fixed_hip_rom_threshold_deg": hip_rom_thresh,
        "hunav_straight_0p5_mean_hip_rms_vel_radps": s05_vel,
        "fixed_straight_0p5_hip_quietness_limit_radps": hip_vel_limit,
    }


def eval_g3_gates(data: dict, hip_rom_thresh: float, hip_vel_limit: float) -> dict:
    tr = data["trials_200hz"]
    wc = data["wall_contact"]

    def _yaw_ok(name: str, sign: float) -> dict:
        m = tr[name]
        wz_pct = m["tracking_pct"]["wz"]
        dyaw = m["heading"]["total_heading_change_deg"] * sign
        sm = m["stepping_metrics"]["per_foot"]
        hip_rom = m["joint_metrics"]["steady"]["groups"]["hip"]["mean_rom_deg"]
        feet_ok = {}
        for f in FEET:
            fd = sm[f]
            lo = fd["debounced_liftoffs"]
            ms = fd["median_swing_duration_s"]
            df = fd["stance_duty_factor"]
            feet_ok[f] = (
                lo >= 6
                and ms is not None
                and 0.08 <= ms <= 0.45
                and 0.40 <= df <= 0.90
            )
        ok = (
            wz_pct is not None
            and wz_pct >= 70.0
            and dyaw >= 90.0
            and all(feet_ok.values())
            and hip_rom >= hip_rom_thresh
            and not m["fell"]
            and m["body_floor_contacts"] == 0
        )
        return {
            "pass": ok,
            "wz_pct": wz_pct,
            "dyaw_signed_deg": dyaw,
            "hip_rom_deg": hip_rom,
            "feet_ok": feet_ok,
            "min_liftoffs": min(sm[f]["debounced_liftoffs"] for f in FEET),
            "swing_s": {f: sm[f]["median_swing_duration_s"] for f in FEET},
            "duty": {f: sm[f]["stance_duty_factor"] for f in FEET},
        }

    c1_pos = _yaw_ok("yaw_pos_0p6", +1.0)
    c1_neg = _yaw_ok("yaw_neg_0p6", -1.0)
    c1 = c1_pos["pass"] and c1_neg["pass"]

    c2 = tr["straight_0p3"]["body_floor_contacts"] == 0

    walk_names = (
        "straight_0p3",
        "straight_0p5",
        "straight_0p8",
        "strafe_pos_0p3",
        "strafe_neg_0p3",
        "sudden_stop_0p8",
        "walk_turn_0p5_0p4",
    )
    min_walk_z = min(tr[k]["base_height_m"]["mean"] for k in walk_names)
    c3 = min_walk_z >= 0.28

    total_bf = sum(tr[k]["body_floor_contacts"] for k in TRIALS_9) + wc["body_floor_events"]
    any_fall = any(tr[k]["fell"] for k in TRIALS_9) or wc["fell"]
    c4 = (not any_fall) and (total_bf == 0)

    wt = tr["walk_turn_0p5_0p4"]
    c5 = (
        not wt["fell"]
        and wt["tracking_pct"]["vx"] >= 50.0
        and wt["tracking_pct"]["wz"] >= 50.0
    )

    s05_vx = tr["straight_0p5"]["tracking_pct"]["vx"]
    s08_vx = tr["straight_0p8"]["tracking_pct"]["vx"]
    c6 = s05_vx >= 85.0 and s08_vx >= 85.0

    s05_hip_vel = tr["straight_0p5"]["joint_metrics"]["steady"]["groups"]["hip"]["mean_rms_vel_radps"]
    s05_pitch_std = tr["straight_0p5"]["cam_pitch_up_deg"]["std"]
    s05_roll_std = tr["straight_0p5"]["cam_roll_deg"]["std"]
    c7 = s05_hip_vel <= hip_vel_limit and s05_pitch_std <= 1.0 and s05_roll_std <= 1.0

    checks = [c1, c2, c3, c4, c5, c6, c7]
    return {
        "overall_pass": all(checks),
        "n_pass": sum(int(x) for x in checks),
        "c1_inplace_yaw": c1,
        "c1_pos": c1_pos,
        "c1_neg": c1_neg,
        "c2_straight_0p3_bf0": c2,
        "c3_walk_height_ge_0p28": c3,
        "min_walk_z_m": min_walk_z,
        "c4_no_fall_no_bf": c4,
        "total_body_floor": total_bf,
        "any_fall": any_fall,
        "c5_walk_turn_ge_50": c5,
        "wt_vx_pct": wt["tracking_pct"]["vx"],
        "wt_wz_pct": wt["tracking_pct"]["wz"],
        "c6_straight_ge_85": c6,
        "s05_vx_pct": s05_vx,
        "s08_vx_pct": s08_vx,
        "c7_anti_hacking": c7,
        "s05_hip_rms_vel": s05_hip_vel,
        "s05_pitch_std": s05_pitch_std,
        "s05_roll_std": s05_roll_std,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="append", required=True, help="label=path/to/p8_go2_hunav.json")
    p.add_argument("--hunav-ref", required=True, help="label of HuNav reference run for Step 1 thresholds")
    p.add_argument("--out-json", default=None)
    args = p.parse_args()

    runs = {}
    for item in args.run:
        label, path = item.split("=", 1)
        runs[label] = load_p8(path)

    th_steady = step1_thresholds(runs[args.hunav_ref], "steady")
    th_full = step1_thresholds(runs[args.hunav_ref], "full")
    print("=== Step 1 Thresholds (from", args.hunav_ref, ") ===")
    print("Steady (t >= 2.0 s):", json.dumps(th_steady, indent=2))
    print("Full (0..6 s):      ", json.dumps(th_full, indent=2))

    summary = {"thresholds_steady": th_steady, "thresholds_full": th_full, "runs": {}}
    for label, data in runs.items():
        g = eval_g3_gates(
            data,
            th_steady["fixed_hip_rom_threshold_deg"],
            th_steady["fixed_straight_0p5_hip_quietness_limit_radps"],
        )
        summary["runs"][label] = g
        print(
            f"\n--- {label}: PASS={g['overall_pass']} ({g['n_pass']}/7) | "
            f"C1={g['c1_inplace_yaw']} C2={g['c2_straight_0p3_bf0']} C3={g['c3_walk_height_ge_0p28']} "
            f"C4={g['c4_no_fall_no_bf']} C5={g['c5_walk_turn_ge_50']} C6={g['c6_straight_ge_85']} C7={g['c7_anti_hacking']} ---"
        )
        print(
            f"  yaw_pos: wz={g['c1_pos']['wz_pct']:.1f}% dYaw={g['c1_pos']['dyaw_signed_deg']:.1f}deg "
            f"hipROM={g['c1_pos']['hip_rom_deg']:.2f}deg minLO={g['c1_pos']['min_liftoffs']} "
            f"swing={ {k[:2]: (None if v is None else round(v,3)) for k,v in g['c1_pos']['swing_s'].items()} } "
            f"duty={ {k[:2]: round(v,3) for k,v in g['c1_pos']['duty'].items()} }"
        )
        print(
            f"  yaw_neg: wz={g['c1_neg']['wz_pct']:.1f}% dYaw={g['c1_neg']['dyaw_signed_deg']:.1f}deg "
            f"hipROM={g['c1_neg']['hip_rom_deg']:.2f}deg minLO={g['c1_neg']['min_liftoffs']} "
            f"swing={ {k[:2]: (None if v is None else round(v,3)) for k,v in g['c1_neg']['swing_s'].items()} } "
            f"duty={ {k[:2]: round(v,3) for k,v in g['c1_neg']['duty'].items()} }"
        )
        print(
            f"  straight_0p5: vx={g['s05_vx_pct']:.1f}% hipRMS={g['s05_hip_rms_vel']:.3f} rad/s "
            f"pitchStd={g['s05_pitch_std']:.3f}deg rollStd={g['s05_roll_std']:.3f}deg | "
            f"straight_0p8: vx={g['s08_vx_pct']:.1f}% | minWalkZ={g['min_walk_z_m']:.4f}m | bf={g['total_body_floor']}"
        )

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
