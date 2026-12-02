#!/usr/bin/env python3
"""Verify the Go2 hip abduction/adduction joint axis signs directly on go2.usd in PhysX.

Spawns ``FB2-Velocity-Flat-Go2-Yaw-G3a-v0`` with 1 environment (gravity disabled, base fixed at
identity pose), sets all joints to default pose, then perturbs each hip joint individually by
``+delta`` and ``-delta`` (default 0.20 rad) and measures the exact 3D foot displacement in the
robot body frame (+X forward, +Y left, +Z up).

For a CCW yaw turn (+wz around +Z):
  - Front feet (x > 0) sweep toward +Y (left);
  - Rear feet (x < 0) sweep toward -Y (right).
The script computes the exact sign ``s_i_pos`` (+1 or -1) for each hip joint ``(FL, FR, RL, RR)``
so that ``s_i_pos * qd_hip > 0`` sweeps the foot along +wz, writes a JSON record, and asserts
agreement with ``HIP_SIGNS_POS_WZ`` in ``go2_flat_yaw_g3/env_cfg.py``.

Usage (Isaac Lab venv):
    HEADLESS=1 OMNI_KIT_ACCEPT_EULA=YES python fb2_isaac/training/check_hip_signs.py \
        --viz none --device cuda:0 --out ~/output/isaac_g3/check_hip_signs
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, _REPO_ROOT)

import warp as wp  # noqa: E402

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402
from isaaclab.utils.math import quat_apply_inverse  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

from fb2_isaac.training.go2_flat_yaw_g3 import TASK_ID_G3A  # noqa: E402
from fb2_isaac.training.go2_flat_yaw_g3.env_cfg import HIP_SIGNS_POS_WZ  # noqa: E402

LEGS = ("FL", "FR", "RL", "RR")


def _foot_pos_body(robot, foot_id: int) -> torch.Tensor:
    """Return foot position in the robot base frame (shape (3,))."""
    base_pos_w = robot.data.root_pos_w.torch[0]
    base_quat_w = robot.data.root_quat_w.torch[0]
    foot_pos_w = robot.data.body_pos_w.torch[0, foot_id]
    rel_w = (foot_pos_w - base_pos_w).unsqueeze(0)
    return quat_apply_inverse(base_quat_w.unsqueeze(0), rel_w)[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--delta-rad", type=float, default=0.20)
    add_launcher_args(parser)
    args, hydra_args = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + hydra_args
    os.makedirs(args.out, exist_ok=True)

    env_cfg, _ = resolve_task_config(TASK_ID_G3A, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = 1
    env_cfg.seed = 42
    # Fix base in air with zero gravity so joint perturbations move only the leg links cleanly.
    env_cfg.scene.robot.spawn.rigid_props.disable_gravity = True
    env_cfg.scene.robot.spawn.articulation_props.fix_root_link = True

    delta = float(args.delta_rad)
    report: dict = {
        "usd_path": env_cfg.scene.robot.spawn.usd_path,
        "delta_rad": delta,
        "configured_hip_signs_pos_wz": list(HIP_SIGNS_POS_WZ),
        "legs": {},
    }

    with launch_simulation(env_cfg, args):
        env = gym.make(TASK_ID_G3A, cfg=env_cfg)
        raw = env.unwrapped
        robot = raw.scene["robot"]
        sim = raw.sim

        with torch.inference_mode():
            env.reset()
            q0 = robot.data.default_joint_pos.torch.clone()
            v0 = torch.zeros_like(q0)
            root_state = robot.data.default_root_state.torch.clone()
            root_state[:, :3] = torch.tensor([[0.0, 0.0, 1.0]], device=raw.device)
            root_state[:, 3:7] = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=raw.device)
            root_state[:, 7:] = 0.0

            def _set_and_eval(q_vec: torch.Tensor) -> None:
                robot.write_root_state_to_sim(root_state)
                robot.write_joint_state_to_sim(q_vec, v0)
                robot.write_data_to_sim()
                sim.step(render=False)
                robot.update(sim.get_physics_dt())

            _set_and_eval(q0)
            derived_signs: list[float] = []

            print("\n===== Hip axis sign verification on go2.usd =====")
            print(f"delta = +-{delta:.2f} rad | body frame: +X forward, +Y left, +Z up")
            print(
                f"{'leg':4s} {'joint':13s} {'foot_0 (x,y,z) [m]':26s} "
                f"{'dp(+d) (dx,dy,dz) [mm]':26s} {'dp(-d) dy [mm]':15s} "
                f"{'+wz wants':10s} {'s_i(+wz)':8s}"
            )

            for leg in LEGS:
                j_name = f"{leg}_hip_joint"
                f_name = f"{leg}_foot"
                j_ids, j_names = robot.find_joints([j_name], preserve_order=True)
                f_ids, f_names = robot.find_bodies([f_name], preserve_order=True)
                assert len(j_ids) == 1 and len(f_ids) == 1, (j_ids, f_ids)
                jid, fid = int(j_ids[0]), int(f_ids[0])

                _set_and_eval(q0)
                p0 = _foot_pos_body(robot, fid).cpu().tolist()

                q_pos = q0.clone()
                q_pos[:, jid] += delta
                _set_and_eval(q_pos)
                p_pos = _foot_pos_body(robot, fid).cpu().tolist()

                q_neg = q0.clone()
                q_neg[:, jid] -= delta
                _set_and_eval(q_neg)
                p_neg = _foot_pos_body(robot, fid).cpu().tolist()

                dp_pos = [p_pos[k] - p0[k] for k in range(3)]
                dp_neg = [p_neg[k] - p0[k] for k in range(3)]
                # Tangential direction of +wz (CCW around +Z) at (x, y) is (-y, +x, 0)
                # For front legs (x > 0): +Y; for rear legs (x < 0): -Y
                want_pos_y = p0[0] > 0.0
                s_i = 1.0 if ((dp_pos[1] > 0.0) == want_pos_y) else -1.0
                # Cross-check symmetry with -delta
                assert (dp_pos[1] > 0.0) != (dp_neg[1] > 0.0), (leg, dp_pos, dp_neg)
                assert abs(dp_pos[1]) > 0.02, f"Expected > 20 mm lateral foot motion, got {dp_pos}"
                derived_signs.append(s_i)

                report["legs"][leg] = {
                    "joint_name": j_names[0],
                    "joint_id": jid,
                    "foot_name": f_names[0],
                    "foot_id": fid,
                    "q0_rad": float(q0[0, jid]),
                    "foot_pos_body_0_m": [round(v, 5) for v in p0],
                    "foot_pos_body_plus_m": [round(v, 5) for v in p_pos],
                    "foot_pos_body_minus_m": [round(v, 5) for v in p_neg],
                    "dp_plus_m": [round(v, 5) for v in dp_pos],
                    "dp_minus_m": [round(v, 5) for v in dp_neg],
                    "pos_wz_target_dy_sign": "+Y" if want_pos_y else "-Y",
                    "verified_sign_pos_wz": s_i,
                }
                print(
                    f"{leg:4s} {j_name:13s} "
                    f"({p0[0]:+.3f}, {p0[1]:+.3f}, {p0[2]:+.3f})  "
                    f"({dp_pos[0]*1e3:+6.1f}, {dp_pos[1]*1e3:+6.1f}, {dp_pos[2]*1e3:+6.1f})  "
                    f"{dp_neg[1]*1e3:+8.1f} mm    "
                    f"{'+Y' if want_pos_y else '-Y':10s} {s_i:+.1f}"
                )

            report["verified_hip_signs_pos_wz"] = derived_signs
            report["matches_configured"] = [float(x) for x in HIP_SIGNS_POS_WZ] == derived_signs
            print(f"\nVerified HIP_SIGNS_POS_WZ (FL, FR, RL, RR) = {tuple(derived_signs)}")
            print(f"Matches configured {HIP_SIGNS_POS_WZ}: {report['matches_configured']}")

            out_path = os.path.join(args.out, "hip_sign_check.json")
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2)
            print(f"wrote {out_path}\nCHECK_HIP_SIGNS_DONE", flush=True)

        env.close()

    return 0 if report["matches_configured"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
