#!/usr/bin/env python3
"""Pre-P8 5-second zero-command standing sanity check for Go2 policies.

Loads the exact robot, policy adapter, and floor configuration from a P8 YAML
config, resets the Go2 at the origin with zero velocity command ``(0, 0, 0)``,
and runs 5.0 s of 200 Hz physics (1000 steps) while monitoring base height,
tilt, falls, and body-floor contacts.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", "..", ".."))
for _p in (_REPO_ROOT, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fb2_isaac.backends.robot_go2 import Go2RobotBackend  # noqa: E402
from p8_go2_hunav import (  # noqa: E402
    _collect_robot_rigid_body_paths,
    _create_flat_mesh_floor,
    _create_lights,
    _to_numpy,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="Path to P8 YAML config")
    p.add_argument("--out", required=True, help="Output directory for sanity_stand.json")
    p.add_argument("--duration-s", type=float, default=5.0, help="Standing duration in seconds")
    p.add_argument(
        "--friction-combine-mode",
        default=None,
        choices=("average", "min", "multiply", "max"),
        help="Optional override for floor friction combine mode",
    )
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if args.friction_combine_mode is not None:
        cfg.setdefault("stage", {})["floor_friction_combine_mode"] = args.friction_combine_mode
        cfg.setdefault("stage", {})["floor_restitution_combine_mode"] = args.friction_combine_mode

    os.makedirs(args.out, exist_ok=True)
    sim_cfg = cfg["sim"]

    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": bool(sim_cfg.get("headless", True)),
            "multi_gpu": bool(sim_cfg.get("multi_gpu", False)),
            "active_gpu": int(sim_cfg.get("active_gpu", 0)),
            "width": int(sim_cfg.get("width", 640)),
            "height": int(sim_cfg.get("height", 480)),
        }
    )

    robot: Optional[Go2RobotBackend] = None
    out: Dict[str, Any] = {
        "config_path": os.path.abspath(args.config),
        "duration_s": float(args.duration_s),
        "floor_friction_combine_mode": cfg["stage"].get("floor_friction_combine_mode"),
        "started_unix_s": time.time(),
        "pass": False,
    }
    rc = 1
    try:
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.prims import RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from isaacsim.storage.native import get_assets_root_path

        SimulationManager.set_backend("torch")
        SimulationManager.set_physics_sim_device("cuda")

        physics_hz = int(cfg["timing"]["physics_hz"])
        physics_dt = 1.0 / float(physics_hz)
        n_steps = int(round(float(args.duration_s) * physics_hz))

        world = World(
            stage_units_in_meters=1.0,
            physics_dt=physics_dt,
            rendering_dt=physics_dt,
            backend="torch",
            device="cuda",
        )
        stage = omni.usd.get_context().get_stage()
        floor_path = _create_flat_mesh_floor(stage, cfg["stage"])
        _create_lights(stage, cfg["stage"]["lighting"])

        assets_root = get_assets_root_path()
        robot_cfg = cfg["robot"]
        policy_adapter_cfg = robot_cfg.get("policy_adapter")
        policy_source_dir = (
            os.path.join(_REPO_ROOT, robot_cfg["policy_source_rel_dir"])
            if robot_cfg.get("policy_source_rel_dir")
            else None
        )
        go2_usd_url = f"{assets_root.rstrip('/')}/{robot_cfg['usd_rel_path']}"
        spawn_pos = [float(x) for x in robot_cfg["spawn_pos"]]
        spawn_quat = [float(x) for x in robot_cfg["spawn_quat_wxyz"]]

        robot = Go2RobotBackend(
            policy_source_dir=policy_source_dir,
            runtime_dir=os.path.join(args.out, "policy_runtime"),
            prim_path=robot_cfg["prim_path"],
            usd_path=go2_usd_url,
            spawn_pos=spawn_pos,
            spawn_quat_wxyz=spawn_quat,
            deinstance=bool(robot_cfg.get("deinstance", True)),
            apply_startup_materials=bool(robot_cfg.get("apply_startup_materials", True)),
            camera_cfg=None,
            expected_sha256=robot_cfg.get("expected_policy_sha256"),
            policy_name=str(robot_cfg.get("policy_name", "go2_sanity")),
            policy_adapter=policy_adapter_cfg,
        )
        robot.spawn(stage=stage)

        rb_paths = _collect_robot_rigid_body_paths(stage, robot_cfg["prim_path"])
        prefix = robot_cfg["prim_path"].rstrip("/") + "/"
        rel_names = [p[len(prefix):] for p in rb_paths if p.startswith(prefix)]
        rb_regex = f"{robot_cfg['prim_path'].rstrip('/')}/(" + "|".join(
            re.escape(name) for name in rel_names
        ) + ")"
        rp_contacts = RigidPrim(
            rb_regex,
            track_contact_forces=True,
            prepare_contact_sensors=True,
            contact_filter_prim_paths_expr=[floor_path],
        )
        world.scene.add(rp_contacts)

        robot.register_physics_callback()
        robot.prepare_reset(start_pos=spawn_pos, start_quat_wxyz=spawn_quat)
        world.reset()
        robot.set_command(0.0, 0.0, 0.0)

        prim_names = [str(p) for p in rp_contacts.prim_paths]
        non_foot_indices = [
            i for i, p in enumerate(prim_names) if not p.lower().endswith("_foot")
        ]

        pc = cfg["pass_criteria"]
        min_z_fall = float(pc.get("min_base_z_fall_m", 0.16))
        max_tilt_fall = float(pc.get("max_tilt_fall_deg", 60.0))

        base_z: List[float] = []
        rolls: List[float] = []
        pitches: List[float] = []
        xy_disp: List[float] = []
        body_floor_contacts = 0
        fell = False
        t0 = time.time()

        for step_idx in range(n_steps):
            world.step(render=False)
            if robot.failed:
                raise RuntimeError(f"Robot callback failed at step {step_idx}: {robot.error}")
            st = robot.state()
            z = float(st["base_pos"][2])
            roll, pitch, _yaw = [float(v) for v in st["base_rpy_deg"]]
            disp = float(np.linalg.norm(st["base_pos"][:2] - np.asarray(spawn_pos[:2])))
            base_z.append(z)
            rolls.append(roll)
            pitches.append(pitch)
            xy_disp.append(disp)

            # Check body-floor contacts after initial settle (t >= 0.25 s)
            if step_idx >= int(0.25 * physics_hz):
                cf = _to_numpy(rp_contacts.get_contact_force_matrix(dt=physics_dt))
                mags = np.linalg.norm(cf[:, 0, :], axis=-1)
                if any(float(mags[i]) > 0.5 for i in non_foot_indices):
                    body_floor_contacts += 1
            if z < min_z_fall or abs(roll) > max_tilt_fall or abs(pitch) > max_tilt_fall:
                fell = True

        wall_s = time.time() - t0
        z_arr = np.asarray(base_z, dtype=np.float64)
        steady_z = z_arr[int(1.0 * physics_hz):]  # t >= 1.0 s
        r_arr = np.asarray(rolls, dtype=np.float64)
        p_arr = np.asarray(pitches, dtype=np.float64)

        passed = (
            (not fell)
            and (body_floor_contacts == 0)
            and float(np.min(steady_z)) >= 0.22
            and float(np.std(steady_z)) <= 0.05
        )
        out.update(
            {
                "policy_name": robot.policy_name,
                "wall_s": wall_s,
                "steps": n_steps,
                "fell": fell,
                "body_floor_contacts": body_floor_contacts,
                "base_z_all_m": {
                    "min": float(np.min(z_arr)),
                    "mean": float(np.mean(z_arr)),
                    "max": float(np.max(z_arr)),
                    "final": float(z_arr[-1]),
                },
                "base_z_steady_1to5s_m": {
                    "min": float(np.min(steady_z)),
                    "mean": float(np.mean(steady_z)),
                    "std": float(np.std(steady_z)),
                    "max": float(np.max(steady_z)),
                },
                "max_abs_roll_deg": float(np.max(np.abs(r_arr))),
                "max_abs_pitch_deg": float(np.max(np.abs(p_arr))),
                "max_xy_drift_m": float(np.max(xy_disp)),
                "actuator_diagnostics": robot.actuator_diagnostics(),
                "pass": passed,
            }
        )
        print(
            f"[sanity_stand] {robot.policy_name}: PASS={passed} fell={fell} bf={body_floor_contacts} "
            f"z_steady={out['base_z_steady_1to5s_m']['mean']:.4f}+/-{out['base_z_steady_1to5s_m']['std']:.4f}m "
            f"(min={out['base_z_steady_1to5s_m']['min']:.4f}m) "
            f"max_roll={out['max_abs_roll_deg']:.2f}deg max_pitch={out['max_abs_pitch_deg']:.2f}deg "
            f"max_xy={out['max_xy_drift_m']:.3f}m wall={wall_s:.2f}s",
            flush=True,
        )
        rc = 0 if passed else 2
    except Exception as exc:
        out["error"] = traceback.format_exc()
        print(f"[sanity_stand] ERROR: {exc}", flush=True)
        rc = 1
    finally:
        out_path = os.path.join(args.out, "sanity_stand.json")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        if robot is not None:
            robot.close()
        app.close()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
