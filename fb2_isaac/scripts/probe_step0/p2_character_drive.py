#!/usr/bin/env python3
"""Step 0 Probe P2: character locomotion drive comparison (a) behavior.core vs (b) AnimationGraph.

Runs scripted 10 Hz crowd-cadence inputs (every 3rd rendered 30 Hz frame):
  - straight 0.5 / 1.0 / 1.5 m/s (6 s each)
  - 90 deg turn at 1.0 m/s (3 s +X, 3 s +Y)
  - stop-go (1.0 m/s 3 s, stop 2 s, 1.0 m/s 3 s)
  - 180 deg in-place turn (reported, no gate)

Evaluates automated gates G1..G4 from joint world positions and applies the Step 0 decision rule.

Run on the Isaac Sim 6.2 host:
    OMNI_KIT_ACCEPT_EULA=YES python fb2_isaac/scripts/probe_step0/p2_character_drive.py \
        --out-dir ~/output/isaac_step0_probe/a
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


# ---------------------------------------------------------------------------
# Reference trajectories & 10 Hz feedback command generator (uses ACTUAL pose)
# ---------------------------------------------------------------------------


def scenario_duration_s(scenario: str, p2_cfg: Dict[str, Any]) -> float:
    if scenario.startswith("straight_"):
        return float(p2_cfg["straight_duration_s"])
    if scenario == "turn90":
        return float(p2_cfg["turn90_leg1_s"]) + float(p2_cfg["turn90_leg2_s"])
    if scenario == "stopgo":
        return (
            float(p2_cfg["stopgo_walk1_s"])
            + float(p2_cfg["stopgo_stop_s"])
            + float(p2_cfg["stopgo_walk2_s"])
        )
    if scenario == "turn180":
        return float(p2_cfg["turn180_duration_s"])
    raise ValueError(f"Unknown scenario: {scenario}")


def reference_pose_and_vel(
    scenario: str, t: float, p2_cfg: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    """Return nominal reference (xy_ref [2], vel_ref [2]) at time t [s], starting from (0, 0)."""
    if scenario == "straight_0p5":
        v = 0.5
        return np.array([v * t, 0.0]), np.array([v, 0.0])
    if scenario == "straight_1p0":
        v = 1.0
        return np.array([v * t, 0.0]), np.array([v, 0.0])
    if scenario == "straight_1p5":
        v = 1.5
        return np.array([v * t, 0.0]), np.array([v, 0.0])
    if scenario == "turn90":
        v = float(p2_cfg["turn90_speed_mps"])
        t1 = float(p2_cfg["turn90_leg1_s"])
        if t <= t1:
            return np.array([v * t, 0.0]), np.array([v, 0.0])
        return np.array([v * t1, v * (t - t1)]), np.array([0.0, v])
    if scenario == "stopgo":
        v = float(p2_cfg["stopgo_speed_mps"])
        t1 = float(p2_cfg["stopgo_walk1_s"])
        ts = float(p2_cfg["stopgo_stop_s"])
        if t <= t1:
            return np.array([v * t, 0.0]), np.array([v, 0.0])
        if t <= t1 + ts:
            return np.array([v * t1, 0.0]), np.array([0.0, 0.0])
        return np.array([v * t1 + v * (t - t1 - ts), 0.0]), np.array([v, 0.0])
    if scenario == "turn180":
        return np.array([0.0, 0.0]), np.array([0.0, 0.0])
    raise ValueError(f"Unknown scenario: {scenario}")


def command_velocity_from_actual(
    scenario: str, t: float, actual_xy: np.ndarray, p2_cfg: Dict[str, Any]
) -> np.ndarray:
    """10 Hz crowd command generator using the character's ACTUAL pose.

    Computes desired velocity along the scenario path from `actual_xy` toward a
    local path look-ahead point (mirroring SFM / waypoint-following feedback).
    """
    p_ref, v_ref = reference_pose_and_vel(scenario, t, p2_cfg)
    speed_ref = float(np.linalg.norm(v_ref))
    if speed_ref < 1e-3:
        return np.zeros(2, dtype=np.float64)

    # Aim toward a point 1.0 m ahead on the nominal path from the reference point
    p_ahead, _ = reference_pose_and_vel(scenario, t + 1.0 / max(speed_ref, 0.2), p2_cfg)
    to_ahead = p_ahead - np.asarray(actual_xy, dtype=np.float64)
    dist = float(np.linalg.norm(to_ahead))
    if dist < 1e-4:
        return v_ref.copy()
    return (to_ahead / dist) * speed_ref


# ---------------------------------------------------------------------------
# Gate metric computation (pure NumPy, CPU-testable)
# ---------------------------------------------------------------------------


def _joint_idx_map(joint_names: Sequence[str]) -> Dict[str, Optional[int]]:
    smplx = common.map_joints_to_smplx(joint_names)
    name_to_idx = {n: i for i, n in enumerate(joint_names)}
    return {k: (name_to_idx[v] if v in name_to_idx else None) for k, v in smplx.items()}


def evaluate_run_metrics(
    scenario: str,
    times: np.ndarray,
    actual_xyz: np.ndarray,
    actual_yaw_rad: np.ndarray,
    ref_xy: np.ndarray,
    joint_names: Sequence[str],
    joints_xyz: np.ndarray,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute per-run kinematic, gait (G1), foot-sliding (G2), tracking (G3), and speed/turn metrics."""
    p2_cfg = cfg["p2"]
    g_cfg = p2_cfg["gates"]
    dt = 1.0 / float(cfg["sim"]["render_hz"])
    T = len(times)

    # Steady-state slice (skip initial 0.5 s ramp and final 0.2 s)
    ss = (times >= 0.5) & (times <= (times[-1] - 0.2 if T > 1 else 0.0))
    if np.sum(ss) < 5:
        ss = np.ones(T, dtype=bool)

    # Speed from position finite differences
    if T >= 2:
        vel_xy = np.diff(actual_xyz[:, :2], axis=0) / np.maximum(np.diff(times)[:, None], 1e-6)
        speeds = np.linalg.norm(vel_xy, axis=1)
        ss_v = ss[:-1]
        mean_speed = float(np.mean(speeds[ss_v])) if np.any(ss_v) else float(np.mean(speeds))
    else:
        speeds = np.zeros(0)
        mean_speed = 0.0

    # XY tracking error vs reference trajectory
    xy_err = np.linalg.norm(actual_xyz[:, :2] - ref_xy, axis=1)
    wall_chk = common.check_wall_penetration(
        actual_xyz[:, :2], cfg["stage"]["wall"], float(p2_cfg["person_radius_m"])
    )

    # Gait G1 (knee flexion range) & G2 (stance-foot speed) & min knee distance
    jmap = _joint_idx_map(joint_names)
    l_knee_range = float("nan")
    r_knee_range = float("nan")
    knee_range_deg = float("nan")
    min_knee_dist_m = float("nan")
    stance_info: Dict[str, Any] = {"median_mps": float("nan")}

    if joints_xyz.ndim == 3 and len(joints_xyz) == T and joints_xyz.shape[1] > 0:
        if all(jmap[k] is not None for k in ("left_hip", "left_knee", "left_ankle")):
            ang_l = common.compute_knee_flexion_deg(
                joints_xyz[:, jmap["left_hip"]],
                joints_xyz[:, jmap["left_knee"]],
                joints_xyz[:, jmap["left_ankle"]],
            )
            l_knee_range = float(np.max(ang_l[ss]) - np.min(ang_l[ss]))
        if all(jmap[k] is not None for k in ("right_hip", "right_knee", "right_ankle")):
            ang_r = common.compute_knee_flexion_deg(
                joints_xyz[:, jmap["right_hip"]],
                joints_xyz[:, jmap["right_knee"]],
                joints_xyz[:, jmap["right_ankle"]],
            )
            r_knee_range = float(np.max(ang_r[ss]) - np.min(ang_r[ss]))
        valid_ranges = [x for x in (l_knee_range, r_knee_range) if math.isfinite(x)]
        if valid_ranges:
            knee_range_deg = float(max(valid_ranges))

        if jmap["left_knee"] is not None and jmap["right_knee"] is not None:
            kd = np.linalg.norm(
                joints_xyz[:, jmap["left_knee"]] - joints_xyz[:, jmap["right_knee"]], axis=1
            )
            min_knee_dist_m = float(np.min(kd))

        # Prefer toe/foot joint closest to floor, else ankle joint
        l_ft = jmap["left_foot"] if jmap["left_foot"] is not None else jmap["left_ankle"]
        r_ft = jmap["right_foot"] if jmap["right_foot"] is not None else jmap["right_ankle"]
        if l_ft is not None and r_ft is not None:
            stance_info = common.compute_stance_foot_speed(
                joints_xyz[ss, l_ft],
                joints_xyz[ss, r_ft],
                dt=dt,
                floor_z=float(cfg["stage"]["floor_z"]),
                thresh_m=float(g_cfg["g2_stance_floor_thresh_m"]),
            )
            stance_info["joints_used"] = [joint_names[l_ft], joint_names[r_ft]]

    # Stop-go settle metrics
    stop_metrics: Dict[str, Any] = {}
    if scenario == "stopgo" and len(speeds) > 0:
        t1 = float(p2_cfg["stopgo_walk1_s"])
        ts = float(p2_cfg["stopgo_stop_s"])
        t_mid = times[:-1]
        in_stop = (t_mid >= t1) & (t_mid <= t1 + ts)
        stop_times = t_mid[in_stop] - t1
        stop_speeds = speeds[in_stop]
        thresh = float(g_cfg["g4_stop_speed_max_mps"])
        settle_s = float("inf")
        for st_t, st_v in zip(stop_times, stop_speeds):
            if st_v < thresh:
                settle_s = float(st_t)
                break
        # Check for orbiting in second half of stop window (t in [t1+1.0, t1+ts])
        late_stop = (times >= t1 + 1.0) & (times <= t1 + ts)
        late_disp = 0.0
        if np.sum(late_stop) >= 2:
            pts_late = actual_xyz[late_stop, :2]
            late_disp = float(np.max(np.linalg.norm(pts_late - pts_late[0], axis=1)))
        late_v_sel = (t_mid >= t1 + 1.0) & (t_mid <= t1 + ts)
        late_max_v = float(np.max(speeds[late_v_sel])) if np.any(late_v_sel) else float("nan")
        stop_metrics = {
            "settle_time_s": settle_s,
            "late_stop_max_speed_mps": late_max_v,
            "late_stop_max_disp_m": late_disp,
            "pass": bool(
                settle_s <= float(g_cfg["g4_stop_settle_max_s"])
                and late_disp <= 0.20
                and (math.isfinite(late_max_v) and late_max_v <= 0.15)
            ),
        }

    # 180 deg turn metrics (reported, no gate)
    turn180_metrics: Dict[str, Any] = {}
    if scenario == "turn180" and T >= 2:
        yaw_deg = common.unwrap_angle_deg(actual_yaw_rad)
        yaw_rate = np.abs(np.diff(yaw_deg) / np.maximum(np.diff(times), 1e-6))
        turn180_metrics = {
            "total_yaw_change_deg": float(abs(yaw_deg[-1] - yaw_deg[0])),
            "max_torso_yaw_rate_deg_s": float(np.max(yaw_rate)),
            "min_knee_distance_m": min_knee_dist_m,
        }

    return {
        "scenario": scenario,
        "frames": int(T),
        "mean_steady_speed_mps": mean_speed,
        "xy_err_mean_m": float(np.mean(xy_err)) if T else float("nan"),
        "xy_err_max_m": float(np.max(xy_err)) if T else float("nan"),
        "wall_check": wall_chk,
        "g1_knee_range_deg": knee_range_deg,
        "g1_left_knee_range_deg": l_knee_range,
        "g1_right_knee_range_deg": r_knee_range,
        "g2_stance_foot": stance_info,
        "stop_metrics": stop_metrics,
        "turn180_metrics": turn180_metrics,
    }


def evaluate_method_gates(
    runs: Dict[str, Dict[str, Any]], cfg: Dict[str, Any]
) -> Dict[str, Any]:
    """Compute G1..G4 pass/fail booleans across all scenarios for one method."""
    g_cfg = cfg["p2"]["gates"]
    s10 = runs.get("straight_1p0", {})
    s05 = runs.get("straight_0p5", {})
    s15 = runs.get("straight_1p5", {})
    t90 = runs.get("turn90", {})
    sg = runs.get("stopgo", {})

    # G1: knee flexion range >= 35 deg at 1.0 m/s straight
    g1_val = float(s10.get("g1_knee_range_deg", float("nan")))
    g1_pass = bool(math.isfinite(g1_val) and g1_val >= float(g_cfg["g1_knee_range_min_deg"]))

    # G2: stance-foot horizontal speed median <= 0.15 m/s at 1.0 m/s straight (hard fail > 0.30)
    g2_val = float(s10.get("g2_stance_foot", {}).get("median_mps", float("nan")))
    g2_pass = bool(math.isfinite(g2_val) and g2_val <= float(g_cfg["g2_stance_median_max_mps"]))
    g2_hard_fail = bool(not math.isfinite(g2_val) or g2_val > float(g_cfg["g2_stance_hard_fail_mps"]))

    # G3: XY tracking error over straight_1p0 + turn90 + stopgo
    g3_runs = [r for r in (s10, t90, sg) if r]
    if g3_runs:
        g3_mean = float(np.mean([r["xy_err_mean_m"] for r in g3_runs]))
        g3_max = float(np.max([r["xy_err_max_m"] for r in g3_runs]))
        g3_wall = int(sum(r["wall_check"]["aabb_penetrations"] for r in g3_runs))
        g3_pass = bool(
            g3_mean <= float(g_cfg["g3_xy_mean_max_m"])
            and g3_max <= float(g_cfg["g3_xy_max_max_m"])
            and g3_wall <= int(g_cfg["g3_wall_penetrations_max"])
        )
    else:
        g3_mean, g3_max, g3_wall, g3_pass = float("nan"), float("nan"), 0, False

    # G4: speed monotonic over 0.5 / 1.0 / 1.5, 1.0 within +-25%, stop settles < 0.10 m/s in <= 1.0 s
    v05 = float(s05.get("mean_steady_speed_mps", float("nan")))
    v10 = float(s10.get("mean_steady_speed_mps", float("nan")))
    v15 = float(s15.get("mean_steady_speed_mps", float("nan")))
    monotonic = bool(
        all(math.isfinite(v) for v in (v05, v10, v15)) and (v05 < v10 < v15)
    )
    tol = float(g_cfg["g4_speed_1p0_tol_frac"])
    v10_ok = bool(math.isfinite(v10) and abs(v10 - 1.0) <= tol)
    stop_ok = bool(sg.get("stop_metrics", {}).get("pass", False))
    g4_pass = bool(monotonic and v10_ok and stop_ok)

    all_pass = bool(g1_pass and g2_pass and g3_pass and g4_pass)
    return {
        "G1_knee_range_deg": g1_val,
        "G1_pass": g1_pass,
        "G2_stance_median_mps": g2_val,
        "G2_pass": g2_pass,
        "G2_hard_fail": g2_hard_fail,
        "G3_xy_mean_m": g3_mean,
        "G3_xy_max_m": g3_max,
        "G3_wall_penetrations": g3_wall,
        "G3_pass": g3_pass,
        "G4_speeds_mps": {"0.5": v05, "1.0": v10, "1.5": v15},
        "G4_monotonic": monotonic,
        "G4_v1p0_ok": v10_ok,
        "G4_stop_ok": stop_ok,
        "G4_pass": g4_pass,
        "all_pass": all_pass,
    }


# ---------------------------------------------------------------------------
# Isaac Sim runners for Method (a) behavior.core and Method (b) AnimationGraph
# ---------------------------------------------------------------------------


def _setup_observer_camera(stage: Any, cfg: Dict[str, Any], path: str = "/World/P2Cam") -> str:
    """Create a wide oblique observer camera so full trajectory + legs are clear in MP4s."""
    cam_cfg = cfg["camera"]
    common.create_d435i_camera(
        stage,
        path,
        cam_cfg,
        position_local=(3.0, -5.5, 1.4),
        pitch_up_deg=-8.0,
        roll_deg=0.0,
        yaw_deg=90.0,
    )
    return path


def _run_behavior_scenario(
    app: Any,
    stage: Any,
    agent: Any,
    skeleton_prim: Any,
    ann_rgb: Any,
    scenario: str,
    tau: float,
    cfg: Dict[str, Any],
    mp4_path: Path,
    log: Any,
) -> Dict[str, Any]:
    """Run one scenario using omni.anim.behavior.core (Method a)."""
    import carb
    import omni.replicator.core as rep

    p2_cfg = cfg["p2"]
    fps = int(cfg["sim"]["render_hz"])
    crowd_stride = max(1, int(round(fps / float(cfg["sim"]["crowd_hz"]))))
    dt = 1.0 / float(fps)
    dur = scenario_duration_s(scenario, p2_cfg)
    n_frames = int(round(dur * fps))

    # Reset character at origin facing +X
    import omni.timeline

    timeline = omni.timeline.get_timeline_interface()
    agent.teleport(carb.Float3(0.0, 0.0, 0.0), carb.Float3(1.0, 0.0, 0.0))
    for _ in range(10):
        rep.orchestrator.step(delta_time=dt, pause_timeline=False)
    t_sim0 = float(timeline.get_current_time())

    times: List[float] = []
    actual_xyz: List[List[float]] = []
    actual_yaw: List[float] = []
    ref_xy: List[List[float]] = []
    joints_seq: List[np.ndarray] = []
    joint_names: List[str] = []
    frames_rgb: List[np.ndarray] = []
    turn180_method = "none"
    was_moving = False

    for fidx in range(n_frames):
        t = float(timeline.get_current_time()) - t_sim0
        wt = agent.get_world_translation()
        wr = agent.get_world_rotation()  # (x, y, z, w)
        pos = np.array([float(wt[0]), float(wt[1]), float(wt[2])], dtype=np.float64)
        yaw = common.quat_xyzw_to_yaw([wr[0], wr[1], wr[2], wr[3]])
        p_ref, _ = reference_pose_and_vel(scenario, t, p2_cfg)

        # 10 Hz crowd command tick (every 3rd rendered frame)
        if fidx % crowd_stride == 0:
            if scenario == "turn180":
                if fidx == 0:
                    # Command character to face -X (180 deg from initial +X)
                    if hasattr(agent, "look_at"):
                        try:
                            agent.look_at(carb.Float3(-3.0, 0.0, 1.5))
                            turn180_method = "agent.look_at((-3, 0, 1.5))"
                        except Exception as exc:
                            turn180_method = f"look_at_failed({exc}); fallback_move_to"
                            agent.set_speed(0.4)
                            agent.move_to(carb.Float3(-0.3, 0.0, 0.0), True)
                    else:
                        turn180_method = "move_to((-0.3, 0, 0), auto_brake=True)"
                        agent.set_speed(0.4)
                        agent.move_to(carb.Float3(-0.3, 0.0, 0.0), True)
            else:
                v_cmd = command_velocity_from_actual(scenario, t, pos[:2], p2_cfg)
                spd = float(np.linalg.norm(v_cmd))
                if spd >= 0.05:
                    agent.set_speed(spd)
                    gx = float(pos[0] + v_cmd[0] * tau)
                    gy = float(pos[1] + v_cmd[1] * tau)
                    agent.move_to(carb.Float3(gx, gy, float(pos[2])), False)
                    was_moving = True
                elif was_moving:
                    # Issue clean stop once on transition to stop window
                    if hasattr(agent, "idle"):
                        try:
                            agent.idle()
                        except Exception:
                            agent.move_to(carb.Float3(float(pos[0]), float(pos[1]), float(pos[2])), True)
                    else:
                        agent.move_to(carb.Float3(float(pos[0]), float(pos[1]), float(pos[2])), True)
                    was_moving = False

        rep.orchestrator.step(delta_time=dt, pause_timeline=False)
        t_post = float(timeline.get_current_time()) - t_sim0

        # Record post-step Fabric pose & joints
        wt2 = agent.get_world_translation()
        wr2 = agent.get_world_rotation()
        pos2 = [float(wt2[0]), float(wt2[1]), float(wt2[2])]
        yaw2 = common.quat_xyzw_to_yaw([wr2[0], wr2[1], wr2[2], wr2[3]])
        p_ref2, _ = reference_pose_and_vel(scenario, t_post, p2_cfg)
        jnames, jpts = common.extract_agent_world_joints(agent, skeleton_prim)
        if not joint_names:
            joint_names = jnames

        times.append(t_post)
        actual_xyz.append(pos2)
        actual_yaw.append(yaw2)
        ref_xy.append([float(p_ref2[0]), float(p_ref2[1])])
        joints_seq.append(jpts)
        frames_rgb.append(np.asarray(ann_rgb.get_data())[..., :3].astype(np.uint8))

    vid_info = common.save_mp4(frames_rgb, mp4_path, fps=fps)
    metrics = evaluate_run_metrics(
        scenario=scenario,
        times=np.asarray(times, dtype=np.float64),
        actual_xyz=np.asarray(actual_xyz, dtype=np.float64),
        actual_yaw_rad=np.asarray(actual_yaw, dtype=np.float64),
        ref_xy=np.asarray(ref_xy, dtype=np.float64),
        joint_names=joint_names,
        joints_xyz=np.asarray(joints_seq, dtype=np.float64),
        cfg=cfg,
    )
    if scenario == "turn180":
        metrics["turn180_method"] = turn180_method
    metrics["video"] = vid_info
    log(
        f"(a) tau={tau} {scenario}: v={metrics['mean_steady_speed_mps']:.2f} m/s, "
        f"xy_mean={metrics['xy_err_mean_m']:.3f} m, xy_max={metrics['xy_err_max_m']:.3f} m, "
        f"G1={metrics['g1_knee_range_deg']:.1f} deg, "
        f"G2={metrics['g2_stance_foot'].get('median_mps', float('nan')):.3f} m/s"
    )
    return metrics


def _run_method_a(
    app: Any, cfg: Dict[str, Any], char_url: str, out_dir: Path, log: Any
) -> Dict[str, Any]:
    """Run Method (a): omni.anim.behavior.core with tau sweep + full suite at best tau."""
    import omni.anim.behavior.core as bh
    import omni.kit.commands
    import omni.replicator.core as rep
    import omni.timeline
    from pxr import Gf, Sdf, UsdGeom

    root = common.get_assets_root()
    stage = common.build_base_stage(cfg)
    common.wait_stage_loaded(app, min_updates=10)

    nav_res = common.configure_and_bake_navmesh(stage, cfg, app)
    if not nav_res["success"]:
        raise RuntimeError("Navmesh bake failed in P2 Method (a)")

    lib_path = common.load_motion_library(stage, root, cfg)
    c_prim = stage.DefinePrim("/World/WalkerA", "Xform")
    c_prim.GetPayloads().AddPayload(char_url)
    common.wait_stage_loaded(app, min_updates=20, max_updates=1200)

    skelroot, skeleton = common.find_skelroot_and_skeleton(c_prim)
    if skelroot is None or skeleton is None:
        raise RuntimeError(f"No SkelRoot/Skeleton found under {char_url}")

    omni.kit.commands.execute(
        "ApplyBehaviorAgentAPICommand",
        skelroot_prim_paths=[Sdf.Path(skelroot.GetPath().pathString)],
        motion_library_prim_path=Sdf.Path(lib_path),
        motion_library_skeleton_rig="Human",
    )
    for _ in range(10):
        app.update()

    cam_path = _setup_observer_camera(stage, cfg)
    W, H = int(cfg["camera"]["width"]), int(cfg["camera"]["height"])
    rp = rep.create.render_product(cam_path, (W, H))
    ann_rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    ann_rgb.attach(rp)

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()

    bh_iface = bh.acquire_interface()
    bh_iface.set_random_seed(42)
    agent = None
    for _ in range(200):
        app.update()
        agent = bh_iface.get_agent(skelroot.GetPath().pathString)
        if agent is not None:
            break
    if agent is None:
        raise RuntimeError(f"get_agent({skelroot.GetPath()}) returned None after 200 updates")
    agent.set_obstacle_avoidance_enabled(False)
    agent.set_auto_avoidance_enabled(False)

    # 1. Sweep tau in {0.3, 0.5, 0.8} on straight_1p0 and turn90
    taus = [float(x) for x in cfg["p2"]["taus_s"]]
    tau_sweep: Dict[str, Any] = {}
    for tau in taus:
        tkey = f"{tau:.1f}".replace(".", "p")
        r_s10 = _run_behavior_scenario(
            app, stage, agent, skeleton, ann_rgb, "straight_1p0", tau, cfg,
            out_dir / f"p2_a_tau{tkey}_straight_1p0.mp4", log,
        )
        r_t90 = _run_behavior_scenario(
            app, stage, agent, skeleton, ann_rgb, "turn90", tau, cfg,
            out_dir / f"p2_a_tau{tkey}_turn90.mp4", log,
        )
        g_cfg = cfg["p2"]["gates"]
        g1_ok = math.isfinite(r_s10["g1_knee_range_deg"]) and r_s10["g1_knee_range_deg"] >= float(g_cfg["g1_knee_range_min_deg"])
        g2_v = float(r_s10["g2_stance_foot"].get("median_mps", float("nan")))
        g2_ok = math.isfinite(g2_v) and g2_v <= float(g_cfg["g2_stance_median_max_mps"])
        xy_mean = 0.5 * (r_s10["xy_err_mean_m"] + r_t90["xy_err_mean_m"])
        xy_max = max(r_s10["xy_err_max_m"], r_t90["xy_err_max_m"])
        wall_pen = r_s10["wall_check"]["aabb_penetrations"] + r_t90["wall_check"]["aabb_penetrations"]
        g3_ok = xy_mean <= float(g_cfg["g3_xy_mean_max_m"]) and xy_max <= float(g_cfg["g3_xy_max_max_m"]) and wall_pen == 0
        v10_ok = abs(r_s10["mean_steady_speed_mps"] - 1.0) <= float(g_cfg["g4_speed_1p0_tol_frac"])
        tau_sweep[str(tau)] = {
            "tau_s": tau,
            "straight_1p0": r_s10,
            "turn90": r_t90,
            "subset_pass": bool(g1_ok and g2_ok and g3_ok and v10_ok),
            "g2_median_mps": g2_v,
            "xy_mean_m": xy_mean,
            "xy_max_m": xy_max,
        }

    # Select best tau by gates (passing first, then lowest G2, then lowest XY mean)
    def _tau_rank(item: Tuple[str, Dict[str, Any]]) -> Tuple[int, float, float]:
        d = item[1]
        g2 = d["g2_median_mps"] if math.isfinite(d["g2_median_mps"]) else 1e9
        xy = d["xy_mean_m"] if math.isfinite(d["xy_mean_m"]) else 1e9
        return (0 if d["subset_pass"] else 1, g2, xy)

    best_tau_key = sorted(tau_sweep.items(), key=_tau_rank)[0][0]
    best_tau = float(best_tau_key)
    best_tkey = f"{best_tau:.1f}".replace(".", "p")
    log(f"(a) Selected best tau = {best_tau} s")

    # 2. Run remaining inputs with best tau (reuse straight_1p0 and turn90 from sweep)
    runs: Dict[str, Dict[str, Any]] = {
        "straight_1p0": tau_sweep[best_tau_key]["straight_1p0"],
        "turn90": tau_sweep[best_tau_key]["turn90"],
    }
    for scen in ("straight_0p5", "straight_1p5", "stopgo", "turn180"):
        runs[scen] = _run_behavior_scenario(
            app, stage, agent, skeleton, ann_rgb, scen, best_tau, cfg,
            out_dir / f"p2_a_tau{best_tkey}_{scen}.mp4", log,
        )

    timeline.stop()
    gates = evaluate_method_gates(runs, cfg)
    return {
        "method": "a_behavior_core",
        "navmesh": nav_res,
        "tau_sweep": tau_sweep,
        "best_tau_s": best_tau,
        "runs": runs,
        "gates": gates,
    }


def _run_method_b(
    app: Any, cfg: Dict[str, Any], char_url: str, out_dir: Path, log: Any
) -> Dict[str, Any]:
    """Run Method (b): per-tick root placement + omni.anim.graph.core (time-boxed)."""
    import omni.replicator.core as rep
    import omni.timeline
    from pxr import Gf, UsdGeom

    stage = common.build_base_stage(cfg)
    common.wait_stage_loaded(app, min_updates=10)

    c_prim = stage.DefinePrim("/World/WalkerB", "Xform")
    c_prim.GetPayloads().AddPayload(char_url)
    common.wait_stage_loaded(app, min_updates=20, max_updates=1200)

    skelroot, skeleton = common.find_skelroot_and_skeleton(c_prim)
    if skelroot is None or skeleton is None:
        return {
            "method": "b_anim_graph",
            "stopped_by_timebox": True,
            "stop_reason": "no_skelroot_or_skeleton",
            "gates": {"all_pass": False},
        }

    # Check whether omni.anim.graph.core exposes an attachable graph on this character
    anim_graph_status = "not_found"
    ag_char = None
    try:
        import omni.anim.graph.core as ag

        timeline = omni.timeline.get_timeline_interface()
        timeline.play()
        for _ in range(15):
            app.update()
        ag_char = ag.get_character(skelroot.GetPath().pathString)
        anim_graph_status = "attached" if ag_char is not None else "get_character_returned_None"
    except Exception as exc:
        anim_graph_status = f"anim_graph_error: {exc}"
    log(f"(b) omni.anim.graph.core status={anim_graph_status}")

    cam_path = _setup_observer_camera(stage, cfg)
    W, H = int(cfg["camera"]["width"]), int(cfg["camera"]["height"])
    rp = rep.create.render_product(cam_path, (W, H))
    ann_rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    ann_rgb.attach(rp)

    p2_cfg = cfg["p2"]
    fps = int(cfg["sim"]["render_hz"])
    crowd_stride = max(1, int(round(fps / float(cfg["sim"]["crowd_hz"]))))
    dt = 1.0 / float(fps)

    def _run_one_b(scenario: str) -> Dict[str, Any]:
        dur = scenario_duration_s(scenario, p2_cfg)
        n_frames = int(round(dur * fps))
        pos = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        yaw = 0.0
        v_cmd = np.zeros(2, dtype=np.float64)

        t_attr = c_prim.GetAttribute("xformOp:translate")
        if not (t_attr and t_attr.IsValid()):
            t_attr = UsdGeom.Xformable(c_prim).AddTranslateOp()
        r_attr = c_prim.GetAttribute("xformOp:rotateXYZ")
        if not (r_attr and r_attr.IsValid()):
            r_attr = UsdGeom.Xformable(c_prim).AddRotateXYZOp()

        times: List[float] = []
        actual_xyz: List[List[float]] = []
        actual_yaw: List[float] = []
        ref_xy: List[List[float]] = []
        joints_seq: List[np.ndarray] = []
        joint_names: List[str] = []
        frames_rgb: List[np.ndarray] = []

        for fidx in range(n_frames):
            t = fidx * dt
            p_ref, _ = reference_pose_and_vel(scenario, t, p2_cfg)
            if fidx % crowd_stride == 0:
                if scenario == "turn180":
                    v_cmd = np.zeros(2, dtype=np.float64)
                else:
                    v_cmd = command_velocity_from_actual(scenario, t, pos[:2], p2_cfg)
                if ag_char is not None:
                    try:
                        ag_char.set_variable("speed", float(np.linalg.norm(v_cmd)))
                    except Exception:
                        pass

            if scenario == "turn180":
                yaw = math.pi * min(t / 2.0, 1.0)
            else:
                pos[:2] += v_cmd * dt
                if np.linalg.norm(v_cmd) > 0.05:
                    yaw = math.atan2(v_cmd[1], v_cmd[0])

            t_attr.Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
            r_attr.Set(Gf.Vec3f(0.0, 0.0, math.degrees(yaw)))
            rep.orchestrator.step(delta_time=dt, pause_timeline=False)

            jnames, jpts = common.extract_usd_skel_world_joints(stage, skelroot, skeleton)
            if not joint_names:
                joint_names = jnames

            times.append(t)
            actual_xyz.append(pos.tolist())
            actual_yaw.append(yaw)
            ref_xy.append([float(p_ref[0]), float(p_ref[1])])
            joints_seq.append(jpts)
            frames_rgb.append(np.asarray(ann_rgb.get_data())[..., :3].astype(np.uint8))

        mp4_path = out_dir / f"p2_b_{scenario}.mp4"
        vid_info = common.save_mp4(frames_rgb, mp4_path, fps=fps)
        m = evaluate_run_metrics(
            scenario=scenario,
            times=np.asarray(times, dtype=np.float64),
            actual_xyz=np.asarray(actual_xyz, dtype=np.float64),
            actual_yaw_rad=np.asarray(actual_yaw, dtype=np.float64),
            ref_xy=np.asarray(ref_xy, dtype=np.float64),
            joint_names=joint_names,
            joints_xyz=np.asarray(joints_seq, dtype=np.float64),
            cfg=cfg,
        )
        m["video"] = vid_info
        log(
            f"(b) {scenario}: v={m['mean_steady_speed_mps']:.2f} m/s, "
            f"G1={m['g1_knee_range_deg']:.1f} deg, "
            f"G2={m['g2_stance_foot'].get('median_mps', float('nan')):.3f} m/s"
        )
        return m

    # TIME-BOX: straight 1.0 m/s first; bind pose or knee range < 10 deg -> record and stop (b)
    r_s10 = _run_one_b("straight_1p0")
    min_tb = float(cfg["p2"]["gates"]["b_timebox_knee_min_deg"])
    g1_b = float(r_s10.get("g1_knee_range_deg", float("nan")))
    if (not math.isfinite(g1_b)) or g1_b < min_tb:
        log(
            f"(b) TIME-BOX STOP: straight_1p0 knee range = {g1_b:.2f} deg < {min_tb} deg "
            f"(bind pose / no gait; anim_graph={anim_graph_status})."
        )
        omni.timeline.get_timeline_interface().stop()
        return {
            "method": "b_anim_graph",
            "anim_graph_status": anim_graph_status,
            "stopped_by_timebox": True,
            "stop_reason": f"knee_range_deg={g1_b:.2f} < {min_tb:.1f} (bind pose / no gait)",
            "runs": {"straight_1p0": r_s10},
            "gates": {"G1_knee_range_deg": g1_b, "G1_pass": False, "all_pass": False},
        }

    runs = {"straight_1p0": r_s10}
    for scen in ("straight_0p5", "straight_1p5", "turn90", "stopgo", "turn180"):
        runs[scen] = _run_one_b(scen)
    omni.timeline.get_timeline_interface().stop()
    gates = evaluate_method_gates(runs, cfg)
    return {
        "method": "b_anim_graph",
        "anim_graph_status": anim_graph_status,
        "stopped_by_timebox": False,
        "runs": runs,
        "gates": gates,
    }


def _pick_character(cfg: Dict[str, Any], out_dir: Path, cli_char: Optional[str]) -> str:
    if cli_char:
        return cli_char
    p1_json = out_dir / "p1_assets.json"
    if p1_json.is_file():
        try:
            d = json.loads(p1_json.read_text(encoding="utf-8"))
            if d.get("recommended_character"):
                return str(d["recommended_character"])
        except Exception:
            pass
    return str(cfg["assets"]["default_character"])


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 0 Probe P2: character drive (a) vs (b)")
    parser.add_argument("--config", default=str(common.default_config_path()))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--character", default=None, help="Character folder name under Isaac/People/Characters/")
    parser.add_argument("--only-method", choices=["a", "b", "both"], default="both")
    args = parser.parse_args()

    cfg = common.load_config(args.config)
    out_dir = Path(os.path.expanduser(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    logs: List[str] = []

    def log(msg: str) -> None:
        line = f"[P2] {msg}"
        print(line, flush=True)
        logs.append(line)

    char_name = _pick_character(cfg, out_dir, args.character)
    exts = tuple(common.BEHAVIOR_EXTENSIONS) + tuple(common.ANIM_GRAPH_EXTENSIONS)
    app = common.boot_simulation_app(cfg, extensions=exts)
    exit_code = 0
    try:
        root = common.get_assets_root()
        char_url = common.resolve_character_url(root, char_name, cfg)
        log(f"character={char_name} ({char_url})")

        res_a: Dict[str, Any] = {"skipped": True, "gates": {"all_pass": False}}
        res_b: Dict[str, Any] = {"skipped": True, "gates": {"all_pass": False}}

        if args.only_method in ("a", "both"):
            res_a = _run_method_a(app, cfg, char_url, out_dir, log)
        if args.only_method in ("b", "both"):
            res_b = _run_method_b(app, cfg, char_url, out_dir, log)

        a_pass = bool(res_a.get("gates", {}).get("all_pass", False))
        b_pass = bool(res_b.get("gates", {}).get("all_pass", False))
        a_g2 = float(res_a.get("gates", {}).get("G2_stance_median_mps", float("inf")))
        b_g2 = float(res_b.get("gates", {}).get("G2_stance_median_mps", float("inf")))
        winner = common.decide_p2_winner(a_pass, b_pass, a_g2, b_g2)
        log(f"Decision rule outcome: winner={winner} (a_pass={a_pass}, b_pass={b_pass})")

        common.write_probe_json(
            out_dir / "p2_character_drive.json",
            "P2",
            {
                "pass": winner in ("a", "b"),
                "character": char_name,
                "character_url": char_url,
                "decision_winner": winner,
                "best_tau_s": res_a.get("best_tau_s"),
                "method_a": res_a,
                "method_b": res_b,
            },
            log_tail=logs[-60:],
        )
    except Exception as exc:
        log(f"FATAL: {exc}\n{traceback.format_exc()}")
        common.write_probe_json(
            out_dir / "p2_character_drive.json",
            "P2",
            {"pass": False, "character": char_name, "error": str(exc)},
            log_tail=logs[-60:],
        )
        exit_code = 1
    finally:
        app.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
