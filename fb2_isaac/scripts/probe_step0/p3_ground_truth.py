#!/usr/bin/env python3
"""Step 0 Probe P3: per-frame ground-truth poses, full joint world positions, SMPL-X mapping, mask projection check.

Uses the winning P2 method (defaulting to Method (a) behavior.core if P2 has no winner).

Run on the Isaac Sim 6.2 host:
    OMNI_KIT_ACCEPT_EULA=YES python fb2_isaac/scripts/probe_step0/p3_ground_truth.py \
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
from typing import Any, Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def _load_p2_choices(cfg: Dict[str, Any], out_dir: Path, cli_char: Optional[str], cli_tau: Optional[float]):
    char_name = cli_char or str(cfg["assets"]["default_character"])
    method = "a"
    tau = 0.5
    p2_path = out_dir / "p2_character_drive.json"
    if p2_path.is_file():
        try:
            d = json.loads(p2_path.read_text(encoding="utf-8"))
            if not cli_char and d.get("character"):
                char_name = str(d["character"])
            if d.get("decision_winner") in ("a", "b"):
                method = str(d["decision_winner"])
            if d.get("best_tau_s") is not None:
                tau = float(d["best_tau_s"])
        except Exception:
            pass
    if cli_tau is not None:
        tau = float(cli_tau)
    return char_name, method, tau


def _draw_joint_overlay(
    rgb: np.ndarray,
    uv: np.ndarray,
    in_mask: np.ndarray,
    in_frame: np.ndarray,
) -> np.ndarray:
    """Draw projected joints on RGB image: green = inside character mask, red = outside."""
    img = rgb.copy()
    H, W = img.shape[:2]
    for i in range(len(uv)):
        if not in_frame[i]:
            continue
        u, v = int(round(uv[i, 0])), int(round(uv[i, 1]))
        color = (40, 235, 80) if in_mask[i] else (240, 50, 50)
        for dv in range(-2, 3):
            for du in range(-2, 3):
                if 0 <= v + dv < H and 0 <= u + du < W:
                    img[v + dv, u + du] = color
    return img


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 0 Probe P3: GT skeleton & mask projection check")
    parser.add_argument("--config", default=str(common.default_config_path()))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--character", default=None)
    parser.add_argument("--tau", type=float, default=None)
    args = parser.parse_args()

    cfg = common.load_config(args.config)
    out_dir = Path(os.path.expanduser(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    logs: List[str] = []

    def log(msg: str) -> None:
        line = f"[P3] {msg}"
        print(line, flush=True)
        logs.append(line)

    char_name, method, tau = _load_p2_choices(cfg, out_dir, args.character, args.tau)
    log(f"Using method={method}, tau={tau}, character={char_name}")

    app = common.boot_simulation_app(cfg, extensions=common.BEHAVIOR_EXTENSIONS)
    exit_code = 0
    try:
        import carb
        import omni.anim.behavior.core as bh
        import omni.kit.commands
        import omni.replicator.core as rep
        import omni.timeline
        from pxr import Sdf

        root = common.get_assets_root()
        char_url = common.resolve_character_url(root, char_name, cfg)
        stage = common.build_base_stage(cfg)
        common.wait_stage_loaded(app, min_updates=10)

        nav_res = common.configure_and_bake_navmesh(stage, cfg, app)
        if not nav_res["success"]:
            raise RuntimeError("Navmesh bake failed in P3")
        lib_path = common.load_motion_library(stage, root, cfg)

        c_prim = stage.DefinePrim("/World/WalkerP3", "Xform")
        c_prim.GetPayloads().AddPayload(char_url)
        common.add_semantic_label(c_prim, "person_0")
        common.wait_stage_loaded(app, min_updates=20, max_updates=1200)

        skelroot, skeleton = common.find_skelroot_and_skeleton(c_prim)
        if skelroot is None or skeleton is None:
            raise RuntimeError(f"No SkelRoot/Skeleton under {char_url}")

        omni.kit.commands.execute(
            "ApplyBehaviorAgentAPICommand",
            skelroot_prim_paths=[Sdf.Path(skelroot.GetPath().pathString)],
            motion_library_prim_path=Sdf.Path(lib_path),
            motion_library_skeleton_rig="Human",
        )
        for _ in range(10):
            app.update()

        cam_cfg = cfg["camera"]
        W, H = int(cam_cfg["width"]), int(cam_cfg["height"])
        cam_path = "/World/D435i"
        common.create_d435i_camera(
            stage,
            cam_path,
            cam_cfg,
            position_local=(0.0, 0.0, float(cam_cfg["height_above_floor_m"])),
            pitch_up_deg=float(cam_cfg["pitch_up_deg"]),
            roll_deg=float(cam_cfg.get("roll_deg", 0.0)),
        )
        K = common.intrinsics_matrix(cam_cfg)
        _, R_w_cv, t_w = common.get_camera_world_pose_cv(stage, cam_path)

        rp = rep.create.render_product(cam_path, (W, H))
        ann_rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        ann_iseg = rep.AnnotatorRegistry.get_annotator(
            "instance_segmentation", init_params={"colorize": False}
        )
        ann_sem = rep.AnnotatorRegistry.get_annotator(
            "semantic_segmentation", init_params={"colorize": False}
        )
        ann_rgb.attach(rp)
        ann_iseg.attach(rp)
        ann_sem.attach(rp)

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
            raise RuntimeError("get_agent returned None in P3")
        agent.set_obstacle_avoidance_enabled(False)
        agent.set_auto_avoidance_enabled(False)

        p3_cfg = cfg["p3"]
        start_xy = np.array(p3_cfg["start_xy"], dtype=np.float64)
        end_xy = np.array(p3_cfg["end_xy"], dtype=np.float64)
        walk_dir = end_xy - start_xy
        walk_dir /= max(float(np.linalg.norm(walk_dir)), 1e-6)
        speed = float(p3_cfg["walk_speed_mps"])
        fps = int(cfg["sim"]["render_hz"])
        crowd_stride = max(1, int(round(fps / float(cfg["sim"]["crowd_hz"]))))
        n_frames = int(round(float(p3_cfg["walk_duration_s"]) * fps))

        agent.teleport(
            carb.Float3(float(start_xy[0]), float(start_xy[1]), 0.0),
            carb.Float3(float(walk_dir[0]), float(walk_dir[1]), 0.0),
        )
        for _ in range(10):
            app.update()

        groups = ("head", "torso", "arms", "legs", "feet", "other")
        grp_in_frame = {g: 0 for g in groups}
        grp_in_mask = {g: 0 for g in groups}
        joint_names: List[str] = []
        joint_groups: List[str] = []
        frames_rgb: List[np.ndarray] = []
        per_frame_poses: List[Dict[str, Any]] = []
        overlay_saved = False

        for fidx in range(n_frames):
            wt = agent.get_world_translation()
            pos = np.array([float(wt[0]), float(wt[1]), float(wt[2])], dtype=np.float64)
            if fidx % crowd_stride == 0:
                v_cmd = walk_dir * speed
                agent.set_speed(speed)
                agent.move_to(
                    carb.Float3(float(pos[0] + v_cmd[0] * tau), float(pos[1] + v_cmd[1] * tau), 0.0),
                    False,
                )
            rep.orchestrator.step(delta_time=1.0 / float(fps), pause_timeline=False)

            wt2 = agent.get_world_translation()
            wr2 = agent.get_world_rotation()
            jnames, jpts = common.extract_agent_world_joints(agent, skeleton)
            if not joint_names:
                joint_names = jnames
                joint_groups = [common.classify_joint_group(jn) for jn in joint_names]

            rgb = np.asarray(ann_rgb.get_data())[..., :3].astype(np.uint8)
            iseg_img, iseg_map = common.parse_instance_segmentation(ann_iseg.get_data())
            sem_img, sem_map = common.parse_instance_segmentation(ann_sem.get_data())

            sem_ids = [k for k, v in sem_map.items() if "person_0" in v.lower() or "walkerp3" in v.lower()]
            iseg_ids = [k for k, v in iseg_map.items() if "walkerp3" in v.lower() or "person_0" in v.lower()]
            sem_mask = np.isin(sem_img, sem_ids) if sem_ids else np.zeros((H, W), dtype=bool)
            iseg_mask = np.isin(iseg_img, iseg_ids) if iseg_ids else np.zeros((H, W), dtype=bool)
            # Use per-person semantic_segmentation mask (updates dynamically with Fabric-driven characters;
            # instance_segmentation is also logged below to record its Fabric-update behaviour on 6.2).
            char_mask = sem_mask if sem_mask.any() else iseg_mask

            uv, z = common.project_points_cv(jpts, K, R_w_cv, t_w)
            in_fr = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < W - 0.5) & (uv[:, 1] >= 0) & (uv[:, 1] < H - 0.5)
            in_mk = np.zeros(len(jpts), dtype=bool)
            for ji in range(len(jpts)):
                if not in_fr[ji]:
                    continue
                ui = int(np.clip(round(uv[ji, 0]), 0, W - 1))
                vi = int(np.clip(round(uv[ji, 1]), 0, H - 1))
                inside = bool(char_mask[vi, ui])
                in_mk[ji] = inside
                g = joint_groups[ji]
                grp_in_frame[g] += 1
                if inside:
                    grp_in_mask[g] += 1

            if (not overlay_saved) and fidx == n_frames // 2:
                ov = _draw_joint_overlay(rgb, uv, in_mk, in_fr)
                common.save_png(ov, out_dir / "p3_joints_overlay.png")
                overlay_saved = True

            frames_rgb.append(rgb)
            per_frame_poses.append(
                {
                    "frame": fidx,
                    "t_s": float(fidx / float(fps)),
                    "root_xyz": [float(wt2[0]), float(wt2[1]), float(wt2[2])],
                    "root_quat_xyzw": [float(wr2[0]), float(wr2[1]), float(wr2[2]), float(wr2[3])],
                    "mask_pixels_semantic": int(sem_mask.sum()),
                    "mask_pixels_instance": int(iseg_mask.sum()),
                    "in_frame_joints": int(in_fr.sum()),
                    "in_mask_joints": int(in_mk.sum()),
                }
            )

        timeline.stop()
        smplx_map = common.map_joints_to_smplx(joint_names)
        group_fracs = {
            g: {
                "in_frame": grp_in_frame[g],
                "in_mask": grp_in_mask[g],
                "fraction": float(grp_in_mask[g] / grp_in_frame[g]) if grp_in_frame[g] > 0 else None,
            }
            for g in groups
        }
        tot_fr = sum(grp_in_frame.values())
        tot_mk = sum(grp_in_mask.values())
        overall_frac = float(tot_mk / tot_fr) if tot_fr > 0 else 0.0
        log(
            f"joints={len(joint_names)}, smplx_mapped={sum(v is not None for v in smplx_map.values())}/22, "
            f"overall_in_mask={overall_frac*100:.1f}%"
        )
        for g in ("head", "torso", "arms", "legs", "feet"):
            log(f"  group {g}: {group_fracs[g]['in_mask']}/{group_fracs[g]['in_frame']} ({group_fracs[g]['fraction']})")

        vid_info = common.save_mp4(frames_rgb, out_dir / "p3_walk.mp4", fps=fps)
        common.write_probe_json(
            out_dir / "p3_ground_truth.json",
            "P3",
            {
                "pass": bool(len(joint_names) > 0 and overall_frac > 0.70),
                "method_used": method,
                "tau_s": tau,
                "character": char_name,
                "joint_count": len(joint_names),
                "joint_names": joint_names,
                "smplx_22_mapping": smplx_map,
                "projection_in_mask_by_group": group_fracs,
                "overall_in_mask_fraction": overall_frac,
                "frames_summary_sample": per_frame_poses[::10],
                "artifacts": {
                    "overlay_png": str(out_dir / "p3_joints_overlay.png"),
                    "video": vid_info,
                },
            },
            log_tail=logs[-50:],
        )
    except Exception as exc:
        log(f"FATAL: {exc}\n{traceback.format_exc()}")
        common.write_probe_json(
            out_dir / "p3_ground_truth.json",
            "P3",
            {"pass": False, "error": str(exc)},
            log_tail=logs[-50:],
        )
        exit_code = 1
    finally:
        app.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
