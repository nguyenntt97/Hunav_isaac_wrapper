#!/usr/bin/env python3
"""Step 0 Probe P6: enrollment motion — (i) static A-pose 360 deg root turn, else (ii) slow circle walk.

Static D435i camera at (0, 0, 0.43) m, pitch +9.67 deg up, roll 0 deg, exact intrinsics.
Character at (2.5, 0.0, 0.0) m for (i), or 0.9 m-radius circle centred at (2.6, 0.0) m for (ii).

Run on the Isaac Sim 6.2 host:
    OMNI_KIT_ACCEPT_EULA=YES python fb2_isaac/scripts/probe_step0/p6_enrollment.py \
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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def _compute_arm_torso_angles_deg(joint_names: List[str], pts: np.ndarray) -> Tuple[float, float]:
    """Measure left and right upper-arm angle from the downward torso axis [deg]."""
    smplx = common.map_joints_to_smplx(joint_names)
    idx = {n: i for i, n in enumerate(joint_names)}

    def _get(k: str) -> Optional[np.ndarray]:
        jn = smplx.get(k)
        return pts[idx[jn]] if (jn and jn in idx) else None

    pelvis = _get("pelvis")
    neck = _get("neck")
    if neck is None:
        neck = _get("spine3")
    l_sh, l_el = _get("left_shoulder"), _get("left_elbow")
    r_sh, r_el = _get("right_shoulder"), _get("right_elbow")
    if pelvis is None or neck is None:
        return float("nan"), float("nan")
    torso_down = pelvis - neck
    tn = float(np.linalg.norm(torso_down))
    if tn < 1e-5:
        return float("nan"), float("nan")
    torso_down /= tn

    def _ang(sh: Optional[np.ndarray], el: Optional[np.ndarray]) -> float:
        if sh is None or el is None:
            return float("nan")
        arm = el - sh
        an = float(np.linalg.norm(arm))
        if an < 1e-5:
            return float("nan")
        return float(math.degrees(math.acos(np.clip(float(np.dot(arm / an, torso_down)), -1.0, 1.0))))

    return _ang(l_sh, l_el), _ang(r_sh, r_el)


def _whole_body_in_image(mask: np.ndarray, margin_px: int = 2) -> Tuple[bool, Optional[List[int]]]:
    """Check whether non-empty binary mask bbox is >= margin_px from every image border."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return False, None
    H, W = mask.shape[:2]
    xmin, xmax = int(xs.min()), int(xs.max())
    ymin, ymax = int(ys.min()), int(ys.max())
    ok = (
        xmin >= margin_px
        and ymin >= margin_px
        and xmax <= (W - 1 - margin_px)
        and ymax <= (H - 1 - margin_px)
    )
    return bool(ok), [xmin, ymin, xmax, ymax]


def _save_contact_sheet(frames: List[np.ndarray], out_path: Path) -> Path:
    """Save 8 frames as a 2x4 contact sheet resized so file size stays well below 300 KB."""
    from PIL import Image

    if not frames:
        return out_path
    tw, th = 320, 240
    cols, rows = 4, 2
    grid = Image.new("RGB", (cols * tw, rows * th), (20, 20, 20))
    for i, fr in enumerate(frames[: cols * rows]):
        im = Image.fromarray(np.asarray(fr, dtype=np.uint8)[..., :3]).resize((tw, th), Image.BILINEAR)
        grid.paste(im, ((i % cols) * tw, (i // cols) * th))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(str(out_path), optimize=True)
    return out_path


def _author_apose_animation(
    stage: Any, skelroot: Any, skeleton: Any, target_arm_deg: float, log: Any
) -> Tuple[bool, str]:
    """Bind a static UsdSkel.Animation with upper arms set to an A-pose (~38 deg from torso)."""
    from pxr import Gf, Sdf, UsdGeom, UsdSkel, Vt

    skel = UsdSkel.Skeleton(skeleton)
    joints = list(skel.GetJointsAttr().Get() or [])
    rest = list(skel.GetRestTransformsAttr().Get() or [])
    if not joints or len(rest) != len(joints):
        return False, "missing_joints_or_rest_transforms"

    # Search best rotation axis / sign on LeftArm and RightArm to achieve target arm-to-torso angle
    smplx = common.map_joints_to_smplx(joints)
    l_arm_name = smplx.get("left_shoulder")
    r_arm_name = smplx.get("right_shoulder")
    if l_arm_name is None or r_arm_name is None:
        return False, f"unmapped_arms(l={l_arm_name}, r={r_arm_name})"
    l_idx = joints.index(l_arm_name)
    r_idx = joints.index(r_arm_name)

    anim_path = f"{skelroot.GetPath().pathString}/APoseAnim"
    anim = UsdSkel.Animation.Define(stage, Sdf.Path(anim_path))
    anim.CreateJointsAttr(joints)

    binding = UsdSkel.BindingAPI.Apply(skelroot)
    binding.CreateAnimationSourceRel().SetTargets([Sdf.Path(anim_path)])

    # Extract rest translations, rotations, scales
    base_t, base_r, base_s = [], [], []
    for m in rest:
        tr = m.ExtractTranslation()
        rot = m.ExtractRotationQuat()
        # Extract uniform/axis scale from row lengths
        sx = Gf.Vec3d(m[0][0], m[0][1], m[0][2]).GetLength()
        sy = Gf.Vec3d(m[1][0], m[1][1], m[1][2]).GetLength()
        sz = Gf.Vec3d(m[2][0], m[2][1], m[2][2]).GetLength()
        base_t.append(Gf.Vec3f(float(tr[0]), float(tr[1]), float(tr[2])))
        base_r.append(Gf.Quatf(float(rot.GetReal()), Gf.Vec3f(*[float(v) for v in rot.GetImaginary()])))
        base_s.append(Gf.Vec3h(float(sx), float(sy), float(sz)))

    def _apply_arm_delta(axis_vec: Tuple[float, float, float], deg_l: float, deg_r: float) -> Tuple[float, float]:
        rots = list(base_r)
        ax = Gf.Vec3f(*axis_vec)
        ql = Gf.Rotation(Gf.Vec3d(*axis_vec), float(deg_l)).GetQuat()
        qr = Gf.Rotation(Gf.Vec3d(*axis_vec), float(deg_r)).GetQuat()
        rots[l_idx] = Gf.Quatf(float(ql.GetReal()), Gf.Vec3f(*ql.GetImaginary())) * base_r[l_idx]
        rots[r_idx] = Gf.Quatf(float(qr.GetReal()), Gf.Vec3f(*qr.GetImaginary())) * base_r[r_idx]
        anim.CreateTranslationsAttr(Vt.Vec3fArray(base_t))
        anim.CreateRotationsAttr(Vt.QuatfArray(rots))
        anim.CreateScalesAttr(Vt.Vec3hArray(base_s))
        jnames, pts = common.extract_usd_skel_world_joints(stage, skelroot, skeleton)
        return _compute_arm_torso_angles_deg(jnames, pts)

    # First check rest pose itself (some rigs rest in T-pose ~90 deg, others already A-pose ~40 deg)
    best_err = float("inf")
    best_cfg = ((0.0, 0.0, 1.0), 0.0, 0.0)
    a_l0, a_r0 = _apply_arm_delta((0.0, 0.0, 1.0), 0.0, 0.0)
    log(f"Rest pose arm-to-torso angles: L={a_l0:.1f} deg, R={a_r0:.1f} deg")
    if math.isfinite(a_l0) and math.isfinite(a_r0):
        best_err = abs(a_l0 - target_arm_deg) + abs(a_r0 - target_arm_deg)

    if best_err > 6.0:
        for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
            for deg in (-60.0, -50.0, -40.0, -30.0, 30.0, 40.0, 50.0, 60.0):
                for sign_r in (-1.0, 1.0):
                    al, ar = _apply_arm_delta(axis, deg, sign_r * deg)
                    if math.isfinite(al) and math.isfinite(ar):
                        err = abs(al - target_arm_deg) + abs(ar - target_arm_deg)
                        if err < best_err:
                            best_err = err
                            best_cfg = (axis, deg, sign_r * deg)

    al, ar = _apply_arm_delta(*best_cfg)
    log(f"Selected A-pose delta={best_cfg}: arm-to-torso L={al:.1f} deg, R={ar:.1f} deg")
    return True, f"axis={best_cfg[0]}, deg_l={best_cfg[1]}, deg_r={best_cfg[2]}, L={al:.1f}, R={ar:.1f}"


def _run_option_i_apose(
    app: Any, cfg: Dict[str, Any], char_url: str, out_dir: Path, log: Any
) -> Dict[str, Any]:
    """Option (i): static A-pose with root yaw turning 360 deg in 30 s at 30 Hz."""
    import omni.replicator.core as rep
    from pxr import Gf, UsdGeom

    stage = common.build_base_stage(cfg)
    common.wait_stage_loaded(app, min_updates=10)

    p6_cfg = cfg["p6"]
    cam_cfg = cfg["camera"]
    W, H = int(cam_cfg["width"]), int(cam_cfg["height"])

    c_prim = stage.DefinePrim("/World/EnrollChar", "Xform")
    c_prim.GetPayloads().AddPayload(char_url)
    common.add_semantic_label(c_prim, "character")
    common.wait_stage_loaded(app, min_updates=20, max_updates=1200)

    t_attr = c_prim.GetAttribute("xformOp:translate")
    if not (t_attr and t_attr.IsValid()):
        t_attr = UsdGeom.Xformable(c_prim).AddTranslateOp()
    r_attr = c_prim.GetAttribute("xformOp:rotateXYZ")
    if not (r_attr and r_attr.IsValid()):
        r_attr = UsdGeom.Xformable(c_prim).AddRotateXYZOp()
    t_attr.Set(Gf.Vec3d(float(p6_cfg["character_dist_m"]), 0.0, 0.0))
    r_attr.Set(Gf.Vec3f(0.0, 0.0, 0.0))
    app.update()

    skelroot, skeleton = common.find_skelroot_and_skeleton(c_prim)
    if skelroot is None or skeleton is None:
        return {"worked": False, "reason": "no_skelroot_or_skeleton"}

    ok_anim, detail = _author_apose_animation(
        stage, skelroot, skeleton, float(p6_cfg["apose_target_arm_deg"]), log
    )
    if not ok_anim:
        return {"worked": False, "reason": detail}

    cam_path = "/World/D435i"
    common.create_d435i_camera(
        stage,
        cam_path,
        cam_cfg,
        position_local=(0.0, 0.0, float(cam_cfg["height_above_floor_m"])),
        pitch_up_deg=float(cam_cfg["pitch_up_deg"]),
        roll_deg=float(cam_cfg.get("roll_deg", 0.0)),
    )
    rp = rep.create.render_product(cam_path, (W, H))
    ann_rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    ann_seg = rep.AnnotatorRegistry.get_annotator(
        "semantic_segmentation", init_params={"colorize": False}
    )
    ann_rgb.attach(rp)
    ann_seg.attach(rp)
    for _ in range(15):
        app.update()

    fps = int(cfg["sim"]["render_hz"])
    n_frames = int(round(float(p6_cfg["apose_duration_s"]) * fps))
    margin = int(p6_cfg["border_margin_px"])
    arm_lo = float(p6_cfg["apose_min_arm_deg"])
    arm_hi = float(p6_cfg["apose_max_arm_deg"])

    frames_rgb: List[np.ndarray] = []
    whole_ok_count = 0
    arm_angles_l: List[float] = []
    arm_angles_r: List[float] = []

    for fidx in range(n_frames):
        yaw_deg = 360.0 * (fidx / float(n_frames))
        r_attr.Set(Gf.Vec3f(0.0, 0.0, yaw_deg))
        rep.orchestrator.step(delta_time=1.0 / float(fps), pause_timeline=False)

        rgb = np.asarray(ann_rgb.get_data())[..., :3].astype(np.uint8)
        seg_img, id_map = common.parse_instance_segmentation(ann_seg.get_data())
        char_ids = [k for k, v in id_map.items() if "EnrollChar" in v or "character" in v.lower()]
        char_mask = np.isin(seg_img, char_ids) if char_ids else np.zeros((H, W), dtype=bool)
        ok_body, _ = _whole_body_in_image(char_mask, margin)
        if ok_body:
            whole_ok_count += 1

        if fidx % 30 == 0:
            jnames, pts = common.extract_usd_skel_world_joints(stage, skelroot, skeleton)
            al, ar = _compute_arm_torso_angles_deg(jnames, pts)
            arm_angles_l.append(al)
            arm_angles_r.append(ar)

        frames_rgb.append(rgb)

    med_l = float(np.nanmedian(arm_angles_l)) if arm_angles_l else float("nan")
    med_r = float(np.nanmedian(arm_angles_r)) if arm_angles_r else float("nan")
    apose_held = bool(
        math.isfinite(med_l)
        and math.isfinite(med_r)
        and (arm_lo <= med_l <= arm_hi)
        and (arm_lo <= med_r <= arm_hi)
    )
    whole_frac = float(whole_ok_count / max(n_frames, 1))
    log(
        f"Option (i) A-pose turn: arm_med=(L={med_l:.1f}, R={med_r:.1f}) deg, "
        f"held={apose_held}, whole_body_frac={whole_frac*100:.1f}%"
    )
    return {
        "worked": apose_held,
        "detail": detail,
        "arm_angle_median_deg": {"left": med_l, "right": med_r},
        "frames": n_frames,
        "whole_body_in_image_fraction": whole_frac,
        "frames_rgb": frames_rgb,
    }


def _run_option_ii_circle(
    app: Any, cfg: Dict[str, Any], char_url: str, tau: float, out_dir: Path, log: Any
) -> Dict[str, Any]:
    """Option (ii) fallback: slow 0.9 m-radius circle centred 2.6 m in front of camera via P2 (a)."""
    import carb
    import omni.anim.behavior.core as bh
    import omni.kit.commands
    import omni.replicator.core as rep
    import omni.timeline
    from pxr import Sdf

    root = common.get_assets_root()
    stage = common.build_base_stage(cfg)
    common.wait_stage_loaded(app, min_updates=10)
    nav_res = common.configure_and_bake_navmesh(stage, cfg, app)
    if not nav_res["success"]:
        return {"worked": False, "reason": "navmesh_bake_failed"}
    lib_path = common.load_motion_library(stage, root, cfg)

    c_prim = stage.DefinePrim("/World/EnrollCircle", "Xform")
    c_prim.GetPayloads().AddPayload(char_url)
    common.add_semantic_label(c_prim, "character")
    common.wait_stage_loaded(app, min_updates=20, max_updates=1200)
    skelroot, _ = common.find_skelroot_and_skeleton(c_prim)
    if skelroot is None:
        return {"worked": False, "reason": "no_skelroot"}

    omni.kit.commands.execute(
        "ApplyBehaviorAgentAPICommand",
        skelroot_prim_paths=[Sdf.Path(skelroot.GetPath().pathString)],
        motion_library_prim_path=Sdf.Path(lib_path),
        motion_library_skeleton_rig="Human",
    )
    for _ in range(10):
        app.update()

    cam_cfg = cfg["camera"]
    p6_cfg = cfg["p6"]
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
    rp = rep.create.render_product(cam_path, (W, H))
    ann_rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    ann_seg = rep.AnnotatorRegistry.get_annotator(
        "semantic_segmentation", init_params={"colorize": False}
    )
    ann_rgb.attach(rp)
    ann_seg.attach(rp)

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
        timeline.stop()
        return {"worked": False, "reason": "get_agent_None"}
    agent.set_obstacle_avoidance_enabled(False)
    agent.set_auto_avoidance_enabled(False)

    cx = float(p6_cfg["circle_center_dist_m"])
    rad = float(p6_cfg["circle_radius_m"])
    spd = float(p6_cfg["circle_speed_mps"])
    fps = int(cfg["sim"]["render_hz"])
    crowd_stride = max(1, int(round(fps / float(cfg["sim"]["crowd_hz"]))))
    n_frames = int(round(float(p6_cfg["circle_duration_s"]) * fps))
    margin = int(p6_cfg["border_margin_px"])

    agent.teleport(carb.Float3(cx + rad, 0.0, 0.0), carb.Float3(0.0, 1.0, 0.0))
    for _ in range(10):
        app.update()

    frames_rgb: List[np.ndarray] = []
    whole_ok_count = 0
    for fidx in range(n_frames):
        wt = agent.get_world_translation()
        pos = np.array([float(wt[0]), float(wt[1])], dtype=np.float64)
        if fidx % crowd_stride == 0:
            # Tangent + slight radial correction toward circle of radius rad centred at (cx, 0)
            rel = pos - np.array([cx, 0.0])
            ang = math.atan2(rel[1], rel[0])
            ang_next = ang + (spd * tau / max(rad, 0.1))
            goal = np.array([cx + rad * math.cos(ang_next), rad * math.sin(ang_next)])
            agent.set_speed(spd)
            agent.move_to(carb.Float3(float(goal[0]), float(goal[1]), 0.0), False)
        rep.orchestrator.step(delta_time=1.0 / float(fps), pause_timeline=False)

        rgb = np.asarray(ann_rgb.get_data())[..., :3].astype(np.uint8)
        seg_img, id_map = common.parse_instance_segmentation(ann_seg.get_data())
        char_ids = [k for k, v in id_map.items() if "EnrollCircle" in v or "character" in v.lower()]
        char_mask = np.isin(seg_img, char_ids) if char_ids else np.zeros((H, W), dtype=bool)
        ok_body, _ = _whole_body_in_image(char_mask, margin)
        if ok_body:
            whole_ok_count += 1
        frames_rgb.append(rgb)

    timeline.stop()
    whole_frac = float(whole_ok_count / max(n_frames, 1))
    log(f"Option (ii) circle walk: whole_body_frac={whole_frac*100:.1f}%")
    return {
        "worked": True,
        "frames": n_frames,
        "whole_body_in_image_fraction": whole_frac,
        "frames_rgb": frames_rgb,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 0 Probe P6: enrollment motion")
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
        line = f"[P6] {msg}"
        print(line, flush=True)
        logs.append(line)

    char_name = args.character or str(cfg["assets"]["default_character"])
    tau = args.tau if args.tau is not None else 0.5
    p2_path = out_dir / "p2_character_drive.json"
    if p2_path.is_file():
        try:
            d = json.loads(p2_path.read_text(encoding="utf-8"))
            if not args.character and d.get("character"):
                char_name = str(d["character"])
            if args.tau is None and d.get("best_tau_s") is not None:
                tau = float(d["best_tau_s"])
        except Exception:
            pass

    app = common.boot_simulation_app(cfg, extensions=common.BEHAVIOR_EXTENSIONS)
    exit_code = 0
    try:
        root = common.get_assets_root()
        char_url = common.resolve_character_url(root, char_name, cfg)
        log(f"character={char_name} ({char_url})")

        res_i = _run_option_i_apose(app, cfg, char_url, out_dir, log)
        frames_i = res_i.pop("frames_rgb", [])

        if res_i.get("worked"):
            chosen_mode = "option_i_static_apose_turn"
            chosen_frames = frames_i
            whole_frac = res_i["whole_body_in_image_fraction"]
            res_ii: Dict[str, Any] = {"skipped": True}
        else:
            log("Option (i) did not hold A-pose; running Option (ii) slow circle fallback.")
            res_ii = _run_option_ii_circle(app, cfg, char_url, tau, out_dir, log)
            frames_ii = res_ii.pop("frames_rgb", [])
            chosen_mode = "option_ii_slow_circle" if res_ii.get("worked") else "neither"
            chosen_frames = frames_ii if frames_ii else frames_i
            whole_frac = float(res_ii.get("whole_body_in_image_fraction", 0.0))

        # Save MP4 + 8 evenly-spaced frames + 2x4 contact sheet
        fps = int(cfg["sim"]["render_hz"])
        vid_info = common.save_mp4(chosen_frames, out_dir / "p6_enrollment.mp4", fps=fps)
        sample_paths: List[str] = []
        sample_imgs: List[np.ndarray] = []
        n_samples = int(cfg["p6"]["sample_frame_count"])
        if chosen_frames:
            idxs = np.linspace(0, len(chosen_frames) - 1, n_samples, dtype=int)
            for k, fi in enumerate(idxs):
                p_img = common.save_png(chosen_frames[int(fi)], out_dir / f"p6_frame_{k:02d}.png")
                sample_paths.append(str(p_img))
                sample_imgs.append(chosen_frames[int(fi)])
            grid_path = _save_contact_sheet(sample_imgs, out_dir / "p6_frames_grid.png")
        else:
            grid_path = None

        common.write_probe_json(
            out_dir / "p6_enrollment.json",
            "P6",
            {
                "pass": chosen_mode != "neither",
                "character": char_name,
                "chosen_mode": chosen_mode,
                "whole_body_in_image_fraction": whole_frac,
                "option_i": res_i,
                "option_ii": res_ii,
                "artifacts": {
                    "video": vid_info,
                    "sample_frames": sample_paths,
                    "frames_grid_png": str(grid_path) if grid_path else None,
                },
            },
            log_tail=logs[-50:],
        )
        log(f"DONE chosen_mode={chosen_mode}, whole_body_frac={whole_frac*100:.1f}%")
    except Exception as exc:
        log(f"FATAL: {exc}\n{traceback.format_exc()}")
        common.write_probe_json(
            out_dir / "p6_enrollment.json",
            "P6",
            {"pass": False, "error": str(exc)},
            log_tail=logs[-50:],
        )
        exit_code = 1
    finally:
        app.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
