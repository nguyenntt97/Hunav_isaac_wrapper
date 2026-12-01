#!/usr/bin/env python3
"""Step 0 Probe P4: D435i camera intrinsics, mount on static Go2, depth, instance seg, 3D back-projection.

Folds in the render_test checks and fixes:
  - mount x = +0.23 m on the Go2 base (height 0.43 m above floor, pitch +9.67 deg up, roll 0 deg)
  - principal point (cx 324.5126, cy 250.7906) via horizontal/vertical aperture offsets.

Run on the Isaac Sim 6.2 host:
    OMNI_KIT_ACCEPT_EULA=YES python fb2_isaac/scripts/probe_step0/p4_camera.py \
        --out-dir ~/output/isaac_step0_probe/a
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def _find_go2_base_prim(go2_prim: Any) -> Any:
    """Locate the Go2 'base' link prim (or fall back to the Go2 root prim)."""
    from pxr import Usd

    for prim in Usd.PrimRange(go2_prim):
        if prim.GetName().lower() in ("base", "base_link", "trunk"):
            return prim
    return go2_prim


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 0 Probe P4: camera contract & Go2 mount")
    parser.add_argument("--config", default=str(common.default_config_path()))
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    cfg = common.load_config(args.config)
    out_dir = Path(os.path.expanduser(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    logs: List[str] = []

    def log(msg: str) -> None:
        line = f"[P4] {msg}"
        print(line, flush=True)
        logs.append(line)

    app = common.boot_simulation_app(cfg, extensions=())
    exit_code = 0
    try:
        import omni.replicator.core as rep
        from pxr import Gf, Usd, UsdGeom

        root = common.get_assets_root()
        stage = common.build_base_stage(cfg)

        # Load STATIC Go2 (default standing joint pose; no policy, no physics stepping)
        go2_url = f"{root}/{cfg['assets']['go2_isaaclab']}"
        go2_prim = stage.DefinePrim("/World/Go2", "Xform")
        go2_prim.GetReferences().AddReference(go2_url)
        common.wait_stage_loaded(app, min_updates=20, max_updates=1200)

        # Position static Go2 at nominal standing base height (0.34 m above floor;
        # note: go2.usd has xformOp:orient so set xformOp:translate directly rather than XformCommonAPI).
        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        go2_rng = bbox_cache.ComputeWorldBound(go2_prim).ComputeAlignedRange()
        go2_min_z = float(go2_rng.GetMin()[2]) if not go2_rng.IsEmpty() else -0.45
        go2_max_z = float(go2_rng.GetMax()[2]) if not go2_rng.IsEmpty() else 0.09
        standing_base_z = 0.34
        t_attr = go2_prim.GetAttribute("xformOp:translate")
        if t_attr and t_attr.IsValid():
            t_attr.Set(Gf.Vec3d(0.0, 0.0, standing_base_z))
        else:
            UsdGeom.Xformable(go2_prim).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, standing_base_z))
        for _ in range(5):
            app.update()

        base_prim = _find_go2_base_prim(go2_prim)
        base_xf = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(base_prim)
        base_pos = base_xf.ExtractTranslation()
        log(
            f"Go2 loaded ({go2_url}), raw_z=[{go2_min_z:.4f}, {go2_max_z:.4f}], "
            f"standing_base_z={standing_base_z:.4f} m, base={base_prim.GetPath()} at "
            f"({base_pos[0]:.4f}, {base_pos[1]:.4f}, {base_pos[2]:.4f})"
        )
        common.add_semantic_label(go2_prim, "go2")

        # Mount camera as child of Go2 base at x +0.23 m, world height 0.43 m, pitch +9.67 deg up, roll 0
        cam_cfg = cfg["camera"]
        cam_local_z = float(cam_cfg["height_above_floor_m"]) - float(base_pos[2])
        cam_path = f"{base_prim.GetPath().pathString}/D435i"
        _, usd_cam_params = common.create_d435i_camera(
            stage,
            cam_path,
            cam_cfg,
            position_local=(float(cam_cfg["mount_x_m"]), float(cam_cfg.get("mount_y_m", 0.0)), cam_local_z),
            pitch_up_deg=float(cam_cfg["pitch_up_deg"]),
            roll_deg=float(cam_cfg.get("roll_deg", 0.0)),
        )
        log(
            f"Camera {cam_path}: f={usd_cam_params['focal_length_mm']:.4f} mm, "
            f"HA={usd_cam_params['horizontal_aperture_mm']:.4f}, "
            f"VA={usd_cam_params['vertical_aperture_mm']:.4f}, "
            f"h_off={usd_cam_params['horizontal_aperture_offset_mm']:.5f}, "
            f"v_off={usd_cam_params['vertical_aperture_offset_mm']:.5f}, "
            f"sq_px_res={usd_cam_params['square_pixel_max_corner_err_px']:.4f} px"
        )

        # Place 0.2 m calibration box at (2.0, 0.3, 0.5) m
        p4_cfg = cfg["p4"]
        bs = float(p4_cfg["box_size_m"])
        bx, by, bz = [float(v) for v in p4_cfg["box_center_world"]]
        box_prim = common._create_box_mesh(
            stage,
            "/World/CalibBox",
            bx - 0.5 * bs,
            bx + 0.5 * bs,
            by - 0.5 * bs,
            by + 0.5 * bs,
            bz - 0.5 * bs,
            bz + 0.5 * bs,
            display_color=(0.15, 0.70, 0.25),
            collider=False,
        )
        common.add_semantic_label(box_prim, "calib_box")

        for _ in range(10):
            app.update()

        W, H = int(cam_cfg["width"]), int(cam_cfg["height"])
        rp = rep.create.render_product(cam_path, (W, H))
        ann_rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        ann_dep = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        ann_seg = rep.AnnotatorRegistry.get_annotator(
            "instance_segmentation", init_params={"colorize": False}
        )
        ann_cam = rep.AnnotatorRegistry.get_annotator("camera_params")
        for ann in (ann_rgb, ann_dep, ann_seg, ann_cam):
            ann.attach(rp)

        for _ in range(30):
            app.update()
        rep.orchestrator.step()

        rgb = np.asarray(ann_rgb.get_data())[..., :3].astype(np.uint8)
        dep = np.asarray(ann_dep.get_data()).astype(np.float32)
        seg_img, id_map = common.parse_instance_segmentation(ann_seg.get_data())
        cam_params_raw = ann_cam.get_data()

        # Save outputs
        rgb_png = common.save_png(rgb, out_dir / "p4_rgb.png")
        np.save(out_dir / "p4_depth.npy", dep)
        valid = np.isfinite(dep) & (dep > 0.0) & (dep < float(cam_cfg["clip_far_m"]))
        from PIL import Image

        dmm = np.where(valid, np.clip(dep * 1000.0, 0, 65535), 0).astype(np.uint16)
        Image.fromarray(dmm).save(str(out_dir / "p4_depth_mm.png"))

        # 1. Camera pose & tilt_angles check
        R_w_usd, R_w_cv, t_w = common.get_camera_world_pose_cv(stage, cam_path)
        u_cam = R_w_cv.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        pitch_deg, roll_deg = common.tilt_angles(u_cam)
        tilt_tol = float(p4_cfg["tilt_tol_deg"])
        tilt_pass = (
            abs(pitch_deg - float(cam_cfg["pitch_up_deg"])) <= tilt_tol
            and abs(roll_deg - float(cam_cfg.get("roll_deg", 0.0))) <= tilt_tol
        )
        log(
            f"Camera world pos=({t_w[0]:.4f}, {t_w[1]:.4f}, {t_w[2]:.4f}), "
            f"tilt=(pitch={pitch_deg:.4f} deg, roll={roll_deg:.4f} deg), pass={tilt_pass}"
        )

        # 2. camera_params projection vs target intrinsics K
        K = common.intrinsics_matrix(cam_cfg)
        proj_check: Dict[str, Any] = {"available": False, "pass": False}
        if isinstance(cam_params_raw, dict) and "cameraProjection" in cam_params_raw:
            proj_mat = np.asarray(cam_params_raw["cameraProjection"], dtype=np.float64)
            cmp = common.compare_projection_matrix_to_K(proj_mat, K, W, H, row_major_usd=True)
            proj_check = {
                "available": True,
                "max_err_px": cmp["max_err_px"],
                "pass": bool(cmp["max_err_px"] < float(p4_cfg["intrinsics_max_px_err"])),
                "points": cmp["points"],
                "camera_aperture_reported": list(cam_params_raw.get("cameraAperture", [])),
                "camera_aperture_offset_reported": list(
                    cam_params_raw.get("cameraApertureOffset", [])
                ),
                "camera_focal_length_reported": float(cam_params_raw.get("cameraFocalLength", 0.0)),
            }
            log(f"camera_params projection max_err={cmp['max_err_px']:.5f} px, pass={proj_check['pass']}")
        else:
            log("WARNING: camera_params did not return cameraProjection")

        # 3. Depth checks (folded from render_test.py; with +9.67 deg pitch up on an open sky stage,
        # ~30% of pixels see floor/box while sky is inf)
        bot_d = float(dep[H - 5, W // 2])
        depth_stats = {
            "shape": list(dep.shape),
            "valid_fraction": float(valid.mean()),
            "min_m": float(dep[valid].min()) if valid.any() else None,
            "median_m": float(np.median(dep[valid])) if valid.any() else None,
            "max_m": float(dep[valid].max()) if valid.any() else None,
            "center_pixel_m": float(dep[H // 2, W // 2]),
            "bottom_center_floor_m": bot_d,
            "valid_pass": bool(valid.mean() > 0.20 and math.isfinite(bot_d) and 0.5 < bot_d < 10.0),
        }
        log(
            f"Depth valid={depth_stats['valid_fraction']*100:.1f}%, "
            f"center={depth_stats['center_pixel_m']:.3f} m, "
            f"bottom_center={depth_stats['bottom_center_floor_m']:.3f} m"
        )

        # 4. Instance segmentation -> prim mapping & Go2 self-occlusion
        go2_ids = [k for k, v in id_map.items() if "/World/Go2" in v or v.lower() == "go2"]
        box_ids = [k for k, v in id_map.items() if "CalibBox" in v or "calib_box" in v.lower()]
        go2_mask = np.isin(seg_img, go2_ids) if go2_ids else np.zeros((H, W), dtype=bool)
        box_mask = np.isin(seg_img, box_ids) if box_ids else np.zeros((H, W), dtype=bool)
        go2_occ_frac = float(go2_mask.mean())
        log(
            f"Instance seg: {len(id_map)} ids, go2_ids={go2_ids} "
            f"(self_occlusion={go2_occ_frac*100:.3f}%), box_ids={box_ids} "
            f"(box_pixels={int(box_mask.sum())})"
        )

        # 5. Box visible front (-x) face centre back-projection check (< 1 cm)
        gt_front_face = np.array([bx - 0.5 * bs, by, bz], dtype=np.float64)
        uv_gt, z_gt = common.project_points_cv(gt_front_face[None, :], K, R_w_cv, t_w)
        u_pred, v_pred = float(uv_gt[0, 0]), float(uv_gt[0, 1])

        box_check: Dict[str, Any] = {
            "gt_front_face_world_m": gt_front_face.tolist(),
            "projected_uv_px": [u_pred, v_pred],
            "projected_depth_m": float(z_gt[0]),
            "box_mask_pixels": int(box_mask.sum()),
            "pass": False,
        }

        # Method A (mask-driven, non-circular): back-project box mask pixels, isolate -x front face
        if box_mask.any():
            vs, us = np.nonzero(box_mask & valid)
            if len(us) > 0:
                ds = dep[vs, us].astype(np.float64)
                # Back-project with pixel-centre (+0.5) and raw integer (u, v) to log both
                xs_c = (us + 0.5 - K[0, 2]) * ds / K[0, 0]
                ys_c = (vs + 0.5 - K[1, 2]) * ds / K[1, 1]
                pts_w_all = (np.column_stack([xs_c, ys_c, ds]) @ R_w_cv.T) + t_w

                x_p5 = float(np.percentile(pts_w_all[:, 0], 5))
                front_sel = np.abs(pts_w_all[:, 0] - x_p5) <= 0.015
                u_face = float(np.mean(us[front_sel]))
                v_face = float(np.mean(vs[front_sel]))
                d_face = float(dep[int(round(v_face)), int(round(u_face))])
                p_back_center = common.backproject_pixel_cv(
                    u_face + 0.5, v_face + 0.5, d_face, K, R_w_cv, t_w
                )
                p_back_int = common.backproject_pixel_cv(
                    u_face, v_face, d_face, K, R_w_cv, t_w
                )
                err_center = float(np.linalg.norm(p_back_center - gt_front_face))
                err_int = float(np.linalg.norm(p_back_int - gt_front_face))
                p_3d_centroid = np.mean(pts_w_all[front_sel], axis=0)
                err_3d_centroid = float(np.linalg.norm(p_3d_centroid - gt_front_face))

                # Also sample directly at projected (u_pred, v_pred)
                ui, vi = int(round(u_pred)), int(round(v_pred))
                err_at_proj: Optional[float] = None
                if 0 <= ui < W and 0 <= vi < H and valid[vi, ui]:
                    p_at_proj = common.backproject_pixel_cv(
                        float(ui) + 0.5, float(vi) + 0.5, float(dep[vi, ui]), K, R_w_cv, t_w
                    )
                    err_at_proj = float(np.linalg.norm(p_at_proj - gt_front_face))

                box_check.update(
                    {
                        "front_face_pixels": int(np.sum(front_sel)),
                        "face_centroid_uv_px": [u_face, v_face],
                        "face_centroid_depth_m": d_face,
                        "backproj_world_m_plus05": p_back_center.tolist(),
                        "backproj_world_m_raw": p_back_int.tolist(),
                        "err_3d_m_plus05": err_center,
                        "err_3d_m_raw": err_int,
                        "err_3d_m_face_cloud_mean": err_3d_centroid,
                        "err_3d_m_at_projected_uv": err_at_proj,
                        "pass": bool(min(err_center, err_int) < float(p4_cfg["backproj_max_m"])),
                    }
                )
                log(
                    f"Box back-proj error: +0.5={err_center*100:.3f} cm, "
                    f"raw={err_int*100:.3f} cm, cloud={err_3d_centroid*100:.3f} cm, "
                    f"pass={box_check['pass']}"
                )

        # Save a compact instance-seg visualisation PNG
        seg_vis = np.zeros((H, W, 3), dtype=np.uint8)
        for idx_id in np.unique(seg_img):
            if idx_id == 0:
                continue
            m = seg_img == idx_id
            rng_c = np.random.RandomState(int(idx_id) * 97 + 13)
            seg_vis[m] = rng_c.randint(40, 240, size=3, dtype=np.uint8)
        seg_png = common.save_png(seg_vis, out_dir / "p4_seg_vis.png")

        all_pass = bool(
            proj_check["pass"]
            and depth_stats["valid_pass"]
            and len(id_map) > 0
            and box_check["pass"]
            and tilt_pass
        )
        common.write_probe_json(
            out_dir / "p4_camera.json",
            "P4",
            {
                "pass": all_pass,
                "go2_url": go2_url,
                "go2_base_prim": base_prim.GetPath().pathString,
                "camera_prim": cam_path,
                "camera_world_pos_m": t_w.tolist(),
                "R_w_usd": R_w_usd.tolist(),
                "R_w_cv": R_w_cv.tolist(),
                "usd_camera_params": usd_cam_params,
                "projection_check": proj_check,
                "depth_stats": depth_stats,
                "instance_seg_id_map": {str(k): v for k, v in id_map.items()},
                "go2_self_occlusion_fraction": go2_occ_frac,
                "go2_self_occlusion_pixels": int(go2_mask.sum()),
                "tilt_check": {
                    "pitch_deg": pitch_deg,
                    "roll_deg": roll_deg,
                    "target_pitch_deg": float(cam_cfg["pitch_up_deg"]),
                    "target_roll_deg": float(cam_cfg.get("roll_deg", 0.0)),
                    "tol_deg": tilt_tol,
                    "pass": tilt_pass,
                },
                "box_backproj_check": box_check,
                "artifacts": {
                    "rgb_png": str(rgb_png),
                    "depth_mm_png": str(out_dir / "p4_depth_mm.png"),
                    "depth_npy": str(out_dir / "p4_depth.npy"),
                    "seg_vis_png": str(seg_png),
                },
            },
            log_tail=logs[-50:],
        )
        log(f"DONE pass={all_pass}")
    except Exception as exc:
        log(f"FATAL: {exc}\n{traceback.format_exc()}")
        common.write_probe_json(
            out_dir / "p4_camera.json",
            "P4",
            {"pass": False, "error": str(exc)},
            log_tail=logs[-50:],
        )
        exit_code = 1
    finally:
        app.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
