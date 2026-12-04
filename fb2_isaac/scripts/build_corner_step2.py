"""Step 2 runner: build `corner` indoor USD(s), export b1b2 footprints, run GT depth sweep -> 3 cm PLY,
and render 10 novel held-out views + top-down / UV-check visuals in Isaac Sim 6.2.

Usage (on Isaac Sim host, headless GPU 0):
  OMNI_KIT_ACCEPT_EULA=YES python fb2_isaac/scripts/build_corner_step2.py \
    --config fb2_isaac/configs/corner_indoor.yaml \
    --fb2-assets-dir ~/data/fb2_assets/scenes \
    --out-dir ~/output/fb2_step2_corner \
    --props both --env indoor --bake-navmesh
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fb2_isaac.core.frames import (  # noqa: E402
    CORNER_ORIGIN,
    SceneOriginTransform,
    camera_rot_w_cv,
    camera_rot_w_usd,
    rot_matrix_to_quat_wxyz,
)
from fb2_isaac.core.static_map import (  # noqa: E402
    VoxelStaticMapAccumulator,
    generate_corner_sweep_poses,
    write_gaussian_ply,
)
from fb2_isaac.scenes.corner_builder import (  # noqa: E402
    build_corner_stage,
    compute_props_footprint_and_gridmap,
    compute_wall_boxes_isaac,
    count_wall_roi_encroachment,
    export_b1b2_gridmap_and_footprint,
    load_corner_assets,
    parse_props_from_cfg,
    verify_stage_uvs_and_aabbs,
)


def _camera_aperture_params(cam_cfg: Dict[str, Any]) -> Dict[str, float]:
    """Compute USD pinhole aperture parameters matching K=(fx, fy, cx, cy) at (width, height)."""
    w = float(cam_cfg["width"])
    h = float(cam_cfg["height"])
    fx = float(cam_cfg["fx"])
    fy = float(cam_cfg["fy"])
    cx = float(cam_cfg["cx"])
    cy = float(cam_cfg["cy"])
    # Choose horizontal aperture = 20.955 mm (standard) and derive focal length & vertical aperture.
    horiz_ap = 20.955
    focal_mm = horiz_ap * fx / w
    vert_ap = focal_mm * h / fy
    # Principal point offset in mm (USD positive +X right, +Y up; image +u right, +v down)
    horiz_off = -(cx - 0.5 * w) * (horiz_ap / w)
    vert_off = (cy - 0.5 * h) * (vert_ap / h)
    return {
        "focal_length_mm": focal_mm,
        "horizontal_aperture_mm": horiz_ap,
        "vertical_aperture_mm": vert_ap,
        "horizontal_aperture_offset_mm": horiz_off,
        "vertical_aperture_offset_mm": vert_off,
    }


def _create_camera_prim(stage: Any, prim_path: str, cam_cfg: Dict[str, Any]) -> Any:
    from pxr import Gf, Sdf, UsdGeom

    p = _camera_aperture_params(cam_cfg)
    cam = UsdGeom.Camera.Define(stage, Sdf.Path(prim_path))
    cam.GetFocalLengthAttr().Set(p["focal_length_mm"])
    cam.GetHorizontalApertureAttr().Set(p["horizontal_aperture_mm"])
    cam.GetVerticalApertureAttr().Set(p["vertical_aperture_mm"])
    cam.GetHorizontalApertureOffsetAttr().Set(p["horizontal_aperture_offset_mm"])
    cam.GetVerticalApertureOffsetAttr().Set(p["vertical_aperture_offset_mm"])
    cam.GetClippingRangeAttr().Set(
        Gf.Vec2f(float(cam_cfg.get("clip_near_m", 0.05)), float(cam_cfg.get("clip_far_m", 100.0)))
    )
    xform = UsdGeom.Xformable(cam.GetPrim())
    xform.ClearXformOpOrder()
    xform.AddTranslateOp()
    xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    return cam.GetPrim()


def _set_camera_pose(prim: Any, pos: Sequence[float], R_w_usd: np.ndarray) -> None:
    from pxr import Gf, UsdGeom

    w, x, y, z = rot_matrix_to_quat_wxyz(R_w_usd)
    ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
    ops[0].Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
    ops[1].Set(Gf.Quatd(w, Gf.Vec3d(x, y, z)))


def _save_png(path: Path, rgb_u8: np.ndarray) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb_u8[..., :3], dtype=np.uint8)).save(str(path))


def _render_topdown_png(
    stage: Any,
    out_path: Path,
    bounds_isaac: Sequence[float],
    rep_mod: Any,
    log: Any,
) -> None:
    """Render an orthographic top-down view with the ceiling temporarily hidden."""
    from pxr import Gf, Sdf, UsdGeom

    min_x, max_x, min_y, max_y = [float(v) for v in bounds_isaac]
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    span_x = (max_x - min_x) + 1.0
    span_y = (max_y - min_y) + 1.0

    ceil_prim = stage.GetPrimAtPath("/World/Ceiling")
    ceil_img = UsdGeom.Imageable(ceil_prim)
    ceil_img.MakeInvisible()

    cam_path = "/World/TopDownCamera"
    cam = UsdGeom.Camera.Define(stage, Sdf.Path(cam_path))
    cam.GetProjectionAttr().Set(UsdGeom.Tokens.orthographic)
    # In USD orthographic camera, aperture is in tenths of scene units (mm vs cm; Isaac Sim uses 10x metres = decimetres).
    # Set horizontalAperture = span_x * 10.0 so full corridor fits cleanly at 1600x1000.
    aspect = 1600.0 / 1000.0
    w_span = max(span_x, span_y * aspect)
    h_span = w_span / aspect
    cam.GetHorizontalApertureAttr().Set(float(w_span * 10.0))
    cam.GetVerticalApertureAttr().Set(float(h_span * 10.0))
    cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.1, 100.0))
    xf = UsdGeom.Xformable(cam.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(cx, cy, 30.0))
    # Default USD camera looks along -Z with +Y up and +X right -> identity orientation is exact top-down (+X right, +Y up)!

    rp = rep_mod.create.render_product(cam_path, (1600, 1000))
    rgb_ann = rep_mod.AnnotatorRegistry.get_annotator("rgb")
    rgb_ann.attach([rp])
    for _ in range(4):
        rep_mod.orchestrator.step(rt_subframes=4)
    rgb = np.asarray(rgb_ann.get_data())
    _save_png(out_path, rgb)
    rgb_ann.detach([rp])
    rp.destroy()
    stage.RemovePrim(cam_path)
    ceil_img.MakeVisible()
    log(f"[step2] saved top-down render -> {out_path}")


def _try_bake_navmesh(log: Any) -> Dict[str, Any]:
    """Optional non-blocking navmesh bake diagnostic for Step 3 readiness."""
    t0 = time.perf_counter()
    try:
        import omni.anim.navigation.core as nav
        import omni.kit.app

        inav = nav.acquire_interface()
        inav.start_navmesh_baking()
        app = omni.kit.app.get_app()
        t_lim = time.perf_counter() + 60.0
        while inav.is_navmesh_baking() and time.perf_counter() < t_lim:
            app.update()
        dt = time.perf_counter() - t0
        ok = bool(inav.get_navmesh() is not None)
        log(f"[step2] navmesh bake diagnostic: ok={ok} in {dt:.2f} s")
        return {"attempted": True, "ok": ok, "wall_s": round(dt, 2)}
    except Exception as exc:
        dt = time.perf_counter() - t0
        log(f"[step2] navmesh bake diagnostic skipped/failed ({dt:.2f} s): {exc}")
        return {"attempted": True, "ok": False, "wall_s": round(dt, 2), "error": str(exc)}


def run_one_mode(
    cfg: Dict[str, Any],
    fb2_assets_dir: Path,
    out_dir: Path,
    props_mode: str,
    env_mode: str,
    root_url: str,
    bake_navmesh: bool,
    rep_mod: Any,
    log: Any,
) -> Dict[str, Any]:
    import omni.usd

    t_start = time.perf_counter()
    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()

    sc = cfg["scene"]
    origin = SceneOriginTransform(
        origin_x_carla=float(sc["origin_x_carla"]),
        origin_y_carla=float(sc["origin_y_carla"]),
        y_flip=int(sc["y_flip"]),
    )
    assets = load_corner_assets(fb2_assets_dir)
    wall_boxes, _, _ = compute_wall_boxes_isaac(
        assets, origin=origin, wall_height_m=float(sc["wall_height_m"]), wall_buffer_cells=int(sc.get("wall_buffer_cells", 1))
    )
    wall_encroach = count_wall_roi_encroachment(wall_boxes, assets, origin=origin)

    build_info = build_corner_stage(
        stage, cfg, fb2_assets_dir, props=props_mode, env=env_mode, root_url=root_url, log=log
    )

    footprint_json = None
    if props_mode == "b1b2":
        props_specs = parse_props_from_cfg(cfg)
        npz_dict, footprint_json = compute_props_footprint_and_gridmap(
            assets, props_specs, origin=origin, wall_boxes=wall_boxes
        )
        npz_path, json_path = export_b1b2_gridmap_and_footprint(out_dir, npz_dict, footprint_json)
        log(f"[step2] exported {npz_path} and {json_path}")

    uv_aabb = verify_stage_uvs_and_aabbs(stage, props_footprint=footprint_json)
    log(
        f"[step2] ({props_mode}) meshes={uv_aabb['mesh_total']} uv={uv_aabb['mesh_with_uv']} "
        f"normals={uv_aabb['mesh_with_normals']} aabb_max_err={uv_aabb['aabb_max_err_m']:.6f} m "
        f"wall_encroach={wall_encroach}"
    )

    usd_path = out_dir / f"corner_indoor_{props_mode}.usd"
    stage.GetRootLayer().Export(str(usd_path))
    log(f"[step2] saved USD -> {usd_path}")

    # Top-down visual (ceiling temporarily hidden)
    _render_topdown_png(stage, out_dir / f"topdown_{props_mode}.png", build_info["floor_bounds_isaac"], rep_mod, log)

    # Set up D435i camera + annotators
    cam_cfg = cfg["camera"]
    W, H = int(cam_cfg["width"]), int(cam_cfg["height"])
    K = np.array(
        [
            [float(cam_cfg["fx"]), 0.0, float(cam_cfg["cx"])],
            [0.0, float(cam_cfg["fy"]), float(cam_cfg["cy"])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    cam_prim = _create_camera_prim(stage, "/World/SweepCamera", cam_cfg)
    rp = rep_mod.create.render_product("/World/SweepCamera", (W, H))
    rgb_ann = rep_mod.AnnotatorRegistry.get_annotator("rgb")
    depth_ann = rep_mod.AnnotatorRegistry.get_annotator("distance_to_image_plane")
    rgb_ann.attach([rp])
    depth_ann.attach([rp])

    # Warm up renderer / MDL texture streaming
    p0_R = camera_rot_w_usd(0.0, math.radians(float(cam_cfg["pitch_up_deg"])), 0.0)
    _set_camera_pose(cam_prim, [-12.0, 8.5, float(cam_cfg["height_m"])], p0_R)
    for _ in range(8):
        rep_mod.orchestrator.step(rt_subframes=4)

    # 1. Depth sweep -> 3 cm voxel PLY
    sm_cfg = cfg["static_map"]
    sweep_poses = generate_corner_sweep_poses(cfg, props_mode=props_mode)
    acc = VoxelStaticMapAccumulator(voxel_size_m=float(sm_cfg["voxel_size_m"]))
    t_sweep0 = time.perf_counter()
    for i, sp in enumerate(sweep_poses):
        yaw_rad = math.radians(sp["yaw_deg"])
        pitch_rad = math.radians(sp["pitch_up_deg"])
        roll_rad = math.radians(sp["roll_deg"])
        R_usd = camera_rot_w_usd(yaw_rad, pitch_rad, roll_rad)
        R_cv = camera_rot_w_cv(yaw_rad, pitch_rad, roll_rad)
        pc = np.array([sp["x"], sp["y"], sp["z"]], dtype=np.float64)
        _set_camera_pose(cam_prim, pc, R_usd)
        rep_mod.orchestrator.step(rt_subframes=2)
        rgb = np.asarray(rgb_ann.get_data())
        depth = np.asarray(depth_ann.get_data(), dtype=np.float32)
        acc.add_frame(
            rgb,
            depth,
            R_cv,
            pc,
            K,
            d_min=float(sm_cfg["depth_min_m"]),
            d_max=float(sm_cfg["depth_max_m"]),
        )
        if (i + 1) % 40 == 0 or (i + 1) == len(sweep_poses):
            log(f"[step2] ({props_mode}) sweep {i+1}/{len(sweep_poses)} frames, pts_added={acc.points_added}")
    t_sweep = time.perf_counter() - t_sweep0

    xyz, rgb_f32 = acc.finalize()
    ply_path = out_dir / f"corner_indoor_{props_mode}_3cm.ply"
    write_gaussian_ply(
        ply_path,
        xyz,
        rgb_f32,
        opacity_logit=float(sm_cfg["opacity_logit"]),
        scale_m=float(sm_cfg["scale_m"]),
    )
    log(
        f"[step2] ({props_mode}) wrote {ply_path} ({len(xyz)} voxels, "
        f"{ply_path.stat().st_size / (1024*1024):.1f} MB) in {t_sweep:.1f} s"
    )

    # 2. Render 10 novel held-out views (S2 void-pixel check + S4 exposure + S6/S7/S8 inputs)
    nv_dir = out_dir / "novel_views" / props_mode
    (nv_dir / "rgb").mkdir(parents=True, exist_ok=True)
    (nv_dir / "depth_f32").mkdir(parents=True, exist_ok=True)

    novel_records: List[Dict[str, Any]] = []
    pitch_rad = math.radians(float(cam_cfg["pitch_up_deg"]))
    roll_rad = math.radians(float(cam_cfg.get("roll_deg", 0.0)))
    z_cam = float(cam_cfg["height_m"])

    for idx, vp in enumerate(cfg["novel_eval"]["viewpoints"]):
        name = str(vp["name"])
        yaw_rad = math.radians(float(vp["yaw_deg"]))
        R_usd = camera_rot_w_usd(yaw_rad, pitch_rad, roll_rad)
        R_cv = camera_rot_w_cv(yaw_rad, pitch_rad, roll_rad)
        pc = np.array([float(vp["x"]), float(vp["y"]), z_cam], dtype=np.float64)
        _set_camera_pose(cam_prim, pc, R_usd)
        rep_mod.orchestrator.step(rt_subframes=4)
        rgb = np.asarray(rgb_ann.get_data())[..., :3].copy()
        depth = np.asarray(depth_ann.get_data(), dtype=np.float32).copy()

        rgb_file = nv_dir / "rgb" / f"{idx:02d}_{name}.png"
        dep_file = nv_dir / "depth_f32" / f"{idx:02d}_{name}.npy"
        _save_png(rgb_file, rgb)
        np.save(str(dep_file), depth)

        # S2: every pixel hits geometry (finite > 0 and < clip_far * 0.99), independent of [0.25, 8.0] m map clipping
        clip_far = float(cam_cfg.get("clip_far_m", 100.0))
        hit_mask = np.isfinite(depth) & (depth > 0.0) & (depth < clip_far * 0.99)
        void_pixels = int((~hit_mask).sum())

        # S4: luminance and saturation/black share (excluding ceiling light emitters: z_hit > 3.40 m)
        pts_all = None
        rgb_01 = rgb.astype(np.float32) / 255.0
        lum = (0.2126 * rgb_01[..., 0] + 0.7152 * rgb_01[..., 1] + 0.0722 * rgb_01[..., 2]) * 255.0
        # Identify ceiling light pixels via world z > 3.40 m so light emitters are excluded per S4
        vv, uu = np.mgrid[0:H, 0:W]
        z_d = np.where(hit_mask, depth, 0.0).astype(np.float64)
        xc = (uu - K[0, 2]) * z_d / K[0, 0]
        yc = (vv - K[1, 2]) * z_d / K[1, 1]
        zw = R_cv[2, 0] * xc + R_cv[2, 1] * yc + R_cv[2, 2] * z_d + pc[2]
        non_emitter = hit_mask & (zw <= 3.40)
        sat_or_black = (rgb_01.max(axis=-1) > 0.97) | (rgb_01.max(axis=-1) < 0.03)
        sat_black_frac = float(sat_or_black[non_emitter].mean()) if non_emitter.any() else 1.0
        mean_lum = float(lum[non_emitter].mean()) if non_emitter.any() else 0.0

        novel_records.append(
            {
                "index": idx,
                "name": name,
                "pc": pc.tolist(),
                "yaw_deg": float(vp["yaw_deg"]),
                "pitch_up_deg": float(cam_cfg["pitch_up_deg"]),
                "roll_deg": float(cam_cfg.get("roll_deg", 0.0)),
                "R_w_cv": R_cv.tolist(),
                "K": K.tolist(),
                "rgb_rel": f"rgb/{idx:02d}_{name}.png",
                "depth_rel": f"depth_f32/{idx:02d}_{name}.npy",
                "void_pixels": void_pixels,
                "hit_frac": float(hit_mask.mean()),
                "depth_min_m": float(depth[hit_mask].min()) if hit_mask.any() else float("nan"),
                "depth_max_m": float(depth[hit_mask].max()) if hit_mask.any() else float("nan"),
                "mean_luminance_255": mean_lum,
                "sat_or_black_frac": sat_black_frac,
            }
        )

    with open(nv_dir / "poses.json", "w", encoding="utf-8") as f:
        json.dump({"props_mode": props_mode, "width": W, "height": H, "views": novel_records}, f, indent=2)

    # 3. Close-up UV check render (for b1b2, looking at floor + wall + pillar_h_mid at ~2.2 m)
    if props_mode == "b1b2":
        uv_pc = np.array([-0.1, 8.2, 0.85], dtype=np.float64)
        uv_R = camera_rot_w_usd(math.radians(-10.0), math.radians(-5.0), 0.0)
        _set_camera_pose(cam_prim, uv_pc, uv_R)
        rep_mod.orchestrator.step(rt_subframes=6)
        _save_png(out_dir / "uv_check.png", np.asarray(rgb_ann.get_data()))
        log(f"[step2] saved UV close-up -> {out_dir / 'uv_check.png'}")

    rgb_ann.detach([rp])
    depth_ann.detach([rp])
    rp.destroy()

    nav_diag = _try_bake_navmesh(log) if bake_navmesh else {"attempted": False}
    wall_total = time.perf_counter() - t_start

    summary = {
        "props_mode": props_mode,
        "env_mode": env_mode,
        "usd_path": str(usd_path),
        "ply_path": str(ply_path),
        "num_voxels": int(len(xyz)),
        "num_sweep_poses": len(sweep_poses),
        "sweep_wall_s": round(t_sweep, 2),
        "total_wall_s": round(wall_total, 2),
        "wall_roi_encroachment": wall_encroach,
        "build_info": build_info,
        "uv_aabb_check": uv_aabb,
        "novel_void_pixels_total": sum(r["void_pixels"] for r in novel_records),
        "novel_mean_luminance_range": [
            min(r["mean_luminance_255"] for r in novel_records),
            max(r["mean_luminance_255"] for r in novel_records),
        ],
        "novel_sat_or_black_max_frac": max(r["sat_or_black_frac"] for r in novel_records),
        "navmesh_diag": nav_diag,
    }
    if footprint_json is not None:
        summary["props_summary"] = footprint_json["summary"]
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build FB2 corner indoor scene and GT static maps.")
    parser.add_argument("--config", required=True, help="Path to corner_indoor.yaml")
    parser.add_argument("--fb2-assets-dir", required=True, help="Path to Follow-Bench 2.0 assets/scenes dir")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--env", default="indoor", choices=["indoor"])
    parser.add_argument("--props", default="none", choices=["none", "b1b2", "both"])
    parser.add_argument("--bake-navmesh", action="store_true", help="Run optional navmesh bake diagnostic")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    fb2_dir = Path(args.fb2_assets_dir).expanduser().resolve()

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False, "active_gpu": 0})
    try:
        import omni.replicator.core as rep
        from isaacsim.storage.native import get_assets_root_path

        root_url = get_assets_root_path() or ""
        print(f"[step2] Isaac Sim assets root: {root_url}", flush=True)

        modes = ["none", "b1b2"] if args.props == "both" else [args.props]
        results: Dict[str, Any] = {}
        for m in modes:
            print(f"\n[step2] ===== Running props={m} =====", flush=True)
            results[m] = run_one_mode(
                cfg=cfg,
                fb2_assets_dir=fb2_dir,
                out_dir=out_dir,
                props_mode=m,
                env_mode=args.env,
                root_url=root_url,
                bake_navmesh=bool(args.bake_navmesh),
                rep_mod=rep,
                log=lambda s: print(s, flush=True),
            )

        summary_path = out_dir / "step2_sim_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"[step2] wrote summary -> {summary_path}", flush=True)
    finally:
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
