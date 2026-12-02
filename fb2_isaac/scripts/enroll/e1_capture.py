#!/usr/bin/env python3
"""Step 1: enrollment capture of one simulated character (static A-pose, 360 deg root turn, static low RGB-D camera).

Writes one TUM-format RGB-D sequence (DESIGN.md section 4.4) and, separately, an evaluation-only folder eval_gt/:

  <out>/<seq>/rgb/<row>.png  depth/<row>.png (uint16 mm)  rgb.txt  depth.txt  frames.txt  groundtruth.txt  config.yaml
  <out>/<seq>/skip_frames.txt (empty)
  <out>/<seq>/eval_gt/semantic_ids/id<K>/<row>.png   exact mask of the person (semantic_segmentation)
  <out>/<seq>/eval_gt/skeleton_gt/<row>.json         22 SMPL-X-named joints (camera + world frame), root pose
  <out>/<seq>/eval_gt/skeleton_gt.npz                the same for all rows
  <out>/<seq>/eval_gt/persons_gt.csv  owner.json  camera_gt.json  body_gt.json  mesh_gt.npz
  <out>/<seq>/eval_gt/e1_report.json                 settings, whole-body / depth / pairing checks

Every image, depth and mask of a row is read after ONE rep.orchestrator.step(), which waits for the render. The pairing
with the pose of the same row is verified in two ways:
  1. paircheck: 40 deg yaw jumps; joints-in-mask with the current and the previous pose, and rgb / depth / mask compared
     with settled renders of the current and of the previous yaw;
  2. on the capture itself (0.4 deg per frame): share of the skinned mesh vertices that project into the mask, with the
     pose of the row shifted by -2 .. +2 rows.

Run on the Isaac Sim 6.2 host:
    OMNI_KIT_ACCEPT_EULA=YES python fb2_isaac/scripts/enroll/e1_capture.py --out-dir ~/output/isaac_e1 --seq isaac_e1_enroll
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "probe_step0"))
import common  # noqa: E402
import p6_enrollment as p6  # noqa: E402


def build_room(cfg: Dict[str, Any]) -> Any:
    """Matte floor + matte back wall + uniform dome light (no other light)."""
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.DefinePrim("/World", "Xform")
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    st = cfg["stage"]

    def matte(name: str, albedo: Any) -> Any:
        mat = UsdShade.Material.Define(stage, Sdf.Path(f"/World/Materials/{name}"))
        sh = UsdShade.Shader.Define(stage, Sdf.Path(f"/World/Materials/{name}/Shader"))
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(v) for v in albedo]))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        sh.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.0)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        return mat

    floor = common._create_floor_mesh(
        stage, "/World/Floor", st["floor_min_xy"], st["floor_max_xy"], float(st["floor_z"]), float(st["floor_cell_m"])
    )
    w = st["wall"]
    wall = common._create_box_mesh(
        stage, "/World/Wall", w["x_min"], w["x_max"], w["y_min"], w["y_max"], w["z_min"], w["z_max"]
    )
    for prim, name, albedo in ((floor, "Floor", st["floor_albedo"]), (wall, "Wall", st["wall_albedo"])):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(matte(name, albedo))
        UsdGeom.Mesh(prim).CreateSubdivisionSchemeAttr("none")
    dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/DomeLight"))
    dome.CreateIntensityAttr(float(st["dome_intensity"]))
    return stage


def skinned_world_meshes(stage: Any, skelroot: Any) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Posed (skinned) world vertices and triangle indices of every skinned mesh under the SkelRoot."""
    from pxr import Usd, UsdGeom, UsdSkel, Vt

    tc = Usd.TimeCode.Default()
    cache = UsdSkel.Cache()
    root = UsdSkel.Root(skelroot)
    cache.Populate(root, Usd.TraverseInstanceProxies())
    xfc = UsdGeom.XformCache(tc)
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for b in cache.ComputeSkelBindings(root, Usd.TraverseInstanceProxies()):
        skel = b.GetSkeleton()
        sq = cache.GetSkelQuery(skel)
        xforms = sq.ComputeSkinningTransforms(tc)
        M = np.array(xfc.GetLocalToWorldTransform(skel.GetPrim()), dtype=np.float64)
        for tq in b.GetSkinningTargets():
            prim = tq.GetPrim()
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            if UsdGeom.Imageable(prim).ComputeVisibility(tc) == UsdGeom.Tokens.invisible:
                continue
            pts = Vt.Vec3fArray(mesh.GetPointsAttr().Get(tc))
            if not tq.ComputeSkinnedPoints(xforms, pts, tc):
                raise RuntimeError(f"ComputeSkinnedPoints failed on {prim.GetPath()}")
            p = np.asarray(pts, dtype=np.float64)
            p = p @ M[:3, :3] + M[3, :3]
            cnt = np.asarray(mesh.GetFaceVertexCountsAttr().Get(tc), dtype=np.int64)
            idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(tc), dtype=np.int64)
            tri: List[np.ndarray] = []
            starts = np.concatenate([[0], np.cumsum(cnt)[:-1]])
            for n in np.unique(cnt):
                s = starts[cnt == n]
                for k in range(1, int(n) - 1):
                    tri.append(np.stack([idx[s], idx[s + k], idx[s + k + 1]], 1))
            out[prim.GetPath().pathString] = (p, np.concatenate(tri) if tri else np.zeros((0, 3), np.int64))
    return out


def yaw_rotate(p: np.ndarray, centre_xy: np.ndarray, dyaw_rad: float) -> np.ndarray:
    """Rotate world points about the vertical axis through centre_xy."""
    c, s = math.cos(dyaw_rad), math.sin(dyaw_rad)
    q = np.array(p, dtype=np.float64)
    x, y = q[:, 0] - centre_xy[0], q[:, 1] - centre_xy[1]
    q[:, 0] = c * x - s * y + centre_xy[0]
    q[:, 1] = s * x + c * y + centre_xy[1]
    return q


def frac_in_mask(p_w: np.ndarray, mask: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray, off: float = 0.0) -> float:
    """Share of the projected points whose pixel (continuous image coordinates, pixel i covers [i, i + 1)) is in the mask."""
    uv, z = common.project_points_cv(p_w, K, R, t)
    H, W = mask.shape
    u = np.floor(uv[:, 0] + off).astype(int)
    v = np.floor(uv[:, 1] + off).astype(int)
    ok = (z > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return float(mask[v[ok], u[ok]].mean()) if ok.any() else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description="Step 1 enrollment capture")
    ap.add_argument("--config", default=str(HERE.parents[1] / "configs" / "e1_capture.yaml"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seq", default="isaac_e1_enroll")
    ap.add_argument("--character", default=None)
    ap.add_argument("--max-frames", type=int, default=0, help="> 0: short test run")
    args = ap.parse_args()

    cfg = common.load_config(args.config)
    seq = Path(os.path.expanduser(args.out_dir)) / args.seq
    if seq.exists():
        raise SystemExit(f"{seq} exists, refusing to overwrite")
    gt = seq / "eval_gt"
    cc = cfg["capture"]
    pid = int(cc["person_id"])
    for d in (seq / "rgb", seq / "depth", gt / "semantic_ids" / f"id{pid}", gt / "skeleton_gt"):
        d.mkdir(parents=True)
    logs: List[str] = []

    def log(msg: str) -> None:
        line = f"[E1] {msg}"
        print(line, flush=True)
        logs.append(line)

    char_name = args.character or str(cfg["assets"]["default_character"])
    app = common.boot_simulation_app(cfg, extensions=common.BEHAVIOR_EXTENSIONS)
    rc = 0
    try:
        import carb.settings
        import cv2
        import omni.replicator.core as rep
        from pxr import Gf, Usd, UsdGeom

        try:
            from isaacsim.core.version import get_version

            isaac_version = [str(v) for v in get_version()]
        except Exception as exc:
            isaac_version = [f"unknown ({exc})"]

        root_url = common.get_assets_root()
        char_url = common.resolve_character_url(root_url, char_name, cfg)
        log(f"character={char_name} ({char_url}), isaac={isaac_version[:2]}")
        stage = build_room(cfg)
        common.wait_stage_loaded(app, min_updates=10)

        char_prim = stage.DefinePrim("/World/EnrollChar", "Xform")
        char_prim.GetPayloads().AddPayload(char_url)
        label = f"person_{pid}"
        common.add_semantic_label(char_prim, label)
        common.wait_stage_loaded(app, min_updates=20, max_updates=1200)
        t_attr = char_prim.GetAttribute("xformOp:translate")
        if not (t_attr and t_attr.IsValid()):
            t_attr = UsdGeom.Xformable(char_prim).AddTranslateOp()
        r_attr = char_prim.GetAttribute("xformOp:rotateXYZ")
        if not (r_attr and r_attr.IsValid()):
            r_attr = UsdGeom.Xformable(char_prim).AddRotateXYZOp()
        cxy = np.array([float(v) for v in cc["character_xy"]])
        t_attr.Set(Gf.Vec3d(float(cxy[0]), float(cxy[1]), float(cfg["stage"]["floor_z"])))

        def set_yaw(deg: float) -> None:
            r_attr.Set(Gf.Vec3f(0.0, 0.0, float(deg)))

        yaw0 = float(cc["start_yaw_deg"])
        set_yaw(yaw0)
        app.update()
        skelroot, skeleton = common.find_skelroot_and_skeleton(char_prim)
        if skelroot is None or skeleton is None:
            raise RuntimeError("no SkelRoot / Skeleton")
        ok_anim, detail = p6._author_apose_animation(stage, skelroot, skeleton, float(cc["apose_target_arm_deg"]), log)
        if not ok_anim:
            raise RuntimeError(f"A-pose failed: {detail}")

        cam_cfg = cfg["camera"]
        W, H = int(cam_cfg["width"]), int(cam_cfg["height"])
        cam_path = "/World/D435i"
        common.create_d435i_camera(
            stage, cam_path, cam_cfg, position_local=(0.0, 0.0, float(cam_cfg["height_above_floor_m"])),
            pitch_up_deg=float(cam_cfg["pitch_up_deg"]), roll_deg=float(cam_cfg["roll_deg"]),
        )
        K = common.intrinsics_matrix(cam_cfg)
        _, R, t = common.get_camera_world_pose_cv(stage, cam_path)
        tilt = common.tilt_angles(R.T @ np.array([0.0, 0.0, 1.0]))
        log(f"camera t={np.round(t, 4).tolist()}, tilt pitch={tilt[0]:+.4f} roll={tilt[1]:+.4f} deg")

        rp = rep.create.render_product(cam_path, (W, H))
        ann = {
            "rgb": rep.AnnotatorRegistry.get_annotator("rgb"),
            "depth": rep.AnnotatorRegistry.get_annotator("distance_to_image_plane"),
            "sem": rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False}),
        }
        for a in ann.values():
            a.attach(rp)
        for _ in range(int(cc["warmup_updates"])):
            app.update()
        fps = int(cfg["sim"]["render_hz"])
        s = carb.settings.get_settings()
        render_settings = {k: s.get(k) for k in (
            "/rtx/rendermode", "/rtx/post/aa/op", "/rtx/post/dlss/execMode", "/rtx/rtpt/enabled", "/omni/replicator/RTSubframes",
            "/rtx/post/tonemap/op", "/rtx/post/histogram/enabled")}
        log(f"render settings: {render_settings}")

        def step() -> None:
            rep.orchestrator.step(delta_time=1.0 / float(fps), pause_timeline=False)

        def read() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            rgb = np.asarray(ann["rgb"].get_data())[..., :3].astype(np.uint8).copy()
            d = np.asarray(ann["depth"].get_data(), dtype=np.float64).reshape(H, W).copy()
            img, ids = common.parse_instance_segmentation(ann["sem"].get_data())
            # exact class match: {'class': 'person_0'} -> 'person_0'
            keep = [k for k, v in ids.items() if label in str(v).split(",")]
            return rgb, d, (np.isin(img, keep) if keep else np.zeros((H, W), bool))

        def joints22() -> Tuple[List[str], np.ndarray]:
            names, pts = common.extract_usd_skel_world_joints(stage, skelroot, skeleton)
            m = common.map_joints_to_smplx(names)
            idx = {n: i for i, n in enumerate(names)}
            if any(m[k] is None for k in common.SMPLX_BODY_JOINTS):
                raise RuntimeError(f"unmapped joints: {m}")
            return [m[k] for k in common.SMPLX_BODY_JOINTS], pts[[idx[m[k]] for k in common.SMPLX_BODY_JOINTS]]

        # --- GT body (static pose, only the root turns) -------------------------------------------------------------
        set_yaw(yaw0)
        app.update()
        meshes = skinned_world_meshes(stage, skelroot)
        verts0 = np.concatenate([p for p, _ in meshes.values()])
        per_mesh = {k: {"vertices": int(len(p)), "z_min_m": float(p[:, 2].min()), "z_max_m": float(p[:, 2].max())}
                    for k, (p, _) in meshes.items()}
        bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render], useExtentsHint=False)
        bbox = bbc.ComputeWorldBound(char_prim).ComputeAlignedRange()
        mesh_rng = [bbc.ComputeWorldBound(stage.GetPrimAtPath(k)).ComputeAlignedRange() for k in meshes]
        mesh_z = [float(min(r.GetMin()[2] for r in mesh_rng)), float(max(r.GetMax()[2] for r in mesh_rng))]
        jn22, j0 = joints22()
        k22 = list(common.SMPLX_BODY_JOINTS)
        arm = p6._compute_arm_torso_angles_deg(*common.extract_usd_skel_world_joints(stage, skelroot, skeleton))
        floor_z = float(cfg["stage"]["floor_z"])
        body = {
            # clothed height = union of the authored extents of the Mesh prims (hair .. shoe soles)
            "usd_mesh_extent_z_m": mesh_z,
            "usd_mesh_extent_height_m": mesh_z[1] - mesh_z[0],
            # bound of the whole character prim: padded by the SkelRoot skeleton bound (reaches below the floor), not a height
            "usd_skelroot_bound_z_m": [float(bbox.GetMin()[2]), float(bbox.GetMax()[2])],
            "skinned_mesh_z_m": [float(verts0[:, 2].min()), float(verts0[:, 2].max())],
            "skinned_mesh_height_m": float(verts0[:, 2].max() - verts0[:, 2].min()),
            "head_top_above_floor_m": float(verts0[:, 2].max() - floor_z),
            "head_joint_above_floor_m": float(j0[k22.index("head"), 2] - floor_z),
            "ankle_joints_above_floor_m": [float(j0[k22.index(k), 2] - floor_z) for k in ("left_ankle", "right_ankle")],
            "arm_to_torso_deg": {"left": float(arm[0]), "right": float(arm[1])},
            "meshes": per_mesh,
        }
        log(f"usd mesh extent height {body['usd_mesh_extent_height_m']:.4f} m (SkelRoot bound z "
            f"{body['usd_skelroot_bound_z_m'][0]:+.3f}..{body['usd_skelroot_bound_z_m'][1]:.3f}), skinned mesh height {body['skinned_mesh_height_m']:.4f} m "
            f"(z {body['skinned_mesh_z_m'][0]:+.4f}..{body['skinned_mesh_z_m'][1]:.4f}), head joint "
            f"{body['head_joint_above_floor_m']:.4f} m, arms L={arm[0]:.1f} R={arm[1]:.1f} deg")
        for k, v in per_mesh.items():
            log(f"  mesh {k.split('/')[-1]}: {v['vertices']} verts, z {v['z_min_m']:+.3f}..{v['z_max_m']:.3f}")
        (gt / "body_gt.json").write_text(json.dumps(body, indent=1))
        np.savez_compressed(gt / "mesh_gt.npz", yaw_deg=yaw0, centre_xy=cxy, names=np.array(list(meshes)),
                            verts_world=verts0.astype(np.float32),
                            faces=np.concatenate([f + o for (_, f), o in zip(
                                meshes.values(), np.cumsum([0] + [len(p) for p, _ in meshes.values()])[:-1])]).astype(np.int32),
                            mesh_of_vertex=np.concatenate([np.full(len(p), i, np.int16) for i, (p, _) in enumerate(meshes.values())]))

        # --- pairing check with large yaw jumps ---------------------------------------------------------------------
        pc = cfg["paircheck"]
        n_pc, ddeg = int(pc["frames"]), float(pc["step_deg"])
        yaws_pc = [yaw0 + ddeg * k for k in range(n_pc)]
        set_yaw(yaws_pc[0] - ddeg)
        for _ in range(int(pc["settle_steps"])):
            step()
        single, jpc = [], []
        for y in yaws_pc:
            set_yaw(y)
            step()
            single.append(read())
            jpc.append(joints22()[1])
        settled: Dict[float, Any] = {}
        for y in sorted({round((y - yaw0) % 360.0, 6) for y in yaws_pc} | {round((yaws_pc[0] - ddeg - yaw0) % 360.0, 6)}):
            set_yaw(yaw0 + y)
            for _ in range(int(pc["settle_steps"])):
                step()
            settled[y] = read()
        rows_pc = []
        for k in range(1, n_pc):
            rgb, d, m = single[k]
            cur, prv = (settled[round((yaws_pc[k + o] - yaw0) % 360.0, 6)] for o in (0, -1))
            roi = m | cur[2] | prv[2]
            mad = lambda a, b: float(np.abs(a[roi].astype(np.float64) - b[roi].astype(np.float64)).mean())  # noqa: E731
            iou = lambda a, b: float((a & b).sum() / max((a | b).sum(), 1))  # noqa: E731
            dz = lambda b: float(np.abs(np.nan_to_num(d, posinf=0)[roi] - np.nan_to_num(b, posinf=0)[roi]).mean())  # noqa: E731
            rows_pc.append({
                "k": k, "joints_in_mask_current": frac_in_mask(jpc[k], m, K, R, t),
                "joints_in_mask_previous": frac_in_mask(jpc[k - 1], m, K, R, t),
                "mask_iou_settled_current": iou(m, cur[2]), "mask_iou_settled_previous": iou(m, prv[2]),
                "rgb_mad_settled_current": mad(rgb, cur[0]), "rgb_mad_settled_previous": mad(rgb, prv[0]),
                "depth_mad_m_settled_current": dz(cur[1]), "depth_mad_m_settled_previous": dz(prv[1])})
        pair = {k: float(np.mean([r[k] for r in rows_pc])) for k in rows_pc[0] if k != "k"}
        pair["frames"] = len(rows_pc)
        pair["frames_joints_current_ge_previous"] = int(sum(
            r["joints_in_mask_current"] >= r["joints_in_mask_previous"] for r in rows_pc))
        log("paircheck (mean): " + json.dumps({k: round(v, 4) for k, v in pair.items()}))

        # --- capture ------------------------------------------------------------------------------------------------
        n = int(round(float(cc["duration_s"]) * fps))
        if args.max_frames > 0:
            n = min(n, args.max_frames)
        turn = float(cc["turn_deg"])
        N_full = int(round(float(cc["duration_s"]) * fps))
        set_yaw(yaw0)
        for _ in range(int(pc["settle_steps"])):
            step()
        f_rgb = (seq / "rgb.txt").open("w")
        f_dep = (seq / "depth.txt").open("w")
        f_gt = (seq / "groundtruth.txt").open("w")
        f_fr = (seq / "frames.txt").open("w")
        src = f"isaac_sim {char_name} {Path(args.config).name}"
        f_rgb.write(f"# color images\n# file: '{src}'\n# timestamp filename\n")
        f_dep.write(f"# depth maps\n# file: '{src}'\n# timestamp filename\n")
        f_gt.write("# camera poses (static simulated camera, camera-to-world, OpenCV optical frame, floor z = 0)\n"
                   "# timestamp tx ty tz qx qy qz qw\n")
        f_pe = (gt / "persons_gt.csv").open("w")
        f_pe.write("row,t,id,x,y,z,yaw_deg,vx,vy,visible_px,facing_rel_cam_deg\n")
        q = Gf.Matrix3d(*[float(v) for v in R.T.reshape(-1)]).ExtractRotation().GetQuat()  # row-vector matrix
        qx, qy, qz = [float(v) for v in q.GetImaginary()]
        qw = float(q.GetReal())
        masks, yaws, jw_all, facing_all, t_all = [], [], [], [], []
        depth_valid, depth_rng, whole, bboxes = [], [], 0, []
        to_cam = math.atan2(-cxy[1], -cxy[0])  # direction from the character to the camera in the floor plane
        t_start = time.perf_counter()
        for i in range(n):
            yaw = yaw0 + turn * i / float(N_full)
            set_yaw(yaw)
            step()
            rgb, d, m = read()
            _, jw = joints22()
            ts = float(cc["t0_s"]) + i / float(fps)
            name = f"{i:06d}.png"
            cv2.imwrite(str(seq / "rgb" / name), rgb[..., ::-1])
            ok = np.isfinite(d) & (d > 0) & (d < 65.0)
            dmm = np.where(ok, np.round(np.where(ok, d, 0.0) * 1000.0), 0).astype(np.uint16)
            cv2.imwrite(str(seq / "depth" / name), dmm)
            cv2.imwrite(str(gt / "semantic_ids" / f"id{pid}" / name), m.astype(np.uint8) * 255)
            f_rgb.write(f"{ts:.6f} rgb/{name}\n")
            f_dep.write(f"{ts:.6f} depth/{name}\n")
            f_fr.write(f"{i:06d} rgb/{name}\n")
            f_gt.write(f"{ts:.6f} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} {qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}\n")
            # facing direction: from the left - right axis (shoulders + hips), z up: forward = left x up ... person frame
            lr = (jw[k22.index("left_shoulder")] - jw[k22.index("right_shoulder")]
                  + jw[k22.index("left_hip")] - jw[k22.index("right_hip")])
            fwd = np.cross(lr, np.array([0.0, 0.0, 1.0]))  # left x up = forward (right-handed)
            facing = math.degrees((math.atan2(fwd[1], fwd[0]) - to_cam + math.pi) % (2 * math.pi) - math.pi)
            jc = (jw - t) @ R
            (gt / "skeleton_gt" / f"{i:06d}.json").write_text(json.dumps({
                "row": i, "t": ts, "persons": [{"id": pid, "root_xyz_m": [float(cxy[0]), float(cxy[1]), floor_z],
                                                "root_yaw_deg": yaw, "facing_rel_cam_deg": facing, "joint_names": k22,
                                                "joints_cam_m": np.round(jc, 6).tolist(),
                                                "joints_world_m": np.round(jw, 6).tolist()}]}))
            f_pe.write(f"{i},{ts:.6f},{pid},{cxy[0]:.4f},{cxy[1]:.4f},{floor_z:.4f},{yaw:.4f},0,0,{int(m.sum())},{facing:.4f}\n")
            okb, bb = p6._whole_body_in_image(m, int(cc["border_margin_px"]))
            whole += int(okb)
            bboxes.append(bb)
            masks.append(np.packbits(m))
            yaws.append(yaw)
            jw_all.append(jw)
            facing_all.append(facing)
            t_all.append(ts)
            depth_valid.append(float(ok.mean()))
            depth_rng.append([float(d[ok].min()), float(d[ok].max())] if ok.any() else [0.0, 0.0])
            if i % 100 == 0:
                log(f"row {i}/{n}: yaw {yaw:.1f}, facing {facing:+.1f} deg, mask {int(m.sum())} px, bbox {bb}, "
                    f"depth valid {depth_valid[-1]*100:.2f} %")
        cap_s = time.perf_counter() - t_start
        for f in (f_rgb, f_dep, f_gt, f_fr, f_pe):
            f.close()
        (seq / "skip_frames.txt").write_text("")
        (seq / "config.yaml").write_text(
            f"H: {H}\nW: {W}\nfx: {cam_cfg['fx']}\nfy: {cam_cfg['fy']}\ncx: {cam_cfg['cx']}\ncy: {cam_cfg['cy']}\n"
            f"crop_edge: 0\ndepth_scale: 1000.0\ncam_height_m: {cam_cfg['height_above_floor_m']}\nfloor_z_m: {floor_z}\n")
        jw_all = np.stack(jw_all)
        np.savez_compressed(gt / "skeleton_gt.npz", joint_names=np.array(k22), usd_joint_paths=np.array(jn22),
                            joints_world_m=jw_all, joints_cam_m=(jw_all - t) @ R, root_yaw_deg=np.array(yaws),
                            facing_rel_cam_deg=np.array(facing_all), t=np.array(t_all))
        (gt / "owner.json").write_text(json.dumps({"target_id": pid, "character": char_name, "asset": char_url}, indent=1))
        (gt / "camera_gt.json").write_text(json.dumps({
            "K": K.tolist(), "width": W, "height": H, "R_world_from_cam_cv": R.tolist(), "t_world_m": t.tolist(),
            "pitch_up_deg": tilt[0], "roll_deg": tilt[1], "floor_z_m": floor_z}, indent=1))

        # --- pairing check on the capture itself: mesh vertices in the mask with the pose of row i + o ---------------
        step_deg = turn / float(N_full)
        sub = verts0[:: max(1, len(verts0) // 20000)]
        offs = list(range(-3, 4))
        chk_rows = list(range(0, n, max(1, n // 180)))
        vin = {o: [] for o in offs}
        pix = {p: [] for p in (-0.5, 0.0, 0.5)}
        jin = {o: [] for o in (-1, 0)}
        for i in chk_rows:
            m = np.unpackbits(masks[i])[: H * W].reshape(H, W).astype(bool)
            for o in offs:
                vin[o].append(frac_in_mask(yaw_rotate(sub, cxy, math.radians(step_deg * (i + o))), m, K, R, t))
            for p in pix:
                pix[p].append(frac_in_mask(yaw_rotate(sub, cxy, math.radians(step_deg * i)), m, K, R, t, off=p))
            for o in jin:
                if i + o >= 0:
                    jin[o].append(frac_in_mask(jw_all[i + o], m, K, R, t))
        capture_pair = {
            "rows_checked": len(chk_rows), "vertices": int(len(sub)),
            "mesh_vertices_in_mask_by_pose_offset": {str(o): float(np.mean(v)) for o, v in vin.items()},
            "best_pose_offset_rows": int(max(offs, key=lambda o: np.mean(vin[o]))),
            "mesh_vertices_in_mask_by_pixel_shift": {str(p): float(np.mean(v)) for p, v in pix.items()},
            "joints22_in_mask_current": float(np.mean(jin[0])), "joints22_in_mask_previous": float(np.mean(jin[-1]))}
        log("capture pairing: " + json.dumps(capture_pair))

        a_ok = all(float(cc["apose_min_arm_deg"]) <= v <= float(cc["apose_max_arm_deg"]) for v in arm)
        checks = {
            "frames": n, "whole_body_fraction": whole / float(n), "apose_held": bool(a_ok),
            "depth_valid_fraction_min": float(np.min(depth_valid)), "depth_valid_fraction_mean": float(np.mean(depth_valid)),
            "depth_range_m": [float(np.min([r[0] for r in depth_rng])), float(np.max([r[1] for r in depth_rng]))],
            "mask_px_median": float(np.median([np.unpackbits(m).sum() for m in masks])),
            "paircheck_current_better": bool(pair["joints_in_mask_current"] > pair["joints_in_mask_previous"]
                                             and pair["mask_iou_settled_current"] > pair["mask_iou_settled_previous"]
                                             and pair["rgb_mad_settled_current"] < pair["rgb_mad_settled_previous"]
                                             and pair["depth_mad_m_settled_current"] < pair["depth_mad_m_settled_previous"]),
            "capture_best_offset_is_current": capture_pair["best_pose_offset_rows"] == 0}
        log("checks: " + json.dumps(checks))
        common.write_probe_json(gt / "e1_report.json", "E1", {
            "pass": bool(checks["whole_body_fraction"] == 1.0 and checks["apose_held"] and checks["paircheck_current_better"]
                         and checks["capture_best_offset_is_current"]),
            "character": char_name, "isaac_version": isaac_version, "config": cfg, "render_settings": render_settings,
            "apose_detail": detail, "checks": checks, "paircheck": {"mean": pair, "rows": rows_pc},
            "capture_pairing": capture_pair, "body": body, "capture_wall_s": cap_s}, log_tail=logs[-80:])
        log(f"DONE {n} frames in {cap_s:.1f} s -> {seq}")
    except Exception as exc:
        log(f"FATAL: {exc}\n{traceback.format_exc()}")
        (gt / "e1_error.txt").write_text("\n".join(logs))
        rc = 1
    finally:
        app.close()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
