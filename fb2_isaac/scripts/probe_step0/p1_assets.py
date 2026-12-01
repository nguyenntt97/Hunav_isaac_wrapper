#!/usr/bin/env python3
"""Step 0 Probe P1: asset resolution, adult character inventory, retarget tags, Looks colour override.

Run on the Isaac Sim 6.2 host:
    OMNI_KIT_ACCEPT_EULA=YES python fb2_isaac/scripts/probe_step0/p1_assets.py \
        --out-dir ~/output/isaac_step0_probe/a
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def _check_url_exists(url: str) -> Tuple[bool, str, List[str]]:
    """Check whether an Omniverse/S3/filesystem URL exists using omni.client."""
    import omni.client

    try:
        res, entry = omni.client.stat(url)
        if res == omni.client.Result.OK:
            if url.endswith("/") or (entry.flags & omni.client.ItemFlags.CAN_HAVE_CHILDREN):
                lres, items = omni.client.list(url)
                names = [it.relative_path for it in items] if lres == omni.client.Result.OK else []
                return True, f"dir ({len(names)} entries)", names
            return True, f"file ({entry.size} bytes)", []
        # Fallback: try list directly for S3 directory prefixes that do not stat as files
        lres, items = omni.client.list(url)
        if lres == omni.client.Result.OK and len(items) > 0:
            names = [it.relative_path for it in items]
            return True, f"dir ({len(names)} entries)", names
        return False, f"stat={res}, list={lres}", []
    except Exception as exc:
        return False, f"exception: {exc}", []


def _is_adult_character_entry(name: str) -> bool:
    """Heuristic filter for adult character folders/USDs under Isaac/People/Characters/."""
    low = name.lower().rstrip("/")
    if not low or low.startswith("."):
        return False
    skip = ("biped", "skeleton", "setup", "motion", "props", "child", "kid", "boy", "girl", "toddler")
    if any(tok in low for tok in skip):
        return False
    return True


def _inspect_character_retarget_tags(
    stage: Any, app: Any, char_name: str, char_url: str
) -> Dict[str, Any]:
    """Load character into a scratch prim, inspect Skeleton joint count and controlRig:retargetTags."""
    from pxr import Usd, UsdSkel

    prim_path = "/World/_InspectChar"
    if stage.GetPrimAtPath(prim_path):
        stage.RemovePrim(prim_path)
    prim = stage.DefinePrim(prim_path, "Xform")
    prim.GetPayloads().AddPayload(char_url)
    common.wait_stage_loaded(app, min_updates=5, max_updates=600)

    skelroot, skeleton = common.find_skelroot_and_skeleton(prim)
    info: Dict[str, Any] = {
        "name": char_name,
        "url": char_url,
        "loaded": skelroot is not None and skeleton is not None,
        "skelroot_path": skelroot.GetPath().pathString if skelroot else None,
        "skeleton_path": skeleton.GetPath().pathString if skeleton else None,
        "joint_count": 0,
        "retarget_tag_count": 0,
        "has_retarget_tags": False,
        "forward_axis": None,
        "up_axis": None,
    }
    if skeleton is not None:
        joints = UsdSkel.Skeleton(skeleton).GetJointsAttr().Get()
        info["joint_count"] = len(joints) if joints else 0
        tags_attr = skeleton.GetAttribute("controlRig:retargetTags")
        tags = tags_attr.Get() if (tags_attr and tags_attr.IsValid()) else None
        tagged = sum(1 for t in (tags or []) if t)
        info["retarget_tag_count"] = int(tagged)
        info["has_retarget_tags"] = tagged > 0
        fa = skeleton.GetAttribute("controlRig:forwardAxis")
        ua = skeleton.GetAttribute("controlRig:upAxis")
        info["forward_axis"] = str(fa.Get()) if (fa and fa.IsValid()) else None
        info["up_axis"] = str(ua.Get()) if (ua and ua.IsValid()) else None

    stage.RemovePrim(prim_path)
    app.update()
    return info


def _override_looks_color(char_prim: Any, rgb: Tuple[float, float, float]) -> int:
    """Override diffuse/albedo tint attributes on Shaders under Looks/ of a character prim."""
    from pxr import Gf, Sdf, Usd, UsdShade

    modified = 0
    color = Gf.Vec3f(float(rgb[0]), float(rgb[1]), float(rgb[2]))
    for prim in Usd.PrimRange(char_prim):
        pstr = prim.GetPath().pathString
        if "Looks" not in pstr:
            continue
        if prim.GetTypeName() != "Shader":
            continue
        shader = UsdShade.Shader(prim)
        hit = False
        for inp_name in (
            "diffuse_tint",
            "diffuse_color_constant",
            "diffuseColor",
            "base_color_factor",
            "albedo_color",
        ):
            inp = shader.GetInput(inp_name)
            if inp and inp.GetAttr().IsValid():
                inp.Set(color)
                hit = True
        if not hit:
            # OmniPBR accepts inputs:diffuse_tint even when not explicitly authored yet
            shader.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(color)
            hit = True
        if hit:
            modified += 1
    return modified


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 0 Probe P1: asset & character inventory")
    parser.add_argument("--config", default=str(common.default_config_path()))
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    cfg = common.load_config(args.config)
    out_dir = Path(os.path.expanduser(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    logs: List[str] = []

    def log(msg: str) -> None:
        line = f"[P1] {msg}"
        print(line, flush=True)
        logs.append(line)

    app = common.boot_simulation_app(cfg, extensions=())
    exit_code = 0
    try:
        root = common.get_assets_root()
        log(f"assets_root={root}")

        a_cfg = cfg["assets"]
        paths_to_check = [
            a_cfg["go2_isaaclab"],
            a_cfg["go2_legacy"],
            *a_cfg["environments"],
            a_cfg["characters_dir"],
            a_cfg["motion_library"],
        ]
        asset_checks: Dict[str, Any] = {}
        char_entries: List[str] = []
        for rel in paths_to_check:
            url = f"{root}/{rel.lstrip('/')}"
            ok, detail, entries = _check_url_exists(url)
            asset_checks[rel] = {
                "url": url,
                "resolved": ok,
                "detail": detail,
                "entries_sample": entries[:20],
            }
            log(f"check {rel}: resolved={ok} ({detail})")
            if rel == a_cfg["characters_dir"]:
                char_entries = entries

        chars_ok = asset_checks[a_cfg["characters_dir"]]["resolved"]
        if not chars_ok or not char_entries:
            log("ERROR: Isaac/People/Characters/ did not resolve; stopping per P1 rule.")
            common.write_probe_json(
                out_dir / "p1_assets.json",
                "P1",
                {
                    "pass": False,
                    "stop_reason": "characters_dir_unresolved",
                    "assets_root": root,
                    "asset_checks": asset_checks,
                    "adult_characters": [],
                },
                log_tail=logs[-40:],
            )
            return 2

        # Build minimal stage to inspect character skeletons & Looks override
        stage = common.build_base_stage(cfg)
        common.wait_stage_loaded(app, min_updates=10)

        # Resolve candidate character USD URLs
        adult_candidates: List[Tuple[str, str]] = []
        chars_base = f"{root}/{a_cfg['characters_dir'].strip('/')}"
        for entry in sorted(char_entries):
            clean = entry.rstrip("/")
            if not _is_adult_character_entry(clean):
                continue
            if clean.endswith(".usd") or clean.endswith(".usda") or clean.endswith(".usdc"):
                adult_candidates.append((Path(clean).stem, f"{chars_base}/{clean}"))
            else:
                cand_url = f"{chars_base}/{clean}/{clean}.usd"
                ok_u, _, sub_entries = _check_url_exists(cand_url)
                if ok_u:
                    adult_candidates.append((clean, cand_url))
                else:
                    # Check if folder contains a single .usd under a slightly different name
                    ok_d, _, sub = _check_url_exists(f"{chars_base}/{clean}/")
                    usds = [s for s in sub if s.endswith(".usd")] if ok_d else []
                    if usds:
                        adult_candidates.append((clean, f"{chars_base}/{clean}/{usds[0]}"))

        log(f"found {len(adult_candidates)} adult character candidates")
        inspected: List[Dict[str, Any]] = []
        for cname, curl in adult_candidates:
            try:
                info = _inspect_character_retarget_tags(stage, app, cname, curl)
            except Exception as exc:
                info = {"name": cname, "url": curl, "loaded": False, "error": str(exc)}
            inspected.append(info)
            log(
                f"  char {cname}: loaded={info.get('loaded')} "
                f"joints={info.get('joint_count')} retarget_tags={info.get('retarget_tag_count')}"
            )

        retarget_ready = [c for c in inspected if c.get("has_retarget_tags")]
        log(f"adult_characters={len(inspected)}, with_retarget_tags={len(retarget_ready)}")

        # Test Looks colour override on one character (render before / after)
        looks_test: Dict[str, Any] = {"tested": False}
        chosen = None
        for pref in [a_cfg["default_character"], *a_cfg.get("fallback_characters", [])]:
            for c in retarget_ready:
                if c["name"] == pref:
                    chosen = c
                    break
            if chosen:
                break
        if chosen is None and retarget_ready:
            chosen = retarget_ready[0]
        elif chosen is None and inspected:
            chosen = inspected[0]

        if chosen is not None:
            import omni.replicator.core as rep
            from pxr import Gf, UsdGeom

            c_prim = stage.DefinePrim("/World/TestChar", "Xform")
            c_prim.GetPayloads().AddPayload(chosen["url"])
            t_attr = c_prim.GetAttribute("xformOp:translate")
            if t_attr and t_attr.IsValid():
                t_attr.Set(Gf.Vec3d(2.5, 0.0, 0.0))
            else:
                UsdGeom.Xformable(c_prim).AddTranslateOp().Set(Gf.Vec3d(2.5, 0.0, 0.0))
            r_attr = c_prim.GetAttribute("xformOp:rotateXYZ")
            if r_attr and r_attr.IsValid():
                r_attr.Set(Gf.Vec3f(0.0, 0.0, -90.0))
            else:
                UsdGeom.Xformable(c_prim).AddRotateXYZOp().Set(Gf.Vec3f(0.0, 0.0, -90.0))
            common.add_semantic_label(c_prim, "character")
            common.wait_stage_loaded(app, min_updates=20, max_updates=1200)

            cam_cfg = cfg["camera"]
            common.create_d435i_camera(
                stage,
                "/World/ProbeCam",
                cam_cfg,
                position_local=(0.0, 0.0, 1.0),
                pitch_up_deg=0.0,
                roll_deg=0.0,
            )
            rp = rep.create.render_product("/World/ProbeCam", (int(cam_cfg["width"]), int(cam_cfg["height"])))
            ann_rgb = rep.AnnotatorRegistry.get_annotator("rgb")
            ann_seg = rep.AnnotatorRegistry.get_annotator("instance_segmentation", init_params={"colorize": False})
            ann_rgb.attach(rp)
            ann_seg.attach(rp)

            for _ in range(30):
                app.update()
            rep.orchestrator.step()
            rgb_before = np.asarray(ann_rgb.get_data())[..., :3].astype(np.uint8)
            seg_img, id_map = common.parse_instance_segmentation(ann_seg.get_data())
            before_png = common.save_png(rgb_before, out_dir / "p1_looks_before.png")

            n_mod = _override_looks_color(c_prim, (0.85, 0.12, 0.12))
            for _ in range(30):
                app.update()
            rep.orchestrator.step()
            rgb_after = np.asarray(ann_rgb.get_data())[..., :3].astype(np.uint8)
            after_png = common.save_png(rgb_after, out_dir / "p1_looks_after.png")

            # Compute RGB delta inside character mask (or full image if mask unavailable)
            char_ids = [k for k, v in id_map.items() if "TestChar" in v or "character" in v.lower()]
            mask = np.isin(seg_img, char_ids) if char_ids else np.ones(rgb_before.shape[:2], dtype=bool)
            diff = np.abs(rgb_after.astype(np.float32) - rgb_before.astype(np.float32))
            mean_rgb_delta = float(diff[mask].mean()) if np.any(mask) else 0.0
            r_shift = float((rgb_after[..., 0].astype(np.float32) - rgb_before[..., 0].astype(np.float32))[mask].mean()) if np.any(mask) else 0.0
            looks_test = {
                "tested": True,
                "character": chosen["name"],
                "shaders_modified": n_mod,
                "mask_pixels": int(np.sum(mask)),
                "mean_abs_rgb_delta": mean_rgb_delta,
                "mean_red_channel_shift": r_shift,
                "override_visible": bool(mean_rgb_delta > 2.0),
                "before_png": str(before_png),
                "after_png": str(after_png),
            }
            log(
                f"Looks override on {chosen['name']}: shaders={n_mod}, "
                f"mean_delta={mean_rgb_delta:.2f}, red_shift={r_shift:.2f}"
            )

        all_pass = bool(
            chars_ok
            and len(retarget_ready) > 0
            and asset_checks[a_cfg["motion_library"]]["resolved"]
        )
        common.write_probe_json(
            out_dir / "p1_assets.json",
            "P1",
            {
                "pass": all_pass,
                "assets_root": root,
                "asset_checks": asset_checks,
                "adult_character_count": len(inspected),
                "adult_character_names": [c["name"] for c in inspected],
                "retarget_ready_count": len(retarget_ready),
                "retarget_ready_names": [c["name"] for c in retarget_ready],
                "characters_detail": inspected,
                "recommended_character": chosen["name"] if chosen else None,
                "looks_override": looks_test,
            },
            log_tail=logs[-50:],
        )
        log(f"DONE pass={all_pass}")
    except Exception as exc:
        log(f"FATAL: {exc}\n{traceback.format_exc()}")
        common.write_probe_json(
            out_dir / "p1_assets.json",
            "P1",
            {"pass": False, "error": str(exc)},
            log_tail=logs[-50:],
        )
        exit_code = 1
    finally:
        app.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
