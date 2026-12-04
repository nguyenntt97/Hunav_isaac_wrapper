"""Pure-Python CPU unit tests for Step 2: frames.py, corner_builder.py, and static_map.py.

Run on CPU (no Isaac Sim required):
  python3 -m unittest fb2_isaac/tests/test_step2_frames_and_corner.py -v
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fb2_isaac.core.frames import (  # noqa: E402
    CORNER_ORIGIN,
    R_USD_TO_CV,
    camera_rot_w_cv,
    camera_rot_w_usd,
    cv_rot_to_usd_rot,
    rot_matrix_to_quat_wxyz,
    tilt_angles_deg,
    usd_rot_to_cv_rot,
)
from fb2_isaac.core.static_map import (  # noqa: E402
    SH_C0,
    VoxelStaticMapAccumulator,
    generate_corner_sweep_poses,
    verify_gaussian_ply_schema,
    write_gaussian_ply,
)
from fb2_isaac.scenes.corner_builder import (  # noqa: E402
    compute_props_footprint_and_gridmap,
    compute_wall_boxes_isaac,
    count_wall_roi_encroachment,
    export_b1b2_gridmap_and_footprint,
    load_corner_assets,
    parse_props_from_cfg,
)

DEFAULT_FB2_DIR = Path(
    os.environ.get("FB2_ASSETS_DIR", str(Path.home() / "sim" / "follow-bench-2.0" / "assets" / "scenes"))
)
CFG_PATH = REPO_ROOT / "fb2_isaac" / "configs" / "corner_indoor.yaml"


class TestFramesContract(unittest.TestCase):
    """Gate S1: coordinate round-trip, camera rotations, tilt angles, and flow-anchor alignment."""

    def test_xy_yaw_vel_roundtrip(self) -> None:
        rng = np.random.default_rng(42)
        for _ in range(100):
            xc, yc = float(rng.uniform(50, 100)), float(rng.uniform(25, 65))
            xi, yi = CORNER_ORIGIN.carla_to_isaac_xy(xc, yc)
            xc2, yc2 = CORNER_ORIGIN.isaac_to_carla_xy(xi, yi)
            self.assertLess(abs(xc2 - xc), 1e-9)
            self.assertLess(abs(yc2 - yc), 1e-9)

            yaw_c = float(rng.uniform(-math.pi, math.pi))
            yaw_i = CORNER_ORIGIN.carla_to_isaac_yaw(yaw_c)
            yaw_c2 = CORNER_ORIGIN.isaac_to_carla_yaw(yaw_i)
            diff = abs((yaw_c2 - yaw_c + math.pi) % (2.0 * math.pi) - math.pi)
            self.assertLess(diff, 1e-9)

            vx, vy, wz = float(rng.uniform(-2, 2)), float(rng.uniform(-2, 2)), float(rng.uniform(-1, 1))
            vxi, vyi, wzi = CORNER_ORIGIN.carla_to_isaac_vel(vx, vy, wz)
            vx2, vy2, wz2 = CORNER_ORIGIN.isaac_to_carla_vel(vxi, vyi, wzi)
            self.assertLess(max(abs(vx2 - vx), abs(vy2 - vy), abs(wz2 - wz)), 1e-9)

    def test_camera_rot_det_and_tilt(self) -> None:
        self.assertAlmostEqual(float(np.linalg.det(R_USD_TO_CV)), 1.0, places=12)
        for yaw_deg in (0.0, 37.5, 90.0, -135.0, 180.0):
            R_cv = camera_rot_w_cv(math.radians(yaw_deg), math.radians(9.67), 0.0)
            R_usd = camera_rot_w_usd(math.radians(yaw_deg), math.radians(9.67), 0.0)
            self.assertLess(float(np.max(np.abs(R_cv.T @ R_cv - np.eye(3)))), 1e-12)
            self.assertAlmostEqual(float(np.linalg.det(R_cv)), 1.0, places=12)
            self.assertLess(float(np.max(np.abs(usd_rot_to_cv_rot(R_usd) - R_cv))), 1e-12)
            self.assertLess(float(np.max(np.abs(cv_rot_to_usd_rot(R_cv) - R_usd))), 1e-12)

            pitch_deg, roll_deg = tilt_angles_deg(R_cv)
            self.assertAlmostEqual(pitch_deg, 9.67, delta=1e-3)
            self.assertAlmostEqual(roll_deg, 0.0, delta=1e-3)

            w, x, y, z = rot_matrix_to_quat_wxyz(R_usd)
            self.assertAlmostEqual(w * w + x * x + y * y + z * z, 1.0, places=12)

    @unittest.skipUnless((DEFAULT_FB2_DIR / "corner" / "gridmap_roi.npz").is_file(), "FB2 assets not found")
    def test_corner_flow_anchors_under_1cm(self) -> None:
        assets = load_corner_assets(DEFAULT_FB2_DIR)
        wmin = assets["world_min"]
        res = assets["resolution"]
        fp = assets["flow_points"]
        for g, w in zip(fp["points_grid"], fp["points_world"]):
            ix, iy = int(g[0]), int(g[1])
            xc_calc, yc_calc = CORNER_ORIGIN.grid_to_carla_xy(ix, iy, wmin, res)
            err_carla = math.hypot(xc_calc - float(w["x"]), yc_calc - float(w["y"]))
            self.assertLess(err_carla, 0.01)

            xi, yi = CORNER_ORIGIN.grid_to_isaac_xy(ix, iy, wmin, res)
            ix2, iy2 = CORNER_ORIGIN.isaac_to_grid_ij(xi, yi, wmin, res)
            self.assertEqual((ix2, iy2), (ix, iy))
            xc_rt, yc_rt = CORNER_ORIGIN.isaac_to_carla_xy(xi, yi)
            self.assertLess(math.hypot(xc_rt - float(w["x"]), yc_rt - float(w["y"])), 1e-9)


class TestCornerGeometryAndProps(unittest.TestCase):
    """Pure-Python checks for wall zero-encroachment and b1b2 footprint invariants (S2/S3)."""

    @unittest.skipUnless((DEFAULT_FB2_DIR / "corner" / "gridmap_roi.npz").is_file(), "FB2 assets not found")
    def test_base_walls_zero_encroachment(self) -> None:
        assets = load_corner_assets(DEFAULT_FB2_DIR)
        walls, corridor_space, wall_cells = compute_wall_boxes_isaac(assets, origin=CORNER_ORIGIN)
        self.assertGreater(len(walls), 10)
        self.assertEqual(int((wall_cells & (assets["roi_mask"] > 0)).sum()), 0)
        self.assertEqual(count_wall_roi_encroachment(walls, assets, origin=CORNER_ORIGIN), 0)

    @unittest.skipUnless((DEFAULT_FB2_DIR / "corner" / "gridmap_roi.npz").is_file(), "FB2 assets not found")
    def test_b1b2_props_footprint_and_export(self) -> None:
        with open(CFG_PATH, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        assets = load_corner_assets(DEFAULT_FB2_DIR)
        props = parse_props_from_cfg(cfg)
        self.assertEqual(len(props), 9)
        walls, _, _ = compute_wall_boxes_isaac(assets, origin=CORNER_ORIGIN)
        npz_dict, fp_json = compute_props_footprint_and_gridmap(
            assets, props, origin=CORNER_ORIGIN, wall_boxes=walls
        )
        s = fp_json["summary"]
        self.assertEqual(s["connected_components_free_b1b2"], 1)
        self.assertTrue(s["all_flow_anchors_connected"])
        self.assertEqual(s["prop_overlap_free_b1b2_cells"], 0)
        self.assertGreaterEqual(s["min_dist_to_flow_anchor_m"], 3.0)
        self.assertGreaterEqual(s["min_continuous_main_lane_m"], 2.0)
        self.assertGreaterEqual(s["min_grid_b1b2_main_lane_m"], 1.5)

        with tempfile.TemporaryDirectory() as td:
            npz_path, json_path = export_b1b2_gridmap_and_footprint(td, npz_dict, fp_json)
            self.assertTrue(npz_path.is_file())
            self.assertTrue(json_path.is_file())
            loaded = np.load(npz_path, allow_pickle=True)
            for key in ("world_min", "world_max", "obstacle_raw", "obstacle_inflated", "occupied_grid", "free_grid", "roi_mask", "props_mask", "__meta__"):
                self.assertIn(key, loaded)


class TestStaticMapPly(unittest.TestCase):
    """Voxel accumulator and binary 3DGS PLY writer / schema validation."""

    def test_voxel_accumulator_and_ply_roundtrip(self) -> None:
        acc = VoxelStaticMapAccumulator(voxel_size_m=0.03)
        pts = np.array(
            [
                [0.01, 0.01, 0.01],
                [0.02, 0.02, 0.02],  # same 3 cm voxel
                [1.00, 2.00, 0.50],  # distinct voxel
            ],
            dtype=np.float64,
        )
        rgb = np.array(
            [
                [0.2, 0.4, 0.6],
                [0.4, 0.6, 0.8],
                [0.7, 0.5, 0.3],
            ],
            dtype=np.float64,
        )
        acc.add_points(pts, rgb)
        xyz, rgb_out = acc.finalize()
        self.assertEqual(len(xyz), 2)
        np.testing.assert_allclose(xyz[0], [0.015, 0.015, 0.015], atol=1e-5)
        np.testing.assert_allclose(rgb_out[0], [0.3, 0.5, 0.7], atol=1e-5)

        with tempfile.TemporaryDirectory() as td:
            ply_path = write_gaussian_ply(Path(td) / "test.ply", xyz, rgb_out, opacity_logit=10.0, scale_m=0.015)
            info = verify_gaussian_ply_schema(ply_path)
            self.assertEqual(info["num_vertices"], 2)
            self.assertEqual(info["missing_fields"], [])
            self.assertTrue(info["all_finite"])
            self.assertGreater(info["opacity_sigmoid_min"], 0.99)
            self.assertAlmostEqual(info["scale_max_m"], 0.015, places=5)
            self.assertLess(info["rot_norm_max_err"], 1e-6)

    def test_sweep_poses_generation(self) -> None:
        with open(CFG_PATH, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        p_none = generate_corner_sweep_poses(cfg, props_mode="none")
        p_b1b2 = generate_corner_sweep_poses(cfg, props_mode="b1b2")
        self.assertGreater(len(p_none), 120)
        self.assertGreater(len(p_b1b2), len(p_none) + 25)


if __name__ == "__main__":
    unittest.main()
