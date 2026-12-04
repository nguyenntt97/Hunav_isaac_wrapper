"""Empty-scene depth-sweep static map builder and 3DGS-compatible PLY writer (Step 2).

Pure Python / NumPy (no Isaac Sim dependency). Produces a 3 cm isotropic voxel
binary little-endian PLY containing:
  x, y, z, f_dc_0..2, opacity, scale_0..2, rot_0..3
compatible with standard 3DGS point-cloud readers, KD-tree static-scene tests,
photometric calibration loaders, and Gaussian rasterizers.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SH_C0: float = 0.28209479177387814


def generate_corner_sweep_poses(
    cfg: Dict[str, Any],
    props_mode: str = "none",
    props_items: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Dict[str, float]]:
    """Generate empty-scene depth-sweep camera poses (x, y, z, yaw_deg, pitch_up_deg, roll_deg).

    Trajectory:
    1. Forward centerline pass (Side A -> blind corner -> Side B), 1.0 m step.
    2. Reverse centerline pass (Side B -> blind corner -> Side A), 1.0 m step.
    3. Oblique +-45 deg wall/corner views every 2.0 m along centerline.
    4. 8-way (45 deg) panoramas at blind corner and both corridor ends.
    5. (b1b2 only) 8-way 1.8 m inward-facing orbits around each pillar +
       4 oblique views facing each table+chair bay.
    """
    cam = cfg["camera"]
    sm = cfg["static_map"]
    z_cam = float(cam["height_m"])
    pitch_up = float(cam["pitch_up_deg"])
    roll = float(cam.get("roll_deg", 0.0))
    step_m = float(sm.get("sweep_step_m", 1.0))
    oblique_step_m = float(sm.get("oblique_step_m", 2.0))
    oblique_yaw = float(sm.get("oblique_yaw_deg", 45.0))

    # Polyline centerline in Isaac world coordinates:
    # Side A (-15.5, 8.5) -> Corner (14.6, 8.3) -> Side B (14.6, -9.5)
    # Note: slightly shifted north of pillar_h_mid (y=7.81 -> y_cl=8.75) and east of
    # pillar_v_mid (x=13.64 -> x_cl=15.0) so centerline poses stay cleanly inside the
    # main walking lane for BOTH none and b1b2!
    waypoints = [
        (-15.5, 8.75),
        (15.0, 8.75),
        (15.0, -9.5),
    ]

    def _sample_polyline(pts: Sequence[Tuple[float, float]], ds: float) -> List[Tuple[float, float, float]]:
        samples: List[Tuple[float, float, float]] = []
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            seg_len = math.hypot(x1 - x0, y1 - y0)
            yaw_deg = math.degrees(math.atan2(y1 - y0, x1 - x0))
            n_steps = max(1, int(math.floor(seg_len / ds)))
            for k in range(n_steps + 1):
                if k == 0 and samples:
                    continue
                t = min(1.0, (k * ds) / max(seg_len, 1e-9))
                samples.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0), yaw_deg))
        return samples

    poses: List[Dict[str, float]] = []

    def _add(x: float, y: float, yaw_deg: float, tag: str) -> None:
        poses.append(
            {
                "x": float(x),
                "y": float(y),
                "z": z_cam,
                "yaw_deg": float(yaw_deg),
                "pitch_up_deg": pitch_up,
                "roll_deg": roll,
                "tag": tag,
            }
        )

    # 1. Forward centerline
    fwd = _sample_polyline(waypoints, step_m)
    for x, y, yaw in fwd:
        _add(x, y, yaw, "center_fwd")

    # 2. Reverse centerline
    for x, y, yaw in reversed(fwd):
        _add(x, y, yaw + 180.0, "center_rev")

    # 3. Oblique +-45 deg sweeps along centerline
    ob = _sample_polyline(waypoints, oblique_step_m)
    for x, y, yaw in ob:
        _add(x, y, yaw + oblique_yaw, "oblique_left")
        _add(x, y, yaw - oblique_yaw, "oblique_right")

    # 4. 8-way panoramas at blind corner and both corridor ends
    pano_centers = [
        (-14.5, 8.5, "pano_west_end"),
        (14.8, 8.2, "pano_corner"),
        (14.6, -8.0, "pano_south_end"),
    ]
    for px, py, tag in pano_centers:
        for k in range(8):
            _add(px, py, k * 45.0, tag)

    # 5. Prop-specific orbits for b1b2
    if props_mode == "b1b2":
        items = props_items if props_items is not None else cfg.get("props_b1b2", {}).get("items", [])
        r_orbit = float(sm.get("pillar_orbit_radius_m", 1.8))
        n_orb = int(sm.get("pillar_orbit_views", 8))
        for it in items:
            kind = str(it["kind"])
            cx, cy = float(it["center_xy"][0]), float(it["center_xy"][1])
            if kind == "pillar":
                for k in range(n_orb):
                    ang = 2.0 * math.pi * k / float(n_orb)
                    ox = cx + r_orbit * math.cos(ang)
                    oy = cy + r_orbit * math.sin(ang)
                    yaw_in = math.degrees(math.atan2(cy - oy, cx - ox))
                    _add(ox, oy, yaw_in, f"orbit_{it['id']}")
            elif kind == "table":
                # 4 inward oblique views from the open corridor side
                if cy > 8.0:  # table_h_north (south side open)
                    vpts = [
                        (cx - 2.0, cy - 1.8),
                        (cx - 0.7, cy - 2.0),
                        (cx + 0.7, cy - 2.0),
                        (cx + 2.0, cy - 1.8),
                    ]
                else:         # table_v_east (west side open)
                    vpts = [
                        (cx - 1.8, cy - 2.0),
                        (cx - 2.0, cy - 0.7),
                        (cx - 2.0, cy + 0.7),
                        (cx - 1.8, cy + 2.0),
                    ]
                for ox, oy in vpts:
                    yaw_in = math.degrees(math.atan2(cy - oy, cx - ox))
                    _add(ox, oy, yaw_in, f"orbit_{it['id']}")

    return poses


def backproject_depth_to_world(
    depth_m: np.ndarray,
    R_w_cv: np.ndarray,
    pc: np.ndarray,
    K: np.ndarray,
    d_min: float = 0.25,
    d_max: float = 8.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Back-project valid depth pixels to world coordinates.

    Returns (pts_world (M, 3) float64, vv (M,), uu (M,)).
    """
    H, W = depth_m.shape
    vv, uu = np.nonzero(np.isfinite(depth_m) & (depth_m >= d_min) & (depth_m <= d_max))
    if len(vv) == 0:
        return np.zeros((0, 3), dtype=np.float64), vv, uu
    z = depth_m[vv, uu].astype(np.float64)
    x = (uu.astype(np.float64) - float(K[0, 2])) * z / float(K[0, 0])
    y = (vv.astype(np.float64) - float(K[1, 2])) * z / float(K[1, 1])
    Xc = np.stack((x, y, z), axis=1)
    Xw = Xc @ np.asarray(R_w_cv, dtype=np.float64).T + np.asarray(pc, dtype=np.float64)
    return Xw, vv, uu


class VoxelStaticMapAccumulator:
    """Memory-efficient streaming 3D voxel accumulator for RGB-D depth sweeps."""

    def __init__(self, voxel_size_m: float = 0.03) -> None:
        self.voxel_size_m = float(voxel_size_m)
        # Map int64 packed voxel key -> [sum_x, sum_y, sum_z, sum_r, sum_g, sum_b, count]
        self._keys: Optional[np.ndarray] = None
        self._sums: Optional[np.ndarray] = None  # (N, 6) float64
        self._counts: Optional[np.ndarray] = None  # (N,) int64
        self.frames_added: int = 0
        self.points_added: int = 0

    @staticmethod
    def _pack_keys(ijk: np.ndarray) -> np.ndarray:
        """Pack signed 3D voxel indices (range +-500,000 -> +-15 km at 3 cm) into unique int64."""
        offset = np.int64(1 << 20)  # 1,048,576
        ix = ijk[:, 0].astype(np.int64) + offset
        iy = ijk[:, 1].astype(np.int64) + offset
        iz = ijk[:, 2].astype(np.int64) + offset
        return (ix << 42) | (iy << 21) | iz

    def add_points(self, pts_world: np.ndarray, rgb_01: np.ndarray) -> None:
        if len(pts_world) == 0:
            return
        ijk = np.floor(pts_world / self.voxel_size_m).astype(np.int64)
        keys = self._pack_keys(ijk)
        uniq, inv = np.unique(keys, return_inverse=True)
        n_u = len(uniq)

        sums = np.zeros((n_u, 6), dtype=np.float64)
        np.add.at(sums[:, 0], inv, pts_world[:, 0])
        np.add.at(sums[:, 1], inv, pts_world[:, 1])
        np.add.at(sums[:, 2], inv, pts_world[:, 2])
        np.add.at(sums[:, 3], inv, rgb_01[:, 0])
        np.add.at(sums[:, 4], inv, rgb_01[:, 1])
        np.add.at(sums[:, 5], inv, rgb_01[:, 2])
        counts = np.bincount(inv, minlength=n_u).astype(np.int64)

        self.points_added += int(len(pts_world))
        if self._keys is None:
            self._keys, self._sums, self._counts = uniq, sums, counts
            return

        # Merge sorted arrays via concatenated unique
        all_keys = np.concatenate([self._keys, uniq])
        all_sums = np.concatenate([self._sums, sums], axis=0)
        all_counts = np.concatenate([self._counts, counts])
        m_uniq, m_inv = np.unique(all_keys, return_inverse=True)
        m_n = len(m_uniq)
        m_sums = np.zeros((m_n, 6), dtype=np.float64)
        for c in range(6):
            np.add.at(m_sums[:, c], m_inv, all_sums[:, c])
        m_counts = np.zeros(m_n, dtype=np.int64)
        np.add.at(m_counts, m_inv, all_counts)
        self._keys, self._sums, self._counts = m_uniq, m_sums, m_counts

    def add_frame(
        self,
        rgb_u8: np.ndarray,
        depth_m: np.ndarray,
        R_w_cv: np.ndarray,
        pc: np.ndarray,
        K: np.ndarray,
        d_min: float = 0.25,
        d_max: float = 8.0,
    ) -> int:
        pts, vv, uu = backproject_depth_to_world(depth_m, R_w_cv, pc, K, d_min=d_min, d_max=d_max)
        if len(pts) > 0:
            rgb_01 = rgb_u8[vv, uu, :3].astype(np.float64) / 255.0
            self.add_points(pts, rgb_01)
        self.frames_added += 1
        return int(len(pts))

    def finalize(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (xyz (N, 3) float32, rgb (N, 3) float32 in [0, 1])."""
        if self._keys is None or len(self._keys) == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
        c = self._counts[:, None].astype(np.float64)
        xyz = (self._sums[:, :3] / c).astype(np.float32)
        rgb = np.clip(self._sums[:, 3:6] / c, 0.0, 1.0).astype(np.float32)
        return xyz, rgb


PLY_FIELDS: Tuple[str, ...] = (
    "x",
    "y",
    "z",
    "f_dc_0",
    "f_dc_1",
    "f_dc_2",
    "opacity",
    "scale_0",
    "scale_1",
    "scale_2",
    "rot_0",
    "rot_1",
    "rot_2",
    "rot_3",
)


def write_gaussian_ply(
    path: str | Path,
    xyz: np.ndarray,
    rgb: np.ndarray,
    opacity_logit: float = 10.0,
    scale_m: float = 0.015,
) -> Path:
    """Write a binary little-endian 3DGS-compatible PLY file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(xyz, dtype=np.float32)
    rgb = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    n = int(len(xyz))
    if rgb.shape != (n, 3) or xyz.shape != (n, 3):
        raise ValueError(f"Expected (N, 3) xyz and rgb, got {xyz.shape} and {rgb.shape}")

    dc = (rgb.astype(np.float64) - 0.5) / SH_C0
    log_s = float(math.log(float(scale_m)))

    dtype = np.dtype([(name, "<f4") for name in PLY_FIELDS])
    arr = np.empty(n, dtype=dtype)
    arr["x"] = xyz[:, 0]
    arr["y"] = xyz[:, 1]
    arr["z"] = xyz[:, 2]
    arr["f_dc_0"] = dc[:, 0].astype(np.float32)
    arr["f_dc_1"] = dc[:, 1].astype(np.float32)
    arr["f_dc_2"] = dc[:, 2].astype(np.float32)
    arr["opacity"] = np.float32(opacity_logit)
    arr["scale_0"] = np.float32(log_s)
    arr["scale_1"] = np.float32(log_s)
    arr["scale_2"] = np.float32(log_s)
    arr["rot_0"] = np.float32(1.0)
    arr["rot_1"] = np.float32(0.0)
    arr["rot_2"] = np.float32(0.0)
    arr["rot_3"] = np.float32(0.0)

    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
    ] + [f"property float {name}" for name in PLY_FIELDS] + ["end_header\n"]
    header_bytes = "\n".join(header_lines).encode("ascii")

    with open(out_path, "wb") as f:
        f.write(header_bytes)
        arr.tofile(f)
    return out_path


def verify_gaussian_ply_schema(path: str | Path) -> Dict[str, Any]:
    """Read back a binary little-endian PLY and validate fields, finiteness, and value ranges."""
    from plyfile import PlyData

    ply = PlyData.read(str(path))
    v = ply["vertex"]
    names = tuple(v.data.dtype.names)
    missing = [k for k in PLY_FIELDS if k not in names]
    n = len(v)
    xyz = np.stack([np.asarray(v[k], np.float64) for k in ("x", "y", "z")], axis=1)
    dc = np.stack([np.asarray(v[f"f_dc_{i}"], np.float64) for i in range(3)], axis=1)
    rgb = np.clip(0.5 + SH_C0 * dc, 0.0, 1.0)
    op_sig = 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"], np.float64)))
    sc = np.exp(np.stack([np.asarray(v[f"scale_{i}"], np.float64) for i in range(3)], axis=1))
    rot = np.stack([np.asarray(v[f"rot_{i}"], np.float64) for i in range(4)], axis=1)
    rot_norm = np.linalg.norm(rot, axis=1)

    return {
        "num_vertices": int(n),
        "missing_fields": missing,
        "all_finite": bool(np.isfinite(xyz).all() and np.isfinite(dc).all() and np.isfinite(sc).all()),
        "opacity_sigmoid_min": float(op_sig.min()) if n else 0.0,
        "scale_max_m": float(sc.max()) if n else 0.0,
        "rot_norm_max_err": float(np.max(np.abs(rot_norm - 1.0))) if n else 0.0,
        "rgb_min": float(rgb.min()) if n else 0.0,
        "rgb_max": float(rgb.max()) if n else 0.0,
        "xyz_min": [float(x) for x in xyz.min(axis=0)] if n else [],
        "xyz_max": [float(x) for x in xyz.max(axis=0)] if n else [],
    }
