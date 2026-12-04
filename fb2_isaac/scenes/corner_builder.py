"""Procedural USD indoor scene builder for Follow-Bench 2.0 `corner` (Step 2).

Pure-Python geometry, wall decomposition, and props footprint / gridmap export
run on CPU without Isaac Sim. USD stage authoring imports `pxr` / `omni` lazily.

CLI flags supported via build_corner_step2.py or direct invocation:
  --env indoor        (outdoor reserved for future work)
  --props none|b1b2   (default: none; toggleable occlusion props layer)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import binary_dilation, label

from fb2_isaac.core.frames import CORNER_ORIGIN, SceneOriginTransform


@dataclass(frozen=True)
class WallBox:
    """Axis-aligned wall segment in Isaac Sim right-handed Z-up coordinates."""

    name: str
    x0: float
    x1: float
    y0: float
    y1: float
    z0: float
    z1: float
    ix0: int
    ix1: int
    iy0: int
    iy1: int


@dataclass(frozen=True)
class PropSpec:
    """Single prop specification in Isaac Sim world coordinates."""

    id: str
    kind: str  # "pillar" | "table" | "chair"
    center_xy: Tuple[float, float]
    size_xyz: Tuple[float, float, float]
    facing_yaw_deg: float = 0.0

    @property
    def aabb_isaac(self) -> Tuple[float, float, float, float, float, float]:
        cx, cy = self.center_xy
        sx, sy, sz = self.size_xyz
        return (
            cx - 0.5 * sx,
            cx + 0.5 * sx,
            cy - 0.5 * sy,
            cy + 0.5 * sy,
            0.0,
            sz,
        )


def load_corner_assets(fb2_assets_dir: str | Path) -> Dict[str, Any]:
    """Load unmodified Follow-Bench 2.0 `corner` gridmap, polygon, and flow points."""
    root = Path(fb2_assets_dir)
    if (root / "corner" / "gridmap_roi.npz").is_file():
        scene_dir = root / "corner"
    elif (root / "gridmap_roi.npz").is_file():
        scene_dir = root
    else:
        raise FileNotFoundError(
            f"Could not find corner/gridmap_roi.npz under {fb2_assets_dir}"
        )

    npz = np.load(scene_dir / "gridmap_roi.npz", allow_pickle=True)
    meta = json.loads(str(npz["__meta__"]))
    resolution = float(meta.get("resolution", 0.5))
    with open(scene_dir / "gridmap_roi_flow_points.json", "r", encoding="utf-8") as f:
        flow_points = json.load(f)
    with open(scene_dir / "gridmap_roi_polygon.json", "r", encoding="utf-8") as f:
        polygon = json.load(f)

    return {
        "scene_dir": str(scene_dir),
        "world_min": np.array(npz["world_min"], dtype=np.float64),
        "world_max": np.array(npz["world_max"], dtype=np.float64),
        "obstacle_raw": np.array(npz["obstacle_raw"], dtype=np.uint8),
        "obstacle_inflated": np.array(npz["obstacle_inflated"], dtype=np.uint8),
        "occupied_grid": np.array(npz["occupied_grid"], dtype=np.uint8),
        "free_grid": np.array(npz["free_grid"], dtype=np.uint8),
        "roi_mask": np.array(npz["roi_mask"], dtype=np.uint8),
        "meta": meta,
        "resolution": resolution,
        "flow_points": flow_points,
        "polygon": polygon,
    }


def parse_props_from_cfg(cfg: Dict[str, Any]) -> List[PropSpec]:
    items = cfg.get("props_b1b2", {}).get("items", [])
    out: List[PropSpec] = []
    for it in items:
        out.append(
            PropSpec(
                id=str(it["id"]),
                kind=str(it["kind"]),
                center_xy=(float(it["center_xy"][0]), float(it["center_xy"][1])),
                size_xyz=(
                    float(it["size_xyz"][0]),
                    float(it["size_xyz"][1]),
                    float(it["size_xyz"][2]),
                ),
                facing_yaw_deg=float(it.get("facing_yaw_deg", 0.0)),
            )
        )
    return out


def compute_wall_boxes_isaac(
    assets: Dict[str, Any],
    origin: SceneOriginTransform = CORNER_ORIGIN,
    wall_height_m: float = 3.5,
    wall_buffer_cells: int = 1,
) -> Tuple[List[WallBox], np.ndarray, np.ndarray]:
    """Compute watertight axis-aligned indoor corridor walls with strict zero ROI encroachment.

    Algorithm:
    1. corridor_space = (dilate(roi_mask, wall_buffer_cells) & ~obstacle_raw) | roi_mask
       This keeps the inner blind-corner wall flush with obstacle_raw and places outer
       enclosing walls `wall_buffer_cells * resolution` (0.5 m) outside roi_mask.
    2. wall_cells = dilate_8conn(corridor_space, 1) & ~corridor_space
       Guarantees a watertight 1-cell-thick shell around the entire corridor with zero
       overlap with roi_mask.
    3. Greedy 2D maximal-rectangle merge turns wall_cells into ~27 clean boxes.
    """
    roi = assets["roi_mask"] > 0
    obs = assets["obstacle_raw"] > 0
    wmin = assets["world_min"]
    res = float(assets["resolution"])

    struct8 = np.ones((3, 3), dtype=bool)
    corridor_space = roi.copy()
    if wall_buffer_cells > 0:
        dil = binary_dilation(roi, structure=struct8, iterations=int(wall_buffer_cells))
        corridor_space = (dil & (~obs)) | roi

    wall_cells = binary_dilation(corridor_space, structure=struct8) & (~corridor_space)

    rem = wall_cells.copy()
    boxes: List[WallBox] = []
    idx = 0
    ys, xs = np.where(rem)
    while len(ys) > 0:
        iy0, ix0 = int(ys[0]), int(xs[0])
        ix1 = ix0
        while ix1 + 1 < rem.shape[1] and rem[iy0, ix1 + 1]:
            ix1 += 1
        iy1 = iy0
        while iy1 + 1 < rem.shape[0] and rem[iy1 + 1, ix0 : ix1 + 1].all():
            iy1 += 1
        rem[iy0 : iy1 + 1, ix0 : ix1 + 1] = False

        x0_c = float(wmin[0]) + float(ix0) * res
        x1_c = float(wmin[0]) + float(ix1 + 1) * res
        y0_c = float(wmin[1]) + float(iy0) * res
        y1_c = float(wmin[1]) + float(iy1 + 1) * res
        x0_i, x1_i, y0_i, y1_i = origin.carla_to_isaac_aabb(x0_c, x1_c, y0_c, y1_c)

        boxes.append(
            WallBox(
                name=f"Wall_{idx:02d}",
                x0=x0_i,
                x1=x1_i,
                y0=y0_i,
                y1=y1_i,
                z0=0.0,
                z1=float(wall_height_m),
                ix0=ix0,
                ix1=ix1,
                iy0=iy0,
                iy1=iy1,
            )
        )
        idx += 1
        ys, xs = np.where(rem)

    return boxes, corridor_space, wall_cells


def compute_corridor_bounds_isaac(
    wall_boxes: Sequence[WallBox], margin_m: float = 1.5
) -> Tuple[float, float, float, float]:
    """Return (min_x, max_x, min_y, max_y) covering all wall boxes plus margin."""
    min_x = min(b.x0 for b in wall_boxes) - float(margin_m)
    max_x = max(b.x1 for b in wall_boxes) + float(margin_m)
    min_y = min(b.y0 for b in wall_boxes) - float(margin_m)
    max_y = max(b.y1 for b in wall_boxes) + float(margin_m)
    return (min_x, max_x, min_y, max_y)


def compute_props_footprint_and_gridmap(
    assets: Dict[str, Any],
    props: Sequence[PropSpec],
    origin: SceneOriginTransform = CORNER_ORIGIN,
    wall_boxes: Optional[Sequence[WallBox]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Rasterize props into a synchronized b1b2 gridmap + continuous footprint JSON dict.

    Leaves the original FB2 assets unmodified. Uses 4-connected 1-cell (0.5 m)
    inflation matching FB2's `radius: 0.5` metadata.
    """
    wmin = assets["world_min"]
    res = float(assets["resolution"])
    roi = assets["roi_mask"] > 0
    obs_raw = assets["obstacle_raw"] > 0
    obs_inf = assets["obstacle_inflated"] > 0
    free_base = (assets["free_grid"] > 0) & roi

    h, w = roi.shape
    props_mask = np.zeros((h, w), dtype=bool)
    fp_world = assets["flow_points"]["points_world"]
    fp_grid = assets["flow_points"]["points_grid"]
    fp_isaac = [origin.carla_to_isaac_xy(p["x"], p["y"]) for p in fp_world]

    prop_entries: List[Dict[str, Any]] = []
    min_flow_dist_all = float("inf")

    for p in props:
        x0_i, x1_i, y0_i, y1_i, z0_i, z1_i = p.aabb_isaac
        x0_c, x1_c, y0_c, y1_c = origin.isaac_to_carla_aabb(x0_i, x1_i, y0_i, y1_i)
        # Cells whose open interval overlaps the prop AABB (avoid boundary epsilon spill)
        eps = 1e-6
        ix0 = max(0, int(math.floor((x0_c + eps - float(wmin[0])) / res)))
        ix1 = min(w - 1, int(math.floor((x1_c - eps - float(wmin[0])) / res)))
        iy0 = max(0, int(math.floor((y0_c + eps - float(wmin[1])) / res)))
        iy1 = min(h - 1, int(math.floor((y1_c - eps - float(wmin[1])) / res)))
        props_mask[iy0 : iy1 + 1, ix0 : ix1 + 1] = True

        cells = [
            [int(ix), int(iy)]
            for iy in range(iy0, iy1 + 1)
            for ix in range(ix0, ix1 + 1)
        ]
        # Minimum distance from prop AABB to any flow anchor
        d_flow = min(
            math.hypot(
                max(x0_i - fx, 0.0, fx - x1_i),
                max(y0_i - fy, 0.0, fy - y1_i),
            )
            for fx, fy in fp_isaac
        )
        min_flow_dist_all = min(min_flow_dist_all, d_flow)
        cx_c, cy_c = origin.isaac_to_carla_xy(p.center_xy[0], p.center_xy[1])

        prop_entries.append(
            {
                "id": p.id,
                "kind": p.kind,
                "prim_path": f"/World/Props_B1B2/{p.id}",
                "center_isaac": [float(p.center_xy[0]), float(p.center_xy[1]), 0.5 * float(p.size_xyz[2])],
                "size_xyz": [float(p.size_xyz[0]), float(p.size_xyz[1]), float(p.size_xyz[2])],
                "aabb_isaac": [float(x0_i), float(x1_i), float(y0_i), float(y1_i), float(z0_i), float(z1_i)],
                "center_carla": [float(cx_c), float(cy_c)],
                "grid_cells": cells,
                "min_dist_to_flow_anchor_m": float(d_flow),
                "collider": True,
            }
        )

    # 4-connected 1-cell (0.5 m) inflation matching FB2 radius=0.5
    struct_cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    props_inf = binary_dilation(props_mask, structure=struct_cross)

    obs_raw_b1b2 = (obs_raw | props_mask).astype(np.uint8)
    obs_inf_b1b2 = (obs_inf | props_inf).astype(np.uint8)
    occupied_b1b2 = ((obs_inf_b1b2 > 0) | (~roi)).astype(np.uint8)
    free_b1b2 = (roi & (obs_inf_b1b2 == 0)).astype(np.uint8)

    # Connectivity check on free_b1b2
    lab, n_comp = label(free_b1b2 > 0, structure=np.ones((3, 3), dtype=int))
    fp_labels = [int(lab[int(g[1]), int(g[0])]) for g in fp_grid]
    all_anchors_connected = bool(
        n_comp == 1 and len(set(fp_labels)) == 1 and fp_labels[0] > 0
    )

    # Check continuous clear main lane width at every prop cross-section
    # For each prop inside H-leg (y > 5.3) or V-leg (x > 11.6, y <= 5.3):
    # measure largest contiguous free ROI span across the corridor at the prop's slice.
    lane_checks: Dict[str, Dict[str, float]] = {}
    min_cont_main_lane_m = float("inf")
    min_grid_main_lane_m = float("inf")

    for p in props:
        x0_i, x1_i, y0_i, y1_i, _, _ = p.aabb_isaac
        cx_i, cy_i = p.center_xy
        ix_c, iy_c = origin.isaac_to_grid_ij(cx_i, cy_i, wmin, res)
        if p.id == "pillar_corner":
            # Corner diagonal clearance: outer diagonal to ROI corner (+16.642, +8.806)
            # and inner gap to inner blind-corner apex (+11.642, +5.306).
            inner_apex = (11.642196, 5.305756)
            outer_roi_corner = (16.642196, 8.805756)
            d_inner = math.hypot(x0_i - inner_apex[0], y0_i - inner_apex[1])
            d_outer = math.hypot(outer_roi_corner[0] - x1_i, outer_roi_corner[1] - y1_i)
            # Grid main lane along the diagonal slice through pillar_corner
            col_runs = _max_contiguous_run_m(free_b1b2[:, ix_c] > 0, res)
            row_runs = _max_contiguous_run_m(free_b1b2[iy_c, :] > 0, res)
            grid_main = max(col_runs, row_runs)
            lane_checks[p.id] = {
                "continuous_main_lane_m": float(d_outer),
                "continuous_secondary_lane_m": float(d_inner),
                "grid_b1b2_main_lane_m": float(grid_main),
            }
            min_cont_main_lane_m = min(min_cont_main_lane_m, d_outer)
            min_grid_main_lane_m = min(min_grid_main_lane_m, grid_main)
        elif cy_i > 5.5 and cx_i < 12.0:
            # H-leg slice (fixed ix_c, scan y)
            ys_roi = np.where(roi[:, ix_c])[0]
            roi_y_max_i = origin.grid_cell_isaac_aabb(ix_c, int(ys_roi.min()), wmin, res)[3]
            roi_y_min_i = origin.grid_cell_isaac_aabb(ix_c, int(ys_roi.max()), wmin, res)[2]
            north_gap = max(0.0, roi_y_max_i - y1_i)
            south_gap = max(0.0, y0_i - roi_y_min_i)
            cont_main = max(north_gap, south_gap)
            cont_sec = min(north_gap, south_gap)
            grid_main = _max_contiguous_run_m(free_b1b2[:, ix_c] > 0, res)
            lane_checks[p.id] = {
                "continuous_main_lane_m": float(cont_main),
                "continuous_secondary_lane_m": float(cont_sec),
                "grid_b1b2_main_lane_m": float(grid_main),
            }
            min_cont_main_lane_m = min(min_cont_main_lane_m, cont_main)
            min_grid_main_lane_m = min(min_grid_main_lane_m, grid_main)
        else:
            # V-leg slice (fixed iy_c, scan x)
            xs_roi = np.where(roi[iy_c, :])[0]
            roi_x_min_i = origin.grid_cell_isaac_aabb(int(xs_roi.min()), iy_c, wmin, res)[0]
            roi_x_max_i = origin.grid_cell_isaac_aabb(int(xs_roi.max()), iy_c, wmin, res)[1]
            east_gap = max(0.0, roi_x_max_i - x1_i)
            west_gap = max(0.0, x0_i - roi_x_min_i)
            cont_main = max(east_gap, west_gap)
            cont_sec = min(east_gap, west_gap)
            grid_main = _max_contiguous_run_m(free_b1b2[iy_c, :] > 0, res)
            lane_checks[p.id] = {
                "continuous_main_lane_m": float(cont_main),
                "continuous_secondary_lane_m": float(cont_sec),
                "grid_b1b2_main_lane_m": float(grid_main),
            }
            min_cont_main_lane_m = min(min_cont_main_lane_m, cont_main)
            min_grid_main_lane_m = min(min_grid_main_lane_m, grid_main)

    # Check zero prop AABB overlap with any free_b1b2 == 1 cell
    prop_overlap_free_b1b2 = int((props_mask & (free_b1b2 > 0)).sum())

    meta_out = dict(assets["meta"])
    meta_out["props_layer"] = {
        "name": "b1b2",
        "num_props": len(props),
        "props_mask_cells": int(props_mask.sum()),
        "inflation": "4-connected 1-cell (0.5 m)",
        "free_cells_base": int(free_base.sum()),
        "free_cells_b1b2": int(free_b1b2.sum()),
    }

    npz_dict: Dict[str, Any] = {
        "world_min": assets["world_min"],
        "world_max": assets["world_max"],
        "obstacle_raw": obs_raw_b1b2,
        "obstacle_inflated": obs_inf_b1b2,
        "occupied_grid": occupied_b1b2,
        "free_grid": free_b1b2,
        "roi_mask": assets["roi_mask"],
        "props_mask": props_mask.astype(np.uint8),
        "__meta__": np.array(json.dumps(meta_out)),
    }

    footprint_json: Dict[str, Any] = {
        "scene": "corner",
        "props_mode": "b1b2",
        "origin_transform": {
            "origin_x_carla": origin.origin_x_carla,
            "origin_y_carla": origin.origin_y_carla,
            "y_flip": origin.y_flip,
        },
        "resolution_m": res,
        "props": prop_entries,
        "lane_checks": lane_checks,
        "summary": {
            "num_props": len(props),
            "free_cells_base": int(free_base.sum()),
            "free_cells_b1b2": int(free_b1b2.sum()),
            "props_mask_cells": int(props_mask.sum()),
            "connected_components_free_b1b2": int(n_comp),
            "flow_anchor_component_labels": fp_labels,
            "all_flow_anchors_connected": all_anchors_connected,
            "prop_overlap_free_b1b2_cells": prop_overlap_free_b1b2,
            "min_dist_to_flow_anchor_m": float(min_flow_dist_all),
            "min_continuous_main_lane_m": float(min_cont_main_lane_m),
            "min_grid_b1b2_main_lane_m": float(min_grid_main_lane_m),
        },
    }

    return npz_dict, footprint_json


def _max_contiguous_run_m(mask_1d: np.ndarray, res: float) -> float:
    best = 0
    cur = 0
    for v in mask_1d:
        if v:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return float(best) * float(res)


def export_b1b2_gridmap_and_footprint(
    out_dir: str | Path,
    npz_dict: Dict[str, Any],
    footprint_json: Dict[str, Any],
) -> Tuple[Path, Path]:
    """Write gridmap_roi_b1b2.npz and props_footprint.json to out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    npz_path = out / "gridmap_roi_b1b2.npz"
    json_path = out / "props_footprint.json"
    np.savez_compressed(npz_path, **npz_dict)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(footprint_json, f, indent=2)
    return npz_path, json_path


def count_wall_roi_encroachment(
    wall_boxes: Sequence[WallBox],
    assets: Dict[str, Any],
    origin: SceneOriginTransform = CORNER_ORIGIN,
    z_band: Tuple[float, float] = (0.05, 2.5),
) -> int:
    """Count wall box vertices / interior sample points in z_band that fall strictly inside roi_mask == 1."""
    roi = assets["roi_mask"] > 0
    wmin = assets["world_min"]
    res = float(assets["resolution"])
    h, w = roi.shape
    eps = 1e-4
    hits = 0
    for b in wall_boxes:
        if b.z1 < z_band[0] or b.z0 > z_band[1]:
            continue
        # Test slightly inset corners and center of each wall box against roi_mask
        xs = [b.x0 + eps, b.x1 - eps, 0.5 * (b.x0 + b.x1)]
        ys = [b.y0 + eps, b.y1 - eps, 0.5 * (b.y0 + b.y1)]
        for xi in xs:
            for yi in ys:
                ix, iy = origin.isaac_to_grid_ij(xi, yi, wmin, res)
                if 0 <= iy < h and 0 <= ix < w and roi[iy, ix]:
                    hits += 1
    return hits


def compute_ceiling_light_positions_isaac(
    spacing_m: float = 4.0, z_m: float = 3.44
) -> List[Tuple[float, float, float]]:
    """Compute uniform overhead RectLight panel positions along both corridor centerlines."""
    pts: List[Tuple[float, float, float]] = []
    # H-leg centerline y = +8.3 m, x from -14.5 to +14.5 m
    x = -14.5
    while x <= 14.5 + 1e-6:
        pts.append((float(x), 8.3, float(z_m)))
        x += float(spacing_m)
    # V-leg centerline x = +14.6 m, y from +4.3 down to -9.0 m
    y = 4.3
    while y >= -9.0 - 1e-6:
        pts.append((14.6, float(y), float(z_m)))
        y -= float(spacing_m)
    return pts


# ---------------------------------------------------------------------------
# USD authoring (Isaac Sim / pxr imported lazily)
# ---------------------------------------------------------------------------
def _author_face_varying_uvs_and_normals(
    mesh: Any, uvs: List[Any], normals: List[Any]
) -> None:
    from pxr import Sdf, UsdGeom, Vt

    pv_api = UsdGeom.PrimvarsAPI(mesh.GetPrim())
    st = pv_api.CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
    )
    st.Set(Vt.Vec2fArray(uvs))
    mesh.CreateNormalsAttr(Vt.Vec3fArray(normals))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateSubdivisionSchemeAttr("none")


def create_uv_floor_mesh(
    stage: Any,
    path: str,
    min_xy: Sequence[float],
    max_xy: Sequence[float],
    z: float,
    cell_m: float,
    uv_scale_m: float,
    collider: bool = True,
) -> Any:
    """Create a subdivided UsdGeom.Mesh floor with world-metric faceVarying UVs and +Z normals."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    min_x, min_y = float(min_xy[0]), float(min_xy[1])
    max_x, max_y = float(max_xy[0]), float(max_xy[1])
    cols = max(1, int(math.ceil((max_x - min_x) / float(cell_m))))
    rows = max(1, int(math.ceil((max_y - min_y) / float(cell_m))))
    dx = (max_x - min_x) / cols
    dy = (max_y - min_y) / rows

    pts = [
        Gf.Vec3f(min_x + c * dx, min_y + r * dy, float(z))
        for r in range(rows + 1)
        for c in range(cols + 1)
    ]
    counts: List[int] = []
    indices: List[int] = []
    stride = cols + 1
    for r in range(rows):
        for c in range(cols):
            bl = r * stride + c
            br = bl + 1
            tl = bl + stride
            tr = tl + 1
            counts.extend((3, 3))
            indices.extend((bl, br, tr, bl, tr, tl))

    mesh = UsdGeom.Mesh.Define(stage, Sdf.Path(path))
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateExtentAttr([Gf.Vec3f(min_x, min_y, float(z)), Gf.Vec3f(max_x, max_y, float(z))])

    uvs = [
        Gf.Vec2f(float(pts[i][0]) / uv_scale_m, float(pts[i][1]) / uv_scale_m)
        for i in indices
    ]
    normals = [Gf.Vec3f(0.0, 0.0, 1.0)] * len(indices)
    _author_face_varying_uvs_and_normals(mesh, uvs, normals)

    if collider:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    return mesh.GetPrim()


def create_uv_box_mesh(
    stage: Any,
    path: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    uv_scale_m: float,
    collider: bool = True,
) -> Any:
    """Create an axis-aligned UsdGeom.Mesh box with world-metric faceVarying UVs and outward normals."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    pts = [
        Gf.Vec3f(x0, y0, z0),  # 0
        Gf.Vec3f(x1, y0, z0),  # 1
        Gf.Vec3f(x1, y1, z0),  # 2
        Gf.Vec3f(x0, y1, z0),  # 3
        Gf.Vec3f(x0, y0, z1),  # 4
        Gf.Vec3f(x1, y0, z1),  # 5
        Gf.Vec3f(x1, y1, z1),  # 6
        Gf.Vec3f(x0, y1, z1),  # 7
    ]
    quads = [
        ((0, 3, 2, 1), Gf.Vec3f(0.0, 0.0, -1.0), "xy"),  # -Z
        ((4, 5, 6, 7), Gf.Vec3f(0.0, 0.0, 1.0), "xy"),   # +Z
        ((0, 1, 5, 4), Gf.Vec3f(0.0, -1.0, 0.0), "xz"),  # -Y
        ((2, 3, 7, 6), Gf.Vec3f(0.0, 1.0, 0.0), "xz"),   # +Y
        ((0, 4, 7, 3), Gf.Vec3f(-1.0, 0.0, 0.0), "yz"),  # -X
        ((1, 2, 6, 5), Gf.Vec3f(1.0, 0.0, 0.0), "yz"),   # +X
    ]
    counts = [4] * len(quads)
    indices: List[int] = []
    uvs: List[Any] = []
    normals: List[Any] = []
    for q, nrm, plane in quads:
        for vi in q:
            indices.append(vi)
            p = pts[vi]
            if plane == "xy":
                u, v = float(p[0]) / uv_scale_m, float(p[1]) / uv_scale_m
            elif plane == "xz":
                u, v = float(p[0]) / uv_scale_m, float(p[2]) / uv_scale_m
            else:
                u, v = float(p[1]) / uv_scale_m, float(p[2]) / uv_scale_m
            uvs.append(Gf.Vec2f(u, v))
            normals.append(nrm)

    mesh = UsdGeom.Mesh.Define(stage, Sdf.Path(path))
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateExtentAttr([Gf.Vec3f(x0, y0, z0), Gf.Vec3f(x1, y1, z1)])
    _author_face_varying_uvs_and_normals(mesh, uvs, normals)

    if collider:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    return mesh.GetPrim()


def _create_or_get_material(
    stage: Any,
    mat_name: str,
    root_url: str,
    mat_cfg: Dict[str, Any],
    log: Callable[[str], None],
) -> Tuple[Any, str]:
    """Create a shared visual material (MDL with matte UsdPreviewSurface fallback)."""
    import omni.kit.commands
    from pxr import Gf, Sdf, UsdShade

    mat_path = f"/World/Materials/{mat_name}"
    existing = stage.GetPrimAtPath(mat_path)
    if existing.IsValid():
        return UsdShade.Material(existing), mat_path

    mdl_list = mat_cfg.get("mdl", []) or []
    for rel in mdl_list:
        if not rel:
            continue
        mdl_url = f"{root_url.rstrip('/')}/{rel.lstrip('/')}" if root_url else str(rel)
        sub_id = Path(rel).stem
        try:
            ok, _ = omni.kit.commands.execute(
                "CreateMdlMaterialPrimCommand",
                mtl_url=mdl_url,
                mtl_name=sub_id,
                mtl_path=mat_path,
                select_new_prim=False,
            )
            prim = stage.GetPrimAtPath(mat_path)
            if ok and prim.IsValid():
                log(f"[corner_builder] material {mat_name}: MDL {mdl_url} (sub={sub_id})")
                return UsdShade.Material(prim), mdl_url
        except Exception as exc:
            log(f"[corner_builder] material {mat_name}: CreateMdlMaterialPrimCommand failed ({mdl_url}): {exc}")

        try:
            if stage.GetPrimAtPath(mat_path).IsValid():
                stage.RemovePrim(mat_path)
            mat = UsdShade.Material.Define(stage, Sdf.Path(mat_path))
            sh = UsdShade.Shader.Define(stage, Sdf.Path(f"{mat_path}/Shader"))
            sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
            sh.SetSourceAsset(Sdf.AssetPath(mdl_url), "mdl")
            sh.SetSourceAssetSubIdentifier(sub_id, "mdl")
            mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
            log(f"[corner_builder] material {mat_name}: UsdShade MDL {mdl_url} (sub={sub_id})")
            return mat, mdl_url
        except Exception as exc:
            log(f"[corner_builder] material {mat_name}: UsdShade MDL failed ({mdl_url}): {exc}")

    albedo = mat_cfg.get("fallback_albedo", [0.5, 0.5, 0.5])
    rough = float(mat_cfg.get("roughness", 0.9))
    if stage.GetPrimAtPath(mat_path).IsValid():
        stage.RemovePrim(mat_path)
    mat = UsdShade.Material.Define(stage, Sdf.Path(mat_path))
    sh = UsdShade.Shader.Define(stage, Sdf.Path(f"{mat_path}/Shader"))
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(float(albedo[0]), float(albedo[1]), float(albedo[2]))
    )
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    log(f"[corner_builder] material {mat_name}: matte UsdPreviewSurface albedo={albedo} rough={rough}")
    return mat, f"matte:{albedo}"


def _bind_floor_physics_material(stage: Any, floor_prim: Any, phys_cfg: Dict[str, Any]) -> None:
    """Bind a PhysX physics material (multiply friction 0.8/0.6) to the floor prim."""
    from pxr import PhysxSchema, Sdf, UsdPhysics, UsdShade

    mat_path = "/World/PhysicsMaterials/FloorPhysicsMaterial"
    mat = UsdShade.Material.Define(stage, Sdf.Path(mat_path))
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(float(phys_cfg.get("floor_static_friction", 0.8)))
    pm.CreateDynamicFrictionAttr(float(phys_cfg.get("floor_dynamic_friction", 0.6)))
    pm.CreateRestitutionAttr(float(phys_cfg.get("floor_restitution", 0.0)))
    px = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
    px.CreateFrictionCombineModeAttr(str(phys_cfg.get("floor_friction_combine_mode", "multiply")))
    px.CreateRestitutionCombineModeAttr("min")
    UsdShade.MaterialBindingAPI.Apply(floor_prim).Bind(
        mat, UsdShade.Tokens.weakerThanDescendants, "physics"
    )


def _author_table_prim(
    stage: Any,
    prop: PropSpec,
    uv_scale: float,
    wood_mat: Any,
    metal_mat: Any,
) -> None:
    """Author an open-underneath 4-leg table matching prop.aabb_isaac exactly."""
    from pxr import UsdShade

    x0, x1, y0, y1, z0, z1 = prop.aabb_isaac
    root = f"/World/Props_B1B2/{prop.id}"
    stage.DefinePrim(root, "Xform")
    top_thick = 0.05
    leg_w = 0.05

    top = create_uv_box_mesh(
        stage, f"{root}/Top", x0, x1, y0, y1, z1 - top_thick, z1, uv_scale, collider=True
    )
    UsdShade.MaterialBindingAPI.Apply(top).Bind(wood_mat)

    leg_coords = [
        ("Leg_FL", x0, x0 + leg_w, y0, y0 + leg_w),
        ("Leg_FR", x1 - leg_w, x1, y0, y0 + leg_w),
        ("Leg_RL", x0, x0 + leg_w, y1 - leg_w, y1),
        ("Leg_RR", x1 - leg_w, x1, y1 - leg_w, y1),
    ]
    for lname, lx0, lx1, ly0, ly1 in leg_coords:
        lp = create_uv_box_mesh(
            stage, f"{root}/{lname}", lx0, lx1, ly0, ly1, z0, z1 - top_thick, uv_scale, collider=True
        )
        UsdShade.MaterialBindingAPI.Apply(lp).Bind(metal_mat)


def _author_chair_prim(
    stage: Any,
    prop: PropSpec,
    uv_scale: float,
    wood_mat: Any,
    metal_mat: Any,
) -> None:
    """Author a 4-leg chair (seat z=0.45 m, backrest up to z=0.85 m) matching prop.aabb_isaac."""
    from pxr import UsdShade

    x0, x1, y0, y1, z0, z1 = prop.aabb_isaac
    root = f"/World/Props_B1B2/{prop.id}"
    stage.DefinePrim(root, "Xform")
    seat_z = 0.45
    seat_thick = 0.04
    leg_w = 0.035
    back_thick = 0.04

    seat = create_uv_box_mesh(
        stage, f"{root}/Seat", x0, x1, y0, y1, seat_z - seat_thick, seat_z, uv_scale, collider=True
    )
    UsdShade.MaterialBindingAPI.Apply(seat).Bind(wood_mat)

    leg_coords = [
        ("Leg_FL", x0, x0 + leg_w, y0, y0 + leg_w),
        ("Leg_FR", x1 - leg_w, x1, y0, y0 + leg_w),
        ("Leg_RL", x0, x0 + leg_w, y1 - leg_w, y1),
        ("Leg_RR", x1 - leg_w, x1, y1 - leg_w, y1),
    ]
    for lname, lx0, lx1, ly0, ly1 in leg_coords:
        lp = create_uv_box_mesh(
            stage, f"{root}/{lname}", lx0, lx1, ly0, ly1, z0, seat_z - seat_thick, uv_scale, collider=True
        )
        UsdShade.MaterialBindingAPI.Apply(lp).Bind(metal_mat)

    # Place backrest on the opposite side of facing_yaw_deg
    yaw = prop.facing_yaw_deg % 360.0
    if 45.0 <= yaw < 135.0:       # facing +Y -> backrest at y0
        bx0, bx1, by0, by1 = x0, x1, y0, y0 + back_thick
    elif 135.0 <= yaw < 225.0:    # facing -X -> backrest at x1
        bx0, bx1, by0, by1 = x1 - back_thick, x1, y0, y1
    elif 225.0 <= yaw < 315.0:    # facing -Y -> backrest at y1
        bx0, bx1, by0, by1 = x0, x1, y1 - back_thick, y1
    else:                         # facing +X -> backrest at x0
        bx0, bx1, by0, by1 = x0, x0 + back_thick, y0, y1
    back = create_uv_box_mesh(
        stage, f"{root}/Backrest", bx0, bx1, by0, by1, seat_z, z1, uv_scale, collider=True
    )
    UsdShade.MaterialBindingAPI.Apply(back).Bind(wood_mat)


def build_corner_stage(
    stage: Any,
    cfg: Dict[str, Any],
    fb2_assets_dir: str | Path,
    props: str = "none",
    env: str = "indoor",
    root_url: str = "",
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    """Build the complete `corner` indoor USD stage on `stage` (assumed newly created).

    Returns metadata dict with wall_boxes, props_specs, materials_used, floor_bounds.
    """
    if env != "indoor":
        raise NotImplementedError(f"Only --env indoor is implemented in Step 2 (got {env!r})")
    if props not in ("none", "b1b2"):
        raise ValueError(f"--props must be 'none' or 'b1b2', got {props!r}")

    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.DefinePrim("/World", "Xform")
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")

    sc = cfg["scene"]
    origin = SceneOriginTransform(
        origin_x_carla=float(sc["origin_x_carla"]),
        origin_y_carla=float(sc["origin_y_carla"]),
        y_flip=int(sc["y_flip"]),
    )
    assets = load_corner_assets(fb2_assets_dir)
    wall_h = float(sc["wall_height_m"])
    wall_boxes, _, _ = compute_wall_boxes_isaac(
        assets, origin=origin, wall_height_m=wall_h, wall_buffer_cells=int(sc.get("wall_buffer_cells", 1))
    )
    min_x, max_x, min_y, max_y = compute_corridor_bounds_isaac(
        wall_boxes, margin_m=float(sc.get("floor_margin_m", 1.5))
    )

    # Materials
    mats_cfg = cfg["materials"]
    uv_cfg = mats_cfg["uv_scale_m"]
    materials_used: Dict[str, str] = {}
    mat_floor, materials_used["floor"] = _create_or_get_material(stage, "Floor", root_url, mats_cfg["floor"], log)
    mat_wall, materials_used["wall"] = _create_or_get_material(stage, "Wall", root_url, mats_cfg["wall"], log)
    mat_ceiling, materials_used["ceiling"] = _create_or_get_material(stage, "Ceiling", root_url, mats_cfg["ceiling"], log)
    mat_baseboard, materials_used["baseboard"] = _create_or_get_material(stage, "Baseboard", root_url, mats_cfg["baseboard"], log)

    # Floor slab
    floor_prim = create_uv_floor_mesh(
        stage,
        "/World/Floor",
        (min_x, min_y),
        (max_x, max_y),
        float(sc.get("floor_z_m", 0.0)),
        float(sc.get("floor_cell_m", 1.0)),
        float(uv_cfg.get("floor", 1.5)),
        collider=True,
    )
    UsdShade.MaterialBindingAPI.Apply(floor_prim).Bind(mat_floor)
    _bind_floor_physics_material(stage, floor_prim, cfg.get("physics", {}))

    # Walls
    stage.DefinePrim("/World/Walls", "Xform")
    wall_uv = float(uv_cfg.get("wall", 1.5))
    for wb in wall_boxes:
        wp = create_uv_box_mesh(
            stage,
            f"/World/Walls/{wb.name}",
            wb.x0,
            wb.x1,
            wb.y0,
            wb.y1,
            wb.z0,
            wb.z1,
            wall_uv,
            collider=True,
        )
        UsdShade.MaterialBindingAPI.Apply(wp).Bind(mat_wall)

    # Ceiling slab
    ceil_thick = float(sc.get("ceiling_thickness_m", 0.25))
    ceil_prim = create_uv_box_mesh(
        stage,
        "/World/Ceiling",
        min_x,
        max_x,
        min_y,
        max_y,
        wall_h,
        wall_h + ceil_thick,
        float(uv_cfg.get("ceiling", 2.0)),
        collider=True,
    )
    UsdShade.MaterialBindingAPI.Apply(ceil_prim).Bind(mat_ceiling)

    # Uniform diffuse_bright lighting
    stage.DefinePrim("/World/Lights", "Xform")
    lcfg = cfg["lighting"]
    dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/Lights/AmbientDome"))
    dome.CreateIntensityAttr(float(lcfg.get("dome_intensity", 200.0)))
    dome.CreateColorAttr(Gf.Vec3f(1.0, 0.99, 0.97))

    rect_xy = lcfg.get("rect_light_size_xy_m", [1.2, 0.6])
    light_pts = compute_ceiling_light_positions_isaac(
        spacing_m=float(lcfg.get("rect_light_spacing_m", 4.0)),
        z_m=float(lcfg.get("rect_light_z_m", wall_h - 0.06)),
    )
    for idx, (lx, ly, lz) in enumerate(light_pts):
        rl = UsdLux.RectLight.Define(stage, Sdf.Path(f"/World/Lights/CeilingPanel_{idx:02d}"))
        rl.CreateWidthAttr(float(rect_xy[0]))
        rl.CreateHeightAttr(float(rect_xy[1]))
        rl.CreateIntensityAttr(float(lcfg.get("rect_light_intensity", 1400.0)))
        rl.CreateEnableColorTemperatureAttr(True)
        rl.CreateColorTemperatureAttr(float(lcfg.get("rect_light_color_temp_k", 4000.0)))
        # Default RectLight emits along -Z in local frame -> translate only points straight down!
        UsdGeom.XformCommonAPI(rl.GetPrim()).SetTranslate(Gf.Vec3d(lx, ly, lz))

    # Optional props layer
    prop_specs: List[PropSpec] = []
    if props == "b1b2":
        stage.DefinePrim("/World/Props_B1B2", "Xform")
        mat_pillar, materials_used["pillar"] = _create_or_get_material(stage, "Pillar", root_url, mats_cfg["pillar"], log)
        mat_wood, materials_used["wood_dark"] = _create_or_get_material(stage, "WoodDark", root_url, mats_cfg["wood_dark"], log)
        mat_metal, materials_used["metal_dark"] = _create_or_get_material(stage, "MetalDark", root_url, mats_cfg["metal_dark"], log)
        pillar_uv = float(uv_cfg.get("pillar", 1.2))
        furn_uv = float(uv_cfg.get("furniture", 1.0))

        prop_specs = parse_props_from_cfg(cfg)
        for p in prop_specs:
            if p.kind == "pillar":
                x0, x1, y0, y1, z0, z1 = p.aabb_isaac
                pp = create_uv_box_mesh(
                    stage, f"/World/Props_B1B2/{p.id}", x0, x1, y0, y1, z0, z1, pillar_uv, collider=True
                )
                UsdShade.MaterialBindingAPI.Apply(pp).Bind(mat_pillar)
                # Subtle flush baseboard collar (0.002 m proud, 0.12 m tall) on pillars
                col_p = create_uv_box_mesh(
                    stage,
                    f"/World/Props_B1B2/{p.id}_collar",
                    x0 - 0.002,
                    x1 + 0.002,
                    y0 - 0.002,
                    y1 + 0.002,
                    0.0,
                    0.12,
                    pillar_uv,
                    collider=False,
                )
                UsdShade.MaterialBindingAPI.Apply(col_p).Bind(mat_baseboard)
            elif p.kind == "table":
                _author_table_prim(stage, p, furn_uv, mat_wood, mat_metal)
            elif p.kind == "chair":
                _author_chair_prim(stage, p, furn_uv, mat_wood, mat_metal)
            else:
                raise ValueError(f"Unknown prop kind: {p.kind!r}")

    return {
        "env": env,
        "props": props,
        "num_wall_boxes": len(wall_boxes),
        "num_ceiling_lights": len(light_pts),
        "num_props": len(prop_specs),
        "floor_bounds_isaac": [min_x, max_x, min_y, max_y],
        "materials_used": materials_used,
    }


def verify_stage_uvs_and_aabbs(
    stage: Any,
    props_footprint: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Programmatically verify primvars:st UVs on all Mesh prims and USD prop AABBs."""
    from pxr import Usd, UsdGeom

    mesh_total = 0
    mesh_with_uv = 0
    mesh_with_normals = 0
    missing_uv_paths: List[str] = []

    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh_total += 1
        pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        has_uv = bool(pv and pv.HasValue() and len(pv.Get()) > 0)
        if has_uv:
            mesh_with_uv += 1
        else:
            missing_uv_paths.append(str(prim.GetPath()))
        nrm = UsdGeom.Mesh(prim).GetNormalsAttr().Get()
        if nrm is not None and len(nrm) > 0:
            mesh_with_normals += 1

    aabb_max_err_m = 0.0
    aabb_details: Dict[str, float] = {}
    if props_footprint is not None:
        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        for p in props_footprint.get("props", []):
            prim = stage.GetPrimAtPath(p["prim_path"])
            if not prim.IsValid():
                aabb_details[p["id"]] = float("inf")
                aabb_max_err_m = float("inf")
                continue
            r = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
            mn, mx = r.GetMin(), r.GetMax()
            usd_aabb = np.array([mn[0], mx[0], mn[1], mx[1], mn[2], mx[2]], dtype=np.float64)
            exp_aabb = np.array(p["aabb_isaac"], dtype=np.float64)
            err = float(np.max(np.abs(usd_aabb - exp_aabb)))
            aabb_details[p["id"]] = err
            aabb_max_err_m = max(aabb_max_err_m, err)

    return {
        "mesh_total": mesh_total,
        "mesh_with_uv": mesh_with_uv,
        "mesh_with_normals": mesh_with_normals,
        "missing_uv_paths": missing_uv_paths,
        "all_meshes_have_uv": (mesh_total > 0 and mesh_with_uv == mesh_total),
        "aabb_max_err_m": aabb_max_err_m,
        "aabb_errors_m": aabb_details,
    }
