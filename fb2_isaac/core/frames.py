"""Coordinate frame contracts for Follow-Bench 2.0 in Isaac Sim.

Conventions (see DESIGN.md §4.1):
- Isaac Sim world (W): right-handed, Z-up, metres, floor at z = 0, yaw CCW-positive (+X -> +Y).
- Follow-Bench / CARLA (C): left-handed, Z-up, metres, yaw CW-positive.
  Mapping with per-scene origin (x0, y0) and y_flip = -1:
    x_i = x_c - x0
    y_i = y_flip * (y_c - y0)
    yaw_i = y_flip * yaw_c
- Camera frames:
  - USD camera local (C_usd): +X right, +Y up, -Z forward.
  - OpenCV optical (C_cv): +x right, +y down, +z forward.
  - R_w_cv = R_w_usd @ diag(1, -1, -1), det = +1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np

R_USD_TO_CV: np.ndarray = np.diag([1.0, -1.0, -1.0])


def wrap_angle_rad(angle: float) -> float:
    """Wrap angle in radians to (-pi, pi]."""
    a = (float(angle) + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if a <= -math.pi else a


@dataclass(frozen=True)
class SceneOriginTransform:
    """Rigid + reflection transform between CARLA scene coordinates and Isaac Sim world coordinates."""

    origin_x_carla: float
    origin_y_carla: float
    y_flip: int = -1

    def __post_init__(self) -> None:
        if self.y_flip not in (-1, 1):
            raise ValueError(f"y_flip must be -1 or +1, got {self.y_flip}")

    # ---- Point conversions ----
    def carla_to_isaac_xy(self, x_c: float, y_c: float) -> Tuple[float, float]:
        return (
            float(x_c) - self.origin_x_carla,
            float(self.y_flip) * (float(y_c) - self.origin_y_carla),
        )

    def isaac_to_carla_xy(self, x_i: float, y_i: float) -> Tuple[float, float]:
        return (
            float(x_i) + self.origin_x_carla,
            self.origin_y_carla + float(self.y_flip) * float(y_i),
        )

    def carla_to_isaac_xy_array(self, xy_c: np.ndarray) -> np.ndarray:
        arr = np.asarray(xy_c, dtype=np.float64)
        out = np.empty_like(arr)
        out[..., 0] = arr[..., 0] - self.origin_x_carla
        out[..., 1] = float(self.y_flip) * (arr[..., 1] - self.origin_y_carla)
        return out

    def isaac_to_carla_xy_array(self, xy_i: np.ndarray) -> np.ndarray:
        arr = np.asarray(xy_i, dtype=np.float64)
        out = np.empty_like(arr)
        out[..., 0] = arr[..., 0] + self.origin_x_carla
        out[..., 1] = self.origin_y_carla + float(self.y_flip) * arr[..., 1]
        return out

    # ---- Yaw & velocity conversions ----
    def carla_to_isaac_yaw(self, yaw_c: float) -> float:
        return wrap_angle_rad(float(self.y_flip) * float(yaw_c))

    def isaac_to_carla_yaw(self, yaw_i: float) -> float:
        return wrap_angle_rad(float(self.y_flip) * float(yaw_i))

    def carla_to_isaac_vel(
        self, vx_c: float, vy_c: float, wz_c: float = 0.0
    ) -> Tuple[float, float, float]:
        return (
            float(vx_c),
            float(self.y_flip) * float(vy_c),
            float(self.y_flip) * float(wz_c),
        )

    def isaac_to_carla_vel(
        self, vx_i: float, vy_i: float, wz_i: float = 0.0
    ) -> Tuple[float, float, float]:
        return (
            float(vx_i),
            float(self.y_flip) * float(vy_i),
            float(self.y_flip) * float(wz_i),
        )

    # ---- AABB conversions ----
    def carla_to_isaac_aabb(
        self, x0_c: float, x1_c: float, y0_c: float, y1_c: float
    ) -> Tuple[float, float, float, float]:
        ax0, ay0 = self.carla_to_isaac_xy(x0_c, y0_c)
        ax1, ay1 = self.carla_to_isaac_xy(x1_c, y1_c)
        return (min(ax0, ax1), max(ax0, ax1), min(ay0, ay1), max(ay0, ay1))

    def isaac_to_carla_aabb(
        self, x0_i: float, x1_i: float, y0_i: float, y1_i: float
    ) -> Tuple[float, float, float, float]:
        ax0, ay0 = self.isaac_to_carla_xy(x0_i, y0_i)
        ax1, ay1 = self.isaac_to_carla_xy(x1_i, y1_i)
        return (min(ax0, ax1), max(ax0, ax1), min(ay0, ay1), max(ay0, ay1))

    # ---- Grid indexing (matching FB2 ROIMap conventions) ----
    @staticmethod
    def grid_to_carla_xy(
        ix: float, iy: float, world_min: Sequence[float], resolution: float
    ) -> Tuple[float, float]:
        """Convert grid cell index (ix, iy) to CARLA world cell center."""
        res = float(resolution)
        return (
            float(world_min[0]) + (float(ix) + 0.5) * res,
            float(world_min[1]) + (float(iy) + 0.5) * res,
        )

    @staticmethod
    def carla_to_grid_ij(
        x_c: float, y_c: float, world_min: Sequence[float], resolution: float
    ) -> Tuple[int, int]:
        """Convert CARLA world (x_c, y_c) to integer grid cell (ix, iy)."""
        res = float(resolution)
        return (
            int(math.floor((float(x_c) - float(world_min[0])) / res)),
            int(math.floor((float(y_c) - float(world_min[1])) / res)),
        )

    def grid_to_isaac_xy(
        self, ix: float, iy: float, world_min: Sequence[float], resolution: float
    ) -> Tuple[float, float]:
        x_c, y_c = self.grid_to_carla_xy(ix, iy, world_min, resolution)
        return self.carla_to_isaac_xy(x_c, y_c)

    def isaac_to_grid_ij(
        self, x_i: float, y_i: float, world_min: Sequence[float], resolution: float
    ) -> Tuple[int, int]:
        x_c, y_c = self.isaac_to_carla_xy(x_i, y_i)
        return self.carla_to_grid_ij(x_c, y_c, world_min, resolution)

    def grid_cell_isaac_aabb(
        self, ix: int, iy: int, world_min: Sequence[float], resolution: float
    ) -> Tuple[float, float, float, float]:
        """Exact Isaac-world AABB (x0, x1, y0, y1) of grid cell (ix, iy)."""
        res = float(resolution)
        x0_c = float(world_min[0]) + float(ix) * res
        x1_c = x0_c + res
        y0_c = float(world_min[1]) + float(iy) * res
        y1_c = y0_c + res
        return self.carla_to_isaac_aabb(x0_c, x1_c, y0_c, y1_c)


# Canonical origin transform for FB2 corner scene.
CORNER_ORIGIN = SceneOriginTransform(origin_x_carla=76.0, origin_y_carla=45.0, y_flip=-1)


# ---- Camera optical / USD pose conversions ----
def usd_rot_to_cv_rot(R_w_usd: np.ndarray) -> np.ndarray:
    """Convert camera-to-world rotation from USD (+X right, +Y up, -Z fwd) to OpenCV (+x right, +y down, +z fwd)."""
    return np.asarray(R_w_usd, dtype=np.float64) @ R_USD_TO_CV


def cv_rot_to_usd_rot(R_w_cv: np.ndarray) -> np.ndarray:
    """Convert camera-to-world rotation from OpenCV optical frame to USD camera local frame."""
    return np.asarray(R_w_cv, dtype=np.float64) @ R_USD_TO_CV


def camera_rot_w_cv(yaw_rad: float, pitch_up_rad: float, roll_rad: float = 0.0) -> np.ndarray:
    """Build right-handed camera-to-world rotation R_{W <- C_cv} in Z-up world.

    At yaw = 0, pitch_up = 0, roll = 0:
      +z_c (optical forward) = +X_w
      +x_c (image right)     = -Y_w
      +y_c (image down)      = -Z_w
    Positive yaw rotates CCW about +Z_w; positive pitch_up pitches the optical axis upward (+Z_w);
    positive roll tilts the right side downward about +z_c.
    """
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    cp, sp = math.cos(pitch_up_rad), math.sin(pitch_up_rad)
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)

    # World Z-rotation (yaw)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Level optical basis at yaw = 0: columns are [x_c, y_c, z_c] in world
    R_base = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    # Pitch up by pitch_up_rad about local +x_c:
    # In optical frame (+x right, +y down, +z fwd), pitching nose UP rotates +z toward -y -> angle = +pitch_up_rad about +x_c!
    # Wait: right-hand rule about +x_c: thumb +x_c -> fingers curl +y -> +z, so +theta rotates +y->+z and +z->-y!
    Rx_pitch = np.array(
        [[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]],
        dtype=np.float64,
    )
    # Roll about local +z_c (optical forward): +roll rotates +x_c toward +y_c (right side down)
    Rz_roll = np.array(
        [[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return Rz @ R_base @ Rx_pitch @ Rz_roll


def camera_rot_w_usd(yaw_rad: float, pitch_up_rad: float, roll_rad: float = 0.0) -> np.ndarray:
    """Build camera-to-world rotation R_{W <- C_usd} matching camera_rot_w_cv."""
    return cv_rot_to_usd_rot(camera_rot_w_cv(yaw_rad, pitch_up_rad, roll_rad))


def tilt_angles_deg(R_w_cv: np.ndarray) -> Tuple[float, float]:
    """Return (pitch_up_deg, roll_deg) of world +Z expressed in camera optical frame.

    pitch_up_deg > 0 means the optical +z axis pitches upward (+Z world).
    """
    u = np.asarray(R_w_cv, dtype=np.float64).T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    pitch_deg = math.degrees(math.atan2(float(u[2]), float(-u[1])))
    roll_deg = math.degrees(math.atan2(float(u[0]), float(-u[1])))
    return pitch_deg, roll_deg


def rot_matrix_to_quat_wxyz(R: np.ndarray) -> Tuple[float, float, float, float]:
    """Convert a 3x3 proper rotation matrix to unit quaternion (w, x, y, z)."""
    R = np.asarray(R, dtype=np.float64)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    return (w / n, x / n, y / n, z / n)
