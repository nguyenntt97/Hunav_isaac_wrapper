#!/usr/bin/env python3
"""Step 0 Probe P5: wall time per rendered frame with N characters + a physics Go2 + annotators.

One process per N (1 / 10 / 20) and per mode:

  --mode timing   (default) N distinct adult characters driven by omni.anim.behavior.core
                  (move_to(position + v * tau) at the 10 Hz decision cadence, actual pose read back),
                  a physics Go2 (RobotPolicyRunner(get_go2_spec()), 200 Hz, [7, 7, 6] physics steps per
                  rendered frame) walking straight at 0.5 m/s with the mounted RGB-D camera, and the
                  annotators rgb, distance_to_image_plane, semantic_segmentation (per-person class
                  person_<id>, colorize False) and camera_params. All timing is in memory (no disk writes
                  inside the frame loop). Per-stage wall time: t_crowd (pose reads + move_to updates,
                  decision / non-decision frames separately), t_phys_policy, t_render_annotators (render +
                  all readbacks incl. GPU -> CPU), t_skeleton_gt (all joints and the 22 mapped SMPL-X
                  joints). At N = sem_off_compare_at_n an extra phase runs with semantic_segmentation
                  detached. Also: per-frame character jump check (root and pelvis), peak VRAM, GPU check.
  --mode visual   separate short run (not timed): Go2-camera video (+ external oblique view when
                  N >= 20) and a clip around the worst jump (if any jump > threshold).
  --mode p8diag   N = 1 character-rate diagnostic with the Step 0 P8 stepping pattern
                  (rendering_dt = physics_dt; n-1 physics-only steps + 1 render step per frame).
  --summarize     CPU only: merge the per-run JSON files into p5_summary.json / p5_summary.md.
  --selftest      CPU only: unit checks of the pure helpers.

Run on the Isaac Sim 6.2 host (one N per process):
    OMNI_KIT_ACCEPT_EULA=YES python fb2_isaac/scripts/probe_step0/p5_speed.py \
        --config fb2_isaac/configs/probe_step0_c.yaml --out-dir ~/output/isaac_step0_probe/c --n 20
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import common  # noqa: E402  (read-only shared helpers of Step 0 Part A)
from go2_metrics import quat_wxyz_to_rotmat  # noqa: E402  (read-only helper of Step 0 Part B)


STAGES = (
    "t_crowd_cmd",
    "t_phys_policy",
    "t_render",
    "t_readback",
    "t_crowd_read",
    "t_skel_all",
    "t_skel_22",
    "t_mask_split",
)


# ---------------------------------------------------------------------------
# Pure helpers (CPU-testable)
# ---------------------------------------------------------------------------


def stats_ms(values: Sequence[float]) -> Dict[str, float]:
    """Mean / p50 / p95 / p99 / max / n of a list of milliseconds."""
    a = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=np.float64)
    if a.size == 0:
        return {"n": 0, "mean": float("nan"), "p50": float("nan"), "p95": float("nan"),
                "p99": float("nan"), "max": float("nan")}
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
    }


def character_speeds(n: int, crowd_cfg: Dict[str, Any]) -> List[float]:
    if n <= 1:
        return [float(crowd_cfg.get("single_speed_mps", 1.0))]
    lo, hi = [float(v) for v in crowd_cfg["speeds_mps"]]
    return [float(v) for v in np.linspace(lo, hi, n)]


def make_lanes(n: int, crowd_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Straight back-and-forth lanes parallel to world y, one per character (no crossings)."""
    rng = np.random.default_rng(int(crowd_cfg.get("seed", 7)))
    speeds = character_speeds(n, crowd_cfg)
    # Shuffle speeds over lanes so near and far lanes mix slow and fast walkers (deterministic)
    order = rng.permutation(n) if n > 1 else np.zeros(1, dtype=int)
    centres = [float(c) for c in crowd_cfg["lane_center_y_m"]]
    lanes = []
    for i in range(n):
        v = speeds[int(order[i])]
        length = v * float(crowd_cfg["leg_duration_s"])
        x = float(crowd_cfg["lane_x0_m"]) + float(crowd_cfg["lane_spacing_m"]) * i
        yc = centres[i % len(centres)]
        a = np.array([x, yc - 0.5 * length], dtype=np.float64)
        b = np.array([x, yc + 0.5 * length], dtype=np.float64)
        u = (b - a) / max(length, 1e-9)
        s0 = float(rng.uniform(0.15, 0.85)) * length
        d0 = 1 if rng.uniform() < 0.5 else -1
        lanes.append({"index": i, "a": a, "b": b, "u": u, "length": float(length), "speed": float(v),
                      "s0": s0, "dir0": int(d0)})
    return lanes


def lane_point(lane: Dict[str, Any], s: float) -> np.ndarray:
    return lane["a"] + lane["u"] * float(s)


def lane_command(
    lane: Dict[str, Any], pos_xy: Sequence[float], direction: int, tau: float, turn_margin_s: float
) -> Tuple[int, np.ndarray, float]:
    """10 Hz command from the ACTUAL position: (new_direction, move_to target xy, along-lane s).

    The direction flips when the character is within speed * turn_margin_s of (or past) the lane end;
    the target is the lane point speed * tau ahead of the projected position (corrects lateral drift).
    """
    p = np.asarray(pos_xy, dtype=np.float64)[:2]
    s = float(np.dot(p - lane["a"], lane["u"]))
    margin = lane["speed"] * float(turn_margin_s)
    d = int(direction)
    if d > 0 and s >= lane["length"] - margin:
        d = -1
    elif d < 0 and s <= margin:
        d = 1
    target = lane_point(lane, s + d * lane["speed"] * float(tau))
    return d, target, s


def wrap_deg(a: np.ndarray) -> np.ndarray:
    return (np.asarray(a, dtype=np.float64) + 180.0) % 360.0 - 180.0


def analyze_jumps(
    root: np.ndarray,
    pelvis: np.ndarray,
    yaw_rad: np.ndarray,
    dt_true: np.ndarray,
    speeds_cmd: Sequence[float],
    names: Sequence[str],
    lanes: Sequence[Dict[str, Any]],
    thr_m: float,
    yaw_thr_deg: float,
    n_label: int,
    phase: str,
    tau: float,
) -> Dict[str, Any]:
    """Per-frame displacement / yaw-change analysis of N characters over F frames of one timed window.

    root, pelvis: (N, F, 3); yaw_rad: (N, F); dt_true: (F,) true time between frame k-1 and k (index 0
    unused). Displacements are counted from the window's second frame (k >= 1).
    """
    root = np.asarray(root, dtype=np.float64)
    pelvis = np.asarray(pelvis, dtype=np.float64)
    yaw_rad = np.asarray(yaw_rad, dtype=np.float64)
    dt_true = np.asarray(dt_true, dtype=np.float64)
    n_c, n_f = root.shape[0], root.shape[1]
    out: Dict[str, Any] = {"phase": phase, "n_characters": int(n_c), "n_frames": int(n_f),
                           "n_displacements_per_character": max(0, n_f - 1),
                           "threshold_m": thr_m, "yaw_threshold_deg": yaw_thr_deg}
    if n_f < 2:
        out["error"] = "fewer than 2 frames"
        return out

    d_root = np.linalg.norm(np.diff(root, axis=1), axis=-1)          # (N, F-1)
    d_pelv = np.linalg.norm(np.diff(pelvis, axis=1), axis=-1)        # (N, F-1)
    d_yaw = np.abs(wrap_deg(np.degrees(np.diff(yaw_rad, axis=1))))   # (N, F-1)
    dt = dt_true[1:]
    v_xy = np.linalg.norm(np.diff(root[:, :, :2], axis=1), axis=-1) / np.maximum(dt[None, :], 1e-9)

    def _block(dr: np.ndarray, dp: np.ndarray, dy: np.ndarray) -> Dict[str, Any]:
        n = int(dr.size)
        return {
            "root_max_m": float(dr.max()), "root_p99_m": float(np.percentile(dr, 99)),
            "root_n_gt_thr": int((dr > thr_m).sum()), "root_rate_gt_thr_pct": 100.0 * float((dr > thr_m).sum()) / max(n, 1),
            "pelvis_max_m": float(dp.max()), "pelvis_p99_m": float(np.percentile(dp, 99)),
            "pelvis_n_gt_thr": int((dp > thr_m).sum()), "pelvis_rate_gt_thr_pct": 100.0 * float((dp > thr_m).sum()) / max(n, 1),
            "yaw_max_deg": float(dy.max()), "yaw_n_gt_thr": int((dy > yaw_thr_deg).sum()),
            "n_samples": n,
        }

    out["pooled"] = _block(d_root, d_pelv, d_yaw)
    worst = int(np.argmax(np.maximum(d_root.max(axis=1), d_pelv.max(axis=1))))
    out["worst_character"] = {"index": worst, "name": names[worst], **_block(d_root[worst:worst + 1],
                                                                            d_pelv[worst:worst + 1],
                                                                            d_yaw[worst:worst + 1])}

    # Walking speed from the true per-frame dt vs commanded speed. "mid-lane" excludes frames within
    # max(0.5 m, speed * tau) of a lane end (turn arcs), so the ratio isolates the advance rate.
    per_char = []
    for i in range(n_c):
        lane = lanes[i]
        s_along = (root[i, 1:, :2] - lane["a"][None, :]) @ lane["u"]
        end_margin = max(0.5, lane["speed"] * tau)
        mid = (s_along > end_margin) & (s_along < lane["length"] - end_margin)
        v_mean = float(v_xy[i].mean())
        v_mid = float(v_xy[i][mid].mean()) if mid.any() else float("nan")
        per_char.append({
            "index": i, "name": names[i], "speed_cmd_mps": float(speeds_cmd[i]),
            "speed_mean_mps": v_mean, "speed_median_mps": float(np.median(v_xy[i])),
            "speed_mid_lane_mps": v_mid, "n_mid_lane_frames": int(mid.sum()),
            "ratio_mean": v_mean / float(speeds_cmd[i]),
            "ratio_mid_lane": (v_mid / float(speeds_cmd[i])) if math.isfinite(v_mid) else float("nan"),
            "root_max_m": float(d_root[i].max()), "pelvis_max_m": float(d_pelv[i].max()),
            "yaw_max_deg": float(d_yaw[i].max()),
        })
    out["per_character"] = per_char
    ratios_mid = [c["ratio_mid_lane"] for c in per_char if math.isfinite(c["ratio_mid_lane"])]
    out["speed_ratio_mid_lane_mean"] = float(np.mean(ratios_mid)) if ratios_mid else float("nan")
    out["speed_ratio_mid_lane_min"] = float(np.min(ratios_mid)) if ratios_mid else float("nan")
    out["speed_ratio_mid_lane_max"] = float(np.max(ratios_mid)) if ratios_mid else float("nan")
    out["speed_ratio_mean_all_frames"] = float(np.mean([c["ratio_mean"] for c in per_char]))

    jumps = []
    for i in range(n_c):
        for k in range(n_f - 1):
            if d_root[i, k] > thr_m or d_pelv[i, k] > thr_m or d_yaw[i, k] > yaw_thr_deg:
                jumps.append({"N": n_label, "phase": phase, "character_index": i, "character": names[i],
                              "frame": k + 1, "root_jump_m": float(d_root[i, k]),
                              "pelvis_jump_m": float(d_pelv[i, k]), "yaw_jump_deg": float(d_yaw[i, k])})
    out["jump_frames"] = jumps
    out["worst_jump"] = (max(jumps, key=lambda j: max(j["root_jump_m"], j["pelvis_jump_m"])) if jumps else None)
    return out


def _selftest() -> int:
    crowd = {"speeds_mps": [0.5, 1.5], "single_speed_mps": 1.0, "leg_duration_s": 3.0, "lane_x0_m": 2.0,
             "lane_spacing_m": 0.55, "lane_center_y_m": [-0.6, 0.6], "seed": 7}
    lanes = make_lanes(20, crowd)
    assert len(lanes) == 20
    assert abs(min(l["speed"] for l in lanes) - 0.5) < 1e-9 and abs(max(l["speed"] for l in lanes) - 1.5) < 1e-9
    assert all(abs(l["b"][0] - l["a"][0]) < 1e-12 for l in lanes)
    lane = lanes[0]
    d, tgt, s = lane_command(lane, lane_point(lane, lane["length"] - 0.01), +1, 0.8, 0.1)
    assert d == -1 and s > lane["length"] - 0.02 and float(np.dot(tgt - lane["a"], lane["u"])) < s
    d, tgt, s = lane_command(lane, lane_point(lane, 0.5 * lane["length"]) + np.array([0.2, 0.0]), +1, 0.8, 0.1)
    assert d == 1 and abs(tgt[0] - lane["a"][0]) < 1e-9  # lateral drift corrected on the lane line
    # Jump analysis on a synthetic straight walk with one injected 0.3 m jump and one 90 deg yaw snap
    f = 60
    dt = np.array([0.0] + [0.035, 0.035, 0.030] * 20)[:f]
    t = np.cumsum(dt)
    v = 1.0
    lane1 = {"a": np.array([0.0, -10.0]), "u": np.array([0.0, 1.0]), "length": 20.0, "speed": v}
    root = np.zeros((1, f, 3))
    root[0, :, 1] = -5.0 + v * t
    root[0, 30:, 1] += 0.3
    pelvis = root.copy()
    pelvis[0, :, 2] = 0.95
    yaw = np.zeros((1, f))
    yaw[0, 40:] = math.pi / 2
    res = analyze_jumps(root, pelvis, yaw, dt, [v], ["c0"], [lane1], 0.10, 30.0, 1, "test", 0.8)
    assert res["pooled"]["root_n_gt_thr"] == 1 and res["pooled"]["pelvis_n_gt_thr"] == 1, res["pooled"]
    assert res["pooled"]["yaw_n_gt_thr"] == 1 and abs(res["pooled"]["yaw_max_deg"] - 90.0) < 1e-6
    assert len(res["jump_frames"]) == 2 and res["jump_frames"][0]["frame"] == 30
    assert abs(res["per_character"][0]["speed_median_mps"] - 1.0) < 1e-6
    s = stats_ms([1.0, 2.0, 3.0, 4.0])
    assert abs(s["mean"] - 2.5) < 1e-12 and s["n"] == 4
    print("[P5] selftest OK")
    return 0


# ---------------------------------------------------------------------------
# GPU / VRAM helpers (outside the timed loop)
# ---------------------------------------------------------------------------


def _run_cmd(cmd: List[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
    except Exception as exc:  # pragma: no cover - host dependent
        return f"ERROR: {exc}"


def nvidia_smi_snapshot() -> Dict[str, Any]:
    """Per-GPU memory and the GPU indices on which this process appears (graphics or compute)."""
    gpus = []
    for line in _run_cmd(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu",
                          "--format=csv,noheader,nounits"]).strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 6:
            gpus.append({"index": int(parts[0]), "uuid": parts[1], "name": parts[2],
                         "memory_used_mib": float(parts[3]), "memory_total_mib": float(parts[4]),
                         "util_pct": float(parts[5]) if parts[5].replace(".", "").isdigit() else parts[5]})
    pid = os.getpid()
    on_gpus = []
    proc_mem = {}
    for line in _run_cmd(["nvidia-smi"]).splitlines():
        m = re.match(r"\|\s+(\d+)\s+\S+\s+\S+\s+(\d+)\s+(\S+)\s+.*?(\d+)MiB\s*\|", line)
        if m and int(m.group(2)) == pid:
            gi = int(m.group(1))
            on_gpus.append(gi)
            proc_mem[str(gi)] = proc_mem.get(str(gi), 0.0) + float(m.group(4))
    return {"t_unix": time.time(), "gpus": gpus, "pid": pid, "process_on_gpus": sorted(set(on_gpus)),
            "process_mem_mib_by_gpu": proc_mem}


class NvmlSampler:
    """Background sampler of GPU memory (pynvml if available). Cheap calls only; no subprocesses."""

    def __init__(self, hz: float, gpu_index: int = 0) -> None:
        self.hz = float(hz)
        self.gpu_index = int(gpu_index)
        self.ok = False
        self.err: Optional[str] = None
        self.max_gpu_used_mib = 0.0
        self.max_proc_mib = 0.0
        self.n_samples = 0
        self._stop = threading.Event()
        self._thr: Optional[threading.Thread] = None
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._nv = pynvml
            self._h = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            self.ok = True
        except Exception as exc:  # pragma: no cover - host dependent
            self.err = str(exc)

    def _sample(self) -> None:
        nv = self._nv
        mem = nv.nvmlDeviceGetMemoryInfo(self._h)
        self.max_gpu_used_mib = max(self.max_gpu_used_mib, mem.used / 2**20)
        pid = os.getpid()
        tot = 0.0
        for fn in ("nvmlDeviceGetGraphicsRunningProcesses", "nvmlDeviceGetComputeRunningProcesses"):
            try:
                for p in getattr(nv, fn)(self._h):
                    if int(p.pid) == pid and p.usedGpuMemory is not None:
                        tot += p.usedGpuMemory / 2**20
            except Exception:
                pass
        self.max_proc_mib = max(self.max_proc_mib, tot)
        self.n_samples += 1

    def _loop(self) -> None:
        while not self._stop.wait(1.0 / max(self.hz, 0.1)):
            try:
                self._sample()
            except Exception as exc:  # pragma: no cover
                self.err = str(exc)

    def start(self) -> None:
        if self.ok and self._thr is None:
            self._thr = threading.Thread(target=self._loop, daemon=True)
            self._thr.start()

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thr is not None:
            self._thr.join(timeout=2.0)
        return {"pynvml_ok": self.ok, "error": self.err, "n_samples": self.n_samples,
                "max_gpu_memory_used_mib": self.max_gpu_used_mib,
                "max_process_memory_mib": self.max_proc_mib, "gpu_index": self.gpu_index}


class SmiLogger:
    """Fallback when pynvml is missing: ONE nvidia-smi process started before the app boots
    (`nvidia-smi --query-gpu=... -lms <ms>` writing to a file), so the large Kit process never forks
    inside the timed loop. Reports the max memory.used per GPU over the window [t_start, t_end]."""

    def __init__(self, path: Path, period_ms: int = 250) -> None:
        self.path = Path(path)
        self.proc = None
        self.err: Optional[str] = None
        try:
            self._fh = open(self.path, "w", encoding="utf-8")
            self.proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=timestamp,index,memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits", f"-lms={int(period_ms)}"],
                stdout=self._fh, stderr=subprocess.DEVNULL)
        except Exception as exc:  # pragma: no cover
            self.err = str(exc)

    def stop(self) -> Dict[str, Any]:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
            self._fh.close()
        mx: Dict[str, float] = {}
        n = 0
        try:
            for line in self.path.read_text(encoding="utf-8").splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3 and parts[1].isdigit():
                    mx[parts[1]] = max(mx.get(parts[1], 0.0), float(parts[2]))
                    n += 1
        except Exception as exc:  # pragma: no cover
            self.err = str(exc)
        return {"source": "nvidia-smi -lms (whole process lifetime incl. boot)", "n_samples": n,
                "max_memory_used_mib_by_gpu": mx, "error": self.err, "log": str(self.path)}


# ---------------------------------------------------------------------------
# Isaac Sim helpers
# ---------------------------------------------------------------------------


def _deinstance(stage: Any, root_path: str) -> int:
    from pxr import Usd

    root = stage.GetPrimAtPath(root_path)
    n = 0
    if root and root.IsValid():
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if prim.IsInstance():
                prim.SetInstanceable(False)
                n += 1
    return n


def _find_base_link(stage: Any, root_path: str) -> str:
    from pxr import Usd, UsdPhysics

    for suffix in ("/base", "/trunk"):
        p = stage.GetPrimAtPath(root_path + suffix)
        if p and p.IsValid():
            return str(p.GetPath())
    root = stage.GetPrimAtPath(root_path)
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return str(prim.GetPath())
    return root_path


def _bind_floor_friction(stage: Any, st_cfg: Dict[str, Any]) -> None:
    from pxr import UsdPhysics, UsdShade

    prim = stage.GetPrimAtPath("/World/Floor")
    mat = UsdShade.Material.Define(stage, "/World/Looks/FloorPhysicsMaterial")
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr().Set(float(st_cfg.get("floor_static_friction", 1.0)))
    pm.CreateDynamicFrictionAttr().Set(float(st_cfg.get("floor_dynamic_friction", 1.0)))
    pm.CreateRestitutionAttr().Set(float(st_cfg.get("floor_restitution", 0.0)))
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose="physics"
    )


def _define_external_camera(stage: Any, ext_cfg: Dict[str, Any]) -> str:
    from pxr import Gf, UsdGeom

    path = "/World/ExternalCam"
    cam = UsdGeom.Camera.Define(stage, path)
    w, h = float(ext_cfg["width"]), float(ext_cfg["height"])
    ha = float(ext_cfg["horizontal_aperture_mm"])
    cam.CreateFocalLengthAttr().Set(float(ext_cfg["focal_length_mm"]))
    cam.CreateHorizontalApertureAttr().Set(ha)
    cam.CreateVerticalApertureAttr().Set(ha * h / w)
    cam.CreateClippingRangeAttr().Set(Gf.Vec2f(0.05, 200.0))
    eye = Gf.Vec3d(*[float(v) for v in ext_cfg["eye"]])
    tgt = Gf.Vec3d(*[float(v) for v in ext_cfg["target"]])
    view = Gf.Matrix4d().SetLookAt(eye, tgt, Gf.Vec3d(0.0, 0.0, 1.0))
    xf = UsdGeom.Xformable(cam.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(view.GetInverse())
    return path


def _to_np(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.asarray(x)


def _person_masks(sem: Any) -> Tuple[Dict[int, int], Dict[int, np.ndarray]]:
    """Split a semantic_segmentation (colorize False) result into per-person boolean masks."""
    img, id_map = common.parse_instance_segmentation(sem)
    counts: Dict[int, int] = {}
    masks: Dict[int, np.ndarray] = {}
    for sid, label in id_map.items():
        m = re.search(r"person_(\d+)", str(label))
        if not m:
            continue
        pid = int(m.group(1))
        mk = img == sid
        masks[pid] = mk
        counts[pid] = int(mk.sum())
    return counts, masks


# ---------------------------------------------------------------------------
# Main probe
# ---------------------------------------------------------------------------


def run_probe(cfg: Dict[str, Any], args: argparse.Namespace, out_dir: Path) -> Dict[str, Any]:
    logs: List[str] = []

    def log(msg: str) -> None:
        line = f"[P5] {msg}"
        print(line, flush=True)
        logs.append(line)

    mode = args.mode
    n_chars = 1 if mode == "p8diag" else int(args.n)
    tag = f"{mode}_n{n_chars}"
    stepping = "p8_style" if mode == "p8diag" else str(cfg["timing"]["stepping"])
    run_cfg = cfg["run"]
    crowd_cfg = cfg["crowd"]
    cam_cfg = cfg["camera"]
    tau = float(crowd_cfg["tau_s"])
    physics_hz = int(cfg["timing"]["physics_hz"])
    pdt = 1.0 / float(physics_hz)
    cadence = [int(c) for c in cfg["timing"]["render_cadence"]]
    fps = int(cfg["sim"]["render_hz"])
    stride = max(1, int(round(fps / float(cfg["sim"]["crowd_hz"]))))
    do_sync = bool(cfg["timing"].get("cuda_sync_stage_boundaries", True))

    result: Dict[str, Any] = {"mode": mode, "n_characters": n_chars, "stepping": stepping, "tau_s": tau,
                              "physics_hz": physics_hz, "render_cadence": cadence, "crowd_stride": stride}
    result["nvidia_smi_before_boot"] = nvidia_smi_snapshot()
    smi_logger = SmiLogger(out_dir / f"p5_{tag}_nvidia_smi.csv", int(1000.0 / float(run_cfg.get("nvml_sample_hz", 4.0))))

    app = common.boot_simulation_app(cfg, extensions=common.BEHAVIOR_EXTENSIONS + ("isaacsim.robot.policy.examples",))
    sampler: Optional[NvmlSampler] = None
    try:
        import carb
        import omni.anim.behavior.core as bh
        import omni.kit.commands
        import omni.replicator.core as rep
        import omni.timeline
        import torch
        from pxr import Sdf, UsdSkel
        from isaacsim.core.api import World
        from isaacsim.core.simulation_manager import IsaacEvents, SimulationManager
        from isaacsim.robot.policy.examples import RobotPolicyRunner, get_go2_spec

        try:
            from isaacsim.core.version import get_version

            result["isaac_kit_version"] = list(get_version())
        except Exception as exc:
            result["isaac_kit_version"] = f"unavailable: {exc}"
        try:
            from importlib.metadata import version as _pkg_version

            result["isaacsim_pip_version"] = _pkg_version("isaacsim")
        except Exception as exc:
            result["isaacsim_pip_version"] = f"unavailable: {exc}"
        result["torch_version"] = str(torch.__version__)
        result["torch_device_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None

        root = common.get_assets_root()
        result["assets_root"] = root

        # ---- Stage: Part A P2 stage (Mesh floor + wall + lights) + navmesh ----
        stage = common.build_base_stage(cfg)
        _bind_floor_friction(stage, cfg["stage"])
        common.wait_stage_loaded(app, min_updates=10)
        nav = common.configure_and_bake_navmesh(stage, cfg, app)
        result["navmesh"] = nav
        if not nav["success"]:
            raise RuntimeError("navmesh bake failed")
        lib_path = common.load_motion_library(stage, root, cfg)

        # ---- Characters ----
        entries = [str(c) for c in cfg["assets"]["characters"][:n_chars]]
        names = [e.split("/")[0] for e in entries]
        urls = [(f"{root}/{cfg['assets']['characters_dir'].strip('/')}/{e}" if "/" in e
                 else common.resolve_character_url(root, e, cfg)) for e in entries]
        result["character_urls"] = urls
        if len(names) < n_chars:
            raise RuntimeError(f"only {len(names)} characters configured, N = {n_chars} requested")
        lanes = make_lanes(n_chars, crowd_cfg)
        char_prims = []
        for i, name in enumerate(names):
            prim = stage.DefinePrim(f"/World/Walker_{i:02d}", "Xform")
            prim.GetPayloads().AddPayload(urls[i])
            common.add_semantic_label(prim, f"person_{i}")
            char_prims.append(prim)
        t_load0 = time.perf_counter()
        common.wait_stage_loaded(app, min_updates=20, max_updates=3000)
        result["character_load_s"] = time.perf_counter() - t_load0
        skelroots, skeletons = [], []
        for i, prim in enumerate(char_prims):
            sr, sk = common.find_skelroot_and_skeleton(prim)
            if sr is None or sk is None:
                raise RuntimeError(f"no SkelRoot / Skeleton under {names[i]}")
            skelroots.append(sr)
            skeletons.append(sk)
        omni.kit.commands.execute(
            "ApplyBehaviorAgentAPICommand",
            skelroot_prim_paths=[Sdf.Path(sr.GetPath().pathString) for sr in skelroots],
            motion_library_prim_path=Sdf.Path(lib_path),
            motion_library_skeleton_rig="Human",
        )
        for _ in range(10):
            app.update()

        joint_names = [list(UsdSkel.Skeleton(sk).GetJointsAttr().Get() or []) for sk in skeletons]
        idx_all, idx_22, idx_pelvis = [], [], []
        for jn in joint_names:
            mp = common.map_joints_to_smplx(jn)
            pos = {n: k for k, n in enumerate(jn)}
            idx_all.append(list(range(len(jn))))
            idx_22.append([pos[mp[j]] for j in common.SMPLX_BODY_JOINTS if mp.get(j) in pos])
            pel = [k for k, n in enumerate(jn) if n.endswith(str(run_cfg["pelvis_joint_suffix"]))]
            if not pel:
                raise RuntimeError(f"pelvis joint {run_cfg['pelvis_joint_suffix']} not found")
            idx_pelvis.append(pel[0])
        result["joints_per_character"] = [len(j) for j in joint_names]
        result["smplx22_mapped_per_character"] = [len(j) for j in idx_22]

        # ---- World (200 Hz GPU physics) + Go2 ----
        SimulationManager.set_backend("torch")
        SimulationManager.set_physics_sim_device("cuda")
        rendering_dt = pdt if stepping == "p8_style" else 1.0 / float(fps)
        world = World(stage_units_in_meters=1.0, physics_dt=pdt, rendering_dt=rendering_dt,
                      backend="torch", device="cuda", physics_prim_path="/World/PhysicsScene")
        rob = cfg["robot"]
        go2_url = f"{root}/{cfg['assets']['go2_usd']}"
        spec = get_go2_spec(usd_path=go2_url)
        runner = RobotPolicyRunner(spec, prim_path=rob["prim_path"], position=[float(v) for v in rob["spawn_pos"]],
                                   orientation=[float(v) for v in rob["spawn_quat_wxyz"]])
        runner.spawn()
        result["go2_deinstanced_prims"] = _deinstance(stage, rob["prim_path"])
        base_path = _find_base_link(stage, rob["prim_path"])
        mount_z = float(cam_cfg["height_above_floor_m"]) - float(cam_cfg["walking_base_z_m"])
        mount_xyz = np.array([float(cam_cfg["mount_x_m"]), float(cam_cfg.get("mount_y_m", 0.0)), mount_z])
        cam_path = f"{base_path}/D435i"
        common.create_d435i_camera(stage, cam_path, cam_cfg, position_local=tuple(mount_xyz),
                                   pitch_up_deg=float(cam_cfg["pitch_up_deg"]),
                                   roll_deg=float(cam_cfg.get("roll_deg", 0.0)))
        R_b_usd, _ = common.camera_rotation_world_from_mount(float(cam_cfg["pitch_up_deg"]),
                                                             float(cam_cfg.get("roll_deg", 0.0)), 0.0)
        K = common.intrinsics_matrix(cam_cfg)
        result["camera_mount"] = {"base_link": base_path, "camera_prim": cam_path,
                                  "mount_local_xyz_m": mount_xyz.tolist()}

        W, H = int(cam_cfg["width"]), int(cam_cfg["height"])
        rp = rep.create.render_product(cam_path, (W, H))
        ann_rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        ann_dep = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        ann_sem = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False})
        ann_cam = rep.AnnotatorRegistry.get_annotator("camera_params")
        for a in (ann_rgb, ann_dep, ann_sem, ann_cam):
            a.attach(rp)
        sem_attached = True
        ann_ext = None
        if mode == "visual" and n_chars >= 20:
            ext_cfg = cfg["external_camera"]
            ext_path = _define_external_camera(stage, ext_cfg)
            rp_ext = rep.create.render_product(ext_path, (int(ext_cfg["width"]), int(ext_cfg["height"])))
            ann_ext = rep.AnnotatorRegistry.get_annotator("rgb")
            ann_ext.attach(rp_ext)
        for _ in range(10):
            app.update()

        # ---- Physics callback: policy runs at every physics step ----
        cb = {"ready": False, "cmd": [0.0, 0.0, 0.0], "steps": 0, "failed": False, "error": None}

        def _on_physics_step(dt: float, _ctx: Any = None) -> None:
            if cb["failed"] or runner.articulation is None:
                return
            try:
                if not cb["ready"]:
                    runner.restart_from_default_state(cb["cmd"])
                    cb["ready"] = True
                else:
                    runner.step(dt, cb["cmd"])
                cb["steps"] += 1
            except Exception:
                cb["failed"] = True
                cb["error"] = traceback.format_exc()

        cb_id = SimulationManager.register_callback(_on_physics_step, IsaacEvents.POST_PHYSICS_STEP)
        world.reset()

        timeline = omni.timeline.get_timeline_interface()
        bh_iface = bh.acquire_interface()
        bh_iface.set_random_seed(int(crowd_cfg.get("seed", 7)))
        agents: List[Any] = [None] * n_chars
        for _ in range(400):
            world.render()
            for i, sr in enumerate(skelroots):
                if agents[i] is None:
                    agents[i] = bh_iface.get_agent(sr.GetPath().pathString)
            if all(a is not None for a in agents):
                break
        if any(a is None for a in agents):
            raise RuntimeError(f"get_agent returned None for {[names[i] for i, a in enumerate(agents) if a is None]}")
        for a in agents:
            a.set_obstacle_avoidance_enabled(False)
            a.set_auto_avoidance_enabled(False)

        try:
            from omni.kit.loop import _loop as omni_loop

            loop_runner = omni_loop.acquire_loop_interface()
        except Exception as exc:
            loop_runner = None
            log(f"WARNING: loop runner unavailable ({exc}); frame_step uses the fixed rendering_dt")
        result["loop_runner_available"] = loop_runner is not None

        # ---- Teleport characters to their lane start ----
        dirs = []
        for i, a in enumerate(agents):
            ln = lanes[i]
            p0 = lane_point(ln, ln["s0"])
            fwd = ln["u"] * ln["dir0"]
            a.teleport(carb.Float3(float(p0[0]), float(p0[1]), 0.0), carb.Float3(float(fwd[0]), float(fwd[1]), 0.0))
            dirs.append(int(ln["dir0"]))

        f3 = carb.Float3(0.0, 0.0, 0.0)
        f4 = carb.Float4(0.0, 0.0, 0.0, 1.0)

        def read_root(a: Any) -> Tuple[np.ndarray, float]:
            wt = a.get_world_translation()
            wr = a.get_world_rotation()
            return (np.array([float(wt[0]), float(wt[1]), float(wt[2])]),
                    common.quat_xyzw_to_yaw([wr[0], wr[1], wr[2], wr[3]]))

        def read_joints(a: Any, idxs: Sequence[int]) -> np.ndarray:
            out = np.empty((len(idxs), 3), dtype=np.float64)
            for k, j in enumerate(idxs):
                a.get_joint_world_transform(j, f3, f4)
                out[k, 0] = f3.x
                out[k, 1] = f3.y
                out[k, 2] = f3.z
            return out

        def robot_pose() -> Tuple[np.ndarray, np.ndarray]:
            pos, quat = runner.articulation.get_world_poses()
            return _to_np(pos)[0].astype(np.float64), _to_np(quat)[0].astype(np.float64)

        def cam_pose_cv(p: np.ndarray, q_wxyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            R_w_b = quat_wxyz_to_rotmat(q_wxyz)
            return common.usd_to_cv_rotation(R_w_b @ R_b_usd), p + R_w_b @ mount_xyz

        def sync() -> None:
            if do_sync and torch.cuda.is_available():
                torch.cuda.synchronize()

        state = {"g": 0, "last_n": None, "last_root": [read_root(a)[0] for a in agents]}

        def step_frame(command_crowd: bool, rec: Optional[Dict[str, Any]], keep_rgb: Optional[List[np.ndarray]],
                       ext_frames: Optional[List[np.ndarray]], sync_rows: Optional[List[Dict[str, Any]]],
                       prev_sync: Dict[str, Any]) -> None:
            g = state["g"]
            n = cadence[g % len(cadence)]
            decision = (g % stride == 0)
            steps0 = cb["steps"]
            tl0 = float(timeline.get_current_time())
            t0 = time.perf_counter()
            # (1) crowd decisions: 10 Hz, from the actual pose read after the previous render
            if command_crowd and decision:
                for i, a in enumerate(agents):
                    d, tgt, _ = lane_command(lanes[i], state["last_root"][i], dirs[i], tau,
                                             float(crowd_cfg["turn_margin_s"]))
                    dirs[i] = d
                    a.set_speed(float(lanes[i]["speed"]))
                    a.move_to(carb.Float3(float(tgt[0]), float(tgt[1]), 0.0), False)
            t1 = time.perf_counter()
            # (2) physics + policy (n physics steps; the policy runs in the physics callback)
            n_phys_only = n if stepping == "frame_step" else n - 1
            for _ in range(n_phys_only):
                world.step(render=False)
            sync()
            t2 = time.perf_counter()
            # (3) render (+ the last physics step in p8_style)
            if stepping == "frame_step":
                if loop_runner is not None and state["last_n"] != n:
                    loop_runner.set_manual_step_size(n * pdt)
                    state["last_n"] = n
                world.render()
            else:
                world.step(render=True)
            t3 = time.perf_counter()
            rgb = _to_np(ann_rgb.get_data())
            dep = _to_np(ann_dep.get_data())
            sem = ann_sem.get_data() if sem_attached else None
            sem_img = _to_np(sem["data"]) if isinstance(sem, dict) else (None if sem is None else _to_np(sem))
            camp = ann_cam.get_data()
            t4 = time.perf_counter()
            # (4) crowd pose read-back (GT export + jump check)
            roots = [read_root(a) for a in agents]
            t5 = time.perf_counter()
            # (5) skeleton GT: all joints, then the 22 mapped SMPL-X joints
            sk_all = [read_joints(a, idx_all[i]) for i, a in enumerate(agents)]
            t6 = time.perf_counter()
            sk_22 = [read_joints(a, idx_22[i]) for i, a in enumerate(agents)]
            t7 = time.perf_counter()
            # (6) per-person mask split (export-side post-processing; reported separately)
            counts, masks = (_person_masks(sem) if sem is not None else ({}, {}))
            t8 = time.perf_counter()

            state["last_root"] = [r[0] for r in roots]
            if cb["failed"]:
                raise RuntimeError(f"policy callback failed:\n{cb['error']}")
            state["g"] = g + 1
            if rec is None:
                return
            n_steps = cb["steps"] - steps0
            rp_pos, rp_q = robot_pose()
            rec["n_substeps"].append(n)
            rec["phys_callbacks"].append(n_steps)
            rec["timeline_dt"].append(float(timeline.get_current_time()) - tl0)
            rec["decision"].append(bool(decision))
            for key, val in (("t_crowd_cmd", t1 - t0), ("t_phys_policy", t2 - t1), ("t_render", t3 - t2),
                             ("t_readback", t4 - t3), ("t_crowd_read", t5 - t4), ("t_skel_all", t6 - t5),
                             ("t_skel_22", t7 - t6), ("t_mask_split", t8 - t7)):
                rec[key].append(1000.0 * val)
            rec["root"].append(np.stack([r[0] for r in roots]))
            rec["yaw"].append(np.array([r[1] for r in roots]))
            rec["pelvis"].append(np.stack([sk_all[i][idx_pelvis[i]] for i in range(n_chars)]))
            rec["robot_pos"].append(rp_pos)
            rec["robot_quat"].append(rp_q)
            rec["mask_px"].append([int(counts.get(i, 0)) for i in range(n_chars)])
            rec["rgb_shape"] = list(rgb.shape)
            rec["depth_shape"] = list(dep.shape)
            rec["sem_shape"] = None if sem_img is None else list(sem_img.shape)
            rec["camera_params_keys"] = sorted(camp.keys()) if isinstance(camp, dict) else str(type(camp))
            if keep_rgb is not None:
                keep_rgb.append(np.ascontiguousarray(rgb[..., :3]).astype(np.uint8))
            if ext_frames is not None and ann_ext is not None:
                ext_frames.append(np.ascontiguousarray(_to_np(ann_ext.get_data())[..., :3]).astype(np.uint8))
            # Mask / pose sync diagnostic (outside the timed stages)
            R_cv, t_cv = cam_pose_cv(rp_pos, rp_q)
            if sync_rows is not None and masks and (len(rec["n_substeps"]) % int(run_cfg["sync_check_every"]) == 0) \
                    and prev_sync.get("sk_22") is not None:
                for i in range(n_chars):
                    mk = masks.get(i)
                    if mk is None or mk.sum() < 150:
                        continue
                    fr = {}
                    for lbl, pts, Rc, tc in (("current", sk_22[i], R_cv, t_cv),
                                             ("previous", prev_sync["sk_22"][i], prev_sync["R"], prev_sync["t"])):
                        uv, z = common.project_points_cv(pts, K, Rc, tc)
                        ok = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] <= W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= H - 1)
                        if ok.sum() < 5:
                            fr = {}
                            break
                        ui = np.clip(np.round(uv[ok, 0]).astype(int), 0, W - 1)
                        vi = np.clip(np.round(uv[ok, 1]).astype(int), 0, H - 1)
                        fr[lbl] = float(mk[vi, ui].mean())
                    if fr:
                        sync_rows.append({"frame": len(rec["n_substeps"]) - 1, "character": i,
                                          "mask_px": int(mk.sum()), **fr})
            prev_sync["sk_22"] = sk_22
            prev_sync["R"] = R_cv
            prev_sync["t"] = t_cv

        def new_rec() -> Dict[str, Any]:
            r: Dict[str, Any] = {k: [] for k in STAGES}
            for k in ("n_substeps", "phys_callbacks", "timeline_dt", "decision", "root", "yaw", "pelvis",
                      "robot_pos", "robot_quat", "mask_px"):
                r[k] = []
            return r

        # ---- Settle: robot zero command, characters standing after teleport ----
        n_settle = max(int(round(float(rob["settle_s"]) * fps)), int(crowd_cfg["settle_frames"]))
        cb["cmd"] = [0.0, 0.0, 0.0]
        for _ in range(n_settle):
            step_frame(False, None, None, None, None, {})
        p_set, _ = robot_pose()
        result["robot_settled_base_z_m"] = float(p_set[2])
        log(f"settled {n_settle} frames; robot base z = {p_set[2]:.3f} m; physics callbacks = {cb['steps']}")
        cb["cmd"] = [float(v) for v in rob["command"]]

        # ---- Phases ----
        warm = int(run_cfg["warmup_frames"])
        timed = int(run_cfg["timed_frames"])
        phases: List[Tuple[str, int, int, bool]] = []
        if mode == "timing":
            phases.append(("sem_on", warm, timed, True))
            if n_chars == int(run_cfg.get("sem_off_compare_at_n", 20)):
                phases.append(("sem_off", warm, timed, False))
        elif mode == "visual":
            phases.append(("visual", 0, int(run_cfg["visual_frames"]), True))
        else:
            phases.append(("p8diag", warm, int(run_cfg["p8diag_frames"]) - warm, True))

        sampler = NvmlSampler(float(run_cfg.get("nvml_sample_hz", 4.0)), int(cfg["sim"]["active_gpu"]))
        sampler.start()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        result["phases"] = {}
        npz: Dict[str, np.ndarray] = {}
        for ph_name, n_warm, n_timed, sem_on in phases:
            if not sem_on and sem_attached:
                ann_sem.detach()
                sem_attached = False
                for _ in range(3):
                    app.update()  # graph rebuild outside any timed frame (robot / timeline do not advance)
            for _ in range(n_warm):
                step_frame(True, None, None, None, None, {})
            rec = new_rec()
            keep = [] if (mode == "visual" or (bool(run_cfg.get("keep_rgb_for_jump_clip", True)) and ph_name == "sem_on")) else None
            ext_frames: Optional[List[np.ndarray]] = [] if ann_ext is not None else None
            sync_rows: List[Dict[str, Any]] = []
            prev_sync: Dict[str, Any] = {}
            g_start = state["g"]
            t_ph0 = time.perf_counter()
            loop_ms: List[float] = []
            for _ in range(n_timed):
                tl = time.perf_counter()
                step_frame(True, rec, keep, ext_frames, sync_rows if sem_on else None, prev_sync)
                loop_ms.append(1000.0 * (time.perf_counter() - tl))
            wall_ph = time.perf_counter() - t_ph0

            # --- stage statistics ---
            dec = np.asarray(rec["decision"], dtype=bool)
            arr = {k: np.asarray(rec[k], dtype=np.float64) for k in STAGES}
            crowd = arr["t_crowd_cmd"] + arr["t_crowd_read"]
            render_ann = arr["t_render"] + arr["t_readback"]
            total_all = crowd + arr["t_phys_policy"] + render_ann + arr["t_skel_all"]
            total_22 = crowd + arr["t_phys_policy"] + render_ann + arr["t_skel_22"]
            ph: Dict[str, Any] = {
                "warmup_frames": n_warm, "timed_frames": n_timed, "global_frame_start": g_start,
                "semantic_segmentation": sem_on, "phase_wall_s": wall_ph,
                "stats_ms": {
                    "t_frame_total_skel_all": stats_ms(total_all),
                    "t_frame_total_skel_22": stats_ms(total_22),
                    "t_loop_incl_diagnostics": stats_ms(loop_ms),
                    "t_phys_policy": stats_ms(arr["t_phys_policy"]),
                    "t_crowd": stats_ms(crowd),
                    "t_crowd_decision_frames": stats_ms(crowd[dec]),
                    "t_crowd_non_decision_frames": stats_ms(crowd[~dec]),
                    "t_crowd_cmd_decision_frames": stats_ms(arr["t_crowd_cmd"][dec]),
                    "t_crowd_read": stats_ms(arr["t_crowd_read"]),
                    "t_render_annotators": stats_ms(render_ann),
                    "t_render": stats_ms(arr["t_render"]),
                    "t_readback": stats_ms(arr["t_readback"]),
                    "t_skeleton_gt_all": stats_ms(arr["t_skel_all"]),
                    "t_skeleton_gt_smplx22": stats_ms(arr["t_skel_22"]),
                    "t_mask_split": stats_ms(arr["t_mask_split"]),
                },
                "per_frame_ms": {k: [round(float(v), 4) for v in arr[k]] for k in STAGES},
                "n_substeps": rec["n_substeps"], "phys_callbacks": rec["phys_callbacks"],
                "timeline_dt_s": [round(v, 6) for v in rec["timeline_dt"]],
                "decision_frames": int(dec.sum()),
                "shapes": {"rgb": rec.get("rgb_shape"), "depth": rec.get("depth_shape"), "semantic": rec.get("sem_shape"),
                           "camera_params_keys": rec.get("camera_params_keys")},
            }
            ph["fps_equivalent_mean"] = 1000.0 / ph["stats_ms"]["t_frame_total_skel_all"]["mean"]
            ph["realtime_factor_mean"] = (1000.0 / fps) / ph["stats_ms"]["t_frame_total_skel_all"]["mean"]
            cb_arr = np.asarray(rec["phys_callbacks"])
            ph["cadence_ok"] = bool(np.array_equal(cb_arr, np.asarray(rec["n_substeps"])))
            # --- character jump check (from the window's second frame) ---
            root_a = np.stack(rec["root"], axis=1)         # (N, F, 3)
            pelv_a = np.stack(rec["pelvis"], axis=1)       # (N, F, 3)
            yaw_a = np.stack(rec["yaw"], axis=1)           # (N, F)
            dt_true = np.asarray(rec["n_substeps"], dtype=np.float64) * pdt
            jump = analyze_jumps(root_a, pelv_a, yaw_a, dt_true, [ln["speed"] for ln in lanes], names, lanes,
                                 float(run_cfg["jump_threshold_m"]), float(run_cfg["yaw_jump_threshold_deg"]),
                                 n_chars, ph_name, tau)
            tl_dt = np.asarray(rec["timeline_dt"], dtype=np.float64)
            jump["timeline_dt_mean_s"] = float(tl_dt.mean())
            jump["true_dt_mean_s"] = float(dt_true.mean())
            jump["timeline_vs_true_dt_max_abs_s"] = float(np.abs(tl_dt - dt_true).max())
            ph["jump_check"] = jump
            # --- robot sanity ---
            rpos = np.stack(rec["robot_pos"])
            ph["robot"] = {"x_start_m": float(rpos[0, 0]), "x_end_m": float(rpos[-1, 0]),
                           "mean_vx_world_mps": float((rpos[-1, 0] - rpos[0, 0]) / max(dt_true[1:].sum(), 1e-9)),
                           "base_z_mean_m": float(rpos[:, 2].mean()), "base_z_min_m": float(rpos[:, 2].min()),
                           "fell": bool(rpos[:, 2].min() < 0.08)}
            # --- masks ---
            mpx = np.asarray(rec["mask_px"], dtype=np.int64)
            ph["masks"] = {"visible_persons_mean": float((mpx > 0).sum(axis=1).mean()) if mpx.size else 0.0,
                           "visible_persons_max": int((mpx > 0).sum(axis=1).max()) if mpx.size else 0,
                           "mask_px_per_person_mean": [float(v) for v in mpx.mean(axis=0)] if mpx.size else []}
            if sync_rows:
                cur = np.array([r["current"] for r in sync_rows])
                prv = np.array([r["previous"] for r in sync_rows])
                ph["mask_pose_sync"] = {"n": len(sync_rows), "in_mask_current_mean": float(cur.mean()),
                                        "in_mask_previous_mean": float(prv.mean()),
                                        "frac_rows_current_ge_previous": float((cur >= prv).mean()),
                                        "rows": sync_rows[:200]}
            # --- videos (after the timed loop) ---
            vids: Dict[str, Any] = {}
            if mode == "visual":
                vids["go2_camera"] = common.save_mp4(keep, out_dir / f"p5_visual_n{n_chars}_go2cam.mp4", fps=fps)
                if ext_frames:
                    vids["external"] = common.save_mp4(ext_frames, out_dir / f"p5_visual_n{n_chars}_external.mp4", fps=fps)
            wj = jump.get("worst_jump")
            if wj is not None and max(wj["root_jump_m"], wj["pelvis_jump_m"]) > float(run_cfg["jump_threshold_m"]):
                h = int(run_cfg["jump_clip_half_frames"])
                k = int(wj["frame"])
                src = ext_frames if ext_frames else keep
                if src:
                    clip = src[max(0, k - h): k + h + 1]
                    vids["worst_jump_clip"] = common.save_mp4(
                        clip, out_dir / f"p5_{mode}_n{n_chars}_{ph_name}_jump_clip.mp4", fps=fps)
                    vids["worst_jump_clip"]["frames_window"] = [max(0, k - h), min(len(src) - 1, k + h)]
                    vids["worst_jump_clip"]["view"] = "external" if ext_frames else "go2_camera"
            ph["videos"] = vids
            result["phases"][ph_name] = ph
            for key, val in (("root", root_a), ("pelvis", pelv_a), ("yaw", yaw_a), ("robot_pos", rpos),
                             ("n_substeps", np.asarray(rec["n_substeps"])), ("timeline_dt", tl_dt)):
                npz[f"{ph_name}__{key}"] = val
            st = ph["stats_ms"]
            log(f"{tag} {ph_name}: frame total mean {st['t_frame_total_skel_all']['mean']:.2f} ms "
                f"(p95 {st['t_frame_total_skel_all']['p95']:.2f}, p99 {st['t_frame_total_skel_all']['p99']:.2f}); "
                f"phys {st['t_phys_policy']['mean']:.2f}, crowd {st['t_crowd']['mean']:.2f} "
                f"(dec {st['t_crowd_decision_frames']['mean']:.2f} / non-dec {st['t_crowd_non_decision_frames']['mean']:.2f}), "
                f"render+ann {st['t_render_annotators']['mean']:.2f}, skel all {st['t_skeleton_gt_all']['mean']:.2f} / "
                f"22 {st['t_skeleton_gt_smplx22']['mean']:.2f} ms; cadence_ok={ph['cadence_ok']}")
            pj = jump["pooled"]
            log(f"{tag} {ph_name}: jumps root max {pj['root_max_m']:.3f} m ({pj['root_n_gt_thr']} > thr), "
                f"pelvis max {pj['pelvis_max_m']:.3f} m ({pj['pelvis_n_gt_thr']} > thr), yaw max {pj['yaw_max_deg']:.1f} deg "
                f"({pj['yaw_n_gt_thr']} > thr); speed ratio mid-lane mean {jump['speed_ratio_mid_lane_mean']:.3f}; "
                f"timeline dt mean {jump['timeline_dt_mean_s']*1000:.2f} ms vs true {jump['true_dt_mean_s']*1000:.2f} ms")

        # ---- VRAM / GPU check (outside the timed loop) ----
        result["vram"] = {
            "torch_max_memory_allocated_mib": (torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None,
            "torch_max_memory_reserved_mib": (torch.cuda.max_memory_reserved() / 2**20) if torch.cuda.is_available() else None,
            "nvml": sampler.stop(),
            "nvidia_smi_log": smi_logger.stop(),
        }
        smi_logger = None
        sampler = None
        result["nvidia_smi_after_run"] = nvidia_smi_snapshot()
        on = result["nvidia_smi_after_run"]["process_on_gpus"]
        names_by_idx = {g["index"]: g["name"] for g in result["nvidia_smi_after_run"]["gpus"]}
        result["gpu_check"] = {"process_on_gpus": on, "names": [names_by_idx.get(i) for i in on],
                               "only_gpu0": on == [0]}
        log(f"GPU check: process on GPUs {on} ({result['gpu_check']['names']}); torch max alloc "
            f"{result['vram']['torch_max_memory_allocated_mib']:.1f} MiB; nvml max GPU0 used "
            f"{result['vram']['nvml']['max_gpu_memory_used_mib']:.0f} MiB, process "
            f"{result['vram']['nvml']['max_process_memory_mib']:.0f} MiB; nvidia-smi log max "
            f"{result['vram']['nvidia_smi_log']['max_memory_used_mib_by_gpu']} MiB")
        np.savez_compressed(out_dir / f"p5_{tag}_traj.npz", **npz)
        SimulationManager.deregister_callback(cb_id)
        result["lanes"] = [{"index": l["index"], "character": names[l["index"]], "a": l["a"].tolist(),
                            "b": l["b"].tolist(), "speed_mps": l["speed"], "length_m": l["length"]} for l in lanes]
        result["ok"] = True
    except Exception as exc:
        result["ok"] = False
        result["error"] = f"{exc}"
        result["traceback"] = traceback.format_exc()
        log(f"ERROR: {exc}")
        print(result["traceback"], flush=True)
    finally:
        if sampler is not None:
            sampler.stop()
        if smi_logger is not None:
            result.setdefault("vram", {})["nvidia_smi_log"] = smi_logger.stop()
        result["log_tail"] = logs[-40:]
        common.write_probe_json(out_dir / f"p5_{tag}.json", "P5", result, log_tail=logs[-40:])
        print(f"[P5] wrote {out_dir / f'p5_{tag}.json'}", flush=True)
        try:
            app.close()
        except Exception:
            pass
    return result


# ---------------------------------------------------------------------------
# Summary (CPU only)
# ---------------------------------------------------------------------------


def summarize(out_dir: Path) -> Dict[str, Any]:
    rows = []
    lines = ["| N | phase | frame total mean / p95 / p99 [ms] | t_phys_policy | t_crowd (dec / non-dec) | "
             "t_render_annotators (render / readback) | t_skeleton_gt all / 22 | t_mask_split | equiv. fps | cadence ok |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    jl = ["| N | phase | root max / p99 [m] | root > thr (rate %) | pelvis max / p99 [m] | pelvis > thr (rate %) | "
          "yaw max [deg] | yaw > thr | worst character (root / pelvis max) | speed ratio mid-lane mean (min-max) | "
          "timeline dt / true dt [ms] |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    vl = ["| N | process on GPUs | torch max alloc [MiB] | NVML max GPU0 used [MiB] | NVML max process [MiB] | "
          "nvidia-smi max used by GPU [MiB] |", "|---|---|---|---|---|---|"]
    stage_lines = ["| N | phase | stage | mean [ms] | p95 | p99 | max |", "|---|---|---|---|---|---|---|"]
    all_jumps = []
    for f in sorted(out_dir.glob("p5_*_n*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("probe") != "P5":
            continue
        n = d.get("n_characters")
        if not d.get("ok"):
            rows.append({"file": f.name, "ok": False, "error": d.get("error")})
            lines.append(f"| {n} | {d.get('mode')} | FAILED: {d.get('error')} | | | | | | | |")
            continue
        for ph_name, ph in d.get("phases", {}).items():
            s = ph["stats_ms"]
            fmt = lambda k: f"{s[k]['mean']:.2f} / {s[k]['p95']:.2f} / {s[k]['p99']:.2f}"
            lines.append(
                f"| {n} | {d['mode']}:{ph_name} | {fmt('t_frame_total_skel_all')} | {fmt('t_phys_policy')} | "
                f"{s['t_crowd_decision_frames']['mean']:.2f} / {s['t_crowd_non_decision_frames']['mean']:.2f} | "
                f"{s['t_render_annotators']['mean']:.2f} ({s['t_render']['mean']:.2f} / {s['t_readback']['mean']:.2f}) | "
                f"{s['t_skeleton_gt_all']['mean']:.2f} / {s['t_skeleton_gt_smplx22']['mean']:.2f} | "
                f"{s['t_mask_split']['mean']:.2f} | {ph['fps_equivalent_mean']:.1f} | {ph['cadence_ok']} |")
            for k in ("t_frame_total_skel_all", "t_frame_total_skel_22", "t_loop_incl_diagnostics", "t_phys_policy",
                      "t_crowd", "t_crowd_decision_frames", "t_crowd_non_decision_frames", "t_render_annotators",
                      "t_render", "t_readback", "t_skeleton_gt_all", "t_skeleton_gt_smplx22", "t_mask_split"):
                if k not in s:
                    continue
                stage_lines.append(f"| {n} | {d['mode']}:{ph_name} | {k} | {s[k]['mean']:.2f} | {s[k]['p95']:.2f} | "
                                   f"{s[k]['p99']:.2f} | {s[k]['max']:.2f} |")
            j = ph["jump_check"]
            p = j["pooled"]
            w = j["worst_character"]
            jl.append(
                f"| {n} | {d['mode']}:{ph_name} | {p['root_max_m']:.3f} / {p['root_p99_m']:.3f} | "
                f"{p['root_n_gt_thr']} ({p['root_rate_gt_thr_pct']:.2f}) | {p['pelvis_max_m']:.3f} / {p['pelvis_p99_m']:.3f} | "
                f"{p['pelvis_n_gt_thr']} ({p['pelvis_rate_gt_thr_pct']:.2f}) | {p['yaw_max_deg']:.1f} | {p['yaw_n_gt_thr']} | "
                f"{w['name']} ({w['root_max_m']:.3f} / {w['pelvis_max_m']:.3f}) | "
                f"{j['speed_ratio_mid_lane_mean']:.3f} ({j['speed_ratio_mid_lane_min']:.3f}-{j['speed_ratio_mid_lane_max']:.3f}) | "
                f"{1000*j['timeline_dt_mean_s']:.2f} / {1000*j['true_dt_mean_s']:.2f} |")
            all_jumps.extend(j.get("jump_frames", []))
            rows.append({"file": f.name, "mode": d["mode"], "N": n, "phase": ph_name, "stats_ms": s,
                         "jump_pooled": p, "jump_worst_character": w,
                         "speed_ratio_mid_lane_mean": j["speed_ratio_mid_lane_mean"],
                         "cadence_ok": ph["cadence_ok"], "robot": ph.get("robot"), "masks": ph.get("masks"),
                         "mask_pose_sync": {k: v for k, v in ph.get("mask_pose_sync", {}).items() if k != "rows"},
                         "videos": ph.get("videos")})
        v = d.get("vram", {})
        nv = v.get("nvml", {})
        vl.append(f"| {n} ({d['mode']}) | {d.get('gpu_check', {}).get('process_on_gpus')} "
                  f"{d.get('gpu_check', {}).get('names')} | {v.get('torch_max_memory_allocated_mib', float('nan')):.1f} | "
                  f"{nv.get('max_gpu_memory_used_mib', float('nan')):.0f} | {nv.get('max_process_memory_mib', float('nan')):.0f} | "
                  f"{v.get('nvidia_smi_log', {}).get('max_memory_used_mib_by_gpu')} |")
    jlist = ["| N | phase | character | frame | root jump [m] | pelvis jump [m] | yaw jump [deg] |", "|---|---|---|---|---|---|---|"]
    for j in all_jumps:
        jlist.append(f"| {j['N']} | {j['phase']} | {j['character']} | {j['frame']} | {j['root_jump_m']:.3f} | "
                     f"{j['pelvis_jump_m']:.3f} | {j['yaw_jump_deg']:.1f} |")
    md = "\n".join(["## Timing", *lines, "", "## Timing per stage", *stage_lines, "", "## Jump check", *jl, "", "## Jump frames", *jlist, "", "## VRAM / GPU", *vl, ""])
    (out_dir / "p5_summary.md").write_text(md, encoding="utf-8")
    summary = {"rows": rows, "jump_frames": all_jumps}
    (out_dir / "p5_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(md)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Step 0 Probe P5: speed + character jump check")
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[2] / "configs" / "probe_step0_c.yaml"))
    ap.add_argument("--out-dir", default=os.path.expanduser("~/output/isaac_step0_probe/c"))
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--mode", choices=("timing", "visual", "p8diag"), default="timing")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return _selftest()
    out_dir = Path(os.path.expanduser(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(out_dir)
        return 0
    cfg = common.load_config(args.config)
    res = run_probe(cfg, args, out_dir)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
