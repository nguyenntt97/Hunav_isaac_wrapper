# Go2 flat-terrain locomotion policy with in-place yaw

> **Status: NOT ACCEPTED (2026-12-02).** P8 evaluation with `configs/probe_g2.yaml`: 3 / 5 pre-declared checks. It falls over
> while turning left in place (+0.6 rad/s, t = 2.2 s). It turns right (-0.6 rad/s: 80 % of the command, 171 deg in 6 s) and
> walks, but with a dragging gait, a base height of 0.35-0.40 m and a near-fall in `walk_turn_0p5_0p4`. Do not use it as the
> default policy. Details: `DESIGN.md` §7.

| File | Content |
|---|---|
| `policy.pt` | TorchScript actor, MLP 48 -> 128 -> 128 -> 128 -> 12 (ELU), deterministic. SHA-256 `36a590cc33141f386ae6eded1246726e4151dd54ca5ba3167046a96da4f7892d` |
| `env.yaml` | the training run's `params/env.yaml` (only `log_dir` was set to null); read by `backends/robot_go2.py` for timing, gains, limits, default pose |
| `IO_descriptors.yaml` | observation / action layout exported by Isaac Lab (not needed by `robot_go2.py`, which binds the 48 observations itself) |

- **Task:** `FB2-Velocity-Flat-Go2-Yaw-v0` (`fb2_isaac/training/go2_flat_yaw/`): Isaac Lab 3.0.0's `Isaac-Velocity-Flat-UnitreeGo2` with two
  changes: `feet_air_time` is also active for yaw commands (|wz| > 0.1), and 20 % of the environments get pure in-place
  yaw commands (vx = vy = 0, wz ~ U(-1, 1)). PhysX backend, 200 Hz physics, 50 Hz policy, explicit DC motors (kp 25, kd 0.5,
  effort 23.5, velocity 30), action scale 0.25.
- **Training:** rsl_rl 5.5.1 PPO, 4096 environments, **1500 iterations, seed 42**, one run, 582 s on an RTX PRO 6000 (147.5 M
  environment steps). Training code commit: `6258cc7` (branch `fb2-isaac`). Checkpoint `model_1499.pt`.
- **Versions:** Isaac Lab 3.0.0 (tag `v3.0.0`, e3f7d9f), Isaac Sim 6.2.0.0, torch 2.11.0+cu130, Python 3.12.16.
- **Export:** `src/scripts/export_go2_policy.py --run-dir <run> --out fb2_isaac/policies/go2_flat_yaw`.
- **Use:** `Go2RobotBackend(policy_source_dir="fb2_isaac/policies/go2_flat_yaw", expected_sha256="36a590cc...")`; the files
  must always be replaced together.
