# Go2 flat-terrain locomotion policy with in-place yaw + swing-gated hip abduction term (G3b)

> **Status: NOT ACCEPTED (2026-12-02, 5 / 7 checks; closest candidate — awaiting decision).** P8 evaluation with `configs/probe_g3b.yaml`
> (`multiply` friction): **0 falls and 0 body-floor contacts across all 10 trials**, upright walking (`h_walk = 0.360 m`, `min_walk_z = 0.311 m`),
> `99.2 %` / `101.1 %` straight tracking (`0.5 / 0.8 m/s`), `0.36° / 0.46°` camera pitch/roll std, and clean 4-foot stepping in `yaw_neg_0p6`
> (`99.8 %`, `-204°`, `6/6/6/6` lift-offs). Failed Check 1 (`yaw_pos_0p6` `FL_foot` stayed planted with `0` lift-offs; mean hip ROM `16.46° / 15.21°`
> vs `21.65°` Step 1 gate) and Check 7 (`straight_0p5` mean hip RMS vel `1.120` vs `1.008 rad/s`). Also slow on `straight_0p3` (`30.3 %`).

| File | Content |
|---|---|
| `policy.pt` | TorchScript actor, MLP 48 -> 128 -> 128 -> 128 -> 12 (ELU), deterministic. SHA-256 `6a3f81a1a6df4e0d09d4280491a163e592284c91b8dc8ee7fe233a5fef6ab7c8` |
| `env.yaml` | Training run's `params/env.yaml` (`log_dir` set to null); read by `backends/robot_go2.py` for timing, gains, limits, default pose |
| `IO_descriptors.yaml` | Observation / action layout exported by Isaac Lab |

- **Task:** `FB2-Velocity-Flat-Go2-Yaw-G3b-v0` (`fb2_isaac/training/go2_flat_yaw_g3/`): G3a plus the swing-gated, sign-aligned, capped hip abduction velocity term `hip_abduction_yaw` (`weight = 0.10`, active when `|wz cmd| > 0.15`, `I_swing(i) = (contact < 0.5 N) & (current_air_time < 0.45 s)`, `clip(s_i(wz_cmd) * qd_hip_i, 0, 1.5)` with verified `go2.usd` signs `(+1, +1, -1, -1)` for `(FL, FR, RL, RR)`).
- **Training:** rsl_rl 5.5.1 PPO, `4096` environments, **1500 iterations, seed 42**, one run (`1183 s` wall on RTX PRO 6000 with concurrent GPU 0 workload). Checkpoint `model_1499.pt`.
- **Versions:** Isaac Lab 3.0.0 (`v3.0.0`, `e3f7d9f`), Isaac Sim 6.2.0.0, torch 2.11.0+cu130, Python 3.12.16.
- **Export:** `src/scripts/export_go2_policy.py --run-dir <run> --out fb2_isaac/policies/go2_flat_yaw_g3b`.
- **Evaluation config:** `fb2_isaac/configs/probe_g3b.yaml`.
