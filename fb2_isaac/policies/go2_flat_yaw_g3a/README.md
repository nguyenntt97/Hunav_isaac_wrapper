# Go2 flat-terrain locomotion policy with in-place yaw (G3a)

> **Status: NOT ACCEPTED (2026-12-02).** P8 evaluation with `configs/probe_g3a.yaml` (`multiply` friction): **FAIL (3 / 7 checks)**.
> Removing `base_height_l2` without a swing-hip incentive led to a low crouching shuffle (`h_walk = 0.236 m`, `min_walk_z = 0.196 m`,
> `22` body-floor contacts across `straight_0p3` and `wall_contact_0p3`, `0` debounced lift-offs in straight walking, and planted-foot
> skidding in in-place yaw). Do not use as the default policy.

| File | Content |
|---|---|
| `policy.pt` | TorchScript actor, MLP 48 -> 128 -> 128 -> 128 -> 12 (ELU), deterministic. SHA-256 `4e19e57b3d8a1300cde3071ee35d5963d57663321acd8dc54af64e9c39b36d23` |
| `env.yaml` | Training run's `params/env.yaml` (`log_dir` set to null); read by `backends/robot_go2.py` for timing, gains, limits, default pose |
| `IO_descriptors.yaml` | Observation / action layout exported by Isaac Lab |

- **Task:** `FB2-Velocity-Flat-Go2-Yaw-G3a-v0` (`fb2_isaac/training/go2_flat_yaw_g3/`): HuNav-aligned flat-terrain Go2 config (`action_rate_l2 = -0.01`, `base_height_l2` removed, `enable_external_forces_every_iteration = False`, `friction_combine_mode = "multiply"`), capped `feet_air_time` (`min(air_time, 0.45) - 0.20`, weight `0.25`, active when `||v_xy|| > 0.1` or `|wz| > 0.1`), and `20 %` pure in-place yaw commands (`vx = vy = 0, wz ~ U(-1, 1)`). PhysX backend, `200 Hz` physics, `50 Hz` policy, explicit DC motors (`kp 25, kd 0.5, effort 23.5, velocity 30`), action scale `0.25`.
- **Training:** rsl_rl 5.5.1 PPO, `4096` environments, **1500 iterations, seed 42**, one run (`1257 s` wall / `1228 s` training on RTX PRO 6000 with concurrent GPU 0 workload). Checkpoint `model_1499.pt`.
- **Versions:** Isaac Lab 3.0.0 (`v3.0.0`, `e3f7d9f`), Isaac Sim 6.2.0.0, torch 2.11.0+cu130, Python 3.12.16.
- **Export:** `src/scripts/export_go2_policy.py --run-dir <run> --out fb2_isaac/policies/go2_flat_yaw_g3a`.
- **Evaluation config:** `fb2_isaac/configs/probe_g3a.yaml`.
