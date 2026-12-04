# go2_flat_yaw_g3c

Exported flat-terrain Unitree Go2 locomotion policy trained with `FB2-Velocity-Flat-Go2-Yaw-G3c-v0` in Isaac Lab 3.0 (PhysX, 200 Hz / decimation 4, 1500 iterations, seed 42, 4096 envs).

Additions over `go2_flat_yaw_g3b`:
- Clamped worst-foot stance penalty: `-0.50 * clamp(max_f(current_contact_time_f) - 0.50 s, 0.0, 1.0)`, gated on `||cmd_xy|| > 0.1 OR |cmd_wz| > 0.1`.
- Robot-link physics material randomization: `static_friction_range=(0.60, 1.10)`, `dynamic_friction_range=(0.50, 0.95)` (`make_consistent=True`), `restitution_range=(0.0, 0.0)`, `num_buckets=64` (floor fixed at `1.0 / 1.0`, `multiply`).

Files:
- `policy.pt` (TorchScript MLP `48->128->128->128->12`, `173,032` bytes, SHA-256 `f9b5533469dacbb8ea5b9d0f3bb889c8e5ee815a2f96ef8daa5d4119b1c20410`)
- `env.yaml` (exported Isaac Lab environment config)
- `IO_descriptors.yaml` (observation / action layout)
