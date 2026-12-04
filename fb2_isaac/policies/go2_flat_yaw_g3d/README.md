# go2_flat_yaw_g3d

Exported flat-terrain Unitree Go2 locomotion policy trained with `FB2-Velocity-Flat-Go2-Yaw-G3d-v0` in Isaac Lab 3.0 (PhysX, 200 Hz / decimation 4, 1500 iterations, seed 42, 4096 envs).

Additions over `go2_flat_yaw_g3c`:
- Left-right (sagittal X-Z plane) symmetry data augmentation in `rsl_rl` PPO (`RslRlSymmetryCfg(use_data_augmentation=True, use_mirror_loss=False)`), with joint permutations and sign flips resolved dynamically from `robot.data.joint_names`.

Files:
- `policy.pt` (TorchScript MLP `48->128->128->128->12`, `173,032` bytes, SHA-256 `48c5ee3a45c24377f0638e0938edefd9a1a257fc97e83f62046ad832fc6d11d0`)
- `env.yaml` (exported Isaac Lab environment config)
- `IO_descriptors.yaml` (observation / action layout)
