"""CPU-only unit tests for opt-in Go2 policy adapters and backward compatibility."""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import torch
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from fb2_isaac.backends.policy_adapters import (  # noqa: E402
    HIMLOCO_GO2_JOINT_NAMES,
    PHYSX_GO2_JOINT_NAMES,
    ObsTermSpec,
    ObservationHistoryBuffer,
    PolicyAdapterConfig,
    PolicyAdapterController,
    build_joint_permutation,
    build_rsl_rl_actor_mlp,
    compute_flat_floor_height_scan,
    dcmotor_torque_numpy,
    explicit_pd_torque_numpy,
    load_adapter_model,
)
from fb2_isaac.backends.robot_go2 import Go2RobotBackend  # noqa: E402


def test_himloco_joint_permutation_matches_rl_sar() -> None:
    """Verify HIMLoco FL/FR/RL/RR order maps cleanly to/from PhysX breadth-first order."""
    p2x, x2p = build_joint_permutation(HIMLOCO_GO2_JOINT_NAMES, PHYSX_GO2_JOINT_NAMES)
    assert list(p2x) == [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]
    q_physx = np.arange(12, dtype=np.float64)
    q_pol = q_physx[p2x]
    assert np.allclose(q_pol[x2p], q_physx)
    # Cross-check rl_sar base.yaml + himloco joint_mapping=[3,4,5,0,1,2,9,10,11,6,7,8]
    base_sdk = [
        "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
        "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
        "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
        "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    ]
    joint_mapping = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
    derived = tuple(base_sdk[i] for i in joint_mapping)
    assert derived == HIMLOCO_GO2_JOINT_NAMES


def test_observation_history_buffer_prefill_and_newest_first() -> None:
    """Reset pre-fills all slots with standing obs; insert places newest at index 0."""
    buf = ObservationHistoryBuffer(obs_dim=3, history_length=6, history_order="newest_first")
    stand = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    buf.reset(stand)
    flat0 = buf.get_flat()
    assert flat0.shape == (18,)
    assert np.allclose(flat0, np.tile(stand, 6))

    obs1 = np.array([10.0, 20.0, 30.0], dtype=np.float32)
    buf.insert(obs1)
    flat1 = buf.get_flat()
    assert np.allclose(flat1[:3], obs1)
    assert np.allclose(flat1[3:6], stand)
    assert np.allclose(flat1[15:18], stand)

    obs2 = np.array([100.0, 200.0, 300.0], dtype=np.float32)
    buf.insert(obs2)
    flat2 = buf.get_flat()
    assert np.allclose(flat2[:3], obs2)
    assert np.allclose(flat2[3:6], obs1)
    assert np.allclose(flat2[6:9], stand)


def test_flat_floor_height_scan_formula() -> None:
    """Exact Isaac Lab flat-floor height_scan: clip(base_z - floor_z - 0.5, -1, 1)."""
    hs = compute_flat_floor_height_scan(0.38, num_points=187, floor_z_m=0.0, offset_m=0.5, clip_range=(-1.0, 1.0))
    assert hs.shape == (187,)
    assert np.allclose(hs, -0.12, atol=1e-6)
    hs_clip_hi = compute_flat_floor_height_scan(2.5, num_points=187)
    assert np.allclose(hs_clip_hi, 1.0)
    hs_clip_lo = compute_flat_floor_height_scan(-2.0, num_points=187)
    assert np.allclose(hs_clip_lo, -1.0)


def test_actuator_laws_dcmotor_vs_pd_clamp() -> None:
    """Verify DC motor velocity derating differs from symmetric PD clamp."""
    q = np.zeros(12)
    qd = np.full(12, 15.0)
    tgt = np.full(12, 2.0)
    tau_pd = explicit_pd_torque_numpy(q, qd, tgt, kp=40.0, kd=1.0, torque_limit=33.5)
    assert np.allclose(tau_pd, 33.5)

    # At qd=15 rad/s with vlim=30.1, max DC motor effort is 23.7 * (1 - 15/30.1) ~= 11.89 Nm
    tau_dc = dcmotor_torque_numpy(q, qd, tgt, kp=25.0, kd=0.5, effort_limit=23.7, velocity_limit=30.1, saturation_effort=23.7)
    expected = 23.7 * (1.0 - 15.0 / 30.1)
    assert np.allclose(tau_dc, expected, atol=1e-6)


def test_rsl_rl_actor_extraction_and_roundtrip() -> None:
    """Rebuilding actor MLP from rsl_rl checkpoint dict is bit-identical across TorchScript."""
    torch.manual_seed(0)
    for in_dim, hidden in [(48, [128, 128, 128]), (235, [512, 256, 128])]:
        dims = [in_dim] + hidden + [12]
        sd = {"distribution.std_param": torch.ones(12)}
        for idx in range(len(dims) - 1):
            sd[f"mlp.{2 * idx}.weight"] = torch.randn(dims[idx + 1], dims[idx])
            sd[f"mlp.{2 * idx}.bias"] = torch.randn(dims[idx + 1])
        actor, parsed_dims = build_rsl_rl_actor_mlp(sd, activation="elu")
        assert parsed_dims == dims

        with tempfile.TemporaryDirectory() as td:
            ckpt = os.path.join(td, "ckpt.pt")
            torch.save({"actor_state_dict": sd, "iter": 299}, ckpt)
            cfg = PolicyAdapterConfig(
                name="test_rsl",
                model_path=ckpt,
                model_format="rsl_rl_checkpoint",
                obs_terms=(ObsTermSpec("base_lin_vel"),),
            )
            scripted, meta = load_adapter_model(cfg, device="cpu")
            assert meta["layer_dims"] == dims
            x = torch.randn(1, in_dim)
            with torch.no_grad():
                assert float((actor(x) - scripted(x)).abs().max().item()) == 0.0


def test_himloco_controller_obs_order_scales_and_action_mapping() -> None:
    """End-to-end check of HIMLoco 45x6=270 obs assembly and per-joint action scaling."""
    class DummyModel:
        def __init__(self) -> None:
            self.last_obs = None

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            self.last_obs = x.detach().cpu().numpy().copy()
            # Output +1.0 for every joint in policy order
            return torch.ones((1, 12), dtype=torch.float32)

    cfg = PolicyAdapterConfig(
        name="himloco_test",
        model_path="/tmp/unused.pt",
        policy_joint_names=HIMLOCO_GO2_JOINT_NAMES,
        default_dof_pos=(
            0.1, 0.8, -1.5,
            -0.1, 0.8, -1.5,
            0.1, 1.0, -1.5,
            -0.1, 1.0, -1.5,
        ),
        action_scale=(
            0.125, 0.25, 0.25,
            0.125, 0.25, 0.25,
            0.125, 0.25, 0.25,
            0.125, 0.25, 0.25,
        ),
        clip_obs=100.0,
        obs_terms=(
            ObsTermSpec("commands", scale=[2.0, 2.0, 0.25]),
            ObsTermSpec("base_ang_vel", scale=0.25),
            ObsTermSpec("projected_gravity", scale=1.0),
            ObsTermSpec("dof_pos", scale=1.0),
            ObsTermSpec("dof_vel", scale=0.05),
            ObsTermSpec("actions", scale=1.0),
        ),
        history_length=6,
        actuator_mode="pd_clamp",
        kp=40.0,
        kd=1.0,
        effort_limit=33.5,
    )
    dummy = DummyModel()
    ctrl = PolicyAdapterController(cfg, model=dummy, device="cpu")
    assert ctrl.single_obs_dim == 45
    assert ctrl.total_obs_dim == 270

    q_physx = ctrl.default_dof_pos_physx.copy()
    qd_physx = np.zeros(12)
    ctrl.reset(
        base_pos_w=[0.0, 0.0, 0.35],
        base_lin_vel_b=[0.0, 0.0, 0.0],
        base_ang_vel_b=[0.0, 0.0, 0.0],
        projected_gravity_b=[0.0, 0.0, -1.0],
        q_physx=q_physx,
        qd_physx=qd_physx,
        command_b=[0.0, 0.0, 0.0],
    )
    target_q_physx = ctrl.compute_action(
        base_pos_w=[0.0, 0.0, 0.35],
        base_lin_vel_b=[0.0, 0.0, 0.0],
        base_ang_vel_b=[0.0, 0.0, 0.4],
        projected_gravity_b=[0.0, 0.0, -1.0],
        command_b=[0.5, 0.0, 0.6],
        q_physx=q_physx,
        qd_physx=qd_physx,
    )
    assert dummy.last_obs.shape == (1, 270)
    # Latest frame (0:45): commands=[1.0, 0.0, 0.15], ang_vel=[0, 0, 0.1], grav=[0, 0, -1]
    assert np.allclose(dummy.last_obs[0, 0:3], [1.0, 0.0, 0.15], atol=1e-6)
    assert np.allclose(dummy.last_obs[0, 3:6], [0.0, 0.0, 0.1], atol=1e-6)
    assert np.allclose(dummy.last_obs[0, 6:9], [0.0, 0.0, -1.0], atol=1e-6)
    # Previous slots (45:270): pre-filled standing obs with grav=[0, 0, -1], NOT zeros!
    for slot in range(1, 6):
        assert np.allclose(dummy.last_obs[0, slot * 45 + 6 : slot * 45 + 9], [0.0, 0.0, -1.0], atol=1e-6)
    # Hip targets in PhysX order (indices 0..3) get +0.125; thigh/calf (4..11) get +0.25
    expected_delta_physx = np.array([0.125] * 4 + [0.25] * 8)
    assert np.allclose(target_q_physx - ctrl.default_dof_pos_physx, expected_delta_physx, atol=1e-6)


def test_g4_yaml_configs_and_backward_compat() -> None:
    """All three G4 configs parse cleanly; default Go2RobotBackend keeps adapter=None."""
    configs = [
        ("probe_g4_isaaclab_flat.yaml", 48, 1, 48, "dcmotor"),
        ("probe_g4_isaaclab_rough.yaml", 235, 1, 235, "dcmotor"),
        ("probe_g4_himloco.yaml", 45, 6, 270, "pd_clamp"),
    ]
    for fn, sdim, hlen, tdim, amode in configs:
        path = os.path.join(REPO_ROOT, "fb2_isaac", "configs", fn)
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        acfg = PolicyAdapterConfig.from_dict(raw["robot"]["policy_adapter"], repo_root=REPO_ROOT)
        ctrl = PolicyAdapterController(acfg, device="cpu")
        assert ctrl.single_obs_dim == sdim, fn
        assert acfg.history_length == hlen, fn
        assert ctrl.total_obs_dim == tdim, fn
        assert acfg.actuator_mode == amode, fn

    # Default G3b config has no policy_adapter -> Go2RobotBackend keeps legacy runner path
    g3b_path = os.path.join(REPO_ROOT, "fb2_isaac", "configs", "probe_g3b.yaml")
    with open(g3b_path, encoding="utf-8") as fh:
        g3b_raw = yaml.safe_load(fh)
    assert "policy_adapter" not in g3b_raw["robot"]
    backend = Go2RobotBackend(
        policy_source_dir=os.path.join(REPO_ROOT, g3b_raw["robot"]["policy_source_rel_dir"]),
        expected_sha256=g3b_raw["robot"]["expected_policy_sha256"],
        policy_name=g3b_raw["robot"]["policy_name"],
    )
    assert backend._adapter_ctrl is None
    backend.close()


if __name__ == "__main__":
    test_himloco_joint_permutation_matches_rl_sar()
    test_observation_history_buffer_prefill_and_newest_first()
    test_flat_floor_height_scan_formula()
    test_actuator_laws_dcmotor_vs_pd_clamp()
    test_rsl_rl_actor_extraction_and_roundtrip()
    test_himloco_controller_obs_order_scales_and_action_mapping()
    test_g4_yaml_configs_and_backward_compat()
    print("ALL 7 POLICY ADAPTER UNIT TESTS PASSED")
