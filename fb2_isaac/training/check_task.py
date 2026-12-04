#!/usr/bin/env python3
"""Pre-training checks of ``FB2-Velocity-Flat-Go2-Yaw-v0`` (no learning, no tuning; a few simulation steps only).

a. Command path: 10 environment steps with 64 environments. Prints every environment's command after the command
   manager and checks that in-place yaw commands stay (0, 0, wz) with constant wz (the heading controller and the
   standing rule do not touch them). A second, larger sample resamples the commands many times for the exact shares.
b. Reward terms: prints every term with weight, function and parameters, and probes which terms depend on the velocity
   command: each term is evaluated on the SAME simulation state for several injected commands.
c. Backend, robot asset, actuator and timing facts as seen by the running environment.
d. Writes ``IO_descriptors.yaml`` (observation / action layout as Isaac Lab describes it) next to the JSON.

Usage (Isaac Lab venv):
    HEADLESS=1 python fb2_isaac/training/check_task.py --viz none --device cuda:0 --out <dir>
"""

import argparse
import json
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, _REPO_ROOT)

import warp as wp  # noqa: E402

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

from fb2_isaac.training.go2_flat_yaw import TASK_ID  # noqa: E402
import fb2_isaac.training.go2_flat_yaw_g3  # noqa: E402, F401  (registers G3a / G3b tasks)
import fb2_isaac.training.go2_flat_yaw_g3c  # noqa: E402, F401  (registers G3c / G3d tasks)
from fb2_isaac.training.go2_flat_yaw_g3c.symmetry import (  # noqa: E402
    build_go2_joint_mirror_map,
    mirror_go2_actions,
)
from isaaclab.utils.math import quat_apply_inverse  # noqa: E402
from tensordict import TensorDict  # noqa: E402

N_STEPS = 10
N_RESAMPLE = 400


def kind_of(term) -> list[str]:
    return [
        "standing" if s else ("in_place_yaw" if y else "normal")
        for s, y in zip(term.is_standing_env.tolist(), term.is_inplace_yaw_env.tolist())
    ]


def check_commands(env, out: dict) -> None:
    term = env.command_manager.get_term("base_velocity")
    print("\n===== a. command path: 10 steps, 64 environments =====")
    print(term)
    actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    trace, kinds = [], []
    for _ in range(N_STEPS):
        env.step(actions)
        trace.append(env.command_manager.get_command("base_velocity").clone())
        kinds.append(kind_of(term))
    cmd = torch.stack(trace)  # (steps, envs, 3)
    kind = kinds[-1]
    stable = all(k == kind for k in kinds)
    print(f"environment kinds unchanged during the {N_STEPS} steps (no resampling): {stable}")
    print("env  kind          vx      vy      wz(step 1)  wz(step 10)")
    rows = []
    for i, k in enumerate(kind):
        first, last = cmd[0, i].tolist(), cmd[-1, i].tolist()
        rows.append({"env": i, "kind": k, "cmd_step1": first, "cmd_step10": last})
        print(f"{i:3d}  {k:12s}  {last[0]:+.3f}  {last[1]:+.3f}  {first[2]:+.4f}     {last[2]:+.4f}")
    ids = [i for i, k in enumerate(kind) if k == "in_place_yaw"]
    sel = cmd[:, ids]
    xy_zero = bool((sel[..., :2] == 0.0).all())
    wz_const = bool((sel[..., 2] == sel[:1, :, 2]).all())
    wz_nonzero = bool((sel[..., 2].abs() > 0.0).all())
    heading_off = not bool(term.is_heading_env[ids].any())
    normal = [i for i, k in enumerate(kind) if k == "normal"]
    counts = {k: kind.count(k) for k in ("standing", "in_place_yaw", "normal")}
    print(f"counts: {counts}; in-place: vx=vy=0 {xy_zero}, wz constant {wz_const}, wz!=0 {wz_nonzero}, "
          f"heading controller off {heading_off}")
    print(f"normal environments driven by the heading controller: {bool(term.is_heading_env[normal].all())}")
    out["smoke_64_envs"] = {
        "steps": N_STEPS, "counts": counts, "kinds_stable": stable, "in_place_xy_zero": xy_zero,
        "in_place_wz_constant": wz_const, "in_place_wz_nonzero": wz_nonzero, "in_place_heading_off": heading_off,
        "envs": rows,
    }

    print(f"\n----- shares over {N_RESAMPLE} resamplings of all environments (command manager only) -----")
    all_ids = torch.arange(env.num_envs, device=env.device)
    n = {"standing": 0, "in_place_yaw": 0, "normal": 0}
    wz_ip, small_ip, bad = [], 0, 0
    for _ in range(N_RESAMPLE):
        term._resample_command(all_ids)
        term._update_command()
        c = term.command
        s, y = term.is_standing_env, term.is_inplace_yaw_env
        n["standing"] += int(s.sum())
        n["in_place_yaw"] += int(y.sum())
        n["normal"] += int((~s & ~y).sum())
        bad += int((s & y).sum()) + int((c[y][:, :2] != 0).sum()) + int((c[s] != 0).sum())
        wz_ip.append(c[y][:, 2].clone())
    wz = torch.cat(wz_ip)
    total = sum(n.values())
    small_ip = float((wz.abs() <= 0.1).float().mean())
    shares = {k: v / total for k, v in n.items()}
    print(f"n = {total}, shares: {shares}, rule violations: {bad}")
    print(f"in-place wz: min {wz.min():+.3f}, max {wz.max():+.3f}, mean {wz.mean():+.4f}, std {wz.std():.4f} "
          f"(U(-1,1): 0, 0.5774), share with |wz| <= 0.1: {small_ip:.3f}")
    out["resampling"] = {
        "n": total, "shares": shares, "violations": bad, "wz_min": float(wz.min()), "wz_max": float(wz.max()),
        "wz_mean": float(wz.mean()), "wz_std": float(wz.std()), "share_wz_below_0p1": small_ip,
    }


def check_rewards(env, out: dict) -> None:
    print("\n===== b. reward terms =====")
    rm = env.reward_manager
    print(rm)
    terms = []
    for name in rm.active_terms:
        cfg = rm.get_term_cfg(name)
        func = cfg.func
        params = {
            k: (
                v
                if isinstance(v, (int, float, str, tuple, list))
                else f"{v.name}:{v.body_names or v.joint_names}"
            )
            for k, v in cfg.params.items()
            if v is not None
        }
        terms.append({"name": name, "weight": cfg.weight, "func": f"{func.__module__}:{func.__qualname__}",
                      "params": params})
        print(f"{name:24s} weight {cfg.weight:+.3g}  {func.__module__}:{func.__qualname__}  {params}")

    # Same state, different injected commands: a term that is gated on the command changes its value.
    print("\n----- command dependence (same simulation state, injected commands; mean over environments) -----")
    command = env.command_manager.get_term("base_velocity").vel_command_b
    saved = command.clone()
    # Random actions for a while so that feet lift and touch down (feet_air_time is non-zero only at touch-down).
    for _ in range(40):
        env.step(2.0 * torch.randn(env.num_envs, env.action_manager.total_action_dim, device=env.device))
    probes = {
        "stand (0, 0, 0)": (0.0, 0.0, 0.0),
        "yaw (0, 0, 0.6)": (0.0, 0.0, 0.6),
        "yaw (0, 0, -0.6)": (0.0, 0.0, -0.6),
        "yaw (0, 0, 0.05)": (0.0, 0.0, 0.05),
        "yaw (0, 0, 0.12)": (0.0, 0.0, 0.12),
        "walk (0.5, 0, 0)": (0.5, 0.0, 0.0),
    }
    table = {t["name"]: {} for t in terms}
    acc = {t["name"]: {p: 0.0 for p in probes} for t in terms}
    n_probe_steps = 50
    for _ in range(n_probe_steps):
        env.step(2.0 * torch.randn(env.num_envs, env.action_manager.total_action_dim, device=env.device))
        keep = command.clone()
        for pname, value in probes.items():
            command[:] = torch.tensor(value, device=env.device)
            for t in terms:
                cfg = rm.get_term_cfg(t["name"])
                acc[t["name"]][pname] += float(cfg.func(env, **cfg.params).abs().mean()) / n_probe_steps
        command[:] = keep
    print(f"{'term':24s}" + "".join(f"{p:>20s}" for p in probes) + "   depends on the command?")
    for t in terms:
        vals = acc[t["name"]]
        dep = max(vals.values()) - min(vals.values()) > 1e-9
        table[t["name"]] = {"mean_abs_raw_value": vals, "depends_on_command": dep}
        print(f"{t['name']:24s}" + "".join(f"{v:20.5g}" for v in vals.values()) + f"   {dep}")
    command[:] = saved
    out["reward_terms"] = terms
    out["reward_command_probe"] = table
    if "hip_abduction_yaw" in rm.active_terms:
        hcfg = rm.get_term_cfg("hip_abduction_yaw")
        robot = env.scene[hcfg.params["asset_cfg"].name]
        sensor = env.scene.sensors[hcfg.params["sensor_cfg"].name]
        j_ids = hcfg.params["asset_cfg"].joint_ids
        b_ids = hcfg.params["sensor_cfg"].body_ids
        resolved_joints = [robot.joint_names[i] for i in j_ids]
        resolved_bodies = [sensor.body_names[i] for i in b_ids]
        out["hip_abduction_yaw_binding"] = {
            "joint_ids": list(j_ids),
            "joint_names": resolved_joints,
            "body_ids": list(b_ids),
            "body_names": resolved_bodies,
            "hip_signs_pos_wz": list(hcfg.params["hip_signs_pos_wz"]),
        }
        print(f"\nhip_abduction_yaw binding: joints={resolved_joints} ({list(j_ids)}) | bodies={resolved_bodies} ({list(b_ids)}) | signs={hcfg.params['hip_signs_pos_wz']}")


def check_runtime(env, out: dict) -> None:
    print("\n===== c. runtime facts =====")
    robot = env.scene["robot"]
    act = robot.actuators["base_legs"]
    facts = {
        "physics_manager": env.sim.physics_manager.__name__ if hasattr(env.sim, "physics_manager") else str(type(env.sim)),
        "physics_cfg": type(env.cfg.sim.physics).__name__,
        "physics_dt": env.physics_dt, "step_dt": env.step_dt, "decimation": env.cfg.decimation,
        "device": str(env.device),
        "cuda_device_name": torch.cuda.get_device_name(env.device),
        "use_newton_actuators": env.cfg.sim.use_newton_actuators,
        "actuator_class": type(act).__name__,
        "stiffness": act.stiffness[0].tolist(), "damping": act.damping[0].tolist(),
        "actuator_effort_limit": act.actuator_effort_limit[0].tolist(),
        "actuator_velocity_limit": act.actuator_velocity_limit[0].tolist(),
        "saturation_effort": act._saturation_effort[0].tolist()
        if isinstance(act._saturation_effort, torch.Tensor) else act._saturation_effort,
        "joint_names": robot.joint_names, "body_names": robot.body_names,
        "default_joint_pos": robot.data.default_joint_pos.torch[0].tolist(),
        "obs_terms": env.observation_manager.active_terms["policy"],
        "obs_term_dims": [list(d) for d in env.observation_manager.group_obs_term_dim["policy"]],
        "obs_dim": env.observation_manager.group_obs_dim["policy"][0],
        "action_dim": env.action_manager.total_action_dim,
        "action_scale": env.cfg.actions.joint_pos.scale,
        "usd_path": env.cfg.scene.robot.spawn.usd_path,
    }
    for key, value in facts.items():
        print(f"{key}: {value}")
    out["runtime"] = facts


def check_worst_foot_stance(env, out: dict) -> None:
    """Verify worst_foot_stance reward gating, max-over-feet semantics, and standing->walking spike clamp."""
    rm = env.reward_manager
    if "worst_foot_stance" not in rm.active_terms:
        return
    print("\n===== d. worst_foot_stance gating & clamp check =====")
    cfg = rm.get_term_cfg("worst_foot_stance")
    sensor = env.scene.sensors[cfg.params["sensor_cfg"].name]
    body_ids = cfg.params["sensor_cfg"].body_ids
    command = env.command_manager.get_term("base_velocity").vel_command_b

    saved_cmd = command.clone()
    saved_ct = sensor.data.current_contact_time.torch.clone()
    try:
        # 1. Standing->walking spike bound: 5.0 s contact on all feet
        sensor.data.current_contact_time.torch[:, body_ids] = 5.0

        command[:] = torch.tensor([0.0, 0.0, 0.0], device=env.device)
        val_zero = float(cfg.func(env, **cfg.params).abs().max())
        assert val_zero == 0.0, f"Expected 0.0 at zero command, got {val_zero}"

        command[:] = torch.tensor([0.0, 0.0, 0.05], device=env.device)
        val_tiny = float(cfg.func(env, **cfg.params).abs().max())
        assert val_tiny == 0.0, f"Expected 0.0 at |wz|=0.05, got {val_tiny}"

        command[:] = torch.tensor([0.5, 0.0, 0.0], device=env.device)
        r_walk_spike = cfg.func(env, **cfg.params)
        err_walk_clamp = float((r_walk_spike - 1.0).abs().max())
        assert err_walk_clamp < 1e-6, f"Walk spike not clamped to 1.0: max err {err_walk_clamp}"

        command[:] = torch.tensor([0.0, 0.0, 0.6], device=env.device)
        r_yaw_spike = cfg.func(env, **cfg.params)
        err_yaw_clamp = float((r_yaw_spike - 1.0).abs().max())
        assert err_yaw_clamp < 1e-6, f"Yaw spike not clamped to 1.0: max err {err_yaw_clamp}"

        # 2. Max-over-feet check: only one foot exceeds 0.50 s (0.80 - 0.50 = 0.30)
        sensor.data.current_contact_time.torch[:, body_ids] = torch.tensor(
            [0.20, 0.30, 0.80, 0.10], device=env.device, dtype=saved_ct.dtype
        )
        r_single = cfg.func(env, **cfg.params)
        err_single = float((r_single - 0.30).abs().max())
        assert err_single < 1e-6, f"Expected 0.30 for single foot at 0.80 s, max err {err_single}"

        res = {
            "pass": True,
            "zero_cmd_max": val_zero,
            "tiny_yaw_max": val_tiny,
            "spike_5s_walk_raw": float(r_walk_spike.mean()),
            "spike_5s_yaw_raw": float(r_yaw_spike.mean()),
            "spike_5s_weighted": float(r_yaw_spike.mean()) * float(cfg.weight),
            "single_foot_0p8s_raw": float(r_single.mean()),
            "body_names": [sensor.body_names[i] for i in body_ids],
        }
        print(f"worst_foot_stance check PASS: {res}")
        out["worst_foot_stance_check"] = res
    finally:
        command[:] = saved_cmd
        sensor.data.current_contact_time.torch[:] = saved_ct


def check_friction_randomization(env, out: dict) -> None:
    """Verify sampled PhysX material properties lie inside configured ranges with dynamic <= static."""
    pm_cfg = getattr(env.cfg.events, "physics_material", None)
    if pm_cfg is None:
        return
    s_lo, s_hi = pm_cfg.params["static_friction_range"]
    d_lo, d_hi = pm_cfg.params["dynamic_friction_range"]
    r_lo, r_hi = pm_cfg.params["restitution_range"]
    if s_lo == s_hi and d_lo == d_hi:
        return
    print("\n===== e. sampled friction randomization check =====")
    robot = env.scene["robot"]
    mats = robot.root_view.get_material_properties()
    if hasattr(mats, "torch"):
        mats = mats.torch.detach().cpu()
    elif hasattr(mats, "numpy"):
        mats = torch.as_tensor(mats.numpy())
    else:
        mats = mats.detach().cpu()
    static_f = mats[..., 0]
    dynamic_f = mats[..., 1]
    rest = mats[..., 2]

    s_min, s_max, s_std = float(static_f.min()), float(static_f.max()), float(static_f.std())
    d_min, d_max, d_std = float(dynamic_f.min()), float(dynamic_f.max()), float(dynamic_f.std())
    r_min, r_max = float(rest.min()), float(rest.max())
    max_dyn_minus_stat = float((dynamic_f - static_f).max())

    assert s_min >= s_lo - 1e-6 and s_max <= s_hi + 1e-6, f"Static friction out of [{s_lo}, {s_hi}]: [{s_min}, {s_max}]"
    assert d_min >= d_lo - 1e-6 and d_max <= d_hi + 1e-6, f"Dynamic friction out of [{d_lo}, {d_hi}]: [{d_min}, {d_max}]"
    assert max_dyn_minus_stat <= 1e-6, f"Found dynamic > static: max(dyn - stat) = {max_dyn_minus_stat}"
    assert r_min >= r_lo - 1e-6 and r_max <= r_hi + 1e-6, f"Restitution out of [{r_lo}, {r_hi}]: [{r_min}, {r_max}]"
    assert s_std > 0.01 and d_std > 0.01, f"Friction appears constant: std=({s_std}, {d_std})"

    res = {
        "pass": True,
        "configured_static": [s_lo, s_hi],
        "configured_dynamic": [d_lo, d_hi],
        "configured_restitution": [r_lo, r_hi],
        "sampled_static_min_max_std": [s_min, s_max, s_std],
        "sampled_dynamic_min_max_std": [d_min, d_max, d_std],
        "sampled_restitution_min_max": [r_min, r_max],
        "max_dynamic_minus_static": max_dyn_minus_stat,
        "floor_static": float(env.cfg.scene.terrain.physics_material.static_friction),
        "floor_dynamic": float(env.cfg.scene.terrain.physics_material.dynamic_friction),
        "floor_combine_mode": str(env.cfg.scene.terrain.physics_material.friction_combine_mode),
    }
    print(f"friction randomization check PASS: {res}")
    out["friction_randomization_check"] = res


def check_symmetry(env, agent_cfg, out: dict) -> None:
    """Verify G3d left-right symmetry: involution (<1e-7), static FK mirror (<1e-4 m), reward invariance (+0.6/-0.6)."""
    sym_cfg = getattr(agent_cfg.algorithm, "symmetry_cfg", None)
    if sym_cfg is None:
        return
    print("\n===== f. left-right symmetry checks (involution, FK mirror, reward invariance) =====")
    assert sym_cfg.use_data_augmentation is True, "Expected use_data_augmentation=True"
    assert sym_cfg.use_mirror_loss is False, "Expected use_mirror_loss=False"
    aug_fn = sym_cfg.data_augmentation_func

    robot = env.scene["robot"]
    joint_names = list(getattr(robot.data, "joint_names", None) or robot.joint_names)
    perm_list, sign_list = build_go2_joint_mirror_map(joint_names)
    perm_t = torch.tensor(perm_list, dtype=torch.long, device=env.device)
    sign_t = torch.tensor(sign_list, dtype=torch.float32, device=env.device)

    # (i) Mirror involution on random obs and actions (< 1e-7)
    gen = torch.Generator(device=env.device).manual_seed(1234)
    obs_rand = TensorDict({"policy": torch.randn((32, 48), generator=gen, device=env.device)}, batch_size=[32])
    act_rand = torch.randn((32, 12), generator=gen, device=env.device)
    obs_1, act_1 = aug_fn(env=env, obs=obs_rand, actions=act_rand)
    obs_m1 = TensorDict({"policy": obs_1["policy"][32:]}, batch_size=[32])
    act_m1 = act_1[32:]
    obs_2, act_2 = aug_fn(env=env, obs=obs_m1, actions=act_m1)
    obs_inv_err = float((obs_2["policy"][32:] - obs_rand["policy"]).abs().max())
    act_inv_err = float((act_2[32:] - act_rand).abs().max())
    assert obs_inv_err < 1e-7, f"Obs mirror involution failed: {obs_inv_err}"
    assert act_inv_err < 1e-7, f"Action mirror involution failed: {act_inv_err}"
    print(f"  (i) involution PASS: obs_err={obs_inv_err:.3e}, act_err={act_inv_err:.3e}")

    # (ii) Static FK mirror check on go2.usd (< 1e-4 m)
    q0 = robot.data.default_joint_pos.torch.clone()
    delta_q = torch.tensor(
        [0.18, -0.07, -0.14, 0.22, 0.15, -0.12, 0.21, -0.09, -0.25, 0.18, -0.11, 0.24],
        device=env.device,
        dtype=q0.dtype,
    )
    q_orig = q0.clone()
    q_orig[0] = q0[0] + delta_q
    q_mirr = q0.clone()
    q_mirr[0] = mirror_go2_actions(q_orig[0], perm_t, sign_t)
    v_zero = torch.zeros_like(q0)

    env_origins = env.scene.env_origins.torch if hasattr(env.scene.env_origins, "torch") else env.scene.env_origins
    root_air = robot.data.default_root_state.torch.clone()
    root_air[:, :3] = env_origins + torch.tensor([0.0, 0.0, 1.0], device=env.device)
    root_air[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device)
    root_air[:, 7:] = 0.0

    foot_names = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
    foot_ids, _ = robot.find_bodies(foot_names, preserve_order=True)

    def _eval_feet_body(q_vec: torch.Tensor) -> dict[str, torch.Tensor]:
        robot.write_root_state_to_sim(root_air)
        robot.write_joint_state_to_sim(q_vec, v_zero)
        robot.set_joint_position_target(q_vec)
        robot.write_data_to_sim()
        env.sim.step(render=False)
        robot.update(env.sim.get_physics_dt())
        base_p = robot.data.root_pos_w.torch[0]
        base_q = robot.data.root_quat_w.torch[0]
        out_f = {}
        for fname, fid in zip(foot_names, foot_ids):
            rel_w = (robot.data.body_pos_w.torch[0, int(fid)] - base_p).unsqueeze(0)
            out_f[fname] = quat_apply_inverse(base_q.unsqueeze(0), rel_w)[0].clone()
        return out_f

    feet_orig = _eval_feet_body(q_orig)
    feet_mirr = _eval_feet_body(q_mirr)
    fk_pairs = [("FL_foot", "FR_foot"), ("FR_foot", "FL_foot"), ("RL_foot", "RR_foot"), ("RR_foot", "RL_foot")]
    fk_errors: dict[str, float] = {}
    for a_name, b_name in fk_pairs:
        expected = feet_orig[a_name].clone()
        expected[1] = -expected[1]
        err = float((feet_mirr[b_name] - expected).abs().max())
        fk_errors[f"{a_name}->{b_name}"] = err
    max_fk_err = max(fk_errors.values())
    assert max_fk_err < 1e-4, f"Static FK mirror error >= 1e-4 m: {fk_errors}"
    print(f"  (ii) static FK mirror PASS: max_err={max_fk_err:.3e} m ({fk_errors})")

    # (iii) Reward invariance r(s, a, +0.6) == r(mirror(s), mirror(a), -0.6)
    rm = env.reward_manager
    sensor = env.scene.sensors["contact_forces"]
    command = env.command_manager.get_term("base_velocity").vel_command_b

    # Build L<->R body swap map for all contact sensor bodies
    s_bodies = list(sensor.body_names)
    s_idx = {b: i for i, b in enumerate(s_bodies)}
    body_swap = []
    for b in s_bodies:
        if b.startswith("FL_"):
            body_swap.append(s_idx["FR_" + b[3:]])
        elif b.startswith("FR_"):
            body_swap.append(s_idx["FL_" + b[3:]])
        elif b.startswith("RL_"):
            body_swap.append(s_idx["RR_" + b[3:]])
        elif b.startswith("RR_"):
            body_swap.append(s_idx["RL_" + b[3:]])
        else:
            body_swap.append(s_idx[b])
    body_swap_t = torch.tensor(body_swap, dtype=torch.long, device=env.device)

    # Construct a rich asymmetric physical state in env 0..N-1
    n_e = env.num_envs
    # Small roll/pitch/yaw quaternion (w, x, y, z) normalized; sagittal mirror = (w, -x, y, -z)
    q_base = torch.tensor([0.98, 0.08, -0.05, 0.17], device=env.device).repeat(n_e, 1)
    q_base = q_base / torch.linalg.norm(q_base, dim=-1, keepdim=True)
    q_base_m = q_base * torch.tensor([1.0, -1.0, 1.0, -1.0], device=env.device)

    lin_w = torch.tensor([0.12, -0.07, 0.03], device=env.device).repeat(n_e, 1)
    lin_w_m = lin_w * torch.tensor([1.0, -1.0, 1.0], device=env.device)
    ang_w = torch.tensor([0.09, -0.06, 0.52], device=env.device).repeat(n_e, 1)
    ang_w_m = ang_w * torch.tensor([-1.0, 1.0, -1.0], device=env.device)

    rs_orig = robot.data.default_root_state.torch.clone()
    rs_orig[:, :3] = env_origins + torch.tensor([0.0, 0.0, 0.38], device=env.device)
    rs_orig[:, 3:7] = q_base
    rs_orig[:, 7:10] = lin_w
    rs_orig[:, 10:13] = ang_w

    rs_mirr = rs_orig.clone()
    rs_mirr[:, 3:7] = q_base_m
    rs_mirr[:, 7:10] = lin_w_m
    rs_mirr[:, 10:13] = ang_w_m

    qd_orig = torch.tensor(
        [0.45, -0.32, -0.28, 0.51, 0.80, -0.60, 0.35, -0.42, -0.90, 0.70, -0.55, 0.62],
        device=env.device,
        dtype=q0.dtype,
    ).repeat(n_e, 1)
    qd_mirr = mirror_go2_actions(qd_orig, perm_t, sign_t)
    q_state_orig = q0 + delta_q.unsqueeze(0)
    q_state_mirr = mirror_go2_actions(q_state_orig, perm_t, sign_t)

    act_cur = torch.tensor(
        [0.2, -0.3, 0.4, -0.1, 0.5, -0.2, 0.3, -0.4, 0.1, -0.5, 0.2, 0.3], device=env.device
    ).repeat(n_e, 1)
    act_prev = torch.tensor(
        [0.1, -0.1, 0.2, 0.0, 0.3, -0.1, 0.1, -0.2, 0.0, -0.3, 0.1, 0.1], device=env.device
    ).repeat(n_e, 1)
    act_cur_m = mirror_go2_actions(act_cur, perm_t, sign_t)
    act_prev_m = mirror_go2_actions(act_prev, perm_t, sign_t)

    # Distinct per-body contact forces & air/contact timers
    nb = len(s_bodies)
    nf_orig = torch.zeros((n_e, nb, 3), device=env.device)
    cat_orig = torch.zeros((n_e, nb), device=env.device)
    lat_orig = torch.zeros((n_e, nb), device=env.device)
    cct_orig = torch.zeros((n_e, nb), device=env.device)
    lct_orig = torch.zeros((n_e, nb), device=env.device)
    foot_vals = {
        "FL_foot": ([1.2, 2.3, 45.0], 0.00, 0.28, 0.65, 0.40),
        "FR_foot": ([0.0, 0.0, 0.10], 0.18, 0.22, 0.00, 0.55),
        "RL_foot": ([0.0, 0.0, 0.05], 0.31, 0.35, 0.00, 0.48),
        "RR_foot": ([-0.8, 1.5, 38.0], 0.00, 0.15, 0.42, 0.60),
    }
    for fname, (fvec, cat_v, lat_v, cct_v, lct_v) in foot_vals.items():
        idx_b = s_idx[fname]
        nf_orig[:, idx_b, :] = torch.tensor(fvec, device=env.device)
        cat_orig[:, idx_b] = cat_v
        lat_orig[:, idx_b] = lat_v
        cct_orig[:, idx_b] = cct_v
        lct_orig[:, idx_b] = lct_v

    nf_mirr = nf_orig[:, body_swap_t, :].clone()
    nf_mirr[..., 1] = -nf_mirr[..., 1]
    cat_mirr = cat_orig[:, body_swap_t].clone()
    lat_mirr = lat_orig[:, body_swap_t].clone()
    cct_mirr = cct_orig[:, body_swap_t].clone()
    lct_mirr = lct_orig[:, body_swap_t].clone()

    def _eval_all_rewards(rs, qv, qdv, ac, ap, nf, cat, lat, cct, lct, wz_val) -> dict[str, float]:
        robot.write_root_state_to_sim(rs)
        robot.write_joint_state_to_sim(qv, qdv)
        robot.write_data_to_sim()
        # Update cached robot data without advancing physics time
        robot.data.root_link_state_w.torch[:] = rs
        robot.data.joint_pos.torch[:] = qv
        robot.data.joint_vel.torch[:] = qdv
        robot.data.joint_acc.torch[:] = qdv * 2.0
        robot.data.applied_torque.torch[:] = qdv * 5.0
        env.action_manager._action[:] = ac
        env.action_manager._prev_action[:] = ap
        sensor.data.net_forces_w.torch[:] = nf
        sensor.data.current_air_time.torch[:] = cat
        sensor.data.last_air_time.torch[:] = lat
        sensor.data.current_contact_time.torch[:] = cct
        sensor.data.last_contact_time.torch[:] = lct
        command[:] = torch.tensor([0.0, 0.0, wz_val], device=env.device)
        vals = {}
        total = 0.0
        for name in rm.active_terms:
            tcfg = rm.get_term_cfg(name)
            v = float(tcfg.func(env, **tcfg.params)[0])
            vals[name] = v
            total += v * float(tcfg.weight)
        vals["__total_weighted__"] = total
        return vals

    r_pos = _eval_all_rewards(
        rs_orig, q_state_orig, qd_orig, act_cur, act_prev, nf_orig, cat_orig, lat_orig, cct_orig, lct_orig, +0.6
    )
    r_neg = _eval_all_rewards(
        rs_mirr, q_state_mirr, qd_mirr, act_cur_m, act_prev_m, nf_mirr, cat_mirr, lat_mirr, cct_mirr, lct_mirr, -0.6
    )
    term_diffs = {k: abs(r_pos[k] - r_neg[k]) for k in r_pos}
    max_rew_diff = max(term_diffs.values())
    assert max_rew_diff < 1e-5, f"Reward invariance failed: max_diff={max_rew_diff}, diffs={term_diffs}"
    print(f"  (iii) reward invariance (+0.6 vs -0.6 yaw) PASS: max_diff={max_rew_diff:.3e}")
    for k in ("track_ang_vel_z_exp", "feet_air_time", "hip_abduction_yaw", "worst_foot_stance", "__total_weighted__"):
        if k in r_pos:
            print(f"        {k:22s}: +0.6={r_pos[k]:+.6f}  -0.6={r_neg[k]:+.6f}  diff={term_diffs[k]:.2e}")

    out["symmetry_check"] = {
        "pass": True,
        "use_data_augmentation": bool(sym_cfg.use_data_augmentation),
        "use_mirror_loss": bool(sym_cfg.use_mirror_loss),
        "joint_names": joint_names,
        "joint_perm": perm_list,
        "joint_signs": sign_list,
        "involution_obs_max_err": obs_inv_err,
        "involution_act_max_err": act_inv_err,
        "fk_mirror_errors_m": fk_errors,
        "fk_mirror_max_err_m": max_fk_err,
        "reward_invariance_pos_0p6": r_pos,
        "reward_invariance_neg_0p6": r_neg,
        "reward_invariance_max_diff": max_rew_diff,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default=TASK_ID)
    parser.add_argument("--out", required=True)
    parser.add_argument("--num_envs", type=int, default=64)
    add_launcher_args(parser)
    args, hydra_args = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + hydra_args
    os.makedirs(args.out, exist_ok=True)

    task_id = args.task
    env_cfg, agent_cfg = resolve_task_config(task_id, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = 42
    out: dict = {"task": task_id}
    with launch_simulation(env_cfg, args):
        env = gym.make(task_id, cfg=env_cfg)
        raw = env.unwrapped
        with torch.inference_mode():
            env.reset()
            check_runtime(raw, out)
            check_commands(raw, out)
            check_rewards(raw, out)
            check_worst_foot_stance(raw, out)
            check_friction_randomization(raw, out)
            check_symmetry(raw, agent_cfg, out)
        raw.export_IO_descriptors(args.out)  # deprecated in Isaac Lab 3.0 but still available
        path = os.path.join(args.out, "check_task.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1, default=str)
        print(f"\nwrote {path}\nCHECK_TASK_DONE", flush=True)
        env.close()


if __name__ == "__main__":
    main()
