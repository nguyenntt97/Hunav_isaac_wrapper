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
    env_cfg, _ = resolve_task_config(task_id, "rsl_rl_cfg_entry_point")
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
        raw.export_IO_descriptors(args.out)  # deprecated in Isaac Lab 3.0 but still available
        path = os.path.join(args.out, "check_task.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1, default=str)
        print(f"\nwrote {path}\nCHECK_TASK_DONE", flush=True)
        env.close()


if __name__ == "__main__":
    main()
