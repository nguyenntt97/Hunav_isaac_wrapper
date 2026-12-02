#!/usr/bin/env python3
"""Compare a new policy's env.yaml with the reference env.yaml of ``src/config/policies/go2`` (plain Python, no GPU).

Two comparisons:
  A. every field of the actuator / action / observation / initial state / timing blocks, printed equal or not, plus all
     differing fields of the other blocks (rewards, commands, events, ...);
  B. what Isaac Sim 6.2's own ``PolicyEnvConfig`` (used by ``backends/robot_go2.py`` through ``RobotPolicyRunner``)
     reads from both files: per-joint gains, limits, armature, default pose, DC motor spec, timing, spawn properties.

Exit code 0 if every deployment field (A, strict blocks, up to the accepted renames below) and B agree, else 1.

Usage:
    python compare_env_yaml.py --ref src/config/policies/go2/env.yaml --new <env.yaml> \
        --isaacsim-policy-ext <site-packages>/isaacsim/exts/isaacsim.robot.policy.examples --out-json cmp.json
"""

import argparse
import importlib.util
import json
import os
import sys
import types

import yaml

#: Blocks that must match field by field (they define what the policy sees and what its actions do).
STRICT = (
    "decimation",
    "sim.dt",
    "sim.use_newton_actuators",
    "scene.robot.actuators",
    "scene.robot.init_state",
    "scene.robot.soft_joint_pos_limit_factor",
    "actions",
    "observations",
)

#: Fields that exist only in the newer Isaac Lab schema. They are accepted ONLY with the value that reproduces the older
#: behaviour (no observation delay, no history) or, for the renamed limits, with the value of the older field.
NEUTRAL_NEW_FIELDS = {
    "delay_min_lag": 0,
    "delay_max_lag": 0,
    "delay_hold_prob": 1.0,
    "history_order": "term",
}
RENAMED_FIELDS = {"actuator_effort_limit": "effort_limit", "actuator_velocity_limit": "velocity_limit"}

JOINTS = tuple(f"{leg}_{part}_joint" for part in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR"))


class _Loader(yaml.SafeLoader):
    """Safe loader that maps python tuples / unknown tags to plain containers."""


def _unknown(loader, _suffix, node):
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    return loader.construct_scalar(node)


_Loader.add_multi_constructor("tag:yaml.org,2002:python/", _unknown)


def load(path):
    with open(path, encoding="utf-8") as fh:
        return yaml.load(fh, Loader=_Loader)


def flatten(node, prefix=""):
    if isinstance(node, dict) and node:
        out = {}
        for key, value in node.items():
            out.update(flatten(value, f"{prefix}.{key}" if prefix else str(key)))
        return out
    return {prefix: node}


def isaacsim_view(path, ext_dir):
    """Parse ``path`` with Isaac Sim 6.2's env_config.py (its only in-package import is stubbed by a file read)."""
    base = os.path.join(ext_dir, "isaacsim", "robot", "policy", "examples")
    pkg = types.ModuleType("_policy_examples")
    pkg.__path__ = [base]
    spec_stub = types.ModuleType("_policy_examples.spec")

    def read_artifact_bytes(p):
        with open(p, "rb") as fh:
            return fh.read()

    spec_stub.read_artifact_bytes = read_artifact_bytes
    sys.modules["_policy_examples"] = pkg
    sys.modules["_policy_examples.spec"] = spec_stub
    spec = importlib.util.spec_from_file_location("_policy_examples.env_config", os.path.join(base, "env_config.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    cfg = mod.PolicyEnvConfig.from_file(path)
    jp = cfg.joint_properties(JOINTS)
    specs = cfg.actuator_model_specs(JOINTS)
    view = {
        "timing": vars(cfg.timing),
        "joint_properties": vars(jp),
        "actuator_model_specs": [vars(s) for s in specs],
        "initial_root_pose": cfg.initial_root_pose,
        "startup_material_events": [vars(e) for e in cfg.startup_material_events],
        "spawn.usd_path": cfg.spawn.usd_path,
        "spawn.articulation_props": {
            k: v for k, v in dict(cfg.spawn.articulation_props).items() if v is not None and not k.startswith("_")
        },
        "spawn.rigid_body_props": {
            k: v for k, v in dict(cfg.spawn.rigid_body_props).items() if v is not None and not k.startswith("_")
        },
        "spawn.joint_drive_props": dict(cfg.spawn.joint_drive_props),
    }
    return json.loads(json.dumps(view, default=str))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--new", required=True)
    parser.add_argument("--isaacsim-policy-ext", required=True)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    ref, new = flatten(load(args.ref)), flatten(load(args.new))
    missing = "<absent>"

    print("== A. env.yaml fields: deployment blocks (all fields) ==")
    rows, strict_diffs = [], []
    for key in sorted(set(ref) | set(new)):
        if not any(key == s or key.startswith(s + ".") for s in STRICT):
            continue
        a, b = ref.get(key, missing), new.get(key, missing)
        # An absent field and an explicit null mean the same thing to every consumer.
        status = "equal" if a == b or {str(a), str(b)} <= {missing, "None"} else "DIFFERENT"
        parent, _, leaf = key.rpartition(".")
        if status == "DIFFERENT" and a == missing:
            if leaf in NEUTRAL_NEW_FIELDS and b == NEUTRAL_NEW_FIELDS[leaf]:
                status = "new field, neutral value"
            elif leaf in RENAMED_FIELDS and b == ref.get(f"{parent}.{RENAMED_FIELDS[leaf]}", missing):
                status = "renamed field, same value"
        rows.append({"field": key, "ref": a, "new": b, "status": status})
        if status == "DIFFERENT":
            strict_diffs.append(key)
        print(f"[{status}] {key}: {a!r} | {b!r}")

    print("\n== A2. differing fields of the other blocks ==")
    other = []
    for key in sorted(set(ref) | set(new)):
        if any(key == s or key.startswith(s + ".") for s in STRICT):
            continue
        a, b = ref.get(key, missing), new.get(key, missing)
        if a != b and not {str(a), str(b)} <= {missing, "None"}:
            other.append({"field": key, "ref": a, "new": b})
            print(f"!= {key}: {a!r} | {b!r}")

    print("\n== B. Isaac Sim 6.2 PolicyEnvConfig view ==")
    va, vb = isaacsim_view(args.ref, args.isaacsim_policy_ext), isaacsim_view(args.new, args.isaacsim_policy_ext)
    fa, fb = flatten(va), flatten(vb)
    view_rows, view_diffs = [], []
    for key in sorted(set(fa) | set(fb)):
        a, b = fa.get(key, missing), fb.get(key, missing)
        status = "equal" if a == b else "DIFFERENT"
        # The spec of backends/robot_go2.py passes its own USD URL; env.yaml's path is only a fallback there.
        if status == "DIFFERENT" and key == "spawn.usd_path":
            status = "different, overridden by robot_go2.py"
        view_rows.append({"field": key, "ref": a, "new": b, "status": status})
        if status == "DIFFERENT":
            view_diffs.append(key)
        print(f"[{status}] {key}: {a!r} | {b!r}")

    print(f"\nstrict env.yaml differences: {strict_diffs}")
    print(f"PolicyEnvConfig differences: {view_diffs}")
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "ref": args.ref,
                    "new": args.new,
                    "deployment_fields": rows,
                    "strict_differences": strict_diffs,
                    "other_differences": other,
                    "policy_env_config_fields": view_rows,
                    "policy_env_config_differences": view_diffs,
                },
                fh,
                indent=1,
                default=str,
            )
    return 0 if not strict_diffs and not view_diffs else 1


if __name__ == "__main__":
    raise SystemExit(main())
