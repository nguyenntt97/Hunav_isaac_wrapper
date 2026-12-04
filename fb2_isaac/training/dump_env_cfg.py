#!/usr/bin/env python3
"""Write the resolved env.yaml / agent.yaml of a task WITHOUT starting the simulator (no GPU needed).

Usage (Isaac Lab venv):
    python fb2_isaac/training/dump_env_cfg.py --out <dir> [--task FB2-Velocity-Flat-Go2-Yaw-v0] [-- <hydra overrides>]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import isaaclab_tasks  # noqa: E402, F401
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

from fb2_isaac.training.go2_flat_yaw import TASK_ID  # noqa: E402
import fb2_isaac.training.go2_flat_yaw_g3  # noqa: E402, F401  (registers G3a / G3b tasks)
import fb2_isaac.training.go2_flat_yaw_g3c  # noqa: E402, F401  (registers G3c / G3d tasks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default=TASK_ID)
    parser.add_argument("--out", required=True)
    args, hydra = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + [a for a in hydra if a != "--"]
    env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
    os.makedirs(args.out, exist_ok=True)
    dump_yaml(os.path.join(args.out, "env.yaml"), env_cfg)
    dump_yaml(os.path.join(args.out, "agent.yaml"), agent_cfg)
    print(f"wrote {args.out}/env.yaml and agent.yaml for {args.task}")


if __name__ == "__main__":
    main()
