#!/usr/bin/env python3
"""Train ``FB2-Velocity-Flat-Go2-Yaw-v0`` with Isaac Lab's own rsl_rl training entry point.

This is a thin wrapper: it registers our task and then calls the same function as ``isaaclab train``. Every extra
argument is forwarded unchanged (``--num_envs``, ``--max_iterations``, ``--seed``, ``--headless``, ``--device`` ...).
Logs go to ``<current directory>/logs/rsl_rl/fb2_go2_flat_yaw/<time>/``.

Usage (Isaac Lab venv):
    python fb2_isaac/training/train.py --headless --device cuda:0 --seed 42 --max_iterations 1500
"""

import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, _REPO_ROOT)

# Same as Isaac Lab's scripts/reinforcement_learning/train.py: must be set before any Warp kernel is defined.
import warp as wp  # noqa: E402

wp.config.enable_backward = False

from isaaclab_rl.entrypoints import run_train_cli  # noqa: E402

from fb2_isaac.training.go2_flat_yaw import TASK_ID  # noqa: E402  (registers the task)


def main() -> int:
    return run_train_cli(["--rl_library", "rsl_rl", "--task", TASK_ID, *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
