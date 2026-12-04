#!/usr/bin/env python3
"""Train ``FB2-Velocity-Flat-Go2-Yaw-v0`` with Isaac Lab's own rsl_rl training entry point.

This is a thin wrapper: it registers our task and then calls the same function as ``isaaclab train``. Every extra
argument is forwarded unchanged (``--num_envs``, ``--max_iterations``, ``--seed``, ``--device`` ...).
Logs go to ``<current directory>/logs/rsl_rl/fb2_go2_flat_yaw/<time>/``.

Usage (Isaac Lab venv):
    HEADLESS=1 python fb2_isaac/training/train.py --viz none --device cuda:0 --seed 42 --max_iterations 1500
(Isaac Lab 3.0 has no --headless flag any more: it runs headless unless ``--viz kit`` is given.)
"""

import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, _REPO_ROOT)

# Same as Isaac Lab's scripts/reinforcement_learning/train.py: must be set before any Warp kernel is defined.
import warp as wp  # noqa: E402

wp.config.enable_backward = False

from isaaclab_rl.entrypoints import run_train_cli  # noqa: E402

from fb2_isaac.training.go2_flat_yaw import TASK_ID  # noqa: E402  (registers G2 task)
import fb2_isaac.training.go2_flat_yaw_g3  # noqa: E402, F401  (registers G3a / G3b tasks)
import fb2_isaac.training.go2_flat_yaw_g3c  # noqa: E402, F401  (registers G3c / G3d tasks)


def main() -> int:
    argv = list(sys.argv[1:])
    if "--task" not in argv:
        argv = ["--task", TASK_ID, *argv]
    return run_train_cli(["--rl_library", "rsl_rl", *argv])


if __name__ == "__main__":
    raise SystemExit(main())
