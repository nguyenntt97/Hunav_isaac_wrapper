#!/usr/bin/env python3
"""Step 0 Probe P7: navmesh bake on the P2 stage (Mesh floor + straight Mesh wall, cm settings).

Run on the Isaac Sim 6.2 host:
    OMNI_KIT_ACCEPT_EULA=YES python fb2_isaac/scripts/probe_step0/p7_navmesh.py \
        --out-dir ~/output/isaac_step0_probe/a
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 0 Probe P7: navmesh bake on P2 stage")
    parser.add_argument("--config", default=str(common.default_config_path()))
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    cfg = common.load_config(args.config)
    out_dir = Path(os.path.expanduser(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    logs: List[str] = []

    def log(msg: str) -> None:
        line = f"[P7] {msg}"
        print(line, flush=True)
        logs.append(line)

    app = common.boot_simulation_app(cfg, extensions=common.BEHAVIOR_EXTENSIONS)
    exit_code = 0
    try:
        stage = common.build_base_stage(cfg)
        common.wait_stage_loaded(app, min_updates=10)
        res = common.configure_and_bake_navmesh(stage, cfg, app)
        log(
            f"bake success={res['success']}, time={res['bake_time_s']:.3f} s, "
            f"extent_m={res['extent_m']}"
        )
        common.write_probe_json(
            out_dir / "p7_navmesh.json",
            "P7",
            {
                "pass": bool(res["success"]),
                **res,
            },
            log_tail=logs[-40:],
        )
    except Exception as exc:
        log(f"FATAL: {exc}\n{traceback.format_exc()}")
        common.write_probe_json(
            out_dir / "p7_navmesh.json",
            "P7",
            {"pass": False, "error": str(exc)},
            log_tail=logs[-40:],
        )
        exit_code = 1
    finally:
        app.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
