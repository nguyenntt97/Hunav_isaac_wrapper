#!/usr/bin/env python3
"""Step 0 Part B pre-check: inspect Isaac Sim 6.2 shipped Go2 policy and USD assets.

Run on the Isaac Sim host:
    source ~/isaacsim-env/bin/activate
    OMNI_KIT_ACCEPT_EULA=YES python fb2_isaac/scripts/probe_step0/go2_inspect.py \
        --out ~/output/isaac_step0_probe/b
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import traceback
from typing import Any, Dict

from isaacsim import SimulationApp


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inspect Isaac Sim 6.2 Go2 policy and assets.")
    p.add_argument(
        "--out",
        default=os.path.expanduser("~/output/isaac_step0_probe/b"),
        help="Output directory for go2_inspect.json",
    )
    return p.parse_args()


def _check_url(url: str) -> Dict[str, Any]:
    import omni.client

    res, entry = omni.client.stat(url)
    ok = res == omni.client.Result.OK
    return {
        "url": url,
        "resolved": bool(ok),
        "result": str(res),
        "size_bytes": int(entry.size) if ok and entry is not None else None,
    }


def main() -> int:
    args = _parse_args()
    os.makedirs(args.out, exist_ok=True)

    app = SimulationApp({"headless": True, "multi_gpu": False, "active_gpu": 0})
    info: Dict[str, Any] = {
        "argv": sys.argv,
        "python_version": sys.version,
        "isaac_version": None,
        "assets_root": None,
        "asset_checks": {},
        "policy_extension": {},
        "policy_api": {},
        "go2_spec": {},
        "physx_contact_api": {},
    }

    try:
        try:
            from isaacsim.core.version import get_version

            info["isaac_version"] = list(get_version())
        except Exception as exc:
            info["isaac_version_error"] = repr(exc)

        try:
            from isaacsim.storage.native import get_assets_root_path

            root = get_assets_root_path()
            info["assets_root"] = root
            if root:
                for key, rel in [
                    ("isaaclab_go2", "Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd"),
                    ("robots_go2", "Isaac/Robots/Unitree/Go2/go2.usd"),
                ]:
                    info["asset_checks"][key] = _check_url(f"{root.rstrip('/')}/{rel}")
        except Exception as exc:
            info["assets_root_error"] = repr(exc)

        # Discover extension metadata for isaacsim.robot.policy.examples
        try:
            import omni.kit.app

            ext_mgr = omni.kit.app.get_app().get_extension_manager()
            policy_exts = []
            for ext in ext_mgr.get_extensions():
                ext_id = ext.get("id", "")
                if "policy" in ext_id.lower() or "go2" in ext_id.lower():
                    policy_exts.append(
                        {
                            "id": ext_id,
                            "name": ext.get("name"),
                            "version": ext.get("version"),
                            "enabled": ext_mgr.is_extension_enabled(ext_id),
                            "path": ext.get("path"),
                        }
                    )
            info["policy_extension"]["matching_extensions"] = policy_exts
            if not ext_mgr.is_extension_enabled("isaacsim.robot.policy.examples"):
                ext_mgr.set_extension_enabled_immediate("isaacsim.robot.policy.examples", True)
                info["policy_extension"]["enabled_on_demand"] = True
        except Exception as exc:
            info["policy_extension"]["error"] = repr(exc)

        # Inspect shipped Go2 policy API (6.2 RobotPolicyRunner + get_go2_spec + legacy shim)
        try:
            import isaacsim.robot.policy.examples as pe

            info["policy_api"] = {
                "module": pe.__name__,
                "runner_class": f"{pe.RobotPolicyRunner.__module__}.{pe.RobotPolicyRunner.__qualname__}",
                "runner_init_signature": str(inspect.signature(pe.RobotPolicyRunner.__init__)),
                "spec_factory": f"{pe.get_go2_spec.__module__}.{pe.get_go2_spec.__qualname__}",
                "legacy_go2_class": f"{pe.Go2FlatTerrainPolicy.__module__}.{pe.Go2FlatTerrainPolicy.__qualname__}",
                "legacy_go2_removed_shim": "_legacy" in pe.Go2FlatTerrainPolicy.__module__,
            }

            spec = pe.get_go2_spec()
            engines_info: Dict[str, Any] = {}
            for eng_name, art in spec.engines.items():
                engines_info[eng_name] = {
                    "model_path": getattr(art, "model_path", None),
                    "env_config_path": getattr(art, "env_config_path", None),
                    "descriptor_path": getattr(art, "descriptor_path", None),
                    "model_sha256": getattr(art, "model_sha256", None),
                }
            info["go2_spec"] = {
                "name": spec.name,
                "usd_path": spec.usd_path,
                "default_spawn_position": spec.default_spawn_position,
                "default_spawn_orientation": spec.default_spawn_orientation,
                "engines": engines_info,
            }

            # Read physx env config timing and actuator summary
            physx_art = spec.engines.get("physx")
            if physx_art is not None:
                env_cfg = pe.PolicyEnvConfig.from_file(physx_art.env_config_path)
                info["go2_spec"]["physx_env_timing"] = {
                    "physics_dt": getattr(env_cfg.timing, "physics_dt", None),
                    "decimation": getattr(env_cfg.timing, "decimation", None),
                }
                info["go2_spec"]["physx_env_spawn_usd"] = getattr(env_cfg.spawn, "usd_path", None)
        except Exception:
            info["policy_api"]["error"] = traceback.format_exc()

        # Check PhysX contact report interface availability
        try:
            import omni.physx
            from pxr import PhysxSchema

            sim_iface = omni.physx.get_physx_simulation_interface()
            info["physx_contact_api"] = {
                "has_subscribe_contact_report_events": hasattr(
                    sim_iface, "subscribe_contact_report_events"
                ),
                "has_get_contact_report": hasattr(sim_iface, "get_contact_report"),
                "has_PhysxContactReportAPI": hasattr(PhysxSchema, "PhysxContactReportAPI"),
            }
        except Exception as exc:
            info["physx_contact_api"]["error"] = repr(exc)

        out_path = os.path.join(args.out, "go2_inspect.json")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(info, fh, indent=2)

        print(f"[go2_inspect] wrote {out_path}", flush=True)
        print(f"[go2_inspect] isaac_version={info['isaac_version']}", flush=True)
        print(f"[go2_inspect] assets_root={info['assets_root']}", flush=True)
        for k, v in info["asset_checks"].items():
            print(f"[go2_inspect] asset[{k}]: resolved={v['resolved']} ({v['result']})", flush=True)
        print(
            f"[go2_inspect] runner={info['policy_api'].get('runner_class')} "
            f"spec_factory={info['policy_api'].get('spec_factory')}",
            flush=True,
        )
        print(
            f"[go2_inspect] go2_spec.usd_path={info['go2_spec'].get('usd_path')} "
            f"timing={info['go2_spec'].get('physx_env_timing')}",
            flush=True,
        )
        print("[go2_inspect] DONE", flush=True)
        return 0
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
