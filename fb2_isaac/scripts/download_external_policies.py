#!/usr/bin/env python3
"""Download and verify off-the-shelf Unitree Go2 policies (not committed to git).

Downloads external checkpoints into a local directory outside the repo and
verifies their SHA-256 digests so third-party binaries with restrictive or
non-MIT licences (NVIDIA Omniverse assets, CC BY-NC-SA 4.0 HIMLoco) are never
redistributed inside this public repository.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import urllib.request
from typing import Dict

EXTERNAL_POLICIES: Dict[str, Dict[str, str]] = {
    "isaaclab_flat_physx": {
        "filename": "isaaclab_flat_physx.pt",
        "url": (
            "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
            "Assets/Isaac/6.2/Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/"
            "Isaac-Velocity-Flat-UnitreeGo2_physx_none_rsl_rl.pt"
        ),
        "sha256": "b041421cc463bd8e748f4ad35a156c7f718b24497d46df224ae4c8371d48dfcf",
        "licence": "NVIDIA Omniverse / Isaac Sim Additional Software and Materials License (code: BSD-3-Clause)",
    },
    "isaaclab_rough_physx": {
        "filename": "isaaclab_rough_physx.pt",
        "url": (
            "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
            "Assets/Isaac/6.2/Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/"
            "Isaac-Velocity-Rough-UnitreeGo2_physx_none_rsl_rl.pt"
        ),
        "sha256": "72f00e64578886dda8be67e17dc3dddf844d432c1cd513e925a021c76ecb5a7a",
        "licence": "NVIDIA Omniverse / Isaac Sim Additional Software and Materials License (code: BSD-3-Clause)",
    },
    "himloco": {
        "filename": "himloco.pt",
        "url": "https://raw.githubusercontent.com/fan-ziqi/rl_sar/main/policy/go2/himloco/himloco.pt",
        "sha256": "d9945f85a39944aaf241a67f7d2b25a15326a0222d0e503aeb05a7f188430509",
        "licence": "rl_sar: Apache-2.0; HIMLoco upstream (Sage-PhysicalAI/HIMLoco): CC BY-NC-SA 4.0 (non-commercial research)",
    },
    "himloco_config": {
        "filename": "himloco_config.yaml",
        "url": "https://raw.githubusercontent.com/fan-ziqi/rl_sar/main/policy/go2/himloco/config.yaml",
        "sha256": "67179d241385bc142ffe02d0b1c04899f46f2ae9f9eef6e57935a6f57c5430c5",
        "licence": "rl_sar: Apache-2.0",
    },
    "go2_base": {
        "filename": "go2_base.yaml",
        "url": "https://raw.githubusercontent.com/fan-ziqi/rl_sar/main/policy/go2/base.yaml",
        "sha256": "78e9b9c2be72544ab334362535ab876630808f87170ec3e38c56f9817cd53d02",
        "licence": "rl_sar: Apache-2.0",
    },
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        default=os.path.expanduser("~/output/isaac_g4/downloads"),
        help="Local cache directory outside the repo",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        choices=sorted(EXTERNAL_POLICIES.keys()),
        default=None,
        help="Optional subset of keys to download",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    keys = args.only if args.only else list(EXTERNAL_POLICIES.keys())

    for key in keys:
        spec = EXTERNAL_POLICIES[key]
        dst = os.path.join(args.out_dir, spec["filename"])
        if os.path.isfile(dst) and sha256_file(dst) == spec["sha256"]:
            print(f"[ok/cached] {key}: {dst} ({os.path.getsize(dst)} B) sha256={spec['sha256']}")
            continue
        print(f"[download]  {key}: {spec['url']}")
        urllib.request.urlretrieve(spec["url"], dst)
        got = sha256_file(dst)
        if got != spec["sha256"]:
            raise SystemExit(f"SHA-256 mismatch for {key}: got {got}, expected {spec['sha256']}")
        print(f"[verified]  {key}: {dst} ({os.path.getsize(dst)} B) sha256={got}")
        print(f"            licence: {spec['licence']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
