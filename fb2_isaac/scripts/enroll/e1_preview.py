#!/usr/bin/env python3
"""Preview of an enrollment capture (evaluation side, any machine with OpenCV + ffmpeg, no Isaac Sim).

Writes <out>/e1_rgb_mask_outline.mp4 (H.264, 30 fps, ground-truth mask outline, row and facing angle) and
<out>/e1_contact_sheet.png (8 rows spread over the turn; outline + the 22 projected ground-truth joints).

Usage: python e1_preview.py <sequence folder> --out <dir> [--ffmpeg /path/to/ffmpeg]
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("seq")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    a = ap.parse_args()
    seq, out = Path(a.seq), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gt = seq / "eval_gt"
    sk = np.load(gt / "skeleton_gt.npz")
    cam = json.loads((gt / "camera_gt.json").read_text())
    K = np.array(cam["K"])
    pid = json.loads((gt / "owner.json").read_text())["target_id"]
    n = len(sk["t"])
    W, H = cam["width"], cam["height"]
    p = subprocess.Popen([a.ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "30",
                          "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out / "e1_rgb_mask_outline.mp4")],
                         stdin=subprocess.PIPE)
    pick = {int(i) for i in np.linspace(0, n, 8, endpoint=False)}
    tiles = []
    for i in range(n):
        img = cv2.imread(str(seq / "rgb" / f"{i:06d}.png"))
        m = cv2.imread(str(gt / "semantic_ids" / f"id{pid}" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE)
        cs, _ = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, (0, 255, 0), 1)
        cv2.putText(img, f"row {i}  facing {sk['facing_rel_cam_deg'][i]:+.1f} deg", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1,
                    cv2.LINE_AA)
        p.stdin.write(img.tobytes())
        if i in pick:
            t = img.copy()
            J = sk["joints_cam_m"][i]
            uv = J[:, :2] / J[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
            for u, v in uv:
                cv2.circle(t, (int(round(u)), int(round(v))), 3, (0, 0, 255), -1, cv2.LINE_AA)
            tiles.append(t[40:480, 140:500])
    p.stdin.close()
    if p.wait() != 0:
        raise SystemExit("ffmpeg failed")
    cv2.imwrite(str(out / "e1_contact_sheet.png"), np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]))
    print(f"{out}: {n} frames, contact sheet rows {sorted(pick)}")


if __name__ == "__main__":
    main()
