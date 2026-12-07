"""Save the projected LiDAR depth of every cached KITTI frame (quarter resolution) for SunCheck-X.

    python scripts/lidar_maps.py --cache outputs/cache --out outputs/lidar_maps

Same projection as lidar_reference.py; writes one float16 <key>.npy per frame (0 = no return).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from lidar_reference import S3, calib_for, project  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default=str(ROOT / "outputs" / "cache"))
    p.add_argument("--calib", default=str(ROOT / "outputs" / "kitti_calib"))
    p.add_argument("--out", default=str(ROOT / "outputs" / "lidar_maps"))
    a = p.parse_args()
    from remotezip import RemoteZip

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    index = pd.read_csv(Path(a.cache) / "frames.csv")
    for drive, g in index.groupby("drive"):
        todo = [r for _, r in g.iterrows() if not (out / f"{r['key']}.npy").exists()]
        if not todo:
            continue
        for attempt in range(4):
            try:
                calib = calib_for(drive[:10], a.calib)
                with RemoteZip(f"{S3}/{drive}/{drive}_sync.zip") as zz:
                    velo = {int(Path(n).stem): n for n in zz.namelist()
                            if "/velodyne_points/data/" in n and n.endswith(".bin")}
                    for r in todo:
                        if int(r["frame"]) not in velo:
                            continue
                        pts = np.frombuffer(zz.read(velo[int(r["frame"])]), np.float32).reshape(-1, 4)
                        z = np.load(Path(a.cache) / f"{r['key']}.npz")
                        L = project(pts, calib, z["K"], z["receiver"].shape)
                        np.save(out / f"{r['key']}.npy", L.astype(np.float16))
                break
            except Exception as e:  # network resets
                print(f"retry {drive} ({attempt + 1}): {e!r}"[:200], flush=True)
                time.sleep(10 * (attempt + 1))
        print(drive, flush=True)
