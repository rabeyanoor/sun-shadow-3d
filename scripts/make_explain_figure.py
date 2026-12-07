"""Qualitative SunCheck-X figure on KITTI: image, three-state rendering, contributions and caster blame.

    python scripts/make_explain_figure.py --out paper_q1/fig/explain.pdf [--keys KEY ...]

Without --keys, the frames are chosen automatically from outputs/study/kitti_explain.csv as the DA-V2-S frames
with the largest per-frame blame AUROC against the laser and the median one (no hand picking). The laser
error panel is for reference only; SunCheck-X never sees it.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import explain as ex  # noqa: E402
import observability as obs  # noqa: E402

MODEL = "dav2-s"


def panels(key, cache, lidar):
    z = np.load(Path(cache) / f"{key}.npz")
    img, road, sky, K, s = z["img"], z["receiver"], z["sky"], z["K"], z["sun"]
    d = z[f"depth_{MODEL}"].astype(np.float64)
    q = obs.darkness(img, road)
    r = ex.explain(d, K, s, road & (d > 0), q, sky=sky)
    L = np.load(Path(lidar) / f"{key}.npy").astype(np.float64)
    ok = (L > 1) & (L < 80) & (d > 0)
    sc = np.median(L[ok] / d[ok])
    err = np.where(ok, np.abs(np.log(np.maximum(sc * d, 1e-3) / np.maximum(L, 1e-3))), np.nan)
    return img, r, err, road


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / "outputs/cache"))
    ap.add_argument("--lidar", default=str(ROOT / "outputs/lidar_maps"))
    ap.add_argument("--out", default=str(ROOT / "paper_q1/fig/explain.pdf"))
    ap.add_argument("--keys", nargs="*")
    a = ap.parse_args()
    keys = a.keys
    if not keys:
        t = pd.read_csv(ROOT / "outputs/study/kitti_explain.csv")
        t = t[(t.obs == "dark") & (t.model == MODEL) & (t.coverage > 0.3)].dropna(subset=["roc_bmean"])
        t = t.sort_values("roc_bmean")
        keys = [t.key.iloc[-1], t.key.iloc[len(t) // 2]]
    fig, axes = plt.subplots(len(keys), 4, figsize=(14, 1.45 * len(keys) + 0.4))
    axes = np.atleast_2d(axes)
    for row, key in zip(axes, keys):
        img, r, err, road = panels(key, a.cache, a.lidar)
        st = r["state"]
        rgb = np.zeros(st.shape + (3,))
        rgb[st == obs.SHADOW] = (0.85, 0.15, 0.15)
        rgb[st == obs.LIT] = (0.95, 0.8, 0.2)
        rgb[st == obs.UNDETERMINED] = (0.6, 0.6, 0.6)
        mask = st != obs.UNDETERMINED
        row[0].imshow(img)
        row[1].imshow(img)
        row[1].imshow(np.dstack([rgb, 0.65 * mask]))
        c = np.where(np.isfinite(r["contrib"]), r["contrib"], np.nan)
        row[2].imshow(img.mean(-1), cmap="gray")
        row[2].imshow(c, cmap="RdBu", vmin=-0.5, vmax=0.5)
        b = np.where(road, 0.0, r["blame"])  # casters off the road surface, as in the evaluation
        lim = np.nanpercentile(np.abs(b[b != 0]), 98) if (b != 0).any() else 1
        row[3].imshow(img.mean(-1), cmap="gray")
        bb = np.where(b != 0, b, np.nan)
        row[3].imshow(bb, cmap="RdBu", vmin=-lim, vmax=lim, interpolation="nearest")
        row[3].contour(road, levels=[0.5], colors="white", linewidths=0.4)
        yy, xx = np.nonzero(np.isfinite(err) & (err > np.nanpercentile(err, 90)))
        row[3].scatter(xx, yy, s=0.6, c="lime", marker="s", linewidths=0, alpha=0.55)
        row[0].set_ylabel(f"{key[11:21]}\n{key[-4:]}", fontsize=7)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
    titles = ["Image", "Rendered: shadow / lit / undetermined", "Contribution $c(u)$ (blue: agrees)",
              "Caster blame $B$ (red: contradicted); green: laser error top 10%"]
    for ax, ttl in zip(axes[0], titles):
        ax.set_title(ttl, fontsize=8)
    fig.tight_layout(pad=0.3)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, bbox_inches="tight")
    fig.savefig(Path(a.out).with_suffix(".png"), dpi=200, bbox_inches="tight")
    print("wrote", a.out, keys)


if __name__ == "__main__":
    main()
