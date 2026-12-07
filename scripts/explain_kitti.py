"""SunCheck-X on real KITTI frames, checked against the laser scanner.

    python scripts/explain_kitti.py --cache outputs/cache --lidar outputs/lidar_maps --workers 8

The laser is used only to check the explanation, never to make it. Per frame and depth model:

Localisation. Caster pixels (pixels that decide at least one determined road pixel) with a laser return are
split by their laser shape error e = |log(s d / L)| (s: median scale of the frame, so global scale is
removed as the shadow cannot see it). We report the AUROC with which the SunCheck-X blame (most negative
first) finds the pixels in the top quartile of e, against three explanation baselines that use no sun:
depth-edge strength |grad log d| (errors concentrate at depth discontinuities), depth (far is worse), and
the unsigned number of road pixels a caster decides (shadow area). To test whether the sun adds information to
the sun-free priors, the ranks of edge strength and depth are fused with and without the blame (unweighted
mean of ranks, as the paper's Fused observation).

Counterfactual repair. The image is cut into SLIC superpixels; the superpixel with the lowest per-caster AUC
(below 1/2, at least 20 shadow pixels) gets a counterfactual rescaling (explain.counterfactual_scale).
The laser says how that superpixel should really be rescaled relative to the rest of the frame,
r = median(L / d) in the segment / median(L / d) of the frame. We report how often the counterfactual
moves the depth in the right direction (sign of log f equal to the sign of log r, among segments with
|log r| > 0.05) and the correlation of log f with log r.
Writes outputs/study/kitti_explain.csv (frame x model) and kitti_explain_cf.csv.
"""
import argparse
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import explain as ex  # noqa: E402
import observability as obs  # noqa: E402

MODELS = ["dav2-s", "dav2-l", "depthpro", "moge2-l"]
H_MAX = 20.0


def roc(score, label):
    """AUROC of score for binary label (ties 1/2); nan if a class has fewer than 10 members."""
    pos, neg = label.sum(), (~label).sum()
    if pos < 10 or neg < 10:
        return np.nan
    r = rankdata(score)
    return float((r[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def frame(args):
    key, cache, lidar = args
    lp = Path(lidar) / f"{key}.npy"
    if not lp.exists():
        return [], []
    from skimage.segmentation import slic

    z = np.load(Path(cache) / f"{key}.npz")
    L = np.load(lp).astype(np.float64)
    img, receiver, sky, K, s = z["img"], z["receiver"], z["sky"], z["K"], z["sun"]
    observations = {"dark": obs.darkness(img, receiver), "net": z["prob"].astype(np.float64)}
    segs = slic(img, n_segments=150, compactness=10, start_label=0)
    rows, cfs = [], []
    for m in MODELS:
        if f"depth_{m}" not in z:
            continue
        d = z[f"depth_{m}"].astype(np.float64)
        region = receiver & (d > 0)
        if region.sum() < 200:
            continue
        ok = (L > 1.0) & (L < 80) & (d > 0)
        if ok.sum() < 50:
            continue
        sc = np.median(L[ok] / d[ok])
        err = np.where(ok, np.abs(np.log(np.maximum(sc * d, 1e-3) / np.maximum(L, 1e-3))), np.nan)
        gy = obs.ground_level(d, K, region)
        state, caster = ex.render_traced(d, K, s, gy, h_max=H_MAX, sky=sky, only=region)
        det = region & (state != obs.UNDETERMINED)
        c = caster[det]
        c = c[c >= 0]
        n_decided = np.bincount(c, minlength=d.size).reshape(d.shape)
        is_caster = n_decided > 0
        gy_, gx_ = np.gradient(np.log(np.maximum(d, 1e-3)))
        edge = np.hypot(gx_, gy_)
        for oname, q in observations.items():
            contrib, a = ex.auc_contributions(q, state, region)
            if not np.isfinite(a):
                continue
            blame, _ = ex.blame_map(contrib, state, caster)
            sel = is_caster & ok & ~receiver  # casters with a laser return, off the road surface itself
            row = dict(key=key, model=m, obs=oname, auc=a, coverage=float(det.sum() / region.sum()),
                       n_casters=int(is_caster.sum()), n_eval=int(sel.sum()))
            if sel.sum() >= 40:
                e = err[sel]
                top = e >= np.quantile(e, 0.75)
                bmean = blame[sel] / n_decided[sel]  # blame per decided road pixel (size-normalised)
                row.update(roc_blame=roc(-blame[sel], top), roc_bmean=roc(-bmean, top),
                           roc_edge=roc(edge[sel], top), roc_depth=roc(d[sel], top),
                           roc_area=roc(n_decided[sel].astype(float), top),
                           # does the sun add to the sun-free priors? unweighted rank fusion, nothing tuned
                           roc_prior=roc(rankdata(edge[sel]) + rankdata(d[sel]), top),
                           roc_prior_sun=roc(rankdata(edge[sel]) + rankdata(d[sel]) + rankdata(-bmean), top),
                           err_blamed=float(np.mean(e[blame[sel] < 0])) if (blame[sel] < 0).any() else np.nan,
                           err_credited=float(np.mean(e[blame[sel] > 0])) if (blame[sel] > 0).any() else np.nan)
            rows.append(row)
            # counterfactual repair of the most blamed superpixel (off the road): lowest per-caster AUC, the
            # ranking chosen on the synthetic development scenes
            off_road = np.array([(receiver & (segs == i)).mean() <= 0.5 for i in range(segs.max() + 1)])
            ca_seg = {i: v for i, v in ex.caster_auc(contrib, state, caster, segs, min_count=20).items() if off_road[i]}
            if not ca_seg:
                continue
            worst = min(ca_seg, key=ca_seg.get)
            if ca_seg[worst] >= 0.5:
                continue
            seg_ids = [i for i in range(segs.max() + 1) if off_road[i]]
            seg = (segs == worst) & ~receiver & (d > 0)
            lseg = seg & ok
            if lseg.sum() < 5:
                continue
            f, aucs, best = ex.counterfactual_scale(d, K, s, region, q, seg, h_max=H_MAX)
            r_true = float(np.median(L[lseg] / d[lseg]) / sc)
            gain = float(np.nanmax(aucs) - aucs[np.argmin(np.abs(f - 1))]) if np.isfinite(aucs).any() else np.nan
            # random superpixel with a laser return, for the chance level of the sign test
            cand = [i for i in seg_ids if ((segs == i) & ok & ~receiver).sum() >= 5 and i != worst]
            rand = cand[zlib.crc32(key.encode()) % len(cand)] if cand else None
            cfs.append(dict(key=key, model=m, obs=oname, caster_auc=ca_seg[worst], cf=best, r_true=r_true,
                            auc_gain=gain,
                            err_seg=float(np.nanmean(err[lseg])),
                            err_other=float(np.nanmean(err[ok & ~receiver & ~seg])),
                            err_random=float(np.nanmean(err[(segs == rand) & ok])) if cand else np.nan))
    return rows, cfs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / "outputs/cache"))
    ap.add_argument("--lidar", default=str(ROOT / "outputs/lidar_maps"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    keys = pd.read_csv(Path(a.cache) / "frames.csv").key.tolist()
    if a.limit:
        keys = keys[: a.limit]
    with Pool(a.workers) as pool:
        res = pool.map(frame, [(k, a.cache, a.lidar) for k in keys], chunksize=2)
    out = ROOT / "outputs/study"
    rows = pd.DataFrame([r for rs, _ in res for r in rs])
    cfs = pd.DataFrame([c for _, cs in res for c in cs])
    rows.to_csv(out / "kitti_explain.csv", index=False)
    cfs.to_csv(out / "kitti_explain_cf.csv", index=False)
    print(rows.groupby(["obs", "model"])[["roc_bmean", "roc_edge", "roc_depth", "roc_prior", "roc_prior_sun"]].mean().round(3))


if __name__ == "__main__":
    main()
