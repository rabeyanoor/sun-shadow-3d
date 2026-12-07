"""Anytime-valid monitoring on real frames: false alarms and detection delay of the SunCheck monitor.

    python scripts/monitor_study.py --data kitti --evals outputs/kaggle_eval_s*/kitti_eval_shard.csv
    python scripts/monitor_study.py --data panda --evals outputs/kaggle_evalp_s*/kitti_eval_shard.csv

Per-frame SunCheck scores at the true geometry and under the corruptions of the paper come from the frame
evaluation (shadow_eval.py output). For each of R random splits, half of the drives (sequences) form the
reference period of a camera that is known to be correct; the other drives are streamed in a random drive
order, frames in time order within a drive. Under the null the stream stays correct; under a fault the
frames after a random change point carry the score of the corrupted geometry of the same frame:
    focal k = 0.71 or 1.41    a wrong intrinsics file (or, equally, a depth compression, Cor. 1)
    shape gamma = 0.6         a depth model that compresses depth
    sun azimuth +30 deg       a wrong heading or time stamp (a positive control)
    model swap                the camera silently switches to the depth model with the worst laser shape
                              error (the reference uses the best one)
Scale is not tested: it is invisible (Prop. 1). Both units are run: frame (every frame one observation) and
drive (one observation per drive: the mean AUC of its defined frames). Writes outputs/study/<data>_monitor.csv (one row per split,
fault and detector) and <data>_monitor_summary.csv.
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import monitor as mon  # noqa: E402

COLS = ["key", "drive", "frame", "stamp", "elevation", "azimuth", "sun_z", "model", "obs", "exp", "value", "auc", "det_frac"]


def load(paths, cache):
    if cache.exists():
        return pd.read_csv(cache)
    parts = [pd.read_csv(p, usecols=COLS) for p in sorted(paths)]
    d = pd.concat(parts, ignore_index=True)
    keep = d.exp.isin(["focal_grid", "shape", "sun_azimuth"])
    d = d[keep].drop_duplicates(["key", "model", "obs", "exp", "value"])
    d.to_csv(cache, index=False)
    return d


def regime(elev, sun_z):
    """Mondrian regime: sun elevation band (<25, 25-45, >45 deg) x sun ahead / behind the camera."""
    return (np.digitize(elev, [25, 45]) * 2 + (np.asarray(sun_z) > 0)).astype(int)


def table(d, model, obs, exp, value):
    t = d[(d.model == model) & (d.obs == obs) & (d.exp == exp) & np.isclose(d.value, value)]
    return t.set_index("key").auc


def run(d, obs, model_ref, model_worst, splits, alpha, alpha_sr, unit, seed):
    """unit = "frame": every frame is one observation (assumes frames are exchangeable, which consecutive
    frames of a drive are not); unit = "drive": one observation per drive, its mean AUC over the defined
    frames (drives are exchangeable, frames within a drive need not be)."""
    rng = np.random.default_rng(seed)
    frames = d.drop_duplicates("key").set_index("key")[["drive", "frame", "elevation", "sun_z"]].sort_values(
        ["drive", "frame"])
    drives = frames.drive.unique()
    m = model_ref
    truth = table(d, m, obs, "focal_grid", 1.0)
    faults = {"null": truth, "focal 0.71": table(d, m, obs, "focal_grid", 0.7071),
              "focal 1.41": table(d, m, obs, "focal_grid", 1.4142), "shape 0.6": table(d, m, obs, "shape", 0.6),
              "sun +30": table(d, m, obs, "sun_azimuth", 30), "model swap": table(d, model_worst, obs, "focal_grid", 1.0)}

    def units(keys, scores):
        if unit == "frame":
            f = frames.loc[keys]
            return scores.reindex(keys).to_numpy(), regime(f.elevation.to_numpy(), f.sun_z.to_numpy())
        f = frames.loc[keys].assign(auc=scores.reindex(keys).to_numpy())
        g = f.groupby("drive", sort=False)
        a = g.auc.mean().to_numpy()  # nan if no frame of the drive is defined
        reg = regime(g.elevation.median().to_numpy(), g.sun_z.median().to_numpy())
        return a, reg

    rows = []
    n_ref = int(round(0.6 * len(drives)))
    for r in range(splits):
        perm = rng.permutation(drives)
        ref_keys = frames.index[frames.drive.isin(perm[:n_ref])]
        test_keys = pd.Index(np.concatenate([frames.index[frames.drive == dr] for dr in perm[n_ref:]]))
        a_ref, g_ref = units(ref_keys, truth)
        pre, g_test = units(test_keys, truth)
        n = len(pre)
        tau = int(rng.integers(n // 10, n // 3 + 1))  # change point (in units)
        u_seed = rng.integers(1 << 31)
        for fname, ftab in faults.items():
            post, _ = units(test_keys, ftab)
            stream = pre.copy() if fname == "null" else np.where(np.arange(n) >= tau, post, pre)
            for cond in ("pooled", "mondrian"):
                g1, g2 = (g_ref, g_test) if cond == "mondrian" else (None, None)
                p = mon.conformal_pvalues(-a_ref, -stream, np.random.default_rng(u_seed), g1, g2)
                for det, stat, al in (("martingale", mon.power_mixture(p), alpha),
                                      ("SR", mon.shiryaev_roberts(p, [0.2, 0.5]), alpha_sr)):
                    t = mon.first_alarm(stat, al)
                    hit = t is not None and fname != "null" and t >= tau
                    rows.append(dict(unit=unit, split=r, fault=fname, pvalues=cond, detector=det, n_stream=n, tau=tau,
                                     n_defined=int(np.isfinite(p).sum()), alarm=t,
                                     false_alarm=t is not None and (fname == "null" or t < tau),
                                     delay=(t - tau) if hit else np.nan, log_final=float(np.log(stat[-1] + 1e-300))))
    return pd.DataFrame(rows)


def summarise(df):
    g = df.groupby(["unit", "fault", "pvalues", "detector"])
    return pd.DataFrame(dict(
        false_alarm=g.false_alarm.mean(),
        detected=g.apply(lambda x: np.mean(x.delay.notna()), include_groups=False),
        delay_median=g.delay.median(), delay_q75=g.delay.quantile(0.75),
        n_stream=g.n_stream.median(),
    )).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="kitti")
    ap.add_argument("--evals", nargs="+", required=True)
    ap.add_argument("--obs", default="thr")
    ap.add_argument("--splits", type=int, default=500)
    ap.add_argument("--alpha", type=float, default=0.05, help="martingale: P(any false alarm) <= alpha")
    ap.add_argument("--alpha-sr", type=float, default=0.01, help="SR detector: mean time to false alarm >= 1/alpha")
    a = ap.parse_args()
    out = ROOT / "outputs/study"
    d = load([p for e in a.evals for p in glob.glob(e)], ROOT / f"outputs/{a.data}_frame_scores.csv")
    lid = pd.read_csv(out / f"{a.data}_lidar.csv").groupby("model").absrel_med.mean().sort_values()
    best, worst = lid.index[0], lid.index[-1]
    print("laser shape error:", lid.round(3).to_dict(), "-> reference", best, "swap to", worst)
    df = pd.concat([run(d, a.obs, best, worst, a.splits, a.alpha, a.alpha_sr, u, seed=0) for u in ("frame", "drive")])
    df.to_csv(out / f"{a.data}_monitor.csv", index=False)
    s = summarise(df)
    s.to_csv(out / f"{a.data}_monitor_summary.csv", index=False)
    print(s.to_string())


if __name__ == "__main__":
    main()
