"""SunCheck-X benchmark: does the shadow explanation find the object whose depth is wrong?

    python scripts/explain_benchmark.py --scenes 240 --workers 8

Every scene is a random street (as in synthetic_benchmark.py) under a random sun. One visible caster (a
building, tree, car or pole) gets a *local* depth error: its depth is multiplied by alpha. The observed
shadow comes from the true scene (exact, or through the simulated detector). Each explanation method ranks
the candidate segments (the visible boxes that decide at least N_MIN determined road pixels) by how much
they are blamed; the benchmark records the rank of the faulty one.

Methods
    blame        SunCheck-X blame map summed per segment (one rendering)
    caster_auc   SunCheck-X per-caster AUC (one rendering; chosen over blame on the dev scenes 0..79)
    deletion     perturbation baseline: AUC gain when the segment is removed (one rendering per segment)
    cf           counterfactual: largest AUC gain over rescalings of the segment (7 renderings per segment)
    area         the segment that decides the most road pixels (no observation used)
    random       uniform random ranking (expected rank (n + 1) / 2)
Also written: the counterfactual correction factor of the faulty segment (truth: 1 / alpha), and the share
of casters with a per-caster AUC below 1/2 under a local versus a global (focal, shape) error.
Writes outputs/study/explain_benchmark.csv and explain_global.csv.
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import explain as ex  # noqa: E402
import observability as obs  # noqa: E402
from corruptions import scale_focal, warp  # noqa: E402

import shadows  # noqa: E402
import synthetic as syn  # noqa: E402

K, (H, W) = syn.K_KITTI_Q, syn.HW_KITTI_Q
ALPHAS = [0.6, 0.75, 1.33, 1.6]
N_DEV = 80  # scenes 0..79 were used to choose the per-caster AUC; the paper reports scenes >= 80
N_MIN = 20


def instance_map(depth, boxes):
    """Index of the box that owns each pixel (-1: ground or sky)."""
    d = syn.rays(K, H, W)
    best = np.full((H, W), np.inf)
    inst = np.full((H, W), -1)
    for i, (lo, hi) in enumerate(boxes):
        t = syn._hit_box(d, lo, hi)
        own = np.isclose(t, depth) & (depth > 0) & (t < best)
        inst[own], best[own] = i, t[own]
    return inst


def candidates(state, caster, region, inst):
    """Segments that decide at least N_MIN determined road pixels, with that count."""
    det = region & (state != obs.UNDETERMINED) & (caster >= 0)
    owner = inst.ravel()[caster[det]]
    ids, counts = np.unique(owner[owner >= 0], return_counts=True)
    return {int(i): int(c) for i, c in zip(ids, counts) if c >= N_MIN}


def rank_of(scores, target, higher_is_worse=True):
    """1-based rank of target when segments are sorted by blame (ties: mean rank)."""
    v = np.array(list(scores.values()))
    t = scores[target]
    if not higher_is_worse:
        v, t = -v, -t
    return float((v > t).sum() + 1 + 0.5 * ((v == t).sum() - 1))


def auc_on(score, state, region):
    return obs.auc(score, region & (state == obs.SHADOW), region & (state == obs.LIT), N_MIN)


def run_scene(seed):
    rng = np.random.default_rng(10_000 + seed)
    boxes = syn.random_street(rng)
    depth, ground, _ = syn.make_scene(K, H, W, boxes=boxes)
    P = shadows.backproject(depth, K)
    region = ground & (np.abs(P[..., 0]) < 5) & (depth < 50)
    if region.sum() < 300:
        return [], []
    s = syn.random_sun(rng)
    truth = syn.exact_shadow(K, H, W, depth, boxes, s) & region
    soft_det, _ = syn.simulated_detector(rng, truth, region)
    observations = {"exact": truth.astype(float), "detector": soft_det}
    inst = instance_map(depth, boxes)
    gy = obs.ground_level(depth, K, region)
    st0, ca0 = ex.render_traced(depth, K, s, gy, only=region)
    cand0 = candidates(st0, ca0, region, inst)
    meta = dict(scene=seed, split="dev" if seed < N_DEV else "test",
                azimuth=float(np.degrees(np.arctan2(s[0], s[2]))),
                elevation=float(np.degrees(-np.arcsin(s[1]))), n_cand_true=len(cand0))
    rows, glob = [], []
    if len(cand0) < 2:
        return rows, glob
    faulty = int(rng.choice(list(cand0)))
    for alpha in ALPHAS:
        seg = inst == faulty
        d_bad = np.where(seg, depth * alpha, depth)
        st, ca = ex.render_traced(d_bad, K, s, gy, only=region)
        cand = candidates(st, ca, region, inst)
        for oname, q in observations.items():
            row = dict(meta, alpha=alpha, obs=oname, faulty=faulty, n_cand=len(cand), explainable=faulty in cand)
            contrib, a = ex.auc_contributions(q, st, region, N_MIN)
            row["auc_bad"] = a
            row["auc_true"] = auc_on(q, st0, region)
            if faulty not in cand or len(cand) < 2 or not np.isfinite(a):
                rows.append(row)
                continue
            blame, _ = ex.blame_map(contrib, st, ca)
            seg_blame = {i: float(blame[inst == i].sum()) for i in cand}
            cauc = ex.caster_auc(contrib, st, ca, inst, min_count=1)
            cauc = {i: cauc.get(i, 0.5) for i in cand}  # a candidate that shadows nothing: no evidence
            t0 = time.perf_counter()
            dele, cf, cf_best = {}, {}, {}
            for i in cand:
                d_del = np.where(inst == i, 0.0, d_bad)
                st_d, _ = ex.render_traced(d_del, K, s, gy, only=region & (d_del > 0))
                dele[i] = auc_on(q, st_d, region) - a
            t_del = time.perf_counter() - t0
            t0 = time.perf_counter()
            for i in cand:
                f, aucs, best = ex.counterfactual_scale(d_bad, K, s, region, q, inst == i)
                base = aucs[np.argmin(np.abs(f - 1.0))]
                cf[i] = float(np.nanmax(aucs) - base) if np.isfinite(aucs).any() and np.isfinite(base) else 0.0
                cf_best[i] = best
            t_cf = time.perf_counter() - t0
            dele = {i: (v if np.isfinite(v) else 0.0) for i, v in dele.items()}
            n = len(cand)
            row.update(
                rank_blame=rank_of(seg_blame, faulty, higher_is_worse=False),  # most negative blame first
                rank_caster_auc=rank_of(cauc, faulty, higher_is_worse=False),  # lowest per-caster AUC first
                rank_deletion=rank_of(dele, faulty), rank_cf=rank_of(cf, faulty),
                rank_area=rank_of({i: float(c) for i, c in cand.items()}, faulty), rank_random=(n + 1) / 2,
                cf_factor=cf_best[faulty], cf_truth=1 / alpha, t_deletion=t_del, t_cf=t_cf,
            )
            rows.append(row)
    # local versus global errors: how many casters does the sun contradict?
    for corr, val in (("local", 0.7), ("focal", 0.7), ("shape", 0.7)):
        if corr == "local":
            d_c, K_c = np.where(inst == faulty, depth * val, depth), K
        elif corr == "focal":
            d_c, K_c = depth, scale_focal(K, val)
        else:
            d_c, K_c = warp(depth, val), K
        st, ca = ex.render_traced(d_c, K_c, s, obs.ground_level(d_c, K_c, region), only=region)
        cand = candidates(st, ca, region, inst)
        for oname, q in observations.items():
            contrib, a = ex.auc_contributions(q, st, region, N_MIN)
            if not np.isfinite(a) or len(cand) < 2:
                continue
            cauc = ex.caster_auc(contrib, st, ca, inst, min_count=1)
            v = np.array([cauc[i] for i in cand if i in cauc])
            glob.append(dict(meta, corruption=corr, obs=oname, n_cand=len(cand), auc=a,
                             frac_below=float(np.mean(v < 0.5)) if v.size else np.nan))
    return rows, glob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=240)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "outputs/study"))
    a = ap.parse_args()
    with Pool(a.workers) as pool:
        res = pool.map(run_scene, range(a.scenes), chunksize=2)
    rows = [r for rs, _ in res for r in rs]
    glob = [g for _, gs in res for g in gs]
    out = Path(a.out)
    pd.DataFrame(rows).to_csv(out / "explain_benchmark.csv", index=False)
    pd.DataFrame(glob).to_csv(out / "explain_global.csv", index=False)
    print(len(rows), "rows,", len(glob), "global rows")


if __name__ == "__main__":
    main()
