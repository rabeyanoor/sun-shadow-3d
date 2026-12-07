"""SunCheck-X: explaining *where* a depth map disagrees with the sun.

SunCheck gives one number per frame (the AUC of an observed shadow score between rendered-shadow and
rendered-lit road pixels). This module explains that number in the image, with three tools.

1. Ray-to-caster tracing. The three-state renderer is run once more and, for every road pixel, the image
   pixel that decides its state is recorded: for a rendered shadow the pixel whose surface blocks the ray
   (the *caster*), for a rendered lit pixel the pixel the ray passed closest in front of (the *near caster*:
   had its depth been a little smaller, the ray would have been blocked). Casters completed above the top
   border are traced to the top pixel of their column.

2. Exact additive decomposition of the AUC. With S the rendered-shadow and L the rendered-lit road pixels
   and q the observed score,
       AUC - 1/2 = 1/2 * mean_{u in S} c(u) + 1/2 * mean_{u in L} c(u),
       c(u) = F_L(q(u)) - 1/2 for u in S,   c(u) = 1 - F_S(q(u)) - 1/2 for u in L,
   where F_L(x) is the fraction of L with a lower score (ties 1/2) and F_S(x) the same for S. Both means equal
   AUC - 1/2 (the Mann-Whitney statistic counted from either side), so the decomposition is exact: the
   per-pixel contributions sum to the score (the *completeness* property asked of attribution methods),
   with no sampling and no second rendering. A negative c(u) is a road pixel that argues against the
   geometry: rendered in shadow but bright, or rendered lit but dark.

3. Caster blame. Each road pixel's contribution is sent back along its ray to its caster pixel, so the
   blame map B(p) = sum of the weighted c(u) over the road pixels u that p decides. Pixels with strongly
   negative B are the parts of the depth map (a car, a facade, a pole) whose depth the sun contradicts.
   Summed over the image B is again exactly AUC - 1/2.

A counterfactual (`counterfactual_scale`) then asks how the depth of one segment would have to change for
its shadows to agree, which turns the explanation into an actionable statement ("this car is ~25% too
far"). Like SunCheck itself the explanation sees shape, never global scale (Prop. 1).
"""
import numpy as np
from scipy.stats import rankdata

import observability as obs

from shadows import backproject

NO_CASTER = -1


def render_traced(depth, K, sun_dir, ground_y, h_max=20.0, n_steps=96, eps=0.15, eps_rel=0.03, thickness=3.0,
                  max_dist=None, sky=None, only=None):
    """Three-state amodal rendering (as observability.render_shadow_amodal) with the deciding caster per pixel.

    Returns (state, caster): state is the int8 SHADOW / LIT / UNDETERMINED map; caster is an int map with the
    flat index (v * W + u) of the pixel that blocks the ray (shadow) or that the ray passed closest in front
    of (lit), NO_CASTER where there is none (undetermined, or a lit ray that met no surface).
    """
    h, w = depth.shape
    valid = np.isfinite(depth) & (depth > 0)
    top = np.where(valid[0], depth[0], 0.0)
    if sky is not None:
        top = np.where(sky[0], 0.0, top)
    rise = max(-sun_dir[1], 1e-3)
    if max_dist is None:
        max_dist = (h_max + 2.0) / rise
    ts = max_dist * np.linspace(0.01, 1.0, n_steps) ** 2
    shadow = np.zeros(h * w, bool)
    lost = np.zeros(h * w, bool)
    caster = np.full(h * w, NO_CASTER, np.int64)
    near = np.full(h * w, NO_CASTER, np.int64)
    near_gap = np.full(h * w, np.inf)  # relative clearance of the ray in front of the near caster
    idx = np.flatnonzero(valid & (True if only is None else only))
    P = backproject(np.where(valid, depth, 0), K).reshape(-1, 3)[idx]
    for t in ts:
        if idx.size == 0:
            break
        Q = P + t * sun_dir
        z = Q[:, 2]
        zc = np.maximum(z, 1e-3)
        u = np.round(K[0, 0] * Q[:, 0] / zc + K[0, 2]).astype(int)
        v = np.round(K[1, 1] * Q[:, 1] / zc + K[1, 2]).astype(int)
        cols = (z > 0.1) & (u >= 0) & (u < w)
        low = ground_y - Q[:, 1] < h_max
        inside = cols & (v >= 0) & (v < h)
        above = cols & (v < 0) & low
        stay = inside | above
        lost[idx[~stay & low]] = True
        uu, vv = np.clip(u, 0, w - 1), np.clip(v, 0, h - 1)
        hit_pix = np.where(above, uu, vv * w + uu)  # completed casters are traced to the top pixel of the column
        d_hit = np.where(above, top[uu], depth[vv, uu])
        tol = eps + eps_rel * d_hit
        behind = stay & (d_hit > 0) & (z - d_hit > tol) & (z - d_hit < thickness)
        shadow[idx[behind]] = True
        caster[idx[behind]] = hit_pix[behind]
        # near miss: the ray passes in front of the surface, or behind it deeper than the assumed thickness;
        # remember the surface it missed by the smallest relative distance to the blocking band
        miss = stay & ~behind & (d_hit > 0)
        gap = np.where(z - d_hit <= tol, tol - (z - d_hit), (z - d_hit) - thickness) / np.maximum(d_hit, 1e-3)
        better = miss & (gap < near_gap[idx])
        near[idx[better]] = hit_pix[better]
        near_gap[idx[better]] = gap[better]
        keep = stay & ~behind
        idx, P = idx[keep], P[keep]
    shadow = shadow.reshape(h, w) & valid
    state = np.where(shadow, obs.SHADOW, np.where(lost.reshape(h, w), obs.UNDETERMINED, obs.LIT)).astype(np.int8)
    state[~valid] = obs.UNDETERMINED
    if only is not None:
        state[~only] = obs.UNDETERMINED
    caster = np.where(state.ravel() == obs.SHADOW, caster, np.where(state.ravel() == obs.LIT, near, NO_CASTER))
    return state, caster.reshape(h, w)


def auc_contributions(score, state, region, min_count=20):
    """Per-pixel contributions c(u) whose class means both equal AUC - 1/2 (exact decomposition).

    Returns (contrib, auc): contrib is a float map, nan outside the determined road; auc as obs.auc.
    """
    det = region & (state != obs.UNDETERMINED)
    sh, lit = det & (state == obs.SHADOW), det & (state == obs.LIT)
    contrib = np.full(state.shape, np.nan)
    a, b = score[sh], score[lit]
    if a.size < min_count or b.size < min_count:
        return contrib, np.nan
    r = rankdata(np.concatenate([a, b]))  # mid-ranks: ties count 1/2
    ra, rb = r[: a.size], r[a.size:]
    # rank among all minus rank within own class = number of other-class pixels below (+ 1/2 per tie)
    below_a = ra - rankdata(a)
    below_b = rb - rankdata(b)
    contrib[sh] = below_a / b.size - 0.5  # F_L(q(u)) - 1/2
    contrib[lit] = (1.0 - below_b / a.size) - 0.5  # 1 - F_S(q(u)) - 1/2
    auc = float(below_a.sum() / (a.size * b.size))
    return contrib, auc


def blame_map(contrib, state, caster):
    """Send every determined road pixel's contribution back to its caster pixel.

    Shadow and lit pixels are weighted 1 / (2 |S|) and 1 / (2 |L|), so the map sums to AUC - 1/2 when every
    determined pixel has a caster (lit rays that never come near a surface have none and keep their share
    in `unattributed`). Returns (blame map, unattributed).
    """
    h, w = state.shape
    sh, lit = state == obs.SHADOW, state == obs.LIT
    ok = np.isfinite(contrib)
    n_s, n_l = (sh & ok).sum(), (lit & ok).sum()
    weight = np.zeros(state.shape)
    if n_s:
        weight[sh & ok] = contrib[sh & ok] / (2 * n_s)
    if n_l:
        weight[lit & ok] = contrib[lit & ok] / (2 * n_l)
    c = caster.ravel()
    has = (c != NO_CASTER) & ok.ravel()
    blame = np.bincount(c[has], weights=weight.ravel()[has], minlength=h * w).reshape(h, w)
    return blame, float(weight.ravel()[~has & ok.ravel()].sum())


def segment_blame(blame, segments):
    """Sum the blame map over integer segments (instances, superpixels); returns {segment id: blame}."""
    ids = np.unique(segments[segments >= 0])
    return {int(i): float(blame[segments == i].sum()) for i in ids}


def caster_auc(contrib, state, caster, segments, min_count=5):
    """Per-caster AUC: for every segment, the AUC of the observed score between the road pixels it shadows
    and all rendered-lit road pixels of the frame (= 1/2 + mean shadow contribution of its pixels).

    The blame map is complete but grows with the number of pixels a caster decides; the per-caster AUC is the
    same evidence normalised per caster, so casters of different sizes can be ranked. Below 1/2 the sun says
    that the caster's shadow falls where the road is bright. Returns {segment id: AUC} (segments that shadow
    fewer than min_count determined road pixels are left out).
    """
    sh = (state == obs.SHADOW) & np.isfinite(contrib) & (caster >= 0)
    owner = segments.ravel()[caster[sh]]
    c = contrib[sh]
    out = {}
    for i in np.unique(owner[owner >= 0]):
        m = owner == i
        if m.sum() >= min_count:
            out[int(i)] = float(0.5 + c[m].mean())
    return out


def explain(depth, K, sun_dir, road, score, sky=None, h_max=20.0, n_min=20):
    """One call: state, caster, per-pixel contributions, blame map and AUC for a depth map."""
    depth = np.asarray(depth, float)
    region = np.asarray(road, bool) & np.isfinite(depth) & (depth > 0)
    gy = obs.ground_level(depth, K, region)
    state, caster = render_traced(depth, np.asarray(K, float), np.asarray(sun_dir, float), gy, h_max=h_max,
                                  sky=sky, only=region)
    contrib, auc = auc_contributions(score, state, region, n_min)
    blame, rest = blame_map(contrib, state, caster)
    return dict(state=state, caster=caster, contrib=contrib, blame=blame, unattributed=rest, auc=auc,
                coverage=float((region & (state != obs.UNDETERMINED)).sum() / max(region.sum(), 1)))


def counterfactual_scale(depth, K, sun_dir, road, score, segment, factors=None, h_max=20.0, n_min=20):
    """How should the depth of one segment change for the sun to agree? Scores rescaled copies of the segment.

    Returns (factors, aucs, best factor). The AUC is computed on the road pixels whose caster lies in the
    segment for at least one factor (so the counterfactual is judged on the shadows that segment can cast).
    """
    if factors is None:
        factors = np.round(np.exp(np.linspace(np.log(0.6), np.log(1.6), 7)), 3)
    depth = np.asarray(depth, float)
    region = np.asarray(road, bool) & np.isfinite(depth) & (depth > 0)
    seg = np.asarray(segment, bool)
    gy = obs.ground_level(depth, K, region)
    runs = []
    for f in factors:
        d = np.where(seg, depth * f, depth)
        runs.append(render_traced(d, K, sun_dir, gy, h_max=h_max, only=region))
    seg_flat = np.flatnonzero(seg.ravel())
    touched = np.zeros(depth.shape, bool)
    for st, ca in runs:
        touched |= region & (st != obs.UNDETERMINED) & np.isin(ca, seg_flat)
    aucs = np.array([obs.auc(score, touched & (st == obs.SHADOW), touched & (st == obs.LIT), n_min)
                     for st, _ in runs])
    best = float(factors[int(np.nanargmax(aucs))]) if np.isfinite(aucs).any() else np.nan
    return np.asarray(factors), aucs, best
