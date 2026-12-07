"""SunCheck-X and the anytime-valid monitor: exactness and validity properties."""
import numpy as np

import explain as ex
import monitor as mon
import observability as obs

import shadows
import synthetic as syn

K, (H, W) = syn.K_KITTI_Q, syn.HW_KITTI_Q


def _scene(seed=3):
    rng = np.random.default_rng(seed)
    boxes = syn.random_street(rng)
    depth, ground, _ = syn.make_scene(K, H, W, boxes=boxes)
    P = shadows.backproject(depth, K)
    region = ground & (np.abs(P[..., 0]) < 5) & (depth < 50)
    s = syn.random_sun(rng)
    truth = syn.exact_shadow(K, H, W, depth, boxes, s) & region
    soft, _ = syn.simulated_detector(rng, truth, region)
    return depth, region, s, soft


def test_traced_state_equals_amodal_renderer():
    depth, region, s, _ = _scene()
    gy = obs.ground_level(depth, K, region)
    st, caster = ex.render_traced(depth, K, s, gy, only=region)
    ref = obs.render_shadow_amodal(depth, K, s, gy, h_max=20.0, return_state=True, only=region)
    assert np.array_equal(st, ref)
    assert (caster[st == obs.SHADOW] >= 0).all()
    assert (caster[st == obs.UNDETERMINED] == ex.NO_CASTER).all()


def test_decomposition_is_exact():
    depth, region, s, soft = _scene()
    r = ex.explain(depth, K, s, region, soft)
    st, c = r["state"], r["contrib"]
    assert np.isclose(np.nanmean(c[st == obs.SHADOW]), r["auc"] - 0.5)
    assert np.isclose(np.nanmean(c[st == obs.LIT]), r["auc"] - 0.5)
    assert np.isclose(r["blame"].sum() + r["unattributed"], r["auc"] - 0.5)
    gy = obs.ground_level(depth, K, region)
    st2 = obs.render_shadow_amodal(depth, K, s, gy, return_state=True, only=region)
    assert np.isclose(r["auc"], obs.auc(soft, region & (st2 == obs.SHADOW), region & (st2 == obs.LIT)))


def test_explanation_is_scale_invariant():
    """Prop. 1 carries over to the explanation: with the metric tolerances scaled with the scene, the states
    and the traced casters do not change, so neither does the blame map."""
    depth, region, s, soft = _scene()
    gy = obs.ground_level(depth, K, region)
    md = 22.0 / max(-s[1], 1e-3)  # the march length is in metres too
    st1, c1 = ex.render_traced(depth, K, s, gy, h_max=20.0, eps=0.15, thickness=3.0, max_dist=md, only=region)
    lam = 2.0
    st2, c2 = ex.render_traced(lam * depth, K, s, lam * gy, h_max=20.0 * lam, eps=0.15 * lam, thickness=3.0 * lam,
                               max_dist=lam * md, only=region)
    assert (st1 != st2)[region].mean() < 0.005
    assert (c1 != c2)[region].mean() < 0.005


def test_conformal_martingale_null_validity():
    rng = np.random.default_rng(0)
    alarms = 0
    for _ in range(400):
        ref, stream = rng.normal(size=60), rng.normal(size=120)
        p = mon.conformal_pvalues(-ref, -stream, rng)
        assert np.all((p > 0) & (p <= 1))
        alarms += mon.first_alarm(mon.power_mixture(p), 0.05) is not None
    assert alarms / 400 <= 0.08  # Ville: <= 0.05 up to Monte Carlo error


def test_martingale_detects_a_shift():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=60)
    stream = np.r_[rng.normal(size=20), rng.normal(-1.5, 1, size=60)]
    p = mon.conformal_pvalues(-ref, -stream, rng)
    t = mon.first_alarm(mon.power_mixture(p), 0.05)
    assert t is not None and t >= 20
