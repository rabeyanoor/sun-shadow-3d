"""Anytime-valid sequential monitoring of a camera's depth with SunCheck.

A single SunCheck frame is weak evidence (AUC 0.71 on KITTI, and a 20-40 % focal error is invisible in one
frame), so the paper reads the test as evidence accumulated over many frames. This module turns that into a
monitor with a guaranteed false-alarm rate, using conformal test martingales (Vovk et al.).

Null hypothesis: the frames of the monitored stream are exchangeable with a reference period in which the
camera and the depth model were known to be correct. Every frame gets a nonconformity score a = -AUC (a low
AUC is strange) and a smoothed conformal p-value against the reference and all earlier frames; under the
null these p-values are independent and uniform on [0, 1] (Vovk, Gammerman and Shafer 2005, Thm. 8.2),
whatever the distribution of the AUC. Frames whose SunCheck score is undefined (too few determined pixels)
are skipped by the same rule in the reference and the stream, which keeps exchangeability.

Two e-processes are built on the p-values:
    mixture power martingale  M_n = int_0^1 prod_i eps p_i^(eps-1) d eps   (a test martingale)
        Ville's inequality: P_null(sup_n M_n >= 1/alpha) <= alpha. A one-shot audit with an anytime-valid
        false alarm probability: the stream can be watched for as long as one likes.
    e-CUSUM / Shiryaev-Roberts detector  R_n = sum_{j<=n} prod_{i=j..n} e_i
        (Shin, Ramdas and Rinaldo 2024). Alarm when R_n >= 1/alpha; the average run length to a false
        alarm is then at least 1/alpha frames. For monitoring a fleet camera indefinitely, with change points.
Mondrian (regime-conditional) p-values compare a frame only with reference frames of the same sun regime,
since the null distribution of the AUC depends on the sun elevation (the paper's PandaSet finding).
"""
import numpy as np

EPS_GRID = np.linspace(0.01, 0.99, 50)  # grid for the mixture over the power-martingale exponent


def conformal_pvalues(reference, stream, rng, regimes_ref=None, regimes_stream=None):
    """Smoothed online conformal p-values of the stream's nonconformity scores (larger = stranger).

    reference, stream: 1-D arrays of nonconformity scores (nan = undefined frame, skipped, p = nan).
    regimes_*: optional integer regime labels for Mondrian p-values (compare only within a regime).
    """
    reference, stream = np.asarray(reference, float), np.asarray(stream, float)
    if regimes_ref is None:
        regimes_ref = np.zeros(len(reference), int)
        regimes_stream = np.zeros(len(stream), int)
    bags = {}
    for a, g in zip(reference, regimes_ref):
        if np.isfinite(a):
            bags.setdefault(int(g), []).append(a)
    p = np.full(len(stream), np.nan)
    for i, (a, g) in enumerate(zip(stream, regimes_stream)):
        if not np.isfinite(a):
            continue
        bag = bags.setdefault(int(g), [])
        b = np.asarray(bag)
        n = len(b) + 1
        p[i] = ((b > a).sum() + rng.uniform() * ((b == a).sum() + 1)) / n
        bag.append(a)
    return p


def power_mixture(p):
    """Running mixture power martingale M_n over the defined p-values (nan p-values leave M unchanged)."""
    logm = np.zeros(len(EPS_GRID))
    out = np.ones(len(p))
    for i, pi in enumerate(p):
        if np.isfinite(pi):
            logm += np.log(EPS_GRID) + (EPS_GRID - 1) * np.log(max(pi, 1e-12))
        out[i] = np.exp(logm).mean()
    return out


def e_values(p, kappa=0.5):
    """Calibrated e-values e = kappa p^(kappa - 1) (expectation 1 under uniform p); nan -> 1."""
    return np.where(np.isfinite(p), kappa * np.power(np.maximum(p, 1e-12), kappa - 1), 1.0)


def shiryaev_roberts(p, kappa=0.5):
    """Shiryaev-Roberts e-detector R_n = (R_{n-1} + 1) e_n with R_0 = 0, mixed over a small kappa grid."""
    ks = np.atleast_1d(kappa)
    out = np.zeros(len(p))
    for k in ks:
        e = e_values(p, k)
        r = 0.0
        for i, ei in enumerate(e):
            r = (r + 1.0) * ei
            out[i] += r / len(ks)
    return out


def first_alarm(stat, alpha):
    """Index of the first frame at which the statistic reaches 1 / alpha (None: no alarm)."""
    hit = np.flatnonzero(stat >= 1.0 / alpha)
    return int(hit[0]) if hit.size else None
