"""Site-influence test for the pooled quasi-BRDF drift (Appendix B).

Asks whether any one PICS (leave-one-out, LOO) or pair of PICS (leave-two-out, LTO)
shifts the pooled EMIT drift away from the all-site estimate. Every configuration is
fit to the **same** bootstrap draw of scenes, so a shift

    delta = gamma_reduced - gamma_all

is computed within each replicate and its CI accounts for the scenes the two fits
share. Draws are also shared across channels, which is what makes a band-mean CI valid
(neighbouring channels rise and fall together).

The model is the one in :mod:`emit_pics.brdf_drift`,
``X = (alpha_s + beta_s cos(theta)) (1 + gamma t)``, minimising the same unweighted sum
of squares. :func:`fit_shared_gamma` solves all channels at once by Gauss-Newton with
analytic derivatives instead of looping over channels with a general-purpose solver.

Pure NumPy/pandas; the runner (``scripts/run_brdf_influence.py``) owns I/O and figures.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from emit_pics.brdf_loo import combo_label

#: Wavelength bands (nm, inclusive) over which gamma is averaged.
BANDS = {"visible": (560.0, 700.0), "NIR": (800.0, 950.0), "far SWIR": (2050.0, 2370.0)}

#: Convergence: largest change in gamma (fraction per year) in the final step.
_TOL = 1e-9


def configurations(sites):
    """All-site fit, then every leave-one-out and leave-two-out configuration.

    Returns one dict per fit: ``analysis`` (``all`` | ``LOO`` | ``LTO``), ``kept`` and
    ``dropped`` (tuples of site tokens).
    """
    sites = tuple(sorted(sites))
    out = [{"analysis": "all", "kept": sites, "dropped": ()}]
    for k, name in ((1, "LOO"), (2, "LTO")):
        for drop in combinations(sites, k):
            out.append({"analysis": name, "dropped": drop,
                        "kept": tuple(s for s in sites if s not in drop)})
    return out


def pair_splits(sites):
    """Ways to split four sites into two pairs that share no scenes."""
    sites = tuple(sorted(sites))
    if len(sites) != 4:
        return []
    return [((sites[0], b), tuple(s for s in sites[1:] if s != b)) for b in sites[1:]]


def fit_shared_gamma(picks, g, t, Y, *, start=None, max_iter=50):
    """Shared-gamma fit at every channel at once.

    Parameters
    ----------
    picks : list of numpy.ndarray
        Row indices of the scenes to fit, one array per site (repeats allowed).
    g, t : numpy.ndarray
        ``cos(SZA)`` and years since the common origin, one value per scene.
    Y : numpy.ndarray
        Scenes x channels; NaN marks a missing value (left out of that channel's fit).
    start : tuple, optional
        ``(coef, gamma)`` from a previous fit, used as the starting point.

    Returns
    -------
    (numpy.ndarray, tuple, bool)
        ``gamma`` per channel (fraction per year), ``(coef, gamma)`` for warm starts,
        and whether every channel converged.
    """
    k = len(picks)
    rows = np.concatenate(picks)
    site = np.repeat(np.arange(k), [len(p) for p in picks])
    X = np.zeros((rows.size, 2 * k))                     # [alpha_1..k, beta_1..k]
    X[np.arange(rows.size), site] = 1.0
    X[np.arange(rows.size), k + site] = g[rows]
    y = Y[rows]
    w = np.isfinite(y).astype(float)
    y = np.where(w > 0, y, 0.0)
    tt = t[rows][:, None]
    nch = y.shape[1]
    try:
        if start is None:                                # per-site OLS, gamma = 0
            A = np.einsum("ni,nc,nj->cij", X, w, X)
            coef = np.linalg.solve(A, np.einsum("ni,nc->ci", X, y)[..., None])[..., 0]
            gamma = np.zeros(nch)
        else:
            coef, gamma = start[0].copy(), start[1].copy()
        for _ in range(max_iter):
            surface = X @ coef.T
            trend = 1.0 + gamma * tt
            resid = w * (y - surface * trend)
            J = X[:, :, None] * (trend * w)[:, None, :]  # d/d(alpha, beta)
            Jg = surface * tt * w                        # d/d(gamma)
            A = np.empty((nch, 2 * k + 1, 2 * k + 1))
            A[:, :-1, :-1] = np.einsum("nic,njc->cij", J, J)
            A[:, :-1, -1] = A[:, -1, :-1] = np.einsum("nic,nc->ci", J, Jg)
            A[:, -1, -1] = (Jg * Jg).sum(axis=0)
            b = np.empty((nch, 2 * k + 1))
            b[:, :-1] = np.einsum("nic,nc->ci", J, resid)
            b[:, -1] = (Jg * resid).sum(axis=0)
            step = np.linalg.solve(A, b[..., None])[..., 0]
            coef = coef + step[:, :-1]
            gamma = gamma + step[:, -1]
            if not np.isfinite(gamma).all():
                break
            if np.abs(step[:, -1]).max() < _TOL:
                return gamma, (coef, gamma), True
    except np.linalg.LinAlgError:
        gamma, coef = np.full(nch, np.nan), np.full((nch, 2 * k), np.nan)
    return gamma, (coef, gamma), False


def paired_bootstrap(site, g, t, Y, configs, *, n_boot, seed):
    """Fit every configuration to the data and to the same ``n_boot`` scene draws.

    Scenes are resampled with replacement within each site, keeping scene counts. A
    replicate in which any configuration fails to converge is dropped from all of them.

    Returns a dict: ``point`` (configs x channels), ``draws`` (kept replicates x configs
    x channels), both in %/yr; ``n_failed`` per configuration; ``n_dropped`` replicates.
    """
    site = np.asarray(site)
    g, t = np.asarray(g, float), np.asarray(t, float)
    Y = np.asarray(Y, float)
    Y = Y / np.nanmean(Y, axis=0)                        # gamma is scale-free; conditioning
    index = {s: np.where(site == s)[0] for s in sorted(np.unique(site))}

    point, starts = [], []
    for c in configs:
        gam, start, ok = fit_shared_gamma([index[s] for s in c["kept"]], g, t, Y)
        if not ok:
            raise RuntimeError(f"Fit to the original data did not converge: {c['kept']}")
        point.append(gam)
        starts.append(start)

    rng = np.random.default_rng(seed)
    draws = np.full((n_boot, len(configs), Y.shape[1]), np.nan)
    n_failed = np.zeros(len(configs), int)
    for r in range(n_boot):
        draw = {s: rng.choice(rows, size=rows.size, replace=True) for s, rows in index.items()}
        for j, c in enumerate(configs):
            gam, _, ok = fit_shared_gamma([draw[s] for s in c["kept"]], g, t, Y,
                                          start=starts[j])
            if ok:
                draws[r, j] = gam
            else:
                n_failed[j] += 1
    keep = np.isfinite(draws).all(axis=(1, 2))
    return {"point": 100.0 * np.array(point), "draws": 100.0 * draws[keep],
            "n_failed": n_failed, "n_dropped": int((~keep).sum())}


def _ci(x, axis=0):
    return np.percentile(x, [2.5, 97.5], axis=axis)


def _excludes_zero(lo, hi):
    return bool(lo > 0 or hi < 0)


def band_members(channels, bands=BANDS):
    """``{(product, band): positions}`` of *channels* rows falling in each band."""
    wl = channels["wavelength"].to_numpy(float)
    prod = channels["product"].to_numpy()
    return {(p, name): np.where((prod == p) & (wl >= lo) & (wl <= hi))[0]
            for p in pd.unique(prod) for name, (lo, hi) in bands.items()}


def shift_table(boot, configs, channels, bands=BANDS):
    """Test 1: band-mean gamma and its shift from the all-site fit, per configuration.

    ``shift_over_se`` is the shift divided by the all-site bootstrap SE: how far
    dropping the site(s) moves the estimate relative to its own uncertainty.
    """
    rows = []
    for (prod, band), idx in band_members(channels, bands).items():
        if idx.size == 0:
            continue
        est = boot["point"][:, idx].mean(axis=1)
        rep = boot["draws"][:, :, idx].mean(axis=2)
        se_all = rep[:, 0].std(ddof=1)
        for j, c in enumerate(configs):
            lo, hi = _ci(rep[:, j])
            row = {"product": prod, "band": band, "n_channels": int(idx.size),
                   "analysis": c["analysis"], "kept": combo_label(c["kept"]),
                   "dropped": combo_label(c["dropped"]), "gamma_pct_yr": est[j],
                   "ci_lo_pct_yr": lo, "ci_hi_pct_yr": hi, "se_pct_yr": rep[:, j].std(ddof=1)}
            if c["analysis"] != "all":
                slo, shi = _ci(rep[:, j] - rep[:, 0])
                row.update(shift_pct_yr=est[j] - est[0], shift_ci_lo=slo, shift_ci_hi=shi,
                           shift_over_se=(est[j] - est[0]) / se_all,
                           shift_excludes_zero=_excludes_zero(slo, shi))
            rows.append(row)
    return pd.DataFrame(rows)


def split_table(boot, configs, channels, sites, bands=BANDS):
    """Test 2: band-mean difference between two pairs of sites that share no scenes."""
    pos = {c["kept"]: j for j, c in enumerate(configs)}
    rows = []
    for (prod, band), idx in band_members(channels, bands).items():
        if idx.size == 0:
            continue
        est = boot["point"][:, idx].mean(axis=1)
        rep = boot["draws"][:, :, idx].mean(axis=2)
        for one, two in pair_splits(sites):
            i, j = pos[one], pos[two]
            lo, hi = _ci(rep[:, i] - rep[:, j])
            rows.append({"product": prod, "band": band, "n_channels": int(idx.size),
                         "pair_1": combo_label(one), "pair_2": combo_label(two),
                         "difference_pct_yr": est[i] - est[j], "ci_lo_pct_yr": lo,
                         "ci_hi_pct_yr": hi, "excludes_zero": _excludes_zero(lo, hi)})
    return pd.DataFrame(rows)


def spectrum_table(boot, configs, channels):
    """Per-channel gamma and 95% CI for every configuration (tidy, for the figures)."""
    lo, hi = _ci(boot["draws"])
    out = []
    for j, c in enumerate(configs):
        d = channels[["product", "band_index", "wavelength"]].copy()
        d.insert(0, "dropped", combo_label(c["dropped"]))
        d.insert(0, "kept", combo_label(c["kept"]))
        d.insert(0, "analysis", c["analysis"])
        d["gamma_pct_yr"], d["ci_lo_pct_yr"], d["ci_hi_pct_yr"] = boot["point"][j], lo[j], hi[j]
        out.append(d)
    return pd.concat(out, ignore_index=True)
