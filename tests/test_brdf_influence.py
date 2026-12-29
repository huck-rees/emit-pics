"""Tests for the site-influence (leave-one/two-out) paired bootstrap."""

import numpy as np
import pandas as pd
import pytest

from emit_pics import brdf_influence as bi
from emit_pics.brdf_drift import channel_gamma

SITES = ["Algeria_3", "Algeria_5", "Libya_1", "Libya_4"]


def _scenes(gammas, *, noise=0.0, n=14, seed=0):
    """Scenes x 2 channels for four sites; *gammas* is one true drift per site."""
    rng = np.random.default_rng(seed)
    site, g, t, y = [], [], [], []
    for i, (s, gam) in enumerate(zip(SITES, gammas)):
        gi, ti = rng.uniform(0.6, 0.98, n), rng.uniform(0.0, 4.0, n)
        base = ((50.0 + 5 * i) + (100.0 + 10 * i) * gi) * (1 + gam * ti)
        site += [s] * n; g.append(gi); t.append(ti)
        y.append(np.column_stack([base, 0.3 * base]) * (1 + rng.normal(0, noise, (n, 2))))
    return np.array(site), np.concatenate(g), np.concatenate(t), np.vstack(y)


def _channels():
    return pd.DataFrame({"product": ["rad", "rad"], "band_index": [10, 11],
                         "wavelength": [600.0, 610.0]})


def test_configurations_and_splits():
    c = bi.configurations(SITES)
    assert [x["analysis"] for x in c] == ["all"] + ["LOO"] * 4 + ["LTO"] * 6
    assert all(set(x["kept"]) | set(x["dropped"]) == set(SITES) for x in c)
    splits = bi.pair_splits(SITES)
    assert len(splits) == 3
    assert all(not set(a) & set(b) and set(a) | set(b) == set(SITES) for a, b in splits)


def test_fit_matches_main_text_estimator_with_missing_values():
    site, g, t, Y = _scenes([-0.004] * 4, noise=0.01)
    Y[3, 1] = np.nan
    picks = [np.where(site == s)[0] for s in SITES]
    gam, _, ok = bi.fit_shared_gamma(picks, g, t, Y)
    assert ok
    for j in range(2):
        want = channel_gamma(Y[:, j], g, t, site, 2, np.random.default_rng(0))[0]
        assert gam[j] == pytest.approx(want, abs=1e-7)


def test_noiseless_common_drift_gives_no_shift():
    site, g, t, Y = _scenes([-0.005] * 4)
    c = bi.configurations(SITES)
    boot = bi.paired_bootstrap(site, g, t, Y, c, n_boot=20, seed=0)
    assert boot["n_dropped"] == 0
    assert np.allclose(boot["point"], -0.5, atol=1e-6)
    s = bi.shift_table(boot, c, _channels())
    red = s[s["analysis"] != "all"]
    assert np.allclose(red[["shift_pct_yr", "shift_ci_lo", "shift_ci_hi"]], 0, atol=1e-6)


def test_deviant_site_is_flagged():
    site, g, t, Y = _scenes([0.0, 0.0, 0.0, -0.03], noise=0.002)
    c = bi.configurations(SITES)
    boot = bi.paired_bootstrap(site, g, t, Y, c, n_boot=200, seed=0)
    s = bi.shift_table(boot, c, _channels())
    loo = s[s["analysis"] == "LOO"].set_index("dropped")
    assert loo["shift_pct_yr"].abs().idxmax() == "L4"
    assert loo.loc["L4", "shift_pct_yr"] > 0 and loo.loc["L4", "shift_excludes_zero"]
    sp = bi.split_table(boot, c, _channels(), SITES)
    assert len(sp) == 3 and sp["excludes_zero"].all()


def test_failed_replicates_are_dropped_from_every_configuration(monkeypatch):
    site, g, t, Y = _scenes([-0.005] * 4, noise=0.005)
    c = bi.configurations(SITES)
    real, calls = bi.fit_shared_gamma, {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        gam, start, ok = real(*a, **k)
        return gam, start, ok and calls["n"] != 2 * len(c)   # one fit in the first replicate

    monkeypatch.setattr(bi, "fit_shared_gamma", flaky)
    boot = bi.paired_bootstrap(site, g, t, Y, c, n_boot=5, seed=0)
    assert boot["n_dropped"] == 1 and boot["draws"].shape[0] == 4
    assert boot["n_failed"].sum() == 1


def test_seed_is_reproducible():
    site, g, t, Y = _scenes([-0.005] * 4, noise=0.005)
    c = bi.configurations(SITES)
    a, b = (bi.paired_bootstrap(site, g, t, Y, c, n_boot=5, seed=3)["draws"] for _ in range(2))
    assert np.array_equal(a, b)
