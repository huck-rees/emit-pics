#!/usr/bin/env python
"""Appendix B: does any one PICS, or pair of PICS, shift the pooled EMIT drift?

Refits the pooled shared-gamma quasi-BRDF model with each invariant PICS withheld in
turn (leave-one-out) and each pair withheld (leave-two-out), and tests the shift from
the all-site estimate with a paired bootstrap: every configuration is fit to the same
draw of scenes in each replicate (:mod:`emit_pics.brdf_influence`).

One fixed channel set is used throughout: the well-constrained channels of the
main-text spectrum (95% CI narrower than 3 %/yr). Pure local post-processor; requires
``data/brdf/brdf_design.csv`` and ``data/brdf/brdf_drift_spectrum.csv``. The replicate
count is ``brdf.spectrum_n_boot``. Takes a few minutes.

Outputs
-------
* ``data/brdf_influence/band_shifts.csv`` -- band-mean drift and shift per configuration.
* ``data/brdf_influence/pair_splits.csv`` -- difference between pairs sharing no scenes.
* ``data/brdf_influence/channel_spectra.csv`` -- per-channel drift per configuration.
* ``data/brdf_influence/fit_report.csv`` -- scenes and failed fits per configuration.
* ``figures/publication/manuscript/brdf_influence_{loo,lto}_spectra.{pdf,svg}``
* ``figures/publication/manuscript/brdf_influence_band_shifts.{pdf,svg}``

Run::

    python scripts/run_brdf_influence.py
"""

import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")          # non-interactive backend

from emit_pics import brdf_drift, brdf_influence, paths, provenance
from emit_pics.brdf_loo import combo_label
from emit_pics.run_config import load_config
from emit_pics.viz import figures, style

PRODUCTS = ("rad", "rfl")
CI_WIDTH_MAX = 3.0             # %/yr; "well-constrained" screen (matches reporting)
SEED = 2024                    # same seed as the main-text EMIT drift spectrum
GAMMA_TOL = 1e-3               # %/yr; allowed mismatch with the main-text drift rates


def main() -> int:
    cfg = load_config()
    paths.set_variant(cfg.output_variant)
    paths.set_brdf_label(cfg.brdf_label)

    # 1. Same design table, sites and clock as the main-text spectrum.
    for p in (paths.brdf_design(), paths.brdf_drift_spectrum()):
        if not p.exists():
            print(f"{p} not found; run the brdf stage first.")
            return 1
    obs = pd.read_csv(paths.brdf_design(), parse_dates=["datetime"])
    obs, dropped = brdf_drift.apply_drift_exclusion(obs, cfg)
    sites = sorted(obs["site"].unique())
    if len(sites) != 4:
        print(f"Expected four invariant PICS, found {len(sites)}: {', '.join(sites)}")
        return 1
    print(f"Design: {len(obs)} scenes across {len(sites)} sites"
          + (f" (excluded: {', '.join(dropped)})" if dropped else ""))
    print(f"Earliest retained scene is at t = {obs['t'].min():.3f} yr; the same t = 0 is "
          "used in every fit.")

    # 2. Fixed channel set: well constrained in the main-text fit.
    main_spec = pd.read_csv(paths.brdf_drift_spectrum())
    width = main_spec["ci_hi_pct_yr"] - main_spec["ci_lo_pct_yr"]
    channels = main_spec[width < CI_WIDTH_MAX].reset_index(drop=True)
    ref = brdf_drift.scene_perchannel(obs.iloc[0]["site"], obs.iloc[0]["patch"],
                                      obs.iloc[0]["timestamp"], "rfl")
    mats = {p: brdf_drift.channel_matrix(obs, p, len(ref),
                                         earth_sun_normalize=cfg.earth_sun_normalize,
                                         e0_method=cfg.e0_method) for p in PRODUCTS}
    Y = np.column_stack([mats[r.product][:, r.band_index] for r in channels.itertuples()])
    print("Well-constrained channels: " + ", ".join(
        f"{p} {int((channels['product'] == p).sum())}" for p in PRODUCTS))

    # 3. Paired bootstrap over every configuration.
    configs = brdf_influence.configurations(sites)
    print(f"Fitting {len(configs)} configurations x {len(channels)} channels x "
          f"{cfg.brdf_spectrum_n_boot} replicates ...", flush=True)
    boot = brdf_influence.paired_bootstrap(
        obs["site"], obs["g"], obs["t"], Y, configs,
        n_boot=cfg.brdf_spectrum_n_boot, seed=SEED)
    print(f"Replicates kept: {len(boot['draws'])} (dropped {boot['n_dropped']}); "
          f"failed fits: {int(boot['n_failed'].sum())}")

    # 4. Check against the main text. Drift rates must match; CIs agree only to within
    #    bootstrap noise, because here each draw is shared across channels.
    off = np.abs(boot["point"][0] - channels["gamma_pct_yr"].to_numpy(float)).max()
    if off > GAMMA_TOL:
        print(f"STOPPED: all-site drift differs from the main-text spectrum by {off:.2e} %/yr. "
              "Re-run scripts/run_brdf_drift_spectrum.py.")
        return 1
    spectra = brdf_influence.spectrum_table(boot, configs, channels)
    s0 = spectra[spectra["analysis"] == "all"]
    ratio = ((s0["ci_hi_pct_yr"] - s0["ci_lo_pct_yr"]).to_numpy()
             / width[width < CI_WIDTH_MAX].to_numpy())
    print(f"CHECK OK: all-site drift matches the main text (max difference {off:.1e} %/yr); "
          f"median CI width ratio {np.median(ratio):.3f}")

    # 5. Tables.
    shifts = brdf_influence.shift_table(boot, configs, channels)
    splits = brdf_influence.split_table(boot, configs, channels, sites)
    counts = obs["site"].value_counts()
    report = pd.DataFrame([{
        "analysis": c["analysis"], "kept": combo_label(c["kept"]),
        "dropped": combo_label(c["dropped"]),
        "n_scenes": int(sum(counts[s] for s in c["kept"])), "n_failed_fits": int(f),
        "n_replicates_used": len(boot["draws"])}
        for c, f in zip(configs, boot["n_failed"])])
    out_dir = paths.DATA / "brdf_influence"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, tbl in (("band_shifts", shifts), ("pair_splits", splits),
                      ("channel_spectra", spectra), ("fit_report", report)):
        path = out_dir / f"{name}.csv"
        tbl.to_csv(path, index=False)
        provenance.write_sidecar(path, cfg.as_dict(), extra={"seed": SEED})
        print(f"  data -> {path}")

    # 6. Console summary.
    for (prod, band), d in shifts.groupby(["product", "band"], sort=False):
        a = d[d["analysis"] == "all"].iloc[0]
        print(f"\n{prod} {band} ({a.n_channels} channels): all sites {a.gamma_pct_yr:+.2f} "
              f"[{a.ci_lo_pct_yr:+.2f}, {a.ci_hi_pct_yr:+.2f}] %/yr")
        for r in d[d["analysis"] != "all"].itertuples():
            print(f"  {r.analysis} drop {r.dropped:<7} shift {r.shift_pct_yr:+.2f} "
                  f"[{r.shift_ci_lo:+.2f}, {r.shift_ci_hi:+.2f}]  {r.shift_over_se:+.1f} SE"
                  + ("  CI excludes 0" if r.shift_excludes_zero else ""))
    red = shifts[shifts["analysis"] != "all"]
    print(f"\nShifts whose CI excludes zero: {int(red['shift_excludes_zero'].sum())} of {len(red)}")
    print(f"Pair splits whose CI excludes zero: {int(splits['excludes_zero'].sum())} of {len(splits)}")
    for name in ("LOO", "LTO"):
        d = red[red["analysis"] == name]
        for col, what in (("shift_pct_yr", "largest shift"), ("shift_over_se", "largest in SE units")):
            r = d.loc[d[col].abs().idxmax()]
            print(f"{name} {what}: {r['product']} {r['band']}, drop {r['dropped']}: "
                  f"{r['shift_pct_yr']:+.2f} [{r['shift_ci_lo']:+.2f}, {r['shift_ci_hi']:+.2f}] "
                  f"%/yr ({r['shift_over_se']:+.1f} SE)")

    # 7. Figures.
    print()
    with style.theme("manuscript"):
        for name in ("LOO", "LTO"):
            fig = figures.influence_spectra(spectra[spectra["analysis"] == name], channels)
            for p in style.save(fig, f"brdf_influence_{name.lower()}_spectra"):
                print(f"  figure -> {p}")
        for p in style.save(figures.influence_band_shifts(shifts), "brdf_influence_band_shifts"):
            print(f"  figure -> {p}")
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
