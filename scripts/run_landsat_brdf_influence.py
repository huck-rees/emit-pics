#!/usr/bin/env python
"""OLI-2 site influence: how far does dropping each PICS move the pooled drift?

Refits the pooled OLI-2 drift at every band with each of the five candidate PICS
withheld in turn, and tests the shift from the all-site estimate with a paired
bootstrap: every configuration is fit to the same draw of scenes in each replicate
(:mod:`emit_pics.brdf_influence`, as used for EMIT in Appendix B). Supports the
leave-one-out result in the manuscript section on OLI-2 invariance.

Pure local post-processor. The replicate count is ``brdf.spectrum_n_boot`` and the
seed is ``drift.seed``. Takes under a minute.

Output
------
* ``data/landsat/brdf/landsat_loo_shifts.csv`` -- drift and shift per band and site.

Run (after ``run_landsat_brdf_drift_spectrum.py``)::

    python scripts/run_landsat_brdf_influence.py
"""

import sys

import numpy as np
import pandas as pd

from emit_pics import brdf_influence, paths, provenance
from emit_pics.brdf_drift import channel_matrix, resolve_roster
from emit_pics.landsat_brdf import PRODUCT, assemble_design_landsat
from emit_pics.landsat_cube_extract import OLI2_BANDS
from emit_pics.run_config import load_config

GAMMA_TOL = 1e-3               # %/yr; allowed mismatch with the pooled drift spectrum
REPORT_WL = 865.0              # nm; band quoted in the manuscript


def main() -> int:
    cfg = load_config()
    roster, _, _ = resolve_roster(cfg)
    obs, _, _, _ = assemble_design_landsat(roster, cfg)
    if obs is None:
        print("No usable Landsat data (check QC review / extraction).")
        return 1
    if not paths.ls_brdf_drift_spectrum().exists():
        print("Run scripts/run_landsat_brdf_drift_spectrum.py first.")
        return 1

    wl = np.array(sorted(b["center_nm"] for b in OLI2_BANDS), float)
    channels = pd.DataFrame({"product": PRODUCT, "wavelength": wl})
    Y = channel_matrix(obs, PRODUCT, len(wl))
    configs = [c for c in brdf_influence.configurations(obs["site"].unique())
               if c["analysis"] != "LTO"]
    boot = brdf_influence.paired_bootstrap(
        obs["site"], obs["g"], obs["t"], Y, configs,
        n_boot=cfg.brdf_spectrum_n_boot, seed=cfg.drift_seed)
    print(f"{len(obs)} scenes, {len(configs)} configurations; replicates kept: "
          f"{len(boot['draws'])} (dropped {boot['n_dropped']})")

    # The all-site drift must match the pooled spectrum already on disk.
    ref = pd.read_csv(paths.ls_brdf_drift_spectrum()).sort_values("wavelength")
    off = np.abs(boot["point"][0] - ref["gamma_pct_yr"].to_numpy(float)).max()
    if off > GAMMA_TOL:
        print(f"STOPPED: all-site drift differs from the pooled spectrum by {off:.2e} %/yr.")
        return 1
    print(f"CHECK OK: all-site drift matches the pooled spectrum (max difference {off:.1e} %/yr)")

    # One "band" per OLI-2 band, so nothing is averaged.
    shifts = brdf_influence.shift_table(boot, configs, channels,
                                        bands={f"{w:.0f}": (w, w) for w in wl})
    shifts = shifts.drop(columns="n_channels").rename(columns={"band": "wavelength"})
    out = paths.LS_BRDF_DIR / "landsat_loo_shifts.csv"
    shifts.to_csv(out, index=False)
    provenance.write_sidecar(out, cfg.as_dict(), extra={"seed": cfg.drift_seed})
    print(f"  data -> {out}")

    print(f"\n{REPORT_WL:.0f} nm:")
    for r in shifts[shifts["wavelength"] == f"{REPORT_WL:.0f}"].itertuples():
        line = (f"  {'drop ' + r.dropped if r.dropped else 'all sites':<9} {r.gamma_pct_yr:+.2f} "
                f"[{r.ci_lo_pct_yr:+.2f}, {r.ci_hi_pct_yr:+.2f}] %/yr")
        if r.analysis != "all":
            line += f"   shift {r.shift_pct_yr:+.3f} [{r.shift_ci_lo:+.3f}, {r.shift_ci_hi:+.3f}]"
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
