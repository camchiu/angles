# Rerunning ANGLES on the `audit-fixes` branch

This branch fixes the three top-priority problems found in the October 2026 audit (the full audit report is shared
separately). Each commit message explains its problem, change and tests.

| Commit | Fix |
|---|---|
| `1d26b36` | Living mass per star for isochrones that start above 0.1 Msun (the [M/H] ~ 0.3 spike in the MDF) |
| `eb5b382`, `ec35609` | Mass normalisation uses all observed stars; MJerr includes the model's Monte Carlo noise |
| `9050092`, `5586af5` | New selection function: P(XP and RV) in (G, G-RP) per healpixel, times AspGap abundance completeness |
| (this commit) | Safe reruns: age choice and run name as arguments; isochrone file listing |

## Steps

1. **Do not rerun `2-format-data.py`.** As committed it cannot reproduce the existing data products: it has a
   `get_circulairty` typo, never calls `init_agama()`, and its alpha "gap" definition drops band stars at
   [M/H] >= -1. Reuse the existing `data/data_25_gap_combined_dist/` and `data/gaia_data/*.parquet`.
2. `python 3-format-isochrones.py`
   - Rewrites `data/isochrones/combined_mist/*.csv`.
   - The SPISEA path near the top is hard-coded to a laptop; point it at your SPISEA checkout.
   - Read the printout: it lists every file whose lowest isochrone mass is above 0.1 Msun, together with the
     correction applied. The audit expects `feh_p035` and `feh_p045` to show up; please confirm.
3. `python 3-format-selection-function.py`
   - Needs `astroquery` and `healpy`, and internet access to the Gaia archive (about 190 short jobs, cached in
     `data/selection_function/counts/`, resumable). On a cluster without outside access, run this step on a login
     node or copy the cached counts over.
   - Reads `data/gaia_data/combined_full_table.parquet`.
   - Writes `data/selection_function/xp_rv_sf.npz`. `angles_utils` loads this file at import, so nothing that
     imports `angles_utils` runs before this step.
4. `python 3-validate-selection-function.py data/gaia_data/clean_table.parquet`
   - About 30 min. Figures go to `plots/sf_validation/`.
   - The settings of the smoother XP+RV factor (`5586af5`) have **not** been validated yet; this run does that. If
     it prints `WARNING: held-out optimum differs`, update the settings at the top of
     `3-format-selection-function.py`, then rerun steps 3 and 4.
5. `python run_angles.py mid`, then `python run_angles.py lower` and `python run_angles.py upper` for the age
   systematics. These write `output/run37_mid`, `run37_em` and `run37_ep`. Outputs are resumed, not overwritten,
   and the script prints `RESUMING ...` if the directory already has finished columns, so use a fresh run name
   (second argument) for a clean run.
6. Point the notebooks at the new run directories and regenerate every paper figure from that one run. The
   audit report lists known bugs in the uncertainty and plotting code that are not fixed on this branch.

## Not fixed on this branch (see the report)

- Parallax-precision cut modelled as a hard step on true parallax, with no zero-point or noise (probably a few
  percent on totals; more for faint, distant and halo orbits).
- Teff < 5200 K cut on the MIST scale instead of the XGBoost scale (10-30% for metal-poor giants).
- CatWISE crossmatch completeness; ages taken at [M/H] instead of [Fe/H], with one percentile per bin.
- Notebook uncertainty methods, stale figures, and the reproducibility of `2-format-data.py` and
  `2-format-gc-data.py`.
