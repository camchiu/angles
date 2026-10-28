# Rerunning ANGLES on the `audit-fixes` branch

This branch is Camille's `main` (up to `9962d8e`, with its single-module `sf_utils.py`) plus the remaining fixes from
the October 2026 audit (the full audit report is shared separately). Each commit message explains its problem, change
and tests; the merge commit `b03e45c` lists how each fix was ported into the `sf_utils.py` layout.

| Commit | Fix | Already on `main`? |
|---|---|---|
| `1d26b36` | Living mass per star for isochrones that start above 0.1 Msun (the [M/H] ~ 0.3 MDF spike) | yes (same correction); this branch adds safeguards |
| `eb5b382` | Mass normalisation uses all observed stars; MJerr includes the model's Monte Carlo noise | yes |
| `ec35609` | One action tuple per angle cell (`J_patch = NANG**3`), so MJerr is honest | **no** (main has `J_patch = NANG`) |
| `9050092`, `5586af5` | Selection function in (G, G-RP) per healpixel, times abundance completeness | yes |
| `3409873` | Run name as an argument; warning when an output directory is resumed | **no** |
| `10bcf8e`, `ef5ece4` | Abundance completeness depends on [M/H], applied per metallicity bin | **no** |
| `9a421b1` | Parallax/error > 4 cut applied probabilistically, from measured catalogue errors | **no** |
| `e43ebec` | Archive downloads detect the 50,000-row cap and split capped chunks | **no** |
| `41f872c` | CatWISE crossmatch completeness, P(in A23 Table 1 \| XP and RV), as a third factor | **no** |
| `b03e45c` | Merge of `main`; the fixes above ported into `sf_utils.py` | |
| `2a8cd79`, `9813bb6`, `099a5be` | After the merge: clear error for maps built before this branch; 20-point parallax quadrature (5 points overstated P(pass) by 2-3%); [M/H] correction averaged over each model bin; A23 smoothing chosen with a low-S calibration test | **no** |

## Steps (for a checkout that already ran `main`'s pipeline)

1. **Do not rerun `2-format-data.py`.** As committed it cannot reproduce the existing data products: it has a
   `get_circulairty` typo, never calls `init_agama()`, and its alpha "gap" definition drops band stars at
   [M/H] >= -1. Reuse the existing `data/data_25_gap_combined_dist/` and `data/gaia_data/*.parquet`.
2. Isochrones: **no rerun needed** if `data/isochrones/combined_mist/*.csv` was written by `main`'s
   `3-format-isochrones.py` (same living-mass correction and column names). Rerun it only to get the extra
   safeguards and the per-file coverage printout.
3. Selection function: put the shared A23-inclusion counts in place, then rebuild.
   - Copy `a23_counts.npz` from the shared Google Drive folder (`fileshare/angles/`) to
     `data/selection_function/a23_counts.npz`, and check it:

     ```bash
     shasum -a 256 data/selection_function/a23_counts.npz
     ```

     It should print `23658c792d9261532d2f5907140bc50a63250eedc90d8a65f4c5b2cde34b9e45` (also in
     `a23_counts.npz.sha256` next to it). With this file in place, A23 Table 1 and the 2 h per-source download are
     not needed.
   - `python sf_utils.py build`
     - Reuses the cached XP+RV counts (`data/selection_function/counts/`).
     - Downloads the new parallax-error histograms (`plx_counts/`, 192 short archive jobs, resumable).
     - Reads `data/gaia_data/combined_full_table.parquet`, which must have the A23 Table 2 columns `ra`, `dec`, `l`,
       `b`, `phot_*_mean_mag`, `radial_velocity`, `parallax`, `parallax_error`, `mh_xgboost`, plus `mh`, `am`
       (AspGap) and `d_kpc`. The existing table has all of them.
     - Writes `data/selection_function/xp_rv_sf.npz`. **This rebuild is required:** the model now needs the
       parallax-error model, the [M/H] correction and the A23 factor stored in that file.
     - Check the printout: A23 inclusion 0.936 overall; AspGap - XGBoost [M/H] offsets of a few 0.01 dex (+0.065 in
       the most metal-poor bin); rho range about 0.72-1.17; parallax residual quantiles from about -0.15 to +1.1 dex
       (the upper tail is real: 6-parameter and crowded solutions).
     - Every download stops with an error if a cached chunk was cut at the archive's 50,000-row cap. If that happens,
       delete the chunks it names and rerun.
4. `python sf_utils.py validate data/gaia_data/clean_table.parquet data/gaia_data/combined_full_table.parquet`
   - About an hour. Figures go to `plots/sf_validation/`:
     - 1-3: smoothing choice, calibration and pulls for each factor (`xprv`, `a23`, `ab`);
     - 4: injection test;
     - 5-6: maps and curves;
     - 7: real stars;
     - 9: abundance completeness vs [M/H];
     - 10: parallax cut.
   - If it prints `WARNING: held-out optimum differs`, update the settings at the top of `sf_utils.py`, then rerun
     steps 3 and 4.
   - Expected (from the same run on a local stand-in for the input table): held-out calibration within 0.004 in every
     region for all three factors; abundance completeness vs [M/H] within about 2% after the correction (13.5% before);
     parallax-error model median within 3% and quantile coverage within 0.02; P(pass) new/old about 0.84 at
     R < 2 kpc rising to 0.98 at 8-10 kpc.
5. `python run_angles.py 37_mid`, then `python run_angles.py 37_ep` and `python run_angles.py 37_em` for the age
   systematics. Outputs go to `output/run37_*`. The suffix sets the age relation (`ep` upper, `em` lower). Outputs are
   resumed, not overwritten, and the script prints `RESUMING ...` if the directory already has finished columns, so
   use a new number for a clean run.
   - Systematic of the parallax-error inflation: set `sf_utils.PLX_INFLATE = False` and rerun under another number.
6. `profiles.py` and the notebooks: point them at the new run directories and regenerate every paper figure from that
   one run. The audit report lists known issues in the uncertainty and plotting code that are not fixed on this branch.

## Without the shared file

To rebuild `a23_counts.npz` from scratch, put A23 Table 1 (`table_1_catwise.fits.gz`, 3.6 GB, from the A23 Zenodo
record) at `data/gaia_data/table_1_catwise.fits.gz`. Then delete `a23_counts.npz` and run `python sf_utils.py build`.
That downloads every XP+RV giant-colour source, one row each: 29M rows, about 1 GB, roughly 2 h, resumable. It then
matches them to Table 1's source_ids (cached as `a23_table1_ids.npy`, 1.4 GB).

## What changes in the results

- The [M/H] ~ 0.3 MDF spike goes away. This fix is already on `main`.
- **Inner-Galaxy masses rise.**
  - CatWISE completeness: only 57-78% of XP+RV giants in the inner midplane (|l| < 30, |b| < 3) are in A23
    Table 1, down to 57-59% at G > 14. At 3-6 deg it is 84-93%; elsewhere 85-98%.
  - The parallax cut: about +20% for present positions at R < 2 kpc, +12% at 2-4 kpc, 2-3% near the Sun and 4-6% in
    the outer disk.
- **Metal-rich vs metal-poor:** in the inner plane the [M/H] correction lowers metal-rich masses by about 13% and raises
  metal-poor masses by about 20%; at high latitude it is close to 1.
- **MJerr grows where the model's action sampling dominated:** `J_patch = NANG**3` makes MJerr honest, which `main`
  underestimates.

## Not fixed on this branch (see the report)

- Mass blow-up in sparse high-J cells (sqrt(Jr), sqrt(Jz) > 16), where both S and N_obs are tiny.
- Teff < 5200 K cut on the MIST scale instead of the XGBoost scale (10-30% for metal-poor giants).
- Ages taken as one percentile per bin.
- Notebook uncertainty methods, stale figures, and the reproducibility of `2-format-data.py` and
  `2-format-gc-data.py`.
