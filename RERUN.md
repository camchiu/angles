# Rerunning ANGLES on the `audit-fixes` branch

This branch is Camille's `main` (up to `9962d8e`) plus the remaining fixes from the October 2026 audit (the audit report
is shared separately). Each commit message explains its problem, change and tests.

| Commit | Change | On `main`? |
|---|---|---|
| `1d26b36` | Living mass per star for isochrones that start above 0.1 Msun (the [M/H] ~ 0.3 MDF spike) | yes; this branch adds safeguards |
| `eb5b382` | Mass normalisation uses all observed stars; MJerr includes the model's Monte Carlo noise | yes |
| `9050092`, `5586af5` | Selection function in (G, G-RP) per healpixel, times abundance completeness | yes |
| `ec35609` | One action tuple per angle cell (`J_patch = NANG**3`); without it MJerr misses the action-sampling noise | **no** (`main` has `J_patch = NANG`) |
| `3409873` | Run name as a command-line argument; warning when an output directory is resumed | **no** |
| `10bcf8e`, `ef5ece4`, `9813bb6` | Abundance completeness depends on [M/H], applied per model [M/H] bin | **no** |
| `9a421b1`, `2a8cd79` | Parallax/error > 4 cut applied probabilistically, from measured catalogue errors | **no** |
| `41f872c`, `099a5be` | CatWISE crossmatch completeness, P(in A23 Table 1 \| XP and RV), as a third factor | **no** |
| `e43ebec` | Archive downloads detect the silent 50,000-row cap and split capped chunks | **no** |
| `b03e45c` | Merge of `main`, with the fixes above ported into `sf_utils.py` | |
| `d1532f4` | Random draws seeded per action bin (forked workers shared one random state); stage timing; slice runs | **no** |
| `72f8ebd`, `088003c` | Speed: skip action bins with no stars; exact fast path for the selection function | **no** |

## Steps

For a checkout that has already run `main`'s pipeline:

1. **Keep the existing data products.** Do not rerun `2-format-data.py`: as committed it cannot reproduce them (a
   `get_circulairty` typo, no `init_agama()` call, and an alpha "gap" definition that drops band stars at
   [M/H] >= -1).
2. **Keep the existing isochrones** (`data/isochrones/combined_mist/*.csv`) if `main`'s `3-format-isochrones.py` wrote
   them; this branch only adds safeguards and a printout.
3. **Add the shared CatWISE counts.** Copy `a23_counts.npz` from the shared Google Drive folder `fileshare/angles/` to
   `data/selection_function/a23_counts.npz`, then check it:

   ```bash
   shasum -a 256 data/selection_function/a23_counts.npz
   ```

   It should print `23658c792d9261532d2f5907140bc50a63250eedc90d8a65f4c5b2cde34b9e45` (also in
   `a23_counts.npz.sha256` in the same folder).
4. **Rebuild the selection function (required).**

   ```bash
   python sf_utils.py build
   ```

   - The map now also holds the parallax-error model, the [M/H] correction and the CatWISE factor. `run_angles.py`
     stops with an error on a map built before this branch.
   - It reuses the cached XP+RV counts and downloads parallax-error histograms (`plx_counts/`: 192 short archive
     jobs, resumable; needs internet). It reads `data/gaia_data/combined_full_table.parquet`.
   - The printout should show: A23 inclusion 0.936; AspGap - XGBoost [M/H] offsets of +0.065 to -0.03 dex; rho
     range about 0.72-1.17; parallax residual quantiles from about -0.15 to +1.1 dex.
   - If a download stops because a chunk hit the 50,000-row cap, delete the chunks it names and rerun.
5. **Validate** (about an hour):

   ```bash
   python sf_utils.py validate data/gaia_data/clean_table.parquet data/gaia_data/combined_full_table.parquet
   ```

   - Figures go to `plots/sf_validation/`. Expected, from the same run on a local stand-in table:
     - held-out calibration within 0.004 in every region, for all three factors;
     - abundance completeness vs [M/H] within about 2% after the correction (figure 9);
     - P(pass parallax cut) new/old about 0.84 at R < 2 kpc, rising to 0.98 at 8-10 kpc (figure 10).
   - If it prints `WARNING: held-out optimum differs`, copy the printed settings into the top of `sf_utils.py` and
     repeat step 4.
6. **Time a slice first** (three action columns: dense disk, intermediate, sparse high J):

   ```bash
   ANGLES_COLUMNS="8,4;20,10;40,20" python run_angles.py 90_mid
   ```

   - Each `DONE` line prints the seconds spent on torus mapping (`orbit`), `dust`, `selection` and `data`. Please
     send us `output/run90_mid/timing.npy` and those lines; they decide whether further speed-ups are worth it.
   - `ANGLES_NPROC` sets the number of worker processes (default 64).
7. **Run the model**, one run per age relation:

   ```bash
   python run_angles.py 37_mid
   ```

   ```bash
   python run_angles.py 37_ep
   ```

   ```bash
   python run_angles.py 37_em
   ```

   - Outputs go to `output/run37_*`. Existing outputs are resumed, not overwritten (the script prints `RESUMING`),
     so use a new run number for a clean run.
   - `J_patch = NANG**3` draws 8000 action tuples per orbit bin instead of 20. If that is too slow on the cluster,
     tell us before reducing it, since MJerr depends on it.
   - Parallax-error systematic: set `PLX_INFLATE = False` in `sf_utils.py`, run `python run_angles.py 38_mid`, and
     set it back. No rebuild is needed.
   - Each run ends by printing core hours per stage; `timing.npy` holds them per action column.
8. **Regenerate the figures.** Point `profiles.py` and the notebooks at the new run directories and regenerate every
   paper figure from them. Notebook calls to the model without `mh_bin` leave out the [M/H] correction.

## Without the shared file

Put A23 Table 1 (`table_1_catwise.fits.gz`, 3.6 GB, from the A23 Zenodo record) at
`data/gaia_data/table_1_catwise.fits.gz`, make sure `data/selection_function/a23_counts.npz` does not exist, and run
`python sf_utils.py build`. That downloads every XP+RV giant-colour source (29M rows, about 1 GB, roughly 2 h,
resumable), matches them to Table 1, and writes `a23_counts.npz`.

## What changes in the results

- The [M/H] ~ 0.3 MDF spike goes away (already on `main`).
- **Inner-Galaxy masses rise:**
  - CatWISE: only 57-78% of XP+RV giants in the inner midplane (|l| < 30 deg, |b| < 3 deg) are in A23 Table 1, and
    fewer at fainter G. It is 84-93% at |b| = 3-6 deg and 85-98% elsewhere.
  - Parallax cut: about +20% for present positions at R < 2 kpc, +12% at 2-4 kpc, 2-3% near the Sun and 4-6% in the
    outer disk.
- **[M/H] correction:** in the inner plane, metal-rich masses fall by about 13% and metal-poor masses rise by about
  20%; at high latitude the correction is close to 1.
- **MJerr grows** where the model's action sampling dominated, which `J_patch = NANG` underestimates.
- The speed-ups change nothing beyond floating-point precision. The per-bin random seeds change the model's random
  numbers, so values move within their Monte Carlo errors, which are no longer correlated between bins.

## Not fixed on this branch (see the report)

- Mass blow-up in sparse high-J cells (sqrt(Jr), sqrt(Jz) > 16), where both S and N_obs are tiny.
- The Teff < 5200 K cut is applied on the MIST scale, not the XGBoost scale (10-30% for metal-poor giants).
- Ages are taken as one percentile per bin.
- Notebook uncertainty methods, stale figures, and the reproducibility of `2-format-data.py` and
  `2-format-gc-data.py`.
