# The ANGLES selection function

How the model decides how likely it is that a star of a given type, at a given place, ends up in our sample. Everything
here is implemented in `sf_utils.py`, and `angles_utils.selection_function` calls it. The notebook
`3.3-selection-function.ipynb` runs the build, validation and diagnostics.

---

## 0. Summary

For a model star at Galactic position (l, b), distance d, on an isochrone at equivalent evolutionary point (EEP), the
model uses

    P(selected) = C(star) × S(pixel, G, G−RP) × V(star)

| term | meaning | type | where |
|---|---|---|---|
| **C** | probability of passing the sample cuts: 6 < G < 16, BP < 16.5, Teff < 5200 K, log g < 3.5 and the W1/W2 giant cuts (each 0 or 1), times **P_ϖ**, the probability of ϖ/σ_ϖ > 4 at the observed G and true distance, from the parallax errors of all Gaia sources of that G (section 3.6) | 0 … 1 | `sf_utils.pre_cuts`, `sf_utils.sample_cuts`, `sf_utils.plx_prob` (`plx_prob.npz`) |
| **S** | measured probability of having the data the sample needs: an XP spectrum and a Gaia RV (S_xprv), a CatWISE counterpart so that the star is in A23 Table 1 (S_a23), and AspGap [M/H] and [α/M] (S_ab) | 0 … 1, a map | `sf_utils.build_sf` → `xp_rv_sf.npz`, `sf_utils.sf_lookup` |
| **V** | veto for metal-poor stars ([M/H] ≤ −1) on near-circular orbits (circularity > 0.98) with BP > 14.5 | 0 or 1 | `sf_utils.metal_poor_veto` |

S is evaluated at the star's **observed** G and G−RP, both including extinction from the 3D dust maps. The previous
version used BP only. The colour dependence matters because Gaia's RVS selection is set by G_RVS, which for a fixed G
depends strongly on colour (Castro-Ginard et al. 2023). In reddened fields a giant becomes fainter *and* redder, so a
BP-only map assigns it the completeness of the typical (bluer) field star at that BP, not its own.

---

## 1. Inputs

### 1.1 Gaia DR3 source counts (for S_xprv)
* **Query** (`sf_utils.chunk_query`): over all of `gaiadr3.gaia_source` with 6 < G < 16.5 and −0.5 < G−RP < 4. The
  query groups by (healpixel, G bin, G−RP bin, random half) and returns
  * `n`: number of sources,
  * `k`: number with `has_xp_continuous AND radial_velocity IS NOT NULL` (the selection we model),
  * `k_rv`, `k_xp`: the two requirements separately (diagnostics only).
* **Healpix**: `GAIA_HEALPIX_INDEX(4, source_id)`, i.e. level 4 (nside 16, 3072 pixels of about 13.4 deg²) in
  **nested ICRS** ordering. This index comes free from the `source_id` (source_id // 2³⁵ is the level-12 index), so
  every sky chunk is a contiguous `source_id` range and queries fast.
* **Chunking**: the sky is split into the 192 level-2 pixels, giving one archive job each. Results are cached in
  `data/selection_function/counts/chunk_XXX.csv`. The download is resumable, and only complete chunks are written.
* **Random halves**: `MOD(random_index, 2)` splits Gaia into two statistically independent halves for validation.
  `load_counts` refuses to proceed if the split is not about 50/50.
* Totals: 1.107 × 10⁸ sources on the grid, of which 3.17 × 10⁷ have XP and RV.

### 1.2 A23 Table 1 inclusion (for S_a23)
* A23 Table 1 holds only XP sources with a CatWISE match (W1 and W2 enter the abundance inference), and Table 2, the
  sample, is drawn from it. A source with XP and RV can therefore still be missing because CatWISE has no counterpart:
  blended or confused in the crowded midplane and bulge, or too bright.
* Parent population: Gaia DR3 sources with XP and RV, 6 < G < 16.5, BP < 16.5 and 0.3 < G−RP < 3. A source counts as
  "selected" if its `source_id` is in A23 Table 1. The A23 cuts from Table 1 to Table 2 (Teff, log g, parallax, W1) are
  the model's own cuts C.
* The binned counts (two random halves, the same grid) are in `data/selection_function/a23_counts.npz`, built on the
  `audit-fixes` branch from a per-source archive download matched against Table 1. Here they are only read
  (`sf_utils.load_a23_counts`), which checks that they are on the map's grid.
* Totals: 2.927 × 10⁷ XP + RV sources, of which 93.6 % are in Table 1.

### 1.3 A23 Table 2 + AspGap (for S_ab)
* `data/gaia_data/combined_full_table.parquet` (written by `2-format-data.py`).
* Parent population: giants with a finite RV and BP < 16.5. Of these, a star counts as "selected" if it has finite
  AspGap `mh` and `am`. This is exactly the abundance requirement of the clean sample (`2-format-data.py`).
* The stars are binned on the same (pixel, G, G−RP) grid by `sf_utils.abundance_counts` (pixel from ra/dec, nested
  ICRS), with a seeded random split into halves. The binned counts are cached in `abundance_counts.npz`.
* Totals: 1.147 × 10⁷ giants, of which 1.115 × 10⁷ (97.2 %) have both abundances.

### 1.4 Model-side inputs (per orbit sample × EEP)
* (l, b, d) from the torus mapping of (J, θ) (`angles_utils.model_J_dust`), plus the orbit circularity.
* Isochrone absolute magnitudes G, BP, RP, W1, W2, and [Fe/H], Teff and log g at each EEP (MIST, `angles_utils.get_iso`).
* Dust reddening E at (l, b, d) from Bayestar19 (d > 1.24 kpc), DECaPS where Bayestar is missing, and Edenhofer+2023
  within 1.24 kpc. Bayestar and DECaPS are rescaled to a common scale (`angles_utils.query_dust`).
* Extinction in each band from E and the star's ([M/H], Teff, log g), using band-specific extinction curves
  interpolated on a grid (`angles_utils.find_ext`, tables in `data/dustmaps/extinction_fits/`).

---

## 2. Binning

| axis | range | step | bins |
|---|---|---|---|
| sky | level-4 healpix, nested, ICRS | ≈ 3.7° | 3072 |
| G | 6.0 – 16.5 | 0.1 mag | 105 |
| G − RP | −0.5 – 4.0 | 0.1 mag | 45 |

The map has shape (3072, 105, 45), stored as float32 in `data/selection_function/xp_rv_sf.npz`. The file also stores
the three factors (`sf_xprv`, `sf_a23`, `sf_ab`), the summed counts (`n`, `k`, `n_a23`, `k_a23`, `n_ab`, `k_ab`), the bin edges, and every smoothing
setting, so it is self-describing. Bins are left-closed: the archive uses `FLOOR((x − lo)/step)`, and the
abundance binning uses the same formula.

At this resolution most bins are sparse: 77 % of the (pixel, G, G−RP) bins in the domain the model uses (G < 16,
0.3 < G−RP < 3) contain no Gaia source at all. The smoothing below is what makes the map usable.

---

## 3. Building S (smoothing)

Each factor is a binomial fraction k/n per bin, estimated with smoothing that borrows strength from neighbouring bins
where data are sparse.

### 3.1 Hierarchical sky shrinkage (all factors), `smooth_sf`
The nested healpix ordering makes pixel p at level L the parent of pixels 4p … 4p+3 at level L+1. For both counts,
`n` and `k` are summed up the tree to levels 0 … 4. Then, starting from the all-sky value,

    S_sky        = (k_sky + 2·prior) / (n_sky + 2)                        (prior = ½, or the global completeness for S_a23, S_ab)
    S_L(pixel)   = (k_L + α · S_{L−1}(parent)) / (n_L + α)                 L = 0 … 4

This is a beta-binomial (Bayesian) estimate: α pseudo-counts drawn from the parent's value. A bin with many sources
keeps its own fraction. A bin with few sources inherits its parent's fraction, and an empty bin inherits its parent's
value exactly. Bins with no sources anywhere on the sky get `empty` (0 for S_xprv, the global Table 1 inclusion of
0.936 for S_a23, and the global abundance completeness of 0.972 for S_ab).

### 3.2 XP+RV factor: plateau + monotone cutoff, `xprv_factor`
S_xprv(G) has a plateau at bright G and then the RVS cutoff at G ≈ 13–15.5, which is often sharper than one 0.1 mag
bin and varies across the sky with the scanning law. A Gaussian kernel along G would blur the cutoff and overpredict S
just beyond it, exactly where the mass weights 1/S are largest. So the factor is built from two pieces:

1. **Plateau** (G < G_SWITCH = 12): the sky-shrunk fraction with Gaussian smoothing along G (σ = SIGMA_PLATEAU = 3 bins,
   applied to n and k separately, i.e. Nadaraya–Watson).
2. **Tail** (G ≥ 11.5): the sky-shrunk fraction *without* smoothing in G, then for each (pixel, colour) a weighted
   non-increasing isotonic fit in G (pool-adjacent-violators, weights n + α). The monotone fit replaces the raw
   sequence only if a binomial likelihood-ratio test against the unconstrained sequence does not reject monotonicity
   at p = 0.01. An optional light Gaussian afterwards (SIGMA_TAIL) is switched off (0) in the current settings.
3. **Join**: linear blend between the two over G_SWITCH ± 0.5 mag.

There is no smoothing along G−RP for this factor, so colour edges such as the RV drop at G−RP ≈ 1.7 stay sharp.

### 3.3 Abundance factor
`smooth_sf` with Gaussian smoothing in G (σ = 2 bins) and in colour (σ = 0.5 bin), and α = 3. It has no sharp edges.

### 3.3b A23 inclusion (CatWISE) factor
`smooth_sf` with Gaussian smoothing in G (σ = 2 bins) and in colour (σ = 0.5 bin), and α = 1, chosen by the held-out
test (`python sf_utils.py validate_a23`, also part of `validate`; figures `plots/sf_validation/*_a23.png`). Besides the
pull test, this factor must be calibrated at low S: held-out |obs/pred − 1| < 20 % for predicted S in 0.02–0.3 in every
region (`LOW_S_TOL`). A23 inclusion has sharp edges (WISE saturation at G < 9, crowding at G ≈ 14–15), and likelihood
alone picks α = 10, σ_G = 3, which overpredicts low S by 61 % with pull std 1.30. The chosen setting has low-S bias
17.7 %, pull std 0.83–0.90 and held-out calibration within 0.2–0.3 % in every region (2026-10-29 run).

Where it matters, source-weighted over each region (from the rebuilt map):

| region | G 6–10 | G 10–13 | G 13–15 | G 15–16 |
|---|---|---|---|---|
| \|b\| > 30° | 0.92 | 0.99 | 0.98 | 0.96 |
| 10° < \|b\| < 30° | 0.90 | 0.98 | 0.97 | 0.94 |
| \|b\| < 10° | 0.85 | 0.94 | 0.90 | 0.87 |
| \|b\| < 5°, \|l\| < 30° | 0.72 | 0.84 | 0.75 | 0.74 |

It is close to 1 at high latitude and drops in the crowded inner plane, where CatWISE fails to match or blends
sources. The dip at G < 10 is bright stars missing from CatWISE. In the inner plane it lowers S by about 25 %, so it raises inner in-plane
masses by about 1/0.75 ≈ ×1.3 compared with a map without it.

### 3.4 Total
`S = S_xprv × S_a23 × S_ab`. The deterministic cuts (BP < 16.5 and so on) are **not** folded in, because they are applied exactly to
each model star (section 5).

### 3.5 Settings currently in use

| setting | value | meaning |
|---|---|---|
| `ALPHA` | 3 | sky shrinkage pseudo-counts, XP+RV |
| `SIGMA_PLATEAU` | 3 bins | G smoothing on the plateau |
| `SIGMA_TAIL` | 0 | G smoothing after the monotone fit (off) |
| `G_SWITCH`, `BLEND` | 12.0, 0.5 mag | plateau/tail join |
| `P_REJECT` | 0.01 | monotonicity test |
| `ALPHA_AB`, `SIGMA_G_AB`, `SIGMA_C_AB` | 3, 2, 0.5 | abundance factor |
| `ALPHA_A23`, `SIGMA_G_A23`, `SIGMA_C_A23` | 1, 2, 0.5 | A23 inclusion (CatWISE) factor (from the `audit-fixes` validation) |

The A23 factor was added on 2026-10-29; the map before it is kept as
`data/selection_function/xp_rv_sf_2026-10-28_no_a23.npz` (identical S_xprv and S_ab; S_new = S_old × S_a23).

These are the held-out optimum of the last validation run (updated 2026-10-24 from the postdoc's 2 / 0.5 / 0). The
previous map is kept as `data/selection_function/xp_rv_sf_2026-10-23_plateau2_tail0.5_c0.npz`. The change is small: at
the 11.1 M clean-sample stars the median |ΔS| is 0.001 (99.9th percentile 0.05) and Σ 1/S changes by +0.03 %; over all
bins of the model domain the source-weighted RMS change is 0.045, mostly at the RVS cutoff, which is now not smoothed
after the monotone fit.

### 3.6 Parallax cut P_ϖ(G, d), `build_plx`, `plx_prob`
The A23 Table 2 parent sample requires ϖ/σ_ϖ > 4 (the minimum in the table is 4.0000 and the median 11, so the cut
matters). The parallax error depends on G, but ϖ/σ_ϖ = (1/d)/σ_ϖ(G) depends on G *and* distance, so the cut is
modelled as P(ϖ/σ_ϖ > 4 | G, d), not as a function of G alone. A pass fraction per G would average over the distances
of the real Gaia sources, not those of the model star. The previous model applied it as a step, 1/d > 4 σ_perf(G), with σ_perf from the Gaia performance formula
(`G_to_plxerr`, now used only for comparison in `plx_validation`). That formula underestimates the catalogue errors of giants by ×1.5–2.5 at G < 13 (0.0147 vs
0.0095 mas at G = 12) and has no scatter.

**Input** (`plx_chunk_query`): a histogram h(G, log₁₀σ_ϖ) over all of `gaiadr3.gaia_source` with
0.4 < G−RP < 1.6 (giant-like colours), with G in the 0.1 mag bins of the map, log₁₀σ_ϖ in 0.02 dex bins from −2.5 to 1.0,
and the two random halves. It is cached in `data/selection_function/plx_hist/`. Sources without a parallax are counted
as failing.

**Table** (`plx_table`): after light Gaussian smoothing of h along G (σ = 1 bin),

    P_ϖ(G, d) = Σ_σ h(G, σ) Φ((1/d + ZP)/σ − 4) / Σ_σ h(G, σ)

This is the fraction of real Gaia sources of that G that would pass the cut if placed at distance d. For
G < PLX_G_BRIGHT = 11, P_ϖ = 1: bright giants have small parallax errors. Even the most luminous giants in the sample
(M_G ≈ −2.5, at 5 kpc for G = 11) have P_ϖ > 0.9 there, so the approximation costs little. Φ adds the noise
on the observed parallax. ZP = 0: the A23 parallaxes the sample cut is applied to are already corrected for the
Lindegren et al. (2021) zero point (A23 − DR3 = +0.040 mas median, 5–95 % range +0.011 to +0.054, from 400 random
Table 2 stars). Until 2026-10-29 the table used ZP = −0.017 mas, which corrected the zero point a second time and made P_ϖ too low for distant
faint stars (G = 15.5: P_ϖ(6 kpc) 0.63 instead of 0.74; d(P = 0.5) 6.7 instead of 7.6 kpc). That table is kept as
`plx_prob_2026-10-28_zp-0.017.npz`. Distance estimates of
the sources themselves are deliberately not used: for faint stars they depend on the same parallax, which would make
the fraction circular. The table is stored on a 400-point log grid in d from 0.05 to 30 kpc, in
`data/selection_function/plx_prob.npz`. `plx_prob` interpolates it bilinearly in (G, log d).

**Not included**: the sky dependence of σ_ϖ (scanning law, crowding). Across level-4 pixels the 16th–84th percentile
range of the mean σ_ϖ at fixed G spans a factor ≈ 1.5, so the distance at which P_ϖ drops varies by about that factor
over the sky (for example 6 kpc towards Baade's window against 9 kpc in Cygnus for a red clump giant). Also not
included: the colour dependence within the colour window.

**Checks** (`python sf_utils.py validate_plx`, figure `plots/sf_validation/6_plx_prob.png`):
* Statistics: 1.08 × 10⁸ sources, 0.57 % of them without a parallax. Tables built from the two random halves differ by
  at most 0.0013.
* Fainter than G = 11, P_ϖ never quite reaches 1: it plateaus at ≈ 0.98 even at 1 kpc. This comes from the ~2 % of
  Gaia sources with strongly inflated errors (binaries, poor solutions), and it shows as a 2.5 % step at G = 11 for a red
  clump giant at 1.3 kpc. If such sources are rare among the clean giants, each G row could be normalised by its
  plateau value.
* The cut falls off much earlier than the old step for bright, distant giants. At G = 12.5 / 13.5, P_ϖ = 0.5 at 17.4 /
  15.9 kpc (12–13 kpc with the old double zero point), against 20–26 kpc for the old step. The red-clump number below
  (7.7 kpc) and the giants-vs-all-sources distances were measured with ZP = −0.017 and are now ≈ 10–20 % further out.
* At the 11.1 M clean-sample stars (their own d and G), P_ϖ < 0.05 for 0.009 % (0.05 % with the double zero point), and
  the median is 0.96. The old step gave exactly 0 for 0.64 % of these observed stars.
* Effect on the model (no extinction, random sky positions, 9.8 Gyr [M/H] = −0.3 giants): Σ P changes by −0.5 % within
  2 kpc, −6 % at 4–6 kpc, −25 % at 8–10 kpc and −31 % at 10–12 kpc (−11 % overall).

**Giants against all sources** (from the sample itself, without bias). Every sample star passed the cut, so the pass
fraction cannot be measured from the sample. Instead, in each G bin take the A23 giants close enough
(d < 1/(6 σ_cap), σ_cap = 3 × median σ_ϖ) that any σ_ϖ < σ_cap would have passed. Their σ_ϖ distribution below σ_cap
is then unaffected by the cut. This is possible for G ≈ 8–15 (4 × 10³–10⁶ giants per 0.5 mag). Compared with all
sources:
* The medians agree to 1–5 %, and the giants' distribution is slightly narrower: σ > 2 × median for 1.5–3 % of giants
  against 3–5 % of all sources at G = 12–14.5.
* As a result P_ϖ(d) for giants sits 1–6 % further out in distance: d(P = 0.5) is 13.7 vs 13.4 kpc at G = 12, and
  9.7 vs 9.4 kpc at G = 14.5. The largest |ΔP| is 0.02–0.07, so the all-source table is slightly conservative for giants.
* The extreme tail (σ ≫ σ_cap) cannot be tested this way, because those stars fail at any distance.

**Sky dependence** (`plx_sky_test`, figure `6b_plx_sky.png`). Here the "truth" is the table built from each level-3
pixel's own histogram (`plx_pix_chunk_query`, cached in `plx_hist_pix/`). It is compared with the all-sky table at the
(pixel, G, d) of the 11.1 M sample stars:
* At G = 14, at the distance where the all-sky P_ϖ = 0.5 (10.8 kpc), the per-pixel P_ϖ ranges from 0.2 to 0.8 and
  follows the scanning law: the ecliptic poles have many more transits. Across pixels, d(P = 0.5) ranges over about
  9–12.5 kpc (16th–84th percentile).
* Summed over the sample, Σ P_pix / Σ P_all is 1.000 overall, but varies by region:

  | region | all d | d > 5 kpc | d > 8 kpc |
  |---|---|---|---|
  | \|b\| > 30° | 0.998 | 1.011 | 1.044 |
  | 10° < \|b\| < 30° | 1.006 | 1.019 | 1.042 |
  | \|b\| < 10°, \|l\| > 30° | 1.010 | 1.052 | 1.179 |
  | \|b\| < 10°, \|l\| < 30° | 0.972 | 0.900 | 0.781 |

  (2026-10-29, ZP = 0. With the double zero point the inner-Galaxy row was 0.959 / 0.851 / 0.677.)
* For 6.9 % of the sample stars |P_pix − P_all| > 0.05, and for 3.6 % it is > 0.1. Because the sample stars passed the cut,
  this weighting favours P ≈ 1, so these numbers understate the effect where P_ϖ is small.
* With the all-sky table, distant stars in the inner Galaxy are therefore overpredicted by ≈ 10–22 % and distant
  outer-disc stars underpredicted by ≈ 5–18 %.

---

## 4. Lookup, `sf_lookup(sf, l, b, G, G_RP, ipix=None)`

1. **Sky pixel**: Galactic (l, b) → ICRS (ra, dec) with astropy, then `healpy.ang2pix(16, ra, dec, nest=True, lonlat=True)`
   (`sf_pixels`). This is the **nearest pixel**; there is no interpolation across the sky. In the model the pixel is
   computed once per orbit position, not once per (position, EEP), and carried as column 6 of `X_EEP_weight`
   (`angles_utils.get_pos_eep`), so the coordinate transform is not repeated for every EEP.
2. **(G, G−RP)**: **bilinear interpolation between bin centres**. For x in each axis, t = (x − centre₀)/step is clipped
   to [0, N−1]; i₀ = ⌊t⌋ (capped at N−2) and w = t − i₀, and

       S = (1−w_G)(1−w_C) S[p,i,j] + w_G(1−w_C) S[p,i+1,j] + (1−w_G)w_C S[p,i,j+1] + w_G w_C S[p,i+1,j+1]

   Interpolating avoids 0.1 mag steps in the model's selection probability as a star's magnitude changes smoothly along
   an orbit.
3. **Edges**: S = 0 outside 6 ≤ G ≤ 16.5 and for non-finite inputs. Colours are clamped to the grid; giant colours,
   even when reddened, lie well inside −0.5 … 4.

Checks (all pass): lookup at bin centres reproduces the table to 3 × 10⁻¹³; at midpoints it equals the mean of the two
neighbours; pixel centres map back to their own pixels; out-of-range G returns 0; and rebuilding the map from the
cached counts with `sf_utils` reproduces `xp_rv_sf.npz` to float32 precision.

---

## 5. How extinction enters, `sf_utils.selection_function`

For every row of `X_EEP_weight` (one orbit position × one EEP):

1. Interpolate the isochrone at the EEP: G_abs, BP_abs, RP_abs, W1_abs, W2_abs, [Fe/H], Teff and log g.
2. Distance modulus μ = 5 log₁₀(d/10 pc).
3. **Pre-cuts without extinction** (`pre_cuts`): G_abs+μ < 16, BP_abs+μ < 16.5, Teff, log g, and the W1_abs cuts.
   Extinction only makes a star fainter, so a star that fails these cuts would fail with extinction too. This saves the
   extinction calculation for most rows.
4. **Extinction** for the survivors: E at (l, b, d) from the dust maps (queried once per orbit position in
   `model_J_dust` and repeated over EEPs), then A_G, A_BP, A_RP, A_W1 and A_W2 from `find_ext`. The coefficients depend on
   the star's Teff, log g, [M/H] and E, so a cool giant reddens differently from a warm one.
5. Observed magnitudes: m_obs = m_abs + μ + A_m. In particular

       G_obs = G_abs + μ + A_G,      (G−RP)_obs = (G−RP)_abs + (A_G − A_RP) = (G−RP)_abs + E(G−RP)

6. **C**, the probability of passing the full sample cuts on the observed magnitudes (`sample_cuts(sf, ...)`):
   6 < G < 16 (the bright limit matches the map edge; not in `pre_cuts`, since extinction can only make stars fainter),
   BP < 16.5, and the colour cut G − W2 < 0.2 + 0.77(BP − W1), each 0 or 1, times **P_ϖ** = `plx_prob` at G_obs and the
   true distance d (section 3.6); `load_sf` loads the table from `plx_prob.npz`, which must exist.
7. **S** = `sf_lookup` at (pixel, G_obs, (G−RP)_obs), only where C > 0.
8. **V**, the metal-poor circular-orbit veto.
9. Return C·S·V. With `return_ext=True` the extinctions are returned as well.

Extinction therefore acts on S in two ways, which the BP-only map could only partly capture:
* through G_obs, moving the star along the magnitude axis towards and past the RVS cutoff;
* through (G−RP)_obs, moving it to redder colours. At fixed G these have a higher RVS completeness (brighter G_RVS)
  up to G−RP ≈ 1.6, and then fall off steeply. The drop above G−RP ≈ 1.7 is real: in DR3 the fraction of sources with
  an RV falls from 0.86 (G−RP = 1.5) to 0.14 (G−RP = 1.8), while the XP fraction stays at about 0.79. Only 4 × 10⁻⁶ of the
  clean sample has G−RP > 1.7.

---

## 6. Use in the model likelihood and mass normalisation

For each action bin J (and [M/H], [α/M] bin), `run_angles.py`:

1. Draws N_ang³ = 8000 (J, θ) samples, one per angle cell, maps them to (x, v) with AGAMA, and converts them to (l, b, d)
   and E (`model_J_dust`).
2. Builds `X_EEP_weight` = every position × every EEP of the isochrone, with weight w_EEP = the IMF number fraction of
   *living* stars at that EEP (`3-format-isochrones.py`: w_j = ∫_bin ξ(m) dm / N_living).
3. Computes, per angle cell c (`model_J_sf`),

       P_c = (1/N_ang³) Σ_EEP w_EEP · P(selected | position_c, EEP)

   This is the probability that a living star on orbit J sits in cell c and is in our sample. Its sum
   P = Σ_c P_c (saved as `SF.npy`) is the fraction of the orbit's living stars that we observe.
4. Compares with the observed angle histogram N_obs,c of stars in this action/[M/H]/α bin. With one normalisation per
   orbit, the Poisson likelihood ∏_c Pois(N_obs,c | N_J P_c) is maximised at

       N_J = N_obs / P            (number of living stars on the orbit)

   and the mass is M_J = N_J × ⟨m⟩_living (`nstarmstar_living`; remnant and created masses likewise). The fractional
   error is √(1/N_obs + Var(P)/P²), where Var(P) is the Monte Carlo variance of the orbit sampling.

So **S enters the masses as 1/S**, averaged over the orbit. A bias of x % in S where an orbit spends its observable
time becomes a bias of about −x % in that orbit's mass. Low-S regions get large weights, which is why the smoothing is
built to be unbiased at the RVS cutoff rather than merely low-noise.

---

## 7. Validation (out-of-sample), `sf_utils.run_validation`

Built from one random half and tested on the other, in the domain the model uses (G < 16, 0.3 < G−RP < 3).
Figures are in `plots/sf_validation/`.

Last full run: 2026-10-29, with the current map (S_xprv × S_a23 × S_ab) and parallax table (ZP = 0). For every
factor the held-out optimum equals the configured settings (no WARNING).

1. **Smoothing choice**: held-out binomial log-likelihood over a grid of (α, σ) per factor, restricted to settings
   whose held-out pulls have std < 1.15 in every Galactic region, (for XP+RV) whose bias at an injected sharp cutoff
   is < 5 %, and (for A23 inclusion) whose held-out calibration at 0.02 < S < 0.3 is within 20 % in every region.

   | factor | likelihood-only optimum | chosen (= configured) | checks of the chosen setting |
   |---|---|---|---|
   | XP+RV | α 3, σ_plateau 3, σ_tail 0 | the same | cutoff bias +4.3 %, max pull std 1.04 |
   | abundance | α 30, σ_G 2, σ_c 0.5 (pull std 1.56, fails) | α 3, σ_G 2, σ_c 0.5 | max pull std 1.06 |
   | A23 inclusion | α 10, σ_G 3, σ_c 0.5 (low-S bias 61 %, pull std 1.30, fails) | α 1, σ_G 2, σ_c 0.5 | low-S bias 17.7 %, max pull std 0.90 |

2. **Calibration**: predicted vs observed selected fraction in bins of predicted S, per region. The mean |obs − pred| is
   0.0006–0.003 for XP+RV, 0.001–0.002 for the abundance factor and 0.002–0.003 for A23 inclusion.
3. **Pulls** in 0.5 mag × 0.5 colour blocks per pixel, std per region: 0.98–1.04 for XP+RV, 0.69–1.06 for abundance and
   0.83–0.90 for A23 inclusion.
4. **Injection**: recovery of a known sharp-edged S. The chosen smoother has an RMS error at the edge of 0.10 and a bias
   of +0.014, compared with 0.17 / +0.012 for shrinkage only.
5. **Real stars**: S at every clean-sample star (in-sample sanity check). With all three factors, S < 0.05 for 0.02 % of
   the stars (0.03 % at |b| < 5°), against 0.16 % (0.36 %) for the old BP-only map. Stars with S < 0.3 carry 3.9 % of
   the mass weight Σ 1/S (0.11 % at |b| > 30°).
6. **Parallax cut** (`validate_plx`, section 3.6): halves differ by ≤ 0.0013; median P_ϖ at the sample stars 0.96.

---

## 8. Diagnostics, `sf_utils.run_diagnostics` (figures in `plots/sf_diagnostics/`; those for the previous settings in `plots/sf_diagnostics_old/`)

| figure | shows | result |
|---|---|---|
| `1_sky_maps.png` | total S on the sky at G ∈ {12, 14, 15, 15.7} × G−RP ∈ {0.9, 1.3, 2.0} | Scanning-law pattern; the plane is *more* complete at G−RP = 1.3 than high latitudes (red stars there are mostly giants with bright G_RVS); everything is ≈ 0 at G−RP = 2 |
| `2_S_vs_G.png` | S vs G for 5 colours at 5 sightlines; bottom row: XP+RV factor with raw k/n | Plateau then cutoff, with the cutoff 1–3 mag brighter in the inner disk / bulge; the curves follow the raw fractions |
| `3_S_vs_colour.png` | S vs G−RP at fixed G | Strong colour dependence: rises from blue to G−RP ≈ 1, falls past 1.6–1.7; the shape changes with G and position |
| `4a_reddening_sightlines.png` | a red-clump giant (M_G = 0.44, (G−RP)₀ = 0.60) placed along 5 sightlines with the real dust | Including the colour shift raises S in dusty sightlines (anticentre, l = 30°, Baade's window) compared with ignoring it; the old BP map gives lower S almost everywhere in the plane |
| `4b_reddening_sky.png` | the same star at 3 kpc over the sky | The colour shift changes S by up to 0.88 in the plane (median 0.002 over the sky) |
| `5a_vs_rvs_counts.png` | XP+RV map from half A predicting half B's XP+RV counts, per pixel and along G and G−RP | All-sky obs/pred = 1.0007; the G and colour distributions match in each region (totals to 0.13 %). **Exception**: ±10 % residuals along the two low-coverage scanning stripes at high latitude (see Open items) |
| `5b_sample_stars.png` | S at the 11.1 M clean-sample stars, new vs old | Median S at observed stars 0.92–0.97 at all latitudes (old: 0.51 in the plane); stars the SF calls unobservable (S < 0.05) fall from 0.15 % to 0.014 % |

### Model-level check against run36
(Done with the previous smoothing settings; the update changes Σ 1/S at sample stars by only 0.03 %.)
Stored `run36_mid` orbit positions (X, Y, Z) were re-evaluated for 10 action cells × 3 [M/H] bins × 2 α. The old
BP-only pipeline, re-run this way, reproduces the stored `SF.npy` to ≤ 0.4 % (the positions are stored as float32), so the comparison is like-for-like.
The new selection function raises P = Σ P_c by:

| orbit type (cells at the J_φ peak) | median \|b\| of samples | new / old P |
|---|---|---|
| J_z bin 0 (thin disk, in the plane) | 0.1–0.2° | 1.34 – 1.43 |
| J_z bin 2 | 0.7° | 1.21 – 1.31 |
| J_z bin 6 | 2.1° | 1.11 – 1.22 |
| J_z bin 12 | 4.6° | 1.09 – 1.19 |
| J_z bin 20 | 8.3° | 1.07 – 1.20 |

So disk masses go **down** by about 25–30 % for the coldest orbits and about 7–15 % for warmer ones. The change is
larger at higher [M/H], whose giants are redder. Reruns of `run_angles.py` are needed for this to reach the results;
run36 used the old map.

### Single-cell check of the 2026-10-29 changes (A23 factor, parallax zero point)
One cell was run through the per-cell pipeline of `run_angles.run_met_bin` (`model_J_dust` → `model_J_sf` →
`norm_factor`) with three versions of the selection function on the same orbit sample. The cell is
(ii, jj, kk) = (6, 1, 39), [M/H] = +0.25, low α: an inner cold-disk orbit with N_obs = 181, median R = 4.8 kpc,
median |z| = 0.06 kpc, median d = 9.4 kpc and median E = 2.8 along the orbit.

| selection function | P = Σ P_c | M_living [M☉] | vs old |
|---|---|---|---|
| old: no S_a23, ZP = −0.017 | 1.851 × 10⁻⁵ | (3.31 ± 0.29) × 10⁶ | — |
| + S_a23, ZP = −0.017 | 1.367 × 10⁻⁵ | (4.49 ± 0.39) × 10⁶ | P × 0.739, M × 1.35 |
| current: S_a23, ZP = 0 | 1.372 × 10⁻⁵ | (4.47 ± 0.39) × 10⁶ | P × 0.741, M × 1.35 |

* S_a23 lowers P by 26 % on this orbit, because CatWISE misses crowded inner-plane sources, so the mass rises by ×1.35.
* The zero-point fix changes P by only +0.3 % here: the stars on this orbit that we can see are relatively nearby, while
  the fix matters for faint stars beyond about 6 kpc (section 3.6).
* The old version agrees with the stored `run37_mid` value (P = 1.74 × 10⁻⁵) to 6 %, about what a different random sample of orbit angles gives.
* Reproduce with `one_bin_test.py ii jj kk mm alpha` (kept in the session scratchpad, not in the repository).

---

## 9. Open items / known limitations

1. **Smoothing settings**: confirmed. The full validation was re-run on 2026-10-29 with all three factors in place, and
   every factor's held-out optimum equals the configured settings (section 7).
2. **Scanning-law stripes**: in 211 high-latitude pixels (median |b| = 57°) the sky shrinkage pulls sparse bins towards a
   parent pixel that straddles the edge of a low-coverage stripe. Out of sample, S_xprv is overpredicted there by about 3 %
   per pixel on average; in the 30 worst pixels obs/pred is 0.63–0.9 for G < 14. With α = 0.3 the effect disappears
   (mean residual −0.1 %) but held-out noise grows. A better fix is to shrink towards neighbours with similar
   scanning-law coverage, for example using the number of RVS transits as a covariate.
3. The map is P(selected | Gaia source in the bin). Within a bin, giants and dwarfs are treated alike; the RVS
   completeness of giants may differ slightly from that of the bin's mix of sources.
4. Not modelled: the Teff scale of the Teff < 5200 K cut (see `RERUN.md` on the `audit-fixes` branch). CatWISE crossmatch
   completeness is now modelled by S_a23 (section 3.3b).

---

## 10. Running it

```bash
python sf_utils.py build          # or: python 3-format-selection-function.py
python sf_utils.py validate data/gaia_data/clean_table.parquet
python sf_utils.py validate_a23   # A23 inclusion factor only (also part of validate), section 3.3b
python sf_utils.py validate_plx   # parallax cut table, section 3.6
python sf_utils.py diagnostics
```

Run these from the repository root, in the `angles` conda env (`/opt/anaconda3/envs/angles/bin/python`, which has
healpy, astroquery, agama and dustmaps). `angles_utils` loads `xp_rv_sf.npz` at import, so it must exist before
anything that imports `angles_utils` runs.
