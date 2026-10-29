# Selection function of the ANGLES giant sample, in one place.
#
# A model star at sky position (l, b), distance d, with isochrone magnitudes and extinction, enters the sample with
#
#     P(selected) = C(star) x S(pixel, G, G-RP) x V(star)
#
#     C  sample cuts: 6 < G < 16, BP < 16.5, Teff, logg, W1 / W2 giant cuts (0 or 1) times P_plx, the probability of
#        parallax / error > 4 at observed G and true distance d from the parallax errors of Gaia sources (section 2b)
#     S  measured probability of having the data the sample needs, the product of three factors:
#            S_xprv = P(has_xp_continuous and radial_velocity is not null | Gaia source with G, G-RP, pixel)
#            S_a23  = P(in A23 Table 1, i.e. has a CatWISE counterpart | XP and RV, G, G-RP, pixel)
#            S_ab   = P(AspGap [M/H] and [alpha/M] both available | A23 Table 2 giant with RV and BP < 16.5, G, G-RP, pixel)
#     V  veto of metal-poor ([M/H] <= -1), near-circular (circularity > 0.98), faint (BP > 14.5) stars, 0 or 1
#
# S is conditioned on G and G - RP (rather than BP alone, as the previous version was) because the RVS selection is set
# by G_RVS, i.e. by magnitude and colour (Castro-Ginard et al. 2023). Both G and G - RP are observed quantities, so a
# model star is looked up with its reddened magnitudes: extinction moves it fainter in G and redder in G - RP.
# See SELECTION_FUNCTION.md for the full description.
#
# Contents
#   1. grid and smoothing settings
#   2. building the map: Gaia archive counts + A23 inclusion counts + A23/AspGap counts -> smoothed S, saved to
#      data/selection_function/xp_rv_sf.npz
#   3. lookup: load_sf, sf_pixels, sf_lookup
#   4. model side: sample cuts C, veto V, and selection_function() used by angles_utils / run_angles
#   5. validation: held-out tests and the choice of smoothing (figures in plots/sf_validation/)
#   6. diagnostics: maps, curves, reddening, comparison with RVS counts (figures in plots/sf_diagnostics/)
#
# Usage (from the repository root, in the conda env with healpy):
#   python sf_utils.py build                      download counts (cached) and write xp_rv_sf.npz
#   python sf_utils.py validate [sample.parquet]  held-out validation, ~30 min
#   python sf_utils.py validate_a23               held-out validation of the A23 inclusion factor only
#   python sf_utils.py validate_plx               figures and checks of the parallax cut table P(G, d) (section 2b)
#   python sf_utils.py diagnostics                diagnostic figures (needs angles_utils, i.e. agama + dustmaps)

import os
import time
import numpy as np
import pandas as pd
import healpy as hp
import astropy.units as u
from astropy.coordinates import SkyCoord
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.stats import chi2

#####################################
###### 1. GRID AND SETTINGS #########
#####################################

OUT_DIR    = "data/selection_function"
COUNTS_DIR = f"{OUT_DIR}/counts"
SF_FILE    = f"{OUT_DIR}/xp_rv_sf.npz"
AB_TABLE   = "data/gaia_data/combined_full_table.parquet" # A23 Table 2 + AspGap, written by 2-format-data.py
AB_COUNTS  = f"{OUT_DIR}/abundance_counts.npz"
A23_COUNTS = f"{OUT_DIR}/a23_counts.npz"                  # binned A23 Table 1 inclusion counts (built on the audit-fixes branch)
OLD_BP_SF  = "data/BP05_SF.npy"   # previous BP-only map (Galactic RING nside 16, BP = 6 ... 16.6 in 0.01 mag), comparison only

HP_LEVEL    = 4                  # healpix level of the map (nside = 16), nested ordering, ICRS (as GAIA_HEALPIX_INDEX)
CHUNK_LEVEL = 2                  # download in 192 sky chunks (level-2 pixels) to keep each archive job small
G_LO, G_HI, DG = 6.0, 16.5, 0.1  # G magnitude grid
C_LO, C_HI, DC = -0.5, 4.0, 0.1  # G - RP colour grid

# Smoothing settings, chosen by the validation (section 5): best held-out likelihood among settings with held-out pull
# std < 1.15 in every Galactic region and, for XP+RV, < 5% bias at a sharp cutoff. Rerun the validation if the grid or
# these settings change.
#
# XP+RV factor (xprv_factor): S has a plateau at bright G and then the RVS cutoff, which is sharper than one 0.1 mag
# bin, so it cannot be smoothed with a kernel along G without bias. Instead: Gaussian smoothing along G on the plateau
# (G < G_SWITCH), a non-increasing (isotonic) fit along G from G_SWITCH - BLEND onwards, kept only where a likelihood
# ratio test does not reject monotonicity, an optional light smoothing of that monotone fit, and a linear blend of
# the two over G_SWITCH +- BLEND. All on top of the hierarchical sky shrinkage (ALPHA pseudo-counts).
SIGMA_PLATEAU = 3     # bins of 0.1 mag
SIGMA_TAIL    = 0     # bins of 0.1 mag, applied after the monotone fit (0: none)
ALPHA         = 3
G_SWITCH      = 12.0  # mag; the RVS cutoff starts at G ~ 13-14.5 for giants, earlier in crowded fields
BLEND         = 0.5   # mag
P_REJECT      = 0.01  # monotone fit not used for a (pixel, colour) sequence rejected at this p-value
# abundance-completeness factor: plain smoothing (it has no sharp edges)
SIGMA_G_AB = 2
SIGMA_C_AB = 0.5
ALPHA_AB   = 3
# A23-inclusion (CatWISE) factor: same smoother as the abundance factor; settings from the held-out test on the
# audit-fixes branch, which for this factor also requires calibration at low S
SIGMA_G_A23 = 2
SIGMA_C_A23 = 0.5
ALPHA_A23   = 1

SELECTION = "has_xp_continuous AND radial_velocity IS NOT NULL"

# parallax / parallax_error > PLX_CUT as a probability P(G, d) from the parallax errors of all Gaia sources (section 2b)
PLX_COUNTS_DIR = f"{OUT_DIR}/plx_hist"
PLX_FILE       = f"{OUT_DIR}/plx_prob.npz"
PLX_CUT     = 4
PLX_ZP      = 0.                # mas, parallax zero point (plx_obs = plx_true + ZP). 0: the A23 parallaxes the cut is
                                # applied to are already Lindegren et al. (2021) corrected (A23 - DR3 = +0.04 mas median);
                                # -0.017 (the DR3 quasar zero point) would correct them a second time
PLX_C_LO, PLX_C_HI = 0.4, 1.6   # G - RP range of the sources used (giant-like colours)
PLX_S_LO, PLX_DS, PLX_NS = -2.5, 0.02, 175 # log10(parallax_error / mas) bins: -2.5 ... 1.0
PLX_SIGMA_G = 1                 # Gaussian smoothing of the histogram along G, bins of 0.1 mag
PLX_G_BRIGHT = 11.0             # P = 1 for G < PLX_G_BRIGHT: bright giants have small parallax errors (P > 0.9 there even for M_G = -2.5)
PLX_D = np.geomspace(0.05, 30, 400)  # kpc, distance grid of the table

N_PIX = 12 * 4**HP_LEVEL
N_G   = int(round((G_HI - G_LO) / DG))
N_C   = int(round((C_HI - C_LO) / DC))
g_edges = G_LO + DG * np.arange(N_G + 1)
c_edges = C_LO + DC * np.arange(N_C + 1)
g_mid = 0.5 * (g_edges[1:] + g_edges[:-1])
c_mid = 0.5 * (c_edges[1:] + c_edges[:-1])

#####################################
###### 2. BUILDING THE MAP ##########
#####################################
# Steps:
#   1. download binned Gaia counts (n sources, k with XP and RV) from the archive, in sky chunks, cached to disk;
#      load the binned A23 inclusion counts (n XP + RV sources, k in A23 Table 1);
#      bin the A23 + AspGap table (n giants with RV and BP < 16.5, k with abundances) on the same grid
#   2. shrink sparse healpixels towards their parent pixel (hierarchical, nested), and smooth along G: for the
#      XP+RV factor with plateau smoothing plus a tested monotone fit through the RVS cutoff (xprv_factor), for
#      the abundance factor with a Gaussian kernel on k and n (smooth_sf), so that each factor stays well defined
#      and low-noise everywhere without blurring the cutoff
#   3. save S, both factors, the raw counts and all settings to data/selection_function/xp_rv_sf.npz
#
# The sample cuts (BP < 16.5, parallax, Teff, logg, W1) are applied separately (section 4), so they are
# NOT folded in here.

def chunk_query(chunk):
    # source_id encodes the level-12 nested ICRS healpix index as source_id // 2^35, so a level-L pixel is a
    # contiguous source_id range (fast on the archive). MOD(random_index, 2) splits Gaia into two independent
    # random halves (random_index is Gaia's random permutation index; source_id itself is almost always even).
    span = 4**(12 - CHUNK_LEVEL) * 2**35
    return f"""
    SELECT to_integer(GAIA_HEALPIX_INDEX({HP_LEVEL}, source_id)) AS ipix,
           to_integer(FLOOR((phot_g_mean_mag - {G_LO}) / {DG})) AS ig,
           to_integer(FLOOR((g_rp - {C_LO}) / {DC})) AS ic,
           to_integer(MOD(random_index, 2)) AS half,
           COUNT(*) AS n,
           SUM(to_integer(IF_THEN_ELSE('{SELECTION}', 1.0, 0.0))) AS k,
           SUM(to_integer(IF_THEN_ELSE('radial_velocity IS NOT NULL', 1.0, 0.0))) AS k_rv,
           SUM(to_integer(IF_THEN_ELSE('has_xp_continuous', 1.0, 0.0))) AS k_xp
    FROM gaiadr3.gaia_source
    WHERE source_id >= {chunk * span} AND source_id < {(chunk + 1) * span}
      AND phot_g_mean_mag > {G_LO} AND phot_g_mean_mag < {G_HI}
      AND g_rp > {C_LO} AND g_rp < {C_HI}
    GROUP BY ipix, ig, ic, half
    """

def plx_chunk_query(chunk):
    # histogram of log10(parallax_error) per G bin (and random half) for sources with giant-like colours; sources
    # without a parallax (2p solutions) fall in the NULL bin of isig
    span = 4**(12 - CHUNK_LEVEL) * 2**35
    return f"""
    SELECT to_integer(FLOOR((phot_g_mean_mag - {G_LO}) / {DG})) AS ig,
           to_integer(FLOOR((LOG10(parallax_error) + {-PLX_S_LO}) / {PLX_DS})) AS isig,
           to_integer(MOD(random_index, 2)) AS half,
           COUNT(*) AS n
    FROM gaiadr3.gaia_source
    WHERE source_id >= {chunk * span} AND source_id < {(chunk + 1) * span}
      AND phot_g_mean_mag > {G_LO} AND phot_g_mean_mag < {G_HI}
      AND g_rp > {PLX_C_LO} AND g_rp < {PLX_C_HI}
    GROUP BY ig, isig, half
    """

PLX_PIX_LEVEL = 3 # healpix level of the per-pixel parallax-error histograms, used only to test the all-sky table
PLX_PIX_DIR   = f"{OUT_DIR}/plx_hist_pix"

def plx_pix_chunk_query(chunk):
    # as plx_chunk_query, per level-PLX_PIX_LEVEL healpixel (nested ICRS) instead of per random half
    span = 4**(12 - CHUNK_LEVEL) * 2**35
    return f"""
    SELECT to_integer(GAIA_HEALPIX_INDEX({PLX_PIX_LEVEL}, source_id)) AS ipix,
           to_integer(FLOOR((phot_g_mean_mag - {G_LO}) / {DG})) AS ig,
           to_integer(FLOOR((LOG10(parallax_error) + {-PLX_S_LO}) / {PLX_DS})) AS isig,
           COUNT(*) AS n
    FROM gaiadr3.gaia_source
    WHERE source_id >= {chunk * span} AND source_id < {(chunk + 1) * span}
      AND phot_g_mean_mag > {G_LO} AND phot_g_mean_mag < {G_HI}
      AND g_rp > {PLX_C_LO} AND g_rp < {PLX_C_HI}
    GROUP BY ipix, ig, isig
    """

def download_counts(max_tries = 5, query = None, counts_dir = None):
    # query / counts_dir default to the XP+RV counts; pass plx_chunk_query, PLX_COUNTS_DIR for the parallax histograms
    query = query or chunk_query
    counts_dir = counts_dir or COUNTS_DIR
    from astroquery.gaia import Gaia
    os.makedirs(counts_dir, exist_ok = True)
    n_chunks = 12 * 4**CHUNK_LEVEL

    for chunk in range(n_chunks):
        path = f"{counts_dir}/chunk_{chunk:03d}.csv"
        if os.path.exists(path):
            continue

        for attempt in range(max_tries):
            try:
                df = Gaia.launch_job_async(query(chunk)).get_results().to_pandas()
                df.to_csv(path + ".tmp", index = False)
                os.replace(path + ".tmp", path) # only complete chunks are ever cached
                print(f"chunk {chunk + 1}/{n_chunks}: {len(df)} bins, {df['n'].sum()} sources", flush = True)
                break
            except Exception as err:
                print(f"chunk {chunk}: attempt {attempt + 1} failed ({err}); retrying", flush = True)
                time.sleep(30 * (attempt + 1))
        else:
            raise RuntimeError(f"chunk {chunk} failed {max_tries} times; rerun to resume from the cached chunks")

def load_counts():
    # returns n, k with shape (2 halves, N_PIX, N_G, N_C)
    n_chunks = 12 * 4**CHUNK_LEVEL
    missing = [cc for cc in range(n_chunks) if not os.path.exists(f"{COUNTS_DIR}/chunk_{cc:03d}.csv")]
    if missing:
        raise RuntimeError(f"{len(missing)} count chunks missing (e.g. {missing[:5]}); run download_counts()")

    df = pd.concat([pd.read_csv(f"{COUNTS_DIR}/chunk_{cc:03d}.csv") for cc in range(n_chunks)], ignore_index = True)
    ok = (df["ig"] >= 0) & (df["ig"] < N_G) & (df["ic"] >= 0) & (df["ic"] < N_C)
    df = df[ok]

    n = np.zeros((2, N_PIX, N_G, N_C), dtype = np.float32)
    k = np.zeros((2, N_PIX, N_G, N_C), dtype = np.float32)
    idx = (df["half"].values, df["ipix"].values, df["ig"].values, df["ic"].values)
    np.add.at(n, idx, df["n"].values)
    np.add.at(k, idx, df["k"].values)

    # the validation relies on two independent random halves of similar size
    frac_half0 = n[0].sum() / n.sum()
    if not (0.49 < frac_half0 < 0.51):
        raise RuntimeError(f"half 0 holds {frac_half0:.3f} of sources; the random split is broken")
    return n, k

def abundance_counts(table_path = AB_TABLE, seed = 0):
    # Bin the A23 Table 2 + AspGap table on the selection-function grid: n = giants with RV and BP < 16.5,
    # k = those with finite AspGap [M/H] and [alpha/M]. Two random halves (seeded) for validation.
    df = pd.read_parquet(table_path, columns = ["ra", "dec", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag",
                                                "radial_velocity", "mh", "am"])
    G, C = df["phot_g_mean_mag"].values, (df["phot_g_mean_mag"] - df["phot_rp_mean_mag"]).values
    parent = np.isfinite(df["radial_velocity"].values) & (df["phot_bp_mean_mag"].values < 16.5) & np.isfinite(G) & np.isfinite(C)
    has_ab = np.isfinite(df["mh"].values) & np.isfinite(df["am"].values)

    ipix = hp.ang2pix(2**HP_LEVEL, df["ra"].values, df["dec"].values, nest = True, lonlat = True)
    ig = np.where(parent, np.floor((G - G_LO) / DG), -1).astype(int) # -1 (dropped) for non-parent or NaN rows
    ic = np.where(parent, np.floor((C - C_LO) / DC), -1).astype(int)
    ok = parent & (ig >= 0) & (ig < N_G) & (ic >= 0) & (ic < N_C)
    half = np.random.default_rng(seed).integers(0, 2, len(df))

    n = np.zeros((2, N_PIX, N_G, N_C), dtype = np.float32)
    k = np.zeros((2, N_PIX, N_G, N_C), dtype = np.float32)
    idx = (half[ok], ipix[ok], ig[ok], ic[ok])
    np.add.at(n, idx, 1)
    np.add.at(k, idx, has_ab[ok].astype(np.float32))
    np.savez_compressed(AB_COUNTS, n = n, k = k, table = table_path, seed = seed)
    print(f"abundance completeness: {int(ok.sum())} giants with RV and BP < 16.5 on the grid, "
          f"{has_ab[ok].mean():.3f} have AspGap [M/H] and [alpha/M]")
    return n, k

def load_abundance_counts():
    if not os.path.exists(AB_COUNTS):
        return abundance_counts()
    f = np.load(AB_COUNTS)
    return f["n"], f["k"]

# A23 Table 1 holds only XP sources with a CatWISE match (their W1, W2 enter the abundance inference), and Table 2
# (the sample) is drawn from it. A source with XP and RV can therefore still be missing because CatWISE has no
# counterpart: blended or confused in the crowded midplane and bulge, or too bright. This factor is
# P(in A23 Table 1 | XP and RV, pixel, G, G-RP), measured by matching the source_ids of the XP + RV parent
# (G < 16.5, BP < 16.5, 0.3 < G - RP < 3) against Table 1. The A23 cuts on Table 1 -> Table 2 (Teff, logg, parallax,
# W1) are the model's own cuts (section 4), and the abundance factor starts from Table 2.
def load_a23_counts():
    # n = XP + RV sources, k = those in A23 Table 1, shape (2 halves, N_PIX, N_G, N_C) like load_counts()
    f = np.load(A23_COUNTS)
    n, k = f["n"], f["k"]
    if n.shape != (2, N_PIX, N_G, N_C) or not (np.allclose(f["g_edges"], g_edges) and np.allclose(f["c_edges"], c_edges)
                                              and int(f["hp_level"]) == HP_LEVEL):
        raise ValueError(f"{A23_COUNTS} was built on a different grid")
    print(f"A23 inclusion counts from {A23_COUNTS}: {n.sum():.4g} sources, {k.sum() / n.sum():.3f} in Table 1", flush = True)
    return n, k

def smooth_sf(n, k, sigma_g, sigma_c, alpha, empty = 0.):
    # n, k: (N_PIX, N_G, N_C) counts. Returns S with the same shape. `empty` is the value for (G, G-RP) bins with
    # no sources anywhere on the sky.
    # 1) Nadaraya-Watson in (G, G-RP): smooth k and n with the same kernel, so well-populated bins dominate and
    #    empty bins borrow from their neighbours (zero padding outside the grid: there are no sources there).
    sigma = (0, sigma_g, sigma_c)
    n_s = gaussian_filter(n.astype(np.float64), sigma = sigma, mode = "constant") if (sigma_g or sigma_c) else n.astype(np.float64)
    k_s = gaussian_filter(k.astype(np.float64), sigma = sigma, mode = "constant") if (sigma_g or sigma_c) else k.astype(np.float64)

    # 2) hierarchical shrinkage on the nested sky: S_L = (k_L + alpha * S_parent) / (n_L + alpha), starting from the
    #    all-sky value. Pixels with many sources keep their own value; sparse ones move towards their parent.
    n_lev, k_lev = [n_s], [k_s]
    for __ in range(HP_LEVEL):
        n_lev.append(n_lev[-1].reshape(-1, 4, N_G, N_C).sum(axis = 1)) # nested: children of p are 4p..4p+3
        k_lev.append(k_lev[-1].reshape(-1, 4, N_G, N_C).sum(axis = 1))
    n_lev, k_lev = n_lev[::-1], k_lev[::-1] # level 0 (12 pixels) ... HP_LEVEL

    # all-sky starting point: two pseudo-counts towards a prior, which is `empty` when that is a completeness (> 0,
    # abundance factor) and 1/2 otherwise; (G, G-RP) bins with no sources anywhere get `empty`
    prior = empty if empty > 0 else 0.5
    n_sky, k_sky = n_lev[0].sum(axis = 0), k_lev[0].sum(axis = 0)
    sf = np.broadcast_to(np.where(n_sky > 0, (k_sky + 2 * prior) / (n_sky + 2), empty), (12, N_G, N_C))
    for lev in range(HP_LEVEL + 1):
        parent = sf if lev == 0 else np.repeat(sf, 4, axis = 0)
        sf = (k_lev[lev] + alpha * parent) / (n_lev[lev] + alpha)

    return sf

def pava_nonincreasing(y, w):
    # weighted isotonic regression with a non-increasing constraint (pool-adjacent-violators)
    vals, wts, cnt = [], [], []
    for yi, wi in zip(y, w):
        vals.append(yi); wts.append(wi); cnt.append(1)
        while len(vals) > 1 and vals[-2] < vals[-1]:
            wsum = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / wsum if wsum > 0 else 0.5 * (vals[-2] + vals[-1])
            wts[-2] = wsum
            cnt[-2] += cnt[-1]
            vals.pop(); wts.pop(); cnt.pop()
    return np.repeat(vals, cnt), len(vals)

def xprv_factor(n, k, sigma_plateau = SIGMA_PLATEAU, sigma_tail = SIGMA_TAIL, alpha = ALPHA, g_switch = G_SWITCH,
                blend = BLEND, p_reject = P_REJECT, info = None):
    # XP+RV factor from counts n, k (N_PIX, N_G, N_C); see the settings block at the top for the method
    s_raw  = smooth_sf(n, k, 0, 0, alpha)              # sky shrinkage only: unbiased at the cutoff, but noisy
    s_plat = smooth_sf(n, k, sigma_plateau, 0, alpha)  # smoothed along G: fine on the plateau
    i0 = int(np.searchsorted(g_mid, g_switch - blend))

    tail = s_raw.copy()
    w_fit = n + alpha                                  # effective counts behind each shrunk value
    kept = rejected = 0
    for p in range(N_PIX):
        for c in range(N_C):
            y = s_raw[p, i0:, c]
            if np.all(np.diff(y) <= 0):                # already monotone
                continue
            iso, n_blocks = pava_nonincreasing(y, w_fit[p, i0:, c])
            # likelihood ratio of the monotone fit against the unconstrained one, on this half's counts
            nn, kk = n[p, i0:, c], k[p, i0:, c]
            a, b = np.clip(y, 1e-9, 1 - 1e-9), np.clip(iso, 1e-9, 1 - 1e-9)
            lr = 2 * np.sum(kk * np.log(a / b) + (nn - kk) * np.log((1 - a) / (1 - b)))
            if lr < chi2.ppf(1 - p_reject, max(len(y) - n_blocks, 1)):
                tail[p, i0:, c] = iso
                kept += 1
            else:
                rejected += 1
    if sigma_tail > 0: # light smoothing of the monotone fit (keeps it monotone)
        tail[:, i0:, :] = gaussian_filter1d(tail[:, i0:, :], sigma_tail, axis = 1, mode = "nearest")

    # continuous join: plateau below g_switch - blend, tail above g_switch + blend, linear in between
    w = np.clip((g_switch + blend - g_mid) / (2 * blend), 0, 1)[None, :, None]
    if info is not None:
        info.update(monotone_fits = kept, monotone_rejected = rejected)
    return w * s_plat + (1 - w) * tail

def build_factors(n, k, n_ab, k_ab, n_a23, k_a23):
    # the three factors from (summed or single-half) counts with the configured smoothing
    sf_xprv = xprv_factor(n, k)
    # giants outside the colour-magnitude range of the A23 table get the global abundance completeness, and
    # likewise for A23 inclusion outside the downloaded colour range
    sf_ab = smooth_sf(n_ab, k_ab, SIGMA_G_AB, SIGMA_C_AB, ALPHA_AB, empty = k_ab.sum() / n_ab.sum())
    sf_a23 = smooth_sf(n_a23, k_a23, SIGMA_G_A23, SIGMA_C_A23, ALPHA_A23, empty = k_a23.sum() / n_a23.sum())
    return sf_xprv, sf_ab, sf_a23

def build_sf():
    n, k = load_counts()
    n_ab, k_ab = load_abundance_counts()
    n_a23, k_a23 = load_a23_counts()
    sf_xprv, sf_ab, sf_a23 = build_factors(n.sum(axis = 0), k.sum(axis = 0), n_ab.sum(axis = 0), k_ab.sum(axis = 0),
                                           n_a23.sum(axis = 0), k_a23.sum(axis = 0))
    sf = sf_xprv * sf_a23 * sf_ab
    np.savez_compressed(SF_FILE, sf = sf.astype(np.float32), sf_xprv = sf_xprv.astype(np.float32), sf_ab = sf_ab.astype(np.float32),
                        sf_a23 = sf_a23.astype(np.float32), n_a23 = n_a23.sum(axis = 0), k_a23 = k_a23.sum(axis = 0),
                        sigma_g_a23 = SIGMA_G_A23, sigma_c_a23 = SIGMA_C_A23, alpha_a23 = ALPHA_A23,
                        n = n.sum(axis = 0), k = k.sum(axis = 0), n_ab = n_ab.sum(axis = 0), k_ab = k_ab.sum(axis = 0),
                        g_edges = g_edges, c_edges = c_edges, hp_level = HP_LEVEL, nest = True, frame = "icrs",
                        sigma_plateau = SIGMA_PLATEAU, sigma_tail = SIGMA_TAIL, alpha = ALPHA, g_switch = G_SWITCH,
                        blend = BLEND, p_reject = P_REJECT,
                        sigma_g_ab = SIGMA_G_AB, sigma_c_ab = SIGMA_C_AB, alpha_ab = ALPHA_AB, selection = SELECTION)

    print(f"saved {SF_FILE}: {N_PIX} pixels x {N_G} G bins x {N_C} G-RP bins; Gaia: {n.sum():.4g} sources, "
          f"{k.sum():.4g} with XP and RV; A23 inclusion {k_a23.sum() / n_a23.sum():.3f}; "
          f"A23: {n_ab.sum():.4g} giants, {k_ab.sum():.4g} with abundances")

#####################################
###### 2b. PARALLAX CUT #############
#####################################
# The sample requires parallax / parallax_error > 4 (A23 Table 2). The parallax error depends on G, but
# parallax / error = (1/d) / sigma depends on G and distance, so the cut is modelled as P(G, d). The previous model
# applied it as a step, 1/d > 4 sigma(G), with sigma(G) from the Gaia performance formula, which
# underestimates the catalogue errors of giants by x1.5-2.5 at G < 13 and has no scatter. Instead, from the
# histogram h(G, sigma) of parallax errors of all Gaia sources with giant-like colours,
#     P(G, d) = sum_sigma h(G, sigma) Phi((1/d + ZP) / sigma - 4) / sum_sigma h(G, sigma)      (ZP = 0, see PLX_ZP)
# i.e. the fraction of real Gaia sources of that G that would pass the cut if they were at distance d, including
# the noise on the observed parallax (Phi); sources without a parallax count as failing; P = 1 for G < PLX_G_BRIGHT.
# Distance estimates of the sources themselves are not used, since for faint stars they depend on the same parallax.

def load_plx_hist(counts_dir = PLX_COUNTS_DIR):
    # returns h with shape (2 halves, N_G, PLX_NS + 1); the last bin holds sources without a parallax and
    # sigma above the grid (both fail the cut at any distance of interest), errors below the grid go to bin 0
    n_chunks = 12 * 4**CHUNK_LEVEL
    missing = [cc for cc in range(n_chunks) if not os.path.exists(f"{counts_dir}/chunk_{cc:03d}.csv")]
    if missing:
        raise RuntimeError(f"{len(missing)} parallax chunks missing (e.g. {missing[:5]}); "
                           f"run download_counts(query = plx_chunk_query, counts_dir = PLX_COUNTS_DIR)")
    df = pd.concat([pd.read_csv(f"{counts_dir}/chunk_{cc:03d}.csv") for cc in range(n_chunks)], ignore_index = True)
    df = df[(df["ig"] >= 0) & (df["ig"] < N_G)]
    isig = np.clip(df["isig"].fillna(PLX_NS).values, 0, PLX_NS).astype(int)
    h = np.zeros((2, N_G, PLX_NS + 1))
    np.add.at(h, (df["half"].values, df["ig"].values, isig), df["n"].values)
    return h

def plx_table(h, sigma_g = PLX_SIGMA_G, zp = PLX_ZP, cut = PLX_CUT, d = PLX_D, g_bright = PLX_G_BRIGHT):
    # P(G bin, d) from a histogram h (N_G, PLX_NS + 1); 1 for G bins brighter than g_bright
    from scipy.special import ndtr
    if sigma_g:
        h = gaussian_filter1d(h, sigma_g, axis = 0, mode = "nearest")
    sig = 10**(PLX_S_LO + PLX_DS * (np.arange(PLX_NS) + 0.5)) # mas, bin centres
    pass_d = ndtr((1. / d[None, :] + zp) / sig[:, None] - cut)  # (PLX_NS, n_d)
    P = (h[:, :PLX_NS] @ pass_d) / h.sum(axis = 1, keepdims = True)
    P[g_mid < g_bright] = 1.
    return P

def build_plx():
    h = load_plx_hist()
    P = plx_table(h.sum(axis = 0))
    np.savez_compressed(PLX_FILE, plx_P = P.astype(np.float32), plx_d = PLX_D, g_edges = g_edges, h = h.sum(axis = 0),
                        sigma_g = PLX_SIGMA_G, zp = PLX_ZP, cut = PLX_CUT, colours = (PLX_C_LO, PLX_C_HI))
    print(f"saved {PLX_FILE}: {h.sum():.4g} sources with {PLX_C_LO} < G-RP < {PLX_C_HI}, "
          f"{h[..., PLX_NS].sum() / h.sum():.4f} without a parallax")

#####################################
###### 3. LOOKUP ####################
#####################################

def load_sf(path = SF_FILE, factors = False, plx_path = PLX_FILE):
    # factors = True also loads the factors (sf_xprv, sf_a23, sf_ab) and the counts, for diagnostics. The parallax
    # cut table P(G, d) (section 2b) is added from plx_path.
    f = np.load(path)
    keys = ["sf", "g_edges", "c_edges"] + (["sf_xprv", "sf_ab", "n", "k", "n_ab", "k_ab"] if factors else [])
    sf = {key: f[key] for key in keys}
    # maps built before the A23 factor lack it: then sf = sf_xprv * sf_ab
    sf["sf_a23_included"] = "sf_a23" in f.files
    if factors and sf["sf_a23_included"]:
        sf.update({key: f[key] for key in ["sf_a23", "n_a23", "k_a23"]})
    sf["nside"] = 2**int(f["hp_level"])
    if not (bool(f["nest"]) and str(f["frame"]) == "icrs"):
        raise ValueError(f"{path}: expected a nested ICRS healpix map")

    fp = np.load(plx_path)
    sf["plx_P"], sf["plx_d"], sf["plx_g_edges"] = fp["plx_P"], fp["plx_d"], fp["g_edges"]
    return sf

def sf_pixels(sf, l, b):
    # Galactic (l, b) in deg -> nested ICRS healpix index of the map (GAIA_HEALPIX_INDEX convention)
    icrs = SkyCoord(l = np.atleast_1d(l) * u.deg, b = np.atleast_1d(b) * u.deg, frame = "galactic").icrs
    return hp.ang2pix(sf["nside"], icrs.ra.deg, icrs.dec.deg, nest = True, lonlat = True)

def sf_lookup(sf, l, b, G, G_RP, ipix = None, key = "sf"):
    # Selection probability at sky position (l, b) for a star with apparent G and G - RP (extinction included).
    # Nearest healpixel; bilinear interpolation between bin centres in (G, G - RP). ipix (from sf_pixels) can be
    # passed to skip the coordinate transform. key = "sf_xprv" / "sf_a23" / "sf_ab" looks up one factor
    # (load_sf(factors = True)).
    if ipix is None:
        ipix = sf_pixels(sf, l, b)
    G, G_RP = np.atleast_1d(G).astype(float), np.atleast_1d(G_RP).astype(float)

    def frac_index(x, edges):
        centres = 0.5 * (edges[1:] + edges[:-1])
        t = np.clip(np.nan_to_num((x - centres[0]) / (centres[1] - centres[0])), 0, len(centres) - 1) # NaN handled below
        i0 = np.minimum(np.floor(t).astype(int), len(centres) - 2)
        return i0, t - i0

    ig, wg = frac_index(G, sf["g_edges"])
    ic, wc = frac_index(G_RP, sf["c_edges"])
    s = sf[key]
    out = ((1 - wg) * (1 - wc) * s[ipix, ig, ic] + wg * (1 - wc) * s[ipix, ig + 1, ic] +
           (1 - wg) * wc * s[ipix, ig, ic + 1] + wg * wc * s[ipix, ig + 1, ic + 1])

    # outside the G range of the map S is unknown, so return 0 rather than the edge value (the model's own cuts,
    # 6 < G < 16 and BP < 16.5, keep it inside anyway); colours are clamped, since giant colours lie inside the grid
    bad = ~(np.isfinite(G) & np.isfinite(G_RP)) | (G < sf["g_edges"][0]) | (G > sf["g_edges"][-1])
    out[bad] = 0
    return out

#####################################
###### 4. MODEL SIDE ################
#####################################

def plx_prob(sf, dist_kpc, G_obs):
    # P(parallax / parallax_error > 4) at true distance d and observed G: bilinear in (G, log d) in the table of
    # section 2b; 0 beyond the far end of the distance grid, the nearest value before its near end
    P, d_grid, edges = sf["plx_P"], sf["plx_d"], sf["plx_g_edges"]
    centres = 0.5 * (edges[1:] + edges[:-1])
    tg = np.clip(np.nan_to_num((np.atleast_1d(G_obs) - centres[0]) / (centres[1] - centres[0])), 0, len(centres) - 1)
    ig = np.minimum(np.floor(tg).astype(int), len(centres) - 2); wg = tg - ig
    ld = np.log(d_grid)
    td = np.clip((np.log(np.atleast_1d(dist_kpc)) - ld[0]) / (ld[1] - ld[0]), 0, len(ld) - 1)
    jd = np.minimum(np.floor(td).astype(int), len(ld) - 2); wd = td - jd
    out = ((1 - wg) * (1 - wd) * P[ig, jd] + wg * (1 - wd) * P[ig + 1, jd] +
           (1 - wg) * wd * P[ig, jd + 1] + wg * wd * P[ig + 1, jd + 1])
    out[np.atleast_1d(dist_kpc) > d_grid[-1]] = 0
    return out

def pre_cuts(G_abs, BP_abs, dm, Teff, logg, W1_abs, BP_lim = 16.5):
    # sample cuts that extinction can only make stricter: evaluated without extinction, so that the extinction (and
    # everything after it) is only computed for stars that can pass
    return (((G_abs + dm) < 16) &
            ((BP_abs + dm) < BP_lim) &
            (Teff < 5200) &
            (logg < 3.5) &
            (W1_abs > -0.3 - 0.006 * (5500 - Teff)) &
            (W1_abs > -0.01 * (5300 - Teff)))

# sample cuts C on observed (reddened) magnitudes, as in 2-format-data.py: the probability (0 ... 1) that a star
# passes them all. The parallax cut is probabilistic, P(parallax / error > 4 | G_obs, d) from plx_prob (table of
# section 2b, in sf); all other cuts are deterministic (0 or 1).
def sample_cuts(sf, dist_kpc, G_obs, BP_obs, logg, Teff, W1_obs, W1_abs, W2_obs, BP_lim = 16.5):
    sel_mask = ((G_obs > 6) &      # bright limit of the S map
                (G_obs < 16) &
                (BP_obs < BP_lim) &
                (Teff < 5200) &
                (logg < 3.5) &
                (W1_abs > -0.3 - 0.006 * (5500 - Teff)) &
                (W1_abs > -0.01 * (5300 - Teff)) &
                (G_obs - W2_obs < 0.2 + 0.77 * (BP_obs - W1_obs)))

    p = sel_mask.astype(float)
    p[sel_mask] *= plx_prob(sf, dist_kpc[sel_mask], G_obs[sel_mask])
    return p

def metal_poor_veto(mh, circ, BP_obs):
    # V: problematic stars, metal-poor near-circular faint stars are removed from the model (and the data)
    if np.mean(mh) <= -1:
        return ~((circ > 0.98) & (BP_obs > 14.5))
    return np.ones(len(BP_obs), dtype = bool)

def selection_function(X_EEP_weight, iso, sf, ext_func, return_ext = False, E = np.array([])):
    # P(selected) = C x S x V for every row of X_EEP_weight (columns l, b, dist_kpc, circularity, EEP, weight and,
    # optionally, the healpixel of the map from sf_pixels). ext_func(l, b, dist, mh, Teff, logg, E = E) returns the
    # extinctions A_G, A_BP, A_RP, A_W1, A_W2 (angles_utils.find_ext); E is the dust reddening per row, if known.
    l = X_EEP_weight[:, 0]
    b = X_EEP_weight[:, 1]
    dist_kpc = X_EEP_weight[:, 2]
    circ = X_EEP_weight[:, 3]
    eep = X_EEP_weight[:, 4]

    # get properties from isochrone at EEP
    G_abs  = np.interp(eep, iso["EEP"], iso["Gaia_G_EDR3"])
    BP_abs = np.interp(eep, iso["EEP"], iso["Gaia_BP_EDR3"])
    RP_abs = np.interp(eep, iso["EEP"], iso["Gaia_RP_EDR3"])
    W1_abs = np.interp(eep, iso["EEP"], iso["WISE_W1"])
    W2_abs = np.interp(eep, iso["EEP"], iso["WISE_W2"])
    mh     = np.interp(eep, iso["EEP"], iso["[Fe/H]"])
    Teff   = 10 ** np.interp(eep, iso["EEP"], iso["log_Teff"])
    logg   = np.interp(eep, iso["EEP"], iso["log_g"])

    # distance modulus
    dm = 5 * np.log10(dist_kpc * 1e3) - 5

    A_G, A_BP, A_RP, A_W1, A_W2 = np.zeros(len(l)), np.zeros(len(l)), np.zeros(len(l)), np.zeros(len(l)), np.zeros(len(l))
    pre_sf = pre_cuts(G_abs, BP_abs, dm, Teff, logg, W1_abs)
    if len(E) != 0:
        E = E[pre_sf]
    A_G[pre_sf], A_BP[pre_sf], A_RP[pre_sf], A_W1[pre_sf], A_W2[pre_sf] = ext_func(l[pre_sf], b[pre_sf], dist_kpc[pre_sf], mh[pre_sf], Teff[pre_sf], logg[pre_sf], E = E)

    # adjust mags for distance + extinction
    G_obs  = G_abs + dm + A_G
    BP_obs = BP_abs + dm + A_BP
    RP_obs = RP_abs + dm + A_RP
    W1_obs = W1_abs + dm + A_W1
    W2_obs = W2_abs + dm + A_W2

    # C: probability of passing the sample cuts (parallax cut probabilistic, the others 0 or 1); S: measured map at
    # the reddened (G, G - RP), only where C > 0
    sf1, sf2 = np.zeros(len(l)), np.zeros(len(l))
    sf1[pre_sf] = sample_cuts(sf, dist_kpc[pre_sf], G_obs[pre_sf], BP_obs[pre_sf], logg[pre_sf], Teff[pre_sf], W1_obs[pre_sf], W1_abs[pre_sf], W2_obs[pre_sf])
    sel = pre_sf & (sf1 > 0)
    ipix = X_EEP_weight[sel, 6].astype(int) if X_EEP_weight.shape[1] > 6 else sf_pixels(sf, l[sel], b[sel]) # column 6 from angles_utils.get_pos_eep
    sf2[sel] = sf_lookup(sf, l[sel], b[sel], G_obs[sel], G_obs[sel] - RP_obs[sel], ipix = ipix)

    # V: problematic stars
    sf2 *= metal_poor_veto(mh, circ, BP_obs)

    if return_ext:
        return sf1 * sf2, [A_G, A_BP, A_RP, A_W1, A_W2]
    else:
        return sf1 * sf2

def old_bp_lookup(l, b, BP_obs, BP_lim = 16.5, path = OLD_BP_SF):
    # previous BP-only selection function (as in angles_utils before the audit fix), for comparisons only
    old = np.load(path)
    phi = np.radians(np.atleast_1d(l))
    theta = np.radians(90. - np.atleast_1d(b))
    hp_idx = hp.ang2pix(16, theta, phi)
    BP_obs = np.atleast_1d(BP_obs).astype(float)
    bp_idx = np.clip(np.rint((np.nan_to_num(BP_obs) - 6.0 - 0.005) / 0.01).astype(int), 0, old.shape[1] - 1)
    out = old[hp_idx, bp_idx]
    out[~np.isfinite(BP_obs) | (BP_obs < 6) | (BP_obs > BP_lim)] = 0
    return out

#####################################
###### 5. VALIDATION ################
#####################################
# All factors are built from one random half of their counts and tested on the other half, so the tests are
# out-of-sample (Gaia halves: MOD(random_index, 2), also for the A23 inclusion counts; A23 table halves: seeded random split):
#   1. smoothing choice: held-out binomial log-likelihood over a grid of settings per factor (GRIDS),
#      among settings whose held-out pulls show no coherent per-pixel bias (std < 1.15 in every region) and, for
#      the XP+RV factor, whose bias at a known sharp RVS cutoff (injection) is below 5%, and for the A23 inclusion
#      factor, whose held-out calibration at low S is within 20% in every region
#   2. calibration: predicted vs observed selected fraction, per Galactic region, per factor
#   3. pulls: normalised residuals of held-out counts, per region and on the sky, per factor
#   4. injection (XP+RV factor): recover a known selection function (smooth, and one with a sharp G-dependent
#      edge) from binomial draws with the real source counts. The sharp-edge truth is the stringent test; the
#      smooth truth is built with the smoother itself and so is optimistic.
#   5. real stars: S evaluated at every star of the sample (all have XP, RV and abundances), compared with the
#      previous BP-only selection function. This is in-sample (those stars are counted in k) and is a sanity
#      check that S never calls an observed star unobservable, not a calibration test.
# Note: the smoothing is tuned on half-size counts and then applied to the full counts, so the final map is
# very slightly over-smoothed; the calibration and pull tests share the tuning split.

VALIDATION_DIR = "plots/sf_validation"
DIAGNOSTICS_DIR = "plots/sf_diagnostics"

# tests are scored where the model actually queries the map: G < 16 (model cut) and giant colours incl. reddening
DOMAIN = (g_mid[:, None] < 16) & (c_mid[None, :] > 0.3) & (c_mid[None, :] < 3.0)

FACTORS = {"xprv": "XP + RV factor (Gaia archive)", "ab": "abundance factor (A23 + AspGap)",
           "a23": "A23 inclusion factor (CatWISE match)"}

# Galactic regions, assigned by healpixel centre
_ra, _dec = hp.pix2ang(2**HP_LEVEL, np.arange(N_PIX), nest = True, lonlat = True)
_gal = SkyCoord(ra = _ra * u.deg, dec = _dec * u.deg).galactic
pix_l, pix_b = _gal.l.wrap_at(180 * u.deg).deg, _gal.b.deg
REGIONS = {"high latitude |b|>30": np.abs(pix_b) > 30,
           "intermediate 10<|b|<30": (np.abs(pix_b) > 10) & (np.abs(pix_b) <= 30),
           "outer disk |b|<10, |l|>30": (np.abs(pix_b) <= 10) & (np.abs(pix_l) > 30),
           "inner Galaxy |b|<10, |l|<30": (np.abs(pix_b) <= 10) & (np.abs(pix_l) <= 30),
           "midplane |b|<3": np.abs(pix_b) < 3}

def loglike(sf, n, k, mask):
    p = np.clip(sf, 1e-6, 1 - 1e-6)
    ll = k * np.log(p) + (n - k) * np.log(1 - p)
    return ll[:, mask].sum()

EMPTY = {} # global abundance completeness and A23 inclusion ("ab", "a23"); set from the counts in run_validation

# smoothing grids searched per factor; axes are (panel, rows, columns) of the choice figure
GRIDS = {"xprv": [("alpha", [1, 3, 10]), ("sigma_plateau", [0, 1, 2, 3]), ("sigma_tail", [0, 0.5, 1])],
         "ab":   [("alpha", [1, 3, 10, 30, 100]), ("sigma_g", [0, 0.5, 1, 1.5, 2, 3, 4, 6]), ("sigma_c", [0, 0.5, 1, 2, 3])],
         "a23":  [("alpha", [1, 3, 10, 30]), ("sigma_g", [0, 1, 2, 3, 4]), ("sigma_c", [0, 0.5, 1, 2])]}
LABELS = {"alpha": r"$\alpha$", "sigma_plateau": r"$\sigma_{G}$ on the plateau [bins]", "sigma_tail": r"$\sigma_{G}$ after the monotone fit [bins]",
          "sigma_g": r"$\sigma_G$ [bins of 0.1 mag]", "sigma_c": r"$\sigma_{G-RP}$ [bins of 0.1 mag]"}

def smooth(n, k, choice, tag):
    # build one factor with the given settings, exactly as build_sf does
    if tag == "xprv":
        return xprv_factor(n, k, choice["sigma_plateau"], choice["sigma_tail"], choice["alpha"])
    empty = EMPTY.get(tag, k.sum() / n.sum())
    return smooth_sf(n, k, choice["sigma_g"], choice["sigma_c"], choice["alpha"], empty = empty)

# ---------------------------------------------------------------- 1. smoothing choice by held-out likelihood
LOW_S = (0.02, 0.3)    # where 1/S mass weights are large (shown in the calibration zoom)
EDGE_BIAS_TOL = 0.05   # allowed mean relative bias of S at the RVS cutoff (true S 0.05-0.5), from the injection test
PULL_TOL = 1.15        # allowed held-out pull std in every Galactic region (1 = pure binomial noise)
LOW_S_TOL = 0.2        # A23 factor (check_low_s): allowed held-out |obs/pred - 1| at S in LOW_S, in every region with
                       # >= LOW_S_MIN held-out sources there. A23 inclusion has sharp edges of its own (it falls steeply
                       # at G < 9, WISE saturation, and at G ~ 14-15 in crowded fields), which strong G smoothing blurs:
                       # likelihood alone chose sigma_G = 3-4, which overpredicts low S by 50-60%. Not applied to the
                       # abundance factor, whose low-S cells hold ~0.03% of sources (the test would only chase noise).
LOW_S_MIN = 1000

def sharp_edge_truth(n, k, seed = 3):
    # Known selection function with a sharp (0.05 mag) G cutoff whose position varies from pixel to pixel by
    # N(0, 0.15 mag), mimicking the scanning-law variation of the RVS limit; plateau and mean cutoff from the data.
    n_all, k_all = n.sum(axis = 0), k.sum(axis = 0)
    p_sky = (k_all.sum(axis = 0) + 1) / (n_all.sum(axis = 0) + 2)
    m50 = np.array([g_mid[np.argmin(np.abs(p_sky[:, jj] - 0.5 * p_sky[:60, jj].max()))] for jj in range(N_C)])
    bright = (g_mid < 12)[None, :, None] * DOMAIN[None]
    plateau = np.clip((k_all * bright).sum(axis = (1, 2)) / np.maximum((n_all * bright).sum(axis = (1, 2)), 1), 0.05, 1)
    shift = np.random.default_rng(seed).normal(0, 0.15, N_PIX)
    return plateau[:, None, None] / (1 + np.exp((g_mid[None, :, None] - m50[None, None, :] - shift[:, None, None]) / 0.05))

def edge_bias(sf_rec, truth, n):
    # source-weighted mean relative bias where the true S is on the cutoff (0.05-0.5)
    m = DOMAIN[None] & (n > 0) & (truth > 0.05) & (truth < 0.5)
    return np.average((sf_rec / truth - 1)[m], weights = n[m])

def low_s_bias(sf_a, n_b, k_b):
    # largest held-out |observed / predicted - 1| among cells with predicted S in LOW_S, over the Galactic regions
    # with at least LOW_S_MIN held-out sources there (the zoom row of the calibration figure)
    worst = 0.
    for pm in REGIONS.values():
        p, nb, kb = sf_a[pm][:, DOMAIN], n_b[pm][:, DOMAIN], k_b[pm][:, DOMAIN]
        low = (p >= LOW_S[0]) & (p < LOW_S[1])
        if nb[low].sum() >= LOW_S_MIN:
            worst = max(worst, abs(kb[low].sum() / (nb * p)[low].sum() - 1))
    return worst

def choose_smoothing(n, k, tag, check_edge, check_low_s = False, plot_dir = VALIDATION_DIR):
    # Maximise the two-fold held-out likelihood, among settings with no coherent per-pixel bias (held-out pull std
    # below PULL_TOL in every region) and, for the XP+RV factor (check_edge), bias below EDGE_BIAS_TOL at a known
    # sharp cutoff. Likelihood alone favours smoothing along G and strong sky shrinkage, which lower noise in
    # well-populated bins but blur the RVS magnitude cutoff and overpredict S just beyond it, where the mass
    # weights 1/S are largest. The A23 factor (check_low_s) gets a direct check instead: held-out calibration at low S.
    # The abundance factor has no sharp edge.
    import matplotlib.pyplot as plt
    (pa, va), (pr, vr), (pc, vc) = GRIDS[tag]
    n_test = n[:, :, DOMAIN].sum()
    shape = (len(va), len(vr), len(vc))
    dll, bias, pstd, lows = np.zeros(shape), np.zeros(shape), np.zeros(shape), np.zeros(shape)
    if check_edge:
        truth = sharp_edge_truth(n, k)
        k_inj = np.random.default_rng(4).binomial(n[0].astype(np.int64), truth).astype(np.float32)
    for aa, a in enumerate(va):
        for ii, r in enumerate(vr):
            for jj, c in enumerate(vc):
                choice = {pa: a, pr: r, pc: c}
                for train in (0, 1): # two-fold: fit on one half, score on the other
                    sf_train = smooth(n[train], k[train], choice, tag)
                    dll[aa, ii, jj] += loglike(sf_train, n[1 - train], k[1 - train], DOMAIN)
                    if check_low_s and train == 0:
                        lows[aa, ii, jj] = low_s_bias(sf_train, n[1], k[1])
                pstd[aa, ii, jj] = max_region_pull_std(pull_values(n, k, choice, tag))
                if check_edge:
                    bias[aa, ii, jj] = edge_bias(smooth(n[0], k_inj, choice, tag), truth, n[0])
        print(f"[{tag}] {pa} = {a} done", flush = True)

    base = dll[0, 0, 0] # first grid point: weakest shrinkage, least smoothing
    allowed = (np.abs(bias) < EDGE_BIAS_TOL) & (pstd < PULL_TOL) & (lows < LOW_S_TOL)
    if not allowed.any():
        raise RuntimeError(f"[{tag}] no setting has cutoff bias below {EDGE_BIAS_TOL:.0%}, low-S bias below {LOW_S_TOL:.0%} "
                           f"and pulls below {PULL_TOL}")
    best = np.unravel_index(np.where(allowed, dll, -np.inf).argmax(), dll.shape)
    best_unconstrained = np.unravel_index(dll.argmax(), dll.shape)
    as_choice = lambda ix: {pa: va[ix[0]], pr: vr[ix[1]], pc: vc[ix[2]]}
    choice = as_choice(best)
    print(f"[{tag}] likelihood-only optimum: {as_choice(best_unconstrained)}, cutoff bias {bias[best_unconstrained]:+.1%}, "
          f"max pull std {pstd[best_unconstrained]:.2f}, max low-S bias {lows[best_unconstrained]:.1%}; chosen: {choice}, "
          f"cutoff bias {bias[best]:+.1%}, max pull std {pstd[best]:.2f}, max low-S bias {lows[best]:.1%}")

    fig, axes = plt.subplots(1, len(va), figsize = (3.4 * len(va), 3.3), sharey = True)
    scale = 1e3 / n_test
    vmax = (dll.max() - base) * scale
    for aa, ax in enumerate(np.atleast_1d(axes)):
        im = ax.imshow((dll[aa] - base) * scale, origin = "lower", cmap = "viridis", vmin = min(0, vmax * 0.5), vmax = vmax,
                       extent = [-0.5, len(vc) - 0.5, -0.5, len(vr) - 0.5], aspect = "auto")
        ax.set_xticks(range(len(vc)), [str(x) for x in vc])
        ax.set_yticks(range(len(vr)), [str(x) for x in vr])
        ax.set(xlabel = LABELS[pc], title = f"{LABELS[pa]} = {va[aa]}")
        bad_ii, bad_jj = np.where(~allowed[aa])
        ax.plot(bad_jj, bad_ii, "x", color = "w", ms = 7, mew = 1.5)
        if aa == best[0]:
            ax.plot(best[2], best[1], "r*", ms = 14)
    np.atleast_1d(axes)[0].set_ylabel(LABELS[pr])
    fig.colorbar(im, ax = axes, label = r"held-out $\Delta\ln L$ per source [$10^{-3}$]", shrink = 0.8)
    fig.suptitle(f"Smoothing choice, {FACTORS[tag]}: held-out likelihood (higher is better)"
                 + f"; x = fails pull" + (" or cutoff-bias" if check_edge else "") + (" or low-S calibration" if check_low_s else "")
                 + " test; star = chosen")
    plt.savefig(f"{plot_dir}/1_smoothing_choice_{tag}.png", dpi = 150, bbox_inches = "tight")
    plt.close()
    gain = (dll[best] - base) / n_test
    return choice, gain

# ---------------------------------------------------------------- 2. calibration per region
def calibration(n, k, choice, tag, plot_dir = VALIDATION_DIR):
    import matplotlib.pyplot as plt
    sf_a = smooth(n[0], k[0], choice, tag)
    fig, axes = plt.subplots(2, len(REGIONS), figsize = (3.3 * len(REGIONS), 6.8))
    summary = {}
    for row, (bins, lim) in enumerate([(np.linspace(0, 1, 21), 1.0), (np.linspace(0, 0.35, 15), 0.35)]):
        for ax, (name, pm) in zip(axes[row], REGIONS.items()):
            p = sf_a[pm][:, DOMAIN].ravel()
            nb = n[1][pm][:, DOMAIN].ravel()
            kb = k[1][pm][:, DOMAIN].ravel()
            ib = np.digitize(p, bins) - 1
            use = (ib >= 0) & (ib < len(bins) - 1)
            N = np.bincount(ib[use], nb[use], len(bins) - 1)
            K = np.bincount(ib[use], kb[use], len(bins) - 1)
            P = np.bincount(ib[use], (nb * p)[use], len(bins) - 1)
            ok = N > 0
            frac, pred = K[ok] / N[ok], P[ok] / N[ok]
            err = np.sqrt(frac * (1 - frac) / N[ok] + 1 / N[ok]**2)
            ax.plot([0, lim], [0, lim], color = "0.6", lw = 1)
            ax.errorbar(pred, frac, err, fmt = "o", ms = 3, color = "C0")
            ax.set(xlim = (0, lim), ylim = (0, lim))
            if row == 0:
                dev = np.sum(N[ok] * np.abs(frac - pred)) / N[ok].sum()
                summary[name] = round(float(dev), 4)
                ax.set_title(name)
                ax.text(0.03, 0.88, f"mean |obs - pred| = {dev:.3f}\n{int(nb.sum()):,} held-out sources", transform = ax.transAxes, fontsize = 8)
            else:
                low = (p >= LOW_S[0]) & (p < LOW_S[1])
                rel = kb[low].sum() / max((nb * p)[low].sum(), 1) - 1
                ax.text(0.03, 0.88, f"S in {LOW_S}: obs/pred - 1 = {rel:+.1%}", transform = ax.transAxes, fontsize = 8)
                ax.set_xlabel("predicted (half A)")
    axes[0, 0].set_ylabel("observed fraction (half B)")
    axes[1, 0].set_ylabel("zoom: low S (large mass weights)")
    fig.suptitle(f"Calibration, {FACTORS[tag]}: built from half A, tested on held-out half B, by Galactic region")
    plt.savefig(f"{plot_dir}/2_calibration_{tag}.png", dpi = 150, bbox_inches = "tight")
    plt.close()
    return summary

# ---------------------------------------------------------------- 3. pulls
def pull_values(n, k, choice, tag, block_g = 5, block_c = 5):
    # held-out pulls (k_B - n_B S_A) / sigma, aggregated in blocks of 0.5 mag x 0.5 colour per healpixel so they are
    # near-Gaussian; std > 1 within a region means S_A is biased pixel by pixel (e.g. by over-smoothing)
    sf_a = smooth(n[0], k[0], choice, tag)
    dom = DOMAIN.astype(float)
    def blocks(x):
        x = x * dom
        x = x[:, :N_G // block_g * block_g, :N_C // block_c * block_c]
        return x.reshape(N_PIX, N_G // block_g, block_g, N_C // block_c, block_c).sum(axis = (2, 4))
    K = blocks(k[1])
    E = blocks(n[1] * sf_a)
    V = blocks(n[1] * sf_a * (1 - sf_a))
    # noise of the half-A estimate itself, approximated with the unsmoothed count (conservative: smoothing averages more)
    V_a = blocks(n[1]**2 * sf_a * (1 - sf_a) / (np.maximum(n[0], 1) + choice["alpha"]))
    ok = V > 5
    pull = np.full(K.shape, np.nan)
    pull[ok] = (K[ok] - E[ok]) / np.sqrt(V[ok] + V_a[ok])
    return pull

def max_region_pull_std(pull):
    return max(np.nanstd(pull[pm]) for pm in REGIONS.values())

def pulls(n, k, choice, tag, plot_dir = VALIDATION_DIR):
    import matplotlib.pyplot as plt
    pull = pull_values(n, k, choice, tag)

    fig = plt.figure(figsize = (15, 7.5))
    xs = np.linspace(-5, 5, 200)
    for ii, (name, pm) in enumerate(REGIONS.items()):
        ax = fig.add_subplot(2, len(REGIONS), ii + 1)
        x = pull[pm][np.isfinite(pull[pm])]
        ax.hist(np.clip(x, -5, 5), bins = 50, range = (-5, 5), density = True, color = "C0", alpha = 0.7)
        ax.plot(xs, np.exp(-xs**2 / 2) / np.sqrt(2 * np.pi), "k", lw = 1)
        ax.set(title = name, xlabel = "pull", yticks = [])
        ax.text(0.03, 0.82, f"std = {np.std(x):.2f}\nmedian = {np.median(x):+.2f}\nN = {len(x)}", transform = ax.transAxes, fontsize = 8)
    rms = np.sqrt(np.nanmean(pull**2, axis = (1, 2)))
    hp.mollview(rms, nest = True, coord = ["C", "G"], min = 0.5, max = 2, cmap = "coolwarm", sub = (2, 1, 2),
                title = f"{FACTORS[tag]}: RMS pull per healpixel (1 = consistent with binomial noise)", unit = "RMS pull")
    plt.savefig(f"{plot_dir}/3_pulls_{tag}.png", dpi = 150, bbox_inches = "tight")
    plt.close()
    return {name: round(float(np.nanstd(pull[pm])), 3) for name, pm in REGIONS.items()}

# ---------------------------------------------------------------- 4. injection (XP + RV factor)
def injection(n, k, choice, seed = 1, plot_dir = VALIDATION_DIR):
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    n_all, k_all = n.sum(axis = 0), k.sum(axis = 0)
    truth_smooth = smooth(n_all, k_all, choice, "xprv")

    truth_sharp = sharp_edge_truth(n, k)

    out = {}
    fig, axes = plt.subplots(1, 2, figsize = (11, 4), sharey = True)
    for ax, (tname, truth) in zip(axes, [("smooth truth", truth_smooth), ("sharp-edge truth (0.05 mag, cutoff varies by pixel)", truth_sharp)]):
        kf = rng.binomial(n[0].astype(np.int64), np.clip(truth, 0, 1)).astype(np.float32)
        for label, build, col in [("chosen: plateau smoothing + monotone cutoff", lambda nn, kk: smooth(nn, kk, choice, "xprv"), "C0"),
                                  ("previous: sky shrinkage only (alpha = 3)", lambda nn, kk: smooth_sf(nn, kk, 0, 0, 3), "C1"),
                                  ("no smoothing", lambda nn, kk: smooth_sf(nn, kk, 0, 0, 1), "C3")]:
            rec = build(n[0], kf)
            m = DOMAIN[None] & (n[0] > 0)
            err = (rec - truth)[m]
            nn = n[0][m]
            edges = np.unique(np.logspace(0, 4, 17).astype(int))
            ib = np.digitize(nn, edges) - 1
            x, rmse, bias = [], [], []
            for b in range(len(edges) - 1):
                s = ib == b
                if s.sum() > 100:
                    x.append(np.sqrt(edges[b] * edges[b + 1])); rmse.append(np.sqrt(np.mean(err[s]**2))); bias.append(np.mean(err[s]))
            ax.plot(x, rmse, "o-", color = col, label = f"{label}: RMS error")
            ax.plot(x, np.abs(bias), "s--", color = col, ms = 3, label = f"{label}: |mean bias|")
            edge = m & (truth > 0.1) & (truth < 0.9)
            out[f"{tname} / {label}"] = dict(rmse_all = round(float(np.sqrt(np.mean(err**2))), 4),
                                             rmse_edge = round(float(np.sqrt(np.mean((rec - truth)[edge]**2))), 4),
                                             bias_edge = round(float(np.mean((rec - truth)[edge])), 4))
        ax.set(xscale = "log", yscale = "log", xlabel = "sources per (pixel, G, G-RP) bin in the training half",
               title = f"Injection: {tname}")
        ax.legend(fontsize = 7, frameon = False)
    axes[0].set_ylabel("error in recovered S")
    plt.savefig(f"{plot_dir}/4_injection_xprv.png", dpi = 150, bbox_inches = "tight")
    plt.close()

    # bias of S given the TRUE S in the low-S range, per region: sparse pixels (high latitude) are pulled towards
    # their parent, whose cutoff differs; compare with how much mass weight actually sits there (real-star test)
    kf = np.random.default_rng(seed + 1).binomial(n[0].astype(np.int64), truth_sharp).astype(np.float32)
    rec = smooth(n[0], kf, choice, "xprv")
    for name, pm in REGIONS.items():
        t = DOMAIN[None] & (n[0] > 0) & pm[:, None, None] & (truth_sharp > LOW_S[0]) & (truth_sharp < LOW_S[1])
        out[f"low-S bias given true S, {name}"] = round(float(np.average((rec / truth_sharp - 1)[t], weights = n[0][t])), 3)
    return out

# ---------------------------------------------------------------- maps and curves for the report
def maps_and_curves(n, k, n_ab, k_ab, n_a23, k_a23, choice, choice_ab, choice_a23, plot_dir = VALIDATION_DIR):
    import matplotlib.pyplot as plt
    sf_x = smooth(n.sum(axis = 0), k.sum(axis = 0), choice, "xprv")
    sf_ab = smooth(n_ab.sum(axis = 0), k_ab.sum(axis = 0), choice_ab, "ab")
    sf_a23 = smooth(n_a23.sum(axis = 0), k_a23.sum(axis = 0), choice_a23, "a23")
    # raw fraction only where a bin holds >= 20 sources (grey elsewhere): at high latitude a 0.1 x 0.1 mag bin often
    # holds a single source, and the smoothed map relies on the sky shrinkage there
    raw = np.where(n.sum(axis = 0) >= 20, k.sum(axis = 0) / np.maximum(n.sum(axis = 0), 1), hp.UNSEEN)
    refs = [(13.0, 1.0, "G=13.0, G-RP=1.0"), (15.0, 1.0, "G=15.0, G-RP=1.0"), (15.5, 1.6, "G=15.5, G-RP=1.6 (reddened)")]
    fig = plt.figure(figsize = (20, 9))
    for ii, (G, c, lab) in enumerate(refs):
        ig, ic = np.searchsorted(g_edges, G) - 1, np.searchsorted(c_edges, c) - 1
        hp.mollview(raw[:, ig, ic], nest = True, coord = ["C", "G"], min = 0, max = 1, sub = (3, 5, 5 * ii + 1),
                    title = f"raw k/n, bins with >= 20 sources\n{lab}", cbar = ii == 2)
        hp.mollview(sf_x[:, ig, ic], nest = True, coord = ["C", "G"], min = 0, max = 1, sub = (3, 5, 5 * ii + 2),
                    title = f"smoothed XP+RV factor\n{lab}", cbar = ii == 2)
        hp.mollview(sf_a23[:, ig, ic], nest = True, coord = ["C", "G"], min = 0, max = 1, sub = (3, 5, 5 * ii + 3),
                    title = f"A23 inclusion factor\n{lab}", cbar = ii == 2)
        hp.mollview(sf_ab[:, ig, ic], nest = True, coord = ["C", "G"], min = 0, max = 1, sub = (3, 5, 5 * ii + 4),
                    title = f"abundance factor\n{lab}", cbar = ii == 2)
        hp.mollview(sf_x[:, ig, ic] * sf_a23[:, ig, ic] * sf_ab[:, ig, ic], nest = True, coord = ["C", "G"], min = 0, max = 1, sub = (3, 5, 5 * ii + 5),
                    title = f"total S\n{lab}", cbar = ii == 2)
    plt.savefig(f"{plot_dir}/5_sky_maps.png", dpi = 150, bbox_inches = "tight")
    plt.close()

    # S vs G at representative sky positions: line = built from half A, points = held-out half B
    sf_a = smooth(n[0], k[0], choice, "xprv")
    sf_ab_a = smooth(n_ab[0], k_ab[0], choice_ab, "ab")
    sf_a23_a = smooth(n_a23[0], k_a23[0], choice_a23, "a23")
    places = [("north Galactic pole", 0, 88), ("anticentre plane", 180, 1), ("inner disk", 25, 2), ("bulge window", 1, -6)]
    fig, axes = plt.subplots(3, 4, figsize = (16, 11), sharey = True, sharex = True)
    for col, (name, l, b) in enumerate(places):
        ip = sf_pixels({"nside": 2**HP_LEVEL}, l, b)[0]
        for row, (nn, kk, ss, what) in enumerate([(n, k, sf_a, "XP+RV factor"), (n_a23, k_a23, sf_a23_a, "A23 inclusion factor"),
                                                   (n_ab, k_ab, sf_ab_a, "abundance factor")]):
            ax = axes[row, col]
            for c, colr in zip([0.8, 1.2, 1.8, 2.4], ["C0", "C1", "C2", "C3"]):
                ic = np.searchsorted(c_edges, c) - 1
                nb, kb = nn[1][ip, :, ic], kk[1][ip, :, ic]
                s = nb > 0
                fr = (kb[s] + 0.5) / (nb[s] + 1)
                ax.errorbar(g_mid[s], kb[s] / nb[s], np.sqrt(fr * (1 - fr) / nb[s]), fmt = "o", ms = 2, color = colr, alpha = 0.5)
                ax.plot(g_mid, ss[ip, :, ic], color = colr, label = f"G-RP = {c}")
            ax.set(xlim = (8, 16.5), ylim = (-0.02, 1.05))
            if row == 0:
                ax.set_title(f"{name} (l={l}, b={b})")
            if row == 2:
                ax.set_xlabel("G")
            if col == 0:
                ax.set_ylabel(f"{what}\nline: half A, points: half B")
    axes[0, 0].legend(fontsize = 8, frameon = False, loc = "lower left")
    plt.savefig(f"{plot_dir}/6_curves.png", dpi = 150, bbox_inches = "tight")
    plt.close()
    return sf_x * sf_a23 * sf_ab

# ---------------------------------------------------------------- 5. real stars vs the previous BP-only SF
def old_bp_sf():
    # reproduce the previous construction (3.3-selection-function.ipynb, legacy section): gaiaunlimited subsample SF
    # binned in BP (0.25 mag) per level-4 pixel, query including BP < 16.5, smoothing spline (lam = 1) along BP.
    # Note: this is on the nested ICRS grid, unlike data/BP05_SF.npy (Galactic RING), so it is indexed by sf_pixels.
    from astroquery.gaia import Gaia
    from scipy.interpolate import make_smoothing_spline
    cdir = f"{OUT_DIR}/counts_bp_old"
    os.makedirs(cdir, exist_ok = True)
    span = 4**(12 - CHUNK_LEVEL) * 2**35
    sel = "phot_bp_mean_mag < 16.5 and has_xp_continuous and radial_velocity is not null"
    for chunk in range(12 * 4**CHUNK_LEVEL):
        path = f"{cdir}/chunk_{chunk:03d}.csv"
        if os.path.exists(path):
            continue
        q = f"""SELECT to_integer(GAIA_HEALPIX_INDEX({HP_LEVEL}, source_id)) AS ipix,
                       to_integer(FLOOR((phot_bp_mean_mag - 6) / 0.25)) AS ibp, COUNT(*) AS n,
                       SUM(to_integer(IF_THEN_ELSE('{sel}', 1.0, 0.0))) AS k
                FROM gaiadr3.gaia_source
                WHERE source_id >= {chunk * span} AND source_id < {(chunk + 1) * span}
                  AND phot_bp_mean_mag > 6 AND phot_bp_mean_mag < 16.5
                GROUP BY ipix, ibp"""
        df = Gaia.launch_job_async(q).get_results().to_pandas()
        df.to_csv(path + ".tmp", index = False)
        os.replace(path + ".tmp", path)
    df = pd.concat([pd.read_csv(f"{cdir}/chunk_{cc:03d}.csv") for cc in range(12 * 4**CHUNK_LEVEL)])
    nbp = int(round((16.5 - 6) / 0.25))
    n = np.zeros((N_PIX, nbp)); k = np.zeros((N_PIX, nbp))
    ok = (df.ibp >= 0) & (df.ibp < nbp)
    np.add.at(n, (df.ipix[ok], df.ibp[ok]), df.n[ok]); np.add.at(k, (df.ipix[ok], df.ibp[ok]), df.k[ok])
    bp_mid = 6 + 0.25 * (np.arange(nbp) + 0.5)
    bp_fine = np.arange(6, 16.6, 0.01)
    out = np.ones((N_PIX, len(bp_fine)))
    for ip in range(N_PIX):
        s = n[ip] > 0
        if s.sum() < 5:
            continue
        out[ip] = make_smoothing_spline(bp_mid[s], (k[ip, s] + 1) / (n[ip, s] + 2), lam = 1)(bp_fine)
    return np.clip(out, 0, 1), bp_fine

def real_stars(sample_path, sf_best, plot_dir = VALIDATION_DIR):
    import matplotlib.pyplot as plt
    df = pd.read_parquet(sample_path, columns = ["l", "b", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag"])
    sf = {"sf": sf_best, "g_edges": g_edges, "c_edges": c_edges, "nside": 2**HP_LEVEL}
    ipix = sf_pixels(sf, df.l.values, df.b.values)
    s_new = sf_lookup(sf, None, None, df.phot_g_mean_mag.values,
                      df.phot_g_mean_mag.values - df.phot_rp_mean_mag.values, ipix = ipix)
    old, bp_fine = old_bp_sf()
    ibp = np.clip(np.rint((df.phot_bp_mean_mag.values - 6) / 0.01).astype(int), 0, len(bp_fine) - 1)
    s_old = old[ipix, ibp]

    absb = np.abs(df.b.values)
    edges = np.array([0, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 45, 90])
    ib = np.digitize(absb, edges) - 1
    x = np.sqrt(np.maximum(edges[1:] * edges[:-1], 0.25))
    fig, axes = plt.subplots(1, 3, figsize = (15, 4))
    for s, lab, col in [(s_old, "previous: BP only", "C3"), (s_new, "new: (G, G-RP), smoothed, x abundance factor", "C0")]:
        axes[0].hist(s, bins = 50, range = (0, 1), histtype = "step", color = col, lw = 1.5, label = lab, density = True)
        axes[1].plot(x, [np.mean(s[ib == j] < 0.05) for j in range(len(edges) - 1)], "o-", color = col, label = lab)
        axes[2].plot(x, [np.median(s[ib == j]) for j in range(len(edges) - 1)], "o-", color = col, label = lab)
    axes[0].set(xlabel = "S at the observed star", ylabel = "density", title = f"{len(df):,} sample stars (in-sample check)")
    axes[1].set(xlabel = "|b| [deg]", ylabel = "fraction of observed stars with S < 0.05", xscale = "log", title = "Observed stars the SF calls unobservable")
    axes[2].set(xlabel = "|b| [deg]", ylabel = "median S at observed stars", xscale = "log", ylim = (0, 1.02))
    axes[0].legend(fontsize = 8, frameon = False)
    plt.savefig(f"{plot_dir}/7_real_stars.png", dpi = 150, bbox_inches = "tight")
    plt.close()
    w = 1 / np.maximum(s_new, 1e-3)
    low = s_new < LOW_S[1]
    print(f"share of the mass weight sum(1/S) from stars with S < {LOW_S[1]}: {w[low].sum() / w.sum():.2%} "
          f"(|b| > 30: {w[low & (absb > 30)].sum() / w.sum():.2%})")
    return dict(frac_below_005_old = round(float(np.mean(s_old < 0.05)), 4), frac_below_005_new = round(float(np.mean(s_new < 0.05)), 4),
                frac_below_005_old_absb_lt5 = round(float(np.mean(s_old[absb < 5] < 0.05)), 4),
                frac_below_005_new_absb_lt5 = round(float(np.mean(s_new[absb < 5] < 0.05)), 4))

# parallax error from G_obs, Gaia performance formula (via https://gea.esac.esa.int/archive/documentation/GEDR3/Data_processing/chap_simulated/sec_cu2GOG/ssec_cu2errmod.html);
# the previous parallax cut was the step 1/d > 4 G_to_plxerr(G). For comparison in plx_validation only, not used by the model.
def G_to_plxerr(G):
    t1 = np.repeat(10 ** (0.4 * (12-15)), len(G))
    t2 = 10 ** (0.4 * (G - 15))

    z = np.max(np.array([t1, t2]), axis = 0)

    return 1e-3 * np.sqrt((40 + 800 * z + 30 * z**2))

def plx_validation(plot_dir = VALIDATION_DIR, sample_path = "data/gaia_data/clean_table.parquet"):
    # 1. P(G, d) for a few G and the old step; 2. the table from one random half against the other; 3. a red clump
    #    giant against distance; 4. P at the stars of the sample (all passed the cut, so P should not be ~ 0)
    import matplotlib.pyplot as plt
    os.makedirs(plot_dir, exist_ok = True)
    h = load_plx_hist()
    P0, P1, P = plx_table(h[0]), plx_table(h[1]), plx_table(h.sum(axis = 0))
    fig, axes = plt.subplots(1, 2, figsize = (11, 4))
    for ii, G in enumerate([8, 10, 12, 13, 14, 15, 15.9]):
        ig = int((G - G_LO) / DG)
        axes[0].plot(PLX_D, P[ig], color = f"C{ii}", label = f"G = {G}")
        axes[0].plot(PLX_D, (1 / PLX_D / G_to_plxerr(np.full(len(PLX_D), G)) > PLX_CUT), color = f"C{ii}", ls = "--", lw = 0.8)
    axes[0].set_xlim(0, PLX_D[-1]); axes[0].set_xlabel("true distance [kpc]"); axes[0].set_ylabel(f"P(parallax / error > {PLX_CUT})")
    axes[0].set_title("empirical (solid) vs Gaia performance step (dashed)"); axes[0].legend(fontsize = 7)
    G_rc = 0.44 + 5 * np.log10(PLX_D * 1e3) - 5
    ok = G_rc < 16
    axes[1].plot(PLX_D[ok], plx_prob({"plx_P": P, "plx_d": PLX_D, "plx_g_edges": g_edges}, PLX_D[ok], G_rc[ok]), label = "empirical")
    axes[1].plot(PLX_D[ok], (1 / PLX_D / G_to_plxerr(G_rc) > PLX_CUT)[ok], "k--", label = "Gaia performance (old)")
    axes[1].set_xlabel("distance [kpc]"); axes[1].set_title("red clump (M_G = 0.44), no extinction"); axes[1].legend(fontsize = 7)
    plt.savefig(f"{plot_dir}/6_plx_prob.png", dpi = 140, bbox_inches = "tight"); plt.close()

    t = pd.read_parquet(sample_path, columns = ["phot_g_mean_mag", "d_kpc"])
    p_star = plx_prob({"plx_P": P, "plx_d": PLX_D, "plx_g_edges": g_edges}, t["d_kpc"].values, t["phot_g_mean_mag"].values)
    old = 1 / t["d_kpc"].values / G_to_plxerr(t["phot_g_mean_mag"].values) > PLX_CUT
    out = dict(max_abs_half_diff = float(np.max(np.abs(P0 - P1))), sample_frac_P_below_005 = float(np.mean(p_star < 0.05)),
               sample_frac_old_step_0 = float(np.mean(~old)), sample_median_P = float(np.median(p_star)))
    print(out)
    return out

def load_plx_pix_hist(counts_dir = PLX_PIX_DIR):
    # per-pixel histograms, shape (12 * 4**PLX_PIX_LEVEL, N_G, PLX_NS + 1), binned as in load_plx_hist
    n_chunks = 12 * 4**CHUNK_LEVEL
    missing = [cc for cc in range(n_chunks) if not os.path.exists(f"{counts_dir}/chunk_{cc:03d}.csv")]
    if missing:
        raise RuntimeError(f"{len(missing)} per-pixel parallax chunks missing (e.g. {missing[:5]}); "
                           f"run download_counts(query = plx_pix_chunk_query, counts_dir = PLX_PIX_DIR)")
    dfs = [pd.read_csv(f"{counts_dir}/chunk_{cc:03d}.csv") for cc in range(n_chunks)]
    if max(len(df) for df in dfs) >= 50000:
        raise RuntimeError("a per-pixel parallax chunk hit the 50000-row archive limit; it is truncated")
    df = pd.concat(dfs, ignore_index = True)
    df = df[(df["ig"] >= 0) & (df["ig"] < N_G)]
    isig = np.clip(df["isig"].fillna(PLX_NS).values, 0, PLX_NS).astype(int)
    h = np.zeros((12 * 4**PLX_PIX_LEVEL, N_G, PLX_NS + 1), dtype = np.float32)
    np.add.at(h, (df["ipix"].values, df["ig"].values, isig), df["n"].values)
    return h

def plx_sky_test(plot_dir = VALIDATION_DIR, sample_path = "data/gaia_data/clean_table.parquet"):
    # How much does ignoring the sky dependence of the parallax errors matter? The "truth" is the table built from
    # each level-PLX_PIX_LEVEL pixel's own histogram (P_pix); the model uses the all-sky table (P_all, from the sum
    # of the same histograms). Both are evaluated at the (pixel, G, d) of the sample stars, as a realistic
    # distribution of where stars sit; the sample stars passed the cut, so this weights towards P ~ 1 and is a
    # lower limit on the size of the effect where P is small.
    import matplotlib.pyplot as plt
    os.makedirs(plot_dir, exist_ok = True)
    h = load_plx_pix_hist()
    P_all = plx_table(h.sum(axis = 0).astype(np.float64))
    n_pix = h.shape[0]
    P_pix = np.empty((n_pix, N_G, len(PLX_D)), dtype = np.float32)
    for pp in range(n_pix):
        if h[pp].sum() > 0:
            # bins with < 30 sources take the all-sky value (no information)
            P_pix[pp] = np.where(h[pp].sum(axis = 1, keepdims = True) >= 30, plx_table(h[pp].astype(np.float64) + 1e-12), P_all)
        else:
            P_pix[pp] = P_all

    t = pd.read_parquet(sample_path, columns = ["ra", "dec", "l", "b", "phot_g_mean_mag", "d_kpc"])
    G, d = t["phot_g_mean_mag"].values, t["d_kpc"].values
    ip = hp.ang2pix(2**PLX_PIX_LEVEL, t["ra"].values, t["dec"].values, nest = True, lonlat = True)
    ig = np.clip(np.floor((G - G_LO) / DG).astype(int), 0, N_G - 1)
    jd = np.clip(np.searchsorted(PLX_D, d), 0, len(PLX_D) - 1)
    p_all, p_pix = P_all[ig, jd], P_pix[ip, ig, jd]

    lw = np.where(t["l"].values > 180, t["l"].values - 360, t["l"].values)
    absb = np.abs(t["b"].values)
    regions = {"all": np.ones(len(t), bool), "|b| > 30": absb > 30, "10 < |b| < 30": (absb > 10) & (absb <= 30),
               "|b| < 10, |l| > 30": (absb <= 10) & (np.abs(lw) > 30), "|b| < 10, |l| < 30": (absb <= 10) & (np.abs(lw) <= 30)}
    out = {}
    print("region              | N stars  | sum P_pix / sum P_all, all d  | d > 5 kpc | d > 8 kpc")
    for name, reg in regions.items():
        r = [p_pix[reg & (d > dl)].sum() / p_all[reg & (d > dl)].sum() for dl in (0, 5, 8)]
        out[name] = [round(float(x), 4) for x in r]
        print(f"{name:20s}| {reg.sum():8d} | {r[0]:.4f}                        | {r[1]:.4f}    | {r[2]:.4f}")
    rel = np.abs(p_pix - p_all)
    out["frac_stars_absdP_gt_0.05"] = float(np.mean(rel > 0.05))
    out["frac_stars_absdP_gt_0.1"] = float(np.mean(rel > 0.1))

    # sky map: per-pixel P at G = 14, at the distance where the all-sky table gives 0.5; and curves for a few pixels
    ig14 = int((14 - G_LO) / DG)
    j50 = int(np.argmin(np.abs(P_all[ig14] - 0.5)))
    fig = plt.figure(figsize = (11, 4))
    hp.mollview(P_pix[:, ig14, j50], nest = True, coord = ["C", "G"], fig = fig.number, sub = (1, 2, 1), min = 0.2, max = 0.8,
                title = f"per-pixel P at G = 14, d = {PLX_D[j50]:.1f} kpc (all-sky P = 0.5)", cmap = "RdBu")
    ax = fig.add_subplot(1, 2, 2)
    ax.plot(PLX_D, P_all[ig14], "k", lw = 2, label = "all-sky table (model)")
    q = np.percentile(P_pix[:, ig14], [5, 16, 84, 95], axis = 0)
    ax.fill_between(PLX_D, q[0], q[3], color = "C0", alpha = 0.2, label = "pixels, 5-95%")
    ax.fill_between(PLX_D, q[1], q[2], color = "C0", alpha = 0.4, label = "pixels, 16-84%")
    ax.set_xlim(0, 20); ax.set_xlabel("true distance [kpc]"); ax.set_ylabel(f"P(parallax / error > {PLX_CUT}), G = 14"); ax.legend(fontsize = 7)
    plt.savefig(f"{plot_dir}/6b_plx_sky.png", dpi = 140, bbox_inches = "tight"); plt.close()
    print(out)
    return out

def run_validation(sample_path = "data/gaia_data/clean_table.parquet", plot_dir = VALIDATION_DIR):
    # all of section 5; prints the chosen smoothing and warns if it differs from the settings at the top of this file
    os.makedirs(plot_dir, exist_ok = True)
    n, k = load_counts()
    n_ab, k_ab = load_abundance_counts()
    n_a23, k_a23 = load_a23_counts()
    EMPTY.update(ab = k_ab.sum() / n_ab.sum(), a23 = k_a23.sum() / n_a23.sum())

    choice, gain = choose_smoothing(n, k, "xprv", check_edge = True, plot_dir = plot_dir)
    choice_ab, gain_ab = choose_smoothing(n_ab, k_ab, "ab", check_edge = False, plot_dir = plot_dir)
    choice_a23 = validate_a23(n_a23, k_a23, plot_dir)
    configured = (dict(alpha = ALPHA, sigma_plateau = SIGMA_PLATEAU, sigma_tail = SIGMA_TAIL),
                  dict(alpha = ALPHA_AB, sigma_g = SIGMA_G_AB, sigma_c = SIGMA_C_AB))
    print("chosen smoothing, XP+RV:", choice, f"(held-out gain {gain * 1e3:.2f}e-3 per source); configured:", configured[0])
    print("chosen smoothing, abundance:", choice_ab, f"(held-out gain {gain_ab * 1e3:.2f}e-3 per source); configured:", configured[1])
    if (choice, choice_ab) != configured:
        print("WARNING: held-out optimum differs from the settings at the top of sf_utils.py")

    print("calibration XP+RV:", calibration(n, k, choice, "xprv", plot_dir))
    print("calibration abundance:", calibration(n_ab, k_ab, choice_ab, "ab", plot_dir))
    print("pull std XP+RV:", pulls(n, k, choice, "xprv", plot_dir))
    print("pull std abundance:", pulls(n_ab, k_ab, choice_ab, "ab", plot_dir))
    print("injection:", injection(n, k, choice, plot_dir = plot_dir))
    sf_best = maps_and_curves(n, k, n_ab, k_ab, n_a23, k_a23, choice, choice_ab, choice_a23, plot_dir)
    print("real stars:", real_stars(sample_path, sf_best, plot_dir))
    return choice, choice_ab, choice_a23

def validate_a23(n_a23 = None, k_a23 = None, plot_dir = VALIDATION_DIR):
    # the A23 inclusion factor alone (part of run_validation): smoothing choice with the low-S calibration check,
    # calibration and pulls (figures 1-3 with suffix _a23)
    os.makedirs(plot_dir, exist_ok = True)
    if n_a23 is None:
        n_a23, k_a23 = load_a23_counts()
    EMPTY["a23"] = k_a23.sum() / n_a23.sum()
    choice_a23, gain_a23 = choose_smoothing(n_a23, k_a23, "a23", check_edge = False, check_low_s = True, plot_dir = plot_dir)
    configured = dict(alpha = ALPHA_A23, sigma_g = SIGMA_G_A23, sigma_c = SIGMA_C_A23)
    print("chosen smoothing, A23 inclusion:", choice_a23, f"(held-out gain {gain_a23 * 1e3:.2f}e-3 per source); configured:", configured)
    if choice_a23 != configured:
        print("WARNING: held-out optimum for the A23 factor differs from the settings at the top of sf_utils.py")
    print("calibration A23 inclusion:", calibration(n_a23, k_a23, choice_a23, "a23", plot_dir))
    print("pull std A23 inclusion:", pulls(n_a23, k_a23, choice_a23, "a23", plot_dir))
    return choice_a23

#####################################
###### 6. DIAGNOSTICS ###############
#####################################
# Figures that show what the final map does, as the model uses it (through sf_lookup / selection_function):
#   1. sky maps of S at fixed (G, G-RP)
#   2. S vs G for several colours, at several sky positions, with the raw XP+RV fractions
#   3. S vs G-RP at fixed G: the colour dependence the BP-only map could not represent
#   4. reddening: a red-clump giant along dusty sightlines and over the sky, new (G, G-RP) map vs the old BP-only map
#   5. comparison with the RVS (XP+RV) counts: map built from half A predicts the held-out half B, per pixel, in G and
#      in G-RP; and S at the stars of the actual sample, new vs old

PLACES = [("north Galactic pole", 0, 88), ("anticentre, b=2", 180, 2), ("inner disk, l=30 b=1", 30, 1),
          ("Baade's window", 1, -4), ("Cygnus, l=80 b=0", 80, 0)]
RED_CLUMP = dict(M_G = 0.44, G_RP = 0.60, BP_RP = 1.20, mh = 0.0, Teff = 4700., logg = 2.4)  # intrinsic, approximate

def _pixel_centres_lb(nside = 2**HP_LEVEL):
    ra, dec = hp.pix2ang(nside, np.arange(12 * nside**2), nest = True, lonlat = True)
    gal = SkyCoord(ra = ra * u.deg, dec = dec * u.deg).galactic
    return gal.l.deg, gal.b.deg

def diag_sky_maps(sf, plot_dir = DIAGNOSTICS_DIR):
    import matplotlib.pyplot as plt
    l, b = _pixel_centres_lb(sf["nside"])
    ipix = np.arange(len(l))
    Gs, cols = [12.0, 14.0, 15.0, 15.7], [0.9, 1.3, 2.0]
    fig = plt.figure(figsize = (4.2 * len(Gs), 2.6 * len(cols)))
    for ii, c in enumerate(cols):
        for jj, G in enumerate(Gs):
            s = sf_lookup(sf, None, None, np.full(len(l), G), np.full(len(l), c), ipix = ipix)
            hp.mollview(s, nest = True, coord = ["C", "G"], min = 0, max = 1, sub = (len(cols), len(Gs), ii * len(Gs) + jj + 1),
                        title = f"G = {G}, G-RP = {c}", cbar = True, cmap = "viridis", notext = True)
    plt.suptitle("Total S = S_xprv x S_ab on the sky (Galactic, centred on l = 0) at fixed (G, G-RP)", y = 1.04)
    plt.savefig(f"{plot_dir}/1_sky_maps.png", dpi = 130, bbox_inches = "tight")
    plt.close()

def diag_S_vs_G(sf, plot_dir = DIAGNOSTICS_DIR):
    # rows: total S (lookup, interpolated on a fine G grid), XP+RV factor with the raw k/n of that pixel
    import matplotlib.pyplot as plt
    G_fine = np.linspace(8, 16.5, 400)
    cols = [0.7, 1.0, 1.3, 1.8, 2.5]
    colours = plt.cm.plasma(np.linspace(0.05, 0.85, len(cols)))
    fig, axes = plt.subplots(2, len(PLACES), figsize = (3.6 * len(PLACES), 6.5), sharex = True, sharey = True)
    for jj, (name, l, b) in enumerate(PLACES):
        ip = sf_pixels(sf, l, b)[0]
        for c, colr in zip(cols, colours):
            ipv = np.full(len(G_fine), ip)
            axes[0, jj].plot(G_fine, sf_lookup(sf, None, None, G_fine, np.full(len(G_fine), c), ipix = ipv), color = colr, label = f"G-RP = {c}")
            axes[1, jj].plot(G_fine, sf_lookup(sf, None, None, G_fine, np.full(len(G_fine), c), ipix = ipv, key = "sf_xprv"), color = colr)
            ic = np.searchsorted(c_edges, c) - 1
            nb, kb = sf["n"][ip, :, ic], sf["k"][ip, :, ic]
            s = nb >= 3
            fr = (kb[s] + 0.5) / (nb[s] + 1)
            axes[1, jj].errorbar(g_mid[s], kb[s] / nb[s], np.sqrt(fr * (1 - fr) / nb[s]), fmt = "o", ms = 2, color = colr, alpha = 0.45, lw = 0.8)
        axes[0, jj].set_title(f"{name}\n(pixel {ip})", fontsize = 9)
        axes[1, jj].set_xlabel("G")
        for ax in axes[:, jj]:
            ax.axvline(16, color = "0.6", ls = ":", lw = 1)
    axes[0, 0].set_ylabel("total S (as used by the model)")
    axes[1, 0].set_ylabel("XP+RV factor (line)\nraw k/n, bins with n >= 3 (points)")
    axes[0, 0].legend(fontsize = 7, frameon = False, loc = "lower left")
    axes[0, 0].set(ylim = (-0.02, 1.05), xlim = (8, 16.5))
    fig.suptitle("Selection probability vs G for several G-RP colours (dotted: model cut G < 16)")
    plt.savefig(f"{plot_dir}/2_S_vs_G.png", dpi = 140, bbox_inches = "tight")
    plt.close()

def diag_S_vs_colour(sf, plot_dir = DIAGNOSTICS_DIR):
    import matplotlib.pyplot as plt
    C_fine = np.linspace(0.3, 3.0, 300)
    Gs = [12.0, 13.5, 14.5, 15.2, 15.8]
    colours = plt.cm.viridis(np.linspace(0, 0.9, len(Gs)))
    fig, axes = plt.subplots(1, len(PLACES), figsize = (3.6 * len(PLACES), 3.4), sharey = True)
    for jj, (name, l, b) in enumerate(PLACES):
        ip = np.full(len(C_fine), sf_pixels(sf, l, b)[0])
        for G, colr in zip(Gs, colours):
            axes[jj].plot(C_fine, sf_lookup(sf, None, None, np.full(len(C_fine), G), C_fine, ipix = ip), color = colr, label = f"G = {G}")
        axes[jj].set(title = name, xlabel = "G - RP")
    axes[0].set(ylabel = "total S", ylim = (-0.02, 1.05))
    axes[0].legend(fontsize = 7, frameon = False)
    fig.suptitle("Colour dependence at fixed G (a BP-only map makes S depend on G - RP only through BP = G + (BP-G))", y = 1.04)
    plt.savefig(f"{plot_dir}/3_S_vs_colour.png", dpi = 140, bbox_inches = "tight")
    plt.close()

def _rc_extinction(E, n):
    # A_G, A_BP, A_RP of the red-clump star for reddening E (dust-map units), from angles_utils' extinction curves
    import angles_utils
    rc = RED_CLUMP
    A_G, A_BP, A_RP, __, __ = angles_utils.find_ext(np.zeros(n), np.zeros(n), np.ones(n), np.full(n, rc["mh"]), np.full(n, rc["Teff"]),
                                                    np.full(n, rc["logg"]), E = np.asarray(E, dtype = float))
    return A_G, A_BP, A_RP

def diag_reddening(sf, plot_dir = DIAGNOSTICS_DIR, map_dist_kpc = 3.0):
    # A red-clump giant (intrinsic values in RED_CLUMP) placed along sightlines (top) and over the sky at a fixed
    # distance (bottom), reddened with the 3D dust maps and the extinction curves the model uses (angles_utils).
    # Compared: new S at the reddened (G, G-RP); new S reddened in G only (colour kept intrinsic: what ignoring the
    # colour shift would do); the old BP-only map at the reddened BP.
    import matplotlib.pyplot as plt
    import angles_utils
    angles_utils.init_dust()
    rc = RED_CLUMP
    d = np.linspace(0.2, 8, 80)
    fig, axes = plt.subplots(2, len(PLACES), figsize = (3.6 * len(PLACES), 6.4), sharex = True)
    for jj, (name, l, b) in enumerate(PLACES):
        ll, bb = np.full(len(d), float(l)), np.full(len(d), float(b))
        E = angles_utils.query_dust(ll, bb, d)
        A_G, A_BP, A_RP = _rc_extinction(E, len(d))
        dm = 5 * np.log10(d * 1e3) - 5
        G = rc["M_G"] + dm + A_G
        C = rc["G_RP"] + A_G - A_RP
        BP = rc["M_G"] + (rc["BP_RP"] - rc["G_RP"]) + dm + A_BP # M_BP = M_G + (BP - G) and BP - G = (BP-RP) - (G-RP)
        ok = G < 16 # model cut
        s_new = np.where(ok, sf_lookup(sf, ll, bb, G, C), 0)
        s_gonly = np.where(ok, sf_lookup(sf, ll, bb, G, np.full(len(d), rc["G_RP"])), 0)
        s_old = np.where(ok, old_bp_lookup(ll, bb, BP), 0)
        ax = axes[0, jj]
        ax.plot(d, s_new, "C0", lw = 2, label = "new: S(G, G-RP), both reddened")
        ax.plot(d, s_gonly, "C1--", label = "new map, colour kept intrinsic")
        ax.plot(d, s_old, "C3:", lw = 2, label = "old: S(BP), BP reddened")
        ax.set(title = name, ylim = (-0.02, 1.05))
        ax2 = axes[1, jj]
        ax2.plot(d, A_G, "k", label = r"$A_G$")
        ax2.plot(d, A_G - A_RP, "C2", label = r"$E(G-RP)$")
        ax2.plot(d, G - 12, "0.6", ls = "--", label = "G - 12")
        ax2.set(xlabel = "distance [kpc]", ylim = (-0.5, 5))
    axes[0, 0].set_ylabel("S of a red-clump giant")
    axes[1, 0].set_ylabel("extinction / magnitude")
    axes[0, 0].legend(fontsize = 7, frameon = False)
    axes[1, 0].legend(fontsize = 7, frameon = False)
    fig.suptitle("Reddening: red-clump giant along sightlines (S = 0 beyond the model cut G < 16)")
    plt.savefig(f"{plot_dir}/4a_reddening_sightlines.png", dpi = 140, bbox_inches = "tight")
    plt.close()

    # sky maps at fixed distance
    l, b = _pixel_centres_lb(sf["nside"])
    n = len(l)
    dist = np.full(n, map_dist_kpc)
    E = angles_utils.query_dust(l, b, dist)
    A_G, A_BP, A_RP = _rc_extinction(E, n)
    dm = 5 * np.log10(map_dist_kpc * 1e3) - 5
    G = rc["M_G"] + dm + A_G
    C = rc["G_RP"] + A_G - A_RP
    BP = rc["M_G"] + (rc["BP_RP"] - rc["G_RP"]) + dm + A_BP
    ipix = np.arange(n)
    ok = G < 16
    s_new = np.where(ok, sf_lookup(sf, None, None, G, C, ipix = ipix), 0)
    s_gonly = np.where(ok, sf_lookup(sf, None, None, G, np.full(n, rc["G_RP"]), ipix = ipix), 0)
    s_old = np.where(ok, old_bp_lookup(l, b, BP), 0)
    fig = plt.figure(figsize = (15, 7))
    kw = dict(nest = True, coord = ["C", "G"], notext = True)
    hp.mollview(np.log10(np.maximum(E, 1e-3)), sub = (2, 3, 1), title = f"log10 E (dust map) to {map_dist_kpc} kpc", cmap = "magma_r", min = -2, max = 1, **kw)
    hp.mollview(C, sub = (2, 3, 2), title = f"red-clump G - RP at {map_dist_kpc} kpc (intrinsic {rc['G_RP']})", cmap = "plasma", min = 0.5, max = 2.5, **kw)
    hp.mollview(np.where(ok, G, hp.UNSEEN), sub = (2, 3, 3), title = "red-clump G (grey: G > 16, cut)", cmap = "viridis", min = 12, max = 16, **kw)
    hp.mollview(np.where(ok, s_new, hp.UNSEEN), sub = (2, 3, 4), title = "new S(G, G-RP)", min = 0, max = 1, **kw)
    hp.mollview(np.where(ok, s_old, hp.UNSEEN), sub = (2, 3, 5), title = "old S(BP)", min = 0, max = 1, **kw)
    hp.mollview(np.where(ok, s_new - s_gonly, hp.UNSEEN), sub = (2, 3, 6), title = "new: effect of the colour shift\nS(G, reddened G-RP) - S(G, intrinsic G-RP)",
                min = -0.5, max = 0.5, cmap = "RdBu", **kw)
    plt.savefig(f"{plot_dir}/4b_reddening_sky.png", dpi = 130, bbox_inches = "tight")
    plt.close()
    return dict(frac_pixels_cut = float(np.mean(~ok)),
                median_abs_colour_effect = float(np.median(np.abs(s_new - s_gonly)[ok])),
                max_abs_colour_effect = float(np.max(np.abs(s_new - s_gonly)[ok])))

def diag_vs_rvs_counts(sf, sample_path = "data/gaia_data/clean_table.parquet", plot_dir = DIAGNOSTICS_DIR):
    # Out-of-sample: the XP+RV factor built from Gaia half A (configured smoothing) predicts how many half-B sources
    # have XP and RV: N_pred = sum n_B S_A against N_obs = sum k_B, per pixel, along G and along G - RP, per region.
    import matplotlib.pyplot as plt
    n, k = load_counts()
    sf_a = xprv_factor(n[0], k[0])
    dom = DOMAIN[None]
    pred_pix = (n[1] * sf_a * dom).sum(axis = (1, 2))
    obs_pix = (k[1] * dom).sum(axis = (1, 2))
    var_pix = (n[1] * sf_a * (1 - sf_a) * dom).sum(axis = (1, 2))

    fig = plt.figure(figsize = (16, 10))
    kw = dict(nest = True, coord = ["C", "G"], notext = True)
    hp.mollview(np.log10(np.maximum(obs_pix, 1)), sub = (3, 3, 1), title = "observed XP+RV sources per pixel, half B\n(G < 16, 0.3 < G-RP < 3)", unit = "log10 N", **kw)
    hp.mollview(obs_pix / np.maximum(pred_pix, 1e-9) - 1, sub = (3, 3, 2), title = "observed / predicted - 1", min = -0.1, max = 0.1, cmap = "RdBu", **kw)
    pull = (obs_pix - pred_pix) / np.sqrt(np.maximum(var_pix, 1e-9))
    hp.mollview(pull, sub = (3, 3, 3), title = "pull per pixel (binomial only)", min = -4, max = 4, cmap = "RdBu", **kw)

    for row, (axis_name, xs, sum_axis) in enumerate([("G", g_mid, 2), ("G - RP", c_mid, 1)]):
        for jj, (name, pm) in enumerate(list(REGIONS.items())[1:4]):
            ax = fig.add_subplot(3, 3, 3 * (row + 1) + jj + 1)
            o = (k[1][pm] * dom[0]).sum(axis = (0, sum_axis))
            p = (n[1][pm] * sf_a[pm] * dom[0]).sum(axis = (0, sum_axis))
            nall = (n[1][pm] * dom[0]).sum(axis = (0, sum_axis))
            ax.step(xs, nall, where = "mid", color = "0.7", label = "all Gaia sources (half B)")
            ax.step(xs, o, where = "mid", color = "k", label = "observed with XP + RV")
            ax.plot(xs, p, "C0", lw = 1.5, label = "predicted: n x S (from half A)")
            ax.set(yscale = "log", xlabel = axis_name, title = name, ylim = (1, None),
                   xlim = (8, 16) if row == 0 else (0.3, 3))
            if jj == 0:
                ax.set_ylabel("sources per bin")
            sel = p > 0
            ax.text(0.03, 0.05, f"total obs/pred - 1 = {o[sel].sum() / p[sel].sum() - 1:+.2%}", transform = ax.transAxes, fontsize = 8)
    fig.axes[3].legend(fontsize = 7, frameon = False, loc = "upper left")
    fig.subplots_adjust(hspace = 0.45)
    plt.savefig(f"{plot_dir}/5a_vs_rvs_counts.png", dpi = 130, bbox_inches = "tight")
    plt.close()

    # S at the stars of the actual sample (all of which have XP, RV and abundances), new vs old BP-only map
    df = pd.read_parquet(sample_path, columns = ["l", "b", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag"])
    G, BP, RP = df.phot_g_mean_mag.values, df.phot_bp_mean_mag.values, df.phot_rp_mean_mag.values
    s_new = sf_lookup(sf, df.l.values, df.b.values, G, G - RP)
    s_old = old_bp_lookup(df.l.values, df.b.values, BP)
    absb = np.abs(df.b.values)
    fig, axes = plt.subplots(1, 3, figsize = (15, 4))
    for s, lab, col in [(s_old, "old: S(BP)", "C3"), (s_new, "new: S(G, G-RP)", "C0")]:
        axes[0].hist(s, bins = 50, range = (0, 1), histtype = "step", color = col, lw = 1.5, label = lab, density = True)
    h = axes[1].hist2d(G - RP, s_new - s_old, bins = [np.linspace(0.4, 2.5, 60), np.linspace(-0.6, 0.6, 60)], cmap = "Greys", norm = "log")
    axes[1].axhline(0, color = "C3", lw = 0.8)
    edges = np.array([0, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 45, 90])
    ib = np.digitize(absb, edges) - 1
    x = np.sqrt(np.maximum(edges[1:] * edges[:-1], 0.25))
    for s, lab, col in [(s_old, "old", "C3"), (s_new, "new", "C0")]:
        axes[2].plot(x, [np.median(s[ib == j]) for j in range(len(edges) - 1)], "o-", color = col, label = f"{lab}: median S")
        axes[2].plot(x, [np.mean(s[ib == j] < 0.05) for j in range(len(edges) - 1)], "s--", color = col, ms = 3, label = f"{lab}: fraction with S < 0.05")
    axes[0].set(xlabel = "S at observed sample stars", ylabel = "density", title = f"{len(df):,} sample stars")
    axes[1].set(xlabel = "observed G - RP", ylabel = "S_new - S_old", title = "change vs colour (red = reddened or cool)")
    axes[2].set(xlabel = "|b| [deg]", xscale = "log", ylim = (0, 1.02), title = "by latitude")
    axes[0].legend(fontsize = 8, frameon = False)
    axes[2].legend(fontsize = 7, frameon = False)
    plt.savefig(f"{plot_dir}/5b_sample_stars.png", dpi = 140, bbox_inches = "tight")
    plt.close()
    return dict(all_sky_obs_over_pred = float(obs_pix.sum() / pred_pix.sum()), pull_std = float(np.nanstd(pull[var_pix > 5])),
                sample_frac_S_below_005_new = float(np.mean(s_new < 0.05)), sample_frac_S_below_005_old = float(np.mean(s_old < 0.05)))

def run_diagnostics(path = SF_FILE, sample_path = "data/gaia_data/clean_table.parquet", plot_dir = DIAGNOSTICS_DIR):
    os.makedirs(plot_dir, exist_ok = True)
    sf = load_sf(path, factors = True)
    diag_sky_maps(sf, plot_dir)
    diag_S_vs_G(sf, plot_dir)
    diag_S_vs_colour(sf, plot_dir)
    out = {"reddening": diag_reddening(sf, plot_dir)}
    out["rvs_counts"] = diag_vs_rvs_counts(sf, sample_path, plot_dir)
    print(out)
    return out

if __name__ == "__main__":
    import sys
    import matplotlib
    matplotlib.use("Agg")
    what = sys.argv[1] if len(sys.argv) > 1 else "build"
    if what == "build":
        download_counts()
        build_sf()
        download_counts(query = plx_chunk_query, counts_dir = PLX_COUNTS_DIR)
        build_plx()
    elif what == "validate":
        run_validation(*sys.argv[2:3])
    elif what == "validate_a23":
        validate_a23()
    elif what == "validate_plx":
        plx_validation()
        plx_sky_test()
    elif what == "diagnostics":
        run_diagnostics()
    else:
        raise SystemExit("usage: python sf_utils.py [build | validate [sample.parquet] | validate_a23 | validate_plx | diagnostics]")
