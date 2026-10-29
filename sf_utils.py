# Selection function of the ANGLES giant sample, in one place.
#
# A model star at sky position (l, b), distance d, with isochrone magnitudes and extinction, enters the sample with
#
#     P(selected) = C(star) x S(pixel, G, G-RP) x V(star)
#
#     C  sample cuts: deterministic (G < 16, BP < 16.5, Teff, logg, W1 / W2 giant cuts), times the probability of
#        passing parallax / error > 4 given the measured catalogue parallax errors (plx_pass_prob)
#     S  measured probability of having the data the sample needs, the product of three factors:
#            S_xprv = P(has_xp_continuous and radial_velocity is not null | Gaia source with G, G-RP, pixel)
#            S_a23  = P(in A23 Table 1, i.e. has a CatWISE counterpart | XP and RV, G, G-RP, pixel)
#            S_ab   = P(AspGap [M/H] and [alpha/M] both available | A23 Table 2 giant with RV and BP < 16.5, G, G-RP, pixel)
#                     x rho([M/H] | G range, sky zone), the metallicity dependence of the abundance completeness
#     V  veto of metal-poor ([M/H] <= -1), near-circular (circularity > 0.98), faint (BP > 14.5) stars, 0 or 1
#
# S is conditioned on G and G - RP (rather than BP alone, as the previous version was) because the RVS selection is set
# by G_RVS, i.e. by magnitude and colour (Castro-Ginard et al. 2023). Both G and G - RP are observed quantities, so a
# model star is looked up with its reddened magnitudes: extinction moves it fainter in G and redder in G - RP.
#
# Contents
#   1. grid and smoothing settings
#   2. building the map: Gaia archive counts + A23/AspGap counts -> smoothed S, saved to data/selection_function/xp_rv_sf.npz
#   3. lookup: load_sf, sf_pixels, sf_lookup
#   4. model side: sample cuts C, veto V, and selection_function() used by angles_utils / run_angles
#   5. validation: held-out tests and the choice of smoothing (figures in plots/sf_validation/)
#   6. diagnostics: maps, curves, reddening, comparison with RVS counts (figures in plots/sf_diagnostics/)
#
# Usage (from the repository root, in the conda env with healpy):
#   python sf_utils.py build                      download counts (cached) and write xp_rv_sf.npz; with a shared
#                                                 data/selection_function/a23_counts.npz, A23 Table 1 is not needed
#   python sf_utils.py validate [sample.parquet]  held-out validation, ~30 min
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
from scipy.special import ndtr

#####################################
###### 1. GRID AND SETTINGS #########
#####################################

OUT_DIR    = "data/selection_function"
COUNTS_DIR = f"{OUT_DIR}/counts"
SF_FILE    = f"{OUT_DIR}/xp_rv_sf.npz"
AB_TABLE   = "data/gaia_data/combined_full_table.parquet" # A23 Table 2 + AspGap, written by 2-format-data.py
AB_COUNTS  = f"{OUT_DIR}/abundance_counts.npz"
A23_TABLE1 = "data/gaia_data/table_1_catwise.fits.gz"    # A23 Table 1 (all XP sources with CatWISE photometry, Zenodo)
A23_IDS    = f"{OUT_DIR}/a23_table1_ids.npy"            # its source_ids, sorted (cached; Table 1 is read only once)
A23_PARENT_DIR = f"{OUT_DIR}/a23_parent"                 # XP + RV giants-colour sources, one row each
A23_COUNTS = f"{OUT_DIR}/a23_counts.npz"                 # binned A23 inclusion counts; self-contained, can be shared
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
# A23-inclusion (CatWISE) factor: same smoother as the abundance factor; settings from the held-out test, which for
# this factor also requires calibration at low S (LOW_S_TOL; `python sf_utils.py validate`, figures 1-3 a23)
SIGMA_G_A23 = 2
SIGMA_C_A23 = 0.5
ALPHA_A23   = 1

# metallicity dependence of the abundance factor: S_ab(pixel, G, G-RP) x rho([M/H] | G range, sky zone).
# At fixed (pixel, G, G-RP), AspGap completeness depends on metallicity in the Galactic plane (held out: -13% to +5%
# at |b| < 3 deg; flat at |b| > 10 deg), and the model works per [M/H] bin. rho is measured in coarse cells, with
# RHO_PSEUDO pseudo-counts towards 1. Sky zones: |b| bands, with the bands below 15 deg split into the inner Galaxy
# (|l| < 30 deg) and the rest, since completeness differs between them at the same latitude.
MH_AB_EDGES = np.array([-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5])
G_AB_EDGES  = np.array([6.0, 12.0, 13.0, 14.0, 15.0, 16.5])
B_AB_EDGES  = np.array([0.0, 3.0, 6.0, 15.0, 30.0, 90.0])  # |b| in deg, of the healpixel centre
L_INNER     = 30.0                                       # |l| in deg below which a plane pixel counts as inner Galaxy
RHO_PSEUDO  = 20.0
MH_MODEL_WIDTH = 0.1     # width of the model's [M/H] bins (run_angles.py, angles_utils.mh_binning); rho is averaged
                         # over each bin, so the bins centred on -0.25 and +0.25, which straddle rho edges, mix two cells


SELECTION = "has_xp_continuous AND radial_velocity IS NOT NULL"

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
#   1. download binned Gaia counts (n sources, k with XP and RV) and parallax-error histograms from the archive,
#      and the XP + RV sources one per row (matched to A23 Table 1 locally), in sky chunks, cached to disk;
#      bin the A23 + AspGap table (n giants with RV and BP < 16.5, k with abundances) on the same grid
#   2. shrink sparse healpixels towards their parent pixel (hierarchical, nested), and smooth along G: for the
#      XP+RV factor with plateau smoothing plus a tested monotone fit through the RVS cutoff (xprv_factor), for
#      the abundance factor with a Gaussian kernel on k and n (smooth_sf), so that each factor stays well defined
#      and low-noise everywhere without blurring the cutoff
#   3. save S, the three factors, the [M/H] correction of S_ab, the parallax-error model, the raw counts and all
#      settings to data/selection_function/xp_rv_sf.npz
#
# The sample cuts (BP < 16.5, parallax, Teff, logg, W1) are applied separately (section 4), so they are NOT folded in
# here; the parallax-error model they need is.

def chunk_query(lo, hi):
    # source_id encodes the level-12 nested ICRS healpix index as source_id // 2^35, so a level-L pixel is a
    # contiguous source_id range (fast on the archive). MOD(random_index, 2) splits Gaia into two independent
    # random halves (random_index is Gaia's random permutation index; source_id itself is almost always even).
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
    WHERE source_id >= {lo} AND source_id < {hi}
      AND phot_g_mean_mag > {G_LO} AND phot_g_mean_mag < {G_HI}
      AND g_rp > {C_LO} AND g_rp < {C_HI}
    GROUP BY ipix, ig, ic, half
    """

def download_counts(max_tries = 5):
    download_chunks(chunk_query, COUNTS_DIR, max_tries)

ROW_CAP = 50_000 # the Gaia archive returns at most this many rows per anonymous async job, silently

def fetch_range(query, lo, hi, max_tries = 5):
    # run query(lo, hi) on a source_id range (a nested healpix pixel); if the result hits the archive's row cap,
    # split the pixel into its 4 children and concatenate. Callers sum rows (np.add.at) or keep one row per source,
    # so concatenated pieces are equivalent to one complete result.
    import socket
    from astroquery.gaia import Gaia
    socket.setdefaulttimeout(600) # a connection dropped mid-job would otherwise hang forever instead of retrying
    for attempt in range(max_tries):
        try:
            df = Gaia.launch_job_async(query(lo, hi)).get_results().to_pandas()
            break
        except Exception as err:
            print(f"source_id range [{lo}, {hi}): attempt {attempt + 1} failed ({err}); retrying", flush = True)
            time.sleep(30 * (attempt + 1))
    else:
        raise RuntimeError(f"range [{lo}, {hi}) failed {max_tries} times; rerun to resume from the cached chunks")
    if len(df) < ROW_CAP:
        return df
    if hi - lo <= 2**35:
        raise RuntimeError(f"range [{lo}, {hi}) is a single level-12 pixel and still hits the {ROW_CAP}-row cap")
    step = (hi - lo) // 4
    return pd.concat([fetch_range(query, lo + q * step, lo + (q + 1) * step, max_tries) for q in range(4)],
                     ignore_index = True)

def download_chunks(query, out_dir, max_tries = 5):
    # run query(lo, hi) for every sky chunk (a level-CHUNK_LEVEL pixel, i.e. a source_id range), caching each
    # complete result; reruns resume from the cached chunks
    os.makedirs(out_dir, exist_ok = True)
    n_chunks = 12 * 4**CHUNK_LEVEL
    span = 4**(12 - CHUNK_LEVEL) * 2**35

    for chunk in range(n_chunks):
        path = f"{out_dir}/chunk_{chunk:03d}.csv"
        if os.path.exists(path):
            continue
        df = fetch_range(query, chunk * span, (chunk + 1) * span, max_tries)
        df.to_csv(path + ".tmp", index = False)
        os.replace(path + ".tmp", path) # only complete chunks are ever cached
        n_src = df["n"].sum() if "n" in df else len(df) # aggregated counts, or one row per source
        print(f"chunk {chunk + 1}/{n_chunks}: {len(df)} rows, {n_src} sources", flush = True)

    # a chunk cached by an older version of this script may have been cut at the cap
    capped = [cc for cc in range(n_chunks) if sum(1 for __ in open(f"{out_dir}/chunk_{cc:03d}.csv")) - 1 == ROW_CAP]
    if capped:
        raise RuntimeError(f"{out_dir}: chunks {capped} hold exactly {ROW_CAP} rows (archive row cap); "
                           "delete them and rerun")

# ------------------------------------------------------------------------------------------------ parallax errors
# The sample requires (zero-point-corrected catalogue parallax) / parallax_error > 4 (inherited from A23 Table 2,
# whose parallaxes are already Lindegren-corrected). The model applies it probabilistically (sf_utils.plx_pass_prob)
# with the catalogue parallax_error measured here: its median per (healpixel, G), with the star-to-star scatter
# kept as quantiles. Measured on the parent population (XP + RV, no parallax condition), since the sample's own
# errors are biased small near the cut.
PLX_COUNTS_DIR = f"{OUT_DIR}/plx_counts"
LS_LO, LS_HI, DLS = -2.5, 0.5, 0.02                     # log10(parallax_error / mas) histogram grid
N_LS = int(round((LS_HI - LS_LO) / DLS))
PLX_G_RANGES = np.array([6.0, 13.0, 15.0, 16.5])        # G ranges with their own sky term (crowding hits faint stars)
PLX_QUANTILES = (np.arange(20) + 0.5) / 20              # equal-weight quadrature of the scatter about the sky median,
                                                        # per G range and sky zone (pixel_zones). 20 points: the
                                                        # error distribution has a heavy upper tail (6-parameter and
                                                        # crowded solutions) that fails the cut even for nearby stars;
                                                        # 5 points missed it and overstated P(pass) by 2-3%, while
                                                        # 20 points agree with 40 to 0.1%
PLX_ALPHA = 50.0                                        # pseudo-stars for shrinking a pixel's sky term to its parent

def plx_chunk_query(lo, hi):
    return f"""
    SELECT to_integer(GAIA_HEALPIX_INDEX({HP_LEVEL}, source_id)) AS ipix,
           to_integer(FLOOR((phot_g_mean_mag - {G_LO}) / {DG})) AS ig,
           to_integer(FLOOR((LOG10(parallax_error) - ({LS_LO})) / {DLS})) AS isig,
           to_integer(MOD(random_index, 2)) AS half,
           COUNT(*) AS n
    FROM gaiadr3.gaia_source
    WHERE source_id >= {lo} AND source_id < {hi}
      AND phot_g_mean_mag > {G_LO} AND phot_g_mean_mag < {G_HI} AND phot_bp_mean_mag < 16.5
      AND g_rp > 0.5 AND g_rp < 2.5 AND has_xp_continuous = 'True' AND radial_velocity IS NOT NULL
      AND parallax_error > 0
    GROUP BY ipix, ig, isig, half
    """

def download_plx_counts(max_tries = 5):
    download_chunks(plx_chunk_query, PLX_COUNTS_DIR, max_tries)

def load_plx_counts():
    # returns counts with shape (2 halves, N_PIX, N_G, N_LS)
    n_chunks = 12 * 4**CHUNK_LEVEL
    missing = [cc for cc in range(n_chunks) if not os.path.exists(f"{PLX_COUNTS_DIR}/chunk_{cc:03d}.csv")]
    if missing:
        raise RuntimeError(f"{len(missing)} parallax-error chunks missing (e.g. {missing[:5]}); run download_plx_counts()")
    df = pd.concat([pd.read_csv(f"{PLX_COUNTS_DIR}/chunk_{cc:03d}.csv") for cc in range(n_chunks)], ignore_index = True)
    df = df[(df["ig"] >= 0) & (df["ig"] < N_G) & (df["isig"] >= 0) & (df["isig"] < N_LS)]
    h = np.zeros((2, N_PIX, N_G, N_LS), dtype = np.float32)
    np.add.at(h, (df["half"].values, df["ipix"].values, df["ig"].values, df["isig"].values), df["n"].values)
    return h

def _weighted_median_bin(hist):
    # index of the median bin along the last axis (-1 where the histogram is empty)
    tot = hist.sum(axis = -1)
    cum = np.cumsum(hist, axis = -1)
    idx = np.argmax(cum >= 0.5 * tot[..., None], axis = -1)
    return np.where(tot > 0, idx, -1), tot

def plx_sigma_model(h, zones = None):
    # h: (N_PIX, N_G, N_LS) histogram of log10(parallax_error). Model
    #     log10 sigma = m(G) + delta(pixel, G range) + residual
    # m(G): all-sky median per 0.1 mag G bin. delta: count-weighted mean offset of the pixel's (pixel, G) medians from
    # m(G) within each G range, shrunk towards the parent pixel (PLX_ALPHA pseudo-stars) up the nested sky; it carries
    # the scanning law and crowding. residual: what is left, kept as PLX_QUANTILES per G range and sky zone (the
    # shape of the scatter differs between, e.g., high latitude and crowded inner fields).
    ls_mid = LS_LO + DLS * (np.arange(N_LS) + 0.5)
    g_mid = 0.5 * (g_edges[1:] + g_edges[:-1])
    rg = np.clip(np.digitize(g_mid, PLX_G_RANGES) - 1, 0, len(PLX_G_RANGES) - 2)
    n_r = len(PLX_G_RANGES) - 1

    im, tot = _weighted_median_bin(h.sum(axis = 0))
    ok = im >= 0
    m = np.interp(g_mid, g_mid[ok], ls_mid[im[ok]])                       # G bins without sources: nearest value

    imp, n_pg = _weighted_median_bin(h)
    resid = np.where(imp >= 0, ls_mid[np.maximum(imp, 0)] - m[None, :], 0.)
    n_lev = np.stack([n_pg[:, rg == r].sum(axis = 1) for r in range(n_r)], axis = 1)               # (N_PIX, n_r)
    s_lev = np.stack([(n_pg * resid)[:, rg == r].sum(axis = 1) for r in range(n_r)], axis = 1)
    n_levels, s_levels = [n_lev], [s_lev]
    for __ in range(HP_LEVEL):
        n_levels.append(n_levels[-1].reshape(-1, 4, n_r).sum(axis = 1))
        s_levels.append(s_levels[-1].reshape(-1, 4, n_r).sum(axis = 1))
    n_levels, s_levels = n_levels[::-1], s_levels[::-1]
    delta = np.zeros((12, n_r))                                           # all-sky offset is 0 by construction
    for lev in range(HP_LEVEL + 1):
        parent = delta if lev == 0 else np.repeat(delta, 4, axis = 0)
        delta = (s_levels[lev] + PLX_ALPHA * parent) / (n_levels[lev] + PLX_ALPHA)
    logsig_med = m[None, :] + delta[:, rg]                                # (N_PIX, N_G)

    # residual quantiles per (G range, sky zone), from the histograms shifted by each cell's model median
    zones = pixel_zones() if zones is None else zones
    n_z = N_ZONES
    shift = np.rint((logsig_med - ls_mid[0]) / DLS).astype(int)
    res_idx = np.arange(N_LS)[None, None, :] - shift[..., None] + N_LS    # 0 .. 2 N_LS
    nb = 2 * N_LS + 1
    flat = ((rg[None, :, None] * n_z + zones[:, None, None]) * nb + res_idx).ravel()
    R = np.bincount(flat, h.ravel().astype(np.float64), n_r * n_z * nb).reshape(n_r, n_z, nb)
    res_mid = (np.arange(nb) - N_LS) * DLS
    R_all = R.sum(axis = 1, keepdims = True)                              # G-range total, for empty zones
    R = np.where(R.sum(axis = 2, keepdims = True) > 1000, R, R_all)
    cum = np.cumsum(R, axis = 2) / np.maximum(R.sum(axis = 2, keepdims = True), 1)   # fraction below each bin's upper edge
    q = np.array([[np.interp(PLX_QUANTILES, cum[r, z], res_mid + DLS / 2) for z in range(n_z)] for r in range(n_r)])
    return logsig_med.astype(np.float32), q                               # q: (n G ranges, n zones, n quantiles)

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

# ------------------------------------------------------------------------------------- A23 (CatWISE) inclusion
# A23 Table 1 holds only XP sources with a CatWISE match (their W1, W2 enter the abundance inference), and Table 2
# (the sample) is drawn from it. A source with XP and RV can therefore still be missing because CatWISE has no
# counterpart: blended or confused in the crowded midplane and bulge, or too bright. This factor is
# P(in A23 Table 1 | XP and RV, pixel, G, G-RP), measured exactly by matching the source_ids of the XP + RV parent
# (downloaded per source) against Table 1. The A23 cuts on Table 1 -> Table 2 (Teff, logg, parallax, W1) are the
# model's own deterministic cuts (angles_utils.gaia_sf), and the abundance factor starts from Table 2.

def a23_parent_query(lo, hi):
    return f"""
    SELECT source_id, phot_g_mean_mag AS g, g_rp, to_integer(MOD(random_index, 2)) AS half
    FROM gaiadr3.gaia_source
    WHERE source_id >= {lo} AND source_id < {hi}
      AND phot_g_mean_mag > {G_LO} AND phot_g_mean_mag < {G_HI} AND phot_bp_mean_mag < 16.5
      AND g_rp > 0.3 AND g_rp < 3.0 AND has_xp_continuous = 'True' AND radial_velocity IS NOT NULL
    """

def download_a23_parent(max_tries = 5):
    download_chunks(a23_parent_query, A23_PARENT_DIR, max_tries)

def a23_table1_ids(path = A23_TABLE1):
    # sorted source_ids of A23 Table 1 (~175M rows). Only the first column is read, straight from the binary table,
    # since loading the whole table would need tens of GB.
    if os.path.exists(A23_IDS):
        return np.load(A23_IDS)
    import gzip
    from astropy.io import fits
    with (gzip.open(path, "rb") if path.endswith(".gz") else open(path, "rb")) as fh:
        fits.Header.fromfile(fh)
        h = fits.Header.fromfile(fh)
        if not (h["XTENSION"] == "BINTABLE" and h["TTYPE1"].lower() == "source_id" and h["TFORM1"].strip() == "K"):
            raise ValueError(f"{path}: expected source_id (int64) as the first column of the first extension")
        dt = np.dtype([("source_id", ">i8"), ("rest", f"V{h['NAXIS1'] - 8}")])
        step, parts = 5_000_000, []
        for start in range(0, h["NAXIS2"], step):
            rows = min(step, h["NAXIS2"] - start)
            parts.append(np.frombuffer(fh.read(h["NAXIS1"] * rows), dtype = dt)["source_id"].astype(np.int64))
    ids = np.sort(np.concatenate(parts))
    if len(ids) != h["NAXIS2"] or np.any(ids[1:] == ids[:-1]):
        raise RuntimeError(f"{path}: read {len(ids)} of {h['NAXIS2']} rows, or duplicate source_ids")
    np.save(A23_IDS, ids)
    print(f"A23 Table 1: {len(ids)} source_ids", flush = True)
    return ids

def a23_counts():
    # n = XP + RV sources, k = those in A23 Table 1, shape (2 halves, N_PIX, N_G, N_C) like load_counts().
    # The binned result is small and self-contained, so it can be built once and shared: with A23_COUNTS in place,
    # neither the per-source download nor A23 Table 1 is needed.
    if os.path.exists(A23_COUNTS):
        f = np.load(A23_COUNTS)
        n, k = f["n"], f["k"]
        if n.shape != (2, N_PIX, N_G, N_C) or not (np.allclose(f["g_edges"], g_edges) and np.allclose(f["c_edges"], c_edges)
                                                  and int(f["hp_level"]) == HP_LEVEL):
            raise ValueError(f"{A23_COUNTS} was built on a different grid; delete it to rebuild from the downloads")
        print(f"A23 inclusion counts from {A23_COUNTS}: {n.sum():.4g} sources, {k.sum() / n.sum():.3f} in Table 1", flush = True)
        return n, k
    n_chunks = 12 * 4**CHUNK_LEVEL
    missing = [cc for cc in range(n_chunks) if not os.path.exists(f"{A23_PARENT_DIR}/chunk_{cc:03d}.csv")]
    if missing:
        raise RuntimeError(f"{len(missing)} A23-parent chunks missing (e.g. {missing[:5]}); run download_a23_parent()")
    ids = a23_table1_ids()
    n = np.zeros((2, N_PIX, N_G, N_C), dtype = np.float32)
    k = np.zeros((2, N_PIX, N_G, N_C), dtype = np.float32)
    for cc in range(n_chunks):
        df = pd.read_csv(f"{A23_PARENT_DIR}/chunk_{cc:03d}.csv")
        sid = df["source_id"].values.astype(np.int64)
        ipix = sid // (2**35 * 4**(12 - HP_LEVEL))                     # = GAIA_HEALPIX_INDEX(HP_LEVEL, source_id)
        ig = np.floor((df["g"].values - G_LO) / DG).astype(int)
        ic = np.floor((df["g_rp"].values - C_LO) / DC).astype(int)
        ok = (ig >= 0) & (ig < N_G) & (ic >= 0) & (ic < N_C)
        pos = np.minimum(np.searchsorted(ids, sid), len(ids) - 1)
        in_t1 = ids[pos] == sid
        idx = (df["half"].values[ok], ipix[ok], ig[ok], ic[ok])
        np.add.at(n, idx, 1)
        np.add.at(k, idx, in_t1[ok].astype(np.float32))
    frac_half0 = n[0].sum() / n.sum()
    if not (0.49 < frac_half0 < 0.51):
        raise RuntimeError(f"half 0 holds {frac_half0:.3f} of sources; the random split is broken")
    np.savez_compressed(A23_COUNTS, n = n, k = k, g_edges = g_edges, c_edges = c_edges, hp_level = HP_LEVEL,
                        query = a23_parent_query("lo", "hi"), table1_rows = len(ids))
    print(f"A23 inclusion: {n.sum():.4g} XP + RV sources with giant colours, {k.sum() / n.sum():.3f} in Table 1", flush = True)
    return n, k

def pixel_zones():
    # sky zone of each healpixel centre for the abundance metallicity correction: index of the |b| band, plus
    # len(B_AB_EDGES) - 1 for inner-Galaxy pixels (|l| < L_INNER) in bands below 15 deg
    ra, dec = hp.pix2ang(2**HP_LEVEL, np.arange(N_PIX), nest = True, lonlat = True)
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    gal = SkyCoord(ra = ra * u.deg, dec = dec * u.deg).galactic
    absb, absl = np.abs(gal.b.deg), np.abs(gal.l.wrap_at(180 * u.deg).deg)
    band = np.clip(np.digitize(absb, B_AB_EDGES) - 1, 0, len(B_AB_EDGES) - 2)
    inner = (absl < L_INNER) & (absb < 15)
    return band + inner * (len(B_AB_EDGES) - 1)

N_ZONES = 2 * (len(B_AB_EDGES) - 1)

def abundance_star_table(table_path = AB_TABLE, seed = 0):
    # Per-star version of the abundance_counts parent sample (same rows, same seeded halves), with the metallicity
    # each star is placed at. Stars without AspGap values have no AspGap [M/H], so every star is placed by its A23
    # XGBoost [M/H], shifted onto the AspGap scale by the median AspGap - XGBoost offset in each [M/H] bin.
    df = pd.read_parquet(table_path, columns = ["ra", "dec", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag",
                                                "radial_velocity", "mh", "am", "mh_xgboost"])
    half = np.random.default_rng(seed).integers(0, 2, len(df))
    G, C = df["phot_g_mean_mag"].values, (df["phot_g_mean_mag"] - df["phot_rp_mean_mag"]).values
    parent = np.isfinite(df["radial_velocity"].values) & (df["phot_bp_mean_mag"].values < 16.5) & np.isfinite(G) & np.isfinite(C)
    ig = np.where(parent, np.floor((G - G_LO) / DG), -1).astype(int)
    ic = np.where(parent, np.floor((C - C_LO) / DC), -1).astype(int)
    ok = parent & (ig >= 0) & (ig < N_G) & (ic >= 0) & (ic < N_C) & np.isfinite(df["mh_xgboost"].values)

    mh, mh_x = df["mh"].values[ok], df["mh_xgboost"].values[ok]
    both = np.isfinite(mh)
    centres = 0.5 * (MH_AB_EDGES[1:] + MH_AB_EDGES[:-1])
    ib = np.digitize(mh_x[both], MH_AB_EDGES) - 1
    offset = np.array([np.median((mh - mh_x)[both][ib == j]) if np.sum(ib == j) > 100 else 0. for j in range(len(centres))])
    return dict(ipix = hp.ang2pix(2**HP_LEVEL, df["ra"].values[ok], df["dec"].values[ok], nest = True, lonlat = True),
                ig = ig[ok], ic = ic[ok], G = G[ok], half = half[ok],
                has_ab = np.isfinite(mh) & np.isfinite(df["am"].values[ok]),
                mh_place = mh_x + np.interp(mh_x, centres, offset), mh_offset = offset)

def abundance_rho(stars, sf_ab, use = None, zones = None):
    # rho[M, G range, zone] = (observed + RHO_PSEUDO) / (predicted + RHO_PSEUDO) abundance counts, where predicted
    # sums S_ab over the stars in the cell; then rescaled so each (G range, zone) keeps its predicted total, so only
    # the split across [M/H] changes and the validated (pixel, G, G-RP) structure is untouched.
    use = np.ones(len(stars["ipix"]), bool) if use is None else use
    zones = pixel_zones() if zones is None else zones
    pred = sf_ab[stars["ipix"], stars["ig"], stars["ic"]][use]
    shape = (len(MH_AB_EDGES) - 1, len(G_AB_EDGES) - 1, N_ZONES)
    cell = np.ravel_multi_index([np.clip(np.digitize(stars["mh_place"][use], MH_AB_EDGES) - 1, 0, shape[0] - 1),
                                 np.clip(np.digitize(stars["G"][use], G_AB_EDGES) - 1, 0, shape[1] - 1),
                                 zones[stars["ipix"][use]]], shape)
    K = np.bincount(cell, stars["has_ab"][use].astype(float), np.prod(shape)).reshape(shape)
    P = np.bincount(cell, pred, np.prod(shape)).reshape(shape)
    rho = (K + RHO_PSEUDO) / (P + RHO_PSEUDO)
    # (G range, zone) cells with no stars at all keep rho = 1 (no information, no correction)
    P_tot, rhoP_tot = P.sum(axis = 0, keepdims = True), (rho * P).sum(axis = 0, keepdims = True)
    rho *= np.where(P_tot > 0, P_tot / np.maximum(rhoP_tot, 1e-30), 1.)
    return rho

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

def build_sf(table_path = AB_TABLE):
    n, k = load_counts()
    n_ab, k_ab = load_abundance_counts()
    n_a23, k_a23 = a23_counts()
    sf_xprv, sf_ab, sf_a23 = build_factors(n.sum(axis = 0), k.sum(axis = 0), n_ab.sum(axis = 0), k_ab.sum(axis = 0),
                                           n_a23.sum(axis = 0), k_a23.sum(axis = 0))
    sf = sf_xprv * sf_a23 * sf_ab
    stars = abundance_star_table(table_path)
    zones = pixel_zones()
    ab_rho = abundance_rho(stars, sf_ab, zones = zones)
    print("abundance completeness vs [M/H]: AspGap - XGBoost offsets per bin", np.round(stars["mh_offset"], 3),
          "; rho range", np.round(ab_rho.min(), 3), "-", np.round(ab_rho.max(), 3))
    plx_logsig, plx_q = plx_sigma_model(load_plx_counts().sum(axis = 0))
    print("parallax errors: residual quantiles (dex), range over sky zones, per G range:",
          [(round(float(q.min()), 3), round(float(q.max()), 3)) for q in plx_q])
    np.savez_compressed(SF_FILE, sf = sf.astype(np.float32), sf_xprv = sf_xprv.astype(np.float32), sf_ab = sf_ab.astype(np.float32),
                        sf_a23 = sf_a23.astype(np.float32), n_a23 = n_a23.sum(axis = 0), k_a23 = k_a23.sum(axis = 0),
                        sigma_g_a23 = SIGMA_G_A23, sigma_c_a23 = SIGMA_C_A23, alpha_a23 = ALPHA_A23,
                        ab_rho = ab_rho, mh_ab_edges = MH_AB_EDGES, g_ab_edges = G_AB_EDGES, pix_zone = zones.astype(np.int16),
                        mh_offset = stars["mh_offset"],
                        plx_logsig = plx_logsig, plx_q = plx_q, plx_g_ranges = PLX_G_RANGES,
                        n = n.sum(axis = 0), k = k.sum(axis = 0), n_ab = n_ab.sum(axis = 0), k_ab = k_ab.sum(axis = 0),
                        g_edges = g_edges, c_edges = c_edges, hp_level = HP_LEVEL, nest = True, frame = "icrs",
                        sigma_plateau = SIGMA_PLATEAU, sigma_tail = SIGMA_TAIL, alpha = ALPHA, g_switch = G_SWITCH,
                        blend = BLEND, p_reject = P_REJECT,
                        sigma_g_ab = SIGMA_G_AB, sigma_c_ab = SIGMA_C_AB, alpha_ab = ALPHA_AB, selection = SELECTION)

    print(f"saved {SF_FILE}: {N_PIX} pixels x {N_G} G bins x {N_C} G-RP bins; Gaia: {n.sum():.4g} sources, "
          f"{k.sum():.4g} with XP and RV; A23 inclusion {k_a23.sum() / n_a23.sum():.3f}; "
          f"A23: {n_ab.sum():.4g} giants, {k_ab.sum():.4g} with abundances")

#####################################
###### 3. LOOKUP ####################
#####################################

def load_sf(path = SF_FILE, factors = False):
    # factors = True also loads the factors (sf_xprv, sf_a23, sf_ab) and the counts, for diagnostics
    f = np.load(path)
    keys = ["sf", "g_edges", "c_edges"] + (["sf_xprv", "sf_ab", "n", "k", "n_ab", "k_ab"] if factors else [])
    sf = {key: f[key] for key in keys}
    # [M/H] correction of the abundance factor, parallax-error model, A23 factor (maps built before these lack them)
    if "sf_a23" in f.files:
        sf["sf_a23_included"] = True                  # sf = sf_xprv * sf_a23 * sf_ab
    for key in ["ab_rho", "mh_ab_edges", "g_ab_edges", "pix_zone", "plx_logsig", "plx_q", "plx_g_ranges"] + \
               (["sf_a23", "n_a23", "k_a23"] if factors else []):
        if key in f.files:
            sf[key] = f[key]
    sf["nside"] = 2**int(f["hp_level"])
    if not (bool(f["nest"]) and str(f["frame"]) == "icrs"):
        raise ValueError(f"{path}: expected a nested ICRS healpix map")
    return sf

def require_keys(sf, keys, what):
    # a map built by an older version of build_sf lacks some arrays: say so instead of failing deep inside the model
    missing = [key for key in keys if key not in sf]
    if missing:
        raise KeyError(f"selection-function map has no {missing} (needed for {what}); it was built by an older "
                       f"version of sf_utils: rerun `python sf_utils.py build`")

def sf_pixels(sf, l, b):
    # Galactic (l, b) in deg -> nested ICRS healpix index of the map (GAIA_HEALPIX_INDEX convention)
    icrs = SkyCoord(l = np.atleast_1d(l) * u.deg, b = np.atleast_1d(b) * u.deg, frame = "galactic").icrs
    return hp.ang2pix(sf["nside"], icrs.ra.deg, icrs.dec.deg, nest = True, lonlat = True)

def sf_lookup(sf, l, b, G, G_RP, ipix = None, key = "sf", mh = None, mh_width = MH_MODEL_WIDTH):
    # Selection probability at sky position (l, b) for a star with apparent G and G - RP (extinction included).
    # Nearest healpixel; bilinear interpolation between bin centres in (G, G - RP). ipix (from sf_pixels) can be
    # passed to skip the coordinate transform. key = "sf_xprv" / "sf_a23" / "sf_ab" looks up one factor
    # (load_sf(factors = True)). If mh (centre of the [M/H] bin being modelled, of width mh_width) is given, the
    # abundance factor's metallicity dependence is applied, averaged over the bin.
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
    # G < 16 and BP < 16.5, keep it inside anyway); colours are clamped, since giant colours lie inside the grid
    bad = ~(np.isfinite(G) & np.isfinite(G_RP)) | (G < sf["g_edges"][0]) | (G > sf["g_edges"][-1])
    out[bad] = 0
    if mh is not None and key in ("sf", "sf_ab"):
        require_keys(sf, ["ab_rho", "mh_ab_edges", "g_ab_edges", "pix_zone"], "the [M/H] correction of the abundance factor")
        out = out * ab_rho_factor(sf, ipix, G, mh, width = mh_width)
    return out

# Gaia parallax-uncertainty inflation for isolated sources with RUWE < 1.4 and Lindegren-corrected parallaxes,
# true / reported sigma (El-Badry, Rix & Heintz 2021, MNRAS 506, 2269, Eq. 16; valid for 7 < G < 21).
# Set PLX_INFLATE = False for the f = 1 systematic.
PLX_INFLATE = True
def plx_inflation(G):
    G = np.clip(G, 7, 21)
    return 0.21 * np.exp(-(G - 12.65)**2 / 0.90**2) + 1.141 + 0.0040 * G - 0.00062 * G**2

def plx_pass_prob(sf, ipix, G, plx_true):
    # P(catalogue parallax / catalogue parallax_error > 4) for a star of true parallax plx_true [mas] at healpixel ipix
    # with apparent G. The catalogue error is the measured median for (pixel, G) times the star-to-star scatter,
    # integrated over its quantiles; the catalogue parallax scatters about the truth by f(G) x that error. No
    # zero-point term: the sample's parallaxes are already zero-point corrected (A23).
    G = np.atleast_1d(G).astype(float)
    n_g = sf["plx_logsig"].shape[1]
    ig = np.clip(np.floor((G - sf["g_edges"][0]) / (sf["g_edges"][1] - sf["g_edges"][0])).astype(int), 0, n_g - 1)
    r = np.clip(np.digitize(G, sf["plx_g_ranges"]) - 1, 0, len(sf["plx_g_ranges"]) - 2)
    sig = 10**(sf["plx_logsig"][ipix, ig][:, None] + sf["plx_q"][r, sf["pix_zone"][ipix]])  # (n, n_quantiles), mas
    f = plx_inflation(G)[:, None] if PLX_INFLATE else 1.
    return ndtr((np.atleast_1d(plx_true)[:, None] - 4 * sig) / (f * sig)).mean(axis = 1)

def ab_rho_factor(sf, ipix, G, mh, width = 0.):
    # metallicity correction of the abundance factor, rho([M/H] | G range, sky zone of the pixel): nearest cell in G
    # and zone; in [M/H] piecewise constant in the cells it was measured in (as validated), averaged over
    # [mh - width/2, mh + width/2]. width = 0 for individual stars; the model passes its bin width, so its bins centred
    # on -0.25 and +0.25, which straddle rho edges, get the overlap-weighted mean of the two cells instead of whichever
    # cell floating-point rounding picks. Beyond the outer edges the outer cells apply.
    def cell(x, edges):
        return np.clip(np.digitize(x, edges) - 1, 0, len(edges) - 2)
    edges, rho = sf["mh_ab_edges"], sf["ab_rho"]
    ig, iz = cell(G, sf["g_ab_edges"]), sf["pix_zone"][ipix]
    mh = np.broadcast_to(mh, np.shape(G)).astype(float)
    point = rho[cell(mh, edges), ig, iz]
    if width <= 0:
        return point
    lo = np.clip(mh - width / 2, edges[0], edges[-1])
    hi = np.clip(mh + width / 2, edges[0], edges[-1])
    out = np.zeros(np.shape(G))
    for j in range(len(edges) - 1):
        out += np.clip(np.minimum(hi, edges[j + 1]) - np.maximum(lo, edges[j]), 0, None) * rho[j, ig, iz]
    span = hi - lo
    return np.where(span > 0, out / np.where(span > 0, span, 1), point)

#####################################
###### 4. MODEL SIDE ################
#####################################

def pre_cuts(G_abs, BP_abs, dm, Teff, logg, W1_abs, BP_lim = 16.5):
    # sample cuts that extinction can only make stricter: evaluated without extinction, so that the extinction (and
    # everything after it) is only computed for stars that can pass
    return (((G_abs + dm) < 16) &
            ((BP_abs + dm) < BP_lim) &
            (Teff < 5200) &
            (logg < 3.5) &
            (W1_abs > -0.3 - 0.006 * (5500 - Teff)) &
            (W1_abs > -0.01 * (5300 - Teff)))

# deterministic sample cuts on observed (reddened) magnitudes, as in 2-format-data.py. The parallax / error > 4 cut is
# not deterministic for a model star: it is applied as a probability in selection_function (plx_pass_prob).
def sample_cuts(dist_kpc, G_obs, BP_obs, logg, Teff, W1_obs, W1_abs, W2_obs, BP_lim = 16.5):
    sel_mask = ((G_obs < 16) &
                (BP_obs < BP_lim) &
                (Teff < 5200) &
                (logg < 3.5) &
                (W1_abs > -0.3 - 0.006 * (5500 - Teff)) &
                (W1_abs > -0.01 * (5300 - Teff)) &
                (G_obs - W2_obs < 0.2 + 0.77 * (BP_obs - W1_obs)))

    return sel_mask

def metal_poor_veto(mh, circ, BP_obs):
    # V: problematic stars, metal-poor near-circular faint stars are removed from the model (and the data)
    if np.mean(mh) <= -1:
        return ~((circ > 0.98) & (BP_obs > 14.5))
    return np.ones(len(BP_obs), dtype = bool)

def selection_function(X_EEP_weight, iso, sf, ext_func, return_ext = False, E = np.array([]), mh_bin = None):
    # P(selected) = C x S x V for every row of X_EEP_weight (columns l, b, dist_kpc, circularity, EEP, weight and,
    # optionally, the healpixel of the map from sf_pixels). ext_func(l, b, dist, mh, Teff, logg, E = E) returns the
    # extinctions A_G, A_BP, A_RP, A_W1, A_W2 (angles_utils.find_ext); E is the dust reddening per row, if known.
    # mh_bin: [M/H] bin of the population being modelled, for the [M/H] dependence of the abundance factor (None: off).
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

    # healpixel of the map: column 6 from angles_utils.get_pos_eep, or computed here
    ipix = np.zeros(len(l), dtype = int)
    if X_EEP_weight.shape[1] > 6:
        ipix = X_EEP_weight[:, 6].astype(int)
    elif pre_sf.any():
        ipix[pre_sf] = sf_pixels(sf, l[pre_sf], b[pre_sf])

    # rows failing the pre-cuts cannot be selected; the veto uses the mean [Fe/H] of all rows, as before
    out = np.zeros(len(l))
    out[pre_sf] = selection_rows(sf, ipix[pre_sf], dist_kpc[pre_sf], dm[pre_sf], circ[pre_sf], G_abs[pre_sf], BP_abs[pre_sf],
                                 RP_abs[pre_sf], W1_abs[pre_sf], W2_abs[pre_sf], Teff[pre_sf], logg[pre_sf],
                                 (A_G[pre_sf], A_BP[pre_sf], A_RP[pre_sf], A_W1[pre_sf], A_W2[pre_sf]),
                                 mh_pop = np.mean(mh), mh_bin = mh_bin)

    if return_ext:
        return out, [A_G, A_BP, A_RP, A_W1, A_W2]
    else:
        return out

def selection_rows(sf, ipix, dist_kpc, dm, circ, G_abs, BP_abs, RP_abs, W1_abs, W2_abs, Teff, logg, A, mh_pop, mh_bin = None):
    # P(selected) = C x S x V for model stars that passed pre_cuts, one row per (position, isochrone point): ipix is the
    # healpixel of the map (sf_pixels), dm the distance modulus, *_abs, Teff and logg the isochrone values, and
    # A = (A_G, A_BP, A_RP, A_W1, A_W2) the extinctions. mh_pop: mean [Fe/H] of the population, which decides whether
    # the metal-poor veto applies. Used by selection_function and by the fast path in angles_utils.model_J_sf, so the
    # two cannot drift apart.
    require_keys(sf, ["plx_logsig", "plx_q", "plx_g_ranges", "pix_zone", "sf_a23_included"],
                 "the parallax cut and the A23 (CatWISE) factor")
    A_G, A_BP, A_RP, A_W1, A_W2 = A

    # adjust mags for distance + extinction
    G_obs  = G_abs + dm + A_G
    BP_obs = BP_abs + dm + A_BP
    RP_obs = RP_abs + dm + A_RP
    W1_obs = W1_abs + dm + A_W1
    W2_obs = W2_abs + dm + A_W2

    # C: deterministic cuts x P(parallax / error > 4), the latter only where the cuts pass; S: measured map at the
    # reddened (G, G - RP), only where C > 1e-6
    sf1 = np.zeros(len(G_obs))
    cut = np.nonzero(sample_cuts(dist_kpc, G_obs, BP_obs, logg, Teff, W1_obs, W1_abs, W2_obs))[0]
    sf1[cut] = plx_pass_prob(sf, ipix[cut], G_obs[cut], 1 / dist_kpc[cut])
    sel = np.nonzero(sf1 > 1e-6)[0]
    sf2 = np.zeros(len(G_obs))
    sf2[sel] = sf_lookup(sf, None, None, G_obs[sel], G_obs[sel] - RP_obs[sel], ipix = ipix[sel], mh = mh_bin)

    # V: problematic stars
    sf2 *= metal_poor_veto(np.full(1, mh_pop), circ, BP_obs)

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
# out-of-sample (Gaia halves: MOD(random_index, 2); A23 table halves: seeded random split):
#   1. smoothing choice: held-out binomial log-likelihood over a grid of settings per factor (GRIDS),
#      among settings whose held-out pulls show no coherent per-pixel bias (std < 1.15 in every region) and, for
#      the XP+RV factor, whose bias at a known sharp RVS cutoff (injection) is below 5%
#   2. calibration: predicted vs observed selected fraction, per Galactic region, per factor
#   3. pulls: normalised residuals of held-out counts, per region and on the sky, per factor
#   4. injection (XP+RV factor): recover a known selection function (smooth, and one with a sharp G-dependent
#      edge) from binomial draws with the real source counts. The sharp-edge truth is the stringent test; the
#      smooth truth is built with the smoother itself and so is optimistic.
#   5. real stars: S evaluated at every star of the sample (all have XP, RV and abundances), compared with the
#      previous BP-only selection function. This is in-sample (those stars are counted in k) and is a sanity
#      check that S never calls an observed star unobservable, not a calibration test.
#   6. abundance factor vs metallicity: held-out observed / predicted abundance completeness per [M/H] bin and
#      region, without and with the metallicity correction rho
#   7. parallax cut: (a) the catalogue parallax_error model on held-out data (median offset and quantile coverage
#      per region and G range); (b) edge density: with each sample star's distance as truth, the predicted ratio of
#      stars at parallax/error 4-5 to 5-6 per Galactocentric radius, against the observed ratio, for the new
#      probabilistic cut and the old hard step; (c) impact: P(pass) of the new cut over the old step at orbit-like
#      positions along each star's line of sight (0.7-1.3 x its distance), per radius
#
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
        if len(df) >= ROW_CAP:
            raise RuntimeError(f"old BP map, chunk {chunk}: result hit the archive row cap")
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

# ---------------------------------------------------------------- 6. abundance factor vs metallicity
def abundance_metallicity(table_path, choice_ab, seed = 0, plot_dir = VALIDATION_DIR):
    import matplotlib.pyplot as plt
    # build S_ab and rho from half A (stars and counts), test on the stars of half B
    stars = abundance_star_table(table_path, seed)
    n_ab, k_ab = load_abundance_counts()
    sf_ab_a = smooth(n_ab[0], k_ab[0], choice_ab, "ab")
    zones = pixel_zones()
    rho_a = abundance_rho(stars, sf_ab_a, use = stars["half"] == 0, zones = zones)
    b = stars["half"] == 1
    pred0 = sf_ab_a[stars["ipix"], stars["ig"], stars["ic"]][b]
    sf = {"ab_rho": rho_a, "mh_ab_edges": MH_AB_EDGES, "g_ab_edges": G_AB_EDGES, "pix_zone": zones}
    pred1 = pred0 * ab_rho_factor(sf, stars["ipix"][b], stars["G"][b], stars["mh_place"][b])
    obs = stars["has_ab"][b].astype(float)
    im = np.clip(np.digitize(stars["mh_place"][b], MH_AB_EDGES) - 1, 0, len(MH_AB_EDGES) - 2)
    mh_mid = 0.5 * (MH_AB_EDGES[1:] + MH_AB_EDGES[:-1])
    pix_region = {name: pm[stars["ipix"][b]] for name, pm in REGIONS.items()}
    fig, axes = plt.subplots(1, len(REGIONS), figsize = (3.3 * len(REGIONS), 3.4), sharey = True)
    worst = {"before": 0., "after": 0.}
    for ax, (name, pm) in zip(axes, pix_region.items()):
        for pred, lab, col, key in [(pred0, "position, G, G-RP only", "C3", "before"), (pred1, "with [M/H] correction", "C0", "after")]:
            r, e = [], []
            for j in range(len(mh_mid)):
                m = pm & (im == j)
                if pred[m].sum() > 200:
                    r.append(obs[m].sum() / pred[m].sum()); e.append(np.sqrt(obs[m].sum()) / pred[m].sum())
                    worst[key] = max(worst[key], abs(r[-1] - 1))
                else:
                    r.append(np.nan); e.append(np.nan)
            ax.errorbar(mh_mid, r, e, fmt = "o-", ms = 4, color = col, label = lab)
        ax.axhline(1, color = "0.6", lw = 1); ax.axhspan(0.98, 1.02, color = "0.9", zorder = 0)
        ax.set(title = name, xlabel = "[M/H] (XGBoost, on the AspGap scale)")
    axes[0].set_ylabel("held-out observed / predicted\nabundance completeness"); axes[0].legend(fontsize = 8, frameon = False)
    fig.suptitle("Abundance factor vs metallicity: built from half A, tested on half B (grey band = +-2%)")
    plt.savefig(f"{plot_dir}/9_abundance_metallicity.png", dpi = 150, bbox_inches = "tight")
    plt.close()
    return dict(max_abs_dev_before = round(worst["before"], 3), max_abs_dev_after = round(worst["after"], 3),
                mh_offset = np.round(stars["mh_offset"], 3).tolist())

# ---------------------------------------------------------------- 7. parallax cut
def old_plx_err(G):
    # the pre-launch performance model the old hard step used (angles_utils.G_to_plxerr before this change)
    z = np.maximum(10**(0.4 * (12 - 15)), 10**(0.4 * (G - 15)))
    return 1e-3 * np.sqrt(40 + 800 * z + 30 * z**2)

def parallax_checks(table_path, seed = 0, n_sub = 2_000_000, plot_dir = VALIDATION_DIR):
    import matplotlib.pyplot as plt
    out = {}
    # (a) error model, built from half A, tested on half B
    h = load_plx_counts()
    zones = pixel_zones()
    logsig_a, q_a = plx_sigma_model(h[0], zones)
    ls_mid = LS_LO + DLS * (np.arange(N_LS) + 0.5)
    rg = np.clip(np.digitize(g_mid, PLX_G_RANGES) - 1, 0, len(PLX_G_RANGES) - 2)
    resid = ls_mid[None, None, :] - logsig_a[..., None]                       # (N_PIX, N_G, N_LS)
    cover = {}
    for name, pm in REGIONS.items():
        for r in range(len(PLX_G_RANGES) - 1):
            w = h[1][pm][:, rg == r, :]; x = resid[pm][:, rg == r, :]
            tot = w.sum()
            if tot < 1000:
                continue
            med = np.interp(0.5, np.cumsum(w.ravel()[np.argsort(x.ravel())]) / tot, np.sort(x.ravel()))
            # fraction of half-B stars below each pixel's quantile, interpolating within the 0.02 dex bins
            qz = q_a[r, zones[pm]]                                            # (pixels in region, n_quantiles)
            frac = [(w * np.clip((qz[:, k, None, None] - (x - DLS / 2)) / DLS, 0, 1)).sum() / tot
                    for k in range(len(PLX_QUANTILES))]
            cover[(name, r)] = (10**med - 1, frac)
    out["sigma_median_offset_max"] = round(max(abs(v[0]) for v in cover.values()), 3)
    out["sigma_quantile_coverage_maxdev"] = round(max(max(abs(np.array(v[1]) - PLX_QUANTILES)) for v in cover.values()), 3)

    # sample stars: RV, BP < 16.5, abundances, [M/H] in range; distance as truth
    df = pd.read_parquet(table_path, columns = ["l", "b", "ra", "dec", "parallax", "parallax_error", "phot_g_mean_mag", "phot_bp_mean_mag",
                                                "radial_velocity", "mh", "am", "d_kpc"])
    df = df[np.isfinite(df.radial_velocity) & (df.phot_bp_mean_mag < 16.5) & np.isfinite(df.mh) & np.isfinite(df.am)
            & (df.mh > -2) & (df.mh < 0.5) & np.isfinite(df.d_kpc) & (df.d_kpc > 0)]
    if len(df) > n_sub:
        df = df.sample(n_sub, random_state = seed)
    sf = load_sf(SF_FILE)
    ipix = hp.ang2pix(2**HP_LEVEL, df.ra.values, df.dec.values, nest = True, lonlat = True)
    lr, br, d, G = np.radians(df.l.values), np.radians(df.b.values), df.d_kpc.values, df.phot_g_mean_mag.values
    R = np.hypot(d * np.cos(br) * np.cos(lr) - 8.122, d * np.cos(br) * np.sin(lr))
    ratio_obs = df.parallax.values / df.parallax_error.values
    R_edges = np.array([0, 2, 4, 6, 8, 10, 12, 16])
    iR = np.digitize(R, R_edges) - 1
    inR = (iR >= 0) & (iR < len(R_edges) - 1)
    # (b) edge density: expected counts at catalogue ratio 4-5 and 5-6 given the true parallax 1/d
    def band_prob(plx, lo, hi):
        n_g = sf["plx_logsig"].shape[1]
        ig = np.clip(np.floor((G - G_LO) / DG).astype(int), 0, n_g - 1)
        r = np.clip(np.digitize(G, sf["plx_g_ranges"]) - 1, 0, len(sf["plx_g_ranges"]) - 2)
        sig = 10**(sf["plx_logsig"][ipix, ig][:, None] + sf["plx_q"][r, sf["pix_zone"][ipix]])
        f = plx_inflation(G)[:, None]
        from scipy.special import ndtr
        return (ndtr((hi * sig - plx[:, None]) / (f * sig)) - ndtr((lo * sig - plx[:, None]) / (f * sig))).mean(axis = 1)
    plx_true = 1 / d
    p45, p56 = band_prob(plx_true, 4, 5), band_prob(plx_true, 5, 6)
    r_old = plx_true / old_plx_err(G)
    rows = []
    for j in range(len(R_edges) - 1):
        m = iR == j
        obs = np.sum(m & (ratio_obs >= 4) & (ratio_obs < 5)) / max(np.sum(m & (ratio_obs >= 5) & (ratio_obs < 6)), 1)
        new = p45[m].sum() / max(p56[m].sum(), 1e-9)
        old = np.sum(m & (r_old >= 4) & (r_old < 5)) / max(np.sum(m & (r_old >= 5) & (r_old < 6)), 1)
        rows.append((R_edges[j], R_edges[j + 1], obs, new, old, m.sum()))
    out["edge_density"] = [(int(a), int(b), round(o, 2), round(nw, 2), round(od, 2)) for a, b, o, nw, od, n in rows]

    # (c) impact at orbit-like positions along each line of sight
    BPG = (df.phot_bp_mean_mag - df.phot_g_mean_mag).values
    num, den = np.zeros(len(R_edges) - 1), np.zeros(len(R_edges) - 1)
    for fd in np.linspace(-0.3, 0.3, 7):
        dd = d * (1 + fd); GG = G + 5 * np.log10(1 + fd)
        mag = (GG < 16) & (GG + BPG < 16.5)
        p_new = mag * plx_pass_prob(sf, ipix, GG, 1 / dd)
        p_old = mag * (1 / dd / old_plx_err(GG) > 4)
        num += np.bincount(iR[inR], p_new[inR], len(R_edges) - 1); den += np.bincount(iR[inR], p_old[inR], len(R_edges) - 1)
    out["P_new_over_P_old_by_R"] = [(int(R_edges[j]), int(R_edges[j + 1]), round(num[j] / max(den[j], 1e-9), 3)) for j in range(len(R_edges) - 1)]

    fig, ax = plt.subplots(1, 3, figsize = (16, 4.2))
    names = list(REGIONS)
    for k, (name, r) in enumerate(cover):
        ax[0].plot(PLX_QUANTILES, cover[(name, r)][1], "o-", ms = 3, color = f"C{names.index(name)}", alpha = 0.8,
                   label = name if r == 0 else None)
    ax[0].plot([0, 1], [0, 1], color = "0.5", lw = 1)
    ax[0].set(xlabel = "model quantile (half A)", ylabel = "fraction of half-B stars below it", title = "Catalogue parallax_error model: held-out coverage")
    ax[0].legend(fontsize = 7, frameon = False)
    xm = 0.5 * (R_edges[1:] + R_edges[:-1])
    ax[1].plot(xm, [r[2] for r in rows], "ko-", label = "observed")
    ax[1].plot(xm, [r[3] for r in rows], "o-", color = "C0", label = "new: probabilistic cut")
    ax[1].plot(xm, [r[4] for r in rows], "s--", color = "C3", label = "old: hard step, formula error")
    ax[1].set(xlabel = "Galactocentric R [kpc]", ylabel = "stars at parallax/error 4-5 / 5-6", title = "Edge density (distance as truth)")
    ax[1].legend(fontsize = 8, frameon = False)
    ax[2].plot(xm, num / np.maximum(den, 1e-9), "o-", color = "C0"); ax[2].axhline(1, color = "0.5", lw = 1)
    ax[2].set(xlabel = "Galactocentric R [kpc]", ylabel = "P(pass) new / old", title = "Impact at orbit-like positions (masses scale by old / new)")
    plt.tight_layout(); plt.savefig(f"{plot_dir}/10_parallax.png", dpi = 150); plt.close()
    return out

def run_validation(sample_path = "data/gaia_data/clean_table.parquet", table_path = AB_TABLE, plot_dir = VALIDATION_DIR):
    # all of section 5; prints the chosen smoothing and warns if it differs from the settings at the top of this file
    os.makedirs(plot_dir, exist_ok = True)
    n, k = load_counts()
    n_ab, k_ab = load_abundance_counts()
    n_a23, k_a23 = a23_counts()
    EMPTY.update(ab = k_ab.sum() / n_ab.sum(), a23 = k_a23.sum() / n_a23.sum())

    choice, gain = choose_smoothing(n, k, "xprv", check_edge = True, plot_dir = plot_dir)
    choice_ab, gain_ab = choose_smoothing(n_ab, k_ab, "ab", check_edge = False, plot_dir = plot_dir)
    choice_a23, gain_a23 = choose_smoothing(n_a23, k_a23, "a23", check_edge = False, check_low_s = True, plot_dir = plot_dir)
    configured = (dict(alpha = ALPHA, sigma_plateau = SIGMA_PLATEAU, sigma_tail = SIGMA_TAIL),
                  dict(alpha = ALPHA_AB, sigma_g = SIGMA_G_AB, sigma_c = SIGMA_C_AB),
                  dict(alpha = ALPHA_A23, sigma_g = SIGMA_G_A23, sigma_c = SIGMA_C_A23))
    print("chosen smoothing, XP+RV:", choice, f"(held-out gain {gain * 1e3:.2f}e-3 per source); configured:", configured[0])
    print("chosen smoothing, abundance:", choice_ab, f"(held-out gain {gain_ab * 1e3:.2f}e-3 per source); configured:", configured[1])
    print("chosen smoothing, A23 inclusion:", choice_a23, f"(held-out gain {gain_a23 * 1e3:.2f}e-3 per source); configured:", configured[2])
    if (choice, choice_ab, choice_a23) != configured:
        print("WARNING: held-out optimum differs from the settings at the top of sf_utils.py")

    print("calibration XP+RV:", calibration(n, k, choice, "xprv", plot_dir))
    print("calibration abundance:", calibration(n_ab, k_ab, choice_ab, "ab", plot_dir))
    print("calibration A23 inclusion:", calibration(n_a23, k_a23, choice_a23, "a23", plot_dir))
    print("pull std XP+RV:", pulls(n, k, choice, "xprv", plot_dir))
    print("pull std abundance:", pulls(n_ab, k_ab, choice_ab, "ab", plot_dir))
    print("pull std A23 inclusion:", pulls(n_a23, k_a23, choice_a23, "a23", plot_dir))
    print("injection:", injection(n, k, choice, plot_dir = plot_dir))
    sf_best = maps_and_curves(n, k, n_ab, k_ab, n_a23, k_a23, choice, choice_ab, choice_a23, plot_dir)
    print("real stars:", real_stars(sample_path, sf_best, plot_dir))
    print("abundance vs metallicity:", abundance_metallicity(table_path, choice_ab, plot_dir = plot_dir))
    print("parallax cut:", parallax_checks(table_path, plot_dir = plot_dir))
    return choice, choice_ab, choice_a23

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
        download_plx_counts()
        if not os.path.exists(A23_COUNTS): # a shared a23_counts.npz replaces the per-source download and Table 1
            download_a23_parent()
        build_sf()
    elif what == "validate":
        run_validation(*sys.argv[2:4])
    elif what == "diagnostics":
        run_diagnostics()
    else:
        raise SystemExit("usage: python sf_utils.py [build | validate [sample.parquet [combined_full_table.parquet]] | diagnostics]")
