# Build the selection function used by the model (angles_utils.get_xp_sf), the product of three measured factors:
#
#     S(pixel, G, G-RP) = S_xprv * S_a23 * S_ab
#     S_xprv = P(has_xp_continuous and radial_velocity is not null | Gaia source with G, G-RP, pixel)
#     S_a23  = P(in A23 Table 1, i.e. has a CatWISE counterpart | XP and RV, G, G-RP, pixel)
#     S_ab   = P(AspGap [M/H] and [alpha/M] both available | A23 Table 2 giant with RV and BP < 16.5, G, G-RP, pixel)
#
# Conditioning on G and G-RP (rather than BP alone) follows the RVS selection, which is set by G_RVS and therefore
# by both magnitude and colour (Castro-Ginard et al. 2023). S_a23 is the CatWISE crossmatch completeness that A23
# Table 1 (and hence the sample) requires; it is low in the crowded midplane and bulge. S_ab is the
# abundance-catalogue completeness: the sample requires finite [M/H] and [alpha/M] (2-format-data.py), which a few
# per cent of otherwise-selected giants lack, more in the plane and at faint G. S_ab also gets a metallicity
# correction rho([M/H] | G range, sky zone) (abundance_rho), applied in the model per metallicity bin. The file
# further holds the catalogue parallax-error model for the probabilistic parallax cut (plx_sigma_model). The
# deterministic sample cuts (BP < 16.5, Teff, logg, W1) are applied separately in angles_utils.gaia_sf, so they
# are NOT folded in here.
#
# Steps:
#   1. download binned Gaia counts (n sources, k with XP and RV) and parallax-error histograms from the archive,
#      and the XP + RV sources one per row (matched to A23 Table 1 locally), in sky chunks, cached to disk;
#      bin the A23 + AspGap table (n giants with RV and BP < 16.5, k with abundances) on the same grid
#   2. shrink sparse healpixels towards their parent pixel (hierarchical, nested), and smooth along G: for the
#      XP+RV factor with plateau smoothing plus a tested monotone fit through the RVS cutoff (xprv_factor), for
#      the abundance factor with a Gaussian kernel on k and n (smooth_sf), so that each factor stays well defined
#      and low-noise everywhere without blurring the cutoff
#   3. save S, the factors, the raw counts and all settings to data/selection_function/xp_rv_sf.npz
#
# The smoothing widths and shrinkage strengths were chosen by held-out likelihood on independent random halves
# (MOD(random_index, 2) for Gaia; a seeded random split for the A23 table); see 3-validate-selection-function.py,
# which also produces the validation figures.

import os
import time
import numpy as np
import pandas as pd
import healpy as hp
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.stats import chi2

OUT_DIR    = "data/selection_function"
COUNTS_DIR = f"{OUT_DIR}/counts"
SF_FILE    = f"{OUT_DIR}/xp_rv_sf.npz"
AB_TABLE   = "data/gaia_data/combined_full_table.parquet" # A23 Table 2 + AspGap, written by 2-format-data.py
AB_COUNTS  = f"{OUT_DIR}/abundance_counts.npz"
A23_TABLE1 = "data/gaia_data/table_1_catwise.fits.gz"    # A23 Table 1 (all XP sources with CatWISE photometry, Zenodo)
A23_IDS    = f"{OUT_DIR}/a23_table1_ids.npy"            # its source_ids, sorted (cached; Table 1 is read only once)
A23_PARENT_DIR = f"{OUT_DIR}/a23_parent"                 # XP + RV giants-colour sources, one row each
A23_COUNTS = f"{OUT_DIR}/a23_counts.npz"

HP_LEVEL    = 4                  # healpix level of the map (nside = 16), nested ordering, ICRS (as GAIA_HEALPIX_INDEX)
CHUNK_LEVEL = 2                  # download in 192 sky chunks (level-2 pixels) to keep each archive job small
G_LO, G_HI, DG = 6.0, 16.5, 0.1  # G magnitude grid
C_LO, C_HI, DC = -0.5, 4.0, 0.1  # G - RP colour grid

# Smoothing settings, chosen by 3-validate-selection-function.py (best held-out likelihood among settings with
# held-out pull std < 1.15 in every Galactic region and, for XP+RV, < 5% bias at a sharp cutoff). Rerun the
# validation if the grid or these settings change.
#
# XP+RV factor (xprv_factor): S has a plateau at bright G and then the RVS cutoff, which is sharper than one 0.1 mag
# bin, so it cannot be smoothed with a kernel along G without bias. Instead: Gaussian smoothing along G on the plateau
# (G < G_SWITCH), a non-increasing (isotonic) fit along G from G_SWITCH - BLEND onwards, kept only where a likelihood
# ratio test does not reject monotonicity, an optional light smoothing of that monotone fit, and a linear blend of
# the two over G_SWITCH +- BLEND. All on top of the hierarchical sky shrinkage (ALPHA pseudo-counts).
SIGMA_PLATEAU = 2     # bins of 0.1 mag
SIGMA_TAIL    = 0.5   # bins of 0.1 mag, applied after the monotone fit
ALPHA         = 3
G_SWITCH      = 12.0  # mag; the RVS cutoff starts at G ~ 13-14.5 for giants, earlier in crowded fields
BLEND         = 0.5   # mag
P_REJECT      = 0.01  # monotone fit not used for a (pixel, colour) sequence rejected at this p-value
# abundance-completeness factor: plain smoothing (it has no sharp edges)
SIGMA_G_AB = 2
SIGMA_C_AB = 0
ALPHA_AB   = 3

# A23-inclusion (CatWISE) factor, same smoother as the abundance factor; chosen by 3-validate-selection-function.py
SIGMA_G_A23 = 2
SIGMA_C_A23 = 0
ALPHA_A23   = 3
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

SELECTION = "has_xp_continuous AND radial_velocity IS NOT NULL"

N_PIX = 12 * 4**HP_LEVEL
N_G   = int(round((G_HI - G_LO) / DG))
N_C   = int(round((C_HI - C_LO) / DC))
g_edges = G_LO + DG * np.arange(N_G + 1)
c_edges = C_LO + DC * np.arange(N_C + 1)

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
PLX_QUANTILES = np.array([0.1, 0.3, 0.5, 0.7, 0.9])     # equal-weight quadrature of the scatter about the sky median,
                                                        # per G range and sky zone (pixel_zones)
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
    g_mid = 0.5 * (g_edges[1:] + g_edges[:-1])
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
    print("parallax errors: residual quantiles (dex) per G range", np.round(plx_q, 3))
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

if __name__ == "__main__":
    download_counts()
    download_plx_counts()
    if not os.path.exists(A23_COUNTS): # a shared a23_counts.npz replaces the per-source download and Table 1
        download_a23_parent()
    build_sf()
