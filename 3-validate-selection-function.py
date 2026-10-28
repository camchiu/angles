# Validate the selection function from 3-format-selection-function.py and choose its smoothing.
#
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
# Note: the smoothing is tuned on half-size counts and then applied to the full counts, so the final map is
# very slightly over-smoothed; the calibration and pull tests share the tuning split.
#
#   6. abundance factor vs metallicity: held-out observed / predicted abundance completeness per [M/H] bin and
#      region, without and with the metallicity correction rho
#   7. parallax cut: (a) the catalogue parallax_error model on held-out data (median offset and quantile coverage
#      per region and G range); (b) edge density: with each sample star's distance as truth, the predicted ratio of
#      stars at parallax/error 4-5 to 5-6 per Galactocentric radius, against the observed ratio, for the new
#      probabilistic cut and the old hard step; (c) impact: P(pass) of the new cut over the old step at orbit-like
#      positions along each star's line of sight (0.7-1.3 x its distance), per radius
#
# Usage: python 3-validate-selection-function.py [sample.parquet] [combined_full_table.parquet]
#   sample.parquet needs columns l, b, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag
#   (default: data/gaia_data/clean_table.parquet). Figures go to plots/sf_validation/.
#   The comparison with the previous BP-only selection function runs ~192 Gaia archive jobs (cached).

import os
import sys
import importlib.util
import numpy as np
import pandas as pd
import healpy as hp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.interpolate import make_smoothing_spline

CODE_DIR = os.path.dirname(os.path.abspath(__file__)) # repo code; data/ and plots/ are relative to the working directory
sys.path.insert(0, CODE_DIR)
import sf_utils

spec = importlib.util.spec_from_file_location("fsf", os.path.join(CODE_DIR, "3-format-selection-function.py"))
fsf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fsf)

PLOT_DIR = "plots/sf_validation"
os.makedirs(PLOT_DIR, exist_ok = True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

g_mid = 0.5 * (fsf.g_edges[1:] + fsf.g_edges[:-1])
c_mid = 0.5 * (fsf.c_edges[1:] + fsf.c_edges[:-1])

# tests are scored where the model actually queries the map: G < 16 (model cut) and giant colours incl. reddening
DOMAIN = (g_mid[:, None] < 16) & (c_mid[None, :] > 0.3) & (c_mid[None, :] < 3.0)

FACTORS = {"xprv": "XP + RV factor (Gaia archive)", "ab": "abundance factor (A23 + AspGap)",
           "a23": "A23 inclusion factor (CatWISE match)"}

# Galactic regions, assigned by healpixel centre
nside = 2**fsf.HP_LEVEL
ra, dec = hp.pix2ang(nside, np.arange(fsf.N_PIX), nest = True, lonlat = True)
gal = SkyCoord(ra = ra * u.deg, dec = dec * u.deg).galactic
pix_l, pix_b = gal.l.wrap_at(180 * u.deg).deg, gal.b.deg
REGIONS = {"high latitude |b|>30": np.abs(pix_b) > 30,
           "intermediate 10<|b|<30": (np.abs(pix_b) > 10) & (np.abs(pix_b) <= 30),
           "outer disk |b|<10, |l|>30": (np.abs(pix_b) <= 10) & (np.abs(pix_l) > 30),
           "inner Galaxy |b|<10, |l|<30": (np.abs(pix_b) <= 10) & (np.abs(pix_l) <= 30),
           "midplane |b|<3": np.abs(pix_b) < 3}

def loglike(sf, n, k, mask):
    p = np.clip(sf, 1e-6, 1 - 1e-6)
    ll = k * np.log(p) + (n - k) * np.log(1 - p)
    return ll[:, mask].sum()

EMPTY = {} # global abundance completeness and A23 inclusion ("ab", "a23"), set from the counts in __main__

# smoothing grids searched per factor; axes are (panel, rows, columns) of the choice figure
GRIDS = {"xprv": [("alpha", [1, 3, 10]), ("sigma_plateau", [0, 1, 2, 3]), ("sigma_tail", [0, 0.5, 1])],
         "ab":   [("alpha", [1, 3, 10, 30, 100]), ("sigma_g", [0, 0.5, 1, 1.5, 2, 3, 4, 6]), ("sigma_c", [0, 0.5, 1, 2, 3])],
         "a23":  [("alpha", [1, 3, 10, 30]), ("sigma_g", [0, 1, 2, 3, 4]), ("sigma_c", [0, 0.5, 1, 2])]}
LABELS = {"alpha": r"$\alpha$", "sigma_plateau": r"$\sigma_{G}$ on the plateau [bins]", "sigma_tail": r"$\sigma_{G}$ after the monotone fit [bins]",
          "sigma_g": r"$\sigma_G$ [bins of 0.1 mag]", "sigma_c": r"$\sigma_{G-RP}$ [bins of 0.1 mag]"}

def smooth(n, k, choice, tag):
    # build one factor with the given settings, exactly as 3-format-selection-function.py does
    if tag == "xprv":
        return fsf.xprv_factor(n, k, choice["sigma_plateau"], choice["sigma_tail"], choice["alpha"])
    return fsf.smooth_sf(n, k, choice["sigma_g"], choice["sigma_c"], choice["alpha"], empty = EMPTY[tag])

# ---------------------------------------------------------------- 1. smoothing choice by held-out likelihood
LOW_S = (0.02, 0.3)    # where 1/S mass weights are large (shown in the calibration zoom)
EDGE_BIAS_TOL = 0.05   # allowed mean relative bias of S at the RVS cutoff (true S 0.05-0.5), from the injection test
PULL_TOL = 1.15        # allowed held-out pull std in every Galactic region (1 = pure binomial noise)

def sharp_edge_truth(n, k, seed = 3):
    # Known selection function with a sharp (0.05 mag) G cutoff whose position varies from pixel to pixel by
    # N(0, 0.15 mag), mimicking the scanning-law variation of the RVS limit; plateau and mean cutoff from the data.
    n_all, k_all = n.sum(axis = 0), k.sum(axis = 0)
    p_sky = (k_all.sum(axis = 0) + 1) / (n_all.sum(axis = 0) + 2)
    m50 = np.array([g_mid[np.argmin(np.abs(p_sky[:, jj] - 0.5 * p_sky[:60, jj].max()))] for jj in range(fsf.N_C)])
    bright = (g_mid < 12)[None, :, None] * DOMAIN[None]
    plateau = np.clip((k_all * bright).sum(axis = (1, 2)) / np.maximum((n_all * bright).sum(axis = (1, 2)), 1), 0.05, 1)
    shift = np.random.default_rng(seed).normal(0, 0.15, fsf.N_PIX)
    return plateau[:, None, None] / (1 + np.exp((g_mid[None, :, None] - m50[None, None, :] - shift[:, None, None]) / 0.05))

def edge_bias(sf_rec, truth, n):
    # source-weighted mean relative bias where the true S is on the cutoff (0.05-0.5)
    m = DOMAIN[None] & (n > 0) & (truth > 0.05) & (truth < 0.5)
    return np.average((sf_rec / truth - 1)[m], weights = n[m])

def choose_smoothing(n, k, tag, check_edge):
    # Maximise the two-fold held-out likelihood, among settings with no coherent per-pixel bias (held-out pull std
    # below PULL_TOL in every region) and, for the XP+RV factor (check_edge), bias below EDGE_BIAS_TOL at a known
    # sharp cutoff. Likelihood alone favours smoothing along G and strong sky shrinkage, which lower noise in
    # well-populated bins but blur the RVS magnitude cutoff and overpredict S just beyond it, where the mass
    # weights 1/S are largest. The abundance factor has no sharp edge.
    (pa, va), (pr, vr), (pc, vc) = GRIDS[tag]
    n_test = n[:, :, DOMAIN].sum()
    shape = (len(va), len(vr), len(vc))
    dll, bias, pstd = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    if check_edge:
        truth = sharp_edge_truth(n, k)
        k_inj = np.random.default_rng(4).binomial(n[0].astype(np.int64), truth).astype(np.float32)
    for aa, a in enumerate(va):
        for ii, r in enumerate(vr):
            for jj, c in enumerate(vc):
                choice = {pa: a, pr: r, pc: c}
                for train in (0, 1): # two-fold: fit on one half, score on the other
                    dll[aa, ii, jj] += loglike(smooth(n[train], k[train], choice, tag), n[1 - train], k[1 - train], DOMAIN)
                pstd[aa, ii, jj] = max_region_pull_std(pull_values(n, k, choice, tag))
                if check_edge:
                    bias[aa, ii, jj] = edge_bias(smooth(n[0], k_inj, choice, tag), truth, n[0])
        print(f"[{tag}] {pa} = {a} done", flush = True)

    base = dll[0, 0, 0] # first grid point: weakest shrinkage, least smoothing
    allowed = (np.abs(bias) < EDGE_BIAS_TOL) & (pstd < PULL_TOL)
    if not allowed.any():
        raise RuntimeError(f"[{tag}] no setting has cutoff bias below {EDGE_BIAS_TOL:.0%} and pulls below {PULL_TOL}")
    best = np.unravel_index(np.where(allowed, dll, -np.inf).argmax(), dll.shape)
    best_unconstrained = np.unravel_index(dll.argmax(), dll.shape)
    as_choice = lambda ix: {pa: va[ix[0]], pr: vr[ix[1]], pc: vc[ix[2]]}
    choice = as_choice(best)
    print(f"[{tag}] likelihood-only optimum: {as_choice(best_unconstrained)}, cutoff bias {bias[best_unconstrained]:+.1%}, "
          f"max pull std {pstd[best_unconstrained]:.2f}; chosen: {choice}, cutoff bias {bias[best]:+.1%}, max pull std {pstd[best]:.2f}")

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
                 + f"; x = fails pull" + (" or cutoff-bias" if check_edge else "") + " test; star = chosen")
    plt.savefig(f"{PLOT_DIR}/1_smoothing_choice_{tag}.png", dpi = 150, bbox_inches = "tight")
    plt.close()
    gain = (dll[best] - base) / n_test
    return choice, gain

# ---------------------------------------------------------------- 2. calibration per region
def calibration(n, k, choice, tag):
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
    plt.savefig(f"{PLOT_DIR}/2_calibration_{tag}.png", dpi = 150, bbox_inches = "tight")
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
        x = x[:, :fsf.N_G // block_g * block_g, :fsf.N_C // block_c * block_c]
        return x.reshape(fsf.N_PIX, fsf.N_G // block_g, block_g, fsf.N_C // block_c, block_c).sum(axis = (2, 4))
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

def pulls(n, k, choice, tag):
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
    plt.savefig(f"{PLOT_DIR}/3_pulls_{tag}.png", dpi = 150, bbox_inches = "tight")
    plt.close()
    return {name: round(float(np.nanstd(pull[pm])), 3) for name, pm in REGIONS.items()}

# ---------------------------------------------------------------- 4. injection (XP + RV factor)
def injection(n, k, choice, seed = 1):
    rng = np.random.default_rng(seed)
    n_all, k_all = n.sum(axis = 0), k.sum(axis = 0)
    truth_smooth = smooth(n_all, k_all, choice, "xprv")

    truth_sharp = sharp_edge_truth(n, k)

    out = {}
    fig, axes = plt.subplots(1, 2, figsize = (11, 4), sharey = True)
    for ax, (tname, truth) in zip(axes, [("smooth truth", truth_smooth), ("sharp-edge truth (0.05 mag, cutoff varies by pixel)", truth_sharp)]):
        kf = rng.binomial(n[0].astype(np.int64), np.clip(truth, 0, 1)).astype(np.float32)
        for label, build, col in [("chosen: plateau smoothing + monotone cutoff", lambda nn, kk: smooth(nn, kk, choice, "xprv"), "C0"),
                                  ("previous: sky shrinkage only (alpha = 3)", lambda nn, kk: fsf.smooth_sf(nn, kk, 0, 0, 3), "C1"),
                                  ("no smoothing", lambda nn, kk: fsf.smooth_sf(nn, kk, 0, 0, 1), "C3")]:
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
    plt.savefig(f"{PLOT_DIR}/4_injection_xprv.png", dpi = 150, bbox_inches = "tight")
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
def maps_and_curves(n, k, n_ab, k_ab, n_a23, k_a23, choice, choice_ab, choice_a23):
    sf_x = smooth(n.sum(axis = 0), k.sum(axis = 0), choice, "xprv")
    sf_ab = smooth(n_ab.sum(axis = 0), k_ab.sum(axis = 0), choice_ab, "ab")
    sf_a23 = smooth(n_a23.sum(axis = 0), k_a23.sum(axis = 0), choice_a23, "a23")
    # raw fraction only where a bin holds >= 20 sources (grey elsewhere): at high latitude a 0.1 x 0.1 mag bin often
    # holds a single source, and the smoothed map relies on the sky shrinkage there
    raw = np.where(n.sum(axis = 0) >= 20, k.sum(axis = 0) / np.maximum(n.sum(axis = 0), 1), hp.UNSEEN)
    refs = [(13.0, 1.0, "G=13.0, G-RP=1.0"), (15.0, 1.0, "G=15.0, G-RP=1.0"), (15.5, 1.6, "G=15.5, G-RP=1.6 (reddened)")]
    fig = plt.figure(figsize = (20, 9))
    for ii, (G, c, lab) in enumerate(refs):
        ig, ic = np.searchsorted(fsf.g_edges, G) - 1, np.searchsorted(fsf.c_edges, c) - 1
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
    plt.savefig(f"{PLOT_DIR}/5_sky_maps.png", dpi = 150, bbox_inches = "tight")
    plt.close()

    # S vs G at representative sky positions: line = built from half A, points = held-out half B
    sf_a = smooth(n[0], k[0], choice, "xprv")
    sf_ab_a = smooth(n_ab[0], k_ab[0], choice_ab, "ab")
    sf_a23_a = smooth(n_a23[0], k_a23[0], choice_a23, "a23")
    places = [("north Galactic pole", 0, 88), ("anticentre plane", 180, 1), ("inner disk", 25, 2), ("bulge window", 1, -6)]
    fig, axes = plt.subplots(3, 4, figsize = (16, 11), sharey = True, sharex = True)
    for col, (name, l, b) in enumerate(places):
        ip = sf_utils.sf_pixels({"nside": nside}, l, b)[0]
        for row, (nn, kk, ss, what) in enumerate([(n, k, sf_a, "XP+RV factor"), (n_a23, k_a23, sf_a23_a, "A23 inclusion factor"),
                                                   (n_ab, k_ab, sf_ab_a, "abundance factor")]):
            ax = axes[row, col]
            for c, colr in zip([0.8, 1.2, 1.8, 2.4], ["C0", "C1", "C2", "C3"]):
                ic = np.searchsorted(fsf.c_edges, c) - 1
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
    plt.savefig(f"{PLOT_DIR}/6_curves.png", dpi = 150, bbox_inches = "tight")
    plt.close()
    return sf_x * sf_a23 * sf_ab

# ---------------------------------------------------------------- 5. real stars vs the previous BP-only SF
def old_bp_sf():
    # reproduce the previous construction (3.3-selection-function.ipynb): gaiaunlimited subsample SF binned in BP
    # (0.25 mag) per level-4 pixel, query including BP < 16.5, smoothing spline (lam = 1) along BP
    from astroquery.gaia import Gaia
    cdir = f"{fsf.OUT_DIR}/counts_bp_old"
    os.makedirs(cdir, exist_ok = True)
    span = 4**(12 - fsf.CHUNK_LEVEL) * 2**35
    sel = "phot_bp_mean_mag < 16.5 and has_xp_continuous and radial_velocity is not null"
    for chunk in range(12 * 4**fsf.CHUNK_LEVEL):
        path = f"{cdir}/chunk_{chunk:03d}.csv"
        if os.path.exists(path):
            continue
        q = f"""SELECT to_integer(GAIA_HEALPIX_INDEX({fsf.HP_LEVEL}, source_id)) AS ipix,
                       to_integer(FLOOR((phot_bp_mean_mag - 6) / 0.25)) AS ibp, COUNT(*) AS n,
                       SUM(to_integer(IF_THEN_ELSE('{sel}', 1.0, 0.0))) AS k
                FROM gaiadr3.gaia_source
                WHERE source_id >= {chunk * span} AND source_id < {(chunk + 1) * span}
                  AND phot_bp_mean_mag > 6 AND phot_bp_mean_mag < 16.5
                GROUP BY ipix, ibp"""
        df = Gaia.launch_job_async(q).get_results().to_pandas()
        if len(df) >= fsf.ROW_CAP:
            raise RuntimeError(f"old BP map, chunk {chunk}: result hit the archive row cap")
        df.to_csv(path + ".tmp", index = False)
        os.replace(path + ".tmp", path)
    df = pd.concat([pd.read_csv(f"{cdir}/chunk_{cc:03d}.csv") for cc in range(12 * 4**fsf.CHUNK_LEVEL)])
    nbp = int(round((16.5 - 6) / 0.25))
    n = np.zeros((fsf.N_PIX, nbp)); k = np.zeros((fsf.N_PIX, nbp))
    ok = (df.ibp >= 0) & (df.ibp < nbp)
    np.add.at(n, (df.ipix[ok], df.ibp[ok]), df.n[ok]); np.add.at(k, (df.ipix[ok], df.ibp[ok]), df.k[ok])
    bp_mid = 6 + 0.25 * (np.arange(nbp) + 0.5)
    bp_fine = np.arange(6, 16.6, 0.01)
    out = np.ones((fsf.N_PIX, len(bp_fine)))
    for ip in range(fsf.N_PIX):
        s = n[ip] > 0
        if s.sum() < 5:
            continue
        out[ip] = make_smoothing_spline(bp_mid[s], (k[ip, s] + 1) / (n[ip, s] + 2), lam = 1)(bp_fine)
    return np.clip(out, 0, 1), bp_fine

def real_stars(sample_path, sf_best):
    df = pd.read_parquet(sample_path, columns = ["l", "b", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag"])
    sf = {"sf": sf_best, "g_edges": fsf.g_edges, "c_edges": fsf.c_edges, "nside": nside}
    ipix = sf_utils.sf_pixels(sf, df.l.values, df.b.values)
    s_new = sf_utils.sf_lookup(sf, None, None, df.phot_g_mean_mag.values,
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
    plt.savefig(f"{PLOT_DIR}/7_real_stars.png", dpi = 150, bbox_inches = "tight")
    plt.close()
    w = 1 / np.maximum(s_new, 1e-3)
    low = s_new < LOW_S[1]
    print(f"share of the mass weight sum(1/S) from stars with S < {LOW_S[1]}: {w[low].sum() / w.sum():.2%} "
          f"(|b| > 30: {w[low & (absb > 30)].sum() / w.sum():.2%})")
    return dict(frac_below_005_old = round(float(np.mean(s_old < 0.05)), 4), frac_below_005_new = round(float(np.mean(s_new < 0.05)), 4),
                frac_below_005_old_absb_lt5 = round(float(np.mean(s_old[absb < 5] < 0.05)), 4),
                frac_below_005_new_absb_lt5 = round(float(np.mean(s_new[absb < 5] < 0.05)), 4))

# ---------------------------------------------------------------- 6. abundance factor vs metallicity
def abundance_metallicity(table_path, choice_ab, seed = 0):
    # build S_ab and rho from half A (stars and counts), test on the stars of half B
    stars = fsf.abundance_star_table(table_path, seed)
    n_ab, k_ab = fsf.load_abundance_counts()
    sf_ab_a = smooth(n_ab[0], k_ab[0], choice_ab, "ab")
    zones = fsf.pixel_zones()
    rho_a = fsf.abundance_rho(stars, sf_ab_a, use = stars["half"] == 0, zones = zones)
    b = stars["half"] == 1
    pred0 = sf_ab_a[stars["ipix"], stars["ig"], stars["ic"]][b]
    sf = {"ab_rho": rho_a, "mh_ab_edges": fsf.MH_AB_EDGES, "g_ab_edges": fsf.G_AB_EDGES, "pix_zone": zones}
    pred1 = pred0 * sf_utils.ab_rho_factor(sf, stars["ipix"][b], stars["G"][b], stars["mh_place"][b])
    obs = stars["has_ab"][b].astype(float)
    im = np.clip(np.digitize(stars["mh_place"][b], fsf.MH_AB_EDGES) - 1, 0, len(fsf.MH_AB_EDGES) - 2)
    mh_mid = 0.5 * (fsf.MH_AB_EDGES[1:] + fsf.MH_AB_EDGES[:-1])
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
    plt.savefig(f"{PLOT_DIR}/9_abundance_metallicity.png", dpi = 150, bbox_inches = "tight")
    plt.close()
    return dict(max_abs_dev_before = round(worst["before"], 3), max_abs_dev_after = round(worst["after"], 3),
                mh_offset = np.round(stars["mh_offset"], 3).tolist())

# ---------------------------------------------------------------- 7. parallax cut
def old_plx_err(G):
    # the pre-launch performance model the old hard step used (angles_utils.G_to_plxerr before this change)
    z = np.maximum(10**(0.4 * (12 - 15)), 10**(0.4 * (G - 15)))
    return 1e-3 * np.sqrt(40 + 800 * z + 30 * z**2)

def parallax_checks(table_path, seed = 0, n_sub = 2_000_000):
    out = {}
    # (a) error model, built from half A, tested on half B
    h = fsf.load_plx_counts()
    zones = fsf.pixel_zones()
    logsig_a, q_a = fsf.plx_sigma_model(h[0], zones)
    ls_mid = fsf.LS_LO + fsf.DLS * (np.arange(fsf.N_LS) + 0.5)
    rg = np.clip(np.digitize(g_mid, fsf.PLX_G_RANGES) - 1, 0, len(fsf.PLX_G_RANGES) - 2)
    resid = ls_mid[None, None, :] - logsig_a[..., None]                       # (N_PIX, N_G, N_LS)
    cover = {}
    for name, pm in REGIONS.items():
        for r in range(len(fsf.PLX_G_RANGES) - 1):
            w = h[1][pm][:, rg == r, :]; x = resid[pm][:, rg == r, :]
            tot = w.sum()
            if tot < 1000:
                continue
            med = np.interp(0.5, np.cumsum(w.ravel()[np.argsort(x.ravel())]) / tot, np.sort(x.ravel()))
            # fraction of half-B stars below each pixel's quantile, interpolating within the 0.02 dex bins
            qz = q_a[r, zones[pm]]                                            # (pixels in region, n_quantiles)
            frac = [(w * np.clip((qz[:, k, None, None] - (x - fsf.DLS / 2)) / fsf.DLS, 0, 1)).sum() / tot
                    for k in range(len(fsf.PLX_QUANTILES))]
            cover[(name, r)] = (10**med - 1, frac)
    out["sigma_median_offset_max"] = round(max(abs(v[0]) for v in cover.values()), 3)
    out["sigma_quantile_coverage_maxdev"] = round(max(max(abs(np.array(v[1]) - fsf.PLX_QUANTILES)) for v in cover.values()), 3)

    # sample stars: RV, BP < 16.5, abundances, [M/H] in range; distance as truth
    df = pd.read_parquet(table_path, columns = ["l", "b", "ra", "dec", "parallax", "parallax_error", "phot_g_mean_mag", "phot_bp_mean_mag",
                                                "radial_velocity", "mh", "am", "d_kpc"])
    df = df[np.isfinite(df.radial_velocity) & (df.phot_bp_mean_mag < 16.5) & np.isfinite(df.mh) & np.isfinite(df.am)
            & (df.mh > -2) & (df.mh < 0.5) & np.isfinite(df.d_kpc) & (df.d_kpc > 0)]
    if len(df) > n_sub:
        df = df.sample(n_sub, random_state = seed)
    sf = sf_utils.load_sf(fsf.SF_FILE)
    ipix = hp.ang2pix(nside, df.ra.values, df.dec.values, nest = True, lonlat = True)
    lr, br, d, G = np.radians(df.l.values), np.radians(df.b.values), df.d_kpc.values, df.phot_g_mean_mag.values
    R = np.hypot(d * np.cos(br) * np.cos(lr) - 8.122, d * np.cos(br) * np.sin(lr))
    ratio_obs = df.parallax.values / df.parallax_error.values
    R_edges = np.array([0, 2, 4, 6, 8, 10, 12, 16])
    iR = np.digitize(R, R_edges) - 1
    inR = (iR >= 0) & (iR < len(R_edges) - 1)
    # (b) edge density: expected counts at catalogue ratio 4-5 and 5-6 given the true parallax 1/d
    def band_prob(plx, lo, hi):
        n_g = sf["plx_logsig"].shape[1]
        ig = np.clip(np.floor((G - fsf.G_LO) / fsf.DG).astype(int), 0, n_g - 1)
        r = np.clip(np.digitize(G, sf["plx_g_ranges"]) - 1, 0, len(sf["plx_g_ranges"]) - 2)
        sig = 10**(sf["plx_logsig"][ipix, ig][:, None] + sf["plx_q"][r, sf["pix_zone"][ipix]])
        f = sf_utils.plx_inflation(G)[:, None]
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
    for u in np.linspace(-0.3, 0.3, 7):
        dd = d * (1 + u); GG = G + 5 * np.log10(1 + u)
        mag = (GG < 16) & (GG + BPG < 16.5)
        p_new = mag * sf_utils.plx_pass_prob(sf, ipix, GG, 1 / dd)
        p_old = mag * (1 / dd / old_plx_err(GG) > 4)
        num += np.bincount(iR[inR], p_new[inR], len(R_edges) - 1); den += np.bincount(iR[inR], p_old[inR], len(R_edges) - 1)
    out["P_new_over_P_old_by_R"] = [(int(R_edges[j]), int(R_edges[j + 1]), round(num[j] / max(den[j], 1e-9), 3)) for j in range(len(R_edges) - 1)]

    fig, ax = plt.subplots(1, 3, figsize = (16, 4.2))
    names = list(REGIONS)
    for k, (name, r) in enumerate(cover):
        ax[0].plot(fsf.PLX_QUANTILES, cover[(name, r)][1], "o-", ms = 3, color = f"C{names.index(name)}", alpha = 0.8,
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
    plt.tight_layout(); plt.savefig(f"{PLOT_DIR}/10_parallax.png", dpi = 150); plt.close()
    return out

if __name__ == "__main__":
    sample_path = sys.argv[1] if len(sys.argv) > 1 else "data/gaia_data/clean_table.parquet"
    table_path = sys.argv[2] if len(sys.argv) > 2 else fsf.AB_TABLE
    n, k = fsf.load_counts()
    n_ab, k_ab = fsf.load_abundance_counts()
    n_a23, k_a23 = fsf.a23_counts()
    EMPTY.update(ab = k_ab.sum() / n_ab.sum(), a23 = k_a23.sum() / n_a23.sum())

    choice, gain = choose_smoothing(n, k, "xprv", check_edge = True)
    choice_ab, gain_ab = choose_smoothing(n_ab, k_ab, "ab", check_edge = False)
    choice_a23, gain_a23 = choose_smoothing(n_a23, k_a23, "a23", check_edge = False)
    configured = (dict(alpha = fsf.ALPHA, sigma_plateau = fsf.SIGMA_PLATEAU, sigma_tail = fsf.SIGMA_TAIL),
                  dict(alpha = fsf.ALPHA_AB, sigma_g = fsf.SIGMA_G_AB, sigma_c = fsf.SIGMA_C_AB),
                  dict(alpha = fsf.ALPHA_A23, sigma_g = fsf.SIGMA_G_A23, sigma_c = fsf.SIGMA_C_A23))
    print("chosen smoothing, XP+RV:", choice, f"(held-out gain {gain * 1e3:.2f}e-3 per source); configured:", configured[0])
    print("chosen smoothing, abundance:", choice_ab, f"(held-out gain {gain_ab * 1e3:.2f}e-3 per source); configured:", configured[1])
    print("chosen smoothing, A23 inclusion:", choice_a23, f"(held-out gain {gain_a23 * 1e3:.2f}e-3 per source); configured:", configured[2])
    if (choice, choice_ab, choice_a23) != configured:
        print("WARNING: held-out optimum differs from the settings in 3-format-selection-function.py")

    print("calibration XP+RV:", calibration(n, k, choice, "xprv"))
    print("calibration abundance:", calibration(n_ab, k_ab, choice_ab, "ab"))
    print("calibration A23 inclusion:", calibration(n_a23, k_a23, choice_a23, "a23"))
    print("pull std XP+RV:", pulls(n, k, choice, "xprv"))
    print("pull std abundance:", pulls(n_ab, k_ab, choice_ab, "ab"))
    print("pull std A23 inclusion:", pulls(n_a23, k_a23, choice_a23, "a23"))
    print("injection:", injection(n, k, choice))
    sf_best = maps_and_curves(n, k, n_ab, k_ab, n_a23, k_a23, choice, choice_ab, choice_a23)
    print("real stars:", real_stars(sample_path, sf_best))
    print("abundance vs metallicity:", abundance_metallicity(table_path, choice_ab))
    print("parallax cut:", parallax_checks(table_path))
