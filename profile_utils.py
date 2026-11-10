# Analyses of the reprojected model (stellar mass in action space -> X, Y, Z) used by 4.3-plots-results2.ipynb:
# spatial maps, radial / vertical surface mass density profiles, half-mass radii and metallicity gradients.
#
# Mass arrays (MJ, MJerr, MJep, MJem, Ndat) have shape (nJr, nJz, nJphi, n_mh, n_alpha); alpha = 0 is low-alpha,
# alpha = 1 is high-alpha, alpha = 2 is the gap between them (included in alpha = "all" totals, not in either population).
# Geometry arrays (X, Y, Z) have shape (nJr, nJz, nJphi, n_angle); they are memory-mapped and every function works
# one J_r slice at a time, so only one slice (~few hundred MB) is in memory instead of the full ~25 GB.
# Every function takes the geometry as `geo` (from load_reprojection) instead of relying on notebook globals.

import os
import numpy as np
from scipy.optimize import curve_fit, brentq
import scipy.sparse as sp

######################################
############## BINNING ###############
######################################

# action binning (same as run_angles.py)
edges = np.unique(np.concatenate([np.arange(0, 16, 0.5), np.arange(16, 33, 1), np.arange(32, 68, 4), np.array([128])]))
J_binning = [edges, edges, np.linspace(-5000, 3000, 81)]
nbin_J = [len(b) - 1 for b in J_binning]
J_vals = [0.5 * (b[1:] + b[:-1]) for b in J_binning]

# vertical extent of the radial profiles (surface mass density, r_1/2, <[M/H]>(R), coverage): only points with
# |Z| < Z_MAX [kpc] count. np.inf = the full vertical column
Z_MAX = np.inf

# metallicity binning
nbin_mh = 25
mh_binning = np.linspace(-2, 0.5, nbin_mh + 1)
mh_vals = 0.5 * (mh_binning[1:] + mh_binning[:-1])

######################################
############### LOADING ##############
######################################

# The last sqrt(J_r) and sqrt(J_z) bin (64-128) is an overflow bin. Its orbits are drawn uniformly in J over J ~ 4000-16000,
# so its averaged selection probability (~1e-7 to 1e-11) says little about the few stars in it, which sit at the bottom of
# that range. In run37 single stars there turned into up to 1e10 Msun (47% of the mass from 0.01% of the stars), so the
# bin is cut from all analyses: mass, errors and counts are set to 0 there.
OVERFLOW_BIN = len(edges) - 2

def cut_overflow(arr):
    # copy of a (nJr, nJz, ...) array with the overflow sqrt(J_r) and sqrt(J_z) bins set to 0
    arr = np.array(arr, copy = True)
    arr[OVERFLOW_BIN] = 0
    arr[:, OVERFLOW_BIN] = 0
    return arr

def load_run(run = "run36", cut = True):
    # living + remnant (+ initial, if saved) mass for the mid / +age / -age runs, and the observed counts. cut = True removes the overflow bin,
    # but only for runs on the default action grid (other grids have no overflow bin). Runs without _ep / _em get zero
    # age shifts, so their errors are Poisson only.
    out = {}
    for key in ["MJ", "MJr"] + (["MJi"] if os.path.exists(f"output/{run}_mid/MJi.npy") else []):
        mid = np.load(f"output/{run}_mid/{key}.npy")
        out[key] = mid
        for s, sign in [("ep", 1), ("em", -1)]:
            path = f"output/{run}_{s}/{key}.npy"
            if os.path.exists(path):
                out[key + s] = sign * (np.load(path) - mid)
            else:
                print(f"no {path}: {key}{s} set to 0 (no age systematics)")
                out[key + s] = np.zeros_like(mid)
        out[key + "err"] = np.load(f"output/{run}_mid/{key}err.npy")
    out["Ndat"] = np.load(f"output/{run}_mid/Ndat.npy")
    cut = cut and out["MJ"].shape[:3] == tuple(nbin_J)
    return {k: cut_overflow(v) for k, v in out.items()} if cut else out

def load_reprojection(run = "run36", mmap_mode = "r"):
    X = np.load(f"output/{run}_mid/X.npy", mmap_mode = mmap_mode)
    Y = np.load(f"output/{run}_mid/Y.npy", mmap_mode = mmap_mode)
    Z = np.load(f"output/{run}_mid/Z.npy", mmap_mode = mmap_mode)
    return {"X": X, "Y": Y, "Z": Z, "n_angle": np.shape(X)[-1]}

def cyl_R(geo, i):
    # cylindrical radius for J_r slice i (computed per slice so the full R array is never held in memory)
    return np.sqrt(geo["X"][i]**2 + geo["Y"][i]**2)

def to_obj_array(lst):
    # ragged tuple -> object array, so it can be np.save'd (a scalar, e.g. a NaN "no fit" result, is kept as is)
    if np.isscalar(lst):
        return np.array(lst)
    arr = np.empty(len(lst), dtype = object)
    arr[:] = lst
    return arr

######################################
############## HELPERS ###############
######################################

def combine_unc(poisson_arr, sys_arr, axis = None):
    poisson_sum = np.sqrt(np.nansum(poisson_arr ** 2, axis = axis))  # independent -> quadrature
    sys_sum     = np.nansum(sys_arr, axis = axis)                    # correlated -> linear
    return np.sqrt(poisson_sum ** 2 + sys_sum ** 2)                  # combine the two totals in quadrature

def collapse(ds, mh = "all", alpha = "all", quad = False):
    # Sum ds over the metallicity and alpha axes, keeping (nJr, nJz, nJphi).
    # mh / alpha: "all", an int index, or (mh only) a slice. quad = True sums in quadrature (Poisson errors).
    # If both are ints nothing is summed and the cell is returned as is.
    if ds is None:
        return None
    mh_sl = slice(None) if (isinstance(mh, str) and mh == "all") else mh
    al_sl = slice(None) if (isinstance(alpha, str) and alpha == "all") else alpha
    sub = ds[:, :, :, mh_sl, al_sl]
    axes = tuple(range(3, sub.ndim))
    if len(axes) == 0:
        return sub
    return np.sqrt(np.nansum(sub**2, axis = axes)) if quad else np.nansum(sub, axis = axes)

def per_point(data_i, n_angle):
    # mass per action cell -> mass per reprojected point (spread evenly over the n_angle angles)
    return np.repeat(data_i.ravel(), n_angle) / n_angle

def positive(a):
    # mass that counts: positive entries only (negative / NaN -> 0)
    return np.where(a > 0, a, 0.)

def cell_bin_fractions(x, valid, edges, n_angle):
    # (n_cells, n_bins): fraction of each action cell's n_angle points that fall in each bin of x (only where valid).
    # Points are ordered cell by cell (as in per_point), and bins follow np.histogram (last edge inclusive).
    n_bins  = len(edges) - 1
    n_cells = x.size // n_angle
    idx = np.searchsorted(edges, x, side = "right") - 1
    idx[x == edges[-1]] = n_bins - 1
    ok = valid & (idx >= 0) & (idx < n_bins)
    cell = np.arange(x.size) // n_angle
    return np.bincount(cell[ok] * n_bins + idx[ok], minlength = n_cells * n_bins).reshape(n_cells, n_bins) / n_angle

def rbin_matrix(geo, r_max = 25, n_rbins = 2500, z_max = Z_MAX):
    # sparse (n_cells, n_rbins + 1): fraction of each action cell's n_angle points (R > 0, finite, |Z| < z_max) in each
    # uniform cylindrical-R bin on [0, r_max]; the last column holds the points beyond r_max. Cells are ordered as
    # ds[:, :, :].ravel(). The geometry is the same for every mass model, so build this once per run (~1 min) and pass
    # it to calc_rhalf, which then needs no pass over X, Y, Z.
    n_angle, dr, mats = geo["n_angle"], r_max / n_rbins, []
    for i in range(geo["X"].shape[0]):
        R = cyl_R(geo, i).ravel()
        valid = (R > 0) & np.isfinite(R) & (np.abs(np.asarray(geo["Z"][i]).ravel()) < z_max)
        idx  = np.minimum((R[valid] / dr).astype(np.int64), n_rbins)
        cell = np.flatnonzero(valid) // n_angle
        m = sp.coo_matrix((np.full(idx.size, 1. / n_angle, dtype = np.float32), (cell, idx)),
                          shape = (R.size // n_angle, n_rbins + 1)).tocsr()
        m.sum_duplicates()
        mats.append(m)
    return sp.vstack(mats).tocsr()

def linear_fit(x, y, cov_y = None, w = None):
    # (weighted) least squares y = a + b x. With cov_y (full covariance of y) also returns the covariance of (a, b),
    # A cov_y A^T, which is exact for this linear estimator even when the y are correlated.
    X  = np.column_stack([np.ones_like(x), x])
    Xw = X * (np.ones_like(x) if w is None else w)[:, None]
    A  = np.linalg.solve(X.T @ Xw, Xw.T)
    return A @ y, (A @ cov_y @ A.T if cov_y is not None else None)

def asym_err(pois, shifts):
    # combine a Poisson error with the signed shifts of the +/- age models into (upper, lower) errors.
    # Either model can move a quantity either way, so upper / lower use the largest shift above / below.
    shifts = np.asarray(shifts)
    up = np.maximum(0, np.nanmax(shifts, axis = 0))
    dn = np.maximum(0, -np.nanmin(shifts, axis = 0))
    return np.sqrt(pois**2 + up**2), np.sqrt(pois**2 + dn**2)

def exp_profile(r, sigma0, scale):
    return sigma0 * np.exp(-r / scale)

def log_exp_profile(r, log_sigma0, scale):
    return log_sigma0 - r / scale

def linear(r, slope, intercept):
    return slope * r + intercept

######################################
########## SPATIAL MAPS ##############
######################################

# Plot 9: face-on and edge-on mass maps of the model
def hist_xy_xz(geo, ds, bins = np.linspace(-30, 30, 301)):
    X, Y, Z, n_angle = geo["X"], geo["Y"], geo["Z"], geo["n_angle"]
    data = collapse(ds)

    hist_XY = np.zeros((len(bins) - 1, len(bins) - 1))
    hist_XZ = np.zeros((len(bins) - 1, len(bins) - 1))

    for i in range(data.shape[0]):
        Xc, Yc, Zc = X[i].ravel(), Y[i].ravel(), Z[i].ravel()
        wc = per_point(data[i], n_angle)

        mask = np.isfinite(Xc) & np.isfinite(Yc) & np.isfinite(Zc) & (wc > 0)
        hist_XY += np.histogram2d(Xc[mask], Yc[mask], bins = [bins, bins], weights = wc[mask])[0]
        hist_XZ += np.histogram2d(Xc[mask], Zc[mask], bins = [bins, bins], weights = wc[mask])[0]

    return hist_XY, hist_XZ

# Plot 10: edge-on mass maps split by alpha (rows) and metallicity range (columns)
def hist_xz_mh_alpha(geo, ds, mh_idx = [10, 15, 20, 25], xbins = np.linspace(-30, 30, 301), zbins = np.linspace(-20, 20, 201)):
    X, Z, n_angle = geo["X"], geo["Z"], geo["n_angle"]
    n_ii, n_jj = 2, len(mh_idx) - 1

    hists = np.zeros((n_ii, n_jj, len(xbins) - 1, len(zbins) - 1))

    for i in range(ds.shape[0]):
        Xc, Zc = X[i].ravel(), Z[i].ravel()
        xz_ok = np.isfinite(Xc) & np.isfinite(Zc)

        for ii in range(n_ii):
            for jj in range(n_jj):
                wc   = per_point(np.nansum(ds[i, :, :, mh_idx[jj]:mh_idx[jj+1], ii], axis = 2), n_angle)
                mask = xz_ok & (wc > 0)
                hists[ii, jj] += np.histogram2d(Xc[mask], Zc[mask], bins = [xbins, zbins], weights = wc[mask])[0]

    return hists

######################################
######### RADIAL PROFILES ############
######################################

# Plot 11: surface mass density (|Z| < Z_MAX) and exponential scale length fit over 5 < R < 15 kpc
#
# Uncertainties (positive upper, lower):
#  - Poisson: each action cell spreads its mass over many radii, so the annuli are correlated. The full covariance of the
#    annulus masses, C_jk = sum_c sigma_c^2 f_cj f_ck (f_cj = fraction of cell c's points in annulus j), is propagated
#    exactly through the (linear, in log Sigma) fit.
#  - systematic (age): the fit is redone on the actual +age and -age models; a scale length does not depend on the
#    normalisation, only on how the extra mass is distributed, so the signed shifts are used.
#  - per-annulus Sigma errors: sqrt(C_jj) and the shifts of the age models, combined in quadrature.
def calc_rscale(geo, ds, ds_poisson = None, ds_sys_ep = None, ds_sys_em = None,
                mh_min = 0, mh_max = 20, alpha = "all", n_step = 1, err = True, fit_range = (5, 15), z_max = Z_MAX):
    # z_max [kpc]: only points with |Z| < z_max count (np.inf: the full vertical column)
    Z, n_angle = geo["Z"], geo["n_angle"]
    mh = slice(mh_min, mh_max)

    data   = collapse(ds, mh, alpha)
    models = {"mid": data}
    if err:
        data_poisson = collapse(ds_poisson, mh, alpha, quad = True)
        models["ep"] = data + collapse(ds_sys_ep, mh, alpha)
        models["em"] = data - collapse(ds_sys_em, mh, alpha)

    r_edges   = np.arange(0, 30 + n_step, n_step)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    n_bins    = len(r_centers)

    acc = {k: np.zeros(n_bins) for k in models}
    cov = np.zeros((n_bins, n_bins))

    for i in range(data.shape[0]):
        R_c = np.abs(cyl_R(geo, i).ravel())
        F   = cell_bin_fractions(R_c, ~np.isnan(R_c) & (np.abs(Z[i].ravel()) < z_max), r_edges, n_angle)
        for k, m in models.items():
            acc[k] += F.T @ positive(m[i].ravel())
        if err:
            s = np.where(data[i].ravel() > 0, np.nan_to_num(data_poisson[i].ravel()), 0.)
            cov += (F * s[:, None]**2).T @ F

    if acc["mid"].sum() == 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

    annulus_area = np.pi * (r_edges[1:]**2 - r_edges[:-1]**2)
    sigma = acc["mid"] / annulus_area
    rmask = np.isfinite(sigma) & (sigma > 0) & (r_centers >= fit_range[0]) & (r_centers < fit_range[1])

    def fit(prof, cov_y = None, ok = rmask):
        # unweighted straight line in log Sigma: intercept = log Sigma0, slope = -1 / R_d
        return linear_fit(r_centers[ok], np.log(prof[ok]), cov_y)

    (a, b), _ = fit(sigma)
    popt = np.array([np.exp(a), -1 / b])

    if not err:
        return r_centers, sigma, popt, [np.nan, np.nan], [np.full(n_bins, np.nan)] * 2, acc["mid"]

    # Poisson: d log Sigma_j = dM_j / M_j
    m = acc["mid"][rmask]
    _, cov_p = fit(sigma, cov[np.ix_(rmask, rmask)] / np.outer(m, m))
    rd_pois  = np.sqrt(cov_p[1, 1]) / b**2

    # systematic: refit the age models (bins where a model has no mass are left out of its fit)
    shifts = []
    for k in ["ep", "em"]:
        (_, b_k), _ = fit(acc[k] / annulus_area, ok = rmask & (acc[k] > 0))
        shifts.append(-1 / b_k - popt[1])
    rd_up, rd_dn = asym_err(rd_pois, shifts)

    sigma_up, sigma_dn = asym_err(np.sqrt(np.diag(cov)) / annulus_area,
                                  [(acc["ep"] - acc["mid"]) / annulus_area, (acc["em"] - acc["mid"]) / annulus_area])

    return r_centers, sigma, popt, [rd_up, rd_dn], [sigma_up, sigma_dn], acc["mid"]

# extrapolated exponential: the 5 < R < 15 kpc exponential fit of a calc_rscale profile (mw_profiles/<run>/rscale_<name>.npy)
# carried to all radii. Returns its total mass M = 2 pi Sigma0 h_R^2 [Msun] and half-mass radius r_1/2 = 1.678 h_R [kpc]
# (M(< r_1/2) = M / 2). Default: living + remnant mass of all populations (the outlined star in Fig. 15)
def exp_extrapolation(prof, name = "all_lr"):
    Sigma0, h_R = np.load(f"{prof}/rscale_{name}.npy", allow_pickle = True)[2]
    return 2 * np.pi * Sigma0 * h_R**2, brentq(lambda x: (1 + x) * np.exp(-x) - 0.5, 1, 3) * h_R

def add_extrapolation_err(val, ep, em, val_exp):
    # add |val - val_exp| (direct measurement vs extrapolated exponential) as a one-sided systematic, in quadrature, to the
    # error on the side of the exponential (upper if val_exp > val, lower otherwise). Returns the new (ep, em)
    diff = val_exp - val
    return (np.hypot(ep, diff), em) if diff > 0 else (ep, np.hypot(em, diff))

def sigma_at(rscale, r0 = 8.35, unit = 1e-6):
    # surface mass density (and +/- errors) at radius r0 from a calc_rscale result; default unit Msol/kpc^2 -> Msol/pc^2
    rr, sigma, _, _, sigma_err, _ = rscale
    i = np.argmin(np.abs(rr - r0))
    return sigma[i] * unit, sigma_err[0][i] * unit, sigma_err[1][i] * unit

def sigma_in_bins(rscale, r_centers):
    # surface mass density [Msol/kpc^2] of a calc_rscale result averaged over other (equal-width) radial bins, given by
    # their centres: the cumulative mass is interpolated at the new bin edges, so bins made of whole profile bins are exact
    edges = lambda c: np.append(c - (c[1] - c[0]) / 2, c[-1] + (c[1] - c[0]) / 2)
    rr, mass = rscale[0], rscale[5]
    m_cum = np.concatenate([[0], np.cumsum(np.nan_to_num(mass))])
    e = edges(np.asarray(r_centers, float))
    return np.diff(np.interp(e, edges(rr), m_cum)) / (np.pi * np.diff(e**2))

# Coverage diagnostic for the surface mass density profile (|Z| < Z_MAX): how well is the mass in each annulus constrained?
# A cell's mass is N_obs / N_pred x (mass per star), so it rests on its N_obs = Ndat observed stars, and a cell with no
# observed stars gets no mass at all (whether or not it could have been observed). Per annulus this returns
#  - sigma_cls: Sigma split by the Ndat of the (action, [M/H], alpha) cell the mass comes from (classes from ndat_edges)
#  - sigma_dat: the observed stars spread over their tori, as a surface density of stars (stars / kpc^2)
#  - m_per_star: Sigma / sigma_dat, the mean mass carried per observed star (rises where the data run out)
#  - n_eff: effective number of action cells (summed over [M/H], alpha), (sum w)^2 / sum w^2 with w the mass a cell
#    puts in the annulus; small n_eff means a few cells set Sigma
#  - max_frac: largest fraction of the annulus mass that comes from one action cell
#  - frac_err: Poisson fractional error of the annulus mass (cells independent, all points of a cell correlated)
def calc_coverage(geo, ds, ndat, ds_poisson = None, mh_min = 0, mh_max = 25, alpha = "all", n_step = 0.5, r_max = 30,
                  ndat_edges = (1, 2, 10, 100, np.inf)):
    Z, n_angle = geo["Z"], geo["n_angle"]
    mh = slice(mh_min, mh_max)

    m5 = positive(ds)
    cls_masses = [collapse(np.where((ndat >= lo) & (ndat < hi), m5, 0.), mh, alpha) for lo, hi in zip(ndat_edges[:-1], ndat_edges[1:])]
    data     = collapse(m5, mh, alpha)
    counts   = collapse(ndat, mh, alpha)
    data_err = collapse(ds_poisson, mh, alpha, quad = True) if ds_poisson is not None else None

    r_edges   = np.arange(0, r_max + n_step, n_step)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    n_bins    = len(r_centers)

    acc     = np.zeros(n_bins)
    acc_cls = np.zeros((len(cls_masses), n_bins))
    acc_dat = np.zeros(n_bins)
    acc_sq  = np.zeros(n_bins)
    acc_var = np.zeros(n_bins)
    acc_max = np.zeros(n_bins)

    for i in range(data.shape[0]):
        R_c = cyl_R(geo, i).ravel()
        F   = cell_bin_fractions(R_c, ~np.isnan(R_c) & (np.abs(Z[i].ravel()) < Z_MAX), r_edges, n_angle)
        W   = F * data[i].ravel()[:, None] # mass each cell puts in each annulus
        acc     += W.sum(axis = 0)
        acc_sq  += (W**2).sum(axis = 0)
        acc_max  = np.maximum(acc_max, W.max(axis = 0))
        acc_dat += F.T @ counts[i].ravel()
        for c, m in enumerate(cls_masses):
            acc_cls[c] += F.T @ m[i].ravel()
        if data_err is not None:
            s = np.where(data[i].ravel() > 0, np.nan_to_num(data_err[i].ravel()), 0.)
            acc_var += (F**2 * s[:, None]**2).sum(axis = 0)

    area = np.pi * (r_edges[1:]**2 - r_edges[:-1]**2)
    with np.errstate(invalid = "ignore", divide = "ignore"):
        out = {"r": r_centers,
               "sigma": acc / area,
               "sigma_cls": acc_cls / area,
               "sigma_dat": acc_dat / area,
               "m_per_star": acc / acc_dat,
               "n_eff": acc**2 / acc_sq,
               "max_frac": acc_max / acc,
               "frac_err": np.sqrt(acc_var) / acc if data_err is not None else np.full(n_bins, np.nan),
               "ndat_edges": np.array(ndat_edges, dtype = float)}
    return out

# Plot 12 (top): half-mass radius (cylindrical, |Z| < Z_MAX)
#
# Uncertainties (returned as positive +err, -err):
#  - systematic (age): r_1/2 of the actual +age and -age mass models (ds + ds_sys_ep, ds - ds_sys_em). r_1/2 is a ratio, so
#    more or less mass does not mean a larger or smaller r_1/2 -- what matters is where the extra mass sits. Either model
#    can move r_1/2 either way, so the upper / lower errors are the largest shift above / below the nominal value.
#  - Poisson: linear propagation for a median. r_1/2 solves g(r) = M(< r) - M(> r) = 0. Action cell c (independent error
#    sigma_c) changes g by sigma_c * (f_in,c - f_out,c), with f_in / f_out the fraction of its points (in the |Z| cut)
#    inside / outside r_1/2, so var(g) = sum_c sigma_c^2 (f_in,c - f_out,c)^2 and sigma_r = sqrt(var g) / (2 dM/dr).
#    All n_angle points of a cell share its error, so they are kept correlated.
#  - total: the two added in quadrature.
def calc_rhalf(geo, ds, ds_poisson = None, ds_sys_ep = None, ds_sys_em = None,
               mh = "all", alpha = "all", err = True, r_max = 25, n_rbins = 2500, dr_slope = 0.25, A = None):
    # dr_slope: half-width [kpc] of the window used to estimate dM/dr at r_1/2
    # A: rbin_matrix(geo, r_max, n_rbins) (built here if not given; pass it in when calling this many times)
    if A is None:
        A = rbin_matrix(geo, r_max, n_rbins)
    assert A.shape[1] == n_rbins + 1, "A was built with a different n_rbins"
    dr        = r_max / n_rbins
    r_centers = (np.arange(n_rbins) + 0.5) * dr
    A_in      = A[:, :n_rbins]

    def rhalf_of(acc):
        cum = np.cumsum(acc)
        return np.interp(0.5 * cum[-1], cum, r_centers)

    # radial mass histograms of the nominal (and +/- age) models: each cell's positive mass spread over its R bins
    data = collapse(ds, mh, alpha).ravel()
    acc  = {"mid": A_in.T @ positive(data)}

    if err and acc["mid"].sum() == 0:
        return np.nan, np.nan, np.nan, np.nan

    rhalf = rhalf_of(acc["mid"])
    if not err:
        return rhalf, np.nan, np.nan, acc["mid"].sum()

    # systematic: signed shifts of the age models
    acc["ep"] = A_in.T @ positive(data + collapse(ds_sys_ep, mh, alpha).ravel())
    acc["em"] = A_in.T @ positive(data - collapse(ds_sys_em, mh, alpha).ravel())
    shifts = np.array([rhalf_of(acc["ep"]) - rhalf, rhalf_of(acc["em"]) - rhalf])
    sys_up = max(0, shifts.max())
    sys_dn = max(0, -shifts.min())

    # Poisson, var(g) = sum_c sigma_c^2 (f_in,c - f_out,c)^2, for cells with mass; f_in counts the R bin holding r_1/2
    # linearly, and f_out includes the points beyond r_max
    k     = min(int(rhalf // dr), n_rbins - 1)
    f_in  = np.asarray(A[:, :k].sum(axis = 1)).ravel() + (rhalf / dr - k) * A[:, k].toarray().ravel()
    f_tot = np.asarray(A.sum(axis = 1)).ravel()
    f_net = np.where(data > 0, 2 * f_in - f_tot, 0.)
    var_g = np.nansum((collapse(ds_poisson, mh, alpha, quad = True).ravel() * f_net)**2)

    in_win = np.abs(r_centers - rhalf) < dr_slope
    dMdr   = acc["mid"][in_win].sum() / (2 * dr_slope)
    sigma_pois = np.sqrt(var_g) / (2 * dMdr) if dMdr > 0 else np.nan

    return rhalf, np.sqrt(sigma_pois**2 + sys_up**2), np.sqrt(sigma_pois**2 + sys_dn**2), acc["mid"].sum()

# Plot 12 (bottom): mass-weighted mean [M/H] vs R (|Z| < Z_MAX)
#
# Uncertainties on <[M/H]>_j = WM_j / W_j (positive upper, lower):
#  - Poisson: changing the mass of (cell c, [M/H] bin m) by delta changes <[M/H]>_j by f_cj ([M/H]_m - <[M/H]>_j) delta / W_j,
#    so Cov_jk = sum_c f_cj f_ck sum_m sigma_cm^2 ([M/H]_m - <[M/H]>_j) ([M/H]_m - <[M/H]>_k) / (W_j W_k). The sums over m are
#    kept as three matrices (sigma^2 weighted by 1, [M/H], [M/H]^2), so one pass is enough.
#  - systematic (age): <[M/H]>(R) of the actual +age and -age models (signed shifts).
# With err, also returns the full Poisson covariance and the two age-model profiles (used by get_gradient).
def calc_mh_gradient(geo, ds, ds_poisson = None, ds_sys_ep = None, ds_sys_em = None, alpha = "all", n_step = 1, err = True):
    Z, n_angle = geo["Z"], geo["n_angle"]

    r_edges   = np.arange(0, 30 + n_step, n_step)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    nbins_r   = len(r_centers)
    n_mh      = len(mh_vals)

    def by_alpha(arr, quad = False):
        # (nJz, nJphi, n_mh, n_alpha) -> (nJz * nJphi, n_mh)
        if alpha == "all":
            arr = np.sqrt(np.nansum(arr**2, axis = -1)) if quad else np.nansum(arr, axis = -1)
        else:
            arr = arr[..., alpha]
        return arr.reshape(-1, n_mh)

    keys = ["mid", "ep", "em"] if err else ["mid"]
    W  = {k: np.zeros(nbins_r) for k in keys}
    WM = {k: np.zeros(nbins_r) for k in keys}
    C  = [np.zeros((nbins_r, nbins_r)) for _ in range(3)]

    for i in range(Z.shape[0]):
        R_s = cyl_R(geo, i).ravel()
        F   = cell_bin_fractions(R_s, (np.abs(Z[i].ravel()) < Z_MAX) & ~np.isnan(R_s), r_edges, n_angle)

        data_i = by_alpha(ds[i])
        models = {"mid": data_i}
        if err:
            models["ep"] = data_i + by_alpha(ds_sys_ep[i])
            models["em"] = data_i - by_alpha(ds_sys_em[i])
        for k, m in models.items():
            w = positive(m)
            W[k]  += F.T @ w.sum(axis = 1)
            WM[k] += F.T @ (w @ mh_vals)

        if err:
            s2 = np.where(data_i > 0, np.nan_to_num(by_alpha(ds_poisson[i], quad = True)), 0.)**2
            for p in range(3):
                C[p] += (F * (s2 @ mh_vals**p)[:, None]).T @ F

    def mean(k):
        return np.where(W[k] > 0, WM[k] / np.where(W[k] > 0, W[k], 1), np.nan)

    mh_r, w_sum = mean("mid"), W["mid"]
    if not err:
        return r_centers, mh_r, np.full(nbins_r, np.nan), np.full(nbins_r, np.nan), w_sum

    m0  = np.nan_to_num(mh_r)
    w0  = np.where(w_sum > 0, w_sum, np.nan)
    cov = (C[2] - (m0[:, None] + m0[None, :]) * C[1] + np.outer(m0, m0) * C[0]) / np.outer(w0, w0)

    mh_ep, mh_em = mean("ep"), mean("em")
    mh_r_up, mh_r_dn = asym_err(np.sqrt(np.diag(cov)), [mh_ep - mh_r, mh_em - mh_r])

    return r_centers, mh_r, mh_r_up, mh_r_dn, w_sum, cov, mh_ep, mh_em

def get_gradient(prof, r_min = 5, r_max = 15, min_mass = 1e5):
    # unweighted straight-line fit of <[M/H]>(R) over r_min <= R <= r_max (bins with more than min_mass)
    # -> slope [dex/kpc], upper, lower. prof is a calc_mh_gradient result (with err). Unweighted, because the Poisson
    # errors are tiny next to the misfit of a single line, so weighting by them lets the few most massive bins decide
    # the slope. The Poisson error propagates the full bin covariance; the systematic one refits the age-model profiles.
    r, mh, _, _, w_sum, cov, mh_ep, mh_em = prof
    fit = (r >= r_min) & (r <= r_max) & (w_sum > min_mass) & np.isfinite(mh)

    (_, slope), cov_p = linear_fit(r[fit], mh[fit], cov[np.ix_(fit, fit)])
    shifts = [linear_fit(r[fit], m_k[fit])[0][1] - slope for m_k in (mh_ep, mh_em)]
    up, dn = asym_err(np.sqrt(cov_p[1, 1]), shifts)
    return slope, up, dn

######################################
######## VERTICAL PROFILES ###########
######################################

# Plot 13: vertical half-mass height z_1/2 in bins of R
def calc_zhalf_vs_R(geo, ds, mh_min = 0, mh_max = 25, alpha = "all", r_edges = np.arange(0, 21, 1),
                    z_max = 10.0, n_zbins = 500, min_mass = 1e5):
    Z, n_angle = geo["Z"], geo["n_angle"]
    data = collapse(ds, slice(mh_min, mh_max), alpha)

    z_edges   = np.linspace(0, z_max, n_zbins + 1)
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
    n_rbins   = len(r_edges) - 1

    hist2d = np.zeros((n_rbins, n_zbins))

    for i in range(data.shape[0]):
        R_c = cyl_R(geo, i).ravel()
        Z_c = np.abs(Z[i].ravel())
        wc  = per_point(data[i], n_angle)

        mask = np.isfinite(R_c) & np.isfinite(Z_c) & (wc > 0)
        if not mask.any():
            continue

        hist2d += np.histogram2d(R_c[mask], Z_c[mask], bins = [r_edges, z_edges], weights = wc[mask])[0]

    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    zhalf_r   = np.full(n_rbins, np.nan)

    for ii in range(n_rbins):
        total = hist2d[ii].sum()
        if total < min_mass:
            continue
        cum = np.cumsum(hist2d[ii])
        zhalf_r[ii] = np.interp(0.5 * total, cum, z_centers)

    return r_centers, zhalf_r

# global vertical half-mass height (all R)
# With ds_poisson (and the +/- age shifts) also returns (upper, lower) errors, found as for calc_rhalf: the largest
# shift of the age models above / below, and Poisson sigma_z = sqrt(sum_c sigma_c^2 (f_in,c - f_out,c)^2) / (2 dM/dz),
# with f_in / f_out the fraction of cell c's points with |Z| below / above z_1/2; the two added in quadrature.
def calc_zhalf(geo, ds, ds_poisson = None, ds_sys_ep = None, ds_sys_em = None, mh = "all", alpha = "all",
               z_max = 10.0, n_zbins = 10000, dz_slope = 0.05):
    # histogram-based CDF (instead of sorting every point); z_max / n_zbins set the resolution (1 pc by default)
    # dz_slope: half-width [kpc] of the window used to estimate dM/dz at z_1/2
    Z, n_angle = geo["Z"], geo["n_angle"]
    data = collapse(ds, mh, alpha)
    err  = ds_poisson is not None

    models = {"mid": data}
    if err:
        data_poisson = collapse(ds_poisson, mh, alpha, quad = True)
        zero = np.zeros_like(data)
        models["ep"] = data + (collapse(ds_sys_ep, mh, alpha) if ds_sys_ep is not None else zero)
        models["em"] = data - (collapse(ds_sys_em, mh, alpha) if ds_sys_em is not None else zero)

    z_edges   = np.linspace(0, z_max, n_zbins + 1)
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
    acc       = {k: np.zeros(n_zbins) for k in models}

    def zhalf_of(acc_w):
        cum = np.cumsum(acc_w)
        return np.interp(0.5 * cum[-1], cum, z_centers)

    for i in range(data.shape[0]):
        Z_c = np.minimum(np.abs(Z[i].ravel()), z_max) # |Z| > z_max goes in the last bin so the total mass is kept
        for k, m in models.items():
            wc   = per_point(m[i], n_angle)
            mask = np.isfinite(Z_c) & (wc > 0)
            if mask.any():
                acc[k] += np.histogram(Z_c[mask], bins = z_edges, weights = wc[mask])[0]

    if acc["mid"].sum() == 0:
        return (np.nan, np.nan, np.nan) if err else np.nan

    zhalf = zhalf_of(acc["mid"])
    if not err:
        return zhalf

    shifts = np.array([zhalf_of(acc["ep"]) - zhalf, zhalf_of(acc["em"]) - zhalf])
    sys_up = max(0, shifts.max())
    sys_dn = max(0, -shifts.min())

    var_g = 0.
    for i in range(data.shape[0]):
        Z_c   = np.abs(Z[i].ravel())
        side  = np.where(np.isfinite(Z_c) & (per_point(data[i], n_angle) > 0), np.where(Z_c < zhalf, 1., -1.), 0.)
        f_net = side.reshape(-1, n_angle).sum(axis = 1) / n_angle
        var_g += np.nansum((data_poisson[i].ravel() * f_net)**2)

    in_win = np.abs(z_centers - zhalf) < dz_slope
    dMdz   = acc["mid"][in_win].sum() / (2 * dz_slope)
    sigma_pois = np.sqrt(var_g) / (2 * dMdz) if dMdz > 0 else np.nan

    return zhalf, np.sqrt(sigma_pois**2 + sys_up**2), np.sqrt(sigma_pois**2 + sys_dn**2)

# z_1/2 with the inner disc replaced, for the systematic from the missing inner (midplane) orbits, as the extrapolated
# exponential is for r_1/2. Inside r_in the model mass is replaced by the exponential fit to the same selection's surface
# mass density over fit_range (full vertical column, as calc_rscale) carried inward, M(< r_in) = 2 pi Sigma0 h_R^2
# [1 - (1 + x) e^-x] with x = r_in / h_R, spread in |Z| like the model mass in the annulus r_in < R < r_in + dr_ref
# (z_1/2 held constant inside r_in). Returns (z_1/2 direct, z_1/2 extrapolated) [kpc], the direct one as in calc_zhalf.
def calc_zhalf_extrapolated(geo, ds, mh = "all", alpha = "all", r_in = 5, dr_ref = 1, fit_range = (5, 15), r_step = 0.5,
                            r_max = 30, z_max = 10.0, n_zbins = 10000):
    Z, n_angle = geo["Z"], geo["n_angle"]
    data = collapse(ds, mh, alpha)

    r_edges   = np.arange(0, r_max + r_step, r_step)
    r_centers = 0.5 * (r_edges[1:] + r_edges[:-1])
    z_edges   = np.linspace(0, z_max, n_zbins + 1)
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])

    # (R, |Z|) mass histogram; R > r_max and |Z| > z_max go in the last bins so the total mass is kept
    hist2d = np.zeros((len(r_centers), n_zbins))
    for i in range(data.shape[0]):
        R_c = np.minimum(cyl_R(geo, i).ravel(), r_edges[-1] - 1e-9)
        Z_c = np.minimum(np.abs(Z[i].ravel()), z_max)
        wc  = per_point(positive(data[i]), n_angle)
        mask = np.isfinite(R_c) & np.isfinite(Z_c) & (wc > 0)
        if mask.any():
            hist2d += np.histogram2d(R_c[mask], Z_c[mask], bins = [r_edges, z_edges], weights = wc[mask])[0]

    def zhalf_of(acc_w):
        cum = np.cumsum(acc_w)
        return np.interp(0.5 * cum[-1], cum, z_centers)

    if hist2d.sum() == 0:
        return np.nan, np.nan

    # exponential fit to Sigma(R) over fit_range, as in calc_rscale (unweighted straight line in log Sigma)
    sigma = hist2d.sum(axis = 1) / (np.pi * (r_edges[1:]**2 - r_edges[:-1]**2))
    ok    = (sigma > 0) & (r_centers >= fit_range[0]) & (r_centers < fit_range[1])
    (a, b), _ = linear_fit(r_centers[ok], np.log(sigma[ok]))
    Sigma0, h_R = np.exp(a), -1 / b
    x = r_in / h_R
    m_in = 2 * np.pi * Sigma0 * h_R**2 * (1 - (1 + x) * np.exp(-x))

    inner = r_centers < r_in
    ref   = hist2d[(r_centers > r_in) & (r_centers < r_in + dr_ref)].sum(axis = 0)
    acc_exp = hist2d[~inner].sum(axis = 0) + m_in * ref / ref.sum()

    return zhalf_of(hist2d.sum(axis = 0)), zhalf_of(acc_exp)

######################################
###### MONTE CARLO HALF-MASS ERRORS ##
######################################

# Monte Carlo errors on r_1/2 and z_1/2 (used by profiles.py instead of the linear errors of calc_rhalf / calc_zhalf).
# Each draw is one possible Milky Way, with the errors drawn the way combine_unc combines them:
#  - Poisson: independent between pixels, a separate N(0, 1) deviate g for every (action, [M/H], alpha) pixel
#  - age: fully correlated between pixels, one shared t ~ N(0, 1) per draw moving every pixel towards its own +age
#    (t * MJep, t > 0) or -age (t * MJem, t < 0) model
#      MJ_draw = MJ + t * (MJep if t > 0 else MJem) + g * MJerr
# r_1/2 and z_1/2 of every draw are found exactly as in calc_rhalf / calc_zhalf (cumulative sum of the same histograms,
# positive collapsed cell mass only), and the errors are the 16th / 84th percentiles of the draws relative to the nominal
# value, floored at 0 (mc_err). Draws depend only on (n_draws, seed), so mc_rhalf and mc_zhalf with the same arguments
# use the same Milky Ways. Draw 0 is the nominal MJ.

def mc_mass_draws(d, n_draws = 100, seed = 42):
    # yields MJ (draw 0), then n_draws perturbed copies; d as from load_run (MJ, MJerr, MJep, MJem)
    MJ, MJerr, MJep, MJem = (np.nan_to_num(d[k]) for k in ["MJ", "MJerr", "MJep", "MJem"])
    rng = np.random.default_rng(seed)
    t_age = rng.standard_normal(n_draws)
    yield MJ
    for t in t_age:
        yield MJ + t * (MJep if t > 0 else MJem) + rng.standard_normal(MJ.shape) * MJerr

def mc_err(x):
    # (nominal, +err, -err) from mc_rhalf / mc_zhalf values of one quantity (x[0] nominal, x[1:] draws)
    if not np.isfinite(x[0]):
        return np.array([np.nan, np.nan, np.nan])
    p16, p84 = np.nanpercentile(x[1:], [16, 84])
    return np.array([x[0], max(0., p84 - x[0]), max(0., x[0] - p16)])

def mc_rhalf(geo, d, specs, n_draws = 100, seed = 42, A = None, r_max = 25, n_rbins = 2500):
    # specs: list of (mh, alpha) as in calc_rhalf. Returns r_1/2 (len(specs), n_draws + 1) and the nominal mass in the
    # |Z| < Z_MAX band per spec (as row 3 of calc_rhalf)
    if A is None:
        A = rbin_matrix(geo, r_max, n_rbins)
    A_inT     = A[:, :n_rbins].T.tocsr()
    r_centers = (np.arange(n_rbins) + 0.5) * r_max / n_rbins
    out = np.full((len(specs), n_draws + 1), np.nan)
    for k, m in enumerate(mc_mass_draws(d, n_draws, seed)):
        W   = np.column_stack([positive(collapse(m, mh, alpha).ravel()) for mh, alpha in specs])
        cum = np.cumsum(A_inT @ W, axis = 0) # (n_rbins, n_specs)
        if k == 0:
            mass = cum[-1].copy()
        for s in range(len(specs)):
            if cum[-1, s] > 0:
                out[s, k] = np.interp(0.5 * cum[-1, s], cum[:, s], r_centers)
    return out, mass

def mc_zhalf(geo, d, specs, n_draws = 100, seed = 42, z_max = 10.0, n_zbins = 10000):
    # specs: list of (mh, alpha) as in calc_zhalf. Returns z_1/2 (len(specs), n_draws + 1). One pass over Z for all draws:
    # per J_r slice a sparse (cells with mass x z bins) matrix is multiplied by the masses of every draw and spec
    Z, n_angle = geo["Z"], geo["n_angle"]
    W = np.array([[positive(collapse(m, mh, alpha)) for mh, alpha in specs] for m in mc_mass_draws(d, n_draws, seed)])
    n_mod = W.shape[0] * W.shape[1]
    W = W.reshape(n_mod, *W.shape[2:])                # (draws x specs, nJr, nJz, nJphi)
    z_edges   = np.linspace(0, z_max, n_zbins + 1)
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
    acc = np.zeros((n_mod, n_zbins))
    for i in range(W.shape[1]):
        Wi   = W[:, i].reshape(n_mod, -1)
        live = np.flatnonzero((Wi > 0).any(axis = 0)) # cells with mass in any draw
        if live.size == 0:
            continue
        Z_c  = np.abs(np.asarray(Z[i]).reshape(-1, n_angle)[live].ravel().astype(np.float64))
        ok   = np.isfinite(Z_c)
        Z_c  = np.minimum(Z_c[ok], z_max)             # |Z| > z_max goes in the last bin, as in calc_zhalf
        iz   = np.minimum(np.searchsorted(z_edges, Z_c, side = "right") - 1, n_zbins - 1)
        cell = (np.arange(live.size * n_angle) // n_angle)[ok]
        F = sp.coo_matrix((np.full(iz.size, 1. / n_angle), (cell, iz)), shape = (live.size, n_zbins)).tocsr()
        acc += (F.T @ Wi[:, live].T).T
    cum = np.cumsum(acc, axis = 1)
    zh  = np.array([np.interp(0.5 * c[-1], c, z_centers) if c[-1] > 0 else np.nan for c in cum])
    return zh.reshape(-1, len(specs)).T

######################################
############ MEASUREMENTS ############
######################################

# action grid [sqrt(J_r), sqrt(J_z), J_phi bin edges] of a run, from the shape (nJr, nJz, nJphi) of its mass arrays.
# (16, 16, 40) is run38: sqrt(J) edges 0, 1, ..., 16 and 200 kpc km/s J_phi bins (not saved with the run; recovered from
# its orbits, whose actions in sqrt(J) bin i have a median sqrt(J) ~ i + 0.5)
def action_grid(shape):
    grids = {tuple(nbin_J): J_binning,
             (48, 48, 80):  [edges[edges <= 32]] * 2 + [J_binning[2]],
             (16, 16, 40):  [np.arange(0, 17.)] * 2 + [np.linspace(-5000, 3000, 41)]}
    if tuple(shape) not in grids:
        raise ValueError(f"no action grid known for mass arrays of shape {tuple(shape)}: add it to action_grid")
    return grids[tuple(shape)]

# circularity eta = L_z / L_c(E) of n random actions in every action cell, shape (nJr, nJz, nJphi, n) (as in
# 4.2-plots-results1). The actions are drawn uniformly in (sqrt(J_r), sqrt(J_z), J_phi) within each cell, the space the
# grid is binned in, and squared afterwards. One J_r slice at a time to keep memory down.
def calc_circularity_grid(J_bins, n = 100, seed = 0):
    import angles_utils
    angles_utils.init_agama()
    rng = np.random.default_rng(seed)
    sq_jr, sq_jz, jphi = J_bins
    nJ  = [len(b) - 1 for b in J_bins]
    eta = np.full((*nJ, n), np.nan)
    for i in range(nJ[0]):
        lo = np.array(np.meshgrid(sq_jz[:-1], jphi[:-1], indexing = "ij"))[..., None] # (2, nJz, nJphi, 1)
        hi = np.array(np.meshgrid(sq_jz[1:],  jphi[1:],  indexing = "ij"))[..., None]
        u  = rng.uniform(size = (3, nJ[1], nJ[2], n))
        s_jr = sq_jr[i] + u[0] * (sq_jr[i + 1] - sq_jr[i])
        s_jz, j_phi = lo + u[1:] * (hi - lo)
        J = np.array([s_jr.ravel()**2, s_jz.ravel()**2, j_phi.ravel()])
        eta[i] = angles_utils.get_circularity(J).reshape(nJ[1], nJ[2], n)
    return eta

# circularity eta = L_z / L_c(E) of the reprojected points of every action cell, from the positions and velocities saved
# with the run (output/<run>_mid/{X,Y,Z,VX,VY,VZ}.npy; no torus mapping), shape (nJr, nJz, nJphi, n): the same n random
# points of the n_angle in every cell, float32 to keep memory down. Failed points (non-finite, or all zero: empty cells and
# agama failures are stored as 0) are NaN. n_jr: only the first n_jr J_r slices.
def calc_circularity_xv(run, n = 1000, seed = 0, n_jr = None):
    import angles_utils
    angles_utils.init_agama()
    arrs  = [np.load(f"output/{run}_mid/{k}.npy", mmap_mode = "r") for k in ["X", "Y", "Z", "VX", "VY", "VZ"]]
    shape = arrs[0].shape
    idx   = np.sort(np.random.default_rng(seed).choice(shape[-1], size = min(n, shape[-1]), replace = False))
    eta   = np.full((*shape[:3], len(idx)), np.nan, dtype = np.float32)[:n_jr]
    for i in range(eta.shape[0]):
        xv  = np.stack([np.asarray(a[i])[..., idx] for a in arrs], axis = -1).reshape(-1, 6)
        bad = ~np.isfinite(xv).all(axis = 1) | (xv == 0).all(axis = 1)
        e   = np.full(len(xv), np.nan)
        if not bad.all():
            e[~bad] = angles_utils.get_circularity_xv(xv[~bad])
        eta[i] = e.reshape(eta.shape[1:])
    return eta

# add / update entries {name: [value, +err, -err]} of the measurements dict in out_dir/measurements.npy, which the
# LaTeX macros at the end of 4.3-plots-results2 are printed from (written by the result notebooks after each printout)
def save_measurements(out_dir, **meas):
    path = f"{out_dir}/measurements.npy"
    saved = np.load(path, allow_pickle = True).item() if os.path.exists(path) else {}
    saved.update({k: np.array(v, dtype = float) for k, v in meas.items()})
    os.makedirs(out_dir, exist_ok = True)
    np.save(path, saved)
