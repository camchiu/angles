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
from scipy.optimize import curve_fit

######################################
############## BINNING ###############
######################################

# action binning (same as run_angles.py)
edges = np.unique(np.concatenate([np.arange(0, 16, 0.5), np.arange(16, 33, 1), np.arange(32, 68, 4), np.array([128])]))
J_binning = [edges, edges, np.linspace(-5000, 3000, 81)]
nbin_J = [len(b) - 1 for b in J_binning]
J_vals = [0.5 * (b[1:] + b[:-1]) for b in J_binning]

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
    # living + remnant mass for the mid / +age / -age runs, and the observed counts. cut = True removes the overflow bin,
    # but only for runs on the default action grid (other grids have no overflow bin). Runs without _ep / _em get zero
    # age shifts, so their errors are Poisson only.
    out = {}
    for key in ["MJ", "MJr"]:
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

# Plot 11: surface mass density in |Z| < 2 kpc and exponential scale length fit over 5 < R < 15 kpc
#
# Uncertainties (positive upper, lower):
#  - Poisson: each action cell spreads its mass over many radii, so the annuli are correlated. The full covariance of the
#    annulus masses, C_jk = sum_c sigma_c^2 f_cj f_ck (f_cj = fraction of cell c's points in annulus j), is propagated
#    exactly through the (linear, in log Sigma) fit.
#  - systematic (age): the fit is redone on the actual +age and -age models; a scale length does not depend on the
#    normalisation, only on how the extra mass is distributed, so the signed shifts are used.
#  - per-annulus Sigma errors: sqrt(C_jj) and the shifts of the age models, combined in quadrature.
def calc_rscale(geo, ds, ds_poisson = None, ds_sys_ep = None, ds_sys_em = None,
                mh_min = 0, mh_max = 20, alpha = "all", n_step = 1, err = True, fit_range = (5, 15)):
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
        F   = cell_bin_fractions(R_c, ~np.isnan(R_c) & (np.abs(Z[i].ravel()) < 2), r_edges, n_angle)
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

def sigma_at(rscale, r0 = 8.35, unit = 1e-6):
    # surface mass density (and +/- errors) at radius r0 from a calc_rscale result; default unit Msol/kpc^2 -> Msol/pc^2
    rr, sigma, _, _, sigma_err, _ = rscale
    i = np.argmin(np.abs(rr - r0))
    return sigma[i] * unit, sigma_err[0][i] * unit, sigma_err[1][i] * unit

# Coverage diagnostic for the surface mass density profile (|Z| < 2 kpc): how well is the mass in each annulus constrained?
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
        F   = cell_bin_fractions(R_c, ~np.isnan(R_c) & (np.abs(Z[i].ravel()) < 2), r_edges, n_angle)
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

# Plot 12 (top): half-mass radius (cylindrical, |Z| < 2 kpc)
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
               mh = "all", alpha = "all", err = True, r_max = 25, n_rbins = 2500, dr_slope = 0.25):
    # dr_slope: half-width [kpc] of the window used to estimate dM/dr at r_1/2
    Z, n_angle = geo["Z"], geo["n_angle"]

    data = collapse(ds, mh, alpha)
    if err:
        data_poisson = collapse(ds_poisson, mh, alpha, quad = True)
        models = {"mid": data, "ep": data + collapse(ds_sys_ep, mh, alpha), "em": data - collapse(ds_sys_em, mh, alpha)}
    else:
        models = {"mid": data}

    r_edges   = np.linspace(0, r_max, n_rbins + 1)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])

    def geo_mask(i):
        R_c = cyl_R(geo, i).ravel()
        return R_c, (R_c > 0) & np.isfinite(R_c) & (np.abs(Z[i].ravel()) < 2)

    def rhalf_of(acc):
        cum = np.cumsum(acc)
        return np.interp(0.5 * cum[-1], cum, r_centers)

    # pass 1: radial mass histograms of the nominal (and +/- age) models
    acc = {k: np.zeros(n_rbins) for k in models}
    for i in range(data.shape[0]):
        R_c, gmask = geo_mask(i)
        if not gmask.any():
            continue
        for k, m in models.items():
            wc   = per_point(m[i], n_angle)
            mask = gmask & (wc > 0)
            acc[k] += np.histogram(R_c[mask], bins = r_edges, weights = wc[mask])[0]

    if err and acc["mid"].sum() == 0:
        return np.nan, np.nan, np.nan, np.nan

    rhalf = rhalf_of(acc["mid"])
    if not err:
        return rhalf, np.nan, np.nan, acc["mid"].sum()

    # systematic: signed shifts of the age models
    shifts = np.array([rhalf_of(acc["ep"]) - rhalf, rhalf_of(acc["em"]) - rhalf])
    sys_up = max(0, shifts.max())
    sys_dn = max(0, -shifts.min())

    # pass 2: Poisson, var(g) = sum_c sigma_c^2 (f_in,c - f_out,c)^2
    var_g = 0.
    for i in range(data.shape[0]):
        R_c, gmask = geo_mask(i)
        if not gmask.any():
            continue
        side  = np.where(gmask & (per_point(data[i], n_angle) > 0), np.where(R_c < rhalf, 1., -1.), 0.) # +1 in, -1 out, 0 not counted
        f_net = side.reshape(-1, n_angle).sum(axis = 1) / n_angle                                    # f_in - f_out per cell
        var_g += np.nansum((data_poisson[i].ravel() * f_net)**2)

    in_win = np.abs(r_centers - rhalf) < dr_slope
    dMdr   = acc["mid"][in_win].sum() / (2 * dr_slope)
    sigma_pois = np.sqrt(var_g) / (2 * dMdr) if dMdr > 0 else np.nan

    return rhalf, np.sqrt(sigma_pois**2 + sys_up**2), np.sqrt(sigma_pois**2 + sys_dn**2), acc["mid"].sum()

# Plot 12 (bottom): mass-weighted mean [M/H] vs R (|Z| < 2 kpc)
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
        F   = cell_bin_fractions(R_s, (np.abs(Z[i].ravel()) < 2) & ~np.isnan(R_s), r_edges, n_angle)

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

# vertical surface mass density (folded about Z = 0) and exponential scale height fit
#
# Uncertainties as in calc_rscale: the covariance of the folded |Z| bins (cells spread over many heights) is propagated
# through the fit, and the fit is redone on the +age / -age models. The fit is unweighted (as for the scale length): the
# Poisson errors are tiny next to the misfit of a single exponential, so weighting by them lets the core decide h_Z.
def calc_zscale(geo, ds, ds_poisson, ds_sys_ep, ds_sys_em, mh_min = 0, mh_max = 20, alpha = "all", n_step = 1,
                min_mass = 1e5):
    Z, n_angle = geo["Z"], geo["n_angle"]
    mh = slice(mh_min, mh_max)

    data         = collapse(ds, mh, alpha)
    data_poisson = collapse(ds_poisson, mh, alpha, quad = True)
    models       = {"mid": data, "ep": data + collapse(ds_sys_ep, mh, alpha), "em": data - collapse(ds_sys_em, mh, alpha)}

    z_edges      = np.arange(-10, 10 + n_step, n_step)
    z_centers    = 0.5 * (z_edges[:-1] + z_edges[1:])
    nbins_z      = len(z_centers)
    annulus_area = np.pi * 30**2

    acc = {k: np.zeros(nbins_z) for k in models}
    cov = np.zeros((nbins_z, nbins_z))

    for i in range(data.shape[0]):
        Z_c = Z[i].ravel()
        F   = cell_bin_fractions(Z_c, np.isfinite(Z_c), z_edges, n_angle)
        for k, m in models.items():
            acc[k] += F.T @ positive(m[i].ravel())
        s = np.where(data[i].ravel() > 0, np.nan_to_num(data_poisson[i].ravel()), 0.)
        cov += (F * s[:, None]**2).T @ F

    # skip poorly populated subsets (set min_mass = None for observed counts)
    if (min_mass is not None) and acc["mid"].sum() < min_mass:
        return np.nan

    sigma = np.where(acc["mid"] > 0, acc["mid"] / annulus_area, np.nan)
    sigma_up, sigma_dn = asym_err(np.sqrt(np.diag(cov)) / annulus_area,
                                  [(acc["ep"] - acc["mid"]) / annulus_area, (acc["em"] - acc["mid"]) / annulus_area])

    # fold about z = 0 (P sums the +z and -z bins)
    z_abs  = np.round(np.abs(z_centers), 6)
    z_fold = np.unique(z_abs)
    P      = (z_abs[None, :] == z_fold[:, None]).astype(float)
    acc_f  = {k: P @ v for k, v in acc.items()}
    cov_f  = P @ cov @ P.T

    zmask = acc_f["mid"] > 0
    m     = acc_f["mid"][zmask]
    cov_y = cov_f[np.ix_(zmask, zmask)] / np.outer(m, m) # covariance of log Sigma

    def fit(acc_k, ok, cov_y = None):
        # unweighted straight line in log Sigma: intercept = log Sigma0, slope = -1 / h_Z
        return linear_fit(z_fold[ok], np.log(acc_k[ok] / annulus_area), cov_y)

    (a, b), cov_p = fit(acc_f["mid"], zmask, cov_y)
    popt    = np.array([np.exp(a), -1 / b])
    hz_pois = np.sqrt(cov_p[1, 1]) / b**2

    shifts = [-1 / fit(acc_f[k], zmask & (acc_f[k] > 0))[0][1] - popt[1] for k in ["ep", "em"]]
    hz_up, hz_dn = asym_err(hz_pois, shifts)

    return z_centers, sigma, popt, [hz_up, hz_dn], [sigma_up, sigma_dn]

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
def calc_zhalf(geo, ds, mh = "all", alpha = "all", z_max = 10.0, n_zbins = 10000):
    # histogram-based CDF (instead of sorting every point); z_max / n_zbins set the resolution (1 pc by default)
    Z, n_angle = geo["Z"], geo["n_angle"]
    data = collapse(ds, mh, alpha)

    z_edges   = np.linspace(0, z_max, n_zbins + 1)
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
    acc_w     = np.zeros(n_zbins)

    for i in range(data.shape[0]):
        Z_c = np.minimum(np.abs(Z[i].ravel()), z_max) # |Z| > z_max goes in the last bin so the total mass is kept
        wc  = per_point(data[i], n_angle)

        mask = np.isfinite(Z_c) & (wc > 0)
        if not mask.any():
            continue
        acc_w += np.histogram(Z_c[mask], bins = z_edges, weights = wc[mask])[0]

    if acc_w.sum() == 0:
        return np.nan

    cum = np.cumsum(acc_w)
    return np.interp(0.5 * cum[-1], cum, z_centers)
