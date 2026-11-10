# Compute and save every profile plotted in 4.3-plots-results2.ipynb for one run.
#
#   python profiles.py run36            (only computes profiles not yet in mw_profiles/run36/)
#   python profiles.py run36 --force    (recomputes everything)
#
# reads output/<run>_{mid,ep,em}/ and writes mw_profiles/<run>/*.npy

import os
import sys
import time
import numpy as np

import profile_utils as pu
from profile_utils import to_obj_array

# Plot 12, points saved as NaN: r_1/2 vs [M/H] for [M/H] bins with less model mass than MIN_MASS [Msun], <[M/H]> vs R
# for R bins where the Plot 11 surface mass density of the same population is below MIN_SIGMA [Msun / kpc^2]
MIN_MASS  = 1e7
MIN_SIGMA = 5e4
# Plot 13, z_1/2(R) points saved as NaN where the curve's own Plot 11 surface mass density (total / low-alpha /
# high-alpha, or each [M/H] range) is below MIN_SIGMA_Z [Msun / kpc^2]
MIN_SIGMA_Z = 5e4
# Plots 12 / 13: number of Monte Carlo draws (and seed) for the r_1/2 and z_1/2 errors (pu.mc_rhalf / pu.mc_zhalf)
N_MC    = 100
MC_SEED = 42

def make_profiles(run, out_dir = None, n_jr = None, force = False, d = None, geo = None):
    # n_jr: only use the first n_jr J_r slices (quick test runs)
    # d, geo: mass arrays (as from pu.load_run) and geometry (as from pu.load_reprojection) to use instead of loading run
    out_dir = out_dir or f"mw_profiles/{run}"
    os.makedirs(out_dir, exist_ok = True)
    t0 = time.time()

    def save(name, obj):
        np.save(f"{out_dir}/{name}.npy", obj)
        print(f"[{time.time() - t0:7.0f} s] saved {name}", flush = True)

    def todo(*names):
        # True if any of these profiles still has to be made
        missing = [n for n in names if not os.path.exists(f"{out_dir}/{n}.npy")]
        if not (force or missing):
            print(f"skip {', '.join(names)} (already saved)", flush = True)
        return force or bool(missing)

    d   = pu.load_run(run) if d is None else d
    geo = pu.load_reprojection(run) if geo is None else geo
    if n_jr is not None:
        d   = {k: v[:n_jr] for k, v in d.items()}
        geo = {k: (v[:n_jr] if k != "n_angle" else v) for k, v in geo.items()}

    MJ, MJerr, MJep, MJem, Ndat = d["MJ"], d["MJerr"], d["MJep"], d["MJem"], d["Ndat"]
    err = (MJerr, MJep, MJem)

    ### Plot 9: data vs model spatial comparison ###
    if todo("9_hist_XY", "9_hist_XZ"):
        hist_XY, hist_XZ = pu.hist_xy_xz(geo, MJ)
        save("9_hist_XY", hist_XY)
        save("9_hist_XZ", hist_XZ)

    ### Plot 10: edge-on spatial distribution ###
    if todo("10_hists"):
        save("10_hists", pu.hist_xz_mh_alpha(geo, MJ, mh_idx = [10, 15, 20, 25]))

    ### Plot 11: surface mass density + scale length ###
    for name, mh_min, alpha in [("all", 0, "all"), ("loa", 10, 0), ("hia", 10, 1)]:
        if todo(f"rscale_{name}"):
            save(f"rscale_{name}", to_obj_array(pu.calc_rscale(geo, MJ, *err, mh_min = mh_min, mh_max = 25, alpha = alpha, n_step = 0.5)))

    # remnant (_rem), initial (_init) and living + remnant (_lr) mass of each population: their scale-length fits give the
    # extrapolated exponentials whose difference to the direct masses is added to the mass errors (and Fig. 14 / 15 use
    # all_lr). A cell's living and remnant mass share their fractional error and age model, so their errors add linearly
    lr_keys = {"rem":  (d["MJr"], (d["MJrerr"], d["MJrep"], d["MJrem"])),
               "init": (d["MJi"], (d["MJierr"], d["MJiep"], d["MJiem"])),
               "lr":   (MJ + d["MJr"], (MJerr + d["MJrerr"], MJep + d["MJrep"], MJem + d["MJrem"]))} if "MJi" in d else \
              {"rem":  (d["MJr"], (d["MJrerr"], d["MJrep"], d["MJrem"])),
               "lr":   (MJ + d["MJr"], (MJerr + d["MJrerr"], MJep + d["MJrep"], MJem + d["MJrem"]))} # runs without initial mass
    for kind, (mass, mass_err) in lr_keys.items():
        for name, mh_min, alpha in [("all", 0, "all"), ("loa", 10, 0), ("hia", 10, 1)]:
            if todo(f"rscale_{name}_{kind}"):
                save(f"rscale_{name}_{kind}", to_obj_array(pu.calc_rscale(geo, mass, *mass_err, mh_min = mh_min, mh_max = 25, alpha = alpha, n_step = 0.5)))

    for k, (mh_min, mh_max) in enumerate([(0, 5), (5, 10), (10, 15), (15, 20), (20, 25)]):
        if todo(f"rscale_all_mh{k+1}"):
            save(f"rscale_all_mh{k+1}", to_obj_array(pu.calc_rscale(geo, MJ, *err, mh_min = mh_min, mh_max = mh_max, alpha = "all", n_step = 0.5)))
    for k, (mh_min, mh_max) in enumerate([(10, 15), (15, 20), (20, 25)]):
        for name, alpha in [("loa", 0), ("hia", 1)]:
            if todo(f"rscale_{name}_mh{k+1}"):
                save(f"rscale_{name}_mh{k+1}", to_obj_array(pu.calc_rscale(geo, MJ, *err, mh_min = mh_min, mh_max = mh_max, alpha = alpha, n_step = 0.5)))

    ### Coverage diagnostic for the surface mass density (dict, load with allow_pickle = True and .item()) ###
    for name, mh_min, alpha in [("all", 0, "all"), ("loa", 10, 0), ("hia", 10, 1)]:
        if todo(f"coverage_{name}"):
            save(f"coverage_{name}", pu.calc_coverage(geo, MJ, Ndat, MJerr, mh_min = mh_min, mh_max = 25, alpha = alpha, n_step = 0.5))

    ### Plot 12: half-mass radius + metallicity gradient ###
    # (cells x R bins) geometry matrix shared by every calc_rhalf call below, built only if one of them still has to run
    rhalf_names = [f"rhalf_{n}{s}" for n in ["tot", "loa", "hia"] for s in ["", "_dat"]] + \
                  [f"rhalf_mh_{n}{s}" for n in ["tot", "loa", "hia"] for s in ["", "_dat"]]
    A_R = pu.rbin_matrix(geo) if (force or any(not os.path.exists(f"{out_dir}/{n}.npy") for n in rhalf_names)) else None

    # model r_1/2 with Monte Carlo errors (pu.mc_rhalf): all populations and [M/H] bins from the same N_MC draws.
    # rows of mc_r: tot, loa, hia (all [M/H]), then [M/H] bins 10-24 for tot, loa, hia
    pops = [("tot", "all"), ("loa", 0), ("hia", 1)]
    rhalf_mc = None
    if todo(*[f"rhalf_{n}" for n, _ in pops], *[f"rhalf_mh_{n}" for n, _ in pops]):
        specs = [("all", alpha) for _, alpha in pops] + [(jj, alpha) for _, alpha in pops for jj in range(10, 25)]
        mc_r, mc_mass = pu.mc_rhalf(geo, d, specs, n_draws = N_MC, seed = MC_SEED, A = A_R)
        print(f"[{time.time() - t0:7.0f} s] r_1/2 Monte Carlo done ({N_MC} draws)", flush = True)
        rhalf_mc = np.array([np.append(pu.mc_err(mc_r[s]), mc_mass[s]) for s in range(len(specs))]) # (n_specs, 4)

    for p, (name, alpha) in enumerate(pops):
        if todo(f"rhalf_{name}"):
            save(f"rhalf_{name}",     to_obj_array(tuple(rhalf_mc[p])))
        if todo(f"rhalf_{name}_dat"):
            save(f"rhalf_{name}_dat", to_obj_array(pu.calc_rhalf(geo, Ndat, mh = "all", alpha = alpha, err = False, A = A_R)))

    # per single [M/H] bin (bins 10-24)
    for p, (name, alpha) in enumerate(pops):
        if not todo(f"rhalf_mh_{name}", f"rhalf_mh_{name}_dat"):
            continue
        # (4, 15): r_1/2, +err, -err, mass (the saved file if only the _dat profile is being remade)
        rhalf_mh = rhalf_mc[3 + 15 * p : 3 + 15 * (p + 1)].T.copy() if rhalf_mc is not None else np.load(f"{out_dir}/rhalf_mh_{name}.npy")
        rhalf_mh_dat = np.zeros(15)
        for ii, jj in enumerate(range(10, 25)):
            rhalf_mh_dat[ii] = pu.calc_rhalf(geo, Ndat, mh = jj, alpha = alpha, err = False, A = A_R)[0]
        low = ~(rhalf_mh[3] > MIN_MASS) # row 3: model mass in the bin (|Z| < pu.Z_MAX); the data follow the model's mask
        rhalf_mh[:3, low] = np.nan
        rhalf_mh_dat[low] = np.nan
        save(f"rhalf_mh_{name}", rhalf_mh)
        save(f"rhalf_mh_{name}_dat", rhalf_mh_dat)

    for suffix, alpha, rname in [("", "all", "all"), ("_loa", 0, "loa"), ("_hia", 1, "hia")]:
        if not todo(f"mh_grad{suffix}", f"mh_grad_dat{suffix}"):
            continue
        grad     = list(pu.calc_mh_gradient(geo, MJ, *err, alpha = alpha, n_step = 1))
        grad_dat = list(pu.calc_mh_gradient(geo, Ndat, alpha = alpha, n_step = 1, err = False))
        # R bins where Sigma (rscale_<rname> above, rebinned to these bins) is below MIN_SIGMA: <[M/H]>, its errors and the
        # age-model profiles NaN, so get_gradient leaves them out of the fit too (the covariance is kept); data the same
        sigma = pu.sigma_in_bins(np.load(f"{out_dir}/rscale_{rname}.npy", allow_pickle = True), grad[0])
        low   = ~(sigma > MIN_SIGMA)
        for k in [1, 2, 3, 6, 7]:
            grad[k] = np.where(low, np.nan, grad[k])
        grad_dat[1] = np.where(low, np.nan, grad_dat[1])
        save(f"mh_grad{suffix}",     to_obj_array(grad))
        save(f"mh_grad_dat{suffix}", to_obj_array(grad_dat))

    ### Plot 13: vertical half-mass height ###
    # rows: r_centers, total, low-alpha, high-alpha
    r_edges   = np.arange(0, 20 + 1, 1)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    alphas    = [("all", "all"), (0, "loa"), (1, "hia")]
    # True where the Plot 11 Sigma of rscale_<rname> (rebinned to these R bins) is above min_sigma, so z_1/2 is kept
    keep_z = lambda rname, min_sigma: pu.sigma_in_bins(np.load(f"{out_dir}/rscale_{rname}.npy", allow_pickle = True), r_centers) > min_sigma
    # Plot 11 profile of [M/H] range k (low- / high-alpha only have them for [M/H] > -1; below, the population's is used)
    rname_mh = lambda rname, k: f"{rname}_mh{k + 1}" if rname == "all" else (f"{rname}_mh{k - 1}" if k >= 2 else rname)
    if todo("zhalf_vs_R"):
        zhalf_vs_R = [r_centers]
        zhalf_vs_R += [np.where(keep_z(rname, MIN_SIGMA_Z), pu.calc_zhalf_vs_R(geo, MJ, alpha = alpha, r_edges = r_edges)[1], np.nan) for alpha, rname in alphas]
        save("zhalf_vs_R", np.array(zhalf_vs_R))

    # shape (3, 5, n_R): total / low-alpha / high-alpha x [M/H] ranges
    mh_bins = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 25)]
    if todo("zhalf_mh_vs_R"):
        save("zhalf_mh_vs_R", np.array([[np.where(keep_z(rname_mh(rname, k), MIN_SIGMA_Z),
                                                  pu.calc_zhalf_vs_R(geo, MJ, mh_min = mh_min, mh_max = mh_max, alpha = alpha, r_edges = r_edges)[1], np.nan)
                                         for k, (mh_min, mh_max) in enumerate(mh_bins)] for alpha, rname in alphas]))

    # rows: total, low-alpha, high-alpha; columns: z_1/2, +err, -err (Monte Carlo, same draws as r_1/2). An older zhalf.npy
    # without errors (shape (3,)) is remade
    old_zhalf = os.path.exists(f"{out_dir}/zhalf.npy") and np.load(f"{out_dir}/zhalf.npy").ndim == 1
    if todo("zhalf") or old_zhalf:
        mc_z = pu.mc_zhalf(geo, d, [("all", alpha) for alpha in ["all", 0, 1]], n_draws = N_MC, seed = MC_SEED)
        save("zhalf", np.array([pu.mc_err(x) for x in mc_z]))
    # rows: total, low-alpha, high-alpha; columns: z_1/2 direct, z_1/2 with the mass inside 5 kpc replaced by the extrapolated
    # exponential at the z_1/2 of 5 < R < 6 kpc (pu.calc_zhalf_extrapolated; the one-sided systematic is added in 4.3-plots-results2)
    if todo("zhalf_exp"):
        save("zhalf_exp", np.array([pu.calc_zhalf_extrapolated(geo, MJ, mh = "all", alpha = alpha) for alpha in ["all", 0, 1]]))

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    make_profiles(args[0] if args else "run36", force = "--force" in sys.argv)
