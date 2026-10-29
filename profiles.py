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
    for name, alpha in [("tot", "all"), ("loa", 0), ("hia", 1)]:
        if todo(f"rhalf_{name}"):
            save(f"rhalf_{name}",     to_obj_array(pu.calc_rhalf(geo, MJ, *err, mh = "all", alpha = alpha)))
        if todo(f"rhalf_{name}_dat"):
            save(f"rhalf_{name}_dat", to_obj_array(pu.calc_rhalf(geo, Ndat, mh = "all", alpha = alpha, err = False)))

    # per single [M/H] bin (bins 10-24)
    for name, alpha in [("tot", "all"), ("loa", 0), ("hia", 1)]:
        if not todo(f"rhalf_mh_{name}", f"rhalf_mh_{name}_dat"):
            continue
        rhalf_mh     = np.zeros((4, 15))
        rhalf_mh_dat = np.zeros(15)
        for ii, jj in enumerate(range(10, 25)):
            rhalf_mh[:, ii]  = pu.calc_rhalf(geo, MJ, *err, mh = jj, alpha = alpha)
            rhalf_mh_dat[ii] = pu.calc_rhalf(geo, Ndat, mh = jj, alpha = alpha, err = False)[0]
        save(f"rhalf_mh_{name}", rhalf_mh)
        save(f"rhalf_mh_{name}_dat", rhalf_mh_dat)

    for suffix, alpha in [("", "all"), ("_loa", 0), ("_hia", 1)]:
        if todo(f"mh_grad{suffix}"):
            save(f"mh_grad{suffix}",     to_obj_array(pu.calc_mh_gradient(geo, MJ, *err, alpha = alpha, n_step = 1)))
        if todo(f"mh_grad_dat{suffix}"):
            save(f"mh_grad_dat{suffix}", to_obj_array(pu.calc_mh_gradient(geo, Ndat, alpha = alpha, n_step = 1, err = False)))

    ### Plot 13: scale height + vertical half-mass height ###
    for name, mh_min, alpha in [("tot", 0, "all"), ("loa", 10, 0), ("hia", 10, 1)]:
        if todo(f"zscale_{name}"):
            save(f"zscale_{name}", to_obj_array(pu.calc_zscale(geo, MJ, *err, mh_min = mh_min, mh_max = 25, alpha = alpha, n_step = 0.1)))

    # rows: r_centers, total, low-alpha, high-alpha
    r_edges = np.arange(0, 20 + 1, 1)
    if todo("zhalf_vs_R"):
        zhalf_vs_R = [0.5 * (r_edges[:-1] + r_edges[1:])]
        zhalf_vs_R += [pu.calc_zhalf_vs_R(geo, MJ, alpha = alpha, r_edges = r_edges)[1] for alpha in ["all", 0, 1]]
        save("zhalf_vs_R", np.array(zhalf_vs_R))

    # shape (3, 5, n_R): total / low-alpha / high-alpha x [M/H] ranges
    mh_bins = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 25)]
    if todo("zhalf_mh_vs_R"):
        save("zhalf_mh_vs_R", np.array([[pu.calc_zhalf_vs_R(geo, MJ, mh_min = mh_min, mh_max = mh_max, alpha = alpha, r_edges = r_edges)[1]
                                         for (mh_min, mh_max) in mh_bins] for alpha in ["all", 0, 1]]))

    # total, low-alpha, high-alpha
    if todo("zhalf"):
        save("zhalf", np.array([pu.calc_zhalf(geo, MJ, mh = "all", alpha = alpha) for alpha in ["all", 0, 1]]))

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    make_profiles(args[0] if args else "run36", force = "--force" in sys.argv)
