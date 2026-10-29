### import packages ###
import os
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"

import numpy as np
import gc
import time
import angles_utils
import multiprocessing

### set up ###
# slice by action
edges = np.concatenate([np.arange(0, 16, 0.5), np.arange(16, 33, 1), np.arange(32, 68, 4), np.array([128])])
edges = np.unique(edges)
J_binning = [edges, edges, np.linspace(-5000, 3000, 81)]
Jlims = np.array([[0, 32], [0, 32], [-5000, 3000]])
nbin_J = [len(J_binning[0])-1, len(J_binning[1])-1, len(J_binning[2])-1]

# Jlims = np.array([[0, 16], [0, 16], [-5000, 3000]])
# nbin_J = [4, 4, 4]
# Jdata = np.load("data/cut_data/Jdata_25_gap/J_hia_mh20.npy")
# Jdata_hist, J_binning = np.histogramdd(Jdata, bins = nbin_J, range = Jlims)

J_vals = [np.array([(J_binning[0][i] + J_binning[0][i+1]) / 2 for i in range(len(J_binning[0]) - 1)]),
          np.array([(J_binning[1][i] + J_binning[1][i+1]) / 2 for i in range(len(J_binning[1]) - 1)]),
          np.array([(J_binning[2][i] + J_binning[2][i+1]) / 2 for i in range(len(J_binning[2]) - 1)])]

# slice by metallicity
nbin_mh = 25
mh_binning = np.linspace(-2, 0.5, nbin_mh+1)
mh_binning = np.round(mh_binning, 1)
mh_vals = np.array([(mh_binning[i] + mh_binning[i+1]) / 2 for i in range(len(mh_binning) - 1)]) # mh_binning[:-1]

##############
NANG = 20
run = "37_mid"   # <number>_<mid / ep / em>: the suffix sets the age-metallicity relation used
##############
which_age = {"mid": "mid", "ep": "upper", "em": "lower"}[run.split("_")[1]]
print(f"run{run}: {which_age} ages", flush = True)

# cache isochrones
iso_cache = {}
for mm in range(nbin_mh):
    for alpha in ["loa", "hia", "gap"]:
        # get metallicity, predicted age
        mh, logage = angles_utils.get_isoparams(mm, mh_vals, alpha, which_age = which_age)
        
        # get isochrone
        iso_pd = angles_utils.get_iso(logage, mh, alpha, plot = 0)

        # convert to dict
        iso = {"EEP": iso_pd["EEP"].values,
               "Gaia_G_EDR3": iso_pd["Gaia_G_EDR3"].values,
               "Gaia_BP_EDR3": iso_pd["Gaia_BP_EDR3"].values,
               "Gaia_RP_EDR3": iso_pd["Gaia_RP_EDR3"].values,
               "WISE_W1": iso_pd["WISE_W1"].values,
               "WISE_W2": iso_pd["WISE_W2"].values,
               "[Fe/H]": iso_pd["[Fe/H]"].values,
               "log_Teff": iso_pd["log_Teff"].values,
               "log_g": iso_pd["log_g"].values,
               "weight": iso_pd["weight"].values,
               "nstarmstar_created": iso_pd["nstarmstar_created"].values,
               "nstarmstar_living": iso_pd["nstarmstar_living"].values,
               "nstarmstar_remnant": iso_pd["nstarmstar_remnant"].values}
        
        # save to cache
        iso_cache[(mm, alpha)] = iso

MJi = MJierr = MJ = MJerr = MJr = MJrerr = None
GOFchi2 = None
Ndat = SF = None
X = Y = Z = None
VX = VY = VZ = None
done = None

stat_shape = (nbin_J[0], nbin_J[1], nbin_J[2], nbin_mh, 3)
gof_shape  = stat_shape + (3,) # chi2 of the 1D angle projections (theta_r, theta_z, theta_phi)
map_shape  = (nbin_J[0], nbin_J[1], nbin_J[2], NANG ** 3)
done_shape = (nbin_J[0], nbin_J[1], nbin_J[2])

# run workers
def open_out(name, dtype, shape):
    path = f"output/run{run}/{name}.npy"
    if os.path.exists(path):
        arr = np.load(path, mmap_mode="r+")
        assert arr.shape == shape and arr.dtype == dtype, f"{path}: wrong shape/dtype"
        return arr
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)

def init_worker():
    global MJi, MJierr, MJ, MJerr, MJr, MJrerr
    global Ndat, SF, GOFchi2
    global X, Y, Z
    global VX, VY, VZ
    global done

    MJi = np.load(f"output/run{run}/MJi.npy", mmap_mode="r+")
    MJierr = np.load(f"output/run{run}/MJierr.npy", mmap_mode="r+")
    MJ = np.load(f"output/run{run}/MJ.npy", mmap_mode="r+")
    MJerr = np.load(f"output/run{run}/MJerr.npy", mmap_mode="r+")
    MJr = np.load(f"output/run{run}/MJr.npy", mmap_mode="r+")
    MJrerr = np.load(f"output/run{run}/MJrerr.npy", mmap_mode="r+")

    Ndat = np.load(f"output/run{run}/Ndat.npy", mmap_mode="r+")
    SF = np.load(f"output/run{run}/SF.npy", mmap_mode="r+")
    GOFchi2 = np.load(f"output/run{run}/GOFchi2.npy", mmap_mode="r+")

    X = np.load(f"output/run{run}/X.npy", mmap_mode="r+")
    Y = np.load(f"output/run{run}/Y.npy", mmap_mode="r+")
    Z = np.load(f"output/run{run}/Z.npy", mmap_mode="r+")

    VX = np.load(f"output/run{run}/VX.npy", mmap_mode="r+")
    VY = np.load(f"output/run{run}/VY.npy", mmap_mode="r+")
    VZ = np.load(f"output/run{run}/VZ.npy", mmap_mode="r+")

    done = np.load(f"output/run{run}/done.npy", mmap_mode="r+")

def run_met_bin(ii, jj, kk, mh_vals, mh_binning, nbin_J, J_binning, Jlims, J_vals):
    MJi_local   = np.zeros((nbin_mh, 3))
    MJierr_local= np.zeros((nbin_mh, 3))
    MJ_local    = np.zeros((nbin_mh, 3))
    MJerr_local = np.zeros((nbin_mh, 3))
    MJr_local   = np.zeros((nbin_mh, 3))
    MJrerr_local= np.zeros((nbin_mh, 3))

    Ndat_local  = np.zeros((nbin_mh, 3))
    SF_local    = np.zeros((nbin_mh, 3))
    GOFchi2_local = np.full((nbin_mh, 3, 3), np.nan)

    xv_local    = np.zeros((6, NANG**3)) # x, y, z, vx, vy, vz

    # no data in any metallicity / alpha bin: skip the orbit mapping and model (maps stay 0, masses NaN)
    if angles_utils.counts5d[ii, jj, kk].sum() == 0:
        MJi_local[:] = MJierr_local[:] = MJ_local[:] = MJerr_local[:] = MJr_local[:] = MJrerr_local[:] = np.nan
        return (MJ_local, MJerr_local, MJr_local, MJrerr_local, Ndat_local, SF_local, xv_local,
                MJi_local, MJierr_local, GOFchi2_local)

    # query dust for action
    action = [J_vals[0][ii], J_vals[1][jj], J_vals[2][kk]]
    coord, act_ang, xv_out, E = angles_utils.model_J_dust(action, J_binning = J_binning, J_bin = [ii, jj, kk], n_pixel = NANG, J_patch = NANG**3)

    # save action/angle reprojections
    if (coord == [0]): # agama failed
        return (MJ_local, MJerr_local, MJr_local, MJrerr_local, Ndat_local, SF_local, xv_local,
                MJi_local, MJierr_local, GOFchi2_local)

    xv_local[:] = xv_out[:, :6].T

    for mm in range(nbin_mh):
        for alpha in ["loa", "hia", "gap"]:
            # bin values
            aa = {"loa": 0, "hia": 1, "gap": 2}[alpha]

            # data
            T_hist = angles_utils.get_data_fast(ii, jj, kk, mm, alpha, J_vals, J_binning, mh_binning, Jlims, tbin = NANG, plot_cut = 0, plot_angle = 0)

            # J_masses rows: initial (created), living, remnant mass; columns: value, error
            sf_grid_sum = np.zeros_like(T_hist)
            if np.nansum(T_hist) == 0: # no data in bin
                J_masses = np.full((3, 2), np.nan)

            else:
                # get cached isochrone
                isochrone = iso_cache[(mm, alpha)]

                # model
                sf_grid_sum = angles_utils.model_J_sf(action, coord, act_ang, xv_out, E, isochrone, n_pixel = NANG, plot = 0)

                if np.nansum(sf_grid_sum) == 0: # data, but the model predicts no stars
                    J_masses = np.zeros((3, 2))

                else:
                    __, J_masses, __, gof = angles_utils.norm_factor(T_hist, sf_grid_sum, isochrone, action, tbin = NANG, plot = 0)
                    GOFchi2_local[mm, aa] = [gof[ax]["chi2"] for ax in range(3)]

            MJi_local[mm, aa], MJierr_local[mm, aa] = J_masses[0]
            MJ_local[mm, aa], MJerr_local[mm, aa]   = J_masses[1]
            MJr_local[mm, aa], MJrerr_local[mm, aa] = J_masses[2]

            Ndat_local[mm, aa]   = np.nansum(T_hist)
            SF_local[mm, aa]     = np.nansum(sf_grid_sum)

    gc.collect()
    return (MJ_local, MJerr_local, MJr_local, MJrerr_local, Ndat_local, SF_local, xv_local,
            MJi_local, MJierr_local, GOFchi2_local)

def create_vals(n_ii, n_jj, n_kk):
    # every (Jr, Jz, Jphi) bin as one task
    return [tuple(idx) for idx in np.ndindex(n_ii, n_jj, n_kk)]

def run_loop(output):
    ii, jj, kk = output

    if done[ii, jj, kk]:
        return ii, jj, kk

    res = run_met_bin(ii, jj, kk, mh_vals, mh_binning, nbin_J, J_binning, Jlims, J_vals)

    MJ[ii, jj, kk]    = res[0]
    MJerr[ii, jj, kk] = res[1]
    MJr[ii, jj, kk]   = res[2]
    MJrerr[ii, jj, kk]= res[3]

    Ndat[ii, jj, kk]  = res[4]
    SF[ii, jj, kk] = res[5]

    X[ii, jj, kk], Y[ii, jj, kk], Z[ii, jj, kk] = res[6][:3]
    VX[ii, jj, kk], VY[ii, jj, kk], VZ[ii, jj, kk] = res[6][3:]

    MJi[ii, jj, kk]    = res[7]
    MJierr[ii, jj, kk] = res[8]
    GOFchi2[ii, jj, kk] = res[9]

    done[ii, jj, kk] = 1

    return ii, jj, kk

if __name__ == "__main__":
    multiprocessing.set_start_method("fork")

    angles_utils.index_data(J_binning, mh_binning, nbin_J, nbin_mh)
    angles_utils.init_dust()
    angles_utils.init_agama()

    n = 64
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() # CPUs this job may use
    print(f"{n} workers, {n_cpu} CPUs available to this job", flush = True)
    os.makedirs(f"output/run{run}", exist_ok = True)
    MJi   = open_out("MJi",   np.float64, stat_shape)
    MJierr= open_out("MJierr", np.float64, stat_shape)
    MJ    = open_out("MJ",    np.float64, stat_shape)
    MJerr = open_out("MJerr", np.float64, stat_shape)
    MJr   = open_out("MJr", np.float64, stat_shape)
    MJrerr= open_out("MJrerr", np.float64, stat_shape)
    
    Ndat  = open_out("Ndat",  np.float64, stat_shape)
    SF = open_out("SF", np.float64, stat_shape)
    GOFchi2 = open_out("GOFchi2", np.float32, gof_shape)

    X = open_out("X", np.float32, map_shape)
    Y = open_out("Y", np.float32, map_shape)
    Z = open_out("Z", np.float32, map_shape)

    VX = open_out("VX", np.float32, map_shape)
    VY = open_out("VY", np.float32, map_shape)
    VZ = open_out("VZ", np.float32, map_shape)

    done = open_out("done", np.uint8, done_shape)

    # tasks are single (Jr, Jz, Jphi) bins, i.e. nbin_J[2] times smaller than the old (Jr, Jz) tasks, so workers are
    # recycled after nbin_J[2] times as many tasks as before (20) to keep the same memory cadence
    with multiprocessing.Pool(processes = n, initializer = init_worker, maxtasksperchild = 20 * nbin_J[2]) as pool:
        loop_vals = [v for v in create_vals(nbin_J[0], nbin_J[1], nbin_J[2]) if not done[v]] # skip bins finished in an earlier run

        # progress is weighted by the expected cost of each bin: empty bins are free, a bin with data costs about
        # 8 cells' worth of model_J_sf for the orbit mapping + dust, plus 1 per data cell
        ncell = (angles_utils.counts5d.reshape(*nbin_J, -1) > 0).sum(-1)
        cost = np.where(ncell > 0, 8 + ncell, 0)
        cost_total = sum(cost[v] for v in loop_vals)
        n_data = sum(ncell[v] > 0 for v in loop_vals)
        print(f"{len(loop_vals)} bins to run, {n_data} with data", flush=True)

        t0 = t_print = time.time()
        cost_done = n_data_done = 0
        for count, (ii, jj, kk) in enumerate(pool.imap_unordered(run_loop, loop_vals), start=1):
            cost_done += cost[ii, jj, kk]
            n_data_done += ncell[ii, jj, kk] > 0
            if time.time() - t_print > 600 or count == len(loop_vals): # every 10 minutes
                t_print = time.time()
                elapsed = t_print - t0
                frac = cost_done / cost_total if cost_total else 1
                left = elapsed * (1 - frac) / frac if frac else np.nan
                print(f"[{time.strftime('%m-%d %H:%M')}] {100 * frac:5.1f}% | bins with data {n_data_done}/{n_data} | "
                      f"all bins {count}/{len(loop_vals)} | elapsed {elapsed / 3600:.1f} h | ~{left / 3600:.1f} h left | "
                      f"{elapsed * n / max(n_data_done, 1):.0f} s per bin with data per worker | load {os.getloadavg()[0]:.0f}", flush=True)
        
    # explicit flush before trusting the file on disk
    for arr in (MJi, MJierr, MJ, MJerr, MJr, MJrerr, Ndat, SF, GOFchi2, X, Y, Z, VX, VY, VZ):
        arr.flush()
            
    print(np.nansum(MJ) / 1e10)