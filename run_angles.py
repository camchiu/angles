### import packages ###
import os
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"

import sys
import time
import numpy as np
import gc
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
# usage: python run_angles.py [run], e.g. 37_mid (default), 37_ep, 37_em; the suffix sets the age-metallicity relation
# used ("ep"/"em": upper/lower age systematics), and outputs go to output/run{run}
run = sys.argv[1] if len(sys.argv) > 1 else "37_mid"
assert run.count("_") == 1 and run.split("_")[1] in ("mid", "ep", "em"), f"run name {run}: expected <number>_<mid/ep/em>"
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
        iso["ext_table"] = angles_utils.ext_table(iso) # extinction of every isochrone point on the E grid (fast path)

        # save to cache
        iso_cache[(mm, alpha)] = iso

# The action and angle draws of action bin (ii, jj, kk) come from a numpy Generator seeded with (RNG_SEED, ii, jj, kk).
# Results then do not depend on which worker runs a bin or in what order, a resumed run reproduces the bins it redoes,
# and forked workers no longer share the parent's global random state (with fork, every worker started from the same
# state, so different bins drew identical random numbers and their Monte Carlo errors were correlated).
RNG_SEED = 37

# wall time per action column (ii, jj) by stage, saved to timing.npy: torus mapping and coordinates, dust query,
# selection function, data histograms and normalisation
TIMING_STAGES = ("orbit", "dust", "selection", "data")

MJi = MJierr = MJ = MJerr = MJr = MJrerr = None
GOFchi2 = None
Ndat = SF = None
X = Y = Z = None
VX = VY = VZ = None
done = None
TIMING = None

stat_shape = (nbin_J[0], nbin_J[1], nbin_J[2], nbin_mh, 3)
gof_shape  = stat_shape + (3,) # chi2 of the 1D angle projections (theta_r, theta_z, theta_phi)
map_shape  = (nbin_J[0], nbin_J[1], nbin_J[2], NANG ** 3)
done_shape = (nbin_J[0], nbin_J[1])
timing_shape = (nbin_J[0], nbin_J[1], len(TIMING_STAGES))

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
    global done, TIMING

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
    TIMING = np.load(f"output/run{run}/timing.npy", mmap_mode="r+")

def run_met_bin(ii, jj, mh_vals, mh_binning, nbin_J, J_binning, Jlims, J_vals):
    MJi_local   = np.zeros((nbin_J[2], nbin_mh, 3))
    MJierr_local= np.zeros((nbin_J[2], nbin_mh, 3))
    MJ_local    = np.zeros((nbin_J[2], nbin_mh, 3))
    MJerr_local = np.zeros((nbin_J[2], nbin_mh, 3))
    MJr_local   = np.zeros((nbin_J[2], nbin_mh, 3))
    MJrerr_local= np.zeros((nbin_J[2], nbin_mh, 3))

    Ndat_local  = np.zeros((nbin_J[2], nbin_mh, 3))
    SF_local    = np.zeros((nbin_J[2], nbin_mh, 3))
    GOFchi2_local = np.full((nbin_J[2], nbin_mh, 3, 3), np.nan)

    X_local     = np.zeros((nbin_J[2], NANG**3))
    Y_local     = np.zeros((nbin_J[2], NANG**3))
    Z_local     = np.zeros((nbin_J[2], NANG**3))
    VX_local    = np.zeros((nbin_J[2], NANG**3))
    VY_local    = np.zeros((nbin_J[2], NANG**3))
    VZ_local    = np.zeros((nbin_J[2], NANG**3))

    timer = {stage: 0. for stage in TIMING_STAGES}

    for kk in range(nbin_J[2]):
        # An action bin with no star in any population gets no mass, so its orbit model is not needed: skip the torus
        # mapping and the dust query (about two thirds of all bins). Its outputs are those of an empty bin (masses NaN,
        # Ndat and SF 0, goodness of fit NaN); its reprojection maps stay 0, as for a bin whose torus mapping fails.
        if angles_utils.counts5d[ii, jj, kk].sum() == 0:
            for arr in (MJi_local, MJierr_local, MJ_local, MJerr_local, MJr_local, MJrerr_local):
                arr[kk] = np.nan
            continue

        # query dust for action
        action = [J_vals[0][ii], J_vals[1][jj], J_vals[2][kk]]
        # one independent action tuple per angle cell (J_patch = NANG**3): averages P over the action bin with
        # NANG**3 draws, and makes the cells independent, which model_sum_variance (MJerr) assumes
        rng = np.random.default_rng([RNG_SEED, ii, jj, kk])
        coord, act_ang, xv_out, E = angles_utils.model_J_dust(action, J_binning = J_binning, J_bin = [ii, jj, kk], n_pixel = NANG, J_patch = NANG**3,
                                                              rng = rng, timer = timer)

        # save action/angle reprojections
        if (coord == [0]): # agama failed
            continue

        else:
            X_local[kk, :]  = xv_out[:, 0]
            Y_local[kk, :]  = xv_out[:, 1]
            Z_local[kk, :]  = xv_out[:, 2]
            VX_local[kk, :] = xv_out[:, 3]
            VY_local[kk, :] = xv_out[:, 4]
            VZ_local[kk, :] = xv_out[:, 5]

            # sky position, distance modulus, map healpixel and E cell of each orbit point, shared by all populations
            t0 = time.perf_counter()
            geom = angles_utils.bin_geometry(coord, xv_out, E) if angles_utils.FAST_SF else None
            angles_utils.add_time(timer, "selection", t0)

            for mm in range(nbin_mh):
                for alpha in ["loa", "hia", "gap"]:
                    # bin values
                    aa = {"loa": 0, "hia": 1, "gap": 2}[alpha]

                    # data
                    t0 = time.perf_counter()
                    T_hist = angles_utils.get_data_fast(ii, jj, kk, mm, alpha, J_vals, J_binning, mh_binning, Jlims, tbin = NANG, plot_cut = 0, plot_angle = 0)
                    t0 = angles_utils.add_time(timer, "data", t0)

                    # J_masses rows: initial (created), living, remnant mass; columns: value, error
                    sf_grid_sum = np.zeros_like(T_hist)
                    if np.nansum(T_hist) == 0: # no data in bin
                        J_masses = np.full((3, 2), np.nan)

                    else:
                        # get cached isochrone
                        isochrone = iso_cache[(mm, alpha)]

                        # model
                        sf_grid_sum = angles_utils.model_J_sf(action, coord, act_ang, xv_out, E, isochrone, n_pixel = NANG, plot = 0,
                                                              mh_bin = mh_vals[mm], # [M/H] dependence of abundance completeness
                                                              geom = geom)
                        t0 = angles_utils.add_time(timer, "selection", t0)

                        if np.nansum(sf_grid_sum) == 0: # data, but the model predicts no stars
                            J_masses = np.zeros((3, 2))

                        else:
                            __, J_masses, __, gof = angles_utils.norm_factor(T_hist, sf_grid_sum, isochrone, action, tbin = NANG, plot = 0)
                            GOFchi2_local[kk, mm, aa] = [gof[ax]["chi2"] for ax in range(3)]
                        angles_utils.add_time(timer, "data", t0)

                    MJi_local[kk, mm, aa], MJierr_local[kk, mm, aa] = J_masses[0]
                    MJ_local[kk, mm, aa], MJerr_local[kk, mm, aa]   = J_masses[1]
                    MJr_local[kk, mm, aa], MJrerr_local[kk, mm, aa] = J_masses[2]

                    Ndat_local[kk, mm, aa]   = np.nansum(T_hist)
                    SF_local[kk, mm, aa]     = np.nansum(sf_grid_sum)

    gc.collect()
    timing = np.array([timer[stage] for stage in TIMING_STAGES])
    return (MJ_local, MJerr_local, MJr_local, MJrerr_local, Ndat_local, SF_local, X_local, Y_local, Z_local, VX_local, VY_local, VZ_local,
            MJi_local, MJierr_local, GOFchi2_local, timing)

def create_vals(n_ii, n_jj):
    # create vals
    ii_tile = np.repeat(np.arange(0, n_ii), n_jj, axis = 0).reshape(-1, 1)
    jj_tile = np.tile(np.arange(0, n_jj), (n_ii, 1)).reshape(-1, 1)
    
    # populate arrays
    output = np.hstack([ii_tile, jj_tile])
    output = [tuple(row) for row in output]

    return output

def run_loop(output):
    ii, jj = output[0], output[1]

    if done[ii, jj]:
        return ii, jj
    
    print(f"START {ii} {jj}", flush=True)

    res = run_met_bin(ii, jj, mh_vals, mh_binning, nbin_J, J_binning, Jlims, J_vals)

    MJ[ii, jj]    = res[0]
    MJerr[ii, jj] = res[1]
    MJr[ii, jj]   = res[2]
    MJrerr[ii, jj]= res[3]

    Ndat[ii, jj]  = res[4]
    SF[ii, jj] = res[5]

    X[ii, jj] = res[6]
    Y[ii, jj] = res[7]
    Z[ii, jj] = res[8]

    VX[ii, jj] = res[9]
    VY[ii, jj] = res[10]
    VZ[ii, jj] = res[11]

    MJi[ii, jj]    = res[12]
    MJierr[ii, jj] = res[13]
    GOFchi2[ii, jj] = res[14]
    TIMING[ii, jj] = res[15]

    done[ii, jj] = 1

    print(f"DONE {ii} {jj} [s] " + " ".join(f"{stage} {t:.1f}" for stage, t in zip(TIMING_STAGES, res[15])), flush=True)

    return ii, jj

if __name__ == "__main__":
    multiprocessing.set_start_method("fork")

    angles_utils.index_data(J_binning, mh_binning, nbin_J, nbin_mh)
    angles_utils.init_dust()
    angles_utils.init_agama()

    # worker processes: ANGLES_NPROC (default 64)
    n = int(os.environ.get("ANGLES_NPROC", 64))

    # ANGLES_COLUMNS="ii,jj;ii,jj;..." runs only those action columns (timing and regression tests); use a separate
    # run name for such tests, since a later full run in the same directory would resume them
    columns = os.environ.get("ANGLES_COLUMNS", "").strip()
    if columns:
        columns = [tuple(int(v) for v in c.split(",")) for c in columns.split(";") if c.strip()]
        assert all(len(c) == 2 and 0 <= c[0] < nbin_J[0] and 0 <= c[1] < nbin_J[1] for c in columns), \
            f"ANGLES_COLUMNS: expected 'ii,jj;ii,jj' with 0 <= ii < {nbin_J[0]}, 0 <= jj < {nbin_J[1]}"
        print(f"ANGLES_COLUMNS: running {len(columns)} action columns only", flush = True)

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
    TIMING = open_out("timing", np.float64, timing_shape)
    if done.any(): # outputs are resumed, not overwritten: an old run directory would silently be reused
        print(f"RESUMING output/run{run}: {int(done.sum())} of {done.size} action columns already done", flush = True)

    with multiprocessing.Pool(processes = n, initializer = init_worker, maxtasksperchild = 20) as pool:
        loop_vals = columns if columns else create_vals(nbin_J[0], nbin_J[1])

        for count, (ii, jj) in enumerate(pool.imap_unordered(run_loop, loop_vals), start=1):
            print(f"Finished {count}/{len(loop_vals)}: {ii} {jj}", flush=True)

    # explicit flush before trusting the file on disk
    for arr in (MJi, MJierr, MJ, MJerr, MJr, MJrerr, Ndat, SF, GOFchi2, X, Y, Z, VX, VY, VZ, TIMING):
        arr.flush()

    total = TIMING.sum(axis = (0, 1))
    print("core time by stage [h]: " + " ".join(f"{stage} {t / 3600:.1f}" for stage, t in zip(TIMING_STAGES, total)), flush = True)
    print(np.nansum(MJ) / 1e10)