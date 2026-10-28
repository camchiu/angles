### import packages ###
import os
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"

import sys
import numpy as np
import gc
import angles_utils
import multiprocessing

# usage: python run_angles.py [mid|lower|upper] [run name]
# age percentile of the age-metallicity relation ("mid" is the production run; "lower"/"upper" are the age
# systematics, previously run36_em/run36_ep), and the output directory output/run{run name}
WHICH_AGE = sys.argv[1] if len(sys.argv) > 1 else "mid"
assert WHICH_AGE in ("lower", "mid", "upper"), f"unknown age choice {WHICH_AGE}"
RUN_NAME = sys.argv[2] if len(sys.argv) > 2 else "37_" + {"lower": "em", "mid": "mid", "upper": "ep"}[WHICH_AGE]

### set up ###
# slice by action
edges = np.concatenate([np.arange(0, 16, 0.5), np.arange(16, 33, 1), np.arange(32, 68, 4), np.array([128])])
edges = np.unique(edges)
Jdata = np.load("data/cut_data/Jdata_25_gap/J_hia_mh20.npy")
Jdata_hist, J_binning = np.histogramdd(Jdata[:, :3], bins=[edges, edges, np.linspace(-5000, 3000, 81)])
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

# cache isochrones
iso_cache = {}
for mm in range(nbin_mh):
    for alpha in ["loa", "hia", "gap"]:
        # get metallicity, predicted age
        mh, logage = angles_utils.get_isoparams(mm, mh_vals, alpha, which_age = WHICH_AGE)
        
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
               "nstarmstar_living": iso_pd["nstarmstar_living"].values,
               "nstarmstar_remnant": iso_pd["nstarmstar_remnant"].values}
        
        # save to cache
        iso_cache[(mm, alpha)] = iso

##############
NANG = 20
run = RUN_NAME
##############

MJ = MJerr = MJr = MJrerr = None
Ndat = NN = SF = None
X = Y = Z = None
VX = VY = VZ = None
done = None

stat_shape = (nbin_J[0], nbin_J[1], nbin_J[2], nbin_mh, 3)
map_shape  = (nbin_J[0], nbin_J[1], nbin_J[2], NANG ** 3)
done_shape = (nbin_J[0], nbin_J[1])

# run workers
def open_out(name, dtype, shape):
    path = f"output/run{run}/{name}.npy"
    if os.path.exists(path):
        arr = np.load(path, mmap_mode="r+")
        assert arr.shape == shape and arr.dtype == dtype, f"{path}: wrong shape/dtype"
        return arr
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)

def init_worker():
    global MJ, MJerr, MJr, MJrerr
    global Ndat, NN, SF
    global X, Y, Z
    global VX, VY, VZ
    global done

    MJ = np.load(f"output/run{run}/MJ.npy", mmap_mode="r+")
    MJerr = np.load(f"output/run{run}/MJerr.npy", mmap_mode="r+")
    MJr = np.load(f"output/run{run}/MJr.npy", mmap_mode="r+")
    MJrerr = np.load(f"output/run{run}/MJrerr.npy", mmap_mode="r+")

    Ndat = np.load(f"output/run{run}/Ndat.npy", mmap_mode="r+")
    NN = np.load(f"output/run{run}/NN.npy", mmap_mode="r+")
    SF = np.load(f"output/run{run}/SF.npy", mmap_mode="r+")

    X = np.load(f"output/run{run}/X.npy", mmap_mode="r+")
    Y = np.load(f"output/run{run}/Y.npy", mmap_mode="r+")
    Z = np.load(f"output/run{run}/Z.npy", mmap_mode="r+")

    VX = np.load(f"output/run{run}/VX.npy", mmap_mode="r+")
    VY = np.load(f"output/run{run}/VY.npy", mmap_mode="r+")
    VZ = np.load(f"output/run{run}/VZ.npy", mmap_mode="r+")

    done = np.load(f"output/run{run}/done.npy", mmap_mode="r+")

def run_met_bin(ii, jj, mh_vals, mh_binning, nbin_J, J_binning, Jlims, J_vals):
    MJ_local    = np.zeros((nbin_J[2], nbin_mh, 3))
    MJerr_local = np.zeros((nbin_J[2], nbin_mh, 3))
    MJr_local   = np.zeros((nbin_J[2], nbin_mh, 3))
    MJrerr_local= np.zeros((nbin_J[2], nbin_mh, 3))

    Ndat_local  = np.zeros((nbin_J[2], nbin_mh, 3))
    NN_local    = np.zeros((nbin_J[2], nbin_mh, 3))
    SF_local    = np.zeros((nbin_J[2], nbin_mh, 3))

    X_local     = np.zeros((nbin_J[2], NANG**3))
    Y_local     = np.zeros((nbin_J[2], NANG**3))
    Z_local     = np.zeros((nbin_J[2], NANG**3))
    VX_local    = np.zeros((nbin_J[2], NANG**3))
    VY_local    = np.zeros((nbin_J[2], NANG**3))
    VZ_local    = np.zeros((nbin_J[2], NANG**3))

    for kk in range(nbin_J[2]):
        # query dust for action
        action = [J_vals[0][ii], J_vals[1][jj], J_vals[2][kk]]
        # one independent action tuple per angle cell (J_patch = NANG**3): averages P over the action bin with
        # 8000 draws instead of 20, and keeps angle cells independent as model_sum_variance assumes
        coord, act_ang, xv_out, E = angles_utils.model_J_dust(action, J_binning = J_binning, J_bin = [ii, jj, kk], n_pixel = NANG, J_patch = NANG**3)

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
                
            for mm in range(nbin_mh):
                for alpha in ["loa", "hia", "gap"]:
                    # bin values
                    aa = {"loa": 0, "hia": 1, "gap": 2}[alpha]

                    # data
                    T_hist = angles_utils.get_data_fast(ii, jj, kk, mm, alpha, J_vals, J_binning, mh_binning, Jlims, tbin = NANG, plot_cut = 0, plot_angle = 0)

                    if (coord == [0]): # agama failed
                        sf_grid_sum = [0]
                        living_mass = [np.nan, np.nan]
                        remnant_mass = [np.nan, np.nan]
                        n_model_nonzero = 0

                    elif np.nansum(T_hist) == 0: # no data in bin
                        sf_grid_sum = [0]
                        living_mass = [np.nan, np.nan]
                        remnant_mass = [np.nan, np.nan]
                        n_model_nonzero = 0
                            
                    else:
                        # get cached isochrone
                        isochrone = iso_cache[(mm, alpha)]

                        # model
                        sf_grid_sum = angles_utils.model_J_sf(action, coord, act_ang, xv_out, E, isochrone, n_pixel = NANG, plot = 0,
                                                              mh_bin = mh_vals[mm])

                        if (np.nansum(sf_grid_sum) == 0) | (np.nansum(T_hist) == 0):
                            living_mass = [0, 0]
                            remnant_mass = [0, 0]
                            n_model_nonzero = 0
                            
                        else:
                            __, living_mass, remnant_mass, n_model_nonzero = angles_utils.norm_factor(T_hist, sf_grid_sum, isochrone, action, tbin = NANG, plot = 0)

                    MJ_local[kk, mm, aa]     = living_mass[0]
                    MJerr_local[kk, mm, aa]  = living_mass[1]
                    MJr_local[kk, mm, aa]    = remnant_mass[0]
                    MJrerr_local[kk, mm, aa] = remnant_mass[1]

                    Ndat_local[kk, mm, aa]   = int(np.nansum(T_hist))
                    NN_local[kk, mm, aa]     = n_model_nonzero # stars in angle cells with nonzero model (diagnostic; all stars are used)
                    SF_local[kk, mm, aa]     = np.nansum(sf_grid_sum)

    gc.collect()
    return MJ_local, MJerr_local, MJr_local, MJrerr_local, Ndat_local, NN_local, SF_local, X_local, Y_local, Z_local, VX_local, VY_local, VZ_local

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
    NN[ii, jj] = res[5]
    SF[ii, jj] = res[6]

    X[ii, jj] = res[7]
    Y[ii, jj] = res[8]
    Z[ii, jj] = res[9]

    VX[ii, jj] = res[10]
    VY[ii, jj] = res[11]
    VZ[ii, jj] = res[12]

    done[ii, jj] = 1

    print(f"DONE {ii} {jj}", flush=True)

    return ii, jj

if __name__ == "__main__":
    multiprocessing.set_start_method("fork")

    angles_utils.index_data(J_binning, mh_binning, nbin_J, nbin_mh)
    angles_utils.init_dust()
    angles_utils.init_agama()

    n = 64
    os.makedirs(f"output/run{run}", exist_ok = True)
    print(f"age: {WHICH_AGE}, output: output/run{run}", flush = True)
    MJ    = open_out("MJ",    np.float64, stat_shape)
    MJerr = open_out("MJerr", np.float64, stat_shape)
    MJr   = open_out("MJr", np.float64, stat_shape)
    MJrerr= open_out("MJrerr", np.float64, stat_shape)
    
    Ndat  = open_out("Ndat",  np.float64, stat_shape)
    NN = open_out("NN", np.float64, stat_shape)
    SF = open_out("SF", np.float64, stat_shape)

    X = open_out("X", np.float32, map_shape)
    Y = open_out("Y", np.float32, map_shape)
    Z = open_out("Z", np.float32, map_shape)

    VX = open_out("VX", np.float32, map_shape)
    VY = open_out("VY", np.float32, map_shape)
    VZ = open_out("VZ", np.float32, map_shape)

    done = open_out("done", np.uint8, done_shape)
    if done.any(): # outputs are resumed, not overwritten: an old run directory would silently be reused
        print(f"RESUMING output/run{run}: {int(done.sum())} of {done.size} action columns already done", flush = True)

    with multiprocessing.Pool(processes = n, initializer = init_worker, maxtasksperchild = 20) as pool:
        loop_vals = create_vals(nbin_J[0], nbin_J[1])
    
        for count, (ii, jj) in enumerate(pool.imap_unordered(run_loop, loop_vals), start=1):
            print(f"Finished {count}/{len(loop_vals)}: {ii} {jj}", flush=True)
        
    # explicit flush before trusting the file on disk
    for arr in (MJ, MJerr, MJr, MJrerr, Ndat, NN, SF, X, Y, Z, VX, VY, VZ):
        arr.flush()
            
    print(np.nansum(MJ) / 1e10)