### import packages ###
import os
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"

import numpy as np
import gc

import pandas as pd
pd.options.mode.chained_assignment = None # overwriting values in df without warnings

from astropy.coordinates import SkyCoord
import astropy.units as u

import healpy as hp     # pixel

import angles_utils
import multiprocessing

### set up ###
# slice by action
Jlims = np.array([angles_utils.trans_action([0.001, 10000]),
                  angles_utils.trans_action([0.001, 10000]),
                  [-5000, 3000]])
nbin_J = [21, 21, 48]

Jdata = np.load("data/cut_data/Jdata_25_gap/J_hia_mh20.npy")
Jdata_hist, J_binning = np.histogramdd(Jdata, bins = nbin_J, range = Jlims)

J_vals = [np.array([(J_binning[0][i] + J_binning[0][i+1]) / 2 for i in range(len(J_binning[0]) - 1)]),
          np.array([(J_binning[1][i] + J_binning[1][i+1]) / 2 for i in range(len(J_binning[1]) - 1)]),
          np.array([(J_binning[2][i] + J_binning[2][i+1]) / 2 for i in range(len(J_binning[2]) - 1)])]

# slice by metallicity
nbin_mh = 25
mh_binning = np.linspace(-2, 0.5, nbin_mh+1)
mh_binning = np.round(mh_binning, 2)
mh_vals =  np.array([(mh_binning[i] + mh_binning[i+1]) / 2 for i in range(len(mh_binning) - 1)])

# cache isochrones
iso_cache = {}
for mm in range(nbin_mh):
    for alpha in ["loa", "mid", "hia"]:
        # get metallicity, predicted age
        mh, logage = angles_utils.get_isoparams(mm, mh_vals, alpha, which_age = "mid")
        
        # get isochrone
        iso_pd = angles_utils.get_iso(logage, mh, plot = 0)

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
               "nstarmstar_living": iso_pd["nstarmstar_living"].values}
        
        # save to cache
        iso_cache[(mm, alpha)] = iso

# ### run example bin ###
# J_bin = [6, 6, 6]
# mm = 9
# alpha = "hia"

# action = [J_vals[0][J_bin[0]], J_vals[1][J_bin[1]], J_vals[2][J_bin[2]]]
# coord, act_ang, xv_out, E = angles_utils.model_J_dust(action, J_binning = J_binning, J_bin = J_bin, n_pixel = 15, J_patch = 15)

# T_hist = angles_utils.get_data(J_bin, mm, alpha, J_binning, Jlims, J_vals, mh_binning, tbin = 15, plot_cut = 0, plot_angle = 0)

# isochrone = iso_cache[(mm, alpha)]

# sf_grid_sum = angles_utils.model_J_sf(action, coord, act_ang, xv_out, E, isochrone, n_pixel = 15, plot = 0)
# bestnorm, J_pixel_mass, n_used = angles_utils.norm_factor(T_hist, sf_grid_sum, isochrone, action, tbin = 15, plot = 0)
# print(bestnorm)
# ### ### ### ###

##############
NANG = 20
run = "25"
##############

MJ = MJerr = Ndat = None
NN = NJ = SF = None
X = Y = Z = None
VX = VY = VZ = None

### LOOP ###
angles_utils.init_dust_parent()

def init_worker():
    global MJ, MJerr, Ndat
    global NN, NJ, SF
    global X, Y, Z
    global VX, VY, VZ

    angles_utils.init_dust_worker()
    angles_utils.init_agama()

    MJ = np.load(f"output/run{run}/MJ.npy", mmap_mode="r+")
    MJerr = np.load(f"output/run{run}/MJerr.npy", mmap_mode="r+")
    Ndat = np.load(f"output/run{run}/Ndat.npy", mmap_mode="r+")

    NN = np.load(f"output/run{run}/NN.npy", mmap_mode="r+")
    NJ = np.load(f"output/run{run}/NJ.npy", mmap_mode="r+")
    SF = np.load(f"output/run{run}/SF.npy", mmap_mode="r+")

    X = np.load(f"output/run{run}/X.npy", mmap_mode="r+")
    Y = np.load(f"output/run{run}/Y.npy", mmap_mode="r+")
    Z = np.load(f"output/run{run}/Z.npy", mmap_mode="r+")

    VX = np.load(f"output/run{run}/VX.npy", mmap_mode="r+")
    VY = np.load(f"output/run{run}/VY.npy", mmap_mode="r+")
    VZ = np.load(f"output/run{run}/VZ.npy", mmap_mode="r+")

def run_met_bin(ii, jj, mh_vals, mh_binning, nbin_J, J_binning, Jlims, J_vals):
    MJ_local    = np.zeros((nbin_J[2], nbin_mh, 3))
    MJerr_local = np.zeros((nbin_J[2], nbin_mh, 3))
    Ndat_local  = np.zeros((nbin_J[2], nbin_mh, 3))
    NN_local    = np.zeros((nbin_J[2], nbin_mh, 3))
    NJ_local    = np.zeros((nbin_J[2], nbin_mh, 3))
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
        coord, act_ang, xv_out, E = angles_utils.model_J_dust(action, J_binning = J_binning, J_bin = [ii, jj, kk], n_pixel = NANG, J_patch = 30)

        # save action/angle reprojections
        if (coord == [0]): # agama failed
            X_local[kk, :]          = np.full(NANG**3, np.nan)
            Y_local[kk, :]          = np.full(NANG**3, np.nan)
            Z_local[kk, :]          = np.full(NANG**3, np.nan)
            VX_local[kk, :]         = np.full(NANG**3, np.nan)
            VY_local[kk, :]         = np.full(NANG**3, np.nan)
            VZ_local[kk, :]         = np.full(NANG**3, np.nan)

        else:
            X_local[kk, :]          = xv_out[:, 0]
            Y_local[kk, :]          = xv_out[:, 1]
            Z_local[kk, :]          = xv_out[:, 2]
            VX_local[kk, :]         = xv_out[:, 3]
            VY_local[kk, :]         = xv_out[:, 4]
            VZ_local[kk, :]         = xv_out[:, 5]
        
        for mm in range(nbin_mh):
            for alpha in ["loa", "mid", "hia"]:
                # bin values
                J_bin = [ii, jj, kk]
                aa = {"loa": 0, "hia": 1, "mid": 2}[alpha]

                # data
                T_hist = angles_utils.get_data(J_bin, mm, alpha, J_binning, Jlims, J_vals, mh_binning, tbin = NANG, plot_cut = 0, plot_angle = 0)
                
                if (coord == [0]): # agama failed
                    sf_grid_sum = [0]
                    bestnorm = np.nan
                    pixel_mass = [np.nan, np.nan]
                    n_used = 0

                elif np.nansum(T_hist) == 0: # no data in bin
                    sf_grid_sum = [0]
                    bestnorm = np.nan
                    pixel_mass = [np.nan, np.nan]
                    n_used = 0
                
                else:
                    # get cached isochrone
                    isochrone = iso_cache[(mm, alpha)]

                    # model
                    sf_grid_sum = angles_utils.model_J_sf(action, coord, act_ang, xv_out, E, isochrone, n_pixel = NANG, plot = 0)

                    if (np.nansum(sf_grid_sum) == 0) | (np.nansum(T_hist) == 0):
                        bestnorm = 0
                        pixel_mass = [0, 0]
                        n_used = 0
                
                    else:
                        bestnorm, pixel_mass, n_used = angles_utils.norm_factor(T_hist, sf_grid_sum, isochrone, action, tbin = NANG, plot = 0)

                MJ_local[kk, mm, aa]    = pixel_mass[0]
                MJerr_local[kk, mm, aa] = pixel_mass[1]
                Ndat_local[kk, mm, aa]  = int(np.nansum(T_hist))
                NN_local[kk, mm, aa]    = n_used
                NJ_local[kk, mm, aa]    = bestnorm
                SF_local[kk, mm, aa]    = np.nansum(sf_grid_sum)
                
    gc.collect()
    return MJ_local, MJerr_local, Ndat_local, NN_local, NJ_local, SF_local, X_local, Y_local, Z_local, VX_local, VY_local, VZ_local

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
    
    print(f"START {ii} {jj}", flush=True)

    res = run_met_bin(ii, jj, mh_vals, mh_binning, nbin_J, J_binning, Jlims, J_vals)

    MJ[ii, jj]    = res[0]
    MJerr[ii, jj] = res[1]
    Ndat[ii, jj]  = res[2]

    NN[ii, jj] = res[3]
    NJ[ii, jj] = res[4]
    SF[ii, jj] = res[5]

    X[ii, jj] = res[6]
    Y[ii, jj] = res[7]
    Z[ii, jj] = res[8]

    VX[ii, jj] = res[9]
    VY[ii, jj] = res[10]
    VZ[ii, jj] = res[11]

    print(f"DONE {ii} {jj}", flush=True)

    return ii, jj, res

if __name__ == "__main__":
    multiprocessing.set_start_method("fork")

    n = 32
    if n <= 192:
        MJ = np.lib.format.open_memmap(f"output/run{run}/MJ.npy", mode="w+", dtype=np.float32, 
                                           shape=(nbin_J[0], nbin_J[1], nbin_J[2], nbin_mh, 3))
        MJerr = np.lib.format.open_memmap(f"output/run{run}/MJerr.npy", mode="w+", dtype=np.float32, 
                                           shape=(nbin_J[0], nbin_J[1], nbin_J[2], nbin_mh, 3))
        Ndat = np.lib.format.open_memmap(f"output/run{run}/Ndat.npy", mode="w+", dtype=np.float32, 
                                           shape=(nbin_J[0], nbin_J[1], nbin_J[2], nbin_mh, 3))
            
        NN = np.lib.format.open_memmap(f"output/run{run}/NN.npy", mode="w+", dtype=np.float32, 
                                           shape=(nbin_J[0], nbin_J[1], nbin_J[2], nbin_mh, 3))
        NJ = np.lib.format.open_memmap(f"output/run{run}/NJ.npy", mode="w+", dtype=np.float32, 
                                           shape=(nbin_J[0], nbin_J[1], nbin_J[2], nbin_mh, 3))
        SF = np.lib.format.open_memmap(f"output/run{run}/SF.npy", mode="w+", dtype=np.float32, 
                                           shape=(nbin_J[0], nbin_J[1], nbin_J[2], nbin_mh, 3))
            
        X = np.lib.format.open_memmap(f"output/run{run}/X.npy", mode="w+", dtype=np.float32, 
                                           shape=(nbin_J[0], nbin_J[1], nbin_J[2], NANG**3))
        Y = np.lib.format.open_memmap(f"output/run{run}/Y.npy", mode="w+", dtype=np.float32, 
                                           shape=(nbin_J[0], nbin_J[1], nbin_J[2], NANG**3))
        Z = np.lib.format.open_memmap(f"output/run{run}/Z.npy", mode="w+", dtype=np.float32, 
                                           shape=(nbin_J[0], nbin_J[1], nbin_J[2], NANG**3))
            
        VX = np.lib.format.open_memmap(f"output/run{run}/VX.npy", mode="w+", dtype=np.float32, 
                                           shape=(nbin_J[0], nbin_J[1], nbin_J[2], NANG**3))
        VY = np.lib.format.open_memmap(f"output/run{run}/VY.npy", mode="w+", dtype=np.float32, 
                                           shape=(nbin_J[0], nbin_J[1], nbin_J[2], NANG**3))
        VZ = np.lib.format.open_memmap(f"output/run{run}/VZ.npy", mode="w+", dtype=np.float32, 
                                           shape=(nbin_J[0], nbin_J[1], nbin_J[2], NANG**3))

        with multiprocessing.Pool(processes = n, initializer = init_worker, maxtasksperchild = 20) as pool:
            loop_vals = create_vals(nbin_J[0], nbin_J[1])
        
            for count, (ii, jj, res) in enumerate(pool.imap_unordered(run_loop, loop_vals), start=1):
                print(f"Finished {count}/{len(loop_vals)}: {ii} {jj}", flush=True)
                
                if count % 200 == 0:
                    MJ.flush()
                    MJerr.flush()
                    Ndat.flush()

                    NN.flush()
                    NJ.flush()
                    SF.flush()

                    X.flush()
                    Y.flush()
                    Z.flush()

                    VX.flush()
                    VY.flush()
                    VZ.flush()
    
        print(np.nansum(MJ) / 1e10)

        # np.save("output/run24/MJ", MJ)
        # np.save("output/run24/MJerr", MJerr)
        # np.save("output/run24/Ndat", Ndat)

        # np.save("output/run24/NN", NN)
        # np.save("output/run24/NJ", NJ)
        # np.save("output/run24/SF", SF)

        # np.save("output/run24/X", X)
        # np.save("output/run24/Y", Y)
        # np.save("output/run24/Z", Z)

        # np.save("output/run24/VX", VX)
        # np.save("output/run24/VY", VY)
        # np.save("output/run24/VZ", VZ)