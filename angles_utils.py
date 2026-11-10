# import statements
from os import name

import numpy as np
import pandas as pd

from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.table import Table
from astropy.units import UnitsWarning
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import chi2

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

import warnings
warnings.simplefilter('ignore', category = UnitsWarning)

import healpy as hp     # pixel
import agama
import itertools
import sf_utils
import plot_utils

# action labels
j_labels = [r'$\log \, J_r$', r'$\log \, J_z$', r'$J_{\phi}$']

# angle labels
t_labels = [r"$\theta_r$", r"$\theta_z$", r"$\theta_{\phi}$"]

#####################################
########## TRANSFORMATIONS ##########
#####################################

# transform Jr, Jz
def trans_action(action):
    return np.sqrt(action) # np.log10(action)

def inv_trans_action(action):
    return action ** 2 # 10 ** action

#####################################
############### DATA ################
#####################################

T_sorted = None
bin_starts = None
counts5d = None
_IDX_SHAPE = None

def init_data(file = "full"):
    # load the star actions / angles data/gaia_data/J_<name>.npy and T_<name>.npy, e.g. "full" (default, computed in
    # PriceWhelan22), "full_double" or "full_half" (in PriceWhelan22_double / _half: pair with the same init_agama potential).
    # Call before index_data; switching files clears the previous index.
    global J_data, T_data, data_name, T_sorted, bin_starts, counts5d, _IDX_SHAPE
    J_data = np.load(f"data/gaia_data/J_{file}.npy")
    T_data = np.load(f"data/gaia_data/T_{file}.npy")
    data_name = file
    T_sorted = bin_starts = counts5d = _IDX_SHAPE = None

init_data("full")  # default on import, so J_data / T_data are available as before

def index_data(J_binning, mh_binning, nbin_J, nbin_mh):
    global T_sorted, bin_starts, counts5d, _IDX_SHAPE

    iJr = np.digitize(J_data[:, 0], J_binning[0]) - 1
    iJz = np.digitize(J_data[:, 1], J_binning[1]) - 1
    iJp = np.digitize(J_data[:, 2], J_binning[2]) - 1
    imh = np.digitize(J_data[:, 3], mh_binning)  - 1
    iaa = J_data[:, 4].astype(np.int64)

    inb = ((iJr >= 0) & (iJr < nbin_J[0]) & (iJz >= 0) & (iJz < nbin_J[1]) &
           (iJp >= 0) & (iJp < nbin_J[2]) & (imh >= 0) & (imh < nbin_mh) &
           (iaa >= 0) & (iaa <= 2))

    _IDX_SHAPE = (nbin_J[0], nbin_J[1], nbin_J[2], nbin_mh, 3)
    nbin_total = int(np.prod(_IDX_SHAPE))
    key = (((iJr[inb] * nbin_J[1] + iJz[inb]) * nbin_J[2] + iJp[inb])
           * nbin_mh + imh[inb]) * 3 + iaa[inb]

    order      = np.argsort(key, kind = "stable")
    T_sorted   = np.ascontiguousarray(T_data[inb][order])
    bin_starts = np.searchsorted(key[order], np.arange(nbin_total + 1))
    counts5d   = np.bincount(key, minlength = nbin_total).reshape(_IDX_SHAPE)

def get_data_fast(ii, jj, kk, mm, alpha, J_vals, J_binning, mh_binning, Jlims, tbin = 30, plot_cut = 1, plot_angle = 1):
    n0, n1, n2, n3, _ = _IDX_SHAPE
    aa = {"loa": 0, "hia": 1, "gap": 2}[alpha]

    k = (((ii * n1 + jj) * n2 + kk) * n3 + mm) * 3 + aa
    T_cut = T_sorted[bin_starts[k]:bin_starts[k + 1]]
    T_hist, T_binning = np.histogramdd(T_cut, bins = tbin, range = [[0, 2 * np.pi]] * 3)

    # plots
    if plot_cut:
        # action pixel
        Jr_lims    = J_binning[0][ii], J_binning[0][ii+1]
        Jz_lims    = J_binning[1][jj], J_binning[1][jj+1]
        Jphi_lims  = J_binning[2][kk], J_binning[2][kk+1]
        mh_lims    = mh_binning[mm], mh_binning[mm+1]

        J_mask = ((J_data[:, 0] >= Jr_lims[0]) & 
                    (J_data[:, 0] < Jr_lims[1]) & 
                    (J_data[:, 1] >= Jz_lims[0]) & 
                    (J_data[:, 1] < Jz_lims[1]) & 
                    (J_data[:, 2] >= Jphi_lims[0]) & 
                    (J_data[:, 2] < Jphi_lims[1]))
        mh_mask = ((J_data[:, 3] >= mh_lims[0]) & 
                    (J_data[:, 3] < mh_lims[1]))
        aa_mask = (J_data[:, 4] == aa)
            
        J_cut = J_data[J_mask & mh_mask & aa_mask, :3]
        J_cut_hist, J_cut_binning = np.histogramdd(J_cut, bins = 500, range = Jlims)
        fig_cut, axes_cut = plot_utils.plot_three(J_cut_hist, J_cut_binning, d_type = "J", title = "", vmin = 0)
    
    if plot_angle:
        med_action = [inv_trans_action(J_vals[0][ii]), inv_trans_action(J_vals[1][jj]), J_vals[2][kk]]
        action = [int(np.round(aa, 0)) for aa in med_action]
        a_lab = 0.2 if aa == "hia" else 0
        fig_title = f"J = {action}, {mh_lims[0]} < [M/H] < {mh_lims[1]}, " + r"[$\alpha$/Fe] = " + f"{a_lab}" + f"\nN = {len(T_cut)}"
        fig_angle, axes_angle = plot_utils.plot_three(T_hist, T_binning, d_type = "T", title = fig_title, vmin = 0)
        
    return T_hist

#####################################
############# ISOCHRONE #############
#####################################
path_hia = "data/age-met/age_fit_hia_1d.npy"
path_loa = "data/age-met/age_fit_loa_2d.npy"

def get_isoparams(mm, mh_vals, alpha, which_age = "mid"):
    # metallicity
    mh = mh_vals[mm]

    # get coeffs for alpha
    if (alpha == "hia"):
        all_coeffs = np.load(path_hia)
    elif (alpha == "loa") or (alpha == "gap"): # if gap, make low-alpha
        all_coeffs = np.load(path_loa)

    # get coeffs for percentile
    if which_age == "lower":
        age_coeffs = all_coeffs[0]
    elif which_age == "mid":
        age_coeffs = all_coeffs[1]
    elif which_age == "upper":
        age_coeffs = all_coeffs[2]

    # infer age
    if (alpha == "hia"):
        pred_age = age_coeffs[0]*mh + age_coeffs[1]
    else:
        pred_age = age_coeffs[0]*mh**2 + age_coeffs[1]*mh + age_coeffs[2]

    if (mh < -1) & (which_age == "mid"):
        pred_age = 13
    elif (mh < -1) & (which_age == "upper"):
        pred_age = 14
    elif (mh < -1) & (which_age == "lower"):
        pred_age = 12

    pred_log10age = np.log10(pred_age * 1e9)

    return mh, pred_log10age

nbin_mh = 25
mh_binning = np.linspace(-2, 0.5, nbin_mh+1)
mh_binning = np.round(mh_binning, 2)
mh_vals =  np.array([(mh_binning[i] + mh_binning[i+1]) / 2 for i in range(len(mh_binning) - 1)])

def feh_str(feh):
    sign = "m" if feh < 0 else "p"
    return f"{sign}{int(round(abs(feh) * 100)):03d}"

def get_iso(log_age, feh, alpha, plot = 1, p2 = "G"):
    feh_snap = float(mh_vals[np.argmin(np.abs(mh_vals - feh))])
    afe = "p2" if alpha == "hia" else "p0"
    isochrone = pd.read_csv(f"data/isochrones/combined_mist/feh_{feh_str(feh_snap)}_afe_{afe}.csv")

    ages = np.sort(isochrone["log10_isochrone_age_yr"].unique())
    idx = int(round((log_age - 9.0) / 0.05))
    idx = min(max(idx, 0), len(ages) - 1)
    isochrone = isochrone[isochrone["log10_isochrone_age_yr"] == ages[idx]]
    isochrone = isochrone.sort_values("EEP").reset_index(drop = True)

    # plot
    if plot:
        __ = plot_utils.plot_iso(isochrone, log_age, feh_snap, p2)

    return isochrone

#####################################
############## DUST MAP #############
#####################################
# from dustmaps.config import config
# config['data_dir'] = '/nexus/posix0/MIA-astro-env/hxr/cachiu/angles/data/dustmaps/'

from dustmaps.bayestar import BayestarQuery, BayestarWebQuery
from dustmaps.edenhofer2023 import Edenhofer2023Query
from dustmaps.decaps import DECaPSQueryLite

bayestar_query = None
edenhofer_query = None
decaps_query = None

def init_dust():
    global bayestar_query
    global edenhofer_query
    global decaps_query

    if bayestar_query is None:
        bayestar_query = BayestarQuery()

    if edenhofer_query is None:
        edenhofer_query = Edenhofer2023Query(integrated = True)

    if decaps_query is None:
        decaps_query = DECaPSQueryLite(mean_only = True)

# bayestar_query = BayestarQuery() # BayestarWebQuery(version = 'bayestar2019')
# edenhofer_query = Edenhofer2023Query(integrated = True)
# decaps_query = DECaPSQueryLite(mean_only = True)

extinction_ref = pd.read_csv("data/dustmaps/mapscaling_refs.csv")
bayestar_scaling = extinction_ref["bayestar_scaling"].values[0]
decaps_scaling = extinction_ref["decaps_scaling"].values[0]

def query_dust(l, b, dist, rescale = True):
    coords = SkyCoord(l * u.deg, b * u.deg, distance = dist * u.kpc, frame = 'galactic')
    E = np.zeros(np.shape(l)) * np.nan

    # bayestar
    bayestar_mask = (coords.distance.kpc > 1.24)
    E[bayestar_mask] = bayestar_query(coords[bayestar_mask], mode = 'median')
    if rescale:
        E[bayestar_mask] *= bayestar_scaling

    # decaps
    decaps_mask = np.isnan(E) & (coords.distance.kpc > 1.24)
    E[decaps_mask] = decaps_query(coords[decaps_mask], mode = 'mean')
    if rescale:
        E[decaps_mask] *= decaps_scaling
    
    # change coords for those that aren't covered
    uncovered = np.isnan(E) & (coords.distance.kpc > 1.24)
    coords[uncovered] = SkyCoord(l[uncovered] * u.deg, b[uncovered] * u.deg, distance = 1.24 * u.kpc, frame = 'galactic')

    # edenhofer
    edenhofer_mask = np.isnan(E) | (coords.distance.kpc <= 1.24)
    E[edenhofer_mask] = edenhofer_query(coords[edenhofer_mask])

    return E

mh_bins = np.arange(-2, 1, 0.5)
teff_bins = np.arange(2000, 5300, 100)
logg_bins = np.arange(0, 4, 0.5)
E_bins = np.linspace(0, 6, 50)

A_GaiaG_filled  = np.load("data/dustmaps/extinction_fits/R_GaiaG.npy")
A_GaiaBP_filled = np.load("data/dustmaps/extinction_fits/R_GaiaBP.npy")
A_GaiaRP_filled = np.load("data/dustmaps/extinction_fits/R_GaiaRP.npy")
A_WISE1_filled  = np.load("data/dustmaps/extinction_fits/R_WISE1.npy")
A_WISE2_filled  = np.load("data/dustmaps/extinction_fits/R_WISE2.npy")

A_GaiaG_interp  = RegularGridInterpolator((mh_bins, teff_bins, logg_bins, E_bins), A_GaiaG_filled, bounds_error = False, fill_value = None)
A_GaiaBP_interp = RegularGridInterpolator((mh_bins, teff_bins, logg_bins, E_bins), A_GaiaBP_filled, bounds_error = False, fill_value = None)
A_GaiaRP_interp = RegularGridInterpolator((mh_bins, teff_bins, logg_bins, E_bins), A_GaiaRP_filled, bounds_error = False, fill_value = None)
A_WISE1_interp  = RegularGridInterpolator((mh_bins, teff_bins, logg_bins, E_bins), A_WISE1_filled, bounds_error = False, fill_value = None)
A_WISE2_interp  = RegularGridInterpolator((mh_bins, teff_bins, logg_bins, E_bins), A_WISE2_filled, bounds_error = False, fill_value = None)

# find extinction from input
def find_ext(l, b, dist, mhs, teffs, loggs, E = np.array([])):
    if len(E) == 0:
        coords = np.column_stack((l, b, dist))
        unique_coords, inverse_idx = np.unique(coords, axis = 0, return_inverse = True)
        E_unique = query_dust(unique_coords[:, 0], unique_coords[:, 1], unique_coords[:, 2])
        E = E_unique[inverse_idx]

    # interpolate
    inputs = np.column_stack((mhs, teffs, loggs, E))
    
    A_G  = A_GaiaG_interp(inputs)
    A_BP = A_GaiaBP_interp(inputs)
    A_RP = A_GaiaRP_interp(inputs)
    A_W1 = A_WISE1_interp(inputs)
    A_W2 = A_WISE2_interp(inputs)
    
    return A_G, A_BP, A_RP, A_W1, A_W2

#####################################
######### SELECTION FUNCTION ########
#####################################

# All selection-function code (building the map, lookup, sample cuts, validation, diagnostics) is in sf_utils.py; see
# SELECTION_FUNCTION.md. The map is S(pixel, G, G - RP) = P(has XP spectrum and RV) x P(has AspGap [M/H] and [alpha/M]),
# looked up at the reddened G and G - RP of each model star. It is loaded once here, so that run_angles' worker
# processes share it.
XP_RV_SF = sf_utils.load_sf("data/selection_function/xp_rv_sf.npz")
def get_xp_sf(l, b, G_obs, RP_obs, ipix = None):
    return sf_utils.sf_lookup(XP_RV_SF, l, b, G_obs, G_obs - RP_obs, ipix = ipix)

def selection_function(X_EEP_weight, iso, return_ext = False, E = np.array([])):
    # P(selected) = sample cuts x S(pixel, G, G - RP) x metal-poor veto, with extinction from find_ext
    return sf_utils.selection_function(X_EEP_weight, iso, XP_RV_SF, find_ext, return_ext = return_ext, E = E)

def get_pos_eep(ls, bs, dists, circ, eeps, iso):
    X = np.array([ls, bs, dists, circ]).T
    X_tile = np.repeat(X, len(eeps), axis = 0)

    EEP_tile = np.tile(eeps, (len(X), 1)).reshape(-1, 1)

    eep_weight = iso["weight"][np.isin(iso["EEP"], eeps)] # iso[iso["EEP"].isin(eeps)]["weight"].values
    weight_tile = np.tile(eep_weight, (len(X), 1)).reshape(-1, 1)

    # selection-function healpixel, computed once per position rather than once per (position, EEP)
    ipix_tile = np.repeat(sf_utils.sf_pixels(XP_RV_SF, ls, bs), len(eeps)).reshape(-1, 1)

    out = np.hstack((X_tile, EEP_tile, weight_tile, ipix_tile))

    return out

#####################################
######### SELECTION FUNCTION ########
#####################################

units = agama.setUnits(length = 1, velocity = 1, mass = 1)

mwpot = None
action_mapper = None
Ecircs = None
Lzcircs = None

# AGAMA CIRCULARITY CODE
def vcirc_at_position(pot, pos):
    """
    pos: (x,y,z) in AGAMA length units.
    Returns v_c at cylindrical radius R = sqrt(x^2+y^2), using the local radial force.
    Best interpreted in the midplane (z≈0) for axisymmetric potentials.
    """
    x, y, z = map(float, pos)
    R = np.hypot(x, y)
    if R == 0:
        return 0.0  # undefined physically; return 0 by convention

    # AGAMA: force = acceleration vector a = -∇Φ  (ax, ay, az)
    ax, ay, az = pot.force([x, y, z])

    # radial component of acceleration in cylindrical coords
    aR = (x*ax + y*ay) / R  # inward => negative

    vc2 = -R * aR
    return float(np.sqrt(max(vc2, 0.0)))

def init_agama(potential = "PriceWhelan22"):
    # potential: name of an agama .ini file in data/, e.g. "PriceWhelan22" (default), "PriceWhelan22_double" or
    # "PriceWhelan22_half" (disk mass x 2 or x 1/2)
    global mwpot
    global action_mapper
    global Ecircs
    global Lzcircs

    mwpot = agama.Potential(f'data/{potential}.ini')
    action_mapper = agama.ActionMapper(mwpot, tol=1e-1)

    xs = np.logspace(-1, 2.5, 100)

    coords = np.vstack((xs, np.zeros(len(xs)), np.zeros(len(xs)))).T
    vcircs = np.array([vcirc_at_position(mwpot, coords[i]) for i in range(len(coords))])
    vels = np.vstack((np.zeros(len(xs)), -vcircs, np.zeros(len(xs)))).T
    Ecircs = mwpot.potential(coords) + 0.5*np.sum(vels**2, axis=1)
    L = np.cross(coords, vels)

    Lzcircs = L[:,2]

def get_circularity(J):

    # choose arbitrary angles (energy does not depend on them)
    theta = np.zeros_like(J)

    point = np.vstack((J, theta)).T

    # get phase-space point [x,y,z,vx,vy,vz]
    xv = action_mapper(point, frequencies = False)

    x = xv[:, :3]
    v = xv[:, 3:]

    # total energy
    E = mwpot.potential(x) + 0.5 * np.sum(v**2, axis = 1)
    Lz = np.cross(x,v)[:, 2]

    # Now interpolate Lz of an orbit with the same total energy, but perfectly circular
    Lz_circular_atenergy = np.interp(E, Ecircs, Lzcircs)

    circularity = Lz / Lz_circular_atenergy # should be between -1 and 1

    return circularity

def get_circularity_xv(xv):
    # same as get_circularity, but from known phase-space points [x,y,z,vx,vy,vz] (N, 6)
    # no torus mapping needed, so much faster

    x = xv[:, :3]
    v = xv[:, 3:]

    # total energy
    E = mwpot.potential(x) + 0.5 * np.sum(v**2, axis = 1)
    Lz = np.cross(x,v)[:, 2]

    # Now interpolate Lz of an orbit with the same total energy, but perfectly circular
    Lz_circular_atenergy = np.interp(E, Ecircs, Lzcircs)

    circularity = Lz / Lz_circular_atenergy # should be between -1 and 1

    return circularity

def model_J_dust(action_trans, J_binning, J_bin, J_patch, n_pixel=30, n_dim=3, max_retries=5):
    n_total = n_pixel ** n_dim
    Delta = 2 * np.pi / n_pixel
    bin_idx = np.indices((n_pixel,) * n_dim).reshape(n_dim, -1).T

    def sample_angles_stratified():
        offset = np.random.uniform(0, Delta, size=bin_idx.shape)
        return bin_idx * Delta + offset

    if J_patch == 1:
        action = np.array([inv_trans_action(action_trans[0]),
                            inv_trans_action(action_trans[1]),
                            action_trans[2]])
        J_tuples = action.reshape(1, n_dim)

        test_ang = np.random.uniform(0, 2 * np.pi, size=(1, n_dim))
        test_xv = action_mapper(point=np.hstack((J_tuples, test_ang)), frequencies=False)
        if np.isnan(test_xv).any() or test_xv[0, 1] == 0:
            return [0], [0], np.full(n_total, np.nan), [0]

        act = np.broadcast_to(J_tuples, (n_total, n_dim))

    else:
        # Jr, Jz limits stay in transformed space: sample uniformly there, then untransform the draws
        Jr_lims   = J_binning[0][J_bin[0]], J_binning[0][J_bin[0]+1]
        Jz_lims   = J_binning[1][J_bin[1]], J_binning[1][J_bin[1]+1]
        Jphi_lims = J_binning[2][J_bin[2]], J_binning[2][J_bin[2]+1]

        def draw_tuples(n):
            Jr = inv_trans_action(np.random.uniform(Jr_lims[0], Jr_lims[1], size=n))
            Jz = inv_trans_action(np.random.uniform(Jz_lims[0], Jz_lims[1], size=n))
            Jp = np.random.uniform(Jphi_lims[0], Jphi_lims[1], size=n)
            return np.column_stack((Jr, Jz, Jp))

        J_tuples = draw_tuples(J_patch)
        confirmed_good = np.empty((0, n_dim))

        for _ in range(max_retries):
            test_ang = np.random.uniform(0, 2 * np.pi, size=(len(J_tuples), n_dim))
            test_xv = action_mapper(point=np.hstack((J_tuples, test_ang)), frequencies=False)
            bad = np.isnan(test_xv).any(axis=1) | (test_xv[:, 1] == 0)

            confirmed_good = np.vstack((confirmed_good, J_tuples[~bad]))

            if not bad.any():
                break
            J_tuples = draw_tuples(bad.sum())
        # (no `else: return fail` here anymore — fall through to use whatever we found)

        if len(confirmed_good) == 0:
            # never found even one good tuple across all retries -> truly give up
            return [0], [0], np.full(n_total, np.nan), [0]

        # tile whatever good tuples we have (could be fewer than J_patch) to fill the grid, each used equally often,
        # in random order so that no J is tied to a region of the angle grid
        act = confirmed_good[np.random.permutation(np.arange(n_total) % len(confirmed_good))]

    # bin-stratified angles, shuffled to break bin<->row-order correlation
    ang = sample_angles_stratified()
    perm = np.random.permutation(n_total)
    ang = ang[perm]

    act_ang = np.hstack((act, ang))
    xv_out = action_mapper(point=act_ang, frequencies=False)

    circularity = get_circularity_xv(xv_out) # exact E from the mapped x, v, as for the data (2-format-data.py)
    xv_out = np.hstack((xv_out, circularity.reshape(-1, 1)))

    x, y, z    = xv_out[:, 0], xv_out[:, 1], xv_out[:, 2]
    vx, vy, vz = xv_out[:, 3], xv_out[:, 4], xv_out[:, 5]

    kms = u.km / u.s
    coord = SkyCoord(x=x * u.kpc, y=y * u.kpc, z=z * u.kpc,
                      v_x=vx * kms, v_y=vy * kms, v_z=vz * kms, frame="galactocentric")
    l, b, dist_kpc = coord.galactic.l.deg, coord.galactic.b.deg, coord.galactic.distance.kpc

    E = query_dust(l, b, dist_kpc)

    return coord, act_ang, xv_out, E

def model_J_sf(action_trans, coord, act_ang, xv_out, E, isochrone, n_pixel = 30, plot = 1, return_rows = False):
    if coord == [0]:
        return [0], [0], [0]

    # create array for position, eep
    ang = act_ang[:, 3:]
    l, b, dist_kpc, circ = coord.galactic.l.deg, coord.galactic.b.deg, coord.galactic.distance.kpc, xv_out[:, 6]
    eeps = isochrone["EEP"]

    # apply selection function
    sf_grid_sum = np.zeros(n_pixel**3, dtype=np.float64)
    X_EEP_weight = get_pos_eep(l, b, dist_kpc, circ, eeps, isochrone)
    sf = selection_function(X_EEP_weight, isochrone, E = np.repeat(E, len(eeps), axis = 0)) 
    # sf_grid = sf.reshape((n_pixel**3, len(eeps)))
    sf_weighted = sf * X_EEP_weight[:, 5]
    sf_grid_weighted = sf_weighted.reshape((n_pixel**3, len(eeps)))
    sf_grid_sum = np.nansum(sf_grid_weighted, axis = 1)  # sum across eeps for each point in orbit (theta)

    sf_grid_sum /= n_pixel**3 # scale to grid size such that sum = 1

    # plot
    if plot:
        model_J = pd.DataFrame(act_ang, columns = ["J_r", "J_z", "J_phi", "theta_r", "theta_z", "theta_phi"])
        model_J["x"], model_J["y"], model_J["z"]        = xv_out[:, 0], xv_out[:, 1], xv_out[:, 2]
        model_J["v_x"], model_J["v_y"], model_J["v_z"]  = xv_out[:, 3], xv_out[:, 4], xv_out[:, 5]
        model_J["l"], model_J["b"], model_J["dist_kpc"] = l, b, dist_kpc
        
        ___ = plot_utils.plot_ravel(0, action_trans, model_J, sf_grid_sum, isochrone, n_pixel = n_pixel, array_grid = ang, sum = True)

    sf_rows = sf_grid_sum # per orbit point, in act_ang row order (for model_sum_variance)
    sf_grid_sum, __ = np.histogramdd(ang, bins = n_pixel, weights = sf_grid_sum.ravel(), 
                                     range = [[0, 2 * np.pi], [0, 2 * np.pi], [0, 2 * np.pi]])

    if return_rows:
        return sf_grid_sum, sf_rows
    return sf_grid_sum

def model_sum_variance(model_grid, act_ang = None, sf_rows = None):
    # variance of sum(model_grid) from Monte Carlo sampling of orbit
    # with act_ang, sf_rows (from model_J_dust, model_J_sf(return_rows = True)) and fewer distinct J tuples than
    # angle cells, the cells sharing a J are correlated, so group them by J: sum = sum_j g_j, with the g_j
    # independent draws (ratio-estimator form, since tuples can cover unequal numbers of cells)
    if (act_ang is not None) and (sf_rows is not None):
        __, j_idx = np.unique(act_ang[:, :3], axis = 0, return_inverse = True)
        j_idx = j_idx.ravel()
        n_J = j_idx.max() + 1
        if 1 < n_J < len(j_idx):
            w = np.nan_to_num(sf_rows)
            g = np.bincount(j_idx, weights = w, minlength = n_J)
            n_cells = np.bincount(j_idx, minlength = n_J)
            w_hat = w.sum() / len(w)
            return n_J / (n_J - 1) * np.sum((g - n_cells * w_hat)**2)

    # otherwise collapse 2x2x2 angle strata; exact for J_patch = n_pixel**3, and still conservative (~1.5x the
    # seed-to-seed scatter) for J_patch = 500 in tests, where the per-J estimate above overestimates more (~3x)
    n = model_grid.shape[0]
    if (n % 2 != 0) or (model_grid.shape != (n, n, n)):
        raise ValueError(f"model_sum_variance needs an even, cubic angle grid; got {model_grid.shape}")

    blocks = model_grid.reshape(n // 2, 2, n // 2, 2, n // 2, 2).transpose(0, 2, 4, 1, 3, 5).reshape(-1, 8)
    return np.sum(8 * np.var(blocks, axis = 1, ddof = 1))

def chi2_gof(data_grid, model_grid, min_expected = 5):
    out = {}
    for ax in range(3):
        other = tuple(a for a in range(3) if a != ax)
        d = np.nansum(data_grid, axis = other)
        m = np.nansum(model_grid, axis = other)
        m = m * d.sum() / m.sum()                # same normalisation as the fit
        ok = m >= min_expected                   # chi2 needs >= ~5 expected stars per bin
        chi2_val = np.sum((d[ok] - m[ok])**2 / m[ok])
        dof = ok.sum() - 1                       # minus 1 for the fitted normalisation
        out[ax] = {"chi2": chi2_val, "dof": dof, "chi2_red": chi2_val / dof if dof > 0 else np.nan,
                   "p": chi2.sf(chi2_val, dof), "stars_skipped": d[~ok].sum()}
    return out

def norm_factor(data_grid, model_grid, isochrone, action, tbin = 30, plot = True, act_ang = None, sf_rows = None):
    # unravel data, model
    data = data_grid.ravel()
    model = model_grid.ravel()

    N_obs = np.nansum(data)
    N_mod = np.nansum(model)
    
    # check if model or grid has all zeros
    if (N_obs == 0) | (N_mod == 0):
        return 0, np.zeros((3, 2)), 0, np.nan

    # ratio for Poisson likelihood
    bestnorm = N_obs / N_mod

    # fractional error: Poisson on N_obs plus Monte Carlo sampling of model
    frac_err = np.sqrt(1 / N_obs + model_sum_variance(model_grid, act_ang, sf_rows) / N_mod**2)

    # find mass of pixel
    nstar2mstar_created = np.median(isochrone["nstarmstar_created"])
    Jpixel_created = bestnorm * nstar2mstar_created
    Jpixel_created_err = Jpixel_created * frac_err
    
    nstar2mstar_living = np.median(isochrone["nstarmstar_living"])
    Jpixel_living = bestnorm * nstar2mstar_living
    Jpixel_living_err = Jpixel_living * frac_err
    
    nstar2mstar_remnant = np.median(isochrone["nstarmstar_remnant"])
    Jpixel_remnant = bestnorm * nstar2mstar_remnant
    Jpixel_remnant_err = Jpixel_remnant * frac_err

    J_masses = np.array([[Jpixel_created, Jpixel_created_err], [Jpixel_living, Jpixel_living_err], [Jpixel_remnant, Jpixel_remnant_err]])

    gof = chi2_gof(data_grid, model_grid)

    # plot
    if plot:
        action_inv_trans = [inv_trans_action(action[0]), inv_trans_action(action[1]), action[2]]
        round_action = np.round(action_inv_trans).astype(int).tolist()
        par = r"(\vec{\theta} \mid \vec{J} =$" + f"{round_action})"

        good_data = data_grid * (model_grid != 0)
        good_model = model_grid * (model_grid != 0)
        __, __, vmaxes = plot_utils.plotT_3dhist(good_data, title = r"Data: $N_{\rm obs}" + par + f", N = {int(np.sum(data))}", tbin = tbin, perc = 98)
        __, __, __ = plot_utils.plotT_3dhist(bestnorm * good_model, title = r"Model: $N_J \cdot N_{\rm pred}" + par + ", where $N_J$ = {:.2E}".format(bestnorm) + 
             r" and $M_J =$ {:.2E} $M_\odot$".format(Jpixel_living), tbin = tbin, input_vmax = vmaxes)
        
        resids = (good_data - bestnorm * good_model) / np.sqrt(bestnorm * good_model)
        plot_utils.plotT_3dhist(resids, tbin = tbin,
                     title = r"Normalized Residuals: $N_{\rm obs}" + par + r"$ - N_J \cdot N_{\rm pred}" + par + ", p-values = " + ", ".join("{:.2f}".format(gof[ax]["p"]) for ax in range(3)),
                     equal_lims = True, perc = 97, cmap = "RdBu")

    return bestnorm, J_masses, N_obs, gof