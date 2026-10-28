# import statements
import numpy as np
import pandas as pd

from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.table import Table
from astropy.units import UnitsWarning
from scipy.interpolate import RegularGridInterpolator

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

import warnings
warnings.simplefilter('ignore', category = UnitsWarning)

import healpy as hp     # pixel
import agama
import itertools

import plot_utils
import sf_utils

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

J_data = np.load("data/data_25_gap_combined_dist/J_full.npy")
T_data = np.load("data/data_25_gap_combined_dist/T_full.npy")

T_sorted = None
bin_starts = None
counts5d = None
_IDX_SHAPE = None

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

# Selection probability as a function of (G, G - RP, sky position), built by 3-format-selection-function.py:
# P(has XP spectrum and RV) x P(has AspGap [M/H] and [alpha/M]). The BP < 16.5 and other sample cuts are applied
# deterministically in gaia_sf. mh_bin ([M/H] of the population being modelled) applies the metallicity
# dependence of the abundance factor; None leaves it out.
XP_RV_SF = sf_utils.load_sf("data/selection_function/xp_rv_sf.npz")
def get_xp_sf(l, b, G_obs, RP_obs, ipix = None, mh_bin = None):
    return sf_utils.sf_lookup(XP_RV_SF, l, b, G_obs, G_obs - RP_obs, ipix = ipix, mh = mh_bin)

# Gaia selection function: the deterministic sample cuts times the probability of passing the parallax cut
# (catalogue parallax / parallax_error > 4), which depends on the measured catalogue errors at (ipix, G)
def gaia_sf(dist_kpc, G_obs, BP_obs, logg, Teff, W1_obs, W1_abs, W2_obs, ipix, BP_lim = 16.5):
    sel_mask = ((G_obs < 16) & 
                (BP_obs < BP_lim) & 
                (Teff < 5200) & 
                (logg < 3.5) & 
                (W1_abs > -0.3 - 0.006 * (5500 - Teff)) & 
                (W1_abs > -0.01 * (5300 - Teff)) & 
                (G_obs - W2_obs < 0.2 + 0.77 * (BP_obs - W1_obs)))

    return sel_mask * sf_utils.plx_pass_prob(XP_RV_SF, ipix, G_obs, 1 / dist_kpc)

def selection_function(X_EEP_weight, iso, return_ext = False, E = np.array([]), mh_bin = None):
    l = X_EEP_weight[:, 0]
    b = X_EEP_weight[:, 1]
    dist_kpc = X_EEP_weight[:, 2]
    circ = X_EEP_weight[:, 3]
    eep = X_EEP_weight[:, 4]

    # get properties from isochrone at EEP
    G_abs  = np.interp(eep, iso["EEP"], iso["Gaia_G_EDR3"])
    BP_abs = np.interp(eep, iso["EEP"], iso["Gaia_BP_EDR3"])
    RP_abs = np.interp(eep, iso["EEP"], iso["Gaia_RP_EDR3"])
    W1_abs = np.interp(eep, iso["EEP"], iso["WISE_W1"])
    W2_abs = np.interp(eep, iso["EEP"], iso["WISE_W2"])
    mh     = np.interp(eep, iso["EEP"], iso["[Fe/H]"])
    Teff   = 10 ** np.interp(eep, iso["EEP"], iso["log_Teff"])
    logg   = np.interp(eep, iso["EEP"], iso["log_g"])

    # distance modulus
    dm = 5 * np.log10(dist_kpc * 1e3) - 5

    A_G, A_BP, A_RP, A_W1, A_W2 = np.zeros(len(l)), np.zeros(len(l)), np.zeros(len(l)), np.zeros(len(l)), np.zeros(len(l))
    pre_sf = (((G_abs + dm) < 16) & 
              ((BP_abs + dm) < 16.5) & 
              (Teff < 5200) & 
              (logg < 3.5) & 
              (W1_abs > -0.3 - 0.006 * (5500 - Teff)) & 
              (W1_abs > -0.01 * (5300 - Teff)))
    if len(E) != 0:
        E = E[pre_sf]
    A_G[pre_sf], A_BP[pre_sf], A_RP[pre_sf], A_W1[pre_sf], A_W2[pre_sf] = find_ext(l[pre_sf], b[pre_sf], dist_kpc[pre_sf], mh[pre_sf], Teff[pre_sf], logg[pre_sf], E = E)

    # adjust mags for distance + extinction
    G_obs  = G_abs + dm + A_G
    BP_obs = BP_abs + dm + A_BP
    RP_obs = RP_abs + dm + A_RP
    W1_obs = W1_abs + dm + A_W1
    W2_obs = W2_abs + dm + A_W2

    # get selection function
    # selection-function healpixel: column 6 from get_pos_eep, or computed for older callers
    ipix_all = np.zeros(len(l), dtype = int)
    if X_EEP_weight.shape[1] > 6:
        ipix_all = X_EEP_weight[:, 6].astype(int)
    elif pre_sf.any():
        ipix_all[pre_sf] = sf_utils.sf_pixels(XP_RV_SF, l[pre_sf], b[pre_sf])

    sf1, sf2 = np.zeros(len(l)), np.zeros(len(l))
    sf1[pre_sf] = gaia_sf(dist_kpc[pre_sf], G_obs[pre_sf], BP_obs[pre_sf], logg[pre_sf], Teff[pre_sf], W1_obs[pre_sf], W1_abs[pre_sf], W2_obs[pre_sf],
                          ipix_all[pre_sf])
    sel = pre_sf & (sf1 > 1e-6)
    sf2[sel] = get_xp_sf(l[sel], b[sel], G_obs[sel], RP_obs[sel], ipix = ipix_all[sel], mh_bin = mh_bin)

    # problematic stars
    if np.mean(mh) <= -1:
        sf2 *= ~((circ > 0.98) & (BP_obs > 14.5))

    if return_ext:
        return sf1 * sf2, [A_G, A_BP, A_RP, A_W1, A_W2]
    else:
        return sf1 * sf2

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

def init_agama():
    global mwpot
    global action_mapper
    global Ecircs
    global Lzcircs

    mwpot = agama.Potential('data/PriceWhelan22.ini')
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

# def model_J_dust(action_trans, J_binning, J_bin, J_patch, n_pixel = 30, n_dim = 3):
#     # randomly chosen angles inside each bin
#     Delta = 2 * np.pi / n_pixel
#     bin_idx = np.indices((n_pixel,) * n_dim).reshape(n_dim, -1).T
#     offset = np.random.uniform(0, Delta, size = bin_idx.shape)
#     ang = bin_idx * Delta + offset
#     perm = np.random.permutation(ang.shape[0])
#     ang = ang[perm]

#     if J_patch == 1:
#         action = [inv_trans_action(action_trans[0]),
#                   inv_trans_action(action_trans[1]), 
#                   action_trans[2]]
#         act = np.broadcast_to(action, (len(ang), n_dim))
    
#     else:
#         Jr_lims    = inv_trans_action(J_binning[0][J_bin[0]]), inv_trans_action(J_binning[0][J_bin[0]+1])
#         Jz_lims    = inv_trans_action(J_binning[1][J_bin[1]]), inv_trans_action(J_binning[1][J_bin[1]+1])
#         Jphi_lims  = J_binning[2][J_bin[2]], J_binning[2][J_bin[2]+1]

#         Jr_vals = np.random.uniform(Jr_lims[0], Jr_lims[1], size = J_patch)
#         Jz_vals = np.random.uniform(Jz_lims[0], Jz_lims[1], size = J_patch)
#         Jp_vals = np.random.uniform(Jphi_lims[0], Jphi_lims[1], size = J_patch)

#         act_Jr = np.array(list(itertools.islice(itertools.cycle(Jr_vals), n_pixel**n_dim)))
#         act_Jz = np.array(list(itertools.islice(itertools.cycle(Jz_vals), n_pixel**n_dim)))
#         act_Jp = np.array(list(itertools.islice(itertools.cycle(Jp_vals), n_pixel**n_dim)))

#         act = np.hstack((act_Jr.reshape(-1, 1), act_Jz.reshape(-1, 1), act_Jp.reshape(-1, 1)))
    
#     act_ang = np.hstack((act, ang))

#     # torus mapping from J, theta --> x, v
#     xv_out = action_mapper(point = act_ang, frequencies = False)

#     # retry with good action values if NaN values or weird Y=0 line
#     nan_zeros = np.isnan(xv_out).any(axis = 1) | (xv_out[:, 1] == 0)

#     if (np.sum(nan_zeros) > 0) & (J_patch > 1):
#         bad_Jr = np.unique(act_ang[nan_zeros, 0])
#         bad_Jz = np.unique(act_ang[nan_zeros, 1])
#         bad_Jp = np.unique(act_ang[nan_zeros, 2])
        
#         Jr_good = np.array(list(itertools.islice(itertools.cycle(Jr_vals[~np.isin(Jr_vals, bad_Jr)]), n_pixel**n_dim)))
#         Jz_good = np.array(list(itertools.islice(itertools.cycle(Jz_vals[~np.isin(Jz_vals, bad_Jz)]), n_pixel**n_dim)))
#         Jp_good = np.array(list(itertools.islice(itertools.cycle(Jp_vals[~np.isin(Jp_vals, bad_Jp)]), n_pixel**n_dim)))

#         if (len(Jr_good) == 0) or (len(Jz_good) == 0) or (len(Jp_good) == 0):
#             Jr_vals = np.random.uniform(Jr_lims[0], Jr_lims[1], size = J_patch)
#             Jz_vals = np.random.uniform(Jz_lims[0], Jz_lims[1], size = J_patch)
#             Jp_vals = np.random.uniform(Jphi_lims[0], Jphi_lims[1], size = J_patch)

#             act_Jr = np.array(list(itertools.islice(itertools.cycle(Jr_vals), n_pixel**n_dim)))
#             act_Jz = np.array(list(itertools.islice(itertools.cycle(Jz_vals), n_pixel**n_dim)))
#             act_Jp = np.array(list(itertools.islice(itertools.cycle(Jp_vals), n_pixel**n_dim)))

#             act = np.hstack((act_Jr.reshape(-1, 1), act_Jz.reshape(-1, 1), act_Jp.reshape(-1, 1)))
#             ang = np.random.uniform(0, 2 * np.pi, size = (n_pixel ** n_dim, n_dim))
#             act_ang = np.hstack((act, ang))
#             xv_out = action_mapper(point = act_ang, frequencies = False)
        
#         else:
#             act = np.hstack((Jr_good.reshape(-1, 1), Jz_good.reshape(-1, 1), Jp_good.reshape(-1, 1)))
#             ang = np.random.uniform(0, 2 * np.pi, size = (n_pixel ** n_dim, n_dim))
        
#             act_ang = np.hstack((act, ang))
#             xv_out = action_mapper(point = act_ang, frequencies = False)

#     # return 0 if still NaN/Y==0 values
#     if (np.isnan(xv_out).any(axis=1) | (xv_out[:, 1] == 0)).any():
#         return [0], [0], np.full(n_pixel**3, np.nan), [0]

#     # circularity
#     act = np.array(act)
#     circularity = get_circularity(act.T)
#     xv_out = np.hstack((xv_out, circularity.reshape(-1, 1)))

#     # get galactocentric coords
#     x, y, z    = xv_out[:, 0], xv_out[:, 1], xv_out[:, 2]
#     vx, vy, vz = xv_out[:, 3], xv_out[:, 4], xv_out[:, 5]

#     # convert to galactic coords (l, b, dist)
#     kms = u.km / u.s
#     coord = SkyCoord(x = x * u.kpc, y = y * u.kpc, z = z * u.kpc, 
#                      v_x = vx * kms, v_y = vy * kms, v_z = vz * kms, frame = "galactocentric")
#     l, b, dist_kpc = coord.galactic.l.deg, coord.galactic.b.deg, coord.galactic.distance.kpc

#     E = query_dust(l, b, dist_kpc)

#     return coord, act_ang, xv_out, E

def model_J_dust(action_trans, J_binning, J_bin, J_patch, n_pixel=30, n_dim=3, max_retries=50):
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
        Jr_lims   = inv_trans_action(J_binning[0][J_bin[0]]), inv_trans_action(J_binning[0][J_bin[0]+1])
        Jz_lims   = inv_trans_action(J_binning[1][J_bin[1]]), inv_trans_action(J_binning[1][J_bin[1]+1])
        Jphi_lims = J_binning[2][J_bin[2]], J_binning[2][J_bin[2]+1]

        def draw_tuples(n):
            Jr = np.random.uniform(Jr_lims[0], Jr_lims[1], size=n)
            Jz = np.random.uniform(Jz_lims[0], Jz_lims[1], size=n)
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

        # tile whatever good tuples we have (could be fewer than J_patch) to fill the grid
        act = confirmed_good[np.arange(n_total) % len(confirmed_good)]

    # bin-stratified angles, shuffled to break bin<->row-order correlation
    ang = sample_angles_stratified()
    perm = np.random.permutation(n_total)
    ang = ang[perm]

    act_ang = np.hstack((act, ang))
    xv_out = action_mapper(point=act_ang, frequencies=False)

    circularity = get_circularity(act.T)
    xv_out = np.hstack((xv_out, circularity.reshape(-1, 1)))

    x, y, z    = xv_out[:, 0], xv_out[:, 1], xv_out[:, 2]
    vx, vy, vz = xv_out[:, 3], xv_out[:, 4], xv_out[:, 5]

    kms = u.km / u.s
    coord = SkyCoord(x=x * u.kpc, y=y * u.kpc, z=z * u.kpc,
                      v_x=vx * kms, v_y=vy * kms, v_z=vz * kms, frame="galactocentric")
    l, b, dist_kpc = coord.galactic.l.deg, coord.galactic.b.deg, coord.galactic.distance.kpc

    E = query_dust(l, b, dist_kpc)

    return coord, act_ang, xv_out, E

def model_J_sf(action_trans, coord, act_ang, xv_out, E, isochrone, n_pixel = 30, plot = 1, mh_bin = None):
    if coord == [0]:
        return [0], [0], [0]

    # create array for position, eep
    ang = act_ang[:, 3:]
    l, b, dist_kpc, circ = coord.galactic.l.deg, coord.galactic.b.deg, coord.galactic.distance.kpc, xv_out[:, 6]
    eeps = isochrone["EEP"]

    # apply selection function
    sf_grid_sum = np.zeros(n_pixel**3, dtype=np.float64)
    X_EEP_weight = get_pos_eep(l, b, dist_kpc, circ, eeps, isochrone)
    sf = selection_function(X_EEP_weight, isochrone, E = np.repeat(E, len(eeps), axis = 0), mh_bin = mh_bin)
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

    sf_grid_sum, __ = np.histogramdd(ang, bins = n_pixel, weights = sf_grid_sum.ravel(), 
                                     range = [[0, 2 * np.pi], [0, 2 * np.pi], [0, 2 * np.pi]])

    return sf_grid_sum

def model_sum_variance(model_grid):
    # Variance of sum(model_grid) from Monte Carlo sampling of the orbit. model_J_dust draws one random
    # (J, theta) sample per angle cell, so each cell value is a one-sample estimate. Treat each 2x2x2 block
    # of cells as one stratum with 8 samples ("collapsed strata"): var(block sum) ~ 8 * s^2 within the block.
    # This slightly overestimates the variance (it also counts real variation across the block), PROVIDED each
    # cell has its own independent J draw (J_patch = n_pixel**3 in run_angles.py). If J tuples are shared across
    # cells, the J-sampling noise is correlated between cells and this underestimates it.
    n = model_grid.shape[0]
    if (n % 2 != 0) or (model_grid.shape != (n, n, n)):
        raise ValueError(f"model_sum_variance needs an even, cubic angle grid; got {model_grid.shape}")

    blocks = model_grid.reshape(n // 2, 2, n // 2, 2, n // 2, 2).transpose(0, 2, 4, 1, 3, 5).reshape(-1, 8)
    return np.sum(8 * np.var(blocks, axis = 1, ddof = 1))

def norm_factor(data_grid, model_grid, isochrone, action, tbin = 30, plot = True):
    # unravel data, model
    data = data_grid.ravel()
    model = model_grid.ravel()

    # check if model or grid has all zeros
    if (np.nansum(model) == 0) | (np.nansum(data) == 0):
        return 0, [0, 0], [0, 0], 0

    # With a single normalisation, the Poisson likelihood over angle cells is maximised at
    # N_J = N_obs / P, where P = sum(model) is the fraction of living stars on this orbit that are observed.
    # All observed stars are used: model == 0 in a cell only means its single sample missed the observable
    # region, so dropping those stars (as an earlier version did) biased N_J low.
    N_obs = np.sum(data)
    P = np.sum(model)
    bestnorm = N_obs / P

    # stars in cells where the model is nonzero (saved as NN); Ndat - NN stars fall where the model is zero,
    # a diagnostic of sampling noise or data-model mismatch
    n_model_nonzero = int(np.sum(data[model > 0]))

    # fractional error: Poisson on N_obs plus Monte Carlo sampling of P
    frac_err = np.sqrt(1 / N_obs + model_sum_variance(model_grid) / P**2)

    # find mass of pixel
    nstar2mstar_living = np.median(isochrone["nstarmstar_living"])
    nstar2mstar_remnant = np.median(isochrone["nstarmstar_remnant"])
    Jpixel_living = bestnorm * nstar2mstar_living
    Jpixel_living_err = Jpixel_living * frac_err

    Jpixel_remnant = bestnorm * nstar2mstar_remnant
    Jpixel_remnant_err = Jpixel_remnant * frac_err

    # plot
    if plot:
        action_inv_trans = [inv_trans_action(action[0]), inv_trans_action(action[1]), action[2]]
        round_action = np.round(action_inv_trans).astype(int).tolist()
        par = r"(\vec{\theta} \mid \vec{J} =$" + f"{round_action})"

        good_Thist  = data_grid * (model_grid != 0)
        good_sfgrid = model_grid * (model_grid != 0)
        __, __, vmaxes = plot_utils.plotT_3dhist(good_Thist, title = r"Data: $N_{\rm obs}" + par + f", N = {int(np.sum(data))}", tbin = tbin, perc = 98)
        __, __, __ = plot_utils.plotT_3dhist(bestnorm * good_sfgrid, title = r"Model: $N_J \cdot N_{\rm pred}" + par + ", where $N_J$ = {:.2E}".format(bestnorm) + 
             r" and $M_J =$ {:.2E} $M_\odot$".format(nstar2mstar_living), tbin = tbin, input_vmax = vmaxes)
        
        resids = (good_Thist - bestnorm * good_sfgrid) / np.sqrt(bestnorm * good_sfgrid)
        plot_utils.plotT_3dhist(resids, tbin = tbin,
                     title = r"Normalized Residuals: $N_{\rm obs}" + par + r"$ - N_J \cdot N_{\rm pred}" + par, # + "\nSkew = {:.2f}, Poisson deviance = {}".format(skew, int(poisson_deviance)), 
                     equal_lims = True, perc = 97, cmap = "RdBu")

    return bestnorm, [Jpixel_living, Jpixel_living_err], [Jpixel_remnant, Jpixel_remnant_err], n_model_nonzero