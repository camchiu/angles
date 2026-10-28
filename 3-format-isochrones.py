# import necessary packages
import os
from astropy.io import ascii
import numpy as np
import scipy
import pandas as pd
import sys
import ifmr
pd.options.mode.chained_assignment = None # overwriting values in df without warnings

def kroupa_imf(m, m_break = 0.5, a1 = -1.3, a2 = -2.3):
    if m < m_break:
        return m**a1
    else:
        norm_factor = m_break**(a1 - a2)
        return norm_factor * m**a2

def kroupa_imf_m(m, m_break = 0.5, a1 = -1.3, a2 = -2.3):
    if m < m_break:
        return m * m**a1
    else:
        norm_factor = m_break**(a1 - a2)
        return norm_factor * m * m**a2

sys.path.append("/Users/camillechiu/Desktop/angles/angles_final/software/SPISEA/spisea")
ifmr_obj = ifmr.IFMR_Spera15()
def m_remnant(m, met):
    return ifmr_obj.generate_death_mass(np.array([m]), np.array([met]))[0][0]

path1 = "data/isochrones/UBVR"
path2 = "data/isochrones/WISE"

gaia_iso_list = np.sort([f for f in os.listdir(path1) if not f.startswith(".")]) # skip .DS_Store and other hidden files
wise_iso_list = np.sort([f for f in os.listdir(path2) if not f.startswith(".")])
assert len(gaia_iso_list) == len(wise_iso_list)

keep_cols = ['EEP', 'log10_isochrone_age_yr', 'initial_mass', 'star_mass',
             'log_Teff', 'log_g', '[Fe/H]_init', '[Fe/H]',
             'Gaia_G_EDR3', 'Gaia_BP_EDR3', 'Gaia_RP_EDR3', 'phase']

def open_file(ii, which = "gaia"):
    if which == "gaia":
        path = path1 + "/" + gaia_iso_list[ii]
    elif which == "wise":
        path = path2 + "/" + wise_iso_list[ii]
    
    print(path)
    iso_table = ascii.read(path, header_start = 12)
    iso = iso_table.to_pandas()
    iso = iso[iso["log10_isochrone_age_yr"] >= 9.0] # cut to isochrones > 1 Gyr

    feh = np.round(float(path[26:29]) * 1e-2, 2)
    if path[25] == "m":
        feh *= -1
    assert np.round(np.mean(iso["[Fe/H]_init"]), 2) == feh, print(feh, np.round(np.mean(iso["[Fe/H]_init"]), 2))

    afe = float(path[35]) * 1e-1

    return iso, feh, afe

M_LO, M_HI = 0.1, 100.0           # Kroupa IMF integration limits
N_TOT             = scipy.integrate.quad(kroupa_imf,   M_LO, M_HI)[0]
M_FORMED_PER_STAR = scipy.integrate.quad(kroupa_imf_m, M_LO, M_HI)[0] / N_TOT

for ii in range(len(gaia_iso_list)):
    iso_gaia, feh_gaia, afe_gaia = open_file(ii, which = "gaia")
    iso_wise, feh_wise, afe_wise = open_file(ii, which = "wise")

    assert feh_gaia == feh_wise
    assert afe_gaia == afe_wise
    print(feh_gaia, afe_gaia)

    # merge
    iso_gaia = iso_gaia[keep_cols]
    iso = iso_gaia.merge(iso_wise[["WISE_W1", "WISE_W2"]], left_index = True, right_index = True, how = 'left')

    # chunk by age
    chunk_points = (iso["EEP"].diff() <= 0).cumsum()
    chunks = [group.reset_index(drop = True) for _, group in iso.groupby(chunk_points)]

    for cc in range(len(chunks)):
        # get chunk
        age_iso = chunks[cc]

        # cut to only living, sparser eep binning for > RGB
        iso_cut = age_iso[age_iso["phase"] <= 5]
        eep_mask = (iso_cut["EEP"] <= 808) | ((iso_cut["EEP"] > 808) & ((iso_cut["EEP"] - 808) % 10 == 0))
        iso_cut = iso_cut[eep_mask]

        # get masses
        init_ms = iso_cut["initial_mass"].values
        star_ms = iso_cut["star_mass"].values

        # compute imf
        n = len(init_ms)
        edges = np.empty(n + 1)
        edges[0]     = init_ms[0]
        edges[1:n]   = 0.5 * (init_ms[:-1] + init_ms[1:])
        edges[n]     = init_ms[-1]
        imf = np.array([scipy.integrate.quad(kroupa_imf, edges[j], edges[j + 1])[0] for j in range(n)])
        delta_m = edges[1:] - edges[:-1]

        # compute weights
        m_iso_min = init_ms[0]
        m_TO = init_ms.max()
        N_LIVING = scipy.integrate.quad(kroupa_imf, M_LO, m_TO)[0]
        N_CREATED = scipy.integrate.quad(kroupa_imf, M_LO, M_HI)[0]
        M_CREATED = scipy.integrate.quad(kroupa_imf_m, M_LO, M_HI)[0]
        wj = imf / N_LIVING
        
        # save in df
        iso_cut["delta_m"]    = delta_m
        iso_cut["imf_weight"] = imf
        iso_cut["weight"]     = wj
        iso_cut["nstarmstar_created"] = M_CREATED / N_LIVING
        iso_cut["nstarmstar_living_covered"] = np.sum(wj * star_ms)
        iso_cut["nstarmstar_living_uncovered"] = scipy.integrate.quad(kroupa_imf_m, M_LO, m_iso_min)[0] / N_LIVING
        iso_cut["nstarmstar_living"] = iso_cut["nstarmstar_living_covered"] + iso_cut["nstarmstar_living_uncovered"]
        iso_cut["nstarmstar_remnant"] = scipy.integrate.quad(lambda m: m_remnant(m, feh_gaia) * kroupa_imf(m), m_TO, M_HI)[0] / N_LIVING

        if cc == 0:
            isochrone = iso_cut
        else:
            isochrone = pd.concat((isochrone, iso_cut))

    print("difference: x{:.2f}-{:.2f}".format(np.min(isochrone["nstarmstar_living"] / isochrone["nstarmstar_living_covered"]), np.max(isochrone["nstarmstar_living"] / isochrone["nstarmstar_living_covered"])))

    teff_mask = (10 ** isochrone["log_Teff"]) < 5200
    logg_mask = (isochrone["log_g"] < 3.5)
    isochrone = isochrone[teff_mask & logg_mask]

    isochrone.to_csv(f"data/isochrones/combined_mist/{gaia_iso_list[ii][:15]}.csv", index = False)