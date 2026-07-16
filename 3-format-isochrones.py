# import necessary packages
import os
from astropy.io import ascii
import numpy as np
import scipy
import pandas as pd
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

path1 = "data/isochrones/MIST_v1.2_vvcrit0.4_UBVRIplus"
path2 = "data/isochrones/MIST_v1.2_vvcrit0.4_WISE"

gaia_iso_list = np.sort(os.listdir(path1))[1:] # get rid of desktop store file
wise_iso_list = np.sort(os.listdir(path2))[1:]

for ii in range(len(gaia_iso_list)):
    # open isochrones
    path_gaia = path1 + "/" + gaia_iso_list[ii]
    path_wise = path2 + "/" + wise_iso_list[ii]

    # open gaia phot
    gaia_iso_table = ascii.read(path_gaia, header_start = 12)
    gaia_iso = gaia_iso_table.to_pandas()
    gaia_iso = gaia_iso[gaia_iso["log10_isochrone_age_yr"] > 8.99]

    # double check feh
    feh_gaia = float(path_gaia[61:65])
    if path_gaia[60] == "m":
        feh_gaia *= -1
    print(feh_gaia)
    assert np.round(np.median(gaia_iso["[Fe/H]_init"]), 2) == feh_gaia

    # open wise phot
    wise_iso_table = ascii.read(path_wise, header_start = 12)
    wise_iso = wise_iso_table.to_pandas()
    wise_iso = wise_iso[wise_iso["log10_isochrone_age_yr"] > 8.99]

    # double check feh
    feh_wise = float(path_wise[56:60])
    if path_wise[55] == "m":
        feh_wise *= -1
    assert np.round(np.median(wise_iso["[Fe/H]_init"]), 2) == feh_wise

    # drop unused columns from gaia isochrone
    drop_cols = gaia_iso.columns[9:30]
    gaia_iso = gaia_iso.drop(drop_cols, axis = 1)

    # add wise magnitudes
    iso = gaia_iso.merge(wise_iso[["WISE_W1", "WISE_W2"]], left_index = True, right_index = True, how = 'left')

    # add weights
    chunk_points = (iso["EEP"].diff() <= 0).cumsum()
    chunks = [group.reset_index(drop = True) for _, group in iso.groupby(chunk_points)]
    for cc in range(len(chunks)):
        age_iso = chunks[cc]
        # age_iso = age_iso[age_iso["EEP"] < 810]
        iso_init_masses = age_iso["initial_mass"].values
        iso_star_masses = age_iso["star_mass"].values

        # delta m
        sort_idx = np.argsort(iso_init_masses)
        unsort_idx = np.argsort(sort_idx)
        sorted_m = iso_init_masses[sort_idx]
        delta_m_sorted = np.gradient(sorted_m)
        delta_m = delta_m_sorted[unsort_idx]

        # integrate imf
        m_max = 100
        imf = np.zeros(len(delta_m))
        for mm in range(len(age_iso)):
            dm1, dm2 = delta_m[mm] / 2, delta_m[mm] / 2
            if mm == 0:
                dm1 = 0
            if mm == (len(delta_m)-1):
                dm2 = m_max-iso_init_masses[mm]
            imf[mm] = scipy.integrate.quad(kroupa_imf, iso_init_masses[mm] - dm1, iso_init_masses[mm] + dm2)[0]

        # weights
        wj_unnorm = imf
        wj_norm = wj_unnorm / np.sum(wj_unnorm)

        # save to isochrone df
        age_iso["delta_m"]    = delta_m
        age_iso["imf_weight"] = imf
        age_iso["weight"]     = wj_norm
        age_iso["nstarmstar_living"] = np.sum(wj_norm * iso_star_masses)
        age_iso["nstarmstar_initial"] = scipy.integrate.quad(kroupa_imf_m, 0.1, m_max)[0] / scipy.integrate.quad(kroupa_imf, 0.1, m_max)[0]
        age_iso["nstarmstar_dead"] = age_iso["nstarmstar_initial"] - age_iso["nstarmstar_living"]

        if cc == 0:
            isochrone = age_iso
        else:
            isochrone = pd.concat((isochrone, age_iso))

    # save merged isochrone
    new_name = "data/isochrones/" + gaia_iso_list[ii][:38] + ".csv"
    isochrone.to_csv(new_name)