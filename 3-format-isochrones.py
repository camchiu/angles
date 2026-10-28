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
assert len(gaia_iso_list) == len(wise_iso_list), f"{len(gaia_iso_list)} UBVR vs {len(wise_iso_list)} WISE isochrone files"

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

# stars below this initial mass are still on the main sequence with no mass loss at our oldest age (14 Gyr),
# so their current mass equals their initial mass. On the MIST v1.2 grid at log age 10.15 the lowest
# post-main-sequence initial mass is 0.751 Msun ([Fe/H] = -1.75); 0.70 leaves a margin.
MAX_UNEVOLVED_MASS = 0.70

def living_mass_per_star(init_ms, star_ms, wj, N_LIVING, label = ""):
    # Mean current mass per living star, averaging over ALL living stars from M_LO to m_TO.
    # wj is normalised by N_LIVING = int_{M_LO}^{m_TO} imf, but sum(wj * star_ms) only covers the masses
    # present in the isochrone. If the isochrone starts above M_LO (some interpolated MIST isochrones do),
    # the uncovered dwarfs are counted in N_LIVING but missing from the mass sum, which biases this low.
    # Those dwarfs are unevolved, so their mass is added analytically from the IMF.
    m_lo_iso = init_ms[0]

    if m_lo_iso > MAX_UNEVOLVED_MASS:
        raise ValueError(f"{label}: isochrone starts at initial mass {m_lo_iso:.3f} Msun > {MAX_UNEVOLVED_MASS}; "
                         "the missing stars may be evolved, so they cannot be filled in analytically. "
                         "Regenerate this isochrone down to 0.1 Msun.")

    if not np.isclose(star_ms[0], m_lo_iso, rtol = 0.01):
        raise ValueError(f"{label}: lowest-mass isochrone point has star_mass {star_ms[0]:.4f} != initial_mass "
                         f"{m_lo_iso:.4f}; it has already lost mass, so the stars below it may not be unevolved.")

    m_covered = np.sum(wj * star_ms)
    m_missing = scipy.integrate.quad(kroupa_imf_m, M_LO, m_lo_iso)[0] / N_LIVING if m_lo_iso > M_LO else 0.

    return m_covered + m_missing, m_covered

truncated_files = []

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
    coverage = [] # (log_age, min initial mass, uncorrected and corrected living mass per star)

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
        log_age = age_iso["log10_isochrone_age_yr"].iloc[0]
        label   = f"{gaia_iso_list[ii]} logage={log_age:.2f}"

        # the mass bins below assume initial mass does not decrease along the isochrone
        # (repeated masses at consecutive EEPs occur in MIST and just give zero-width bins)
        if np.any(np.diff(init_ms) < 0):
            raise ValueError(f"{label}: initial_mass decreases with EEP; IMF bins would be invalid.")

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

        # living mass per living star, including stars below the isochrone's lowest mass
        m_living, m_living_covered = living_mass_per_star(init_ms, star_ms, wj, N_LIVING, label = label)
        if not (0.2 < m_living < 0.6):
            print(f"WARNING {label}: nstarmstar_living = {m_living:.3f} Msun is outside the expected 0.2-0.6 range")
        coverage.append((log_age, init_ms[0], m_living_covered, m_living))

        # save in df
        iso_cut["delta_m"]    = delta_m
        iso_cut["imf_weight"] = imf
        iso_cut["weight"]     = wj
        iso_cut["nstarmstar_created"] = M_CREATED / N_LIVING       # mass formed (0.1-100 Msun) per living star
        iso_cut["nstarmstar_living"] = m_living                    # includes the dwarfs below the isochrone's lowest mass
        iso_cut["nstarmstar_living_covered"] = m_living_covered    # isochrone masses only (the pre-fix value)
        iso_cut["nstarmstar_living_uncovered"] = m_living - m_living_covered
        iso_cut["min_initial_mass"] = init_ms[0]
        iso_cut["nstarmstar_remnant"] = scipy.integrate.quad(lambda m: m_remnant(m, feh_gaia) * kroupa_imf(m), m_TO, M_HI)[0] / N_LIVING

        if cc == 0:
            isochrone = iso_cut
        else:
            isochrone = pd.concat((isochrone, iso_cut))

    # report low-mass coverage for this file; a correction > 1% means the isochrone started above M_LO
    coverage = np.array(coverage)
    ratio = coverage[:, 3] / coverage[:, 2]
    print(f"  {len(coverage)} ages: min initial mass {coverage[:, 1].min():.3f}-{coverage[:, 1].max():.3f} Msun, "
          f"nstarmstar_living {coverage[:, 3].min():.3f}-{coverage[:, 3].max():.3f}, "
          f"correction factor {ratio.min():.3f}-{ratio.max():.3f}")
    if ratio.max() > 1.01:
        truncated_files.append((gaia_iso_list[ii], coverage[:, 1].max(), ratio.max()))

    teff_mask = (10 ** isochrone["log_Teff"]) < 5200
    logg_mask = (isochrone["log_g"] < 3.5)
    isochrone = isochrone[teff_mask & logg_mask]

    isochrone.to_csv(f"data/isochrones/combined_mist/{gaia_iso_list[ii][:15]}.csv", index = False)

print("\nIsochrones not covering 0.1 Msun (nstarmstar_living corrected analytically):")
for name, m_lo, factor in truncated_files:
    print(f"  {name}: min initial mass up to {m_lo:.3f} Msun, living mass per star raised by up to {factor:.3f}x")
if len(truncated_files) == 0:
    print("  none")
