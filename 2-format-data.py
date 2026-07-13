# import packages
from astropy.table import Table
import numpy as np
from astropy.coordinates import SkyCoord
import pandas as pd
import h5py
import astropy.units as u
import agama
import angles_utils
from tqdm import tqdm

# gaia dr3
a23 = Table.read("data/table_2_catwise.fits-001").to_pandas()

# add better distance data
bj = Table.read("data/a23_tab2_catwise_bjdist.fits.gz").to_pandas()
a23["distance_kpc"] = bj["r_med_geo"] / 1e3

# add better metallicity data
alpha = Table.read("data/a23_catwise_tab2_sourceid_aspgap.fits").to_pandas() 
# source_id, moh_xp, e_moh_xp, aom_xp, e_aom_xp == [M/H], [alpha/M]

a23["mh"]     = alpha["moh_xp"]
a23["mh_err"] = alpha["e_moh_xp"]

a23["am"]     = alpha["aom_xp"]
a23["am_err"] = alpha["e_aom_xp"]

# convert to galactocentric rf
coord = SkyCoord(ra = a23["ra"].values * u.deg, dec = a23["dec"].values * u.deg, 
                 pm_ra_cosdec = a23["pmra"].values * u.mas / u.yr,
                 pm_dec = a23["pmdec"].values * u.mas / u.yr,
                 distance = a23["distance_kpc"].values * u.kpc,
                 radial_velocity = a23['radial_velocity'].values * u.km / u.s)

a23["x"] = coord.galactocentric.x.value
a23["y"] = coord.galactocentric.y.value
a23["z"] = coord.galactocentric.z.value

a23["vx"] = coord.galactocentric.v_x.value
a23["vy"] = coord.galactocentric.v_y.value
a23["vz"] = coord.galactocentric.v_z.value

# add better physical parameters from XP spectra
table_id = pd.DataFrame(index = a23["source_id"])

for ii in range(10):
    filename = f"data/xpparams/xpparams_v2_zenodo_0{ii}.h5"
    zhang_file = h5py.File(filename, 'r')
    source_id = zhang_file["gdr3_source_id"][()]
    quality_flags = zhang_file["quality_flags"][()] 
    st_params = zhang_file["stellar_params_est"][()] 

    zhang_dict = {"quality_flag": quality_flags,
                  "Teff_zhang": st_params[:, 0] * 1e3, # Kelvin
                  "FeH_zhang":  st_params[:, 1],       # dex
                  "logg_zhang": st_params[:, 2],       # dex
                  "E_zhang":    st_params[:, 4],       # mag
                  "parallax_zhang":  st_params[:, 5]}  # mas
    zhang_data = pd.DataFrame(zhang_dict, index = source_id)

    if ii == 0:
        merge = table_id.merge(zhang_data, left_index = True, right_index = True, how = 'inner')
    
    else:
        merge2 = table_id.merge(zhang_data, left_index = True, right_index = True, how = 'inner')
        merge = pd.concat([merge, merge2])

table_concat = pd.concat([a23.reset_index(drop = True), merge.reset_index(drop = True)], axis = 1) # already in right order

table_concat["dist_zhang"] = 1 / table_concat["parallax_zhang"]
q_mask = table_concat["quality_flag"] == 0 # < 8

dist_combined = ((q_mask.values * table_concat["dist_zhang"].values) +     # zhang for reliable quality
                 (~q_mask.values * table_concat["distance_kpc"].values))   # bj for others
table_concat["d_kpc"] = dist_combined

table_concat.to_parquet('data/combined_full_table.parquet', index = True)

# take out globular cluster members
gc_mems = np.load("data/gc_members.npy") # membership probability > 0.01 in Vasiliev+
in_gc   = np.isin(table_concat["source_id"], gc_mems) 

# final cleaned, merged data
BP_lim = 16.5       # limiting brightness for precise metallicities

clean = ((~in_gc) & 
         (~np.isnan(table_concat["radial_velocity"])) &
         (table_concat["phot_bp_mean_mag"] < BP_lim) & 
         (table_concat["mh"] > -2) & 
         (table_concat["mh"] < 0.5) & 
         ~np.isnan(table_concat["am"]))

table = table_concat[clean]

# set units (in Msun, kpc, km/s)
units = agama.setUnits(length = 1, velocity = 1, mass = 1)

# mw potential
mwpot = agama.Potential('software/agama/data/PriceWhelan22.ini') ### components?

action_finder = agama.ActionFinder(mwpot) # transforms from position/velocity coordinates to actions/angles
action_mapper = agama.ActionMapper(mwpot) # transforms from actions/angles to position/velocity coordinates

cartesian_datastack = np.vstack((table['x'], table['y'], table['z'], 
                                 table['vx'], table['vy'], table['vz'])).T

# convert Cartesian x, v coordinates to cylindrical action, angle coordinates (r, z, phi)
out = action_finder(point = cartesian_datastack, angles = True, frequencies = False)

Jdata, Tdata = out[0].copy(), out[1].copy() # action, angle

Jdata[:, 0] = angles_utils.trans_action(Jdata[:, 0])
Jdata[:, 1] = angles_utils.trans_action(Jdata[:, 1])

table["log_Jr"], table["log_Jz"], table["Jphi"] = Jdata[:, 0], Jdata[:, 1], Jdata[:, 2]
table["Tr"], table["Tz"], table["Tphi"]         = Tdata[:, 0], Tdata[:, 1], Tdata[:, 2]

# add circularity
table['circularity'] = angles_utils.get_circulairty(Jdata.T)
table.to_parquet('data/clean_table.parquet', index = True)

# mask problematic stars
prob = ((table["mh"] < -1) & 
        (table["circularity"] > 0.98) & 
        (table["phot_bp_mean_mag"] > 14.5))
table = table[~prob]

# alpha distribution
fmin, fmax = -2.0, 0.5
fehp = np.array([-3.0, -2.0, -1.0, -0.4, 0.0, 0.5])
afep = np.array([0.20, 0.20, 0.15, 0.15, 0.08, 0.04])
afeline = np.interp(table['mh'], fehp, afep)
gap = 0.02

hia = (table['mh'] > fmin) & (table['am'] >= afeline + gap) & (table['mh'] < fmax)
loa = (table['mh'] > fmin) & (table['am'] <= afeline - gap) & (table['mh'] < fmax)
mid = (table['mh'] > fmin) & (table['am'] < afeline + gap) & (table['am'] > afeline - gap) & (table['mh'] < fmax)

# slice by metallicity
nbin_mh = 25
mh_binning = np.linspace(-2, 0.5, nbin_mh+1)
mh_vals = np.array([(mh_binning[i] + mh_binning[i+1]) / 2 for i in range(len(mh_binning) - 1)])

# Jdata = np.vstack([table["log_Jr"], table["log_Jz"], table["Jphi"]]).T
# Tdata = np.vstack([table["Tr"], table["Tz"], table["Tphi"]]).T

table["afe_num"] = table["afe_label"].map({"loa": 0, "hia": 1, "mid": 2})

J_mh_aa_data = np.column_stack((Jdata, table["mh"].values, table["afe_num"].values))
# T_mh_aa_data = np.column_stack((Tdata, table["mh"].values, table["afe_num"].values))

np.save("data/cut_data/Jdata_25_gap/J_full", J_mh_aa_data)
np.save("data/cut_data/Tdata_25_gap/T_full", Tdata)

# def save_met_bin(Jdata, Tdata, table, mm, mh_binning, alpha = "hia"):
#     if alpha == "hia":
#         alpha_mask = (table['mh'] > fmin) & (table['am'] >= afeline + gap) & (table['mh'] < fmax)
#     elif alpha == "loa":
#         alpha_mask = (table['mh'] > fmin) & (table['am'] <= afeline - gap) & (table['mh'] < fmax)
#     elif alpha == "mid":
#         alpha_mask = (table['mh'] > fmin) & (table['am'] < afeline + gap) & (table['am'] > afeline - gap) & (table['mh'] < fmax)

#     mh_lims = mh_binning[mm], mh_binning[mm+1]
    
#     mh_mask = ((table["mh"] >= mh_lims[0]) & 
#                (table["mh"] < mh_lims[1]))
    
#     J_cut = Jdata[alpha_mask & mh_mask]
#     T_cut = Tdata[alpha_mask & mh_mask]

#     path = "data/cut_data/"
#     Jfile = path + "Jdata_25_gap/J_" + alpha + f"_mh{mm}"
#     Tfile = path + "Tdata_25_gap/T_" + alpha + f"_mh{mm}"
#     np.save(Jfile, J_cut)
#     np.save(Tfile, T_cut)

#     return J_cut, T_cut

# for ii in range(nbin_mh):
#     __ = save_met_bin(Jdata, Tdata, table, ii, mh_binning, alpha = "hia")
#     __ = save_met_bin(Jdata, Tdata, table, ii, mh_binning, alpha = "loa")
#     __ = save_met_bin(Jdata, Tdata, table, ii, mh_binning, alpha = "mid")