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
a23 = Table.read("data/gaia_data/table_2_catwise.fits-001").to_pandas()

# add better distance data
bj = Table.read("data/gaia_data/a23_tab2_catwise_bjdist.fits.gz").to_pandas()
a23["distance_kpc"] = bj["r_med_geo"] / 1e3

# add better metallicity data
alpha = Table.read("data/gaia_data/a23_catwise_tab2_sourceid_aspgap.fits").to_pandas() 
# source_id, moh_xp, e_moh_xp, aom_xp, e_aom_xp == [M/H], [alpha/M]

a23["mh"]     = alpha["moh_xp"]
a23["mh_err"] = alpha["e_moh_xp"]

a23["am"]     = alpha["aom_xp"]
a23["am_err"] = alpha["e_aom_xp"]

# add better physical parameters from XP spectra
table_id = pd.DataFrame(index = a23["source_id"])

for ii in range(10):
    filename = f"data/gaia_data/xpparams/xpparams_v2_zenodo_0{ii}.h5"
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

dist_combined = np.where(q_mask.values,
                         table_concat["dist_zhang"].values,     # zhang for reliable quality
                         table_concat["distance_kpc"].values)   # bj for others
table_concat["d_kpc"] = dist_combined

table_concat.to_parquet('data/gaia_data/combined_full_table.parquet', index = True)

# take out globular cluster members
gc_mems = np.load("data/gaia_data/gc_members.npy") # membership probability > 0.01 in Vasiliev+
in_gc   = np.isin(table_concat["source_id"], gc_mems) 

# final cleaned, merged data
BP_lim = 16.5       # limiting brightness for precise metallicities
G_bright = 6        # bright limit of the selection function map (S = 0 for G < 6)

clean = ((~in_gc) & 
         (~np.isnan(table_concat["radial_velocity"])) &
         (table_concat["phot_bp_mean_mag"] < BP_lim) &
         (table_concat["phot_g_mean_mag"] > G_bright) &
         (table_concat["mh_xgboost"] > -2) & 
         (table_concat["mh_xgboost"] < 0.5) & 
         ~np.isnan(table_concat["am"]) &
         (table_concat["d_kpc"] > 0))

table = table_concat[clean].copy()

# convert to galactocentric rf
coord = SkyCoord(ra = table["ra"].values * u.deg, dec = table["dec"].values * u.deg, 
                 pm_ra_cosdec = table["pmra"].values * u.mas / u.yr,
                 pm_dec = table["pmdec"].values * u.mas / u.yr,
                 distance = table["d_kpc"].values * u.kpc,
                 radial_velocity = table['radial_velocity'].values * u.km / u.s)

galcen = coord.galactocentric

table["x"] = galcen.x.value
table["y"] = galcen.y.value
table["z"] = galcen.z.value

table["vx"] = galcen.v_x.value
table["vy"] = galcen.v_y.value
table["vz"] = galcen.v_z.value

# set units (in Msun, kpc, km/s)
agama.setUnits(length = 1, velocity = 1, mass = 1)

# mw potential
mwpot = agama.Potential('software/agama/data/PriceWhelan22.ini')
action_finder = agama.ActionFinder(mwpot) # transforms from position/velocity coordinates to actions/angles
cartesian_datastack = np.vstack((table['x'], table['y'], table['z'], 
                                 table['vx'], table['vy'], table['vz'])).T

# convert Cartesian x, v coordinates to cylindrical action, angle coordinates (r, z, phi)
out = action_finder(point = cartesian_datastack, angles = True, frequencies = False)

Jdata, Tdata = out[0].copy(), out[1].copy() # action, angle

table["Jr"], table["Jz"], table["Jphi"] = Jdata[:, 0], Jdata[:, 1], Jdata[:, 2]
table["Tr"], table["Tz"], table["Tphi"] = Tdata[:, 0], Tdata[:, 1], Tdata[:, 2]

# add circularity
angles_utils.init_agama()
table['circularity'] = angles_utils.get_circularity_xv(cartesian_datastack)

# mask problematic stars
prob = ((table["mh_xgboost"] < -1) & 
        (table["circularity"] > 0.98) & 
        (table["phot_bp_mean_mag"] > 14.5))

# drop unbound stars / failed action or circularity estimates
finite = (np.isfinite(table[["Jr", "Jz", "Jphi", "Tr", "Tz", "Tphi"]]).all(axis = 1) &
          np.isfinite(table["circularity"]))
table = table[~prob & finite].copy()

# alpha distribution from Viswanathan+2025
fmin, fmid, fmax = -2.0, -1.0, 0.5

fehp_hia = np.array([-0.6, 0.125])
afep_hia = np.array([0.28, 0.10])
fehp_loa = np.array([-0.8, 0.07])
afep_loa = np.array([0.21, 0.03])

hia_line = np.interp(table['mh_xgboost'], fehp_hia, afep_hia)
loa_line = np.interp(table['mh_xgboost'], fehp_loa, afep_loa)

hia = (table['am'] > hia_line) & (table['mh_xgboost'] >= fmid) & (table['mh_xgboost'] <= fmax)
loa = (table['am'] < loa_line) & (table['mh_xgboost'] >= fmid) & (table['mh_xgboost'] <= fmax)
gap = ~hia & ~loa & (table['mh_xgboost'] >= fmin) & (table['mh_xgboost'] <= fmax)

table["afe_label"] = ""
table.loc[hia, "afe_label"] = "hia"
table.loc[loa, "afe_label"] = "loa"
table.loc[gap, "afe_label"] = "gap"

Jdata = np.vstack([table["Jr"], table["Jz"], table["Jphi"]]).T
Tdata = np.vstack([table["Tr"], table["Tz"], table["Tphi"]]).T

Jdata[:, 0] = np.sqrt(Jdata[:, 0])
Jdata[:, 1] = np.sqrt(Jdata[:, 1])

table["afe_num"] = table["afe_label"].map({"loa": 0, "hia": 1, "gap": 2})
J_mh_aa_data = np.column_stack((Jdata, table["mh_xgboost"].values, table["afe_num"].values))

np.save("data/gaia_data/J_full", J_mh_aa_data)
np.save("data/gaia_data/T_full", Tdata)
table.to_parquet('data/gaia_data/clean_table.parquet', index = True)