# Lookup of the XP + RV selection function built by 3-format-selection-function.py.
# Shared by angles_utils (the model) and 3-validate-selection-function.py, so both evaluate exactly the same thing.

import numpy as np
import healpy as hp
from scipy.special import ndtr
import astropy.units as u
from astropy.coordinates import SkyCoord

def load_sf(path = "data/selection_function/xp_rv_sf.npz"):
    f = np.load(path)
    sf = {key: f[key] for key in ["sf", "g_edges", "c_edges"]}
    sf["nside"] = 2**int(f["hp_level"])
    # optional: metallicity dependence of the abundance factor (see 3-format-selection-function.py)
    for key in ["ab_rho", "mh_ab_edges", "g_ab_edges", "pix_zone", "plx_logsig", "plx_q", "plx_g_ranges"]:
        if key in f.files:
            sf[key] = f[key]
    if not (bool(f["nest"]) and str(f["frame"]) == "icrs"):
        raise ValueError(f"{path}: expected a nested ICRS healpix map")
    return sf

def sf_pixels(sf, l, b):
    # Galactic (l, b) in deg -> nested ICRS healpix index of the map (GAIA_HEALPIX_INDEX convention)
    icrs = SkyCoord(l = np.atleast_1d(l) * u.deg, b = np.atleast_1d(b) * u.deg, frame = "galactic").icrs
    return hp.ang2pix(sf["nside"], icrs.ra.deg, icrs.dec.deg, nest = True, lonlat = True)

# Gaia parallax-uncertainty inflation for isolated sources with RUWE < 1.4 and Lindegren-corrected parallaxes,
# true / reported sigma (El-Badry, Rix & Heintz 2021, MNRAS 506, 2269, Eq. 16; valid for 7 < G < 21).
# Set PLX_INFLATE = False for the f = 1 systematic.
PLX_INFLATE = True
def plx_inflation(G):
    G = np.clip(G, 7, 21)
    return 0.21 * np.exp(-(G - 12.65)**2 / 0.90**2) + 1.141 + 0.0040 * G - 0.00062 * G**2

def plx_pass_prob(sf, ipix, G, plx_true):
    # P(catalogue parallax / catalogue parallax_error > 4) for a star of true parallax plx_true [mas] at healpixel ipix
    # with apparent G. The catalogue error is the measured median for (pixel, G) times the star-to-star scatter,
    # integrated over its quantiles; the catalogue parallax scatters about the truth by f(G) x that error. No
    # zero-point term: the sample's parallaxes are already zero-point corrected (A23).
    G = np.atleast_1d(G).astype(float)
    n_g = sf["plx_logsig"].shape[1]
    ig = np.clip(np.floor((G - sf["g_edges"][0]) / (sf["g_edges"][1] - sf["g_edges"][0])).astype(int), 0, n_g - 1)
    r = np.clip(np.digitize(G, sf["plx_g_ranges"]) - 1, 0, len(sf["plx_g_ranges"]) - 2)
    sig = 10**(sf["plx_logsig"][ipix, ig][:, None] + sf["plx_q"][r, sf["pix_zone"][ipix]])  # (n, n_quantiles), mas
    f = plx_inflation(G)[:, None] if PLX_INFLATE else 1.
    return ndtr((np.atleast_1d(plx_true)[:, None] - 4 * sig) / (f * sig)).mean(axis = 1)

def ab_rho_factor(sf, ipix, G, mh):
    # metallicity correction of the abundance factor, rho([M/H] | G range, sky zone of the pixel), nearest cell
    def cell(x, edges):
        return np.clip(np.digitize(x, edges) - 1, 0, len(edges) - 2)
    return sf["ab_rho"][cell(np.broadcast_to(mh, np.shape(G)), sf["mh_ab_edges"]), cell(G, sf["g_ab_edges"]),
                        sf["pix_zone"][ipix]]

def sf_lookup(sf, l, b, G, G_RP, ipix = None, mh = None):
    # Selection probability at sky position (l, b) for a star with apparent G and G - RP (extinction included).
    # Nearest healpixel; bilinear interpolation between bin centres in (G, G - RP). ipix (from sf_pixels) can be
    # passed to skip the coordinate transform. If mh ([M/H] of the population being modelled) is given and the map
    # has it, the abundance factor's metallicity dependence is applied.
    if ipix is None:
        ipix = sf_pixels(sf, l, b)
    G, G_RP = np.atleast_1d(G).astype(float), np.atleast_1d(G_RP).astype(float)

    def frac_index(x, edges):
        centres = 0.5 * (edges[1:] + edges[:-1])
        t = np.clip(np.nan_to_num((x - centres[0]) / (centres[1] - centres[0])), 0, len(centres) - 1) # NaN handled below
        i0 = np.minimum(np.floor(t).astype(int), len(centres) - 2)
        return i0, t - i0

    ig, wg = frac_index(G, sf["g_edges"])
    ic, wc = frac_index(G_RP, sf["c_edges"])
    s = sf["sf"]
    out = ((1 - wg) * (1 - wc) * s[ipix, ig, ic] + wg * (1 - wc) * s[ipix, ig + 1, ic] +
           (1 - wg) * wc * s[ipix, ig, ic + 1] + wg * wc * s[ipix, ig + 1, ic + 1])

    # outside the G range of the map S is unknown, so return 0 rather than the edge value (the model's own cuts,
    # G < 16 and BP < 16.5, keep it inside anyway); colours are clamped, since giant colours lie inside the grid
    bad = ~(np.isfinite(G) & np.isfinite(G_RP)) | (G < sf["g_edges"][0]) | (G > sf["g_edges"][-1])
    out[bad] = 0
    if mh is not None and "ab_rho" in sf:
        out = out * ab_rho_factor(sf, ipix, G, mh)
    return out
