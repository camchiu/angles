# import statements
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.table import Table
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import scipy
from scipy.interpolate import RegularGridInterpolator
import warnings
from astropy.units import UnitsWarning
warnings.simplefilter('ignore', category = UnitsWarning)

# action labels
j_labels = [r'$\log \, J_r$', r'$\log \, J_z$', r'$J_{\phi}$']

# angle labels
t_labels = [r"$\theta_r$", r"$\theta_z$", r"$\theta_{\phi}$"]

#####################################
########## TRANSFORMATIONS ##########
#####################################

# transform Jr, Jz
def trans_action(action):
    return np.log10(action)

def inv_trans_action(action):
    return 10 ** action

#####################################
############### PLOTS ###############
#####################################

# plot xyz
def plot_xyz(XYZ, nbin = 300, stat = np.sum, weights = [0], title = "", rlims = [-25, 25], **pargs):
    fig, axes = plt.subplots(1, 3, figsize = (12, 5))

    x, y, z = XYZ[0], XYZ[1], XYZ[2]
    plot_axes = [[x, y], [y, z], [x, z]]
    plot_labels = [["x", "y"], ["y", "z"], ["x", "z"]]

    if len(weights) < 5:
        weights = np.ones(np.shape(XYZ)[1])

    for ii in range(3):
        # d = axes[ii].hist2d(plot_axes[ii][0], plot_axes[ii][1], bins = nbin, **pargs)
        xdata, ydata = plot_axes[ii][0], plot_axes[ii][1]

        binned_stat, xedges, yedges, __ = scipy.stats.binned_statistic_2d(xdata, ydata, values = weights, 
                                                                          statistic = stat, bins = nbin, 
                                                                          range = [rlims, rlims])
        d = axes[ii].pcolormesh(xedges, yedges, binned_stat.T, **pargs)

        axes[ii].set_xlabel(plot_labels[ii][0] + " [kpc]", size = 18, color = 'black')
        axes[ii].set_ylabel(plot_labels[ii][1] + " [kpc]", size = 18, color = 'black')
        fig.colorbar(d, ax = axes[ii], location = "top")

        axes[ii].set_xlim(rlims)
        axes[ii].set_ylim(rlims)
    
    if title != "":
        fig.suptitle(title, fontsize = 20)

    plt.tight_layout()

    return fig, axes, binned_stat

# plot velocity
def plot_v(VXYZ, nbin = 200, **pargs):
    fig, axes = plt.subplots(1, 3, figsize = (12, 4))

    vx, vy, vz = VXYZ[0], VXYZ[1], VXYZ[2]
    plot_axes = [[vx, vy], [vy, vz], [vx, vz]]
    plot_labels = [["$v_x$", "$v_y$"], ["$v_y$", "$v_z$"], ["$v_x$", "$v_z$"]]

    for ii in range(3):
        __ = axes[ii].hist2d(plot_axes[ii][0], plot_axes[ii][1], bins = nbin, **pargs)
        axes[ii].set_xlabel(plot_labels[ii][0] + " [kpc]", size = 18, color = 'black')
        axes[ii].set_ylabel(plot_labels[ii][1] + " [kpc]", size = 18, color = 'black')

    plt.tight_layout()

    return fig, axes

# plot three
def plot_three(hist, binning, d_type = "J", title = "", **kwargs):
    """
    Plot 3D data from histogram.
    """
    fig, axes = plt.subplots(1, 3, figsize = (12, 5))

    if (d_type == "J") | (d_type == "J_med"):
        cmap = plt.cm.viridis
        cmap.set_bad(color='white')
        hist[hist == 0] = np.nan
        hist = np.ma.masked_invalid(hist)

        plot_axis = [1, 0, 2]
        plot_axes = [[2, 0], [2, 1], [0, 1]]
    
    elif (d_type == "T") | (d_type == "T_med"):
        cmap = plt.cm.inferno

        plot_axis = [2, 1, 0]
        plot_axes = [[0, 1], [0, 2], [1, 2]]

    elif d_type == "err":
        cmap = plt.cm.viridis
        cmap.set_bad(color='white')

        plot_axis = [1, 0, 2]
        plot_axes = [[2, 0], [2, 1], [0, 1]]
    
    if "cmap" in kwargs.keys():
        cmap = kwargs["cmap"]
        del kwargs['cmap']

    for ii in range(3):
        data = np.nansum(hist, axis = plot_axis[ii])
        if (d_type == "J") & (plot_axis[ii] == 2):
            data = np.nansum(hist, axis = plot_axis[ii]).T
        elif (d_type == "T"):
            data = np.nansum(hist, axis = plot_axis[ii]).T
        elif (d_type == "err"):
            data = np.nanmedian(hist, axis = plot_axis[ii])
            if plot_axis[ii] == 2:
                data = data.T
        elif (d_type == "T_med"):
            data = np.nanmedian(hist, axis = plot_axis[ii]).T
        elif (d_type == "J_med"):
            data = np.nanmedian(hist, axis = plot_axis[ii]).T
            if (plot_axis[ii] == 2):
                data = data.T
        
        d = axes[ii].pcolormesh(binning[plot_axes[ii][0]], binning[plot_axes[ii][1]], 
                                data, cmap = cmap, **kwargs)

        if (d_type == "J") | (d_type == "J_med"):
            axes[ii].set_xlabel(j_labels[plot_axes[ii][0]], size = 18, color = 'black')
            axes[ii].set_ylabel(j_labels[plot_axes[ii][1]], size = 18, color = 'black')
            axes[ii].set_facecolor('white')

            if ii < 2:
                axes[ii].set_xticks(np.arange(-4000, 4000, 2000), minor = False)
            else:
                axes[ii].set_xticks(np.arange(0, 5, 1), minor = False)

        elif (d_type == "T") | (d_type == "T_med"):
            axes[ii].set_xlabel(t_labels[plot_axes[ii][0]], size = 18, color = 'black')
            axes[ii].set_ylabel(t_labels[plot_axes[ii][1]], size = 18, color = 'black')
            axes[ii].set_facecolor('black')

            axes[ii].set_xticks([0, np.pi/2, np.pi, 3*np.pi/2, 2 * np.pi], [0, r'$\frac{\pi}{2}$', r'$\pi$', r'$\frac{3\pi}{2}$', r'$2\pi$'])
            axes[ii].set_yticks([0, np.pi/2, np.pi, 3*np.pi/2, 2 * np.pi], [0, r'$\frac{\pi}{2}$', r'$\pi$', r'$\frac{3\pi}{2}$', r'$2\pi$'])

        axes[ii].tick_params(which = "major", axis = "x", direction = "in", size = 8, color = "black", top = True)
        axes[ii].tick_params(which = "major", axis = "y", direction = "in", size = 8, color = "black", right = True)
        
        plt.colorbar(d, ax = axes[ii], location = "top")

    fig.suptitle(title, fontsize = 20)

    plt.tight_layout()

    return fig, axes

# 3d selection function map
def sf_3d_mapper(J_model_data, title = "", weighted = False):
    ax = plt.figure(figsize = (8, 8)).add_subplot(projection = '3d')
    fig = plt.gcf()

    data = ax.scatter(J_model_data["x"], J_model_data["y"], J_model_data["z"], c = J_model_data["SF"], 
                        cmap = "viridis", s = 2, alpha = 0.25)
    
    lim = np.max(J_model_data[["x", "y", "z"]]) * 1.05
    if ~np.isnan(lim) & ~np.isinf(lim):
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    if title != "":
        ax.set_title(title, size = 18)

    cb = fig.colorbar(data, location = "bottom")
    cb.solids.set(alpha = 1)
    cb.set_label("Selection Function", fontsize = 18)

    # plt.savefig('plots/sf_ext_mapping_3d.png')
    return fig, ax

# angle + SF distribution
def plot_flattened_3d(J_model_data, ang_1d, sf_grid, title1 = "Selection Function Probability", title2 = ""):
    fig1, axes1 = plt.subplots(1, 3, figsize = (12, 5), constrained_layout = True)

    t_labels = [r"$\theta_r$", r"$\theta_z$", r"$\theta_{\phi}$"]

    plot_axes = [["x", "y"], ["x", "z"], ["y", "z"]]
    plot_labs = [["$x$", "$y$"], ["$x$", "$z$"], ["$y$", "$z$"], 
                 [t_labels[0], t_labels[1]], [t_labels[0], t_labels[2]], [t_labels[1], t_labels[2]]]
    axis = [2, 1, 0]

    lim = np.nanmax(J_model_data[["x", "y", "z"]]) * 1.25

    for ii in range(3):
        data0 = axes1[ii].scatter(J_model_data[plot_axes[ii][0]].values, J_model_data[plot_axes[ii][1]].values, vmin = 0, # vmax = 1, 
                                    s = 8, alpha = 0.5, c = J_model_data["SF"].values, cmap = "viridis")
        axes1[ii].set_xlabel(plot_labs[ii][0] + " [kpc]", size = 18, color = 'black')
        axes1[ii].set_ylabel(plot_labs[ii][1] + " [kpc]", size = 18, color = 'black')

        if ~np.isnan(lim) & ~np.isinf(lim):
            axes1[ii].set_xlim(-lim, lim)
            axes1[ii].set_ylim(-lim, lim)

        # axes1[ii].set_xticks(np.arange(-10, 15, 5), minor = False)
        # axes1[ii].set_xticks(np.arange(-10, 12.5, 2.5), minor = True)
        # axes1[ii].tick_params(which = "major", axis = "x", direction = "in", size = 8, labelsize = 12, color = "black", top = True)
        # axes1[ii].tick_params(which = "minor", axis = "x", direction = "in", size = 4, color = "black", top = True)

        # axes1[ii].set_yticks(np.arange(-10, 15, 5), minor = False)
        # axes1[ii].set_yticks(np.arange(-10, 12.5, 2.5), minor = True)
        # axes1[ii].tick_params(which = "major", axis = "y", direction = "in", size = 8, labelsize = 12, color = "black", right = True)
        # axes1[ii].tick_params(which = "minor", axis = "y", direction = "in", size = 4, color = "black", right = True)

        axes1[ii].set_aspect("equal")
    
    cb0 = fig1.colorbar(data0, ax = axes1, location = "top", fraction = 0.05)
    cb0.solids.set(alpha=1)
    cb0.set_label(title1, fontsize = 18)

    # fig1.savefig("plots/final_plots/sf_demo.pdf", dpi = 600, bbox_inches = "tight")

    fig2, axes2 = plt.subplots(1, 3, figsize = (14, 5), constrained_layout = True)

    for ii in range(3):
        data1 = axes2[ii].pcolormesh(ang_1d, ang_1d, np.nansum(sf_grid, axis = axis[ii]).T, cmap = "inferno")
        axes2[ii].tick_params(which = "major", axis = "x", direction = "in", size = 8, color = "black", top = True)
        axes2[ii].tick_params(which = "major", axis = "y", direction = "in", size = 8, color = "black", right = True)
        axes2[ii].set_xticks([0, np.pi/2, np.pi, 3*np.pi/2, 2 * np.pi], [0, r'$\frac{\pi}{2}$', r'$\pi$', r'$\frac{3\pi}{2}$', r'$2\pi$'])
        axes2[ii].set_yticks([0, np.pi/2, np.pi, 3*np.pi/2, 2 * np.pi], [0, r'$\frac{\pi}{2}$', r'$\pi$', r'$\frac{3\pi}{2}$', r'$2\pi$'])

        axes2[ii].set_xlabel(plot_labs[ii+3][0], size = 18, color = 'black')
        axes2[ii].set_ylabel(plot_labs[ii+3][1], size = 18, color = 'black')
        axes2[ii].set_aspect("equal")
    
    if title2 != "":
        fig2.suptitle(title2, size = 20)
    
    cb1 = fig2.colorbar(data1, ax = axes2)
    cb1.solids.set(alpha = 1)
    cb1.set_label("$\propto$ SF", fontsize = 14)

    return [fig1, axes1], [fig2, axes2]

# 3d histogram of T
def plotT_3dhist(Thist, tbin = 30, title = "", cmap = "inferno", input_vmax = None, equal_lims = False, perc = 90, **args):
    """
    Plot angle data from histogram.
    """
    fig, axes = plt.subplots(1, 3, figsize = (12, 5))

    plot_axis = [2, 1, 0]
    plot_axes = [[0, 1], [0, 2], [1, 2]]
    v_max = [0, 0, 0]

    for ii in range(3):
        data = np.nansum(Thist, axis = plot_axis[ii]).T
        if input_vmax == None:
            vmax = np.percentile(data, perc)
            vmin = 0
        else:
            vmax = input_vmax[ii]
            vmin = 0
        if equal_lims:
            vmax = np.percentile(abs(data), perc)
            vmin = -vmax
        
        ang_1d = np.linspace(0, 2 * np.pi, tbin + 1)
        d = axes[ii].pcolormesh(ang_1d, ang_1d, data, cmap = cmap, vmax = vmax, vmin = vmin, **args)

        axes[ii].set_xlabel(t_labels[plot_axes[ii][0]], size = 18, color = 'black')
        axes[ii].set_ylabel(t_labels[plot_axes[ii][1]], size = 18, color = 'black')

        axes[ii].tick_params(which = "major", axis = "x", direction = "in", size = 8, color = "black", top = True)
        axes[ii].tick_params(which = "major", axis = "y", direction = "in", size = 8, color = "black", right = True)
        axes[ii].set_xticks([0, np.pi/2, np.pi, 3*np.pi/2, 2 * np.pi], [0, r'$\frac{\pi}{2}$', r'$\pi$', r'$\frac{3\pi}{2}$', r'$2\pi$'])
        axes[ii].set_yticks([0, np.pi/2, np.pi, 3*np.pi/2, 2 * np.pi], [0, r'$\frac{\pi}{2}$', r'$\pi$', r'$\frac{3\pi}{2}$', r'$2\pi$'])

        axes[ii].set_aspect("equal")
        axes[ii].set_facecolor('black')
        
        plt.colorbar(d, ax = axes[ii], location = "top")
        v_max[ii] = vmax

    if title != "":
        fig.suptitle(title, fontsize = 20)

    plt.tight_layout()

    return fig, axes, v_max

def plot_ravel(ii, action, model_J, sf_grid, iso, n_pixel = 30, sum = True, array_grid = None, plot_3d = True, plot_2d = True):
    if sum:
        grid = sf_grid.copy()
        model_J["SF"] = grid.ravel()
    else:
        grid = sf_grid[:, :, :, ii]
        model_J["SF"] = sf_grid[:, :, :, ii].ravel()

    eeps = iso["EEP"].values

    if sum:
        sel_eep = "all!"
        age, feh = 10 ** iso["log10_isochrone_age_yr"][0], iso["[Fe/H]"][0]
    else:
        sel_eep = eeps[ii]
        age, feh = 10 ** iso[iso["EEP"] == sel_eep]["log10_isochrone_age_yr"].values[0], iso[iso["EEP"] == sel_eep]["[Fe/H]"].values[0]

    inv_action = [inv_trans_action(action[0]), inv_trans_action(action[1]), action[2]]
    round_action = np.round(inv_action).astype(int).tolist()
    age, feh = 10 ** iso["log10_isochrone_age_yr"][0], iso["[Fe/H]"][0]

    # plot 3d
    if plot_3d:
        title_3d = r"Torus mapping of $\vec{J}$ = " + f"{round_action}\n# of angle pixels = {n_pixel}$^3$\n" + "[Fe/H] = {:.1f} dex, ".format(feh) + r"$\tau = $" + "{:.1f} Gyr".format(age / 1e9)
        fig_3d, ax_3d = sf_3d_mapper(model_J, title_3d)

    # plot 2d
    if len(array_grid) > 1:
        grid, __ = np.histogramdd(array_grid, bins = n_pixel, weights = grid.ravel(), 
                                         range = [[0, 2 * np.pi], [0, 2 * np.pi], [0, 2 * np.pi]])
        
    if plot_2d:
        ang_1d = np.linspace(0, 2 * np.pi, n_pixel + 1)
        title_2d = r"Angle distribution of $\vec{J}$ = " + f"{round_action}\n# of angle pixels = {n_pixel}$^3$\n" + "[Fe/H] = {:.1f} dex, ".format(feh) + r"$\tau = $" + "{:.1f} Gyr".format(age / 1e9)
        fig_2d, ax_2d = plot_flattened_3d(model_J, ang_1d, grid, title2 = title_2d)

    return fig_3d, ax_3d, fig_2d, ax_2d

# plot isochrone
def plot_iso(isochrone, log_age, feh, p2 = "G"):
    """
    Plot isochrone and either luminosity- or mass-weighted histogram.
    """
    fig, axes = plt.subplots(1, 2, figsize = (10, 6))

    # CMD
    d = axes[0].scatter(isochrone["Gaia_BP_EDR3"] - isochrone["Gaia_RP_EDR3"], isochrone["Gaia_G_EDR3"], s = 4, 
                        norm = LogNorm(1e-6, 1), c = isochrone["weight"], cmap = "viridis")
    axes[0].set_xlabel("BP-RP", size = 18, color = 'black')
    axes[0].set_ylabel("G", size = 18, color = 'black')

    axes[0].tick_params(which = "major", axis = "x", direction = "in", size = 8, color = "black", labelsize = 12, top = True)
    axes[0].tick_params(which = "major", axis = "y", direction = "in", size = 8, color = "black", labelsize = 12, top = True)
    Gmin, Gmax = np.min(isochrone["Gaia_G_EDR3"]), np.max(isochrone["Gaia_G_EDR3"])
    axes[0].set_ylim(Gmax + 1, Gmin - 1)

    cb = fig.colorbar(d, location = "top", ax = axes[0])
    cb.set_label("Weight", fontsize = 18)
    
    # histogram
    if p2 == "G":
        data = isochrone["Gaia_G_EDR3"]
        x = np.mean([Gmin, Gmax])
    if p2 == "BP":
        data = isochrone["Gaia_BP_EDR3"]
        x = np.mean([np.min(isochrone["Gaia_BP_EDR3"]), np.max(isochrone["Gaia_BP_EDR3"])])
    elif p2 == "mass":
        data = isochrone["initial_mass"]
        x = np.mean([np.min(isochrone["initial_mass"]), np.max(isochrone["initial_mass"])])
    
    axes[1].hist(data, histtype = "step", bins = 25, label = "Unweighted")
    axes[1].hist(data, weights = isochrone["weight"], histtype = "stepfilled", bins = 25, label = "Weighted")
    axes[1].set_yscale("log")

    axes[1].set_xlabel(p2, size = 18, color = 'black')

    axes[1].tick_params(which = "major", axis = "x", direction = "in", size = 8, color = "black", labelsize = 12, top = True)
    axes[1].tick_params(which = "major", axis = "y", direction = "in", size = 8, color = "black", labelsize = 12, top = True)

    axes[1].legend()
    axes[1].text(x, 1, "MIST isochrone:\n" + r"$\tau$ = " + "{:.2f} Gyr\n".format(10 ** log_age / 1e9) + "[Fe/H] = {:.1f}".format(feh),
                 horizontalalignment='center', verticalalignment='center', fontsize = 16)

    plt.tight_layout()

    return fig, axes