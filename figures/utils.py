# -*- coding: utf-8 -*-
"""
Plotting functions used for figures.
"""

# Standard libraries
import logging

# Third party libraries
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy import ndimage
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import fdrcorrection
from statsmodels.stats.multitest import multipletests

def fdr_omitnans(pvals, **kwargs):
    """
    Computes FDR correction while ignoring NaN entries.

    Parameters
    ----------
    pvals : 1d array of floats
        The p-values to correct.
    kwargs : dictionary
        The keyword arguments to pass to the statsmodels function.

    Returns
    -------
    corrected_pvals : 1d array of floats
        The corrected p-values with the same shape as the input pvals
        variable. Any NaN p-values remain NaN's in this new array.
    """

    corrected_pvals = np.full(pvals.shape, np.nan)
    idx = np.where(~np.isnan(pvals))[0]

    _, new_pvals = fdrcorrection(pvals[idx], **kwargs)
    corrected_pvals[idx] = new_pvals
    return corrected_pvals


def default_plot_settings(return_colormap=False, colormap='default',
                          linecolor='404040', fontsize=14, font='Helvetica',
                          linewidth=2, ticklength=6):
    """
    Set default plot settings, like color and fontsize for axes. Quiet the
    matplotlib logger warning.
    """

    mpl_logger = logging.getLogger('matplotlib')
    mpl_logger.setLevel(logging.WARNING)

    mpl.rcParams.update({'font.size': fontsize})
    mpl.rcParams['font.sans-serif'] = font
    mpl.rcParams['font.family'] = 'sans-serif'

    mpl.rcParams['axes.spines.top'] = False
    mpl.rcParams['axes.spines.right'] = False

    mpl.rcParams['xtick.major.size'] = ticklength
    mpl.rcParams['xtick.major.width'] = linewidth
    mpl.rcParams['ytick.major.size'] = ticklength
    mpl.rcParams['ytick.major.width'] = linewidth

    mpl.rcParams['xtick.minor.size'] = ticklength // 2
    mpl.rcParams['xtick.minor.width'] = linewidth
    mpl.rcParams['ytick.minor.size'] = ticklength // 2
    mpl.rcParams['ytick.minor.width'] = linewidth

    mpl.rcParams['lines.linewidth'] = linewidth
    mpl.rcParams['axes.linewidth'] = linewidth

    mpl.rcParams['text.color'] = linecolor
    mpl.rcParams['axes.labelcolor'] = linecolor
    mpl.rcParams['axes.edgecolor'] = linecolor
    mpl.rcParams['xtick.color'] = linecolor
    mpl.rcParams['ytick.color'] = linecolor

    if return_colormap:
        if colormap == 'default':
            colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
        elif colormap == 'custom_set2':
            # Custom version of seaborn's Set2 palette
            pal = sns.color_palette('Set2')
            pal = pal.as_hex()
            colors = list(reversed(pal[:3])) + pal[3:]
        else:
            print(f'The colormap {colormap} is not implemented.')
            colors = None

        return colors


def get_rel_weights(weights, scale=500, exponent=1, min_size=25, max_size=800, min_alpha=0.5, max_alpha=1.0):
    min_weight = np.nanmin(weights)
    max_weight = np.nanmax(weights)
    relative_weights = (weights - min_weight) / (max_weight - min_weight)
    new_weights = np.clip((relative_weights * scale) ** exponent, min_size, max_size)
    alphas = np.clip(relative_weights, min_alpha, max_alpha)
    return new_weights, alphas


def smoothed_weighted_histogram(x=None, y=None, weights=None, xlim=None,
                                ylim=None, bins=None, smooth=None,
                                baseline_norm=False):
    """
    Generate a Gaussian smoothed 2D histogram. If baseline norm is set to
    True, then the weights that are 0 determine the rest of the population
    and the resulting density will be normalized by the baseline before
    smoothing.

    Parameters
    ----------
    x
    y
    weights
    xlim
    ylim
    bins
    smooth

    Returns
    -------

    """

    im, xedges, yedges = np.histogram2d(
        x, y, bins=bins, density=False, weights=weights, range=[xlim, ylim]
    )

    if baseline_norm:
        b_im, xedges, yedges = np.histogram2d(
            x, y, bins=bins, density=False, range=[xlim, ylim]
        )
        im /= b_im + 1e-15

    im = ndimage.gaussian_filter(im, sigma=(smooth, smooth), order=0)
    im /= im.max()

    return im, xedges, yedges


# Apply gamma correction to increase color contrast
def boost_contrast(RGB, gamma=0.6):
    """
    gamma < 1  → increases contrast / saturation
    gamma > 1  → decreases contrast
    """
    RGB = np.clip(RGB, 0, 1)
    return RGB ** gamma


def rgb_cube(ax=None, fs=12, s=15, cm_label_colors=None):

    # Generate RGB color samples
    n = 8  # number of divisions per axis
    r = np.linspace(0, 1, n)
    g = np.linspace(0, 1, n)
    b = np.linspace(0, 1, n)
    
    # Create meshgrid for all RGB combinations
    R, G, B = np.meshgrid(r, g, b)
    
    # Flatten arrays
    r_flat = R.flatten()
    g_flat = G.flatten()
    b_flat = B.flatten()
    
    # Create colors array
    colors = np.column_stack([r_flat, g_flat, b_flat])
    
    # Subtract white point (1,1,1) to center it
    r_centered = r_flat - 1
    g_centered = g_flat - 1
    b_centered = b_flat - 1
    
    # Hexagonal projection - green on top
    x = r_centered - b_centered
    y = (2*g_centered - r_centered - b_centered) / np.sqrt(3)

    if ax is None:
        # Create 2D scatter plot
        fig, ax = plt.subplots(figsize=(4, 4))
    
    # Calculate positions of primary colors
    # Red (1,0,0) centered: (0,-1,-1)
    red_x = 0 - (-1)
    red_y = (2*(-1) - 0 - (-1)) / np.sqrt(3)
    
    # Green (0,1,0) centered: (-1,0,-1)
    green_x = -1 - (-1)
    green_y = (2*0 - (-1) - (-1)) / np.sqrt(3)
    
    # Blue (0,0,1) centered: (-1,-1,0)
    blue_x = -1 - 0
    blue_y = (2*(-1) - (-1) - 0) / np.sqrt(3)
    
    # Extend the lines a bit beyond the point cloud
    extension = 1.4
    label_extension = 1.45  # Position labels slightly further out
    
    # Draw axes lines from origin to primary colors with arrows (black)
    # shrinkA/B=0 keeps all arrow tails anchored exactly at (0, 0).
    arrow_kw = dict(arrowstyle='->', color='black', lw=0.5, alpha=0.5, shrinkA=0, shrinkB=0)
    ax.annotate('', xy=(red_x * extension, red_y * extension), xytext=(0, 0),
                arrowprops=arrow_kw, annotation_clip=False)
    ax.annotate('', xy=(green_x * extension, green_y * extension), xytext=(0, 0),
                arrowprops=arrow_kw, annotation_clip=False)
    ax.annotate('', xy=(blue_x * extension, blue_y * extension), xytext=(0, 0),
                arrowprops=arrow_kw, annotation_clip=False)
    # Small origin marker avoids visual gaps after subplot scaling or vector export.
    ax.scatter([0], [0], s=max(4, 0.25 * s), c='white', alpha=0.5, linewidths=0, zorder=3)
    
    # Add labels near the arrow heads
    ax.text(red_x * label_extension, red_y * label_extension, 'Hand & arm', 
            ha='left', va='center', fontsize=fs, color=cm_label_colors['hand/arm'])
    ax.text(green_x * label_extension, green_y * label_extension + 0.1, 'Speech & orofacial', 
            ha='center', va='center', fontsize=fs, color=cm_label_colors['orofacial'])
    ax.text(blue_x * label_extension, blue_y * label_extension, 'Head & eyes', 
            ha='right', va='center', fontsize=fs, color=cm_label_colors['head/eyes'])
    
    # Plot the color dots
    ax.scatter(x, y, c=colors, s=s, edgecolors='none', zorder=2)
    
    # Remove axes, labels, and title
    ax.set_aspect('equal')
    ax.axis('off')
    
def mm_to_inches(mm):
    return mm / 25.4

def elec_sizes_from_vals(vals, smin=20, smax=75, exponent=1.0, relative=True):
    vals = np.asarray(vals, float)
    sizes = np.full(vals.shape, smin, dtype=float)

    finite = np.isfinite(vals)
    if not np.any(finite):
        return sizes

    w = vals[finite]
    if relative:
        if np.all(w == w[0]):
            u = np.ones_like(w)
        else:
            u = (w - w.min()) / (w.max() - w.min())
    else:
        u = w.copy()

    u = np.clip(u, 0, 1) ** exponent
    sizes[finite] = smin + u * (smax - smin)
    return sizes


def p_to_stars(p_value):
    if p_value < 1e-3:
        return "***"
    if p_value < 1e-2:
        return "**"
    if p_value < 5e-2:
        return "*"
    return "ns"


def mann_whitney(values_1, values_2):
    if len(values_1) == 0 or len(values_2) == 0:
        return np.nan, np.nan

    result = mannwhitneyu(
        values_1,
        values_2,
        alternative="two-sided",
    )
    return result.statistic, result.pvalue


def fdr_correct(p_values, alpha=0.05):
    p_values = np.asarray(p_values, dtype=float)
    if p_values.size == 0:
        return np.array([], dtype=bool), np.array([], dtype=float)

    reject, adjusted_pvalues, _, _ = multipletests(
        p_values,
        alpha=alpha,
        method="fdr_bh",
    )
    return reject, adjusted_pvalues

