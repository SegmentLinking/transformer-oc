"""
Shared plotting style: the binning and colors of mdml/README.md "Plotting", so every plotting script uses the same.
Change them here and in the README together.
"""

import numpy as np

PT_LOW_BINS = np.linspace(0.6, 2.0, 19)  # GeV, linear axis
PT_HIGH_BINS = np.logspace(-0.3, 2, 21)  # GeV, log axis
ETA_BINS = np.linspace(-2.5, 2.5, 26)
PHI_BINS = np.linspace(-3.2, 3.2, 17)
VTXPERP_BINS = np.linspace(0, 30, 16)  # cm
NLAYERS_BINS = np.linspace(1.5, 9.5, 9)
LOG_PT_TICKS = [0.5, 1, 2, 5, 10, 20, 50, 100]
FAKE_PT_XLIM = (0.8, 2.0)
YMAX = {"efficiency": 1.02, "fake": 0.04, "duplicate": 0.08}

COLOR_T5 = "#000000"
COLOR_T5_AND_T4 = "#0000FF"
COLOR_T3_ML = "#CC0000"
COLOR_MD_ML = "#009900"
# Shades for variations on MD ML, e.g. at least 3, 4 or 5 layers
COLOR_MD_ML_LIGHT = "#00CC00"
COLOR_MD_ML_DARK = "#006600"

RCPARAMS = {
    "font.size": 16,
    "figure.figsize": (8, 8),
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "axes.grid": True,
    "axes.grid.which": "both",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.1,
    "grid.color": "gray",
    "figure.subplot.left": 0.10,
    "figure.subplot.bottom": 0.09,
    "figure.subplot.right": 0.97,
    "figure.subplot.top": 0.95,
}
