"""
Shared plotting style: the binning and colors of mdml/README.md "Plotting", so every plotting script uses the same.
Change them here and in the README together.
"""

import numpy as np

PT_LOW_BINS = np.linspace(0.6, 2.0, 36)  # GeV, linear axis
PT_HIGH_BINS = np.logspace(-0.3, 2, 40)  # GeV, log axis
ETA_BINS = np.linspace(-2.5, 2.5, 51)
PHI_BINS = np.linspace(-3.2, 3.2, 33)
VTXPERP_BINS = np.linspace(0, 30, 16)  # cm
NLAYERS_BINS = np.linspace(1.5, 9.5, 9)

COLOR_T5 = "#000000"
COLOR_T5_AND_T4 = "#0000FF"
COLOR_T3_ML = "#CC0000"
COLOR_MD_ML = "#009900"
# Shades for variations on MD ML, e.g. at least 3, 4 or 5 layers
COLOR_MD_ML_LIGHT = "#00CC00"
COLOR_MD_ML_DARK = "#006600"
