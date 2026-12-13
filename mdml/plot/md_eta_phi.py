"""
Making plots of MD eta and phi.

Run like:
> apptainer exec ~/ml-tracking.sif python3 -m mdml.plot.md_eta_phi
"""
import argparse
from glob import glob
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import rcParams
rcParams.update({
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
})
from mdml.data import MD_FEATURES, MDsFromOneEvent
CMAP = "rainbow"
CMIN = 0.5
ETA_BINS = np.linspace(-2.8, 2.8, 57)
PHI_BINS = np.linspace(-3.2, 3.2, 65)
ARGS2D = dict(
    cmap=CMAP,
    cmin=CMIN,
    bins=(ETA_BINS, PHI_BINS),
)


def main():
    args = parse_args()
    paths = sorted(glob(f"{args.pt_dir}/*.pt"))
    with PdfPages(args.pdf) as pdf:
        for path in paths[: args.n]:
            mds = MDsFromOneEvent.load(path=path)
            plot(mds=mds, pdf=pdf)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-n",
        default=10,
        type=int,
        help="Number of events to process",
    )
    parser.add_argument(
        "--pt-dir",
        default="data/mdml/train/",
        type=str,
        help="Directory containing pt files",
    )
    parser.add_argument(
        "--pdf",
        default="md_eta_phi.pdf",
        type=str,
        help="Output PDF file for the plots",
    )
    args = parser.parse_args()
    return args


def plot(mds: MDsFromOneEvent, pdf: PdfPages) -> None:
    fig, ax = plt.subplots()
    eta = mds.md_features[:, MD_FEATURES.index("eta")]
    phi = mds.md_features[:, MD_FEATURES.index("phi")]
    n_md = len(eta)
    fname = mds.lstntuple_file
    entry = mds.lstntuple_entry
    _, _, _, im = ax.hist2d(eta, phi, **ARGS2D)
    fig.colorbar(im, ax=ax, pad=0.01, label="MDs")
    ax.set_xlabel("MD eta")
    ax.set_ylabel("MD phi")
    ax.text(0.01, 1.01, f"N(MD) = {n_md}", transform=ax.transAxes)
    ax.text(0.40, 1.01, f"{fname}, entry {entry}", transform=ax.transAxes, fontsize=8)
    pdf.savefig(fig)
    plt.close(fig)


if __name__ == "__main__":
    main()
