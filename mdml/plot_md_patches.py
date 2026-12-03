"""
Making plots of MD eta, phi, and patches, for demonstrating how MDML works.

Run like:
> apptainer exec ~/ml-tracking.sif python3 -m mdml.plot_md_patches
"""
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
    "figure.subplot.right": 0.99,
    "figure.subplot.top": 0.95,
})
from mdml.data import MD_FEATURES

FNAME = "/ceph/users/atuna/work/cms_tracking_ml/transformer-datasets/samples/ttbar/train/LSTNtuple_101b722e-bc54-4136-b7c4-1204e1373674.root.entry_0.pt"
PDFNAME = "plot_md_patches.pdf"
CMIN = 0.5
CMAP = "rainbow"
ETA_BINS = np.arange(-3, 3.1, 0.05)
PHI_BINS = np.arange(-3.2, 3.3, 0.05)
BINS = [ETA_BINS, PHI_BINS]


def main() -> None:
    data = torch.load(FNAME, weights_only=True)
    md_features = data["md_features"].numpy()
    with PdfPages(PDFNAME) as pdf:
        plot_md_eta_phi(md_features=md_features, pdf=pdf)


def plot_md_eta_phi(md_features: np.ndarray, pdf: PdfPages) -> None:
    n_md = len(md_features)
    cosphi, sinphi, eta = (md_features[:, MD_FEATURES.index("cosphi")],
                           md_features[:, MD_FEATURES.index("sinphi")],
                           md_features[:, MD_FEATURES.index("eta")])
    phi = np.arctan2(sinphi, cosphi)
    fig, ax = plt.subplots()
    _, _, _, im = ax.hist2d(eta, phi, bins=BINS, cmap=CMAP, cmin=CMIN)
    ax.set_title(f"ttbar PU200 event with N(MD) = {n_md}")
    ax.set_xlabel("MD eta")
    ax.set_ylabel("MD phi")
    fig.colorbar(im, ax=ax, label="MDs", pad=0.01)
    pdf.savefig(fig)
    plt.close(fig)


if __name__ == "__main__":
    main()
