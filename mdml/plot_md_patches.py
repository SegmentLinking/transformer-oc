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
from mdml.data import MD_FEATURES, read_event
from mdml.md_transformer import MDInputs

FNAME = "/ceph/users/atuna/work/cms_tracking_ml/transformer-datasets/samples/ttbar/train/LSTNtuple_101b722e-bc54-4136-b7c4-1204e1373674.root.entry_0.pt"
PDFNAME = "plot_md_patches.pdf"
WINDOWLOG = "/ceph/users/atuna/work/cms_tracking_ml/transformer-oc/data/output/mdml/md_transformer/2026_12_03_230736/train.log"
QUANTILETAG = "[windows]"
WINDOWTAG = "[window]"
CMIN = 0.5
CMAP = "rainbow"
ETA_BINS = np.arange(-3, 3.1, 0.05)
PHI_BINS = np.arange(-3.2, 3.3, 0.05)
BINS = [ETA_BINS, PHI_BINS]
PT_MIN = 0.8 # GeV



def main() -> None:
    data = torch.load(FNAME, weights_only=True)
    print_debug_info(data)
    md_features = data["md_features"].numpy()
    with PdfPages(PDFNAME) as pdf:
        plot_windows(WINDOWLOG, pdf)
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


def plot_windows(logname: str, pdf: PdfPages) -> None:
    """
    [windows] n_events=20 window_quantile=0.9 window_scale=1.0
    [window] layer_low=1 layer_high=1 n_pairs=10398 eta=0.0303 phi=0.0245
    """
    windows = []
    window_quantile = None
    with open(logname, "r") as f:
        for line in f:
            if line.startswith(QUANTILETAG):
                kvs = line[len(QUANTILETAG):].strip().split()
                for kv in kvs:
                    if kv.startswith("window_quantile="):
                        window_quantile = float(kv.split("=")[1])
                continue
            if not line.startswith(WINDOWTAG):
                continue
            kvs = line[len(WINDOWTAG):].strip().split()
            window = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in kvs}
            windows.append(window)

    window_quantile *= 100
    max_layer = int(max(w["layer_high"] for w in windows))
    eta = np.full([max_layer+1, max_layer+1], np.nan)
    phi = np.full([max_layer+1, max_layer+1], np.nan)
    for w in windows:
        l_low = int(w["layer_low"])
        l_high = int(w["layer_high"])
        eta[l_low, l_high] = w["eta"]
        phi[l_low, l_high] = w["phi"]

    datas = {"eta": eta, "phi": phi}
    targs = dict(ha="center", va="center", color="white", fontsize=8)
    for key, data in datas.items():
        fig, ax = plt.subplots()
        im = ax.imshow(data, cmap=CMAP, vmin=0.0, origin="lower", aspect="auto")
        ax.set_title(f"{key} windows")
        ax.set_xlabel("Layer")
        ax.set_ylabel("Layer")
        ax.set_xticks(np.arange(max_layer+1))
        ax.set_yticks(np.arange(max_layer+1))
        fig.colorbar(im, ax=ax, pad=0.01, label=f"{window_quantile:.0f}% quantile")
        for (l_lo, l_hi), val in np.ndenumerate(data):
            if np.isnan(val):
                continue
            ax.text(l_hi, l_lo, f"{val:.3f}", **targs)
        pdf.savefig(fig)
        plt.close(fig)


def print_debug_info(data: dict) -> None:
    mds_one_event = read_event(FNAME)
    mdinputs = MDInputs.from_mds(mds_one_event, pt_min=PT_MIN)
    print("md_inputs.shape:", mdinputs.md_inputs.shape)


if __name__ == "__main__":
    main()
