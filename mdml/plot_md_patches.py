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
from mdml.md_transformer import MDInputs, PatchDataset
from mdml.md_transformer import LayerPairWindows, FIRST_LAYER, N_LAYERS
from mdml.md_transformer import Patch, wrap_phi
from dataclasses import dataclass
from matplotlib.patches import Rectangle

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
SEED = 4
QUERY_LAYER = 1
KEY_LAYERS = [2, 3, 4, 5, 6]
NEAR_CENTRE = 0.5  # query MD within this fraction of the patch half-widths
CONFIG = {
    "pt_min": 0.8,
    "patches_per_event": 1,
    "patch_eta": 0.25,
    "patch_phi": 0.5,
    "margin_eta": 0.25,
    "margin_phi": 0.5,
    "absolute_phi": False,
    "window_quantile": 0.9,
    "window_scale": 1.0,
}


def main() -> None:
    data = torch.load(FNAME, weights_only=True)
    print_debug_info(data)
    md_features = data["md_features"].numpy()
    with PdfPages(PDFNAME) as pdf:
        # plot_windows(WINDOWLOG, pdf)
        # plot_md_eta_phi(md_features=md_features, pdf=pdf)
        plot_md_eta_phi_windows(pdf=pdf)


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


@dataclass
class WindowPage:
    """What one page of plot_md_eta_phi_windows shows."""

    layer: int  # its MDs in light gray
    show_query: bool  # the sim track's layer-1 MD
    show_sim: bool  # the sim track's MDs on layer
    show_window: bool  # the (QUERY_LAYER, layer) window around the query MD


def plot_md_eta_phi_windows(pdf: PdfPages) -> None:
    """
    One patch of the event: its MDs, then one sim track's layer-1 MD (the query) with the layer-pair windows to
    its MDs on KEY_LAYERS, in absolute eta and phi. Every page starts from scratch.
    """
    torch.manual_seed(SEED)
    dataset = PatchDataset(paths=[FNAME], config=CONFIG, train=True)
    pat = dataset[0][0]
    mdi = MDInputs.from_mds(mds=read_event(path=FNAME), pt_min=CONFIG["pt_min"])
    md_eta = mdi.md_eta[pat.md_idx].numpy()
    md_phi = mdi.md_phi[pat.md_idx].numpy()
    md_layer = pat.md_layer.numpy() + FIRST_LAYER
    md_simIdx = pat.md_simIdx.numpy()
    windows = get_layer_pair_windows(WINDOWLOG)
    query = choose_query_md(pat=pat, rng=np.random.default_rng(SEED))
    print(
        f"[patch] eta_centre={pat.eta_centre:.3f} phi_centre={pat.phi_centre:.3f} n_md={len(pat.md_idx)} "
        f"query_eta={md_eta[query]:.3f} query_phi={md_phi[query]:.3f} sim_idx={md_simIdx[query]}"
    )

    # The patch's MDs
    fig, ax = plt.subplots()
    _, _, _, im = ax.hist2d(md_eta, md_phi, bins=BINS, cmap=CMAP, cmin=CMIN)
    draw_patch_boundaries(ax=ax, pat=pat)
    ax.set_title(f"One patch + margin: N(MD) = {len(md_eta)}")
    ax.set_xlabel("MD eta")
    ax.set_ylabel("MD phi")
    ax.legend(loc="upper right")
    fig.colorbar(im, ax=ax, label="MDs", pad=0.01)
    pdf.savefig(fig)
    plt.close(fig)

    # The query MD, then its windows to the sim track's MDs, one key layer per page
    pages = [
        WindowPage(layer=QUERY_LAYER, show_query=False, show_sim=False, show_window=False),
        WindowPage(layer=QUERY_LAYER, show_query=True, show_sim=False, show_window=False),
        WindowPage(layer=KEY_LAYERS[0], show_query=True, show_sim=True, show_window=False),
    ]
    pages += [
        WindowPage(layer=layer, show_query=True, show_sim=True, show_window=True)
        for layer in KEY_LAYERS
    ]
    for page in pages:
        fig, ax = plt.subplots()
        fig.subplots_adjust(right=0.85)
        ax.set_xlim(ETA_BINS[0], ETA_BINS[-1])
        ax.set_ylim(PHI_BINS[0], PHI_BINS[-1])
        draw_patch_boundaries(ax=ax, pat=pat)
        is_onLayer = md_layer == page.layer
        ax.scatter(
            md_eta[is_onLayer],
            md_phi[is_onLayer],
            s=2,
            color="lightgray",
            rasterized=True,
            zorder=1,
        )
        title = f"Layer {page.layer}: {is_onLayer.sum()} MDs in patch + margin"
        if page.show_query:
            ax.scatter(
                md_eta[query],
                md_phi[query],
                s=40,
                color="darkred",
                zorder=4,
                label=f"MD, layer {QUERY_LAYER}",
            )
        if page.show_sim:
            is_sim = is_onLayer & (md_simIdx == md_simIdx[query])
            ax.scatter(
                md_eta[is_sim],
                md_phi[is_sim],
                s=40,
                color="lightcoral",
                zorder=4,
                label=f"MD, layer {page.layer}",
            )
        if page.show_window:
            eta_window = float(windows.eta[QUERY_LAYER - FIRST_LAYER, page.layer - FIRST_LAYER])
            phi_window = float(windows.phi[QUERY_LAYER - FIRST_LAYER, page.layer - FIRST_LAYER])
            ax.add_patch(
                Rectangle(
                    xy=(md_eta[query] - eta_window, md_phi[query] - phi_window),
                    width=2 * eta_window,
                    height=2 * phi_window,
                    fill=False,
                    edgecolor="lightcoral",
                    linewidth=2,
                    zorder=3,
                    label=f"window ({QUERY_LAYER}, {page.layer})",
                )
            )
            # As in MDTransformerModule.attention_mask: strict, phi wrapped
            abs_deta = (pat.md_pos[:, 0] - pat.md_pos[query, 0]).abs().numpy()
            abs_dphi = wrap_phi(pat.md_pos[:, 1] - pat.md_pos[query, 1]).abs().numpy()
            is_inWindow = is_onLayer & (abs_deta < eta_window) & (abs_dphi < phi_window)
            title = f"Layer {page.layer}: {is_inWindow.sum()} of {is_onLayer.sum()} MDs in the window"
        ax.set_title(title)
        ax.set_xlabel("MD eta")
        ax.set_ylabel("MD phi")
        ax.legend(loc="upper right")
        pdf.savefig(fig)
        plt.close(fig)


def choose_query_md(pat: Patch, rng: np.random.Generator) -> int:
    """
    Index in pat of the layer-1 MD of a random sim track. The MD is real, within NEAR_CENTRE times the patch
    half-widths of the centre, and the sim track's only MD on QUERY_LAYER; the sim track has MDs in pat on every
    layer of KEY_LAYERS.
    """
    md_layer = pat.md_layer + FIRST_LAYER
    is_nearCentre = (pat.md_pos[:, 0].abs() < NEAR_CENTRE * CONFIG["patch_eta"]) & (
        pat.md_pos[:, 1].abs() < NEAR_CENTRE * CONFIG["patch_phi"]
    )
    is_query = (md_layer == QUERY_LAYER) & ~pat.md_simIsFake & is_nearCentre
    viable = []
    for md in torch.nonzero(is_query).squeeze(1).tolist():
        sim_layer = md_layer[pat.md_simIdx == pat.md_simIdx[md]]
        n_onQueryLayer = int((sim_layer == QUERY_LAYER).sum())
        if n_onQueryLayer == 1 and set(KEY_LAYERS) <= set(sim_layer.tolist()):
            viable.append(md)
    print(f"[query] n_query={int(is_query.sum())} n_viable={len(viable)}")
    return int(rng.choice(viable))


def draw_patch_boundaries(ax: plt.Axes, pat: Patch) -> None:
    """The patch (solid) and patch + margin (dashed) boundaries, in absolute eta and phi."""
    eta_halves = [CONFIG["patch_eta"], CONFIG["patch_eta"] + CONFIG["margin_eta"]]
    phi_halves = [CONFIG["patch_phi"], CONFIG["patch_phi"] + CONFIG["margin_phi"]]
    labels = ["patch", "patch + margin"]
    linestyles = ["-", "--"]
    for eta_half, phi_half, label, linestyle in zip(eta_halves, phi_halves, labels, linestyles):
        ax.add_patch(
            Rectangle(
                xy=(pat.eta_centre - eta_half, pat.phi_centre - phi_half),
                width=2 * eta_half,
                height=2 * phi_half,
                fill=False,
                edgecolor="black",
                linestyle=linestyle,
                zorder=2,
                label=label,
            )
        )




def get_layer_pair_windows(logname: str) -> LayerPairWindows:
    windows = []
    with open(logname, "r") as f:
        for line in f:
            if not line.startswith(WINDOWTAG):
                continue
            kvs = line[len(WINDOWTAG):].strip().split()
            window = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in kvs}
            windows.append(window)
    eta = torch.zeros(N_LAYERS, N_LAYERS)
    phi = torch.zeros(N_LAYERS, N_LAYERS)
    for window in windows:
        l_low = int(window["layer_low"]) - FIRST_LAYER
        l_high = int(window["layer_high"]) - FIRST_LAYER
        eta[l_low, l_high] = window["eta"]
        phi[l_low, l_high] = window["phi"]
    return LayerPairWindows(eta=eta, phi=phi)


def plot_windows(logname: str, pdf: PdfPages) -> None:
    """
    [windows] n_events=20 window_quantile=0.9 window_scale=1.0
    [window] layer_low=1 layer_high=1 n_pairs=10398 eta=0.0303 phi=0.0245
    """
    windows = []
    # window_quantile = None
    with open(logname, "r") as f:
        for line in f:
            # if line.startswith(QUANTILETAG):
            #     kvs = line[len(QUANTILETAG):].strip().split()
            #     for kv in kvs:
            #         if kv.startswith("window_quantile="):
            #             window_quantile = float(kv.split("=")[1])
            #     continue
            if not line.startswith(WINDOWTAG):
                continue
            kvs = line[len(WINDOWTAG):].strip().split()
            window = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in kvs}
            windows.append(window)
    # window_quantile *= 100

    window_quantile = CONFIG["window_quantile"] * 100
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
