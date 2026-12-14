"""
Making plots of MD sim vertex info.

Run like:
> apptainer exec ~/ml-tracking.sif python3 -m mdml.plot.md_sim_vertex
"""
import argparse
from glob import glob
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import rcParams
from matplotlib.colors import LogNorm
from mdml.plot.style import RCPARAMS
from mdml.data import SIM_FEATURES, MDsFromOneEvent
rcParams.update(RCPARAMS)
rcParams.update({"figure.subplot.left": 0.14})
CMAP = "rainbow"
CMIN = 0.5
EPS = 1e-5
VX_BINS = VY_BINS = np.linspace(-10, 10, 101)
VR_BINS = np.logspace(np.log10(EPS), 3, 101)
VZ_BINS = np.linspace(-300, 300, 301)
EVENT_BINS = np.arange(-10.5, 250.5, 1)
BC_BINS = np.arange(-5.5, 5.5, 1)
ARGS2D = dict(
    cmap=CMAP,
    cmin=CMIN,
)
COLUMNS = [
    SIM_FEATURES.index("sim_vx"),
    SIM_FEATURES.index("sim_vy"),
    SIM_FEATURES.index("sim_vz"),
    SIM_FEATURES.index("sim_vtxperp"),
    SIM_FEATURES.index("sim_event"),  # 0 = hard scatter, >0 = pileup
    SIM_FEATURES.index("sim_bunchCrossing"),  # 0 = in-time
]


def main():
    args = parse_args()
    paths = sorted(glob(f"{args.pt_dir}/*.pt"))

    data = []
    for path in paths[: args.n]:
        mds = MDsFromOneEvent.load(path=path)
        mask = mds.md_simIdx >= 0
        data.append(mds.md_simFeatures[mask])

    with PdfPages(args.pdf) as pdf:
        plot(mds=torch.cat(data), pdf=pdf)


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
        default="md_sim_vertex.pdf",
        type=str,
        help="Output PDF file for the plots",
    )
    args = parser.parse_args()
    return args


def plot(mds: torch.Tensor, pdf: PdfPages) -> None:
    sim_vx = mds[:, SIM_FEATURES.index("sim_vx")]
    sim_vy = mds[:, SIM_FEATURES.index("sim_vy")]
    sim_vr = mds[:, SIM_FEATURES.index("sim_vtxperp")]
    sim_vz = mds[:, SIM_FEATURES.index("sim_vz")]
    sim_event = mds[:, SIM_FEATURES.index("sim_event")]
    sim_bunchCrossing = mds[:, SIM_FEATURES.index("sim_bunchCrossing")]
    if not np.allclose(sim_vr, torch.hypot(sim_vx, sim_vy)):
        raise ValueError("Something is wrong: sim_vr != hypot(sim_vx, sim_vy)")
    n_md = len(sim_vx)
    n_md_vr_zero = (torch.abs(sim_vr) < EPS).sum()
    weights = torch.ones_like(sim_vx) / len(sim_vx)
    print(np.sort(torch.abs(sim_vr).numpy()))
    print("Mean sim_vr:", torch.mean(torch.abs(sim_vr)))
    print("Median sim_vr:", torch.median(torch.abs(sim_vr)))

    # sim_vr
    fig, ax = plt.subplots()
    ax.hist(sim_vr, bins=VR_BINS)
    ax.semilogx()
    ax.set_xlabel("MD sim_vr")
    ax.set_ylabel("MDs")
    ax.text(0.01, 1.01, f"N(MD), sim_vr < {EPS} = {n_md_vr_zero}", transform=ax.transAxes)
    pdf.savefig(fig)
    plt.close(fig)

    # sim_vz (linear y-axis and log)
    fig, ax = plt.subplots()
    ax.hist(sim_vz, bins=VZ_BINS)
    ax.set_xlabel("MD sim_vz")
    ax.set_ylabel("MDs")
    ax.text(0.01, 1.01, f"N(MD) = {n_md}", transform=ax.transAxes)
    pdf.savefig(fig)
    ax.semilogy()
    pdf.savefig(fig)
    plt.close(fig)

    # sim_event
    fig, ax = plt.subplots()
    ax.hist(sim_event, weights=weights, bins=EVENT_BINS)
    ax.set_xlabel("MD sim_event")
    ax.set_ylabel("MDs, normalized")
    pdf.savefig(fig)
    plt.close(fig)

    # sim_bunchCrossing
    fig, ax = plt.subplots()
    ax.hist(sim_bunchCrossing, weights=weights, bins=BC_BINS)
    ax.semilogy()
    ax.set_xlabel("MD sim_bunchCrossing")
    ax.set_ylabel("MDs, normalized")
    pdf.savefig(fig)
    plt.close(fig)

    # sim_event vs sim_bunchCrossing
    fig, ax = plt.subplots()
    _, _, _, im = ax.hist2d(sim_event, sim_bunchCrossing, bins=(EVENT_BINS, BC_BINS), **ARGS2D)
    fig.colorbar(im, ax=ax, pad=0.01, label="MDs")
    ax.set_xlabel("MD sim_event")
    ax.set_ylabel("MD sim_bunchCrossing")
    ax.text(0.01, 1.01, f"N(MD) = {n_md}", transform=ax.transAxes)
    pdf.savefig(fig)
    plt.close(fig)

    # sim_event vs sim_vr
    fig, ax = plt.subplots()
    _, _, _, im = ax.hist2d(sim_vr, sim_event, bins=(VR_BINS, EVENT_BINS), **ARGS2D)
    fig.colorbar(im, ax=ax, pad=0.01, label="MDs")
    ax.semilogx()
    ax.set_xlabel("MD sim_vr")
    ax.set_ylabel("MD sim_event")
    ax.text(0.01, 1.01, f"N(MD) = {n_md}", transform=ax.transAxes)
    pdf.savefig(fig)
    plt.close(fig)

    # sim_event vs sim_vz
    fig, ax = plt.subplots()
    _, _, _, im = ax.hist2d(sim_vz, sim_event, bins=(VZ_BINS, EVENT_BINS), **ARGS2D)
    fig.colorbar(im, ax=ax, pad=0.01, label="MDs")
    ax.set_xlabel("MD sim_vz")
    ax.set_ylabel("MD sim_event")
    ax.text(0.01, 1.01, f"N(MD) = {n_md}", transform=ax.transAxes)
    pdf.savefig(fig)
    plt.close(fig)

    # sim_bunchCrossing vs sim_vr
    fig, ax = plt.subplots()
    _, _, _, im = ax.hist2d(sim_vr, sim_bunchCrossing, bins=(VR_BINS, BC_BINS), norm=LogNorm(), **ARGS2D)
    fig.colorbar(im, ax=ax, pad=0.01, label="MDs")
    ax.semilogx()
    ax.set_xlabel("MD sim_vr")
    ax.set_ylabel("MD sim_bunchCrossing")
    ax.text(0.01, 1.01, f"N(MD) = {n_md}", transform=ax.transAxes)
    pdf.savefig(fig)
    plt.close(fig)

    # sim_bunchCrossing vs sim_vz
    fig, ax = plt.subplots()
    _, _, _, im = ax.hist2d(sim_vz, sim_bunchCrossing, bins=(VZ_BINS, BC_BINS), norm=LogNorm(), **ARGS2D)
    fig.colorbar(im, ax=ax, pad=0.01, label="MDs")
    ax.set_xlabel("MD sim_vz")
    ax.set_ylabel("MD sim_bunchCrossing")
    ax.text(0.01, 1.01, f"N(MD) = {n_md}", transform=ax.transAxes)
    pdf.savefig(fig)
    plt.close(fig)

    # sim_vx vs sim_vy
    fig, ax = plt.subplots()
    _, _, _, im = ax.hist2d(sim_vx, sim_vy, bins=100, **ARGS2D)
    fig.colorbar(im, ax=ax, pad=0.01, label="MDs")
    ax.set_xlabel("MD sim_vx")
    ax.set_ylabel("MD sim_vy")
    ax.text(0.01, 1.01, f"N(MD) = {n_md}", transform=ax.transAxes)
    pdf.savefig(fig)
    plt.close(fig)



if __name__ == "__main__":
    main()
