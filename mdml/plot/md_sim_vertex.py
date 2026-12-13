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
from mdml.plot.style import RCPARAMS
from mdml.data import SIM_FEATURES, MDsFromOneEvent
rcParams.update(RCPARAMS)
CMAP = "rainbow"
CMIN = 0.5
VX_BINS = VY_BINS = VR_BINS = np.linspace(-10, 10, 101)
VZ_BINS = np.linspace(-100, 100, 101)
ARGS2D = dict(
    cmap=CMAP,
    cmin=CMIN,
)
COLUMNS = [
    SIM_FEATURES.index("sim_vx"),
    SIM_FEATURES.index("sim_vy"),
    SIM_FEATURES.index("sim_vz"),
    SIM_FEATURES.index("sim_vtxperp"),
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
    fig, ax = plt.subplots()
    sim_vx = mds[:, SIM_FEATURES.index("sim_vx")]
    sim_vy = mds[:, SIM_FEATURES.index("sim_vy")]
    sim_vr = mds[:, SIM_FEATURES.index("sim_vtxperp")]
    sim_vz = mds[:, SIM_FEATURES.index("sim_vz")]
    if not np.allclose(sim_vr, torch.hypot(sim_vx, sim_vy)):
        raise ValueError("Something is wrong: sim_vr != hypot(sim_vx, sim_vy)")
    n_md = len(sim_vx)
    _, _, _, im = ax.hist2d(sim_vx, sim_vy, bins=100, **ARGS2D)
    fig.colorbar(im, ax=ax, pad=0.01, label="MDs")
    ax.set_xlabel("MD sim_vx")
    ax.set_ylabel("MD sim_vy")
    ax.text(0.01, 1.01, f"N(MD) = {n_md}", transform=ax.transAxes)
    pdf.savefig(fig)
    plt.close(fig)


if __name__ == "__main__":
    main()
