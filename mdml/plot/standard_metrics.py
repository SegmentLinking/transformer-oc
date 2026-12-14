"""
Overlay performance ntuples (mdml/harness/perf_ntuple.py) in one pdf, one plot per page, with the binning and
colors of mdml/README.md "Plotting" (mdml/plot/style.py): efficiency vs sim track pT (low and high), eta, phi and
production vertex r; fake rate and duplicate rate vs track candidate pT (low and high), eta, phi and n(layers).

From the repo root:
apptainer exec /ceph/users/atuna/ml-tracking.sif python3 -m mdml.plot.standard_metrics \
    --series data/output/mdml/perf_ntuple/200ep_phi0/perf_ntuple_t5.npz "LST T5s" "#000000" \
    --series data/output/mdml/perf_ntuple/200ep_phi0/perf_ntuple_md_transformer.npz "MD ML" "#009900" \
    --note "Validation, 700 ttbar PU200 events" \
    --output data/output/mdml/perf_ntuple/200ep_phi0/standard_metrics.pdf
"""

import argparse
from dataclasses import dataclass

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from mdml.harness.metrics import DENOMINATOR_PT_MIN, DENOMINATOR_VTXPERP_MAX
from mdml.harness.performance import Performance, fraction_and_uncertainty
from mdml.plot.style import ETA_BINS, NLAYERS_BINS, PHI_BINS, PT_HIGH_BINS, PT_LOW_BINS, VTXPERP_BINS, LOG_PT_TICKS, FAKE_PT_XLIM, YMAX

FIGSIZE = (8, 7)
MARKERSIZE = 6
NOTE_FONTSIZE = 10
LEGEND_FONTSIZE = 15
# Bottom legends sit this far above the bottom of the axes (axes units)
LEGEND_BOTTOM_OFFSET = 0.1
EFFICIENCY_Y_RANGE = (0.0, 1.02)
# Log-axis rate pages (n(layers))
RATE_LOG_Y_RANGE = (1e-4, 30.0)
# Linear-axis rate pages: y from 0 to this times the highest point (error bar included), leaving room for the legend
RATE_LINEAR_HEADROOM = 1.8


def main() -> None:
    args = parse_args()
    series = [Series(path=path, label=label, color=color) for path, label, color in args.series]
    perfs = [load_perf_ntuple(path=ser.path) for ser in series]
    with PdfPages(args.output) as pdf:
        plot_efficiencies(series=series, perfs=perfs, note=args.note, pdf=pdf)
        plot_rates(series=series, perfs=perfs, note=args.note, pdf=pdf)
        print(f"[plot] output={args.output} n_pages={pdf.get_pagecount()}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--series",
        nargs=3,
        action="append",
        required=True,
        metavar=("PATH", "LABEL", "COLOR"),
        help="a perf ntuple, its legend label and its color; repeat for each series, in legend order",
    )
    parser.add_argument(
        "--note",
        default="",
        help="text above each plot, e.g. the dataset",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="the pdf to write",
    )
    return parser.parse_args()


@dataclass
class Series:
    """One perf ntuple to overlay, and how it's drawn."""

    path: str
    label: str
    color: str


@dataclass
class Curve:
    """What one series draws on one page: the fraction of values with is_selected per bin, and the total."""

    label: str
    color: str
    values: np.ndarray
    is_selected: np.ndarray
    total: float


def load_perf_ntuple(path: str) -> Performance:
    """The Performance a perf ntuple was written from."""
    with np.load(path) as npz:
        return Performance(**npz)


def plot_efficiencies(
    series: list[Series],
    perfs: list[Performance],
    note: str,
    pdf: PdfPages,
) -> None:
    """Five calls of plot_efficiency: pT low, pT high, eta, phi, vertex r."""
    pt_label = r"Sim. $p_\mathrm{T}$ [GeV]"
    common = dict(series=series, perfs=perfs, note=note, pdf=pdf)
    plot_efficiency(
        **common,
        sim_values="sim_pt",
        bins=PT_LOW_BINS,
        xlabel=pt_label,
        apply_pt_cut=False,
        apply_vtxperp_cut=True,
        log_x=False,
    )
    plot_efficiency(
        **common,
        sim_values="sim_pt",
        bins=PT_HIGH_BINS,
        xlabel=pt_label,
        apply_pt_cut=False,
        apply_vtxperp_cut=True,
        log_x=True,
    )
    plot_efficiency(
        **common,
        sim_values="sim_eta",
        bins=ETA_BINS,
        xlabel=r"Sim. $\eta$",
        apply_pt_cut=True,
        apply_vtxperp_cut=True,
        log_x=False,
    )
    plot_efficiency(
        **common,
        sim_values="sim_phi",
        bins=PHI_BINS,
        xlabel=r"Sim. $\phi$",
        apply_pt_cut=True,
        apply_vtxperp_cut=True,
        log_x=False,
    )
    plot_efficiency(
        **common,
        sim_values="sim_vtxperp",
        bins=VTXPERP_BINS,
        xlabel=r"Sim. production vertex $r$ [cm]",
        apply_pt_cut=True,
        apply_vtxperp_cut=False,
        log_x=False,
    )


def plot_efficiency(
    series: list[Series],
    perfs: list[Performance],
    sim_values: str,
    bins: np.ndarray,
    xlabel: str,
    apply_pt_cut: bool,
    apply_vtxperp_cut: bool,
    log_x: bool,
    note: str,
    pdf: PdfPages,
) -> None:
    """
    One page: efficiency vs the Performance field sim_values. Applies the denominator cuts that make sense for the
    page (no pT cut on the pT pages, no vtxperp cut on the vertex page). The legend shows each series' total
    efficiency, with the same cuts as the page except pT, which is always cut.
    """
    curves = []
    for ser, perf in zip(series, perfs):
        sim_isKept = np.ones(len(perf.sim_pt), dtype=bool)
        if apply_vtxperp_cut:
            sim_isKept &= perf.sim_vtxperp <= DENOMINATOR_VTXPERP_MAX
        sim_isInTotal = sim_isKept & (perf.sim_pt >= DENOMINATOR_PT_MIN)
        if apply_pt_cut:
            sim_isKept &= perf.sim_pt >= DENOMINATOR_PT_MIN
        curves.append(
            Curve(
                label=ser.label,
                color=ser.color,
                values=getattr(perf, sim_values)[sim_isKept],
                is_selected=perf.sim_isFound[sim_isKept],
                total=np.mean(perf.sim_isFound[sim_isInTotal]),
            )
        )
    cuts = []
    if apply_pt_cut:
        cuts.append(rf"$p_\mathrm{{T}} \geq {DENOMINATOR_PT_MIN:g}$ GeV")
    if apply_vtxperp_cut:
        cuts.append(rf"$r_\mathrm{{vtx}} \leq {DENOMINATOR_VTXPERP_MAX:g}$ cm")
    draw_page(
        curves=curves,
        bins=bins,
        xlabel=xlabel,
        ylabel="Efficiency",
        y_range=EFFICIENCY_Y_RANGE,
        log_x=log_x,
        log_y=False,
        legend_at_top=False,
        note="; ".join([note] + cuts) if note else "; ".join(cuts),
        pdf=pdf,
    )


def plot_rates(
    series: list[Series],
    perfs: list[Performance],
    note: str,
    pdf: PdfPages,
) -> None:
    """For trackcand_isFake and trackcand_isDuplicate: pT low, pT high, eta, phi, n(layers, log y)."""
    pt_label = r"Track candidate $p_\mathrm{T}$ [GeV]"
    for ylabel, trackcand_flag in [("Fake rate", "trackcand_isFake"), ("Duplicate rate", "trackcand_isDuplicate")]:
        common = dict(series=series, perfs=perfs, trackcand_flag=trackcand_flag, ylabel=ylabel, note=note, pdf=pdf)
        plot_rate(
            **common,
            trackcand_values="trackcand_pt",
            bins=PT_LOW_BINS,
            xlabel=pt_label,
            log_x=False,
            log_y=False,
        )
        plot_rate(
            **common,
            trackcand_values="trackcand_pt",
            bins=PT_HIGH_BINS,
            xlabel=pt_label,
            log_x=True,
            log_y=False,
        )
        plot_rate(
            **common,
            trackcand_values="trackcand_eta",
            bins=ETA_BINS,
            xlabel=r"Track candidate $\eta$",
            log_x=False,
            log_y=False,
        )
        plot_rate(
            **common,
            trackcand_values="trackcand_phi",
            bins=PHI_BINS,
            xlabel=r"Track candidate $\phi$",
            log_x=False,
            log_y=False,
        )
        plot_rate(
            **common,
            trackcand_values="trackcand_nLayers",
            bins=NLAYERS_BINS,
            xlabel="Track candidate n(layers)",
            log_x=False,
            log_y=True,
        )


def plot_rate(
    series: list[Series],
    perfs: list[Performance],
    trackcand_flag: str,
    trackcand_values: str,
    bins: np.ndarray,
    xlabel: str,
    ylabel: str,
    log_x: bool,
    log_y: bool,
    note: str,
    pdf: PdfPages,
) -> None:
    """One page: the fraction of track candidates with trackcand_flag vs trackcand_values, over all of them."""
    curves = [
        Curve(
            label=ser.label,
            color=ser.color,
            values=getattr(perf, trackcand_values),
            is_selected=getattr(perf, trackcand_flag),
            total=np.mean(getattr(perf, trackcand_flag)),
        )
        for ser, perf in zip(series, perfs)
    ]
    draw_page(
        curves=curves,
        bins=bins,
        xlabel=xlabel,
        ylabel=ylabel,
        y_range=RATE_LOG_Y_RANGE if log_y else None,
        log_x=log_x,
        log_y=log_y,
        legend_at_top=True,
        note=f"{note}; all track candidates" if note else "All track candidates",
        pdf=pdf,
    )


def draw_page(
    curves: list[Curve],
    bins: np.ndarray,
    xlabel: str,
    ylabel: str,
    y_range: tuple | None,
    log_x: bool,
    log_y: bool,
    legend_at_top: bool,
    note: str,
    pdf: PdfPages,
) -> None:
    """
    Filled circles with binomial uncertainties (fraction_and_uncertainty), one series per curve, each labelled with
    its total. With y_range None, y runs from 0 to RATE_LINEAR_HEADROOM times the highest point.
    """
    bin_lows, bin_highs = bins[:-1], bins[1:]
    bin_centers = np.sqrt(bin_lows * bin_highs) if log_x else (bin_lows + bin_highs) / 2
    fig, ax = plt.subplots(figsize=FIGSIZE)
    y_highest = 0.0
    for curve in curves:
        n_total, _ = np.histogram(curve.values, bins=bins)
        n_selected, _ = np.histogram(curve.values[curve.is_selected], bins=bins)
        fraction, uncertainty = fraction_and_uncertainty(n_selected=n_selected, n_total=n_total)
        y_highest = max(y_highest, np.nanmax(fraction + uncertainty))

        markerfacecolor = "none" if "5 layers" in curve.label else curve.color

        ax.errorbar(
            bin_centers,
            fraction,
            # xerr=[bin_centers - bin_lows, bin_highs - bin_centers],
            yerr=uncertainty,
            fmt="o",
            color=curve.color,
            markersize=MARKERSIZE,
            markerfacecolor=markerfacecolor,
            linewidth=1,
            label=f"{curve.label} ({curve.total:.3g})",
        )
    if log_x:
        ax.semilogx()
        ax.set_xticks(LOG_PT_TICKS)
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    if log_y:
        ax.semilogy()
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_ylim(y_range if y_range is not None else (0.0, RATE_LINEAR_HEADROOM * y_highest))
    ax.text(0.0, 1.01, note, transform=ax.transAxes, fontsize=NOTE_FONTSIZE)
    if legend_at_top:
        ax.legend(loc="upper center", fontsize=LEGEND_FONTSIZE, frameon=False)
    else:
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, LEGEND_BOTTOM_OFFSET),
            fontsize=LEGEND_FONTSIZE,
            frameon=False,
        )
    if "fake rate" in ylabel.lower() and bins.shape == PT_LOW_BINS.shape and np.allclose(bins, PT_LOW_BINS):
        ax.set_xlim(FAKE_PT_XLIM)
    if "fake rate" in ylabel.lower():
        ax.set_ylim(None, YMAX["fake"])
    if "duplicate rate" in ylabel.lower():
        ax.set_ylim(None, YMAX["duplicate"])
    ax.grid(alpha=0.2)
    pdf.savefig(fig)

    if "duplicate rate" in ylabel.lower():
        ax.set_ylim(1.0e-5, 1.0e1)
        ax.semilogy()
        pdf.savefig(fig)

    plt.close(fig)


if __name__ == "__main__":
    main()
