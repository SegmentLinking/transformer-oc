"""Transformer clusters of several models vs each other and vs LST T5, from LST standalone ntuples of the same events.

Each model's ntuple is written by `lst --t5 --transformer_model <pt>`. The counting is that of compare_oc_t5_t4.py (LST hit
matching: a sim track matches a cluster if it has a hit in more than 75% of the cluster's hits):
  efficiency      selected sim tracks with at least one matched cluster / selected sim tracks (all of them)
  fake rate       clusters without a matched sim track / clusters (0.8 < pT < 100 GeV)
  duplicate rate  clusters whose matched hard-scatter sim track is matched by more than one cluster / clusters
The events must be the same and in the same order in every ntuple (checked with the sim tracks).

    python3 analysis/compare_oc_models.py --model "v6 (OC)=v6.root" --model "hit fraction=v7.root" --output <dir> \
        --oc-min-layers 4

One model at several layer cuts, with LST T5s alone and T5s + T4s (one curve per cut and per LST series):

    python3 analysis/compare_oc_models.py --model "new model=lst.root" --min-layers 4 5 --lst t5 t5t4 --output <dir>
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import uproot

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_oc_t5_t4 import LAYER_CUT_STYLE, LST_STYLE, METRICS, PT_BINS, Counts, VxyCounts, clopper_pearson, cms_bins, draw_cms, process  # noqa: E402

COLOURS = ["#2a78d6", "#1baf7a", "#8e44ad", "#eda100"]
MARKERS = ["o", "^", "D", "v"]
# efficiency vs sim vertex vxy, as compare_oc_t5_t4.py: no vxy cut, 0-30 cm in 2 cm bins, overflow in the last
VXY_BINS = np.linspace(0, 30, 16)
SIM_BRANCHES = ["sim_pt", "sim_eta", "sim_q", "sim_vx", "sim_vy", "sim_vz"]


def object_branches(obj):
    return [f"{obj}_{v}" for v in ("pt", "eta", "isFake", "isDuplicate", "simIdxAll")] + [f"sim_{obj}IdxAll", f"sim_{obj}IdxAllFrac"]


def chunks(path, branches, step=20):
    """Events of an LST ntuple (.root), or of an analysis/lst_ball_decoder.py output (.pkl, oc_* and sim_* only)."""
    if path.endswith(".pkl"):
        import pickle
        with open(path, "rb") as f:
            events = pickle.load(f)
        events = events[[b for b in branches]]
        for start in range(0, len(events), step):
            yield events[start:start + step]
    else:
        yield from uproot.iterate(f"{path}:tree", branches, step_size=step)


def count(path, obj, args, bins, n_events, objs=None, min_layers=None):
    """
    Counts per metric of one object type of one ntuple (or of several together, objs, e.g. ("t5", "t4") under the name obj) (under "<metric>" with bins, and "<metric>:ptlog" with PT_BINS for
    the log-pT plots), the number of events, and (sim_pt sum) per event.
    """
    objs = tuple(objs or (obj,))
    run_args = SimpleNamespace(**dict(vars(args), oc_min_layers=args.oc_min_layers if min_layers is None else min_layers),
                               objects=list(objs), series=[(obj, obj, objs, None, None)])
    results = {obj: {metric: Counts(*bins) for metric, _ in METRICS}}
    wide = {obj: {metric: Counts(PT_BINS, bins[1]) for metric, _ in METRICS}}
    vxy = {obj: VxyCounts(VXY_BINS)}
    n_objects, done, sims = {obj: 0}, 0, []
    extra = ["t5_isDupBitmask"] if "t5" in objs and args.t5_dup_bitmask else []
    for arrays in chunks(path, SIM_BRANCHES + [b for o in objs for b in object_branches(o)] + ["oc_nLayers"] + extra):
        if n_events is not None:
            arrays = arrays[: n_events - done]
        if len(arrays) == 0:
            break
        process(arrays, (results, wide), n_objects, run_args, vxy)
        sims += [(len(pt), float(np.sum(pt))) for pt in arrays["sim_pt"]]
        done += len(arrays)
    out = dict(results[obj], **{f"{metric}:ptlog": c for metric, c in wide[obj].items()}, **{"efficiency:vxy": vxy[obj]})
    return out, done, sims, n_objects[obj] / max(done, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", required=True, metavar="LABEL=NTUPLE",
                        help="one per model, the first is the baseline and must be an LST ntuple (its T5s are plotted); "
                             "an analysis/lst_ball_decoder.py output (.pkl) is read as a model too")
    parser.add_argument("--colour", action="append", default=None, help="colour of each --model, in order (default: COLOURS)")
    parser.add_argument("--marker", action="append", default=None, help="matplotlib marker of each --model, in order (default: MARKERS)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default="./config_pu200.yaml", help="config with the pT and eta bins (as compare_oc_t5_t4.py's cms_* plots)")
    parser.add_argument("--pt-cut", type=float, default=0.8)
    parser.add_argument("--eta-cut", type=float, default=2.4)
    parser.add_argument("--obj-eta-cut", type=float, default=None)
    parser.add_argument("--vz-cut", type=float, default=30)
    parser.add_argument("--vxy-cut", type=float, default=2.5)
    parser.add_argument("--oc-min-layers", type=int, default=4)
    parser.add_argument("--min-layers", action="extend", nargs="+", type=int, default=None,
                        help="layer cut of each --model, in order, overriding --oc-min-layers (0: all clusters); "
                             "the same ntuple can be given twice with different cuts. With one --model and several cuts "
                             "(e.g. --min-layers 4 5), the model is drawn once per cut, labelled 'LABEL, >= N layers'")
    parser.add_argument("--n-events", type=int, default=None)
    parser.add_argument("--lst", nargs="+", choices=["t5", "t5t4", "none"], default=["t5"],
                        help="LST objects plotted with the models, from the first ntuple: T5s, T5s and T4s together, or none; "
                             "several (e.g. --lst t5 t5t4) are each a curve")
    parser.add_argument("--lst-colour", action="append", default=None,
                        help="colour of each --lst series, in order (default: red for t5, blue for t5t4)")
    parser.add_argument("--fake-ymax", type=lambda v: dict((k, float(x)) for k, x in (i.split("=") for i in v.split(","))), default={},
                        help="fixed top of the fake rate y axes, e.g. eta=0.05,pt=0.05,ptlog=0.2 (default: from the data)")
    parser.add_argument("--t5-dup-bitmask", type=lambda v: [int(x) for x in v.split(",")], default=None,
                        help="keep only the LST T5s whose t5_isDupBitmask is one of these comma-separated values (e.g. 0,4)")
    parser.add_argument("--lst-label", action="append", default=None,
                        help="legend label of each --lst series, in order (default: LST T5 or LST T5 + T4, with the bitmask cut if any)")
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)

    import yaml
    with open(args.config) as f:
        bins = cms_bins(yaml.safe_load(f))
    models = [m.rsplit("=", 1) for m in args.model]
    if len(models) == 1 and args.min_layers and len(args.min_layers) > 1:
        # one model at several layer cuts: one curve per cut
        label, path = models[0]
        models = [(f"{label}, $\\geq$ {cut} layers", path) for cut in args.min_layers]
        if not args.colour:
            args.colour = [LAYER_CUT_STYLE.get(cut, (COLOURS[i % len(COLOURS)], None))[0] for i, cut in enumerate(args.min_layers)]
        if not args.marker:
            args.marker = [LAYER_CUT_STYLE.get(cut, (None, MARKERS[i % len(MARKERS)]))[1] for i, cut in enumerate(args.min_layers)]
    if args.min_layers and len(args.min_layers) != len(models):
        raise ValueError(f"{len(args.min_layers)} --min-layers for {len(models)} --model")
    n_events = args.n_events
    if n_events is None:
        n_events = min(uproot.open(path)["tree"].num_entries for _, path in models if not path.endswith(".pkl"))
    series, reference = [], None
    for i, (label, path) in enumerate(models):
        counts, done, sims, per_event = count(path, "oc", args, bins, n_events,
                                              min_layers=args.min_layers[i] if args.min_layers else None)
        if reference is None:
            reference = sims
        elif sims != reference:
            raise RuntimeError(f"{path}: the sim tracks differ from the first ntuple's, events don't align")
        series.append((label, counts, args.colour[i] if args.colour else COLOURS[i], args.marker[i] if args.marker else MARKERS[i], per_event))
    bitmask = f" (dup. bitmask {', '.join(str(v) for v in args.t5_dup_bitmask)})" if args.t5_dup_bitmask else ""
    for i, lst_series in enumerate(s for s in args.lst if s != "none"):
        objs, label = {"t5": (("t5",), f"LST T5{bitmask}"), "t5t4": (("t5", "t4"), f"LST T5{bitmask} + T4")}[lst_series]
        label = args.lst_label[i] if args.lst_label else label
        colour, marker = LST_STYLE[lst_series]
        colour = args.lst_colour[i] if args.lst_colour else colour
        lst, done, sims, lst_per_event = count(models[0][1], lst_series, args, bins, n_events, objs)
        assert sims == reference
        series.append((label, lst, colour, marker, lst_per_event))

    layers = f"clusters with $\\geq$ {args.oc_min_layers} layers" if args.oc_min_layers else "all clusters"
    text = f"$t\\bar{{t}}$, $\\langle\\mu\\rangle=200$, {done} events\n{layers}"
    for metric, title in METRICS:
        for var in ("pt", "ptlog", "eta"):
            key, v = (f"{metric}:ptlog", "pt") if var == "ptlog" else (metric, var)
            edges = PT_BINS if var == "ptlog" else bins[var == "eta"]
            curves = [(label, colour, marker, edges, counts[key].num[v], counts[key].den[v]) for label, counts, colour, marker, _ in series]
            top = draw_cms(curves, metric, v, title, os.path.join(args.output, f"{metric}_{var}.png"), logx=var == "ptlog",
                           ymax=args.fake_ymax.get(var) if metric == "fake" else None)
            if metric == "fake":
                print(f"fake_{var} y max: {top}")
    curves = [(label, colour, marker, VXY_BINS, counts["efficiency:vxy"].num, counts["efficiency:vxy"].den)
              for label, counts, colour, marker, _ in series]
    draw_cms(curves, "efficiency", "vxy", "Efficiency", os.path.join(args.output, "efficiency_vxy.png"))
    cuts = args.min_layers or [args.oc_min_layers] * len(models)
    cut_text = (f"clusters with >= {cuts[0]} layers" if len(set(cuts)) == 1 else
                "clusters with >= " + ", ".join(f"{c} ({label})" for c, (label, _) in zip(cuts, models)) + " layers")
    lines = [f"{done} events, {int(series[0][1]['efficiency'].total[1])} selected sim tracks, {cut_text}", "",
             "| | objects per event | efficiency | fake rate | duplicate rate |", "|---|---|---|---|---|"]
    out = {}
    for label, counts, _, _, per_event in series:
        rates = []
        out[label] = {"per_event": float(per_event)}
        for metric, _ in METRICS:
            k, n = counts[metric].total
            lo, hi = clopper_pearson(k, n)
            out[label][metric] = {"num": int(k), "den": int(n), "rate": float(k / n), "lo": float(lo), "hi": float(hi)}
            rates.append(f"{100 * k / n:.1f}% ({int(k)}/{int(n)})")
        # per-bin efficiency counts, vs log pT (PT_BINS) and vs vxy (VXY_BINS)
        out[label]["efficiency_ptlog"] = {"bins": PT_BINS.tolist(), "num": counts["efficiency:ptlog"].num["pt"].tolist(),
                                          "den": counts["efficiency:ptlog"].den["pt"].tolist()}
        out[label]["efficiency_vxy"] = {"bins": VXY_BINS.tolist(), "num": counts["efficiency:vxy"].num.tolist(),
                                        "den": counts["efficiency:vxy"].den.tolist()}
        lines.append(f"| {label} | {per_event:.0f} | " + " | ".join(rates) + " |")
    print("\n".join(lines))
    with open(os.path.join(args.output, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.output, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
