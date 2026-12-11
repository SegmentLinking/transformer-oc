"""
Write performance ntuples: per-sim and per-track-candidate performance arrays (a Performance), one npz per
track-candidate source, for mdml/plot/standard_metrics.py to plot and overlay.

Sources (--trackcands): LST's T5s (t5), T5s and T4s (t5_and_t4), and MDTransformer (md_transformer), the last
once per --mdml-min-layers. MDTransformer's network predictions are cached in the output directory, since they
are the slow step (about 2-4 s per event); its fake cut and eps are chosen on the same DATASET events, or set
with --fake-cut and --eps. Two floats chosen on ~700 events can't measurably overfit them; the test dataset
would show it if they did.

From the repo root:
apptainer exec --nv /ceph/users/atuna/ml-tracking.sif python3 -m mdml.harness.perf_ntuple \
    --pt-dir ../transformer-datasets/samples/ttbar/pt \
    --lstntuple-dir ../transformer-datasets/samples/ttbar/nominal_pre6 \
    --trackcands t5 t5_and_t4 md_transformer \
    --model data/output/mdml/md_transformer/2026_11_28_195437/md_transformer.pt \
    --output output/perf_ntuple
"""

import argparse
import os
import time
from dataclasses import asdict, dataclass, fields
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import awkward as ak
import numpy as np
import uproot

from mdml.data import MDsFromOneEvent, event_paths, lstntuple_and_entry
from mdml.harness.constants import COLUMNS, T4_COLUMNS
from mdml.harness.performance import (
    concatenate_performances,
    perf_of_event,
    read_event as read_lst_event,
    read_file_list,
    trackcands_of_event,
)
from mdml.harness.trackcands import TrackCandidatesFromOneEvent, keep_trackcands
from mdml.md_transformer import MDPredictions, MDTransformerNet, print_and_log

TRACKCAND_SOURCES = ["t5", "t5_and_t4", "md_transformer"]
# Performance is measured, and MDTransformer's fake cut and eps chosen, on this dataset
DATASET = "val"


def main() -> None:
    args = parse_args()
    maker = PerfNtupleMaker(
        pt_dir=args.pt_dir,
        lstntuple_dir=args.lstntuple_dir,
        n_files=args.n_files,
        trackcands=args.trackcands,
        mdml_min_layers=args.mdml_min_layers,
        model=args.model,
        device=args.device,
        fake_keep=args.fake_keep,
        cluster_phi=args.cluster_phi,
        cluster_scales=args.cluster_scales,
        output_dir=args.output,
    )
    if "md_transformer" in args.trackcands:
        if args.cache_predictions or not maker.cached_predictions_exist():
            maker.cache_predictions()
        maker.load_mdml_predictions()
        maker.set_or_choose_fake_cut(fake_cut=args.fake_cut)
        maker.set_or_choose_eps(eps=args.eps)
    maker.write_perf_ntuples()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write performance ntuples of track candidates on one dataset."
    )
    parser.add_argument(
        "--pt-dir",
        required=True,
        help=f"directory from md_processing.py with {DATASET}/ (one .pt file per event) and {DATASET}.txt",
    )
    parser.add_argument(
        "--lstntuple-dir",
        required=True,
        help="directory of nominal-mode LSTNtuples",
    )
    parser.add_argument(
        "--n-files",
        type=int,
        default=None,
        help="only the first N LSTNtuple files of the dataset",
    )
    parser.add_argument(
        "--trackcands",
        nargs="+",
        choices=TRACKCAND_SOURCES,
        required=True,
        help="track-candidate sources, one perf ntuple each",
    )
    parser.add_argument(
        "--mdml-min-layers",
        nargs="+",
        type=int,
        default=[0],
        help="md_transformer only: one perf ntuple per value, keeping track candidates with at least this many "
        "layers",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="md_transformer only: the saved network, e.g. output/mdml/md_transformer/<run>/md_transformer.pt",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="md_transformer only: where the network runs",
    )
    parser.add_argument(
        "--fake-keep",
        type=float,
        default=None,
        help="md_transformer only: replaces the model's fake_keep, for choosing the fake cut",
    )
    parser.add_argument(
        "--cluster-phi",
        choices=["regressed", "phi0"],
        default=None,
        help="md_transformer only: replaces the model's cluster_phi",
    )
    parser.add_argument(
        "--cluster-scales",
        nargs=3,
        type=float,
        default=None,
        metavar=("QOVERPT", "ETA", "PHI"),
        help="md_transformer only: replaces the model's cluster_scales",
    )
    parser.add_argument(
        "--cache-predictions",
        action="store_true",
        help="md_transformer only: predict every event again, even if cached",
    )
    parser.add_argument(
        "--fake-cut",
        type=float,
        default=None,
        help="md_transformer only: the fake cut (default: chosen on the dataset with the model's fake_keep)",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=None,
        help="md_transformer only: the DBSCAN eps (default: chosen on the dataset with the model's eps_quantile)",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="directory for the perf ntuples and the cached predictions",
    )
    return parser.parse_args()


@dataclass
class CachedPredictions:
    """One event's MDTransformer predictions, as cached: the network outputs and where they came from."""

    model: str  # the saved network's absolute path
    pt_path: str  # the event's .pt file, absolute path
    pred: MDPredictions


class PerfNtupleMaker:
    """
    Makes the performance ntuples of one dataset. Holds the paths, the loaded MDTransformerNet (if md_transformer
    is a source), and its working point.

    Output directory:
      perf_ntuple_<source>.npz, with source t5, t5_and_t4, md_transformer, or md_transformer_min<N> for
        --mdml-min-layers N > 0
      predictions/<.pt file name>.npz: the cached predictions (CachedPredictions) of each DATASET event
    """

    def __init__(
        self,
        pt_dir: str,
        lstntuple_dir: str,
        n_files: int | None,
        trackcands: list[str],
        mdml_min_layers: list[int],
        model: str | None,
        device: str,
        fake_keep: float | None,
        cluster_phi: str | None,
        cluster_scales: list[float] | None,
        output_dir: str,
    ) -> None:
        """
        Reads the file list (pt_dir/<DATASET>.txt, the first n_files) and finds their events' .pt files, and
        loads the model (MDTransformerNet.load) if md_transformer is in trackcands. fake_keep, cluster_phi and
        cluster_scales (q/pT, eta, phi), if not None, replace the model's config values. The model's log lines go
        to output_dir/train.log (print_and_log), not to its training run directory.
        """
        lstntuple_files = read_file_list(path=os.path.join(pt_dir, f"{DATASET}.txt"))[:n_files]
        # Sorted by LSTNtuple file name, then entry
        self.pt_paths = [
            path
            for path in event_paths(pt_dir=os.path.join(pt_dir, DATASET))
            if lstntuple_and_entry(path=path)[0] in lstntuple_files
        ]
        self.lstntuple_dir = lstntuple_dir
        self.trackcands = trackcands
        self.mdml_min_layers = mdml_min_layers
        self.output_dir = output_dir
        self.cache_dir = os.path.join(output_dir, "predictions")
        os.makedirs(self.cache_dir, exist_ok=True)
        self.model = os.path.abspath(model) if model else None
        self.algo = None
        # Entry i of both is event i of pt_paths; filled by load_mdml_predictions
        self.mds_per_event = []
        self.preds_per_event = []
        if "md_transformer" in trackcands:
            self.algo = MDTransformerNet.load(path=model, device=device)
            self.algo.config["run_dir"] = output_dir
            if fake_keep is not None:
                self.algo.config["fake_keep"] = fake_keep
            if cluster_phi is not None:
                self.algo.config["cluster_phi"] = cluster_phi
            if cluster_scales is not None:
                self.algo.config["cluster_scales"] = dict(zip(["qoverpt", "eta", "phi"], cluster_scales))
            print_and_log(
                line=(
                    f"[decoding] fake_keep={self.algo.config['fake_keep']} "
                    f"eps_quantile={self.algo.config['eps_quantile']} "
                    f"cluster_space={self.algo.config['cluster_space']} "
                    f"cluster_phi={self.algo.config['cluster_phi']} "
                    f"cluster_scales={self.algo.config['cluster_scales']}"
                ),
                config=self.algo.config,
            )
        print(
            f"[maker] n_files={len(lstntuple_files)} n_events={len(self.pt_paths)} "
            f"trackcands={','.join(trackcands)} model={model} output_dir={output_dir}",
            flush=True,
        )

    def cached_predictions_exist(self) -> bool:
        """True if every DATASET event has a cached prediction made by this model from this .pt file."""
        for pt_path in self.pt_paths:
            cache_path = self.cache_path(pt_path=pt_path)
            if not os.path.exists(cache_path):
                return False
            # np.load reads an npz lazily: only these two entries
            with np.load(cache_path) as cached:
                if str(cached["model"]) != self.model or str(cached["pt_path"]) != os.path.abspath(pt_path):
                    return False
        return True

    def cache_predictions(self) -> None:
        """Run the network on every DATASET event and save each event's CachedPredictions."""
        start = time.time()
        for idx, pt_path in enumerate(self.pt_paths):
            print(
                f"[cache] event={idx + 1} n_events={len(self.pt_paths)} seconds={time.time() - start:.0f}",
                flush=True,
            )
            pred = self.algo.predict(mds=MDsFromOneEvent.load(path=pt_path))
            np.savez(
                self.cache_path(pt_path=pt_path),
                model=self.model,
                pt_path=os.path.abspath(pt_path),
                **{field.name: getattr(pred, field.name) for field in fields(MDPredictions)},
            )

    def read_cached_predictions(self, pt_path: str) -> CachedPredictions:
        """The cached predictions of the event whose .pt file is pt_path."""
        with np.load(self.cache_path(pt_path=pt_path)) as cached:
            return CachedPredictions(
                model=str(cached["model"]),
                pt_path=str(cached["pt_path"]),
                pred=MDPredictions(**{field.name: cached[field.name] for field in fields(MDPredictions)}),
            )

    def cache_path(self, pt_path: str) -> str:
        """Where the cached predictions of the event whose .pt file is pt_path live."""
        return os.path.join(self.cache_dir, os.path.basename(pt_path) + ".npz")

    def load_mdml_predictions(self) -> None:
        """Read every DATASET event's MDs (its .pt file) and cached predictions into memory."""
        start = time.time()
        for idx, pt_path in enumerate(self.pt_paths):
            if idx % 100 == 0:
                print(
                    f"[load] event={idx + 1} n_events={len(self.pt_paths)} seconds={time.time() - start:.0f}",
                    flush=True,
                )
            self.mds_per_event.append(MDsFromOneEvent.load(path=pt_path))
            self.preds_per_event.append(self.read_cached_predictions(pt_path=pt_path).pred)

    def set_or_choose_fake_cut(self, fake_cut: float | None) -> None:
        """
        Set the model's fake_cut, or (None) choose it on the DATASET predictions with
        MDTransformerNet.choose_fake_cut (quantile fake_keep of the real MDs' p(fake)). Logs a [fake_cut]
        line either way.
        """
        if fake_cut is None:
            self.algo.choose_fake_cut(
                mds_per_event=self.mds_per_event,
                preds_per_event=self.preds_per_event,
            )
            return
        self.algo.fake_cut = fake_cut
        print_and_log(
            line=f"[fake_cut] fake_cut={fake_cut:.4f} from=command_line",
            config=self.algo.config,
        )

    def set_or_choose_eps(self, eps: float | None) -> None:
        """
        Set the model's eps, or (None) choose it on the DATASET predictions with
        MDTransformerNet.choose_eps (quantile eps_quantile, in the model's cluster space: cluster_space,
        cluster_phi, cluster_scales). Logs an [eps] line either way.
        """
        if eps is None:
            self.algo.choose_eps(
                mds_per_event=self.mds_per_event,
                preds_per_event=self.preds_per_event,
            )
            return
        self.algo.eps = eps
        print_and_log(
            line=f"[eps] eps={eps:.4f} from=command_line",
            config=self.algo.config,
        )

    def write_perf_ntuples(self) -> None:
        """
        For every DATASET event: read the LSTNtuple entry, build each source's track candidates (LST's with
        performance.trackcands_of_event, cleaned as by default; MDTransformer's from the loaded MDs and
        predictions with MDTransformerNet.trackcands_of_event), and measure their Performance
        (performance.perf_of_event, vtxperp_max=np.inf). Then write one perf_ntuple_<source>.npz per source. Logs
        an [event] line every 100 events and a [write] line per file.
        """
        columns = COLUMNS + T4_COLUMNS if "t5_and_t4" in self.trackcands else COLUMNS
        perfs_of_source = {source: [] for source in self.perf_ntuple_sources()}
        lstntuple_files = sorted({lstntuple_and_entry(path=path)[0] for path in self.pt_paths})
        start = time.time()
        for lstntuple_file in lstntuple_files:
            with uproot.open(os.path.join(self.lstntuple_dir, lstntuple_file)) as root_file:
                tree = root_file["tree"]
                for idx, pt_path in enumerate(self.pt_paths):
                    pt_lstntuple_file, entry = lstntuple_and_entry(path=pt_path)
                    if pt_lstntuple_file != lstntuple_file:
                        continue
                    if idx % 100 == 0:
                        print(
                            f"[event] event={idx + 1} n_events={len(self.pt_paths)} "
                            f"seconds={time.time() - start:.0f}",
                            flush=True,
                        )
                    event = read_lst_event(tree=tree, entry=entry, columns=columns)
                    for source, trackcands in self.event_trackcands(event=event, idx=idx, pt_path=pt_path).items():
                        perfs_of_source[source].append(
                            perf_of_event(
                                event=event,
                                trackcands=trackcands,
                                vtxperp_max=np.inf,
                            )
                        )
        for source, perfs in perfs_of_source.items():
            perf = concatenate_performances(perfs=perfs)
            path = os.path.join(self.output_dir, f"perf_ntuple_{source}.npz")
            np.savez(path, **asdict(perf))
            print(
                f"[write] source={source} n_events={len(perfs)} n_sims={len(perf.sim_pt)} "
                f"n_trackcands={len(perf.trackcand_pt)} path={path}",
                flush=True,
            )

    def perf_ntuple_sources(self) -> list[str]:
        """The perf ntuple names: each LST source, and md_transformer (min_layers 0) or md_transformer_min<N>."""
        sources = [source for source in self.trackcands if source != "md_transformer"]
        if "md_transformer" in self.trackcands:
            sources += [mdml_source_name(min_layers=min_layers) for min_layers in self.mdml_min_layers]
        return sources

    def event_trackcands(self, event: ak.Record, idx: int, pt_path: str) -> dict[str, TrackCandidatesFromOneEvent]:
        """One event's track candidates for each perf ntuple source; idx is the event's index in pt_paths."""
        trackcands_of_source = {}
        for source in self.trackcands:
            if source == "md_transformer":
                continue
            trackcands_of_source[source] = trackcands_of_event(
                event=event,
                trackcand_source=source,
                drop_duplicate_cleaned=True,
                min_layers=0,
                md_transformer=None,
                pt_path=pt_path,
            )
        if "md_transformer" in self.trackcands:
            mdml = self.algo.trackcands_of_event(
                mds=self.mds_per_event[idx],
                pred=self.preds_per_event[idx],
            )
            for min_layers in self.mdml_min_layers:
                trackcands_of_source[mdml_source_name(min_layers=min_layers)] = keep_trackcands(
                    trackcands=mdml,
                    is_kept=mdml.trackcand_nLayers >= min_layers,
                )
        return trackcands_of_source


def mdml_source_name(min_layers: int) -> str:
    """md_transformer for min_layers 0, else md_transformer_min<min_layers>."""
    return "md_transformer" if min_layers == 0 else f"md_transformer_min{min_layers}"


if __name__ == "__main__":
    main()
