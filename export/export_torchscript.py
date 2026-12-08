"""Export a trained TransformerOCModel to TorchScript, for LST (standalone libtorch, CMSSW PyTorchAlpaka).

For checkpoints trained on transformer-datasets graphs (40 features, normalization saved in the checkpoint hparams).
LST provides the *raw* 40 T3 features (T3FeaturesSoA.h), in the order of the graphs: 3 T3, 2 x 5 LS, and 9 for each of
the 3 distinct MDs. The exported module applies the checkpoint's normalization.
(Older 49-feature checkpoints, e.g. Aashay's v6, need this script from commit 8560dca and an LST with 49 features.) Methods:

    forward(x_raw[N,40])                                 -> (beta[N,1], H[N,latent])   full model
    forward_net(x_raw[N,40], idx[N,k] int64, mask[N,k] bool) -> (beta, H)              neighbours supplied by caller
    scale(x_raw[N,40])                                   -> x[N,40]                    PCDataset scaling
    neighbors(x_raw[N,40])                               -> (idx[N,k] int64, mask[N,k] bool)  ΔR search on raw eta/phi

All inputs are one event (a single graph). Run inference under torch.no_grad() / torch::NoGradGuard.

usage (after `source pyenv-cmssw/activate.sh`):
    python3 export/export_torchscript.py --checkpoint <ckpt> --output <file.pt> \\
        [--validate-dir <dir with *.pt graphs>] [--n-validate 3]
"""
import argparse
import os
import sys
from typing import Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from model import SparseNeighborAttention, TransformerOCModel  # noqa: E402

from constants import ETA_FEATURE, FEATURE_NAMES, PHI_FEATURE  # noqa: E402
from normalization import LOG_EPSILON, check_normalization  # noqa: E402

class ChunkedAttention(SparseNeighborAttention):
    """SparseNeighborAttention (without dropout), computed for CHUNK nodes at a time: the same result, but the gathered
    keys and values no longer take O(N x max_neighbors x hidden_dim) memory. Keep in sync with SparseNeighborAttention."""

    def forward(self, x: torch.Tensor, neighbor_idx: torch.Tensor, neighbor_mask: torch.Tensor) -> torch.Tensor:
        chunk: int = 8192
        n, k = neighbor_idx.shape
        heads, dim = self.num_heads, self.head_dim
        q_all = self.q_proj(x).view(n, heads, dim)
        k_all = self.k_proj(x)
        v_all = self.v_proj(x)
        out = torch.empty_like(x)
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            flat = neighbor_idx[start:stop].reshape(-1)
            k_neigh = k_all[flat].view(stop - start, k, heads, dim).permute(0, 2, 3, 1)  # [C, H, D, k]
            v_neigh = v_all[flat].view(stop - start, k, heads, dim).permute(0, 2, 1, 3)  # [C, H, k, D]
            scores = torch.matmul(q_all[start:stop].unsqueeze(2), k_neigh).squeeze(2) * self.scale
            scores = scores.masked_fill(neighbor_mask[start:stop].unsqueeze(1), float("-inf"))
            attn = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
            out[start:stop] = torch.matmul(attn.unsqueeze(2), v_neigh).squeeze(2).reshape(stop - start, self.hidden_dim)
        return self.out_proj(out)


class ScriptableOCModel(TransformerOCModel):
    """TransformerOCModel with the changes TorchScript and LST need; the computation is unchanged.

    - build_neighbor_index without its @torch.no_grad() decorator (not scriptable); callers run under no_grad.
    - F.normalize(p=2.0) instead of p=2 (TorchScript requires a float). Keep `network` in sync with
      TransformerOCModel.forward.
    - ChunkedAttention, to lower the peak memory.

    normalize_embeddings is set here rather than passed to TransformerOCModel, so models from
    before the option existed (always normalized) still export.
    """

    build_neighbor_index = TransformerOCModel.build_neighbor_index.__wrapped__
    build_track_neighbor_index = TransformerOCModel.build_track_neighbor_index.__wrapped__

    def __init__(self, normalize_embeddings: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.normalize_embeddings = normalize_embeddings
        for layer in self.transformer_layers:
            layer.attn.__class__ = ChunkedAttention

    def network(self, x_raw: torch.Tensor, neighbor_idx: torch.Tensor, neighbor_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.input_proj(self.encode_inputs(x_raw))
        for layer in self.transformer_layers:
            x = layer(x, neighbor_idx, neighbor_mask)
        coords_latent = self.latent_head(x)
        if self.normalize_embeddings:
            coords_latent = F.normalize(coords_latent, p=2.0, dim=-1)
        eps = 1e-6
        beta = self.beta_head(x).sigmoid()
        beta = torch.clamp(beta, eps, 1 - eps)
        return beta, coords_latent

    def forward(self, x: torch.Tensor, batch: torch.Tensor, eta: torch.Tensor, phi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        neighbor_idx, neighbor_mask = self.build_neighbor_index(eta, phi, batch)
        return self.network(x, neighbor_idx, neighbor_mask)


class ExportedOC(torch.nn.Module):
    """LST-feature interface around ScriptableOCModel (one event per call)."""

    def __init__(self, model: ScriptableOCModel, normalization: dict):
        super().__init__()
        self.model = model
        self.register_buffer("min_vals", torch.tensor(normalization["min"], dtype=torch.float32))
        self.register_buffer("max_vals", torch.tensor(normalization["max"], dtype=torch.float32))
        self.register_buffer("log_columns", torch.tensor([FEATURE_NAMES.index(n) for n in normalization["log"]], dtype=torch.long))
        self.log_epsilon: float = LOG_EPSILON
        self.eta_column: int = FEATURE_NAMES.index(ETA_FEATURE)
        self.phi_column: int = FEATURE_NAMES.index(PHI_FEATURE)

    @torch.jit.export
    def scale(self, x_raw: torch.Tensor) -> torch.Tensor:
        # same operations, in the same order, as PCDataset
        x = x_raw.clone()
        x[:, self.log_columns] = torch.log(x[:, self.log_columns] + self.log_epsilon)
        return (x - self.min_vals) / (self.max_vals - self.min_vals + 1e-8)

    @torch.jit.export
    def neighbors(self, x_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch = torch.zeros(x_raw.shape[0], dtype=torch.long, device=x_raw.device)
        return self.model.find_neighbors(self.scale(x_raw), batch, x_raw[:, self.eta_column], x_raw[:, self.phi_column])

    @torch.jit.export
    def forward_net(self, x_raw: torch.Tensor, neighbor_idx: torch.Tensor, neighbor_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.model.network(self.scale(x_raw), neighbor_idx, neighbor_mask)

    def forward(self, x_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        neighbor_idx, neighbor_mask = self.neighbors(x_raw)
        return self.model.network(self.scale(x_raw), neighbor_idx, neighbor_mask)


def load_model(checkpoint):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    hp = dict(ckpt["hyper_parameters"])
    if not hp.get("normalization"):
        raise ValueError(f"{checkpoint} has no normalization in its hparams: use this script from commit 8560dca")
    check_normalization(hp["normalization"], FEATURE_NAMES)
    kwargs = {k: hp[k] for k in ("input_dim", "hidden_dim", "num_layers", "num_heads", "latent_dim", "dropout",
                                 "dr_threshold", "max_neighbors", "normalize_embeddings")}
    kwargs.update({k: hp[k] for k in ("input_features", "quality_classes", "full_precision_input", "neighbor_mode", "track_window", "track_rank") if k in hp})
    if kwargs["input_dim"] != len(FEATURE_NAMES):
        raise ValueError(f"{checkpoint} takes {kwargs['input_dim']} features, expected {len(FEATURE_NAMES)}")
    state = {k.removeprefix("model."): v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
    eager = TransformerOCModel(**kwargs)
    eager.load_state_dict(state, strict=True)
    scriptable = ScriptableOCModel(**kwargs)
    scriptable.load_state_dict(state, strict=True)
    return eager.eval(), scriptable.eval(), hp


def validate(scripted, eager, normalization, validate_dir, n_graphs, devices):
    """Compare the TorchScript module with the eager model fed by PCDataset (the training data path)."""
    from dataset import PCDataset
    dataset = PCDataset(validate_dir, normalization=normalization)
    ok = True
    for i, path in enumerate(dataset.graph_files[:n_graphs]):
        x_raw = torch.load(path, map_location="cpu", weights_only=False).x.float()
        graph = dataset[i]
        for dev in devices:
            torch.cuda.empty_cache()
            e, s = eager.to(dev), scripted.to(dev)
            xl, x, eta, phi = x_raw.to(dev), graph.x.float().to(dev), graph.eta.to(dev), graph.phi.to(dev)
            batch = torch.zeros(x.shape[0], dtype=torch.long, device=dev)
            with torch.no_grad():
                ref = e(x, batch, eta=eta, phi=phi)
                d_scale = (s.scale(xl) - x).abs().max().item()
                idx_ref, mask_ref = e.find_neighbors(x, batch, eta, phi)
                idx, mask = s.neighbors(xl)
                same_nb = bool(torch.equal(idx, idx_ref) and torch.equal(mask, mask_ref))
                torch.cuda.empty_cache()
                b_full, h_full = s(xl)
                torch.cuda.empty_cache()
                b_net, h_net = s.forward_net(xl, idx_ref, mask_ref)
            d = {
                "full B": (b_full - ref["B"]).abs().max().item(), "full H": (h_full - ref["H"]).abs().max().item(),
                "net B": (b_net - ref["B"]).abs().max().item(), "net H": (h_net - ref["H"]).abs().max().item(),
            }
            # The chunked attention can differ in the last bits. On GPU, log() can differ from the CPU-scaled reference in the last bit, which moves beta and H slightly
            good = d_scale < 1e-6 and same_nb and max(d["full B"], d["net B"]) < 1e-3 and max(d["full H"], d["net H"]) < 1e-4
            ok &= good
            print(f"{os.path.basename(path)} N={x.shape[0]:6d} {dev:4s} scale diff={d_scale:.1e} "
                  f"neighbours identical={same_nb} " + " ".join(f"{k}={v:.1e}" for k, v in d.items())
                  + ("  OK" if good else "  FAIL"))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output", required=True, help="TorchScript file to write (.pt)")
    ap.add_argument("--validate-dir", default=None, help="directory with *.pt graphs (40 features)")
    ap.add_argument("--n-validate", type=int, default=3)
    args = ap.parse_args()

    eager, scriptable, hp = load_model(args.checkpoint)
    scripted = torch.jit.script(ExportedOC(scriptable, hp["normalization"]).eval())
    scripted.save(args.output)
    print(f"wrote {args.output} (torch {torch.__version__}; dr_threshold={hp['dr_threshold']}, "
          f"max_neighbors={hp.get('max_neighbors', 64)}, latent_dim={hp['latent_dim']}, "
          f"normalize_embeddings={hp.get('normalize_embeddings', True)})")

    if args.validate_dir:
        loaded = torch.jit.load(args.output, map_location="cpu")
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        ok = validate(loaded, eager, hp["normalization"], args.validate_dir, args.n_validate, devices)
        print("VALIDATION", "OK" if ok else "FAILED")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
