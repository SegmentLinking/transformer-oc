import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR, MultiStepLR
from torch.utils.checkpoint import checkpoint

from constants import BYTES_PER_GB
from features import LocalFeatures
from utils.object_condensation import ObjectCondensation
from utils.hit_targets import hit_candidates, hit_targets
from utils.torch_geometric_interface import row_splits_from_strict_batch as batch_to_rowsplits

import pytorch_lightning as pl


class SparseNeighborAttention(nn.Module):
    """
    Sparse multi-head self-attention where each node attends only to its ΔR neighbors.

    Instead of a dense [N, N] matrix, we build a neighbor index of shape [N, k] where k is
    the (padded) maximum number of neighbors. Memory is O(N * k) — for N=60k and k~100
    this is ~100x smaller than the dense case.
    """
    def __init__(self, hidden_dim, num_heads, dropout=0.1):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, x, neighbor_idx, neighbor_mask):
        """
        Args:
            x:             [N, hidden_dim]
            neighbor_idx:  [N, k]  — indices of neighbors (padded with 0)
            neighbor_mask: [N, k]  — True where the neighbor is a PAD (should be ignored)
        Returns:
            [N, hidden_dim]
        """
        N, k = neighbor_idx.shape
        H, D = self.num_heads, self.head_dim

        q = self.q_proj(x).view(N, H, D)                   # [N, H, D]
        k_all = self.k_proj(x)                              # [N, hidden_dim]
        v_all = self.v_proj(x)                              # [N, hidden_dim]

        # Gather neighbor keys and values: [N, k, hidden_dim]
        flat_idx = neighbor_idx.reshape(-1)                 # [N*k]
        k_neigh = k_all[flat_idx].view(N, k, H, D)         # [N, k, H, D]
        v_neigh = v_all[flat_idx].view(N, k, H, D)         # [N, k, H, D]

        # Attention scores: [N, H, k]
        q_exp = q.unsqueeze(2)                              # [N, H, 1, D]
        k_t   = k_neigh.permute(0, 2, 3, 1)                # [N, H, D, k]
        scores = torch.matmul(q_exp, k_t).squeeze(2) * self.scale  # [N, H, k]

        # Mask padding positions
        scores = scores.masked_fill(neighbor_mask.unsqueeze(1), float('-inf'))  # [N, H, k]

        attn = torch.softmax(scores, dim=-1)
        # Replace NaN rows (nodes with zero valid neighbors) with 0
        attn = torch.nan_to_num(attn, nan=0.0)
        attn = self.attn_drop(attn)                         # [N, H, k]

        # Weighted sum of values: [N, H, D]
        v_t = v_neigh.permute(0, 2, 1, 3)                  # [N, H, k, D]
        out = torch.matmul(attn.unsqueeze(2), v_t).squeeze(2)  # [N, H, D]
        out = out.reshape(N, self.hidden_dim)

        return self.out_proj(out)


class SparseTransformerLayer(nn.Module):
    """Pre-norm transformer layer using SparseNeighborAttention."""
    def __init__(self, hidden_dim, num_heads, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.attn = SparseNeighborAttention(hidden_dim, num_heads, dropout)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, neighbor_idx, neighbor_mask):
        x = x + self.attn(self.norm1(x), neighbor_idx, neighbor_mask)
        x = x + self.ff(self.norm2(x))
        return x


class TransformerOCModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, num_heads, latent_dim, dropout=0.1,
                 dr_threshold=0.2, max_neighbors=64, attention_chunk_size=None,
                 normalize_embeddings=True, input_features='absolute', normalization=None, quality_classes=0,
                 gradient_checkpointing=False, full_precision_input=False, neighbor_mode='dr',
                 track_window=(0.1, 0.05), track_rank=(0.04, 0.005, 0.015, 0.2)):
        """
        input_features: 'absolute' (the normalized features as they are), 'local' (features.LocalFeatures, computed from
        them) or 'both' (absolute, then local; normalization is then needed for training, and comes back with the weights when loading a checkpoint).
        quality_classes: > 0 adds a head predicting how many of the T3's H hits are on its best sim track
        (H + 1 classes); 0: no head.
        """
        super().__init__()

        # Scale each embedding to unit length, i.e. onto a sphere
        self.normalize_embeddings = normalize_embeddings

        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        self.dr_threshold = dr_threshold
        self.max_neighbors = max_neighbors

        # recompute each layer in the backward pass instead of storing its activations: less memory, slower
        self.gradient_checkpointing = gradient_checkpointing
        self.input_features = input_features
        # first linear layer in 32 bits also under 16-bit autocast, which rounds absolute positions to ~1 mm
        self.full_precision_input = full_precision_input
        if input_features not in ('absolute', 'local', 'both'):
            raise ValueError(f"Unknown input_features: {input_features}")
        if neighbor_mode not in ('dr', 'track'):
            raise ValueError(f"Unknown neighbor_mode: {neighbor_mode}")
        # 'dr': the nearest T3s in (eta, phi) within dr_threshold. 'track': the closest in the track's direction and curvature
        # (see build_track_neighbor_index): window (eta, phi0) half axes, rank scales (eta, phi0, phi0 per |q/pT|, q/pT)
        self.neighbor_mode = neighbor_mode
        self.track_window_eta, self.track_window_phi = float(track_window[0]), float(track_window[1])
        self.track_rank_eta, self.track_rank_phi, self.track_rank_phi_q, self.track_rank_q = (float(r) for r in track_rank)
        self.local_features = LocalFeatures(normalization) if input_features != 'absolute' or neighbor_mode == 'track' else None
        n_inputs = 0
        if input_features != 'absolute':
            n_inputs += self.local_features.n_features
        if input_features != 'local':
            n_inputs += input_dim
        self.input_proj = nn.Linear(n_inputs, hidden_dim)

        self.transformer_layers = nn.ModuleList([
            SparseTransformerLayer(hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])

        self.latent_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.latent_dim)
        )

        self.beta_head = nn.Sequential(
            nn.Linear(self.hidden_dim, int(self.hidden_dim // 2)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(int(self.hidden_dim // 2), 1)
        )

        self.quality_head = None
        if quality_classes > 0:
            self.quality_head = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim // 2, quality_classes),
            )

        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_uniform_(self.input_proj.weight, nonlinearity='relu')
        nn.init.zeros_(self.input_proj.bias)

        with torch.no_grad():
            self.beta_head[-1].weight.mul_(0.1)
            self.beta_head[-1].bias.fill_(-3.0)

        nn.init.xavier_uniform_(self.latent_head[0].weight)
        nn.init.zeros_(self.latent_head[0].bias)
        nn.init.xavier_uniform_(self.latent_head[-1].weight)
        nn.init.zeros_(self.latent_head[-1].bias)

    @staticmethod
    def legacy_eta_phi(x_norm):
        """
        Approximate eta/phi from columns 1 and 2 of the normalized features, with the hardcoded ranges
        used before the dataset attached raw eta/phi. Only for callers that don't pass eta/phi yet
        (analysis scripts): the ranges don't match the normalization, so eta is off by a few percent.
        """
        eta = x_norm[:, 1] * (2.62 - (-2.62)) + (-2.62)
        phi = x_norm[:, 2] * (3.1416 - (-3.1416)) + (-3.1416)
        return eta, phi

    @torch.no_grad()
    def build_neighbor_index(self, eta, phi, batch):
        """
        Fully vectorized ΔR neighbor index construction — no Python loops over nodes.

        Processes nodes in chunks of `chunk_size` rows at a time to keep peak
        memory at O(N * chunk_size) instead of O(N²).

        Args:
            eta, phi: [N] raw (unnormalized) eta and phi of every node
            batch:    [N] graph index of every node

        Returns:
            neighbor_idx:  [N, k]  int64 — neighbor indices, padded with 0
            neighbor_mask: [N, k]  bool  — True = padding (ignore in attention)
        """
        device = eta.device
        N = eta.shape[0]
        k = self.max_neighbors
        eta = eta.float()
        phi = phi.float()

        neighbor_idx  = torch.zeros(N, k, dtype=torch.long, device=device)
        neighbor_mask = torch.ones (N, k, dtype=torch.bool, device=device)

        # Use same-graph offset: two nodes are in the same graph iff batch[i]==batch[j].
        # Encode as a large additive penalty so cross-graph pairs always exceed threshold.
        # We add this to dr so cross-graph pairs are never selected.
        CROSS_GRAPH_PENALTY = 1e6

        chunk_size = 2048  # rows processed at once — tune for your GPU VRAM
        for i_start in range(0, N, chunk_size):
            i_end = min(i_start + chunk_size, N)
            C = i_end - i_start  # current chunk size

            eta_chunk = eta[i_start:i_end]  # [C]
            phi_chunk = phi[i_start:i_end]  # [C]
            batch_chunk = batch[i_start:i_end]  # [C]

            # ΔR: [C, N]
            deta = eta_chunk.unsqueeze(1) - eta.unsqueeze(0)
            dphi = phi_chunk.unsqueeze(1) - phi.unsqueeze(0)
            dphi = torch.atan2(torch.sin(dphi), torch.cos(dphi))
            dr = torch.sqrt(deta ** 2 + dphi ** 2)  # [C, N]

            # Penalize cross-graph pairs so they're never picked
            cross = (batch_chunk.unsqueeze(1) != batch.unsqueeze(0))  # [C, N]
            dr = dr + cross.float() * CROSS_GRAPH_PENALTY

            # For each query node, find the k smallest dr values
            # Clamp k to N in case the graph is tiny
            actual_k = min(k, N)
            topk_dr, topk_col = torch.topk(dr, actual_k, dim=1, largest=False)  # [C, k]

            # Valid if within threshold (cross-graph pairs have dr >> threshold)
            valid = topk_dr <= self.dr_threshold  # [C, k]

            # Self-loop fallback for nodes with zero valid neighbors
            no_valid = ~valid.any(dim=1)  # [C]
            if no_valid.any():
                topk_col[no_valid, 0] = torch.arange(i_start, i_end, device=device)[no_valid]
                valid[no_valid, 0] = True

            neighbor_idx [i_start:i_end, :actual_k] = topk_col
            neighbor_mask[i_start:i_end, :actual_k] = ~valid

        return neighbor_idx, neighbor_mask

    def find_neighbors(self, x, batch, eta, phi):
        """Neighbor indices and padding mask, according to neighbor_mode, for normalized features x and raw eta, phi."""
        if self.neighbor_mode == 'track' and self.local_features is not None:
            t_eta, phi0, qinvpt = self.local_features.track_parameters(x)
            return self.build_track_neighbor_index(t_eta, phi0, qinvpt, batch)
        return self.build_neighbor_index(eta, phi, batch)

    @torch.no_grad()
    def build_track_neighbor_index(self, eta, phi0, qinvpt, batch):
        """
        Neighbors in track coordinates (scheme w2_e04_p005_pq015_q02 of analysis/neighbors/study.py): allowed are T3s of the same
        graph in the window (deta / w_eta)^2 + (dphi0 / w_phi)^2 <= 1, and the max_neighbors with the smallest
        (deta / r_eta)^2 + (dphi0 / (r_phi + r_phi_q max|q/pT|))^2 + (d(q/pT) / r_q)^2 are kept.
        Same outputs as build_neighbor_index.
        """
        N, k = eta.shape[0], self.max_neighbors
        neighbor_idx = torch.zeros(N, k, dtype=torch.long, device=eta.device)
        neighbor_mask = torch.ones(N, k, dtype=torch.bool, device=eta.device)
        actual_k = min(k, N)
        chunk_size = max(128, min(2048, 40000000 // max(N, 1)))  # rows at once: bounds the memory of the chunk x N tables
        for start in range(0, N, chunk_size):
            stop = min(start + chunk_size, N)
            deta = eta[start:stop].unsqueeze(1) - eta.unsqueeze(0)
            dphi = phi0[start:stop].unsqueeze(1) - phi0.unsqueeze(0)
            dphi = torch.atan2(torch.sin(dphi), torch.cos(dphi))
            q_row = qinvpt[start:stop].unsqueeze(1)
            q_col = qinvpt.unsqueeze(0)
            allowed = (deta / self.track_window_eta) ** 2 + (dphi / self.track_window_phi) ** 2 <= 1.0
            allowed = allowed & (batch[start:stop].unsqueeze(1) == batch.unsqueeze(0))
            phi_scale = self.track_rank_phi + self.track_rank_phi_q * torch.maximum(q_row.abs(), q_col.abs())
            dist = (deta / self.track_rank_eta) ** 2 + (dphi / phi_scale) ** 2 + ((q_row - q_col) / self.track_rank_q) ** 2
            dist = dist.masked_fill(~allowed, float('inf'))
            top_dist, top_col = torch.topk(dist, actual_k, dim=1, largest=False)
            neighbor_idx[start:stop, :actual_k] = top_col
            neighbor_mask[start:stop, :actual_k] = torch.isinf(top_dist)
        return neighbor_idx, neighbor_mask

    def encode_inputs(self, x):
        """Input features of the first linear layer, from the normalized T3 features."""
        if self.local_features is None or self.input_features == 'absolute':
            return x
        local = self.local_features(x)
        return torch.cat([x, local], dim=1) if self.input_features == 'both' else local

    def forward(self, x_raw, batch, eta=None, phi=None):
        """
        x_raw: [N, F] normalized node features. eta, phi: [N] raw eta/phi for the ΔR neighbors
        (graph.eta / graph.phi from PCDataset). Without them, falls back to legacy_eta_phi.
        """
        if eta is None or phi is None:
            eta, phi = self.legacy_eta_phi(x_raw)
        neighbor_idx, neighbor_mask = self.find_neighbors(x_raw, batch, eta, phi)

        x = self.encode_inputs(x_raw)
        if self.full_precision_input:
            with torch.autocast(x.device.type, enabled=False):
                x = self.input_proj(x.float())
        else:
            x = self.input_proj(x)

        for layer in self.transformer_layers:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(layer, x, neighbor_idx, neighbor_mask, use_reentrant=False)
            else:
                x = layer(x, neighbor_idx, neighbor_mask)

        coords_latent = self.latent_head(x)
        if self.normalize_embeddings:
            coords_latent = F.normalize(coords_latent, p=2, dim=-1)

        eps = 1e-6
        beta = self.beta_head(x).sigmoid()
        beta = torch.clamp(beta, eps, 1 - eps)

        out = {"B": beta, "H": coords_latent}
        if self.quality_head is not None:
            out["Q"] = self.quality_head(x)  # logits of the number of matched hits, (N, H + 1)
        return out
    

def good_hit_count(n_hits):
    """Number of matched hits from which a T3 counts as good: more than 75% of them, as LST's t3_simIdx (5 of 6)."""
    return int(0.75 * n_hits) + 1


def quality_score(logits):
    """Probability that a T3 is good (good_hit_count), from the quality head's logits (N, H + 1)."""
    return torch.softmax(logits.float(), dim=1)[:, good_hit_count(logits.shape[1] - 1):].sum(dim=1)


def auc(score, positive):
    """Area under the ROC curve of score for the positive T3s (ties count half); 0.5 if there are only positives or negatives."""
    n_pos, n_neg = positive.sum().item(), (~positive).sum().item()
    if n_pos == 0 or n_neg == 0:
        return torch.tensor(0.5, device=score.device)
    _, inverse, counts = torch.unique(score, return_inverse=True, return_counts=True)
    rank = (counts.cumsum(0) - counts).double() + (counts.double() + 1) / 2  # mean rank of each distinct score
    return ((rank[inverse][positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)).float()


class TransformerLightningModule(pl.LightningModule):
    def __init__(self, config, input_dim, normalization=None):
        super().__init__()
        
        hparams = {
            'input_dim': input_dim,
            # Feature normalization the model was trained with (see normalization.py), so inference can reuse it
            'normalization': normalization,
            'hidden_dim': config.get('hidden_dim', config.get('d_model', 128)),
            'num_layers': config['num_layers'],
            'num_heads': config['nhead'],
            'latent_dim': config['latent_dim'],
            'dropout': config.get('dropout', 0.1),
            'dr_threshold': config.get('dr_threshold', 0.2),
            'max_neighbors': config.get('max_neighbors', 64),
            # 'dr' or 'track', and the scales of the track neighbors (TransformerOCModel)
            'neighbor_mode': config.get('neighbor_mode', 'dr'),
            'track_window': list(config.get('track_window', (0.1, 0.05))),
            'track_rank': list(config.get('track_rank', (0.04, 0.005, 0.015, 0.2))),
            'normalize_embeddings': config['normalize_embeddings'],
            # 'absolute', 'local' (features.py) or 'both'
            'input_features': config.get('input_features', 'absolute'),
            'full_precision_input': config.get('full_precision_input', False),
            
            'learning_rate': config['learning_rate'],
            'weight_decay': config['weight_decay'],
            'scheduler_gamma': config['scheduler_gamma'],
            'scheduler_milestones': config.get('scheduler_milestones', [10]),
            
            'loss_weight_attractive': config.get('loss_weight_attractive', 1.0),
            'loss_weight_repulsive': config.get('loss_weight_repulsive', 1.0),
            'loss_weight_beta': config.get('loss_weight_beta', 1.0),
            
            'oc_q_min': config.get('oc_q_min', 0.1),
            'oc_s_B': config.get('oc_s_B', 1.0),
            'oc_repulsive_chunk_size': config.get('oc_repulsive_chunk_size', 32),

            # Put the hit fraction into the loss instead of a real/fake cut: every T3 with a hit on a sim
            # track belongs to its best sim track with fraction f = matched hits / H (from the per-hit
            # hit_{k}_simIdxs fields), and the OC loss uses f continuously. False: sim_index targets (standard OC).
            'hit_fraction_loss': config.get('hit_fraction_loss', False),
            
            # T3 quality head: predicts how many of the T3's hits are on its best sim track (cross entropy over 0..H).
            # 0: no head. Needs per-hit truth (hit_{k}_simIdxs); H = 6 hits, so quality_classes is 7.
            'quality_classes': config.get('quality_classes', 0),
            'loss_weight_quality': config.get('loss_weight_quality', 1.0),

            # Near misses: noise T3s with at least near_miss_min_fraction of their hits on one sim track are pushed away
            # from all objects with at least this charge in the repulsive potential. null: off.
            'near_miss_charge': config.get('near_miss_charge', None),
            'near_miss_min_fraction': config.get('near_miss_min_fraction', 0.5),

            'epochs': config.get('epochs', 100),
            'gradient_clip_val': config.get('gradient_clip_val', 1.0),
            'accumulate_grad_batches': config.get('accumulate_grad_batches', 1),
            'precision': config.get('precision', 32),
            
            'train_subset': config.get('train_subset', None),
            'val_subset': config.get('val_subset', None),
            
            'seed': config.get('seed', 42),
        }
        self.save_hyperparameters(hparams)
        
        self.config = config
        
        self.model = TransformerOCModel(
            input_dim=input_dim,
            hidden_dim=self.hparams.hidden_dim,
            num_layers=self.hparams.num_layers,
            num_heads=self.hparams.num_heads,
            latent_dim=self.hparams.latent_dim,
            dropout=self.hparams.dropout,
            dr_threshold=self.hparams.dr_threshold,
            max_neighbors=self.hparams.max_neighbors,
            normalize_embeddings=self.hparams.normalize_embeddings,
            input_features=self.hparams.input_features,
            normalization=normalization,
            quality_classes=self.hparams.quality_classes,
            gradient_checkpointing=config.get('gradient_checkpointing', False),
            full_precision_input=self.hparams.full_precision_input,
            neighbor_mode=self.hparams.neighbor_mode,
            track_window=self.hparams.track_window,
            track_rank=self.hparams.track_rank,
        )
        
        self.criterion = ObjectCondensation(
            q_min=self.hparams.oc_q_min,
            s_B=self.hparams.oc_s_B,
            repulsive_chunk_size=self.hparams.oc_repulsive_chunk_size,
        )

    def oc_targets(self, data):
        """Association index (N, 1) for the OC loss, -1 for noise, and hit fractions (N, 1) or None."""
        if not self.hparams.hit_fraction_loss:
            asso_idx = data.sim_index.to(self.device).to(torch.int64)
            asso_idx[asso_idx < 0] = -1
            return asso_idx.unsqueeze(-1), None
        # min_matched_hits=1: every T3 with a matched hit has a target; fraction 0 exactly for noise
        target, frac = hit_targets(hit_candidates(data).to(self.device), 1)
        return target.unsqueeze(-1), frac.unsqueeze(-1)
    
    def compute_losses(self, data):
        """
        (total loss, dict of unweighted loss terms, dict of metrics) of a batch. With a patch margin (data.in_loss), the T3s in
        the margin are context for attention only: they are in no loss term.
        """
        x, batch = data.x.to(self.device), data.batch.to(self.device)
        eta, phi = data.eta.to(self.device), data.phi.to(self.device)
        out = self.model(x, batch, eta=eta, phi=phi)
        beta, coords = out["B"].float(), out["H"].float()
        asso_idx, fractions = self.oc_targets(data)
        hit_frac = None
        if self.hparams.quality_classes > 0 or self.hparams.near_miss_charge is not None:
            cand = hit_candidates(data).to(self.device)
            hit_frac = hit_targets(cand, 1)[1]

        logits = out["Q"].float() if "Q" in out else None
        if "in_loss" in data:
            sel = data.in_loss.to(self.device)
            beta, coords, asso_idx, batch = beta[sel], coords[sel], asso_idx[sel], batch[sel]
            fractions = None if fractions is None else fractions[sel]
            hit_frac = None if hit_frac is None else hit_frac[sel]
            logits = None if logits is None else logits[sel]
        if len(beta) == 0:  # nothing in the core of the patch
            zero = out["B"].sum() * 0 + out["H"].sum() * 0 + (out["Q"].sum() * 0 if "Q" in out else 0)
            return zero, {}, {}

        floor = None
        if self.hparams.near_miss_charge is not None:
            near_miss = (asso_idx[:, 0] < 0) & (hit_frac >= self.hparams.near_miss_min_fraction - 1e-4)
            floor = near_miss.float().unsqueeze(1) * self.hparams.near_miss_charge

        # the batch indices of the kept T3s, without empty graphs (batch_to_rowsplits needs consecutive ones)
        batch = torch.unique(batch, return_inverse=True)[1]
        L_att, L_rep, L_beta, _, _ = self.criterion(
            beta=beta,
            coords=coords,
            asso_idx=asso_idx,
            row_splits=batch_to_rowsplits(batch),
            fractions=fractions,
            repulsive_charge_floor=floor,
        )
        terms = {"attractive": L_att, "repulsive": L_rep, "beta": L_beta}
        metrics = {"beta_mean": beta.mean(), "beta_std": beta.std()}
        if logits is not None:
            n_hits = self.hparams.quality_classes - 1
            n_matched = (hit_frac * n_hits).round().long()
            terms["quality"] = F.cross_entropy(logits, n_matched)
            # ranking of T3s with >= 5 of 6 matched hits above the others: 1 is perfect, 0.5 is random
            good = n_matched >= good_hit_count(n_hits)
            metrics["quality_auc"] = auc(quality_score(logits).detach(), good)
            metrics["beta_auc"] = auc(beta[:, 0].detach(), good)
        total = sum(self.hparams[f"loss_weight_{name}"] * term for name, term in terms.items())
        return total, terms, metrics

    def training_step(self, data):
        loss, terms, metrics = self.compute_losses(data)
        n = data.num_graphs
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=n, sync_dist=True)
        for name, term in terms.items():
            self.log(f'train_loss_{name}', term, on_step=True, on_epoch=True, prog_bar=False, batch_size=n, sync_dist=True)
        for name, value in metrics.items():
            self.log(f'train_{name}', value, on_step=False, on_epoch=True, prog_bar=False, batch_size=n, sync_dist=True)

        current_lr = self.optimizers().param_groups[0]['lr']
        self.log('learning_rate', current_lr, on_step=True, on_epoch=False, prog_bar=True, sync_dist=False)
        if torch.cuda.is_available():
            self.log('gpu_mem_peak_gb', torch.cuda.max_memory_allocated() / BYTES_PER_GB, on_step=True, prog_bar=True)
        return loss

    def validation_step(self, data):
        loss, terms, metrics = self.compute_losses(data)
        n = data.num_graphs
        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=n, sync_dist=True)
        for name, term in terms.items():
            self.log(f'val_loss_{name}', term, on_step=False, on_epoch=True, prog_bar=False, batch_size=n, sync_dist=True)
        for name, value in metrics.items():
            self.log(f'val_{name}', value, on_step=False, on_epoch=True, prog_bar=False, batch_size=n, sync_dist=True)
        return loss

    def on_before_optimizer_step(self, optimizer):
        total_norm = 0.0
        for p in self.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        
        self.log('grad_norm', total_norm, on_step=True, on_epoch=False, prog_bar=False)
    
    def configure_optimizers(self):
        optimizer = optim.AdamW(
            self.parameters(), 
            lr=self.hparams.learning_rate, 
            weight_decay=self.hparams.weight_decay
        )
        if self.config.get('lr_schedule', 'multistep') == 'cosine':
            # linear warm-up, then cosine decay to lr_final_fraction of learning_rate at the last step
            total, warm = self.trainer.estimated_stepping_batches, self.config.get('lr_warmup_steps', 500)
            final = self.config.get('lr_final_fraction', 0.01)

            def factor(step):
                if step < warm:
                    return (step + 1) / warm
                progress = min((step - warm) / max(total - warm, 1), 1.0)
                return final + (1 - final) * 0.5 * (1 + math.cos(math.pi * progress))
            return {'optimizer': optimizer, 'lr_scheduler': {'scheduler': LambdaLR(optimizer, factor), 'interval': 'step'}}
        scheduler = MultiStepLR(
            optimizer,
            milestones=self.hparams.scheduler_milestones,
            gamma=self.hparams.scheduler_gamma
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch',
                'frequency': 1,
                'monitor': 'val_loss',
            }
        }