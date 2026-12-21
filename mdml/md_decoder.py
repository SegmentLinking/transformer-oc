"""
MDDecoder: a learned decoder from MDTransformerNet's per-MD outputs to track candidates.
"""
import torch
from torch import nn
from dataclasses import dataclass

from mdml.clustering import HELIX_K, MIN_MDS
from mdml.md_transformer import FEATURE_SCALES, N_LAYERS, wrap_phi
from mdml.md_transformer import MDTransformerModule, PatchBatch

# (q/pT [1/GeV], eta, phi0 [rad])
HELIX_SCALES = (0.080, 0.070, 0.0236)
HELIX_IS_PHI0 = (False, False, True)

# Starting values of learned helix term
HELIX_STARTING_OFFSET = 1.0
HELIX_STARTING_RAW_SCALE = -2.25

# Number of helix parameters: q/pT, eta, phi0
HELIX_N = len(HELIX_SCALES)


@dataclass
class MDDecoderInputs:
    md_features: torch.Tensor  # (patches, MDs, hidden + 7)
    md_helix: torch.Tensor  # (patches, MDs, len(HELIX_SCALES))
    md_isValid: torch.Tensor  # real MD, not padding
    md_isMargin: torch.Tensor
    md_simIdx: torch.Tensor
    md_pos: torch.Tensor  # (patches, MDs, 2): (deta, dphi) to patch centre (Patch.md_pos)
    md_simIsFake: torch.Tensor  # no sim, or sim pT < pt_min (Patch.md_simIsFake)
    md_idxInPatch: torch.Tensor  # position of each MD in its patch
    starting_mdIdx: torch.Tensor  # (patches, track proposals)
    trackprop_isValid: torch.Tensor

    @classmethod
    def from_encoder(
        cls,
        encoder: MDTransformerModule,
        batch: PatchBatch,
        fake_cut: float,
        starting_fake_cut: float,
    ) -> "MDDecoderInputs":
        """
        The encoder on batch; each patch keeps its MDs with p(fake) < fake_cut, and those not in the margin with
        p(fake) < starting_fake_cut start track proposals (is_starting_md)
        """
        md_hidden = encoder.hidden_states(batch=batch)
        md_predIsFakeLogit, md_predKinematics, _, _ = (
            encoder.head_outputs(hidden=md_hidden)
        )
        md_predProbFake = torch.sigmoid(md_predIsFakeLogit)
        md_idxInPatch, md_isValid = packed_indices(
            is_selected=batch.md_isValid & (md_predProbFake < fake_cut),
        )
        patch_idx = torch.arange(
            md_idxInPatch.shape[0],
            device=md_idxInPatch.device,
        )[:, None]

        def packed(tensor: torch.Tensor) -> torch.Tensor:
            return tensor[patch_idx, md_idxInPatch]

        md_helix_all = md_helix(
            md_inputs=batch.md_inputs,
            md_predKinematics=md_predKinematics,
        )
        md_features = decoder_md_features(
            md_hidden=md_hidden,
            md_predIsFakeLogit=md_predIsFakeLogit,
            md_predKinematics=md_predKinematics,
            md_helix=md_helix_all,
        )
        md_isMargin = packed(batch.md_isMargin)
        starting_mdIdx, trackprop_isValid = packed_indices(
            is_selected=is_starting_md(
                md_isValid=md_isValid,
                md_isMargin=md_isMargin,
                md_predProbFake=packed(md_predProbFake),
                starting_fake_cut=starting_fake_cut,
            ),
        )
        return cls(
            md_features=packed(md_features),
            md_helix=packed(md_helix_all),
            md_isValid=md_isValid,
            md_isMargin=md_isMargin,
            md_pos=packed(batch.md_pos),
            md_simIdx=torch.where(md_isValid, packed(batch.md_simIdx), -1),
            md_simIsFake=packed(batch.md_simIsFake),
            md_idxInPatch=md_idxInPatch,
            starting_mdIdx=starting_mdIdx,
            trackprop_isValid=trackprop_isValid,
        )


@dataclass
class MDDecoderPatchTargets:
    """The sim tracks one patch should find, and their MDs"""

    sim_mdIsMember: torch.Tensor  # (sim tracks, MDs) float: 1 for the MDs of the sim track
    sim_idx: torch.Tensor  # (sim tracks,) index of the sim track in the event


def patch_targets(
    md_simIdx: torch.Tensor,
    md_isReal: torch.Tensor,
    md_pos: torch.Tensor,
    patch_eta: float,
    patch_phi: float,
) -> MDDecoderPatchTargets:
    """
    The sim tracks of one patch's MDs (MDs,) with at least MIN_MDS real MDs, owned by the patch: their median
    (deta, dphi) is not in the margin
    """
    sims, counts = torch.unique(md_simIdx[md_isReal], return_counts=True)
    sim_mdIsMember, sim_idx = [], []
    for sim in sims[counts >= MIN_MDS].tolist():
        md_isSim = md_isReal & (md_simIdx == sim)
        median = md_pos[md_isSim].median(dim=0).values
        if median[0].abs() <= patch_eta and median[1].abs() <= patch_phi:
            sim_mdIsMember.append(md_isSim)
            sim_idx.append(sim)
    if not sim_idx:
        return MDDecoderPatchTargets(
            sim_mdIsMember=torch.zeros((0, len(md_simIdx)), device=md_simIdx.device),
            sim_idx=torch.zeros(0, dtype=torch.long, device=md_simIdx.device),
        )
    return MDDecoderPatchTargets(
        sim_mdIsMember=torch.stack(sim_mdIsMember).float(),
        sim_idx=torch.tensor(sim_idx, device=md_simIdx.device),
    )


def pair_costs(
    trackprop_classLogit: torch.Tensor,
    trackprop_membershipLogit: torch.Tensor,
    sim_mdIsMember: torch.Tensor,
    class_weight: float,
    membership_weight: float,
    dice_weight: float,
) -> torch.Tensor:
    """
    Matching cost (track proposals, sim tracks) of one patch, from class logits (track proposals,), membership
    logits (track proposals, MDs) and the sim tracks' MDs (sim tracks, MDs):
    -class + membership BCE + dice
    """
    logits = trackprop_membershipLogit
    n_md = logits.shape[1]
    raise NotImplementedError("pair_costs function is not implemented yet")



class MDDecoder(nn.Module):
    """
    One track proposal per starting MD.
    The track proposals are refined by DecoderLayers into a class score and p_AB at every stage.

    n_md_features: the number of features per encoded MD
    dim: the dimensionality of a latent space for MD vectors and track proposals
    """

    def __init__(
        self,
        n_md_features: int,
        dim: int,
        n_layers: int,
        n_heads: int,
    ) -> None:
        super().__init__()
        self.md_network = nn.Sequential(
            nn.Linear(in_features=n_md_features, out_features=dim),
            nn.GELU(),
            nn.Linear(in_features=dim, out_features=dim),
        )
        self.starting_projection = nn.Linear(in_features=dim, out_features=dim)
        self.norm_output = nn.LayerNorm(dim)
        self.class_head = nn.Linear(in_features=dim, out_features=1)
        self.membership_head = nn.Sequential(
            nn.Linear(in_features=dim, out_features=dim),
            nn.GELU(),
            nn.Linear(in_features=dim, out_features=dim),
        )
        self.md_membership_projection = nn.Linear(in_features=dim, out_features=dim)
        n_stages = n_layers + 1
        self.helix_offset = nn.Parameter(
            torch.full(size=(n_stages,), fill_value=HELIX_STARTING_OFFSET)
        )
        self.helix_raw_scale = nn.Parameter(
            torch.full(size=(n_stages,), fill_value=HELIX_STARTING_RAW_SCALE)
        )
        self.layers = nn.ModuleList(
            DecoderLayer(dim=dim, n_heads=n_heads) for _ in range(n_layers)
        )
        self.helix_updates = nn.ModuleList(
            nn.Linear(in_features=dim, out_features=HELIX_N) for _ in range(n_layers)
        )
        for helix_update in self.helix_updates:
            nn.init.zeros_(helix_update.weight)
            nn.init.zeros_(helix_update.bias)

    def forward(
        self,
        md_features: torch.Tensor,
        md_isValid: torch.Tensor,
        md_helix: torch.Tensor,
        starting_mdIdx: torch.Tensor,
        trackprop_isValid: torch.Tensor,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """
        (class logits, membership logits) at every stage, i.e.
        before the first layer and after each layer
        """
        md_vectors, trackprops = self.first_vectors(
            md_features=md_features,
            starting_mdIdx=starting_mdIdx,
        )
        md_membership_vectors = self.md_membership_projection(md_vectors)
        patch_idx = torch.arange(md_vectors.shape[0], device=md_vectors.device)[:, None]
        trackprop_helix = md_helix[patch_idx, starting_mdIdx]
        outputs = [
            self.stage_outputs(
                stage=0,
                trackprops=trackprops,
                trackprop_helix=trackprop_helix,
                md_membership_vectors=md_membership_vectors,
                md_isValid=md_isValid,
                md_helix=md_helix,
            )
        ]
        for stage, (layer, helix_update) in enumerate(zip(
            self.layers,
            self.helix_updates,
        ), start=1):
            blocked = md_attention_blocked(
                previous_logits=outputs[-1][1],
                md_isValid=md_isValid
            )
            trackprops = layer(
                trackprops=trackprops,
                trackprop_isValid=trackprop_isValid,
                md_vectors=md_vectors,
                blocked=blocked,
            )
            trackprop_helix = trackprop_helix + helix_update(
                trackprops
            ) * md_helix.new_tensor(HELIX_SCALES)
            outputs.append(
                self.stage_outputs(
                    stage=stage,
                    trackprops=trackprops,
                    trackprop_helix=trackprop_helix,
                    md_membership_vectors=md_membership_vectors,
                    md_isValid=md_isValid,
                    md_helix=md_helix,
                )
            )
        return outputs

    def first_vectors(
        self,
        md_features: torch.Tensor,
        starting_mdIdx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        md_vectors (patches, MDs, dim) and the first track proposals (patches, track proposals, dim)
        """
        md_vectors = self.md_network(md_features)
        patch_idx = torch.arange(md_vectors.shape[0], device=md_vectors.device)[:, None]
        return md_vectors, self.starting_projection(md_vectors[patch_idx, starting_mdIdx])

    def stage_outputs(
        self,
        stage: int,
        trackprops: torch.Tensor,
        trackprop_helix: torch.Tensor,
        md_membership_vectors: torch.Tensor,
        md_isValid: torch.Tensor,
        md_helix: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Class logits: (patches, track proposals)
        Membership logits: (patches, track proposals, MDs)
        """
        normed = self.norm_output(trackprops)
        class_logits = self.class_head(normed)[..., 0]
        logits = membership_logits(self.membership_head(normed), md_membership_vectors)
        logits = logits + helix_distance_term(
            trackprop_helix=trackprop_helix,
            md_helix=md_helix,
            offset=self.helix_offset[stage],
            scale=nn.functional.softplus(self.helix_raw_scale[stage]),
        )
        return class_logits, logits.masked_fill(~md_isValid[:, None, :], -1e4)


    


class DecoderLayer(nn.Module):

    def __init__(self, dim: int, n_heads: int) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.norm_md_attention = nn.LayerNorm(dim)
        self.norm_proposal_attention = nn.LayerNorm(dim)
        self.norm_feed_forward = nn.LayerNorm(dim)
        self.md_attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=n_heads,
            batch_first=True,
        )
        self.proposal_attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=n_heads,
            batch_first=True,
        )
        self.feed_forward = nn.Sequential(
            nn.Linear(in_features=dim, out_features=dim * 4),
            nn.GELU(),
            nn.Linear(in_features=dim * 4, out_features=dim),
        )

    def forward(
        self,
        trackprops: torch.Tensor,
        trackprop_isValid: torch.Tensor,
        md_vectors: torch.Tensor,
        blocked: torch.Tensor,
    ) -> torch.Tensor:
        normed = self.norm_md_attention(trackprops)
        trackprops = trackprops + self.md_attention(
            normed,
            md_vectors,
            md_vectors,
            need_weights=False,
            attn_mask=blocked.repeat_interleave(self.n_heads, dim=0),
        )[0]
        normed = self.norm_proposal_attention(trackprops)
        trackprops = trackprops + self.proposal_attention(
            normed,
            normed,
            normed,
            need_weights=False,
            key_padding_mask=~trackprop_isValid,
        )[0]
        return trackprops + self.feed_forward(self.norm_feed_forward(
            trackprops
        ))


def is_starting_md(
    md_isValid: torch.Tensor,
    md_isMargin: torch.Tensor,
    md_predProbFake: torch.Tensor,
    starting_fake_cut: float,
) -> torch.Tensor:
    """ True for 'starting MDs', each of which starts a track proposal """
    return md_isValid & ~md_isMargin & (md_predProbFake < starting_fake_cut)


def unscaled_input(md_inputs: torch.Tensor, feature: str) -> torch.Tensor:
    """One feature of FEATURE_SCALES from the network inputs, in its physical units."""
    return (
        md_inputs[..., N_LAYERS + list(FEATURE_SCALES).index(feature)]
        * FEATURE_SCALES[feature]
    )


def md_helix(md_inputs: torch.Tensor, md_predKinematics: torch.Tensor) -> torch.Tensor:
    """
    (q/pT [1/GeV], eta, phi0 [rad]) of every MD (..., 3):
    predicted q/pT and eta, phi0 of the helix through the MD
    """
    md_rt = unscaled_input(md_inputs=md_inputs, feature="rt")
    md_phi = torch.atan2(
        unscaled_input(md_inputs=md_inputs, feature="sinphi"),
        unscaled_input(md_inputs=md_inputs, feature="cosphi"),
    )
    md_qoverpt = md_predKinematics[..., 0]
    md_eta = md_predKinematics[..., 1]
    md_phi0 = md_phi + torch.asin(torch.clamp(HELIX_K * md_rt * md_qoverpt, min=-1, max=1))
    return torch.stack([md_qoverpt, md_eta, md_phi0], dim=-1)


def decoder_md_features(
    md_hidden: torch.Tensor,
    md_predIsFakeLogit: torch.Tensor,
    md_predKinematics: torch.Tensor,
    md_helix: torch.Tensor,
) -> torch.Tensor:
    """
    Decoder input per MD (..., hidden + 7): hidden state, fake logit, kinematics, cos phi0, sin phi0
    """
    md_phi0 = md_helix[..., 2]
    return torch.cat(
        [
            md_hidden,
            md_predIsFakeLogit[..., None],
            md_predKinematics,
            torch.cos(md_phi0)[..., None],
            torch.sin(md_phi0)[..., None],
        ], 
        dim=-1,
    )

def packed_indices(is_selected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    For each row of is_selected (patches, n): the indices of its True entries, in order, padded with 0 to the
    longest row (patches, n_selected_max), and which of them are real
    """
    n_selected = is_selected.sum(dim=1)
    n_max = max(int(n_selected.max()), 1)
    order = torch.argsort((~is_selected).to(torch.int8), dim=1, stable=True)[:, :n_max]
    isValid = torch.arange(n_max, device=is_selected.device)[None, :] < n_selected[:, None]
    return torch.where(isValid, order, 0), isValid    


def membership_logits(
    trackprops: torch.Tensor,
    md_vectors: torch.Tensor,
) -> torch.Tensor:
    """ Logit of p_AB, the probability of MD A belonging to track proposal B """
    return (
        trackprops @ md_vectors.transpose(1, 2)
        / (trackprops.shape[-1] ** 0.5)
    )


def helix_distance_term(
    trackprop_helix: torch.Tensor,
    md_helix: torch.Tensor,
    offset: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """offset - scale * d^2 / 2 for each (track proposal, MD) pair, d their distance in scaled helix coordinates."""
    diff = trackprop_helix[:, :, None, :] - md_helix[:, None, :, :]
    diff = torch.where(diff.new_tensor(HELIX_IS_PHI0, dtype=torch.bool), wrap_phi(diff), diff)
    distance2 = (diff / diff.new_tensor(HELIX_SCALES)).pow(2).sum(-1)
    return offset - scale * distance2 / 2


def md_attention_blocked(
    previous_logits: torch.Tensor,
    md_isValid: torch.Tensor,
) -> torch.Tensor:
    blocked = (previous_logits < 0) | ~md_isValid[:, None, :]
    claims_none = blocked.all(dim=-1, keepdim=True)
    return torch.where(claims_none, ~md_isValid[:, None, :], blocked)

