"""
One event's track candidates. Fields are stored as per-event arrays.

This file includes methods for building track candidates from LSTNtuple:
- LST T5s, T4s, and both together
- MDs matched to the same sim track, as a ground-truth check

MD-based ML models are responsible for building their own track candidates.
"""

from dataclasses import dataclass

import awkward as ak
import numpy as np

# The hits of the 5 base MDs; t5_hitIndices appends the hits of extension layers after them
N_T5_BASE_HITS = 10
# t5_isDupBitmask bits set when LST's T5-T5 duplicate cleaning removes a T5 (Kernels.h, rmQuintupletFromMemory):
# bit 1 from n-matching cleaning (shared hits), bit 2 from embedding cleaning. Bit 4 (cross-cleaning against
# pT5/pT3) is not included.
T5_DUPLICATE_CLEANING_BITS = 1 | 2
# t4_isDupBitmask bits set when LST removes a T4. Bits 1 and 2 are T4-T4 duplicate cleaning (Kernels.h,
# rmQuadrupletFromMemory): both compare shared hits (no embedding), between T4s within |deta|, |dphi| <= 0.1, and
# remove the lower displacedScore: bit 1 within one inner module, >= 5 of 8 hits (RemoveDupQuadrupletsAfterBuild);
# bit 2 across modules, >= 4 hits (RemoveDupQuadrupletsBeforeTC). Bits 4 and 8 are cross-cleaning against track
# candidates (TrackCandidate.h, CrossCleanT4): bit 4 against T5s and pT5s, bit 8 against pT3s. Bit 8 is not
# included: T4s cross-cleaned only by pT3s are kept.
T4_DUPLICATE_CLEANING_BITS = 1 | 2 | 4
# A T4 spans 4 layers with 2 hits each (Params_T4 in Common.h). The LSTNtuple stores no T4 hits, so every T4 track
# candidate's hits are N_T4_HITS NO_HIT slots.
N_T4_LAYERS = 4
N_T4_HITS = 8
# Pads trackcand_hitIndices where a track candidate has fewer hits than the longest; test with hit < 0
NO_HIT = -999
# Score of every ground-truth track candidate
TRUTH_SCORE = 1.0


@dataclass
class TrackCandidatesFromOneEvent:
    """
    One event's track candidates: entry i of every field belongs to track candidate i.

    trackcand_hitIndices has shape (n_trackcands, n_hits_max), padded with NO_HIT; the others (n_trackcands,).
    trackcand_simIdx is the matched sim, < 0 for none, from the track candidate's own source: LST's t5_simIdx for
    T5s, and the sim it was built from for the ground truth.
    trackcand_nLayers is the number of unique layers the track candidate spans, counted by its builder.
    """

    trackcand_hitIndices: np.ndarray
    trackcand_simIdx: np.ndarray
    trackcand_score: np.ndarray
    trackcand_pt: np.ndarray
    trackcand_eta: np.ndarray
    trackcand_phi: np.ndarray
    trackcand_nLayers: np.ndarray


def trackcands_from_t5s(
    event: ak.Record,
    drop_duplicate_cleaned: bool = True,
) -> TrackCandidatesFromOneEvent:
    """
    The event's T5s as track candidates: their base hits, sim t5_simIdx, score t5_dnnScore, and t5_pt, t5_eta,
    t5_phi, and nLayers t5_nLayers, which counts the extension layers too, though their hits are dropped.

    By default, T5s removed by LST's T5-T5 duplicate cleaning (any of T5_DUPLICATE_CLEANING_BITS set in
    t5_isDupBitmask) are dropped; T5s removed only by cross-cleaning are kept. With drop_duplicate_cleaned=False,
    every T5 is kept.

    Raises TypeError if event is not one event, and ValueError if a kept T5 has fewer than N_T5_BASE_HITS hits.
    """
    if not isinstance(event, ak.Record):
        raise TypeError(
            f"trackcands_from_t5s takes one event (an ak.Record, e.g. events[i]), got {type(event).__name__}"
        )
    is_kept = np.ones(len(event["t5_pt"]), dtype=bool)
    if drop_duplicate_cleaned:
        dup_bitmask = ak.to_numpy(event["t5_isDupBitmask"])
        is_kept = (dup_bitmask & T5_DUPLICATE_CLEANING_BITS) == 0
    hit_indices = event["t5_hitIndices"][is_kept]
    # Data-quality check: every T5 has its base hits
    n_hits = ak.num(hit_indices)
    if ak.any(n_hits < N_T5_BASE_HITS):
        raise ValueError(
            f"a T5 has fewer than N_T5_BASE_HITS={N_T5_BASE_HITS} hits: n_hits_min={ak.min(n_hits)}"
        )
    # pad_none with clip=True cuts every row to exactly N_T5_BASE_HITS (the extension hits are dropped), giving
    # a regular array; fill_none would replace padding with NO_HIT, but after the check above there is none
    base_hits = ak.pad_none(
        hit_indices,
        target=N_T5_BASE_HITS,
        clip=True,
    )
    return TrackCandidatesFromOneEvent(
        trackcand_hitIndices=ak.to_numpy(ak.fill_none(base_hits, NO_HIT)),
        trackcand_simIdx=ak.to_numpy(event["t5_simIdx"][is_kept]),
        trackcand_score=ak.to_numpy(event["t5_dnnScore"][is_kept]),
        trackcand_pt=ak.to_numpy(event["t5_pt"][is_kept]),
        trackcand_eta=ak.to_numpy(event["t5_eta"][is_kept]),
        trackcand_phi=ak.to_numpy(event["t5_phi"][is_kept]),
        trackcand_nLayers=ak.to_numpy(event["t5_nLayers"][is_kept]),
    )


def trackcands_from_t4s(
    event: ak.Record,
    drop_duplicate_cleaned: bool = True,
) -> TrackCandidatesFromOneEvent:
    """
    The event's T4s as track candidates: sim t4_simIdx, score 1 - t4_fakeScore (higher is more likely real, as
    t5_dnnScore), t4_pt, t4_eta, t4_phi, and nLayers N_T4_LAYERS. The LSTNtuple stores no T4 hits, so every hit
    is NO_HIT: the metrics don't need hits, since sims come from t4_simIdx.

    By default, T4s removed by LST's T4-T4 duplicate cleaning or cross-cleaned by T5s or pT5s (any of
    T4_DUPLICATE_CLEANING_BITS set in t4_isDupBitmask) are dropped; T4s cross-cleaned only by pT3s are kept. With
    drop_duplicate_cleaned=False, every T4 is kept.
    """
    dup_bitmask = ak.to_numpy(event["t4_isDupBitmask"])
    is_kept = np.ones(len(dup_bitmask), dtype=bool)
    if drop_duplicate_cleaned:
        is_kept = (dup_bitmask & T4_DUPLICATE_CLEANING_BITS) == 0
    n_kept = np.sum(is_kept)
    return TrackCandidatesFromOneEvent(
        trackcand_hitIndices=np.full((n_kept, N_T4_HITS), NO_HIT, dtype=int),
        trackcand_simIdx=ak.to_numpy(event["t4_simIdx"])[is_kept],
        trackcand_score=1 - ak.to_numpy(event["t4_fakeScore"])[is_kept],
        trackcand_pt=ak.to_numpy(event["t4_pt"])[is_kept],
        trackcand_eta=ak.to_numpy(event["t4_eta"])[is_kept],
        trackcand_phi=ak.to_numpy(event["t4_phi"])[is_kept],
        trackcand_nLayers=np.full(n_kept, N_T4_LAYERS, dtype=int),
    )


def trackcands_from_t5s_and_t4s(
    event: ak.Record,
    drop_duplicate_cleaned: bool = True,
) -> TrackCandidatesFromOneEvent:
    """
    LST's outer-tracker track candidates: the T5s (trackcands_from_t5s), then the T4s (trackcands_from_t4s), with
    drop_duplicate_cleaned passed to both. Hits are padded with NO_HIT to the wider of the two.
    """
    t5s = trackcands_from_t5s(
        event=event,
        drop_duplicate_cleaned=drop_duplicate_cleaned,
    )
    t4s = trackcands_from_t4s(
        event=event,
        drop_duplicate_cleaned=drop_duplicate_cleaned,
    )
    return concatenate_trackcands(trackcands=[t5s, t4s])


def concatenate_trackcands(trackcands: list[TrackCandidatesFromOneEvent]) -> TrackCandidatesFromOneEvent:
    """
    One event's track candidates from several collections, in list order. Hits are padded with NO_HIT to the
    widest collection.
    """
    n_hits_max = max(tcs.trackcand_hitIndices.shape[1] for tcs in trackcands)
    hit_indices = [
        np.pad(
            tcs.trackcand_hitIndices,
            # No rows added; columns added on the right
            ((0, 0), (0, n_hits_max - tcs.trackcand_hitIndices.shape[1])),
            constant_values=NO_HIT,
        )
        for tcs in trackcands
    ]
    cat = np.concatenate
    return TrackCandidatesFromOneEvent(
        trackcand_hitIndices=cat(hit_indices),
        trackcand_simIdx=cat([tcs.trackcand_simIdx for tcs in trackcands]),
        trackcand_score=cat([tcs.trackcand_score for tcs in trackcands]),
        trackcand_pt=cat([tcs.trackcand_pt for tcs in trackcands]),
        trackcand_eta=cat([tcs.trackcand_eta for tcs in trackcands]),
        trackcand_phi=cat([tcs.trackcand_phi for tcs in trackcands]),
        trackcand_nLayers=cat([tcs.trackcand_nLayers for tcs in trackcands]),
    )


def keep_trackcands(
    trackcands: TrackCandidatesFromOneEvent,
    is_kept: np.ndarray,
) -> TrackCandidatesFromOneEvent:
    """The track candidates with is_kept (shape (n_trackcands,)) True, in the same order."""
    return TrackCandidatesFromOneEvent(
        trackcand_hitIndices=trackcands.trackcand_hitIndices[is_kept],
        trackcand_simIdx=trackcands.trackcand_simIdx[is_kept],
        trackcand_score=trackcands.trackcand_score[is_kept],
        trackcand_pt=trackcands.trackcand_pt[is_kept],
        trackcand_eta=trackcands.trackcand_eta[is_kept],
        trackcand_phi=trackcands.trackcand_phi[is_kept],
        trackcand_nLayers=trackcands.trackcand_nLayers[is_kept],
    )


def trackcands_from_mds_matched_to_sim(
    event: ak.Record,
    min_layers: int = 0,
) -> TrackCandidatesFromOneEvent:
    """
    Ground truth: one track candidate per stored sim, made of the hits of the OT MDs matched to the sim
    (md_simIdx: both hits from that sim). MDs with hits from different sims are left out, though a model could
    recover them at a matching fraction below 1. pT, eta and phi are the sim's; score TRUTH_SCORE.

    Sims with no such MD, or whose MDs span fewer than min_layers unique layers (md_layer), get no track
    candidate. Track candidates are in increasing sim index; hits are sorted and padded with NO_HIT. nLayers is
    the number of unique layers of the sim's MDs.
    """
    n_sims = len(event["sim_pt"])
    is_ot = ~ak.to_numpy(event["md_isPLS"])
    md_simIdx = ak.to_numpy(event["md_simIdx"])[is_ot].tolist()
    md_layer = ak.to_numpy(event["md_layer"])[is_ot].tolist()
    md_anchor_hitIdx = ak.to_numpy(event["md_anchor_hitIdx"])[is_ot].tolist()
    md_other_hitIdx = ak.to_numpy(event["md_other_hitIdx"])[is_ot].tolist()
    hits_of_sim = {}
    layers_of_sim = {}
    for sim, layer, anchor_hit, other_hit in zip(
        md_simIdx,
        md_layer,
        md_anchor_hitIdx,
        md_other_hitIdx,
    ):
        # Matched to no sim (< 0), or to a pileup sim (no sim_* entries)
        if sim < 0 or sim >= n_sims:
            continue
        if sim not in hits_of_sim:
            hits_of_sim[sim] = set()
            layers_of_sim[sim] = set()
        hits_of_sim[sim].update([anchor_hit, other_hit])
        layers_of_sim[sim].add(layer)
    kept_sims = [
        sim for sim in sorted(hits_of_sim) if len(layers_of_sim[sim]) >= min_layers
    ]
    kept_hits = [sorted(hits_of_sim[sim]) for sim in kept_sims]
    # default=0: an event with no track candidates gives shape (0, 0)
    n_hits_max = max([len(hits) for hits in kept_hits], default=0)
    hit_indices = np.full((len(kept_hits), n_hits_max), NO_HIT, dtype=int)
    for i_trackcand, hits in enumerate(kept_hits):
        hit_indices[i_trackcand, : len(hits)] = hits
    kept_sims = np.array(kept_sims, dtype=int)
    return TrackCandidatesFromOneEvent(
        trackcand_hitIndices=hit_indices,
        trackcand_simIdx=kept_sims,
        trackcand_score=np.full(len(kept_sims), TRUTH_SCORE),
        trackcand_pt=ak.to_numpy(event["sim_pt"])[kept_sims],
        trackcand_eta=ak.to_numpy(event["sim_eta"])[kept_sims],
        trackcand_phi=ak.to_numpy(event["sim_phi"])[kept_sims],
        trackcand_nLayers=np.array(
            [len(layers_of_sim[sim]) for sim in kept_sims],
            dtype=int,
        ),
    )
