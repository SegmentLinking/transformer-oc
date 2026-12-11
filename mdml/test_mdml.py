"""
Tests for mdml, one section per module, bottom-up.

From the repo root:
apptainer exec /ceph/users/atuna/ml-tracking.sif python3 -m pytest mdml/test_mdml.py
"""

import math
import os

import numpy as np
import torch

from sklearn.neighbors import NearestNeighbors

from mdml.clustering import (
    HELIX_K,
    NO_MDCLUSTER,
    find_mdclusters,
    helix_phi0,
    same_sim_neighbour_distance,
)
from mdml.data import (
    MD_FEATURES,
    SIM_FEATURES,
    MDsFromOneEvent,
    event_paths,
)
from mdml.trackcands import trackcands_from_mdclusters

# data.py


def test_mds_from_one_event_load(tmp_path):
    # Two MDs, as md_processing.py writes them
    path = os.path.join(tmp_path, "a.root.entry_0.pt")
    torch.save(
        {
            "md_features": torch.zeros(2, len(MD_FEATURES)),
            "md_simIdx": torch.tensor([4, -999]),
            "md_simFeatures": torch.zeros(2, len(SIM_FEATURES)),
            "md_hitIdx": torch.tensor([[10, 11], [12, 13]]),
            "md_inner_simIdxs": torch.tensor([[4], [-999]], dtype=torch.int32),
            "md_outer_simIdxs": torch.tensor([[4], [7]], dtype=torch.int32),
            "lstntuple_file": "a.root",
            "lstntuple_entry": 0,
        },
        path,
    )
    event = MDsFromOneEvent.load(path=path)
    assert event.md_simIdx.tolist() == [4, -999]
    assert event.md_hitIdx.tolist() == [[10, 11], [12, 13]]
    assert event.md_inner_simIdxs.tolist() == [[4], [-999]]
    assert event.md_outer_simIdxs.tolist() == [[4], [7]]
    assert event.md_features.shape == (2, len(MD_FEATURES))
    assert event.lstntuple_file == "a.root"
    assert event.lstntuple_entry == 0


def test_event_paths(tmp_path):
    # Sorted by LSTNtuple name, then by entry as a number (2 before 10); non-.pt files are left out
    for name in [
        "b.root.entry_10.pt",
        "b.root.entry_2.pt",
        "a.root.entry_0.pt",
        "notes.txt",
    ]:
        open(os.path.join(tmp_path, name), "w").close()
    paths = event_paths(pt_dir=str(tmp_path))
    assert [os.path.basename(path) for path in paths] == [
        "a.root.entry_0.pt",
        "b.root.entry_2.pt",
        "b.root.entry_10.pt",
    ]


# Shared by the tests below


UNMATCHED = -999


def make_mds(
    md_simIdx: list[int],
    sim_rows: list[dict[str, float]],
) -> MDsFromOneEvent:
    """MDs with zero features except layer 1, and the given sim features (others 0)."""
    n_md = len(md_simIdx)
    md_features = torch.zeros(n_md, len(MD_FEATURES))
    md_features[:, MD_FEATURES.index("layer")] = 1
    md_simFeatures = torch.zeros(n_md, len(SIM_FEATURES))
    for i_md, row in enumerate(sim_rows):
        for name, value in row.items():
            md_simFeatures[i_md, SIM_FEATURES.index(name)] = value
    return MDsFromOneEvent(
        md_features=md_features,
        md_simIdx=torch.tensor(md_simIdx),
        md_simFeatures=md_simFeatures,
        md_hitIdx=torch.zeros(n_md, 2, dtype=torch.int64),
        md_inner_simIdxs=torch.full((n_md, 1), UNMATCHED, dtype=torch.int32),
        md_outer_simIdxs=torch.full((n_md, 1), UNMATCHED, dtype=torch.int32),
        lstntuple_file="a.root",
        lstntuple_entry=0,
    )


# clustering.py


def test_find_mdclusters():
    # MDs 0-2 close together, MDs 3-5 close together elsewhere, MD 6 alone (noise), MD 7 next to MD 0 but not kept
    md_predKinematics = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.01, 0.0, 0.0, 0.0],
            [0.0, 0.01, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [1.01, 1.0, 0.0, 0.0],
            [1.0, 1.01, 0.0, 0.0],
            [5.0, 5.0, 0.0, 0.0],
            [0.0, 0.0, 0.01, 0.0],
        ]
    )
    md_isKept = np.array([True] * 7 + [False])
    md_mdclusterIdx = find_mdclusters(
        md_coordinates=md_predKinematics,
        md_isKept=md_isKept,
        eps=0.1,
    )
    assert md_mdclusterIdx.tolist() == [0, 0, 0, 1, 1, 1, NO_MDCLUSTER, NO_MDCLUSTER]


def test_helix_phi0():
    # MDs 0-2: one helix (phi0 = 0.3, q/pT = 0.5 GeV^-1) at three radii. MD 3: q/pT = 0 (straight line).
    # MD 4: pT too low to reach rt = 100 cm (asin argument 1.14), clipped to the turning point.
    phi0 = 0.3
    md_rt = np.array([30.0, 60.0, 100.0, 50.0, 100.0])
    md_qoverpt = np.array([0.5, 0.5, 0.5, 0.0, 2.0])
    md_phi = phi0 - np.arcsin(np.clip(HELIX_K * md_rt * md_qoverpt, -1, 1))
    md_phi0 = helix_phi0(
        md_phi=md_phi,
        md_rt=md_rt,
        md_qoverpt=md_qoverpt,
    )
    assert np.allclose(md_phi0, phi0)
    assert md_phi0[3] == md_phi[3]
    assert md_phi0[4] == md_phi[4] + math.pi / 2


def test_same_sim_neighbour_distance():
    # Sim 4: MDs at x = 0, 1, 3, interleaved with sim 2's MDs; sim 2: x = 10, 10.5; sim 7: one MD
    md_simIdx = np.array([4, 2, 4, 7, 2, 4])
    md_coordinates = np.array([[0.0], [10.0], [1.0], [20.0], [10.5], [3.0]])
    md_distance = same_sim_neighbour_distance(
        md_simIdx=md_simIdx,
        md_coordinates=md_coordinates,
        n_neighbours=2,
    )
    # Nearest other MD of the same sim; sim 7 has no other
    assert md_distance.tolist() == [1.0, 0.5, 1.0, np.inf, 0.5, 2.0]
    # The 3rd nearest, counting itself: only sim 4 has 3 MDs
    md_distance = same_sim_neighbour_distance(
        md_simIdx=md_simIdx,
        md_coordinates=md_coordinates,
        n_neighbours=3,
    )
    assert md_distance.tolist() == [3.0, np.inf, 2.0, np.inf, np.inf, 3.0]


def test_same_sim_neighbour_distance_matches_sklearn():
    rng = np.random.default_rng(seed=1)
    md_simIdx = rng.integers(0, 30, size=300)
    md_coordinates = rng.normal(size=(300, 4))
    md_distance = same_sim_neighbour_distance(
        md_simIdx=md_simIdx,
        md_coordinates=md_coordinates,
        n_neighbours=3,
    )
    for sim in np.unique(md_simIdx):
        is_sim = md_simIdx == sim
        dist, _ = NearestNeighbors(n_neighbors=3).fit(md_coordinates[is_sim]).kneighbors(md_coordinates[is_sim])
        assert np.allclose(md_distance[is_sim], dist[:, 2])


# trackcands.py


def test_trackcands_from_mdclusters():
    # MD cluster 0, MDs 0-2: unique hits 10-14, hit 11 shared by MDs 0 and 1. Hits 10-13 have sim 7 (hit 13 also
    # sim 9), hit 14 sim 8: 4 of 5 hits is 80% > 75%, so sim 7.
    # MD cluster 1, MDs 3-5: hits 20-25, each of a different sim, so unmatched. MD 6 is in no MD cluster.
    # MD cluster 0 spans layers 1 and 2 (MDs 1 and 2 share layer 2); MD cluster 1 spans layers 3-5.
    mds = make_mds(md_simIdx=[UNMATCHED] * 7, sim_rows=[])
    mds.md_features[:, MD_FEATURES.index("layer")] = torch.tensor([1, 2, 2, 3, 4, 5, 6])
    mds.md_hitIdx = torch.tensor(
        [[10, 11], [11, 12], [13, 14], [20, 21], [22, 23], [24, 25], [30, 31]]
    )
    pad = UNMATCHED
    mds.md_inner_simIdxs = torch.tensor(
        [[7, pad], [7, pad], [7, 9], [1, pad], [3, pad], [5, pad], [7, pad]],
        dtype=torch.int32,
    )
    mds.md_outer_simIdxs = torch.tensor(
        [[7, pad], [7, pad], [8, pad], [2, pad], [4, pad], [6, pad], [7, pad]],
        dtype=torch.int32,
    )
    trackcands = trackcands_from_mdclusters(
        mds=mds,
        md_mdclusterIdx=np.array([0, 0, 0, 1, 1, 1, NO_MDCLUSTER]),
        md_predProbFake=np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 0.9]),
        md_predKinematics=np.array(
            [[0.5, 1.0, 0.0, 1.0]] * 3 + [[-0.25, -1.0, 1.0, 0.0]] * 3 + [[0.0] * 4]
        ),
    )
    assert trackcands.trackcand_hitIndices.tolist() == [
        [10, 11, 12, 13, 14, -999],
        [20, 21, 22, 23, 24, 25],
    ]
    assert trackcands.trackcand_simIdx.tolist() == [7, UNMATCHED]
    # Mean of 1 - p(fake); pT = 1 / |q/pT|; phi = atan2(sin phi, cos phi)
    assert np.allclose(trackcands.trackcand_score, [0.8, 1.0])
    assert np.allclose(trackcands.trackcand_pt, [2.0, 4.0])
    assert np.allclose(trackcands.trackcand_eta, [1.0, -1.0])
    assert np.allclose(trackcands.trackcand_phi, [math.pi / 2, 0.0])
    assert trackcands.trackcand_nLayers.tolist() == [2, 3]
