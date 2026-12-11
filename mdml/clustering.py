"""
Clustering of MDs into MD clusters, each one track candidate: DBSCAN on per-MD coordinates predicted by a
network (e.g. the sim kinematics, or a learned embedding).
"""

import numpy as np
from sklearn.cluster import DBSCAN

# DBSCAN's label for MDs in no cluster (noise); also given to MDs cut as fake
NO_MDCLUSTER = -1
# A track candidate needs at least this many MDs (DBSCAN min_samples)
MIN_MDS = 3
SPEED_OF_LIGHT = 0.3  # m/ns
MAGNETIC_FIELD = 3.8  # T
M_TO_CM = 100.0
# a track from the beam line reaches radius rt at:
# phi0 - asin(HELIX_K * rt * q/pT)  # rt in cm, q/pT in GeV^-1
HELIX_K = SPEED_OF_LIGHT * MAGNETIC_FIELD / M_TO_CM / 2


def helix_phi0(
    md_phi: np.ndarray,
    md_rt: np.ndarray,
    md_qoverpt: np.ndarray,
) -> np.ndarray:
    """
    md_phi0, shape (n_md,): the phi at the beam line of the helix through each MD's position (md_phi, md_rt in cm)
    with charge over transverse momentum md_qoverpt (GeV^-1, e.g. predicted). Not wrapped into [-pi, pi]. The
    asin argument is clipped to [-1, 1]: a predicted pT too low for the helix to reach md_rt gives phi0 at the
    turning point.
    """
    return md_phi + np.arcsin(np.clip(HELIX_K * md_rt * md_qoverpt, -1, 1))


def find_mdclusters(
    md_coordinates: np.ndarray,
    md_isKept: np.ndarray,
    eps: float,
) -> np.ndarray:
    """
    md_mdclusterIdx, shape (n_md,): each MD's MD cluster index from DBSCAN(eps, min_samples=MIN_MDS) on the kept
    MDs' md_coordinates (n_md, n_coordinates), and NO_MDCLUSTER for noise and for MDs not kept.
    """
    md_mdclusterIdx = np.full(len(md_isKept), NO_MDCLUSTER)
    if not np.any(md_isKept):
        return md_mdclusterIdx
    # DBSCAN labels noise -1, which is NO_MDCLUSTER
    md_mdclusterIdx[md_isKept] = DBSCAN(
        eps=eps,
        min_samples=MIN_MDS,
    ).fit_predict(md_coordinates[md_isKept])
    return md_mdclusterIdx


def same_sim_neighbour_distance(
    md_simIdx: np.ndarray,
    md_coordinates: np.ndarray,
    n_neighbours: int,
) -> np.ndarray:
    """
    shape (n_md,): each MD's distance to its n_neighbours-th nearest MD of the same sim (md_simIdx), counting
    itself as the nearest at distance 0, as sklearn's kneighbors(n_neighbors=n_neighbours)[:, -1]; inf when its
    sim has fewer than n_neighbours MDs. Vectorized: each sim's MDs are padded to the largest sim's count, so
    memory is n_md x that count x n_coordinates.
    """
    order = np.argsort(md_simIdx, kind="stable")
    sorted_coordinates = md_coordinates[order]
    _, sim_start, sim_count = np.unique(md_simIdx[order], return_index=True, return_counts=True)
    # For each sorted MD: its sim (0 .. n_sims - 1) and its slot among that sim's MDs
    md_sim = np.repeat(np.arange(len(sim_start)), sim_count)
    md_slot = np.arange(len(order)) - sim_start[md_sim]
    # Padding is nan, so its distances are nan, then inf (never among the nearest)
    sim_coordinates = np.full((len(sim_start), max(sim_count.max(), n_neighbours), md_coordinates.shape[1]), np.nan)
    sim_coordinates[md_sim, md_slot] = sorted_coordinates
    distances = np.linalg.norm(sim_coordinates[md_sim] - sorted_coordinates[:, None, :], axis=2)
    distances[np.isnan(distances)] = np.inf
    md_distance = np.empty(len(order))
    md_distance[order] = np.partition(distances, n_neighbours - 1, axis=1)[:, n_neighbours - 1]
    return md_distance
