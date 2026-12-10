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
