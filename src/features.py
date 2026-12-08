"""
Local input features for the transformer (input_features: local), computed from the normalized T3 features inside the model.

The absolute inputs give every MD's x, y, z and phi, min-max scaled over the whole detector. With 16-bit mixed precision the
first linear layer sees them in steps of about 1 mm and 3 mrad, and the bending of a track is a small difference of them.
Here instead:
  - positions are r and z, and differences within the T3 (in 32-bit, before anything is rounded)
  - phi and eta enter as sin/cos at several frequencies: no wrap at +-pi, precise at the highest frequency, and no patch
    center is needed, so whole-event inference is unchanged
  - the T3's track parameters (phi0, eta, z0, q/pT) and the layer of each MD are added
The model keeps taking the normalized 40 features, so the dataset, the analysis code and LST don't change.
"""
import math

import torch
import torch.nn as nn

from constants import FEATURE_NAMES, LOG_FEATURES, LS_VARS, N_T3_LSS, N_T3_MDS
from normalization import LOG_EPSILON

N_LAYERS = 11  # LST outer-tracker layers: 1-6 barrel, 7-11 endcap
# Boundaries between the layers, in the gaps between them (all train MDs checked: the layers don't overlap)
BARREL_R_EDGES = [31.0, 45.0, 61.0, 77.0, 97.0]  # cm, between barrel layers 1-6
ENDCAP_Z_EDGES = [143.0, 170.0, 203.0, 243.0]  # cm, |z| between endcap layers 7-11
BARREL_Z_MAX = 124.0  # cm: |z| of the MD anchor below this in the barrel
PHI_HARMONICS = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
ETA_HARMONICS = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]  # times 2 pi / 6

# scales that make the features of order 1
R_SCALE, Z_SCALE = 110.0, 270.0  # cm
DR_SCALE, DZ_SCALE = 30.0, 60.0  # cm, between MDs of the T3
PAIR_SCALE = 5.0  # cm, between the two hits of an MD
DPHI_SCALE = 0.1  # between MDs of the T3
PAIR_DPHI_SCALE = 0.01  # between the two hits of an MD
LS_SCALE, DPHICHANGE_SCALE = 0.2, 0.1
Z0_SCALE, Z0_MAX, ETA_SCALE, ETA_MAX, QINVPT_MAX = 15.0, 60.0, 2.5, 4.0, 3.0


def wrap(dphi: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(dphi), torch.cos(dphi))


def layers_from_edges(r: torch.Tensor, z: torch.Tensor, barrel_r: torch.Tensor, endcap_z: torch.Tensor, barrel_z_max: float) -> torch.Tensor:
    abs_z = z.abs()
    barrel = torch.bucketize(r, barrel_r)
    endcap = 6 + torch.bucketize(abs_z, endcap_z)
    return torch.where(abs_z < barrel_z_max, barrel, endcap)


def md_layers(r: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Layer 0-10 (LST layer - 1) of MDs from the r and z of their anchor hit."""
    return layers_from_edges(r, z, torch.tensor(BARREL_R_EDGES), torch.tensor(ENDCAP_Z_EDGES), BARREL_Z_MAX)


def harmonics(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """(N, 2 len(freqs)): sin and cos of x times each frequency."""
    arg = x.unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(arg), torch.cos(arg)], dim=1)


class LocalFeatures(nn.Module):
    """Normalized T3 features (N, 40) -> local features (N, n_features). The normalization is saved with the weights."""

    def __init__(self, normalization=None):
        super().__init__()
        n = len(FEATURE_NAMES)
        low = torch.zeros(n) if normalization is None else torch.tensor(normalization["min"], dtype=torch.float32)
        high = torch.ones(n) if normalization is None else torch.tensor(normalization["max"], dtype=torch.float32)
        if normalization is not None and normalization["log"] != LOG_FEATURES:
            raise ValueError(f"Expected log features {LOG_FEATURES}, the normalization has {normalization['log']}")
        self.register_buffer("feature_min", low)
        self.register_buffer("feature_max", high)
        self.register_buffer("phi_freqs", torch.tensor(PHI_HARMONICS))
        self.register_buffer("eta_freqs", torch.tensor(ETA_HARMONICS) * 2 * math.pi / 6)
        # constants as attributes and buffers, which TorchScript (export/export_torchscript.py) can see
        self.register_buffer("barrel_r_edges", torch.tensor(BARREL_R_EDGES), persistent=False)
        self.register_buffer("endcap_z_edges", torch.tensor(ENDCAP_Z_EDGES), persistent=False)
        self.barrel_z_max: float = BARREL_Z_MAX
        self.log_epsilon: float = LOG_EPSILON
        self.n_layers: int = N_LAYERS
        self.half_pi: float = math.pi / 2
        for name in ("R_SCALE", "Z_SCALE", "DR_SCALE", "DZ_SCALE", "PAIR_SCALE", "DPHI_SCALE", "PAIR_DPHI_SCALE", "LS_SCALE",
                     "DPHICHANGE_SCALE", "Z0_SCALE", "Z0_MAX", "ETA_SCALE", "ETA_MAX", "QINVPT_MAX"):
            setattr(self, name.lower(), float(globals()[name]))
        self.col_pt: int = FEATURE_NAMES.index("t3_pt")
        self.col_eta: int = FEATURE_NAMES.index("t3_eta")
        self.col_ls: int = FEATURE_NAMES.index("ls0_dPhis")
        self.n_ls: int = N_T3_LSS * len(LS_VARS)
        self.col_md: int = FEATURE_NAMES.index("md0_anchor_x")
        self.n_md_vars: int = FEATURE_NAMES.index("md1_anchor_x") - FEATURE_NAMES.index("md0_anchor_x")
        self.n_mds: int = N_T3_MDS
        self.n_features: int = int(self.forward(torch.rand(2, n)).shape[1])

    def track_parameters(self, x: torch.Tensor):
        """(eta, phi0, q/pT) of every T3 from the normalized features: T3 eta, azimuth at the beamline, signed 1/pT."""
        x = x.float() * (self.feature_max - self.feature_min + 1e-8) + self.feature_min
        pt = (torch.exp(x[:, self.col_pt]) - self.log_epsilon).clamp(min=1e-3)
        md = x[:, self.col_md:self.col_md + self.n_mds * self.n_md_vars].reshape(-1, self.n_mds, self.n_md_vars)
        x0, y0, x2, y2 = md[:, 0, 0], md[:, 0, 1], md[:, 2, 0], md[:, 2, 1]
        # circle through the origin and the anchors of the innermost and outermost MDs; s: its orientation
        det = 2 * (x0 * y2 - y0 * x2)
        s = torch.where(det >= 0, torch.ones_like(det), -torch.ones_like(det))
        a0, a2 = x0 * x0 + y0 * y0, x2 * x2 + y2 * y2
        cx, cy = (a0 * y2 - a2 * y0) * s, (x0 * a2 - x2 * a0) * s  # center times |det|
        phi0 = torch.where(det.abs() < 1e-6, torch.atan2(y0, x0), torch.atan2(cy, cx) - s * self.half_pi)
        return x[:, self.col_eta], phi0, -s / pt

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float() * (self.feature_max - self.feature_min + 1e-8) + self.feature_min
        pt = (torch.exp(x[:, self.col_pt]) - self.log_epsilon).clamp(min=1e-3)
        eta = x[:, self.col_eta]
        ls = x[:, self.col_ls:self.col_ls + self.n_ls]
        md = x[:, self.col_md:self.col_md + self.n_mds * self.n_md_vars].reshape(-1, self.n_mds, self.n_md_vars)
        ax, ay, az, ox, oy, oz = md[:, :, 0], md[:, :, 1], md[:, :, 2], md[:, :, 3], md[:, :, 4], md[:, :, 5]
        r, r_other = torch.sqrt(ax * ax + ay * ay), torch.sqrt(ox * ox + oy * oy)
        phi, phi_other = torch.atan2(ay, ax), torch.atan2(oy, ox)
        middle = phi[:, 1]

        # circle through the origin and the anchors of the innermost and outermost MDs (as analysis/neighbors/coords.py)
        x0, y0, x2, y2 = ax[:, 0], ay[:, 0], ax[:, 2], ay[:, 2]
        det = 2 * (x0 * y2 - y0 * x2)
        s = torch.where(det >= 0, torch.ones_like(det), -torch.ones_like(det))
        # tangent at the origin: perpendicular to the direction of the center, up to the overall sign s
        a0, a2 = x0 * x0 + y0 * y0, x2 * x2 + y2 * y2
        cx, cy = (a0 * y2 - a2 * y0) * s, (x0 * a2 - x2 * a0) * s  # center times |det|
        phi0 = torch.where(det.abs() < 1e-6, phi[:, 0], torch.atan2(cy, cx) - s * self.half_pi)
        dr = r[:, 2] - r[:, 0]
        dr = torch.where(dr.abs() < 1e-3, torch.full_like(dr, 1e-3), dr)
        slope = (az[:, 2] - az[:, 0]) / dr
        eta_d = torch.asinh(slope).clamp(-self.eta_max, self.eta_max)
        z0 = (az[:, 0] - r[:, 0] * slope).clamp(-self.z0_max, self.z0_max)
        qinvpt = (-s / pt).clamp(-self.qinvpt_max, self.qinvpt_max)

        per_md = torch.cat([
            r / self.r_scale, az / self.z_scale, wrap(phi - middle.unsqueeze(1)) / self.dphi_scale,
            (r_other - r) / self.pair_scale, (oz - az) / self.pair_scale, wrap(phi_other - phi) / self.pair_dphi_scale,
            md[:, :, 6] / self.pair_dphi_scale, md[:, :, 7] / self.dphichange_scale, md[:, :, 8] / self.pair_scale,
        ], dim=1)
        between = torch.cat([(r[:, 1:] - r[:, :-1]) / self.dr_scale, (az[:, 1:] - az[:, :-1]) / self.dz_scale], dim=1)
        track = torch.stack([torch.log(pt) / 2, qinvpt, eta / self.eta_scale, eta_d / self.eta_scale, z0 / self.z0_scale], dim=1)
        layers = torch.nn.functional.one_hot(layers_from_edges(r, az, self.barrel_r_edges, self.endcap_z_edges, self.barrel_z_max), self.n_layers).flatten(1).to(x.dtype)
        return torch.cat([
            per_md.clamp(-10.0, 10.0), between, ls / self.ls_scale, track, layers,
            harmonics(middle, self.phi_freqs), harmonics(phi0, self.phi_freqs),
            harmonics(eta, self.eta_freqs), harmonics(eta_d, self.eta_freqs),
        ], dim=1)
