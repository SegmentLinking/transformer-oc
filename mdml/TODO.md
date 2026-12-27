# MDML TODO

Open items for the MD-based networks. When an item is done or decided, check it and move it to Completed; record
decisions in `README.md`.

## Get serious about performance
- [ ] Affix the layer pair windows
- [ ] Understand the harness
- [ ] Improve high pt performance
- [ ] Improve dense environment performance
- [ ] Train a decoder which outperforms DBSCAN
- [ ] Add additional datasets
- [ ] Upweight high-pt, close-by, and/or displaced tracks

## Split md_transformer into md_encoder and md_dbscan
- [ ] `md_encoder.py`
- [ ] `md_dbscan.py`

## After Tracking POG presentation, in order:
- [x] Remake `.pt` files:
  - [x] Use `md_pt` instead of rederiving it from `dphichange`
  - [x] Add boolean input for a MD's isPS flag to `MD_FEATURES` (`data.py`)
- [x] Update md_transformer.py to deal with `isPS`
- [x] Treat eta and phi equivalently in the patching code
- [x] Increase the patch size a bit: eta/phi 0.25/0.5 -> 0.4/0.6283185307179586 (same for margin)
- [x] Rerun 100-epoch training
- [ ] Rerun 200-epoch training
- [x] Loosen the pt cut when classifying fakes than 0.6 GeV
- [x] Add `sim_vr * sim_vcosphi`, `sim_vr * sim_vsinphi` (`atan2(sim_vy, sim_vx)`) to regression targets
- [ ] Replace `0` and other hard-coded numbers when considering helix kinematics. Replace with `.index("qoverpt")` etc.

## Network inputs

- [x] Remake `.pt` files with `md_pt` instead of rederiving it from `dphichange` (NB: sign change)
- [x] Add one-hot encoded inputs for the MD's inner and outer isMacroPixel flags to `MD_FEATURES` (`data.py`).
- [x] Consider treating eta and phi the same way, absolute or relative to the patch centre (2026-12-03). Now eta
  is absolute in the inputs (also relative, as deta to the centre) and in the targets, while phi is only relative
  in both (`absolute_phi: false`). The reason is phi symmetry of the detector, but no study has compared the two:
  train with `absolute_phi: true` (and absolute phi targets) at fixed settings and compare `[md_quality]` and the
  harness. The README's open note already plans testing `absolute_phi: true` once performance approaches T5. Note
  that absolute eta is also implied by the inputs z and rt.
- [ ] Add additional datasets to the training
  - [ ] ZpToMM_m6000
  - [ ] QCD
  - [ ] muonCube

## Training

- [ ] Rename `training_interactive.yaml` to be `training_interactive_pod.yaml`
- [ ] Push `training_interactive_job.yaml`
- [ ] How to launch an automatic (non-interactive) training without hardcoding MD vs T3 training
- [ ] Consider if information is being thrown away by calling MDs with pT less than 0.8 GeV as "fake"
- [ ] Decide about putting the `LayerPairWindows` calibration constants (per-layer-pair eta and phi windows) into a
  config file, instead of re-calculating them on every training run (2026-12-03), or deriving them from helix
  trajectories. See the README's open note on `window_quantile` (keep `window_scale`).
- [ ] Make the choice of training patch centres configurable: a random MD (now), or drawn at random from a uniform
  distribution in η (|η| ≤ 2.8) and φ. Random MDs put more patches in dense regions. The inference patch grid is
  not random (evenly spaced centres), but it gives every η/φ region one patch, so on average uniformly drawn
  centres would cover the detector the way inference does.

## Code

- [ ] Consider renaming the `FromOneEvent` classes to be `PerEvent` to save typing (`TrackCandidatesFromOneEvent`, `MDsFromOneEvent`)
- [ ] Speed up `MDTransformerNet.predict`, about 2 s of the harness's 2.2 s per event on the V100
  (run_2026_11_19_224953, first validation file). About 1.3 s of it is building the 84 grid patches on the CPU,
  each scanning all ~50k MDs of the event; the forward pass is 0.45–0.8 s. Ideas: sort MDs into grid cells once,
  build patches on the GPU, a larger `patches_per_batch`.
- [x] Add `MD_PHI_MAX = np.pi` next to `MD_ETA_MAX` in `md_transformer.py`, and use it where `np.pi` sits next to
  `MD_ETA_MAX`: `patch_grid` (`n_phi`) and `predict` (`phi_width`, `md_gridCol`, `phi_centres`). Easier to read
  (2026-12-03). `wrap_phi` keeps `np.pi`.
- [ ] Scrutinize how the working point is chosen: `eps_quantile` (DBSCAN eps) and `fake_keep` (fake cut)
  (2026-12-08). On the 200-epoch network, the eps that `eps_quantile: 0.5` picks is ~2.5x too tight in every
  clustering space (0.59-0.68 efficiency there, ~0.80-0.82 at 2.5x): the main reason the repo's working point
  gives ~0.63 instead of ~0.81. Options: a fixed eps in the yaml (in sigma units with per-axis scales), or a
  higher quantile. See `scratch/mdtx/decode/NOTES.md`, "phi0 vs scales".
- [ ] Remove the `CLUSTER_DEFAULTS` backwards compatibility in `md_transformer.py` (`MDTransformerNet.load`) once we
  are happy with the next wave of models (2026-12-09). It lets models saved before `cluster_phi` and
  `cluster_scales` existed load and decode as before.

## Questions for colleagues

Listed in `harness/CLAUDE.md`, "Open questions for colleagues" (open since 2026-11-16):

- [ ] `t5_pMatched` ignores T5 extension hits: is base-hit matching intended?
- [ ] Are hits of unsaved secondaries (δ-rays, interaction products) attributed to the parent sim track?
- [ ] Where are muonCube datasets?
- [ ] What datasets are typical for training beyond ttbar, QCD, ZpToMM_m6000, muonCube?

## Understanding

- [ ] Digest the helix starting direction φ0 = φ_MD + asin(0.0057 · r[cm] · q/pT[GeV⁻¹]), with
  0.0057 = 0.3 × 3.8 T / 2 / 100 (asked 2026-11-22). It drives the "helix φ0" decoder space in
  `scratch/mdtx/decode/`.
- [ ] Revisit the circle-through-origin geometry behind `md_pt` / `md_dphichange` and `bend()` in
  `studies/md_extrapolation_demo.py` (asked 2026-11-12). The hard part was φ_hit = φ0 − t/2.

## Completed

- [x] Consider storing the MD's phi in the `.pt` files (`transformer-datasets` `md_processing.py`) instead of, or
  besides, cos phi and sin phi (2026-12-03). MDTransformer never uses cos phi and sin phi as inputs: `MDInputs`
  only turns them back into `md_phi` with `atan2`. Needs regenerating the datasets. Done 2026-12-09: `md_processing.py`
  stores phi (and anchorIsInner), and `MD_FEATURES` reads it (see the README's Decisions).
- [x] Rename SimpleMDNet to MDMLP (2026-11-20). Dropped 2026-12-05: SimpleMDNet is removed.
- [x] Vertex regression (2026-11-22): train with `sim_vz_weight` and `sim_vtxperp_weight` > 0 and measure how well
  the network regresses each MD's sim track production vertex (`[md_quality]` keys `vz_res_iqr`,
  `vtxperp_res_iqr`). One MD alone should resolve it poorly (the 2S strips have little z information), but
  attention across the patch may do better. Decide from the resolution whether vertex outputs help the decoder.
