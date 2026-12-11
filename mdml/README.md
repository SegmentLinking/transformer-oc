# MDML: a directory for MD-level models

MDTransformer is a network that groups outer-tracker mini-doublets (MDs) into track candidates, and we will target performance to be better than T5 track reconstruction. Its performance is measured with the harness in `harness/`.

This file is the living design note: update it whenever a decision is made or changed.

## How it works: MDTransformer

In progress: `md_transformer.py` is an outline, filled in one piece at a time. Settings are in `md_transformer.yaml`.

1. Training cuts random (η, φ) patches from each event. A patch has a margin around it: margin MDs are context for attention, but not in the loss or the predictions.
2. A transformer predicts, per MD, whether it is fake and the kinematics of its sim: q/pT, η, cos φ, sin φ (φ relative to the patch centre).
3. An MD attends to another only if their |Δη| and |Δφ| are within the window of their layer pair.
4. Inference covers the event with a patch grid (patches with margin 0); each grid patch gets its margin and goes through the network.
5. Decoding as for now: a fake cut, then DBSCAN on the predicted kinematics (`cluster_space: kinematics`).
6. Optional (`embed_dim > 0`): a learned per-MD embedding, trained with a contrastive loss to put MDs of one sim close; `cluster_space: embedding` runs DBSCAN on it instead. Off by default.

Open: the layer-pair windows come from a quantile of same-sim MD pairs (`window_quantile`). They reflect the physics, so they should be stable across events and runs; once checked, replace `window_quantile` with the per-layer-pair η/φ windows themselves in the yaml (keep `window_scale`).

Open: MDs with no sim have every sim feature at −999 in the `.pt` files. `MDInputs.from_mds` turns their sim kinematics into `nan`, so any accidental use shows up at once. Later (not now), `md_processing.py` could write `nan` for missing fields directly.

Open: test `absolute_phi: true` once performance approaches T5. The network is φ-symmetric by default, but the detector is not, even in simulation: modules are rectangles assembled into a periodic mechanical structure. The effect may be negligible. Real data adds more φ asymmetry (dead channels, misalignment).

Open: move away from DBSCAN soon, ideally to a decoder trained with the loss. DBSCAN on the embedding is especially awkward: the contrastive loss only compares MDs within one patch, so nothing ties the embeddings of different grid patches together, and unrelated tracks in distant patches can land close. The embedding stays in the code as a possibility, with `embed_dim: 0` by default. The long-term plan for MD ML includes a contrastive embedding.

Open (soon, not now): `MDTransformerNet.predict` and `MDTransformerModule.forward` return a 3-tuple (p(fake) or its logit, kinematics, embedding). That is trending toward a small dataclass of per-MD predictions.

Open (worth studying): same-layer, same-sim MD pairs are many, and their |Δη| is not small. Barrel diagonals have 4.7k–19.5k pairs (most in layer 6) in 20 training events. Their q0.9 |Δη| is 0.11–0.36, except 0.03 in layer 1, while their q0.9 |Δφ| is only 0.01–0.2. A prompt track should cross a layer once, or twice in module overlaps with tiny Δη. Candidates: loopers re-crossing at another z, secondaries, tilted inner-barrel modules. From `LayerPairWindows.from_events` (window_quantile 0.9, first 20 training events).

Vertex regression (2026-11-23, `md_transformer.py`): targets asinh(sim_vz / 5 cm) and log1p(sim_vtxperp / 1 cm),
MSE weighted by `sim_vz_weight` and `sim_vtxperp_weight` (default 0.0), `[md_quality]` keys `vz_res_iqr` and
`vtxperp_res_iqr` in cm; not in `cluster_space`.

Todo items live in `TODO.md`.

## Pieces, bottom-up

Each is one small module with its own test.

1. **`data.py`:** a `MDsFromOneEvent` dataclass read from one `.pt` file, and the `.pt` paths of a dataset's
   directory (`train/` holds only training events, and so on). Input: the per-event `.pt` files of
   `transformer-datasets` `md_processing.py`, with the `md_*` arrays.
2. **`clustering.py`:** `find_mdclusters` (DBSCAN with `min_samples=MIN_MDS`).
3. **`trackcands.py`:** `trackcands_from_mdclusters`, which turns MD clusters into the harness's `EventTrackCandidates`.
4. **`md_transformer.py`:** `MDTransformerNet` (the algorithm and working point), `MDTransformerLightningModule` (training) and `MDTransformerModule` (the network).
5. **`harness/`:** the performance harness, with its own `README.md` and `CLAUDE.md`. `--trackcands md_transformer` in `harness/performance.py`, with `--model` the saved network, calls `MDTransformerNet.trackcands`.

## Decisions

| Date | Decision |
|---|---|
| 2026-11-17 | Superseded 2026-12-05 (SimpleMDNet removed). The model sees one MD at a time: an MLP on the MD's own features, predicting a fake logit and the sim's (q/pT, η, cos φ, sin φ). cos φ and sin φ instead of φ, so the regression has no wrap-around at ±π. |
| 2026-11-17 | Fake means `md_simIdx < 0` (not both hits from one sim) or a sim with pT < 0.8 GeV. Loss: BCE on fake over every MD, plus MSE on the sim kinematics of non-fake MDs only. |
| 2026-11-17 | Track candidates: DBSCAN with `min_samples=3` (so at least 3 MDs) on the predicted kinematics of MDs passing the fake cut, with no scaling of the axes. Score: the mean of 1 − p(fake) over the track candidate's MDs. |
| 2026-11-17 | Names say what an array is and where it comes from. `md_*` arrays have one entry per MD. Truth from the sim is `md_sim*` (`md_simIsFake`, `md_simKinematics`), network output is `md_pred*` (`md_predIsFakeLogit`, `md_predKinematics`), so a sim quantity never reads like a measurement (as LSTNtuple's `md_isFake` can). |
| 2026-11-17 | The tracking algorithm is the whole chain, not the training alone: train, choose the working point (`--fake-cut`, `--eps`), infer, evaluate. Each step is its own script and is developed and checked on its own, but the goal is one command that relaunches every step into one run directory (`output/mdml/run_<date>/`: checkpoints, track candidates, performance). Lesson from the T3 model, where the steps after training (DBSCAN eps, β cut) were separate and easy to forget. |
| 2026-11-17 | Superseded 2026-12-05 (SimpleMDNet removed). One class, `SimpleMDNet`, is the whole algorithm: it owns the MDNet and the working point, and returns track candidates in memory instead of writing them to disk. A saved `simple_mdnet.pt` holds the weights and the working point together. Track candidates get `trackcand_simIdx` from the `.pt` file's per-hit sims (`md_inner_simIdxs`, `md_outer_simIdxs`), which cover only hits in MDs and so are complete for these track candidates. Replaces the separate `model.py`, `train.py` and `infer.py`. |
| 2026-11-17 | Training runs on the GPU by default (`--device`), and stays device-agnostic so it also runs on CPU. |
| 2026-11-19 | Superseded 2026-12-05 (SimpleMDNet removed). The MD networks are independent: they never import from or mention each other. Code they share lives in `clustering.py` and `trackcands.py`. |
| 2026-11-19 | MDTransformer vocabulary: a *patch* is any (η, φ) subset of an event; its *margin* is context around it. Inference uses a *patch grid*: patches with margin 0 that cover the event. |
| 2026-11-19 | MDTransformer settings, including the run's paths, live in one config yaml (`--config` is the only argument); Lightning saves the hyperparameters as `hparams.yaml`. |
| 2026-11-20 | MDTransformer runs the same way on phi3 and NRP: the yaml's paths are under `/data` (`/data/mdml/{train,val}`, `output_dir: /data/output/mdml/md_transformer`), which is the PVC on NRP and `transformer-oc/data` bound with `-B data:/data` on phi3. Each run makes its own directory `output_dir/<UTC start time, YYYY_MM_DD_hhmmss>` (also Lightning's logger version, and `run_dir` in the saved config), so the yaml needs no per-run edit; it fails if that directory exists. `PrintProgress` also appends its `[progress]` lines to `run_dir/train.log`, as `src/main.py` does; stdout is left alone. The two machines' output directories are not synchronized. |
| 2026-11-20 | MDTransformer uses its own attention block (`MDTransformerBlock`, calling `scaled_dot_product_attention` with one boolean mask per patch shared by all heads), not `nn.TransformerEncoderLayer`. On the same weights and a batch of 8 patches × 2,890 MDs, `TransformerEncoderLayer` needed 5.98 GB peak GPU memory against 2.21 GB: `nn.MultiheadAttention` wants one mask per head and turns it into a float mask. Its eval-mode fast path is also a different fused kernel, so eval outputs differed from train (up to 0.02 in the fake logit). Revisit if PyTorch gains a broadcastable boolean mask there. |
| 2026-12-05 | SimpleMDNet is removed: MDTransformer replaces it, and keeping both meant two of everything (training, working point, tests). |
| 2026-12-05 | The harness moved from `transformer-oc/harness/` to `mdml/harness/` (imports `mdml.harness.*`): only MDML uses it, and the T3 ML work has its own harness. |
| 2026-12-05 | One track-candidate container, `EventTrackCandidates` in `harness/trackcands.py`, replaces the copy `TrackCandidatesFromOneEvent` in `trackcands.py`. The harness owns it because it is the harness's input format. Harness output on the 100 validation events did not change, event by event. |
| 2026-12-09 | The `.pt` files store each MD's phi instead of cos phi and sin phi, plus `anchorIsInner` (`transformer-datasets` `md_processing.py`, commit `97e7f05`), and `MD_FEATURES` follows: `[layer, rt, phi, z, drt, dphi, dz, eta, qoverpt, anchorIsInner]`. cos phi and sin phi were never network inputs (`MDInputs` only rebuilt `md_phi` from them), and `anchorIsInner` is not an input, so the network sees the same inputs and saved models still load and run. The new files do change qoverpt for ~22% of MDs (by <= 0.012 GeV^-1, matched MD by MD on one event). Files in the old layout are misread silently (the same 10 columns), so they are archived. |

## Running

From the repo root, inside the Apptainer image (`--nv` for the GPU):

```bash
apptainer exec --nv -B data:/data /ceph/users/atuna/ml-tracking.sif python3 -m mdml.<module>
apptainer exec /ceph/users/atuna/ml-tracking.sif python3 -m pytest mdml/test_<module>.py
apptainer exec /ceph/users/atuna/ml-tracking.sif python3 -m pytest mdml/harness/test_harness.py
```

`-B data:/data` binds `transformer-oc/data` to `/data`, where `md_transformer.yaml` expects the `.pt` files and writes its runs, as on NRP.

## Plotting

We enjoy making plots of efficiency, fake rate, and duplicate rate. Their definitions are described in `harness/README.md`. For consistency, we make plots with the following parameters, which `mdml/plot/style.py` holds as constants (change both together):

### Binning

- pT, low [GeV]: `bins=np.linspace(0.6, 2.0, 36)`, linear axis
- pT, high [GeV]: `bins=np.logspace(-0.3, 2, 40)`, log axis
- eta: `bins=np.linspace(-2.5, 2.5, 51)`, linear axis
- phi: `bins=np.linspace(-3.2, 3.2, 33)`, linear axis
- vertex r [cm]: `bins=np.linspace(0, 30, 16)`, linear axis
- n(layers): `bins=np.linspace(1.5, 9.5, 9)`, linear axis

### Style

- LST T5s: black (#000000)
- LST T5s + T4s: blue (#0000FF)
- T3 ML: red (#CC0000)
- MD ML: green (#009900)

Use filled circles. Use shades of a color when plotting variations on a theme. For example, when plotting MD-based tracks which require at least three, four, or five layers present, we can use lighter green (#00CC00), green (#009900), and darker green (#006600).

