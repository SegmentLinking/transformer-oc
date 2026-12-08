# The v8 training (`config_retrain_t3model.yaml`)

The current T3 model is `output/lightning_logs/version_8`. It was trained from scratch on the current sample, from 2026-11-30 13:33 to 2026-12-03 02:13, and is the model behind the pre6 LST comparison plots. Background on each change is in `retraining_setup.md`. `best_bet_training.md` describes a different run (warm start from Aashay's v6) that was not the one trained.

## What was run

```bash
CUDA_VISIBLE_DEVICES=GPU-507e850f-fa02-63f3-bc1e-7fdae39ac361 \
apptainer exec --nv -B /ceph/cms,/ceph/cms_ech /ceph/users/atuna/ml-tracking-aarora.sif \
    python3 src/main.py --config config_retrain_t3model.yaml
```

The run itself used `config_retrain_D_large.yaml`, which is not in git. `config_retrain_t3model.yaml` is its committed copy. The two differ only in `dbscan_eps` (0.045 → 0.04) and `beta_threshold` (0.005 → 0.01), which training doesn't read: they are the working point used for evaluation (see below). So the command above trains the same model.

- **Machine and GPU:** cgpu-1, on the NVIDIA L4 (GPU 0 there), capped at 25% of its memory (`gpu_memory_fraction`). Peak memory was 4.7 GB.
- **Code:** commit `f84d355` on `purityInLoss`, **with uncommitted changes**. The local features, track-parameter neighbors, quality head and near-miss repulsion were not committed when it ran, so `f84d355` alone can't rebuild it. They have since been committed (see "Code it needs" below).
- **Image:** `ml-tracking-aarora.sif`, because `fastgraphcompute` doesn't load in `ml-tracking.sif` on cgpu-1.
- **Log:** `train_D_large.out` in the repo root, copied to `output/lightning_logs/version_8/train.log`. Its first lines record the start time, host, git state, GPU and command.
- **Length:** all 200 epochs ran (`max_epochs=200` reached, exit code 0), about 60 hours.

## Data

- **Sample:** the transformer-datasets graphs of ttbar PU200, CMSSW_20_1_0_pre2: `/ceph/cms/store/user/jachisma/transformer-oc/output_pu200_t3_hits_v2/{train,val,test}`, 3000/700/700 events. Each event is a point cloud of T3s with 40 raw features and per-hit truth.
- **Normalization:** per-feature min/max over all training files, `normalization_train.json` next to `train/`. It is stored in the checkpoint hparams and in `version_8/normalization.json`.
- **Training patches:** each step sees one η-φ patch of one event, 2.0 × 2.0 (half widths 1.0), with a new random center every time an event is loaded. There is no margin. A patch is shrunk if it has more than 20,000 T3s (`max_t3s_per_patch`).
- **Validation:** every 5 epochs, on the val events, with patch centers fixed per event so that `val_loss` changes only when the model does.

## Model

A sparse transformer that maps each T3 to an embedding and a condensation score β.

| Setting | Value |
|---|---|
| Size | 6 layers, 8 heads, hidden 256, latent 128, dropout 0.1; 3.4 M parameters |
| Inputs (`input_features: local`) | 131 features computed inside the model from the 40 normalized ones (`src/features.py`): positions within the T3, differences between its MDs, LS variables, track parameters (log pT, q/pT, η, z0), the layer of each MD, and sin/cos of φ and η at several frequencies. The dataset and LST still provide the 40 raw features. |
| Attention neighbors (`neighbor_mode: track`) | 64 per T3, chosen by track parameters instead of ΔR. Candidates are T3s with (Δη/0.1)² + (Δφ0/0.05)² ≤ 1, ranked by (Δη/0.04)² + (Δφ0/(0.005 + 0.015·max\|q/pT\|))² + (Δ(q/pT)/0.2)². This is scheme `w2_e04_p005_pq015_q02` of `analysis/neighbors/study.py`. |
| Heads | embedding (normalized), β, and a quality head with 7 classes (how many of the T3's 6 hits are on its best sim track) |

## Loss

`train_loss` is the object condensation loss plus the quality loss, each term with weight 1:

- **Object condensation targets:** the original ones (`hit_fraction_loss: false`). A T3 belongs to a sim track if at least 5 of its 6 hits are on it; all other T3s are noise. Parameters: `oc_q_min` 0.1 and `oc_s_B` 1.0.
- **Near-miss repulsion:** noise T3s with at least 3 of 6 hits on one sim track (`near_miss_min_fraction: 0.5`) get a repulsive charge of at least 1.0 (`near_miss_charge`), so they are pushed away from objects as hard as good T3s are.
- **Quality loss:** cross entropy of the quality head. It is trained but not used at inference here: the clustering cuts on β.

## Training settings

| Setting | Value |
|---|---|
| Optimizer | AdamW: learning rate 1e-4, weight decay 1e-4 |
| Schedule | 500-step linear warm-up, then cosine decay to 1e-6 (`lr_final_fraction: 0.01`) at epoch 200 |
| Batch | 1 patch per step, gradients accumulated over 4 steps; 3,000 steps per epoch |
| Precision and clipping | 16-bit mixed precision, gradient norm clipped at 1.0 |
| Memory | gradient checkpointing |
| Early stopping | off (`early_stopping_patience: 1000`): the schedule ends the run |
| Checkpoints | every 5 epochs; kept: the top 3 by `val_loss`, plus the last |
| Seed | 42 |

## Outcome

`val_loss` decreased throughout and flattened at the end:

| Epoch | val_loss | attractive | repulsive | β | quality | quality AUC | β AUC |
|---|---|---|---|---|---|---|---|
| 29 | 0.733 | 0.0079 | 0.101 | 0.144 | 0.481 | 0.9957 | 0.958 |
| 194 | **0.6354** (best) | 0.0055 | 0.0984 | 0.129 | 0.403 | 0.9976 | 0.9666 |
| 199 | 0.6355 | 0.0054 | 0.0976 | 0.130 | 0.403 | 0.9976 | 0.9665 |

The AUCs measure how well the quality score and β separate T3s with ≥ 5 of 6 good hits from the rest.

Files in `output/lightning_logs/version_8/`:

- `checkpoints/ckpt-epoch={189,194,199}-*.ckpt` and `last.ckpt`
- `final_model.ckpt`, which is epoch 199
- `hparams.yaml`, which has the full config, the normalization and the model settings

**Epoch 194 is the model used everywhere.** It was copied to `analysis/check_end/model.ckpt` and exported to TorchScript for LST as `output/exported/t3oc_D_large_v8_ep194_torchscript.pt`:

```bash
python3 export/export_torchscript.py --checkpoint output/lightning_logs/version_8/analysis/check_end/model.ckpt \
    --output output/exported/t3oc_D_large_v8_ep194_torchscript.pt \
    --validate-dir /ceph/cms/store/user/jachisma/transformer-oc/output_pu200_t3_hits_v2/test --n-validate 2
```

`analysis/main.py --output output/lightning_logs/version_8/` loads `final_model.ckpt`, which is epoch 199. To evaluate epoch 194 there, pass its checkpoint file to `--output`. The two differ by 0.0001 in `val_loss`.

## Working point

DBSCAN ε and the β cut were scanned on 100 validation events (`analysis/scan_eps_beta.py`, output in `version_8/analysis/scan_val/`):

| | ε | β > | Efficiency | Fake rate | Duplicate rate |
|---|---|---|---|---|---|
| reference | 0.05 | 0.005 | 0.800 | 0.014 | 0.009 |
| **best eff × (1 − fake)** | **0.04** | **0.01** | 0.800 | 0.010 | 0.011 |

The chosen working point is ε = 0.04, β > 0.01; the LST runs use it (`--transformer_eps 0.04 --transformer_beta_threshold 0.01`), as does `config_retrain_t3model.yaml` (and its uncommitted copy `config_eval_v8_final.yaml`). The optimum is flat: efficiency stays within 0.799–0.800 over the neighbouring points.

## Results

The model is compared at ≥ 4 and ≥ 5 layers with LST T5 + T4 on 500 RelVal ttbar PU200 events, in LST standalone CMSSW_20_1_0_pre6:

| | Efficiency | Fake rate | Duplicate rate |
|---|---|---|---|
| Model, ≥ 4 layers | 80.0% | 1.0% | 0.2% |
| Model, ≥ 5 layers | 73.5% | 0.6% | 0.03% |
| LST T5 + T4 | 78.0% | 2.5% | 5.5% |

These numbers predate the T4 isDup fix, and that RelVal run is being redone.

The plots are in `output/lightning_logs/version_8/analysis/compare_v6/lst_pre6_relval500_*`. How to make them is in `plotting.md`.

## What the configuration was chosen from

v8 combines all the changes of `retraining_setup.md` with larger patches and the track-parameter neighbors. The small ablation trainings in `output/ablation/` added one change at a time. At epoch 15, by eff × (1 − fake), they gave:

| Run | eff × (1 − fake) |
|---|---|
| baseline | 0.37 |
| + local features | 0.54 |
| + track neighbors | 0.55 |
| + near-miss repulsion | 0.49 |
| + quality head | 0.18 |
| all together | 0.58 |

The track neighbors gave the most efficiency. Only the combination improved both efficiency and fake rate.

## Code it needs

Everything needed to load, evaluate, retrain and export this model is committed:

| Commit | Contents |
|---|---|
| `ee83cd3` | the model (`src/model.py`, `src/features.py`) and `config_retrain_t3model.yaml` |
| `083f2d2` | evaluation and plotting (`analysis/main.py`, `analysis/measures.py`, `analysis/compare_oc_t5_t4.py`, `analysis/compare_oc_models.py`) |
| `d289bc7` | training: near-miss repulsion (`src/utils/object_condensation.py`), `max_t3s` and the margin (`src/dataset.py`, `src/main.py`); the LST export (`export/export_torchscript.py`) |

The run itself used an uncommitted state of this code on top of `f84d355`. These commits contain that code and the changes made since, such as the new plotting options. The v8 checkpoint loads and evaluates with them (checked 2026-12-07 on 3 test events).
