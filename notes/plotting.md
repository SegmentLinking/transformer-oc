# Comparison plots: transformer model vs LST

How the efficiency, fake rate and duplicate rate plots comparing the transformer model with LST are made. One example is the pre6 RelVal plots under `output/lightning_logs/version_8/analysis/compare_v6/lst_pre6_*`.

## Scripts

| Script | Role |
|---|---|
| `analysis/compare_oc_models.py` | **The script to run.** It compares one or more model curves (clusters, `oc_*` branches) with an LST curve (T5s, or T5s and T4s), from LST standalone ntuples of the same events. |
| `analysis/compare_oc_t5_t4.py` | Holds the shared code: `process` (sim selection, matching and counting), `draw_cms` (the CMS-style plot: y range, legend), `Counts`, `clopper_pearson`, `cms_bins` and the bins. It also runs standalone (`--input <ntuples> [--t4]`) to plot one ntuple's clusters against its T5s/T4s. |

`analysis/plot_ball_decoder.py` also draws through `draw_cms`, so its plots look the same.

## Input

The input is an LST standalone ntuple written with the transformer model. For example, from `RecoTracker/LSTCore/standalone` in CMSSW_20_1_0_pre6, built with `lst_make_tracklooper -mCGT`:

```bash
./bin/lst_cuda -i PU200RelVal -n 500 --md --ls --t3 --t4 --t5 --sim \
    --transformer_model <model>_torchscript.pt --transformer_eps 0.04 --transformer_beta_threshold 0.01 \
    -o <name>_output.root
```

The ntuple needs the `oc_*` (clusters), `t5_*` and `t4_*` (LST objects) and `sim_*` branches. Every ntuple given to one plot command must contain the same events in the same order; the script checks this with the sim tracks.

## Definitions

These follow LST's matching. A sim track matches an object if more than 75% of the object's hits are on that sim track.

- **Efficiency**: the fraction of selected sim tracks with at least one matched object. The selection is q ≠ 0, pT > 0.8 GeV, |η| < 2.4, |vz| < 30 cm and vxy < 2.5 cm.
- **Fake rate**: the fraction of objects (0.8 < pT < 100 GeV) with no matched sim track.
- **Duplicate rate**: the fraction of objects whose matched hard-scatter sim track is matched by more than one object of the same curve.

For the model, a cluster counts as an object only if it spans at least `--min-layers` layers.

## Running

Run from the repo root in the apptainer image. Plotting doesn't need `--nv` or `fastgraphcompute`:

```bash
apptainer exec -B /ceph /ceph/users/atuna/ml-tracking.sif python3 analysis/compare_oc_models.py [options]
```

| Option | Meaning |
|---|---|
| `--model "LABEL=NTUPLE"` | One per model curve (repeatable). The first must be an LST ntuple, because the LST curve is read from it. The same ntuple can be given twice with different layer cuts. |
| `--min-layers N [N ...]` | The layer cut of each `--model`, in order (0: all clusters). With a single `--model` and several cuts (`--min-layers 4 5`), that model is drawn once per cut, labelled `LABEL, ≥ N layers`, with the colour and marker of each cut (≥ 3 green, ≥ 4 purple, ≥ 5 orange). |
| `--colour`, `--marker` | The colour and matplotlib marker of each `--model`, in order. |
| `--lst t5 t5t4 none` | The LST curves: T5s, T5s and T4s together, or none (default `t5`). Give several for several curves, e.g. `--lst t5 t5t4`. |
| `--lst-colour` | The colour of each `--lst` curve, in order (default red for `t5`, blue for `t5t4`). |
| `--t5-dup-bitmask 0,4` | Keep only the T5s whose `t5_isDupBitmask` is one of these values. |
| `--lst-label` | The legend label of each `--lst` curve, in order (default `LST T5` or `LST T5 + T4`, with `(dup. bitmask 0, 4)` after `T5` when `--t5-dup-bitmask` is given). |
| `--fake-ymax eta=0.08,pt=0.05,ptlog=0.15` | A fixed top for the fake rate y axes, for example to give two sets of plots the same range. Without it, the top is chosen from the data so the highest point sits at most 60% up, under the legend. The script prints the value it used. |
| `--config` | The config with the pT and η bins (`config_retrain_t3model.yaml`). |
| `--n-events` | Use only the first N events (default: all events of the shortest ntuple). |
| `--output` | The output directory. |

The cuts (`--pt-cut`, `--eta-cut`, `--vz-cut`, `--vxy-cut`, `--obj-eta-cut`) default to the values above.

## Output

- `{efficiency,fake,duplicate}_{pt,ptlog,eta}.png`: the pT plots cover 0.8–2 GeV, and `ptlog` uses wide log bins up to 50 GeV.
- `efficiency_vxy.png`: efficiency against the displacement of the sim vertex, with no vxy cut and the last bin holding the overflow.
- `summary.md` and `summary.json`: objects per event, and efficiency, fake rate and duplicate rate with their counts, for each curve.

## Example

This compares the model at ≥ 4 and ≥ 5 layers with LST T5s on the 500 pre6 RelVal events. The same ntuple is given twice with different layer cuts:

```bash
S=/home/users/jachisma/LST/CMSSW_20_1_0_pre6/src/RecoTracker/LSTCore/standalone
N=$S/t3oc_D_large_v8_500evt_eps0.04_beta0.01_output.root
O=output/lightning_logs/version_8/analysis/compare_v6/lst_pre6_relval500_layercut45_t5
apptainer exec -B /ceph /ceph/users/atuna/ml-tracking.sif python3 analysis/compare_oc_models.py \
    --model "new model, $\\geq$ 4 layers=$N" --model "new model, $\\geq$ 5 layers=$N" \
    --min-layers 4 --min-layers 5 --colour "#8e44ad" --colour "#eda100" --marker D --marker v \
    --lst t5 --fake-ymax eta=0.08,pt=0.05,ptlog=0.15 \
    --config config_retrain_t3model.yaml --output $O
```

For other versions of the same plot, change these options:

- **T5s kept by LST's duplicate cleaning only**: add `--t5-dup-bitmask 0,4`. The legend label says so.
- **T5s and T4s together**: replace `--lst t5` with `--lst t5t4`. For T5s alone and T5s + T4s as two curves, use `--lst t5 t5t4`.
- **Shorter form for several layer cuts**: give the ntuple once, e.g. `--model "new model=$N" --min-layers 4 5`. The labels, colours and markers per cut then come automatically.
- **Two models**: give each its own `--model "LABEL=NTUPLE"` with its own `--min-layers`, `--colour` and `--marker`.

## Without oc branches: inference and clustering offline

Use this route for LSTNtuples made without the model, such as the CMSSW LSTNtuples the training sample comes from (`/ceph/users/atuna/CMSSW_20_1_0_pre2/src/ttbar_lstntuple`). The model then runs in Python on the preprocessed graphs, with `analysis/main.py`, not inside LST, and `compare_oc_models.py` isn't used.

1. **Preprocess the LSTNtuples into graphs** with the transformer-datasets repo (see its README). This gives one `LSTNtuple_<name>.root.entry_<N>.pt` per event. The current train/val/test graphs already exist in `/ceph/cms/store/user/jachisma/transformer-oc/output_pu200_t3_hits_v2/{train,val,test}`; set the config's `<split>_data_dir` to the directory you want.
2. **Run `analysis/main.py`.** For each event it runs the model on the graph and clusters with DBSCAN, using `dbscan_eps`, `dbscan_min_samples` and `beta_threshold` from the config, with `--epsilon` overriding `dbscan_eps` and `--beta` overriding `beta_threshold`. It keeps clusters with at least `min_layers` layers (default 4) and matches each from its distinct hits: a cluster is matched if more than `purity_threshold` (0.75) of its hits are on one sim track.
3. **Compare with LST** with `--t5`, `--t5t4` (T5s and T4s counted together) and/or `--tc`. These read the LST objects of the same events from each graph's own LSTNtuple entry; the file and entry come from the graph's file name. `--t5-dup-bitmask 0,4` keeps only the T5s whose `t5_isDupBitmask` is one of these values, in `--t5` and `--t5t4`.
4. **Several layer cuts** with `--min-layers 4 5`. Each cut is its own curve; the model and DBSCAN still run once per event. Without the option, the config's `min_layers` (default 4) is used. Their directory is `--lstntuple-dir`, else the config's `lstntuple_dir`, else the atuna directory above.

```bash
apptainer exec --nv -B /ceph,/ceph/cms,/ceph/cms_ech /ceph/users/atuna/ml-tracking-aarora.sif python3 analysis/main.py \
    --config config_retrain_t3model.yaml --output output/lightning_logs/version_8/ \
    --plot-output output/lightning_logs/version_8/analysis/offline_test500 \
    --split test --n-events 500 --epsilon 0.04 --beta 0.01 --min-layers 4 5 --t5 --t5t4 --t5-dup-bitmask 0,4
```

`--output` takes the run directory or a checkpoint. The model is rebuilt from the checkpoint's hparams and the feature normalization from the run. On cgpu-1, use `ml-tracking-aarora.sif`: `main.py` imports `src/model.py`, and `fastgraphcompute` doesn't load in `ml-tracking.sif` there.

The plots land in `--plot-output`:

- `cms_{efficiency,fake,duplicate}_{pt,eta}.png` draw every layer cut and every LST series on one plot, in `draw_cms`'s style. They are made when there are several layer cuts or any LST series. `summary.json` has the integrated rates of each curve, which are also printed.
- `{efficiency,fake_rate,duplicate_rate,purity}_{pt,eta}_eps_<eps>.png` (the model alone), `comparison_<series>_*` (the model and one LST series) and the cluster histograms use the first layer cut only.

This route differs from `compare_oc_models.py` in these ways:

- **LST matching**: it is taken from the LSTNtuple (`simIdx` with `pMatched` > 0.75).
- **Duplicate rate**: `main.py` gives it per selected sim track (the efficiency denominator), so its `cms_duplicate_*` plots have the sim track on the x axis. `compare_oc_models.py` gives it per object. The numbers aren't directly comparable.
- **No fixed fake-rate range**: there is no `--fake-ymax`, so the range always comes from the data.
- **The bitmask in the CMSSW_20_1_0_pre2 LSTNtuples**: there, T5s with bitmask 0 still include duplicates, some of them pairs with identical hits. In a 3-event test, LST T5s with bitmask 0 or 4 had a duplicate rate of about 59% (per sim track). So the cut doesn't act like it does in the pre6 standalone ntuples.
