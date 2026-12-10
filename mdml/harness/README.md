# Evaluation harness

Common metrics for track candidates. Every method's track candidates go through the
same code and come out as the same numbers, so "A is better than B" means the same thing every time. We are comparing MD-based models against LST's outer-tracker track candidates: T5s, and T5s with T4s.

This file is the living design note: update it whenever a decision is made or changed.

## Performance references

The current performance measurements on the 700 validation events, for LST's track candidates on the CMSSW_20_1_0_pre6 LSTNtuples (`ttbar/nominal_pre6`), are below. "Cleaned" (the default) drops T5s and T4s removed by LST's duplicate cleaning, and T4s cross-cleaned by T5s or pT5s:

| Track candidates | Efficiency | Fake rate | Duplicate rate |
|---|---|---|---|
| T5s, cleaned (`t5`) | 0.7792 ± 0.0021 | 0.0079 | 0.0401 |
| T5s + T4s, cleaned (`t5_and_t4`) | 0.7853 ± 0.0021 | 0.0122 | 0.0395 |
| All T5s (`t5 --keep-duplicate-cleaned`) | 0.7797 ± 0.0021 | 0.0188 | 0.0506 |
| All T5s + T4s (`t5_and_t4 --keep-duplicate-cleaned`) | 0.7867 ± 0.0021 | 0.0278 | 0.0501 |

On the earlier CMSSW_20_1_0_pre5 LSTNtuples (`ttbar/nominal_pre5`), T5s gave 0.7794 ± 0.0021, 0.0079 and 0.0402 cleaned, and 0.7800 ± 0.0021, 0.0188 and 0.0506 all.

The ground truth, MDs matched to sim tracks, has no fakes and no duplicates (the same on both LSTNtuples):

| Track candidates | Efficiency |
|---|---|
| MDs matched to sim tracks (≥1 layer) | 0.9181 ± 0.0014 |
| MDs matched to sim tracks (≥2 layers) | 0.8967 ± 0.0016 |
| MDs matched to sim tracks (≥3 layers) | 0.8805 ± 0.0017 |
| MDs matched to sim tracks (≥4 layers) | 0.8638 ± 0.0018 |
| MDs matched to sim tracks (≥5 layers) | 0.8386 ± 0.0019 |

This provides important references for performance we can target with a MD-based ML approach. We should be able to reach 78 percent efficiency, and we probably cannot exceed 92 percent efficiency.

## What goes in

- **Track candidates**, per event: each track candidate is a set of LST hit indices, its matched sim, a score, and reconstructed q/pT, η and φ. Each builder assigns the sim from its own source:
  - T5s: LST's `t5_simIdx`
  - T4s: LST's `t4_simIdx`. The LSTNtuple stores no T4 hits, so a T4 track candidate's hits are all padding.
  - MDs matched to sim: the LST `md_simIdx` which matches to all MDs
  - MDTransformer: per-hit sim indices from the `.pt` file
- **Truth**, from the LSTNtuple of the same event: the sim track properties, for the efficiency denominator. Use ntuples made in LST's nominal mode (`all_sim_tracks` off): they store only the hard-scatter sims, as the first n_sims entries of the full sim list, while per-hit sim indices refer to the full list. So a sim index >= n_sims (the length of the `sim_*` branches) is pileup, and a track candidate's matched sim can be beyond `sim_*`.

## What comes out

- **Efficiency:** of the sim tracks we care about (the denominator), the fraction found by at least one track candidate. Plotted vs pT, eta, and phi.
- **Fake rate:** the fraction of track candidates matched to no sim.
- **Duplicate rate:** the fraction of all track candidates (the same denominator as the fake rate) that are matched to a hard-scatter sim another track candidate is also matched to. A track candidate matched to a pileup sim is neither a fake nor a duplicate.

All on a fixed set of events, as `[tag] key=value` logs and pdf plots.

## Pieces, bottom-up

Each is one small module with its own test, checked against the previous implementation on the same events.

1. **`pmatched.py`:** over a track candidate's unique hits, count the hits of each sim (a hit with two sims counts for both). The track candidate matches a sim with more than 75% of its hits, as LST. Given a map from hit index to sims. Not used by T5s or the ground truth, which carry their own sim; used by MDTransformer, through `mdml/trackcands.py`. Check: reproduced LST's `t5_simIdx`.
2. **`metrics.py`:** the efficiency denominator (LST's type 7: charged, |η| ≤ 2.4, vertex near the beam spot, hard scatter; but pT ≥ 0.9 GeV instead of type 7's 1 GeV, as LST's `lst_plot_performance.py`), then efficiency, fake rate and duplicate rate from the matches.
3. **`trackcands.py`:** an `EventTrackCandidates` dataclass of per-event arrays (not one object per track candidate: an event has about 60k T5s), and functions that build it from T5s, T4s, both, and from the ground truth. MDTransformer builds its own (`MDTransformerNet.trackcands`, with `trackcands_from_mdclusters` in `mdml/trackcands.py`).
4. **`performance.py`:** the driver: the dataset's LSTNtuple files from its file list (`train.txt`, `val.txt` or `test.txt` from `md_processing.py`; never reshuffled), then track candidates (T5s, T5s and T4s, the ground truth from MDs matched to sims, or MDTransformer, by `--trackcands`) through 2–3, with plots.

Later: comparison at matched efficiency (tune score thresholds on the training set), and the decision rule.

## Decisions

| Date | Decision |
|---|---|
| 2026-11-14 | Track candidates are sets of hits, not MDs: a hit can be in several MDs, and T5s and models then share one path. Revisit if colleagues expect the MD model to report MDs. |
| 2026-11-14 | Closed 2026-11-15 (was open: whether LST's duplicate-cleaned T5s count). Decided when writing `performance.py`: all T5s by default, with `--drop-duplicate-cleaned` to try later (see the 2026-11-15 row). |
| 2026-11-14 | Fake and duplicate follow LST exactly (`write_lst_ntuple.cc`, `performance.cc`): the duplicate rate is over all track candidates. Check: reproduce `t5_isFake` and `t5_isDuplicate`. |
| 2026-11-14 | Closed (was open: which sims count for duplicates). Evaluate on nominal-mode ntuples. Matching and fakes use every sim, pileup included; duplicates count only stored sims (index < n_sims), which in nominal mode are the hard scatter. The code doesn't depend on the mode: on an all-sim ntuple every sim is stored, and the same code reproduces that file's flags. On 10 nominal events: 69863 / 69863 T5s agree with `t5_isFake`, `t5_isDuplicate` and `t5_simIdx`. |
| 2026-11-14 | Superseded 2026-11-17 (see that row). Hit truth comes from OT MDs only (pLS MDs skipped); hits with no sim are left out of the hit → sims map. |
| 2026-11-14 | Unmatched is written as `UNMATCHED = -999` (LST's value) but always tested as `sim < 0`, since LST code uses several negative values. |
| 2026-11-14 | Superseded 2026-11-17 (no matching in `performance.py`). Track candidates are matched one at a time (a Python loop); revisit if it's too slow. |
| 2026-11-14 | Matching must reproduce LST's `t5_simIdx` exactly, unless LST colleagues say it shouldn't. |
| 2026-11-14 | `best_sim` also reproduces LST's pMatched exactly: hits with no sim compete as one more "sim" (fraction 0 if they outnumber the best sim, or tie and appear first). Costs order dependence in that tie; never changes a match. On 10 events: 15534 / 15534 5-layer T5s agree with `t5_pMatched`. |
| 2026-11-14 | Rebuilt piece by piece with review; the previous version is kept outside the repo for comparison. |
| 2026-11-15 | A T5 track candidate is its 10 base hits (5 base MDs), as LST matches T5s; the extension-layer hits that `t5_hitIndices` appends are left out. Open: how to treat extension hits (asking colleagues). |
| 2026-11-15 | Superseded 2026-12-08 (cleaned T5s by default). All T5s are track candidates by default (focus on efficiency and fake rate). `trackcands_from_t5s(drop_duplicate_cleaned=True)` drops those removed by LST's T5-T5 duplicate cleaning (`t5_isDupBitmask` bits 1, 2), to try later. |
| 2026-11-15 | Track candidate hits are a numpy int array, shape (n_trackcands, n_hits_max), padded with `NO_HIT = -999`, so every `EventTrackCandidates` field is numpy. Strip padding (`hit >= 0`) before matching: a padded slot would count as a hit with no sim. T5s use exactly 10 base hits, so no padding yet. |
| 2026-11-15 | The manifest records LSTNtuple file names, not paths. The same inputs exist as all-sim ntuples (training) and nominal ntuples (evaluation), with the same names and event order. The harness joins `lstntuple_file` with the nominal directory it's given. Checked: one file entry by entry against both all-sim copies (100 / 100 entries agree on the number of MDs, the number of T5s and the sum of T5 pT), and 84 / 84 manifest events in 28 finished nominal files have as many OT MDs as their `.pt` files. |
| 2026-11-15 | Ground-truth check of the harness: `trackcands_from_mds_matched_to_sim` makes one track candidate per stored sim from the hits of its OT MDs with `md_simIdx` equal to the sim (both hits from it), optionally requiring `min_layers` unique `md_layer` values. Expect no fakes, and efficiency equal to the fraction of denominator sims with such an MD. A check from hits matched to sims (no MDs) would need per-hit LSTNtuple branches (each OT hit's sims and layer by LST hit index), which the LSTNtuple doesn't have: a change to `write_lst_ntuple.cc`, to raise with colleagues. |
| 2026-11-16 | Datasets are made of whole LSTNtuple files (agreed with Jade): `md_processing.py` shuffles the name-sorted files with the seed and cuts 70 / 15 / 15% of files into train / val / test (30 / 7 / 7 of 44). Each dataset has a file list (`train.txt`, `val.txt`, `test.txt`: one LSTNtuple file name per line, replacing the manifest on 2026-11-17), and the harness evaluates every entry of the listed files (`--file-list`, `--n-files`). No tuning set: thresholds are tuned on train, since the datasets are large and more can be produced. |
| 2026-11-17 | Each track candidate builder assigns its track candidates' sims from its own source, so sources of truth are never mixed: T5s take LST's `t5_simIdx`, and each ground-truth track candidate the sim it was built from. `performance.py` no longer matches hits to sims, and `md_truth.py` (`hit_sims_from_mds`) is deleted: its map covered only hits in OT MDs, not every hit as a global hit → sims map (LST's `matchedSimTrkIdxsAndFracs`) would, and the name hid that. The harness's own matching reproduced `t5_simIdx` for 4,851,284 / 4,851,284 T5s (660 events), and on one val file both T5 and ground-truth totals are unchanged; the T5 run takes 11 s instead of 51 s. `pmatched.py` stays for the MD model, whose hit → sims map should come from `md_anchor_simIdxs` / `md_other_simIdxs` (kept in `MD_COLUMNS`). |
| 2026-11-17 | Superseded 2026-12-05 (SimpleMDNet removed; MDTransformer is built and matched the same way). SimpleMDNet (`mdml/simple_mdnet.py`) is evaluated with `--trackcands simple_mdnet --simple-mdnet <simple_mdnet.pt>`. `performance.py` loads it once (on the CPU) and, per event, calls `SimpleMDNet.trackcands` on the event's `.pt` file from `md_processing.py`. The builder lives in `performance.py`, not `trackcands.py`, because `mdml` imports `harness.trackcands`. SimpleMDNet assigns its sims itself, with `pmatched.py` on a hit -> sims map built per track candidate from its own MDs (`.pt` `md_inner_simIdxs` / `md_outer_simIdxs`): complete for these track candidates, which are made only of those hits. This replaces the plan in the row above to use the LSTNtuple's `md_anchor_simIdxs` / `md_other_simIdxs`. First run, `epoch_4` with fake cut and eps each at 50% (chosen on val), one val file: efficiency 0.078, fake rate 0.829, duplicate rate 0.0001 (T5: 0.778, 0.018, 0.052). |
| 2026-11-18 | `trackcand_matching.py` is renamed `pmatched.py`, after LST's pMatched (the matched fraction, as in `t5_pMatched`), a name LST readers know. Its functions (`best_sim`, `matched_sim`) keep their names. |
| 2026-11-18 | `events.py` is folded into `performance.py`: its only function, `read_file_list`, was two lines and only `performance.py` calls it. Its tests stay in `test_harness.py`, which now imports `harness.performance` and so also needs `mdml`, `uproot` and `matplotlib`. The file lists hold LSTNtuple file names, not paths, for the reason in the 2026-11-15 manifest row. |
| 2026-12-05 | The harness moved from `transformer-oc/harness/` to `transformer-oc/mdml/harness/` (imports `mdml.harness.*`, run as `python3 -m mdml.harness.performance`): only MDML uses it, and the T3 ML work has its own harness. `EventTrackCandidates` is the only track-candidate container: `mdml/trackcands.py` builds it directly, and its copy `TrackCandidatesFromOneEvent` is deleted. SimpleMDNet is removed, so `--trackcands` is `t5`, `mds_matched_to_sim` or `md_transformer`. Output on the 100 validation events is unchanged, event by event. |
| 2026-12-08 | Track candidates removed by LST's duplicate cleaning are dropped by default, for T5s and T4s: bits 1 and 2 of `t5_isDupBitmask` and `t4_isDupBitmask`, from `Kernels.h`. For T5s, bit 1 is shared-hit cleaning within a module and bit 2 embedding cleaning. For T4s both are shared-hit cleaning, removing the lower `t4_displacedScore` (no T4 embedding): bit 1 within a module (≥ 5 of 8 hits), bit 2 across modules (≥ 4 hits). T5 cross-cleaning (bit 4: T5s against pT5s and pT3s) is not applied; for T4 cross-cleaning, see the 2026-12-09 row. `--keep-duplicate-cleaned` keeps every T5 and T4. `--trackcands t5_and_t4` evaluates T5s and T4s together, as LST's best guess at outer-tracker track candidates. The `nominal_pre6` LSTNtuples are CMSSW_20_1_0_pre6 with [SegmentLinking/cmssw#315](https://github.com/SegmentLinking/cmssw/pull/315) (the `md_*_hitIdx` and `md_*_simIdxs` branches) and [#325](https://github.com/SegmentLinking/cmssw/pull/325) applied. #325 gives T4 cross-cleaning its own bits (`|= 4` against T5s and pT5s, `|= 8` against pT3s, in `TrackCandidate.h` `CrossCleanT4`) and writes `t4_isDupBitmask`; without it, cross-cleaned T4s get `isDup = true` (bit 1, written as `t4_isDup`) and would be dropped as T4-T4 duplicates. T4 columns are read only for `t5_and_t4`, so `t5` still runs on the earlier LSTNtuples. T4 score is `1 - t4_fakeScore`; nLayers is 4. |
| 2026-12-08 | The efficiency denominator's pT cut is 0.9 GeV (`DENOMINATOR_PT_MIN`), not the 1 GeV of LST's `getDenomSimTrkType == 7`: colleagues say 0.9 GeV is the standard, as the default `--pt_cut` of LST's `lst_plot_performance.py` (CMSSW_20_1_0_pre6). The other type-7 cuts are unchanged. Re-measured the Performance references on the same 700 validation events: efficiencies drop by 0.8 points for T5s and 0.1–0.4 points for the ground truth (e.g. cleaned T5s 0.7873 → 0.7790, ground truth ≥1 layer 0.9191 → 0.9181); fake and duplicate rates are unchanged, as they don't use the denominator. |
| 2026-12-09 | T4s cross-cleaned by T5s or pT5s are dropped by default (`t4_isDupBitmask` bit 4 joins `T4_DUPLICATE_CLEANING_BITS`), and T4s cross-cleaned only by pT3s (bit 8) are kept, as [SegmentLinking/cmssw#325](https://github.com/SegmentLinking/cmssw/pull/325) defines the bits. Re-measured the Performance references on `nominal_pre6`, 700 validation events: cleaned T5s + T4s give 0.7853 ± 0.0021 efficiency and 0.0122 fake rate, against 0.7792 and 0.0079 for cleaned T5s. The ground-truth rows are unchanged. Commands: `scratch/mdtx/perfref_pre6/run.sh`. |
