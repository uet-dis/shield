# SHIELD pipeline - experiment protocol (fixed on 2026-12-12 BEFORE any test evaluation)

Purpose: one audited pipeline for all datasets.
Rule 0: every choice (model, K, MI parameters, routing, view) is made on the training partition only.
        Test partitions are read once, by the analysis scripts. All results are reported, good or bad.

## Data
- CIC-Modbus-2023: the same 17,134 flows as the paper. Scenario = label x platform x capture day.
- DNP3: the same 7,326 flows as the paper. Scenario = label.
- IEC-104 (new): 6,828 flows, 12 original labels. Scenario = label. No tuning specific to this dataset.

## Partitions
- MAIN: the paper's own 70/30 stratified chronological partition (CIC, DNP3: the very same rows). IEC-104: same rule.
- EW5: 5-fold expanding window. Each scenario is cut into 6 consecutive blocks; fold k trains on blocks 1..k, tests on k+1.
- EW5-XDAY (CIC only): same, but blocks are cut per label x platform across days, so test days follow training days.
- INNER VALIDATION: last 20% of every training scenario. Used for early stopping, model selection, MI parameters.
- After selection, the chosen configuration is refitted on the whole training partition (rounds/epochs fixed beforehand).

## Pool and levels
- Learners: ET, RF, XGB, CatBoost, LightGBM, MLP, TabNet, FT-Transformer, hyper-parameters as in the paper.
- Views: S = static; T = static + temporal descriptors; E = static + GRU embedding; TE = all.
- S1 flat/S. S2 hierarchical/S. S3 hierarchical/TE. S4 = fusion of the top-K of the S and TE pools.
- Selection metric: macro-F1 on the inner validation, all datasets.
- No model-specific multiplier of any kind. Same MI code and same parameter grid for all datasets.

## Metrics
Acc, F1-macro, DR (macro recall), FAR (macro one-vs-rest FPR, as in the paper) and BFAR = benign flows raised as alerts.

## Statistics
5 seeds on MAIN; 5 folds on EW5. Exact McNemar and paired bootstrap (10,000) on MAIN,
Wilcoxon signed-rank over folds x datasets, Holm correction.

# Frozen choices (2026-12-12 13:05 server time, BEFORE any test score was read)
All numbers below are inner-validation macro-F1 of MAIN, seed 42 (CIC / DNP3 / IEC-104 / mean). Expert ranking and
reliability are cross-fitted: estimated on one half (in time) of every validation scenario, scored on the other half.
The CIC pool lacked FTT on view TE and two of the four sequence experts of L3_SCADA at that moment.

1. Timing tolerance delta_jitter = 1 ms. Mean over six learner/view pairs, CIC: 1 us 93.05, 100 us 93.71, 1 ms 93.79,
   10 ms 93.68, 100 ms 93.64 (clean); under 1 ms jitter 92.47, 93.24, 93.43, 93.47, 93.52. DNP3 and IEC-104 keep 1 s (clock).
2. Segmentation: the adaptive rule of the paper with the calibrated boundary. A plain time-out, fixed length and no
   segmentation are within noise on validation; this is reported as an ablation result.
3. Window of the sequence experts W = 50 (mean over nets: DNP3 .878/.880/.885, IEC .880/.898/.928 for W = 10/20/50).
   The flat sequence BASELINES use their own best window per dataset and net, chosen on the same validation part.
4. Pool S+TE+Q. Sequence experts are added to the pool of the first series (S+TE): MI 96.62/89.25/88.84 -> 96.62/94.30/95.94.
5. K = 5 (K = 3 94.99, K = 5 95.62, K = 7 95.61).
6. MI: alpha = 0, beta = 0.2, gamma = 0.8, T = 0.02, lambda = 0. Weights of the first series (.4,.4,.2), T = .1: 94.34;
   SV 93.68; HV 92.77. Reliability per claimed class 95.62, one global reliability per expert 94.21.
   The margin-confidence term and the adaptive temperature did not help and are removed.
7. Routing: soft (95.62, same as hard on validation); chosen for its behaviour under context errors.
8. No test partition was read for any of these choices.

# First test read and amendments (2026-12-12 13:15 server time)
The MAIN test partition of DNP3 and IEC-104 (seed 42) was read for the first time after the freeze above.
Result: on DNP3 the frozen pool S+TE+Q scores 80.95 / 77.54 (Acc / F1), the static pool S 84.95 / 83.37. The inner validation
part (last 20% of the training period) had ranked the pools the other way round. Single neural experts also change a lot
when they are refitted without a validation set (TabNet/S on DNP3: 82.98 before, 44.85 after refitting).
CIC had not been read at that moment.

Per-class view of that result (read at the same time): the context experts raise MITM_DOS from 70.5 to 100 % recall but confuse two
pairs of near-identical commands (ENUMERATE/INFO, INIT_DATA/STOP_APP). On the inner validation part the same experts separate
these pairs, because that part directly follows the fitting period. Their reliability is therefore over-estimated.

Consequences. The frozen configuration stays in every table ("inner"). Two changes of the TRAINING PROCEDURE are examined. Their outcome is
decided only on expanding-window folds 2 and 3 of seed 42, whose test blocks lie inside the training partition of MAIN (up to 4/6 of
every scenario against 70 %; checked by assertion). Written down at 13:20, before any expanding-window score was read:
A. Source of expert ranking and of per-class reliability: inner = inner validation (as frozen); fc = forward-chained folds inside the
   training partition (MAIN: EW folds 1-3; EW/EWX fold k: folds 1..k-1; fold 1 has no earlier fold and uses inner); both = pooled.
B. Refit policy of neural experts: refit / none / mean of the two models.
Criterion: mean macro-F1 of the fused hierarchical system (K = 5, frozen MI weights) over folds 2-3 and the three datasets, pool S+TE+Q.
The pool itself (S, S+TE, S+TE+Q) is compared with the same criterion. One setting for all datasets. No test row of MAIN is used.
Both changes were motivated by a test result of one seed and are reported as such in the paper, together with
the results of the configuration frozen before the test was read.

# FT-Transformer (2026-12-12 13:25)
FT-Transformer stays a static baseline (S1) but is no longer an expert of the fused pool. Reason: cost. It needs about two thirds of the GPU
time of a run and is the slowest expert at inference. Effect on the fused hierarchical system (pool S+TE+Q, MI, inner validation, cross-fitted):
DNP3 94.09 -> 93.66 (seed 42), 92.59 -> 92.59 (seed 43); IEC-104 95.27 -> 95.27, 95.67 -> 95.67; CIC 96.86 -> 96.90. Decided on validation only.

# Decision on rules A and B (2026-12-12 13:55 server time, before any CIC test score of MAIN was read)
Criterion as written above, mean macro-F1 over folds 2-3 of CIC, DNP3 and IEC-104, pool S+TE+Q, K = 5, MI (results/amend2.json):
  refit policy (source inner): refit 85.82, mean of the two models 85.19, no refit 84.54                        -> B: refit stays.
  source of ranking and reliability (refit): inner 85.82, forward-chained 85.60, pooled 85.54                   -> A: inner stays.
  (the mixed variant, ranking inner and reliability pooled, was also computed: 86.18. The gain of 0.36 points over six folds is not
   larger than the fold-to-fold noise, and mixing was not part of rule A. It is not adopted.)
  pool (refit, inner, MI): S 77.35, S+TE 84.34, S+TE+Q 85.82                                                    -> the pool stays.
Result: the configuration frozen before the first test read is kept without any change, for all datasets. Nothing was changed because of a test score.

# Secondary analysis added after the first test read (2026-12-12 13:40)
stream.py: the trained MAIN systems are run on the continuous stream (every flow in time order, as a sensor sees it) instead of the stream of the test
partition alone. Only test flows are scored; no retraining, no selection, labels never enter. Motivation: in the partition stream the flows that
belong to training are missing, so gaps, segments and windows of a test flow are computed on a thinned stream. An embargo removes test flows with a
training flow of the same scenario in their window. The primary protocol stays the partition stream; this analysis is labelled as secondary everywhere.

# Post-hoc work, 2026-12-12 evening (all after test results were known, reported as such)
- stream_sv.py / sv.sh: secondary stream analysis repeated for DNP3 seeds 43-46 with retrained models (tag _sv). Result over seeds 42-46, complete
  pool with MI: F1 75.50 -> 83.35 (embargo 74.39 -> 82.42), benign flows with an alert 24.2 % -> 45.5 %; static pool 83.53 and 15.7 %.
- resel.py: rows S2 and S4 of Table 4 recomputed from the stored models of the first version. Every choice uses the validation score only
  (S4: the five best models on validation); the constant factor for CatBoost was removed.

# First series for IEC-104 (2026-12-13, written before any of these runs was started)
Tables 3 and 4 get IEC-104 rows. The code of the first version (notebooks 2-6 of CIC, which has three levels) is run on the IEC-104 partition of Table 2 with seed 42.
Rules, fixed beforehand:
- Segmentation and gap features: cell of the DNP3 notebook (gaps in seconds), because the clock of IEC-104 has the same resolution of one second. GRU, models and hierarchy: CIC notebooks.
- S2 and S3: the model of each level is the one chosen on validation by the notebook. S4: the five best context-aware models on validation, MI weights of the first series (same rule as for CIC). The static pool is
  computed for information only. "Best S1" is the best static baseline of the row group, as in the other two datasets.
- Trees are trained on the CPU (the GPU is occupied); CatBoost and XGBoost use the CPU versions of the same algorithms. Nothing else is changed. Results are reported whatever they are.
Known beforehand: the second-series results of IEC-104 (Tables 5 and 6).
- Technical change after the first start (no S2-S4 result had been produced): Level 2 of IEC-104 has two contexts, so the models of this level use the binary objective, as the notebook already does for every level with two classes.
