# SHIELD pipeline (CIC-Modbus-2023, DNP3, IEC-104)

One pipeline for the three datasets: the same code, the same configuration (`frozen.json`) and the same selection rules. Every choice is made on the training partition (inner validation = last 20 % of every training scenario); test partitions are read only by the evaluation scripts.

## Layout
```text
SHIELD_pipeline/
├── shield/                    # Library (imported by every script)
│   ├── paths.py               # Folders of the repository
│   ├── data.py                # Dataset loaders, chronological / expanding-window / random partitions
│   ├── context.py             # Causal temporal context: streaming segmentation, gap descriptors, GRU encoder
│   ├── models.py              # Base learners (ET, RF, XGB, CatBoost, LightGBM, MLP, TabNet, FT-Transformer)
│   ├── seqnets.py             # Sequence baselines (LSTM, CNN-LSTM, flow Transformer, CNN-Transformer)
│   ├── anal.py                # Stored probabilities -> fusion (MI), hierarchical decoding, metrics
│   ├── systems.py             # Every system of the paper, built from stored experts
│   ├── stats.py               # McNemar, paired bootstrap, Wilcoxon, Holm
│   ├── noise.py               # Perturbations of a flow stream (jitter, loss, background)
│   ├── infer.py               # A trained system run on an arbitrary flow stream
│   └── online.py              # Record-by-record execution with constant memory
├── scripts/
│   ├── 1_train/               # run.py (context + tabular experts), seqrun.py (sequence experts), allcomplete.py, sv.sh
│   ├── 2_evaluate/            # report.py (scores, predictions), sig.py, errprop.py, merged.py, pubjson.py, show.py
│   ├── 3_ablation/            # seg_test.py, ts_table.py, norefit.py, cic1s_eval.py
│   ├── 4_robustness/          # perturb.py, stream.py, stream_sv.py, extract_bg.py, bg.py, cross.py
│   ├── 5_deployment/          # deploy.py
│   ├── 6_first_series/        # resel.py, first_iec.py (original notebooks, see below)
│   ├── 7_figures/             # figs.py (timing figure)
│   ├── data_checks/           # leak_dup.py, pairs.py, pubchk.py, pub_index.py, benign_dnp3.py
│   └── selection/             # validation-only experiments behind frozen.json (dev_*, amend*, fc, delta_dev, seg_cmp, seg_dev.sh)
├── results/
│   ├── predictions/           # test predictions of every system: <dataset>_<protocol>_f<fold>_s<seed>.npz
│   ├── main/                  # scores.json (all systems, all runs), significance.json, errprop.json, merged.json, published.json
│   ├── ablation/              # segmentation, raw timestamp, refit, 1 s clock
│   ├── robustness/            # timing perturbation, continuous stream, background traffic, cross-protocol transfer
│   ├── deployment/            # latency, throughput and memory (CPU / CUDA)
│   ├── first_series/          # resel.json, iec/ (original notebooks run on IEC-104)
│   ├── data_checks/           # leak_dup.json (near-duplicates between train and test), pub_index.json (DNP3 row indices), benign_dnp3.json (flagged benign DNP3 flows)
│   └── selection/             # validation scores behind frozen.json
├── figures/                   # SHIELD.pdf/png (architecture), timing.pdf/png
├── frozen.json                # final configuration, the same for all datasets
└── requirements.txt           # package versions used for the results
```
`cache/` (split indices and the probabilities of every expert, several GB) and `logs/` are created by the scripts and are not in the repository.

## Data
The scripts read the processed files of the dataset folders (pull them with DVC, see the main README):
- `CICModbus2023_shield/data/train_final_cleaned.csv`, `test_final_cleaned.csv`
- `DNP3_shield/data/dnp3_train_70_time_order.csv`, `dnp3_test_30_time_order.csv` (unscaled), and the published partition `CICFlowMeter_Training_Balanced.csv`, `CICFlowMeter_Testing_Balanced.csv`
- `IEC104_shield/data/iec104_CICFLOWMETER_train_final.csv`, `iec104_CICFLOWMETER_test_final.csv`

The background-traffic experiment also needs the unlabelled CIC-Modbus-2023 flows (`unlabel_lv.csv`, several GB, not in the repository).

## Configuration (`frozen.json`)
Pool S+TE+Q (static view, static + temporal + embedding view, sequence experts), top K = 5 experts per level, window W = 50, soft routing, per-class reliability, MI weights alpha = 0, beta = 0.2, gamma = 0.8, temperature 0.02, ranking on the inner validation, neural experts refitted on the whole training partition. FT-Transformer is a baseline only.

Protocols: `main` (70/30 chronological per scenario, seeds 42-46), `ew` (expanding window, folds 1-5), `ewx` (expanding window across days, CIC-Modbus-2023 only), `random` (seed 42).

## Reproduce
Scripts can be run from any folder. `<ds>` is `cic`, `dnp3` or `iec`.
```bash
S=SHIELD_pipeline/scripts
# 1. train every run listed by allcomplete.py (dataset x protocol x fold x seed)
python $S/1_train/run.py --ds cic --protocol main --fold 0 --seed 42
python $S/1_train/seqrun.py --ds cic --protocol main --fold 0 --seed 42 --nets LSTM,CNNLSTM,FlowTrans,CNNTrans --probs all --win 50
python $S/1_train/allcomplete.py
# 2. evaluation (first scripts that read test labels)
python $S/2_evaluate/report.py main,ew,ewx,random
python $S/2_evaluate/sig.py; python $S/2_evaluate/errprop.py; python $S/2_evaluate/merged.py
python $S/2_evaluate/pubjson.py > SHIELD_pipeline/results/main/published.json
# 3. ablations
python $S/3_ablation/seg_test.py; python $S/3_ablation/ts_table.py; python $S/3_ablation/norefit.py; python $S/3_ablation/cic1s_eval.py
# 4. robustness
python $S/4_robustness/perturb.py <ds>; python $S/4_robustness/stream.py cic,dnp3,iec; bash $S/1_train/sv.sh
python $S/4_robustness/extract_bg.py <path to unlabel_lv.csv>; python $S/4_robustness/bg.py AB; python $S/4_robustness/cross.py
# 5. deployment cost
OMP_NUM_THREADS=8 python $S/5_deployment/deploy.py <ds> cpu|cuda
# 6. first series (original notebooks)
python $S/6_first_series/resel.py
python $S/6_first_series/first_iec.py prep|kfold|base|hier|ctx
# 7. figures
python $S/7_figures/figs.py timing
# data checks
python $S/data_checks/leak_dup.py; python $S/data_checks/pub_index.py; python $S/data_checks/benign_dnp3.py
```
Notes:
- `SHIELD_DEV=cpu` runs the networks on the CPU. Import scikit-learn before torch.
- `report.py`, `errprop.py`, `perturb.py`, `stream*.py`, `bg.py` and `deploy.py` refuse to run without `frozen.json`.
- `resel.py` and `first_iec.py` execute cells of the notebooks in `CICModbus2023_shield/code/` and `DNP3_shield/code/`; `resel.py` also needs the stored models (`models/`, pulled with DVC). Row S2 for CIC-Modbus-2023 is taken from the original notebook (validation-selected variant).
- `scripts/selection/` reads inner-validation scores only; it documents how `frozen.json` was chosen and is not needed to reproduce the results.
