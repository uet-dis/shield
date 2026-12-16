# SHIELD pipeline (CIC-Modbus-2023, DNP3, IEC-104)

One pipeline for the three datasets. Every choice is made on the training partition. `PROTOCOL.md` records when each choice was fixed and what had been read before it.

| Path | Content |
| --- | --- |
| `code/` | all scripts (run them from this folder) |
| `frozen.json` | final configuration, the same for all datasets |
| `PROTOCOL.md` | experiment protocol and decision log |
| `results/` | all scores (JSON) |
| `results/pred/` | test predictions of every system (`<dataset>_<protocol>_f<fold>_s<seed>.npz`) |
| `results/first_series_iec/` | first series (original notebooks) run on IEC-104 |
| `figures/` | figures |
| `cache/` | created by the scripts, not in the repository: split indices and the probabilities of every expert (`cache/<dataset>/<protocol>/f<fold>_s<seed>/`) |
| `requirements.txt` | package versions used for the results |

## Data
The scripts read the processed files of the three dataset folders (pull them with DVC, see the main README):
- `CICModbus2023_shield/data/train_final_cleaned.csv`, `test_final_cleaned.csv`
- `DNP3_shield/data/dnp3_train_70_time_order.csv`, `dnp3_test_30_time_order.csv` (unscaled), and the published partition `CICFlowMeter_Training_Balanced.csv`, `CICFlowMeter_Testing_Balanced.csv`
- `IEC104_shield/data/iec104_CICFLOWMETER_train_final.csv`, `iec104_CICFLOWMETER_test_final.csv`

The background-traffic experiment (`extract_bg.py`, `bg.py`) also needs the unlabelled CIC-Modbus-2023 flows (`unlabel_lv.csv`, several GB, not in the repository): `python extract_bg.py <path to unlabel_lv.csv>`.

Protocols: `main` (70/30 chronological, seeds 42-46), `ew` (expanding window, folds 1-5), `ewx` (expanding window across days, CIC-Modbus-2023 only), `random` (seed 42).

## Reproduce
```
cd code
python run.py --ds cic --protocol main --fold 0 --seed 42     # context, tree and MLP/TabNet/FTT experts
python seqrun.py --ds cic --protocol main --fold 0 --seed 42 --nets LSTM,CNNLSTM,FlowTrans,CNNTrans --probs all --win 50
python allcomplete.py                    # lists runs that are still missing
python report.py main,ew,ewx,random      # results/scores.json, results/pred/
python sig.py; python errprop.py; python merged.py; python norefit.py; python seg_test.py; python ts_table.py; python leak_dup.py
python stream.py cic,dnp3,iec; python perturb.py <dataset>; python cross.py; python bg.py AB; python cic1s_eval.py
OMP_NUM_THREADS=8 python deploy.py <dataset> cpu|cuda
python figs.py timing
python resel.py                          # first series: S2 and S4 from the stored models of the original notebooks, selected on validation
python first_iec.py prep|kfold|base|hier|ctx   # first series for IEC-104 -> results/first_series_iec/
python pubjson.py > ../results/published.json  # scores on the published train/test files of DNP3 and IEC-104
bash sv.sh                               # DNP3 seeds 43-46 with stored models and the uninterrupted stream
```
`<dataset>` is `cic`, `dnp3` or `iec`. Run `run.py` and `seqrun.py` for every dataset, protocol, fold and seed that `allcomplete.py` lists.

Notes:
- Import scikit-learn before torch. `SHIELD_DEV=cpu` runs the networks on the CPU.
- `resel.py` and `first_iec.py` execute cells of the notebooks in `CICModbus2023_shield/code/` and `DNP3_shield/code/`; `resel.py` also needs the stored models (`models/`, pulled with DVC).
- Row S2 for CIC-Modbus-2023 is taken from the original notebook (validation-selected variant).
- Scripts named `dev_*`, `amend*`, `seg_cmp.py`, `seg_dev.sh`, `delta_dev.py` and `fc.py` document the choices made on validation data (see `PROTOCOL.md`); they are not needed to reproduce the results. `show.py`, `pairs.py` and `pubchk.py` only print summaries.
