# 🛡️ SHIELD: Leakage-Aware Temporal and Hierarchical Learning for Threat Detection in Critical Industrial Infrastructure

This repository contains the source code, data, and documentation for the research paper **"SHIELD: Leakage-Aware Temporal and Hierarchical Learning for Threat Detection in Critical Industrial Infrastructure"**.

## 📖 Introduction
**SHIELD** (*Sequential and Hierarchical Inference Ensemble for Leakage-Aware Detection*) is an advanced threat detection framework for Industrial Control Systems (ICS) and Critical Industrial Infrastructure. 

This framework addresses major practical challenges:
- **Temporal Leakage Prevention:** Utilizes a Stratified Chronological Splitting method instead of traditional random splitting, providing a more objective model evaluation.
- **Temporal Context Representation:** Captures consecutive behavioral sequences by combining static information, local temporal gaps, and sequential embeddings.
- **Hierarchical Detection:** Decomposes the detection process into levels: Anomaly Detection -> Platform Identification -> Fine-grained Attack Classification.
- **Mutual Inference-driven Ensemble:** Adaptively combines Machine Learning (GBT) and Deep Learning models based on model confidence and consensus.

## 📂 Directory Structure

The project evaluates 3 domain-specific ICS datasets:

```text
.
├── CICModbus2023_shield/                               # Experiments on the CIC-Modbus-2023 dataset
│   ├── code/                                           # Jupyter Notebooks for data processing and model evaluation
│   │   ├── 1_data_split_and_preprocessing.ipynb        # Data splitting and chronological preprocessing
│   │   ├── 2_kfold_baseline.ipynb                      # Baseline experiments using K-Fold Cross Validation
│   │   ├── 3_baseline_with_correct_time_order.ipynb    # Chronological baseline experiments
│   │   ├── 4_hierarchical.ipynb                        # Hierarchical threat detection models
│   │   ├── 5_context-aware_hierarchical.ipynb          # Context-aware hierarchical classification
│   │   └── 6_SHIELD.ipynb                              # Proposed SHIELD framework implementation
│   ├── data/                                           # Split and preprocessed data (tracked via DVC)
│   │   ├── Labeled_CICMODBUS2023_lv.csv                # Labeled CIC-Modbus-2023 dataset
│   │   ├── test_EXTERNAL_cleaned.csv                   # Cleaned test data for EXTERNAL traffic
│   │   ├── test_IED_cleaned.csv                        # Cleaned test data for IED traffic
│   │   ├── test_SCADA_cleaned.csv                      # Cleaned test data for SCADA traffic
│   │   ├── test_final_cleaned.csv                      # Complete cleaned test set
│   │   ├── train_EXTERNAL_cleaned.csv                  # Cleaned train data for EXTERNAL traffic
│   │   ├── train_IED_cleaned.csv                       # Cleaned train data for IED traffic
│   │   ├── train_SCADA_cleaned.csv                     # Cleaned train data for SCADA traffic
│   │   └── train_final_cleaned.csv                     # Complete cleaned training set
│   ├── data.dvc                                        # DVC tracking pointer for the data directory
│   ├── labeling/                                       # Scripts and notebooks for flow extraction and labeling
│   │   ├── ModbusDataset/                              # Dataset parsing helper scripts
│   │   ├── Labeling_lv.ipynb                           # Notebook for labeling SCADA/IED/EXTERNAL traffic
│   │   └── flowExtract.sh                              # Bash script for network flow extraction
│   ├── matrix/                                         # Confusion matrix results for evaluated models
│   │   ├── SHIELD/                                     # SHIELD confusion matrices
│   │   ├── baseline/                                   # Baseline chronological split matrices
│   │   ├── context_hierarchical/                       # Context-aware hierarchical matrices
│   │   ├── hierarchical/                               # Hierarchical threat detection matrices
│   │   └── k-fold/                                     # Standard K-fold cross validation matrices
│   ├── models/                                         # Trained model files and checkpoints (tracked via DVC)
│   │   ├── baseline/                                   # Baseline model checkpoints
│   │   ├── context_hierarchical/                       # Context-aware hierarchical model checkpoints
│   │   └── hierarchical/                               # Hierarchical threat detection model checkpoints
│   ├── models.dvc                                      # DVC tracking pointer for the models directory
│   └── overlap_feature_label_confusion_matrix/         # Feature overlap and label confusion analysis
│       ├── output/                                     # Visual results of feature-label overlap analysis
│       └── overlap_feature_label_confusion_matrix.ipynb # Notebook analyzing overlapping features and labels
│
├── DNP3_shield/                                        # Experiments on the DNP3 Intrusion Detection dataset
│   ├── code/                                           # Jupyter Notebooks for data processing and model evaluation
│   │   ├── 1_data_split_and_preprocessing.ipynb        # Chronological 70/30 split per label (unscaled)
│   │   ├── 2_kfold_baseline.ipynb                      # Baseline experiments using 5-fold stratified cross validation
│   │   ├── 3_scaled_preprocessing.ipynb                # Robust-scaled chronological split used by notebooks 4-7
│   │   ├── 4_baseline_with_correct_time_order.ipynb    # Chronological split GBT baseline
│   │   ├── 5_router_specialist.ipynb                   # Router-specialist hierarchical classification
│   │   ├── 6_trident_lite.ipynb                        # Lightweight TRIDENT model implementation
│   │   ├── 7_gmi_trident_load.ipynb                    # Loading and evaluating DNP3 models
│   │   └── overlap_label_analysis.ipynb                # Feature-level overlap analysis between classes
│   ├── data/                                           # Preprocessed train/test data (tracked via DVC)
│   │   ├── CICFlowMeter_Testing_Balanced.csv           # Balanced test traffic extracted via CICFlowMeter (published partition)
│   │   ├── CICFlowMeter_Training_Balanced.csv          # Balanced training traffic extracted via CICFlowMeter (published partition)
│   │   ├── dnp3_feature_scaler.joblib                  # Scaler object for feature normalization
│   │   ├── dnp3_merged_sorted_by_time.csv              # Full dataset sorted chronologically (scaled)
│   │   ├── dnp3_test_30_time_order.csv                 # 30% chronological split test set (unscaled)
│   │   ├── dnp3_train_70_time_order.csv                # 70% chronological split training set (unscaled)
│   │   ├── dnp3_test_30_time_order_scaled.csv          # 30% chronological split test set (scaled, notebooks 4-7)
│   │   ├── dnp3_train_70_time_order_scaled.csv         # 70% chronological split training set (scaled, notebooks 4-7)
│   │   └── kfold_random_results.csv                    # Evaluation results for random k-fold
│   ├── data.dvc                                        # DVC tracking pointer for the data directory
│   ├── matrix/                                         # Confusion matrix results for evaluated models
│   │   ├── GBT_baseline/                               # GBT baseline confusion matrices
│   │   ├── TRIDENT/                                    # TRIDENT framework confusion matrices
│   │   ├── gmi_load_only/                              # GMI model evaluation confusion matrices
│   │   ├── k-fold/                                     # Standard K-fold cross validation matrices
│   │   └── router_specialist_lv1_label/                # Router-specialist classifier matrices
│   ├── models/                                         # Trained model weights and checkpoints (tracked via DVC)
│   │   ├── GBT_baseline/                               # GBT baseline models
│   │   ├── TRIDENT/                                    # TRIDENT model checkpoints
│   │   └── router_specialist_lv1_label/                # Router-specialist model checkpoints
│   ├── models.dvc                                      # DVC tracking pointer for the models directory
│   ├── overlap_feature_label_confusion_matrix/         # Feature overlap and label confusion analysis
│   └── results/overlap_label_analysis/                 # Output of overlap_label_analysis.ipynb
│
├── IEC104_shield/                                      # Experiments on the IEC 60870-5-104 (IEC-104) dataset
│   ├── code/                                           # Jupyter Notebooks for data processing and model evaluation
│   │   ├── 2_preprocessing.ipynb                       # Chronological 70/30 split per label
│   │   ├── 3_kfold_random_baseline.ipynb               # Baseline experiments using 5-fold stratified cross validation
│   │   ├── 4_baseline_with_correct_time_order.ipynb    # Chronological split baselines
│   │   ├── 5_router_specialist.ipynb                   # Router-specialist hierarchical classification
│   │   ├── 6_trident_lite.ipynb                        # Lightweight TRIDENT model implementation
│   │   ├── label_stats_by_csv.ipynb                    # Label distribution statistics
│   │   ├── overlap_label_analysis.ipynb                # Feature-level overlap analysis between classes
│   │   └── rf_label_grouping.ipynb                     # Label grouping (lv1, lv2) with Random Forest
│   ├── data/                                           # Processed data (tracked via DVC)
│   │   ├── iec104_CICFLOWMETER_train_final.csv         # Published training partition (CICFlowMeter features)
│   │   ├── iec104_CICFLOWMETER_test_final.csv          # Published test partition (CICFlowMeter features)
│   │   ├── iec104_merged_sorted_by_time.csv            # Full dataset sorted chronologically
│   │   ├── iec104_train_70_time_order.csv              # 70% chronological split training set
│   │   ├── iec104_test_30_time_order.csv               # 30% chronological split test set
│   │   └── first_series/                               # Chronological split in the CIC-Modbus-2023 notebook format (SHIELD_pipeline/scripts/6_first_series/first_iec.py)
│   ├── data.dvc                                        # DVC tracking pointer for the data directory
│   ├── matrix/                                         # Confusion matrix results for evaluated models
│   ├── models/                                         # Trained models (tracked via DVC)
│   ├── models.dvc                                      # DVC tracking pointer for the models directory
│   └── results/                                        # Result tables (CSV) of the notebooks
│
├── SHIELD_pipeline/                                    # One pipeline for all three datasets (see SHIELD_pipeline/README.md)
│   ├── shield/                                         # Library: data loading, temporal context, learners, fusion, metrics
│   ├── scripts/                                        # 1_train, 2_evaluate, 3_ablation, 4_robustness, 5_deployment, 6_first_series, 7_figures
│   ├── results/                                        # Scores (JSON) and test predictions, grouped like the scripts
│   ├── figures/                                        # Figures
│   ├── frozen.json                                     # Final configuration, the same for all datasets
│   └── requirements.txt                                # Package versions
│
└── README.md                                           # Repository documentation and instructions
```

## 📊 Datasets
- **CIC-Modbus-2023:** Modbus/TCP traffic.
- **DNP3 Intrusion Detection Dataset:** DNP3-based ICS/SCADA communication.
- **IEC 60870-5-104 Intrusion Detection Dataset:** IEC-104-based ICS/SCADA communication.
*(Raw data was preprocessed into `.csv` files stored in the `data` directory of each respective dataset).*

## 📦 Data & Model Versioning (DVC)

To keep this repository lightweight, all large datasets (`data/` directories) and trained model weights/checkpoints (`models/` directories) are versioned and managed using **Data Version Control (DVC)** with a remote storage backup hosted on Google Drive.

### 🚀 Pulling Data and Models

To retrieve the datasets and trained models and populate your local workspace, follow these steps:

1. **Install DVC** with Google Drive support:
   ```bash
   pip install "dvc[gdrive]"
   ```

2. **Pull all data and models**:
   From the root of the repository, run the following command:
   ```bash
   dvc pull
   ```
   *(Note: On the first run, DVC may prompt you to authenticate via a browser link to grant access to the Google Drive remote storage).*

3. **Pulling specific subsets** (Optional):
   If you only wish to pull the data or models for a specific project/experiment, you can navigate to the respective directory and pull individually:
   
   * **CIC-Modbus-2023 experiments:**
     ```bash
     cd CICModbus2023_shield
     dvc pull data.dvc      # Pulls the Modbus datasets
     dvc pull models.dvc    # Pulls the Modbus trained models
     ```
   
   * **DNP3 experiments:**
     ```bash
     cd DNP3_shield
     dvc pull data.dvc      # Pulls the DNP3 datasets
     dvc pull models.dvc    # Pulls the DNP3 trained models
     ```

   * **IEC-104 experiments:**
     ```bash
     cd IEC104_shield
     dvc pull data.dvc      # Pulls the IEC-104 datasets
     dvc pull models.dvc    # Pulls the IEC-104 trained models
     ```

## 🔁 Reproducing the Results
The notebooks in each `*_shield/code/` folder are run in numerical order from inside that folder (all paths are relative).
The unified pipeline for all three datasets is in `SHIELD_pipeline/`; see `SHIELD_pipeline/README.md` for the layout and the commands.

## ✍️ Authors
- **Hung T. Nguyen:** 22024519@vnu.edu.vn
- **Tuyen T. Nguyen:** tuyennt@cybersecurity.vn
- **Hoa N. Nguyen:** hoa.nguyen@vnu.edu.vn

Department of Information Systems, VNU University of Engineering and Technology, Vietnam National University, Hanoi.
