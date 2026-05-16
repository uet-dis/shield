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

The project evaluates 2 domain-specific ICS datasets:

```text
├── CICModbus2023_shield/    # Experiments on the CIC-Modbus-2023 dataset
│   ├── code/                # Jupyter Notebooks for data processing and model evaluation
│   ├── data/                # Cleaned and split train/test data
│   ├── labeling/            # Scripts and notebooks for data labeling
│   ├── matrix/              # Confusion matrix evaluation results
│   └── models/              # Trained model weights and checkpoints
└── DNP3_shield/             # Experiments on the DNP3 Intrusion Detection dataset
    ├── code/                # Jupyter Notebooks for data processing and model evaluation
    ├── data/                # Cleaned and split train/test data
    ├── matrix/              # Confusion matrix evaluation results
    └── models/              # Trained model weights and checkpoints
```

## 📊 Datasets
- **CIC-Modbus-2023:** Modbus/TCP traffic.
- **DNP3 Intrusion Detection Dataset:** DNP3-based ICS/SCADA communication.
*(Raw data was preprocessed into `.csv` files stored in the `data` directory of each respective dataset).*

## ✍️ Authors
- **Hung T. Nguyen:** 22024519@vnu.edu.vn
- **Tuyen T. Nguyen:** tuyennt@cybersecurity.vn
- **Hoa N. Nguyen:** hoa.nguyen@vnu.edu.vn

Department of Information Systems, VNU University of Engineering and Technology, Vietnam National University, Hanoi.
