# QuantumSenseGrid-ML: Quantum-Inspired Machine Learning Framework for Smart Grid Anomaly Detection

> **A complete Python implementation of a quantum-inspired spatio-temporal machine learning framework for anomaly detection in next-generation smart energy grids.**

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-red.svg)
![License](https://img.shields.io/badge/License-Academic-green.svg)

Zenodo home : sreedhar-45/QuantumSenseGridML

Releases
[DOI: 10.5281/zenodo.21246266](https://zenodo.org/records/21246266)

## Table of Contents

- Overview
- Key Features
- Project Structure
- Methodology
- Installation
- Requirements
- Dataset
- Quick Start
- Configuration
- Evaluation Metrics
- Baseline Models
- Ablation Study
- Output Files
- Reproducibility
- Experimental Setup
- Citation
- Code Availability
- License
- Contact

---

## Overview

QuantumSenseGrid-ML integrates temporal deep learning, graph neural networks (GCNs), kernel-based anomaly scoring, and a VQC-inspired reconstruction network to detect abnormal behavior in smart grids from smart meter and power system data.

### Pipeline

```text
Raw Smart Grid Data
      │
      ▼
Data Preprocessing
      │
      ▼
Sliding Windows
      │
      ▼
Graph Construction
      │
      ▼
Conv1D + GRU Encoder
      │
      ▼
Graph Convolution Network
      │
      ▼
Quantum-Inspired Dual-View Anomaly Scoring
      │
      ▼
Alert Generation
```

The final anomaly score is computed as:

```text
S_final = α × S_kernel + (1 − α) × S_reconstruction
```

---

## Key Features

- End-to-end smart grid anomaly detection
- UCI IHEPC dataset support
- Synthetic fallback dataset
- Sliding-window preprocessing
- Graph construction
- Conv1D-GRU temporal encoder
- Graph Convolutional Network encoder
- Quantum-inspired RBF kernel scoring
- VQC-inspired reconstruction scoring
- Fusion-based anomaly detection
- Baseline comparisons
- Ablation studies
- Node-level and global anomaly detection
- 600-DPI publication-quality visualizations
- Google Colab compatible

---

## Project Structure

```text
QuantumSenseGridML/
├── configs/
│   └── default_config.yaml
├── data/
├── figures/
├── results/
├── saved_models/
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── graph_builder.py
│   ├── models.py
│   ├── quantum_anomaly.py
│   ├── training.py
│   ├── evaluation.py
│   ├── baselines.py
│   ├── visualization.py
│   └── utils.py
├── run_train.py
├── run_evaluate.py
├── run_inference.py
├── requirements.txt
└── README.md
```

---

## Methodology

1. Data preprocessing
2. Graph construction
3. Conv1D-GRU temporal encoding
4. Graph neural network spatial encoding
5. Quantum-inspired RBF kernel anomaly scoring
6. VQC-inspired reconstruction learning
7. Fusion-based anomaly score generation

---

## Installation

```bash
git clone https://github.com/your-username/QuantumSenseGridML.git
cd QuantumSenseGridML

python -m venv venv

# Windows
venv\Scripts\activate

# Linux/macOS
source venv/bin/activate

pip install -r requirements.txt
```

---

## Requirements

- Python 3.9+
- NumPy
- Pandas
- Scikit-learn
- PyTorch
- SciPy
- NetworkX
- Matplotlib
- tqdm
- PyYAML
- psutil

---

## Dataset

**UCI Individual Household Electric Power Consumption**

Expected file:

```text
data/household_power_consumption.txt
```

If unavailable, a synthetic smart-grid dataset is generated automatically.

---

## Quick Start

### Train

```bash
python run_train.py
```

### Evaluate

```bash
python run_evaluate.py
```

### Inference

```bash
python run_inference.py
```

---

## Configuration

```yaml
window_length: 60
stride: 10
batch_size: 32
epochs: 50
learning_rate: 0.001
embedding_dim: 64
latent_dim: 16
fusion_alpha: 0.5
threshold_percentile: 95
```

---

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- AUROC
- AUPRC
- False Alarm Rate
- Detection Delay
- Inference Latency
- Memory Usage

---

## Baseline Models

- Isolation Forest
- One-Class SVM
- Local Outlier Factor
- LSTM Reconstruction
- GRU Reconstruction
- Reconstruction-only
- Kernel-only
- QuantumSenseGrid-ML

---

## Ablation Study

- Full Model
- Without Kernel Branch
- Without Reconstruction Branch
- Kernel Only
- Reconstruction Only
- Without Graph
- Without Fusion
- Without Temporal Smoothing

---

## Output Files

```text
results/
├── metrics.csv
├── anomaly_scores.csv
├── baseline_results.csv
└── ablation_results.csv

figures/
├── training_loss.png
├── roc_curve.png
├── pr_curve.png
├── confusion_matrix.png
├── anomaly_score_timeline.png
├── baseline_comparison.png
└── ablation_comparison.png

saved_models/
├── stgnn_encoder.pt
├── vqc_autoencoder.pt
├── kernel_scorer.pkl
├── scaler.pkl
└── config.json
```

---

## Reproducibility

- Fixed random seed (42)
- Deterministic data split
- Saved checkpoints
- Saved configuration
- CSV exports
- Training logs
- Evaluation logs

---

## Suggested Experimental Setup

| Parameter | Value |
|-----------|-------|
| Dataset | UCI IHEPC |
| Window | 60 |
| Stride | 10 |
| Split | 70/15/15 |
| Batch Size | 32 |
| Epochs | 50 |
| Optimizer | Adam |
| Learning Rate | 0.001 |

---

## Citation

```text
QuantumSenseGrid-ML: A Quantum-Inspired Machine Learning Framework
for Anomaly Detection in Next-Generation Smart Energy Grids
```

---

## Code Availability

The repository contains the complete implementation including preprocessing, graph construction, model training, quantum-inspired anomaly scoring, evaluation, visualization, inference, baseline comparison, and ablation analysis.

---

## License

Released for academic and research purposes.

---

## Contact

Please contact the project authors or open a GitHub issue for questions, suggestions, or collaborations.
