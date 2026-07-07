````markdown
# QuantumSenseGrid-ML: Quantum-Inspired Machine Learning Framework for Smart Grid Anomaly Detection

QuantumSenseGrid-ML is a complete Python implementation of a **quantum-inspired spatio-temporal machine learning framework** for anomaly detection in next-generation smart energy grids. The framework integrates temporal deep learning, graph neural networks, kernel-based anomaly scoring, and VQC-inspired reconstruction learning to detect abnormal grid behavior from smart meter and power system data.

The implementation supports preprocessing, graph construction, model training, anomaly scoring, evaluation, ablation analysis, baseline comparison, visualization, and inference.

---

# Overview

Modern smart energy grids generate high-dimensional, time-varying, and topology-dependent data from smart meters, feeders, substations, distributed energy resources, and power system buses. Conventional anomaly detection models often process measurements as independent time series and may fail to capture spatial propagation, non-stationary behavior, missing data, and subtle cyber-physical disturbances.

QuantumSenseGrid-ML addresses these limitations through a modular pipeline:

```text
Raw Smart Grid Data
        │
        ▼
Data Preprocessing
        │
        ▼
Sliding Window Generation
        │
        ▼
Graph Construction
        │
        ▼
Conv1D + GRU Temporal Encoder
        │
        ▼
Graph Convolution Network Encoder
        │
        ▼
Quantum-Inspired Dual-View Anomaly Scoring
        │
        ▼
Alert Generation
```

The framework detects anomalies using two complementary scoring branches:

1. Quantum-inspired RBF kernel boundary scoring
2. VQC-inspired autoencoder reconstruction scoring

The final anomaly score is computed using calibrated score fusion.

---

# Key Features

- End-to-end smart grid anomaly detection pipeline
- UCI Individual Household Electric Power Consumption dataset support
- Synthetic fallback dataset for quick testing
- Synthetic anomaly injection for controlled experiments
- Sliding-window time-series preprocessing
- Logical and correlation-based graph construction
- Conv1D-GRU temporal encoder
- Graph convolutional network encoder
- Quantum-inspired RBF kernel anomaly branch
- VQC-inspired autoencoder reconstruction branch
- Fusion-based anomaly scoring
- Threshold calibration using validation data
- Baseline models for comparison
- Ablation study support
- Node-level and global anomaly detection
- Evaluation metrics and 600-dpi visualizations
- Inference script for trained models
- Google Colab-compatible implementation

---

# Project Structure

```text
QuantumSenseGridML/
│
├── configs/
│   └── default_config.yaml
│
├── data/
│   └── README.md
│
├── figures/
│
├── results/
│
├── saved_models/
│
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
│
├── run_train.py
├── run_evaluate.py
├── run_inference.py
├── requirements.txt
└── README.md
```

---

# Methodology

QuantumSenseGrid-ML follows a multi-stage anomaly detection workflow.

---

## 1. Data Preprocessing

The raw smart grid time-series data are cleaned, resampled, normalized, and transformed into fixed-length sliding windows.

Operations include:

- Missing value imputation using forward and backward filling
- Feature normalization using training statistics
- Sliding window generation
- Train/validation/test splitting
- Synthetic anomaly injection

---

## 2. Graph Construction

The framework converts windowed measurements into graph-structured inputs.

For household energy datasets:

- Appliances or logical features become graph nodes.

For power-grid datasets:

- Smart meters
- Feeders
- Transformers
- Grid buses

can all be represented as graph nodes.

Edges are constructed using:

- Physical connectivity
- Correlation relationships
- Logical neighborhood information

The adjacency matrix is normalized before graph convolution.

---

## 3. Spatio-Temporal GNN Encoder

Temporal modeling is performed using:

```text
Conv1D
      ↓
GRU
      ↓
Temporal Embedding
      ↓
Graph Convolution Layers
      ↓
Topology-aware Node Embedding
```

The Conv1D extracts local temporal patterns.

The GRU models long-term dependencies.

The Graph Convolution Network captures spatial propagation across connected nodes.

---

## 4. Quantum-Inspired Kernel Scoring

Node embeddings are compared against normal operating embeddings using an RBF kernel.

Similarity is computed as:

\[
K(x_i,x_j)=\exp\left(-\gamma\|x_i-x_j\|^2\right)
\]

Lower similarity indicates a higher anomaly score.

---

## 5. VQC-Inspired Reconstruction Scoring

A classical encoder-decoder network inspired by variational quantum circuits compresses and reconstructs the learned embeddings.

Reconstruction error is computed as:

\[
S_{reconstruction}
=
||X-\hat X||^2
\]

Higher reconstruction error implies abnormal system behavior.

---

## 6. Score Fusion

The final anomaly score is

\[
S_{final}
=
\alpha S_{kernel}
+
(1-\alpha)S_{reconstruction}
\]

where

- \(S_{kernel}\) = Kernel anomaly score
- \(S_{reconstruction}\) = Reconstruction error
- \(\alpha\) = Fusion weight

Threshold calibration is performed using validation data.

---

# Installation

Clone the repository:

```bash
git clone https://github.com/your-username/QuantumSenseGridML.git
cd QuantumSenseGridML
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment.

### Windows

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Requirements

Main dependencies:

- Python 3.9+
- NumPy
- Pandas
- Scikit-learn
- PyTorch
- NetworkX
- SciPy
- Matplotlib
- tqdm
- PyYAML
- psutil

Install:

```bash
pip install -r requirements.txt
```

---

# Dataset

The implementation supports the **UCI Individual Household Electric Power Consumption** dataset.

Dataset:

```text
https://archive.ics.uci.edu/ml/datasets/individual+household+electric+power+consumption
```

Expected filename:

```text
household_power_consumption.txt
```

Place inside:

```text
data/
```

If unavailable, QuantumSenseGrid-ML automatically generates a synthetic smart-grid dataset for demonstration.

---

# Quick Start

## Train the Model

Run:

```bash
python run_train.py
```

This performs:

- Dataset loading
- Data cleaning
- Normalization
- Sliding-window creation
- Synthetic anomaly injection
- Graph construction
- STGNN training
- Autoencoder training
- Kernel fitting
- Threshold calibration
- Model saving

Outputs:

```text
saved_models/
results/
figures/
```

---

## Evaluate

Run:

```bash
python run_evaluate.py
```

This will:

- Load saved models
- Compute anomaly scores
- Fuse anomaly branches
- Apply threshold
- Compute evaluation metrics
- Generate figures and tables

---

## Inference

Run:

```bash
python run_inference.py
```

This will:

- Load trained models
- Process unseen data
- Compute anomaly score
- Produce anomaly decision
- Generate alert status

---

# Configuration

Configuration file:

```text
configs/default_config.yaml
```

Example:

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

synthetic_anomaly_ratio: 0.1
```

Configurable parameters include:

- Window length
- Sliding stride
- Batch size
- Epochs
- Learning rate
- Embedding dimension
- Latent dimension
- Dropout
- Fusion weight
- Threshold percentile
- Synthetic anomaly ratio

---

# Evaluation Metrics

The framework reports:

- Accuracy
- Precision
- Recall
- F1-score
- AUROC
- AUPRC
- False Alarm Rate
- Confusion Matrix
- Detection Delay
- Inference Latency
- Memory Usage

---

# Baseline Models

The repository includes:

- Isolation Forest
- One-Class SVM
- Local Outlier Factor
- LSTM Reconstruction Model
- GRU Reconstruction Model
- Reconstruction-only Model
- Kernel-only Model
- Proposed QuantumSenseGrid-ML

---

# Ablation Study

Supported experiments include:

- Full QuantumSenseGrid-ML
- Without Kernel Branch
- Without Reconstruction Branch
- Kernel-only
- Reconstruction-only
- Without Graph Topology
- Without Fusion
- Without Temporal Smoothing

---

# Output Files

## Results

```text
results/
│
├── metrics.csv
├── anomaly_scores.csv
├── baseline_results.csv
└── ablation_results.csv
```

---

## Figures

```text
figures/
│
├── training_loss.png
├── roc_curve.png
├── pr_curve.png
├── confusion_matrix.png
├── anomaly_score_timeline.png
├── baseline_comparison.png
└── ablation_comparison.png
```

---

## Saved Models

```text
saved_models/
│
├── stgnn_encoder.pt
├── vqc_autoencoder.pt
├── kernel_scorer.pkl
├── scaler.pkl
└── config.json
```

---

# Reproducibility

QuantumSenseGrid-ML supports reproducible experimentation through:

- Fixed random seed
- Saved configuration files
- Deterministic train/validation/test split
- Saved checkpoints
- Training logs
- Evaluation logs
- CSV result exports
- Synthetic fallback data generation

Default random seed:

```text
42
```

---

# Suggested Experimental Setup

| Parameter | Value |
|-----------|-------|
| Dataset | UCI IHEPC |
| Window Length | 60 |
| Stride | 10 |
| Train / Validation / Test | 70 / 15 / 15 |
| Synthetic Anomaly Ratio | 10–20% |
| Embedding Dimension | 64 |
| Latent Dimension | 16 |
| GNN Layers | 2 |
| Batch Size | 32 |
| Epochs | 50 |
| Optimizer | Adam |
| Learning Rate | 0.001 |

---

# Citation

If you use this implementation in academic research, please cite:

```text
QuantumSenseGrid-ML:
A Quantum-Inspired Machine Learning Framework
for Anomaly Detection in Next-Generation Smart Energy Grids
```

---

# Code Availability Statement

The complete implementation of QuantumSenseGrid-ML, including preprocessing scripts, graph construction, spatio-temporal graph neural networks, quantum-inspired anomaly scoring, evaluation, ablation analysis, baseline comparison, inference, and visualization modules, is provided in this repository to ensure reproducibility and facilitate future smart grid research.

---

# License

This project is released for academic and research use.

Users are free to modify and extend the implementation with proper citation of the original work.

---

# Contact

For questions, suggestions, collaborations, or bug reports, please contact the project authors or open an issue in the repository.

---

## Repository Highlights

- Complete end-to-end implementation
- Modular Python codebase
- Reproducible experiments
- Quantum-inspired anomaly detection
- Spatio-temporal graph learning
- Baseline comparisons
- Ablation studies
- High-quality visualizations
- Google Colab support
- Easily extensible for future smart grid research
````
