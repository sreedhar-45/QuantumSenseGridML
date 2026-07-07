# QuantumSenseGrid-ML

A complete PyTorch implementation of **QuantumSenseGrid-ML: A Quantum-Inspired Machine Learning Framework for Anomaly Detection in Next-Generation Smart Energy Grids**.

The code implements an end-to-end smart-grid anomaly detection pipeline:

1. smart-grid data loading and preprocessing,
2. sliding-window generation,
3. graph construction and normalized adjacency generation,
4. Conv1D-GRU temporal encoding,
5. two-layer graph convolutional embedding learning,
6. quantum-inspired RBF kernel boundary scoring,
7. VQC-inspired embedding autoencoder reconstruction scoring,
8. calibrated dual-view anomaly score fusion,
9. threshold-based alert generation,
10. baseline comparison, ablation, and publication-ready figures.

## Quick Start

```bash
pip install -r requirements.txt
python run_train.py
python run_evaluate.py
python run_ablation.py
python run_inference.py
```

The first run tries to download the UCI Individual Household Electric Power Consumption dataset. If downloading is unavailable, the code automatically falls back to a realistic synthetic smart-grid dataset, so the repository remains runnable offline.

## Project Structure

```text
QuantumSenseGridML/
  configs/default.yaml
  src/
    data_loader.py
    preprocessing.py
    graph_builder.py
    models.py
    quantum_anomaly.py
    training.py
    evaluation.py
    baselines.py
    visualization.py
    utils.py
  run_train.py
  run_evaluate.py
  run_ablation.py
  run_inference.py
  saved_models/
  results/
  figures/
```

## Dataset Modes

Set `dataset` in `configs/default.yaml`:

- `uci`: UCI IHEPC smart-meter data, with automatic synthetic fallback.
- `ieee118`: IEEE-118-like synthetic bus-level grid data with topology-aware graph construction.

## Model

The implemented model follows the paper methodology:

- **Temporal Encoder:** Conv1D + GRU.
- **Graph Encoder:** two normalized graph convolution layers.
- **Kernel Branch:** RBF similarity to normal embedding prototypes.
- **VQC-Inspired Branch:** dense encoder-decoder with latent qubit-like bottleneck.
- **Fusion:** calibrated weighted score fusion.

## Outputs

After execution, the following files are generated:

- `saved_models/stgnn_encoder.pt`
- `saved_models/vqc_autoencoder.pt`
- `saved_models/kernel_scorer.pkl`
- `saved_models/metadata.json`
- `results/proposed_metrics.json`
- `results/baseline_metrics.json`
- `results/ablation_metrics.json`
- `figures/stgnn_loss.png`
- `figures/vqc_autoencoder_loss.png`
- `figures/anomaly_scores.png`
- `figures/roc_curve.png`
- `figures/pr_curve.png`
- `figures/confusion_matrix.png`
- `figures/ablation_f1.png`

## Notes

The implementation is fully classical and does not require quantum hardware. The term quantum-inspired refers to kernel-style high-dimensional similarity reasoning and VQC-style compressed latent feature mixing implemented using conventional neural networks.
