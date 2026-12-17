# SARGL

**Semantic-Aligned Relation-Aware Graph Self-Supervised Learning for Social Bot Detection**

## Overview

SARGL is a multi-modal graph self-supervised learning framework for social bot detection. It integrates user profile information, behavioral features, tweet content, user descriptions, and heterogeneous social relationships to learn robust user representations.

The framework consists of four key components:

- **Multi-Modal Representation Learning:** Integrates profile, behavioral, and tweet features.
- **Relation-Aware Graph Learning:** Employs relation-aware GraphSAGE to capture explicit and implicit social relationships.
- **Semantic Fusion and Alignment:** Incorporates user description semantics into graph representations.
- **BYOL-Based Self-Supervised Learning:** Enhances representation learning through two-view self-distillation and positive-relation consistency.

The implementation supports mini-batch training with layer-wise neighborhood sampling.

## Project Structure

SARGL/
├── SARGL_model.py       # Model architecture
├── SARGL_train.py       # Training and evaluation
├── data/
│   └── processed/
│       ├── cresci-2015/
│       └── twibot-20/
└── experiments/         # Experimental results and checkpoints

## Requirements

- Python 3.9+
- PyTorch
- NumPy
- Pandas
- scikit-learn

## Datasets

The implementation supports:

- Cresci-2015
- TwiBot-20

## Configuration

Key default parameters:

| Parameter | Value |
|---|---:|
| Hidden dimension | 128 |
| Projection dimension | 128 |
| GNN layers | 3 |
| Neighborhood fanouts | [5, 5, 5] |
| Batch size | 256 |
| Learning rate | 0.0001 |
| Dropout | 0.3 |
| EMA momentum | 0.996 |

Additional parameters can be configured through command-line arguments.

## Evaluation Metrics

The model is evaluated using Accuracy, Precision, Recall, F1-score, Average Precision (AP), ROC-AUC, and Confusion Matrix.

