# Project Introduction

This project reproduces the E-LSTM framework proposed by Arbaoui et al. (2024) for battery State of Health (SOH) forecasting using the MIT-Stanford battery degradation dataset. The work includes a full reproduction pipeline—data loading from `.mat` files, SOH smoothing and normalization, auto-encoder training for feature encoding, and 5-fold cross-validation of the LSTM forecaster under both random and cell-wise splits. In addition to the reproduction, we implement a CNN-LSTM baseline and compare all models against the original paper's reported metrics (MAE, MSE, RMSE, MAPE) using mean ± standard deviation across folds. All experiments are reproducible via the provided notebook and tagged release `d3-final`.

## Environment & Data Setup
- **Platform:** Google Colab / Kaggle
- **Hardware:** NVIDIA T4 GPU (Recommended)
- **Framework:** TensorFlow 2.21.0
- **Libraries:** `h5py`, `scipy`, `scikit-learn`, `matplotlib`

Download the MIT battery dataset via Kaggle CLI:
```bash
!kaggle datasets download -d rickandjoe/mit-battery-degradation-dataset
!unzip mit-battery-degradation-dataset.zip
