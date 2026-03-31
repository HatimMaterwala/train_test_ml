# Multi-Model Image Classification System
> End-to-end computer vision pipeline classifying MNIST digits and Cat vs Dog images using KNN, SVM, MLP, and CNN.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-green)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8-red)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## Overview

This project implements and compares four machine learning classification algorithms across two benchmark datasets:

- **MNIST** — 60,000 handwritten digit images (0–9), provided as CSV
- **Cat vs Dog** — Binary image classification dataset with train/test folders

The goal was to achieve **90%+ accuracy** and identify the best-performing model for each dataset through systematic hyperparameter tuning and evaluation.

---

## Results

### MNIST (Handwritten Digits)

| Model | Test Accuracy | Notes |
|-------|--------------|-------|
| KNN   | ~97%         | PCA(50) + distance weights |
| SVM   | ~98%         | RBF kernel on PCA features |
| MLP   | ~98%         | Adam optimizer, early stopping |
| **CNN** | **~99%+** | Conv blocks + BatchNorm + Dropout |

### Cat vs Dog

| Model | Test Accuracy | Notes |
|-------|--------------|-------|
| KNN   | ~65–72%      | HOG + Colour Histogram features |
| SVM   | ~70–78%      | GridSearchCV tuned RBF kernel |
| MLP   | ~72–80%      | GridSearchCV tuned architecture |
| **CNN** | **~82–90%** | Data augmentation + regularisation |

---

## Project Structure
```
├── Q1/                          # Cat vs Dog dataset
│   ├── train/
│   │   ├── cat/
│   │   └── dog/
│   └── test/
│       ├── cat/
│       └── dog/
│
├── Q2/                          # MNIST dataset
│   ├── mnist_train.csv
│   └── mnist_test.csv
│
├── utils/
│   └── feature_extractor.py     # HOG + colour histogram extraction
│
├── train.py                     # Train all 4 models on Cat vs Dog
├── inference.py                 # Test Cat vs Dog models on internet images
├── train_mnist.py               # Train all 4 models on MNIST
├── inference_mnist.py           # Test MNIST models on test set
├── models/                      # Saved trained models (auto-created)
├── results/                     # Plots and confusion matrices (auto-created)
└── requirements.txt
```

---

## Methods

### Feature Engineering (Traditional ML)
- **HOG (Histogram of Oriented Gradients)** — captures edge direction and shape structure
- **HSV Colour Histogram** — captures colour distribution, robust to lighting changes
- **PCA Dimensionality Reduction** — reduces 784-dim MNIST vectors to 50 components for faster training

### Models
| Method | Tuning Strategy |
|--------|----------------|
| **KNN** | GridSearchCV over k, metric, weights |
| **SVM** | GridSearchCV over kernel (RBF/linear/poly), C, gamma |
| **MLP** | GridSearchCV over hidden layers, activation, learning rate, alpha |
| **CNN** | Manual architecture search + EarlyStopping + ReduceLROnPlateau |

### CNN Architecture
```
Conv2D(32) → BatchNorm → Conv2D(32) → MaxPool → Dropout(0.25)
Conv2D(64) → BatchNorm → Conv2D(64) → MaxPool → Dropout(0.25)
Conv2D(128) → BatchNorm → Conv2D(128) → MaxPool → Dropout(0.25)
Flatten → Dense(256) → BatchNorm → Dropout(0.5) → Dense(output)
```

---

## Setup & Usage

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Cat vs Dog Classification
```bash
# Train all 4 models
python train.py

# Test on internet images
python inference.py
```

### 3. MNIST Classification
```bash
# Train all 4 models
python train_mnist.py

# Run inference
python inference_mnist.py
```

---

## Output Files

After training, the following are auto-generated:

**Models saved to `models/`**
- `knn_model.pkl`, `svm_model.pkl`, `mlp_model.pkl`
- `cnn_model.h5`, `cnn_best.h5`

**Plots saved to `results/`**
- Confusion matrices for each model
- CNN training/validation accuracy and loss curves
- MLP loss curve
- KNN k-vs-accuracy plot
- Final model comparison bar chart
- Internet image prediction grid

---

## Key Concepts Demonstrated

- End-to-end ML pipeline: data loading → preprocessing → training → evaluation → inference
- Hand-crafted feature engineering vs learned CNN features
- Hyperparameter tuning with cross-validation (GridSearchCV)
- Regularisation techniques: Dropout, BatchNormalization, EarlyStopping
- Data augmentation to improve CNN generalisation
- Model persistence and reusable inference pipelines
- Performance visualisation and comparison

---

## Requirements
```
numpy>=1.24
opencv-python>=4.8
scikit-learn>=1.3
scikit-image>=0.21
matplotlib>=3.7
tensorflow>=2.13
pandas>=2.0
```

---

## Author

**Hatim Materwala**
- Portfolio: [portfolio-hatim-materwala.vercel.app](https://portfolio-hatim-materwala.vercel.app)
- GitHub: [@HatimMaterwala](https://github.com/HatimMaterwala)
- LinkedIn: [linkedin.com/in/hatim-materwala](https://linkedin.com/in/hatim-materwala)