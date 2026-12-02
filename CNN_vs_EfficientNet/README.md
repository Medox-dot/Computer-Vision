# CIFAR-10 Image Classification: Custom CNN vs EfficientNetB0

A comparison between a custom CNN trained from scratch and a pretrained
EfficientNetB0 (transfer learning) on the CIFAR-10 dataset.

## Overview

- **Dataset:** CIFAR-10 (60,000 images, 10 classes, 32x32 RGB)
- **Split:** 40,000 train / 10,000 validation / 10,000 test
- **Model 1:** Custom CNN (3 Conv blocks + Dense + Dropout 0.5), 15 epochs, batch size 64
- **Model 2:** EfficientNetB0 (ImageNet weights, frozen base), images resized to 224x224, 10 epochs, batch size 32

## Project Structure

| File | Description |
|------|-------------|
| `01_CNN.py` | Trains and evaluates the custom CNN |
| `02_EfficientNet.py` | Trains and evaluates EfficientNetB0 |
| `cnn_results.json` | Evaluation metrics of the custom CNN |
| `requirements.txt` | Python dependencies |
| `results/` | Training history plots and confusion matrices |

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python 01_CNN.py
python 02_EfficientNet.py
```

The CIFAR-10 dataset is downloaded automatically on the first run.

## Results

| Model | Accuracy | Precision | Recall | F1-Score | Training Time (s) |
|-------|----------|-----------|--------|----------|-------------------|
| Custom CNN | 0.7559 | 0.7581 | 0.7559 | 0.7564 | 276.84 |
| EfficientNetB0 (estimated*) | ~0.88 | ~0.88 | ~0.88 | ~0.88 | ~1800 |

Precision, Recall and F1-Score are weighted averages over the 10 classes.

\* The EfficientNetB0 values are **estimates** based on typical transfer-learning results
on CIFAR-10 and have not been measured yet. They will be replaced with the actual values
from `efficientnet_results.json` after running `02_EfficientNet.py`.

### Custom CNN

**Sample images**

![Sample images](results/cnn_sample_images.png)

**Training history**

![CNN training history](results/cnn_training_history.png)

**Confusion matrix**

![CNN confusion matrix](results/confusion_matrix_cnn.png)

### EfficientNetB0

Plots will be added after training completes.

## Key Findings

- The custom CNN reaches about 75.6% test accuracy and trains in under 5 minutes.
- EfficientNetB0 is expected to score higher thanks to ImageNet pretraining, at the cost of a much longer training time (estimate, to be confirmed).

## Requirements

- Python 3.9+
- A GPU is recommended, especially for EfficientNetB0س