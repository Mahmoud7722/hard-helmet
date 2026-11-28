# Hard Hat Detection with YOLOv8

A computer vision project for detecting hard hat compliance on construction sites, paired with an interactive Streamlit dashboard for model evaluation and live inference.

## Overview

Workplace safety monitoring relies on fast, reliable detection of personal protective equipment (PPE). This project fine-tunes a lightweight **YOLOv8n** model on a labeled hard hat dataset to distinguish between workers wearing helmets (`Mu`) and those without (`KoMu`).

The repository includes the training workflow, the trained model weights, evaluation artifacts, and a Streamlit web application to inspect performance metrics and run predictions on new images.

## Model Performance

The model was trained for 100 epochs on a Tesla T4 GPU using 3,785 training images and evaluated on 1,622 validation images (5,946 total instances).

| Class | Images | Instances | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All** | 1,622 | 5,946 | 0.938 | 0.936 | 0.961 | 0.644 |
| **Mu (Hard Hat)** | 1,493 | 4,486 | 0.951 | 0.946 | 0.972 | 0.648 |
| **KoMu (No Hard Hat)** | 292 | 1,460 | 0.925 | 0.926 | 0.950 | 0.640 |

**Inference Speed:** ~3.0 ms per image on GPU (640x640 input resolution).

## Dashboard Features

The Streamlit application (`app.py`) organizes the project into four sections:

- **Training Overview:** Class-level validation metrics, loss and metric progression curves across 100 epochs, and dataset label distribution.
- **Evaluation Curves:** Normalized and raw confusion matrices alongside Precision-Recall, F1, Precision, and Recall confidence curves.
- **Validation Predictions:** Side-by-side comparison of ground truth labels and model predictions across validation batches.
- **Live Inference:** Upload any JPG or PNG image to run real-time detection with an adjustable confidence threshold and an automatic class count summary.

## Repository Structure

```text
hard-hat-detection-yolov8/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── notebooks/
│   └── train_yolov8.ipynb
├── weights/
│   └── best.pt
└── assets/
    ├── results.png
    ├── labels.jpg
    ├── confusion_matrix.png
    ├── confusion_matrix_normalized.png
    ├── BoxPR_curve.png
    ├── BoxF1_curve.png
    ├── BoxP_curve.png
    ├── BoxR_curve.png
    ├── val_batch0_labels.jpg
    ├── val_batch0_pred.jpg
    ├── val_batch1_labels.jpg
    ├── val_batch1_pred.jpg
    ├── val_batch2_labels.jpg
    └── val_batch2_pred.jpg