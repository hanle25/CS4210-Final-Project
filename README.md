# Multiclass Brain Tumor Classification from MRI Images

## Project Overview

This project classifies brain MRI images into four classes:

- glioma
- meningioma
- notumor
- pituitary

The project uses two deep learning models:

1. Baseline CNN trained from scratch
2. ResNet18 transfer learning model

The main notebook is:

```text
brain_tumor_classification_final_project.ipynb
```

## Dataset Structure

```text
brain-tumor-mri-classification/
├── data/
│   ├── Testing/
│   │   ├── glioma/
│   │   ├── meningioma/
│   │   ├── notumor/
│   │   └── pituitary/
│   └── Training/
│       ├── glioma/
│       ├── meningioma/
│       ├── notumor/
│       └── pituitary/
```

The dataset is already divided into Training and Testing folders.

## Required Packages

Install the required packages with:

```bash
pip install -r requirements.txt
```

## How to Run

Open the notebook:

```text
brain_tumor_classification_final_project.ipynb
```

Then run all cells from top to bottom.

The notebook will:

1. Load the MRI dataset from the `data` folder
2. Preprocess and normalize images
3. Split training data into training and validation sets
4. Train a baseline CNN model
5. Train a ResNet18 transfer learning model
6. Evaluate the model using accuracy, precision, recall, F1-score, and confusion matrix
7. Save model files in the `models` folder
8. Save result images and reports in the `outputs` folder

## Main Files

```text
brain_tumor_classification_final_project.ipynb
```

This is the main notebook for training, evaluation, and demo.

```text
src/dataset.py
```

Contains dataset loading and preprocessing code.

```text
src/models.py
```

Contains the baseline CNN and ResNet18 model code.

```text
src/train_utils.py
```

Contains training and evaluation functions.

```text
src/visualization.py
```

Contains plotting, confusion matrix, and prediction visualization functions.

## Output Files

After running the notebook, the project will create files such as:

```text
models/best_baseline_cnn.pth
models/best_resnet18_brain_tumor.pth
outputs/baseline_cnn_loss.png
outputs/baseline_cnn_accuracy.png
outputs/resnet18_loss.png
outputs/resnet18_accuracy.png
outputs/confusion_matrix.png
outputs/sample_predictions.png
outputs/classification_report.txt
```

## Author
Han Le  
CS 4210 Final Project
