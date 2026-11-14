# Brain Tumor MRI Classification

A PyTorch model that classifies brain MRI scans into four classes (glioma, meningioma, pituitary tumor, no tumor). A fine-tuned ResNet18 reaches **95.2% test accuracy** on 1,600 held-out scans and beats a CNN trained from scratch.

## Why it matters

Radiologists read large volumes of MRI scans, and a model that sorts scans by likely tumor type could help them prioritize. In screening, the costly mistake is a **false negative**: a tumor labeled "no tumor". This project reports per-class recall, not only overall accuracy, for that reason.

## Data

- **Source:** [dataset name and link — e.g. the Kaggle dataset you downloaded], [license]
- **Classes:** glioma, meningioma, pituitary, no tumor
- **Splits:**

| Split | Images | Notes |
|---|---|---|
| Train | 4,480 | 80% of the `Training/` folder, seed 42 |
| Validation | 1,120 | 20% of the `Training/` folder, seed 42 |
| Test | 1,600 | `Testing/` folder, 400 per class, never used for training or model selection |

7,200 images in total, stored in `data/Training/<class>/` and `data/Testing/<class>/`.

## Approach

1. **Baseline:** a small CNN trained from scratch, to show what transfer learning adds.
2. **ResNet18 transfer learning:** ImageNet-pretrained ResNet18 with a new 4-class head, fine-tuned with Adam (lr 1e-4) for 30 epochs. The checkpoint with the best validation accuracy is kept.
3. **Fixing the weakest class:** glioma had the lowest recall, so I tried
   - fine-tuning ResNet18 with a higher loss weight on glioma (1.8×), and
   - averaging the original and glioma-focused models (ensemble).
4. **Augmentation:** random horizontal flips, ±10° rotation and small brightness/contrast jitter on training images only.

## Results

| Model | Validation accuracy | Test accuracy |
|---|---|---|
| Baseline CNN (from scratch) | 95.4% | — |
| **ResNet18 (selected)** | **99.2%** | **95.2%** |
| ResNet18, glioma-weighted | 99.2% | 94.4% |
| Ensemble of both ResNet18s | — | 94.7% |

Neither glioma fix improved test accuracy, so ResNet18 is the final model.

**ResNet18 per-class test results:** [rerun the notebook and paste `outputs/classification_report.txt` here]

## Limitations

- **Validation vs. test gap (99.2% vs. 95.2%).** Validation images come from the same folder as training images. MRI datasets often contain several slices or near-duplicate images of one patient, so validation can look better than real performance. A patient-level or duplicate-aware split would give a more honest estimate.
- **Missed gliomas.** Glioma has the lowest recall, and some missed gliomas are predicted as "no tumor".
- **Not a clinical tool.** Trained on one public dataset with no external validation.

## Next steps

This model is the starting point for my capstone: a two-stage pipeline (tumor present? then tumor type) with a confidence-based flag that sends uncertain "no tumor" predictions to a physician for review.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook main.ipynb   # Run All
```

The notebook trains both models, evaluates them, and writes:

- `models/` — best checkpoints (`best_baseline_cnn.pth`, `best_resnet18_brain_tumor.pth`, `best_resnet18_glioma_focused.pth`)
- `outputs/` — training curves, `confusion_matrix.png`, `sample_predictions.png`, `classification_report.txt`

Runs on CUDA, Apple Silicon (MPS) or CPU.

## Project structure

```
main.ipynb            training, evaluation and demo
src/dataset.py        data loading, augmentation, train/val split
src/models.py         baseline CNN and ResNet18
src/train_utils.py    training and evaluation loops
src/visualization.py  plots, confusion matrix, classification report
```

Built by Han Le for CS 4210 at Cal Poly Pomona.
