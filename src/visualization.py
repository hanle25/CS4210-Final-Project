from pathlib import Path

import math
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

def denormalize(img):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return img.cpu() * std + mean

def show_sample_images(dataloader, class_names, num_images=12):
    images, labels = next(iter(dataloader))

    num_images = min(num_images, len(images))

    cols = 4
    rows = math.ceil(num_images / cols)

    plt.figure(figsize=(12, 3 * rows))

    for i in range(num_images):
        img = denormalize(images[i]).permute(1, 2, 0).numpy()
        img = np.clip(img, 0, 1)

        plt.subplot(rows, cols, i + 1)
        plt.imshow(img)
        plt.title(class_names[labels[i]])
        plt.axis("off")

    plt.tight_layout()
    plt.show()

def plot_history(history, title, output_dir="outputs"):
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="Training Loss")
    plt.plot(epochs, history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title + " Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(output_dir / f"{title.lower().replace(' ', '_')}_loss.png", dpi=300)
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_acc"], label="Training Accuracy")
    plt.plot(epochs, history["val_acc"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(title + " Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig(output_dir / f"{title.lower().replace(' ', '_')}_accuracy.png", dpi=300)
    plt.show()

def save_classification_report(y_true, y_pred, class_names, output_dir="outputs"):
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    report = classification_report(y_true, y_pred, target_names=class_names)
    print(report)

    with open(output_dir / "classification_report.txt", "w") as f:
        f.write(report)

def show_confusion_matrix(y_true, y_pred, class_names, output_dir="outputs"):
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    fig, ax = plt.subplots(figsize=(8, 8))
    disp.plot(values_format="d", ax=ax)
    plt.title("Confusion Matrix - Brain Tumor Classification")
    plt.xticks(rotation=45)
    plt.savefig(output_dir / "confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.show()

def show_predictions(model, dataset, class_names, device, output_dir="outputs", num_images=12):
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    model.eval()

    indices = random.sample(range(len(dataset)), min(num_images, len(dataset)))

    cols = 4
    rows = math.ceil(len(indices) / cols)

    plt.figure(figsize=(12, 3 * rows))

    for plot_idx, dataset_idx in enumerate(indices):
        image_tensor, true_label_idx = dataset[dataset_idx]
        image_input = image_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(image_input)
            probabilities = torch.softmax(output, dim=1)
            confidence, pred_idx = torch.max(probabilities, 1)

        img = denormalize(image_tensor).permute(1, 2, 0).numpy()
        img = np.clip(img, 0, 1)

        true_label = class_names[true_label_idx]
        pred_label = class_names[pred_idx.item()]
        confidence_score = confidence.item()

        plt.subplot(rows, cols, plot_idx + 1)
        plt.imshow(img)
        plt.title(
            f"True: {true_label}\nPred: {pred_label}\nConf: {confidence_score:.2%}"
        )
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_dir / "random_sample_predictions.png", dpi=300, bbox_inches="tight")
    plt.show()

def predict_single_image(image_path, model, class_names, transform, device):
    model.eval()

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)
        confidence, predicted_class = torch.max(probabilities, 1)

    predicted_label = class_names[predicted_class.item()]
    confidence_score = confidence.item()

    plt.imshow(image)
    plt.axis("off")
    plt.title(f"Prediction: {predicted_label}\nConfidence: {confidence_score:.2%}")
    plt.show()

    return predicted_label, confidence_score