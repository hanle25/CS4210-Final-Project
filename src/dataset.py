from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

def get_transforms(img_size=224):
    train_transforms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    test_transforms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return train_transforms, test_transforms

def create_dataloaders(data_dir="data", img_size=224, batch_size=32, val_ratio=0.2, seed=42, num_workers=2):
    data_dir = Path(data_dir)

    train_dir = data_dir / "Training"
    test_dir = data_dir / "Testing"

    if not train_dir.exists():
        raise FileNotFoundError(f"Training folder not found: {train_dir}")

    if not test_dir.exists():
        raise FileNotFoundError(f"Testing folder not found: {test_dir}")

    train_transforms, test_transforms = get_transforms(img_size)

    # Two views of the same Training folder: one with augmentation for
    # training, one without for validation. Setting val_dataset.dataset.transform
    # would change the shared dataset and turn off augmentation for training too.
    train_view = datasets.ImageFolder(root=train_dir, transform=train_transforms)
    val_view = datasets.ImageFolder(root=train_dir, transform=test_transforms)
    test_dataset = datasets.ImageFolder(root=test_dir, transform=test_transforms)

    class_names = train_view.classes
    num_classes = len(class_names)

    val_size = int(len(train_view) * val_ratio)
    train_size = len(train_view) - val_size

    # Same seeded split as before, applied as indices to each view.
    train_split, val_split = random_split(
        range(len(train_view)),
        [train_size, val_size],
        generator=torch.Generator().manual_seed(seed)
    )
    train_dataset = Subset(train_view, train_split.indices)
    val_dataset = Subset(val_view, val_split.indices)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader, class_names, num_classes, test_transforms