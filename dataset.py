"""
Dataset module for Cats vs Dogs Image Classification
Handles downloading, preparing, and loading the dataset
"""

import os
import random
import shutil
import zipfile
import urllib.request
from pathlib import Path
from PIL import Image

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split


def set_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def is_valid_image(filepath: str) -> bool:
    """Check if an image file is valid and not corrupted."""
    try:
        with Image.open(filepath) as img:
            img.verify()
        with Image.open(filepath) as img:
            img.load()
        return True
    except Exception:
        return False


def download_and_prepare_dataset(data_dir: str = "./data"):
    """
    Download Microsoft Cats and Dogs dataset and organize into folders.

    Args:
        data_dir: Directory to store the dataset

    Returns:
        Path to the organized dataset directory
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    dataset_url = "https://download.microsoft.com/download/3/E/1/3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip"
    zip_path = data_dir / "kagglecatsanddogs.zip"
    extract_dir = data_dir / "PetImages"
    organized_dir = data_dir / "organized"

    # Download if not exists
    if not zip_path.exists() and not extract_dir.exists():
        print("Downloading dataset...")
        urllib.request.urlretrieve(dataset_url, zip_path)
        print("Download complete!")

    # Extract if not already extracted
    if not extract_dir.exists():
        print("Extracting dataset...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        print("Extraction complete!")

    # Organize into Cat/ and Dog/ folders with valid images only
    if not organized_dir.exists():
        print("Organizing and validating images...")
        organized_dir.mkdir(parents=True, exist_ok=True)

        for class_name in ["Cat", "Dog"]:
            src_dir = extract_dir / class_name
            dst_dir = organized_dir / class_name
            dst_dir.mkdir(parents=True, exist_ok=True)

            if src_dir.exists():
                valid_count = 0
                invalid_count = 0

                for img_file in src_dir.iterdir():
                    if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                        if is_valid_image(str(img_file)):
                            shutil.copy(img_file, dst_dir / img_file.name)
                            valid_count += 1
                        else:
                            invalid_count += 1

                print(f"{class_name}: {valid_count} valid images, {invalid_count} corrupted images removed")

        print("Dataset organization complete!")

    return str(organized_dir)


def split_dataset(data_dir: str, output_dir: str = None,
                  train_ratio: float = 0.8, val_ratio: float = 0.1, test_ratio: float = 0.1,
                  seed: int = 42):
    """
    Split dataset into train/val/test sets maintaining class balance.

    Args:
        data_dir: Directory containing organized dataset (Cat/, Dog/ folders)
        output_dir: Directory to store split dataset
        train_ratio: Proportion for training set
        val_ratio: Proportion for validation set
        test_ratio: Proportion for test set
        seed: Random seed for reproducibility

    Returns:
        Dictionary with paths to train, val, test directories
    """
    set_seed(seed)

    data_dir = Path(data_dir)
    output_dir = Path(output_dir) if output_dir else data_dir.parent / "split"

    # Create output directories
    splits = ["train", "val", "test"]
    classes = ["Cat", "Dog"]

    for split in splits:
        for cls in classes:
            (output_dir / split / cls).mkdir(parents=True, exist_ok=True)

    # Split each class
    for cls in classes:
        class_dir = data_dir / cls
        images = list(class_dir.glob("*.[jJ][pP][gG]")) + list(class_dir.glob("*.[pP][nN][gG]"))

        # First split: train vs (val + test)
        train_imgs, temp_imgs = train_test_split(
            images, train_size=train_ratio, random_state=seed, shuffle=True
        )

        # Second split: val vs test
        val_size = val_ratio / (val_ratio + test_ratio)
        val_imgs, test_imgs = train_test_split(
            temp_imgs, train_size=val_size, random_state=seed, shuffle=True
        )

        # Copy files to split directories
        for img in train_imgs:
            shutil.copy(img, output_dir / "train" / cls / img.name)
        for img in val_imgs:
            shutil.copy(img, output_dir / "val" / cls / img.name)
        for img in test_imgs:
            shutil.copy(img, output_dir / "test" / cls / img.name)

        print(f"{cls}: Train={len(train_imgs)}, Val={len(val_imgs)}, Test={len(test_imgs)}")

    return {
        "train": str(output_dir / "train"),
        "val": str(output_dir / "val"),
        "test": str(output_dir / "test")
    }


class CatsDogsDataset(Dataset):
    """Custom Dataset for Cats vs Dogs classification."""

    def __init__(self, data_dir: str, transform=None):
        """
        Args:
            data_dir: Directory containing Cat/ and Dog/ folders
            transform: Optional transforms to apply to images
        """
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.classes = ["Cat", "Dog"]
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        self.samples = []
        for cls in self.classes:
            class_dir = self.data_dir / cls
            if class_dir.exists():
                for img_path in class_dir.iterdir():
                    if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                        self.samples.append((str(img_path), self.class_to_idx[cls]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            # Return a random valid image if this one is corrupted
            return self.__getitem__((idx + 1) % len(self))

        if self.transform:
            image = self.transform(image)

        return image, label


def get_transforms(img_size: int = 128, augment: bool = False):
    """
    Get image transforms for training and validation.

    Args:
        img_size: Target image size
        augment: Whether to apply data augmentation (for training)

    Returns:
        transforms.Compose object
    """
    if augment:
        return transforms.Compose([
            transforms.Resize((img_size + 20, img_size + 20)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def get_dataloaders(data_dir: str, img_size: int = 128, batch_size: int = 32,
                    augment_train: bool = False, num_workers: int = 0):
    """
    Create DataLoaders for train, validation, and test sets.

    Args:
        data_dir: Base directory containing split/ folder with train/val/test
        img_size: Target image size
        batch_size: Batch size for DataLoaders
        augment_train: Whether to apply data augmentation to training set
        num_workers: Number of workers for DataLoader

    Returns:
        Dictionary with train, val, test DataLoaders
    """
    data_dir = Path(data_dir)

    # Check if data is already split
    split_dir = data_dir / "split"
    if not split_dir.exists():
        # Prepare and split dataset
        organized_dir = download_and_prepare_dataset(str(data_dir))
        split_dataset(organized_dir, str(split_dir))

    # Create transforms
    train_transform = get_transforms(img_size, augment=augment_train)
    val_transform = get_transforms(img_size, augment=False)

    # Create datasets
    train_dataset = CatsDogsDataset(split_dir / "train", transform=train_transform)
    val_dataset = CatsDogsDataset(split_dir / "val", transform=val_transform)
    test_dataset = CatsDogsDataset(split_dir / "test", transform=val_transform)

    print(f"Dataset sizes: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader
    }


if __name__ == "__main__":
    # Test the dataset module
    set_seed(42)

    # Download and prepare dataset
    data_dir = "./data"
    organized_dir = download_and_prepare_dataset(data_dir)

    # Split dataset
    split_paths = split_dataset(organized_dir)

    # Get dataloaders
    loaders = get_dataloaders(data_dir, img_size=128, batch_size=32, augment_train=True)

    # Test loading a batch
    images, labels = next(iter(loaders["train"]))
    print(f"Batch shape: {images.shape}, Labels: {labels}")
