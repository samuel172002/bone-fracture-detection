import os
import pandas as pd
import numpy as np
from PIL import Image, ImageFile
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

ImageFile.LOAD_TRUNCATED_IMAGES = True  # some X-rays in FracAtlas are partially corrupted
from torchvision import transforms
from sklearn.model_selection import train_test_split


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

TRAIN_TRANSFORMS = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.RandomResizedCrop(280, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

VAL_TRANSFORMS = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.CenterCrop(280),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

IMG_EXTS = {".jpg", ".jpeg", ".png"}


class FractureDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["filepath"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, int(row["label"])


def _collect_images(folder: str, label: int) -> list[dict]:
    records = []
    if os.path.isdir(folder):
        for fname in os.listdir(folder):
            if os.path.splitext(fname)[1].lower() in IMG_EXTS:
                records.append({"filepath": os.path.join(folder, fname), "label": label})
    return records


def load_dataframes(data_dir: str):
    """Build train/val/test DataFrames from the FracAtlas folder layout.

    Fractured images live in data_dir/{train,val,test}/img/.
    Non-fractured images live in data_dir/not fractured/img/.
    We pool everything and do a fresh stratified 70/15/15 split.
    """
    records = []
    for split_folder in ("train", "val", "test"):
        records += _collect_images(os.path.join(data_dir, split_folder, "img"), label=1)
    records += _collect_images(os.path.join(data_dir, "not fractured", "img"), label=0)

    df = pd.DataFrame(records)
    print(f"Total images found: {len(df)}  "
          f"(fractured={df['label'].sum()}, non-fractured={(df['label']==0).sum()})")

    train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=42)
    val_df,   test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["label"], random_state=42)

    return train_df, val_df, test_df


def _make_sampler(df: pd.DataFrame) -> WeightedRandomSampler:
    counts  = df["label"].value_counts().to_dict()
    total   = len(df)
    weights = np.array(df["label"].map(lambda l: total / counts[l]).values, dtype=np.float64)
    return WeightedRandomSampler(weights.copy(), num_samples=total, replacement=True)


def get_dataloaders(data_dir: str, batch_size: int = 32, num_workers: int = 0):
    train_df, val_df, test_df = load_dataframes(data_dir)

    label_counts = train_df["label"].value_counts()
    imbalance    = label_counts.max() / label_counts.min() > 1.5

    import torch
    pin = torch.cuda.is_available()

    train_ds = FractureDataset(train_df, TRAIN_TRANSFORMS)
    val_ds   = FractureDataset(val_df,   VAL_TRANSFORMS)
    test_ds  = FractureDataset(test_df,  VAL_TRANSFORMS)

    sampler = _make_sampler(train_df) if imbalance else None

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin,
    )
    val_loader  = DataLoader(val_ds,  batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
    print(f"Label distribution (train): {dict(label_counts)}")
    if imbalance:
        print("Class imbalance detected — using WeightedRandomSampler.")

    return train_loader, val_loader, test_loader, train_df, val_df, test_df
