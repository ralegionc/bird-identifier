"""CUB-200-2011 dataset loading and transforms."""
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import (  # noqa: E402
    CUB_DIR, CUB_IMAGES_DIR, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD,
)


def build_transforms(train: bool) -> transforms.Compose:
    """Standard ImageNet-style transforms; augmentation only on the train set."""
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(int(IMAGE_SIZE * 1.15)),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def load_class_names() -> list[str]:
    """Return species names indexed 0..199 (label id - 1)."""
    df = pd.read_csv(CUB_DIR / "classes.txt", sep=" ",
                     names=["id", "name"])
    df = df.sort_values("id")
    # names look like "001.Black_footed_Albatross" -> strip the numeric prefix
    return [n.split(".", 1)[1] for n in df["name"]]


class CUBDataset(Dataset):
    """CUB-200-2011 using the official train/test split.

    split: "train" or "test".
    """

    def __init__(self, split: str = "train"):
        if not CUB_DIR.exists():
            raise FileNotFoundError(
                f"CUB data not found at {CUB_DIR}. "
                "Run `python data/download_cub.py` first."
            )
        images = pd.read_csv(CUB_DIR / "images.txt", sep=" ",
                             names=["img_id", "path"])
        labels = pd.read_csv(CUB_DIR / "image_class_labels.txt", sep=" ",
                             names=["img_id", "label"])
        split_df = pd.read_csv(CUB_DIR / "train_test_split.txt", sep=" ",
                               names=["img_id", "is_train"])

        df = images.merge(labels, on="img_id").merge(split_df, on="img_id")
        is_train = 1 if split == "train" else 0
        self.df = df[df["is_train"] == is_train].reset_index(drop=True)
        self.transform = build_transforms(train=(split == "train"))
        self.classes = load_class_names()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = Image.open(CUB_IMAGES_DIR / row["path"]).convert("RGB")
        label = int(row["label"]) - 1  # labels are 1-indexed in CUB
        return self.transform(img), label
