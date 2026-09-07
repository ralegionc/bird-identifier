"""Train the bird-audio classifier on log-mel spectrograms.

    python audio/train.py
    python audio/train.py --epochs 10

Expects clips under data/audio/<Species>/ (see data/README_audio.md).
Splits each species' files into train/val, trains a ResNet18 on spectrograms,
and saves the best checkpoint to checkpoints/.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import (  # noqa: E402
    AUDIO_BATCH_SIZE, AUDIO_EPOCHS, AUDIO_LR, AUDIO_CKPT, NUM_WORKERS,
    SEED, VAL_SPLIT, ensure_dirs,
)
from audio.dataset import BirdAudioDataset, list_samples  # noqa: E402
from audio.model import build_audio_model  # noqa: E402


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    torch.set_grad_enabled(train)
    desc = "train" if train else "val"
    for x, labels in tqdm(loader, desc=desc, leave=False):
        x, labels = x.to(device), labels.to(device)
        if train:
            optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, labels)
        if train:
            loss.backward()
            optimizer.step()
        loss_sum += loss.item() * x.size(0)
        correct += (out.argmax(1) == labels).sum().item()
        total += x.size(0)
    torch.set_grad_enabled(True)
    return loss_sum / total, correct / total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=AUDIO_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=AUDIO_BATCH_SIZE)
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    ensure_dirs()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    files, labels, classes = list_samples()
    print(f"Found {len(files)} clips across {len(classes)} species.")

    # Stratified split so every species appears in both sets.
    stratify = labels if len(set(labels)) > 1 else None
    tr_f, va_f, tr_l, va_l = train_test_split(
        files, labels, test_size=VAL_SPLIT, random_state=SEED, stratify=stratify)

    train_ds = BirdAudioDataset(tr_f, tr_l, classes, train=True)
    val_ds = BirdAudioDataset(va_f, va_l, classes, train=False)
    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=True)
    val_ld = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=True)

    model = build_audio_model(len(classes)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=AUDIO_LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_ld, criterion, optimizer,
                                    device, train=True)
        va_loss, va_acc = run_epoch(model, val_ld, criterion, optimizer,
                                    device, train=False)
        scheduler.step()
        print(f"Epoch {epoch:2d}/{args.epochs} | "
              f"train {tr_acc:.3f} ({tr_loss:.3f}) | "
              f"val {va_acc:.3f} ({va_loss:.3f})")

        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({
                "state_dict": model.state_dict(),
                "classes": classes,
            }, AUDIO_CKPT)
            print(f"   saved new best -> {AUDIO_CKPT} (val {best_acc:.3f})")

    print(f"\nDone. Best val accuracy: {best_acc:.3f}")


if __name__ == "__main__":
    main()
