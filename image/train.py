"""Train the bird image classifier on CUB-200-2011.

    python image/train.py                # train with config defaults
    python image/train.py --epochs 5     # quick run

Uses two-phase transfer learning: first train only the new head with the
backbone frozen, then unfreeze and fine-tune the whole network at a lower
learning rate. Saves the best-by-val-accuracy checkpoint to checkpoints/.
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import (  # noqa: E402
    IMAGE_BACKBONE, IMAGE_BATCH_SIZE, IMAGE_EPOCHS, IMAGE_LR_HEAD,
    IMAGE_LR_FINETUNE, IMAGE_FREEZE_EPOCHS, IMAGE_CKPT, NUM_WORKERS,
    SEED, ensure_dirs,
)
from image.dataset import CUBDataset  # noqa: E402
from image.model import build_model, set_backbone_trainable  # noqa: E402


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    torch.set_grad_enabled(train)
    desc = "train" if train else "val"
    for imgs, labels in tqdm(loader, desc=desc, leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        if train:
            optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        if train:
            loss.backward()
            optimizer.step()
        loss_sum += loss.item() * imgs.size(0)
        correct += (out.argmax(1) == labels).sum().item()
        total += imgs.size(0)
    torch.set_grad_enabled(True)
    return loss_sum / total, correct / total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=IMAGE_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=IMAGE_BATCH_SIZE)
    ap.add_argument("--backbone", default=IMAGE_BACKBONE)
    args = ap.parse_args()

    torch.manual_seed(SEED)
    ensure_dirs()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    train_ds = CUBDataset("train")
    val_ds = CUBDataset("test")
    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}  "
          f"Classes: {len(train_ds.classes)}")

    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=True)
    val_ld = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=True)

    model = build_model(len(train_ds.classes), args.backbone).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Phase 1: frozen backbone, train head only.
    set_backbone_trainable(model, False, args.backbone)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=IMAGE_LR_HEAD)

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        if epoch == IMAGE_FREEZE_EPOCHS + 1:
            print(">> Unfreezing backbone for fine-tuning")
            set_backbone_trainable(model, True, args.backbone)
            optimizer = torch.optim.AdamW(model.parameters(),
                                          lr=IMAGE_LR_FINETUNE)

        tr_loss, tr_acc = run_epoch(model, train_ld, criterion, optimizer,
                                    device, train=True)
        va_loss, va_acc = run_epoch(model, val_ld, criterion, optimizer,
                                    device, train=False)
        print(f"Epoch {epoch:2d}/{args.epochs} | "
              f"train {tr_acc:.3f} ({tr_loss:.3f}) | "
              f"val {va_acc:.3f} ({va_loss:.3f})")

        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({
                "state_dict": model.state_dict(),
                "classes": train_ds.classes,
                "backbone": args.backbone,
            }, IMAGE_CKPT)
            print(f"   saved new best -> {IMAGE_CKPT} (val {best_acc:.3f})")

    print(f"\nDone. Best val accuracy: {best_acc:.3f}")


if __name__ == "__main__":
    main()
