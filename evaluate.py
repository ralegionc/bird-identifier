"""Evaluate a trained model: top-1/top-5, per-class report, confusion matrix.

    python evaluate.py --image        # evaluate image model on CUB test split
    python evaluate.py --audio        # evaluate audio model on a held-out split

Outputs to reports/:
  - <kind>_metrics.txt          top-1/top-5 accuracy + sklearn classification report
  - <kind>_confusion.png        confusion matrix heatmap
  - <kind>_confused_pairs.txt   the most-confused species pairs (very informative
                                for fine-grained tasks)

This is what turns "I trained a model" into "I understand my model."
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    IMAGE_CKPT, AUDIO_CKPT, IMAGE_BATCH_SIZE, AUDIO_BATCH_SIZE, NUM_WORKERS,
    SEED, VAL_SPLIT, ROOT,
)

REPORT_DIR = ROOT / "reports"


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def _collect(model, loader, device):
    """Return (probs [N,C], targets [N]) over a loader."""
    model.eval()
    all_probs, all_tgts = [], []
    for x, y in tqdm(loader, desc="eval", leave=False):
        p = F.softmax(model(x.to(device)), dim=1).cpu()
        all_probs.append(p)
        all_tgts.append(y)
    return torch.cat(all_probs), torch.cat(all_tgts)


def _topk_acc(probs, targets, k):
    topk = probs.topk(min(k, probs.size(1)), dim=1).indices
    hits = (topk == targets.unsqueeze(1)).any(dim=1).float().mean().item()
    return hits


def _write_reports(probs, targets, classes, kind):
    from sklearn.metrics import classification_report, confusion_matrix

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    preds = probs.argmax(1).numpy()
    tgts = targets.numpy()

    top1 = _topk_acc(probs, targets, 1)
    top5 = _topk_acc(probs, targets, 5)

    # sklearn wants the full label set to keep indices aligned with `classes`.
    labels = list(range(len(classes)))
    report = classification_report(
        tgts, preds, labels=labels, target_names=classes,
        zero_division=0, digits=3)

    metrics_path = REPORT_DIR / f"{kind}_metrics.txt"
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(f"{kind.upper()} MODEL EVALUATION\n")
        f.write(f"Samples: {len(tgts)}   Classes: {len(classes)}\n")
        f.write(f"Top-1 accuracy: {top1:.4f}\n")
        f.write(f"Top-5 accuracy: {top5:.4f}\n\n")
        f.write(report)
    print(f"Top-1: {top1:.4f}   Top-5: {top5:.4f}")
    print(f"  wrote {metrics_path}")

    # Confusion matrix heatmap.
    cm = confusion_matrix(tgts, preds, labels=labels)
    _plot_confusion(cm, classes, REPORT_DIR / f"{kind}_confusion.png")

    # Most-confused off-diagonal pairs.
    _confused_pairs(cm, classes, REPORT_DIR / f"{kind}_confused_pairs.txt")


def _plot_confusion(cm, classes, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Row-normalize so colors mean "fraction of this species predicted as ...".
    with np.errstate(all="ignore"):
        norm = cm / cm.sum(axis=1, keepdims=True)
    norm = np.nan_to_num(norm)

    big = len(classes) > 40
    fig, ax = plt.subplots(figsize=(min(0.25 * len(classes) + 4, 30),) * 2)
    im = ax.imshow(norm, cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Row-normalized confusion matrix")
    if not big:
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=90, fontsize=6)
        ax.set_yticklabels(classes, fontsize=6)
    else:
        ax.set_xticks([]); ax.set_yticks([])
        ax.text(0.5, -0.05, "(labels hidden; too many classes)",
                transform=ax.transAxes, ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {out_path}")


def _confused_pairs(cm, classes, out_path, top_n=25):
    cm = cm.copy().astype(float)
    np.fill_diagonal(cm, 0)
    pairs = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j] > 0:
                pairs.append((cm[i, j], classes[i], classes[j]))
    pairs.sort(reverse=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("Most-confused species pairs (true -> predicted, count)\n\n")
        for count, true_c, pred_c in pairs[:top_n]:
            f.write(f"{int(count):4d}   {true_c}  ->  {pred_c}\n")
    print(f"  wrote {out_path}")


def eval_image():
    from image.model import load_checkpoint
    from image.dataset import CUBDataset

    if not Path(IMAGE_CKPT).exists():
        raise FileNotFoundError(f"No image checkpoint at {IMAGE_CKPT}.")
    device = _device()
    model, classes, _ = load_checkpoint(IMAGE_CKPT, device)
    ds = CUBDataset("test")
    ld = DataLoader(ds, batch_size=IMAGE_BATCH_SIZE, shuffle=False,
                    num_workers=NUM_WORKERS)
    probs, tgts = _collect(model, ld, device)
    _write_reports(probs, tgts, classes, "image")


def eval_audio():
    from sklearn.model_selection import train_test_split
    from audio.model import load_audio_checkpoint
    from audio.dataset import BirdAudioDataset, list_samples

    if not Path(AUDIO_CKPT).exists():
        raise FileNotFoundError(f"No audio checkpoint at {AUDIO_CKPT}.")
    device = _device()
    model, classes = load_audio_checkpoint(AUDIO_CKPT, device)

    files, labels, ds_classes = list_samples()
    # Reproduce the same held-out split used in training.
    stratify = labels if len(set(labels)) > 1 else None
    _, va_f, _, va_l = train_test_split(
        files, labels, test_size=VAL_SPLIT, random_state=SEED, stratify=stratify)
    ds = BirdAudioDataset(va_f, va_l, ds_classes, train=False)
    ld = DataLoader(ds, batch_size=AUDIO_BATCH_SIZE, shuffle=False,
                    num_workers=NUM_WORKERS)
    probs, tgts = _collect(model, ld, device)
    _write_reports(probs, tgts, classes, "audio")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", action="store_true")
    ap.add_argument("--audio", action="store_true")
    args = ap.parse_args()
    if not (args.image or args.audio):
        ap.error("pass --image and/or --audio")
    torch.manual_seed(SEED)
    if args.image:
        eval_image()
    if args.audio:
        eval_audio()


if __name__ == "__main__":
    main()
