"""Detect-then-classify: find the bird, crop to it, then classify the crop.

Photos often have the bird small or off-center against a busy background, which
lets a classifier cheat on scenery. Running a generic object detector first and
cropping to the highest-confidence bird box removes most of that background bias
and is the single biggest real-world accuracy win.

Uses torchvision's COCO-pretrained Faster R-CNN (no extra download beyond the
torchvision weights). In COCO's 91-class label map, "bird" is category 16.
"""
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent.parent))

COCO_BIRD_LABEL = 16
_detector = None


def _get_detector(device: str):
    global _detector
    if _detector is None:
        from torchvision.models.detection import (
            fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights)
        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        _detector = fasterrcnn_resnet50_fpn(weights=weights)
        _detector.to(device).eval()
    return _detector


@torch.no_grad()
def detect_bird_box(img: Image.Image, device: str = "cpu",
                    score_thresh: float = 0.5):
    """Return (x1, y1, x2, y2) of the most confident bird, or None."""
    from torchvision.transforms.functional import to_tensor

    model = _get_detector(device)
    x = to_tensor(img.convert("RGB")).to(device)
    out = model([x])[0]

    best_box, best_score = None, score_thresh
    for box, label, score in zip(out["boxes"], out["labels"], out["scores"]):
        if int(label) == COCO_BIRD_LABEL and float(score) >= best_score:
            best_score = float(score)
            best_box = tuple(float(v) for v in box)
    return best_box


def crop_to_bird(img: Image.Image, device: str = "cpu",
                 score_thresh: float = 0.5, pad: float = 0.08):
    """Crop the image to the detected bird (with a little padding).

    Returns (cropped_image, box_or_None). Falls back to the full image when no
    bird is detected, so the pipeline never fails closed.
    """
    box = detect_bird_box(img, device, score_thresh)
    if box is None:
        return img, None
    w, h = img.size
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1 = max(0, x1 - pad * bw); y1 = max(0, y1 - pad * bh)
    x2 = min(w, x2 + pad * bw); y2 = min(h, y2 + pad * bh)
    return img.crop((x1, y1, x2, y2)), (x1, y1, x2, y2)
