"""Grad-CAM for the image classifier.

Produces a heatmap showing which regions of the bird drove a prediction --
a lightweight, dependency-free implementation using forward/backward hooks.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from image.dataset import build_transforms  # noqa: E402
from image.model import get_target_layer  # noqa: E402


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, input_tensor, class_idx=None):
        self.model.zero_grad()
        logits = self.model(input_tensor)
        if class_idx is None:
            class_idx = int(logits.argmax(1))
        logits[0, class_idx].backward()

        # Global-average-pool the gradients to get per-channel weights.
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(IMAGE_SIZE, IMAGE_SIZE),
                            mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-6)
        return cam, class_idx


def _denormalize(tensor) -> np.ndarray:
    mean = np.array(IMAGENET_MEAN).reshape(3, 1, 1)
    std = np.array(IMAGENET_STD).reshape(3, 1, 1)
    img = tensor.squeeze().cpu().numpy() * std + mean
    return np.clip(img.transpose(1, 2, 0), 0, 1)


def overlay_cam(pil_image: Image.Image, model, backbone: str,
                class_idx=None, device: str = "cpu"):
    """Return (overlay_uint8, class_idx). overlay is an RGB numpy image."""
    import cv2  # local import so training doesn't need OpenCV

    transform = build_transforms(train=False)
    input_tensor = transform(pil_image.convert("RGB")).unsqueeze(0).to(device)

    cam_extractor = GradCAM(model, get_target_layer(model, backbone))
    cam, class_idx = cam_extractor(input_tensor, class_idx)

    base = (_denormalize(input_tensor) * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = (0.5 * base + 0.5 * heatmap).astype(np.uint8)
    return overlay, class_idx
