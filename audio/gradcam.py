"""Grad-CAM for the audio model, over the log-mel spectrogram.

Mirrors image/gradcam.py: it highlights the time-frequency region of the call
that drove the prediction -- the audio analogue of "what the model looked at."
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parent.parent))
from audio.dataset import load_clip, waveform_to_melspec  # noqa: E402


class _AudioGradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_act)
        target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, m, i, o):
        self.activations = o.detach()

    def _save_grad(self, m, gi, go):
        self.gradients = go[0].detach()

    def __call__(self, x, class_idx=None):
        self.model.zero_grad()
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(1))
        logits[0, class_idx].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear",
                            align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-6)
        return cam, class_idx


def audio_gradcam(model, audio_path, class_idx=None, device: str = "cpu"):
    """Return (overlay_rgb_uint8, mel_spectrogram, class_idx).

    overlay is the spectrogram with a Grad-CAM heatmap blended on top.
    """
    import cv2

    y = load_clip(Path(audio_path), train=False)
    mel = waveform_to_melspec(y)
    x = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0).to(device)

    cam_extractor = _AudioGradCAM(model, model.layer4[-1])
    cam, class_idx = cam_extractor(x, class_idx)

    base = (mel * 255).astype(np.uint8)
    base_rgb = cv2.applyColorMap(base, cv2.COLORMAP_MAGMA)
    base_rgb = cv2.cvtColor(base_rgb, cv2.COLOR_BGR2RGB)
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    overlay = (0.55 * base_rgb + 0.45 * heat).astype(np.uint8)
    # Flip so low frequencies are at the bottom, like a normal spectrogram.
    return np.flipud(overlay), np.flipud(base_rgb), class_idx
