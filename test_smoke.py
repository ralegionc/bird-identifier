"""Fast sanity check for both models -- no dataset download required.

Runs one forward + backward pass on random dummy tensors for the image and
audio networks, plus a Grad-CAM pass, and checks output shapes. Finishes in
a few seconds on CPU. Use this to confirm your install works before kicking
off a full training run.

    python test_smoke.py
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.append(str(Path(__file__).resolve().parent))
from config import IMAGE_SIZE, N_MELS, CLIP_SECONDS, SAMPLE_RATE, HOP_LENGTH  # noqa: E402


def _step(model, x, num_classes):
    """One forward + backward pass; returns the output tensor."""
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    target = torch.randint(0, num_classes, (x.size(0),))
    opt.zero_grad()
    out = model(x)
    loss = criterion(out, target)
    loss.backward()
    opt.step()
    assert torch.isfinite(loss), "loss is not finite"
    return out, float(loss)


def test_image_model():
    from image.model import build_model

    n = 10
    model = build_model(n, "resnet50", pretrained=False)  # skip weight download
    x = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE)
    out, loss = _step(model, x, n)
    assert out.shape == (2, n), out.shape
    print(f"[image] resnet50 forward/backward OK  out={tuple(out.shape)}  loss={loss:.3f}")


def test_image_efficientnet():
    from image.model import build_model

    n = 10
    model = build_model(n, "efficientnet_b0", pretrained=False)
    x = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE)
    out, _ = _step(model, x, n)
    assert out.shape == (2, n), out.shape
    print(f"[image] efficientnet_b0 forward/backward OK  out={tuple(out.shape)}")


def test_gradcam():
    from image.model import build_model
    from image.gradcam import overlay_cam
    from PIL import Image

    n = 10
    model = build_model(n, "resnet50", pretrained=False).eval()
    dummy = Image.fromarray(
        (np.random.rand(256, 256, 3) * 255).astype(np.uint8))
    overlay, idx = overlay_cam(dummy, model, "resnet50", class_idx=None, device="cpu")
    assert overlay.shape == (IMAGE_SIZE, IMAGE_SIZE, 3), overlay.shape
    assert 0 <= idx < n
    print(f"[image] Grad-CAM overlay OK  shape={overlay.shape}  class={idx}")


def test_audio_model():
    from audio.model import build_audio_model

    n = 8
    model = build_audio_model(n, pretrained=False)
    # spectrogram time frames for a CLIP_SECONDS window
    frames = SAMPLE_RATE * CLIP_SECONDS // HOP_LENGTH + 1
    x = torch.randn(2, 1, N_MELS, frames)
    out, loss = _step(model, x, n)
    assert out.shape == (2, n), out.shape
    print(f"[audio] resnet18(1ch) forward/backward OK  out={tuple(out.shape)}  loss={loss:.3f}")


def main() -> None:
    torch.manual_seed(0)
    print(f"torch {torch.__version__} | cuda={torch.cuda.is_available()}\n")
    tests = [
        test_image_model,
        test_image_efficientnet,
        test_gradcam,
        test_audio_model,
    ]
    failures = 0
    for t in tests:
        try:
            t()
        except Exception as e:  # noqa: BLE001
            failures += 1
            print(f"[FAIL] {t.__name__}: {e}")
    print()
    if failures:
        print(f"{failures} test(s) failed.")
        sys.exit(1)
    print("All smoke tests passed. Your install is good -- start training.")


if __name__ == "__main__":
    main()
