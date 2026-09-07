"""Export trained models for deployment: TorchScript, ONNX, and quantization.

    python export.py --image     # export the image model
    python export.py --audio     # export the audio model
    python export.py --image --audio --onnx --quantize

Outputs to export/:
    <kind>_scripted.pt         TorchScript (runs without the Python class defs)
    <kind>.onnx                ONNX (for onnxruntime / mobile / other runtimes)
    <kind>_quantized.pt        dynamically-quantized TorchScript (smaller, CPU-fast)

Great for running on a phone or a Raspberry Pi, and a strong "I can ship, not
just train" signal.
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    IMAGE_CKPT, AUDIO_CKPT, IMAGE_SIZE, N_MELS, SAMPLE_RATE, CLIP_SECONDS,
    HOP_LENGTH, ROOT,
)

EXPORT_DIR = ROOT / "export"


def _example_input(kind: str):
    if kind == "image":
        return torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    frames = SAMPLE_RATE * CLIP_SECONDS // HOP_LENGTH + 1
    return torch.randn(1, 1, N_MELS, frames)


def _load(kind: str):
    if kind == "image":
        from image.model import load_checkpoint
        model, classes, _ = load_checkpoint(IMAGE_CKPT, "cpu")
        return model, classes
    from audio.model import load_audio_checkpoint
    model, classes = load_audio_checkpoint(AUDIO_CKPT, "cpu")
    return model, classes


def export_one(kind: str, do_onnx: bool, do_quantize: bool):
    ckpt = IMAGE_CKPT if kind == "image" else AUDIO_CKPT
    if not Path(ckpt).exists():
        print(f"[skip] no {kind} checkpoint at {ckpt}")
        return
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    model, classes = _load(kind)
    model.eval()
    example = _example_input(kind)

    # TorchScript
    scripted = torch.jit.trace(model, example)
    ts_path = EXPORT_DIR / f"{kind}_scripted.pt"
    scripted.save(str(ts_path))
    # Persist the class list alongside so labels travel with the model.
    (EXPORT_DIR / f"{kind}_classes.txt").write_text(
        "\n".join(classes), encoding="utf-8")
    print(f"[{kind}] TorchScript -> {ts_path}")

    if do_onnx:
        onnx_path = EXPORT_DIR / f"{kind}.onnx"
        torch.onnx.export(
            model, example, str(onnx_path),
            input_names=["input"], output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17)
        print(f"[{kind}] ONNX -> {onnx_path}")

    if do_quantize:
        # Dynamic quantization shrinks Linear layers; best speedup on CPU.
        q = torch.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8)
        q_scripted = torch.jit.trace(q, example)
        q_path = EXPORT_DIR / f"{kind}_quantized.pt"
        q_scripted.save(str(q_path))
        print(f"[{kind}] Quantized TorchScript -> {q_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", action="store_true")
    ap.add_argument("--audio", action="store_true")
    ap.add_argument("--onnx", action="store_true", help="also export ONNX")
    ap.add_argument("--quantize", action="store_true",
                    help="also export a dynamically-quantized model")
    args = ap.parse_args()
    if not (args.image or args.audio):
        ap.error("pass --image and/or --audio")
    if args.image:
        export_one("image", args.onnx, args.quantize)
    if args.audio:
        export_one("audio", args.onnx, args.quantize)


if __name__ == "__main__":
    main()
