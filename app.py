"""Gradio web demo for the Bird Identifier.

    python app.py

Tabs:
  - Photo:        classify + Grad-CAM + species info; optional detect-and-crop.
  - Sound:        classify a clip + spectrogram Grad-CAM.
  - Soundscape:   detect every species in a long recording.
  - Photo + Sound: fused prediction with a trust slider.

Each tab loads its checkpoint lazily so the app still starts if only one model
has been trained.
"""
import sys
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent))
from config import IMAGE_CKPT, AUDIO_CKPT  # noqa: E402

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_cache: dict = {}


def _load_image_model():
    if "image" not in _cache:
        from image.model import load_checkpoint
        _cache["image"] = load_checkpoint(IMAGE_CKPT, _DEVICE)
    return _cache["image"]


def _load_audio_model():
    if "audio" not in _cache:
        from audio.model import load_audio_checkpoint
        _cache["audio"] = load_audio_checkpoint(AUDIO_CKPT, _DEVICE)
    return _cache["audio"]


def classify_image(img: Image.Image, use_detector: bool, region: str,
                   month: str):
    if img is None:
        return {}, None, ""
    if not Path(IMAGE_CKPT).exists():
        return {"No image model trained yet — run image/train.py": 1.0}, None, ""

    from image.dataset import build_transforms
    from image.gradcam import overlay_cam

    model, classes, backbone = _load_image_model()
    work = img.convert("RGB")
    if use_detector:
        from image.detect import crop_to_bird
        work, _box = crop_to_bird(work, _DEVICE)

    x = build_transforms(train=False)(work).unsqueeze(0).to(_DEVICE)
    with torch.no_grad():
        probs = F.softmax(model(x), dim=1).squeeze().tolist()

    probs = _apply_priors(classes, probs, region, month)
    labels = _label_dict(classes, probs, 5)
    overlay, _ = overlay_cam(work, model, backbone,
                             int(np.argmax(probs)), _DEVICE)
    info = _species_info(classes, probs)
    return labels, Image.fromarray(overlay), info


def classify_audio(audio_path: str):
    if audio_path is None:
        return {}, None
    if not Path(AUDIO_CKPT).exists():
        return {"No audio model trained yet — run audio/train.py": 1.0}, None

    from audio.dataset import load_clip, waveform_to_melspec
    from audio.gradcam import audio_gradcam

    model, classes = _load_audio_model()
    y = load_clip(Path(audio_path), train=False)
    mel = waveform_to_melspec(y)
    x = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0).to(_DEVICE)
    with torch.no_grad():
        probs = F.softmax(model(x), dim=1).squeeze().tolist()

    overlay, _spec, _ = audio_gradcam(model, audio_path,
                                      int(np.argmax(probs)), _DEVICE)
    return _label_dict(classes, probs, 5), Image.fromarray(overlay)


def detect_soundscape(audio_path: str, threshold: float):
    if audio_path is None:
        return "Upload a recording."
    if not Path(AUDIO_CKPT).exists():
        return "No audio model trained yet — run audio/train.py."
    from soundscape import detect_species
    dets = detect_species(audio_path, _DEVICE, threshold=threshold)
    if not dets:
        return "No species detected above the threshold."
    lines = ["| Species | Confidence | Segments |", "|---|---|---|"]
    for d in dets:
        segs = ", ".join(f"{a}-{b}s" for a, b in d["segments"][:6])
        lines.append(f"| {d['species'].replace('_',' ')} | "
                     f"{d['confidence']*100:.1f}% | {segs} |")
    return "\n".join(lines)


def classify_fused(img: Image.Image, audio_path: str, w_image: float):
    from fusion import fuse
    if not (img is not None and Path(IMAGE_CKPT).exists()
            and audio_path is not None and Path(AUDIO_CKPT).exists()):
        return {"Provide a photo AND a recording, with both models trained": 1.0}

    from image.dataset import build_transforms
    from audio.dataset import load_clip, waveform_to_melspec

    im, ic, _ = _load_image_model()
    x = build_transforms(train=False)(img.convert("RGB")).unsqueeze(0).to(_DEVICE)
    with torch.no_grad():
        ip = F.softmax(im(x), dim=1).squeeze().tolist()

    am, ac = _load_audio_model()
    y = load_clip(Path(audio_path), train=False)
    mel = waveform_to_melspec(y)
    xa = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0).to(_DEVICE)
    with torch.no_grad():
        ap = F.softmax(am(xa), dim=1).squeeze().tolist()

    fused = fuse(ic, ip, ac, ap, w_image=w_image, w_audio=1 - w_image, topk=5)
    return {name: score for name, score in fused}


# --- helpers ---------------------------------------------------------------

def _label_dict(classes, probs, k):
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:k]
    return {classes[i].replace("_", " "): float(probs[i]) for i in order}


def _apply_priors(classes, probs, region: str, month: str):
    region = (region or "").strip() or None
    month_i = None
    if month and str(month).strip():
        try:
            month_i = int(month)
        except ValueError:
            month_i = None
    if region or month_i:
        from priors import apply_priors
        return apply_priors(classes, probs, region, month_i)
    return probs


def _species_info(classes, probs):
    try:
        from species_info import info_markdown
        top = classes[int(np.argmax(probs))]
        return info_markdown(top)
    except Exception:  # noqa: BLE001
        return ""


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Bird Identifier") as demo:
        gr.Markdown("# Bird Identifier\nIdentify a bird from a photo, its song, "
                    "or both together.")

        with gr.Tab("Photo"):
            with gr.Row():
                with gr.Column():
                    img_in = gr.Image(type="pil", label="Upload a bird photo")
                    detect_cb = gr.Checkbox(
                        label="Detect & crop to the bird first", value=True)
                    with gr.Row():
                        region_in = gr.Textbox(label="Region code (optional)",
                                               placeholder="NA, EU, ...")
                        month_in = gr.Textbox(label="Month 1-12 (optional)",
                                              placeholder="6")
                with gr.Column():
                    img_labels = gr.Label(num_top_classes=5, label="Species")
                    cam_out = gr.Image(label="Grad-CAM (what the model looked at)")
            info_md = gr.Markdown()
            gr.Button("Identify").click(
                classify_image, [img_in, detect_cb, region_in, month_in],
                [img_labels, cam_out, info_md])

        with gr.Tab("Sound"):
            with gr.Row():
                aud_in = gr.Audio(type="filepath", label="Upload a bird recording")
                with gr.Column():
                    aud_labels = gr.Label(num_top_classes=5, label="Species")
                    aud_cam = gr.Image(label="Spectrogram Grad-CAM")
            gr.Button("Identify").click(classify_audio, aud_in,
                                        [aud_labels, aud_cam])

        with gr.Tab("Soundscape"):
            gr.Markdown("Detect every species in a longer recording.")
            with gr.Row():
                ss_in = gr.Audio(type="filepath", label="Upload a recording")
                ss_thresh = gr.Slider(0.1, 0.9, value=0.5, step=0.05,
                                      label="Confidence threshold")
            ss_out = gr.Markdown()
            gr.Button("Detect species").click(detect_soundscape,
                                              [ss_in, ss_thresh], ss_out)

        with gr.Tab("Photo + Sound (fused)"):
            gr.Markdown("Upload a photo *and* a recording of the same bird for a "
                        "combined prediction.")
            with gr.Row():
                f_img = gr.Image(type="pil", label="Photo")
                f_aud = gr.Audio(type="filepath", label="Recording")
            f_weight = gr.Slider(0.0, 1.0, value=0.5, step=0.05,
                                 label="Trust in photo vs. sound "
                                       "(0 = sound only, 1 = photo only)")
            f_labels = gr.Label(num_top_classes=5, label="Species (fused)")
            gr.Button("Identify").click(classify_fused, [f_img, f_aud, f_weight],
                                        f_labels)
    return demo


if __name__ == "__main__":
    build_ui().launch()
