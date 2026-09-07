"""Command-line inference for the image and audio bird classifiers.

    # single modality
    python predict.py --image bird.jpg
    python predict.py --image bird.jpg --gradcam cam.png
    python predict.py --audio song.mp3

    # smarter image prediction
    python predict.py --image bird.jpg --detect            # crop to the bird first
    python predict.py --image bird.jpg --region NA --month 6   # location/date prior
    python predict.py --image bird.jpg --openset           # flag "not sure"

    # multi-species over a long recording
    python predict.py --soundscape dawn_chorus.wav

    # multimodal fusion (a photo AND a recording of the same bird)
    python predict.py --image bird.jpg --audio song.mp3 --fuse

--fuse combines the two models by aligning species names (see fusion.py).
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent))
from config import IMAGE_CKPT, AUDIO_CKPT  # noqa: E402


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def image_probs(path: str, gradcam_out: str | None = None,
                detect: bool = False):
    """Return (classes, probs_list) for an image.

    detect=True runs a detector and crops to the bird before classifying.
    gradcam_out saves a Grad-CAM overlay for the top class.
    """
    from image.model import load_checkpoint
    from image.dataset import build_transforms

    if not Path(IMAGE_CKPT).exists():
        raise FileNotFoundError(
            f"No image checkpoint at {IMAGE_CKPT}. Train with image/train.py.")

    device = _device()
    model, classes, backbone = load_checkpoint(IMAGE_CKPT, device)
    img = Image.open(path).convert("RGB")

    if detect:
        from image.detect import crop_to_bird
        img, box = crop_to_bird(img, device)
        print("Detector: bird found, cropped." if box else
              "Detector: no bird found, using full image.")

    x = build_transforms(train=False)(img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = F.softmax(model(x), dim=1).squeeze()

    if gradcam_out:
        from image.gradcam import overlay_cam
        overlay, _ = overlay_cam(img, model, backbone, int(probs.argmax()), device)
        Image.fromarray(overlay).save(gradcam_out)
        print(f"Grad-CAM saved to {gradcam_out}")
    return classes, probs.tolist()


def audio_probs(path: str):
    """Return (classes, probs_list) for an audio clip.

    Averages predictions across every non-overlapping window in the recording,
    so a call anywhere in the clip counts -- not just the first few seconds.
    """
    from audio.model import load_audio_checkpoint
    from audio.dataset import waveform_to_melspec
    from config import SAMPLE_RATE, CLIP_SECONDS
    import librosa
    import numpy as np

    if not Path(AUDIO_CKPT).exists():
        raise FileNotFoundError(
            f"No audio checkpoint at {AUDIO_CKPT}. Train with audio/train.py.")

    device = _device()
    model, classes = load_audio_checkpoint(AUDIO_CKPT, device)

    y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    win = SAMPLE_RATE * CLIP_SECONDS
    if len(y) < win:
        y = np.pad(y, (0, win - len(y)))
    windows = [y[i:i + win] for i in range(0, len(y) - win + 1, win)] or [y[:win]]

    batch = torch.stack([
        torch.from_numpy(waveform_to_melspec(w)).unsqueeze(0) for w in windows
    ]).to(device)
    with torch.no_grad():
        probs = F.softmax(model(batch), dim=1).mean(dim=0)  # average over windows
    return classes, probs.tolist()


def _topk(classes, probs, k):
    k = min(k, len(classes))
    idxs = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:k]
    return [(classes[i], probs[i]) for i in idxs]


def _print(results, kind):
    print(f"\nTop predictions ({kind}):")
    for name, conf in results:
        pct = conf * 100
        print(f"  {name.replace('_', ' '):35s} {pct:5.1f}%")


def _maybe_priors(classes, probs, args):
    if args.region or args.month:
        from priors import apply_priors
        return apply_priors(classes, probs, args.region, args.month)
    return probs


def _maybe_openset(classes, probs, args):
    if args.openset:
        from openset import assess
        a = assess(classes, probs)
        if a["known"]:
            print(f"[open-set] confident: {a['top_class'].replace('_',' ')} "
                  f"(p={a['top_prob']:.2f}, entropy={a['entropy']:.2f})")
        else:
            print(f"[open-set] UNKNOWN / not sure -- {a['reason']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="path to an image file")
    ap.add_argument("--audio", help="path to an audio file")
    ap.add_argument("--soundscape", help="long recording: detect all species")
    ap.add_argument("--gradcam", help="output path for Grad-CAM overlay (image)")
    ap.add_argument("--detect", action="store_true",
                    help="detect + crop to the bird before classifying")
    ap.add_argument("--region", help="region code for location prior, e.g. NA")
    ap.add_argument("--month", type=int, help="month 1-12 for seasonal prior")
    ap.add_argument("--openset", action="store_true",
                    help="flag low-confidence 'unknown' predictions")
    ap.add_argument("--fuse", action="store_true",
                    help="combine image + audio (requires both)")
    ap.add_argument("--w-image", type=float, default=0.5)
    ap.add_argument("--w-audio", type=float, default=0.5)
    ap.add_argument("--topk", type=int, default=3)
    args = ap.parse_args()

    if not (args.image or args.audio or args.soundscape):
        ap.error("provide --image, --audio, or --soundscape")
    if args.fuse and not (args.image and args.audio):
        ap.error("--fuse needs both --image and --audio")

    img_res = aud_res = None
    if args.image:
        ic, ip = image_probs(args.image, args.gradcam, args.detect)
        ip = _maybe_priors(ic, ip, args)
        img_res = (ic, ip)
        _print(_topk(ic, ip, args.topk), "image")
        _maybe_openset(ic, ip, args)
    if args.audio:
        ac, apr = audio_probs(args.audio)
        apr = _maybe_priors(ac, apr, args)
        aud_res = (ac, apr)
        _print(_topk(ac, apr, args.topk), "audio")
        _maybe_openset(ac, apr, args)
    if args.soundscape:
        from soundscape import detect_species
        dets = detect_species(args.soundscape, _device())
        print(f"\nSpecies detected in {Path(args.soundscape).name}:")
        for d in dets:
            print(f"  {d['species'].replace('_',' '):35s} "
                  f"{d['confidence']*100:5.1f}%  in {len(d['segments'])} segment(s)")
        if not dets:
            print("  (none above threshold)")

    if args.fuse:
        from fusion import fuse
        fused = fuse(img_res[0], img_res[1], aud_res[0], aud_res[1],
                     w_image=args.w_image, w_audio=args.w_audio, topk=args.topk)
        _print(fused, "fused")


if __name__ == "__main__":
    main()
