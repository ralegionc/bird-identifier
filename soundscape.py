"""Multi-species detection over a long recording (soundscape mode).

Real recordings contain several birds calling at different times. A single
whole-clip prediction hides that. Here we slide a window across the recording,
classify each window, and collect every species that clears a confidence
threshold in any window -- returning all species present with the time ranges
where each was heard.

This gives a practical multi-species detector without retraining. For a true
multi-label model (overlapping calls in one window), retrain the audio head with
BCEWithLogitsLoss on multi-labeled data; this module then still works on top.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parent))
from config import SAMPLE_RATE, CLIP_SECONDS, AUDIO_CKPT  # noqa: E402


def detect_species(audio_path, device: str = "cpu", threshold: float = 0.5,
                   hop_seconds: float | None = None):
    """Slide over the clip; return species detected with confidence + times.

    Returns a list of dicts sorted by confidence:
        [{"species": str, "confidence": float, "segments": [(t0, t1), ...]}]
    """
    from audio.model import load_audio_checkpoint
    from audio.dataset import waveform_to_melspec
    import librosa

    if not Path(AUDIO_CKPT).exists():
        raise FileNotFoundError(f"No audio checkpoint at {AUDIO_CKPT}.")

    model, classes = load_audio_checkpoint(AUDIO_CKPT, device)
    y, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)

    win = SAMPLE_RATE * CLIP_SECONDS
    hop = int((hop_seconds or CLIP_SECONDS) * SAMPLE_RATE)
    if len(y) < win:
        y = np.pad(y, (0, win - len(y)))

    starts = list(range(0, max(1, len(y) - win + 1), hop))
    found: dict[str, dict] = {}
    for s in starts:
        window = y[s:s + win]
        mel = waveform_to_melspec(window)
        x = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = F.softmax(model(x), dim=1).squeeze()
        conf, idx = float(probs.max()), int(probs.argmax())
        if conf >= threshold:
            sp = classes[idx]
            t0, t1 = round(s / SAMPLE_RATE, 1), round((s + win) / SAMPLE_RATE, 1)
            rec = found.setdefault(sp, {"species": sp, "confidence": 0.0,
                                        "segments": []})
            rec["confidence"] = max(rec["confidence"], conf)
            rec["segments"].append((t0, t1))

    return sorted(found.values(), key=lambda r: r["confidence"], reverse=True)
