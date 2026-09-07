"""Bird-audio dataset: decode clips into log-mel spectrogram "images".

Expected layout (see data/README_audio.md):
    data/audio/<Species_Name>/<clip>.ogg|wav|mp3|flac
"""
import sys
from pathlib import Path

import librosa
import numpy as np
import torch
from torch.utils.data import Dataset

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import (  # noqa: E402
    AUDIO_DIR, SAMPLE_RATE, CLIP_SECONDS, N_MELS, N_FFT, HOP_LENGTH,
)

AUDIO_EXTS = {".ogg", ".wav", ".mp3", ".flac"}


def list_samples(root: Path = AUDIO_DIR):
    """Return (filepaths, labels, class_names) discovered under root."""
    if not root.exists():
        raise FileNotFoundError(
            f"Audio data not found at {root}. See data/README_audio.md."
        )
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    if not classes:
        raise RuntimeError(f"No species subfolders inside {root}.")
    class_to_idx = {c: i for i, c in enumerate(classes)}
    files, labels = [], []
    for c in classes:
        for f in (root / c).rglob("*"):
            if f.suffix.lower() in AUDIO_EXTS:
                files.append(f)
                labels.append(class_to_idx[c])
    return files, labels, classes


def waveform_to_melspec(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Log-mel spectrogram normalized to roughly [0, 1]."""
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-6)
    return mel_db.astype(np.float32)


def load_clip(path: Path, train: bool) -> np.ndarray:
    """Load a fixed-length audio window; random offset for training."""
    target_len = SAMPLE_RATE * CLIP_SECONDS
    y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        if train:
            start = np.random.randint(0, len(y) - target_len + 1)
        else:
            start = 0  # deterministic for validation
        y = y[start:start + target_len]
    return y


class BirdAudioDataset(Dataset):
    def __init__(self, files, labels, classes, train: bool = True):
        self.files = files
        self.labels = labels
        self.classes = classes
        self.train = train

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        y = load_clip(self.files[idx], self.train)
        mel = waveform_to_melspec(y)          # (n_mels, time)
        # SpecAugment-style masking during training for robustness.
        if self.train:
            mel = _spec_augment(mel)
        tensor = torch.from_numpy(mel).unsqueeze(0)  # (1, n_mels, time)
        return tensor, self.labels[idx]


def _spec_augment(mel: np.ndarray, n_freq: int = 2, n_time: int = 2) -> np.ndarray:
    mel = mel.copy()
    n_mels, n_frames = mel.shape
    for _ in range(n_freq):
        f = np.random.randint(0, n_mels // 8 + 1)
        f0 = np.random.randint(0, max(1, n_mels - f))
        mel[f0:f0 + f, :] = 0.0
    for _ in range(n_time):
        t = np.random.randint(0, n_frames // 8 + 1)
        t0 = np.random.randint(0, max(1, n_frames - t))
        mel[:, t0:t0 + t] = 0.0
    return mel
