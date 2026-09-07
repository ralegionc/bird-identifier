"""Shared configuration for the Bird Identifier project.

Central place for paths and hyperparameters used by both the image and
audio pipelines. Edit values here rather than scattering constants across
the training scripts.
"""
from pathlib import Path

# --- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CHECKPOINT_DIR = ROOT / "checkpoints"

# Image data (CUB-200-2011 is extracted here by data/download_cub.py)
CUB_DIR = DATA_DIR / "CUB_200_2011"
CUB_IMAGES_DIR = CUB_DIR / "images"

# Audio data. Expected layout: data/audio/<species_name>/<clip>.ogg|wav|mp3
AUDIO_DIR = DATA_DIR / "audio"

# Where trained artifacts land
IMAGE_CKPT = CHECKPOINT_DIR / "image_model.pt"
AUDIO_CKPT = CHECKPOINT_DIR / "audio_model.pt"

# --- Image training --------------------------------------------------------
IMAGE_SIZE = 224
IMAGE_BACKBONE = "resnet50"      # torchvision name; resnet50 / efficientnet_b0
IMAGE_BATCH_SIZE = 32
IMAGE_EPOCHS = 15
IMAGE_LR_HEAD = 1e-3             # learning rate while backbone is frozen
IMAGE_LR_FINETUNE = 1e-4         # learning rate after unfreezing
IMAGE_FREEZE_EPOCHS = 3          # epochs to train head before unfreezing
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# --- Audio training --------------------------------------------------------
SAMPLE_RATE = 32000
CLIP_SECONDS = 5
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 512
AUDIO_BATCH_SIZE = 32
AUDIO_EPOCHS = 20
AUDIO_LR = 1e-3

# --- Misc ------------------------------------------------------------------
NUM_WORKERS = 4
SEED = 42
VAL_SPLIT = 0.15                 # fraction of data held out for validation


def ensure_dirs() -> None:
    """Create output directories if they do not exist."""
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
