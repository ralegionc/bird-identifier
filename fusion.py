"""Combine image and audio predictions into one ranked species list.

The two models are trained independently and usually have *different* class
lists (CUB-200 species vs. whatever audio species you collected). So we can't
just add two probability vectors -- their indices mean different things.

Instead we align by normalized species name into a shared label space (the
union of both class lists), then combine. For a species only one model knows,
that model's probability is used directly (scaled by its weight). For a species
both know, we take a weighted average. Weights let you trust one modality more.
"""
import re
from typing import Iterable


def normalize_species(name: str) -> str:
    """Canonical key for matching species across datasets.

    'Northern_Cardinal', 'northern cardinal', 'Northern-Cardinal ' all match.
    """
    name = name.strip().lower()
    name = re.sub(r"[\s\-]+", "_", name)
    name = re.sub(r"[^a-z0-9_]", "", name)
    return name


def _as_prob_map(classes: Iterable[str], probs) -> dict:
    """{normalized_name: probability} for one model's output."""
    return {normalize_species(c): float(p) for c, p in zip(classes, probs)}


def fuse(image_classes=None, image_probs=None,
         audio_classes=None, audio_probs=None,
         w_image: float = 0.5, w_audio: float = 0.5,
         topk: int = 5):
    """Fuse available predictions; either modality may be None.

    Returns a list of (display_name, score) sorted high-to-low, where score is
    a weighted combination renormalized to sum to 1 over the union of species.
    """
    have_img = image_classes is not None and image_probs is not None
    have_aud = audio_classes is not None and audio_probs is not None
    if not (have_img or have_aud):
        raise ValueError("Provide at least one modality's predictions.")

    img_map = _as_prob_map(image_classes, image_probs) if have_img else {}
    aud_map = _as_prob_map(audio_classes, audio_probs) if have_aud else {}

    # Keep a nice display name (prefer the image dataset's spelling).
    display = {}
    if have_img:
        for c in image_classes:
            display[normalize_species(c)] = c.replace("_", " ")
    if have_aud:
        for c in audio_classes:
            display.setdefault(normalize_species(c), c.replace("_", " "))

    # Only average across modalities that actually know a given species,
    # so a species missing from one model isn't penalized by a zero.
    combined = {}
    for key in set(img_map) | set(aud_map):
        num, denom = 0.0, 0.0
        if key in img_map:
            num += w_image * img_map[key]
            denom += w_image
        if key in aud_map:
            num += w_audio * aud_map[key]
            denom += w_audio
        combined[key] = num / denom if denom else 0.0

    total = sum(combined.values()) or 1.0
    ranked = sorted(
        ((display[k], v / total) for k, v in combined.items()),
        key=lambda t: t[1], reverse=True)
    return ranked[:topk]
