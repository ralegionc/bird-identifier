# Model Card — Bird Identifier

Two models for bird species identification: an **image** classifier and an
**audio** classifier, trained with transfer learning.

## Intended use

Educational / hobbyist bird identification from photos or sound recordings, and
as a reference implementation of fine-grained classification, audio tagging,
Grad-CAM, detect-then-classify, location priors, and open-set rejection. Not
intended for scientific surveys, conservation decisions, or any high-stakes use
without independent verification.

## Models

**Image** — torchvision ResNet50 (or EfficientNet-B0), ImageNet-pretrained,
fine-tuned in two phases (frozen head, then full fine-tune). Input 224×224 RGB.
Output: softmax over the training species.

**Audio** — torchvision ResNet18 with a 1-channel first conv, classifying
log-mel spectrograms of fixed-length windows. SpecAugment during training.

## Training data

- **Image:** CUB-200-2011 (200 North American species, ~11,788 images), official
  train/test split.
- **Audio:** user-provided clips (BirdCLEF / xeno-canto), one folder per species.

Both datasets are geographically and taxonomically skewed toward North American
and commonly-recorded species.

## Metrics

Reported by `evaluate.py`: top-1 and top-5 accuracy, per-class precision/recall,
a confusion matrix, and the most-confused species pairs. Fill in your own numbers
after training:

| Model | Top-1 | Top-5 | Notes |
|---|---|---|---|
| Image (ResNet50, CUB) | ~0.80+ | ~0.95+ | typical with the default recipe |
| Audio (ResNet18)      | depends heavily on clips/species | | |

## Limitations & biases

- **Long-tailed data:** species with few samples are predicted worse.
- **Background bias:** image models can latch onto scenery. `--detect` (crop to
  the bird) and Grad-CAM inspection mitigate and expose this.
- **Plumage variation:** sex, age, and breeding vs. non-breeding plumage are
  under-represented and can cause errors.
- **Closed-set by default:** without `--openset`, a non-bird input still returns
  a confident species. Enable open-set rejection for anything user-facing.
- **Region/season:** the model has no geographic knowledge on its own; the
  optional priors (`priors.py`) only help for species present in the range table.
- **Audio domain shift:** background noise, distance, and overlapping calls
  degrade accuracy; soundscape mode helps but is not a trained multi-label model.

## Ethical considerations

Recordings and photos may carry licensing terms (e.g. xeno-canto recordist
licenses) — respect them. Do not use predictions to disturb wildlife (e.g.
call playback near nests).

## How to reproduce

See `README.md`: install, download data, `python image/train.py`,
`python audio/train.py`, then `python evaluate.py --image --audio`.
