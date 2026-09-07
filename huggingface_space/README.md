---
title: Bird Identifier
emoji: 🐦
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
---

# Bird Identifier — Hugging Face Space

Identify birds from a photo or a sound clip. See the main project README for how
it works.

## Deploying this to a Space

A Hugging Face Space is just a git repo with an `app.py`, a `requirements.txt`,
and a `README.md` with the YAML header above (which tells HF to run it as a
Gradio app).

1. Create a new **Gradio** Space at https://huggingface.co/new-space.
2. Copy the whole project into the Space repo. The header in *this* file is the
   one HF reads, so either:
   - move this `README.md` to the repo root (replacing the project one), or
   - paste the YAML header at the top of the root `README.md`.
3. Add your trained checkpoints. Options:
   - commit `checkpoints/image_model.pt` and `checkpoints/audio_model.pt`
     directly (fine for small models), or
   - download them at startup from the HF Hub / a release URL in `app.py`.
4. Trim `requirements.txt` for a lighter image if you only ship one modality
   (e.g. drop `librosa`/`soundfile` for an image-only Space).
5. Push. The Space builds and serves the Gradio app automatically.

## Notes

- CPU Spaces are free but slow for the detector; consider disabling
  detect-and-crop by default on CPU, or upgrade the Space hardware.
- The species info panel makes outbound calls to Wikipedia and xeno-canto; that
  is fine on Spaces but adds latency to the first prediction per species.
