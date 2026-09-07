# Bird Identifier

Identify bird species from **a photo** or **a sound clip**, using two PyTorch
models trained with transfer learning. Beyond the two classifiers it includes
detect-then-classify, location/date priors, open-set "unknown" rejection,
multi-species soundscape detection, Grad-CAM for both modalities, multimodal
fusion, a batch CSV tool, a FastAPI service, deployment export, and a Gradio app.

```
Bird_Identifier/
├── config.py               # all paths + hyperparameters
├── requirements.txt
├── data/
│   ├── download_cub.py     # fetch CUB-200-2011 image dataset
│   ├── download_xenocanto.py  # fetch bird audio from xeno-canto
│   ├── species_ranges.json # sample range table for location/date priors
│   ├── README_audio.md     # how to get audio data (BirdCLEF / xeno-canto)
│   └── README_ranges.md    # how to build the full range table
├── image/
│   ├── dataset.py          # CUB dataset + transforms
│   ├── model.py            # ResNet50 / EfficientNet transfer-learning model
│   ├── train.py            # two-phase fine-tuning
│   ├── gradcam.py          # Grad-CAM heatmap overlays
│   └── detect.py           # detect-then-classify (crop to the bird)
├── audio/
│   ├── dataset.py          # audio -> log-mel spectrograms
│   ├── model.py            # ResNet18 adapted to 1-channel spectrograms
│   ├── train.py
│   └── gradcam.py          # spectrogram Grad-CAM
├── predict.py              # CLI inference (image / audio / soundscape / fuse)
├── evaluate.py             # top-1/5, per-class report, confusion matrix
├── fusion.py               # combine image + audio by species name
├── priors.py               # location/date reweighting
├── openset.py              # "unknown / not a bird" rejection
├── soundscape.py           # multi-species detection over a long recording
├── species_info.py         # Wikipedia + xeno-canto info for the app panel
├── batch.py                # classify a folder -> CSV
├── serve.py                # FastAPI REST service
├── export.py               # TorchScript / ONNX / quantized export
├── test_smoke.py           # fast forward/backward sanity check
├── app.py                  # Gradio web demo (all features)
├── MODEL_CARD.md           # intended use, metrics, limitations
└── huggingface_space/      # one-click public demo setup
```

## 1. Install

```bash
pip install -r requirements.txt
```

A GPU is strongly recommended for training but not required for inference.
(For a CUDA build of PyTorch, follow the selector at pytorch.org.)

## 1b. Verify your install (optional, ~5s)

Before downloading any data, confirm both models build and run:

```bash
python test_smoke.py
```

This runs one forward + backward pass on dummy tensors for the image and audio
networks (plus Grad-CAM) and checks the output shapes. No dataset needed.

## 2. Get data

**Images (CUB-200-2011, 200 species):**

```bash
python data/download_cub.py
```

**Audio:** see `data/README_audio.md`. Quick start with a few species:

```bash
python data/download_xenocanto.py --species "Northern Cardinal" "American Robin" "Blue Jay" --per-species 60
```

## 3. Train

```bash
python image/train.py          # image model  -> checkpoints/image_model.pt
python audio/train.py          # audio model  -> checkpoints/audio_model.pt
```

Both save the best-by-validation-accuracy checkpoint. Use `--epochs N` for a
quick run. Expect roughly 80%+ top-1 on CUB with the ResNet50 default; audio
accuracy depends heavily on how many clips per species you collect.

## 4. Predict

```bash
python predict.py --image some_bird.jpg --gradcam cam.png
python predict.py --audio some_song.mp3

# multimodal: a photo AND a recording of the same bird, combined
python predict.py --image some_bird.jpg --audio some_song.mp3 --fuse
```

Audio inference averages predictions across the whole clip (every 5-second
window), not just the first few seconds.

## 4b. Evaluate

Turn "I trained a model" into "I understand my model":

```bash
python evaluate.py --image     # top-1/top-5, per-class report, confusion matrix
python evaluate.py --audio
```

Writes to `reports/`: a metrics file, a confusion-matrix heatmap, and a list of
the most-confused species pairs (gold for fine-grained tasks -- it shows which
look-alikes trip the model up).

## 4c. Multimodal fusion

`fusion.py` combines the two models even when they have different class lists,
by aligning predictions on normalized species names. A `--w-image` / `--w-audio`
weight lets you trust one modality more. The Gradio app has a dedicated
**Photo + Sound (fused)** tab with a slider.

## 4d. Smarter prediction (detect / priors / open-set)

```bash
python predict.py --image bird.jpg --detect          # crop to the bird first
python predict.py --image bird.jpg --region NA --month 6   # location/date prior
python predict.py --image bird.jpg --openset         # flag "not sure / not a bird"
```

- **Detect-then-classify** (`image/detect.py`): a COCO-pretrained detector finds
  the bird and crops to it before classification — the biggest real-world
  accuracy win, since it removes background bias. Falls back to the full image if
  no bird is found.
- **Location/date priors** (`priors.py`): down-weights species that don't occur
  in the given region/month, using `data/species_ranges.json`. See
  `data/README_ranges.md` to build the full table from eBird/GBIF.
- **Open-set** (`openset.py`): returns "unknown" when top confidence is low or
  the prediction is too spread out — so a non-bird doesn't get a confident label.

## 4e. Soundscape (multi-species) and batch mode

```bash
python predict.py --soundscape dawn_chorus.wav       # every species in a long clip
python batch.py --image-dir photos/ --out photos.csv # classify a whole folder
python batch.py --audio-dir clips/  --out clips.csv
```

`soundscape.py` slides a window across a recording and reports every species it
hears with the time ranges. `batch.py` writes top-k predictions per file to CSV.

## 4f. Serve as an API

```bash
pip install fastapi uvicorn python-multipart
uvicorn serve:app --reload
# POST /predict/image, /predict/audio, /predict/soundscape, /predict/fuse
```

## 4g. Export for deployment

```bash
python export.py --image --audio --onnx --quantize
```

Writes TorchScript, ONNX, and dynamically-quantized models to `export/` for
phones, Raspberry Pi, or onnxruntime.

## 5. Web demo

```bash
python app.py
```

Opens a local Gradio app with tabs for **Photo** (predictions, Grad-CAM, species
info, optional detect-and-crop, region/month priors), **Sound** (predictions +
spectrogram Grad-CAM), **Soundscape** (multi-species), and **Photo + Sound
(fused)**. To publish a public demo, see `huggingface_space/`.

## How it works

- **Images** — fine-grained classification. Start from an ImageNet-pretrained
  backbone, train the new 200-way head with the backbone frozen, then unfreeze
  and fine-tune the whole network at a lower learning rate.
- **Audio** — each clip becomes a log-mel spectrogram, which is just an image;
  a ResNet18 (first conv adapted to one channel) classifies it. SpecAugment
  masking during training improves robustness.

## Notes & gotchas

- **Long-tailed data:** some species have far more samples than others. Consider
  class weights or resampling if accuracy is lopsided.
- **Background bias:** models can cheat on scenery (forest vs. water). Grad-CAM
  helps you catch this — the heatmap should sit on the bird.
- **Audio length:** clips are windowed to a fixed number of seconds
  (`CLIP_SECONDS` in config). Training uses a random window; inference uses the
  start.
- **Class list is baked into each checkpoint**, so the predictor and app always
  map indices to the right species names.
```
