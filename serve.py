"""FastAPI service exposing the classifiers over HTTP.

    pip install fastapi uvicorn python-multipart
    uvicorn serve:app --reload

Endpoints (multipart file upload):
    POST /predict/image   file=<image>        [?region=NA&month=6&openset=true]
    POST /predict/audio   file=<audio>
    POST /predict/soundscape  file=<audio>    [?threshold=0.5]
    POST /predict/fuse    image=<image>&audio=<audio>  [?w_image=0.5]
    GET  /health

Makes the project a callable service rather than a notebook. Models load lazily
and are cached, so the first request per modality is slower.
"""
import sys
import tempfile
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

try:
    from fastapi import FastAPI, File, UploadFile, Query, HTTPException
except ImportError as e:  # pragma: no cover
    raise SystemExit("Install service deps: pip install fastapi uvicorn "
                     "python-multipart") from e

app = FastAPI(title="Bird Identifier API", version="1.0")


def _save_tmp(upload: UploadFile) -> str:
    suffix = Path(upload.filename or "").suffix or ".bin"
    fd, path = tempfile.mkstemp(suffix=suffix)
    with open(fd, "wb") as f:
        f.write(upload.file.read())
    return path


def _ranked(classes, probs, topk=5):
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:topk]
    return [{"species": classes[i].replace("_", " "),
             "confidence": round(float(probs[i]), 4)} for i in order]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict/image")
def predict_image_ep(file: UploadFile = File(...),
                     region: str | None = Query(None),
                     month: int | None = Query(None),
                     openset: bool = Query(False),
                     topk: int = Query(5)):
    from predict import image_probs
    path = _save_tmp(file)
    try:
        classes, probs = image_probs(path)
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    finally:
        Path(path).unlink(missing_ok=True)

    result = {"predictions": _ranked(classes, probs, topk)}
    if region or month:
        from priors import apply_priors
        probs = apply_priors(classes, probs, region, month)
        result["predictions_adjusted"] = _ranked(classes, probs, topk)
    if openset:
        from openset import assess
        result["openset"] = assess(classes, probs)
    return result


@app.post("/predict/audio")
def predict_audio_ep(file: UploadFile = File(...), topk: int = Query(5)):
    from predict import audio_probs
    path = _save_tmp(file)
    try:
        classes, probs = audio_probs(path)
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    finally:
        Path(path).unlink(missing_ok=True)
    return {"predictions": _ranked(classes, probs, topk)}


@app.post("/predict/soundscape")
def predict_soundscape_ep(file: UploadFile = File(...),
                          threshold: float = Query(0.5)):
    from soundscape import detect_species
    path = _save_tmp(file)
    try:
        detections = detect_species(path, threshold=threshold)
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    finally:
        Path(path).unlink(missing_ok=True)
    return {"detections": [
        {"species": d["species"].replace("_", " "),
         "confidence": round(d["confidence"], 4),
         "segments": d["segments"]} for d in detections]}


@app.post("/predict/fuse")
def predict_fuse_ep(image: UploadFile = File(...), audio: UploadFile = File(...),
                    w_image: float = Query(0.5), topk: int = Query(5)):
    from predict import image_probs, audio_probs
    from fusion import fuse
    ip_path, ap_path = _save_tmp(image), _save_tmp(audio)
    try:
        ic, ip = image_probs(ip_path)
        ac, ap = audio_probs(ap_path)
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    finally:
        Path(ip_path).unlink(missing_ok=True)
        Path(ap_path).unlink(missing_ok=True)
    fused = fuse(ic, ip, ac, ap, w_image=w_image, w_audio=1 - w_image, topk=topk)
    return {"predictions": [{"species": n, "confidence": round(c, 4)}
                            for n, c in fused]}
