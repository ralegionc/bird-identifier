"""Batch inference: classify a whole folder of photos or clips into a CSV.

    python batch.py --image-dir path/to/photos --out photos.csv
    python batch.py --audio-dir path/to/clips  --out clips.csv

Turns the project from a demo into a tool. Each row is one file with the top-k
species and their confidences. Files that fail to load are recorded with an
error rather than aborting the run.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
AUDIO_EXTS = {".ogg", ".wav", ".mp3", ".flac"}


def _iter_files(folder: Path, exts: set):
    for f in sorted(folder.rglob("*")):
        if f.suffix.lower() in exts:
            yield f


def _rows_for(files, predict_fn, topk):
    for f in files:
        try:
            classes, probs = predict_fn(str(f))
            order = sorted(range(len(probs)), key=lambda i: probs[i],
                           reverse=True)[:topk]
            row = {"file": str(f)}
            for rank, i in enumerate(order, 1):
                row[f"pred_{rank}"] = classes[i].replace("_", " ")
                row[f"conf_{rank}"] = round(float(probs[i]), 4)
            yield row
        except Exception as e:  # noqa: BLE001
            yield {"file": str(f), "error": str(e)}


def _write_csv(rows, out_path, topk):
    fields = ["file"]
    for r in range(1, topk + 1):
        fields += [f"pred_{r}", f"conf_{r}"]
    fields.append("error")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        n = 0
        for row in rows:
            w.writerow(row)
            n += 1
    print(f"Wrote {n} rows to {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-dir")
    ap.add_argument("--audio-dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--topk", type=int, default=3)
    args = ap.parse_args()
    if not (args.image_dir or args.audio_dir):
        ap.error("pass --image-dir or --audio-dir")

    if args.image_dir:
        from predict import image_probs
        files = _iter_files(Path(args.image_dir), IMAGE_EXTS)
        _write_csv(_rows_for(files, image_probs, args.topk), args.out, args.topk)
    else:
        from predict import audio_probs
        files = _iter_files(Path(args.audio_dir), AUDIO_EXTS)
        _write_csv(_rows_for(files, audio_probs, args.topk), args.out, args.topk)


if __name__ == "__main__":
    main()
