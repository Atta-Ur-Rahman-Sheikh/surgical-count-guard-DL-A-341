"""Audit YOLO manifests and materialize reviewed data. Run from repository root."""
import argparse
import csv
import hashlib
import html
import json
from collections import Counter
from pathlib import Path
from shutil import copyfile

from PIL import Image, ImageDraw, ImageOps

NAMES = json.loads(Path("annotations/classes.json").read_text())
LOCAL = Path("my dataset").resolve()


def read_labels(path):
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        label, *coords = line.split()
        c = int(label)
        x, y, w, h = map(float, coords)
        if not (0 <= c < len(NAMES) and 0 < w <= 1 and 0 < h <= 1
                and w/2-1e-6 <= x <= 1-w/2+1e-6 and h/2-1e-6 <= y <= 1-h/2+1e-6):
            raise ValueError(f"Invalid YOLO box in {path}: {line}")
        rows.append((c, x, y, w, h))
    if len(set(rows)) != len(rows):
        raise ValueError(f"Repeated box in {path}")
    return rows


def audit(manifests, preview=None, build=False):
    groups, seen, stats, records = {}, {}, {}, []
    if preview:
        preview.mkdir(parents=True, exist_ok=True)
    for manifest in manifests:
        with open(manifest, newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                image, label = Path(row["image"]), Path(row["label"])
                split, group = row["split"], row["group"].strip()
                if split not in {"train", "val", "id_test"} or not group:
                    raise ValueError("Unknown/locked split or missing capture group")
                if groups.setdefault(group, split) != split:
                    raise ValueError(f"Capture leakage: {group}")
                if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    raise ValueError("Only still images allowed")
                if image.resolve().is_relative_to(LOCAL) and (
                        split != "train" or not image.name.startswith("WhatsApp Image")):
                    raise ValueError(f"Reserved media: {image}")
                if build and row["reviewed"] != "yes":
                    raise ValueError(f"Review annotations first: {image}")
                if hashlib.sha256(image.read_bytes()).hexdigest() != row["sha256"]:
                    raise ValueError(f"Source changed: {image}")
                with Image.open(image) as source:
                    im = ImageOps.exif_transpose(source).convert("RGB")
                key = hashlib.sha256(im.tobytes()).hexdigest()
                if key in seen:
                    raise ValueError(f"Duplicate: {image} and {seen[key]}")
                seen[key] = image
                boxes = read_labels(label)
                stats.setdefault(split, Counter()).update(NAMES[b[0]] for b in boxes)
                if preview:
                    im.thumbnail((1000, 1000))
                    draw = ImageDraw.Draw(im)
                    for c, x, y, w, h in boxes:
                        a, b = (x-w/2)*im.width, (y-h/2)*im.height
                        draw.rectangle((a,b,a+w*im.width,b+h*im.height), outline="cyan", width=2)
                        draw.text((a,b), NAMES[c], fill="white", stroke_width=2, stroke_fill="black")
                    im.save(preview/f"{len(records):04}.jpg", quality=94)
                records.append((image, label, split, key))
    if not records:
        raise ValueError("Empty manifest")
    if preview:
        cards = []
        for idx, (image, label, split, _) in enumerate(records):
            title = html.escape(f"{idx:04} · {image.name} · {label} · {split}")
            cards.append(f'<article><h2>{title}</h2><div>'
                         f'<img loading="lazy" alt="Original" src="{image.resolve().as_uri()}">'
                         f'<img loading="lazy" alt="Proposed boxes" src="{idx:04}.jpg">'
                         '</div></article>')
        page = """<!doctype html><meta charset="utf-8"><title>Count Guard | Label review</title>
        <style>body{background:#102f40;color:#e0f7f2;font:16px system-ui;margin:3vw}
        h2{font-size:16px;font-weight:500}article{border-top:1px solid #527283;padding:1em 0}
        div{display:flex;gap:1%}img{object-fit:contain;width:49%;max-height:80vh}</style>
        <h1>Count Guard · Annotation review</h1>
        <p>Original on the left, draft labels on the right. Check class, extent, missed and duplicate
        objects. This local page references private files. Review status is stored in the manifest.</p>"""
        (preview/"index.html").write_text(page+"".join(cards), encoding="utf-8")
    return records, stats


def build_dataset(records, dest):
    if {r[2] for r in records} != {"train", "val", "id_test"}:
        raise ValueError("Supply reviewed train, val and id_test groups")
    dest.mkdir(parents=True, exist_ok=False)
    for image, label, split, key in records:
        for kind, source in (("images", image), ("labels", label)):
            folder = dest/kind/split
            folder.mkdir(parents=True, exist_ok=True)
            copyfile(source, folder/(key+source.suffix.lower()))
    # JSON is valid YAML. Only development paths are exposed to the trainer.
    config = dict(path=dest.resolve().as_posix(), train="images/train",
                  val="images/val", names=NAMES)
    (dest/"data.yaml").write_text(json.dumps(config, indent=2))
    (dest/"snapshot.json").write_text(json.dumps([
        dict(image=str(i), split=s, pixel_hash=k,
             labels_sha256=hashlib.sha256(l.read_bytes()).hexdigest())
        for i,l,s,k in records], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+")
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--build", type=Path)
    args = parser.parse_args()
    records, stats = audit(args.manifests, args.preview, bool(args.build))
    print(len(records), "images", json.dumps(stats, indent=2))
    if args.build:
        build_dataset(records, args.build)
