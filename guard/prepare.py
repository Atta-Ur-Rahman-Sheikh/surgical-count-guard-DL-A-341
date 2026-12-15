"""Rebuild the reviewed development release from the pinned UR5 archive and local images."""
import csv
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from guard.data import NAMES, audit, build_dataset

ROOT = Path("data")
ARCHIVE = ROOT/"raw/ur5e.zip"
EXPORT = "UR5_Scrub_Nurse.v9-v7_migrate-dataset.yolov8/"
LOCAL = Path("annotations/local-reviewed.csv")
SOURCE = ["bisturi", "mano", "no_objeto", "pinzas", "tijeras_curvas", "tijeras_rectas"]
MAP = {0: 2, 3: 4, 4: 3, 5: 3}
FIELDS = "image label group split reviewed sha256 reviewer original phash".split()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def partition(name):
    # Whole numbered series only. Exclude stock images and ambiguous external collections.
    match = re.fullmatch(r"([a-z_-]+[_-])\d+_jpg", name)
    if not match:
        return None
    series = match[1].replace("-", "_")
    if not series.startswith(("bisturi_", "pinzas_", "pinzasc_", "tijeras_", "angular_tijeras_",
                              "angulares_bisturi_")):
        return None
    if "charola" in series:
        return "shift", "metal-tray"
    if "tela_blanca" in series:
        return "id_test", "white-cloth"
    if "tela_azul" in series:
        return "val", "blue-cloth"
    return "train", "other-series"


def consistent(stem, lines):
    expected = 3 if "tijeras" in stem else 2 if "bisturi" in stem else 4
    return bool(lines) and all(int(line.split()[0]) == expected for line in lines)


def convert(text):
    result = []
    for line in text.splitlines():
        label, *values = line.split()
        c = int(label)
        if not 0 <= c < len(SOURCE):
            raise ValueError("Unknown class")
        if c not in MAP:
            continue
        vals = np.asarray(values, dtype=float)
        if not np.isfinite(vals).all():
            raise ValueError("Nonfinite")
        if len(vals) == 4:
            x,y,w,h = vals
            lo, hi = np.array([x-w/2,y-h/2]), np.array([x+w/2,y+h/2])
        elif len(vals) >= 6 and len(vals)%2 == 0:
            pts = vals.reshape(-1,2)
            lo, hi = pts.min(0), pts.max(0)
        else:
            raise ValueError("Bad geometry")
        if lo.min() < -0.001 or hi.max() > 1.001:
            raise ValueError("Out of frame")
        lo, hi = lo.clip(0,1), hi.clip(0,1)
        if (hi-lo).min() < 2/640:
            raise ValueError("Degenerate box")
        result.append(str(MAP[c])+" "+" ".join(f"{v:.8f}" for v in [*((lo+hi)/2), *(hi-lo)]))
    return list(dict.fromkeys(result))


def fingerprint(raw):
    img = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Decode failed")
    small = cv2.resize(img,(32,32),interpolation=cv2.INTER_AREA)
    coeff = cv2.dct(small.astype(np.float32))[:8,:8].flatten()
    ph = np.packbits(coeff > np.median(coeff)).tobytes().hex()
    return hashlib.sha256(img.tobytes()).hexdigest(), ph


def save_csv(path, rows):
    with path.open("w",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def select(rows):
    # Keep a single copy, favor the reserved partitions in a collision.
    accepted, excluded, seen, hashes = [], [], set(), defaultdict(list)
    order = ["shift","id_test","val","train"]
    for row in sorted(rows,key=lambda r:(order.index(r["split"]),r["original"])):
        px = row.pop("pixels")
        ph = int(row["phash"],16)
        split = row["split"]
        reason = None
        if px in seen:
            reason = "equal decoded pixels"
        elif any((ph ^ old).bit_count() <= 6 for other in order if other != split
                 for old in hashes[other]):
            reason = "cross-partition pHash <= 6"
        elif split == "train" and row["group"] != "local-dec14" and any(
                (ph ^ old).bit_count() <= 2 for old in hashes[split]):
            reason = "redundant train pHash <= 2"
        if reason:
            excluded.append([row["original"],reason])
        else:
            accepted.append(row)
            seen.add(px)
            hashes[split].append(ph)
    return accepted, excluded


def prepare():
    expected = Path("configs/ur5e.sha256").read_text().strip()
    if digest(ARCHIVE) != expected:
        raise ValueError("Archive checksum mismatch")
    rows, rejects = [], []
    with LOCAL.open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            row["pixels"],row["phash"] = fingerprint(Path(row["image"]).read_bytes())
            rows.append(dict(row,original=row["image"]))
    with zipfile.ZipFile(ARCHIVE) as z:
        names = yaml.safe_load(z.read(EXPORT+"data.yaml"))["names"]
        if isinstance(names,dict):
            names = [names[i] for i in range(len(names))]
        if names != SOURCE:
            raise ValueError(names)
        originals = set()
        for name in sorted(z.namelist()):
            if not name.startswith(EXPORT) or "/images/" not in name or not name.endswith(".jpg"):
                continue
            stem = Path(name).name.split(".rf.")[0]
            choice = partition(stem)
            if not choice:
                rejects.append([name,"outside selected series"])
                continue
            split, setup = choice
            if stem in originals:
                raise ValueError("Duplicate original ID: "+stem)
            originals.add(stem)
            label = name.replace("/images/","/labels/")[:-4]+".txt"
            try:
                lines = convert(z.read(label).decode())
                if not consistent(stem, lines):
                    raise ValueError("Missing or inconsistent family")
                raw = z.read(name)
                pixels,phash = fingerprint(raw)
            except (ValueError,KeyError) as exc:
                rejects.append([name,str(exc)])
                continue
            folder = ROOT/("sealed/source" if split=="shift" else "public")
            folder.mkdir(exist_ok=True,parents=True)
            im,lb = folder/(stem+".jpg"),folder/(stem+".txt")
            im.write_bytes(raw)
            lb.write_text("\n".join(lines)+"\n",encoding="ascii")
            rows.append(dict(image=im.as_posix(),label=lb.as_posix(),group="ur5-"+setup,
                             split=split,reviewed="yes",reviewer="automated QA + series sample",
                             sha256=hashlib.sha256(raw).hexdigest(),original=name,
                             phash=phash,pixels=pixels))
    rows, conflicts = select(rows)
    with (ROOT/"excluded.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["original","reason"])
        writer.writerows(rejects+conflicts)
    stats = {}
    for split in ("train","val","id_test","shift"):
        selected = [r for r in rows if r["split"]==split]
        if not selected:
            raise ValueError("Empty partition: "+split)
        path = ROOT/("sealed/shift.csv" if split=="shift" else split+".csv")
        save_csv(path,selected)
        stats[split] = {"images":len(selected),"boxes":dict(Counter(
            NAMES[int(line.split()[0])] for r in selected
            for line in Path(r["label"]).read_text().splitlines()))}
    records,_ = audit([ROOT/(s+".csv") for s in ("train","val","id_test")], build=True)
    build_dataset(records, ROOT/"merged")
    report = dict(archive_sha256=expected,splits=stats,
                  exclusions=dict(Counter(r[1] for r in rejects+conflicts)))
    print(json.dumps(report,indent=2))
    (ROOT/"audit.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    prepare()
