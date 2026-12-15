"""Read-only release checks. No inference or tuning on reserved test images."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from guard.data import NAMES, read_labels

ROOT = Path("data/v2")
STUDY = Path("artifacts/study")


def require(condition, item):
    if not condition:
        raise ValueError(f"Release mismatch: {item}")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check():
    protocol = json.loads((STUDY / "frozen/protocol.json").read_text())
    for name, pin in protocol["code"].items():
        require(sha(Path("guard") / (name + ".py")) == pin, name)
    for name, pin in protocol["models"].items():
        require(sha(STUDY / (name + ".onnx")) == pin, name)
    audit = json.loads((ROOT / "audit.json").read_text())
    groups, images, previous = {}, {}, []
    nearest = 65
    for archive, splits in [("countguard-v2.zip", ("train", "val")),
                            ("countguard-v2-heldout.zip", ("id_test", "shift"))]:
        with ZipFile(Path("artifacts") / archive) as z:
            checks = json.loads(z.read("checksums.json"))
            require(Counter(z.namelist()) == Counter([*checks, "checksums.json"]), archive)
            for key, pin in checks.items():
                require(hashlib.sha256(z.read(key)).hexdigest() == pin, key)
            names = json.loads(z.read("data.json"))["names"] if "train" in splits else json.loads(z.read("classes.json"))
            require(names == NAMES, archive)
            members = set()
            for split in splits:
                manifest = ROOT / (split + ".csv")
                if split in protocol["manifests"]:
                    require(sha(manifest) == protocol["manifests"][split], split)
                with manifest.open(encoding="utf8", newline="") as f:
                    rows = list(csv.DictReader(f))
                counts, hashes = Counter(), []
                for row in rows:
                    image, label = Path(row["image"]), Path(row["label"])
                    require(row["split"] == split and row["reviewed"] == "yes", image)
                    require(groups.setdefault(row["group"], split) == split, row["group"])
                    uid = sha(image)
                    require(uid == row["sha256"] and images.setdefault(uid, split) == split, image)
                    stem = image.stem if image.parent == ROOT / "synthetic" else uid
                    if stem.startswith("syn_"):
                        require(split == "train", image)
                    key = f"images/{split}/{stem}{image.suffix.lower()}"
                    target = f"labels/{split}/{stem}.txt"
                    require(checks[key] == uid and checks[target] == sha(label), image)
                    members.update((key, target))
                    counts.update(NAMES[c] for c, *_ in read_labels(label))
                    ph = int(row["phash"], 16)
                    if previous:
                        nearest = min(nearest, min((ph ^ p).bit_count() for p in previous))
                    hashes.append(ph)
                previous.extend(hashes)
                expected = audit["splits"][split]
                require(len(rows) == expected["images"] and counts == expected["boxes"], split)
                print(split, len(rows), "images,", sum(counts.values()), "boxes")
            require(members == {p for p in checks if p.startswith(("images/", "labels/"))}, archive)
    require(nearest > 6 and nearest == audit["min_cross_split_phash_distance"], nearest)
    print("Verified archives, local files, pinned code and models. Minimum cross-split hash distance", nearest)


if __name__ == "__main__":
    check()
