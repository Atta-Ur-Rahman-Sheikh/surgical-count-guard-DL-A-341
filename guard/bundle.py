"""Package only development data, official initial weights and training settings."""
import csv
import hashlib
import json
import zipfile
from pathlib import Path

from guard.prepare import ROOT, digest, NAMES

BUNDLE = Path("artifacts/countguard-colab.zip")


def package():
    pins = json.loads(Path("configs/weights.json").read_text())
    members = {}
    with zipfile.ZipFile(BUNDLE,"w",compression=zipfile.ZIP_STORED) as z:
        def add(name,raw):
            if name in members:
                raise ValueError(name)
            members[name] = hashlib.sha256(raw).hexdigest()
            z.writestr(zipfile.ZipInfo(name),raw)

        for split in ["train","val"]:
            with (ROOT/(split+".csv")).open(encoding="utf8") as f:
                for row in csv.DictReader(f):
                    if row["split"] != split or row["reviewed"] != "yes":
                        raise ValueError(row["image"])
                    image = Path(row["image"])
                    if digest(image) != row["sha256"]:
                        raise ValueError(image)
                    uid = row["sha256"]
                    add(f"images/{split}/{uid}{image.suffix.lower()}",image.read_bytes())
                    add(f"labels/{split}/{uid}.txt",Path(row["label"]).read_bytes())
        for name,sha in pins.items():
            path = Path("artifacts")/name
            if digest(path) != sha:
                raise ValueError(name)
            add(name,path.read_bytes())
        for name in ("configs/study.json","docs/SOURCES.md"):
            add(name,Path(name).read_bytes())
        add("data.json",json.dumps(dict(train="images/train",val="images/val",names=NAMES)).encode())
        z.writestr(zipfile.ZipInfo("checksums.json"),json.dumps(members,sort_keys=True))
    print(BUNDLE,digest(BUNDLE),BUNDLE.stat().st_size)


if __name__ == "__main__":
    package()
