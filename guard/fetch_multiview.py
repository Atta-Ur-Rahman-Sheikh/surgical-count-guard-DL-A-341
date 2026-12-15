"""Download the pinned overhead training subset. Run from the project root."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time

import requests

DATASET = "joonhaim/surgical-tool-recognition-full-multiview"
REV = "d6cc9a5a4fb4b976acb1950648dbcd4150e338f3"
BASE = f"https://huggingface.co/datasets/{DATASET}/resolve/{REV}/"
ROOT = Path("data/candidates/multiview")
TRAIN_SHA = "db90014bcb4a3ad6d2ff6aaf79bcb6a129bb42b85374b260579b339e3cb98588"


def download(url, dest, expected=None):
    if dest.exists() and expected and hashlib.sha256(dest.read_bytes()).hexdigest()==expected:
        return
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            if expected and hashlib.sha256(response.content).hexdigest()!=expected:
                raise ValueError(f"Wrong hash for {dest.name}")
            temp = dest.with_suffix(".part")
            temp.write_bytes(response.content)
            temp.replace(dest)
            return
        except (requests.RequestException, ValueError):
            if attempt==3:
                raise
            time.sleep(2**attempt)


def main():
    (ROOT/"top").mkdir(parents=True, exist_ok=True)
    download(BASE+"train/metadata.jsonl", ROOT/"train.jsonl", TRAIN_SHA)
    download(BASE+"README.md", ROOT/"README.md")
    url = f"https://huggingface.co/api/datasets/{DATASET}/tree/{REV}/train/images?recursive=false&limit=1000"
    pins = {}
    while url:
        response = requests.get(url,timeout=60)
        response.raise_for_status()
        for item in response.json():
            pins[Path(item["path"]).name] = item["lfs"]["oid"]
        url = response.links.get("next",{}).get("url")
    if len(pins)!=2016:
        raise ValueError("Incomplete source inventory")
    (ROOT/"hashes.json").write_text(json.dumps(pins))
    rows = [json.loads(line) for line in (ROOT/"train.jsonl").read_text().splitlines() if "_TOP_" in line]

    def get(row):
        name = Path(row["file_name"]).name
        download(BASE+"train/images/"+name, ROOT/"top"/name, pins[name])

    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(get, rows))
    print("Verified overhead images",len(rows))


if __name__=="__main__":
    main()
