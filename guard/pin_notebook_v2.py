"""Update notebook checksums only after a trusted V2 rebuild."""
import hashlib
import json
import re
import zipfile
from pathlib import Path

from guard.prepare import digest

if __name__ == "__main__":
    bundle = Path("artifacts/countguard-v2.zip")
    with zipfile.ZipFile(bundle) as archive:
        manifest = archive.read("checksums.json")
        checks = json.loads(manifest)
        for name, expected in checks.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError(name)
    pins = {"BUNDLE": digest(bundle), "MANIFEST": hashlib.sha256(manifest).hexdigest()}
    path = Path("notebooks/05_kaggle_v2.ipynb")
    notebook = json.loads(path.read_text(encoding="utf8"))
    for key, value in pins.items():
        matches = [(cell,i) for cell in notebook["cells"] for i,s in enumerate(cell["source"])
                   if re.fullmatch(key + r' = "[a-f0-9]{64}"', s.strip())]
        if len(matches) != 1:
            raise ValueError(key)
        cell, i = matches[0]
        cell["source"][i] = f'{key} = "{value}"\n'
    path.write_text(json.dumps(notebook, indent=1)+"\n", encoding="utf8")
    print(pins)
