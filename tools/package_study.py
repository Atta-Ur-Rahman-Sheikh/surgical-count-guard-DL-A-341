"""Build private, checksummed evidence and model archives from the project root."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path("artifacts/study")
protocol = json.loads((root / "frozen/protocol.json").read_text())
for name, digest in protocol["code"].items():
    assert hashlib.sha256(Path(f"guard/{name}.py").read_bytes()).hexdigest() == digest
for name, digest in protocol["models"].items():
    assert hashlib.sha256((root / (name + ".onnx")).read_bytes()).hexdigest() == digest


def package(name, patterns):
    files = sorted({p for pattern in patterns for p in Path(".").glob(pattern) if p.is_file()})
    path = Path("artifacts") / (name + ".zip")
    digests = {}
    with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=4) as z:
        for p in files:
            payload = p.read_bytes()
            digests[p.as_posix()] = hashlib.sha256(payload).hexdigest()
            z.writestr(p.as_posix(), payload)
        z.writestr(name + "-sha256.json", json.dumps(digests, indent=2))
    with ZipFile(path) as z:
        assert z.testzip() is None
        for member, digest in digests.items():
            assert hashlib.sha256(z.read(member)).hexdigest() == digest
    print(path, len(files), path.stat().st_size)


evidence = [
    "artifacts/video-revised/hashes.json","artifacts/video-revised/stable-*.jsonl","artifacts/study/video-original.csv",
    "README.md", "app.py", "requirements.txt", ".streamlit/config.toml",
    "guard/*.py", "tools/*.py", "tests/*.py", "tests/*.mjs", "frontend/*", "configs/*.json",
    "configs/ur5e.sha256", "preview.ps1", "notebooks/legacy/*.ipynb", "docs/legacy/*.tex",
    "annotations/video.json", "artifacts/study/video-timeline.csv", "artifacts/video-v2-stable/stable-*.jsonl", "artifacts/demos/cim*.mp4", "artifacts/demos/handling*.mp4", "annotations/classes.json", "annotations/*.txt", "docs/*.md", "docs/*-v2.tex",
    "docs/pilot-*.tex", "docs/report-v2.pdf", "requirements-analysis.txt",
    "artifacts/study/training-*.csv", "artifacts/study/kaggle-validation.csv", "artifacts/study/training-rows.tex", "notebooks/*.ipynb",
    "data/audit.json", "data/v2/audit.json", "artifacts/v2-check/validation.csv",
    "artifacts/video-v2-stable/comparison.csv", "artifacts/study/*.json",
    "artifacts/study/environment.txt", "artifacts/study/*.png", "artifacts/study/gradcam.jpg",
    "artifacts/study/frozen/*.json", "artifacts/study/pilot/*.json",
    "artifacts/study/pilot/*/results.csv", "artifacts/study/pilot/*/args.yaml"
]
models = [
    "artifacts/models/*-v2-seed17-mixed-best.pt", "artifacts/study/*.onnx",
    "artifacts/study/frozen/protocol.json", "docs/SOURCES*.md", "docs/MODEL_CARD.md"
]
package("countguard-evidence", evidence)
package("countguard-models-v2", models)
package("Count-Guard-AI341", evidence + models + ["artifacts/demos/revised-*.mp4"])

