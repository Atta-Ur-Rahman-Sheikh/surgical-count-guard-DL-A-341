import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from guard.data import audit, read_labels, build_dataset
from guard.jobs import jobs


class ScaffoldTests(unittest.TestCase):
    def test_jobs(self):
        runs = dict(jobs())
        self.assertEqual(len(runs), 15)
        for name, cfg in runs.items():
            base = runs[f"baseline-{cfg['seed']}"]
            self.assertEqual(sum(base[k] != v for k,v in cfg.items()),
                             int(not name.startswith("baseline")))

    def test_labels(self):
        files = sorted(Path("annotations").glob("*.txt"))
        self.assertEqual(len(files), 23)
        for p in files:
            self.assertTrue(read_labels(p))

    def test_notebooks(self):
        for path in Path("notebooks").rglob("*.ipynb"):
            self.assertEqual(json.loads(path.read_text(encoding="utf8"))["nbformat"], 4)

    def test_invalid_box(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"box.txt"
            for line in ("0 nan 0.5 0.1 0.1", "0 .1 .1 .8 .8", "99 .5 .5 .1 .1"):
                path.write_text(line)
                with self.assertRaises(ValueError):
                    read_labels(path)

    def test_manifest_guards(self):
        from PIL import Image
        import hashlib
        with TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root/"manifest.csv"
            label = root/"negative.txt"
            label.write_text("")
            rows = []
            for i,split in enumerate(["train", "val", "id_test"]):
                path = root/f"{i}.png"
                Image.new("RGB", (4,4), color=(i,0,0)).save(path)
                rows.append([path,label,str(i),split,"yes",hashlib.sha256(path.read_bytes()).hexdigest()])

            def check():
                with manifest.open("w",newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow("image label group split reviewed sha256".split())
                    writer.writerows(rows)
                return audit([manifest], build=True)[0]

            build_dataset(check(), root/"merged")
            self.assertTrue((root/"merged/data.yaml").exists())
            for k, value in [(2,"0"),(3,"shift"),(4,"no"),(5,"wrong")]:
                original = rows[1][k]
                rows[1][k] = value
                with self.assertRaises(ValueError):
                    check()
                rows[1][k] = original
            rows[1][0], rows[1][5] = rows[0][0], rows[0][5]
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                check()
