"""Stock Ultralytics export of the two trusted V2 checkpoints."""
import csv
import hashlib
import shutil
from pathlib import Path
import torch
from ultralytics import YOLO

out = Path("artifacts/study")
out.mkdir(exist_ok=True)
torch.set_num_threads(4)
for row in csv.DictReader(open("artifacts/v2-check/validation.csv")):
    src = Path("artifacts/models")/row["checkpoint"]
    if hashlib.sha256(src.read_bytes()).hexdigest()!=row["sha256"]:
        raise ValueError(src)
    path = out/(src.name.split("-")[0]+".pt")
    shutil.copyfile(src,path)
    model = YOLO(str(path))
    print(path, sum(p.numel() for p in model.model.parameters()))
    model.export(format="onnx", imgsz=512, batch=1, dynamic=False,
                 simplify=False, opset=17, device="cpu", nms=False)
