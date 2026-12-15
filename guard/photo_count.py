"""YOLO11s V2 still-image proposals. Only boxes and class counts go back to the UI."""
import base64
import json
import logging
from pathlib import Path

from guard.data import NAMES


def proposals(image):
    from guard.inspect_image import ROOT, load_inspector
    protocol = ROOT / "frozen/protocol.json"
    if protocol.exists() and (ROOT / "yolo11s.onnx").exists():
        from guard.predictions import predict
        cfg = json.loads(protocol.read_text())
        net = load_inspector(cfg["models"]["yolo11s"])
        return [row for row in predict(net, image) if row[1] >= cfg["confidence"]]

    # The checkpoint-only distribution has no frozen study assets.
    from ultralytics import YOLO
    model = YOLO(str(Path("artifacts/models/yolo11s-v2-seed17-mixed-best.pt")))
    if model.names != dict(enumerate(NAMES)):
        raise ValueError("Unexpected checkpoint classes")
    boxes = model.predict(image, imgsz=512, conf=.25, iou=.48, agnostic_nms=True,
                          rect=False, verbose=False)[0].boxes.cpu().numpy()
    return [[int(c), float(score), *box] for c,score,box in zip(boxes.cls,boxes.conf,boxes.xyxy)]


def scan(request):
    import cv2
    import numpy as np
    result = {"id": request["id"]}
    try:
        encoded = request["jpeg"]
        if len(encoded) > 6_000_000:
            raise ValueError("Image exceeds preview size")
        raw = base64.b64decode(encoded, validate=True)
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Cannot decode preview")
        h,w = image.shape[:2]
        counts = [0] * len(NAMES)
        boxes = []
        for c,score,x,y,u,v in proposals(image):
            counts[c] += 1
            boxes.append([c, round(score, 3), float(x/w), float(y/h), float(u/w), float(v/h)])
        result.update(counts=counts, boxes=boxes)
    except Exception:
        logging.exception("Photo inference failed")
        result["error"] = True
    return result
