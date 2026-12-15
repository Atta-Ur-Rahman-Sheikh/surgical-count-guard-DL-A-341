"""Run from project root. --detect regenerates raw YOLO/ByteTrack output on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
from guard.table_tracks import TableTracker
from guard.scene import Scene
from guard.inventory import Accountability

ROOT = Path("artifacts/video-revised")


def replay():
    manifest = {}
    for k,source in enumerate(sorted(Path("my dataset").glob("*.mp4")),1):
        video = cv2.VideoCapture(str(source))
        fps = video.get(cv2.CAP_PROP_FPS)
        tracker,scene,engine = TableTracker(fps),Scene(),Accountability(fps)
        path = ROOT/f"stable-{k}.jsonl"
        raw = ROOT/f"clip-{k}.jsonl"
        with path.open("w") as out, raw.open() as rows:
            for f,line in enumerate(rows,1):
                ok,image = video.read()
                record = json.loads(line)
                if not ok or record['frame'] != f-1:
                    raise ValueError("Misaligned observations")
                tracks = tracker.update(record['items'],image.shape,(.055,.055,.94,.95))
                scene.update(image,tracks,f,tracker,bool(engine.initial),record['items'])
                print(json.dumps(dict(frame=f-1,items=tracks)),file=out)
                review = engine.update(f,tracks)
        assert not video.read()[0] and f==int(video.get(7))
        video.release()
        print(k,review.baseline_frame,review.initial,review.history,flush=True)
        manifest[str(k)] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,raw,path]}
    (ROOT/"hashes.json").write_text(json.dumps(manifest,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detect",action="store_true")
    if parser.parse_args().detect:
        from guard.review_table import detect
        detect(ROOT)
    replay()
