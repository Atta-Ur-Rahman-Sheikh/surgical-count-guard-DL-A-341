"""Build private V2 archives without modifying the frozen V1 partitions."""
from pathlib import Path
from collections import Counter, defaultdict
import csv, json, hashlib, zipfile
import time
import cv2
from guard.prepare import digest, fingerprint, save_csv, NAMES
from guard.data import read_labels
from guard.fetch_multiview import TRAIN_SHA

ROOT = Path("data/v2")
HF = Path("data/candidates/multiview")
MAPPING = {"clamp":6, "needle_holder":6, "scalpel":2, "shear":3, "tweezer":4}
rows = defaultdict(list)
groups, pixels, hashes = {}, set(), defaultdict(list)
boxes = defaultdict(Counter)
excluded = []
nearest = 65


def add(r, frozen=False):
    global nearest
    path = Path(r["image"])
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    gray, ph = fingerprint(raw)
    value = int(ph, 16)
    split, group = r["split"], r["group"]
    assert groups.setdefault(group, split) == split
    if frozen:
        assert (sha, ph, r["reviewed"]) == (r["sha256"], r["phash"], "yes"), path
    labels = read_labels(Path(r["label"]))
    assert labels, path
    gap = min(((value ^ other).bit_count() for s in hashes if s != split
               for other in hashes[s]), default=65)
    reason = None
    if gray in pixels:
        reason = "identical grayscale"
    elif gap <= 6:
        reason = "cross-split perceptual similarity"
    elif not frozen and any((value ^ old).bit_count() <= 2 for old in hashes[split]):
        reason = "redundant training view"
    if reason:
        if frozen:
            raise ValueError((reason,path))
        excluded.append([r["original"],reason])
        return
    nearest = min(nearest, gap)
    hashes[split].append(value)
    pixels.add(gray)
    boxes[split].update(NAMES[c] for c,*_ in labels)
    rows[split].append(dict(r,sha256=sha,phash=ph))


def extra(path, group, source):
    add(dict(image=path.as_posix(),label=path.with_suffix(".txt").as_posix(),
             split="train",group=group,original=source,reviewed="yes",
             reviewer="automated checks and AI sample review, provisional"))


def multiview(wait_seconds=0):
    deadline = time.monotonic()+wait_seconds
    assert digest(HF/"train.jsonl")==TRAIN_SHA
    out = ROOT/"multiview"
    out.mkdir(exist_ok=True)
    pins = json.loads((HF/"hashes.json").read_text())
    selected = [json.loads(l) for l in (HF/"train.jsonl").read_text().splitlines() if "_TOP_" in l]
    assert len(selected)==672
    for r in selected:
        src = HF/"top"/Path(r["file_name"]).name
        while not src.exists() and time.monotonic()<deadline:
            time.sleep(3)
        assert r["split"]=="train" and digest(src)==pins[src.name], src
        w,h = r["width"],r["height"]
        im = cv2.imread(str(src),cv2.IMREAD_REDUCED_COLOR_2)
        assert im.shape[:2]==(h//2,w//2)
        obj = r["objects"]
        assert len(obj["bbox"])==len(obj["category_names"])==1
        c = MAPPING[obj["category_names"][0]]
        x,y,a,b = obj["bbox"][0]
        if not (0<=x<x+a<=w and 0<=y<y+b<=h):
            excluded.append([src.name,"source box outside image"])
            continue
        p = out/("mv_"+src.name)
        assert cv2.imwrite(str(p),cv2.resize(im,(768,round(768*h/w)),interpolation=cv2.INTER_AREA),
                           [cv2.IMWRITE_JPEG_QUALITY,94])
        p.with_suffix(".txt").write_text(f"{c} {(x+a/2)/w:.8f} {(y+b/2)/h:.8f} {a/w:.8f} {b/h:.8f}\n")
        extra(p,"multiview-top",r["file_name"])


def synthetic():
    parents = {r["sha256"] for r in rows["train"] if r["group"]=="local-dec14"}
    scenes = [json.loads(l) for l in (ROOT/"scenes.jsonl").read_text().splitlines()]
    assert len(scenes)==len(set(m["seed"] for m in scenes))==2000
    for i,m in enumerate(scenes):
        assert m["name"]==f"syn_{i:04}"
        path = ROOT/"synthetic"/(m["name"]+".jpg")
        assert cv2.imread(str(path)).shape==(576,768,3)
        labels = read_labels(path.with_suffix(".txt"))
        for p,(c,x,y,w,h) in zip(m["instances"],labels,strict=True):
            assert p["parent"] in parents and p["visible"]>=0.78*p["area"]
            assert c==p["c"] and max(abs(p[k]-v) for k,v in zip(
                ("cx","cy","w","h"),(768*x,576*y,768*w,576*h)))<0.001
        extra(path,"local-dec14",m["name"])
    return dict(modes=dict(Counter(m["mode"] for m in scenes)),
                boxes=sum(len(m["instances"]) for m in scenes),
                min_visibility=min(p["visible"]/p["area"] for m in scenes for p in m["instances"]))


def bundle(heldout):
    splits = ("id_test","shift") if heldout else ("train","val")
    dest = Path("artifacts")/("countguard-v2-heldout.zip" if heldout else "countguard-v2.zip")
    checks = {}
    with zipfile.ZipFile(dest,"w") as z:
        def put(name,raw):
            assert name not in checks
            checks[name]=hashlib.sha256(raw).hexdigest()
            z.writestr(zipfile.ZipInfo(name),raw)
        index=[]
        for s in splits:
            for row in rows[s]:
                image=Path(row["image"])
                uid=image.stem if image.parent==ROOT/"synthetic" else row["sha256"]
                key=f"images/{s}/{uid}{image.suffix.lower()}"
                put(key,image.read_bytes())
                put(f"labels/{s}/{uid}.txt",Path(row["label"]).read_bytes())
                index.append(dict(file=key,group=row["group"],source=row["original"]
                    if row["group"]!="local-dec14" else uid,phash=row["phash"]))
        put("index.json",json.dumps(index).encode())
        if not heldout:
            for name,pin in json.loads(Path("configs/weights.json").read_text()).items():
                put(name,(Path("artifacts")/name).read_bytes())
                assert checks[name]==pin
            put("scenes.jsonl",(ROOT/"scenes.jsonl").read_bytes())
            put("docs/multiview.md",(HF/"README.md").read_bytes())
            put("docs/audit.json",(ROOT/"audit.json").read_bytes())
            put("configs/study.json",Path("configs/study.json").read_bytes())
            put("data.json",json.dumps(dict(train="images/train",val="images/val",names=NAMES)).encode())
        else:
            put("classes.json",json.dumps(NAMES).encode())
        for doc in ("docs/SOURCES.md","docs/SOURCES-V2.md"):
            put(doc,Path(doc).read_bytes())
        z.writestr(zipfile.ZipInfo("checksums.json"),json.dumps(checks,sort_keys=True))
    print(dest,digest(dest),dest.stat().st_size)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    for split in ("sealed/shift","id_test","val","train"):
        for row in csv.DictReader(open("data/"+split+".csv", encoding="utf8")):
            assert row["split"]==Path(split).name
            add(row,True)
    synth = synthetic()
    assert len(rows["train"])==3452
    print("Frozen and synthetic checks passed",synth,flush=True)
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-seconds", type=int, default=0,
                        help="Allow a concurrent download time to finish")
    multiview(parser.parse_args().wait_seconds)
    from guard.roboflow_v2 import integrate
    integrate(ROOT, extra, excluded)
    assert {"rsi", "siti"} <= {r["group"] for r in rows["train"]}
    stats = dict(splits={s:dict(images=len(rs),groups=dict(Counter(r["group"] for r in rs)),
                                boxes=boxes[s]) for s,rs in rows.items()},
                 synthetic=synth,min_cross_split_phash_distance=nearest,
                 excluded=dict(Counter(reason for _,reason in excluded)))
    for s,rs in rows.items():
        save_csv(ROOT/(s+".csv"),rs)
    (ROOT/"excluded.json").write_text(json.dumps(excluded,indent=2))
    (ROOT/"audit.json").write_text(json.dumps(stats,indent=2))
    print(stats)
    bundle(False)
    bundle(True)
