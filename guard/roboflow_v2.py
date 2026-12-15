"""Curate training-only Roboflow exports against pinned ZIP contents."""
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml

from guard.prepare import digest

PINS = {
    "rsi": "bfc58ce23b60c9252fb0d14576e8d3015b7454f7d52365baa270cd2a2ad520c3",
    "siti": "c4a25d292f914d1bdfec78ae7fb93df89e465c4b125ef8a77ba996f9485f34cf",
}
RSI = [4, 6, 9, 3, 6, 6]
# Reannotated full instruments in a 400 x 400 preview of the pinned square images.
# Keys are indices in the sorted training label list. Non-target tools are background.
SITI = {
    51: {
        9: [(52,12,202,103)], 8: [(218,116,267,227)], 2: [(190,134,206,211)],
        4: [(276,125,294,201),(294,126,314,216),(316,126,335,214)],
        3: [(39,176,64,226),(52,245,86,329),(96,245,133,329),(136,243,172,330)],
        6: [(181,236,234,343),(231,233,281,323),(284,230,332,315)]},
    63: {
        9: [(270,81,366,234)], 8: [(0,273,64,318)], 2: [(140,149,171,227)],
        4: [(91,264,121,335),(123,270,158,350),(153,272,183,356)],
        3: [(56,26,91,87),(83,30,131,114),(120,36,173,122),(177,41,219,130)],
        6: [(26,129,78,219),(51,134,110,224),(79,144,136,255)]},
    89: {
        9: [(138,215,295,322)], 8: [(26,248,126,297)], 2: [(252,39,325,65)],
        4: [(144,122,222,152),(282,116,300,206),(311,107,332,198)],
        3: [(272,0,335,19),(134,14,219,60),(137,75,228,123),(247,68,337,106)],
        6: [(27,57,106,109),(24,86,108,132),(7,115,109,165)]},
    29: {
        0: [(69,307,124,363),(132,333,189,385)],
        4: [(329,299,354,368),(356,308,378,373)],
        1: [(343,110,387,252),(375,120,400,259)],
        6: [(48,22,92,102),(76,26,122,106),(179,46,232,133),(213,54,263,141),
            (266,69,318,157),(295,85,343,168),(37,133,86,213),(68,140,113,221),
            (255,181,305,278),(279,191,330,288),(28,221,76,304),(53,232,102,313),
            (206,311,265,380),(241,321,299,389)]},
    9: {
        0: [(317,24,360,69)], 9: [(65,317,209,400)], 8: [(228,35,317,79)],
        2: [(180,137,204,211)], 1: [(62,161,120,302)],
        3: [(139,27,172,105),(177,31,214,110),(200,127,247,210),(263,301,293,377)],
        4: [(207,312,225,386),(240,305,258,382),(367,293,380,350),(385,293,399,350)],
        6: [(107,225,157,312),(153,218,202,324),(196,212,244,329),(251,210,294,300),
            (292,209,333,287),(331,206,369,282),(369,209,400,280),
            (293,293,331,360),(328,299,359,361)]}
}


def convert_rsi(name, labels, im, names):
    family = Path(name).name.split("_")[0]
    ids = sorted(int(b[0]) for b in labels)
    if family == "group":
        if ids not in ([0,1,1,2,3,4,5], [0,1,1,3,4,5]):
            return None
        left, right = 0, 960
    else:
        if len(labels)!=1:
            return None
        if family=="kidney-dish" and ids==[0]:
            labels[0][0]=2
        if names[int(labels[0][0])] != family:
            return None
        # Exclude unlabelled equipment along the white side margins.
        left, right = 144, 816
    assert im.shape[:2]==(540,960)
    result = []
    for c,x,y,w,h in labels:
        x = (x*960-left)/(right-left)
        w = w*960/(right-left)
        if not (0<=x-w/2<x+w/2<=1 and 0<=y-h/2<y+h/2<=1):
            return None
        result.append((RSI[int(c)],x,y,w,h))
    return im[:,left:right],result


def integrate(root, extra, excluded):
    for source,pin in PINS.items():
        path = Path("data/candidates")/(source+".zip")
        assert digest(path)==pin
        out = root/source
        out.mkdir(exist_ok=True)
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            info = yaml.safe_load(z.read("data.yaml"))
            assert info["roboflow"]["license"]=="CC BY 4.0"
            labels = sorted(l for l in z.namelist() if l.startswith("train/labels/") and l.endswith(".txt"))
            assert len(labels)==(1343 if source=="rsi" else 103)
            used = set()
            for i,l in enumerate(labels):
                name = l.replace("/labels/","/images/")[:-4]+".jpg"
                original = source+"/"+name
                stem = Path(name).name.split(".rf.")[0]
                if source=="siti" and i not in SITI:
                    excluded.append([original,"SITI outside corrected subset"])
                    continue
                assert stem not in used
                used.add(stem)
                im = cv2.imdecode(np.frombuffer(z.read(name),np.uint8),1)
                if source=="siti":
                    assert im.shape[:2]==(640,640)
                    boxes = [(c,(a+b)/800,(y+d)/800,(b-a)/400,(d-y)/400)
                             for c,rects in SITI[i].items() for a,y,b,d in rects]
                else:
                    raw = [list(map(float,b.split())) for b in z.read(l).splitlines() if b.strip()]
                    converted = convert_rsi(name,raw,im,info["names"])
                    if converted is None:
                        excluded.append([original,"RSI inconsistent inventory or crop bounds"])
                        continue
                    im, boxes = converted
                p = out/f"{source}_{i:04}.jpg"
                assert cv2.imwrite(str(p),im,[cv2.IMWRITE_JPEG_QUALITY,95])
                p.with_suffix(".txt").write_text("".join(
                    f"{c} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n" for c,x,y,w,h in boxes))
                extra(p,source,original)
