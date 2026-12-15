"""Causal table tracking for a fixed overhead view. No inventory decisions."""
from collections import Counter, deque
import numpy as np
from scipy.optimize import linear_sum_assignment


def geometry(a, b):
    """Pairwise overlap and displacement in units of the smaller box."""
    a, b = a[:, None], b[None, :]
    wa = np.maximum(1, a[..., 2:] - a[..., :2])
    wb = np.maximum(1, b[..., 2:] - b[..., :2])
    inter = np.maximum(0, np.minimum(a[..., 2:], b[..., 2:]) -
                       np.maximum(a[..., :2], b[..., :2])).prod(-1)
    iou = inter / np.maximum(1, wa.prod(-1)+wb.prod(-1)-inter)
    scale = np.minimum(wa, wb)
    shift = (a[..., :2] + a[..., 2:] - b[..., :2] - b[..., 2:]) / 2
    dist = np.linalg.norm(shift / np.maximum(scale, scale.max(-1, keepdims=True)*.24), axis=-1)
    ratio = np.maximum(wa/wb, wb/wa).max(-1)
    return iou, dist, ratio


class Candidate:
    def __init__(self, box, window):
        self.box = box
        self.raw = box
        self.votes = Counter()
        self.hits = deque(maxlen=window)
        self.label = None
        self.id = None
        self.byte = None
        self.gap = 0
        self.score = 0.
        self.active = False

    def observe(self, det, box):
        score, label = det["confidence"], det["label"]
        self.hits.append(score)
        alpha = .28 if self.gap == 0 else .52
        if self.id and score < .44:
            alpha = .025
        self.raw = box
        self.box = self.box*(1-alpha)+box*alpha
        self.gap = 0
        self.byte = det["track"] or self.byte
        self.score = score
        for name in self.votes:
            self.votes[name] *= .977
        self.votes[label] += score**2
        best = max(self.votes, key=self.votes.get)
        if not self.label or self.votes[best] > self.votes[self.label]*1.45:
            self.label = best


class TableTracker:
    def __init__(self, fps, start=.52):
        self.start = start
        self.next_id = 1
        self.pool = []
        self.set_rate(fps)

    def set_rate(self, fps):
        self.fps = fps if 5 <= fps <= 120 else 30
        self.window = max(6, round(.60*self.fps))
        self.need = max(4, round(.32*self.fps))
        self.hold = round(1.35*self.fps)
        for t in self.pool:
            t.hits = deque(t.hits, maxlen=self.window)

    def update(self, detections, shape, roi=(0, 0, 1, 1)):
        h,w = shape[:2]
        left,top,right,bottom = roi
        valid = []
        for d in detections:
            x,y,u,v = d['xyxy']
            if (left <= (x+u)/(2*w) <= right and top <= (y+v)/(2*h) <= bottom
                    and u>x and v>y and d['confidence'] >= .10):
                valid.append(d)
        # Reject persistent part-boxes (e.g. a bent tip inside an entire instrument).
        if valid:
            rects = np.array([d['xyxy'] for d in valid], dtype=float)
            area = (rects[:,2:]-rects[:,:2]).prod(1)
            shared = np.maximum(0,np.minimum(rects[:,None,2:],rects[None,:,2:]) -
                                np.maximum(rects[:,None,:2],rects[None,:,:2])).prod(-1)
            conf = np.array([d["confidence"] for d in valid])
            part = ((shared > .76*area[:,None]) & (area[:,None] < .6*area) &
                    (conf > .35) & (conf > conf[:,None]-.2)).any(1)
            valid = [d for d,drop in zip(valid,part) if not drop]
        boxes = np.array([d["xyxy"] for d in valid], dtype=float).reshape(-1,4)
        matched, used = {}, set()
        if self.pool and valid:
            old = np.array([t.box for t in self.pool])
            iou, dist, ratio = geometry(old, boxes)
            same = np.array([[bool(t.byte and t.byte==d["track"]) for d in valid] for t in self.pool])
            priority = np.array([.14 if t.active else .04 if t.id else 0 for t in self.pool])[:,None]
            allowed = ((iou>.28) | (dist<.38) | (same & (dist<.58))) & (ratio<1.95) & (dist<.7)
            score = .48*iou + .35*np.maximum(0,1-dist) + .09*same + priority
            score += .25*np.array([d["confidence"] for d in valid])
            score[~allowed] = 0
            for a,b in zip(*linear_sum_assignment(-score)):
                if score[a,b] > .23:
                    matched[a] = b
                    used.add(b)
            # Compensate small camera translation on temporarily hidden boxes only.
            delta = [boxes[b]-self.pool[a].raw for a,b in matched.items()
                     if self.pool[a].active and not self.pool[a].gap and valid[b]['confidence']>.5]
            if len(delta)>=5:
                motion = np.median(np.array(delta).reshape(-1,2),axis=0)
                for a,t in enumerate(self.pool):
                    if a not in matched:
                        t.box += np.tile(motion,2)
        for a,t in enumerate(self.pool):
            if a in matched:
                b = matched[a]
                t.observe(valid[b], boxes[b])
            else:
                t.hits.append(0.)
                t.gap += 1
                if t.gap>self.hold and t.active:
                    t.active = False
                    t.hits.clear()
        for b,d in enumerate(valid):
            if b in used or d["confidence"] < .34:
                continue
            x,y,u,v = boxes[b]
            if (v>=.985*h and y>.69*h and d['label'] != 'bowl') or x<.008*w or u>.992*w:
                continue
            if self.pool:
                overlap,dist,_ = geometry(np.array([t.box for t in self.pool]), boxes[b:b+1])
                if np.any((overlap>.35)|(dist<.37)):
                    continue
            t = Candidate(boxes[b], self.window)
            t.observe(d, boxes[b])
            self.pool.append(t)
        self.pool = [t for t in self.pool if t.gap <= (self.fps*8 if t.id else self.window//2)]
        result = []
        for t in self.pool:
            strong = sum(x>=self.start for x in t.hits)>=self.need
            consistent = sum(x>=.37 for x in t.hits)>=self.window*.82
            if not t.active and not t.gap and (strong or consistent) and sum(x>=.34 for x in list(t.hits)[-5:])>=4:
                if t.box[3]>.985*h and t.box[1]>.69*h and t.label!='bowl':
                    continue
                others = [a.box for a in self.pool if a.active]
                if others:
                    overlaps,dist,_ = geometry(np.asarray(others), t.box[None,:])
                    # Ignore a tip or handle nested inside a larger confirmed instrument.
                    other = np.asarray(others)
                    common = np.maximum(0, np.minimum(other[:,2:],t.box[2:]) -
                                        np.maximum(other[:,:2],t.box[:2])).prod(1)
                    area = (t.box[2:]-t.box[:2]).prod()
                    nested = (common > .43*area) & (area < .58*(other[:,2:]-other[:,:2]).prod(1))
                    if nested.any() or np.any((overlaps>.38)|(dist<.34)):
                        continue
                # Recover a nearby dormant identity following a long gap.
                dormant = [a for a in self.pool if a.id and not a.active and a!=t and a.gap>self.hold]
                if dormant and not t.id:
                    overlaps,dist,ratio = geometry(np.asarray([a.box for a in dormant]),t.box[None,:])
                    candidates = np.where((overlaps[:,0]>.29)&(ratio[:,0]<2.4))[0]
                    if len(candidates)==1:
                        old = dormant[candidates[0]]
                        t.id, old.id = old.id, None
                        old.hits.clear()
                t.active = True
                if t.id is None:
                    t.id = self.next_id
                    self.next_id += 1
            if t.active:
                state = 'held' if t.gap else 'weak' if t.score<.25 else 'seen'
                result.append(dict(track=t.id,label=t.label,xyxy=t.box.tolist(),state=state,
                                   confidence=None if t.gap else t.score,gap=t.gap))
        return sorted(result,key=lambda d:d['track'])
