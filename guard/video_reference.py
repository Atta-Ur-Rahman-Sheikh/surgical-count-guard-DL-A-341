"""Reproduce the provisional development-video audit without loading YOLO."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from guard.data import NAMES
from guard.inventory import Accountability

OUT = Path("artifacts/study")


def align(boxes, detections):
    """Maximize match count at IoU >= .5, then summed overlap."""
    a = np.array(boxes, float).reshape(-1, 1, 4)
    b = np.array(detections, float).reshape(1, -1, 4)
    common = np.maximum(0, np.minimum(a[...,2:], b[...,2:])-np.maximum(a[...,:2], b[...,:2])).prod(-1)
    union = (a[...,2:]-a[...,:2]).prod(-1)+(b[...,2:]-b[...,:2]).prod(-1)-common
    overlap = common / np.maximum(union, 1e-9)
    score = np.where(overlap >= .5, 1 + min(overlap.shape) + overlap, 0)
    r, c = linear_sum_assignment(score, maximize=True)
    return [(int(i), int(j)) for i,j in zip(r,c) if score[i,j]]


def event_hits(reference, predictions, seconds):
    """Causal one-to-one pairing by family and sign, inclusive delay limit."""
    unused = sorted(predictions)
    delays = []
    for t, family, sign in sorted(reference):
        for p in unused:
            if p[1:] == (family, sign) and 0 <= p[0]-t <= seconds:
                delays.append(round(p[0]-t, 3))
                unused.remove(p)
                break
    return delays


def counts(active, families):
    freq = Counter(families[i] for i in active)
    return {k: freq[k] for k in NAMES}


def evaluate(key, data, reference, timeline):
    fps = data['fps']
    src = Path('my dataset') / data['file']
    if src.exists() and hashlib.sha256(src.read_bytes()).hexdigest()!=data['sha256']:
        raise ValueError('Original video changed')
    folder = Path('artifacts/video-revised')
    manifest = json.loads((folder/'hashes.json').read_text())[key]
    name = f'stable-{key}.jsonl'
    tracks = (folder/name).read_bytes()
    if manifest[data['file']]!=data['sha256'] or hashlib.sha256(tracks).hexdigest()!=manifest[name]:
        raise ValueError('Saved tracks changed')
    samples = tracks.splitlines()
    if len(samples)!=data['frames']:
        raise ValueError('Frame count mismatch')
    families = reference['families']
    scale = np.tile(np.array(reference['grid'])/[data['width'],data['height']],2)
    engine = Accountability(fps)
    active = set(data['initial'])
    start = counts(active, families)
    changes = {}
    for e in data['events']:
        if not 0<=e['frame']<len(samples) or e['delta'] not in (-1,1):
            raise ValueError('Invalid reference event')
        changes.setdefault(e['frame'],[]).append(e)
    pairs = Counter()
    gt = pred = correct = exact = total_ok = error = locked = 0
    checkpoints = []
    for f, raw in enumerate(samples):
        sample = json.loads(raw)
        if f != sample['frame']:
            raise ValueError('Out-of-order frames')
        for e in changes.get(f,[]):
            if (e['id'] in active) == (e['delta']>0):
                raise ValueError('Contradictory presence')
            (active.add if e['delta']>0 else active.remove)(e['id'])
        truth = counts(active, families)
        items = sample['items']
        r = engine.update(f+1,items)
        est = sum(r.current.values())
        if r.initial:
            locked += 1
            total_ok += est == len(active)
            exact += r.current == truth
            error += abs(est-len(active))
        timeline.append(dict(clip=key,frame=f,seconds=round(f/fps,4),reference=len(active),
                             locked_total=est if r.initial else '',reference_ring=truth['ring_clamp'],
                             locked_ring=r.current['ring_clamp'] if r.initial else '',
                             exact_families=int(r.current==truth) if r.initial else ''))
        boxes = data['keyframes'].get(str(f))
        if boxes is None:
            continue
        if set(boxes)!=active or len({x['track'] for x in items})!=len(items):
            raise ValueError('Check IDs at keyframe')
        gt += len(boxes)
        pred += len(items)
        matched = align(list(boxes.values()),[np.array(t['xyxy'])*scale for t in items])
        for i,j in matched:
            obj, track = list(boxes)[i], items[j]
            pairs[obj,track['track']] += 1
            correct += families[obj]==track['inventory_label']
        checkpoints.append(dict(frame=f,truth=len(boxes),tracks=len(items),matched=len(matched)))
    if not locked or len(checkpoints)!=len(data['keyframes']):
        raise ValueError('Incomplete audit')
    matrix = np.array([[pairs[i,j] for j in sorted({k[1] for k in pairs})] for i in families])
    idtp = int(matrix[linear_sum_assignment(matrix,maximize=True)].sum())
    actual = [(e['frame']/fps,families[e['id']],e['delta']) for e in data['events']]
    post = [a for a in actual if a[0]>(r.baseline_frame-1)/fps]
    detected = [((e['frame']-1)/fps,e['instrument'],-1 if e['event']=='Removed' else 1)
                for e in r.history for _ in range(e['quantity'])]
    return dict(initial=start,final=truth,estimated_initial=r.initial,estimated_final=r.current,
                lock=r.baseline_frame-1,locked=locked,total_ok=total_ok,exact=exact,absolute_error=error,
                gt=gt,pred=pred,matched=sum(pairs.values()),correct=correct,idtp=idtp,
                checkpoints=checkpoints,events=len(actual),post_lock_events=len(post),alerts=len(detected),
                hits={s:event_hits(actual,detected,s) for s in (1,2,3)},
                post_hits={s:event_hits(post,detected,s) for s in (1,2,3)},history=r.history)


def main():
    reference = json.loads(Path('annotations/video.json').read_text())
    timeline = []
    clips = {k:evaluate(k,d,reference,timeline) for k,d in reference['clips'].items()}
    totals = {field:sum(c[field] for c in clips.values()) for field,v in clips['1'].items()
              if isinstance(v,int) and field!='lock'}
    totals['idf1'] = 2*totals['idtp']/(totals['gt']+totals['pred'])
    totals['total_accuracy'] = totals['total_ok']/totals['locked']
    totals['mae'] = totals['absolute_error']/totals['locked']
    totals['final_exact'] = sum(c['final']==c['estimated_final'] for c in clips.values())
    totals['final_total_ok'] = sum(sum(c['final'].values())==sum(c['estimated_final'].values()) for c in clips.values())
    (OUT/'video-reference.json').write_text(json.dumps(dict(clips=clips,totals=totals),indent=2))
    with (OUT/'video-timeline.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(timeline[0]))
        writer.writeheader()
        writer.writerows(timeline)
    print(totals)
    for k,c in clips.items():
        print(k,{a:b for a,b in c.items() if type(b)==int},c['hits'])


if __name__=='__main__':
    main()

