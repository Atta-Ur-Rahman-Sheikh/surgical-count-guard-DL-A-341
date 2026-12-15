"""Paired synthetic detection streams with known truth. No video accuracy claims."""
import json
import random
from collections import Counter
from guard.table_tracks import TableTracker
from guard.inventory import Accountability
from guard.ort_study import OUT

def scenario(seed, case):
    rng=random.Random(seed*100+case)
    for f in range(150):
        missing = 60<=f and (case%2 or f<99)
        truth=Counter()
        observations=[]
        for i,name in enumerate(['scissors','ring_clamp','bowl','thumb_forceps']):
            if i==0 and missing:
                continue
            truth[name]+=1
            if (i==2 and 47<=f<54) or (f>=40 and rng.random()<.07):
                continue
            x=40+110*i+rng.uniform(-3,3)
            score=rng.uniform(.65,.98) if f<40 or rng.random()>.1 else .15
            observations.append(dict(track=i+1+(10 if i==0 and f>=99 else 0),
                label=name,xyxy=[x,80,x+64,200],confidence=score))
        if f>=40 and rng.random()<.07:
            observations.append(dict(track=90+f,label="bowl",xyxy=[270,240,355,315],confidence=.55))
        yield f,truth,observations


def run(seed):
    score={k:Counter() for k in ['frame','temporal']}
    for case in range(12):
        tracker=TableTracker(10)
        engine=Accountability(10)
        for f,truth,obs in scenario(seed,case):
            tracks=tracker.update(obs,(360,512))
            review=engine.update(f+1,tracks)
            if f==0:
                initial=truth.copy()
            if f<40:
                continue
            for k,counts in [('frame',Counter(d['label'] for d in obs if d['confidence']>=.25)),
                             ('temporal',Counter(review.current))]:
                s=score[k]
                s['frames']+=1
                s['correct']+=int(truth==counts)
                if f==149:
                    if truth!=initial:
                        s['positive']+=1
                        s['flagged']+=int(counts!=initial)
                    else:
                        s['negative']+=1
                        s['false_alarm']+=int(counts!=initial)
    return score


if __name__=='__main__':
    results={seed:run(seed) for seed in (17,42,73)}
    (OUT/'temporal.json').write_text(json.dumps(results,indent=2))
    print(results)
