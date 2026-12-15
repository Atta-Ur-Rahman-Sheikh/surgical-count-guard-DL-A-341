"""Score post-NMS V2 predictions. All thresholds fixed before test access."""
import json
import re
from collections import Counter,defaultdict
import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from ultralytics.utils.metrics import ap_per_class

from guard.data import NAMES
from guard.ort_study import OUT, rows

THRESHOLD = .25
MIN_SCORE = .10
REJECT = .80


def iou(box, gold):
    a,b,c,d = box
    x,y,u,v = gold
    cross = max(0,min(c,u)-max(a,x))*max(0,min(d,v)-max(b,y))
    return cross/max(1e-9,(c-a)*(d-b)+(u-x)*(v-y)-cross)


def matches(record):
    """Descending confidence matching with a fresh assignment for each IoU."""
    gold = record["truth"]
    used = [set() for _ in range(10)]
    for label,score,*box in sorted(record["boxes"],key=lambda b:-b[1]):
        candidates = sorted(((iou(box,g[1:]),j) for j,g in enumerate(gold) if label==g[0]),reverse=True)
        ok = []
        for k,claimed in enumerate(used):
            idx = next((j for overlap,j in candidates if j not in claimed and overlap >= (50+5*k)/100),None)
            ok.append(idx is not None)
            if idx is not None:
                claimed.add(idx)
        yield label,score,ok


def evaluate(pred,threshold=THRESHOLD):
    truth,labels,scores,correct = [],[],[],[]
    tp,found = Counter(),Counter()
    exact,absolute = 0,0
    errors=[]
    for r in pred:
        gt = Counter(g[0] for g in r['truth'])
        truth.extend(g[0] for g in r['truth'])
        counts = Counter()
        hits = 0
        for c,s,ok in matches(r):
            labels.append(c)
            scores.append(s)
            correct.append(ok)
            if s>=threshold:
                found[c]+=1
                tp[c]+=int(ok[0])
                counts[c]+=1
                hits+=int(ok[0])
        exact += counts==gt
        absolute += abs(sum(counts.values())-sum(gt.values()))
        if hits!=sum(gt.values()) or hits!=sum(counts.values()):
            errors.append(r['id'])
    support=Counter(truth)
    if not support:
        raise ValueError("No positive support")
    by_class={}
    for c,n in sorted(support.items()):
        by_class[NAMES[c]]=dict(n=n,tp=tp[c],fp=found[c]-tp[c],fn=n-tp[c],
            precision=tp[c]/max(1,found[c]),recall=tp[c]/n,f1=2*tp[c]/(n+found[c]))
    if scores:
        ap=ap_per_class(np.array(correct,bool),np.array(scores),np.array(labels),np.array(truth),
                        names=dict(enumerate(NAMES)))[5]
    else:
        ap=np.zeros((len(support),10))
    return dict(n=len(pred),objects=len(truth),tp=sum(tp.values()),fp=sum(found.values())-sum(tp.values()),
                fn=len(truth)-sum(tp.values()),precision=sum(tp.values())/max(1,sum(found.values())),
                recall=sum(tp.values())/len(truth),macro_recall=float(np.mean([v["recall"] for v in by_class.values()])),
                macro_f1=float(np.mean([v["f1"] for v in by_class.values()])),map50=float(ap[:,0].mean()),
                map5095=float(ap.mean()),exact_class_count=exact/len(pred),count_mae=absolute/len(pred),
                per_class=by_class,failures=errors)


def calibration_data(pred):
    pairs = [(s,int(ok[0])) for r in pred for _,s,ok in matches(r) if s>=MIN_SCORE]
    if not pairs:
        return np.array([]),np.array([])
    return np.array(pairs).T


def reliability(score,y):
    bins=[]
    if not len(score):
        return dict(ece=None,n=0,bins=[])
    groups=np.minimum(9,np.floor(score*10).astype(int))
    for k in sorted(set(groups)):
        ids=groups==k
        bins.append(dict(bin=int(k),n=int(ids.sum()),confidence=float(score[ids].mean()),accuracy=float(y[ids].mean())))
    return dict(ece=sum(b['n']*abs(b['confidence']-b['accuracy']) for b in bins)/len(score),n=len(score),bins=bins)


def calibrate(scores,params):
    return expit(params['slope']*logit(np.clip(scores,1e-6,1-1e-6))+params['intercept'])


def calibration_report(pred,params):
    raw,y=calibration_data(pred)
    adjusted=calibrate(raw,params)
    total=sum(len(r['truth']) for r in pred)
    curve=[]
    for cutoff in (0,.5,.6,.7,.8,.9,.95,.99):
        mask=adjusted>=cutoff
        curve.append(dict(cutoff=cutoff,accepted=int(mask.sum()),coverage=float(mask.mean()) if len(mask) else 0,
                          error=float(1-y[mask].mean()) if mask.any() else None,
                          recall=float(y[mask].sum()/total) if total else None))
    return dict(raw=reliability(raw,y),scaled=reliability(adjusted,y),curve=curve)


def fit_calibrator(pred):
    # One setup only. Split each filename series into early/late blocks, purge close hashes.
    series=defaultdict(list)
    for r in pred:
        m=re.fullmatch(r'(.+?)([0-9]+)_jpg',r['id'])
        series[m[1]].append((int(m[2]),r))
    train,check=[],[]
    for group in series.values():
        ordered=[r for _,r in sorted(group,key=lambda p:p[0])]
        j=len(ordered)//2
        train.extend(ordered[:j])
        check.extend(ordered[j:])
    from pathlib import Path
    ph={Path(r["image"]).stem:int(r["phash"],16) for r in rows('val')}
    check=[r for r in check if all((ph[r['id']]^ph[s['id']]).bit_count()>6 for s in train)]
    x,y=calibration_data(train)
    lr=LogisticRegression(random_state=341).fit(logit(np.clip(x,1e-6,1-1e-6))[:,None],y)
    params=dict(slope=float(lr.coef_[0,0]),intercept=float(lr.intercept_[0]))
    if params['slope']<=0:
        raise ValueError('Nonmonotone fit')
    return dict(params=params,fit=[r['id'] for r in train],check=[r['id'] for r in check],
                validation=calibration_report(check,params))


def read(name):
    return json.loads((OUT/(name+'.json')).read_text())


def dominated(points):
    return {k:[q for q,b in points.items() if all(x<=y for x,y in zip(b,a)) and any(x<y for x,y in zip(b,a))]
            for k,a in points.items()}


if __name__=='__main__':
    from guard.predictions import STRESS, MODELS
    metrics={}
    for k in [name+'-clean' for name in MODELS]+['yolo11s-'+s for s in STRESS]:
        m=metrics[k]=evaluate(read(k))
        print(k,*(round(m[key],4) for key in ('macro_f1','macro_recall','map5095','exact_class_count')))
    cal=fit_calibrator(read('yolo11s-clean'))
    latency=read('latency')
    pareto=dominated({k:(v['p95'],v['bytes'],-metrics[k+'-clean']['macro_recall']) for k,v in latency.items()})
    negatives=read('yolo11s-ood')
    ood={r['id']:dict(raw=sum(b[1]>=THRESHOLD for b in r['boxes']),
                       accepted=sum(float(calibrate(b[1],cal['params']))>=REJECT for b in r['boxes'] if b[1]>=MIN_SCORE),
                       peak=max((b[1] for b in r['boxes']),default=0)) for r in negatives}
    for name,data in [('metrics',metrics),('calibration',cal),('dominated',pareto),('negatives',ood)]:
        (OUT/(name+'.json')).write_text(json.dumps(data,indent=2))
    print(cal['params'],len(cal['fit']),len(cal['check']),cal['validation']['raw']['ece'],cal['validation']['scaled']['ece'])
    print(pareto,ood)
