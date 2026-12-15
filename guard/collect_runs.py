"""Verify private Kaggle outputs and report only complete three-seed comparisons."""
import csv, hashlib, io, json, math, statistics, zipfile
from pathlib import Path

SEEDS = (17,42,73)
VARIANTS = ('baseline','architecture','resolution','augmentation','loss_weight','focal','real')
OUT = Path('artifacts/study')
ARCHIVES = Path('artifacts/kaggle/v2')


def locate(filename, root=Path('.')):
    """Accept Kaggle downloads in the archive folder or the old project root."""
    candidates = [root / ARCHIVES / filename, root / filename]
    available = [p for p in candidates if p.is_file()]
    if len(available) == 2:
        def checksum(path):
            with path.open("rb") as fp:
                return hashlib.file_digest(fp, "sha256").digest()
        if checksum(available[0]) != checksum(available[1]):
            raise ValueError(f"Conflicting copies of {filename}. Check both locations.")
    return available[0] if available else candidates[0]


def collect():
    study = json.loads(Path('configs/study.json').read_text())
    weights = json.loads(Path('configs/weights.json').read_text())
    with Path('artifacts/countguard-v2.zip').open('rb') as f:
        bundle = hashlib.file_digest(f,'sha256').hexdigest()
    if bundle != 'bf26c8d51cca2de344701c8a46635b736ee67c9bdfc7a0b0e282f27ac5512561':
        raise ValueError("Different training bundle")
    collected={}
    todo=[]
    for variant in VARIANTS:
        for seed in SEEDS:
            real=variant=='real'
            job='baseline' if real else variant
            mode='real' if real else 'mixed'
            path=locate(f'v2-{job}-{seed}-{mode}.zip')
            if not path.exists():
                todo.append(path.name)
                continue
            with zipfile.ZipFile(path) as z:
                req=json.loads(z.read('request.json'))
                params={**study['base'],**study['variants'].get(job,{}),'seed':seed}
                ckpt=params.pop('weights')
                expected='focal-gamma2' if job=='focal' else 'bce'
                if (req['params']!=params or req['weights']!=ckpt or req['weights_sha256']!=weights[ckpt]
                        or req['bundle_sha256']!=bundle or req['synthetic']==real or
                        req.get('objective','bce')!=expected or z.testzip() is not None):
                    raise ValueError(path)
                log=list(csv.DictReader(io.StringIO(z.read('fit/results.csv').decode())))
                if [int(r['epoch']) for r in log]!=list(range(1,params['epochs']+1)):
                    raise ValueError(f'Incomplete epochs in {path}')
                scores=[float(r['metrics/mAP50-95(B)']) for r in log]
                if not all(math.isfinite(v) and 0<=v<=1 for v in scores):
                    raise ValueError(path)
                collected.setdefault(variant,{})[seed]=dict(map5095=max(scores),epoch=scores.index(max(scores))+1,
                    checkpoint_sha256=hashlib.sha256(z.read('fit/weights/best.pt')).hexdigest())
    results={}
    for v,d in collected.items():
        if len(d)==3 and len(collected.get('baseline',{}))==3:
            scores=[d[s]['map5095'] for s in SEEDS]
            deltas=[d[s]['map5095']-collected['baseline'][s]['map5095'] for s in SEEDS]
            results[v]=dict(mean=statistics.mean(scores),sd=statistics.stdev(scores),
                            paired_delta=statistics.mean(deltas),paired_sd=statistics.stdev(deltas))
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT/'ablations.json').write_text(json.dumps(dict(runs=collected,complete=results,missing=todo),indent=2))
    print('Verified',sum(map(len,collected.values())),'Missing',len(todo),'Complete comparisons',results)


if __name__=='__main__':
    collect()
