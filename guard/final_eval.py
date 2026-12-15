"""One frozen evaluation of the two preselected FP32 models. Never used by training."""
import hashlib
import json
from pathlib import Path
from guard.ort_study import OUT, rows, session
from guard.predictions import evaluate as infer
from guard.scoring import evaluate, calibration_report, read, MIN_SCORE, THRESHOLD, REJECT

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    models=['yolo11n','yolo11s']
    splits=['id_test','shift']
    cfg=read('calibration')['params']
    lock=dict(models={m:digest(OUT/(m+'.onnx')) for m in models},
              selection='yolo11s',baseline='yolo11n',reason='Highest validation AP across IoU thresholds',
              imgsz=512,nms=.48,agnostic=True,confidence=THRESHOLD,minimum=MIN_SCORE,
              calibration=cfg,accept=REJECT,seed=17,
              manifests={s:digest('data/v2/'+s+'.csv') for s in splits},
              code={s:digest('guard/'+s+'.py') for s in ['predictions','scoring','ort_study','final_eval']})
    nets={m:session(m) for m in models}
    final=OUT/'frozen'
    final.mkdir(exist_ok=False)
    (final/'protocol.json').write_text(json.dumps(lock,indent=2))
    results={}
    for split in splits:
        images=rows(split)
        assert all(r['split']==split for r in images)
        for model in models:
            name=model+'-'+split
            pred=infer(nets[model],images)
            (final/(name+'.json')).write_text(json.dumps(pred))
            stats=evaluate(pred)
            if model==lock['selection']:
                stats['calibration']=calibration_report(pred,cfg)
            results[name]=stats
            print('Completed',name,len(images),flush=True)
    (final/'results.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
