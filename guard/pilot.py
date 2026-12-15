"""Small paired transfer pilot, distinct from the full Kaggle runs.
The seed-17 V2 feature extractor is fixed. Only the detection head is adapted.
"""
import csv
import hashlib
import json
import os
import random
import shutil
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO
from guard.focal import install_focal
from guard.data import NAMES
from guard.ort_study import OUT, rows

ROOT = OUT/'pilot'
SEEDS = [17,42,73]
DESIGN = {'baseline':{}, 'architecture':{'model':'yolo11s'}, 'resolution':{'imgsz':416},
          'augmentation':{'mosaic':0.},'focal':{'objective':'focal'},'loss_weight':{'cls':1.0}}


def materialize():
    groups = {}
    for r in rows('train'):
        key='synthetic' if Path(r['image']).stem.startswith('syn_') else r['group']
        groups.setdefault(key,[]).append(r)
    seed = random.Random(341)
    selected=[]
    for group,n in [('synthetic',24),('local-dec14',12),('rsi',12),('multiview-top',12),('ur5-other-series',12)]:
        selected.extend(seed.sample(groups[group],n))
    for split,files in [('train',selected),('val',rows('val'))]:
        for d in ['images','labels']:
            (ROOT/d/split).mkdir(exist_ok=True,parents=True)
        for r in files:
            assert r['split']==split
            uid=r['sha256']
            raw=Path(r['image']).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==uid
            (ROOT/'images'/split/(uid+'.jpg')).write_bytes(raw)
            shutil.copyfile(r['label'],ROOT/'labels'/split/(uid+'.txt'))
    cfg=ROOT/'data.yaml'
    cfg.write_text(json.dumps(dict(names=NAMES,path=str(ROOT.resolve()),train='images/train',val='images/val')))
    return cfg


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    cfg=materialize()
    for seed in SEEDS:
        for variant,delta in DESIGN.items():
            job=f'{variant}-{seed}'
            score=ROOT/(job+'.json')
            if score.exists():
                continue
            opts=dict(model='yolo11n',objective='bce',imgsz=320,batch=4,epochs=2,freeze=22,
                      mosaic=.5,close_mosaic=0,cls=.5,optimizer='AdamW',lr0=.0003,seed=seed,
                      workers=0,device='cpu',deterministic=True,val=False,plots=False,
                      amp=False,verbose=False,warmup_epochs=0.,weight_decay=.0005)
            opts.update(delta)
            print('Starting',job,flush=True)
            path=OUT/(opts['model']+'.pt')
            model=YOLO(str(path))
            if opts['objective']=='focal':
                model.add_callback('on_train_start',install_focal)
            params={k:v for k,v in opts.items() if k not in ['model','objective']}
            model.train(data=str(cfg.resolve()),project=str(ROOT.resolve()),name=job,exist_ok=True,**params)
            if opts['objective']=='focal':
                assert model.trainer.cg_focal_installed
            with (ROOT/job/'results.csv').open() as f:
                log=list(csv.DictReader(f))
            assert len(log)==2 and int(log[-1]['epoch'])==2
            result=dict(job=job,params=opts,start_sha=hashlib.sha256(path.read_bytes()).hexdigest(),metrics=log[-1])
            score.write_text(json.dumps(result,indent=2))
            print('Completed',job,log[-1]['metrics/mAP50-95(B)'],flush=True)


if __name__=='__main__':
    main()
