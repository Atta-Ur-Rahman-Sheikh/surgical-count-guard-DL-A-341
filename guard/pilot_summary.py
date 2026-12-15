"""Aggregate completed pilot runs. Never substitute a missing replicate."""
import json
import statistics as st
from pathlib import Path
OUT=Path("artifacts/study")

ROOT=OUT/'pilot'
SEEDS=[17,42,73]
VARIANTS=['baseline','architecture','resolution','augmentation','focal','loss_weight']
LABELS=['Nano reference','Small checkpoint','416 px','No mosaic','Focal classification','Double class gain']
FIELDS=['metrics/mAP50-95(B)','metrics/mAP50(B)','metrics/precision(B)','metrics/recall(B)']


def summarize():
    scores={}
    configs={}
    for variant in VARIANTS:
        scores[variant]={}
        for seed in SEEDS:
            name=f'{variant}-{seed}'
            path=ROOT/(name+'.json')
            if not path.is_file():
                continue
            run=json.loads(path.read_text())
            assert run['job']==name and run['params']['seed']==seed and int(run['metrics']['epoch'])==2
            configs[variant,seed]=run['params']
            if variant!='baseline':
                changed={k for k,v in run['params'].items() if configs['baseline',seed][k]!=v}
                assert changed=={dict(architecture='model',resolution='imgsz',augmentation='mosaic',
                                     focal='objective',loss_weight='cls')[variant]}
            scores[variant][seed]={k:float(run['metrics'][k]) for k in FIELDS}
    summary={}
    table=[]
    for name,v in zip(LABELS,VARIANTS):
        s=scores[v]
        if len(s)<3:
            table.append(name+' & '+str(len(s))+'/3 & -- & -- '+chr(92)*2)
            continue
        summary[v]={}
        for metric in FIELDS:
            values=[s[i][metric] for i in SEEDS]
            delta=[s[i][metric]-scores['baseline'][i][metric] for i in SEEDS]
            summary[v][metric]=dict(mean=st.mean(values),sd=st.stdev(values),
                                     delta=st.mean(delta),delta_sd=st.stdev(delta))
        row=summary[v][FIELDS[0]]
        table.append(f"{name} & 3/3 & {row['mean']*100:.2f} $\\pm$ {row['sd']*100:.2f} & {row['delta']*100:+.2f} "+chr(92)*2)
    (OUT/'pilot.json').write_text(json.dumps(dict(runs=scores,summary=summary),indent=2))
    Path('docs/pilot-rows.tex').write_text('\n'.join(table)+'\n')
    print('\n'.join(table))


if __name__=='__main__':
    summarize()
