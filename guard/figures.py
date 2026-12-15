"""Generate figures and a failure ledger from saved development predictions."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import cv2
from pathlib import Path
from guard.predictions import annotated, alter, STRESS
from guard.scoring import OUT, read, rows, matches, evaluate
from guard.data import NAMES

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titleweight':'bold','axes.labelcolor':'#203348','axes.edgecolor':'#82929e'})
navy,teal,red='#193858','#007f79','#ba4a2d'
metrics=read('metrics')
times=read('latency')


def save(fig,name):
    fig.tight_layout()
    fig.savefig(OUT/(name+'.png'),dpi=200,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)


def charts():
    fig,ax=plt.subplots(figsize=(6,3.35))
    for k,v in times.items():
        x=v['p95']
        y=100*metrics[k+'-clean']['macro_recall']
        color=teal if 'int8' in k else navy
        ax.scatter(x,y,s=v['bytes']/120000,color=color,alpha=.85)
        label=k.replace('yolo11','').replace('-int8',' INT8') + (' FP32' if 'int8' not in k else '')
        ax.annotate(label,(x,y),xytext=(10,0) if x<120 else (-12,10),ha='left' if x<120 else 'right',textcoords='offset points')
    ax.set(xlim=(55,144),ylim=(93.3,96.7),xlabel='Batch-one CPU latency, p95 (ms)',ylabel='Macro recall (%)')
    ax.axvline(100,color='#b2b9bf',ls='--',lw=1)
    ax.grid(axis='y',alpha=.17)
    save(fig,'pareto')
    fig,ax=plt.subplots(figsize=(6,3.55))
    names=['clean',*STRESS]
    values=[metrics['yolo11s-'+k]['macro_f1']*100 for k in names]
    bars=ax.barh(['Clean','Motion blur','Dark','Bright','Glare','JPEG','Occlusion','Overlap','Gray background'],values,
                 color=[navy]+[teal if v>=values[0] else red for v in values[1:]])
    ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
    ax.set(xlim=(0,105),xlabel='Validation macro F1 (%)')
    ax.invert_yaxis()
    save(fig,'robustness')
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.55))
    cal=read('calibration')['validation']
    ax=axes[0]
    ax.plot([0,1],[0,1],'--',color='#b0bac4')
    for k,color in [('raw',navy),('scaled',teal)]:
        bins=cal[k]['bins']
        ax.plot([b['confidence'] for b in bins],[b['accuracy'] for b in bins],'-o',
                color=color,label=k.title()+'   ECE %.3f'%cal[k]['ece'],ms=4)
    ax.set(xlabel='Mean confidence',ylabel='Fraction correct',title='Reliability',xlim=(0,1),ylim=(-.04,1.05))
    ax.legend(loc='upper left',frameon=False,fontsize=9)
    ax=axes[1]
    curve=[r for r in cal['curve'] if r['error'] is not None]
    ax.plot([r['coverage'] for r in curve],[r['error'] for r in curve],'-o',color=navy,ms=4)
    pt=next(r for r in curve if r['cutoff']==.8)
    ax.scatter(pt['coverage'],pt['error'],s=58,color=red,zorder=3)
    ax.annotate('0.80 cutoff',(pt['coverage'],pt['error']),xytext=(-47,18),textcoords='offset points')
    ax.set(xlabel='Accepted fraction',ylabel='Error among accepted',title='Risk and coverage',xlim=(0,1.04))
    save(fig,'reliability')
    data=json.loads(Path('data/v2/audit.json').read_text())
    boxes=data['splits']['train']['boxes']
    original=json.loads(Path('data/audit.json').read_text())['splits']['train']['boxes']
    fig,ax=plt.subplots(figsize=(6,3.5))
    y=np.arange(len(NAMES))
    ax.barh(y,[boxes[n] for n in NAMES],color=teal,label='V2')
    ax.barh(y,[original[n] for n in NAMES],color=navy,label='V1')
    ax.set_yticks(y,[k.replace('_',' ') for k in NAMES])
    ax.legend(frameon=False)
    ax.set_xlabel('Training boxes including augmentation')
    save(fig,'distribution')


def failures():
    source=rows('val')
    clean=read('yolo11s-clean')
    fig,axes=plt.subplots(5,2,figsize=(6.3,9))
    ledger=[]
    for j,kind in enumerate(['motion','glare','jpeg','occlusion','overlap']):
        changed=read('yolo11s-'+kind)
        eligible=[]
        for i,(a,b) in enumerate(zip(clean,changed)):
            if evaluate_one(a) and not evaluate_one(b) and a['id'] not in [l['id'] for l in ledger]:
                eligible.append(i)
        i=eligible[len(eligible)//2]
        r=changed[i]
        ledger.append(dict(id=r['id'],kind=kind,truth=r['truth'],predictions=[b for b in r['boxes'] if b[1]>=.25],
                           clean=clean[i]['boxes'][0]))
        for col,item in enumerate([clean[i],r]):
            im,gt=alter(*annotated(source[i]),kind if col else 'clean',source[(i+67)%len(source)])
            for _,x,y,u,v in gt:
                cv2.rectangle(im,(int(x),int(y)),(int(u),int(v)),(100,245,85),4)
            for c,s,x,y,u,v in item['boxes']:
                if s>=.25:
                    cv2.rectangle(im,(int(x),int(y)),(int(u),int(v)),(30,140,250),2)
            ax=axes[j,col]
            ax.imshow(im[:,:,::-1])
            ax.set_title((kind.title() if col else NAMES[gt[0][0]].replace('_',' '))+
                         f"   {sum(b[1]>=.25 for b in item['boxes'])} / {len(gt)}",fontsize=9)
            ax.axis('off')
    save(fig,'failures')
    (OUT/'cases.json').write_text(json.dumps(ledger,indent=2))


def evaluate_one(r):
    results=[b for b in matches(r) if b[1]>=.25]
    return len(results)==len(r['truth']) and all(b[2][0] for b in results)


if __name__=='__main__':
    charts()
    failures()
