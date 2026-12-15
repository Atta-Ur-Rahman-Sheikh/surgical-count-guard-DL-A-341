"""Development-only stress inputs and transparent single-label YOLO post-processing."""
import json
from pathlib import Path
import cv2
import numpy as np
from guard.ort_study import OUT, MODELS, rows, load, prepare, session
from guard.data import read_labels

STRESS = ('motion','dark','bright','glare','jpeg','occlusion','overlap','background')


def annotated(row):
    image = load(row)
    h,w = image.shape[:2]
    return image, [[c, (x-a/2)*w,(y-b/2)*h,(x+a/2)*w,(y+b/2)*h]
                   for c,x,y,a,b in read_labels(Path(row['label']))]


def alter(image,gt,kind,donor=None):
    im = image.copy()
    h,w = im.shape[:2]
    _,l,t,r,b = gt[0]
    x,y = int((l+r)/2),int((t+b)/2)
    if kind=='motion':
        im = cv2.blur(im,(17,1))
    elif kind in ('dark','bright'):
        im = np.clip(im*(.35 if kind=='dark' else 1.65),0,255).astype('uint8')
    elif kind=='glare':
        yy,xx = np.ogrid[:h,:w]
        gain = np.exp(-((xx-x)**2+(yy-y)**2)/(2*(.085*w)**2))
        im = np.minimum(255,im+220*gain[:,:,None]).astype('uint8')
    elif kind=='jpeg':
        im = cv2.imdecode(cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,8])[1],1)
    elif kind=='occlusion':
        if b-t>r-l:
            im[int(y-.16*(b-t)):int(y+.16*(b-t)),int(l):int(r)] = 85
        else:
            im[int(t):int(b),int(x-.16*(r-l)):int(x+.16*(r-l))] = 85
    elif kind=='overlap':
        # Rectangular donor patch, limited to 30% of target box area.
        other,g = annotated(donor)
        c,x1,y1,x2,y2 = g[0]
        patch = other[int(y1):int(y2),int(x1):int(x2)]
        ph,pw = patch.shape[:2]
        scale = min(1., (.30*(r-l)*(b-t)/(ph*pw))**.5, w/pw,h/ph)
        pw,ph = max(1,int(pw*scale)),max(1,int(ph*scale))
        left,top = max(0,min(w-pw,x-pw//2)),max(0,min(h-ph,y-ph//2))
        im[top:top+ph,left:left+pw] = cv2.resize(patch,(pw,ph))
        gt = gt+[[c,left,top,left+pw,top+ph]]
    elif kind=='background':
        im[:] = 114
        for _,a,d,e,f in gt:
            im[int(d):int(f)+1,int(a):int(e)+1] = image[int(d):int(f)+1,int(a):int(e)+1]
    elif kind!='clean':
        raise ValueError(kind)
    return im,gt


def predict(net,im):
    data,(dx,dy,w,h) = prepare(im)
    out = net.run(None,{'images':data})[0][0].T
    scores = out[:,4:].max(1)
    keep = scores>=.001
    scores = scores[keep]
    if not scores.size:
        return []
    boxes = out[keep,:4].copy()
    boxes[:,:2] -= boxes[:,2:]/2
    ids = cv2.dnn.NMSBoxes(boxes.tolist(),scores.tolist(),.001,.48)
    classes = out[keep,4:].argmax(1)
    boxes[:,2:] += boxes[:,:2]
    boxes[:,::2] = np.clip((boxes[:,::2]-dx)/w,0,1)*im.shape[1]
    boxes[:,1::2] = np.clip((boxes[:,1::2]-dy)/h,0,1)*im.shape[0]
    return [[int(classes[j]),float(scores[j]),*boxes[j].tolist()] for j in np.asarray(ids).flatten()[:300]]


def evaluate(net, records, kind='clean'):
    predictions = []
    for i,row in enumerate(records):
        im,gt = alter(*annotated(row),kind,records[(i+67)%len(records)])
        predictions.append(dict(id=Path(row['image']).stem, truth=gt, boxes=predict(net,im)))
    return predictions


def ood(net):
    import matplotlib,sklearn,ultralytics
    images = [Path(matplotlib.get_data_path())/'sample_data/grace_hopper.jpg']
    images += [Path(sklearn.__file__).parent/'datasets/images'/file for file in ('china.jpg','flower.jpg')]
    images += [Path(ultralytics.__file__).parent/'assets'/file for file in ('bus.jpg','zidane.jpg')]
    return [dict(id=p.name,truth=[],boxes=predict(net,cv2.imread(str(p)))) for p in images]


if __name__=='__main__':
    samples = rows('val')
    for model in MODELS:
        net = session(model)
        for kind in (['clean',*STRESS,'ood'] if model=='yolo11s' else ['clean']):
            pred = ood(net) if kind=='ood' else evaluate(net,samples,kind)
            (OUT/f'{model}-{kind}.json').write_text(json.dumps(pred))
            print(model,kind,len(pred),flush=True)
