"""Grad-CAM of the highest pre-NMS class score through a shared YOLO11 backbone layer."""
import json
import numpy as np
import torch
import cv2
from ultralytics import YOLO
from guard.ort_study import prepare, OUT, rows, load
from guard.data import NAMES


def explain():
    torch.set_num_threads(4)
    model = YOLO(str(OUT/'yolo11s.pt')).model.eval().float()
    activations=[]
    handle=model.model[4].register_forward_hook(lambda m,inputs,y: activations.append(y))
    examples=[]
    metrics=[]
    samples=rows('val')
    for family in [2,3,4]:
        row=next(r for r in samples if int(open(r['label']).read().split()[0])==family)
        im=load(row)
        data,(x,y,w,h)=prepare(im)
        activations.clear()
        tensor=torch.from_numpy(data).requires_grad_(True)
        scores=model(tensor)[0][0,4:]
        cls,anchor=np.unravel_index(int(scores.detach().argmax()),scores.shape)
        value=scores[cls,anchor]
        feat=activations[0]
        grad=torch.autograd.grad(value,feat)[0]
        heat=torch.relu((feat*grad.mean((2,3),keepdim=True)).sum(1))[0].detach().numpy()
        if not heat.max()>0:
            raise RuntimeError("Empty Grad-CAM")
        heat=cv2.resize(heat/heat.max(),(512,512))
        mask=np.zeros((512,512),bool)
        for line in open(row['label']):
            _,cx,cy,bw,bh=map(float,line.split())
            mask[y+int((cy-bh/2)*h):y+int((cy+bh/2)*h),x+int((cx-bw/2)*w):x+int((cx+bw/2)*w)]=True
        metrics.append(dict(source=row['image'],label=NAMES[family],prediction=NAMES[cls],
                            anchor=int(anchor),score=value.item(),heat_inside=float(heat[mask].sum()/heat.sum()),
                            box_area=float(mask.mean())))
        frame=(data[0].transpose(1,2,0)[:,:,::-1]*255).astype('uint8').copy()
        cam=cv2.addWeighted(frame,.55,cv2.applyColorMap(np.uint8(heat*255),cv2.COLORMAP_TURBO),.45,0)
        pair=np.vstack([frame,cam])
        title=np.full((65,512,3),30,np.uint8)
        cv2.putText(title,f'{NAMES[cls]}   {value.item():.3f}',(20,41),0,.84,(255,255,255),2,cv2.LINE_AA)
        examples.append(np.vstack([title,pair]))
    handle.remove()
    cv2.imwrite(str(OUT/'gradcam.jpg'),np.hstack(examples))
    (OUT/'gradcam.json').write_text(json.dumps(metrics,indent=2))
    print(metrics)


if __name__=='__main__':
    explain()
