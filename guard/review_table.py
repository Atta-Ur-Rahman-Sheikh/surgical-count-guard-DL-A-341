"""Reproduce the three YOLO11s V2 table reviews from the project root.
Use python -m guard.review_table. Set FFMPEG_EXE to a binary supporting h264_mf.
The --reuse option consumes previously generated clip-N JSONL files.
"""
import argparse
import os

def detect(output='artifacts/video-v2-stable'):
    import os
    from pathlib import Path
    os.environ['YOLO_CONFIG_DIR']=str(Path('.ultralytics').resolve())
    os.environ['MPLCONFIGDIR']=str(Path('tmp/mpl').resolve())
    import cv2,json,hashlib,torch,time
    from ultralytics import YOLO
    from guard.session import byte_tracker, observations
    from guard.data import NAMES
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    dest=Path(output)
    dest.mkdir(exist_ok=True)
    pt=Path('artifacts/models/yolo11s-v2-seed17-mixed-best.pt')
    assert hashlib.sha256(pt.read_bytes()).hexdigest()=='349974de0e1adad9022e94c42d52e2a6219d6ff8e6593ff6ca73b9a8643fccae'
    model=YOLO(str(pt))
    assert model.names==dict(enumerate(NAMES))
    for i,p in enumerate(sorted(Path('my dataset').glob('*.mp4')),1):
     cap=cv2.VideoCapture(str(p))
     length=int(cap.get(7))
     tracker=byte_tracker()
     start=time.monotonic()
     with (dest/f'clip-{i}.jsonl').open('w') as fp:
      for n in range(length):
       ok,frame=cap.read()
       assert ok,(i,n)
       items=observations(model,tracker,frame,device='cpu')
       print(json.dumps(dict(frame=n,items=items)),file=fp)
       if n%100==0:fp.flush();print(i,n,round(time.monotonic()-start,1),flush=True)
      assert not cap.read()[0]
     cap.release()
     print('complete',i,length,flush=True)

def stabilize():
    from guard.table_tracks import TableTracker
    from pathlib import Path
    import cv2,json,numpy as np
    from collections import Counter
    dest=Path('artifacts/video-v2-stable')
    for i,p in enumerate(sorted(Path('my dataset').glob('*.mp4')),1):
     cap=cv2.VideoCapture(str(p))
     fps=cap.get(5); shape=(cap.get(4),cap.get(3))
     tracker=TableTracker(fps)
     lines=(dest/f'clip-{i}.jsonl').read_text().splitlines()
     assert len(lines)==int(cap.get(7))
     cap.release()
     history=[]
     with (dest/f'stable-{i}.jsonl').open('w') as f:
      for n,line in enumerate(lines):
       det=json.loads(line)['items']
       items=tracker.update(det,shape,(.055,.055,.94,.95))
       history.append(items)
       print(json.dumps(dict(frame=n,items=items)),file=f)

def export():
    from pathlib import Path
    import numpy as np,cv2,json,subprocess,time
    cv2.setNumThreads(2)
    ff=os.environ.get("FFMPEG_EXE",r'C:/Program Files/Softdeluxe/Free Download Manager/ffmpeg.exe')
    dest=Path('artifacts/video-v2-stable')
    ink=(244,245,247);muted=(189,181,177);dark=(24,21,20);mint=(184,240,129)
    palette=[mint,(91,193,255),(254,211,110),(211,149,255),(120,235,246)]
    def txt(img,s,x,y,size=.6,c=ink,b=1):
     cv2.putText(img,s,(x,y),0,size,c,b,cv2.LINE_AA)
    def render(i,path):
     cap=cv2.VideoCapture(str(path))
     fps=cap.get(5)
     length=int(cap.get(7))
     f=dest/f'stable-{i}.jsonl'
     frames=[json.loads(l) for l in f.read_text().splitlines()]
     assert len(frames)==length
     out=dest/f'CountGuard-{i:02}-YOLO11s-V2-stable.mp4'
     cmd=[ff,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','1920x960','-r',str(fps),'-i','pipe:0','-i',str(path),'-map','0:v:0','-map','1:a:0','-c:a','copy','-vf','format=nv12','-c:v','h264_mf','-b:v','11000k','-movflags','+faststart',str(out)]
     proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
     base=np.full((960,1920,3),dark,np.uint8)
     base[:92,:]=(34,29,27)
     base[92:96,:]=[62,59,56]
     txt(base,'COUNT GUARD',30,57,1,ink,2)
     txt(base,'YOLO11s V2   /   Stabilized table tracks',335,55,.68,mint)
     txt(base,f'CLIP  0{i}',1002,55,.75,ink,2)
     txt(base,'ID',1559,130,.54,muted)
     txt(base,'INSTRUMENT',1630,130,.54,muted)
     txt(base,'STATE',1826,130,.54,muted)
     base[143,1559:1897]=muted
     txt(base,'HOLD = last position, up to 1.35s',1559,902,.55,muted)
     txt(base,'LOW = weak   /   OK = observed',1559,937,.56,mint)
     for n,r in enumerate(frames):
      ok,fr=cap.read()
      assert ok and r['frame']==n
      h,w=fr.shape[:2]
      im=base.copy()
      cv2.resize(fr,(1536,864),dst=im[96:,:1536],interpolation=cv2.INTER_LINEAR)
      items=sorted(r['items'],key=lambda b:b['track'] or 100000)
      txt(im,f'{n/fps:05.2f} / {length/fps:05.2f} s',1165,55,.69)
      txt(im,f'Frame {n+1}',1380,55,.62,muted)
      held=sum(b['state']=='held' for b in items)
      weak=sum(b['state']=='weak' for b in items)
      txt(im,f'{len(items)} active tracks' if items else 'Confirming tracks',1558,41,.78,ink,2)
      txt(im,f'{len(items)-held-weak} observed    {weak} weak    {held} held',1558,74,.53,muted)
      gap=min(32,706//max(len(items),1))
      taken=[];letter=0
      for j,b in enumerate(items):
       x,y,u,v=np.rint(np.array(b['xyxy'])*np.array([1536/w,864/h]*2)).astype(int)
       y+=96;v+=96
       tid=b['track']
       state=b['state']
       col=(70,171,255) if state=='held' else (133,220,254) if state=='weak' else mint
       tag=str(tid)
       yy=166+j*gap
       size=min(.61,gap/33)
       txt(im,tag,1559,yy,size,col)
       txt(im,b['label'].replace('_',' ').capitalize(),1630,yy,size,ink)
       txt(im,{'weak':'LOW','held':'HOLD','seen':'OK'}[state],1828,yy,.53,col)
       x,u=np.clip([x,u],0,1534);y,v=np.clip([y,v],96,958)
       if state=='held':
        for xx in range(x,u,17):
         for yy in (y,v):cv2.line(im,(xx,yy),(min(xx+9,u),yy),col,2)
        for yy in range(y,v,17):
         for xx in (x,u):cv2.line(im,(xx,yy),(xx,min(yy+9,v)),col,2)
       else:cv2.rectangle(im,(x,y),(u,v),col,2,cv2.LINE_AA)
       tw=12+cv2.getTextSize(tag,0,.55,2)[0][0]
       candidates=[(max(0,min(1535-tw,a)),max(96,min(934,d))) for d in (y,y-25,v-25,v,y+25,v-50,(y+v)//2) for a in (x,u-tw)]
       a,d=min(candidates,key=lambda p:sum(p[0]<tx+width and p[0]+tw>tx and abs(p[1]-ty)<26 for tx,ty,width in taken))
       taken.append((a,d,tw))
       cv2.rectangle(im,(a,d),(a+tw,d+24),col,-1)
       txt(im,tag,a+6,d+18,.55,dark,2)
      im[92:96,:round(1920*(n+1)/length)]=mint
      if n==length//2:cv2.imwrite(str(dest/f'preview-{i}.jpg'),cv2.resize(im,(1152,576),interpolation=3))
      proc.stdin.write(im.tobytes())
     proc.stdin.close()
     assert proc.wait()==0
     cap.release()
     print(out,out.stat().st_size,flush=True)
    for i,p in enumerate(sorted(Path('my dataset').glob('*.mp4')),1):render(i,p)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reuse', action='store_true')
    if not parser.parse_args().reuse:
        detect()
    stabilize()
    export()
