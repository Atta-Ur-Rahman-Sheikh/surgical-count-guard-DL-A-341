"""Generate 2,000 training scenes from the frozen local annotation set."""
import csv,cv2,numpy as np, json, random, hashlib
from pathlib import Path
cv2.setNumThreads(1)
base=Path('data/v2')
base.mkdir(exist_ok=True)
local={int(Path(r['label']).stem):r for r in csv.DictReader(open('annotations/local-reviewed.csv'))}
specs=[(3,0),(3,1),(0,2),(13,0),(5,0),(21,0),(18,0),(22,0),(20,0),(8,0),(8,1),(9,0),(10,0),(12,0),(14,0),(15,0),(17,0),(4,18),(16,0),(6,0),(19,0)]
def crop(i,j):
 row=local[i]
 raw=Path(row['image']).read_bytes()
 assert hashlib.sha256(raw).hexdigest()==row['sha256'] and row['split']=='train'
 im=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
 h,w=im.shape[:2]
 c,x,y,a,b=map(float,Path(row['label']).read_text().splitlines()[j].split())
 l,r,t,d=round(w*(x-a/2)),round(w*(x+a/2)),round(h*(y-b/2)),round(h*(y+b/2))
 return int(c), im[max(t,0):d,max(l,0):r].copy()
def mask(k,im):
 b,g,r=cv2.split(im.astype(np.float32))
 v=(b-g)*.75+(r-g)*.25
 m=np.uint8(v<np.minimum(12,5+g*.055))*255
 if k in (0,1):
  mask=np.zeros_like(m)
  h,w=m.shape
  cv2.ellipse(mask,(int(w*.5),int(h*.5)),(int(w*.49),int(h*.486)),0,0,360,255,-1)
  return mask
 if k in (6,7,17):
  points={
   6:[(3,3),(7,3),(20,195),(39,333),(61,457),(77,548),(79,468),(88,340),(94,212),(93,2),(97,2),(99,203),(94,342),(84,464),(80,473),(84,606),(72,606),(69,518),(64,480),(57,468),(33,334),(16,196)],
   7:[(7,6),(17,9),(13,17),(16,95),(26,258),(45,458),(58,548),(72,294),(80,16),(75,12),(76,7),(86,7),(80,286),(68,495),(66,620),(52,620),(51,554),(40,465),(22,259),(8,43)],
   17:[(4,3),(7,4),(9,22),(12,24),(14,94),(16,110),(21,120),(31,124),(39,120),(45,109),(45,90),(40,25),(44,21),(48,1),(51,2),(47,25),(51,95),(49,113),(44,123),(35,129),(22,129),(14,122),(9,111),(7,97),(6,26),(2,23)]
  }
  # The retractor is an open wire, with hollow center.
  m.fill(0);cv2.fillPoly(m,[np.rint(np.array(points[k])/(1 if k==17 else .45)).astype(np.int32)],255)
  return m
 if k==2:
  m.fill(0)
  for center,angle in [((46,30),40),((32,135),20)]:
   cv2.ellipse(m,center,(31,24),angle,0,360,255,-1)
   cv2.ellipse(m,center,(26,20),angle,0,360,0,-1)
  cv2.fillPoly(m,[np.int32([(33,54),(57,56),(68,69),(64,105),(55,113),(30,110),(58,118),(68,113),(75,111),(233,131),(394,173),(410,171),(413,164),(400,156),(248,119),(87,70),(72,62),(68,40),(56,52)])],255)
  cv2.fillPoly(m,[np.int32([(74,75),(230,121),(76,105)])],0)
  return m
 if k==19:
  cv2.fillPoly(m,[np.int32(np.array([(0,0),(98,0),(58,18),(21,62),(0,115)])/.45)],0)
 m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
 n,lab,st,_=cv2.connectedComponentsWithStats(m)
 m=np.uint8(lab==st[1:,4].argmax()+1)*255
 if k==19:cv2.drawContours(m,cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,255,-1)
 return m

W,H=768,576
sizes=[.83,1.38,.86,1,1.19,1.29,1,.58,1.14,1.85,1.08]
sources={}
for k,(i,j) in enumerate(specs):
 c,im=crop(i,j)
 m=mask(k,im)
 x,y,w,h=cv2.boundingRect(m)
 arr=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
 obj=cv2.merge([arr,arr,arr,m])[y:y+h,x:x+w]
 if max(w,h)>520:obj=cv2.resize(obj,None,fx=520/max(w,h),fy=520/max(w,h),interpolation=cv2.INTER_AREA)
 sources.setdefault(c,[]).append((k,obj))
fabric=[]
for i in (5,13,14,21):
 im=cv2.imread(local[i]['image'],0)
 for x in (50,891):
  a=im[240:790,x:x+224]
  fabric.append(cv2.resize(a,(384,288)).astype('float32'))
Y,X=np.mgrid[-1:1:complex(H),-1:1:complex(W)].astype('float32')
def generate(n):
 seed=341000+n
 rng=np.random.default_rng(seed)
 r=random.Random(seed)
 U=r.uniform
 mode=r.choices(['standard','dense','overlap','low-light','motion'],weights=[30,25,20,15,10])[0]
 dense=mode=='dense'
 count=r.randint(10,16) if dense else r.randint(5,10) if mode=='overlap' else r.randint(3,8)
 scale=U(93,125) if dense else U(130,170) if count>=7 else U(159,212)
 classes=[n%11]+r.sample(range(11),min(10,count-1))
 while len(classes)<count:classes.append(r.choice([0,3,4,6,6,6]))
 # Transformed crops remain inside the canvas. Track actual visible foreground by instance.
 instances=np.zeros((H,W),np.uint8)
 placed=[]
 axis=U(0,360)
 parallel=r.random()<.42
 for c in classes:
  k,obj=r.choice(sources[c])
  h,w=obj.shape[:2]
  angle=axis+U(-14,14)+r.choice([0,180]) if parallel else U(0,360)
  length=scale*sizes[c]*U(.87,1.14)
  ratio=length/max(h,w)
  T=cv2.getRotationMatrix2D((w/2,h/2),angle,ratio)
  tw,th=np.ceil(abs(T[:,:2])@np.array([w,h])).astype(int)+4
  T[:,2]+=[(tw-w)/2,(th-h)/2]
  patch=cv2.warpAffine(obj,T,(tw,th))
  xx,yy,tw,th=cv2.boundingRect(np.uint8(patch[:,:,3]>96))
  patch=patch[yy:yy+th,xx:xx+tw].copy()
  m=patch[:,:,3]>96
  area=int(m.sum())
  if area<90:continue
  high= .22 if mode=='overlap' else .11 if dense else .055
  for attempt in range(80):
   x=r.randint(9,W-tw-9); y=r.randint(9,H-th-9)
   region=instances[y:y+th,x:x+tw]
   occ=np.bincount(region[m],minlength=len(placed)+1)
   overlap=area-occ[0]
   if mode=='overlap' and placed and attempt<10 and overlap<area*.018:continue
   if overlap>area*high or any(p['visible']-occ[idx+1]<p['area']*(1-high) for idx,p in enumerate(placed)):continue
   if any(abs(x+tw/2-p['cx'])<.18*tw and abs(y+th/2-p['cy'])<.18*th for p in placed):continue
   for idx,p in enumerate(placed):p['visible']-=int(occ[idx+1])
   placed.append(dict(c=c,k=k,x=x,y=y,cx=x+tw/2,cy=y+th/2,w=tw,h=th,area=area,visible=area,patch=patch))
   region[m]=len(placed)
   break
 assert len(placed)>=2 and placed[0]['c']==n%11
 # Cloth texture from unoccupied training photo strips, with spatial lighting variation.
 strip=r.randrange(len(fabric))
 t=fabric[strip]
 t=cv2.flip(t,r.choice([-1,0,1]))
 t=cv2.resize(t,(W,H))
 t=t-t.mean()
 noise=cv2.resize(rng.normal(0,5,(5,7)).astype('float32'),(W,H),interpolation=cv2.INTER_CUBIC)
 col=r.choice([(153,105,139),(145,99,133),(127,83,119),(151,116,141),(163,129,101),(132,132,77),(150,144,140),(125,98,74)])
 bg=np.clip((t+noise)[:,:,None]+np.float32(col),0,255).astype('uint8')
 dx,dy=r.randint(-5,5),r.randint(2,7)
 damp=U(.22,.45)
 label=[]
 for p in placed:
  x,y,w,h=(p[i] for i in ('x','y','w','h'))
  patch=p.pop('patch')
  a=patch[:,:,3]
  shadow=cv2.GaussianBlur(cv2.copyMakeBorder(a,5,5,5,5,cv2.BORDER_CONSTANT),(11,11),U(2,4))
  x0,y0=x+dx-5,y+dy-5
  target=bg[y0:y0+h+10,x0:x0+w+10]
  if x0>=0 and y0>=0 and target.shape[:2]==shadow.shape:
   target[:]=cv2.multiply(target,cv2.cvtColor(np.uint8(255-damp*shadow),cv2.COLOR_GRAY2BGR),scale=1/255)
  alpha=cv2.GaussianBlur(a,(3,3),.58).astype('float32')[:,:,None]/255
  m=bg[y:y+h,x:x+w]
  m[:]=np.clip(m*(1-alpha)+alpha*(patch[:,:,:3]*U(.87,1.08)+U(-5,8)),0,255)
  label.append(f"{p['c']} {p['cx']/W:.7f} {p['cy']/H:.7f} {w/W:.7f} {h/H:.7f}")
 light=U(.65,.81) if mode=='low-light' else U(.89,1.12)
 gain=light+X*U(-.13,.13)+Y*U(-.12,.12)
 bg=cv2.multiply(bg,cv2.merge([gain]*3),dtype=cv2.CV_8U)
 if mode=='motion':
  kernel=np.zeros((5,5),np.float32);kernel[2,:]=.2
  if r.random()<.5:kernel=kernel.T
  bg=cv2.filter2D(bg,-1,kernel)
 return bg,label,dict(strip=strip,seed=seed,mode=mode,instances=placed)


if __name__=='__main__':
 from guard.prepare import fingerprint
 out=base/'synthetic'
 out.mkdir(exist_ok=True)
 seen=[int(row['phash'],16) for split in ('train','val','id_test','sealed/shift')
       for row in csv.DictReader(open('data/'+split+'.csv'))]
 with (base/'scenes.jsonl').open('w') as log:
  for i in range(2000):
   for attempt in range(100):
    try: bg,labels,meta=generate(i+22000*attempt)
    except AssertionError:continue
    raw=cv2.imencode('.jpg',bg,[cv2.IMWRITE_JPEG_QUALITY,91])[1].tobytes()
    ph=int(fingerprint(raw)[1],16)
    if all((ph^x).bit_count()>6 for x in seen):break
   else:raise RuntimeError(i)
   seen.append(ph)
   name=f'syn_{i:04}'
   (out/(name+'.jpg')).write_bytes(raw)
   (out/(name+'.txt')).write_text('\n'.join(labels)+'\n')
   for p in meta['instances']:
    a,b=specs[p['k']]
    p.update(parent=local[a]['sha256'],row=b)
   print(json.dumps(dict(name=name,**meta),default=int),file=log)
   if i%200==199:print(i+1,flush=True)
