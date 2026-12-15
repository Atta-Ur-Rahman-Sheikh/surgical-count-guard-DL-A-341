"""One capture, tracker and inventory per Streamlit session."""
from pathlib import Path
from time import monotonic
from guard.data import NAMES
from guard.inventory import Accountability, Review


def byte_tracker():
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import YAML, IterableSimpleNamespace, ROOT
    cfg = IterableSimpleNamespace(**YAML.load(ROOT/'cfg/trackers/bytetrack.yaml'))
    cfg.fuse_score = False
    cfg.track_high_thresh = .46
    cfg.new_track_thresh = .48
    cfg.track_buffer = 42
    return BYTETracker(cfg)


def observations(model, tracker, frame, confidence=.095, **kwargs):
    boxes = model.predict(frame, conf=confidence, agnostic_nms=True, iou=.48,
                          imgsz=512, verbose=False, **kwargs)[0].boxes.cpu().numpy()
    tracks = tracker.update(boxes, frame)
    ids = {int(t[-1]): int(t[4]) for t in tracks}
    return [dict(track=ids.get(j), xyxy=b.tolist(), confidence=float(score), label=NAMES[int(c)])
            for j,(b,c,score) in enumerate(zip(boxes.xyxy,boxes.cls,boxes.conf))]


def draw_tracks(frame, tracks):
    import cv2
    colors = {'seen':(172,240,118),'weak':(112,220,255),'held':(70,157,255)}
    h,w = frame.shape[:2]
    # The monitor scales high-resolution frames down to the preview width.
    scale = max(.5,w/1250)
    stroke = max(1,round(scale*1.6))
    pad = max(4,round(scale*4))
    taken = []
    for t in tracks:
        x,y,u,v = map(round,t['xyxy'])
        x,u = max(x,0),min(u,w-1)
        y,v = max(y,0),min(v,h-1)
        if x>=u or y>=v:
            continue
        col = colors[t['state']]
        if t['state']=='held':
            for a in range(x,u,14):
                for b in (y,v):
                    cv2.line(frame,(a,b),(min(a+8,u),b),col,2)
            for b in range(y,v,14):
                for a in (x,u):
                    cv2.line(frame,(a,b),(a,min(b+8,v)),col,2)
        else:
            cv2.rectangle(frame,(x,y),(u,v),col,2)
        tag = str(t['track']) + ('?' if t.get('inventory_label')!=t['label'] else '')
        (tw,th),_ = cv2.getTextSize(tag,0,scale,stroke)
        tw,th = tw+2*pad,th+2*pad
        positions = [(max(0,min(w-tw,a)), max(0,min(h-th,b)))
                     for b in (y,y-th,v-th,v) for a in (x,u-tw)]
        a,b = min(positions,key=lambda p:sum(
            p[0]<tx+width and tx<p[0]+tw and p[1]<ty+height and ty<p[1]+th
            for tx,ty,_,width,height,_ in taken))
        taken.append((a,b,tag,tw,th,col))
    # Keep later box edges from obscuring earlier IDs.
    for a,b,tag,tw,th,col in taken:
        cv2.rectangle(frame,(a,b),(a+tw,b+th),col,-1)
        cv2.putText(frame,tag,(a+pad,b+th-pad),0,scale,(20,20,20),stroke,cv2.LINE_AA)


class Video:
    def __init__(self, source, weights=None, engine=None):
        import cv2
        self.engine = engine
        self.model = None
        self.webcam = isinstance(source,int)
        self.sample_start = None
        self.auto_engine = engine is None
        if weights:
            from ultralytics import YOLO
            from guard.table_tracks import TableTracker
            self.model = YOLO(str(Path(weights)), task="detect")
            if self.model.names != dict(enumerate(NAMES)):
                raise ValueError("Checkpoint class order differs from annotations/classes.json")
            self.byte = byte_tracker()
        self.capture = cv2.VideoCapture(source)
        if not self.capture.isOpened():
            self.close()
            raise ValueError("Could not open the source. Check camera access or video codec.")
        self.index = 0
        self.frame_count = 0
        if not self.webcam:
            total = self.capture.get(cv2.CAP_PROP_FRAME_COUNT)
            if 0 < total < 2**31:
                self.frame_count = int(total)
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.fps = fps if (5 if self.webcam else 0.1)<=fps<=240 else 30
        if self.model is not None:
            self.tracker = TableTracker(self.fps)
            from guard.scene import Scene
            self.scene = Scene()
            if engine is None:
                self.engine = Accountability(self.fps)

    def read(self, roi, confidence=.095):
        import cv2
        ok, frame = self.capture.read()
        if not ok:
            return None
        self.index += 1
        tracks = []
        if self.model is not None:
            raw = observations(self.model,self.byte,frame,confidence)
            # A webcam can deliver far fewer processed frames than its nominal
            # capture rate. Sample after model warmup, before inventory lock.
            if self.webcam and self.auto_engine and self.index == 1:
                self.sample_start = monotonic()
            if self.webcam and self.auto_engine and self.index == 7:
                observed = 6 / max(.001, monotonic()-self.sample_start)
                if observed < .9*self.fps:
                    self.fps = max(5., observed)
                    self.tracker.set_rate(self.fps)
                    self.engine = Accountability(self.fps)
            tracks = self.tracker.update(raw,frame.shape,roi)
            self.scene.update(frame,tracks,self.index,self.tracker,bool(getattr(self.engine,'initial',{})),raw)
        height,width = frame.shape[:2]
        x1,y1,x2,y2 = roi
        bounds = (int(width*x1),int(height*y1),int(width*x2),int(height*y2))
        review = self.engine.update(self.index,tracks,bounds) if self.engine else Review()
        cv2.rectangle(frame,bounds[:2],bounds[2:],(152,214,49),2)
        draw_tracks(frame,tracks)
        return frame,tracks,review

    def close(self):
        self.capture.release()
