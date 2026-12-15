"""Time-aligned video review. All counts come from the live accountability engine."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

from guard.data import NAMES


def timestamp(frame, fps):
    tenths = int(max(0, frame-1)*10/fps)
    return f"{tenths//600:02d}:{tenths//10%60:02d}.{tenths%10}"


def metrics(review):
    totals = Counter()
    for e in review.history:
        totals[e["event"]] += e["quantity"]
    delta = review.differences.values()
    return (totals["Removed"], totals["Returned"],
            sum(-d for d in delta if d<0), sum(d for d in delta if d>0))


def event_text(event, fps):
    name = event["instrument"].replace("_"," ")
    if 'first_seen' in event:
        return f'{timestamp(event["first_seen"],fps)}  Setup +1 {name} (first seen)'
    return f'{timestamp(event["frame"],fps)}  {event["event"]} {event["quantity"]} x {name}'


def deficit_starts(review):
    """First frame of each uninterrupted class shortage, not physical identity."""
    balance = Counter()
    starts = {}
    for event in review.history:
        name = event["instrument"]
        balance[name] += (-1 if event["event"] == "Removed" else 1)*event["quantity"]
        if balance[name] < 0:
            starts.setdefault(name,event["frame"])
        else:
            starts.pop(name,None)
    return starts


def compose(frame, tracks, review, index, fps, total):
    """Fit the entire annotated image beside an inventory, never cover the table."""
    import cv2
    import numpy as np

    h,w = frame.shape[:2]
    scale = min(1280/w, 960/h)
    width, height = max(2,round(w*scale/2)*2), max(2,round(h*scale/2)*2)
    H = max(768,height)
    out = np.full((H,width+492,3),(9,7,20),np.uint8)
    y = (H-height)//2
    out[y:y+height,:width] = cv2.resize(frame,(width,height))
    panel = out[:,width:]
    panel[:] = (12,16,41)
    ivory, dim, amber = (232,245,255),(175,199,221),(121,195,255)
    red, green = (125,141,255),(169,232,152)

    def text(x,y,value,color=ivory,size=.58,weight=1):
        cv2.putText(panel,str(value),(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,weight,cv2.LINE_AA)

    def rule(y):
        cv2.line(panel,(22,y),(470,y),(60,65,95),1)

    ready = bool(review.initial)
    removed,returned,missing,extra = metrics(review)
    check = review.pending or review.warning or review.uncertain
    text(22,34,"COUNT GUARD",amber,.65,2)
    text(277,34,timestamp(index,fps)+"   #"+str(index),ivory,.56)
    rule(50)
    if total:
        cv2.line(panel,(22,50),(22+round(448*min(1,index/total)),50),amber,3)
    if not ready:
        text(22,85,"Waiting for initial count",amber,.76,2)
    elif missing or extra:
        text(22,85,f"{missing} missing   /   {extra} extra",red if missing else amber,.78,2)
    elif check:
        text(22,85,"Review required",amber,.78,2)
    else:
        text(22,85,"Estimates match",green,.78,2)
    start = sum(review.initial.values()) if ready else "-"
    now = sum(review.current.values())
    text(22,116,f"Start {start}     Now {now}     Review {sum(review.uncertain.values())}",ivory,.61)
    text(22,144,f"Removed {removed}     Returned {returned}" if ready else "Keep the entire table visible",dim)
    rule(162)
    for x,label in [(22,"INSTRUMENT"),(282,"START"),(359,"NOW"),(420,"DIFF")]:
        text(x,188,label,dim,.48)
    starts = deficit_starts(review)
    for i,name in enumerate(NAMES):
        yy = 215+i*36
        d = review.differences.get(name,0)
        flag = name in review.uncertain or name in review.pending
        color = red if d<0 else amber if d or flag else ivory
        if d:
            cv2.rectangle(panel,(14,yy-19),(478,yy+15),(22,28,93) if d<0 else (18,52,84),-1)
        text(22,yy,name.replace("_"," ").capitalize()+(" ?" if flag else ""),color)
        ids = " ".join(f'#{t["track"]}' for t in tracks if t["inventory_label"]==name)
        if name in starts:
            text(22,yy+14,"Short since "+timestamp(starts[name],fps),red,.42)
        elif ids:
            text(22,yy+14,ids if len(ids)<47 else ids[:44]+"...",dim,.39)
        text(298,yy,review.initial.get(name,"-"))
        text(367,yy,review.current.get(name,0))
        text(425,yy,f"{d:+d}" if d else "-",color,.58,2 if d else 1)
    rule(598)
    text(22,623,"RECENT MOVEMENTS" if ready else "MONITORING",amber,.49)
    if not review.history:
        text(22,650,"No confirmed changes",dim)
    for i,event in enumerate(reversed(review.history[-3:])):
        color = {"Removed":red,"Returned":green,"Extra":amber}[event["event"]]
        text(22,649+i*24,event_text(event,fps),color,.52)
    rule(710)
    note = ("Visibility lost - counts frozen" if "frozen" in review.warning else
            "Check visibility and pending changes" if check else "Class estimates only")
    text(22,734,note,amber if check else dim,.52)
    text(22,756,"Verify independently  /  Research prototype",dim,.47)
    return out


class Recording:
    """Pipe frames directly to a private H.264 file without buffering a session in RAM."""
    def __init__(self, fps, total, folder=None):
        self.folder = TemporaryDirectory(prefix="countguard-",dir=folder)
        self.path = Path(self.folder.name)/"review.mp4"
        self.fps, self.total = fps, total
        self.process = None
        self.frames = 0

    def write(self, frame, tracks, review, index):
        import imageio_ffmpeg
        image = compose(frame,tracks,review,index,self.fps,self.total)
        h,w = image.shape[:2]
        if self.process is None:
            self.process = subprocess.Popen([
                imageio_ffmpeg.get_ffmpeg_exe(),"-nostdin","-loglevel","error",
                "-f","rawvideo","-pix_fmt","bgr24","-s",f"{w}x{h}",
                "-framerate",str(self.fps),"-i","pipe:0","-an","-c:v","libx264",
                "-threads","2","-preset","veryfast","-crf","20","-pix_fmt","yuv420p",
                "-movflags","+faststart",str(self.path)
            ],stdin=subprocess.PIPE,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        self.process.stdin.write(memoryview(image))
        self.frames += 1

    def finish(self):
        process, self.process = self.process,None
        if not process:
            return
        try:
            process.stdin.close()
            if process.wait(timeout=45):
                raise RuntimeError("Video encoder failed")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        import cv2
        capture = cv2.VideoCapture(str(self.path))
        try:
            if not capture.isOpened() or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != self.frames:
                raise RuntimeError("The processed recording is incomplete")
        finally:
            capture.release()

    def discard(self):
        if self.process is not None:
            self.process.kill()
            self.process.wait()
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            self.process = None
        self.folder.cleanup()
