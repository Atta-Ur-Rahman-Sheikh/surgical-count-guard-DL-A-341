"""Render synchronized classroom comparisons using the three private sources."""
import json
from pathlib import Path
import cv2
import imageio_ffmpeg
import numpy as np
from guard.data import NAMES
from guard.session import draw_tracks
from guard.inventory import Accountability
from guard.video_reference import counts, main as verify


def render(key, data, families):
    src = cv2.VideoCapture(str(Path('my dataset')/data['file']))
    folder = Path("artifacts/demos")
    folder.mkdir(exist_ok=True)
    dest = folder/f"revised-{key}.mp4"
    writer = imageio_ffmpeg.write_frames(str(dest),(1440,720),fps=data['fps'],pix_fmt_in='bgr24',
        codec='libx264',macro_block_size=1,output_params=['-threads','3','-preset','veryfast','-movflags','+faststart'])
    writer.send(None)
    active = set(data['initial'])
    engine = Accountability(data['fps'])
    ref_event = 'No table changes'
    ink,muted,gold,red,green = (229,241,255),(162,173,192),(111,184,254),(109,127,255),(156,228,168)
    def text(x,y,s,color=ink,size=.59,bold=1):
        cv2.putText(canvas,str(s),(x,y),0,size,color,bold,cv2.LINE_AA)
    try:
        for f,line in enumerate(Path(f'artifacts/video-revised/stable-{key}.jsonl').read_text().splitlines()):
            ok, frame = src.read()
            if not ok:
                raise ValueError('Missing source frame')
            for event in data['events']:
                if event['frame']==f:
                    add = event['delta']==1
                    (active.add if add else active.remove)(event['id'])
                    ref_event = f"{f/data['fps']:.2f}s    Ring clamp " + ('placed' if add else 'removed')
            ref = counts(active,families)
            tracks = json.loads(line)['items']
            r = engine.update(f+1,tracks)
            draw_tracks(frame,tracks)
            canvas = np.full((720,1440,3),(22,23,35),np.uint8)
            canvas[72:612,:960] = cv2.resize(frame,(960,540),interpolation=cv2.INTER_AREA)
            text(24,46,'COUNT GUARD    /    0'+key,gold,.71,2)
            text(409,45,'YOLO11s V2     /     '+format(f/data['fps'],'.2f')+' s     /     Frame '+str(f+1),ink,.63)
            text(24,651,'VISUAL REVIEW',gold,.52,2)
            text(220,651,ref_event)
            text(24,689,'MODEL EVENT',gold,.52,2)
            last = r.history[-1] if r.history else None
            if last and 'first_seen' in last:
                times = ', '.join(f"{(e['first_seen']-1)/data['fps']:.2f}s" for e in r.history if 'first_seen' in e)
                text(220,689,f"Setup placements first seen at {times} (confirmed at lock)")
            else:
                text(220,689,(f"{(last['frame']-1)/data['fps']:.2f}s    "+last['instrument'].replace('_',' ').capitalize()+' '+last['event'].lower()) if last else 'No confirmed changes')
            text(980,45,'TABLE INVENTORY',gold,.7,2)
            for x,s in [(980,'FAMILY'),(1210,'REF'),(1290,'MODEL'),(1380,'GAP')]:
                text(x,104,s,muted,.46,1)
            for n,name in enumerate([*NAMES,'Total']):
                y=144+39*n
                a,b=(len(active),sum(r.current.values())) if name=='Total' else (ref[name],r.current.get(name,0))
                diff = b-a if r.initial else 0
                if diff:
                    cv2.rectangle(canvas,(972,y-25),(1427,y+9),(37,36,70),-1)
                text(980,y,name.replace('_',' ').capitalize(),ink,.56,2 if n==11 else 1)
                text(1212,y,a)
                text(1304,y,b if r.initial else '-')
                text(1380,y,f'{diff:+d}' if diff else '-',red if diff else muted)
            text(980,625,'Check family counts' if r.initial else 'Learning starting count',gold,.65,2)
            text(980,661,'REF = provisional AI visual review',muted,.53)
            text(980,689,'GAP = model minus reference',muted,.53)
            if f==150:
                cv2.imwrite(f'tmp/replay-{key}.jpg',canvas)
            writer.send(canvas)
    finally:
        writer.close()
        src.release()
    check = cv2.VideoCapture(str(dest))
    assert int(check.get(7))==data['frames']
    check.release()
    print(dest,flush=True)


if __name__=='__main__':
    verify()
    labels = json.loads(Path('annotations/video.json').read_text())
    for key,data in labels['clips'].items():
        render(key,data,labels['families'])
