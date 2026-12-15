"""Causal evidence for video only. No identities, coordinates or counts from the audit."""
from collections import defaultdict, deque
import cv2
import numpy as np


def appearance(frame, box, scale, label):
    """Provisional family hints for upright tools in the training-table setup.

    Length is relative to a detected tray. Dimensions and shaft contrast are
    heuristic, informed by local photos 00 and 04 and development video review.
    """
    x,y,u,v = np.rint(box).astype(int)
    crop = frame[max(0,y):v,max(0,x):u]
    h,w = crop.shape[:2]
    if w < 5 or h < 32 or w >= h:
        return label
    length, aspect = h/scale, w/h
    shaft = cv2.cvtColor(crop[:int(.58*h),w//4:w-w//4],cv2.COLOR_BGR2GRAY)
    peak = np.median(shaft.max(axis=1))
    metal = np.mean(shaft > 175)
    if label in ('ring_clamp','thumb_forceps','scalpel_family','wire_retractor','scissors'):
        if .67 < length < .86 and .2 < aspect < .45 and peak > 175:
            return 'sponge_forceps'
        if .35 < length < .56 and aspect < .20 and metal > .08 and peak > 160:
            return 'scalpel_family'
        if .22 < length < .34 and .3 < aspect < .75 and peak < 170:
            return 'wire_retractor'
        if .42 < length < .57 and .17 < aspect < .4 and metal < .035 and peak < 160:
            return 'thumb_forceps'
        if label in ('scissors','ring_clamp') and .33 < aspect < .46:
            if .48 < length < .59 and metal > .17 and peak > 238:
                return 'scissors'
            if .39 < length < .46 and peak < 202 and metal < .06:
                return 'scissors'
        if label=='scissors' and aspect>.46 and length>.46:
            return 'ring_clamp'
    return label


class Scene:
    def __init__(self):
        self.first = None
        self.anchors = {}
        self.birth = {}
        self.hints = defaultdict(lambda: deque(maxlen=15))
        self.vacant = defaultdict(lambda: deque(maxlen=15))

    def update(self, frame, tracks, index, tracker, locked, raw=()):
        if self.first is None:
            self.first = cv2.resize(frame,(640,360),interpolation=cv2.INTER_AREA)
            self.cloth = np.median(self.first[::8,::8],axis=(0,1))
        h,w = frame.shape[:2]
        boxes = {t['track']:np.array(t['xyxy']) for t in tracks}
        if not locked and index <= tracker.fps*.65:
            for i,b in boxes.items():
                self.anchors.setdefault(i,b)
        shifts = [b-self.anchors[i] for i,b in boxes.items() if i in self.anchors]
        offset = np.median(shifts,axis=0) if len(shifts)>=3 else None
        trays = [t['xyxy'][3]-t['xyxy'][1] for t in tracks if t['label']=='kidney_tray']
        # Restrict the geometry prior to dense upright layouts with a scale reference.
        profile = (len(trays)==1 and .32*h < trays[0] < .85*h and
                   any(t['label']=='bowl' for t in tracks) and
                   sum(b[3]-b[1] > 1.5*(b[2]-b[0]) for b in boxes.values()) >= 6)
        for t in tracks:
            i = t['track']
            born = self.birth.setdefault(i,index)
            if locked and index-born < max(5,round(tracker.fps*.35)):
                t['settling'] = True
            b = boxes[i]
            if t['state']=='seen' and profile and (index-born<40 or index%5==0):
                self.hints[i].append(appearance(frame,b,trays[0],t['label']))
            votes = self.hints[i]
            if len(votes)>=5:
                best = max(dict.fromkeys(votes),key=votes.count)
                if votes.count(best) >= .67*len(votes) and best!=t['label']:
                    t['original_label'] = t['label']
                    t['label'] = best
            if not locked and offset is not None and born>tracker.fps*.8:
                # The upper body of a new box must previously have been bare
                # table, not a sleeve, a hand, or a missed metallic object.
                a,b0,c,d = (b-offset)*[640/w,360/h,640/w,360/h]
                x,y,u,v = np.rint([a+.15*(c-a),b0+.16*(d-b0),c-.15*(c-a),b0+.56*(d-b0)]).astype(int)
                if 0<=x<u<=640 and 0<=y<v<=360:
                    patch = self.first[y:v,x:u]
                    diff = np.median(patch,axis=(0,1))-self.cloth
                    clear = (np.max(np.abs(diff))<36 and patch[:,:,1].std()<16 and
                             np.mean(patch[:,:,1]>175)<.025)
                    self.vacant[i].append(clear)
                    if len(self.vacant[i])>=5 and np.mean(self.vacant[i])>=.75:
                        t['arrival_frame'] = born
        if locked:
            # A partly visible shaft may remain inside a dormant track even
            # when the detector no longer sees its handle. Never count it twice.
            for c in tracker.pool:
                if not tracks or c.active or not c.id or c.gap > tracker.hold + tracker.fps*2:
                    continue
                x,y,u,v = c.box
                for det in raw:
                    a,b,d,e = det['xyxy']
                    area = (d-a)*(e-b)
                    shared = max(0,min(d,u)-max(a,x))*max(0,min(e,v)-max(b,y))
                    if (det['confidence']>=.15 and area>.20*(u-x)*(v-y) and
                            shared>.70*area and max(d-a,e-b)>.55*max(u-x,v-y)):
                        tracks[0].setdefault('partial_ids',[]).append(c.id)
                        break
            # A plausible immature track may explain a dropped object. It
            # cannot add to inventory and can only postpone a deficit.
            for c in tracker.pool:
                if c.id or c.gap>2 or sum(x>.2 for x in c.hits)<4:
                    continue
                label = appearance(frame,c.box,trays[0],c.label) if profile else c.label
                if tracks:
                    tracks[0].setdefault('tentative',[]).append(label)
        alive = set(boxes)
        for bank in (self.hints,self.birth,self.vacant,self.anchors):
            for i in bank.keys()-alive:
                bank.pop(i)

