"""Session-local, provisional class counts. No clinical clearance."""
from collections import Counter, deque
from dataclasses import dataclass, field

from guard.data import NAMES


@dataclass
class Review:
    initial: dict = field(default_factory=dict)
    current: dict = field(default_factory=dict)
    history: list = field(default_factory=list)
    warning: str = ""
    baseline_frame: int = 0
    uncertain: dict = field(default_factory=dict)
    pending: dict = field(default_factory=dict)
    held: int = 0
    weak: int = 0
    conflicts: int = 0

    @property
    def differences(self):
        return {k: self.current.get(k, 0)-self.initial[k] for k in self.initial
                if self.current.get(k, 0) != self.initial[k]}


class Accountability:
    """Reconcile persistent changes after the tracker has applied its hold window."""

    def __init__(self, fps):
        self.fps = fps
        self.history = []
        self.initial = {}
        self.current = {}
        self.baseline_frame = 0
        self.labels = {}
        self.last_seen = {}
        self.pending = {}
        self.defer_until = {}
        self.window = deque(maxlen=max(3, round(.7*fps)))
        self.delay = max(3, round(.8*fps))

    def event(self, frame, name, action, quantity):
        if quantity:
            self.history.append(dict(frame=frame, instrument=name, event=action,
                                     quantity=quantity, source="Automatic estimate"))

    def change(self, frame, name, value):
        old, expected = self.current[name], self.initial[name]
        if value < old:
            self.event(frame, name, "Removed", old-value)
        else:
            returned = min(max(expected-old, 0), value-old)
            self.event(frame, name, "Returned", returned)
            self.event(frame, name, "Extra", value-old-returned)
        self.current[name] = value

    def update(self, frame_index, tracks, roi=None):
        # ROI membership and temporary gaps have already been handled by TableTracker.
        seen = {t['track'] for t in tracks if t['state']=='seen'}
        active = {t['track'] for t in tracks}
        held = sum(t['state']=='held' for t in tracks)
        weak = sum(t['state']=='weak' for t in tracks)
        self.last_seen.update(dict.fromkeys(active,frame_index))
        for i in list(self.last_seen):
            if frame_index-self.last_seen[i] > self.fps*8:
                self.last_seen.pop(i)
                self.labels.pop(i,None)
        counts, uncertain = Counter(), Counter()
        conflicts = 0
        for t in tracks:
            # A changing class on the same ID isn't evidence of a physical movement.
            label = self.labels.get(t['track'],t['label'])
            if self.initial and not t.get('settling'):
                self.labels[t['track']] = label
            t['inventory_label'] = label
            conflict = label != t['label']
            conflicts += conflict
            counts[label] += 1
            if conflict or t['state']!='seen':
                uncertain[label] += 1
        warning = ""
        if not self.initial:
            self.window.append((active,seen))
            ready = (active and frame_index >= round(3*self.fps)
                     and len(self.window)==self.window.maxlen
                     and all(ids==active for ids,_ in self.window)
                     and all(sum(i in s for _,s in self.window)>=len(self.window)*.35 for i in active))
            if ready:
                self.initial = {k:counts[k] for k in NAMES}
                self.current = self.initial.copy()
                self.baseline_frame = frame_index
                self.labels = {t['track']:t['label'] for t in tracks}
                for t in sorted(tracks,key=lambda t:t.get("arrival_frame",0)):
                    if t.get("arrival_frame"):
                        name = t["inventory_label"]
                        self.initial[name] -= 1
                        self.event(frame_index,name,"Extra",1)
                        self.history[-1].update(source="Opening placement estimate",
                                                first_seen=t["arrival_frame"])
            else:
                warning = "Learning the initial count. Keep the entire table visible and still."
        elif not seen and sum(self.current.values()) >= 3:
            self.pending.clear()
            self.defer_until.clear()
            warning = "Table visibility lost. Counts frozen until observations resume."
        else:
            possible = {self.labels.get(i) for t in tracks for i in t.get("partial_ids",())}
            possible.update(k for t in tracks for k in t.get("tentative",()))
            for name in NAMES:
                value = counts[name]
                if value==self.current[name]:
                    self.pending.pop(name, None)
                    self.defer_until.pop(name,None)
                    continue
                target, start = self.pending.get(name, (value, frame_index))
                if target!=value:
                    start = frame_index
                    self.defer_until.pop(name,None)
                self.pending[name] = value, start
                if value < self.current[name] and name in possible:
                    self.defer_until[name] = min(start+round(1.8*self.fps),
                                                  frame_index+round(.35*self.fps))
                if frame_index < self.defer_until.get(name,0):
                    continue
                if frame_index-start+1 < self.delay or uncertain[name]:
                    continue
                self.change(frame_index,name,value)
                self.defer_until.pop(name,None)
                self.pending.pop(name)
        if self.initial and not tracks and not warning:
            warning = "No active tracks. Check the camera and table manually."
        return Review(initial=self.initial.copy(), current=self.current.copy() if self.initial else dict(counts),
                      history=self.history.copy(), warning=warning, baseline_frame=self.baseline_frame,
                      uncertain=dict(uncertain), pending={k:v for k,(v,_) in self.pending.items()},
                      held=held,weak=weak,conflicts=conflicts)
