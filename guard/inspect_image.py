"""A separate single-image confidence lab using the frozen FP32 ONNX pipeline."""
import hashlib
import json
from pathlib import Path

import streamlit as st

from guard.data import NAMES

ROOT = Path('artifacts/study')


@st.cache_resource(show_spinner="Loading the frozen detector")
def load_inspector(digest):
    from guard.ort_study import session
    if hashlib.sha256((ROOT/'yolo11s.onnx').read_bytes()).hexdigest()!=digest:
        raise ValueError("Detector checksum differs from the frozen evaluation.")
    return session("yolo11s")


def decisions(boxes, protocol):
    from scipy.special import expit, logit
    params=protocol['calibration']
    for c,s,*rect in boxes:
        if s<protocol['minimum']:
            continue
        p=float(expit(params['slope']*logit(max(1e-6,min(s,1-1e-6)))+params['intercept']))
        supported=c in (2,3,4)
        yield rect,dict(Instrument=NAMES[c].replace('_',' ').title(),Raw=round(s,4),
                        Calibrated=round(p,4) if supported else None,
                        Decision=('Review class' if not supported else
                                  'Candidate' if p>=protocol['accept'] else 'Not sure'))


def inspector():
    st.html('<div class="cg-notice guide"><strong>Check one photo</strong><span>See which detections the model is unsure about. Only scalpels, scissors and thumb forceps have calibrated scores. Check all other classes manually.</span></div>')
    cfg=ROOT/'frozen/protocol.json'
    if not cfg.exists() or not (ROOT/'yolo11s.onnx').exists():
        st.info("Install the frozen ONNX model and its matching protocol to enable this check.")
        return
    upload=st.file_uploader("Select an instrument image",type=["jpg","jpeg","png"],key="inspect")
    if upload is None:
        st.caption("Resize photos larger than 200 MB before uploading.")
        return
    import numpy as np
    import cv2
    from guard.predictions import predict
    try:
        im=cv2.imdecode(np.frombuffer(upload.getbuffer(),np.uint8),1)
    except cv2.error:
        im=None
    if im is None:
        st.error("This photo could not be opened. Save it as a JPEG or PNG and try again.")
        return
    protocol=json.loads(cfg.read_text())
    net=load_inspector(protocol['models']['yolo11s'])
    entries=[]
    labels=[]
    ink=(16,8,24)
    scale=max(.64, max(im.shape[:2])/970)
    stroke=max(2, round(scale*2))
    for i,(box,row) in enumerate(decisions(predict(net,im),protocol),1):
        x,y,u,v=map(round,box)
        color=(161,233,137) if row['Decision']=='Candidate' else (93,174,255)
        # Keep outlines and IDs legible on both bright steel and dark surfaces.
        cv2.rectangle(im,(x,y),(u,v),ink,stroke+2)
        cv2.rectangle(im,(x,y),(u,v),color,stroke)
        labels.append((i,x,y,color))
        entries.append(dict(ID=i,**row))
    # Draw IDs last so overlapping box edges cannot strike through the text.
    for i,x,y,color in labels:
        (tw,th),base=cv2.getTextSize(str(i),0,scale,stroke)
        tx=max(0,min(x,im.shape[1]-tw-8))
        ty=max(0,min(y,im.shape[0]-th-base-8))
        cv2.rectangle(im,(tx,ty),(tx+tw+8,ty+th+base+8),ink,-1)
        cv2.putText(im,str(i),(tx+4,ty+th+4),0,scale,color,stroke,cv2.LINE_AA)
    left,right=st.columns([1.1,1])
    with left:
        st.image(im,channels="BGR",width="stretch")
    with right:
        if not entries or any(e['Decision']!='Candidate' for e in entries):
            st.warning("Not sure. Inspect the image manually and check for missed instruments.")
        else:
            st.info("Candidates passed the score threshold. Verify the count manually.")
        if entries:
            # Streamlit dims null placeholders. Keep unsupported scores legible.
            display = [dict(row, Calibrated="N/A" if row["Calibrated"] is None
                            else f'{row["Calibrated"]:.4f}') for row in entries]
            st.dataframe(display,hide_index=True,width="stretch")
        st.caption("Raw proposals below 0.10 are hidden. Candidates require a calibrated score of at least 0.80. This diagnostic does not change the video inventory or manual photo count.")
