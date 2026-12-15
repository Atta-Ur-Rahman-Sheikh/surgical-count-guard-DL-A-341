"""Streamlit simulation for stabilized video inventory and manual review."""
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from guard.data import NAMES
from guard.session import Video
from guard.video_ui import inventory_html, alert_html, recent_html
from guard.frontend import console

st.set_page_config(page_title="Count Guard · Simulation", page_icon="◫", layout="wide")
state = st.session_state
state.setdefault("running", False)
state.setdefault("ledger", [])
state.setdefault("index", 0)
state.setdefault("tracks", [])


def stop():
    state.running = False
    video = state.pop("video", None)
    if video is not None:
        if not video.webcam and not state.get("finished"):
            state.incomplete = True
        video.close()
    temp = state.pop("temporary", None)
    if temp:
        Path(temp).unlink(missing_ok=True)


def reset():
    stop()
    for key in ("frame", "review", "problem", "ledger", "index", "tracks", "manual",
                "finished", "incomplete", "frame_count"):
        state.pop(key, None)


console()
with st.container(key="video"):
    with st.container():
        source = st.radio("Input", ["Upload", "Local webcam", "Confidence check"], on_change=reset,
                          horizontal=True, disabled=state.running)
        if source == "Confidence check":
            from guard.inspect_image import inspector
            inspector()
            st.stop()
        upload = (st.file_uploader("Choose a recording", type=["mp4","mov","avi"],
                                   on_change=reset, disabled=state.running) if source == "Upload" else None)
        if source == "Local webcam":
            st.caption("Uses camera 0 on the computer running Streamlit.")
        choices = sorted(Path("artifacts/models").glob("*.pt"))
        weights = None
        if choices:
            preferred = Path("artifacts/models/yolo11s-v2-seed17-mixed-best.pt")
            default = choices.index(preferred)+1 if preferred in choices else 1
            weights = st.selectbox("Detector", [None, *choices], index=default, disabled=state.running,
                                   format_func=lambda w: w.name if w else "Preview only", on_change=reset)
        else:
            st.caption("Manual review only. No trained detector is installed.")
    if weights:
        st.caption("Keep the full table in view for the opening count. Starting a new run clears the last review.")
    with st.expander("Table boundary and tracking" if weights else "Table boundary"):
        confidence = (st.slider("Raw confidence floor", 0.05, 0.25, 0.095, step=.005, format="%.3f", disabled=state.running, on_change=reset)
                      if weights else 0.1)
        left, right = st.slider("Horizontal %", 0., 100., (5.5,94.), step=.5, disabled=state.running, on_change=reset)
        top, bottom = st.slider("Vertical %", 0., 100., (5.5,95.), step=.5, disabled=state.running, on_change=reset)
        roi = (left/100, top/100, right/100, bottom/100)
        st.caption("Only instrument centers inside the green boundary count. The webcam estimates its processing rate during startup.")
        if left == right or top == bottom:
            st.warning("Choose a boundary with both width and height to start.")

    monitor, panel = st.columns([1.65,1], gap="large")
    with monitor:
        controls = st.columns([1,1,1.6])
        if controls[0].button("Start", type="primary", width="stretch",
                              disabled=state.running or (source=="Upload" and not upload)
                              or left==right or top==bottom):
            reset()
            state.ledger, state.index, state.tracks = [], 0, []
            try:
                path = 0
                if upload:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(upload.name).suffix) as tmp:
                        state.temporary = path = tmp.name
                        tmp.write(upload.getbuffer())
                state.video = Video(path, weights)
                state.frame_count = 0 if state.video.webcam else state.video.frame_count
                state.running = True
            except Exception as exc:
                stop()
                state.problem = str(exc)
            st.rerun()
        controls[1].button("Stop", on_click=stop, disabled=not state.running, width="stretch")
        controls[2].button("Clear session", on_click=reset, disabled=state.running, width="stretch")
        if state.get("problem"):
            st.error(state.problem)
        alert_slot = st.empty()
        frame_slot = st.empty()
        detail = st.empty()
        if "frame" not in state:
            frame_slot.caption("The green outline marks the table boundary during playback.")
        if weights:
            st.caption("Green · observed     /     Yellow · weak     /     Orange dashed · held     /     ? · check class or count")
            st.subheader("Recent movements")
            log_slot = st.empty()
            st.caption("Movements are inferred from class totals. A prolonged obstruction can resemble a removal.")
    with panel:
        inventory_slot = st.empty()
        if weights and not state.get("review"):
            st.info("The initial inventory locks automatically after a steady opening view. Keep instruments still until the count appears.")
        elif not weights:
            st.info("Preview only. Choose a detector for automatic counts.")

    review = state.get("review")
    if weights and review and not state.running:
        with st.expander("Review individual tracks"):
            st.dataframe(pd.DataFrame([dict(ID=t["track"], instrument=t["inventory_label"],
                                            prediction=t["label"], state=t["state"], score=t["confidence"])
                                       for t in state.tracks]), hide_index=True, width="stretch")
        if review.initial:
            report = pd.DataFrame([dict(instrument=k, initial=review.initial[k], current=review.current[k],
                                        difference=review.differences.get(k,0), uncertain=review.uncertain.get(k,0),
                                        pending=review.pending.get(k), warning=review.warning,
                                        baseline_frame=review.baseline_frame, last_frame=state.index,
                                        incomplete=bool(state.get("incomplete")), detector=weights.name,
                                        source=source, confidence_floor=confidence, roi=str(roi))
                                   for k in NAMES])
            st.download_button("Save estimated inventory", report.to_csv(index=False),
                               "inventory.csv", "text/csv")

    with st.expander("Manual count and observations", expanded=not weights):
        st.caption("Manual entries are independent of automatic estimates.")
        st.caption("Enter both counts by hand after inspecting the session. Blank cells are unresolved.")
        rows = pd.DataFrame({"Instrument": [n.replace("_"," ").title() for n in NAMES],
                             "Initial": pd.array([None]*len(NAMES), dtype="Int64"),
                             "Current": pd.array([None]*len(NAMES), dtype="Int64")})
        options = {k: st.column_config.NumberColumn(k, min_value=0, step=1, format="%d")
                   for k in ["Initial","Current"]}
        counts = st.data_editor(rows, disabled=["Instrument"], hide_index=True,
                                column_config=options, key="manual", width="stretch")
        if st.button("Check manual counts", disabled=state.running, width="stretch"):
            missing = counts.isna().any(axis=1).sum()
            differences = counts.loc[counts["Initial"] != counts["Current"]]
            if not differences.empty:
                st.error("Discrepancy recorded. Repeat the manual count.")
                st.table(differences)
            if missing:
                st.warning(f"{missing} unresolved rows. Enter zero for absent classes.")
            elif differences.empty:
                st.info("Entered totals agree by class. Independent verification is still required.")
        with st.form("event"):
            a,b,c,d = st.columns([2,2,1,1])
            tool = a.selectbox("Instrument", NAMES, format_func=lambda name: name.replace("_", " ").capitalize())
            action = b.selectbox("Manual observation", ["Removed","Returned","Occluded","Unsure"])
            number = c.number_input("Frame", min_value=0, step=1)
            if d.form_submit_button("Record"):
                state.ledger.append(dict(frame=number, instrument=tool, event=action, quantity=1, source="Manual"))
    events = list(state.ledger) + (review.history if review else [])
    if events and not state.running:
        st.subheader("Movement log")
        log = pd.DataFrame(sorted(events, key=lambda event: event["frame"]))
        st.dataframe(log, hide_index=True, width="stretch")
        st.download_button("Save movement log", log.to_csv(index=False), "movements.csv", "text/csv")

    @st.fragment(run_every=0.05 if state.running else None)
    def advance():
        if state.running:
            try:
                item = state.video.read(roi, confidence)
                if item is None:
                    if state.video.webcam or not state.index:
                        state.problem = "Frame unavailable. Check the camera or recording."
                        state.incomplete = True
                    elif state.index < state.frame_count:
                        state.problem = "Playback ended before the reported last frame. Check the recording."
                    else:
                        state.finished = True
                    stop()
                    st.rerun()
                state.frame, state.tracks, state.review = item
                state.index = state.video.index
            except Exception as exc:
                state.incomplete = True
                stop()
                state.problem = str(exc)
                st.rerun()
        if "frame" in state:
            frame_slot.image(state.frame, channels="BGR", width="stretch")
            status = "Processing" if state.running else ("Finished" if state.get("finished") else "Stopped")
            total = state.get("frame_count", 0)
            progress = f" of {total}" if total else ""
            detail.caption(f"{status}  ·  Frame {state.index}{progress}")
        if weights and state.get("review"):
            r = state.review
            inventory_slot.markdown(inventory_html(r,state.tracks,state.running), unsafe_allow_html=True)
            alert_slot.markdown(alert_html(r,state.running,state.get("incomplete",False)), unsafe_allow_html=True)
            log_slot.markdown(recent_html(r.history), unsafe_allow_html=True)

    advance()

