"""Streamlit simulation for stabilized video inventory and manual review."""
import os
os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR="/tmp/countguard-yolo")
import tempfile
import logging
from pathlib import Path

import pandas as pd
import streamlit as st

from guard.data import NAMES
from guard.session import Video
from guard.video_ui import inventory_html, alert_html, recent_html, analytics_html
from guard.recording import Recording, event_text, timestamp
from guard.frontend import console

st.set_page_config(page_title="Count Guard", page_icon="◫", layout="wide")
state = st.session_state
state.setdefault("running", False)
state.setdefault("ledger", [])
state.setdefault("index", 0)
state.setdefault("tracks", [])


def export_failed():
    logging.exception("Annotated export failed")
    state.export_problem = "Video export failed. Your count and movement reports are still available."
    recording = state.pop("recording", None)
    if recording:
        recording.discard()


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
    if "recording" in state:
        try:
            state.recording.finish()
        except Exception:
            export_failed()


def reset():
    stop()
    recording = state.pop("recording", None)
    if recording:
        recording.discard()
    for key in ("frame", "review", "problem", "ledger", "index", "tracks", "manual", "corrections",
                "finished", "incomplete", "frame_count", "export_problem", "seek_event", "source_fps"):
        state.pop(key, None)


@st.dialog("Clear this session?")
def confirm_clear():
    st.write("This clears the video review, manual counts and movement log. Save any CSVs you need first.")
    keep, clear = st.columns(2)
    if keep.button("Keep review", width="stretch"):
        st.rerun()
    if clear.button("Clear everything", key="confirm_clear_session", type="primary", width="stretch"):
        reset()
        st.rerun()


def detector_label(path):
    if path is None:
        return "Preview only"
    family = {"yolo11s": "Standard detector", "yolo11n": "Lightweight detector"}.get(path.stem.split("-")[0])
    if not family:
        return path.stem
    return family + (" (v2)" if "-v2-" in path.name else " (v1)")


def opening_frame(upload):
    """Decode only the first frame and keep it in this session while the ROI changes."""
    import cv2
    cached = state.get("opening")
    if cached and cached[0] == upload.file_id:
        return cached[1]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / ("preview" + Path(upload.name).suffix)
        path.write_bytes(upload.getbuffer())
        capture = cv2.VideoCapture(str(path))
        try:
            ok, frame = capture.read()
        finally:
            capture.release()
    if not ok:
        return None
    h, w = frame.shape[:2]
    if max(w, h) > 1280:
        factor = 1280 / max(w, h)
        frame = cv2.resize(frame, (round(w*factor), round(h*factor)), interpolation=cv2.INTER_AREA)
    state.opening = (upload.file_id, frame)
    return frame


console()
st.caption("Private classroom demo · Use simulated images and videos only. Files are processed on this server. Live webcam mode is available in the local app.")
with st.container(key="video"):
    with st.container(key="sourcebar"):
        tabs, picker = st.columns([1.55,1], gap="medium", vertical_alignment="center")
    with tabs.container(key="sources"):
        source = st.segmented_control("Input", ["Upload", "Confidence check", "Demos"], on_change=reset,
                          default="Upload", required=True, disabled=state.running, label_visibility="collapsed",
                          width="stretch")
    if source != "Upload":
        state.pop("opening", None)
    if source == "Demos":
        from guard.demo import gallery
        gallery()
        st.stop()
    if source == "Confidence check":
        from guard.inspect_image import inspector
        inspector()
        st.stop()

    with picker:
        upload = None
        bad_upload = False
        preview = None
        if source == "Upload":
            upload = st.file_uploader("Choose a recording", type=["mp4","mov","avi"],
                                      on_change=reset, disabled=state.running, label_visibility="collapsed")
            if upload is None:
                state.pop("opening", None)
            elif not state.running and "frame" not in state:
                try:
                    preview = opening_frame(upload)
                except (OSError, ValueError):
                    preview = None
                bad_upload = preview is None
                if bad_upload:
                    st.error("Unable to read the first frame. Try an MP4 encoded with H.264 or choose another recording.")
        else:
            st.caption("Start activates camera 0 on the Streamlit computer. If unavailable, allow camera access or upload a recording.")

    monitor, panel = st.columns([1.55,1], gap="medium")
    with panel:
        choices = sorted(Path("artifacts/models").glob("*.pt"))
        weights = None
        if choices:
            preferred = Path("artifacts/models/yolo11s-v2-seed17-mixed-best.pt")
            default = choices.index(preferred)+1 if preferred in choices else 1
            weights = st.selectbox("Detector", [None, *choices], index=default, disabled=state.running,
                                   format_func=detector_label, on_change=reset,
                                   help="Standard uses YOLO11s. Lightweight uses YOLO11n. Preview skips detection.")
        else:
            st.caption("Manual review only. No trained detector is installed.")
        boundary = st.empty()
        with st.expander("Table boundary and tracking" if weights else "Table boundary"):
            if weights:
                st.caption("Model file")
                st.code(weights.name, language=None)
            confidence = (st.slider("Raw confidence floor", 0.05, 0.25, 0.095, step=.005, format="%.3f", disabled=state.running, on_change=reset)
                          if weights else 0.1)
            left, right = st.slider("Horizontal %", 0., 100., (5.5,94.), step=.5, disabled=state.running, on_change=reset)
            top, bottom = st.slider("Vertical %", 0., 100., (5.5,95.), step=.5, disabled=state.running, on_change=reset)
            roi = (left/100, top/100, right/100, bottom/100)
            st.caption("Only instrument centers inside the green boundary count.")
        if left == right or top == bottom:
            boundary.warning("Set a boundary with both width and height.")
        else:
            mode = "Default" if (left, right, top, bottom) == (5.5,94.,5.5,95.) else "Custom"
            boundary.caption(f"{mode} boundary · {right-left:g}% wide × {bottom-top:g}% high")
        if source == "Upload" and not upload:
            st.caption("Choose MP4, MOV or AVI. Trim files above 200 MB before uploading.")
        inventory_slot = st.empty()

    with monitor:
        alert_slot = st.empty()
        recording = state.get("recording")
        replay = not state.running and recording is not None and recording.frames > 0
        if replay:
            partial = bool(state.get("incomplete"))
            suffix = "-partial" if partial else ""
            st.download_button("Download partial MP4" if partial else "Download annotated MP4",
                               recording.path.read_bytes, f"count-guard{suffix}.mp4", "video/mp4",
                               on_click="ignore", type="primary", width="stretch")
            events = state.review.history
            seek = 0
            inline = recording.path.stat().st_size < 180*1024**2
            if events and inline:
                selection = st.selectbox("Replay from two seconds before a change",
                                         range(len(events)+1), key="seek_event",
                                         format_func=lambda i: event_text(events[i-1],recording.fps)
                                         if i else "Beginning")
                if selection:
                    seek = max(0,int((events[selection-1].get("first_seen",events[selection-1]["frame"])-1)/recording.fps)-2)
            if inline:
                st.video(str(recording.path),start_time=seek)
            else:
                st.caption("Large replay. Download the MP4 to watch it locally.")
            st.caption("Silent replay · Use fullscreen for IDs. The side table follows the recording. Dashboard totals reflect the last processed frame.")
        if state.get("export_problem"):
            st.warning(state.export_problem)
        frame_slot = st.empty()
        analytics_slot = st.empty()
        detail = st.empty()
        if "frame" not in state:
            if preview is not None:
                import cv2
                h,w = preview.shape[:2]
                still = preview.copy()
                cv2.rectangle(still, (int(w*roi[0]),int(h*roi[1])),
                              (int(w*roi[2]),int(h*roi[3])), (152,214,49), 2)
                frame_slot.image(still, channels="BGR", width="stretch")
                detail.caption("Opening frame · Check the green boundary before starting.")
            else:
                prompt = "Choose a recording to preview the table" if source=="Upload" else "Press Start to open the local camera"
                frame_slot.markdown(f'<div class="cg-screen"><span aria-hidden="true">⌖</span><b>Table preview</b>{prompt}</div>', unsafe_allow_html=True)
            notice = ("Keep the instruments still until the initial count locks." if weights
                      else "Preview only. Select a detector for automatic counts.")
            alert_slot.markdown(f'<div class="cg-notice guide" role="status"><strong>Before you start</strong><span>{notice}</span></div>', unsafe_allow_html=True)
        if weights:
            st.html('<div class="cg-key"><span>Observed</span><span>Weak</span><span>Held</span><span>Review</span></div>')
        with st.container(key="playback"):
            controls = st.columns([1,1,1.5], gap="small")
        if controls[0].button("Start", type="primary", width="stretch",
                              disabled=state.running or (source=="Upload" and (not upload or bad_upload))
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
                if upload:
                    state.source_fps = state.video.fps
                    if weights:
                        try:
                            state.recording = Recording(state.video.fps,state.frame_count)
                        except OSError:
                            export_failed()
                state.running = True
            except Exception as exc:
                stop()
                state.problem = ("Camera unavailable. Allow camera access for the Streamlit host, close other camera apps, or upload a recording."
                                 if source == "Local webcam" and "open the source" in str(exc)
                                 else str(exc))
            st.rerun()
        controls[1].button("Stop", on_click=stop, disabled=not state.running, width="stretch")
        if controls[2].button("Clear session", disabled=state.running, width="stretch"):
            if state.get("index") or state.ledger or state.get("manual",{}).get("edited_rows") or state.get("corrections",{}).get("edited_rows"):
                confirm_clear()
            else:
                reset()
                st.rerun()
        if state.get("problem"):
            st.error(state.problem)
        if weights:
            if source == "Upload" and not replay:
                st.caption("Start creates a silent annotated MP4. Stop saves only the processed portion.")
            st.caption("Download reports before starting again or changing the source, detector or boundary.")
            st.subheader("Recent movements")
            log_slot = st.empty()
            st.caption("Movements are inferred from class totals. A prolonged obstruction can resemble a removal.")

    review = state.get("review")
    if weights and review and not state.running:
        with st.expander("Review individual tracks"):
            st.dataframe(pd.DataFrame([dict(ID=t["track"], instrument=t["inventory_label"],
                                            prediction=t.get("original_label",t["label"]), refined=t["label"], state=t["state"], score=t["confidence"])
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
            st.subheader("Verify video counts")
            st.caption(f"Baseline confirmed at frame {review.baseline_frame}. Verify inferred opening placements and each family, even when totals agree. Edits leave the original estimates and replay intact.")
            with st.expander("Correct starting and ending counts"):
                corrected = st.data_editor(
                    report[["instrument","initial","current"]].rename(columns={"instrument":"Family","initial":"Start","current":"End"}),
                    column_config={k:st.column_config.NumberColumn(k,min_value=0,step=1,required=True) for k in ("Start","End")},
                    disabled=["Family"], hide_index=True, width="stretch", key="corrections")
                delta = corrected.End - corrected.Start
                if state.get("incomplete"):
                    st.warning("Partial recording. End counts cover the processed portion only.")
                if delta.ne(0).any():
                    st.error(f"{int(-delta.clip(upper=0).sum())} missing · {int(delta.clip(lower=0).sum())} extra. Recount the affected families.")
                    st.table(corrected.assign(Change=delta)[delta.ne(0)])
                else:
                    st.info("Edited counts agree by family. Confirm against the table.")
                checked = report.assign(reviewed_start=corrected.Start,reviewed_end=corrected.End,
                                        reviewed_change=delta,edited=(corrected.Start!=report.initial)|(corrected.End!=report.current))
                if st.button("Confirm review", type="primary", width="stretch"):
                    st.download_button("Download reviewed counts",checked.to_csv(index=False),
                                       "reviewed-inventory.csv","text/csv",on_click="ignore")

    with st.expander("Manual count and observations", expanded=not weights):
        st.caption("Enter your own initial and current counts. Leave a cell blank if unsure. Enter 0 if the instrument is absent.")
        rows = pd.DataFrame({"Instrument": [n.replace("_"," ").title() for n in NAMES],
                             "Initial": pd.array([None]*len(NAMES), dtype="Int64"),
                             "Current": pd.array([None]*len(NAMES), dtype="Int64")})
        options = {k: st.column_config.NumberColumn(k, min_value=0, step=1, format="%d")
                   for k in ["Initial","Current"]}
        counts = st.data_editor(rows, disabled=["Instrument"], hide_index=True, placeholder="",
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
            a,b,c,d = st.columns([2,2,1.5,1.2], vertical_alignment="bottom")
            tool = a.selectbox("Instrument", NAMES, format_func=lambda name: name.replace("_", " ").capitalize())
            action = b.selectbox("Manual observation", ["Removed","Returned","Occluded","Unsure"])
            number = c.number_input("Frame", min_value=1, step=1)
            if d.form_submit_button("Record", width="stretch"):
                state.ledger.append(dict(frame=number, instrument=tool, event=action, quantity=1, source="Manual"))
    events = list(state.ledger) + (review.history if review else [])
    if events and not state.running:
        st.subheader("Movement log")
        log = pd.DataFrame(sorted(events, key=lambda event: event["frame"]))
        if state.get("source_fps"):
            log.insert(1,"time", [timestamp(f,state.source_fps) if f else "–" for f in log.frame])
        st.dataframe(log.rename(columns=str.capitalize), hide_index=True, width="stretch")
        st.download_button("Save movement log", log.to_csv(index=False), "movements.csv", "text/csv")

    @st.fragment(run_every=0.05 if state.running else None)
    def advance():
        if state.running:
            try:
                item = state.video.read(roi, confidence)
                if item is None:
                    if state.video.webcam or not state.index:
                        state.problem = "Frame unavailable. Check camera permission or try another recording."
                        state.incomplete = True
                    elif state.index < state.frame_count:
                        state.problem = "Playback ended before the reported last frame. Check the recording."
                    else:
                        state.finished = True
                    stop()
                    st.rerun()
                state.frame, state.tracks, state.review = item
                state.index = state.video.index
                if "recording" in state:
                    try:
                        state.recording.write(*item,state.index)
                    except Exception:
                        export_failed()
            except Exception as exc:
                state.incomplete = True
                stop()
                state.problem = str(exc)
                st.rerun()
        if "frame" in state and not replay:
            frame_slot.image(state.frame, channels="BGR", width="stretch")
            status = "Processing" if state.running else ("Finished" if state.get("finished") else "Stopped")
            total = state.get("frame_count", 0)
            progress = f" of {total}" if total else ""
            if not weights:
                detail.caption(f"{status}  ·  Frame {state.index}{progress}")
        if weights and state.get("review"):
            r = state.review
            inventory_slot.markdown(inventory_html(r,state.tracks,state.running,state.get("source_fps")), unsafe_allow_html=True)
            alert_slot.markdown(alert_html(r,state.running,state.get("incomplete",False)), unsafe_allow_html=True)
            fps = state.get("source_fps")
            analytics_slot.markdown(analytics_html(r,state.index,fps,state.get('frame_count',0),state.running),
                                    unsafe_allow_html=True)
            log_slot.markdown(recent_html(r.history,fps), unsafe_allow_html=True)

    advance()


