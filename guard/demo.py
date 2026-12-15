"""Offline replay of saved predictions and provisional reference counts."""
import json
from pathlib import Path
import pandas as pd
import streamlit as st


def gallery():
    folder = Path("artifacts/demos")
    scores = json.loads(Path("artifacts/study/video-reference.json").read_text())
    names = {"1":"01   Two removals", "2":"02   Early placements", "3":"03   Steady table"}
    if (folder/"cim-review.mp4").exists():
        names["4"] = "04   External footage"

        names["5"] = "05   Instrument handling"
    key = st.selectbox("Choose a demonstration",list(names),format_func=names.get)
    if key in ("4","5"):
        base = "cim" if key == "4" else "handling"
        st.video(str(folder/f"{base}-review.mp4"))
        st.markdown("**External footage** · [CIM Basic Surgical Instruments](https://commons.wikimedia.org/wiki/File:CIM_Basic_Surgical_Instruments.webm) by oxcell Lacuna, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Silent excerpt with model overlays. No reference labels.")
        st.download_button("Download source excerpt for Upload", (folder/f"{base}.mp4").read_bytes(), f"{base}.mp4","video/mp4")
        st.download_button("Download model replay", (folder/f"{base}-review.mp4").read_bytes(),f"{base}-review.mp4","video/mp4")
        return
    c = scores["clips"][key]
    st.caption("YOLO11s V2 with revised video processing · Provisional AI visual review · Development clips")
    video = folder/f"revised-{key}.mp4"
    if video.is_file():
        st.video(str(video))
        st.download_button("Download comparison MP4",video.read_bytes(),video.name,"video/mp4")
    else:
        st.caption("Private recording omitted from this copy. The count timeline and measurements are available below.")
    st.write({"1":"Watch the two ring clamps leave. The revised inventory suppresses the original false forceps alert.",
              "2":"Both placements occur by the time the baseline locks. Two opening placements are confirmed together at lock.",
              "3":"The total stays at 22. Check individual boxes against the visual review."}[key])
    st.html(f'<section class="cg-auto"><div class="cg-totals"><div>Total agreement <b>{c["total_ok"]/c["locked"]:.1%}</b></div>'
            f'<div>Sampled IDF1 <b>{2*c["idtp"]/(c["gt"]+c["pred"]):.1%}</b></div>'
            f'<div>Matched boxes <b>{c["matched"]} / {c["gt"]}</b></div></div></section>')
    st.caption("Total agreement starts at baseline lock. IDF1 uses sparse keyframes and ignores instrument family.")
    timeline = pd.read_csv("artifacts/study/video-timeline.csv")
    rows = timeline[timeline['clip']==int(key)]
    plot = rows.rename(columns={"reference":"Visual review","locked_total":"Locked estimate"})
    st.line_chart(plot,x="seconds",y=["Visual review","Locked estimate"],x_label="Seconds",y_label="Items",
                  color=["#FFD391","#7FE2CC"],height=230)
    st.caption(f"Baseline locked at frame {c['lock']+1}. The estimate is blank before lock.")
    table = pd.DataFrame([dict(Family=n.replace("_"," ").capitalize(),Reference=v,Estimate=c["estimated_final"][n],
                               Difference=c["estimated_final"][n]-v) for n,v in c["final"].items()])
    st.subheader("Final inventory")
    st.dataframe(table,hide_index=True,width="stretch")
    st.download_button("Download frame counts",rows.to_csv(index=False),f"timeline-{key}.csv","text/csv")


