"""Offline replay of saved predictions and provisional reference counts."""
import json
from pathlib import Path
import pandas as pd
import streamlit as st


def gallery():
    folder = Path("artifacts/demos")
    names = {"4":"Instrument table", "5":"Instrument handling"}
    key = st.selectbox("Choose a demonstration",list(names),format_func=names.get)
    if key in ("4","5"):
        base = "cim" if key == "4" else "handling"
        st.video(str(folder/f"{base}-review.mp4"))
        st.markdown("**External footage** · [CIM Basic Surgical Instruments](https://commons.wikimedia.org/wiki/File:CIM_Basic_Surgical_Instruments.webm) by oxcell Lacuna, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Silent excerpt with model overlays. No reference labels.")
        st.download_button("Download source excerpt for Upload", (folder/f"{base}.mp4").read_bytes(), f"{base}.mp4","video/mp4")
        st.download_button("Download model replay", (folder/f"{base}-review.mp4").read_bytes(),f"{base}-review.mp4","video/mp4")
        return
