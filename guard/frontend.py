"""Dashboard assets and transient photo requests."""
import base64
from functools import lru_cache
from pathlib import Path

import streamlit as st

from guard.data import NAMES

ASSETS = Path(__file__).resolve().parents[1]/"frontend"


def asset(name):
    return (ASSETS/name).read_text(encoding="utf8")


@lru_cache(maxsize=3)
def uri(name, mime):
    data = base64.b64encode((ASSETS/name).read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def console():
    fonts = ""
    for font, file, weight in [("Archivo","300","300 700"), ("Martian Mono","mono","300")]:
        url = uri(file+".woff2","font/woff2")
        fonts += f"@font-face{{font-family:'{font}';src:url({url});font-weight:{weight};font-display:swap}}"
    st.html("<style>"+fonts+asset("shell.css")+"</style>")
    surface = st.components.v2.component(
        "count_guard",
        html=asset("console.html"),
        css=asset("console.css").replace("SCISSOR_DATA",uri("scissors.svg","image/svg+xml")),
        js=asset("console.js"),
    )
    state = st.session_state
    result = surface(key="photo_workspace", data={
        "names": NAMES, "running": state.running, "answer": state.get("photo_answer")
    }, on_scan_change=lambda: None)
    request = result.scan
    if request and request.get("id") != state.get("photo_answer", {}).get("id"):
        from guard.photo_count import scan
        state.photo_answer = scan(request)
        st.rerun()
