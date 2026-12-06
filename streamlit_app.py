"""
streamlit_app.py
----------------
Streamlit entrypoint for LogSentinel.

Serves the exact same frontend (web/index.html, web/styles.css, web/app.js)
as `python app.py` via a full-bleed bidirectional Streamlit component so the
deployed Streamlit app matches the localhost UI 1:1.
"""

import base64
import json
import os
import re
from urllib.parse import parse_qs, urlparse

import streamlit as st
import streamlit.components.v1 as components

import app as backend
import main as pipeline

st.set_page_config(
    page_title="LogSentinel",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Hide all Streamlit chrome and make the component iframe fill 100% of the viewport.
st.markdown(
    """
    <style>
      #MainMenu, header, footer, [data-testid="stToolbar"],
      [data-testid="stDecoration"], [data-testid="stStatusWidget"],
      [data-testid="stSidebar"] {
        display: none !important;
      }
      .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"],
      .main .block-container {
        margin: 0 !important;
        padding: 0 !important;
        max-width: 100vw !important;
        height: 100vh !important;
        overflow: hidden !important;
      }
      iframe[title*="streamlit_app"], iframe[title*="logsentinel"],
      [data-testid="stCustomComponentV1"] iframe,
      iframe {
        position: fixed !important;
        inset: 0 !important;
        width: 100vw !important;
        height: 100vh !important;
        border: none !important;
        z-index: 999999 !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

os.chdir(backend.BASE_DIR)
if not os.path.exists(pipeline.RESULTS_CSV):
    pipeline.run_pipeline(verbose=False)

_component = components.declare_component("logsentinel", path=backend.WEB_DIR)


def _chart_data_uris(chart_names):
    uris = {}
    for name in chart_names or []:
        path = os.path.join(backend.OUTPUT_DIR, os.path.basename(name))
        if os.path.isfile(path):
            with open(path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("ascii")
            uris[name] = f"data:image/png;base64,{b64}"
    return uris


def _handle_upload(headers, body):
    raw_text = body or ""
    raw_bytes = raw_text.encode("utf-8")
    if not raw_bytes:
        raise ValueError("The file is empty")
    if len(raw_bytes) > backend.MAX_UPLOAD_BYTES:
        raise ValueError("The file is larger than 200 MB")
    name = os.path.basename((headers or {}).get("X-Filename") or "uploaded.csv")
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "uploaded"
    if not name.lower().endswith(".csv"):
        raise ValueError("Upload a .csv file")
    os.makedirs(backend.UPLOAD_DIR, exist_ok=True)
    path = os.path.join(backend.UPLOAD_DIR, name)
    with open(path, "wb") as f:
        f.write(raw_bytes)
    info = backend.describe_csv(path, f"data/uploads/{name}")
    if info["missing"]:
        os.remove(path)
        raise ValueError("This CSV is missing required columns: " + ", ".join(info["missing"]))
    return info


def _dispatch(req):
    method = (req.get("method") or "GET").upper()
    url = urlparse(req.get("path") or "/")
    p = url.path
    headers = req.get("headers") or {}
    body = req.get("body")

    if method == "GET":
        if p == "/api/summary":
            data = backend.build_summary()
            if not data.get("empty"):
                data["chart_urls"] = _chart_data_uris(data.get("charts"))
            return data
        m = re.fullmatch(r"/api/event/(\d+)", p)
        if m:
            ev = backend.build_event(int(m.group(1)))
            if not ev:
                raise KeyError("Event not found")
            return ev
        if p == "/api/datasets":
            return {
                "datasets": backend.list_datasets(),
                "required": pipeline.REQUIRED_COLUMNS,
                "defaults": {"contamination": pipeline.CONTAMINATION, "min_votes": pipeline.DEFAULT_MIN_VOTES},
                "last": backend.load_meta(),
            }
        if p == "/api/run/status":
            return dict(backend._run)
        if p == "/api/export":
            model = parse_qs(url.query).get("model", ["consensus"])[0]
            df = backend.load_results()
            if df is None:
                raise KeyError("Run the pipeline first")
            col = backend.MODEL_KEYS.get(model, "consensus_pred")
            out = df[df[col] == 1].sort_values("if_score", ascending=False)
            return {"filename": f"flagged_{model}.csv", "csv": out.to_csv(index=False)}

    if method == "POST":
        if p == "/api/run":
            payload = json.loads(body or "{}")
            backend.start_run(
                payload.get("dataset"),
                float(payload.get("contamination", pipeline.CONTAMINATION)),
                int(payload.get("min_votes", pipeline.DEFAULT_MIN_VOTES)),
            )
            return dict(backend._run)
        if p == "/api/upload":
            return _handle_upload(headers, body)
        m = re.fullmatch(r"/api/event/(\d+)/verdict", p)
        if m:
            payload = json.loads(body or "{}")
            ok = backend.save_verdict(
                int(m.group(1)),
                payload.get("verdict"),
                str(payload.get("note") or ""),
            )
            if not ok:
                raise KeyError("Event not found")
            return {"ok": True}

    raise KeyError(f"Unknown route: {method} {p}")


last_req_id = st.session_state.get("last_req_id")
last_resp = st.session_state.get("last_resp")

req = _component(
    response=last_resp,
    key="logsentinel_ui",
)

if isinstance(req, dict) and req.get("id") and req.get("id") != last_req_id:
    try:
        data = _dispatch(req)
        resp = {"id": req["id"], "ok": True, "data": data}
    except Exception as exc:
        resp = {"id": req["id"], "ok": False, "error": str(exc)}
    st.session_state["last_req_id"] = req["id"]
    st.session_state["last_resp"] = resp
    st.rerun()
