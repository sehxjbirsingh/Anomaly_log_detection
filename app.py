"""
app.py
------
LogSentinel — a local web UI for the anomaly detection pipeline.

Uses only the Python standard library plus the packages already in
requirements.txt (pandas, scikit-learn), so there is nothing new to install.

Run:
    python app.py              # opens http://127.0.0.1:8000 in your browser
    python app.py --port 8080  # pick another port
    python app.py --no-browser # don't open a browser tab

Pages:
    Overview      KPIs, flags per day / service, top flagged events, model comparison
    Investigate   one flagged event: model votes, why it stands out, user timeline, verdict
    Run pipeline  upload a CSV, set the anomaly rate and vote rule, run all three models
"""

import argparse
import json
import math
import mimetypes
import os
import re
import threading
import traceback
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np
import pandas as pd

import main as pipeline

BASE_DIR = pipeline.BASE_DIR
WEB_DIR = os.path.join(BASE_DIR, "web")
DATA_DIR = os.path.join(BASE_DIR, "data")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
OUTPUT_DIR = pipeline.OUTPUT_DIR
VERDICTS_PATH = os.path.join(OUTPUT_DIR, "verdicts.json")
CHART_FILES = ["pca_comparison.png", "score_distributions.png",
               "model_comparison.png", "anomaly_types_caught.png"]
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
STEP_LABELS = ["Load logs", "Engineer features", "Isolation Forest · LOF · DBSCAN",
               "Combine models", "Charts and report"]
MODEL_KEYS = {"isolation_forest": "if_pred", "lof": "lof_pred", "dbscan": "dbscan_pred",
              "consensus": "consensus_pred"}

# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------

_cache = {"mtime": None, "df": None}
_cache_lock = threading.Lock()
_verdict_lock = threading.Lock()


def clean(obj):
    """Make numpy / pandas values JSON-safe (NaN -> None)."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.strftime("%Y-%m-%d %H:%M:%S")
    return obj


def load_results():
    """Load outputs/annotated_results.csv, cached until the file changes."""
    path = pipeline.RESULTS_CSV
    if not os.path.exists(path):
        return None
    mtime = os.path.getmtime(path)
    with _cache_lock:
        if _cache["mtime"] != mtime:
            df = pd.read_csv(path, parse_dates=["timestamp"])
            _cache["df"] = df
            _cache["mtime"] = mtime
        return _cache["df"]


def load_meta():
    if os.path.exists(pipeline.RUN_META):
        with open(pipeline.RUN_META, encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_verdicts():
    if os.path.exists(VERDICTS_PATH):
        try:
            with open(VERDICTS_PATH, encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def event_key(row):
    """Stable key for an event, so verdicts survive re-runs (row ids don't)."""
    return f"{pd.Timestamp(row['timestamp']).strftime('%Y-%m-%d %H:%M:%S')}|{row['user']}|{row['service']}|{row['endpoint']}"


def model_metrics(df, meta):
    has_labels = "is_anomaly" in df.columns
    n = len(df)
    out = {}
    for name, col in MODEL_KEYS.items():
        flagged = int(df[col].sum())
        m = {"flagged": flagged, "rate": flagged / n if n else 0}
        saved = (meta.get("metrics") or {}).get(name)
        if saved:
            m.update(saved)
        elif has_labels:
            y, p = df["is_anomaly"].values, df[col].values
            tp = int(((y == 1) & (p == 1)).sum())
            m["precision"] = tp / p.sum() if p.sum() else 0.0
            m["recall"] = tp / y.sum() if y.sum() else 0.0
            pr, rc = m["precision"], m["recall"]
            m["f1"] = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        out[name] = m
    return out


def build_summary():
    df = load_results()
    if df is None:
        return {"empty": True}
    meta = load_meta()
    flagged = df[df["consensus_pred"] == 1]

    daily = (df.assign(date=df["timestamp"].dt.strftime("%Y-%m-%d"))
               .groupby("date")
               .agg(total=("consensus_pred", "size"), flagged=("consensus_pred", "sum"))
               .reset_index())

    services = (flagged["service"].value_counts()
                .rename_axis("name").reset_index(name="flagged"))

    types = None
    if "is_anomaly" in df.columns and "anomaly_type" in df.columns:
        truth = df[df["is_anomaly"] == 1]
        g = truth.groupby("anomaly_type")["consensus_pred"].agg(["sum", "size"]).reset_index()
        g = g.sort_values(by=["sum", "size"], ascending=False)
        types = [{"name": r.anomaly_type, "caught": int(r["sum"]), "total": int(r["size"])}
                 for _, r in g.iterrows()]

    verdicts = load_verdicts()
    top = flagged.sort_values("if_score", ascending=False).head(500)
    events = []
    for idx, r in top.iterrows():
        events.append({
            "id": int(idx),
            "ts": r["timestamp"], "user": r["user"], "service": r["service"],
            "endpoint": r["endpoint"], "status": int(r["status_code"]),
            "rt": float(r["response_time_ms"]),
            "if": int(r["if_pred"]), "lof": int(r["lof_pred"]), "db": int(r["dbscan_pred"]),
            "votes": int(r["votes"]), "score": float(r["if_score"]),
            "verdict": (verdicts.get(event_key(r)) or {}).get("verdict"),
        })

    charts = [c for c in CHART_FILES if os.path.exists(os.path.join(OUTPUT_DIR, c))]

    return clean({
        "empty": False,
        "meta": {
            "dataset": meta.get("dataset", "annotated_results.csv"),
            "rows": len(df),
            "features": meta.get("features"),
            "contamination": meta.get("contamination", pipeline.CONTAMINATION),
            "min_votes": meta.get("min_votes", pipeline.DEFAULT_MIN_VOTES),
            "has_labels": "is_anomaly" in df.columns,
            "ground_truth": int(df["is_anomaly"].sum()) if "is_anomaly" in df.columns else None,
            "finished_at": meta.get("finished_at") or datetime.fromtimestamp(
                os.path.getmtime(pipeline.RESULTS_CSV)).astimezone().isoformat(timespec="seconds"),
            "services": int(df["service"].nunique()),
            "users": int(df["user"].nunique()),
            "date_from": df["timestamp"].min(),
            "date_to": df["timestamp"].max(),
        },
        "models": model_metrics(df, meta),
        "daily": daily.to_dict(orient="records"),
        "services": services.to_dict(orient="records"),
        "types": types,
        "events": events,
        "charts": charts,
    })


def _feature_compare(value, baseline: pd.Series):
    b = baseline.dropna()
    if b.empty:
        return None
    return {
        "value": float(value),
        "median": float(b.median()),
        "p05": float(b.quantile(0.05)),
        "p95": float(b.quantile(0.95)),
        "max": float(b.max()),
    }


def build_event(event_id: int):
    df = load_results()
    if df is None or event_id not in df.index:
        return None
    r = df.loc[event_id]
    normal = df[df["consensus_pred"] == 0]
    n_normal = len(normal)

    scores = df["if_score"]
    rank = int((scores > r["if_score"]).sum()) + 1
    compare = []
    for col, label, unit in [("response_time_ms", "Response time", "ms"),
                             ("bytes_sent", "Bytes sent", ""),
                             ("failed_login_streak", "Failed login streak", ""),
                             ("user_request_freq", "Requests by this user in 10 min", "")]:
        if col in df.columns:
            c = _feature_compare(r[col], normal[col])
            if c:
                c.update({"key": col, "label": label, "unit": unit})
                compare.append(c)

    level_count = int((df["log_level"] == r["log_level"]).sum())
    status_class = str(r.get("status_class", ""))
    status_share = float((df["status_class"] == status_class).mean()) if "status_class" in df.columns else None
    hour_share = float((normal["hour"] == r["hour"]).mean()) if "hour" in df.columns and n_normal else None

    user_rows = df[df["user"] == r["user"]].sort_values("timestamp")
    pos = user_rows.index.get_loc(event_id)
    window = user_rows.iloc[max(0, pos - 4): pos + 3]
    timeline = [{
        "id": int(i), "ts": t["timestamp"], "service": t["service"], "endpoint": t["endpoint"],
        "status": int(t["status_code"]), "rt": float(t["response_time_ms"]),
        "flagged": int(t["consensus_pred"]), "current": int(i) == event_id,
    } for i, t in window.iterrows()]

    raw_cols = [c for c in pipeline.REQUIRED_COLUMNS if c in df.columns]
    raw = {c: r[c] for c in raw_cols}

    verdict = load_verdicts().get(event_key(r)) or {}
    meta = load_meta()

    return clean({
        "id": event_id,
        "raw": raw,
        "ts": r["timestamp"],
        "weekday": pd.Timestamp(r["timestamp"]).strftime("%A"),
        "hour": int(r["hour"]) if "hour" in r else None,
        "is_offhours": int(r.get("is_offhours", 0)),
        "is_weekend": int(r.get("is_weekend", 0)),
        "status_class": status_class,
        "status_share": status_share,
        "hour_share": hour_share,
        "level_count": level_count,
        "rows": len(df),
        "n_normal": n_normal,
        "votes": int(r["votes"]),
        "consensus": int(r["consensus_pred"]),
        "min_votes": meta.get("min_votes", pipeline.DEFAULT_MIN_VOTES),
        "models": {
            "isolation_forest": {"pred": int(r["if_pred"]), "score": float(r["if_score"]),
                                 "rank": rank, "median": float(scores.median())},
            "lof": {"pred": int(r["lof_pred"]), "score": float(r["lof_score"]),
                    "median": float(df["lof_score"].median())},
            "dbscan": {"pred": int(r["dbscan_pred"])},
        },
        "compare": compare,
        "timeline": timeline,
        "ground_truth": r["anomaly_type"] if "anomaly_type" in df.columns else None,
        "verdict": verdict.get("verdict"),
        "note": verdict.get("note", ""),
    })


def save_verdict(event_id: int, verdict, note: str):
    df = load_results()
    if df is None or event_id not in df.index:
        return False
    if verdict not in (None, "confirmed", "false_positive"):
        raise ValueError("verdict must be 'confirmed', 'false_positive' or null")
    key = event_key(df.loc[event_id])
    with _verdict_lock:
        v = load_verdicts()
        if verdict is None and not note:
            v.pop(key, None)
        else:
            v[key] = {"verdict": verdict, "note": note[:2000],
                      "updated_at": datetime.now().astimezone().isoformat(timespec="seconds")}
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        tmp = VERDICTS_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(v, f, indent=2)
        os.replace(tmp, VERDICTS_PATH)
    return True


def list_datasets():
    meta = load_meta()
    current = os.path.normcase(os.path.abspath(meta.get("dataset_path", pipeline.DATA_PATH)))
    out = []
    for folder, rel in [(DATA_DIR, "data"), (UPLOAD_DIR, "data/uploads")]:
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            path = os.path.join(folder, name)
            if not (name.lower().endswith(".csv") and os.path.isfile(path)):
                continue
            out.append(describe_csv(path, f"{rel}/{name}", current))
    return out


def describe_csv(path, rel, current=None):
    with open(path, encoding="utf-8", errors="replace") as f:
        header = f.readline().strip()
        rows = sum(1 for _ in f)
    cols = [c.strip().strip('"') for c in header.split(",")]
    return {
        "id": rel,
        "name": os.path.basename(path),
        "bytes": os.path.getsize(path),
        "rows": rows,
        "columns": cols,
        "missing": [c for c in pipeline.REQUIRED_COLUMNS if c not in cols],
        "has_labels": "is_anomaly" in cols,
        "current": current is not None and os.path.normcase(os.path.abspath(path)) == current,
    }


def resolve_dataset(rel):
    """Map 'data/x.csv' or 'data/uploads/x.csv' to a real path inside data/."""
    if not rel:
        return pipeline.DATA_PATH
    path = os.path.abspath(os.path.join(BASE_DIR, rel))
    if not path.startswith(os.path.abspath(DATA_DIR) + os.sep) or not path.lower().endswith(".csv"):
        raise ValueError("Dataset must be a CSV inside the data folder")
    if not os.path.isfile(path):
        raise ValueError(f"Dataset not found: {rel}")
    return path


# ---------------------------------------------------------------------------
# Background pipeline runs
# ---------------------------------------------------------------------------

_run = {"status": "idle", "step": -1, "message": "", "error": None,
        "started_at": None, "finished_at": None, "steps": STEP_LABELS}
_run_lock = threading.Lock()


def start_run(dataset_rel, contamination, min_votes):
    path = resolve_dataset(dataset_rel)
    if not 0.001 <= contamination <= 0.5:
        raise ValueError("Expected anomaly rate must be between 0.1% and 50%")
    if min_votes not in (0, 1, 2, 3):
        raise ValueError("Flag rule must be 0 (ensemble), 1, 2 or 3")
    with _run_lock:
        if _run["status"] == "running":
            raise RuntimeError("A run is already in progress")
        _run.update(status="running", step=0, message="Starting", error=None,
                    started_at=datetime.now().astimezone().isoformat(timespec="seconds"), finished_at=None)

    def progress(step, message):
        _run.update(step=step, message=message)

    def work():
        try:
            pipeline.run_pipeline(path, contamination=contamination, min_votes=min_votes,
                                  progress=progress, verbose=False)
            _run.update(status="done", step=len(STEP_LABELS), message="Finished")
        except Exception as exc:  # report any pipeline failure to the UI
            traceback.print_exc()
            _run.update(status="error", error=str(exc), message="Failed")
        finally:
            _run["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")

    threading.Thread(target=work, daemon=True).start()


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server_version = "LogSentinel/1.0"

    def log_message(self, fmt, *args):
        if "/api/run/status" not in (args[0] if args else ""):
            super().log_message(fmt, *args)

    # -- helpers --
    def send_json(self, data, status=HTTPStatus.OK):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_error_json(self, message, status=HTTPStatus.BAD_REQUEST):
        self.send_json({"error": message}, status)

    def send_file(self, path, download_name=None):
        if not os.path.isfile(path):
            return self.send_error_json("Not found", HTTPStatus.NOT_FOUND)
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript",):
            ctype += "; charset=utf-8"
        with open(path, "rb") as f:
            body = f.read()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > 1024 * 1024:
            raise ValueError("Request too large")
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8") or "{}")

    # -- routes --
    def do_GET(self):
        url = urlparse(self.path)
        p = url.path
        try:
            if p == "/api/summary":
                return self.send_json(build_summary())
            m = re.fullmatch(r"/api/event/(\d+)", p)
            if m:
                ev = build_event(int(m.group(1)))
                return self.send_json(ev) if ev else self.send_error_json("Event not found", HTTPStatus.NOT_FOUND)
            if p == "/api/datasets":
                return self.send_json({"datasets": list_datasets(),
                                       "required": pipeline.REQUIRED_COLUMNS,
                                       "defaults": {"contamination": pipeline.CONTAMINATION,
                                                    "min_votes": pipeline.DEFAULT_MIN_VOTES},
                                       "last": load_meta()})
            if p == "/api/run/status":
                return self.send_json(_run)
            if p == "/api/export":
                return self.export_csv(parse_qs(url.query).get("model", ["consensus"])[0])
            if p.startswith("/outputs/"):
                name = os.path.basename(p)
                if name in CHART_FILES or name == "report.md":
                    return self.send_file(os.path.join(OUTPUT_DIR, name))
                return self.send_error_json("Not found", HTTPStatus.NOT_FOUND)
            return self.serve_static(p)
        except Exception as exc:
            traceback.print_exc()
            return self.send_error_json(str(exc), HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self):
        p = urlparse(self.path).path
        try:
            if p == "/api/run":
                body = self.read_json()
                start_run(body.get("dataset"),
                          float(body.get("contamination", pipeline.CONTAMINATION)),
                          int(body.get("min_votes", pipeline.DEFAULT_MIN_VOTES)))
                return self.send_json(_run, HTTPStatus.ACCEPTED)
            if p == "/api/upload":
                return self.upload()
            m = re.fullmatch(r"/api/event/(\d+)/verdict", p)
            if m:
                body = self.read_json()
                ok = save_verdict(int(m.group(1)), body.get("verdict"), str(body.get("note") or ""))
                return self.send_json({"ok": True}) if ok else self.send_error_json("Event not found", HTTPStatus.NOT_FOUND)
            return self.send_error_json("Not found", HTTPStatus.NOT_FOUND)
        except RuntimeError as exc:
            return self.send_error_json(str(exc), HTTPStatus.CONFLICT)
        except ValueError as exc:
            return self.send_error_json(str(exc))
        except Exception as exc:
            traceback.print_exc()
            return self.send_error_json(str(exc), HTTPStatus.INTERNAL_SERVER_ERROR)

    def upload(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return self.send_error_json("The file is empty")
        if length > MAX_UPLOAD_BYTES:
            return self.send_error_json("The file is larger than 200 MB")
        name = os.path.basename(self.headers.get("X-Filename") or "uploaded.csv")
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "uploaded"
        if not name.lower().endswith(".csv"):
            return self.send_error_json("Upload a .csv file")
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        path = os.path.join(UPLOAD_DIR, name)
        remaining = length
        with open(path, "wb") as f:
            while remaining > 0:
                chunk = self.rfile.read(min(1 << 20, remaining))
                if not chunk:
                    break
                f.write(chunk)
                remaining -= len(chunk)
        info = describe_csv(path, f"data/uploads/{name}")
        if info["missing"]:
            os.remove(path)
            return self.send_error_json("This CSV is missing required columns: " + ", ".join(info["missing"]))
        return self.send_json(info, HTTPStatus.CREATED)

    def export_csv(self, model):
        df = load_results()
        if df is None:
            return self.send_error_json("Run the pipeline first", HTTPStatus.NOT_FOUND)
        col = MODEL_KEYS.get(model, "consensus_pred")
        out = df[df[col] == 1].sort_values("if_score", ascending=False)
        body = out.to_csv(index=False).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/csv; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Disposition", f'attachment; filename="flagged_{model}.csv"')
        self.end_headers()
        self.wfile.write(body)

    def serve_static(self, p):
        if p in ("", "/"):
            p = "/index.html"
        path = os.path.abspath(os.path.join(WEB_DIR, p.lstrip("/")))
        if not path.startswith(os.path.abspath(WEB_DIR) + os.sep):
            return self.send_error_json("Not found", HTTPStatus.NOT_FOUND)
        if not os.path.isfile(path):
            path = os.path.join(WEB_DIR, "index.html")
        return self.send_file(path)


def main():
    parser = argparse.ArgumentParser(description="LogSentinel web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    os.chdir(BASE_DIR)
    if not os.path.exists(pipeline.RESULTS_CSV):
        print("No results yet — running the pipeline once with default settings...")
        pipeline.run_pipeline()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}"
    print(f"\nLogSentinel is running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
        server.server_close()


if __name__ == "__main__":
    main()
