"""
hdfs_benchmark.py
-----------------
Evaluates this project's unsupervised detectors (src/models.py) on the real,
labelled HDFS_v1 dataset from Loghub (https://github.com/logpai/loghub).

HDFS labels anomalies per *block*, not per log line, so each block is
represented by how often each of the 29 log templates (E1..E29) occurs in it
(Loghub's preprocessed Event_occurrence_matrix.csv). Labels are used only for
scoring, never for fitting.

Setup:
    Download HDFS_v1.zip from https://zenodo.org/records/8196385 and extract
    its preprocessed/ folder to data/hdfs/preprocessed/.

Run:
    python benchmarks/hdfs_benchmark.py            # all 575k blocks + a 50k sample
    python benchmarks/hdfs_benchmark.py --sample 0 # all blocks only

Writes outputs/hdfs_benchmark.md and outputs/hdfs_benchmark.json.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from models import CONTAMINATION, ENSEMBLE, run_all_models  # noqa: E402

DATA = os.path.join(BASE_DIR, "data", "hdfs", "preprocessed", "Event_occurrence_matrix.csv")
OUT_MD = os.path.join(BASE_DIR, "outputs", "hdfs_benchmark.md")
OUT_JSON = os.path.join(BASE_DIR, "outputs", "hdfs_benchmark.json")


def load():
    df = pd.read_csv(DATA)
    X = df.filter(regex=r"^E\d+$").to_numpy(dtype=float)
    y = (df["Label"] == "Fail").astype(int).to_numpy()
    return X, y


def featurize(X):
    # log1p tames the heavy-tailed counts; standardize like the main pipeline.
    return StandardScaler().fit_transform(np.log1p(X))


def metrics(y, pred, scores=None):
    pred = np.asarray(pred)
    out = {
        "flagged": int(pred.sum()),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": None,
    }
    if scores is not None and np.isfinite(scores).all() and len(np.unique(scores)) > 1:
        out["roc_auc"] = float(roc_auc_score(y, scores))
    return out


def evaluate(X, y, contamination):
    t = time.time()
    r = run_all_models(X, contamination=contamination, min_votes=ENSEMBLE)
    secs = time.time() - t
    res = {
        "isolation_forest": metrics(y, r["isolation_forest"]["pred"], r["isolation_forest"]["scores"]),
        "lof": metrics(y, r["lof"]["pred"], r["lof"]["scores"]),
        "dbscan": metrics(y, r["dbscan"]["pred"], r["dbscan"]["scores"]),
        "vote_2_of_3": metrics(y, (r["votes"] >= 2).astype(int)),
        "ensemble": metrics(y, r["consensus"], r["ensemble_score"]),
    }
    res["dbscan"]["eps"] = float(r["dbscan"]["model"].eps_)
    return res, secs


def table(res):
    lines = ["| Model | Flagged | Precision | Recall | F1 | ROC-AUC |", "|---|---|---|---|---|---|"]
    for name, m in res.items():
        auc = f"{m['roc_auc']:.3f}" if m["roc_auc"] is not None else "-"
        lines.append(f"| {name} | {m['flagged']:,} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {auc} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=50000, help="also run on a stratified sample of this many blocks (0 = skip)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not os.path.exists(DATA):
        sys.exit(f"Missing {DATA}. See the docstring for download steps.")

    X, y = load()
    true_rate = float(y.mean())
    n_unique = len(np.unique(X, axis=0))
    print(f"HDFS_v1: {len(y):,} blocks, {int(y.sum()):,} anomalies ({true_rate:.2%}), "
          f"{X.shape[1]} event types, {n_unique} unique vectors")

    sets = [("full", np.arange(len(y)))]
    if args.sample:
        idx, _ = train_test_split(np.arange(len(y)), train_size=args.sample, stratify=y, random_state=args.seed)
        sets.append((f"sample{args.sample // 1000}k", idx))

    report = {"blocks": len(y), "anomalies": int(y.sum()), "true_rate": true_rate,
              "unique_vectors": n_unique, "runs": {}}
    for set_name, idx in sets:
        Xs, ys = featurize(X[idx]), y[idx]
        for c_name, c in [("default_contamination", CONTAMINATION), ("true_contamination", true_rate)]:
            label = f"{set_name}_{c_name}"
            res, secs = evaluate(Xs, ys, c)
            print(f"\n[{label}] n={len(ys):,} contamination={c:.4f} ({secs:.1f}s)")
            print(table(res))
            report["runs"][label] = {"n": len(ys), "contamination": c, "seconds": round(secs, 1), "results": res}

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    md = [
        "# HDFS_v1 benchmark (Loghub)\n",
        f"- Blocks: {len(y):,} · anomalies: {int(y.sum()):,} ({true_rate:.2%}) · "
        f"event types: {X.shape[1]} · unique count vectors: {n_unique}",
        "- Features: log1p(event counts per block), standardized. Labels used only for scoring.",
        "- Models: `src/models.py` as shipped (IF 200 trees; LOF k=25 on unique rows; "
        "DBSCAN min 8 with automatic eps, scored by k-NN distance; ensemble = max rank of IF and k-NN distance).\n",
    ]
    for label, run in report["runs"].items():
        md.append(f"## {label}  (n={run['n']:,}, contamination={run['contamination']:.4f}, {run['seconds']}s)\n")
        md.append(table(run["results"]) + "\n")
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"\nWrote {OUT_MD}")


if __name__ == "__main__":
    main()
