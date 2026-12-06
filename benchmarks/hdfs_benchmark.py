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
    python benchmarks/hdfs_benchmark.py            # 50k-block sample + full-data IF
    python benchmarks/hdfs_benchmark.py --sample 0 # IF only, full data

Writes outputs/hdfs_benchmark.md and outputs/hdfs_benchmark.json.
"""

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from models import CONTAMINATION, build_consensus, run_isolation_forest, run_lof  # noqa: E402

DATA = os.path.join(BASE_DIR, "data", "hdfs", "preprocessed", "Event_occurrence_matrix.csv")
OUT_MD = os.path.join(BASE_DIR, "outputs", "hdfs_benchmark.md")
OUT_JSON = os.path.join(BASE_DIR, "outputs", "hdfs_benchmark.json")

# Same defaults as src/models.run_dbscan
DBSCAN_EPS, DBSCAN_MIN = 2.2, 8


def load():
    df = pd.read_csv(DATA)
    X = df.filter(regex=r"^E\d+$").to_numpy(dtype=float)
    y = (df["Label"] == "Fail").astype(int).to_numpy()
    return X, y


def featurize(X):
    # log1p tames the heavy-tailed counts; standardize like the main pipeline.
    return StandardScaler().fit_transform(np.log1p(X))


def dbscan_weighted(X, eps=DBSCAN_EPS, min_samples=DBSCAN_MIN):
    """
    DBSCAN on unique rows with sample_weight = multiplicity. This gives exactly
    the same labels as running DBSCAN on every row (identical points share
    neighbourhoods), but avoids the O(n^2) memory blow-up that HDFS's massive
    duplication (575k blocks -> ~600 unique vectors) would otherwise cause.
    """
    uniq, inverse, counts = np.unique(X, axis=0, return_inverse=True, return_counts=True)
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(uniq, sample_weight=counts)
    pred = (labels[inverse.ravel()] == -1).astype(int)
    return pred, pred.astype(float)


def metrics(y, pred, scores=None):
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


def run_all(Xs, y, contamination):
    res, times = {}, {}
    t = time.time()
    if_pred, if_scores, _ = run_isolation_forest(Xs, contamination=contamination)
    times["isolation_forest"] = time.time() - t
    res["isolation_forest"] = metrics(y, if_pred, if_scores)

    t = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # duplicate-point warnings
        lof_pred, lof_scores, _ = run_lof(Xs, contamination=contamination)
    times["lof"] = time.time() - t
    res["lof"] = metrics(y, lof_pred, lof_scores)

    t = time.time()
    db_pred, db_scores = dbscan_weighted(Xs)
    times["dbscan"] = time.time() - t
    res["dbscan"] = metrics(y, db_pred, db_scores)

    consensus, _ = build_consensus(
        {"isolation_forest": if_pred, "lof": lof_pred, "dbscan": db_pred}, min_votes=2
    )
    res["consensus"] = metrics(y, consensus.to_numpy())
    for k, v in times.items():
        res[k]["seconds"] = round(v, 2)
    return res


def table(res):
    lines = ["| Model | Flagged | Precision | Recall | F1 | ROC-AUC |", "|---|---|---|---|---|---|"]
    for name, m in res.items():
        auc = f"{m['roc_auc']:.3f}" if m["roc_auc"] is not None else "—"
        lines.append(f"| {name} | {m['flagged']:,} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {auc} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=50000, help="blocks for the 3-model run (0 = skip)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not os.path.exists(DATA):
        sys.exit(f"Missing {DATA}. See the docstring for download steps.")

    X, y = load()
    true_rate = float(y.mean())
    n_unique = len(np.unique(X, axis=0))
    print(f"HDFS_v1: {len(y):,} blocks, {int(y.sum()):,} anomalies ({true_rate:.2%}), "
          f"{X.shape[1]} event types, {n_unique} unique vectors")

    report = {"blocks": len(y), "anomalies": int(y.sum()), "true_rate": true_rate,
              "unique_vectors": n_unique, "runs": {}}

    if args.sample:
        idx, _ = train_test_split(np.arange(len(y)), train_size=args.sample,
                                  stratify=y, random_state=args.seed)
        Xs, ys = featurize(X[idx]), y[idx]
        for label, c in [("sample_default_contamination", CONTAMINATION),
                         ("sample_true_contamination", true_rate)]:
            print(f"\n[{label}] n={len(ys):,} contamination={c:.4f}")
            r = run_all(Xs, ys, c)
            print(table(r))
            report["runs"][label] = {"n": len(ys), "contamination": c, "results": r}

    Xf = featurize(X)
    for label, c in [("full_if_default_contamination", CONTAMINATION),
                     ("full_if_true_contamination", true_rate)]:
        t = time.time()
        pred, scores, _ = run_isolation_forest(Xf, contamination=c)
        m = metrics(y, pred, scores)
        m["seconds"] = round(time.time() - t, 2)
        print(f"\n[{label}] n={len(y):,}  " + "  ".join(f"{k}={v}" for k, v in m.items()))
        report["runs"][label] = {"n": len(y), "contamination": c, "results": {"isolation_forest": m}}

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    md = [
        "# HDFS_v1 benchmark (Loghub)\n",
        f"- Blocks: {len(y):,} · anomalies: {int(y.sum()):,} ({true_rate:.2%}) · "
        f"event types: {X.shape[1]} · unique count vectors: {n_unique}",
        "- Features: log1p(event counts per block), standardized. Labels used only for scoring.",
        f"- Model settings: unchanged from `src/models.py` (IF 200 trees, LOF k=25, DBSCAN eps={DBSCAN_EPS}, min={DBSCAN_MIN}).\n",
    ]
    for label, run in report["runs"].items():
        md.append(f"## {label}  (n={run['n']:,}, contamination={run['contamination']:.4f})\n")
        md.append(table(run["results"]) + "\n")
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"\nWrote {OUT_MD}")


if __name__ == "__main__":
    main()
