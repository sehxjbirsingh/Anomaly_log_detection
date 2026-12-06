"""
main.py
-------
End-to-end pipeline for Detection of Anomalous Patterns in System Logs.

Steps:
  1. Load (or generate) synthetic system log data
  2. Engineer features (temporal, behavioral, categorical, frequency-based)
  3. Run three unsupervised models: Isolation Forest, LOF, DBSCAN
  4. Build a consensus/ensemble prediction
  5. Evaluate against held-out ground truth labels (only when the dataset has
     an `is_anomaly` column — a real deployment would not have these labels)
  6. Generate visualizations + a markdown summary report

Run from the command line:
    python main.py

Or use the LogSentinel web UI, which calls run_pipeline() for you:
    python app.py
"""

import json
import os
import sys
from datetime import datetime

import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))

from preprocessing import load_logs, engineer_features, build_feature_matrix
from models import run_all_models, CONTAMINATION, DEFAULT_MIN_VOTES, ENSEMBLE
from visualize import pca_2d, plot_pca_grid, plot_score_distributions, plot_model_comparison, plot_anomaly_types

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "system_logs.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
RESULTS_CSV = os.path.join(OUTPUT_DIR, "annotated_results.csv")
RUN_META = os.path.join(OUTPUT_DIR, "run_meta.json")

REQUIRED_COLUMNS = ["timestamp", "user", "service", "endpoint", "status_code",
                    "response_time_ms", "bytes_sent", "log_level", "failed_login_streak"]


def _noop(step, message):
    pass


def run_pipeline(data_path: str = DATA_PATH, contamination: float = CONTAMINATION,
                 min_votes: int = DEFAULT_MIN_VOTES, progress=None, verbose: bool = True) -> dict:
    """
    Runs the whole pipeline and writes everything to outputs/.

    progress(step_index, message) is called as each of the 5 steps starts,
    so a UI can show where the run is. Returns the run metadata dict.
    """
    progress = progress or _noop
    log = print if verbose else (lambda *a, **k: None)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Load
    progress(0, "Loading logs")
    if not os.path.exists(data_path):
        if os.path.abspath(data_path) != os.path.abspath(DATA_PATH):
            raise FileNotFoundError(f"Dataset not found: {data_path}")
        log("No dataset found — generating synthetic system logs...")
        from generate_logs import generate_dataset
        df_raw = generate_dataset()
        df_raw.to_csv(DATA_PATH, index=False)
        df_raw = load_logs(DATA_PATH)
    else:
        df_raw = load_logs(data_path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df_raw.columns]
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))
    log(f"Loaded {len(df_raw)} log entries.")

    # 2. Features
    progress(1, "Engineering features")
    log("Engineering features...")
    df = engineer_features(df_raw)
    feature_df, X_scaled, scaler, feature_names = build_feature_matrix(df)
    log(f"  -> {X_scaled.shape[1]} features, {X_scaled.shape[0]} rows")

    # 3. Models
    progress(2, "Running Isolation Forest, LOF and DBSCAN")
    log("Running unsupervised models (Isolation Forest, LOF, DBSCAN)...")
    results = run_all_models(X_scaled, contamination=contamination, min_votes=min_votes)
    consensus = results["consensus"]

    # 4. Evaluate (only possible when ground-truth labels exist)
    progress(3, "Combining models")
    has_labels = "is_anomaly" in df.columns
    eval_rows = []
    if has_labels:
        y_true = df["is_anomaly"].values
        log("\n--- Evaluation (ground truth available only for this demo) ---")
        for name in ["isolation_forest", "lof", "dbscan"]:
            y_pred = results[name]["pred"]
            p = precision_score(y_true, y_pred, zero_division=0)
            r = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            try:
                auc = roc_auc_score(y_true, results[name]["scores"])
            except ValueError:
                auc = float("nan")
            eval_rows.append((name, p, r, f1, auc))
            log(f"  {name:20s} precision={p:.3f}  recall={r:.3f}  f1={f1:.3f}  roc_auc={auc:.3f}")
        p = precision_score(y_true, consensus, zero_division=0)
        r = recall_score(y_true, consensus, zero_division=0)
        f1 = f1_score(y_true, consensus, zero_division=0)
        auc = roc_auc_score(y_true, results["ensemble_score"]) if min_votes == ENSEMBLE else float("nan")
        eval_rows.append(("consensus", p, r, f1, auc))
        log(f"  {'consensus':20s} precision={p:.3f}  recall={r:.3f}  f1={f1:.3f}  ({rule_label(min_votes)})")

    # 5. Outputs
    progress(4, "Writing charts and report")
    results_df = df.copy()
    results_df["if_pred"] = results["isolation_forest"]["pred"]
    results_df["if_score"] = results["isolation_forest"]["scores"]
    results_df["lof_pred"] = results["lof"]["pred"]
    results_df["lof_score"] = results["lof"]["scores"]
    results_df["dbscan_pred"] = results["dbscan"]["pred"]
    results_df["consensus_pred"] = consensus.values
    results_df["votes"] = results["votes"].values
    results_df["ensemble_score"] = results["ensemble_score"]
    results_df.to_csv(RESULTS_CSV, index=False)
    log(f"  Saved: {RESULTS_CSV}")

    if has_labels:
        log("\nGenerating visualizations...")
        coords, _ = pca_2d(X_scaled)
        plot_pca_grid(coords, df, results, out_path=os.path.join(OUTPUT_DIR, "pca_comparison.png"))
        plot_score_distributions(results, df, out_path=os.path.join(OUTPUT_DIR, "score_distributions.png"))
        plot_model_comparison(results, df, out_path=os.path.join(OUTPUT_DIR, "model_comparison.png"))
        if "anomaly_type" in df.columns:
            plot_anomaly_types(df, consensus, out_path=os.path.join(OUTPUT_DIR, "anomaly_types_caught.png"))
    else:
        # These charts compare against ground truth, so they can't be drawn
        # for unlabelled logs. Remove old ones so they aren't mistaken for this run.
        for name in ["pca_comparison.png", "score_distributions.png",
                     "model_comparison.png", "anomaly_types_caught.png"]:
            stale = os.path.join(OUTPUT_DIR, name)
            if os.path.exists(stale):
                os.remove(stale)

    top_anomalies = results_df[results_df["consensus_pred"] == 1].sort_values(
        "if_score", ascending=False
    ).head(15)
    write_report(eval_rows, top_anomalies, df, consensus, min_votes)

    meta = {
        "dataset": os.path.basename(data_path),
        "dataset_path": os.path.abspath(data_path),
        "rows": int(len(df)),
        "features": int(X_scaled.shape[1]),
        "contamination": float(contamination),
        "min_votes": int(min_votes),
        "rule": rule_label(min_votes),
        "dbscan_eps": float(results["dbscan"]["model"].eps_),
        "has_labels": bool(has_labels),
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "metrics": {
            name: {"precision": p, "recall": r, "f1": f1, "roc_auc": None if auc != auc else auc}
            for name, p, r, f1, auc in eval_rows
        },
    }
    with open(RUN_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    log(f"\nReport written to {os.path.join(OUTPUT_DIR, 'report.md')}")
    log("Pipeline complete.")
    return meta


def rule_label(min_votes):
    if min_votes == ENSEMBLE:
        return "score ensemble: max rank of Isolation Forest and k-NN distance"
    return f">={min_votes}/3 models vote"


def write_report(eval_rows, top_anomalies, df, consensus, min_votes=DEFAULT_MIN_VOTES):
    report_path = os.path.join(OUTPUT_DIR, "report.md")
    n_total = len(df)
    n_flagged = int(consensus.sum())
    has_labels = "is_anomaly" in df.columns

    lines = []
    lines.append("# Anomaly Detection Report — System Logs\n")
    lines.append(f"**Total log entries analyzed:** {n_total}")
    lines.append(f"**Entries flagged as anomalous (consensus, {rule_label(min_votes)}):** {n_flagged}")
    if has_labels:
        lines.append(f"**True injected anomalies (ground truth, evaluation only):** {int(df['is_anomaly'].sum())}\n")
    else:
        lines.append("")

    if eval_rows:
        lines.append("## Model Performance\n")
        lines.append("| Model | Precision | Recall | F1 | ROC-AUC |")
        lines.append("|---|---|---|---|---|")
        for name, p, r, f1, auc in eval_rows:
            auc_str = f"{auc:.3f}" if auc == auc else "—"
            lines.append(f"| {name} | {p:.3f} | {r:.3f} | {f1:.3f} | {auc_str} |")
        lines.append("")

    has_type = "anomaly_type" in top_anomalies.columns
    lines.append("## Top Flagged Anomalies\n")
    header = "| Timestamp | User | Service | Endpoint | Status | Resp Time (ms) | Failed Logins |"
    sep = "|---|---|---|---|---|---|---|"
    if has_type:
        header += " True Type |"
        sep += "---|"
    lines.append(header)
    lines.append(sep)
    for _, row in top_anomalies.iterrows():
        line = (
            f"| {row['timestamp']} | {row['user']} | {row['service']} | {row['endpoint']} | "
            f"{row['status_code']} | {row['response_time_ms']:.1f} | {row['failed_login_streak']} |"
        )
        if has_type:
            line += f" {row['anomaly_type']} |"
        lines.append(line)
    lines.append("")

    if has_labels:
        lines.append("## Visualizations\n")
        lines.append("- `pca_comparison.png` — 2D PCA projection showing predictions vs. ground truth")
        lines.append("- `score_distributions.png` — anomaly score histograms (normal vs. anomalous)")
        lines.append("- `model_comparison.png` — precision/recall/F1 bar chart across models")
        lines.append("- `anomaly_types_caught.png` — recall broken down by anomaly archetype\n")

    lines.append("## Notes\n")
    lines.append(
        "This project is fully unsupervised: no labels were used during feature "
        "engineering or model fitting. The `is_anomaly` ground-truth column exists "
        "only in the synthetic dataset to *evaluate* how well the unsupervised "
        "models recovered the injected anomalies — a real-world deployment would "
        "not have this column available."
    )

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    run_pipeline()


if __name__ == "__main__":
    main()
