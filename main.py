"""
main.py
-------
End-to-end pipeline for Detection of Anomalous Patterns in System Logs.

Steps:
  1. Load (or generate) synthetic system log data
  2. Engineer features (temporal, behavioral, categorical, frequency-based)
  3. Run three unsupervised models: Isolation Forest, LOF, DBSCAN
  4. Build a consensus/ensemble prediction
  5. Evaluate against held-out ground truth labels (for demo purposes only —
     a real deployment would not have these labels)
  6. Generate visualizations + a markdown summary report

Run:
    python3 main.py
"""

import os
import sys
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "data"))

from preprocessing import load_logs, engineer_features, build_feature_matrix
from models import run_all_models
from visualize import pca_2d, plot_pca_grid, plot_score_distributions, plot_model_comparison, plot_anomaly_types

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "data", "system_logs.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(DATA_PATH):
        print("No dataset found — generating synthetic system logs...")
        from generate_logs import generate_dataset
        df_raw = generate_dataset()
        df_raw.to_csv(DATA_PATH, index=False)
    else:
        df_raw = load_logs(DATA_PATH)

    print(f"Loaded {len(df_raw)} log entries.")

    print("Engineering features...")
    df = engineer_features(df_raw)
    feature_df, X_scaled, scaler, feature_names = build_feature_matrix(df)
    print(f"  -> {X_scaled.shape[1]} features, {X_scaled.shape[0]} rows")

    print("Running unsupervised models (Isolation Forest, LOF, DBSCAN)...")
    results = run_all_models(X_scaled)

    y_true = df["is_anomaly"].values
    print("\n--- Evaluation (ground truth available only for this demo) ---")
    eval_rows = []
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
        print(f"  {name:20s} precision={p:.3f}  recall={r:.3f}  f1={f1:.3f}  roc_auc={auc:.3f}")

    consensus = results["consensus"]
    p = precision_score(y_true, consensus, zero_division=0)
    r = recall_score(y_true, consensus, zero_division=0)
    f1 = f1_score(y_true, consensus, zero_division=0)
    eval_rows.append(("consensus", p, r, f1, float("nan")))
    print(f"  {'consensus (>=2 votes)':20s} precision={p:.3f}  recall={r:.3f}  f1={f1:.3f}")

    print("\nGenerating visualizations...")
    coords, pca_model = pca_2d(X_scaled)
    pca_path = plot_pca_grid(coords, df, results)
    dist_path = plot_score_distributions(results, df)
    comp_path, comp_df = plot_model_comparison(results, df)
    types_path = plot_anomaly_types(df, consensus)
    print(f"  Saved: {pca_path}\n  Saved: {dist_path}\n  Saved: {comp_path}\n  Saved: {types_path}")

    # Save annotated results CSV
    results_df = df.copy()
    results_df["if_pred"] = results["isolation_forest"]["pred"]
    results_df["if_score"] = results["isolation_forest"]["scores"]
    results_df["lof_pred"] = results["lof"]["pred"]
    results_df["lof_score"] = results["lof"]["scores"]
    results_df["dbscan_pred"] = results["dbscan"]["pred"]
    results_df["consensus_pred"] = consensus
    results_df["votes"] = results["votes"]
    results_csv_path = os.path.join(OUTPUT_DIR, "annotated_results.csv")
    results_df.to_csv(results_csv_path, index=False)
    print(f"  Saved: {results_csv_path}")

    # Top anomalies by consensus vote + IF score
    top_anomalies = results_df[results_df["consensus_pred"] == 1].sort_values(
        "if_score", ascending=False
    ).head(15)

    write_report(eval_rows, comp_df, top_anomalies, df, consensus)
    print(f"\nReport written to {os.path.join(OUTPUT_DIR, 'report.md')}")
    print("\nPipeline complete.")


def write_report(eval_rows, comp_df, top_anomalies, df, consensus):
    report_path = os.path.join(OUTPUT_DIR, "report.md")
    n_total = len(df)
    n_flagged = int(consensus.sum())
    n_true_anom = int(df["is_anomaly"].sum())

    lines = []
    lines.append("# Anomaly Detection Report — System Logs\n")
    lines.append(f"**Total log entries analyzed:** {n_total}")
    lines.append(f"**Entries flagged as anomalous (consensus, >=2/3 models):** {n_flagged}")
    lines.append(f"**True injected anomalies (ground truth, evaluation only):** {n_true_anom}\n")

    lines.append("## Model Performance\n")
    lines.append("| Model | Precision | Recall | F1 | ROC-AUC |")
    lines.append("|---|---|---|---|---|")
    for name, p, r, f1, auc in eval_rows:
        auc_str = f"{auc:.3f}" if auc == auc else "—"
        lines.append(f"| {name} | {p:.3f} | {r:.3f} | {f1:.3f} | {auc_str} |")
    lines.append("")

    lines.append("## Top Flagged Anomalies\n")
    lines.append("| Timestamp | User | Service | Endpoint | Status | Resp Time (ms) | Failed Logins | True Type |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for _, row in top_anomalies.iterrows():
        lines.append(
            f"| {row['timestamp']} | {row['user']} | {row['service']} | {row['endpoint']} | "
            f"{row['status_code']} | {row['response_time_ms']:.1f} | {row['failed_login_streak']} | "
            f"{row['anomaly_type']} |"
        )
    lines.append("")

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

    with open(report_path, "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
