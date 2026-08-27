"""
visualize.py
------------
Generates diagnostic plots:
  1. PCA 2D projection colored by each model's predictions vs ground truth
  2. Anomaly score distributions
  3. Confusion-matrix-style bar comparison across models
  4. Anomaly type breakdown for correctly-flagged points

All plots are saved as PNG files into outputs/.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

sns.set_theme(style="whitegrid", palette="deep")
OUT_DIR = "outputs"


def pca_2d(X: np.ndarray):
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    return coords, pca


def plot_pca_grid(coords, df, results, out_path=f"{OUT_DIR}/pca_comparison.png"):
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    panels = [
        ("Ground Truth (for reference only)", df["is_anomaly"].values),
        ("Isolation Forest", results["isolation_forest"]["pred"]),
        ("Local Outlier Factor", results["lof"]["pred"]),
        ("DBSCAN", results["dbscan"]["pred"]),
    ]

    for ax, (title, labels) in zip(axes.flat, panels):
        normal_mask = labels == 0
        anomaly_mask = labels == 1
        ax.scatter(coords[normal_mask, 0], coords[normal_mask, 1],
                   s=10, alpha=0.4, label="Normal", color="#4C72B0")
        ax.scatter(coords[anomaly_mask, 0], coords[anomaly_mask, 1],
                   s=28, alpha=0.85, label="Anomaly", color="#C44E52", marker="x")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("PCA Component 1")
        ax.set_ylabel("PCA Component 2")
        ax.legend(loc="upper right", fontsize=9)

    plt.suptitle("System Log Anomaly Detection — PCA Projection", fontsize=16, fontweight="bold", y=1.0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


def plot_score_distributions(results, df, out_path=f"{OUT_DIR}/score_distributions.png"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for name, key in [("Isolation Forest", "isolation_forest"), ("Local Outlier Factor", "lof")]:
        ax = axes[0] if key == "isolation_forest" else axes[1]
        scores = results[key]["scores"]
        normal_scores = scores[df["is_anomaly"].values == 0]
        anomaly_scores = scores[df["is_anomaly"].values == 1]
        ax.hist(normal_scores, bins=40, alpha=0.6, label="True Normal", color="#4C72B0")
        ax.hist(anomaly_scores, bins=40, alpha=0.7, label="True Anomaly", color="#C44E52")
        ax.set_title(f"{name} — Anomaly Score Distribution", fontsize=12, fontweight="bold")
        ax.set_xlabel("Anomaly Score")
        ax.set_ylabel("Count")
        ax.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


def plot_model_comparison(results, df, out_path=f"{OUT_DIR}/model_comparison.png"):
    from sklearn.metrics import precision_score, recall_score, f1_score

    y_true = df["is_anomaly"].values
    rows = []
    for name in ["isolation_forest", "lof", "dbscan"]:
        y_pred = results[name]["pred"]
        rows.append({
            "model": name.replace("_", " ").title(),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
        })
    rows.append({
        "model": "Consensus (>=2 votes)",
        "precision": precision_score(y_true, results["consensus"], zero_division=0),
        "recall": recall_score(y_true, results["consensus"], zero_division=0),
        "f1": f1_score(y_true, results["consensus"], zero_division=0),
    })
    comp_df = pd.DataFrame(rows).set_index("model")

    ax = comp_df.plot(kind="bar", figsize=(10, 6), color=["#4C72B0", "#DD8452", "#55A868"])
    ax.set_title("Model Performance Comparison (vs. ground truth, for evaluation only)",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_xticklabels(comp_df.index, rotation=20, ha="right")
    ax.legend(title="Metric")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path, comp_df


def plot_anomaly_types(df, consensus, out_path=f"{OUT_DIR}/anomaly_types_caught.png"):
    caught = df.loc[(df["is_anomaly"] == 1) & (consensus == 1), "anomaly_type"]
    missed = df.loc[(df["is_anomaly"] == 1) & (consensus == 0), "anomaly_type"]

    caught_counts = caught.value_counts()
    missed_counts = missed.value_counts()
    all_types = sorted(set(caught_counts.index) | set(missed_counts.index))

    caught_vals = [caught_counts.get(t, 0) for t in all_types]
    missed_vals = [missed_counts.get(t, 0) for t in all_types]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(all_types))
    width = 0.35
    ax.bar(x - width/2, caught_vals, width, label="Caught by consensus", color="#55A868")
    ax.bar(x + width/2, missed_vals, width, label="Missed by consensus", color="#C44E52")
    ax.set_xticks(x)
    ax.set_xticklabels(all_types, rotation=20, ha="right")
    ax.set_ylabel("Count")
    ax.set_title("Anomaly Detection Recall by Anomaly Type", fontsize=13, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path
