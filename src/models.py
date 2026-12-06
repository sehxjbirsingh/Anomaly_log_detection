"""
models.py
---------
Three complementary unsupervised anomaly detection algorithms:

1. Isolation Forest   - tree-based; isolates anomalies via random partitioning.
                         Fast, scales well, good general-purpose baseline.
2. Local Outlier Factor (LOF) - density-based; flags points in low-density
                         regions relative to their neighbors. Good at local
                         anomalies that Isolation Forest can miss.
3. DBSCAN             - clustering-based; anomalies are points that don't
                         belong to any dense cluster (labeled -1).

Each model outputs a binary prediction (1 = anomaly, 0 = normal) and,
where available, a continuous anomaly score (higher = more anomalous).
An ensemble "consensus" score is also computed by combining votes across
all three models.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.cluster import DBSCAN

CONTAMINATION = 0.04  # expected anomaly rate (~4%), matches our synthetic data


def run_isolation_forest(X: np.ndarray, contamination: float = CONTAMINATION, random_state: int = 42):
    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    raw_pred = model.fit_predict(X)  # 1 = normal, -1 = anomaly
    pred = np.where(raw_pred == -1, 1, 0)
    # decision_function: higher = more normal, so we flip sign for an anomaly score
    scores = -model.decision_function(X)
    return pred, scores, model


def run_lof(X: np.ndarray, contamination: float = CONTAMINATION, n_neighbors: int = 25):
    model = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        contamination=contamination,
        n_jobs=-1,
    )
    raw_pred = model.fit_predict(X)  # 1 = normal, -1 = anomaly
    pred = np.where(raw_pred == -1, 1, 0)
    scores = -model.negative_outlier_factor_  # higher = more anomalous
    return pred, scores, model


def run_dbscan(X: np.ndarray, eps: float = 2.2, min_samples: int = 8):
    model = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    labels = model.fit_predict(X)  # -1 = noise/anomaly
    pred = np.where(labels == -1, 1, 0)
    # No native continuous score; use "1" for anomaly / "0" for normal as pseudo-score
    scores = pred.astype(float)
    return pred, scores, model


def build_consensus(pred_dict: dict, min_votes: int = 2) -> pd.Series:
    """
    Combines binary predictions from multiple models into a consensus vote.
    A point flagged by >=min_votes of 3 models (default 2) is treated as a
    high-confidence anomaly.
    """
    votes = pd.DataFrame(pred_dict).sum(axis=1)
    consensus = (votes >= min_votes).astype(int)
    return consensus, votes


def run_all_models(X: np.ndarray, contamination: float = CONTAMINATION, min_votes: int = 2) -> dict:
    if_pred, if_scores, if_model = run_isolation_forest(X, contamination=contamination)
    lof_pred, lof_scores, lof_model = run_lof(X, contamination=contamination)
    db_pred, db_scores, db_model = run_dbscan(X)

    consensus, votes = build_consensus({
        "isolation_forest": if_pred,
        "lof": lof_pred,
        "dbscan": db_pred,
    }, min_votes=min_votes)

    return {
        "isolation_forest": {"pred": if_pred, "scores": if_scores, "model": if_model},
        "lof": {"pred": lof_pred, "scores": lof_scores, "model": lof_model},
        "dbscan": {"pred": db_pred, "scores": db_scores, "model": db_model},
        "consensus": consensus,
        "votes": votes,
    }
