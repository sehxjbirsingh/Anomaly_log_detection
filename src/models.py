"""
models.py
---------
Three complementary unsupervised anomaly detection algorithms, plus a
score-level ensemble:

1. Isolation Forest   - tree-based; isolates anomalies via random partitioning.
                         Fast, scales well, good general-purpose baseline.
2. Local Outlier Factor (LOF) - density-based; flags points in low-density
                         regions relative to their neighbors.
3. DBSCAN             - clustering-based; anomalies are points that don't
                         belong to any dense cluster (labeled -1). Its
                         continuous score is the distance to the k-th nearest
                         neighbour (how far a point is from any dense region).

Robustness for real logs
~~~~~~~~~~~~~~~~~~~~~~~~
Real log features are often heavily duplicated: in Loghub's HDFS_v1, 575k
blocks collapse to only 589 distinct event-count vectors. That breaks
neighbour-based models:
  * LOF sees 25 identical neighbours at distance 0 and its scores degenerate.
  * DBSCAN on every row needs O(n^2) memory.
  * A fixed DBSCAN eps only fits the dataset it was tuned on.
So LOF runs on the unique rows (each pattern scored once, then mapped back),
DBSCAN runs on unique rows weighted by how often they occur (identical result,
tiny memory), and eps is picked automatically from the data. On data with no
duplicates these give exactly the plain algorithms.

Ensemble
~~~~~~~~
Each model's score is turned into a percentile rank, and the ensemble score is
the max of the Isolation Forest and k-NN distance ranks: an event is suspicious
if *either* a global-outlier view (IF) or a distance-from-dense-regions view
(k-NN) ranks it near the top. The top `contamination` share is flagged.
Benchmarked on the synthetic data and on HDFS_v1 (benchmarks/hdfs_benchmark.py),
this beat both Isolation Forest alone and the majority vote on every dataset.
LOF is left out of the ensemble because on data without duplicates its top
ranks were mostly false positives; it still votes in the vote rules.

Each model outputs a binary prediction (1 = anomaly, 0 = normal) and a
continuous anomaly score (higher = more anomalous).
"""

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

CONTAMINATION = 0.04  # expected anomaly rate (~4%), matches our synthetic data
ENSEMBLE = 0          # min_votes value meaning "use the score ensemble"
DEFAULT_MIN_VOTES = ENSEMBLE
KNN_K = 25            # neighbours for the k-NN distance score
DBSCAN_MIN_SAMPLES = 8


def _dedup(X: np.ndarray):
    """Unique rows, the index mapping each row to its unique row, and counts."""
    uniq, inverse, counts = np.unique(X, axis=0, return_inverse=True, return_counts=True)
    return uniq, inverse.ravel(), counts


def _top_share(scores: np.ndarray, share: float) -> np.ndarray:
    """Flag the top `share` of scores. Ties at the threshold are not flagged,
    unless that would flag nothing."""
    thr = np.quantile(scores, 1 - share)
    pred = scores > thr
    if not pred.any():
        pred = scores >= thr
    return pred.astype(int)


def knn_distance(X: np.ndarray, k: int = KNN_K) -> np.ndarray:
    """
    Distance from each row to its k-th nearest *other* row, counting duplicate
    rows individually. Computed on unique rows, so it is fast and memory-safe
    even when the data is massively duplicated.
    """
    uniq, inverse, counts = _dedup(X)
    if len(uniq) == 1:
        return np.zeros(len(X))
    n_nb = min(len(uniq), k + 1)
    dist, idx = NearestNeighbors(n_neighbors=n_nb).fit(uniq).kneighbors(uniq)
    # cumulative number of other rows reached at each neighbour (self excluded)
    reached = np.cumsum(counts[idx], axis=1) - 1
    pos = np.minimum((reached < k).sum(axis=1), n_nb - 1)
    return dist[np.arange(len(uniq)), pos][inverse]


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
    """LOF on unique rows; every row gets its pattern's outlier factor."""
    uniq, inverse, _ = _dedup(X)
    if len(uniq) < 3:
        return np.zeros(len(X), dtype=int), np.ones(len(X)), None
    model = LocalOutlierFactor(n_neighbors=min(n_neighbors, len(uniq) - 1))
    model.fit(uniq)
    scores = (-model.negative_outlier_factor_)[inverse]  # higher = more anomalous
    pred = _top_share(scores, contamination)
    return pred, scores, model


def auto_eps(X: np.ndarray, contamination: float = CONTAMINATION,
             min_samples: int = DBSCAN_MIN_SAMPLES) -> float:
    """
    Pick DBSCAN's eps from the data: the (1 - contamination) quantile of each
    row's distance to its min_samples-th neighbour. Roughly, the densest
    (1 - contamination) share of rows become core points.
    """
    kd = knn_distance(X, k=min_samples)
    return float(max(np.quantile(kd, 1 - contamination), 1e-6))


def run_dbscan(X: np.ndarray, eps="auto", min_samples: int = DBSCAN_MIN_SAMPLES,
               contamination: float = CONTAMINATION):
    uniq, inverse, counts = _dedup(X)
    if eps == "auto":
        eps = auto_eps(X, contamination, min_samples)
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(uniq, sample_weight=counts)[inverse]  # -1 = noise/anomaly
    pred = np.where(labels == -1, 1, 0)
    # Continuous score: distance to the k-th nearest neighbour.
    scores = knn_distance(X, k=KNN_K)
    model.eps_ = eps
    return pred, scores, model


def rank_pct(scores: np.ndarray) -> np.ndarray:
    return rankdata(scores) / len(scores)


def build_ensemble(score_dict: dict, contamination: float = CONTAMINATION):
    """Max of percentile ranks across the given models; flag the top share."""
    score = np.max([rank_pct(s) for s in score_dict.values()], axis=0)
    return pd.Series(_top_share(score, contamination)), score


def build_consensus(pred_dict: dict, min_votes: int = 2):
    """
    Combines binary predictions from multiple models into a vote count.
    A point flagged by >=min_votes of 3 models is treated as anomalous.
    """
    votes = pd.DataFrame(pred_dict).sum(axis=1)
    consensus = (votes >= min_votes).astype(int)
    return consensus, votes


def run_all_models(X: np.ndarray, contamination: float = CONTAMINATION,
                   min_votes: int = DEFAULT_MIN_VOTES) -> dict:
    """
    min_votes = 0 (ENSEMBLE) flags by the score ensemble (default);
    1, 2 or 3 flags by how many models vote for an event.
    """
    if_pred, if_scores, if_model = run_isolation_forest(X, contamination=contamination)
    lof_pred, lof_scores, lof_model = run_lof(X, contamination=contamination)
    db_pred, db_scores, db_model = run_dbscan(X, contamination=contamination)

    vote_flags, votes = build_consensus({
        "isolation_forest": if_pred,
        "lof": lof_pred,
        "dbscan": db_pred,
    }, min_votes=max(min_votes, 1))
    ens_flags, ens_score = build_ensemble(
        {"isolation_forest": if_scores, "knn_distance": db_scores}, contamination
    )
    consensus = ens_flags if min_votes == ENSEMBLE else vote_flags

    return {
        "isolation_forest": {"pred": if_pred, "scores": if_scores, "model": if_model},
        "lof": {"pred": lof_pred, "scores": lof_scores, "model": lof_model},
        "dbscan": {"pred": db_pred, "scores": db_scores, "model": db_model},
        "consensus": consensus,
        "ensemble_score": ens_score,
        "votes": votes,
    }
