# HDFS_v1 benchmark (Loghub)

- Blocks: 575,061 · anomalies: 16,838 (2.93%) · event types: 29 · unique count vectors: 589
- Features: log1p(event counts per block), standardized. Labels used only for scoring.
- Model settings: unchanged from `src/models.py` (IF 200 trees, LOF k=25, DBSCAN eps=2.2, min=8).

## sample_default_contamination  (n=50,000, contamination=0.0400)

| Model | Flagged | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| isolation_forest | 1,993 | 0.490 | 0.667 | 0.565 | 0.964 |
| lof | 616 | 0.485 | 0.204 | 0.287 | 0.551 |
| dbscan | 64 | 0.828 | 0.036 | 0.069 | 0.518 |
| consensus | 285 | 0.747 | 0.145 | 0.244 | — |

## sample_true_contamination  (n=50,000, contamination=0.0293)

| Model | Flagged | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| isolation_forest | 1,088 | 0.810 | 0.602 | 0.690 | 0.964 |
| lof | 616 | 0.485 | 0.204 | 0.287 | 0.551 |
| dbscan | 64 | 0.828 | 0.036 | 0.069 | 0.518 |
| consensus | 215 | 0.763 | 0.112 | 0.195 | — |

## full_if_default_contamination  (n=575,061, contamination=0.0400)

| Model | Flagged | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| isolation_forest | 22,758 | 0.480 | 0.649 | 0.552 | 0.959 |

## full_if_true_contamination  (n=575,061, contamination=0.0293)

| Model | Flagged | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| isolation_forest | 12,218 | 0.805 | 0.584 | 0.677 | 0.959 |
