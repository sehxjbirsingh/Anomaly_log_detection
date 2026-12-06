# HDFS_v1 benchmark (Loghub)

- Blocks: 575,061 · anomalies: 16,838 (2.93%) · event types: 29 · unique count vectors: 589
- Features: log1p(event counts per block), standardized. Labels used only for scoring.
- Models: `src/models.py` as shipped (IF 200 trees; LOF k=25 on unique rows; DBSCAN min 8 with automatic eps, scored by k-NN distance; ensemble = max rank of IF and k-NN distance).

## full_default_contamination  (n=575,061, contamination=0.0400, 54.1s)

| Model | Flagged | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| isolation_forest | 22,758 | 0.480 | 0.649 | 0.552 | 0.959 |
| lof | 6,406 | 0.997 | 0.379 | 0.549 | 0.522 |
| dbscan | 829 | 0.691 | 0.034 | 0.065 | 0.461 |
| vote_2_of_3 | 6,912 | 0.974 | 0.400 | 0.567 | - |
| ensemble | 11,446 | 0.902 | 0.613 | 0.730 | 0.945 |

## full_true_contamination  (n=575,061, contamination=0.0293, 55.3s)

| Model | Flagged | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| isolation_forest | 12,218 | 0.805 | 0.584 | 0.677 | 0.959 |
| lof | 6,406 | 0.997 | 0.379 | 0.549 | 0.522 |
| dbscan | 829 | 0.691 | 0.034 | 0.065 | 0.461 |
| vote_2_of_3 | 6,689 | 0.990 | 0.393 | 0.563 | - |
| ensemble | 11,446 | 0.902 | 0.613 | 0.730 | 0.945 |

## sample50k_default_contamination  (n=50,000, contamination=0.0400, 5.3s)

| Model | Flagged | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| isolation_forest | 1,993 | 0.490 | 0.667 | 0.565 | 0.964 |
| lof | 809 | 0.991 | 0.548 | 0.706 | 0.633 |
| dbscan | 387 | 0.496 | 0.131 | 0.207 | 0.580 |
| vote_2_of_3 | 841 | 0.923 | 0.530 | 0.673 | - |
| ensemble | 1,695 | 0.698 | 0.808 | 0.749 | 0.988 |

## sample50k_true_contamination  (n=50,000, contamination=0.0293, 5.4s)

| Model | Flagged | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| isolation_forest | 1,088 | 0.810 | 0.602 | 0.690 | 0.964 |
| lof | 809 | 0.991 | 0.548 | 0.706 | 0.633 |
| dbscan | 387 | 0.496 | 0.131 | 0.207 | 0.580 |
| vote_2_of_3 | 770 | 0.943 | 0.496 | 0.650 | - |
| ensemble | 1,390 | 0.738 | 0.701 | 0.719 | 0.988 |
