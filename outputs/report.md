# Anomaly Detection Report — System Logs

**Total log entries analyzed:** 5000
**Entries flagged as anomalous (consensus, score ensemble: max rank of Isolation Forest and k-NN distance):** 199
**True injected anomalies (ground truth, evaluation only):** 200

## Model Performance

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| isolation_forest | 0.775 | 0.775 | 0.775 | 0.986 |
| lof | 0.075 | 0.075 | 0.075 | 0.479 |
| dbscan | 0.861 | 0.495 | 0.629 | 0.995 |
| consensus | 0.824 | 0.820 | 0.822 | 0.993 |

## Top Flagged Anomalies

| Timestamp | User | Service | Endpoint | Status | Resp Time (ms) | Failed Logins | True Type |
|---|---|---|---|---|---|---|---|
| 2026-08-09 05:38:54 | user_20 | cache-service | /checkout | 500 | 7519.7 | 0 | resource_exhaustion |
| 2026-08-02 14:29:51 | user_20 | cache-service | /upload | 503 | 4247.6 | 0 | resource_exhaustion |
| 2026-08-16 00:43:56 | user_15 | auth-service | /login | 401 | 63.7 | 19 | bruteforce_login |
| 2026-08-09 22:48:15 | user_26 | cache-service | /orders | 502 | 5150.5 | 0 | resource_exhaustion |
| 2026-08-16 22:59:39 | user_2 | db-service | /upload | 503 | 4472.4 | 0 | resource_exhaustion |
| 2026-08-08 07:01:45 | user_10 | cache-service | /health | 502 | 6220.2 | 0 | resource_exhaustion |
| 2026-08-08 15:42:11 | user_11 | db-service | /orders | 500 | 6596.4 | 0 | resource_exhaustion |
| 2026-08-18 14:44:38 | user_15 | db-service | /logout | 502 | 6979.0 | 0 | resource_exhaustion |
| 2026-08-05 11:18:06 | user_4 | cache-service | /login | 502 | 6907.5 | 0 | resource_exhaustion |
| 2026-08-17 04:40:36 | user_29 | cache-service | /settings | 503 | 2847.8 | 0 | latency_spike |
| 2026-08-10 18:49:17 | user_16 | db-service | /settings | 503 | 5371.3 | 0 | resource_exhaustion |
| 2026-08-20 15:21:08 | user_18 | cache-service | /login | 503 | 6869.2 | 0 | resource_exhaustion |
| 2026-08-02 14:16:43 | user_27 | cache-service | /login | 500 | 6181.5 | 0 | resource_exhaustion |
| 2026-08-03 11:29:00 | user_29 | db-service | /report | 500 | 5782.5 | 0 | resource_exhaustion |
| 2026-08-01 16:21:04 | user_14 | cache-service | /report | 500 | 4189.3 | 0 | resource_exhaustion |

## Visualizations

- `pca_comparison.png` — 2D PCA projection showing predictions vs. ground truth
- `score_distributions.png` — anomaly score histograms (normal vs. anomalous)
- `model_comparison.png` — precision/recall/F1 bar chart across models
- `anomaly_types_caught.png` — recall broken down by anomaly archetype

## Notes

This project is fully unsupervised: no labels were used during feature engineering or model fitting. The `is_anomaly` ground-truth column exists only in the synthetic dataset to *evaluate* how well the unsupervised models recovered the injected anomalies — a real-world deployment would not have this column available.