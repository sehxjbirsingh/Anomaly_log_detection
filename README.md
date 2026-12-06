# Detection of Anomalous Patterns in System Logs
### An Unsupervised Learning Project

This project detects anomalous behavior in system logs (auth events, API calls,
DB/cache/service traffic) **without using any labeled data** — a realistic
setting, since real-world logs almost never come pre-labeled as "normal" or
"attack/failure."

It combines three unsupervised algorithms, compares them, and produces a
consensus verdict plus a full visual + written report.

---

## Why unsupervised learning?

In production, you rarely know in advance what an anomaly will look like —
new attack patterns, new failure modes, and rare misconfigurations don't come
with training labels. Unsupervised anomaly detection learns the *shape of
normal behavior* and flags whatever doesn't fit, which generalizes to anomaly
types never seen before.

## Project structure

```
anomaly_log_detection/
├── data/
│   ├── generate_logs.py     # synthetic system log generator (with injected anomalies)
│   └── system_logs.csv      # generated dataset (5,000 rows)
├── src/
│   ├── preprocessing.py     # feature engineering (temporal, behavioral, categorical, frequency)
│   ├── models.py            # Isolation Forest, LOF, DBSCAN + consensus voting
│   └── visualize.py         # PCA plots, score distributions, comparison charts
├── outputs/
│   ├── pca_comparison.png
│   ├── score_distributions.png
│   ├── model_comparison.png
│   ├── anomaly_types_caught.png
│   ├── annotated_results.csv
│   └── report.md
├── web/                     # LogSentinel web UI (index.html, styles.css, app.js)
├── benchmarks/
│   └── hdfs_benchmark.py    # evaluation on the real, labelled HDFS_v1 logs (Loghub)
├── main.py                  # runs the full pipeline end-to-end (run_pipeline())
├── app.py                   # local web server for the LogSentinel UI
├── requirements.txt
└── README.md
```

## How it works

**1. Data.** Since no real dataset was provided, `generate_logs.py` builds a
realistic synthetic system log stream: 5,000 entries across 6 services, 30
users, with ~4% of entries deliberately injected as anomalies — brute-force
logins, latency spikes, error bursts, off-hours access, and resource
exhaustion events. A `is_anomaly` ground-truth column is kept *only* for
evaluating the models afterward; it is never used as a training feature. **To
use your own logs**, just replace `data/system_logs.csv` with a CSV that has
the same columns (or adjust `preprocessing.py` to match your schema).

**2. Feature engineering** (`src/preprocessing.py`). Raw logs are turned into
a numeric feature matrix: hour-of-day, off-hours flag, weekend flag, response
time, bytes transferred, failed-login streaks, one-hot encoded service/log
level/status class, and a rolling per-user request-frequency feature (to
surface burst/brute-force behavior). Everything is standardized before
modeling.

**3. Modeling** (`src/models.py`). Three complementary unsupervised
algorithms:

| Model | Type | Good at |
|---|---|---|
| **Isolation Forest** | Tree-based | Global outliers (extreme values), fast, scales well |
| **Local Outlier Factor (LOF)** | Density-based | Rare patterns among otherwise-normal neighbourhoods |
| **DBSCAN** | Clustering-based | Points that don't belong to any dense cluster; scored by k-NN distance |

Real log features are often heavily duplicated (HDFS_v1's 575k blocks are only
589 distinct vectors), which breaks neighbour-based models. So LOF scores each
*unique* row once, DBSCAN runs on unique rows weighted by how often they occur
(same result, tiny memory), and DBSCAN's `eps` is chosen automatically from the
data instead of being hard-coded. On data without duplicates these are exactly
the plain algorithms.

The default flag rule is a **score ensemble**: each event's Isolation Forest
score and k-NN distance are turned into percentile ranks, the higher of the two
is its ensemble score, and the top `contamination` share is flagged. On both
the synthetic data and HDFS_v1 this beat every single model and the majority
vote. The vote rules (any / 2 of 3 / all 3 models) are still available.

**4. Evaluation & visualization** (`src/visualize.py`, `main.py`). Since this
demo dataset happens to have ground truth, we report precision/recall/F1/ROC-AUC
per model purely to validate the approach — and generate a 2×2 PCA plot
comparing each model's flags against ground truth, score histograms, a
performance bar chart, and a per-anomaly-type recall breakdown.

## Results

**Synthetic dataset (5,000 log lines, 4% injected anomalies)**

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Isolation Forest | 0.775 | 0.775 | 0.775 | 0.986 |
| Local Outlier Factor | 0.075 | 0.075 | 0.075 | 0.479 |
| DBSCAN (auto eps) | 0.861 | 0.495 | 0.629 | 0.995 |
| **Ensemble (default)** | **0.824** | **0.820** | **0.822** | 0.993 |
| 2-of-3 vote (previous default) | 0.525 | 0.695 | 0.598 | — |

**Real logs: HDFS_v1 from Loghub (575,061 blocks, 2.93% real failures)**, all
blocks, default 4% setting (`benchmarks/hdfs_benchmark.py`):

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Isolation Forest | 0.480 | 0.649 | 0.552 | 0.959 |
| Local Outlier Factor | 0.997 | 0.379 | 0.549 | 0.522 |
| DBSCAN (auto eps) | 0.691 | 0.034 | 0.065 | 0.461 |
| 2-of-3 vote | 0.974 | 0.400 | 0.567 | — |
| **Ensemble (default)** | **0.902** | **0.613** | **0.730** | 0.945 |

Before the duplicate-aware changes, the 2-of-3 vote scored F1 0.244 on a
50k-block HDFS sample (now 0.673) and LOF scored 0.287 (now 0.706). Full
tables are in `outputs/hdfs_benchmark.md`.

What this shows:
- **Isolation Forest ranks well everywhere** (ROC-AUC ~0.96–0.99); its F1 mostly
  depends on how close the expected anomaly rate is to the real one.
- **k-NN distance complements it**: it catches points far from any dense
  region that the forest ranks lower, so taking the better of the two ranks
  improves both precision and recall.
- **LOF is data-dependent**: useless on the synthetic data (anomalies there
  are global, not local, outliers) but very precise on HDFS once duplicates
  are handled. That is why it votes but is not part of the ensemble.
- **DBSCAN's flags stay weak on HDFS**, because rare failure patterns repeat
  often enough to form their own small dense clusters.

See `outputs/report.md` for the full written report and `outputs/*.png` for
all charts.

## Running it yourself

```bash
pip install -r requirements.txt
python3 main.py
```

This will (re)generate the dataset if missing, run the full pipeline, and
write all outputs to `outputs/`. Runtime is a few seconds on 5,000 rows.

To reproduce the HDFS results, download `HDFS_v1.zip` (187 MB) from
[Loghub on Zenodo](https://zenodo.org/records/8196385), extract its
`preprocessed/` folder to `data/hdfs/preprocessed/`, then run:

```bash
python benchmarks/hdfs_benchmark.py
```

It takes about two minutes and writes `outputs/hdfs_benchmark.{md,json}`.

## Web UI — LogSentinel

```bash
python app.py
```

This opens http://127.0.0.1:8000 in your browser (use `--port 8080` to change
the port, `--no-browser` to skip opening a tab). It needs nothing beyond
`requirements.txt`; the server uses Python's built-in `http.server`.

- **Overview** — entries analyzed, flagged count, precision/recall/F1 per model
  (switch between Consensus, Isolation Forest, LOF and DBSCAN), flags per day
  and per service, a searchable table of flagged events, CSV export, and the
  charts from the last run.
- **Investigate** — one flagged event: each model's verdict and score, how its
  values compare with normal traffic, the raw log line, the user's nearby
  requests, and buttons to confirm or dismiss it. Verdicts and notes are saved
  to `outputs/verdicts.json` and survive re-runs.
- **Run pipeline** — upload a CSV (saved to `data/uploads/`), check that the
  required columns are present, set the expected anomaly rate and the flag rule
  (score ensemble, or 1, 2 or 3 of 3 models), and run. Logs without an `is_anomaly` column work
  too; the UI then hides the ground-truth metrics.
- **Themes** — pick Graphite amber, Midnight SOC, Carbon violet, Terminal green
  or Nord frost from the sidebar. Your choice is remembered in the browser.

## Ideas to extend this project

- Swap in a real log dataset (e.g. Apache/Nginx access logs, or the HDFS/BGL
  log anomaly benchmark datasets) — just adjust `preprocessing.py`'s column
  mapping.
- Add an Autoencoder (Keras/PyTorch) as a fourth model for comparison.
- Add log-message text features via TF-IDF or log-template mining (e.g.
  Drain3) for richer semantic anomaly detection.
- Turn `main.py` into a streaming pipeline that scores logs in real time.
- Tune `contamination`/`eps`/`min_samples` for your own traffic patterns.
