"""
generate_logs.py
-----------------
Generates a synthetic system log dataset that mimics real server/application
logs (auth events, API calls, DB queries, system resource events).

Normal logs follow predictable statistical patterns. A small fraction of
"anomalous" logs are injected: brute-force login attempts, unusually long
response times, error spikes, off-hours activity, and resource exhaustion
events. These anomalies are NOT labeled in the feature set used for training
(unsupervised setting) but the ground-truth label is kept aside in a
`is_anomaly` column purely for later evaluation of the unsupervised models.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

USERS = [f"user_{i}" for i in range(1, 31)]
SERVICES = ["auth-service", "api-gateway", "payment-service",
            "db-service", "cache-service", "notification-service"]
ENDPOINTS = ["/login", "/logout", "/checkout", "/profile", "/search",
             "/upload", "/report", "/health", "/orders", "/settings"]
STATUS_CODES_NORMAL = [200, 200, 200, 200, 201, 204, 301, 304]
STATUS_CODES_ERROR = [400, 401, 403, 404, 429, 500, 502, 503]
LOG_LEVELS = ["INFO", "INFO", "INFO", "DEBUG", "WARN"]

N_NORMAL = 4800
N_ANOMALOUS = 200  # ~4% anomaly rate, realistic for log anomaly detection
START_TIME = datetime(2026, 8, 1, 0, 0, 0)


def random_normal_timestamp():
    """Normal traffic clusters around business hours (9am-9pm) with some spread."""
    day_offset = random.randint(0, 20)
    hour = int(np.clip(np.random.normal(loc=14, scale=4), 0, 23))
    minute = random.randint(0, 59)
    second = random.randint(0, 59)
    return START_TIME + timedelta(days=day_offset, hours=hour, minutes=minute, seconds=second)


def random_offhours_timestamp():
    """Anomalous off-hours traffic: 1am - 5am."""
    day_offset = random.randint(0, 20)
    hour = random.randint(1, 5)
    minute = random.randint(0, 59)
    second = random.randint(0, 59)
    return START_TIME + timedelta(days=day_offset, hours=hour, minutes=minute, seconds=second)


def make_normal_log():
    ts = random_normal_timestamp()
    user = random.choice(USERS)
    service = random.choice(SERVICES)
    endpoint = random.choice(ENDPOINTS)
    status = random.choice(STATUS_CODES_NORMAL)
    response_time_ms = max(1, np.random.normal(loc=120, scale=40))
    bytes_sent = max(50, int(np.random.normal(loc=2000, scale=600)))
    level = random.choice(LOG_LEVELS)
    failed_login_streak = 0
    return {
        "timestamp": ts, "user": user, "service": service, "endpoint": endpoint,
        "status_code": status, "response_time_ms": round(response_time_ms, 2),
        "bytes_sent": bytes_sent, "log_level": level,
        "failed_login_streak": failed_login_streak, "is_anomaly": 0,
        "anomaly_type": "none"
    }


def make_anomalous_log():
    """Randomly pick one of several anomaly archetypes."""
    kind = random.choice(["bruteforce", "latency_spike", "error_spike",
                           "offhours", "resource_exhaustion"])

    if kind == "bruteforce":
        ts = random_normal_timestamp()
        return {
            "timestamp": ts, "user": random.choice(USERS), "service": "auth-service",
            "endpoint": "/login", "status_code": 401,
            "response_time_ms": round(max(1, np.random.normal(60, 15)), 2),
            "bytes_sent": random.randint(50, 200), "log_level": "WARN",
            "failed_login_streak": random.randint(6, 25), "is_anomaly": 1,
            "anomaly_type": "bruteforce_login"
        }

    if kind == "latency_spike":
        ts = random_normal_timestamp()
        return {
            "timestamp": ts, "user": random.choice(USERS), "service": random.choice(SERVICES),
            "endpoint": random.choice(ENDPOINTS), "status_code": random.choice([200, 500, 503]),
            "response_time_ms": round(np.random.normal(3500, 800), 2),
            "bytes_sent": int(np.random.normal(2000, 600)), "log_level": "WARN",
            "failed_login_streak": 0, "is_anomaly": 1, "anomaly_type": "latency_spike"
        }

    if kind == "error_spike":
        ts = random_normal_timestamp()
        return {
            "timestamp": ts, "user": random.choice(USERS), "service": random.choice(SERVICES),
            "endpoint": random.choice(ENDPOINTS), "status_code": random.choice(STATUS_CODES_ERROR),
            "response_time_ms": round(max(1, np.random.normal(200, 90)), 2),
            "bytes_sent": int(np.random.normal(500, 200)), "log_level": "ERROR",
            "failed_login_streak": 0, "is_anomaly": 1, "anomaly_type": "error_spike"
        }

    if kind == "offhours":
        ts = random_offhours_timestamp()
        return {
            "timestamp": ts, "user": random.choice(USERS), "service": random.choice(SERVICES),
            "endpoint": random.choice(["/settings", "/upload", "/report", "/orders"]),
            "status_code": random.choice(STATUS_CODES_NORMAL), "response_time_ms": round(max(1, np.random.normal(130, 40)), 2),
            "bytes_sent": int(np.random.normal(2200, 700)), "log_level": "INFO",
            "failed_login_streak": 0, "is_anomaly": 1, "anomaly_type": "offhours_access"
        }

    # resource_exhaustion
    ts = random_normal_timestamp()
    return {
        "timestamp": ts, "user": random.choice(USERS), "service": random.choice(["db-service", "cache-service"]),
        "endpoint": random.choice(ENDPOINTS), "status_code": random.choice([500, 502, 503]),
        "response_time_ms": round(np.random.normal(5000, 1200), 2),
        "bytes_sent": int(np.random.normal(15000, 4000)), "log_level": "ERROR",
        "failed_login_streak": 0, "is_anomaly": 1, "anomaly_type": "resource_exhaustion"
    }


def generate_dataset():
    rows = [make_normal_log() for _ in range(N_NORMAL)]
    rows += [make_anomalous_log() for _ in range(N_ANOMALOUS)]
    df = pd.DataFrame(rows)
    df["response_time_ms"] = df["response_time_ms"].clip(lower=1)
    df["bytes_sent"] = df["bytes_sent"].clip(lower=10)
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)  # shuffle
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate_dataset()
    out_path = "/home/claude/anomaly_log_detection/data/system_logs.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} log entries -> {out_path}")
    print(f"  Normal:    {(df.is_anomaly == 0).sum()}")
    print(f"  Anomalous: {(df.is_anomaly == 1).sum()}")
    print(df["anomaly_type"].value_counts())
