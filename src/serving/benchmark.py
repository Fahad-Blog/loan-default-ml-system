from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import platform
import time
import joblib
import numpy as np
import pandas as pd
import requests

SPLIT_DIR = Path("data/splits")
ART_DIR = Path("artifacts")
REP_DIR = Path("reports")
FIG_DIR = REP_DIR / "figures"
BASE_URL = "http://127.0.0.1:8000"

def _row_to_payload(row: pd.Series, idx: int) -> dict:
    return {
        "loan_id": str(row.get("LoanID", f"TEST-{idx}")),
        "Age": int(row["Age"]),
        "Income": float(max(row["Income"], 1.0)),
        "LoanAmount": float(max(row["LoanAmount"], 1.0)),
        "CreditScore": int(row["CreditScore"]),
        "MonthsEmployed": None if pd.isna(row["MonthsEmployed"]) else int(row["MonthsEmployed"]),
        "NumCreditLines": None if pd.isna(row["NumCreditLines"]) else int(row["NumCreditLines"]),
        "InterestRate": float(row["InterestRate"]),
        "LoanTerm": int(max(row["LoanTerm"], 1)),
        "DTIRatio": float(np.clip(row["DTIRatio"], 0.0, 1.0)),
        "Education": str(row["Education"]),
        "EmploymentType": str(row["EmploymentType"]),
        "MaritalStatus": str(row["MaritalStatus"]),
        "HasMortgage": str(row["HasMortgage"]),
        "HasDependents": str(row["HasDependents"]),
        "LoanPurpose": str(row["LoanPurpose"]),
        "HasCoSigner": str(row["HasCoSigner"]),
    }

def _summarize_ms(latencies_ms: list[float], elapsed_s: float) -> dict:
    arr = np.asarray(latencies_ms, dtype=float)
    return {
        "count": int(len(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": float(np.mean(arr)),
        "max_ms": float(np.max(arr)),
        "throughput_rps": float(len(arr) / max(elapsed_s, 1e-9)),
    }

def main():
    REP_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(SPLIT_DIR / "test.csv").head(100)
    payloads = [_row_to_payload(r, i) for i, (_, r) in enumerate(test_df.iterrows())]

    print("Connecting to API to run benchmark...")
    health = requests.get(f"{BASE_URL}/health", timeout=5)
    health.raise_for_status()

    # 1. Warmup (20 requests)
    for i in range(20):
        resp = requests.post(f"{BASE_URL}/predict", json=payloads[i % len(payloads)], timeout=5)
        resp.raise_for_status()
    print("Warmup completed.")

    # 2. Sequential pass (200 requests for faster profiling in demo mode)
    seq_latencies = []
    t_seq_start = time.perf_counter()
    for i in range(200):
        p = payloads[i % len(payloads)]
        t0 = time.perf_counter()
        resp = requests.post(f"{BASE_URL}/predict", json=p, timeout=5)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        resp.raise_for_status()
        seq_latencies.append(dt_ms)
    seq_elapsed = time.perf_counter() - t_seq_start
    seq_stats = _summarize_ms(seq_latencies, seq_elapsed)
    print("Sequential benchmark completed.")

    # 3. Concurrent pass (ThreadPoolExecutor, 4 workers, 200 requests)
    conc_latencies = []

    def _one_call(idx: int) -> float:
        p = payloads[idx % len(payloads)]
        t0 = time.perf_counter()
        r = requests.post(f"{BASE_URL}/predict", json=p, timeout=5)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        r.raise_for_status()
        return dt_ms

    t_conc_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        conc_latencies = list(pool.map(_one_call, range(200)))
    conc_elapsed = time.perf_counter() - t_conc_start
    conc_stats = _summarize_ms(conc_latencies, conc_elapsed)
    print("Concurrent benchmark completed.")

    # 4. In-process vectorized batch scoring
    model = joblib.load(ART_DIR / "model.joblib")
    full_test = pd.read_csv(SPLIT_DIR / "test.csv")
    feature_cols = [c for c in full_test.columns if c not in ("LoanID", "Default")]
    X_pool = full_test[feature_cols]

    batch_bench = {}
    for bsize in [1, 100, 1000]:
        reps = (bsize + len(X_pool) - 1) // len(X_pool)
        batch_df = pd.concat([X_pool] * reps, ignore_index=True).iloc[:bsize]
        _ = model.predict_proba(batch_df.iloc[: min(bsize, 10)])
        t0 = time.perf_counter()
        _ = model.predict_proba(batch_df)
        elapsed = time.perf_counter() - t0
        batch_bench[str(bsize)] = {
            "batch_size": bsize,
            "elapsed_ms": float(elapsed * 1000.0),
            "records_per_sec": float(bsize / max(elapsed, 1e-9)),
        }
    print("Batch benchmark completed.")

    result = {
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
        },
        "slo_target_p95_ms": 50.0,
        "sequential_200": seq_stats,
        "concurrent_4w_200": conc_stats,
        "in_process_batch": batch_bench,
    }

    with open(REP_DIR / "benchmark.json", "w") as f:
        json.dump(result, f, indent=2)
    print("Benchmark results successfully written to reports/benchmark.json!")

if __name__ == "__main__":
    main()
