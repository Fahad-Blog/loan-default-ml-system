import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.features import RAW_CAT, RAW_NUM

SPLIT_DIR = Path("data/splits")
ART_DIR = Path("artifacts")
REP_DIR = Path("reports")


def psi(ref_edges, ref_props, new_values, eps: float = 1e-6) -> float:
    edges = np.asarray(ref_edges, dtype=float)
    r = np.asarray(ref_props, dtype=float)
    arr = pd.to_numeric(pd.Series(new_values), errors="coerce").dropna().to_numpy(dtype=float)
    if len(arr) == 0 or len(edges) < 2:
        return 0.0
    counts, _ = np.histogram(np.clip(arr, edges[0], edges[-1]), bins=edges)
    n = counts / max(counts.sum(), 1)
    r_safe = np.clip(r, eps, None)
    n_safe = np.clip(n, eps, None)
    return float(np.sum((n_safe - r_safe) * np.log(n_safe / r_safe)))


def categorical_psi(ref_freq: dict, new_series: pd.Series, eps: float = 1e-6) -> tuple[float, float]:
    s = new_series.astype(str)
    cats = list(ref_freq.keys())
    r = np.array([float(ref_freq[c]) for c in cats], dtype=float)
    vc = s.value_counts(normalize=True)
    n = np.array([float(vc.get(c, 0.0)) for c in cats], dtype=float)
    r_safe = np.clip(r, eps, None)
    n_safe = np.clip(n, eps, None)
    cat_psi = float(np.sum((n_safe - r_safe) * np.log(n_safe / r_safe)))
    unseen_rate = float((~s.isin(set(cats))).mean())
    return cat_psi, unseen_rate


def evaluate_dataset_drift(df: pd.DataFrame, ref_stats: dict, model, train_df: pd.DataFrame) -> dict:
    numeric_report = {}
    for col in RAW_NUM:
        info = ref_stats["numeric"][col]
        col_psi = psi(info["bin_edges"], info["proportions"], df[col])
        ks_stat, ks_pval = ks_2samp(
            pd.to_numeric(train_df[col], errors="coerce").dropna().to_numpy(),
            pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(),
        )
        numeric_report[col] = {
            "psi": float(col_psi),
            "ks_stat": float(ks_stat),
            "ks_pvalue": float(ks_pval),
        }

    cat_report = {}
    for col in RAW_CAT:
        c_psi, unseen_rate = categorical_psi(ref_stats["categories"][col], df[col])
        cat_report[col] = {
            "psi": float(c_psi),
            "unseen_rate": float(unseen_rate),
        }

    feature_cols = [c for c in train_df.columns if c not in ("LoanID", "Default")]
    probs = model.predict_proba(df[feature_cols])[:, 1]
    score_info = ref_stats["score"]
    score_psi = psi(score_info["bin_edges"], score_info["proportions"], probs)

    return {
        "numerical": numeric_report,
        "categorical": cat_report,
        "score_drift": {
            "psi": score_psi,
        }
    }


def main():
    REP_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(SPLIT_DIR / "train.csv")
    test_df = pd.read_csv(SPLIT_DIR / "test.csv")

    with open(ART_DIR / "reference_stats.json") as f:
        ref_stats = json.load(f)
    
    model = joblib.load(ART_DIR / "model.joblib")
    
    # Evaluate drift on test set relative to reference train set
    report = evaluate_dataset_drift(test_df, ref_stats, model, train_df)
    
    with open(REP_DIR / "drift_demo.json", "w") as f:
        json.dump(report, f, indent=2)
        
    print("Drift analysis completed successfully. Saved to reports/drift_demo.json")
    print(f"Test Set Prediction Score PSI: {report['score_drift']['psi']:.6f}")


if __name__ == "__main__":
    main()
