import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from src.baseline import HeuristicScorecard
from src.features import RAW_CAT, RAW_NUM, build_pipeline

SPLIT_DIR = Path("data/splits")
ART_DIR = Path("artifacts")
COST_FN = 5000.0
COST_FP = 500.0


def expected_cost_per_loan(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> float:
    y_pred = (y_prob >= threshold).astype(int)
    fn = np.sum((y_true == 1) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    return float((fn * COST_FN + fp * COST_FP) / len(y_true))


def build_reference_stats(train_df: pd.DataFrame, val_probs: np.ndarray) -> dict:
    numeric_stats = {}
    for col in RAW_NUM:
        s = pd.to_numeric(train_df[col], errors="coerce").dropna()
        edges = np.quantile(s, np.linspace(0.0, 1.0, 11))
        edges = np.unique(edges)
        if len(edges) < 2:
            edges = np.array([float(s.min()), float(s.max()) + 1e-6])
        counts, _ = np.histogram(np.clip(s, edges[0], edges[-1]), bins=edges)
        props = (counts / max(counts.sum(), 1)).tolist()
        numeric_stats[col] = {
            "bin_edges": [float(x) for x in edges],
            "proportions": [float(x) for x in props],
            "min": float(s.min()),
            "max": float(s.max()),
        }

    ranges = {
        col: [numeric_stats[col]["min"], numeric_stats[col]["max"]]
        for col in RAW_NUM
    }

    categories = {}
    for col in RAW_CAT:
        vc = train_df[col].astype(str).value_counts(normalize=True)
        categories[col] = {str(k): float(v) for k, v in vc.items()}

    score_edges = np.quantile(val_probs, np.linspace(0.0, 1.0, 11))
    score_edges = np.unique(score_edges)
    if len(score_edges) < 2:
        score_edges = np.array([0.0, 1.0])
    s_counts, _ = np.histogram(np.clip(val_probs, score_edges[0], score_edges[-1]), bins=score_edges)
    s_props = (s_counts / max(s_counts.sum(), 1)).tolist()

    return {
        "numeric": numeric_stats,
        "ranges": ranges,
        "categories": categories,
        "score": {
            "bin_edges": [float(x) for x in score_edges],
            "proportions": [float(x) for x in s_props],
        },
    }


def main():
    ART_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(SPLIT_DIR / "train.csv")
    val_df = pd.read_csv(SPLIT_DIR / "val.csv")

    feature_cols = [c for c in train_df.columns if c not in ("LoanID", "Default")]
    X_tr, y_tr = train_df[feature_cols], train_df["Default"].to_numpy(dtype=int)
    X_va, y_va = val_df[feature_cols], val_df["Default"].to_numpy(dtype=int)

    # 1. Baselines
    dummy = DummyClassifier(strategy="prior").fit(X_tr, y_tr)
    dummy_va_prob = dummy.predict_proba(X_va)[:, 1]
    dummy_prauc = float(average_precision_score(y_va, dummy_va_prob))

    scorecard = HeuristicScorecard().fit(X_tr, y_tr)
    sc_va_prob = scorecard.predict_proba(X_va)[:, 1]
    sc_prauc = float(average_precision_score(y_va, sc_va_prob))

    # 2. Candidate models (L1 Logistic Regression champion vs XGBoost challenger)
    lr_model = LogisticRegression(
        penalty="l1",
        solver="saga",
        C=0.1,
        max_iter=1000,
        random_state=42,
    )
    lr_pipe = build_pipeline(lr_model, scale=True).fit(X_tr, y_tr)
    lr_va_prob = lr_pipe.predict_proba(X_va)[:, 1]
    lr_prauc = float(average_precision_score(y_va, lr_va_prob))

    xgb_model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=1.0,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    xgb_pipe = build_pipeline(xgb_model, scale=False).fit(X_tr, y_tr)
    xgb_va_prob = xgb_pipe.predict_proba(X_va)[:, 1]
    xgb_prauc = float(average_precision_score(y_va, xgb_va_prob))

    print(f"Val PR-AUC | Dummy: {dummy_prauc:.4f} | Scorecard: {sc_prauc:.4f} | LR-L1: {lr_prauc:.4f} | XGB: {xgb_prauc:.4f}")

    # Pick champion by validation PR-AUC (tie-break: L1 LR for calibration & interpretability)
    if xgb_prauc > lr_prauc:
        champion_name, champion_pipe, va_prob = "xgboost", xgb_pipe, xgb_va_prob
    else:
        champion_name, champion_pipe, va_prob = "lr_l1", lr_pipe, lr_va_prob

    # 3. Tune decision threshold on validation set to minimize expected cost
    thresholds = np.linspace(0.01, 0.90, 890)
    costs = [expected_cost_per_loan(y_va, va_prob, float(t)) for t in thresholds]
    best_idx = int(np.argmin(costs))
    best_thr = float(thresholds[best_idx])
    best_cost = float(costs[best_idx])

    val_metrics = {
        "pr_auc": float(average_precision_score(y_va, va_prob)),
        "roc_auc": float(roc_auc_score(y_va, va_prob)),
        "expected_cost_per_loan": best_cost,
        "baselines_val_pr_auc": {
            "dummy_prior": dummy_prauc,
            "heuristic_scorecard": sc_prauc,
            "lr_l1": lr_prauc,
            "xgboost": xgb_prauc,
        },
    }

    # 4. Save artifacts
    joblib.dump(champion_pipe, ART_DIR / "model.joblib")
    joblib.dump(scorecard, ART_DIR / "scorecard.joblib")

    meta = {
        "model_version": "1.0.0",
        "model": champion_name,
        "threshold": best_thr,
        "costs": {"FN": COST_FN, "FP": COST_FP},
        "sklearn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "val_metrics": val_metrics,
        "train_default_rate": float(y_tr.mean()),
        "scorecard_lookup": scorecard.lookup_,
    }
    with open(ART_DIR / "model_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    ref_stats = build_reference_stats(train_df, va_prob)
    with open(ART_DIR / "reference_stats.json", "w") as f:
        json.dump(ref_stats, f, indent=2)

    print(f"Champion: {champion_name} | Best threshold: {best_thr:.4f} | Val cost/loan: ${best_cost:.2f}")


if __name__ == "__main__":
    main()
