import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    PrecisionRecallDisplay,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
)

SPLIT_DIR = Path("data/splits")
ART_DIR = Path("artifacts")
REP_DIR = Path("reports")
FIG_DIR = REP_DIR / "figures"


def recall_at_min_precision(y_true: np.ndarray, y_prob: np.ndarray, min_prec: float = 0.30) -> float:
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    n = min(len(prec), len(rec))
    if n == 0:
        return 0.0
    prec = prec[:n]
    rec = rec[:n]
    valid = rec[prec >= min_prec]
    return float(np.max(valid)) if len(valid) > 0 else 0.0


def eval_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, cost_fn: float, cost_fp: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    cost_per_loan = float((fn * cost_fn + fp * cost_fp) / len(y_true))
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_at_prec_30": recall_at_min_precision(y_true, y_prob, 0.30),
        "recall_at_thr": float(recall_score(y_true, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "expected_cost_per_loan": cost_per_loan,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(SPLIT_DIR / "train.csv")
    test_df = pd.read_csv(SPLIT_DIR / "test.csv")

    feature_cols = [c for c in train_df.columns if c not in ("LoanID", "Default")]
    X_tr, y_tr = train_df[feature_cols], train_df["Default"].to_numpy(dtype=int)
    X_te, y_te = test_df[feature_cols], test_df["Default"].to_numpy(dtype=int)

    meta = json.load(open(ART_DIR / "model_meta.json"))
    thr = float(meta["threshold"])
    cost_fn = float(meta["costs"]["FN"])
    cost_fp = float(meta["costs"]["FP"])

    champion = joblib.load(ART_DIR / "model.joblib")
    scorecard = joblib.load(ART_DIR / "scorecard.joblib")
    dummy = DummyClassifier(strategy="prior").fit(X_tr, y_tr)

    champ_prob = champion.predict_proba(X_te)[:, 1]
    sc_prob = scorecard.predict_proba(X_te)[:, 1]
    dummy_prob = dummy.predict_proba(X_te)[:, 1]

    results = {
        "threshold_used": thr,
        "prevalence_test": float(y_te.mean()),
        "models": {
            "dummy_prior": eval_predictions(y_te, dummy_prob, thr, cost_fn, cost_fp),
            "heuristic_scorecard": eval_predictions(y_te, sc_prob, thr, cost_fn, cost_fp),
            meta["model"]: eval_predictions(y_te, champ_prob, thr, cost_fn, cost_fp),
        },
    }

    with open(REP_DIR / "evaluation.json", "w") as f:
        json.dump(results, f, indent=2)

    # Plot 1: Precision-Recall Curve
    fig, ax = plt.subplots(figsize=(6, 4))
    PrecisionRecallDisplay.from_predictions(y_te, champ_prob, name=f"Champion ({meta['model']})", ax=ax)
    PrecisionRecallDisplay.from_predictions(y_te, sc_prob, name="Heuristic Scorecard", ax=ax)
    ax.axhline(y_te.mean(), linestyle="--", color="gray", label=f"Prevalence ({y_te.mean():.3f})")
    ax.set_title("Test Set Precision-Recall Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pr_curve.png", dpi=150)
    plt.close(fig)

    # Plot 2: Calibration Curve
    prob_true, prob_pred = calibration_curve(y_te, champ_prob, n_bins=10)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(prob_pred, prob_true, marker="o", label=f"Champion ({meta['model']})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title("Test Set Calibration Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "calibration_curve.png", dpi=150)
    plt.close(fig)

    table_df = pd.DataFrame({
        name: {
            "PR-AUC": m["pr_auc"],
            "ROC-AUC": m["roc_auc"],
            "F1-Macro": m["f1_macro"],
            "Recall@P>=0.30": m["recall_at_prec_30"],
            "Brier": m["brier"],
            "Cost/Loan ($)": m["expected_cost_per_loan"],
        }
        for name, m in results["models"].items()
    }).T
    print(f"\nTest Evaluation (threshold={thr:.4f}, prevalence={y_te.mean():.4f}):")
    print(table_df.round(4).to_string())


if __name__ == "__main__":
    main()
