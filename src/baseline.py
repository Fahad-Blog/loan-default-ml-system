import pandas as pd


def compute_risk_points(row: dict) -> int:
    points = 0
    if float(row.get("CreditScore", 650)) < 580:
        points += 1
    if float(row.get("DTIRatio", 0.0)) > 0.5:
        points += 1
    if float(row.get("InterestRate", 0.0)) > 15.0:
        points += 1
    if str(row.get("EmploymentType", "")).strip().lower() == "unemployed":
        points += 1
    if float(row.get("Age", 40)) < 25:
        points += 1
    if str(row.get("HasCoSigner", "Yes")).strip().lower() == "no":
        points += 1
    return points


class HeuristicScorecard:
    """Maps 0-6 risk points to empirical default probabilities learned on train."""

    def __init__(self, default_prior: float = 0.1161):
        self.default_prior = float(default_prior)
        self.lookup_: dict[int, float] = {p: self.default_prior for p in range(7)}

    def fit(self, X: pd.DataFrame, y) -> "HeuristicScorecard":
        y_series = pd.Series(y).reset_index(drop=True)
        records = X.reset_index(drop=True).to_dict("records")
        pts = [compute_risk_points(r) for r in records]
        self.default_prior = float(y_series.mean())
        self.lookup_ = {p: self.default_prior for p in range(7)}

        df_tmp = pd.DataFrame({"pts": pts, "y": y_series})
        for p, grp in df_tmp.groupby("pts"):
            self.lookup_[int(p)] = float(grp["y"].mean())
        return self

    def predict_proba_row(self, row: dict) -> float:
        pts = compute_risk_points(row)
        return float(self.lookup_.get(pts, self.default_prior))

    def predict_proba(self, X: pd.DataFrame):
        import numpy as np

        probs = np.array([self.predict_proba_row(r) for r in X.to_dict("records")], dtype=float)
        probs = np.clip(probs, 0.0, 1.0)
        return np.column_stack([1.0 - probs, probs])


_DEFAULT_FALLBACK = HeuristicScorecard()


def set_fallback_scorecard(scorecard: HeuristicScorecard):
    global _DEFAULT_FALLBACK
    _DEFAULT_FALLBACK = scorecard


def heuristic_score(row: dict) -> float:
    return _DEFAULT_FALLBACK.predict_proba_row(row)
