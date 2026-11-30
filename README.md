# Mini Production ML System — Loan Default Scoring

End-to-end production machine learning system for real-time and batch loan default probability scoring, built on the Kaggle Loan Default dataset (`nikhil1e9/loan-default`) and modelled on an online risk-scoring API architecture with schema validation, fallback reliability, latency profiling, and drift monitoring.

## Architecture & Pipeline

1. **Data & Split (`src/data_pipeline.py`):** Downloads `Loan_default.csv`, asserts `LoanID` uniqueness, and creates a stratified **70% train / 15% validation / 15% test** split in `data/splits/` (`~11.61%` default rate across all splits).
2. **Leak-Free Features (`src/features.py`):** Encapsulates `RangeClipper` (fitted on training quantiles), ratio feature engineering (`Loan_to_Income`, `Monthly_Payment_Est`, `Monthly_Income`, `Payment_to_Income`), median imputation, scaling, and one-hot encoding inside a single `scikit-learn` `Pipeline`.
3. **Baselines & Training (`src/baseline.py`, `src/train.py`):** Compares a prior `DummyClassifier` and a 0–6 point `HeuristicScorecard` against L1-regularized Logistic Regression (`lr_l1`) and `XGBClassifier`. Selects the champion by validation PR-AUC and tunes the classification threshold on validation to minimize expected business cost (`FN = $5,000`, `FP = $500`).
4. **Evaluation (`src/evaluate.py`):** Evaluates once on the held-out test set (`PR-AUC`, `ROC-AUC`, `F1-Macro`, `Recall@Precision>=0.30`, `Brier`, confusion matrix, expected cost per loan) and saves plots to `reports/figures/`.
5. **Serving API (`src/serving/schemas.py`, `src/serving/app.py`):** FastAPI service exposing `/health`, `/predict`, and `/predict/batch` with Pydantic validation (`422` on invalid types/bounds), unseen-category/range warnings, and automatic fallback to `HeuristicScorecard` (`degraded=true`, `model_version="fallback-heuristic"`).
6. **Profiling & Drift (`src/serving/benchmark.py`, `src/drift.py`):** Measures sequential, 8-worker concurrent, and in-process batch throughput (`reports/benchmark.json`), and computes PSI and KS drift metrics (`reports/drift_demo.json`).

## Setup & Execution

```bash
pip install -r requirements.txt
python -m src.data_pipeline
python -m src.train
python -m src.evaluate
pytest -v
