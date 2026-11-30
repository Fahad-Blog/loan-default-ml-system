from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

from src.baseline import HeuristicScorecard, set_fallback_scorecard
from src.serving.schemas import BatchRequest, BatchResponse, LoanApplication, Prediction

ART_DIR = Path("artifacts")
DEFAULT_THRESHOLD = 0.0921

log = logging.getLogger("loan_scorer")
if not log.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

STATE: dict = {
    "status": "starting",
    "model": None,
    "scorecard": None,
    "meta": {},
    "ref": {},
}


def _load_artifacts():
    meta_path = ART_DIR / "model_meta.json"
    ref_path = ART_DIR / "reference_stats.json"
    model_path = ART_DIR / "model.joblib"
    sc_path = ART_DIR / "scorecard.joblib"

    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    ref = json.loads(ref_path.read_text()) if ref_path.exists() else {}

    scorecard = None
    if sc_path.exists():
        scorecard = joblib.load(sc_path)
    elif meta.get("scorecard_lookup"):
        sc = HeuristicScorecard(default_prior=float(meta.get("train_default_rate", 0.1161)))
        sc.lookup_ = {int(k): float(v) for k, v in meta["scorecard_lookup"].items()}
        scorecard = sc
    else:
        scorecard = HeuristicScorecard()

    set_fallback_scorecard(scorecard)

    model = None
    status = "degraded"
    if model_path.exists():
        try:
            model = joblib.load(model_path)
            status = "ok"
        except Exception as exc:
            log.exception("Failed to load primary model artifact: %s", exc)
            status = "degraded"
    else:
        log.warning("Primary model artifact missing at %s; running in degraded fallback mode", model_path)
        status = "degraded"

    STATE["model"] = model
    STATE["scorecard"] = scorecard
    STATE["meta"] = meta
    STATE["ref"] = ref
    STATE["status"] = status


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        _load_artifacts()
    except Exception as exc:
        log.exception("Critical error during startup lifespan: %s", exc)
        STATE["status"] = "degraded"
    yield


app = FastAPI(title="Loan Default Scoring API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    if STATE.get("status") == "starting":
        _load_artifacts()
    return {
        "status": STATE.get("status", "degraded"),
        "model_version": STATE.get("meta", {}).get("model_version", "fallback-heuristic"),
        "model_type": STATE.get("meta", {}).get("model", "heuristic_scorecard"),
        "threshold": float(STATE.get("meta", {}).get("threshold", DEFAULT_THRESHOLD)),
    }


def _row_warnings(row: dict) -> list[str]:
    warnings: list[str] = []
    ref = STATE.get("ref", {})
    categories = ref.get("categories", {})
    ranges = ref.get("ranges", {})

    for col, freq_map in categories.items():
        if col in row and row[col] is not None:
            val_str = str(row[col])
            if val_str not in freq_map:
                warnings.append(f"unseen_category:{col}={val_str}")

    for col, bounds in ranges.items():
        if col in row and row[col] is not None and isinstance(bounds, (list, tuple)) and len(bounds) == 2:
            lo, hi = float(bounds[0]), float(bounds[1])
            val = float(row[col])
            if val < lo or val > hi:
                warnings.append(f"out_of_range:{col}={val} (train_range=[{lo:.4g}, {hi:.4g}])")

    return warnings


def _predict_probs(df: pd.DataFrame) -> tuple[np.ndarray, bool]:
    model = STATE.get("model")
    if model is not None:
        try:
            probs = np.asarray(model.predict_proba(df)[:, 1], dtype=float)
            if probs.shape[0] != len(df) or np.isnan(probs).any():
                raise ValueError("Invalid probability output from primary model")
            return np.clip(probs, 0.0, 1.0), False
        except Exception as exc:
            log.exception("Primary model prediction failed; falling back to heuristic scorecard: %s", exc)

    scorecard = STATE.get("scorecard")
    if scorecard is not None:
        try:
            probs = np.asarray(scorecard.predict_proba(df)[:, 1], dtype=float)
            return np.clip(probs, 0.0, 1.0), True
        except Exception as exc:
            log.exception("Fallback heuristic scorecard also failed: %s", exc)

    raise HTTPException(status_code=503, detail="Both primary model and fallback scorer are unavailable.")


def _build_prediction(loan_id: str, row: dict, prob: float, degraded: bool, latency_ms: float) -> Prediction:
    thr = float(STATE.get("meta", {}).get("threshold", DEFAULT_THRESHOLD))
    ver = "fallback-heuristic" if degraded else str(STATE.get("meta", {}).get("model_version", "1.0.0"))
    decision = "decline" if prob >= thr else "approve"
    warns = _row_warnings(row)
    for w in warns:
        log.warning("loan_id=%s warning=%s", loan_id, w)
    return Prediction(
        loan_id=loan_id,
        default_probability=float(prob),
        decision=decision,
        threshold=thr,
        model_version=ver,
        degraded=degraded,
        warnings=warns,
        latency_ms=float(latency_ms),
    )


@app.post("/predict", response_model=Prediction)
def predict(payload: LoanApplication):
    if STATE.get("status") == "starting":
        _load_artifacts()
    t0 = time.perf_counter()
    row = payload.model_dump()
    loan_id = row.pop("loan_id")
    df = pd.DataFrame([row])
    probs, degraded = _predict_probs(df)
    ms = (time.perf_counter() - t0) * 1000.0
    pred = _build_prediction(loan_id, row, float(probs[0]), degraded, ms)
    log.info(
        "loan_id=%s prob=%.4f decision=%s degraded=%s latency_ms=%.2f",
        pred.loan_id,
        pred.default_probability,
        pred.decision,
        pred.degraded,
        pred.latency_ms,
    )
    return pred


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest):
    if STATE.get("status") == "starting":
        _load_artifacts()
    t0 = time.perf_counter()
    rows = []
    loan_ids = []
    for item in batch.items:
        d = item.model_dump()
        loan_ids.append(d.pop("loan_id"))
        rows.append(d)

    df = pd.DataFrame(rows)
    probs, degraded = _predict_probs(df)
    total_ms = (time.perf_counter() - t0) * 1000.0
    per_item_ms = total_ms / max(len(rows), 1)

    preds = [
        _build_prediction(lid, r, float(p), degraded, per_item_ms)
        for lid, r, p in zip(loan_ids, rows, probs)
    ]
    log.info(
        "batch_size=%d degraded=%s total_latency_ms=%.2f",
        len(preds),
        degraded,
        total_ms,
    )
    return BatchResponse(count=len(preds), predictions=preds, total_latency_ms=total_ms)
