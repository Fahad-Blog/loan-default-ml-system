import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.serving import app as app_module
from src.serving.app import app


def sample_request_dict(**overrides):
    base = {
        "loan_id": "L-TEST-1",
        "Age": 35,
        "Income": 60000.0,
        "LoanAmount": 120000.0,
        "CreditScore": 620,
        "MonthsEmployed": 24,
        "NumCreditLines": 3,
        "InterestRate": 14.5,
        "LoanTerm": 48,
        "DTIRatio": 0.45,
        "Education": "Bachelor's",
        "EmploymentType": "Full-time",
        "MaritalStatus": "Single",
        "HasMortgage": "No",
        "HasDependents": "No",
        "LoanPurpose": "Auto",
        "HasCoSigner": "No",
    }
    base.update(overrides)
    return base


def test_predict_valid_payload():
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200

        resp = client.post("/predict", json=sample_request_dict())
        assert resp.status_code == 200
        data = resp.json()
        assert 0.0 <= data["default_probability"] <= 1.0
        assert data["decision"] in ("approve", "decline")
        assert data["degraded"] is False


def test_predict_bad_payloads_return_422():
    with TestClient(app) as client:
        missing_income = sample_request_dict()
        del missing_income["Income"]
        assert client.post("/predict", json=missing_income).status_code == 422

        bad_age = sample_request_dict(Age=5)
        assert client.post("/predict", json=bad_age).status_code == 422

        extra_field = sample_request_dict(ExtraCol="bad")
        assert client.post("/predict", json=extra_field).status_code == 422


def test_unseen_category_returns_200_with_warning():
    with TestClient(app) as client:
        payload = sample_request_dict(EmploymentType="GigEconomyWorker")
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert 0.0 <= data["default_probability"] <= 1.0
        assert any("unseen_category:EmploymentType=GigEconomyWorker" in w for w in data["warnings"])


def test_train_serve_parity():
    with TestClient(app) as client:
        payload = sample_request_dict()
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        api_prob = resp.json()["default_probability"]

        row_df = pd.DataFrame([{k: v for k, v in payload.items() if k != "loan_id"}])
        model = app_module.STATE["model"]
        direct_prob = float(model.predict_proba(row_df)[0, 1])

        assert np.isclose(api_prob, direct_prob, atol=1e-6)


def test_model_failure_triggers_fallback(monkeypatch):
    with TestClient(app) as client:
        class BrokenModel:
            def predict_proba(self, X):
                raise RuntimeError("Simulated model crash")

        monkeypatch.setitem(app_module.STATE, "model", BrokenModel())
        resp = client.post("/predict", json=sample_request_dict())
        assert resp.status_code == 200
        data = resp.json()
        assert data["degraded"] is True
        assert data["model_version"] == "fallback-heuristic"
        assert 0.0 <= data["default_probability"] <= 1.0
