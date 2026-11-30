import pytest
from pydantic import ValidationError
from src.serving.schemas import BatchRequest, LoanApplication


def valid_payload(**overrides):
    base = {
        "loan_id": "L-1001",
        "Age": 35,
        "Income": 60000.0,
        "LoanAmount": 120000.0,
        "CreditScore": 650,
        "MonthsEmployed": 24,
        "NumCreditLines": 3,
        "InterestRate": 12.5,
        "LoanTerm": 48,
        "DTIRatio": 0.35,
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


def test_valid_payload_accepted():
    app_obj = LoanApplication(**valid_payload())
    assert app_obj.loan_id == "L-1001"
    assert app_obj.Income == 60000.0


def test_missing_required_income_rejected():
    payload = valid_payload()
    del payload["Income"]
    with pytest.raises(ValidationError):
        LoanApplication(**payload)


def test_out_of_bounds_age_rejected():
    with pytest.raises(ValidationError):
        LoanApplication(**valid_payload(Age=5))


def test_zero_denominator_income_rejected():
    with pytest.raises(ValidationError):
        LoanApplication(**valid_payload(Income=0.0))


def test_extra_field_forbidden():
    with pytest.raises(ValidationError):
        LoanApplication(**valid_payload(UnexpectedField=123))


def test_batch_request_accepts_list():
    batch = BatchRequest(items=[valid_payload(loan_id="L-1"), valid_payload(loan_id="L-2")])
    assert len(batch.items) == 2
