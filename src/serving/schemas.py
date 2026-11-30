from typing import List, Optional
from pydantic import BaseModel, ConfigDict, Field


class LoanApplication(BaseModel):
    model_config = ConfigDict(extra="forbid")

    loan_id: str = Field(min_length=1)
    Age: int = Field(ge=18, le=100)
    Income: float = Field(gt=0, le=1e7)
    LoanAmount: float = Field(gt=0, le=1e7)
    CreditScore: int = Field(ge=300, le=850)
    MonthsEmployed: Optional[int] = Field(default=None, ge=0, le=720)
    NumCreditLines: Optional[int] = Field(default=None, ge=0, le=50)
    InterestRate: float = Field(ge=0, le=100)
    LoanTerm: int = Field(gt=0, le=480)
    DTIRatio: float = Field(ge=0, le=1)
    Education: str = Field(min_length=1)
    EmploymentType: str = Field(min_length=1)
    MaritalStatus: str = Field(min_length=1)
    HasMortgage: str = Field(min_length=1)
    HasDependents: str = Field(min_length=1)
    LoanPurpose: str = Field(min_length=1)
    HasCoSigner: str = Field(min_length=1)


class Prediction(BaseModel):
    loan_id: str
    default_probability: float = Field(ge=0.0, le=1.0)
    decision: str
    threshold: float
    model_version: str
    degraded: bool = False
    warnings: List[str] = Field(default_factory=list)
    latency_ms: float


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: List[LoanApplication] = Field(min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    count: int
    predictions: List[Prediction]
    total_latency_ms: float
