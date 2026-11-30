import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RAW_NUM = [
    "Age",
    "Income",
    "LoanAmount",
    "CreditScore",
    "MonthsEmployed",
    "NumCreditLines",
    "InterestRate",
    "LoanTerm",
    "DTIRatio",
]

RAW_CAT = [
    "Education",
    "EmploymentType",
    "MaritalStatus",
    "HasMortgage",
    "HasDependents",
    "LoanPurpose",
    "HasCoSigner",
]

ENG_NUM = [
    "Loan_to_Income",
    "Monthly_Payment_Est",
    "Monthly_Income",
    "Payment_to_Income",
]


class RangeClipper(BaseEstimator, TransformerMixin):
    """Winsorise numeric columns to bounds learned strictly on the training set."""

    def __init__(self, cols=RAW_NUM, lo=0.001, hi=0.999):
        self.cols = cols
        self.lo = lo
        self.hi = hi

    def fit(self, X, y=None):
        self.bounds_ = {}
        for c in self.cols:
            if c in X.columns:
                series = pd.to_numeric(X[c], errors="coerce").dropna()
                lo_val = float(series.quantile(self.lo)) if len(series) else 0.0
                hi_val = float(series.quantile(self.hi)) if len(series) else 0.0
                self.bounds_[c] = (lo_val, hi_val)
        return self

    def transform(self, X):
        X = X.copy()
        for c, (lo_val, hi_val) in self.bounds_.items():
            if c in X.columns:
                X[c] = pd.to_numeric(X[c], errors="coerce").clip(lo_val, hi_val)
        return X


def add_ratio_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    income = pd.to_numeric(X["Income"], errors="coerce").replace(0, np.nan)
    loan_amount = pd.to_numeric(X["LoanAmount"], errors="coerce")
    loan_term = pd.to_numeric(X["LoanTerm"], errors="coerce").replace(0, np.nan)

    monthly_income = income / 12.0
    monthly_payment_est = loan_amount / loan_term

    X["Loan_to_Income"] = loan_amount / income
    X["Monthly_Payment_Est"] = monthly_payment_est
    X["Monthly_Income"] = monthly_income
    X["Payment_to_Income"] = monthly_payment_est / monthly_income.replace(0, np.nan)

    return X.replace([np.inf, -np.inf], np.nan)


def build_pipeline(model, scale: bool = False) -> Pipeline:
    num_steps = [
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler() if scale else "passthrough"),
    ]
    num_pipe = Pipeline(num_steps)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, RAW_NUM + ENG_NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), RAW_CAT),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("clip", RangeClipper()),
            ("fe", FunctionTransformer(add_ratio_features)),
            ("prep", preprocessor),
            ("model", model),
        ]
    )
