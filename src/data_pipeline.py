from pathlib import Path
import shutil
import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
RAW_PATH = Path("data/Loan_default.csv")
SPLIT_DIR = Path("data/splits")


def load_raw() -> pd.DataFrame:
    if not RAW_PATH.exists():
        RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
        download_dir = Path(kagglehub.dataset_download("nikhil1e9/loan-default"))
        csv_files = list(download_dir.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV found in {download_dir}")
        shutil.copy(csv_files[0], RAW_PATH)
    return pd.read_csv(RAW_PATH)


def make_splits(df: pd.DataFrame):
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["Default"], random_state=SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["Default"], random_state=SEED
    )
    return train_df, val_df, test_df


def main():
    df = load_raw()
    assert df["LoanID"].is_unique, "Duplicate LoanIDs detected!"

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in zip(["train", "val", "test"], make_splits(df)):
        out_path = SPLIT_DIR / f"{name}.csv"
        part.to_csv(out_path, index=False)
        print(f"{name:5s} | shape={part.shape} | default_rate={part['Default'].mean():.4f}")


if __name__ == "__main__":
    main()
