"""Download the real UCI "Default of Credit Card Clients" dataset and save it as CSV.

    pip install ucimlrepo        # only needed for this script
    python scripts/download_credit_default.py

Source: Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C55S3H  (30,000 rows, 23 features, licence CC BY 4.0).

The UCI python client returns generic feature names (X1..X23); they are renamed here to the
well-known column names of the original spreadsheet.
"""
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "examples" / "default_of_credit_card_clients.csv"
NAMES = (["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
         + [f"BILL_AMT{i}" for i in range(1, 7)] + [f"PAY_AMT{i}" for i in range(1, 7)])
TARGET = "default payment next month"


def main() -> None:
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        raise SystemExit("Install the UCI client first:  pip install ucimlrepo") from exc
    try:
        data = fetch_ucirepo(id=350).data
    except Exception as exc:  # network errors surface as ConnectionError
        raise SystemExit(f"Could not download from archive.ics.uci.edu ({exc}). Download the file manually from "
                         "https://archive.ics.uci.edu/dataset/350 and save it as CSV or XLSX.") from exc
    features, target = data.features.copy(), data.targets.copy()
    if features.shape[1] == len(NAMES):
        features.columns = NAMES
    df = features
    df[TARGET] = target.iloc[:, 0].to_numpy()
    df.insert(0, "ID", range(1, len(df) + 1))
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df):,} rows x {df.shape[1]} columns to {OUT}")


if __name__ == "__main__":
    main()
