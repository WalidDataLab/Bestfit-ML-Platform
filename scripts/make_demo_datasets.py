"""Generate small SYNTHETIC demo datasets (no download needed).

    python scripts/make_demo_datasets.py

* examples/credit_default_synthetic.csv - random data that only mimics the column layout of the
  UCI "Default of Credit Card Clients" dataset. It is NOT real credit data and results obtained
  on it say nothing about real credit risk. Use scripts/download_credit_default.py for the real file.
* examples/housing_rent_synthetic.csv   - regression example (monthly rent).
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "examples"


def credit_default(n: int = 5000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    risk = rng.normal(0, 1, n)                                   # hidden propensity to pay late
    df = pd.DataFrame({"ID": np.arange(1, n + 1)})
    df["LIMIT_BAL"] = (np.clip(rng.lognormal(11.6, 0.8, n) * np.exp(-0.25 * risk), 10_000, 800_000) // 10_000 * 10_000).astype(int)
    df["SEX"] = rng.choice([1, 2], n, p=[0.4, 0.6])
    df["EDUCATION"] = rng.choice([1, 2, 3, 4], n, p=[0.35, 0.47, 0.16, 0.02])
    df["MARRIAGE"] = rng.choice([1, 2, 3], n, p=[0.45, 0.53, 0.02])
    df["AGE"] = np.clip(rng.normal(35, 9, n), 21, 75).astype(int)
    for i, col in enumerate(["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]):
        delay = np.round(risk * 1.1 + rng.normal(-0.4, 0.9, n) - 0.05 * i)
        df[col] = np.clip(delay, -2, 8).astype(int)
    for i in range(1, 7):
        usage = np.clip(rng.beta(2, 4, n) + 0.12 * risk, 0, 1.2)
        df[f"BILL_AMT{i}"] = (df["LIMIT_BAL"] * usage * rng.uniform(0.8, 1.1, n)).astype(int)
    for i in range(1, 7):
        share = np.clip(rng.beta(1.5, 6, n) - 0.03 * risk, 0, 1)
        df[f"PAY_AMT{i}"] = (df[f"BILL_AMT{i}"] * share).astype(int)
    logit = -1.9 + 1.25 * risk + 0.35 * (df["PAY_0"] >= 2) - 0.000001 * df["LIMIT_BAL"]
    df["default payment next month"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


def housing_rent(n: int = 2000, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    district = rng.choice(["Centre", "North", "South", "East", "West", "Suburb"], n)
    premium = pd.Series(district).map({"Centre": 6.0, "North": 2.0, "South": 3.0, "East": 1.0, "West": 4.0, "Suburb": -1.0})
    df = pd.DataFrame({
        "surface_m2": rng.uniform(15, 140, n).round(1),
        "rooms": rng.integers(1, 6, n),
        "floor": rng.integers(0, 9, n),
        "year_built": rng.integers(1900, 2024, n),
        "district": district,
        "energy_label": rng.choice(list("ABCDEFG"), n, p=[0.05, 0.1, 0.2, 0.3, 0.2, 0.1, 0.05]),
        "furnished": rng.choice(["yes", "no"], n, p=[0.3, 0.7]),
        "has_balcony": rng.choice([True, False], n),
    })
    label_penalty = df["energy_label"].map(dict(zip("ABCDEFG", [30, 20, 10, 0, -15, -30, -50])))
    rent = (150 + (11 + premium.to_numpy()) * df["surface_m2"] + 25 * df["rooms"] + label_penalty
            + 60 * (df["furnished"] == "yes") + 25 * df["has_balcony"] + 0.4 * (df["year_built"] - 1960)
            + rng.normal(0, 60, n))
    df["monthly_rent_eur"] = rent.round(0)
    df.loc[rng.choice(n, 80, replace=False), "energy_label"] = None     # realistic gaps
    df.loc[rng.choice(n, 40, replace=False), "year_built"] = np.nan
    return df


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    credit_default().to_csv(OUT / "credit_default_synthetic.csv", index=False)
    housing_rent().to_csv(OUT / "housing_rent_synthetic.csv", index=False)
    print(f"Wrote 2 synthetic datasets to {OUT}")
