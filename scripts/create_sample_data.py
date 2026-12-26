"""Generate deterministic synthetic sample datasets for DataPilot AI."""

from pathlib import Path
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent.parent / "sample_data"


def create_classification_sample(seed: int = 42, n: int = 480) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    customer_id = [f"CUST-{1000 + i}" for i in range(n)]
    tenure_months = rng.integers(1, 72, size=n).astype(float)
    monthly_charges = np.round(rng.uniform(22.0, 125.0, size=n), 2)
    support_tickets = rng.poisson(1.8, size=n).astype(float)
    contract_type = rng.choice(
        ["month-to-month", "one-year", "two-year"], size=n, p=[0.52, 0.28, 0.20]
    )
    payment_method = rng.choice(
        ["electronic_check", "credit_card", "bank_transfer", "mailed_check"],
        size=n,
        p=[0.35, 0.28, 0.22, 0.15],
    )
    internet_service = rng.choice(["fiber", "dsl", "none"], size=n, p=[0.46, 0.36, 0.18])
    paperless_billing = rng.choice(["yes", "no"], size=n, p=[0.6, 0.4])
    constant_region = np.array(["north-america"] * n)

    logit = (
        -0.4
        - 0.045 * tenure_months
        + 0.018 * monthly_charges
        + 0.42 * support_tickets
        + np.where(contract_type == "month-to-month", 1.15, 0.0)
        + np.where(contract_type == "two-year", -0.95, 0.0)
        + np.where(payment_method == "electronic_check", 0.55, 0.0)
        + np.where(internet_service == "fiber", 0.35, 0.0)
        + rng.normal(0, 0.55, size=n)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churned = np.where(rng.uniform(0, 1, size=n) < prob, "yes", "no")

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "total_charges": np.round(tenure_months * monthly_charges + rng.normal(0, 30, size=n), 2),
            "support_tickets": support_tickets,
            "contract_type": contract_type,
            "payment_method": payment_method,
            "internet_service": internet_service,
            "paperless_billing": paperless_billing,
            "region": constant_region,
            "churned": churned,
        }
    )

    # Inject realistic missing values for profiling and imputation demonstration
    miss_tenure = rng.choice(n, size=18, replace=False)
    miss_charges = rng.choice(n, size=12, replace=False)
    miss_payment = rng.choice(n, size=14, replace=False)
    df.loc[miss_tenure, "tenure_months"] = np.nan
    df.loc[miss_charges, "total_charges"] = np.nan
    df.loc[miss_payment, "payment_method"] = np.nan

    # Add two duplicate rows so duplicate detection fires visibly
    df = pd.concat([df, df.iloc[[3, 17]]], ignore_index=True)
    return df


def create_regression_sample(seed: int = 7, n: int = 420) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    listing_id = [f"HOME-{5000 + i}" for i in range(n)]
    sqft = np.round(rng.normal(1950, 580, size=n).clip(650, 4600), 0)
    bedrooms = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.08, 0.24, 0.38, 0.22, 0.08]).astype(float)
    bathrooms = np.clip(bedrooms - rng.choice([0, 0.5, 1], size=n, p=[0.4, 0.3, 0.3]), 1, 5)
    age_years = np.round(rng.exponential(22, size=n).clip(0, 110), 0)
    neighborhood = rng.choice(
        ["downtown", "riverside", "oakridge", "harbor", "westside"],
        size=n,
        p=[0.22, 0.21, 0.24, 0.16, 0.17],
    )
    condition = rng.choice(["fair", "good", "excellent"], size=n, p=[0.2, 0.52, 0.28])
    has_garage = rng.choice(["yes", "no"], size=n, p=[0.68, 0.32])
    lot_size_sqft = np.round(sqft * rng.uniform(1.8, 4.8, size=n), 0)

    neighborhood_premium = {
        "downtown": 95000,
        "riverside": 55000,
        "oakridge": 28000,
        "harbor": 78000,
        "westside": 15000,
    }
    condition_adj = {"fair": -32000, "good": 0, "excellent": 48000}

    price = (
        75000
        + 165 * sqft
        + 18000 * bedrooms
        + 24000 * bathrooms
        - 1350 * age_years
        + 4.5 * lot_size_sqft
        + np.array([neighborhood_premium[x] for x in neighborhood])
        + np.array([condition_adj[x] for x in condition])
        + np.where(has_garage == "yes", 21000, 0)
        + rng.normal(0, 28000, size=n)
    )
    price = np.round(np.maximum(price, 85000), -2)

    df = pd.DataFrame(
        {
            "listing_id": listing_id,
            "sqft": sqft,
            "lot_size_sqft": lot_size_sqft,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "age_years": age_years,
            "neighborhood": neighborhood,
            "condition": condition,
            "has_garage": has_garage,
            "sale_price": price,
        }
    )

    df.loc[rng.choice(n, size=15, replace=False), "lot_size_sqft"] = np.nan
    df.loc[rng.choice(n, size=10, replace=False), "age_years"] = np.nan
    df.loc[rng.choice(n, size=9, replace=False), "condition"] = np.nan
    df = pd.concat([df, df.iloc[[12]]], ignore_index=True)
    return df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clf = create_classification_sample()
    reg = create_regression_sample()
    clf.to_csv(OUT_DIR / "classification_sample.csv", index=False)
    reg.to_csv(OUT_DIR / "regression_sample.csv", index=False)
    print(f"Wrote classification_sample.csv ({len(clf)} rows) and regression_sample.csv ({len(reg)} rows) to {OUT_DIR}")


if __name__ == "__main__":
    main()
