"""Creates a deliberately MESSY fake customer-churn dataset for testing ADSA.

Problems we plant on purpose (so the agent has something to find):
missing values, an ID column, a constant column, and duplicate rows.
(The churn target is roughly balanced; an imbalanced dataset will be tested later.)
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 1000

tenure = rng.integers(1, 72, n)
monthly = rng.normal(70, 25, n).clip(20, 150).round(2)
contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
support_calls = rng.poisson(2, n)

# churn is more likely with short tenure, high bill, month-to-month contract
logit = -1.0 - 0.04 * tenure + 0.02 * monthly + 0.8 * (contract == "Month-to-month") + 0.15 * support_calls
churn = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

df = pd.DataFrame({
    "customer_id": [f"CUST{i:05d}" for i in range(n)],      # ID column (useless for modeling)
    "tenure_months": tenure,
    "monthly_charges": monthly,
    "contract": contract,
    "support_calls": support_calls,
    "country": "Pakistan",                                  # constant column
    "churn": churn,
})

# plant missing values
df.loc[rng.choice(n, 80, replace=False), "monthly_charges"] = np.nan
df.loc[rng.choice(n, 50, replace=False), "contract"] = np.nan
# plant duplicates
df = pd.concat([df, df.sample(15, random_state=1)], ignore_index=True)

df.to_csv("data/sample_churn.csv", index=False)
print(f"Saved data/sample_churn.csv  shape={df.shape}  churn rate={df['churn'].mean():.1%}")
