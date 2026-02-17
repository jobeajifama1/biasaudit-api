"""
Generate sample datasets for BiasAudit API testing.
Run: python examples/generate_sample_data.py
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)
os.makedirs("examples/sample_data", exist_ok=True)

# ── Sample 1: Hiring with gender + race bias ──────────────────
n = 500
df_hiring = pd.DataFrame({
    "applicant_id": range(1, n+1),
    "gender": np.random.choice(["male", "female"], n),
    "race": np.random.choice(["white", "black", "hispanic", "asian"], n),
    "age_group": np.random.choice(["under_30", "30_to_45", "over_45"], n),
    "years_experience": np.random.randint(0, 20, n),
})

def hire(row):
    rate = 0.65 if row["gender"] == "male" else 0.35
    rate *= {"white": 1.0, "asian": 0.9, "hispanic": 0.75, "black": 0.65}[row["race"]]
    return int(np.random.random() < rate)

df_hiring["hired"] = df_hiring.apply(hire, axis=1)
df_hiring.to_csv("examples/sample_data/hiring_biased.csv", index=False)
print("✅ Created: examples/sample_data/hiring_biased.csv")

# ── Sample 2: Loan approvals with racial bias ─────────────────
n = 600
df_loans = pd.DataFrame({
    "applicant_id": range(1, n+1),
    "race": np.random.choice(["white", "black", "hispanic"], n, p=[0.5, 0.3, 0.2]),
    "gender": np.random.choice(["male", "female"], n),
    "income_bracket": np.random.choice(["low", "medium", "high"], n),
    "credit_band": np.random.choice(["poor", "fair", "good", "excellent"], n),
})

rates = {"white": 0.72, "black": 0.42, "hispanic": 0.55}
df_loans["loan_approved"] = df_loans["race"].map(lambda r: int(np.random.random() < rates[r]))
df_loans.to_csv("examples/sample_data/loan_approvals.csv", index=False)
print("✅ Created: examples/sample_data/loan_approvals.csv")

# ── Sample 3: Fair/unbiased dataset ─────────────────────────
n = 400
df_fair = pd.DataFrame({
    "user_id": range(1, n+1),
    "gender": np.random.choice(["male", "female", "non_binary"], n),
    "age_group": np.random.choice(["18_25", "26_40", "41_60", "60_plus"], n),
    "region": np.random.choice(["north", "south", "east", "west"], n),
    "content_flagged": np.random.choice([0, 1], n, p=[0.7, 0.3]),
})
df_fair.to_csv("examples/sample_data/content_moderation_fair.csv", index=False)
print("✅ Created: examples/sample_data/content_moderation_fair.csv")

print("\nAll sample datasets created in examples/sample_data/")
print("Use these files to test the /api/v1/audit/quick endpoint.")
