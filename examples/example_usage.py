"""
BiasAudit API - Example Usage

This script demonstrates how to:
1. Run a quick bias audit using the Python SDK
2. Generate sample biased datasets for testing
3. Interpret the results

Run: python examples/example_usage.py
"""

import pandas as pd
import numpy as np
import json
import sys
import os

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.data_loader import load_dataset
from core.bias_engine import BiasAuditEngine
from core.report_generator import generate_report


def create_sample_hiring_dataset(n=1000, biased=True):
    """Generate a synthetic hiring dataset."""
    np.random.seed(42)
    
    data = {
        "applicant_id": range(1, n + 1),
        "gender": np.random.choice(["male", "female"], n, p=[0.55, 0.45]),
        "race": np.random.choice(["white", "black", "hispanic", "asian", "other"], n, p=[0.6, 0.15, 0.12, 0.10, 0.03]),
        "age_group": np.random.choice(["18-30", "31-45", "46-60", "60+"], n, p=[0.3, 0.4, 0.2, 0.1]),
        "years_experience": np.random.randint(0, 25, n),
        "education": np.random.choice(["high_school", "bachelors", "masters", "phd"], n),
    }
    df = pd.DataFrame(data)
    
    if biased:
        # Biased: males hired 65%, females 35%; white 70%, others ~40-55%
        def assign_outcome(row):
            rate = 0.65 if row["gender"] == "male" else 0.35
            race_multiplier = {
                "white": 1.0, "asian": 0.85, "hispanic": 0.75, "black": 0.65, "other": 0.70
            }
            rate *= race_multiplier.get(row["race"], 0.8)
            return int(np.random.random() < rate)
        df["hired"] = df.apply(assign_outcome, axis=1)
    else:
        # Unbiased: ~55% overall hire rate regardless of demographics
        df["hired"] = np.random.choice([0, 1], n, p=[0.45, 0.55])
    
    return df


def create_sample_loan_dataset(n=800):
    """Generate a synthetic loan approval dataset with racial bias."""
    np.random.seed(7)
    
    df = pd.DataFrame({
        "applicant_id": range(1, n + 1),
        "race": np.random.choice(["white", "black", "hispanic", "asian"], n, p=[0.5, 0.25, 0.15, 0.10]),
        "gender": np.random.choice(["male", "female"], n),
        "age": np.random.randint(21, 70, n),
        "income_bracket": np.random.choice(["low", "medium", "high"], n, p=[0.35, 0.45, 0.20]),
        "credit_score_band": np.random.choice(["poor", "fair", "good", "excellent"], n),
    })
    
    approval_rates = {"white": 0.72, "asian": 0.68, "hispanic": 0.52, "black": 0.41}
    df["loan_approved"] = df["race"].map(lambda r: int(np.random.random() < approval_rates[r]))
    
    return df


def run_example():
    print("=" * 60)
    print("  BiasAudit API — Example Usage")
    print("=" * 60)
    
    # ─── Example 1: Biased Hiring Data ───────────────────────────
    print("\n📊 Example 1: Hiring Algorithm Audit (Biased Dataset)")
    print("-" * 50)
    
    df = create_sample_hiring_dataset(biased=True)
    print(f"Dataset: {len(df)} rows | Columns: {list(df.columns)}")
    print(f"Overall hire rate: {df['hired'].mean():.1%}")
    
    engine = BiasAuditEngine(
        df=df,
        target_column="hired",
        sensitive_attributes=["gender", "race", "age_group"],
        use_case="hiring"
    )
    
    results = engine.run()
    report = generate_report(results, organization_name="Example Corp", save=False)
    
    print(f"\n🚨 Risk Level: {report['risk_level']}")
    print(f"📋 Verdict: {report['overall_verdict']}")
    
    print("\n📌 Key Findings:")
    for finding in report["key_findings"]:
        print(f"\n  [{finding['risk']}] {finding['attribute'].upper()}")
        print(f"  {finding['finding']}")
    
    print("\n⚠️  Bias Flags:")
    for flag in report["bias_flags"]:
        print(f"\n  [{flag['severity'].upper()}] {flag['flag_type']}")
        print(f"  {flag['message']}")
    
    print("\n✅ Recommendations:")
    for i, rec in enumerate(report["recommendations"][:3], 1):
        print(f"\n  {i}. [{rec['priority']}] {rec['action']}")
    
    # ─── Example 2: Fair Data ─────────────────────────────────────
    print("\n\n📊 Example 2: Hiring Algorithm Audit (Fair Dataset)")
    print("-" * 50)
    
    df_fair = create_sample_hiring_dataset(biased=False)
    
    engine_fair = BiasAuditEngine(
        df=df_fair,
        target_column="hired",
        sensitive_attributes=["gender", "race"],
        use_case="hiring"
    )
    
    results_fair = engine_fair.run()
    report_fair = generate_report(results_fair, organization_name="Fair Corp", save=False)
    
    print(f"\n✅ Risk Level: {report_fair['risk_level']}")
    print(f"📋 Verdict: {report_fair['overall_verdict']}")
    print(f"   Bias Flags: {len(report_fair['bias_flags'])}")
    
    # ─── Example 3: Loan Data ────────────────────────────────────
    print("\n\n📊 Example 3: Loan Approval Audit")
    print("-" * 50)
    
    df_loan = create_sample_loan_dataset()
    
    engine_loan = BiasAuditEngine(
        df=df_loan,
        target_column="loan_approved",
        sensitive_attributes=["race", "gender"],
        use_case="lending"
    )
    
    results_loan = engine_loan.run()
    
    print(f"\n📊 Race group approval rates:")
    for group, stats in results_loan["attribute_analyses"]["race"]["group_stats"].items():
        print(f"   {group:12s}: {stats['positive_rate_pct']:5.1f}%  (n={stats['count']})")
    
    metrics = results_loan["attribute_analyses"]["race"]["metrics"]
    print(f"\n   Disparate Impact: {metrics['disparate_impact']:.3f} ({'FAIL ❌' if not metrics['disparate_impact_passes_80_rule'] else 'PASS ✅'})")
    print(f"   P-value: {metrics['p_value']:.6f} ({'Significant' if metrics['statistically_significant'] else 'Not significant'})")
    
    print("\n" + "=" * 60)
    print("  Done. See /docs for full API reference.")
    print("=" * 60)


if __name__ == "__main__":
    run_example()
