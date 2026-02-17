"""
Tests for BiasAuditEngine

Run with: pytest tests/test_bias_engine.py -v
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.bias_engine import BiasAuditEngine


@pytest.fixture
def biased_hiring_data():
    """Synthetic hiring dataset with clear gender bias."""
    np.random.seed(42)
    n = 500
    
    data = {
        "gender": np.random.choice(["male", "female"], n, p=[0.5, 0.5]),
        "race": np.random.choice(["white", "black", "hispanic", "asian"], n),
        "age_group": np.random.choice(["18-30", "31-45", "46-60"], n),
        "years_experience": np.random.randint(0, 20, n),
    }
    df = pd.DataFrame(data)
    
    # Introduce bias: males hired at 60%, females at 30%
    def assign_outcome(row):
        base_rate = 0.60 if row["gender"] == "male" else 0.30
        return int(np.random.random() < base_rate)
    
    df["hired"] = df.apply(assign_outcome, axis=1)
    return df


@pytest.fixture
def fair_data():
    """Synthetic dataset with no significant bias."""
    np.random.seed(99)
    n = 500
    
    df = pd.DataFrame({
        "gender": np.random.choice(["male", "female"], n),
        "outcome": np.random.choice([0, 1], n, p=[0.4, 0.6]),
    })
    return df


@pytest.fixture
def loan_data():
    """Synthetic loan approval dataset with racial bias."""
    np.random.seed(7)
    n = 800
    
    data = {
        "race": np.random.choice(["white", "black", "hispanic"], n, p=[0.5, 0.3, 0.2]),
        "gender": np.random.choice(["male", "female"], n),
        "income_bracket": np.random.choice(["low", "medium", "high"], n),
    }
    df = pd.DataFrame(data)
    
    # Bias: white applicants approved 70%, black 40%, hispanic 50%
    approval_rates = {"white": 0.70, "black": 0.40, "hispanic": 0.50}
    df["approved"] = df["race"].map(lambda r: int(np.random.random() < approval_rates[r]))
    
    return df


class TestBiasEngineInit:
    def test_basic_init(self, biased_hiring_data):
        engine = BiasAuditEngine(
            df=biased_hiring_data,
            target_column="hired",
            sensitive_attributes=["gender"]
        )
        assert engine is not None
    
    def test_missing_target_column_raises(self, biased_hiring_data):
        with pytest.raises(ValueError, match="not found in dataset"):
            BiasAuditEngine(
                df=biased_hiring_data,
                target_column="nonexistent_column",
                sensitive_attributes=["gender"]
            )
    
    def test_missing_sensitive_attr_raises(self, biased_hiring_data):
        with pytest.raises(ValueError, match="not found in dataset"):
            BiasAuditEngine(
                df=biased_hiring_data,
                target_column="hired",
                sensitive_attributes=["nonexistent_attr"]
            )


class TestDisparateImpact:
    def test_detects_gender_bias(self, biased_hiring_data):
        engine = BiasAuditEngine(
            df=biased_hiring_data,
            target_column="hired",
            sensitive_attributes=["gender"],
            use_case="hiring"
        )
        results = engine.run()
        
        gender_analysis = results["attribute_analyses"]["gender"]
        metrics = gender_analysis["metrics"]
        
        # Should detect disparate impact
        assert metrics["disparate_impact"] < 0.8
        assert not metrics["disparate_impact_passes_80_rule"]
    
    def test_detects_racial_bias_loans(self, loan_data):
        engine = BiasAuditEngine(
            df=loan_data,
            target_column="approved",
            sensitive_attributes=["race"],
            use_case="lending"
        )
        results = engine.run()
        
        race_analysis = results["attribute_analyses"]["race"]
        
        # Should flag bias
        assert len(race_analysis["flags"]) > 0
        assert results["risk_level"] in {"HIGH", "CRITICAL", "MEDIUM"}
    
    def test_no_bias_flag_for_fair_data(self, fair_data):
        engine = BiasAuditEngine(
            df=fair_data,
            target_column="outcome",
            sensitive_attributes=["gender"]
        )
        results = engine.run()
        
        gender_metrics = results["attribute_analyses"]["gender"]["metrics"]
        # Fair data should pass the 80% rule (with some tolerance for randomness)
        assert gender_metrics["disparate_impact"] > 0.65


class TestStatisticalSignificance:
    def test_significant_bias_detected(self, biased_hiring_data):
        engine = BiasAuditEngine(
            df=biased_hiring_data,
            target_column="hired",
            sensitive_attributes=["gender"]
        )
        results = engine.run()
        
        metrics = results["attribute_analyses"]["gender"]["metrics"]
        assert metrics["statistically_significant"] == True
        assert metrics["p_value"] < 0.05
    
    def test_p_value_in_range(self, biased_hiring_data):
        engine = BiasAuditEngine(
            df=biased_hiring_data,
            target_column="hired",
            sensitive_attributes=["gender"]
        )
        results = engine.run()
        
        p = results["attribute_analyses"]["gender"]["metrics"]["p_value"]
        assert 0 <= p <= 1


class TestIntersectionalAnalysis:
    def test_intersectional_with_two_attributes(self, biased_hiring_data):
        engine = BiasAuditEngine(
            df=biased_hiring_data,
            target_column="hired",
            sensitive_attributes=["gender", "race"]
        )
        results = engine.run()
        
        assert "intersectional_analyses" in results
        assert len(results["intersectional_analyses"]) > 0
    
    def test_no_intersectional_with_one_attribute(self, biased_hiring_data):
        engine = BiasAuditEngine(
            df=biased_hiring_data,
            target_column="hired",
            sensitive_attributes=["gender"]
        )
        results = engine.run()
        
        assert results["intersectional_analyses"] == {}


class TestRiskLevel:
    def test_biased_data_not_low_risk(self, biased_hiring_data):
        engine = BiasAuditEngine(
            df=biased_hiring_data,
            target_column="hired",
            sensitive_attributes=["gender", "race"]
        )
        results = engine.run()
        
        assert results["risk_level"] != "LOW"
    
    def test_risk_levels_valid(self, biased_hiring_data):
        engine = BiasAuditEngine(
            df=biased_hiring_data,
            target_column="hired",
            sensitive_attributes=["gender"]
        )
        results = engine.run()
        
        valid_levels = {"LOW", "LOW-MEDIUM", "MEDIUM", "HIGH", "CRITICAL"}
        assert results["risk_level"] in valid_levels


class TestPlainExplanations:
    def test_plain_explanation_generated(self, biased_hiring_data):
        engine = BiasAuditEngine(
            df=biased_hiring_data,
            target_column="hired",
            sensitive_attributes=["gender"],
            use_case="hiring"
        )
        results = engine.run()
        
        explanation = results["attribute_analyses"]["gender"]["plain_explanation"]
        assert isinstance(explanation, str)
        assert len(explanation) > 50
        assert "gender" in explanation.lower()


class TestDataFormats:
    def test_string_binary_target(self):
        df = pd.DataFrame({
            "gender": ["male", "female"] * 100,
            "outcome": ["yes", "no"] * 100,
        })
        engine = BiasAuditEngine(
            df=df,
            target_column="outcome",
            sensitive_attributes=["gender"]
        )
        results = engine.run()
        assert results is not None
    
    def test_custom_positive_outcome(self):
        df = pd.DataFrame({
            "gender": ["male", "female"] * 100,
            "decision": ["approved", "denied"] * 50 + ["denied", "approved"] * 50,
        })
        engine = BiasAuditEngine(
            df=df,
            target_column="decision",
            sensitive_attributes=["gender"],
            positive_outcome="approved"
        )
        results = engine.run()
        assert results is not None
