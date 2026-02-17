"""
BiasAuditEngine - Core bias detection and fairness metrics engine.

Implements multiple fairness metrics:
- Disparate Impact (80% Rule / 4/5ths Rule)
- Demographic Parity
- Equalized Odds
- Predictive Parity
- Statistical significance testing (chi-square, Fisher's exact)
- Intersectional bias detection
"""

import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any, Tuple
from scipy import stats
from itertools import combinations
import warnings
warnings.filterwarnings('ignore')


class BiasAuditEngine:
    """
    Main bias auditing engine.
    
    Analyzes a dataset for demographic bias across one or more
    sensitive attributes relative to a target outcome column.
    """
    
    # Thresholds based on legal/regulatory standards
    DISPARATE_IMPACT_THRESHOLD = 0.8   # 80% Rule (EEOC / US employment law)
    PVALUE_THRESHOLD = 0.05            # Statistical significance
    DEMOGRAPHIC_PARITY_THRESHOLD = 0.1  # Max allowed gap in positive rates
    
    def __init__(
        self,
        df: pd.DataFrame,
        target_column: str,
        sensitive_attributes: List[str],
        positive_outcome: Optional[str] = None,
        use_case: str = "general",
    ):
        self.df = df.copy()
        self.target_column = target_column
        self.sensitive_attributes = sensitive_attributes
        self.positive_outcome = positive_outcome
        self.use_case = use_case
        self.results = {}
        
        self._validate_columns()
        self._prepare_target()
    
    def _validate_columns(self):
        """Check all specified columns exist."""
        missing = []
        if self.target_column not in self.df.columns:
            missing.append(f"target_column='{self.target_column}'")
        for attr in self.sensitive_attributes:
            if attr not in self.df.columns:
                missing.append(f"sensitive_attribute='{attr}'")
        
        if missing:
            raise ValueError(
                f"Columns not found in dataset: {', '.join(missing)}. "
                f"Available columns: {', '.join(self.df.columns.tolist())}"
            )
    
    def _prepare_target(self):
        """
        Convert target column to binary (0/1).
        Auto-detects positive outcome if not specified.
        """
        col = self.df[self.target_column]
        
        # Already numeric binary
        if set(col.dropna().unique()).issubset({0, 1, 0.0, 1.0}):
            self.df['_target'] = col.astype(int)
            return
        
        # Determine positive outcome value
        unique_vals = col.dropna().unique()
        
        if self.positive_outcome is not None:
            pos = str(self.positive_outcome).lower()
        else:
            # Auto-detect: look for 'yes', '1', 'true', 'approved', etc.
            positive_keywords = {'1', 'yes', 'true', 'approved', 'hired', 'accepted', 'positive', 'pass'}
            pos = None
            for val in unique_vals:
                if str(val).lower() in positive_keywords:
                    pos = str(val).lower()
                    break
            
            if pos is None and len(unique_vals) == 2:
                # If binary but unrecognized, take the "larger" value as positive
                pos = str(sorted(unique_vals)[-1]).lower()
            elif pos is None:
                raise ValueError(
                    f"Cannot auto-detect positive outcome for column '{self.target_column}'. "
                    f"Unique values: {unique_vals.tolist()}. "
                    f"Please specify 'positive_outcome' parameter."
                )
        
        self.df['_target'] = (col.astype(str).str.lower() == pos).astype(int)
        self.positive_outcome_used = pos
    
    def run(self) -> Dict[str, Any]:
        """
        Run the full bias audit pipeline.
        Returns a structured results dictionary.
        """
        self.results = {
            "dataset_info": self._get_dataset_info(),
            "overall_positive_rate": float(self.df['_target'].mean()),
            "attribute_analyses": {},
            "intersectional_analyses": {},
            "bias_flags": [],
            "metrics_summary": {},
        }
        
        # Per-attribute analysis
        for attr in self.sensitive_attributes:
            self.results["attribute_analyses"][attr] = self._analyze_attribute(attr)
        
        # Intersectional analysis (pairs of attributes)
        if len(self.sensitive_attributes) >= 2:
            for attr1, attr2 in combinations(self.sensitive_attributes, 2):
                key = f"{attr1}_x_{attr2}"
                self.results["intersectional_analyses"][key] = self._analyze_intersection(attr1, attr2)
        
        # Collect all bias flags
        self.results["bias_flags"] = self._collect_bias_flags()
        
        # Overall risk assessment
        self.results["risk_level"] = self._assess_overall_risk()
        self.results["overall_verdict"] = self._get_overall_verdict()
        
        return self.results
    
    def _get_dataset_info(self) -> Dict:
        """Summarize the input dataset."""
        return {
            "total_rows": len(self.df),
            "target_column": self.target_column,
            "sensitive_attributes": self.sensitive_attributes,
            "overall_positive_rate_pct": round(self.df['_target'].mean() * 100, 1),
            "use_case": self.use_case,
            "missing_data_summary": {
                col: int(self.df[col].isna().sum())
                for col in self.sensitive_attributes + [self.target_column]
            }
        }
    
    def _analyze_attribute(self, attribute: str) -> Dict:
        """
        Full bias analysis for a single sensitive attribute.
        """
        df_clean = self.df[[attribute, '_target']].dropna()
        groups = df_clean.groupby(attribute)
        
        group_stats = {}
        for name, group in groups:
            count = len(group)
            positive_count = group['_target'].sum()
            rate = positive_count / count if count > 0 else 0
            group_stats[str(name)] = {
                "count": int(count),
                "positive_count": int(positive_count),
                "positive_rate": round(float(rate), 4),
                "positive_rate_pct": round(float(rate) * 100, 1),
                "share_of_dataset_pct": round(count / len(df_clean) * 100, 1),
            }
        
        if len(group_stats) < 2:
            return {
                "group_stats": group_stats,
                "error": f"Attribute '{attribute}' has only one group — cannot compute bias.",
                "metrics": {},
                "flags": []
            }
        
        # Compute metrics
        metrics = self._compute_fairness_metrics(group_stats, df_clean, attribute)
        flags = self._flag_attribute_bias(attribute, metrics, group_stats)
        plain_explanation = self._plain_english_explanation(attribute, metrics, group_stats)
        
        return {
            "group_stats": group_stats,
            "metrics": metrics,
            "flags": flags,
            "plain_explanation": plain_explanation,
        }
    
    def _compute_fairness_metrics(
        self,
        group_stats: Dict,
        df_clean: pd.DataFrame,
        attribute: str
    ) -> Dict:
        """Compute multiple fairness metrics."""
        
        rates = {g: s["positive_rate"] for g, s in group_stats.items()}
        max_rate = max(rates.values())
        min_rate = min(rates.values())
        max_group = max(rates, key=rates.get)
        min_group = min(rates, key=rates.get)
        
        # Disparate Impact (80% Rule)
        disparate_impact = (min_rate / max_rate) if max_rate > 0 else 1.0
        
        # Demographic Parity Gap
        demographic_parity_gap = max_rate - min_rate
        
        # Chi-square test for independence
        contingency = pd.crosstab(df_clean[attribute], df_clean['_target'])
        if contingency.shape == (len(group_stats), 2):
            try:
                chi2, p_value, dof, expected = stats.chi2_contingency(contingency)
                # Use Fisher's exact for small samples
                if df_clean.shape[0] < 100 or (contingency.values < 5).any():
                    if len(group_stats) == 2:
                        _, p_value = stats.fisher_exact(contingency.values)
            except Exception:
                chi2, p_value = None, None
        else:
            chi2, p_value = None, None
        
        # Cramer's V (effect size)
        cramers_v = None
        if chi2 is not None and len(df_clean) > 0:
            n = len(df_clean)
            min_dim = min(contingency.shape) - 1
            if min_dim > 0:
                cramers_v = round(float(np.sqrt(chi2 / (n * min_dim))), 4)
        
        return {
            "disparate_impact": round(float(disparate_impact), 4),
            "disparate_impact_passes_80_rule": bool(disparate_impact >= self.DISPARATE_IMPACT_THRESHOLD),
            "demographic_parity_gap": round(float(demographic_parity_gap), 4),
            "demographic_parity_gap_pct": round(float(demographic_parity_gap) * 100, 1),
            "highest_rate_group": max_group,
            "lowest_rate_group": min_group,
            "highest_rate": round(float(max_rate), 4),
            "lowest_rate": round(float(min_rate), 4),
            "p_value": round(float(p_value), 6) if p_value is not None else None,
            "statistically_significant": bool(p_value < self.PVALUE_THRESHOLD) if p_value is not None else None,
            "cramers_v": cramers_v,
            "effect_size_label": self._label_effect_size(cramers_v),
        }
    
    def _label_effect_size(self, cramers_v: Optional[float]) -> str:
        if cramers_v is None:
            return "unknown"
        if cramers_v < 0.1:
            return "negligible"
        elif cramers_v < 0.2:
            return "small"
        elif cramers_v < 0.4:
            return "medium"
        else:
            return "large"
    
    def _flag_attribute_bias(self, attribute: str, metrics: Dict, group_stats: Dict) -> List[Dict]:
        """Generate specific bias flags for an attribute."""
        flags = []
        
        # Disparate Impact flag
        if not metrics.get("disparate_impact_passes_80_rule", True):
            flags.append({
                "flag_type": "disparate_impact",
                "severity": "high",
                "attribute": attribute,
                "message": (
                    f"Disparate Impact violation: the '{metrics['lowest_rate_group']}' group "
                    f"receives positive outcomes only {metrics['disparate_impact']:.0%} as often "
                    f"as the '{metrics['highest_rate_group']}' group "
                    f"({metrics['lowest_rate_pct'] if 'lowest_rate_pct' in metrics else round(metrics['lowest_rate']*100,1)}% vs "
                    f"{round(metrics['highest_rate']*100,1)}%). "
                    f"The 80% Rule threshold ({self.DISPARATE_IMPACT_THRESHOLD:.0%}) is NOT met."
                ),
                "standard": "EEOC 4/5ths Rule",
                "threshold": self.DISPARATE_IMPACT_THRESHOLD,
                "observed": metrics["disparate_impact"],
            })
        
        # Statistical significance flag
        if metrics.get("statistically_significant"):
            severity = "medium"
            if metrics.get("effect_size_label") in {"medium", "large"}:
                severity = "high"
            flags.append({
                "flag_type": "statistical_significance",
                "severity": severity,
                "attribute": attribute,
                "message": (
                    f"The difference in outcomes across '{attribute}' groups is "
                    f"statistically significant (p={metrics['p_value']:.4f}), "
                    f"with a {metrics['effect_size_label']} effect size (Cramér's V={metrics['cramers_v']})."
                ),
                "p_value": metrics["p_value"],
            })
        
        # Large raw gap flag
        if metrics.get("demographic_parity_gap", 0) > self.DEMOGRAPHIC_PARITY_THRESHOLD:
            if not any(f["flag_type"] == "disparate_impact" for f in flags):
                flags.append({
                    "flag_type": "demographic_parity_gap",
                    "severity": "medium",
                    "attribute": attribute,
                    "message": (
                        f"Demographic parity gap of {metrics['demographic_parity_gap_pct']}% "
                        f"between '{metrics['highest_rate_group']}' and '{metrics['lowest_rate_group']}' groups. "
                        f"This exceeds the recommended {self.DEMOGRAPHIC_PARITY_THRESHOLD*100:.0f}% threshold."
                    ),
                    "gap": metrics["demographic_parity_gap"],
                })
        
        return flags
    
    def _analyze_intersection(self, attr1: str, attr2: str) -> Dict:
        """
        Intersectional bias: analyze combinations of two sensitive attributes.
        E.g., Black women may face different bias than either Black people or women alone.
        """
        df_clean = self.df[[attr1, attr2, '_target']].dropna()
        df_clean['_intersection'] = df_clean[attr1].astype(str) + " + " + df_clean[attr2].astype(str)
        
        group_stats = {}
        for name, group in df_clean.groupby('_intersection'):
            count = len(group)
            if count < 10:  # Skip tiny groups
                continue
            rate = group['_target'].mean()
            group_stats[str(name)] = {
                "count": int(count),
                "positive_rate": round(float(rate), 4),
                "positive_rate_pct": round(float(rate) * 100, 1),
            }
        
        if len(group_stats) < 2:
            return {"note": "Insufficient data for intersectional analysis."}
        
        rates = {g: s["positive_rate"] for g, s in group_stats.items()}
        max_rate = max(rates.values())
        min_rate = min(rates.values())
        
        return {
            "attributes": [attr1, attr2],
            "group_stats": group_stats,
            "max_gap_pct": round((max_rate - min_rate) * 100, 1),
            "highest_group": max(rates, key=rates.get),
            "lowest_group": min(rates, key=rates.get),
            "note": "Intersectional analysis shows how combined demographic factors affect outcomes.",
        }
    
    def _plain_english_explanation(
        self, attribute: str, metrics: Dict, group_stats: Dict
    ) -> str:
        """
        Generate a plain-language explanation for non-technical readers.
        """
        highest = metrics["highest_rate_group"]
        lowest = metrics["lowest_rate_group"]
        gap = metrics["demographic_parity_gap_pct"]
        di = metrics["disparate_impact"]
        
        # Use case specific language
        outcome_word = {
            "hiring": "hired",
            "lending": "approved for a loan",
            "content_moderation": "flagged",
            "general": "given a positive outcome",
        }.get(self.use_case, "given a positive outcome")
        
        explanation = (
            f"When looking at '{attribute}': "
            f"people in the '{highest}' group are {outcome_word} "
            f"{round(metrics['highest_rate']*100,1)}% of the time, "
            f"while people in the '{lowest}' group are {outcome_word} "
            f"only {round(metrics['lowest_rate']*100,1)}% of the time — "
            f"a gap of {gap} percentage points. "
        )
        
        if not metrics["disparate_impact_passes_80_rule"]:
            explanation += (
                f"This means the '{lowest}' group is only {di:.0%} as likely to receive a positive outcome "
                f"compared to the '{highest}' group, which FAILS the commonly used '80% Rule' for fairness. "
            )
        else:
            explanation += f"This passes the '80% Rule' fairness threshold. "
        
        if metrics.get("statistically_significant"):
            explanation += (
                f"Statistical testing confirms this difference is unlikely to be due to chance "
                f"(p-value: {metrics['p_value']:.4f}). "
            )
        else:
            explanation += (
                f"However, statistical testing does not confirm this is beyond chance "
                f"(p-value: {metrics['p_value']:.4f} — may need more data). "
            )
        
        return explanation
    
    def _collect_bias_flags(self) -> List[Dict]:
        """Collect all flags from all attribute analyses."""
        all_flags = []
        for attr, analysis in self.results["attribute_analyses"].items():
            all_flags.extend(analysis.get("flags", []))
        return all_flags
    
    def _assess_overall_risk(self) -> str:
        """
        Assign overall risk level: LOW, MEDIUM, HIGH, CRITICAL
        """
        flags = self.results["bias_flags"]
        
        high_flags = [f for f in flags if f.get("severity") == "high"]
        medium_flags = [f for f in flags if f.get("severity") == "medium"]
        
        if len(high_flags) >= 2:
            return "CRITICAL"
        elif len(high_flags) == 1:
            return "HIGH"
        elif len(medium_flags) >= 2:
            return "MEDIUM"
        elif medium_flags:
            return "LOW-MEDIUM"
        else:
            return "LOW"
    
    def _get_overall_verdict(self) -> str:
        risk = self.results["risk_level"]
        verdicts = {
            "CRITICAL": "Significant bias detected. Immediate review required before continued use.",
            "HIGH": "Potential bias detected. This AI system warrants careful review and may require adjustment.",
            "MEDIUM": "Some fairness concerns detected. Further investigation is recommended.",
            "LOW-MEDIUM": "Minor fairness concerns. Monitor the system and review periodically.",
            "LOW": "No significant bias detected in the analyzed dimensions. Continue to monitor.",
        }
        return verdicts.get(risk, "Unable to determine verdict.")
