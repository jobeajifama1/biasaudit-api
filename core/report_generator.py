"""
Report Generator - Transforms raw bias analysis results into
structured, human-readable audit reports.
"""

import json
import os
from datetime import datetime
from typing import Dict, Any, Optional

from api.config import settings


def generate_report(
    results: Dict[str, Any],
    organization_name: str = "Your Organization",
    save: bool = True,
    report_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generate a complete, structured audit report from raw bias results.
    
    Includes:
    - Executive summary in plain language
    - Per-attribute findings
    - Intersectional analysis
    - Actionable recommendations
    - Technical metrics appendix
    """
    
    report = {
        "report_id": report_id,
        "organization_name": organization_name,
        "audit_date": datetime.utcnow().isoformat(),
        "generated_by": "BiasAudit API v1.0.0",
        "dataset_info": results["dataset_info"],
        
        # Top-level verdict
        "risk_level": results["risk_level"],
        "overall_verdict": results["overall_verdict"],
        
        # Human-readable sections
        "executive_summary": _build_executive_summary(results),
        "key_findings": _build_key_findings(results),
        "detailed_findings": _build_detailed_findings(results),
        "intersectional_findings": _build_intersectional_findings(results),
        "recommendations": _build_recommendations(results),
        
        # Machine-readable data
        "bias_flags": results["bias_flags"],
        "raw_metrics": _build_raw_metrics(results),
        
        # Methodology note
        "methodology": _get_methodology_note(),
        
        # Limitations
        "limitations": _get_limitations(results),
    }
    
    if save and report_id:
        _save_report(report, report_id)
    
    return report


def _build_executive_summary(results: Dict) -> str:
    """Plain-language executive summary for non-technical stakeholders."""
    
    info = results["dataset_info"]
    risk = results["risk_level"]
    flags = results["bias_flags"]
    attrs = info["sensitive_attributes"]
    n = info["total_rows"]
    
    high_flags = [f for f in flags if f.get("severity") == "high"]
    
    summary = (
        f"This audit analyzed {n:,} records from {info['use_case'].replace('_', ' ')} data, "
        f"examining the '{info['target_column']}' outcome across "
        f"{len(attrs)} demographic attribute(s): {', '.join(attrs)}. "
        f"\n\n"
        f"Overall risk level: {risk}. "
        f"{results['overall_verdict']}"
    )
    
    if high_flags:
        summary += (
            f"\n\n{len(high_flags)} high-severity bias issue(s) were identified. "
            f"The most critical finding: {high_flags[0]['message']}"
        )
    elif not flags:
        summary += (
            f"\n\nNo significant bias patterns were detected across the analyzed dimensions. "
            f"This does not guarantee the absence of bias — it means no bias was detected "
            f"in the data provided. Continued monitoring is recommended."
        )
    
    return summary


def _build_key_findings(results: Dict) -> list:
    """Bullet-point key findings for the report header."""
    findings = []
    
    for attr, analysis in results["attribute_analyses"].items():
        metrics = analysis.get("metrics", {})
        if not metrics:
            continue
        
        findings.append({
            "attribute": attr,
            "finding": analysis.get("plain_explanation", ""),
            "passes_80_rule": metrics.get("disparate_impact_passes_80_rule"),
            "risk": "HIGH" if any(f["severity"] == "high" for f in analysis.get("flags", [])) else
                    "MEDIUM" if any(f["severity"] == "medium" for f in analysis.get("flags", [])) else "LOW",
        })
    
    return findings


def _build_detailed_findings(results: Dict) -> Dict:
    """Detailed per-attribute findings."""
    detailed = {}
    
    for attr, analysis in results["attribute_analyses"].items():
        metrics = analysis.get("metrics", {})
        group_stats = analysis.get("group_stats", {})
        flags = analysis.get("flags", [])
        
        detailed[attr] = {
            "plain_explanation": analysis.get("plain_explanation", ""),
            "group_breakdown": group_stats,
            "fairness_metrics": {
                "disparate_impact": metrics.get("disparate_impact"),
                "passes_80_rule": metrics.get("disparate_impact_passes_80_rule"),
                "demographic_parity_gap_pct": metrics.get("demographic_parity_gap_pct"),
                "statistically_significant": metrics.get("statistically_significant"),
                "p_value": metrics.get("p_value"),
                "effect_size": metrics.get("effect_size_label"),
            },
            "issues_found": flags,
        }
    
    return detailed


def _build_intersectional_findings(results: Dict) -> list:
    """Intersectional analysis findings."""
    findings = []
    
    for key, analysis in results.get("intersectional_analyses", {}).items():
        if "note" in analysis and "Insufficient" in analysis.get("note", ""):
            continue
        
        if "max_gap_pct" in analysis:
            severity = "HIGH" if analysis["max_gap_pct"] > 20 else "MEDIUM" if analysis["max_gap_pct"] > 10 else "LOW"
            findings.append({
                "combination": " × ".join(analysis.get("attributes", key.split("_x_"))),
                "max_gap_pct": analysis["max_gap_pct"],
                "highest_group": analysis.get("highest_group"),
                "lowest_group": analysis.get("lowest_group"),
                "severity": severity,
                "note": (
                    f"When combining these two demographic factors, the group with the highest "
                    f"positive rate ({analysis.get('highest_group')}) differs from the lowest "
                    f"({analysis.get('lowest_group')}) by {analysis['max_gap_pct']} percentage points."
                ),
            })
    
    return findings


def _build_recommendations(results: Dict) -> list:
    """Generate actionable recommendations based on findings."""
    recommendations = []
    flags = results["bias_flags"]
    risk = results["risk_level"]
    
    # Universal recommendation
    recommendations.append({
        "priority": "ONGOING",
        "category": "Monitoring",
        "action": "Re-run this audit periodically (at least quarterly) and whenever the AI system is updated or retrained.",
        "rationale": "AI bias can change over time as systems are modified or as demographic distributions shift."
    })
    
    if risk in {"HIGH", "CRITICAL"}:
        recommendations.append({
            "priority": "IMMEDIATE",
            "category": "Procurement / Governance",
            "action": "Pause or restrict use of this AI system until bias concerns are formally addressed by the vendor or your organization.",
            "rationale": "High-severity disparate impact may violate anti-discrimination laws and harm affected groups."
        })
        
        recommendations.append({
            "priority": "IMMEDIATE",
            "category": "Vendor Engagement",
            "action": "Request a formal bias audit report and fairness documentation from the AI system vendor.",
            "rationale": "Vendors should be able to demonstrate their system's fairness properties and any mitigation steps taken."
        })
    
    # Attribute-specific recommendations
    for attr, analysis in results["attribute_analyses"].items():
        for flag in analysis.get("flags", []):
            if flag["flag_type"] == "disparate_impact":
                recommendations.append({
                    "priority": "HIGH",
                    "category": "Bias Mitigation",
                    "action": f"Investigate whether '{attr}' (or features correlated with it) are appropriate inputs for this AI system. Consider removing or adjusting these features.",
                    "rationale": f"The '{attr}' attribute shows disparate impact that may constitute illegal discrimination in certain jurisdictions."
                })
    
    if risk == "LOW":
        recommendations.append({
            "priority": "MEDIUM",
            "category": "Due Diligence",
            "action": "Document this audit in your AI procurement records as evidence of due diligence.",
            "rationale": "Even a clean audit result should be documented to demonstrate responsible AI governance."
        })
    
    return recommendations


def _build_raw_metrics(results: Dict) -> Dict:
    """Technical metrics appendix."""
    return {
        attr: analysis.get("metrics", {})
        for attr, analysis in results["attribute_analyses"].items()
    }


def _get_methodology_note() -> str:
    return (
        "This audit applies multiple fairness metrics to evaluate demographic bias in AI system outputs. "
        "Key metrics include: (1) Disparate Impact / 80% Rule — from EEOC employment guidelines, "
        "a group should receive positive outcomes at least 80% as often as the highest-rated group; "
        "(2) Demographic Parity Gap — the raw difference in positive outcome rates between groups; "
        "(3) Statistical Significance — chi-square or Fisher's exact test to determine whether observed "
        "differences are likely due to chance; (4) Cramér's V — effect size measure. "
        "Note: No single fairness metric is universally applicable. Multiple metrics should be considered "
        "together. This tool does not constitute legal advice."
    )


def _get_limitations(results: Dict) -> list:
    """Provide transparent limitations of this audit."""
    limitations = [
        "This audit analyzes output data only — it cannot detect bias introduced during model training.",
        "Correlation does not imply causation. Detected disparities may have legitimate explanations.",
        "This audit covers the sensitive attributes you specified. Other sources of bias may exist.",
        "Small group sizes (< 100 per group) reduce statistical reliability.",
        "Fairness metrics can conflict with each other — satisfying one may make another worse.",
    ]
    
    # Add dataset-specific limitations
    info = results.get("dataset_info", {})
    for attr in info.get("sensitive_attributes", []):
        missing = info.get("missing_data_summary", {}).get(attr, 0)
        if missing > 0:
            total = info.get("total_rows", 1)
            pct = round(missing / total * 100, 1)
            limitations.append(
                f"Attribute '{attr}' has {missing} missing values ({pct}% of data) which were excluded from analysis."
            )
    
    return limitations


def _save_report(report: Dict, report_id: str):
    """Save report as JSON file."""
    report_path = os.path.join(settings.REPORTS_DIR, f"{report_id}.json")
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, default=str)
