"""
Reports Routes - Retrieve and download audit reports
"""

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
import os
import json

from api.config import settings

router = APIRouter()


@router.get("/{report_id}", summary="Get full audit report")
async def get_report(report_id: str):
    """
    Retrieve a completed bias audit report by its ID.
    Returns the full JSON report with plain-language explanations.
    """
    report_path = os.path.join(settings.REPORTS_DIR, f"{report_id}.json")
    
    if not os.path.exists(report_path):
        raise HTTPException(
            status_code=404,
            detail=f"Report '{report_id}' not found. It may have expired or the ID is incorrect."
        )
    
    with open(report_path, 'r') as f:
        report = json.load(f)
    
    return report


@router.get("/{report_id}/summary", summary="Get plain-language summary")
async def get_report_summary(report_id: str):
    """
    Returns only the plain-language summary section of the report.
    Designed for non-technical stakeholders.
    """
    report_path = os.path.join(settings.REPORTS_DIR, f"{report_id}.json")
    
    if not os.path.exists(report_path):
        raise HTTPException(status_code=404, detail=f"Report '{report_id}' not found")
    
    with open(report_path, 'r') as f:
        report = json.load(f)
    
    return {
        "report_id": report_id,
        "organization": report.get("organization_name"),
        "audit_date": report.get("audit_date"),
        "overall_verdict": report.get("overall_verdict"),
        "risk_level": report.get("risk_level"),
        "summary": report.get("executive_summary"),
        "key_findings": report.get("key_findings"),
        "recommendations": report.get("recommendations"),
        "flags": report.get("bias_flags"),
    }


@router.get("/{report_id}/download", summary="Download report as JSON file")
async def download_report(report_id: str):
    """Download the full report as a JSON file."""
    report_path = os.path.join(settings.REPORTS_DIR, f"{report_id}.json")
    
    if not os.path.exists(report_path):
        raise HTTPException(status_code=404, detail=f"Report '{report_id}' not found")
    
    return FileResponse(
        path=report_path,
        media_type="application/json",
        filename=f"biasaudit-report-{report_id[:8]}.json"
    )


@router.delete("/{report_id}", summary="Delete a report")
async def delete_report(report_id: str):
    """Delete a report and its associated data."""
    report_path = os.path.join(settings.REPORTS_DIR, f"{report_id}.json")
    
    if not os.path.exists(report_path):
        raise HTTPException(status_code=404, detail=f"Report '{report_id}' not found")
    
    os.remove(report_path)
    return {"message": f"Report '{report_id}' deleted successfully"}
