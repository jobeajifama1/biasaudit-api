"""
Audit Routes - Core bias auditing endpoints
"""

from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks, Form
from fastapi.responses import JSONResponse
from typing import List, Optional
import uuid
import os
import json
import shutil

from api.config import settings
from core.data_loader import load_dataset
from core.bias_engine import BiasAuditEngine
from core.report_generator import generate_report

router = APIRouter()

# In-memory job store (use Redis in production)
audit_jobs = {}


@router.post("/start", summary="Start a bias audit")
async def start_audit(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="Dataset file (CSV, Excel, or JSON)"),
    target_column: str = Form(..., description="The outcome/prediction column to audit (e.g., 'hired', 'loan_approved')"),
    sensitive_attributes: str = Form(..., description="Comma-separated sensitive attribute columns (e.g., 'gender,race,age')"),
    positive_outcome: Optional[str] = Form(None, description="Which value counts as a positive outcome (e.g., '1', 'approved', 'yes')"),
    use_case: Optional[str] = Form("general", description="Use case type: hiring, lending, content_moderation, general"),
    organization_name: Optional[str] = Form(None, description="Your organization name (for the report)"),
):
    """
    ## Start a Bias Audit
    
    Upload your dataset and specify which columns to analyze. 
    Returns a job ID you can use to check progress and retrieve results.
    
    ### Supported file formats
    - **CSV** (.csv)
    - **Excel** (.xlsx, .xls)
    - **JSON** (.json) — array of objects
    
    ### Example use case
    You have a hiring algorithm's output data with columns:
    `applicant_id, gender, race, age, years_experience, hired`
    
    Set `target_column=hired`, `sensitive_attributes=gender,race,age`
    """
    
    # Validate file size
    file_size = 0
    content = await file.read()
    file_size = len(content) / (1024 * 1024)  # MB
    
    if file_size > settings.MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size is {settings.MAX_FILE_SIZE_MB}MB"
        )
    
    # Validate file type
    allowed_extensions = {'.csv', '.xlsx', '.xls', '.json'}
    file_ext = os.path.splitext(file.filename)[1].lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file_ext}'. Supported: CSV, Excel, JSON"
        )
    
    # Create job
    job_id = str(uuid.uuid4())
    file_path = os.path.join(settings.UPLOAD_DIR, f"{job_id}{file_ext}")
    
    # Save uploaded file
    with open(file_path, 'wb') as f:
        f.write(content)
    
    # Parse sensitive attributes
    attributes = [a.strip() for a in sensitive_attributes.split(',') if a.strip()]
    
    # Initialize job record
    audit_jobs[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "progress": 0,
        "file_path": file_path,
        "target_column": target_column,
        "sensitive_attributes": attributes,
        "positive_outcome": positive_outcome,
        "use_case": use_case,
        "organization_name": organization_name or "Your Organization",
        "created_at": None,
        "completed_at": None,
        "error": None,
        "report_id": None,
    }
    
    # Run audit in background
    background_tasks.add_task(run_audit_job, job_id)
    
    return {
        "job_id": job_id,
        "status": "queued",
        "message": "Audit started. Use the job_id to check progress.",
        "check_status_url": f"/api/v1/audit/status/{job_id}",
        "estimated_time_seconds": 30
    }


@router.get("/status/{job_id}", summary="Check audit progress")
async def get_audit_status(job_id: str):
    """Check the status of a running audit job."""
    
    if job_id not in audit_jobs:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    
    job = audit_jobs[job_id]
    
    response = {
        "job_id": job_id,
        "status": job["status"],
        "progress": job["progress"],
    }
    
    if job["status"] == "completed":
        response["report_id"] = job["report_id"]
        response["report_url"] = f"/api/v1/reports/{job['report_id']}"
        response["completed_at"] = job["completed_at"]
    
    if job["status"] == "failed":
        response["error"] = job["error"]
    
    return response


@router.post("/quick", summary="Quick audit (synchronous, small datasets)")
async def quick_audit(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    sensitive_attributes: str = Form(...),
    positive_outcome: Optional[str] = Form(None),
    use_case: Optional[str] = Form("general"),
):
    """
    Synchronous audit for small datasets (< 10,000 rows).
    Returns the full report directly without needing to poll for status.
    """
    
    content = await file.read()
    file_ext = os.path.splitext(file.filename)[1].lower()
    
    temp_path = os.path.join(settings.UPLOAD_DIR, f"temp_{uuid.uuid4()}{file_ext}")
    
    try:
        with open(temp_path, 'wb') as f:
            f.write(content)
        
        attributes = [a.strip() for a in sensitive_attributes.split(',') if a.strip()]
        
        df = load_dataset(temp_path)
        
        if len(df) > 10000:
            raise HTTPException(
                status_code=400,
                detail="Dataset too large for quick audit (>10,000 rows). Use /audit/start instead."
            )
        
        engine = BiasAuditEngine(
            df=df,
            target_column=target_column,
            sensitive_attributes=attributes,
            positive_outcome=positive_outcome,
            use_case=use_case
        )
        
        results = engine.run()
        report = generate_report(results, organization_name="Quick Audit", save=False)
        
        return report
        
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


async def run_audit_job(job_id: str):
    """Background task that runs the full audit pipeline."""
    from datetime import datetime
    
    job = audit_jobs[job_id]
    job["status"] = "running"
    job["created_at"] = datetime.utcnow().isoformat()
    job["progress"] = 10
    
    try:
        # Load data
        df = load_dataset(job["file_path"])
        job["progress"] = 30
        
        # Run bias engine
        engine = BiasAuditEngine(
            df=df,
            target_column=job["target_column"],
            sensitive_attributes=job["sensitive_attributes"],
            positive_outcome=job["positive_outcome"],
            use_case=job["use_case"]
        )
        
        job["progress"] = 50
        results = engine.run()
        job["progress"] = 80
        
        # Generate and save report
        report_id = str(uuid.uuid4())
        report = generate_report(
            results,
            organization_name=job["organization_name"],
            save=True,
            report_id=report_id
        )
        
        job["progress"] = 100
        job["status"] = "completed"
        job["report_id"] = report_id
        job["completed_at"] = datetime.utcnow().isoformat()
        
        # Clean up uploaded file
        if os.path.exists(job["file_path"]):
            os.remove(job["file_path"])
            
    except Exception as e:
        job["status"] = "failed"
        job["error"] = str(e)
        job["progress"] = 0
