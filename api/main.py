"""
BiasAudit API - Main Application Entry Point
Open-source bias auditing for non-technical organizations
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse
import uvicorn
import uuid
import os

from api.routes import audit, reports, health
from api.config import settings

app = FastAPI(
    title="BiasAudit API",
    description="""
    ## BiasAudit API 🔍
    
    An open-source API that lets small NGOs and governments audit third-party AI tools 
    for demographic bias — without needing data science expertise in-house.
    
    ### What it does
    - Upload your dataset (CSV, Excel, JSON)
    - Specify sensitive attributes (gender, race, age, etc.)
    - Get a plain-language bias report in under 10 minutes
    
    ### Use cases
    - Hiring algorithm audits
    - Loan scoring fairness checks  
    - Content moderation bias detection
    - Any AI system with human outcome data
    """,
    version="1.0.0",
    contact={
        "name": "BiasAudit Community",
        "url": "https://github.com/your-org/biasaudit-api",
    },
    license_info={
        "name": "MIT",
        "url": "https://opensource.org/licenses/MIT",
    },
)

# CORS - allow all origins for open API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routes
app.include_router(health.router, prefix="/api/v1", tags=["Health"])
app.include_router(audit.router, prefix="/api/v1/audit", tags=["Audit"])
app.include_router(reports.router, prefix="/api/v1/reports", tags=["Reports"])

# Serve frontend dashboard
if os.path.exists("frontend/public"):
    app.mount("/dashboard", StaticFiles(directory="frontend/public", html=True), name="dashboard")

@app.get("/", tags=["Root"])
async def root():
    return {
        "name": "BiasAudit API",
        "version": "1.0.0",
        "description": "Open-source AI bias auditing for everyone",
        "docs": "/docs",
        "dashboard": "/dashboard",
        "github": "https://github.com/your-org/biasaudit-api",
        "status": "operational"
    }

if __name__ == "__main__":
    uvicorn.run(
        "api.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level="info"
    )
