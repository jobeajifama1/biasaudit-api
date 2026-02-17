"""
Data Loader - Handles ingestion of CSV, Excel, and JSON datasets
Includes validation and auto-cleaning for messy real-world data.
"""

import pandas as pd
import json
import os
from typing import Tuple, List
from fastapi import HTTPException


SUPPORTED_EXTENSIONS = {'.csv', '.xlsx', '.xls', '.json'}


def load_dataset(file_path: str) -> pd.DataFrame:
    """
    Load a dataset from CSV, Excel, or JSON file.
    Performs basic validation and cleaning automatically.
    
    Returns a cleaned pandas DataFrame.
    """
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail=f"File not found: {file_path}")
    
    ext = os.path.splitext(file_path)[1].lower()
    
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Supported: CSV, Excel (.xlsx/.xls), JSON"
        )
    
    try:
        if ext == '.csv':
            df = _load_csv(file_path)
        elif ext in {'.xlsx', '.xls'}:
            df = _load_excel(file_path)
        elif ext == '.json':
            df = _load_json(file_path)
    except Exception as e:
        raise HTTPException(
            status_code=422,
            detail=f"Could not parse file: {str(e)}. Please check the file format."
        )
    
    df = _clean_dataframe(df)
    _validate_dataframe(df)
    
    return df


def _load_csv(path: str) -> pd.DataFrame:
    """Load CSV with smart encoding detection."""
    # Try common encodings
    for encoding in ['utf-8', 'latin-1', 'cp1252', 'utf-8-sig']:
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False)
        except (UnicodeDecodeError, Exception):
            continue
    raise ValueError("Could not decode CSV file. Please save as UTF-8.")


def _load_excel(path: str) -> pd.DataFrame:
    """Load Excel file, taking the first sheet."""
    return pd.read_excel(path, sheet_name=0)


def _load_json(path: str) -> pd.DataFrame:
    """Load JSON file - supports array of objects or nested structures."""
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if isinstance(data, list):
        return pd.DataFrame(data)
    elif isinstance(data, dict):
        # Try common nested patterns: {data: [...]} or {records: [...]}
        for key in ['data', 'records', 'rows', 'results', 'items']:
            if key in data and isinstance(data[key], list):
                return pd.DataFrame(data[key])
        # Last resort: try to make a DataFrame from the dict itself
        return pd.DataFrame([data])
    
    raise ValueError("JSON must be an array of objects or contain a 'data'/'records' key.")


def _clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply gentle automatic cleaning:
    - Strip whitespace from column names
    - Normalize boolean-like columns
    - Strip whitespace from string values
    """
    # Clean column names
    df.columns = [str(c).strip().lower().replace(' ', '_') for c in df.columns]
    
    # Strip whitespace from string columns
    str_cols = df.select_dtypes(include='object').columns
    for col in str_cols:
        df[col] = df[col].astype(str).str.strip()
        # Replace 'nan' string (from astype(str)) back to actual NaN
        df[col] = df[col].replace('nan', pd.NA)
    
    # Normalize common boolean representations
    bool_map = {
        'yes': 1, 'no': 0, 'true': 1, 'false': 0,
        'approved': 1, 'denied': 0, 'rejected': 0,
        'hired': 1, 'not hired': 0, 'declined': 0,
        'accepted': 1, 'positive': 1, 'negative': 0,
    }
    
    for col in str_cols:
        lower_vals = df[col].str.lower().unique()
        if set(lower_vals) - {pd.NA} <= set(bool_map.keys()):
            df[col] = df[col].str.lower().map(bool_map).fillna(df[col])
    
    return df


def _validate_dataframe(df: pd.DataFrame):
    """Basic validation checks."""
    if df.empty:
        raise HTTPException(status_code=422, detail="The uploaded file contains no data.")
    
    if len(df) < 30:
        raise HTTPException(
            status_code=422,
            detail=f"Dataset too small ({len(df)} rows). Need at least 30 rows for meaningful bias analysis."
        )
    
    if len(df.columns) < 2:
        raise HTTPException(
            status_code=422,
            detail="Dataset must have at least 2 columns."
        )


def get_column_info(df: pd.DataFrame) -> List[dict]:
    """Return metadata about each column to help users configure their audit."""
    info = []
    for col in df.columns:
        col_info = {
            "name": col,
            "dtype": str(df[col].dtype),
            "null_count": int(df[col].isna().sum()),
            "null_percent": round(df[col].isna().mean() * 100, 1),
            "unique_values": int(df[col].nunique()),
            "sample_values": df[col].dropna().unique()[:5].tolist(),
        }
        
        # Suggest column role
        unique_ratio = df[col].nunique() / len(df)
        if df[col].nunique() == 2:
            col_info["suggested_role"] = "target_or_sensitive"
        elif df[col].nunique() <= 10 and unique_ratio < 0.1:
            col_info["suggested_role"] = "sensitive_attribute"
        elif unique_ratio > 0.9:
            col_info["suggested_role"] = "id_column"
        else:
            col_info["suggested_role"] = "feature"
        
        info.append(col_info)
    
    return info
