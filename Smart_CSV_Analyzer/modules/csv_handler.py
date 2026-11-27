"""
CSV Handler and Automatic Dataset Detection Module.

Provides safe CSV loading with encoding fallbacks, comprehensive error handling,
missing/duplicate inspection, optional data cleaning, and automatic detection of
Student, Sales, Expense, or General CSV datasets.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

DATASET_STUDENT = "Student Dataset"
DATASET_SALES = "Sales Dataset"
DATASET_EXPENSE = "Expense Dataset"
DATASET_GENERAL = "General CSV Dataset"


def normalize_column_name(name: Any) -> str:
    """Normalize a column header for resilient matching."""
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def _deduplicate_columns(columns: List[Any]) -> Tuple[List[str], bool]:
    """Ensure all column names are clean strings and unique."""
    seen: Dict[str, int] = {}
    cleaned: List[str] = []
    renamed = False

    for idx, col in enumerate(columns):
        base = str(col).strip()
        if not base or base.lower().startswith("unnamed:"):
            base = f"Column_{idx + 1}"
            renamed = True

        if base in seen:
            seen[base] += 1
            cleaned.append(f"{base}_{seen[base]}")
            renamed = True
        else:
            seen[base] = 0
            cleaned.append(base)

    return cleaned, renamed


def load_csv(source: Union[str, Path, io.BytesIO, Any]) -> Dict[str, Any]:
    """
    Safely read a CSV from a file path, bytes buffer, or Streamlit UploadedFile.

    Returns a dictionary containing:
        - success (bool)
        - df (pd.DataFrame | None)
        - file_name (str)
        - dataset_type (str)
        - warnings (list[str])
        - error (str | None)
    """
    warnings: List[str] = []
    file_name = "uploaded_dataset.csv"

    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            file_name = path.name
            if not path.exists():
                return {
                    "success": False,
                    "df": None,
                    "file_name": file_name,
                    "dataset_type": DATASET_GENERAL,
                    "warnings": [],
                    "error": f"File not found: {path}",
                }
            raw_bytes = path.read_bytes()
        else:
            file_name = getattr(source, "name", file_name)
            if hasattr(source, "seek"):
                source.seek(0)
            raw_content = source.read()
            if isinstance(raw_content, str):
                raw_bytes = raw_content.encode("utf-8")
            else:
                raw_bytes = raw_content

        if not raw_bytes or len(raw_bytes.strip()) == 0:
            return {
                "success": False,
                "df": None,
                "file_name": file_name,
                "dataset_type": DATASET_GENERAL,
                "warnings": [],
                "error": "The uploaded CSV file is empty. Please upload a valid CSV with headers and data rows.",
            }

        df: Optional[pd.DataFrame] = None
        last_decode_error: Optional[Exception] = None

        for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
            try:
                text_stream = io.StringIO(raw_bytes.decode(encoding))
                df = pd.read_csv(text_stream)
                if encoding not in ("utf-8", "utf-8-sig"):
                    warnings.append(f"File decoded using '{encoding}' encoding.")
                break
            except UnicodeDecodeError as exc:
                last_decode_error = exc
                continue
            except pd.errors.EmptyDataError:
                return {
                    "success": False,
                    "df": None,
                    "file_name": file_name,
                    "dataset_type": DATASET_GENERAL,
                    "warnings": [],
                    "error": "No columns or rows could be parsed from the CSV file.",
                }
            except pd.errors.ParserError as exc:
                return {
                    "success": False,
                    "df": None,
                    "file_name": file_name,
                    "dataset_type": DATASET_GENERAL,
                    "warnings": [],
                    "error": f"Invalid CSV format detected: {exc}",
                }

        if df is None:
            return {
                "success": False,
                "df": None,
                "file_name": file_name,
                "dataset_type": DATASET_GENERAL,
                "warnings": [],
                "error": f"Could not decode file text ({last_decode_error}). Please save the CSV as UTF-8.",
            }

        if df.shape[1] == 0 or df.empty:
            return {
                "success": False,
                "df": None,
                "file_name": file_name,
                "dataset_type": DATASET_GENERAL,
                "warnings": [],
                "error": "The CSV file contains headers but no data rows to analyze.",
            }

        new_cols, renamed = _deduplicate_columns(list(df.columns))
        df.columns = new_cols
        if renamed:
            warnings.append("Some unnamed or duplicate column headers were automatically renamed.")

        # Trim surrounding whitespace in string columns without altering missing values
        for col in df.select_dtypes(include=["object", "string"]).columns:
            df[col] = df[col].map(lambda val: val.strip() if isinstance(val, str) else val)

        dataset_type = detect_dataset_type(df)

        return {
            "success": True,
            "df": df,
            "file_name": file_name,
            "dataset_type": dataset_type,
            "warnings": warnings,
            "error": None,
        }

    except Exception as exc:
        return {
            "success": False,
            "df": None,
            "file_name": file_name,
            "dataset_type": DATASET_GENERAL,
            "warnings": [],
            "error": f"Unexpected error while reading CSV: {exc}",
        }


def detect_dataset_type(df: pd.DataFrame) -> str:
    """
    Automatically classify the uploaded DataFrame into:
    - Student Dataset
    - Sales Dataset
    - Expense Dataset
    - General CSV Dataset
    """
    if df is None or df.empty:
        return DATASET_GENERAL

    norm_cols = {normalize_column_name(col) for col in df.columns}

    # Student dataset signature
    student_id_cols = {"student_id", "student_name", "roll_no", "roll_number"}
    student_subjects = {"mathematics", "math", "science", "english", "computer"}
    has_student_identity = len(norm_cols & student_id_cols) >= 1
    subject_matches = len(norm_cols & student_subjects)
    if has_student_identity and subject_matches >= 2:
        return DATASET_STUDENT

    # Sales dataset signature
    sales_core = {"order_id", "product", "category", "quantity", "price", "profit", "date"}
    has_product = "product" in norm_cols
    has_sales_value = len(norm_cols & {"quantity", "price", "profit", "revenue"}) >= 2
    if has_product and has_sales_value and len(norm_cols & sales_core) >= 4:
        return DATASET_SALES

    # Expense dataset signature
    expense_core = {"transaction_id", "date", "category", "description", "amount", "payment_method"}
    has_amount = "amount" in norm_cols
    has_category = "category" in norm_cols
    if has_amount and has_category and len(norm_cols & expense_core) >= 4:
        return DATASET_EXPENSE

    return DATASET_GENERAL


def inspect_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """Return structural metadata, column data types, missing values, and duplicate count."""
    total_rows, total_cols = df.shape
    missing_counts = df.isna().sum()
    missing_total = int(missing_counts.sum())
    duplicate_count = int(df.duplicated().sum())

    rows_info = []
    for col in df.columns:
        non_null = int(df[col].notna().sum())
        miss = int(missing_counts[col])
        miss_pct = round((miss / total_rows) * 100, 2) if total_rows > 0 else 0.0
        unique_cnt = int(df[col].nunique(dropna=True))
        rows_info.append(
            {
                "Column Name": col,
                "Data Type": str(df[col].dtype),
                "Non-Null Count": non_null,
                "Missing Values": miss,
                "Missing (%)": miss_pct,
                "Unique Values": unique_cnt,
            }
        )

    column_info_df = pd.DataFrame(rows_info)

    return {
        "rows": total_rows,
        "columns": total_cols,
        "missing_total": missing_total,
        "duplicate_count": duplicate_count,
        "column_info": column_info_df,
    }


def clean_dataframe(
    df: pd.DataFrame,
    drop_duplicates: bool = False,
    missing_strategy: str = "none",
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Apply optional cleaning operations without mutating the original DataFrame.

    missing_strategy options:
        - "none": Keep missing values as-is.
        - "drop_rows": Drop rows that contain any missing value.
        - "fill_median_mode": Fill numeric columns with median and text columns with mode/'Unknown'.
        - "fill_zero_unknown": Fill numeric columns with 0 and text columns with 'Unknown'.
    """
    cleaned = df.copy()
    notes: List[str] = []

    if drop_duplicates:
        dup_before = int(cleaned.duplicated().sum())
        if dup_before > 0:
            cleaned = cleaned.drop_duplicates().reset_index(drop=True)
            notes.append(f"Removed {dup_before} duplicate row(s).")

    missing_before = int(cleaned.isna().sum().sum())
    if missing_before > 0 and missing_strategy != "none":
        if missing_strategy == "drop_rows":
            rows_before = len(cleaned)
            cleaned = cleaned.dropna().reset_index(drop=True)
            removed = rows_before - len(cleaned)
            notes.append(f"Dropped {removed} row(s) containing missing values.")
        elif missing_strategy == "fill_median_mode":
            for col in cleaned.columns:
                if cleaned[col].isna().sum() == 0:
                    continue
                if pd.api.types.is_numeric_dtype(cleaned[col]):
                    median_val = cleaned[col].median()
                    fill_val = 0 if pd.isna(median_val) else median_val
                    cleaned[col] = cleaned[col].fillna(fill_val)
                else:
                    mode_vals = cleaned[col].dropna().mode()
                    fill_val = mode_vals.iloc[0] if not mode_vals.empty else "Unknown"
                    cleaned[col] = cleaned[col].fillna(fill_val)
            notes.append("Filled missing numeric values with column median and text values with mode.")
        elif missing_strategy == "fill_zero_unknown":
            for col in cleaned.columns:
                if cleaned[col].isna().sum() == 0:
                    continue
                if pd.api.types.is_numeric_dtype(cleaned[col]):
                    cleaned[col] = cleaned[col].fillna(0)
                else:
                    cleaned[col] = cleaned[col].fillna("Unknown")
            notes.append("Filled missing numeric values with 0 and text values with 'Unknown'.")

    return cleaned, notes
