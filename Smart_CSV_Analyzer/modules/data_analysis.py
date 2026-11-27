"""
General Data Analysis Module.

Uses NumPy and Pandas to compute descriptive statistics (mean, median, mode,
standard deviation, min, max, sum, count), missing/duplicate diagnostics,
categorical summaries, correlation matrices, and automated insights.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def compute_numeric_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate core descriptive statistics for all numeric columns using NumPy and Pandas."""
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty:
        return pd.DataFrame()

    records: List[Dict[str, Any]] = []
    for col in numeric_df.columns:
        series = numeric_df[col].dropna()
        if series.empty:
            records.append(
                {
                    "Column": col,
                    "Count": 0,
                    "Mean": np.nan,
                    "Median": np.nan,
                    "Mode": np.nan,
                    "Std_Dev": np.nan,
                    "Min": np.nan,
                    "Max": np.nan,
                    "Sum": 0.0,
                }
            )
            continue

        values = series.to_numpy(dtype=float)
        mode_series = series.mode()
        mode_val = round(float(mode_series.iloc[0]), 2) if not mode_series.empty else np.nan
        std_val = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0

        records.append(
            {
                "Column": col,
                "Count": int(len(values)),
                "Mean": round(float(np.mean(values)), 2),
                "Median": round(float(np.median(values)), 2),
                "Mode": mode_val,
                "Std_Dev": round(std_val, 2),
                "Min": round(float(np.min(values)), 2),
                "Max": round(float(np.max(values)), 2),
                "Sum": round(float(np.sum(values)), 2),
            }
        )

    return pd.DataFrame(records)


def compute_categorical_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize non-numeric / categorical columns."""
    cat_df = df.select_dtypes(exclude=[np.number])
    if cat_df.empty:
        return pd.DataFrame()

    records: List[Dict[str, Any]] = []
    for col in cat_df.columns:
        series = cat_df[col].dropna().astype(str)
        unique_count = int(series.nunique())
        if series.empty:
            top_val = "N/A"
            top_freq = 0
        else:
            counts = series.value_counts()
            top_val = str(counts.index[0])
            top_freq = int(counts.iloc[0])

        records.append(
            {
                "Column": col,
                "Count": int(series.shape[0]),
                "Unique_Values": unique_count,
                "Most_Frequent": top_val,
                "Frequency": top_freq,
                "Missing": int(df[col].isna().sum()),
            }
        )

    return pd.DataFrame(records)


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation matrix for valid numeric columns with non-zero variance."""
    numeric_df = df.select_dtypes(include=[np.number]).dropna(how="all")
    if numeric_df.shape[1] < 2 or numeric_df.shape[0] < 2:
        return pd.DataFrame()

    # Keep only columns that have variance > 0 to avoid NaN rows/columns
    valid_cols = [
        col
        for col in numeric_df.columns
        if numeric_df[col].dropna().nunique() > 1
    ]
    if len(valid_cols) < 2:
        return pd.DataFrame()

    corr = numeric_df[valid_cols].corr().round(3)
    return corr


def generate_general_insights(
    df: pd.DataFrame,
    numeric_stats: pd.DataFrame,
    categorical_stats: pd.DataFrame,
    corr_matrix: pd.DataFrame,
    inspection: Dict[str, Any],
) -> List[str]:
    """Create readable, data-driven insights for any uploaded CSV dataset."""
    insights: List[str] = []

    rows = inspection.get("rows", len(df))
    cols = inspection.get("columns", len(df.columns))
    missing_total = inspection.get("missing_total", 0)
    dup_count = inspection.get("duplicate_count", 0)

    insights.append(f"The dataset contains {rows} records across {cols} columns.")

    if missing_total == 0:
        insights.append("No missing values were detected across any columns.")
    else:
        insights.append(f"Detected {missing_total} missing value(s) across the dataset.")

    if dup_count == 0:
        insights.append("No duplicate rows were found.")
    else:
        insights.append(f"Detected {dup_count} duplicate row(s) that may need deduplication.")

    if not numeric_stats.empty:
        valid_means = numeric_stats.dropna(subset=["Mean"])
        if not valid_means.empty:
            highest_mean_row = valid_means.loc[valid_means["Mean"].idxmax()]
            insights.append(
                f"Among numeric fields, '{highest_mean_row['Column']}' has the highest average "
                f"({highest_mean_row['Mean']:.2f})."
            )
            highest_std_row = valid_means.loc[valid_means["Std_Dev"].idxmax()]
            if highest_std_row["Std_Dev"] > 0:
                insights.append(
                    f"'{highest_std_row['Column']}' shows the widest spread with a standard deviation of "
                    f"{highest_std_row['Std_Dev']:.2f}."
                )

    if not categorical_stats.empty:
        first_cat = categorical_stats.iloc[0]
        if first_cat["Frequency"] > 0:
            insights.append(
                f"In '{first_cat['Column']}', the most common value is '{first_cat['Most_Frequent']}' "
                f"({first_cat['Frequency']} occurrence(s))."
            )

    if not corr_matrix.empty and corr_matrix.shape[0] >= 2:
        best_pair = None
        best_abs = 0.0
        best_val = 0.0
        cols_list = list(corr_matrix.columns)
        for i in range(len(cols_list)):
            for j in range(i + 1, len(cols_list)):
                val = corr_matrix.iloc[i, j]
                if pd.notna(val) and abs(val) > best_abs:
                    best_abs = abs(val)
                    best_val = float(val)
                    best_pair = (cols_list[i], cols_list[j])
        if best_pair is not None and best_abs >= 0.3:
            direction = "positive" if best_val > 0 else "negative"
            insights.append(
                f"Strongest numeric relationship: '{best_pair[0]}' and '{best_pair[1]}' show a "
                f"{direction} correlation (r = {best_val:.2f})."
            )

    return insights


def analyze_general_dataset(df: pd.DataFrame, inspection: Dict[str, Any]) -> Dict[str, Any]:
    """Run full generic statistical analysis on any DataFrame."""
    numeric_stats = compute_numeric_statistics(df)
    categorical_stats = compute_categorical_statistics(df)
    corr_matrix = compute_correlation_matrix(df)
    insights = generate_general_insights(
        df=df,
        numeric_stats=numeric_stats,
        categorical_stats=categorical_stats,
        corr_matrix=corr_matrix,
        inspection=inspection,
    )

    return {
        "numeric_stats": numeric_stats,
        "categorical_stats": categorical_stats,
        "correlation_matrix": corr_matrix,
        "insights": insights,
    }
