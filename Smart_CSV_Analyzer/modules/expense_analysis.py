"""
Expense Analysis Module.

Calculates total and average expenses, identifies highest spending categories,
analyzes monthly expenses, finds minimum/maximum transactions, compares
payment methods, and generates automated financial insights.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from modules.csv_handler import normalize_column_name


def _resolve_expense_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Map normalized column names to actual DataFrame columns."""
    norm_map = {normalize_column_name(col): col for col in df.columns}
    return {
        "transaction_id": norm_map.get("transaction_id"),
        "date": norm_map.get("date"),
        "category": norm_map.get("category"),
        "description": norm_map.get("description"),
        "amount": norm_map.get("amount"),
        "payment_method": norm_map.get("payment_method"),
    }


def _safe_parse_dates(series: pd.Series) -> pd.Series:
    """Parse dates across mixed formats without crashing."""
    try:
        return pd.to_datetime(series, errors="coerce", format="mixed")
    except TypeError:
        return pd.to_datetime(series, errors="coerce")


def analyze_expense_data(df: pd.DataFrame) -> Dict[str, Any]:
    """Perform comprehensive Expense Analysis using NumPy and Pandas."""
    warnings: List[str] = []
    cols = _resolve_expense_columns(df)

    amount_col = cols["amount"]
    category_col = cols["category"]
    date_col = cols["date"]
    payment_col = cols["payment_method"]
    desc_col = cols["description"]

    if amount_col is None or category_col is None:
        return {
            "success": False,
            "error": "Required columns 'Amount' and 'Category' were not found in the expense dataset.",
            "warnings": warnings,
        }

    work_df = df.copy()
    before_na = int(work_df[amount_col].isna().sum())
    work_df[amount_col] = pd.to_numeric(work_df[amount_col], errors="coerce")
    after_na = int(work_df[amount_col].isna().sum())
    if after_na - before_na > 0:
        warnings.append(
            f"Converted {after_na - before_na} non-numeric entry(ies) in '{amount_col}' to NaN."
        )

    valid_amount_df = work_df.dropna(subset=[amount_col]).copy()
    if valid_amount_df.empty:
        return {
            "success": False,
            "error": "No valid numeric expense amounts found to analyze.",
            "warnings": warnings,
        }

    amounts = valid_amount_df[amount_col].to_numpy(dtype=float)
    total_expenses = round(float(np.sum(amounts)), 2)
    average_expense = round(float(np.mean(amounts)), 2)
    median_expense = round(float(np.median(amounts)), 2)
    min_amount = round(float(np.min(amounts)), 2)
    max_amount = round(float(np.max(amounts)), 2)

    min_row = valid_amount_df.loc[valid_amount_df[amount_col].idxmin()]
    max_row = valid_amount_df.loc[valid_amount_df[amount_col].idxmax()]

    # Category-wise expenses
    category_summary = (
        valid_amount_df.groupby(category_col, dropna=False, as_index=False)
        .agg(
            Total_Amount=(amount_col, "sum"),
            Average_Amount=(amount_col, "mean"),
            Transactions=(amount_col, "count"),
        )
        .sort_values("Total_Amount", ascending=False)
        .reset_index(drop=True)
    )
    category_summary["Total_Amount"] = category_summary["Total_Amount"].round(2)
    category_summary["Average_Amount"] = category_summary["Average_Amount"].round(2)
    category_summary["Share (%)"] = (
        (category_summary["Total_Amount"] / total_expenses) * 100.0
        if total_expenses > 0
        else 0.0
    ).round(2)

    # Monthly expenses
    monthly_expenses = pd.DataFrame()
    if date_col is not None:
        parsed_dates = _safe_parse_dates(valid_amount_df[date_col])
        invalid_dates = int(parsed_dates.isna().sum() - valid_amount_df[date_col].isna().sum())
        if invalid_dates > 0:
            warnings.append(f"{invalid_dates} row(s) had invalid date formats and were excluded from monthly expense trends.")
        valid_amount_df["Parsed_Date"] = parsed_dates
        valid_dates_df = valid_amount_df.dropna(subset=["Parsed_Date"]).copy()
        if not valid_dates_df.empty:
            valid_dates_df["Year_Month"] = valid_dates_df["Parsed_Date"].dt.to_period("M").astype(str)
            monthly_expenses = (
                valid_dates_df.groupby("Year_Month", as_index=False)
                .agg(
                    Total_Amount=(amount_col, "sum"),
                    Average_Transaction=(amount_col, "mean"),
                    Transactions=(amount_col, "count"),
                )
                .sort_values("Year_Month")
                .reset_index(drop=True)
            )
            monthly_expenses["Total_Amount"] = monthly_expenses["Total_Amount"].round(2)
            monthly_expenses["Average_Transaction"] = monthly_expenses["Average_Transaction"].round(2)

    # Payment method comparison
    payment_summary = pd.DataFrame()
    if payment_col is not None:
        payment_summary = (
            valid_amount_df.groupby(payment_col, dropna=False, as_index=False)
            .agg(
                Total_Amount=(amount_col, "sum"),
                Average_Amount=(amount_col, "mean"),
                Transactions=(amount_col, "count"),
            )
            .sort_values("Total_Amount", ascending=False)
            .reset_index(drop=True)
        )
        payment_summary["Total_Amount"] = payment_summary["Total_Amount"].round(2)
        payment_summary["Average_Amount"] = payment_summary["Average_Amount"].round(2)
        payment_summary["Share (%)"] = (
            (payment_summary["Total_Amount"] / total_expenses) * 100.0
            if total_expenses > 0
            else 0.0
        ).round(2)

    avg_monthly = (
        round(float(monthly_expenses["Total_Amount"].mean()), 2)
        if not monthly_expenses.empty
        else None
    )

    highest_category = str(category_summary.iloc[0][category_col]) if not category_summary.empty else "N/A"
    top_payment_method = (
        str(payment_summary.loc[payment_summary["Transactions"].idxmax()][payment_col])
        if not payment_summary.empty
        else "N/A"
    )

    kpis = {
        "total_expenses": total_expenses,
        "average_expense": average_expense,
        "median_expense": median_expense,
        "min_expense": min_amount,
        "max_expense": max_amount,
        "total_transactions": int(len(valid_amount_df)),
        "avg_monthly_expense": avg_monthly,
        "highest_category": highest_category,
        "top_payment_method": top_payment_method,
    }

    # Dynamic Insights
    insights: List[str] = []
    if not category_summary.empty:
        top_cat = category_summary.iloc[0]
        insights.append(
            f"Highest spending category: '{top_cat[category_col]}' accounting for "
            f"${top_cat['Total_Amount']:,.2f} ({top_cat['Share (%)']:.1f}% of total expenses)."
        )

    if avg_monthly is not None:
        insights.append(
            f"Average monthly expenses across {len(monthly_expenses)} month(s): ${avg_monthly:,.2f}."
        )

    if not payment_summary.empty:
        most_freq_pm = payment_summary.loc[payment_summary["Transactions"].idxmax()]
        highest_val_pm = payment_summary.iloc[0]
        insights.append(
            f"Most frequently used payment method: '{most_freq_pm[payment_col]}' "
            f"({int(most_freq_pm['Transactions'])} transaction(s)); highest total spend via "
            f"'{highest_val_pm[payment_col]}' (${highest_val_pm['Total_Amount']:,.2f})."
        )

    max_desc = f" - {max_row[desc_col]}" if desc_col and pd.notna(max_row[desc_col]) else ""
    min_desc = f" - {min_row[desc_col]}" if desc_col and pd.notna(min_row[desc_col]) else ""
    insights.append(
        f"Transaction range: Largest expense was ${max_amount:,.2f} ({max_row[category_col]}{max_desc}); "
        f"smallest expense was ${min_amount:,.2f} ({min_row[category_col]}{min_desc})."
    )

    return {
        "success": True,
        "analyzed_df": valid_amount_df,
        "amount_col": amount_col,
        "category_col": category_col,
        "date_col": date_col,
        "payment_col": payment_col,
        "category_summary": category_summary,
        "monthly_expenses": monthly_expenses,
        "payment_summary": payment_summary,
        "kpis": kpis,
        "insights": insights,
        "warnings": warnings,
    }
