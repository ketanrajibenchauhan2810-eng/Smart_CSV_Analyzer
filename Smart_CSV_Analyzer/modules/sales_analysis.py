"""
Sales Analysis Module.

Calculates total revenue, total profit, profit margins, best-selling products,
category-wise sales, maximum and minimum orders, monthly sales trends,
and dynamically generated business insights.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from modules.csv_handler import normalize_column_name


def _resolve_sales_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Map normalized column names to actual DataFrame columns."""
    norm_map = {normalize_column_name(col): col for col in df.columns}
    return {
        "order_id": norm_map.get("order_id"),
        "product": norm_map.get("product"),
        "category": norm_map.get("category"),
        "quantity": norm_map.get("quantity"),
        "price": norm_map.get("price"),
        "profit": norm_map.get("profit"),
        "revenue": norm_map.get("revenue"),
        "date": norm_map.get("date"),
    }


def _safe_parse_dates(series: pd.Series) -> pd.Series:
    """Parse dates across diverse formats without raising exceptions."""
    try:
        return pd.to_datetime(series, errors="coerce", format="mixed")
    except TypeError:
        return pd.to_datetime(series, errors="coerce")


def analyze_sales_data(df: pd.DataFrame) -> Dict[str, Any]:
    """Perform comprehensive Sales Analysis using NumPy and Pandas."""
    warnings: List[str] = []
    cols = _resolve_sales_columns(df)

    if cols["product"] is None:
        return {
            "success": False,
            "error": "Required 'Product' column is missing from the sales dataset.",
            "warnings": warnings,
        }

    work_df = df.copy()

    # Coerce numeric columns safely
    for key in ("quantity", "price", "profit", "revenue"):
        col_name = cols[key]
        if col_name is not None:
            before_na = int(work_df[col_name].isna().sum())
            work_df[col_name] = pd.to_numeric(work_df[col_name], errors="coerce")
            after_na = int(work_df[col_name].isna().sum())
            if after_na - before_na > 0:
                warnings.append(
                    f"Converted {after_na - before_na} non-numeric entry(ies) in '{col_name}' to NaN."
                )

    qty_col = cols["quantity"]
    price_col = cols["price"]
    profit_col = cols["profit"]
    rev_col = cols["revenue"]
    product_col = cols["product"]
    category_col = cols["category"]
    date_col = cols["date"]
    order_col = cols["order_id"]

    # Compute Revenue column
    if rev_col is not None:
        work_df["Revenue"] = work_df[rev_col].fillna(0.0)
    elif qty_col is not None and price_col is not None:
        work_df["Revenue"] = np.round(
            work_df[qty_col].fillna(0.0) * work_df[price_col].fillna(0.0), 2
        )
    elif price_col is not None:
        work_df["Revenue"] = work_df[price_col].fillna(0.0)
        warnings.append("'Quantity' column missing; using 'Price' as Revenue.")
    else:
        return {
            "success": False,
            "error": "Could not calculate revenue because both 'Price' and 'Revenue' columns are missing.",
            "warnings": warnings,
        }

    # Ensure Profit column exists cleanly
    if profit_col is not None:
        work_df["Profit_Clean"] = work_df[profit_col].fillna(0.0)
    else:
        work_df["Profit_Clean"] = 0.0
        warnings.append("No 'Profit' column found; profit metrics default to 0.")

    if qty_col is not None:
        work_df["Quantity_Clean"] = work_df[qty_col].fillna(0.0)
    else:
        work_df["Quantity_Clean"] = 1.0

    # Parse dates safely
    monthly_trends = pd.DataFrame()
    if date_col is not None:
        parsed_dates = _safe_parse_dates(work_df[date_col])
        invalid_dates = int(parsed_dates.isna().sum() - work_df[date_col].isna().sum())
        if invalid_dates > 0:
            warnings.append(f"{invalid_dates} row(s) had unrecognized date formats and were excluded from monthly trends.")
        work_df["Parsed_Date"] = parsed_dates
        valid_date_df = work_df.dropna(subset=["Parsed_Date"]).copy()
        if not valid_date_df.empty:
            valid_date_df["Year_Month"] = valid_date_df["Parsed_Date"].dt.to_period("M").astype(str)
            monthly_trends = (
                valid_date_df.groupby("Year_Month", as_index=False)
                .agg(
                    Total_Revenue=("Revenue", "sum"),
                    Total_Profit=("Profit_Clean", "sum"),
                    Total_Quantity=("Quantity_Clean", "sum"),
                    Order_Count=("Revenue", "count"),
                )
                .sort_values("Year_Month")
                .reset_index(drop=True)
            )
            monthly_trends["Total_Revenue"] = monthly_trends["Total_Revenue"].round(2)
            monthly_trends["Total_Profit"] = monthly_trends["Total_Profit"].round(2)
            monthly_trends["MoM_Growth (%)"] = (
                monthly_trends["Total_Revenue"].pct_change() * 100.0
            ).round(2)

    # Product-wise summary
    product_summary = (
        work_df.groupby(product_col, dropna=False, as_index=False)
        .agg(
            Total_Quantity=("Quantity_Clean", "sum"),
            Total_Revenue=("Revenue", "sum"),
            Total_Profit=("Profit_Clean", "sum"),
            Orders=("Revenue", "count"),
        )
        .sort_values("Total_Revenue", ascending=False)
        .reset_index(drop=True)
    )
    product_summary["Total_Revenue"] = product_summary["Total_Revenue"].round(2)
    product_summary["Total_Profit"] = product_summary["Total_Profit"].round(2)

    # Category-wise summary
    category_summary = pd.DataFrame()
    if category_col is not None:
        category_summary = (
            work_df.groupby(category_col, dropna=False, as_index=False)
            .agg(
                Total_Revenue=("Revenue", "sum"),
                Total_Profit=("Profit_Clean", "sum"),
                Total_Quantity=("Quantity_Clean", "sum"),
                Orders=("Revenue", "count"),
            )
            .sort_values("Total_Revenue", ascending=False)
            .reset_index(drop=True)
        )
        category_summary["Total_Revenue"] = category_summary["Total_Revenue"].round(2)
        category_summary["Total_Profit"] = category_summary["Total_Profit"].round(2)

    # Max and Min sales orders
    max_order_row = work_df.loc[work_df["Revenue"].idxmax()]
    min_order_row = work_df.loc[work_df["Revenue"].idxmin()]

    total_revenue = round(float(work_df["Revenue"].sum()), 2)
    total_profit = round(float(work_df["Profit_Clean"].sum()), 2)
    total_quantity = int(work_df["Quantity_Clean"].sum())
    profit_margin_pct = round((total_profit / total_revenue) * 100.0, 2) if total_revenue > 0 else 0.0

    kpis = {
        "total_revenue": total_revenue,
        "total_profit": total_profit,
        "total_quantity": total_quantity,
        "total_orders": int(len(work_df)),
        "profit_margin_pct": profit_margin_pct,
        "max_sale": round(float(max_order_row["Revenue"]), 2),
        "max_sale_product": str(max_order_row[product_col]),
        "min_sale": round(float(min_order_row["Revenue"]), 2),
        "min_sale_product": str(min_order_row[product_col]),
    }

    # Dynamic Insights
    insights: List[str] = []
    if not product_summary.empty:
        top_rev_prod = product_summary.iloc[0]
        insights.append(
            f"Highest revenue product: '{top_rev_prod[product_col]}' generating "
            f"${top_rev_prod['Total_Revenue']:,.2f} across {int(top_rev_prod['Orders'])} order(s)."
        )
        best_qty_prod = product_summary.loc[product_summary["Total_Quantity"].idxmax()]
        insights.append(
            f"Best-selling product by units sold: '{best_qty_prod[product_col]}' "
            f"({int(best_qty_prod['Total_Quantity'])} units)."
        )

    if not category_summary.empty:
        top_profit_cat = category_summary.loc[category_summary["Total_Profit"].idxmax()]
        insights.append(
            f"Most profitable category: '{top_profit_cat[category_col]}' contributing "
            f"${top_profit_cat['Total_Profit']:,.2f} in total profit."
        )

    order_label_max = f" ({max_order_row[order_col]})" if order_col else ""
    order_label_min = f" ({min_order_row[order_col]})" if order_col else ""
    insights.append(
        f"Order range: Highest sale was ${kpis['max_sale']:,.2f} for '{kpis['max_sale_product']}'{order_label_max}; "
        f"lowest sale was ${kpis['min_sale']:,.2f} for '{kpis['min_sale_product']}'{order_label_min}."
    )

    if not monthly_trends.empty and len(monthly_trends) >= 2:
        first_rev = float(monthly_trends.iloc[0]["Total_Revenue"])
        last_rev = float(monthly_trends.iloc[-1]["Total_Revenue"])
        first_m = monthly_trends.iloc[0]["Year_Month"]
        last_m = monthly_trends.iloc[-1]["Year_Month"]
        if first_rev > 0:
            pct_change = ((last_rev - first_rev) / first_rev) * 100.0
            trend_word = "growth" if pct_change >= 0 else "decline"
            insights.append(
                f"Monthly revenue trend from {first_m} to {last_m} shows a {abs(pct_change):.1f}% {trend_word} "
                f"(${first_rev:,.2f} -> ${last_rev:,.2f})."
            )

    return {
        "success": True,
        "analyzed_df": work_df,
        "product_col": product_col,
        "category_col": category_col,
        "date_col": date_col,
        "product_summary": product_summary,
        "category_summary": category_summary,
        "monthly_trends": monthly_trends,
        "kpis": kpis,
        "insights": insights,
        "warnings": warnings,
    }
