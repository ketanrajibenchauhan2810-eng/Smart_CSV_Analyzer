"""
Data Visualization Module (Matplotlib).

Generates publication-ready charts for Student, Sales, Expense, and General
CSV datasets, saves each chart as a high-resolution PNG inside the charts/
directory, and avoids meaningless plots when data is insufficient.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")  # Use non-interactive backend for Streamlit and CLI safety
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from modules.csv_handler import (
    DATASET_EXPENSE,
    DATASET_GENERAL,
    DATASET_SALES,
    DATASET_STUDENT,
)

PALETTE = [
    "#2563EB",  # Royal Blue
    "#0D9488",  # Teal
    "#F59E0B",  # Amber
    "#EF4444",  # Coral Red
    "#8B5CF6",  # Violet
    "#10B981",  # Emerald
    "#EC4899",  # Pink
    "#64748B",  # Slate
]


def _setup_axes_style(ax: plt.Axes, title: str, xlabel: str = "", ylabel: str = "") -> None:
    """Apply consistent typography, gridlines, and spine styling."""
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12, color="#0F172A")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10, fontweight="bold", labelpad=8, color="#334155")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10, fontweight="bold", labelpad=8, color="#334155")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors="#334155", labelsize=9)


def _save_figure(fig: plt.Figure, out_path: Path) -> str:
    """Save figure safely to disk and close it to prevent memory leaks."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(out_path)


def _generate_student_charts(analysis: Dict[str, Any], charts_dir: Path) -> List[Dict[str, str]]:
    """Generate the 5 required charts for Student Performance Analysis."""
    charts: List[Dict[str, str]] = []
    df = analysis["analyzed_df"]
    subject_summary = analysis["subject_summary"]
    grade_dist = analysis["grade_distribution"]
    subject_cols = analysis["subject_cols"]
    name_col = analysis["name_col"]
    attendance_col = analysis.get("attendance_col")

    # 1. Subject-wise average marks - Bar Chart
    if not subject_summary.empty:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        colors = [PALETTE[i % len(PALETTE)] for i in range(len(subject_summary))]
        bars = ax.bar(subject_summary["Subject"], subject_summary["Average"], color=colors, width=0.55)
        _setup_axes_style(ax, "Subject-Wise Average Marks", "Subject", "Average Score")
        ax.set_ylim(0, max(105, float(subject_summary["Average"].max()) * 1.15))
        for bar in bars:
            val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.5,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#1E293B",
            )
        path = _save_figure(fig, charts_dir / "student_subject_averages.png")
        charts.append(
            {
                "title": "Subject-Wise Average Marks",
                "path": path,
                "caption": "Comparison of mean scores across all evaluated subjects.",
            }
        )

    # 2. Student-wise performance - Bar Chart
    if not df.empty:
        plot_df = df.sort_values("Percentage", ascending=True).tail(25)
        fig_height = max(5.2, len(plot_df) * 0.3)
        fig, ax = plt.subplots(figsize=(9, fig_height))
        bar_colors = [
            "#10B981" if status == "Pass" else "#EF4444"
            for status in plot_df["Status"]
        ]
        bars = ax.barh(plot_df[name_col].astype(str), plot_df["Percentage"], color=bar_colors, height=0.65)
        _setup_axes_style(ax, "Student-Wise Overall Performance (%)", "Percentage (%)", "Student")
        ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 110)
        for bar in bars:
            w = bar.get_width()
            ax.text(
                w + 1.2,
                bar.get_y() + bar.get_height() / 2,
                f"{w:.1f}%",
                va="center",
                fontsize=8,
                color="#1E293B",
            )
        path = _save_figure(fig, charts_dir / "student_wise_performance.png")
        charts.append(
            {
                "title": "Student-Wise Performance",
                "path": path,
                "caption": "Overall percentage per student (green = Pass, red = Fail).",
            }
        )

    # 3. Grade distribution - Pie Chart
    non_zero_grades = grade_dist[grade_dist["Count"] > 0]
    if not non_zero_grades.empty:
        fig, ax = plt.subplots(figsize=(6.8, 5.0))
        grade_colors = {
            "A": "#10B981",
            "B": "#2563EB",
            "C": "#F59E0B",
            "D": "#8B5CF6",
            "Fail": "#EF4444",
        }
        pie_colors = [grade_colors.get(g, "#64748B") for g in non_zero_grades["Grade"]]
        labels = [f"Grade {g} ({c})" for g, c in zip(non_zero_grades["Grade"], non_zero_grades["Count"])]
        ax.pie(
            non_zero_grades["Count"],
            labels=labels,
            autopct="%1.1f%%",
            startangle=140,
            colors=pie_colors,
            wedgeprops={"edgecolor": "white", "linewidth": 1.5},
            textprops={"fontsize": 9.5},
        )
        ax.set_title("Student Grade Distribution", fontsize=13, fontweight="bold", pad=12, color="#0F172A")
        path = _save_figure(fig, charts_dir / "student_grade_distribution.png")
        charts.append(
            {
                "title": "Grade Distribution",
                "path": path,
                "caption": "Breakdown of grades (A, B, C, D, Fail) across the cohort.",
            }
        )

    # 4. Attendance analysis - Histogram
    if attendance_col and attendance_col in df.columns:
        att_series = df[attendance_col].dropna()
        if len(att_series) >= 2 and att_series.nunique() > 1:
            fig, ax = plt.subplots(figsize=(8, 4.6))
            bins = min(10, max(4, int(np.sqrt(len(att_series)))))
            ax.hist(att_series, bins=bins, color="#0D9488", edgecolor="white", alpha=0.9)
            mean_att = float(att_series.mean())
            ax.axvline(mean_att, color="#EF4444", linestyle="--", linewidth=1.8, label=f"Mean: {mean_att:.1f}%")
            _setup_axes_style(ax, "Student Attendance Distribution", "Attendance (%)", "Number of Students")
            ax.legend(frameon=True)
            path = _save_figure(fig, charts_dir / "student_attendance_histogram.png")
            charts.append(
                {
                    "title": "Attendance Analysis",
                    "path": path,
                    "caption": "Distribution of student attendance percentages with cohort mean.",
                }
            )

    # 5. Subject performance comparison - Line Chart
    if len(subject_cols) >= 2 and not subject_summary.empty:
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        x_subjects = subject_summary["Subject"].tolist()
        ax.plot(
            x_subjects,
            subject_summary["Average"],
            marker="o",
            linewidth=2.4,
            color="#2563EB",
            label="Class Average",
        )
        ax.plot(
            x_subjects,
            subject_summary["Highest"],
            marker="^",
            linewidth=2.0,
            linestyle="--",
            color="#10B981",
            label="Highest Score",
        )
        ax.plot(
            x_subjects,
            subject_summary["Lowest"],
            marker="v",
            linewidth=2.0,
            linestyle=":",
            color="#EF4444",
            label="Lowest Score",
        )
        _setup_axes_style(ax, "Subject Performance Comparison", "Subject", "Marks")
        ax.set_ylim(0, max(108, float(subject_summary["Highest"].max()) + 10))
        ax.legend(frameon=True, loc="best")
        path = _save_figure(fig, charts_dir / "student_subject_comparison_line.png")
        charts.append(
            {
                "title": "Subject Performance Comparison",
                "path": path,
                "caption": "Line comparison of highest, average, and lowest marks per subject.",
            }
        )

    return charts


def _generate_sales_charts(analysis: Dict[str, Any], charts_dir: Path) -> List[Dict[str, str]]:
    """Generate the 4 required charts for Sales Analysis."""
    charts: List[Dict[str, str]] = []
    product_summary = analysis["product_summary"]
    category_summary = analysis["category_summary"]
    monthly_trends = analysis["monthly_trends"]
    product_col = analysis["product_col"]
    category_col = analysis.get("category_col")

    # 1. Product-wise sales - Bar Chart
    if not product_summary.empty:
        top_prods = product_summary.head(12)
        fig, ax = plt.subplots(figsize=(9, 4.8))
        bars = ax.bar(top_prods[product_col].astype(str), top_prods["Total_Revenue"], color="#2563EB", width=0.58)
        _setup_axes_style(ax, "Product-Wise Sales Revenue", "Product", "Total Revenue ($)")
        plt.xticks(rotation=30, ha="right")
        for bar in bars:
            val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val,
                f"${val:,.0f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#1E293B",
            )
        path = _save_figure(fig, charts_dir / "sales_product_revenue.png")
        charts.append(
            {
                "title": "Product-Wise Sales",
                "path": path,
                "caption": "Total revenue generated by each product.",
            }
        )

    # 2. Category-wise revenue - Pie Chart
    if not category_summary.empty and category_col and float(category_summary["Total_Revenue"].sum()) > 0:
        fig, ax = plt.subplots(figsize=(6.8, 5.0))
        pos_cats = category_summary[category_summary["Total_Revenue"] > 0]
        if not pos_cats.empty:
            ax.pie(
                pos_cats["Total_Revenue"],
                labels=pos_cats[category_col].astype(str),
                autopct="%1.1f%%",
                startangle=140,
                colors=PALETTE[: len(pos_cats)],
                wedgeprops={"edgecolor": "white", "linewidth": 1.5},
            )
            ax.set_title("Category-Wise Revenue Share", fontsize=13, fontweight="bold", pad=12, color="#0F172A")
            path = _save_figure(fig, charts_dir / "sales_category_pie.png")
            charts.append(
                {
                    "title": "Category-Wise Revenue",
                    "path": path,
                    "caption": "Proportion of total sales revenue contributed by each category.",
                }
            )

    # 3. Monthly sales trends - Line Chart
    if not monthly_trends.empty:
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        ax.plot(
            monthly_trends["Year_Month"],
            monthly_trends["Total_Revenue"],
            marker="o",
            linewidth=2.5,
            color="#0D9488",
            label="Monthly Revenue",
        )
        for x, y in zip(monthly_trends["Year_Month"], monthly_trends["Total_Revenue"]):
            ax.annotate(f"${y:,.0f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
        _setup_axes_style(ax, "Monthly Sales Revenue Trend", "Month", "Revenue ($)")
        plt.xticks(rotation=25, ha="right")
        ax.legend(frameon=True)
        path = _save_figure(fig, charts_dir / "sales_monthly_trend.png")
        charts.append(
            {
                "title": "Monthly Sales Trends",
                "path": path,
                "caption": "Chronological monthly revenue performance.",
            }
        )

    # 4. Profit comparison - Bar Chart
    if not product_summary.empty and float(product_summary["Total_Profit"].abs().sum()) > 0:
        prof_df = product_summary.sort_values("Total_Profit", ascending=False).head(12)
        fig, ax = plt.subplots(figsize=(9, 4.8))
        colors = ["#10B981" if v >= 0 else "#EF4444" for v in prof_df["Total_Profit"]]
        bars = ax.bar(prof_df[product_col].astype(str), prof_df["Total_Profit"], color=colors, width=0.58)
        _setup_axes_style(ax, "Product Profit Comparison", "Product", "Total Profit ($)")
        plt.xticks(rotation=30, ha="right")
        for bar in bars:
            val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val,
                f"${val:,.0f}",
                ha="center",
                va="bottom" if val >= 0 else "top",
                fontsize=8,
                color="#1E293B",
            )
        path = _save_figure(fig, charts_dir / "sales_profit_comparison.png")
        charts.append(
            {
                "title": "Profit Comparison",
                "path": path,
                "caption": "Total profit earned across products.",
            }
        )

    return charts


def _generate_expense_charts(analysis: Dict[str, Any], charts_dir: Path) -> List[Dict[str, str]]:
    """Generate the 4 required charts for Expense Analysis."""
    charts: List[Dict[str, str]] = []
    category_summary = analysis["category_summary"]
    monthly_expenses = analysis["monthly_expenses"]
    payment_summary = analysis["payment_summary"]
    category_col = analysis["category_col"]
    payment_col = analysis.get("payment_col")

    # 1. Category-wise expenses - Pie Chart
    pos_cats = category_summary[category_summary["Total_Amount"] > 0]
    if not pos_cats.empty:
        fig, ax = plt.subplots(figsize=(7.0, 5.2))
        ax.pie(
            pos_cats["Total_Amount"],
            labels=pos_cats[category_col].astype(str),
            autopct="%1.1f%%",
            startangle=140,
            colors=PALETTE[: len(pos_cats)],
            wedgeprops={"edgecolor": "white", "linewidth": 1.5},
        )
        ax.set_title("Category-Wise Expense Share", fontsize=13, fontweight="bold", pad=12, color="#0F172A")
        path = _save_figure(fig, charts_dir / "expense_category_pie.png")
        charts.append(
            {
                "title": "Category-Wise Expenses",
                "path": path,
                "caption": "Share of total spending distributed across expense categories.",
            }
        )

    # 2. Monthly expenses - Line Chart
    if not monthly_expenses.empty:
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        ax.plot(
            monthly_expenses["Year_Month"],
            monthly_expenses["Total_Amount"],
            marker="o",
            linewidth=2.5,
            color="#EF4444",
            label="Monthly Expenses",
        )
        for x, y in zip(monthly_expenses["Year_Month"], monthly_expenses["Total_Amount"]):
            ax.annotate(f"${y:,.0f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
        _setup_axes_style(ax, "Monthly Expense Trend", "Month", "Total Amount ($)")
        plt.xticks(rotation=25, ha="right")
        ax.legend(frameon=True)
        path = _save_figure(fig, charts_dir / "expense_monthly_line.png")
        charts.append(
            {
                "title": "Monthly Expenses",
                "path": path,
                "caption": "Total expenditure recorded in each month.",
            }
        )

    # 3. Payment method comparison - Bar Chart
    if not payment_summary.empty and payment_col:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        bars = ax.bar(
            payment_summary[payment_col].astype(str),
            payment_summary["Total_Amount"],
            color=PALETTE[: len(payment_summary)],
            width=0.55,
        )
        _setup_axes_style(ax, "Payment Method Comparison", "Payment Method", "Total Amount ($)")
        for bar in bars:
            val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val,
                f"${val:,.0f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#1E293B",
            )
        path = _save_figure(fig, charts_dir / "expense_payment_method.png")
        charts.append(
            {
                "title": "Payment Method Comparison",
                "path": path,
                "caption": "Total expenditure grouped by payment method.",
            }
        )

    # 4. Highest spending categories - Bar Chart
    if not category_summary.empty:
        ranked = category_summary.sort_values("Total_Amount", ascending=True).tail(10)
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        bars = ax.barh(ranked[category_col].astype(str), ranked["Total_Amount"], color="#F59E0B", height=0.6)
        _setup_axes_style(ax, "Highest Spending Categories", "Total Spend ($)", "Category")
        ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
        ax.grid(axis="y", visible=False)
        for bar in bars:
            w = bar.get_width()
            ax.text(w, bar.get_y() + bar.get_height() / 2, f" ${w:,.2f}", va="center", fontsize=8.5)
        path = _save_figure(fig, charts_dir / "expense_top_categories.png")
        charts.append(
            {
                "title": "Highest Spending Categories",
                "path": path,
                "caption": "Expense categories ranked from highest to lowest total spend.",
            }
        )

    return charts


def _generate_general_charts(
    df: pd.DataFrame,
    general_analysis: Dict[str, Any],
    charts_dir: Path,
) -> List[Dict[str, str]]:
    """Automatically choose meaningful Matplotlib charts for arbitrary CSV files."""
    charts: List[Dict[str, str]] = []
    numeric_cols = [
        col for col in df.select_dtypes(include=[np.number]).columns
        if df[col].dropna().nunique() > 1
    ]
    cat_cols = [
        col for col in df.select_dtypes(exclude=[np.number]).columns
        if 2 <= df[col].dropna().nunique() <= 15
    ]

    # 1. Distribution histogram of the first informative numeric column
    if numeric_cols:
        num_col = numeric_cols[0]
        series = df[num_col].dropna()
        if len(series) >= 3:
            fig, ax = plt.subplots(figsize=(8, 4.6))
            bins = min(12, max(4, int(np.sqrt(len(series)))))
            ax.hist(series, bins=bins, color="#2563EB", edgecolor="white", alpha=0.9)
            _setup_axes_style(ax, f"Distribution of {num_col}", num_col, "Frequency")
            path = _save_figure(fig, charts_dir / "general_numeric_histogram.png")
            charts.append(
                {
                    "title": f"Distribution of {num_col}",
                    "path": path,
                    "caption": f"Histogram showing value spread for '{num_col}'.",
                }
            )

    # 2. Categorical breakdown (bar chart of counts or numeric average by category)
    if cat_cols:
        cat_col = cat_cols[0]
        if numeric_cols:
            val_col = numeric_cols[0]
            grouped = (
                df.groupby(cat_col, dropna=False)[val_col]
                .mean()
                .sort_values(ascending=False)
                .head(10)
            )
            if not grouped.empty:
                fig, ax = plt.subplots(figsize=(8.5, 4.8))
                bars = ax.bar(grouped.index.astype(str), grouped.values, color="#0D9488", width=0.55)
                _setup_axes_style(ax, f"Average {val_col} by {cat_col}", cat_col, f"Mean {val_col}")
                plt.xticks(rotation=25, ha="right")
                for bar in bars:
                    h = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width() / 2, h, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5)
                path = _save_figure(fig, charts_dir / "general_category_bar.png")
                charts.append(
                    {
                        "title": f"Average {val_col} by {cat_col}",
                        "path": path,
                        "caption": f"Comparison of average '{val_col}' across '{cat_col}' groups.",
                    }
                )
        else:
            counts = df[cat_col].dropna().astype(str).value_counts().head(10)
            if not counts.empty:
                fig, ax = plt.subplots(figsize=(8.5, 4.8))
                ax.bar(counts.index, counts.values, color="#0D9488", width=0.55)
                _setup_axes_style(ax, f"Top Values in {cat_col}", cat_col, "Count")
                plt.xticks(rotation=25, ha="right")
                path = _save_figure(fig, charts_dir / "general_category_counts.png")
                charts.append(
                    {
                        "title": f"Category Distribution: {cat_col}",
                        "path": path,
                        "caption": f"Frequency of categories in '{cat_col}'.",
                    }
                )

    # 3. Correlation Heatmap if >= 2 numeric columns
    corr = general_analysis.get("correlation_matrix", pd.DataFrame())
    if not corr.empty and corr.shape[0] >= 2:
        fig, ax = plt.subplots(figsize=(6.8, 5.4))
        cax = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
        fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)
        labels = list(corr.columns)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
        ax.set_yticklabels(labels, fontsize=9)
        for i in range(len(labels)):
            for j in range(len(labels)):
                val = corr.iloc[i, j]
                text_color = "white" if abs(val) > 0.55 else "#0F172A"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=8.5)
        ax.set_title("Numeric Correlation Matrix", fontsize=13, fontweight="bold", pad=12, color="#0F172A")
        path = _save_figure(fig, charts_dir / "general_correlation_heatmap.png")
        charts.append(
            {
                "title": "Correlation Matrix",
                "path": path,
                "caption": "Pearson correlation coefficients between numeric columns.",
            }
        )

    # 4. Trend / Comparison line if >= 2 numeric columns and <= 60 rows
    if len(numeric_cols) >= 2 and len(df) >= 3:
        col_x, col_y = numeric_cols[0], numeric_cols[1]
        fig, ax = plt.subplots(figsize=(8, 4.6))
        ax.scatter(df[col_x], df[col_y], color="#8B5CF6", alpha=0.8, edgecolors="white", s=55)
        _setup_axes_style(ax, f"{col_y} vs {col_x}", col_x, col_y)
        path = _save_figure(fig, charts_dir / "general_scatter.png")
        charts.append(
            {
                "title": f"{col_y} vs {col_x}",
                "path": path,
                "caption": f"Scatter relationship between '{col_x}' and '{col_y}'.",
            }
        )

    return charts


def generate_charts(
    dataset_type: str,
    df: pd.DataFrame,
    charts_dir: Path,
    domain_analysis: Dict[str, Any] | None = None,
    general_analysis: Dict[str, Any] | None = None,
) -> List[Dict[str, str]]:
    """
    Generate all suitable Matplotlib charts for the detected dataset type.

    Existing PNGs in charts_dir for the active session are refreshed cleanly.
    """
    charts_dir.mkdir(parents=True, exist_ok=True)
    for old_png in charts_dir.glob("*.png"):
        try:
            old_png.unlink()
        except OSError:
            pass

    if dataset_type == DATASET_STUDENT and domain_analysis and domain_analysis.get("success"):
        return _generate_student_charts(domain_analysis, charts_dir)

    if dataset_type == DATASET_SALES and domain_analysis and domain_analysis.get("success"):
        return _generate_sales_charts(domain_analysis, charts_dir)

    if dataset_type == DATASET_EXPENSE and domain_analysis and domain_analysis.get("success"):
        return _generate_expense_charts(domain_analysis, charts_dir)

    return _generate_general_charts(df, general_analysis or {}, charts_dir)
