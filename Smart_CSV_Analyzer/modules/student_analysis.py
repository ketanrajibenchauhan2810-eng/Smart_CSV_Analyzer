"""
Student Performance Analysis Module.

Calculates student totals, averages, percentages, letter grades (A, B, C, D, Fail),
pass/fail classifications, subject-wise averages, attendance metrics, top performers,
students needing improvement, and dynamic analytical insights.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from modules.csv_handler import normalize_column_name


SUBJECT_CANDIDATES = ["mathematics", "math", "science", "english", "computer"]


def assign_grade(percentage: float) -> str:
    """Assign a letter grade based on overall percentage."""
    if pd.isna(percentage):
        return "Fail"
    if percentage >= 90:
        return "A"
    if percentage >= 75:
        return "B"
    if percentage >= 60:
        return "C"
    if percentage >= 40:
        return "D"
    return "Fail"


def _resolve_student_columns(df: pd.DataFrame) -> Dict[str, Any]:
    """Map normalized column names to actual DataFrame column names."""
    norm_map = {normalize_column_name(col): col for col in df.columns}

    id_col: Optional[str] = norm_map.get("student_id") or norm_map.get("roll_no") or norm_map.get("roll_number")
    name_col: Optional[str] = norm_map.get("student_name") or norm_map.get("name")
    attendance_col: Optional[str] = norm_map.get("attendance")

    subject_cols: List[str] = []
    for key in SUBJECT_CANDIDATES:
        if key in norm_map and norm_map[key] not in subject_cols:
            subject_cols.append(norm_map[key])

    return {
        "id_col": id_col,
        "name_col": name_col,
        "attendance_col": attendance_col,
        "subject_cols": subject_cols,
    }


def analyze_student_performance(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Perform comprehensive Student Performance Analysis using NumPy and Pandas.

    Returns a structured dictionary with processed DataFrame, subject summary,
    grade distribution, top performers, students needing improvement, KPIs,
    warnings, and dynamically generated insights.
    """
    warnings: List[str] = []
    cols_map = _resolve_student_columns(df)
    subject_cols: List[str] = cols_map["subject_cols"]
    id_col = cols_map["id_col"]
    name_col = cols_map["name_col"]
    attendance_col = cols_map["attendance_col"]

    if not subject_cols:
        return {
            "success": False,
            "error": "No valid subject columns (Mathematics, Science, English, Computer) found.",
            "warnings": warnings,
        }

    work_df = df.copy()

    # Safely coerce subject columns to numeric
    for col in subject_cols:
        before_na = int(work_df[col].isna().sum())
        work_df[col] = pd.to_numeric(work_df[col], errors="coerce")
        after_na = int(work_df[col].isna().sum())
        coerced = after_na - before_na
        if coerced > 0:
            warnings.append(f"Converted {coerced} non-numeric entry(ies) in '{col}' to missing (NaN).")

    # Fallback student label if Student_Name is missing
    if name_col is None:
        if id_col is not None:
            work_df["Student_Name"] = work_df[id_col].astype(str)
        else:
            work_df["Student_Name"] = [f"Student {i + 1}" for i in range(len(work_df))]
        name_col = "Student_Name"
        warnings.append("No 'Student_Name' column found; generated fallback labels.")

    # Coerce Attendance if available
    if attendance_col is not None:
        before_na = int(work_df[attendance_col].isna().sum())
        work_df[attendance_col] = pd.to_numeric(work_df[attendance_col], errors="coerce")
        after_na = int(work_df[attendance_col].isna().sum())
        if after_na - before_na > 0:
            warnings.append(
                f"Converted {after_na - before_na} non-numeric entry(ies) in '{attendance_col}' to NaN."
            )

    # Calculate Total Marks, Average Marks, Percentage, Grade, Status
    subject_values = work_df[subject_cols].fillna(0)
    valid_subject_counts = work_df[subject_cols].notna().sum(axis=1).replace(0, len(subject_cols))

    work_df["Total_Marks"] = np.round(subject_values.sum(axis=1), 2)
    work_df["Average_Marks"] = np.round(work_df["Total_Marks"] / valid_subject_counts, 2)

    # Assume standard 100 marks per subject unless any subject exceeds 100
    max_observed = float(subject_values.to_numpy().max()) if not subject_values.empty else 100.0
    max_per_subject = 100.0 if max_observed <= 100.0 else max_observed
    work_df["Percentage"] = np.round(
        (work_df["Total_Marks"] / (valid_subject_counts * max_per_subject)) * 100.0,
        2,
    )
    work_df["Grade"] = work_df["Percentage"].apply(assign_grade)
    work_df["Status"] = np.where(work_df["Grade"] == "Fail", "Fail", "Pass")

    # Subject-wise analysis
    subject_rows: List[Dict[str, Any]] = []
    for subj in subject_cols:
        s = work_df[subj].dropna()
        if s.empty:
            continue
        arr = s.to_numpy(dtype=float)
        pass_rate = float(np.mean(arr >= 40.0) * 100.0)
        subject_rows.append(
            {
                "Subject": subj,
                "Average": round(float(np.mean(arr)), 2),
                "Median": round(float(np.median(arr)), 2),
                "Highest": round(float(np.max(arr)), 2),
                "Lowest": round(float(np.min(arr)), 2),
                "Std_Dev": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 2),
                "Pass_Rate (%)": round(pass_rate, 2),
            }
        )
    subject_summary = pd.DataFrame(subject_rows)

    # Grade distribution in canonical order
    grade_order = ["A", "B", "C", "D", "Fail"]
    grade_counts = work_df["Grade"].value_counts().reindex(grade_order, fill_value=0)
    grade_distribution = pd.DataFrame(
        {"Grade": grade_counts.index, "Count": grade_counts.values}
    )

    # Top-performing students (Top 5)
    display_cols = [c for c in [id_col, name_col] if c is not None] + subject_cols
    if attendance_col:
        display_cols.append(attendance_col)
    display_cols += ["Total_Marks", "Average_Marks", "Percentage", "Grade", "Status"]

    top_performers = (
        work_df.sort_values(by=["Percentage", "Total_Marks"], ascending=[False, False])
        [display_cols]
        .head(5)
        .reset_index(drop=True)
    )

    # Students who need improvement (Fail, Percentage < 60, or Attendance < 75)
    needs_mask = (work_df["Status"] == "Fail") | (work_df["Percentage"] < 60.0)
    if attendance_col is not None:
        needs_mask = needs_mask | (work_df[attendance_col].fillna(100.0) < 75.0)
    needs_improvement = (
        work_df.loc[needs_mask, display_cols]
        .sort_values(by="Percentage", ascending=True)
        .reset_index(drop=True)
    )

    # Attendance analysis
    attendance_summary: Dict[str, Any] = {}
    if attendance_col is not None and not work_df[attendance_col].dropna().empty:
        att_arr = work_df[attendance_col].dropna().to_numpy(dtype=float)
        attendance_summary = {
            "column": attendance_col,
            "mean": round(float(np.mean(att_arr)), 2),
            "min": round(float(np.min(att_arr)), 2),
            "max": round(float(np.max(att_arr)), 2),
            "low_attendance_count": int(np.sum(att_arr < 75.0)),
        }

    # Overall KPIs
    total_students = int(len(work_df))
    pass_count = int((work_df["Status"] == "Pass").sum())
    fail_count = int((work_df["Status"] == "Fail").sum())
    pass_rate = round((pass_count / total_students) * 100.0, 2) if total_students > 0 else 0.0

    kpis = {
        "total_students": total_students,
        "pass_count": pass_count,
        "fail_count": fail_count,
        "pass_rate": pass_rate,
        "class_average_pct": round(float(work_df["Percentage"].mean()), 2) if total_students > 0 else 0.0,
        "highest_total": round(float(work_df["Total_Marks"].max()), 2) if total_students > 0 else 0.0,
        "lowest_total": round(float(work_df["Total_Marks"].min()), 2) if total_students > 0 else 0.0,
        "avg_attendance": attendance_summary.get("mean"),
    }

    # Generate automatic insights
    insights: List[str] = []
    if not subject_summary.empty:
        best_subj = subject_summary.loc[subject_summary["Average"].idxmax()]
        weak_subj = subject_summary.loc[subject_summary["Average"].idxmin()]
        insights.append(
            f"Highest scoring subject: {best_subj['Subject']} with an average score of {best_subj['Average']:.2f}."
        )
        insights.append(
            f"Lowest scoring subject: {weak_subj['Subject']} with an average score of {weak_subj['Average']:.2f}."
        )

    if not top_performers.empty:
        top_student = top_performers.iloc[0]
        insights.append(
            f"Top-performing student: {top_student[name_col]} with {top_student['Percentage']:.2f}% "
            f"(Grade {top_student['Grade']}, Total: {top_student['Total_Marks']:.0f})."
        )

    insights.append(
        f"Pass summary: {pass_count} out of {total_students} students passed ({pass_rate:.1f}% pass rate), "
        f"while {fail_count} student(s) failed."
    )

    if attendance_summary:
        insights.append(
            f"Average attendance is {attendance_summary['mean']:.2f}% "
            f"(range: {attendance_summary['min']:.1f}% to {attendance_summary['max']:.1f}%), with "
            f"{attendance_summary['low_attendance_count']} student(s) below 75% attendance."
        )

    if not needs_improvement.empty:
        insights.append(
            f"{len(needs_improvement)} student(s) are flagged as needing academic or attendance improvement."
        )

    return {
        "success": True,
        "analyzed_df": work_df,
        "subject_cols": subject_cols,
        "name_col": name_col,
        "id_col": id_col,
        "attendance_col": attendance_col,
        "subject_summary": subject_summary,
        "grade_distribution": grade_distribution,
        "top_performers": top_performers,
        "needs_improvement": needs_improvement,
        "attendance_summary": attendance_summary,
        "kpis": kpis,
        "insights": insights,
        "warnings": warnings,
    }
