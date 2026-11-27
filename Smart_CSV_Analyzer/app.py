"""
Smart CSV Analyzer - Automated Data Analysis and Visualization System.

Main Streamlit dashboard application providing CSV upload, sample dataset
loading, automatic dataset detection, statistical analysis, Student/Sales/Expense
dedicated analyzers, Matplotlib visualizations, automated insights, and
downloadable CSV/PNG/PDF reports.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from modules.csv_handler import (
    DATASET_EXPENSE,
    DATASET_GENERAL,
    DATASET_SALES,
    DATASET_STUDENT,
    clean_dataframe,
    inspect_dataframe,
    load_csv,
)
from modules.data_analysis import analyze_general_dataset
from modules.expense_analysis import analyze_expense_data
from modules.report_generator import (
    dataframe_to_csv_bytes,
    generate_pdf_report,
    read_file_bytes,
)
from modules.sales_analysis import analyze_sales_data
from modules.student_analysis import analyze_student_performance
from modules.visualization import generate_charts

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"
CHARTS_DIR = BASE_DIR / "charts"
REPORTS_DIR = BASE_DIR / "reports"

SAMPLE_DATASETS = {
    "Student Performance (student_data.csv)": DATASETS_DIR / "student_data.csv",
    "Sales Transactions (sales_data.csv)": DATASETS_DIR / "sales_data.csv",
    "Expense Records (expense_data.csv)": DATASETS_DIR / "expense_data.csv",
}

st.set_page_config(
    page_title="Smart CSV Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_css() -> None:
    """Apply cohesive Emerald, Teal & Warm Charcoal theme styling (no dark blue)."""
    st.markdown(
        """
        <style>
        /* Page background and top spacing so hero banner is never clipped */
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(180deg, #FAFAFA 0%, #ECFDF5 55%, #FFFBEB 100%);
        }
        header[data-testid="stHeader"] {
            background: rgba(250, 250, 250, 0.78) !important;
            backdrop-filter: blur(8px);
        }
        .block-container {
            padding-top: 3.6rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1280px;
        }

        /* Hero Banner - Deep Forest Emerald to Jade Teal */
        .main-header {
            background: linear-gradient(135deg, #064E3B 0%, #059669 52%, #0D9488 100%);
            padding: 1.75rem 2.1rem;
            border-radius: 16px;
            color: #FFFFFF;
            margin-bottom: 1.5rem;
            box-shadow: 0 12px 30px rgba(6, 78, 59, 0.22);
            border: 1px solid rgba(255, 255, 255, 0.14);
        }
        .main-header-tag {
            display: inline-block;
            background: rgba(255, 255, 255, 0.18);
            color: #ECFDF5;
            padding: 0.22rem 0.72rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            margin-bottom: 0.55rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 2.0rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #FFFFFF;
            line-height: 1.2;
        }
        .main-header p {
            margin: 0.45rem 0 0 0;
            font-size: 0.98rem;
            color: #D1FAE5;
        }

        /* Section Banner for sub-pages */
        .page-banner {
            background: #FFFFFF;
            border: 1px solid #E4E4E7;
            border-left: 5px solid #059669;
            border-radius: 12px;
            padding: 1rem 1.3rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 4px 14px rgba(24, 24, 27, 0.04);
        }
        .page-banner h2 {
            margin: 0;
            font-size: 1.35rem;
            font-weight: 700;
            color: #18181B;
        }
        .page-banner p {
            margin: 0.25rem 0 0 0;
            font-size: 0.9rem;
            color: #52525B;
        }

        /* KPI Cards */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E4E4E7;
            border-top: 4px solid #059669;
            border-radius: 14px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 4px 14px rgba(24, 24, 27, 0.05);
            margin-bottom: 0.75rem;
            min-height: 132px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }
        .kpi-label {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #71717A;
            margin-bottom: 0.3rem;
        }
        .kpi-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #18181B;
            line-height: 1.25;
        }
        .kpi-sub {
            font-size: 0.8rem;
            color: #52525B;
            margin-top: 0.3rem;
        }

        /* Home Welcome & Sample Cards */
        .welcome-panel {
            background: #FFFFFF;
            border: 1px solid #E4E4E7;
            border-left: 5px solid #059669;
            border-radius: 14px;
            padding: 1.35rem 1.5rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 16px rgba(24, 24, 27, 0.05);
        }
        .welcome-panel h3 {
            margin: 0 0 0.45rem 0;
            font-size: 1.25rem;
            font-weight: 700;
            color: #064E3B;
        }
        .welcome-panel p {
            margin: 0;
            color: #52525B;
            font-size: 0.96rem;
            line-height: 1.55;
        }
        .step-pill {
            background: #FFFFFF;
            border: 1px solid #E4E4E7;
            border-radius: 10px;
            padding: 0.7rem 0.9rem;
            font-size: 0.83rem;
            color: #3F3F46;
            min-height: 72px;
            box-shadow: 0 2px 8px rgba(24, 24, 27, 0.03);
        }
        .step-num {
            display: inline-block;
            background: #059669;
            color: #FFFFFF;
            width: 20px;
            height: 20px;
            line-height: 20px;
            text-align: center;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            margin-right: 0.4rem;
        }
        .sample-card {
            background: #FFFFFF;
            border: 1px solid #E4E4E7;
            border-top: 4px solid #059669;
            border-radius: 14px;
            padding: 1.2rem 1.25rem;
            box-shadow: 0 4px 14px rgba(24, 24, 27, 0.05);
            margin-bottom: 0.65rem;
            min-height: 220px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }
        .sample-card-title {
            font-size: 1.06rem;
            font-weight: 700;
            color: #18181B;
            margin-bottom: 0.25rem;
        }
        .sample-file-pill {
            display: inline-block;
            background: #ECFDF5;
            color: #065F46;
            border: 1px solid #A7F3D0;
            padding: 0.14rem 0.55rem;
            border-radius: 6px;
            font-family: monospace;
            font-size: 0.76rem;
            font-weight: 600;
            margin-bottom: 0.55rem;
        }
        .sample-meta {
            font-size: 0.8rem;
            font-weight: 600;
            color: #D97706;
            margin-bottom: 0.45rem;
        }
        .sample-desc {
            font-size: 0.88rem;
            color: #52525B;
            line-height: 1.45;
            margin-bottom: 0.65rem;
        }
        .chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.32rem;
        }
        .col-chip {
            background: #F4F4F5;
            color: #3F3F46;
            border: 1px solid #E4E4E7;
            border-radius: 999px;
            padding: 0.12rem 0.5rem;
            font-size: 0.72rem;
            font-weight: 500;
        }

        /* Insights & Badges */
        .insight-box {
            background: #FFFFFF;
            border: 1px solid #E4E4E7;
            border-left: 4px solid #059669;
            border-radius: 10px;
            padding: 0.8rem 1.05rem;
            margin-bottom: 0.55rem;
            color: #27272A;
            font-size: 0.94rem;
            box-shadow: 0 2px 6px rgba(24, 24, 27, 0.03);
        }
        .badge {
            display: inline-block;
            padding: 0.28rem 0.78rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            background: #D1FAE5;
            color: #065F46;
        }

        /* Main-area Primary Buttons - Emerald to Teal gradient */
        [data-testid="stMain"] .stButton > button[kind="primary"],
        [data-testid="stMain"] .stDownloadButton > button[kind="primary"] {
            background: linear-gradient(90deg, #059669 0%, #0D9488 100%) !important;
            border: none !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            border-radius: 10px !important;
            padding: 0.55rem 1rem !important;
            box-shadow: 0 4px 12px rgba(5, 150, 105, 0.25) !important;
            transition: all 0.18s ease !important;
        }
        [data-testid="stMain"] .stButton > button[kind="primary"]:hover,
        [data-testid="stMain"] .stDownloadButton > button[kind="primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 18px rgba(5, 150, 105, 0.35) !important;
        }

        /* Sidebar styling - Warm Charcoal & Emerald (no dark blue) */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #18181B 0%, #27272A 100%);
            border-right: 1px solid #3F3F46;
        }
        [data-testid="stSidebar"] * {
            color: #F4F4F5;
        }
        .sidebar-brand {
            background: linear-gradient(135deg, rgba(5, 150, 105, 0.32), rgba(217, 119, 6, 0.24));
            border: 1px solid rgba(167, 243, 208, 0.25);
            border-radius: 12px;
            padding: 0.95rem 1rem;
            margin-bottom: 1rem;
        }
        .sidebar-brand-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #FFFFFF !important;
            margin: 0;
        }
        .sidebar-brand-sub {
            font-size: 0.76rem;
            color: #A7F3D0 !important;
            margin-top: 0.2rem;
        }
        .sidebar-section-label {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #A1A1AA !important;
            margin: 0.6rem 0 0.45rem 0.2rem;
        }
        [data-testid="stSidebar"] .stButton > button {
            width: 100%;
            justify-content: flex-start !important;
            text-align: left !important;
            border-radius: 10px !important;
            padding: 0.58rem 0.85rem !important;
            font-size: 0.9rem !important;
            font-weight: 500 !important;
            transition: all 0.18s ease !important;
            margin-bottom: 0.15rem !important;
        }
        [data-testid="stSidebar"] .stButton > button[kind="secondary"] {
            background: rgba(255, 255, 255, 0.06) !important;
            border: 1px solid transparent !important;
            color: #D4D4D8 !important;
        }
        [data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
            background: rgba(5, 150, 105, 0.22) !important;
            border-color: rgba(52, 211, 153, 0.45) !important;
            color: #FFFFFF !important;
            transform: translateX(3px);
        }
        [data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #059669 0%, #0D9488 100%) !important;
            border: 1px solid rgba(255, 255, 255, 0.2) !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            box-shadow: 0 4px 14px rgba(5, 150, 105, 0.38) !important;
        }
        .sidebar-dataset-card {
            background: rgba(24, 24, 27, 0.65);
            border: 1px solid rgba(161, 161, 170, 0.24);
            border-left: 4px solid #10B981;
            border-radius: 10px;
            padding: 0.85rem 0.95rem;
            margin-top: 0.35rem;
        }
        .sidebar-dataset-name {
            font-size: 0.92rem;
            font-weight: 700;
            color: #FFFFFF !important;
            word-break: break-word;
            margin-bottom: 0.35rem;
        }
        .sidebar-dataset-meta {
            font-size: 0.78rem;
            color: #A1A1AA !important;
            line-height: 1.45;
        }
        .sidebar-pill {
            display: inline-block;
            background: rgba(16, 185, 129, 0.18);
            color: #6EE7B7 !important;
            border: 1px solid rgba(16, 185, 129, 0.35);
            border-radius: 999px;
            padding: 0.14rem 0.55rem;
            font-size: 0.72rem;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi_card(label: str, value: str, subtitle: str = "", accent: str = "#2563EB") -> None:
    """Render a clean styled KPI metric card."""
    safe_label = html.escape(str(label))
    safe_value = html.escape(str(value))
    safe_sub = html.escape(str(subtitle))
    sub_html = f'<div class="kpi-sub">{safe_sub}</div>' if safe_sub else ""
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top-color: {accent};">
            <div class="kpi-label">{safe_label}</div>
            <div class="kpi-value">{safe_value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_insights(insights: List[str], heading: str = "Automated Key Insights") -> None:
    """Display dynamically calculated analytical insights."""
    st.subheader(heading)
    if not insights:
        st.info("No automated insights could be derived from this dataset.")
        return
    for item in insights:
        safe_item = html.escape(item)
        st.markdown(f'<div class="insight-box">💡 {safe_item}</div>', unsafe_allow_html=True)


def _get_analysis_page_name(dataset_type: str | None) -> str:
    """Return the dedicated analysis page name for a detected dataset type."""
    if dataset_type == DATASET_STUDENT:
        return "Student Performance Analysis"
    if dataset_type == DATASET_SALES:
        return "Sales Analysis"
    if dataset_type == DATASET_EXPENSE:
        return "Expense Analysis"
    return "Statistical Analysis"


def _activate_dataset(
    source: Any,
    source_label: str,
    target_page: str | None = None,
) -> bool:
    """Load, inspect, clean, analyze, and visualize a dataset into session state."""
    result = load_csv(source)
    if not result["success"]:
        st.error(result["error"])
        return False

    raw_df: pd.DataFrame = result["df"]
    dataset_type: str = result["dataset_type"]
    file_name: str = result["file_name"]
    warnings: List[str] = list(result["warnings"])

    st.session_state["raw_df"] = raw_df
    st.session_state["file_name"] = file_name
    st.session_state["source_label"] = source_label
    st.session_state["dataset_type"] = dataset_type
    st.session_state["load_warnings"] = warnings
    st.session_state["drop_duplicates"] = False
    st.session_state["missing_strategy"] = "none"

    _run_pipeline()
    st.session_state["current_page"] = target_page or _get_analysis_page_name(
        st.session_state["effective_type"]
    )
    return True


def _run_pipeline() -> None:
    """Re-run cleaning, statistical analysis, domain analysis, and chart generation."""
    raw_df: pd.DataFrame = st.session_state["raw_df"]
    dataset_type: str = st.session_state["dataset_type"]
    drop_duplicates: bool = st.session_state.get("drop_duplicates", False)
    missing_strategy: str = st.session_state.get("missing_strategy", "none")

    working_df, cleaning_notes = clean_dataframe(
        raw_df,
        drop_duplicates=drop_duplicates,
        missing_strategy=missing_strategy,
    )

    if working_df.empty:
        st.warning("Cleaning removed all rows; reverting to the uncleaned dataset for analysis.")
        working_df = raw_df.copy()
        cleaning_notes = ["Reverted row-drop cleaning because it left zero rows."]

    inspection = inspect_dataframe(working_df)
    general_analysis = analyze_general_dataset(working_df, inspection)

    domain_analysis: Dict[str, Any] | None = None
    if dataset_type == DATASET_STUDENT:
        domain_analysis = analyze_student_performance(working_df)
    elif dataset_type == DATASET_SALES:
        domain_analysis = analyze_sales_data(working_df)
    elif dataset_type == DATASET_EXPENSE:
        domain_analysis = analyze_expense_data(working_df)

    # If domain analyzer found critical missing/invalid columns, fallback safely to general
    effective_type = dataset_type
    if domain_analysis is not None and not domain_analysis.get("success"):
        effective_type = DATASET_GENERAL

    charts = generate_charts(
        dataset_type=effective_type,
        df=working_df,
        charts_dir=CHARTS_DIR,
        domain_analysis=domain_analysis,
        general_analysis=general_analysis,
    )

    combined_insights: List[str] = []
    if domain_analysis and domain_analysis.get("success"):
        combined_insights.extend(domain_analysis.get("insights", []))
    else:
        combined_insights.extend(general_analysis.get("insights", []))

    st.session_state["working_df"] = working_df
    st.session_state["effective_type"] = effective_type
    st.session_state["cleaning_notes"] = cleaning_notes
    st.session_state["inspection"] = inspection
    st.session_state["general_analysis"] = general_analysis
    st.session_state["domain_analysis"] = domain_analysis
    st.session_state["charts"] = charts
    st.session_state["combined_insights"] = combined_insights


def _render_no_dataset_prompt() -> None:
    """Friendly onboarding prompt when no CSV is active yet."""
    st.info("No dataset is currently loaded. Choose a sample CSV below or upload your own file.")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("Load Student Dataset", use_container_width=True, key="quick_student"):
            if _activate_dataset(SAMPLE_DATASETS["Student Performance (student_data.csv)"], "Sample Student Data"):
                st.rerun()
    with col2:
        if st.button("Load Sales Dataset", use_container_width=True, key="quick_sales"):
            if _activate_dataset(SAMPLE_DATASETS["Sales Transactions (sales_data.csv)"], "Sample Sales Data"):
                st.rerun()
    with col3:
        if st.button("Load Expense Dataset", use_container_width=True, key="quick_expense"):
            if _activate_dataset(SAMPLE_DATASETS["Expense Records (expense_data.csv)"], "Sample Expense Data"):
                st.rerun()


def _render_page_banner(title: str, subtitle: str, accent: str = "#4F46E5") -> None:
    """Render a consistent styled header banner at the top of sub-pages."""
    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle)
    st.markdown(
        f"""
        <div class="page-banner" style="border-left-color: {accent};">
            <h2>{safe_title}</h2>
            <p>{safe_sub}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sample_card(
    title: str,
    file_name: str,
    meta: str,
    description: str,
    columns_list: List[str],
    accent: str,
) -> None:
    """Render a properly structured sample dataset card on the Home page."""
    chips = "".join(f'<span class="col-chip">{html.escape(c)}</span>' for c in columns_list)
    st.markdown(
        f"""
        <div class="sample-card" style="border-top-color: {accent};">
            <div>
                <div class="sample-card-title">{html.escape(title)}</div>
                <span class="sample-file-pill">{html.escape(file_name)}</span>
                <div class="sample-meta">{html.escape(meta)}</div>
                <div class="sample-desc">{html.escape(description)}</div>
            </div>
            <div class="chip-row">{chips}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_home_page() -> None:
    """Home overview section."""
    st.markdown(
        """
        <div class="welcome-panel">
            <h3>Welcome to Smart CSV Analyzer</h3>
            <p>
                Upload any CSV file or launch one of the three built-in sample datasets below.
                The engine automatically identifies your dataset structure, calculates NumPy &amp; Pandas
                statistics, generates Matplotlib charts, extracts actionable insights, and builds
                ready-to-download CSV, PNG, and PDF reports.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.markdown(
            '<div class="step-pill"><span class="step-num">1</span><b>Load Data</b><br>Upload a CSV or choose a built-in sample dataset.</div>',
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            '<div class="step-pill"><span class="step-num">2</span><b>Auto-Detect</b><br>Identifies Student, Sales, Expense, or General schema.</div>',
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            '<div class="step-pill"><span class="step-num">3</span><b>Analyze &amp; Chart</b><br>Computes KPIs, stats, and Matplotlib visuals.</div>',
            unsafe_allow_html=True,
        )
    with s4:
        st.markdown(
            '<div class="step-pill"><span class="step-num">4</span><b>Export Report</b><br>Download processed CSV, PNG charts, and PDF summary.</div>',
            unsafe_allow_html=True,
        )

    st.write("")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _render_kpi_card("Student Analyzer", "Grades & Marks", "Totals, Pass/Fail & Attendance", "#059669")
    with c2:
        _render_kpi_card("Sales Analyzer", "Revenue & Profit", "Products, Categories & Trends", "#0D9488")
    with c3:
        _render_kpi_card("Expense Analyzer", "Spend Tracking", "Categories & Payment Methods", "#D97706")
    with c4:
        _render_kpi_card("General CSV", "Auto-Detection", "Descriptive Stats & Correlations", "#E11D48")

    st.markdown("---")
    st.subheader("Quick Start with Sample Datasets")

    col1, col2, col3 = st.columns(3)
    with col1:
        _render_sample_card(
            title="🎓 Student Performance",
            file_name="student_data.csv",
            meta="25 Students • 7 Columns",
            description="Analyzes total marks, percentages, A-Fail grades, pass rates, subject averages, and attendance.",
            columns_list=["Mathematics", "Science", "English", "Computer", "Attendance"],
            accent="#059669",
        )
        if st.button("Analyze Student Data", use_container_width=True, type="primary", key="home_btn_student"):
            if _activate_dataset(
                SAMPLE_DATASETS["Student Performance (student_data.csv)"],
                "Sample Student Data",
                target_page="Student Performance Analysis",
            ):
                st.rerun()

    with col2:
        _render_sample_card(
            title="📈 Sales Transactions",
            file_name="sales_data.csv",
            meta="25 Orders • 7 Columns",
            description="Evaluates total revenue, profit margins, top products, category shares, and monthly sales trends.",
            columns_list=["Order_ID", "Product", "Category", "Quantity", "Price", "Profit"],
            accent="#0D9488",
        )
        if st.button("Analyze Sales Data", use_container_width=True, type="primary", key="home_btn_sales"):
            if _activate_dataset(
                SAMPLE_DATASETS["Sales Transactions (sales_data.csv)"],
                "Sample Sales Data",
                target_page="Sales Analysis",
            ):
                st.rerun()

    with col3:
        _render_sample_card(
            title="💳 Expense Records",
            file_name="expense_data.csv",
            meta="25 Transactions • 6 Columns",
            description="Tracks total spending, top categories, monthly budgets, and payment method comparisons.",
            columns_list=["Transaction_ID", "Date", "Category", "Amount", "Payment_Method"],
            accent="#D97706",
        )
        if st.button("Analyze Expense Data", use_container_width=True, type="primary", key="home_btn_expense"):
            if _activate_dataset(
                SAMPLE_DATASETS["Expense Records (expense_data.csv)"],
                "Sample Expense Data",
                target_page="Expense Analysis",
            ):
                st.rerun()

    if "working_df" in st.session_state:
        st.markdown("---")
        st.success(
            f"Active Dataset: **{st.session_state['file_name']}** "
            f"({st.session_state['effective_type']}) — "
            f"{st.session_state['inspection']['rows']} rows × {st.session_state['inspection']['columns']} columns."
        )
        _render_insights(st.session_state["combined_insights"], "Current Dataset Highlights")


def _render_upload_page() -> None:
    """Upload CSV and Sample Dataset Selection page."""
    _render_page_banner(
        "Upload CSV & Dataset Preparation",
        "Upload your own CSV file or select a sample dataset, then inspect or clean missing values and duplicates.",
        accent="#059669",
    )

    col_left, col_right = st.columns([1.3, 1.0])

    with col_left:
        uploaded_file = st.file_uploader(
            "Choose a CSV file from your computer",
            type=["csv"],
            help="Supports UTF-8 and Latin-1 CSV files with automatic schema detection.",
        )
        if uploaded_file is not None:
            if st.button("Load & Analyze Uploaded CSV", type="primary", use_container_width=True, key="upload_btn_csv"):
                if _activate_dataset(uploaded_file, "User Upload", target_page="Data Preview"):
                    st.rerun()

    with col_right:
        st.markdown("#### Built-in Sample Datasets")
        selected_sample = st.selectbox(
            "Select a sample dataset",
            options=list(SAMPLE_DATASETS.keys()),
        )
        if st.button("Load Selected Sample Dataset", use_container_width=True, key="upload_btn_sample"):
            if _activate_dataset(SAMPLE_DATASETS[selected_sample], "Sample Dataset", target_page="Data Preview"):
                st.rerun()

    if "working_df" in st.session_state:
        st.markdown("---")
        st.subheader("Data Cleaning & Preparation Options")
        c1, c2, c3 = st.columns([1, 1.3, 0.9])
        with c1:
            drop_dups = st.checkbox(
                "Remove duplicate rows",
                value=st.session_state.get("drop_duplicates", False),
            )
        with c2:
            strategy = st.selectbox(
                "Missing value handling",
                options=["none", "fill_median_mode", "fill_zero_unknown", "drop_rows"],
                format_func=lambda x: {
                    "none": "Keep missing values as-is",
                    "fill_median_mode": "Fill numeric with median & text with mode",
                    "fill_zero_unknown": "Fill numeric with 0 & text with 'Unknown'",
                    "drop_rows": "Drop rows with missing values",
                }[x],
                index=["none", "fill_median_mode", "fill_zero_unknown", "drop_rows"].index(
                    st.session_state.get("missing_strategy", "none")
                ),
            )
        with c3:
            st.write("")
            st.write("")
            if st.button("Apply Cleaning", use_container_width=True):
                st.session_state["drop_duplicates"] = drop_dups
                st.session_state["missing_strategy"] = strategy
                _run_pipeline()
                st.rerun()

        for warn in st.session_state.get("load_warnings", []):
            st.warning(warn)
        for note in st.session_state.get("cleaning_notes", []):
            st.info(note)


def _render_data_preview_page() -> None:
    """Data Preview, dimensions, data types, missing/duplicate diagnostics, and generic stats."""
    if "working_df" not in st.session_state:
        _render_no_dataset_prompt()
        return

    df: pd.DataFrame = st.session_state["working_df"]
    inspection: Dict[str, Any] = st.session_state["inspection"]
    general_analysis: Dict[str, Any] = st.session_state["general_analysis"]

    _render_page_banner(
        f"Data Preview — {st.session_state['file_name']}",
        f"Detected Dataset Type: {st.session_state['effective_type']} • Inspect raw records, schema types, missing values, and correlations.",
        accent="#0D9488",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _render_kpi_card("Total Rows", f"{inspection['rows']:,}", accent="#059669")
    with c2:
        _render_kpi_card("Total Columns", f"{inspection['columns']:,}", accent="#0D9488")
    with c3:
        _render_kpi_card("Missing Values", f"{inspection['missing_total']:,}", accent="#D97706")
    with c4:
        _render_kpi_card("Duplicate Rows", f"{inspection['duplicate_count']:,}", accent="#E11D48")

    st.markdown("#### Dataset Table")
    st.dataframe(df, use_container_width=True, height=340)

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### Column Names, Data Types & Missing Values")
        st.dataframe(inspection["column_info"], use_container_width=True, hide_index=True)
    with col_right:
        st.markdown("#### Numeric Summary (NumPy & Pandas)")
        num_stats = general_analysis["numeric_stats"]
        if not num_stats.empty:
            st.dataframe(num_stats, use_container_width=True, hide_index=True)
        else:
            st.info("No numeric columns detected in this dataset.")

    cat_stats = general_analysis["categorical_stats"]
    if not cat_stats.empty:
        st.markdown("#### Categorical Column Summary")
        st.dataframe(cat_stats, use_container_width=True, hide_index=True)

    corr = general_analysis["correlation_matrix"]
    if not corr.empty:
        st.markdown("#### Correlation Matrix")
        st.dataframe(corr, use_container_width=True)


def _render_student_page() -> None:
    """Dedicated Student Performance Analysis page."""
    if "working_df" not in st.session_state:
        _render_no_dataset_prompt()
        return

    analysis = st.session_state.get("domain_analysis")
    if not analysis or not analysis.get("success"):
        st.warning("Student performance analysis is unavailable for this dataset structure.")
        return

    for w in analysis.get("warnings", []):
        st.warning(w)

    kpis = analysis["kpis"]
    analyzed_df: pd.DataFrame = analysis["analyzed_df"]

    _render_page_banner(
        "Student Performance Analysis",
        "Comprehensive evaluation of subject marks, percentages, A–Fail grades, pass rates, and attendance.",
        accent="#059669",
    )
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        _render_kpi_card("Students", str(kpis["total_students"]), accent="#059669")
    with c2:
        _render_kpi_card("Class Average", f"{kpis['class_average_pct']:.1f}%", accent="#0D9488")
    with c3:
        _render_kpi_card(
            "Pass / Fail",
            f"{kpis['pass_count']} / {kpis['fail_count']}",
            f"{kpis['pass_rate']:.1f}% Pass Rate",
            "#10B981",
        )
    with c4:
        _render_kpi_card(
            "Score Range",
            f"{kpis['lowest_total']:.0f} - {kpis['highest_total']:.0f}",
            "Total Marks",
            "#D97706",
        )
    with c5:
        att_val = f"{kpis['avg_attendance']:.1f}%" if kpis["avg_attendance"] is not None else "N/A"
        _render_kpi_card("Avg Attendance", att_val, accent="#EA580C")

    _render_insights(analysis["insights"], "Student Performance Insights")

    st.markdown("---")
    col_subj, col_grade = st.columns([1.4, 0.8])
    with col_subj:
        st.markdown("#### Subject-Wise Statistical Summary")
        st.dataframe(analysis["subject_summary"], use_container_width=True, hide_index=True)
    with col_grade:
        st.markdown("#### Grade Distribution")
        st.dataframe(analysis["grade_distribution"], use_container_width=True, hide_index=True)

    col_top, col_improve = st.columns(2)
    with col_top:
        st.markdown("#### Top-Performing Students (Top 5)")
        st.dataframe(analysis["top_performers"], use_container_width=True, hide_index=True)
    with col_improve:
        st.markdown("#### Students Needing Improvement")
        if analysis["needs_improvement"].empty:
            st.success("All students meet target performance and attendance thresholds!")
        else:
            st.dataframe(analysis["needs_improvement"], use_container_width=True, hide_index=True)

    st.markdown("#### Full Student Scorecard (Interactive Filter)")
    f1, f2 = st.columns(2)
    with f1:
        selected_grades = st.multiselect(
            "Filter by Grade",
            options=["A", "B", "C", "D", "Fail"],
            default=["A", "B", "C", "D", "Fail"],
        )
    with f2:
        selected_status = st.multiselect(
            "Filter by Status",
            options=["Pass", "Fail"],
            default=["Pass", "Fail"],
        )
    filtered = analyzed_df[
        analyzed_df["Grade"].isin(selected_grades) & analyzed_df["Status"].isin(selected_status)
    ]
    st.dataframe(filtered, use_container_width=True, hide_index=True)


def _render_sales_page() -> None:
    """Dedicated Sales Analysis page."""
    if "working_df" not in st.session_state:
        _render_no_dataset_prompt()
        return

    analysis = st.session_state.get("domain_analysis")
    if not analysis or not analysis.get("success"):
        st.warning("Sales analysis is unavailable for this dataset structure.")
        return

    for w in analysis.get("warnings", []):
        st.warning(w)

    kpis = analysis["kpis"]
    _render_page_banner(
        "Sales Performance Analysis",
        "Revenue, profit margins, top-selling products, category breakdown, and monthly growth trends.",
        accent="#0D9488",
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        _render_kpi_card("Total Revenue", f"${kpis['total_revenue']:,.2f}", accent="#059669")
    with c2:
        _render_kpi_card(
            "Total Profit",
            f"${kpis['total_profit']:,.2f}",
            f"Margin: {kpis['profit_margin_pct']:.1f}%",
            "#10B981",
        )
    with c3:
        _render_kpi_card("Units Sold", f"{kpis['total_quantity']:,}", f"{kpis['total_orders']} Orders", "#0D9488")
    with c4:
        _render_kpi_card("Max Sale", f"${kpis['max_sale']:,.2f}", kpis["max_sale_product"], "#D97706")
    with c5:
        _render_kpi_card("Min Sale", f"${kpis['min_sale']:,.2f}", kpis["min_sale_product"], "#E11D48")

    _render_insights(analysis["insights"], "Sales Analytical Insights")

    st.markdown("---")
    c_prod, c_cat = st.columns(2)
    with c_prod:
        st.markdown("#### Best-Selling Products")
        st.dataframe(analysis["product_summary"], use_container_width=True, hide_index=True)
    with c_cat:
        st.markdown("#### Category-Wise Sales")
        if not analysis["category_summary"].empty:
            st.dataframe(analysis["category_summary"], use_container_width=True, hide_index=True)
        else:
            st.info("No 'Category' column found in dataset.")

    st.markdown("#### Monthly Sales Trends")
    if not analysis["monthly_trends"].empty:
        st.dataframe(analysis["monthly_trends"], use_container_width=True, hide_index=True)
    else:
        st.info("Monthly trend data unavailable (missing or unrecognized date values).")


def _render_expense_page() -> None:
    """Dedicated Expense Analysis page."""
    if "working_df" not in st.session_state:
        _render_no_dataset_prompt()
        return

    analysis = st.session_state.get("domain_analysis")
    if not analysis or not analysis.get("success"):
        st.warning("Expense analysis is unavailable for this dataset structure.")
        return

    for w in analysis.get("warnings", []):
        st.warning(w)

    kpis = analysis["kpis"]
    _render_page_banner(
        "Expense & Budget Analysis",
        "Total spending, category distribution, monthly expense patterns, and payment method comparison.",
        accent="#D97706",
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        _render_kpi_card("Total Expenses", f"${kpis['total_expenses']:,.2f}", f"{kpis['total_transactions']} txns", "#E11D48")
    with c2:
        _render_kpi_card("Average Expense", f"${kpis['average_expense']:,.2f}", f"Median: ${kpis['median_expense']:,.2f}", "#059669")
    with c3:
        _render_kpi_card("Highest Category", kpis["highest_category"], accent="#D97706")
    with c4:
        _render_kpi_card("Min / Max Txn", f"${kpis['min_expense']:,.0f} / ${kpis['max_expense']:,.0f}", accent="#0D9488")
    with c5:
        _render_kpi_card("Top Payment", kpis["top_payment_method"], accent="#EA580C")

    _render_insights(analysis["insights"], "Expense Analytical Insights")

    st.markdown("---")
    c_cat, c_pay = st.columns(2)
    with c_cat:
        st.markdown("#### Category-Wise Expense Breakdown")
        st.dataframe(analysis["category_summary"], use_container_width=True, hide_index=True)
    with c_pay:
        st.markdown("#### Payment Method Comparison")
        if not analysis["payment_summary"].empty:
            st.dataframe(analysis["payment_summary"], use_container_width=True, hide_index=True)
        else:
            st.info("No 'Payment_Method' column found in dataset.")

    st.markdown("#### Monthly Expense Breakdown")
    if not analysis["monthly_expenses"].empty:
        st.dataframe(analysis["monthly_expenses"], use_container_width=True, hide_index=True)
    else:
        st.info("Monthly expense trend unavailable (missing or unrecognized date values).")


def _render_general_analysis_page() -> None:
    """Generic Statistical Analysis page for custom / general CSV datasets."""
    if "working_df" not in st.session_state:
        _render_no_dataset_prompt()
        return

    general_analysis = st.session_state["general_analysis"]
    inspection = st.session_state["inspection"]

    _render_page_banner(
        "General Statistical Analysis",
        "Descriptive statistics (mean, median, mode, std dev), categorical distributions, and correlations.",
        accent="#E11D48",
    )
    _render_insights(general_analysis["insights"], "Automated Statistical Insights")

    st.markdown("#### Descriptive Statistics (Numeric Columns)")
    if not general_analysis["numeric_stats"].empty:
        st.dataframe(general_analysis["numeric_stats"], use_container_width=True, hide_index=True)
    else:
        st.info("No numeric columns available for descriptive statistics.")

    if not general_analysis["categorical_stats"].empty:
        st.markdown("#### Categorical Summary")
        st.dataframe(general_analysis["categorical_stats"], use_container_width=True, hide_index=True)

    if not general_analysis["correlation_matrix"].empty:
        st.markdown("#### Correlation Matrix")
        st.dataframe(general_analysis["correlation_matrix"], use_container_width=True)

    st.markdown("#### Column Diagnostics")
    st.dataframe(inspection["column_info"], use_container_width=True, hide_index=True)


def _render_visualization_page() -> None:
    """Display generated Matplotlib charts with individual PNG downloads."""
    if "working_df" not in st.session_state:
        _render_no_dataset_prompt()
        return

    charts: List[Dict[str, str]] = st.session_state.get("charts", [])
    _render_page_banner(
        f"Data Visualizations — {st.session_state['effective_type']}",
        "Interactive gallery of Matplotlib charts generated directly from your active dataset.",
        accent="#0D9488",
    )

    if not charts:
        st.warning("This dataset does not contain enough suitable numeric or categorical data to generate charts.")
        return

    for idx in range(0, len(charts), 2):
        cols = st.columns(2)
        for col_offset in range(2):
            if idx + col_offset >= len(charts):
                break
            chart = charts[idx + col_offset]
            with cols[col_offset]:
                st.markdown(f"##### {chart['title']}")
                img_bytes = read_file_bytes(chart["path"])
                if img_bytes:
                    st.image(img_bytes, use_container_width=True)
                    if chart.get("caption"):
                        st.caption(chart["caption"])
                    st.download_button(
                        label=f"Download {chart['title']} (PNG)",
                        data=img_bytes,
                        file_name=Path(chart["path"]).name,
                        mime="image/png",
                        key=f"viz_dl_{idx + col_offset}",
                    )


def _render_download_reports_page() -> None:
    """Download Analyzed CSV, PNG Charts, and PDF Report."""
    if "working_df" not in st.session_state:
        _render_no_dataset_prompt()
        return

    _render_page_banner(
        "Download Reports & Exports",
        "Export processed CSV data, individual high-resolution PNG charts, and a formatted PDF analysis report.",
        accent="#D97706",
    )

    domain_analysis = st.session_state.get("domain_analysis")
    export_df = (
        domain_analysis["analyzed_df"]
        if domain_analysis and domain_analysis.get("success") and "analyzed_df" in domain_analysis
        else st.session_state["working_df"]
    )
    base_stem = Path(st.session_state["file_name"]).stem

    col_csv, col_pdf = st.columns(2)
    with col_csv:
        st.markdown("#### 1. Export Analyzed Dataset (CSV)")
        st.write("Download the processed dataset including calculated columns (e.g., Totals, Grades, Revenue).")
        csv_bytes = dataframe_to_csv_bytes(export_df)
        st.download_button(
            label="Download Analyzed CSV",
            data=csv_bytes,
            file_name=f"{base_stem}_analyzed.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True,
        )

    with col_pdf:
        st.markdown("#### 2. Export Full PDF Analysis Report")
        st.write("Includes project header, dataset overview, statistical tables, insights, charts, and conclusion.")
        pdf_path = REPORTS_DIR / f"{base_stem}_analysis_report.pdf"
        pdf_bytes = generate_pdf_report(
            output_path=pdf_path,
            dataset_name=st.session_state["file_name"],
            dataset_type=st.session_state["effective_type"],
            inspection=st.session_state["inspection"],
            general_analysis=st.session_state["general_analysis"],
            domain_analysis=domain_analysis,
            insights=st.session_state["combined_insights"],
            charts=st.session_state.get("charts", []),
        )
        st.download_button(
            label="Download PDF Report",
            data=pdf_bytes,
            file_name=pdf_path.name,
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )

    st.markdown("---")
    st.markdown("#### 3. Download Generated Charts (PNG)")
    charts = st.session_state.get("charts", [])
    if not charts:
        st.info("No PNG charts were generated for the current dataset.")
        return

    cols = st.columns(min(3, len(charts)))
    for idx, chart in enumerate(charts):
        img_bytes = read_file_bytes(chart["path"])
        if not img_bytes:
            continue
        with cols[idx % len(cols)]:
            st.markdown(f"**{chart['title']}**")
            st.download_button(
                label="Download PNG",
                data=img_bytes,
                file_name=Path(chart["path"]).name,
                mime="image/png",
                key=f"report_png_{idx}",
                use_container_width=True,
            )


def main() -> None:
    """Application entrypoint."""
    _inject_custom_css()

    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "Home"

    st.markdown(
        """
        <div class="main-header">
            <div class="main-header-tag">Automated Analytics Suite</div>
            <h1>Smart CSV Analyzer</h1>
            <p>Automated Data Analysis &amp; Visualization System &bull; Student Performance, Sales &amp; Expense Intelligence</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    active_type = st.session_state.get("effective_type")
    nav_items = [
        ("Home", "🏠"),
        ("Upload CSV", "📤"),
        ("Data Preview", "📋"),
    ]
    if active_type == DATASET_STUDENT:
        nav_items.append(("Student Performance Analysis", "🎓"))
    elif active_type == DATASET_SALES:
        nav_items.append(("Sales Analysis", "📈"))
    elif active_type == DATASET_EXPENSE:
        nav_items.append(("Expense Analysis", "💳"))
    elif active_type == DATASET_GENERAL:
        nav_items.append(("Statistical Analysis", "📐"))

    nav_items.extend([
        ("Data Visualization", "📊"),
        ("Download Reports", "📥"),
    ])

    valid_pages = [name for name, _ in nav_items]
    if st.session_state["current_page"] not in valid_pages:
        st.session_state["current_page"] = "Home"

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">📊 Smart CSV Analyzer</div>
                <div class="sidebar-brand-sub">Automated Analytics &amp; Reports</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-section-label">Navigation</div>', unsafe_allow_html=True)

        for page_name, icon in nav_items:
            is_active = st.session_state["current_page"] == page_name
            if st.button(
                f"{icon}  {page_name}",
                key=f"nav_{page_name}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state["current_page"] = page_name
                st.rerun()

        st.markdown('<div class="sidebar-section-label" style="margin-top: 1.2rem;">Active Dataset</div>', unsafe_allow_html=True)
        if "working_df" in st.session_state:
            safe_file = html.escape(str(st.session_state["file_name"]))
            safe_type = html.escape(str(st.session_state["effective_type"]))
            rows_cnt = st.session_state["inspection"]["rows"]
            cols_cnt = st.session_state["inspection"]["columns"]
            st.markdown(
                f"""
                <div class="sidebar-dataset-card">
                    <div class="sidebar-pill">{safe_type}</div>
                    <div class="sidebar-dataset-name">{safe_file}</div>
                    <div class="sidebar-dataset-meta">
                        Rows: <b>{rows_cnt:,}</b> &nbsp;&bull;&nbsp; Columns: <b>{cols_cnt:,}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="sidebar-dataset-card" style="border-left-color: #64748B;">
                    <div class="sidebar-dataset-name">No CSV Loaded</div>
                    <div class="sidebar-dataset-meta">Upload a CSV or select a sample dataset to start.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    selected_page = st.session_state["current_page"]
    if selected_page == "Home":
        _render_home_page()
    elif selected_page == "Upload CSV":
        _render_upload_page()
    elif selected_page == "Data Preview":
        _render_data_preview_page()
    elif selected_page == "Student Performance Analysis":
        _render_student_page()
    elif selected_page == "Sales Analysis":
        _render_sales_page()
    elif selected_page == "Expense Analysis":
        _render_expense_page()
    elif selected_page == "Statistical Analysis":
        _render_general_analysis_page()
    elif selected_page == "Data Visualization":
        _render_visualization_page()
    elif selected_page == "Download Reports":
        _render_download_reports_page()


if __name__ == "__main__":
    main()
