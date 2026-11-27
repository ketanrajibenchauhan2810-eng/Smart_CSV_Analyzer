# Smart CSV Analyzer – Automated Data Analysis and Visualization System

A complete, interactive Python and Streamlit web application for uploading CSV datasets, automatically detecting dataset schemas, performing NumPy & Pandas statistical analysis, generating Matplotlib visualizations, extracting data-driven insights, and exporting CSV, PNG, and PDF reports.

## Features

- **Automatic Dataset Detection**: Classifies uploaded CSVs into **Student Dataset**, **Sales Dataset**, **Expense Dataset**, or **General CSV Dataset**.
- **Student Performance Analysis**: Calculates total marks, averages, percentages, letter grades (`A`, `B`, `C`, `D`, `Fail`), pass/fail rates, subject-wise averages, attendance metrics, top performers, and students needing improvement.
- **Sales Analysis**: Computes total revenue, profit, margins, best-selling products, category-wise shares, max/min orders, and monthly sales trends.
- **Expense Analysis**: Summarizes total and average expenses, highest spending categories, monthly expenditure trends, and payment method comparisons.
- **General CSV Fallback**: Automatically computes descriptive statistics (`mean`, `median`, `mode`, `std dev`, `min`, `max`, `sum`, `count`), missing/duplicate diagnostics, correlation matrix, and relevant charts for any custom CSV.
- **Downloadable Reports**: Export analyzed data as `.csv`, charts as `.png`, and complete formatted analysis reports as `.pdf`.
- **Resilient Error Handling**: Safely handles invalid/empty CSVs, mixed encodings, unexpected columns, non-numeric cells, missing data, duplicates, and unrecognized date formats.

## Project Structure

```text
Smart_CSV_Analyzer/
├── app.py
├── requirements.txt
├── README.md
├── datasets/
│   ├── student_data.csv
│   ├── sales_data.csv
│   └── expense_data.csv
├── modules/
│   ├── __init__.py
│   ├── csv_handler.py
│   ├── data_analysis.py
│   ├── student_analysis.py
│   ├── sales_analysis.py
│   ├── expense_analysis.py
│   ├── visualization.py
│   └── report_generator.py
├── charts/
└── reports/
```

## Setup & Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Launch the Streamlit application:
   ```bash
   streamlit run app.py
   ```
