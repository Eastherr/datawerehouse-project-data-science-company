import os
import re
import ast
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# ==========================================================
# 1. DEFINE PROJECT PATHS (Matches extraction.py structure)
# ==========================================================
BASE_DIR = Path(__file__).resolve().parent
if not (BASE_DIR / "data" / "raw").exists() and (BASE_DIR.parent / "data" / "raw").exists():
    BASE_DIR = BASE_DIR.parent

RAW_FOLDER = BASE_DIR / "data" / "raw"
TRANSFORMED_FOLDER = BASE_DIR / "data" / "transformed"
TRANSFORMED_USAGE_FOLDER = TRANSFORMED_FOLDER / "usage_events"
REJECTED_FOLDER = BASE_DIR / "data" / "rejected"

# ==========================================================
# 2. STANDARDIZATION MAPS
# ==========================================================
CURRENCY_MAP = {
    "USD": "USD", "US$": "USD", "$": "USD",
    "EUR": "EUR", "EURO": "EUR", "€": "EUR",
    "GBP": "GBP", "£": "GBP",
    "DZD": "DZD", "DA": "DZD",
    "AED": "AED",
    "": "UNKNOWN", "NULL": "UNKNOWN", "N/A": "UNKNOWN",
    "UNKNOWN": "UNKNOWN", "-": "UNKNOWN", "NAN": "UNKNOWN",
}

FX_TO_USD = {
    "USD": 1.00,
    "EUR": 1.08,
    "GBP": 1.27,
    "AED": 0.2723,
    "DZD": 0.0074,
    "UNKNOWN": 1.00,
}

DEPARTMENT_MAP = {
    "consulting": "Consulting",
    "customer support": "Customer Support", "support": "Customer Support",
    "data engineering": "Data Engineering", "de": "Data Engineering", "data eng": "Data Engineering", "engineering": "Data Engineering",
    "data science": "Data Science", "ds": "Data Science", "data sci.": "Data Science",
    "finance": "Finance",
    "hr": "HR",
    "marketing": "Marketing",
    "product": "Product",
    "sales": "Sales",
}

SERVICE_TYPE_MAP = {
    "bi": "BI Dashboarding", "bi dashboarding": "BI Dashboarding", "dashboards": "BI Dashboarding",
    "computer vision": "Computer Vision", "cv": "Computer Vision",
    "data audit": "Data Audit",
    "data strategy": "Data Strategy",
    "etl": "ETL/Pipeline Build", "etl / pipeline": "ETL/Pipeline Build", "etl/pipeline build": "ETL/Pipeline Build", "pipeline build": "ETL/Pipeline Build",
    "forecasting": "Forecasting",
    "time series": "Time Series",
    "machine learning": "ML Model Development", "ml dev": "ML Model Development", "ml model dev.": "ML Model Development", "ml model development": "ML Model Development",
    "mlops setup": "MLOps Setup",
    "nlp": "NLP",
    "training": "Training/Workshop", "training/workshop": "Training/Workshop", "workshop": "Training/Workshop",
    "": "Unknown", "-": "Unknown", "n/a": "Unknown", "nan": "Unknown", "null": "Unknown", "unknown": "Unknown",
}

PROJECT_STATUS_MAP = {
    "canceled": "Cancelled", "cancelled": "Cancelled",
    "closed": "Completed", "completed": "Completed", "done": "Completed",
    "in progress": "In Progress", "ongoing": "In Progress", "wip": "In Progress",
    "on hold": "On Hold",
}

ROLE_MAP = {
    "analyst": "Analyst",
    "consultant": "Consultant",
    "sr. consultant": "Senior Consultant",
    "data engineer": "Data Engineer",
    "data scientist": "Data Scientist", "ds": "Data Scientist",
    "ml eng.": "ML Engineer", "ml engineer": "ML Engineer", "mle": "ML Engineer",
    "pm": "PM",
}

INVOICE_LINE_MAP = {
    "api usage": "API Usage", "api usage fees": "API Usage",
    "consulting": "Consulting",
    "data license": "Dataset License", "dataset license": "Dataset License", "dataset licence": "Dataset License",
    "subscription": "Subscription",
    "training": "Training",
}

INVOICE_STATUS_MAP = {
    "paid": "Paid", "settled": "Paid",
    "overdue": "Overdue", "late": "Overdue",
    "open": "Pending", "pending": "Pending",
    "cancelled": "Cancelled", "void": "Cancelled",
}

PAYMENT_METHOD_MAP = {
    "": "Unknown",
    "ach": "ACH",
    "bank transfer": "Wire Transfer", "wire": "Wire Transfer", "wire transfer": "Wire Transfer",
    "cc": "Credit Card", "card": "Credit Card", "credit card": "Credit Card",
    "cash": "Cash",
    "check": "Check",
    "paypal": "PayPal",
}

PRIORITY_MAP = {
    "p1": "Critical", "critical": "Critical", "urgent": "Critical", "urgewnt": "Critical",
    "p2": "High", "high": "High",
    "p3": "Medium", "medium": "Medium", "normal": "Medium",
    "p4": "Low", "low": "Low",
}

PRODUCT_MAP = {
    "api": "API",
    "automl": "AutoML", "auto-ml": "AutoML", "automlk": "AutoML", "auto ml": "AutoML",
    "notebookhub": "NotebookHub", "notebook hub": "NotebookHub",
    "platform": "Platform",
    "marketplace": "Marketplace",
}

COUNTRY_MAP = {
    "UNITED STATES": "US", "USA": "US", "U.S.": "US",
    "INDIA": "IN", "IND": "IN",
    "UNITED KINGDOM": "GB", "UK": "GB", "GBR": "GB",
    "GERMANY": "DE", "DEU": "DE", "DEUTSCHLAND": "DE",
    "FRANCE": "FR", "FRA": "FR",
    "CANADA": "CA", "CAN": "CA",
    "MOROCCO": "MA", "MAR": "MA",
    "UAE": "AE", "ARE": "AE", "UNITED ARAB EMIRATES": "AE",
    "NETHERLANDS": "NL", "NLD": "NL", "HOLLAND": "NL",
    "ALGERIA": "DZ", "DZA": "DZ",
    "EGYPT": "EG", "EGY": "EG",
    "SAUDI ARABIA": "SA", "SAU": "SA", "KSA": "SA",
    "N/A": "UNKNOWN", "NAN": "UNKNOWN", "NULL": "UNKNOWN", "-": "UNKNOWN", "": "UNKNOWN",
}


# ==========================================================
# 3. REUSABLE ETL HELPERS
# ==========================================================
def read_raw_csv(filepath: Path) -> pd.DataFrame:
    """Reads raw CSV from data/raw, auto-detects ',' vs ';', and adds audit metadata."""
    with open(filepath, "r", encoding="utf-8-sig", errors="replace") as f:
        header = f.readline()
    try:
        sep = csv.Sniffer().sniff(header, delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ";" if header.count(";") > header.count(",") else ","

    df = pd.read_csv(
        filepath,
        sep=sep,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
        encoding_errors="replace",
    )
    if "_ingested_at" not in df.columns:
        df["_ingested_at"] = datetime.now(timezone.utc).isoformat()
    if "_source_file" not in df.columns:
        df["_source_file"] = filepath.name
    return df

def clean_id(series: pd.Series, strip_prefix_c: bool = False) -> pd.Series:
    s = series.astype(str).str.strip()
    s = s.where(~s.isin({"nan", "NaN", "None", "NA", "N/A", "NULL"}), "")
    s = s.str.replace(r"\.0$", "", regex=True)
    if strip_prefix_c:
        s = s.str.replace(r"^C(?=\d+)", "", regex=True)
    return s

def map_clean(series: pd.Series, mapping: dict, default_case: str = "title") -> pd.Series:
    s = series.astype(str).str.strip()
    mapped = s.str.lower().map(mapping)
    if default_case == "title":
        fallback = s.str.title()
    elif default_case == "upper":
        fallback = s.str.upper()
    else:
        fallback = s
    return mapped.fillna(fallback)


def parse_smart_number(series: pd.Series) -> pd.Series:
    def _convert(val):
        if val is None:
            return np.nan
        s = str(val).strip()
        if s.upper() in ("", "NA", "N/A", "NAN", "NONE", "NULL", "-", "??"):
            return np.nan

        multiplier = 1.0
        upper_s = s.upper()
        if re.search(r"\d\s*K\b", upper_s):
            multiplier = 1_000.0
        elif re.search(r"\d\s*M\b", upper_s):
            multiplier = 1_000_000.0

        s = re.sub(r"(?i)\b(USD|US\$|EUR|EURO|DZD|DA|GBP|AED)\b", "", s)
        s = re.sub(r"[$€£\s]", "", s)
        s = re.sub(r"(?i)[KM]$", "", s).strip()

        if s == "":
            return np.nan

        if "," in s and "." in s:
            if s.rfind(",") > s.rfind("."):
                s = s.replace(".", "").replace(",", ".")
            else:
                s = s.replace(",", "")
        elif "," in s:
            after_comma = s.split(",")[-1]
            if len(after_comma) in (1, 2):
                s = s.replace(",", ".")
            else:
                s = s.replace(",", "")

        try:
            return float(s) * multiplier
        except ValueError:
            return np.nan

    return series.map(_convert)


def parse_mixed_datetime(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    s = s.replace({"0000-00-00": None, "": None, "NA": None, "N/A": None, "nan": None, "None": None, "??": None})

    result = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns, UTC]")
    valid = s.notna()

    is_digits = valid & s.str.fullmatch(r"\d+")
    mask_ms = is_digits & (s.str.len() == 13)
    mask_sec = is_digits & (s.str.len() == 10)
    mask_ymd = is_digits & (s.str.len() == 8)

    if mask_ms.any():
        result.loc[mask_ms] = pd.to_datetime(s.loc[mask_ms].astype(float), unit="ms", utc=True, errors="coerce")
    if mask_sec.any():
        result.loc[mask_sec] = pd.to_datetime(s.loc[mask_sec].astype(float), unit="s", utc=True, errors="coerce")
    if mask_ymd.any():
        result.loc[mask_ymd] = pd.to_datetime(s.loc[mask_ymd], format="%Y%m%d", utc=True, errors="coerce")

    remaining = valid & ~is_digits
    if remaining.any():
        mask_slash = remaining & s.str.contains("/", na=False)
        if mask_slash.any():
            result.loc[mask_slash] = pd.to_datetime(
                s.loc[mask_slash], dayfirst=True, format="mixed", utc=True, errors="coerce"
            )
        mask_other = remaining & ~mask_slash
        if mask_other.any():
            result.loc[mask_other] = pd.to_datetime(
                s.loc[mask_other], format="mixed", utc=True, errors="coerce"
            )

    return result.dt.tz_localize(None)


def parse_dict_series(series: pd.Series) -> list[dict]:
    out = []
    for val in series:
        if not isinstance(val, str) or val.strip() == "":
            out.append({})
            continue
        txt = val.strip()
        try:
            parsed = json.loads(txt)
            out.append(parsed if isinstance(parsed, dict) else {})
        except json.JSONDecodeError:
            try:
                parsed = json.loads(txt.replace("'", '"'))
                out.append(parsed if isinstance(parsed, dict) else {})
            except json.JSONDecodeError:
                try:
                    parsed = ast.literal_eval(txt)
                    out.append(parsed if isinstance(parsed, dict) else {})
                except Exception:
                    out.append({})
    return out


def deduplicate(df: pd.DataFrame, pk_cols: list[str]) -> pd.DataFrame:
    if "_ingested_at" in df.columns:
        df = df.sort_values("_ingested_at", ascending=False)
    return df.drop_duplicates(subset=pk_cols, keep="first").copy()


def split_rejected(df: pd.DataFrame, bad_mask: pd.Series, reason: str, table_name: str) -> pd.DataFrame:
    """Routes invalid rows to data/rejected/ and returns only valid rows."""
    bad_rows = df[bad_mask].copy()
    if not bad_rows.empty:
        REJECTED_FOLDER.mkdir(parents=True, exist_ok=True)
        bad_rows["_error_reason"] = reason
        r_path = REJECTED_FOLDER / f"{table_name}_rejected.csv"
        write_header = not r_path.exists()
        bad_rows.to_csv(r_path, mode="a", header=write_header, index=False)
    return df[~bad_mask].copy()


def normalize_currency(currency_series: pd.Series, raw_amount_series: pd.Series | None = None) -> pd.Series:
    cur = currency_series.astype(str).str.strip().str.upper().map(CURRENCY_MAP).fillna("UNKNOWN")
    if raw_amount_series is not None:
        raw_up = raw_amount_series.astype(str).str.upper()
        cur = np.where((cur == "UNKNOWN") & raw_up.str.contains(r"\$|USD", regex=True), "USD", cur)
        cur = np.where((cur == "UNKNOWN") & raw_up.str.contains(r"€|EUR", regex=True), "EUR", cur)
        cur = np.where((cur == "UNKNOWN") & raw_up.str.contains(r"£|GBP", regex=True), "GBP", cur)
        cur = np.where((cur == "UNKNOWN") & raw_up.str.contains(r"\bDZD\b|\bDA\b", regex=True), "DZD", cur)
        cur = np.where((cur == "UNKNOWN") & raw_up.str.contains(r"\bAED\b", regex=True), "AED", cur)
    return pd.Series(cur, index=currency_series.index)


# ==========================================================
# 4. PER-TABLE TRANSFORMATIONS
# ==========================================================
def transform_employees(df: pd.DataFrame) -> pd.DataFrame:
    df["employee_id"] = clean_id(df["employee_id"])
    df["manager_id"] = clean_id(df["manager_id"])
    df = deduplicate(df, ["employee_id"])

    df["department"] = map_clean(df["department"], DEPARTMENT_MAP)
    df["job_level"] = df["job_level"].astype(str).str.strip().str.upper()
    df["work_location"] = df["work_location"].astype(str).str.strip().str.title()
    df["employment_status"] = df["employment_status"].astype(str).str.strip().str.title()

    df["hire_date"] = parse_mixed_datetime(df["hire_date"]).dt.date
    df["annual_salary"] = parse_smart_number(df["annual_salary"])

    skills_clean = (
        df["skills"].astype(str)
        .str.replace(r"[|;]", ",", regex=True)
        .apply(lambda x: ", ".join([s.strip().lower() for s in x.split(",") if s.strip()]))
    )
    df["skills"] = skills_clean
    df["primary_skill"] = skills_clean.str.split(",").str[0].str.strip()

    df = split_rejected(
        df,
        (df["employee_id"] == "") | df["annual_salary"].isna() | (df["annual_salary"] <= 0),
        "Invalid employee_id or annual_salary",
        "employees",
    )
    return df


def transform_projects(df: pd.DataFrame) -> pd.DataFrame:
    df["project_id"] = clean_id(df["project_id"])
    df["client_id"] = clean_id(df["client_id"], strip_prefix_c=True)
    df["lead_employee_id"] = clean_id(df["lead_employee_id"])
    df = deduplicate(df, ["project_id"])

    df["service_type"] = map_clean(df["service_type"], SERVICE_TYPE_MAP)
    df["status"] = map_clean(df["status"], PROJECT_STATUS_MAP)

    df["start_date"] = parse_mixed_datetime(df["start_date"]).dt.date
    df["end_date"] = parse_mixed_datetime(df["end_date"]).dt.date
    df["original_currency"] = normalize_currency(df["currency"], df["budget"])
    df["budget_orig"] = parse_smart_number(df["budget"])
    df["budget_usd"] = (df["budget_orig"] * df["original_currency"].map(FX_TO_USD).fillna(1.0)).round(2)

    df["team_size"] = pd.to_numeric(df["team_size"], errors="coerce").astype("Int64")
    df["hours_logged"] = parse_smart_number(df["hours_logged"])
    df["satisfaction_score"] = parse_smart_number(df["satisfaction_score"])

    df = split_rejected(
        df,
        (df["project_id"] == "") | df["budget_usd"].isna() | (df["budget_usd"] < 0),
        "Missing project_id or invalid budget",
        "projects",
    )
    return df


def transform_timesheets(df: pd.DataFrame) -> pd.DataFrame:
    df["entry_id"] = clean_id(df["entry_id"])
    df["employee_id"] = clean_id(df["employee_id"])
    df["project_id"] = clean_id(df["project_id"])
    df = deduplicate(df, ["entry_id"])

    df["role"] = map_clean(df["role"], ROLE_MAP)
    df["work_date"] = parse_mixed_datetime(df["work_date"]).dt.date
    df["hours"] = parse_smart_number(df["hours"])
    df["hourly_rate"] = parse_smart_number(df["hourly_rate"])
    df["is_billable"] = df["billable"].astype(str).str.strip().str.upper().isin(["Y", "YES", "TRUE", "1"]).astype(int)
    df["billable_amount"] = (df["hours"] * df["hourly_rate"] * df["is_billable"]).round(2)

    df = split_rejected(
        df,
        (df["entry_id"] == "") | df["work_date"].isna() | df["hours"].isna() | (df["hours"] <= 0) | (df["hours"] > 24),
        "Invalid entry_id, work_date, or hours out of range (0-24)",
        "timesheets",
    )
    return df


def transform_invoices(df: pd.DataFrame) -> pd.DataFrame:
    df["invoice_no"] = clean_id(df["invoice_no"])
    df["client_id"] = clean_id(df["client_id"], strip_prefix_c=True)
    df["project_id"] = clean_id(df["project_id"])
    df = deduplicate(df, ["invoice_no", "line_type"])

    df["line_type"] = map_clean(df["line_type"], INVOICE_LINE_MAP)
    df["status"] = map_clean(df["status"], INVOICE_STATUS_MAP)
    df["payment_method"] = map_clean(df["payment_method"], PAYMENT_METHOD_MAP)

    df["invoice_date"] = parse_mixed_datetime(df["invoice_date"])
    df["due_date"] = parse_mixed_datetime(df["due_date"])
    df["payment_date"] = parse_mixed_datetime(df["payment_date"])

    df["original_currency"] = normalize_currency(df["currency"], df["amount"])
    df["amount_orig"] = parse_smart_number(df["amount"])
    df["amount_usd"] = (df["amount_orig"] * df["original_currency"].map(FX_TO_USD).fillna(1.0)).round(2)

    df["tax_rate"] = parse_smart_number(df["tax_rate"]).fillna(0.0)
    bad_tax = (df["tax_rate"] < 0) | (df["tax_rate"] > 1)

    df["tax_amount_usd"] = (df["amount_usd"] * df["tax_rate"]).round(2)
    df["total_amount_usd"] = (df["amount_usd"] + df["tax_amount_usd"]).round(2)
    df["days_to_pay"] = (df["payment_date"] - df["invoice_date"]).dt.days
    df["is_overdue"] = (
        (df["payment_date"] > df["due_date"]) | (df["status"].str.lower() == "overdue")
    ).astype(int)

    df = split_rejected(
        df,
        (df["invoice_no"] == "") | df["amount_usd"].isna() | (df["amount_usd"] < 0) | bad_tax | (df["total_amount_usd"] < 0),
        "Missing invoice_no, negative amount, or invalid tax_rate",
        "invoices",
    )

    for c in ["invoice_date", "due_date", "payment_date"]:
        df[c] = df[c].dt.date
    return df


def transform_support_tickets(df: pd.DataFrame) -> pd.DataFrame:
    df["ticket_id"] = clean_id(df["ticket_id"])
    df["client_id"] = clean_id(df["client_id"], strip_prefix_c=True)
    df["agent_id"] = clean_id(df["agent_id"])
    df = deduplicate(df, ["ticket_id"])

    df["subject"] = df["subject"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip().str.title()
    df["channel"] = df["channel"].astype(str).str.strip().str.lower()

    df["created_at"] = parse_mixed_datetime(df["created_at"])
    df["resolved_at"] = parse_mixed_datetime(df["resolved_at"])
    df["first_response_min"] = parse_smart_number(df["first_response_min"])
    df["csat"] = parse_smart_number(df["csat"])

    df["priority_clean"] = map_clean(df["priority"], PRIORITY_MAP)
    df["resolution_time_min"] = ((df["resolved_at"] - df["created_at"]).dt.total_seconds() / 60.0).round(2)

    meta_dicts = parse_dict_series(df["meta"])
    df["meta_tags"] = [", ".join(d.get("tags", [])) if isinstance(d.get("tags"), list) else "" for d in meta_dicts]
    df["meta_reopened"] = [int(bool(d.get("reopened", False))) if "reopened" in d else 0 for d in meta_dicts]

    df = split_rejected(
        df,
        (df["ticket_id"] == "")
        | (df["created_at"].isna() & df["resolved_at"].isna())
        | (df["first_response_min"] < 0),
        "Missing ticket_id, both timestamps missing, or negative response time",
        "support_tickets",
    )
    return df


def transform_usage_events_file(df: pd.DataFrame, seen_ids: set[str]) -> pd.DataFrame:
    if "timestamp" in df.columns and "event_ts" not in df.columns:
        df = df.rename(columns={"timestamp": "event_ts"})
    if "customer_id" in df.columns and "client_id" not in df.columns:
        df = df.rename(columns={"customer_id": "client_id"})
    if "duration_s" in df.columns:
        df["duration_ms"] = parse_smart_number(df["duration_s"]) * 1000.0
        df = df.drop(columns=["duration_s"])
    else:
        df["duration_ms"] = parse_smart_number(df["duration_ms"])

    df["event_id"] = clean_id(df["event_id"])
    df["client_id"] = clean_id(df["client_id"], strip_prefix_c=True)
    df["user_id"] = clean_id(df["user_id"])

    df = df.drop_duplicates(subset=["event_id"], keep="first").copy()
    if seen_ids:
        df = df[~df["event_id"].isin(seen_ids)].copy()
    seen_ids.update(df["event_id"].tolist())

    df["event_ts"] = parse_mixed_datetime(df["event_ts"])
    df["bytes_processed"] = parse_smart_number(df["bytes_processed"]).astype("Int64")
    df["cost_usd"] = parse_smart_number(df["cost_usd"])

    df["product"] = map_clean(df["product"], PRODUCT_MAP, default_case="raw")
    df["event_type"] = df["event_type"].astype(str).str.strip().str.lower()

    sc = df["status_code"].astype(str).str.strip().str.lower().replace({"success": "200", "ok": "200"})
    df["status_code"] = pd.to_numeric(sc, errors="coerce").astype("Int64")
    df["is_error"] = (df["status_code"].fillna(0) >= 400).astype(int)

    ctry = df["country"].astype(str).str.strip().str.upper()
    df["country"] = ctry.map(COUNTRY_MAP).fillna(ctry)

    payload_dicts = parse_dict_series(df["payload"])
    df["payload_rows"] = [d.get("rows") for d in payload_dicts]
    df["payload_cols"] = [d.get("cols") for d in payload_dicts]
    df["payload_region"] = [d.get("region", "") for d in payload_dicts]

    target_cols = [
        "event_id", "event_ts", "client_id", "user_id", "product", "event_type",
        "duration_ms", "bytes_processed", "cost_usd", "status_code", "is_error",
        "country", "payload_rows", "payload_cols", "payload_region", "_ingested_at", "_source_file"
    ]
    df = df[target_cols]

    bad_mask = (
        (df["event_id"] == "")
        | df["event_ts"].isna()
        | (df["duration_ms"] < 0)
        | (df["cost_usd"] < 0)
    )
    df = split_rejected(df, bad_mask, "Invalid event_id/event_ts or negative duration/cost", "usage_events")
    return df


# ==========================================================
# 5. PIPELINE RUNNER
# ==========================================================
def reset_rejected_folder():
    if REJECTED_FOLDER.exists():
        for f in REJECTED_FOLDER.glob("*_rejected.csv"):
            f.unlink()


def run_transformation():
    if not RAW_FOLDER.exists():
        raise FileNotFoundError(f"Raw folder not found: {RAW_FOLDER}. Run extraction.py first!")

    start_time = time.time()
    TRANSFORMED_FOLDER.mkdir(parents=True, exist_ok=True)
    TRANSFORMED_USAGE_FOLDER.mkdir(parents=True, exist_ok=True)
    reset_rejected_folder()

    print("Starting data transformation...")

    core_tables = {
        "employees": transform_employees,
        "projects": transform_projects,
        "timesheets": transform_timesheets,
        "invoices": transform_invoices,
        "support_tickets": transform_support_tickets,
    }

    total_clean = 0
    for name, fn in core_tables.items():
        matches = list(RAW_FOLDER.rglob(f"{name}.csv"))
        if not matches:
            print(f"[SKIP] Missing raw file: {name}.csv")
            continue
        raw_df = read_raw_csv(matches[0])
        clean_df = fn(raw_df)
        out_path = TRANSFORMED_FOLDER / f"{name}.csv"
        clean_df.to_csv(out_path, index=False)
        total_clean += len(clean_df)
        print(f"Transformed {name:<16} -> {len(clean_df):>8,} clean rows")

    usage_files = sorted(RAW_FOLDER.rglob("usage_events_*.csv"))
    if usage_files:
        seen_event_ids = set()
        usage_total = 0
        for path_obj in usage_files:
            raw_df = read_raw_csv(path_obj)
            clean_df = transform_usage_events_file(raw_df, seen_event_ids)
            out_path = TRANSFORMED_USAGE_FOLDER / path_obj.name
            clean_df.to_csv(out_path, index=False)
            usage_total += len(clean_df)
        total_clean += usage_total
        print(f"Transformed usage_events ({len(usage_files)} files) -> {usage_total:,} clean rows")

    total_rejected = 0
    print("\n========== REJECTED ROWS SUMMARY ==========")
    if REJECTED_FOLDER.exists():
        for rf in sorted(REJECTED_FOLDER.glob("*.csv")):
            with open(rf, encoding="utf-8", errors="replace") as f:
                r_cnt = max(0, sum(1 for _ in f) - 1)
            total_rejected += r_cnt
            print(f"  {rf.name:<30} : {r_cnt:>8,} rows")

    end_time = time.time()
    print("\n========== TRANSFORMATION SUMMARY ==========")
    print("Total clean rows      :", f"{total_clean:,}")
    print("Total rejected rows   :", f"{total_rejected:,}")
    print("Transformation time   :", round(end_time - start_time, 2), "seconds")
    print("Transformed folder    :", TRANSFORMED_FOLDER)
    print("Rejected folder       :", REJECTED_FOLDER)
    print("Transformation completed successfully!")


if __name__ == "__main__":
    run_transformation()