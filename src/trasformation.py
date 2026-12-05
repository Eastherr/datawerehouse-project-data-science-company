import re
import ast
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ==========================================================
# 1. PROJECT PATHS
# ==========================================================
BASE_DIR = Path(__file__).resolve().parent
if not (BASE_DIR / "data" / "raw").exists() and (BASE_DIR.parent / "data" / "raw").exists():
    BASE_DIR = BASE_DIR.parent

RAW_FOLDER = BASE_DIR / "data" / "raw"
TRANSFORMED_FOLDER = BASE_DIR / "data" / "transformed"
TRANSFORMED_USAGE_FOLDER = TRANSFORMED_FOLDER / "usage_events"
REJECTED_FOLDER = BASE_DIR / "data" / "rejected"
REPORTS_FOLDER = BASE_DIR / "data" / "reports"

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
# 3. REUSABLE HELPERS
# ==========================================================
def read_raw_csv(filepath: Path) -> pd.DataFrame:
    with open(filepath, "r", encoding="utf-8-sig", errors="replace") as f:
        header = f.readline()
    try:
        sep = csv.Sniffer().sniff(header, delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ";" if header.count(";") > header.count(",") else ","

    try:
        return pd.read_csv(filepath, sep=sep, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(filepath, sep=sep, dtype=str, keep_default_na=False, encoding="cp1252", encoding_errors="replace")


def clean_id(series: pd.Series, strip_prefix: bool = False, zfill_width: int = 0) -> pd.Series:
    """Cleans whitespace, '.0', optional letter prefix ('C107021', 'E1417', 'P500'), and zero-pads if needed."""
    s = series.astype(str).str.strip()
    s = s.where(~s.isin({"nan", "NaN", "None", "NA", "N/A", "NULL", ""}), "")
    s = s.str.replace(r"\.0$", "", regex=True)
    if strip_prefix:
        s = s.str.replace(r"^[CEP]-?(?=\d+)", "", regex=True)
    if zfill_width > 0:
        mask_num = s.str.fullmatch(r"\d+")
        s = s.where(~mask_num, s.str.zfill(zfill_width))
    return s.replace("", np.nan)


def clean_text(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    return s.where(~s.str.lower().isin({"", "nan", "none", "null", "na", "n/a", "??", "-"}), np.nan)


def fix_mojibake_notes(series: pd.Series) -> pd.Series:
    """Fixes broken UTF-8 replacement characters in French notes (e.g. evaluation modele, reunion client)."""
    s = clean_text(series)
    s = s.str.replace("\ufffdvaluation mod\ufffdle", "évaluation modèle", regex=False)
    s = s.str.replace("r\ufffdunion client", "réunion client", regex=False)
    s = s.str.replace("ï¿½valuation modï¿½le", "évaluation modèle", regex=False)
    s = s.str.replace("rï¿½union client", "réunion client", regex=False)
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
    res = mapped.fillna(fallback)
    return res.where(~res.isin({"", "Nan", "None", "Null"}), np.nan)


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


def parse_mixed_datetime(series: pd.Series, min_valid_year: int = 2000) -> pd.Series:
    s = series.astype(str).str.strip()
    s = s.replace({"0000-00-00": None, "": None, "NA": None, "N/A": None, "nan": None, "None": None, "??": None, "0": None})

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

    dt_naive = result.dt.tz_localize(None)
    dt_naive = dt_naive.where(dt_naive >= pd.Timestamp(f"{min_valid_year}-01-01"), pd.NaT)
    return dt_naive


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


def reject_missing_pk(df: pd.DataFrame, pk_col: str, table_name: str) -> pd.DataFrame:
    bad_mask = df[pk_col].isna()
    bad_rows = df[bad_mask].copy()
    if not bad_rows.empty:
        REJECTED_FOLDER.mkdir(parents=True, exist_ok=True)
        bad_rows["_error_reason"] = f"Missing primary key: {pk_col}"
        r_path = REJECTED_FOLDER / f"{table_name}_rejected.csv"
        write_header = not r_path.exists()
        bad_rows.to_csv(r_path, mode="a", header=write_header, index=False, encoding="utf-8-sig")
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
    df["employee_id"] = clean_id(df["employee_id"], strip_prefix=True, zfill_width=4)
    df = reject_missing_pk(df, "employee_id", "employees")
    df = df.drop_duplicates(subset=["employee_id"], keep="first").copy()

    df["manager_id"] = clean_id(df["manager_id"], strip_prefix=True, zfill_width=4)
    df["department"] = map_clean(df["department"], DEPARTMENT_MAP)
    df["job_level"] = clean_text(df["job_level"]).str.upper()
    df["work_location"] = clean_text(df["work_location"]).str.title()
    df["employment_status"] = clean_text(df["employment_status"]).str.title()

    df["hire_date"] = parse_mixed_datetime(df["hire_date"], min_valid_year=1990).dt.date
    sal = parse_smart_number(df["annual_salary"])
    df["annual_salary"] = sal.where(sal > 0, np.nan)

    skills_clean = (
        df["skills"].astype(str)
        .str.replace(r"[|;]", ",", regex=True)
        .apply(lambda x: ", ".join([s.strip().lower() for s in x.split(",") if s.strip() and s.strip().lower() not in ("nan", "none")]))
        .replace("", np.nan)
    )
    df["skills"] = skills_clean
    # Use "Unknown" member for primary_skill when skills is NA (Rule #5)
    df["primary_skill"] = skills_clean.str.split(",").str[0].str.strip().fillna("Unknown")

    clean_cols = [
        "employee_id", "department", "job_level", "hire_date", "annual_salary",
        "work_location", "manager_id", "skills", "primary_skill", "employment_status"
    ]
    return df[clean_cols]


def transform_projects(df: pd.DataFrame) -> pd.DataFrame:
    df["project_id"] = clean_id(df["project_id"], strip_prefix=True)
    df = reject_missing_pk(df, "project_id", "projects")
    df = df.drop_duplicates(subset=["project_id"], keep="first").copy()

    df["client_id"] = clean_id(df["client_id"], strip_prefix=True)
    df["lead_employee_id"] = clean_id(df["lead_employee_id"], strip_prefix=True, zfill_width=4)
    df["service_type"] = map_clean(df["service_type"], SERVICE_TYPE_MAP)
    df["status"] = map_clean(df["status"], PROJECT_STATUS_MAP)

    sd = parse_mixed_datetime(df["start_date"], min_valid_year=2005)
    ed = parse_mixed_datetime(df["end_date"], min_valid_year=2005)
    ed = ed.where(sd.isna() | ed.isna() | (ed >= sd), pd.NaT)
    df["start_date"] = sd.dt.date
    df["end_date"] = ed.dt.date

    df["original_currency"] = normalize_currency(df["currency"], df["budget"])
    b_orig = parse_smart_number(df["budget"])
    b_orig = b_orig.where(b_orig >= 0, np.nan)
    df["budget_orig"] = b_orig
    df["budget_usd"] = (b_orig * df["original_currency"].map(FX_TO_USD).fillna(1.0)).round(2)

    ts = pd.to_numeric(df["team_size"], errors="coerce")
    df["team_size"] = ts.where(ts > 0, np.nan).astype("Int64")

    hl = parse_smart_number(df["hours_logged"])
    df["hours_logged"] = hl.where(hl >= 0, np.nan)

    sat = parse_smart_number(df["satisfaction_score"])
    df["satisfaction_score"] = sat.where((sat >= 1) & (sat <= 10), np.nan)

    clean_cols = [
        "project_id", "client_id", "lead_employee_id", "service_type",
        "start_date", "end_date", "status", "original_currency",
        "budget_orig", "budget_usd", "team_size", "hours_logged", "satisfaction_score"
    ]
    return df[clean_cols]


def transform_timesheets(df: pd.DataFrame) -> pd.DataFrame:
    df["entry_id"] = clean_id(df["entry_id"])
    df = reject_missing_pk(df, "entry_id", "timesheets")
    df = df.drop_duplicates(subset=["entry_id"], keep="first").copy()

    df["employee_id"] = clean_id(df["employee_id"], strip_prefix=True, zfill_width=4)
    df["project_id"] = clean_id(df["project_id"], strip_prefix=True)
    df["role"] = map_clean(df["role"], ROLE_MAP)
    df["work_date"] = parse_mixed_datetime(df["work_date"], min_valid_year=2005).dt.date

    hrs = parse_smart_number(df["hours"])
    df["hours"] = hrs.where((hrs > 0) & (hrs <= 24), np.nan)

    rate = parse_smart_number(df["hourly_rate"])
    df["hourly_rate"] = rate.where(rate > 0, np.nan)

    b_raw = df["billable"].astype(str).str.strip().str.upper()
    is_bill = pd.Series(pd.NA, index=df.index, dtype="Int64")
    is_bill = is_bill.mask(b_raw.isin(["Y", "YES", "TRUE", "1"]), 1)
    is_bill = is_bill.mask(b_raw.isin(["N", "NO", "FALSE", "0"]), 0)
    df["is_billable"] = is_bill

    bill_amt = pd.Series(np.nan, index=df.index, dtype=float)
    bill_amt = bill_amt.mask(is_bill == 0, 0.0)
    mask_calc = (is_bill == 1) & df["hours"].notna() & df["hourly_rate"].notna()
    bill_amt.loc[mask_calc] = (df.loc[mask_calc, "hours"] * df.loc[mask_calc, "hourly_rate"]).round(2)
    df["billable_amount"] = bill_amt

    df["notes"] = fix_mojibake_notes(df["notes"])

    clean_cols = [
        "entry_id", "employee_id", "project_id", "work_date",
        "role", "hours", "hourly_rate", "is_billable", "billable_amount", "notes"
    ]
    return df[clean_cols]


def transform_invoices(df: pd.DataFrame) -> pd.DataFrame:
    df["invoice_no"] = clean_id(df["invoice_no"])
    df = reject_missing_pk(df, "invoice_no", "invoices")
    df["line_type"] = map_clean(df["line_type"], INVOICE_LINE_MAP)
    df = df.drop_duplicates(subset=["invoice_no", "line_type"], keep="first").copy()

    df["client_id"] = clean_id(df["client_id"], strip_prefix=True)
    df["project_id"] = clean_id(df["project_id"], strip_prefix=True)
    df["status"] = map_clean(df["status"], INVOICE_STATUS_MAP)
    df["payment_method"] = map_clean(df["payment_method"], PAYMENT_METHOD_MAP)

    inv_dt = parse_mixed_datetime(df["invoice_date"], min_valid_year=2005)
    due_dt = parse_mixed_datetime(df["due_date"], min_valid_year=2005)
    pay_dt = parse_mixed_datetime(df["payment_date"], min_valid_year=2005)

    due_dt = due_dt.where(inv_dt.isna() | due_dt.isna() | (due_dt >= inv_dt), pd.NaT)
    pay_dt = pay_dt.where(inv_dt.isna() | pay_dt.isna() | (pay_dt >= inv_dt), pd.NaT)

    df["original_currency"] = normalize_currency(df["currency"], df["amount"])
    amt_orig = parse_smart_number(df["amount"])
    amt_orig = amt_orig.where(amt_orig >= 0, np.nan)
    df["amount_orig"] = amt_orig
    df["amount_usd"] = (amt_orig * df["original_currency"].map(FX_TO_USD).fillna(1.0)).round(2)

    tr = parse_smart_number(df["tax_rate"])
    df["tax_rate"] = tr.where((tr >= 0) & (tr <= 1), np.nan)

    df["tax_amount_usd"] = (df["amount_usd"] * df["tax_rate"]).round(2)
    df["total_amount_usd"] = np.where(
        df["amount_usd"].notna() & df["tax_amount_usd"].notna(),
        (df["amount_usd"] + df["tax_amount_usd"]).round(2),
        df["amount_usd"]
    )
    df["days_to_pay"] = (pay_dt - inv_dt).dt.days
    df["is_overdue"] = (
        (pay_dt > due_dt) | (df["status"].astype(str).str.lower() == "overdue")
    ).astype(int)

    df["invoice_date"] = inv_dt.dt.date
    df["due_date"] = due_dt.dt.date
    df["payment_date"] = pay_dt.dt.date

    clean_cols = [
        "invoice_no", "line_type", "client_id", "project_id",
        "invoice_date", "due_date", "payment_date", "status", "payment_method",
        "original_currency", "amount_orig", "amount_usd", "tax_rate",
        "tax_amount_usd", "total_amount_usd", "days_to_pay", "is_overdue"
    ]
    return df[clean_cols]


def transform_support_tickets(df: pd.DataFrame) -> pd.DataFrame:
    df["ticket_id"] = clean_id(df["ticket_id"])
    df = reject_missing_pk(df, "ticket_id", "support_tickets")
    df = df.drop_duplicates(subset=["ticket_id"], keep="first").copy()

    df["client_id"] = clean_id(df["client_id"], strip_prefix=True)
    df["agent_id"] = clean_id(df["agent_id"], strip_prefix=True, zfill_width=4)
    df["priority"] = map_clean(df["priority"], PRIORITY_MAP)
    df["category"] = clean_text(df["category"]).str.title()
    df["channel"] = clean_text(df["channel"]).str.lower()
    df["subject"] = clean_text(df["subject"])

    c_at = parse_mixed_datetime(df["created_at"], min_valid_year=2005)
    r_at = parse_mixed_datetime(df["resolved_at"], min_valid_year=2005)
    r_at = r_at.where(c_at.isna() | r_at.isna() | (r_at >= c_at), pd.NaT)
    df["created_at"] = c_at
    df["resolved_at"] = r_at

    fr = parse_smart_number(df["first_response_min"])
    df["first_response_min"] = fr.where(fr >= 0, np.nan)

    csat = parse_smart_number(df["csat"])
    df["csat"] = csat.where((csat >= 1) & (csat <= 5), np.nan)

    df["resolution_time_min"] = ((r_at - c_at).dt.total_seconds() / 60.0).round(2)

    meta_dicts = parse_dict_series(df["meta"])
    tags = [", ".join(d.get("tags", [])) if isinstance(d.get("tags"), list) else "" for d in meta_dicts]
    df["meta_tags"] = pd.Series(tags, index=df.index).replace("", np.nan)
    df["meta_reopened"] = [int(bool(d.get("reopened", False))) if "reopened" in d else 0 for d in meta_dicts]

    clean_cols = [
        "ticket_id", "client_id", "agent_id", "created_at", "resolved_at",
        "priority", "category", "channel", "subject",
        "first_response_min", "resolution_time_min", "csat", "meta_tags", "meta_reopened"
    ]
    return df[clean_cols]


def transform_usage_events_file(df: pd.DataFrame, seen_ids: set[str]) -> pd.DataFrame:
    if "timestamp" in df.columns and "event_ts" not in df.columns:
        df = df.rename(columns={"timestamp": "event_ts"})
    if "customer_id" in df.columns and "client_id" not in df.columns:
        df = df.rename(columns={"customer_id": "client_id"})
    if "duration_s" in df.columns:
        dur = parse_smart_number(df["duration_s"]) * 1000.0
    else:
        dur = parse_smart_number(df["duration_ms"])

    df["event_id"] = clean_id(df["event_id"])
    df = reject_missing_pk(df, "event_id", "usage_events")
    df = df.drop_duplicates(subset=["event_id"], keep="first").copy()
    if seen_ids:
        df = df[~df["event_id"].isin(seen_ids)].copy()
    seen_ids.update(df["event_id"].tolist())

    df["client_id"] = clean_id(df["client_id"], strip_prefix=True)
    df["user_id"] = clean_id(df["user_id"])
    df["event_ts"] = parse_mixed_datetime(df["event_ts"], min_valid_year=2005)
    df["duration_ms"] = dur.where(dur >= 0, np.nan)

    bp = parse_smart_number(df["bytes_processed"])
    df["bytes_processed"] = bp.where(bp >= 0, np.nan).astype("Int64")

    cost = parse_smart_number(df["cost_usd"])
    df["cost_usd"] = cost.where(cost >= 0, np.nan)

    df["product"] = map_clean(df["product"], PRODUCT_MAP, default_case="raw")
    df["event_type"] = clean_text(df["event_type"]).str.lower()

    sc = df["status_code"].astype(str).str.strip().str.lower().replace({"success": "200", "ok": "200"})
    df["status_code"] = pd.to_numeric(sc, errors="coerce").astype("Int64")
    df["is_error"] = np.where(df["status_code"].isna(), pd.NA, (df["status_code"] >= 400).astype("Int64"))

    ctry = df["country"].astype(str).str.strip().str.upper()
    df["country"] = ctry.map(COUNTRY_MAP).fillna(ctry)

    payload_dicts = parse_dict_series(df["payload"])
    df["payload_rows"] = pd.Series([d.get("rows") for d in payload_dicts], index=df.index, dtype="Int64")
    df["payload_cols"] = pd.Series([d.get("cols") for d in payload_dicts], index=df.index, dtype="Int64")
    df["payload_region"] = pd.Series([d.get("region") for d in payload_dicts], index=df.index).replace("", np.nan)

    clean_cols = [
        "event_id", "event_ts", "client_id", "user_id", "product", "event_type",
        "duration_ms", "bytes_processed", "cost_usd", "status_code", "is_error",
        "country", "payload_rows", "payload_cols", "payload_region"
    ]
    return df[clean_cols]


# ==========================================================
# 5. AUDIT REPORTS & PIPELINE RUNNER
# ==========================================================
def collect_missing_stats(df: pd.DataFrame, table_name: str, stats_list: list[dict]):
    total = len(df)
    for col in df.columns:
        na_cnt = int(df[col].isna().sum())
        pct = round((na_cnt / total * 100), 2) if total > 0 else 0.0
        stats_list.append({
            "table_name": table_name,
            "column_name": col,
            "total_rows": total,
            "missing_count": na_cnt,
            "missing_pct": pct,
        })


def run_transformation():
    if not RAW_FOLDER.exists():
        raise FileNotFoundError(f"Raw folder not found: {RAW_FOLDER}. Run extraction.py first!")

    start_time = time.time()
    TRANSFORMED_FOLDER.mkdir(parents=True, exist_ok=True)
    TRANSFORMED_USAGE_FOLDER.mkdir(parents=True, exist_ok=True)
    REPORTS_FOLDER.mkdir(parents=True, exist_ok=True)

    if REJECTED_FOLDER.exists():
        for f in REJECTED_FOLDER.glob("*_rejected.csv"):
            f.unlink()

    print("Starting data transformation...")

    missing_report = []
    key_report = []
    loaded_dfs = {}

    core_tables = {
        "employees": transform_employees,
        "projects": transform_projects,
        "timesheets": transform_timesheets,
        "invoices": transform_invoices,
        "support_tickets": transform_support_tickets,
    }

    for name, fn in core_tables.items():
        matches = list(RAW_FOLDER.rglob(f"{name}.csv"))
        if not matches:
            print(f"[SKIP] Missing raw file: {name}.csv")
            continue
        raw_df = read_raw_csv(matches[0])
        clean_df = fn(raw_df)
        clean_df.to_csv(TRANSFORMED_FOLDER / f"{name}.csv", index=False, encoding="utf-8-sig")
        loaded_dfs[name] = clean_df
        collect_missing_stats(clean_df, name, missing_report)
        print(f"Transformed {name:<16} -> {len(clean_df):>8,} rows")

    usage_files = sorted(RAW_FOLDER.rglob("usage_events_*.csv"))
    usage_total = 0
    usage_na_counts = {}
    usage_missing_client = 0

    if usage_files:
        seen_event_ids = set()
        for path_obj in usage_files:
            raw_df = read_raw_csv(path_obj)
            clean_df = transform_usage_events_file(raw_df, seen_event_ids)
            clean_df.to_csv(TRANSFORMED_USAGE_FOLDER / path_obj.name, index=False, encoding="utf-8-sig")
            usage_total += len(clean_df)
            for col in clean_df.columns:
                usage_na_counts[col] = usage_na_counts.get(col, 0) + int(clean_df[col].isna().sum())
            usage_missing_client += int(clean_df["client_id"].isna().sum())

        for col, na_cnt in usage_na_counts.items():
            missing_report.append({
                "table_name": "usage_events",
                "column_name": col,
                "total_rows": usage_total,
                "missing_count": na_cnt,
                "missing_pct": round((na_cnt / usage_total * 100), 2) if usage_total > 0 else 0.0,
            })
        print(f"Transformed usage_events ({len(usage_files)} files) -> {usage_total:,} rows")

    emp_ids = set(loaded_dfs["employees"]["employee_id"].dropna()) if "employees" in loaded_dfs else set()
    prj_ids = set(loaded_dfs["projects"]["project_id"].dropna()) if "projects" in loaded_dfs else set()

    fk_checks = [
        ("employees", "manager_id", loaded_dfs.get("employees"), emp_ids),
        ("projects", "lead_employee_id", loaded_dfs.get("projects"), emp_ids),
        ("timesheets", "employee_id", loaded_dfs.get("timesheets"), emp_ids),
        ("timesheets", "project_id", loaded_dfs.get("timesheets"), prj_ids),
        ("invoices", "project_id", loaded_dfs.get("invoices"), prj_ids),
        ("support_tickets", "agent_id", loaded_dfs.get("support_tickets"), emp_ids),
    ]
    for tbl, col, df_ref, valid_set in fk_checks:
        if df_ref is None:
            continue
        missing_fk = int(df_ref[col].isna().sum())
        non_null = df_ref[col].dropna()
        orphan_fk = int((~non_null.isin(valid_set)).sum()) if valid_set else 0
        key_report.append({
            "table_name": tbl, "fk_column": col, "total_rows": len(df_ref),
            "missing_fk_count": missing_fk, "orphan_fk_count": orphan_fk,
            "action": "Map to Unknown member (-1) in Oracle DW"
        })

    for tbl in ["projects", "invoices", "support_tickets"]:
        if tbl in loaded_dfs:
            key_report.append({
                "table_name": tbl, "fk_column": "client_id", "total_rows": len(loaded_dfs[tbl]),
                "missing_fk_count": int(loaded_dfs[tbl]["client_id"].isna().sum()),
                "orphan_fk_count": 0, "action": "Map missing to Unknown client (-1)"
            })
    key_report.append({
        "table_name": "usage_events", "fk_column": "client_id", "total_rows": usage_total,
        "missing_fk_count": usage_missing_client,
        "orphan_fk_count": 0, "action": "Map missing to Unknown client (-1)"
    })

    pd.DataFrame(missing_report).to_csv(REPORTS_FOLDER / "missing_values_report.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(key_report).to_csv(REPORTS_FOLDER / "key_integrity_report.csv", index=False, encoding="utf-8-sig")

    print("\n--- Key Integrity Summary ---")
    print(pd.DataFrame(key_report).to_string(index=False))
    print(f"\nTransformation completed in {round(time.time() - start_time, 2)}s!")


if __name__ == "__main__":
    run_transformation()