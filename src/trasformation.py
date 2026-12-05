"""TRANSFORMATION (staging area): raw CSV -> clean CSV, following the 3 steps of the ETL course.

  1. CLEAN              repair poor-quality values (missing, bad formats, impossible values)
  2. RESTRUCTURE        decode codes, convert dates / currency / units, split complex fields,
                        precompute values
  3. CHECK CONSISTENCY  inside the source (date order, duplicates) and against the other tables (keys)

Extraction and loading are not done here.
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
if not (BASE / "data" / "raw").exists():
    BASE = BASE.parent
RAW, CLEAN = BASE / "data" / "raw", BASE / "data" / "transformed"
USAGE_CLEAN, REPORTS, REJECTED = CLEAN / "usage_events", BASE / "data" / "reports", BASE / "data" / "rejected"

MISSING = {"", "nan", "none", "null", "na", "n/a", "?", "??", "-", "unknown"}
DATE_FMT = "%Y-%m-%d"   # ONE date representation for the whole warehouse   # ONE date representation for the whole warehouse
UNKNOWN_KEY = "-1"      # "Unknown" member: a missing or unmatched key never stays NULL
ID_WIDTH = 4            # numeric IDs are zero-padded: 32 -> 0032

# DECODING TABLES: lower-case source value -> common code (final values map to themselves)
DEPARTMENTS = {"support": "Customer Support", "de": "Data Engineering", "data eng": "Data Engineering",
               "engineering": "Data Engineering", "data sci.": "Data Science", "ds": "Data Science"}
SERVICES = {"bi": "BI Dashboarding", "dashboards": "BI Dashboarding", "cv": "Computer Vision",
            "etl": "ETL/Pipeline Build", "pipeline build": "ETL/Pipeline Build",
            "machine learning": "ML Model Development", "ml dev": "ML Model Development",
            "ml model dev.": "ML Model Development", "training": "Training/Workshop",
            "workshop": "Training/Workshop"}
STATUSES = {"closed": "Completed", "done": "Completed", "ongoing": "In Progress",
            "wip": "In Progress", "canceled": "Cancelled"}
ROLES = {"sr. consultant": "Senior Consultant", "ds": "Data Scientist", "mle": "ML Engineer",
         "ml eng.": "ML Engineer", "pm": "PM"}
INVOICE_STATUSES = {"settled": "Paid", "late": "Overdue", "open": "Pending", "void": "Cancelled",
                    "canceled": "Cancelled"}
LINE_TYPES = {"api usage fees": "API Usage", "data license": "Dataset License",
              "dataset licence": "Dataset License"}
PAYMENT_METHODS = {"ach": "ACH", "bank transfer": "Wire Transfer", "wire": "Wire Transfer",
                   "cc": "Credit Card", "card": "Credit Card", "paypal": "PayPal"}
PRIORITIES = {"p1": "Critical", "urgent": "Critical", "urgewnt": "Critical", "p2": "High",
              "p3": "Medium", "normal": "Medium", "p4": "Low"}
PRODUCTS = {"api": "API", "auto-ml": "AutoML", "automlk": "AutoML", "auto ml": "AutoML",
            "notebook hub": "NotebookHub"}
CLIENT_STATUSES = {"a": "Active"}
ACCOUNT_TYPES = {"smb": "SMB"}
INDUSTRIES = {"university": "Academia", "academic": "Academia", "edu": "Education",
              "gov": "Government", "public sector": "Government", "telco": "Telecom",
              "telecommunications": "Telecom", "oil & gas": "Energy", "energy & utilities": "Energy",
              "it": "Technology", "software": "Technology", "tech": "Technology",
              "mfg": "Manufacturing", "industrial": "Manufacturing", "health care": "Healthcare",
              "health": "Healthcare", "supply chain": "Logistics", "logistics & transport": "Logistics",
              "e-commerce": "Retail", "retail & e-commerce": "Retail", "fin.": "Finance",
              "financial services": "Finance"}
SIZE_BANDS = ["1", "2-10", "11-50", "51-250", "251-1000", "1000+"]
COUNTRIES = {"UNITED STATES": "US", "USA": "US", "U.S.": "US", "UNITED KINGDOM": "GB", "UK": "GB",
             "GBR": "GB", "GERMANY": "DE", "DEUTSCHLAND": "DE", "DEU": "DE", "FRANCE": "FR",
             "FRA": "FR", "CANADA": "CA", "CAN": "CA", "INDIA": "IN", "IND": "IN", "MOROCCO": "MA",
             "MAR": "MA", "ALGERIA": "DZ", "DZA": "DZ", "UAE": "AE", "ARE": "AE",
             "UNITED ARAB EMIRATES": "AE", "NETHERLANDS": "NL", "HOLLAND": "NL", "NLD": "NL",
             "EGYPT": "EG", "EGY": "EG", "SAUDI ARABIA": "SA", "SAU": "SA", "KSA": "SA",
             "SPAIN": "ES", "ESP": "ES", "ITALY": "IT", "ITA": "IT"}
CURRENCIES = {"USD": "USD", "US$": "USD", "$": "USD", "EUR": "EUR", "EURO": "EUR", "€": "EUR",
              "GBP": "GBP", "£": "GBP", "DZD": "DZD", "DA": "DZD", "AED": "AED"}
CURRENCY_HINTS = [(r"\$|USD", "USD"), (r"€|EUR", "EUR"), (r"£|GBP", "GBP"),
                  (r"\bDZD\b|\bDA\b", "DZD"), (r"\bAED\b", "AED")]
TO_USD = {"USD": 1, "EUR": 1.08, "GBP": 1.27, "AED": .2723, "DZD": .0074}   # convert to one currency
YES_NO = {"Y": 1, "YES": 1, "TRUE": 1, "1": 1, "N": 0, "NO": 0, "FALSE": 0, "0": 0}

# (child table, foreign key, parent table, parent key). Parents are listed before children in TABLES.
FOREIGN_KEYS = [
    ("employees", "manager_id", "employees", "employee_id"),
    ("clients", "account_manager_id", "employees", "employee_id"),
    ("projects", "lead_employee_id", "employees", "employee_id"),
    ("projects", "client_id", "clients", "client_id"),
    ("timesheets", "employee_id", "employees", "employee_id"),
    ("timesheets", "project_id", "projects", "project_id"),
    ("invoices", "project_id", "projects", "project_id"),
    ("invoices", "client_id", "clients", "client_id"),
    ("support_tickets", "agent_id", "employees", "employee_id"),
    ("support_tickets", "client_id", "clients", "client_id"),
    ("usage_events", "client_id", "clients", "client_id"),
]


# STEP 1 - CLEAN: helper functions
def read_csv(path):
    """Read everything as text (no type guessing); lower-case headers."""
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        first_line = f.readline()
    try:
        sep = csv.Sniffer().sniff(first_line, delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df.columns = df.columns.str.strip().str.lower()
    return df


def col(df, name):
    """Trimmed text column; every missing spelling becomes NA; absent column -> all NA."""
    if name not in df.columns:
        return pd.Series(pd.NA, index=df.index, dtype="string")
    s = df[name].astype("string").str.strip()
    return s.mask(s.str.lower().isin(MISSING))


def number(series):
    """Parse 1,200.50 / 1.200,50 / $500 / 2.5K into floats."""
    def parse(value):
        if pd.isna(value):
            return np.nan
        s, mult = str(value).strip().upper(), 1
        m = re.fullmatch(r"(.*\d)\s*([KM])", s)
        if m:
            s, mult = m.group(1), (1_000 if m.group(2) == "K" else 1_000_000)
        s = re.sub(r"USD|US\$|EURO|EUR|DZD|DA|GBP|AED|[$€£\s]", "", s)
        if "," in s and "." in s:
            s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
        elif "," in s:
            s = s.replace(",", "." if len(s.split(",")[-1]) in (1, 2) else "")
        try:
            return float(s) * mult
        except ValueError:
            return np.nan
    return series.map(parse).astype(float)


def num(df, name, lo=None, hi=None, positive=False):
    """Numeric column; an impossible value (outside [lo, hi], or <= 0 if positive) becomes NA."""
    x = number(col(df, name))
    if lo is not None:
        x = x.where(x >= lo)
    if positive:
        x = x.where(x > 0)
    return x if hi is None else x.where(x <= hi)


def date(series):
    """Parse any date layout / unix timestamp; whole seconds; invalid or before 2000 -> NaT."""
    s = series.str.replace(r"^(\d{4})/(\d{2})/(\d{2})", r"\1-\2-\3", regex=True)
    iso = s.str.match(r"\d{4}-\d{2}-\d{2}", na=False)        # 2022-01-02 is Jan 2nd, never Feb 1st
    result = pd.to_datetime(s.where(iso), errors="coerce", utc=True, format="ISO8601")
    other = pd.to_datetime(s.where(~iso), errors="coerce", utc=True, format="mixed", dayfirst=True)
    result = result.fillna(other)                              # 05/03/2021 is read day-first
    for length, unit in ((10, "s"), (13, "ms")):
        m = s.str.fullmatch(r"\d+", na=False) & s.str.len().eq(length)
        result.loc[m] = pd.to_datetime(pd.to_numeric(s[m]), unit=unit, errors="coerce", utc=True)
    result = result.dt.tz_localize(None).dt.floor("s")
    return result.where(result.dt.year >= 2000)


def signup_date(s):
    """clients.csv only: 07-31-2016 is MM-DD-YYYY (29/08/2016 is DD/MM/YYYY), 20160412 is YYYYMMDD."""
    dash = s.str.fullmatch(r"\d{2}-\d{2}-\d{4}", na=False)
    fixed = pd.to_datetime(s.where(dash), format="%m-%d-%Y", errors="coerce").dt.strftime("%Y-%m-%d")
    s = s.mask(dash, fixed).astype("string")
    return date(s.str.replace(r"^(\d{4})(\d{2})(\d{2})$", r"\1-\2-\3", regex=True))


def reject(df, table, reason):
    """Rows that cannot be repaired go to the rejected folder (exception tracking)."""
    if df.empty:
        return
    REJECTED.mkdir(parents=True, exist_ok=True)
    path = REJECTED / f"{table}_rejected.csv"
    df.assign(_reject_reason=reason).to_csv(path, mode="a", header=not path.exists(),
                                            index=False, encoding="utf-8-sig")


# STEP 2 - RESTRUCTURE: decode, convert, split
def ident(s, link=False):
    """Clean an ID. link=True (employee / project / client): drop the prefix, zero-pad digits."""
    s = s.str.replace(r"\.0$", "", regex=True)
    if link:
        s = s.str.replace(r"^[A-Za-z]{1,3}[-_ ]?(?=\d)", "", regex=True)
        digits = s.str.fullmatch(r"\d+", na=False)
        s.loc[digits] = s.loc[digits].str.zfill(ID_WIDTH)
    return s


def std(df, name, mapping=None):
    """Decode a category: mapped values keep their exact spelling, others become Title Case."""
    s, mapping = col(df, name), mapping or {}
    mapping = {**{v.lower(): v for v in mapping.values()}, **mapping}
    return s.str.lower().map(mapping).fillna(s.str.title()).astype("string")


def fmt(s, time=False):
    """Convert dates: every date is written in the same format."""
    return s.dt.strftime(DATE_FMT + (" %H:%M:%S" if time else ""))


def money(df, currency_col, amount_col):
    """Convert units: (currency, original amount, amount in USD). Unknown currency -> no USD."""
    raw = col(df, amount_col).str.upper()
    currency = col(df, currency_col).str.upper().map(CURRENCIES)
    for pattern, code in CURRENCY_HINTS:                       # infer from the amount text
        currency = currency.mask(currency.isna() & raw.str.contains(pattern, na=False), code)
    currency = currency.fillna("UNKNOWN")
    amount = num(df, amount_col, lo=0)
    return currency, amount, (amount * currency.map(TO_USD).astype(float)).round(2)


def country_code(s):
    """Country name / ISO3 / any case -> 2-letter code; anything else -> NA."""
    s = s.str.upper().replace(COUNTRIES)
    return s.where(s.str.fullmatch(r"[A-Z]{2}", na=False))


def size_band(s):
    """'51 - 250', '51 to 250', '11–50', '1,000+', '>1000' -> one standard band."""
    s = (s.str.lower().str.replace("–", "-", regex=False).str.replace(" to ", "-", regex=False)
         .str.replace(r"[\s,]", "", regex=True).replace({">1000": "1000+"}))
    return s.where(s.isin(SIZE_BANDS))


def parse_json(value):
    """Split a complex field: a JSON text becomes a dict."""
    try:
        obj = json.loads(value)
    except (TypeError, ValueError):
        return {}
    return obj if isinstance(obj, dict) else {}


# STEP 3 - CHECK CONSISTENCY
def primary_key(df, key, table, link=False):
    """Missing key -> rejected. Duplicate key -> value conflict, solved by an explicit policy:
    'trust your friends' = the first occurrence (highest-priority source) wins."""
    df = df.copy()
    df[key] = ident(col(df, key), link)
    missing = df[key].isna()
    reject(df[missing], table, f"Missing primary key: {key}")
    df = df[~missing]
    dup = df.duplicated(key)
    reject(df[dup], table, f"Duplicate primary key: {key}")
    return df[~dup].copy()


def enforce_keys(table, df, cleaned, log):
    """Against the other tables: a missing or unmatched foreign key points to the Unknown member,
    so referential integrity is guaranteed before loading."""
    df = df.copy()
    for child, fk, parent, pk in FOREIGN_KEYS:
        parents = df if parent == table else cleaned.get(parent)   # employees.manager_id -> itself
        if child != table or parents is None:
            continue
        bad = ~df[fk].isin(parents[pk])
        log.append({"table": table, "foreign_key": fk, "rows": len(df),
                    "missing_fk": int(df[fk].isna().sum()),
                    "orphan_fk": int((df[fk].notna() & bad).sum())})
        df[fk] = df[fk].where(~bad, UNKNOWN_KEY)
    return df


def save(df, path):
    try:
        df.to_csv(path, index=False, encoding="utf-8-sig")
    except PermissionError:
        sys.exit(f"Cannot write {path.name}: close it (Excel / preview) and run again.")


# TABLES: each function = clean + restructure + in-source consistency checks
def transform_clients(df):
    df = primary_key(df, "client_id", "clients", link=True)
    df["account_type"] = std(df, "account_type", ACCOUNT_TYPES)
    df["industry"] = std(df, "industry", INDUSTRIES)
    df["company_size_band"] = size_band(col(df, "company_size_band"))
    df["employee_count"] = num(df, "employee_count", lo=1, hi=1_000_000).round().astype("Int64")
    df["annual_revenue_usd"] = num(df, "annual_revenue", lo=0).round(2)    # all amounts are USD
    df["country"] = country_code(col(df, "country"))
    df["signup_date"] = fmt(signup_date(col(df, "signup_date")))
    df["status"] = std(df, "status", CLIENT_STATUSES)
    df["acquisition_channel"] = col(df, "acquisition_channel").str.title()
    manager = ident(col(df, "account_manager_id"), link=True)
    df["account_manager_id"] = manager.where(manager.str.fullmatch(r"\d+", na=False))   # "-1" -> NA

    email = (col(df, "contact_email").str.lower().str.replace(",", ".", regex=False)
             .str.replace("@@", "@", regex=False)
             .str.replace(r"^(contact\d+)(?=[a-z])", r"\1@", regex=True))
    df["contact_email"] = email.where(email.str.fullmatch(r"[^@\s]+@[^@\s]+\.[a-z]{2,}", na=False))
    phone = col(df, "contact_phone")                          # digits only, "+" if international
    digits = phone.str.replace(r"\D", "", regex=True)
    intl = phone.str.startswith("+", na=False) | digits.str.startswith("00", na=False)
    digits = digits.str.replace(r"^00", "", regex=True)
    df["contact_phone"] = digits.mask(intl, "+" + digits).where(digits.str.len().between(7, 15))

    df["gdpr_consent"] = col(df, "gdpr_consent").str.upper().map(YES_NO).astype("Int64")
    df["notes"] = col(df, "notes")
    df["is_test_account"] = df["notes"].str.contains("test account", case=False, na=False).astype("Int64")
    # no shared email/phone exists, so possible duplicates (entity resolution) are only flagged
    df["is_possible_duplicate"] = df["notes"].str.contains("possible duplicate", case=False, na=False).astype("Int64")
    return df[["client_id", "account_type", "industry", "company_size_band",
               "employee_count", "annual_revenue_usd", "country", "signup_date",
               "status", "acquisition_channel", "account_manager_id", "contact_email",
               "contact_phone", "gdpr_consent", "notes", "is_test_account",
               "is_possible_duplicate"]]


def transform_employees(df):
    df = primary_key(df, "employee_id", "employees", link=True)
    df["manager_id"] = ident(col(df, "manager_id"), link=True)
    df["department"] = std(df, "department", DEPARTMENTS)
    df["job_level"] = col(df, "job_level").str.upper()
    df["work_location"] = col(df, "work_location").str.title()
    df["employment_status"] = col(df, "employment_status").str.title()
    df["hire_date"] = fmt(date(col(df, "hire_date")))
    df["annual_salary"] = num(df, "annual_salary", positive=True)
    skills = col(df, "skills").str.lower().str.replace(r"[|;]", ",", regex=True)   # split the list
    df["skills"] = skills.str.split(",").map(
        lambda x: ", ".join(dict.fromkeys(i.strip() for i in x if i.strip()))
        if isinstance(x, list) else pd.NA).replace("", pd.NA)
    df["primary_skill"] = df["skills"].str.split(",").str[0].fillna("Unknown")
    return df[["employee_id", "department", "job_level", "hire_date", "annual_salary",
               "work_location", "manager_id", "skills", "primary_skill",
               "employment_status"]]


def transform_projects(df):
    df = primary_key(df, "project_id", "projects", link=True)
    df["client_id"] = ident(col(df, "client_id"), link=True)
    df["lead_employee_id"] = ident(col(df, "lead_employee_id"), link=True)
    df["service_type"] = std(df, "service_type", SERVICES)
    df["status"] = std(df, "status", STATUSES)
    start, end = date(col(df, "start_date")), date(col(df, "end_date"))
    end = end.where(start.isna() | end.isna() | (end >= start))            # end >= start
    df["start_date"], df["end_date"] = fmt(start), fmt(end)
    df["original_currency"], df["budget_orig"], df["budget_usd"] = money(df, "currency", "budget")
    df["team_size"] = num(df, "team_size", positive=True).round().astype("Int64")
    df["hours_logged"] = num(df, "hours_logged", lo=0)
    df["satisfaction_score"] = num(df, "satisfaction_score", lo=1, hi=10)
    return df[["project_id", "client_id", "lead_employee_id", "service_type",
               "start_date", "end_date", "status", "original_currency", "budget_orig",
               "budget_usd", "team_size", "hours_logged", "satisfaction_score"]]


def transform_timesheets(df):
    df = primary_key(df, "entry_id", "timesheets")
    df["employee_id"] = ident(col(df, "employee_id"), link=True)
    df["project_id"] = ident(col(df, "project_id"), link=True)
    df["role"] = std(df, "role", ROLES)
    df["work_date"] = fmt(date(col(df, "work_date")))
    df["hours"] = num(df, "hours", positive=True, hi=24)
    df["hourly_rate"] = num(df, "hourly_rate", positive=True)
    flag = col(df, "billable").str.upper().map(YES_NO).astype("Int64")
    df["is_billable"] = flag
    billable, free = flag.eq(1).fillna(False).astype(bool), flag.eq(0).fillna(False).astype(bool)
    # precompute: billable -> hours * rate | not billable -> 0 | unknown -> NA
    df["billable_amount"] = (df["hours"] * df["hourly_rate"]).round(2).where(billable).mask(free, 0.0)
    df["notes"] = (col(df, "notes").str.replace("r\ufffdunion", "réunion", regex=False)
                   .str.replace("ï¿½", "é", regex=False))
    return df[["entry_id", "employee_id", "project_id", "work_date", "role", "hours",
               "hourly_rate", "is_billable", "billable_amount", "notes"]]


def transform_invoices(df):
    # an invoice has several lines -> the key is (invoice_no, line_type)
    df = df.copy()
    df["invoice_no"] = ident(col(df, "invoice_no"))
    df["line_type"] = std(df, "line_type", LINE_TYPES)
    missing = df["invoice_no"].isna()
    reject(df[missing], "invoices", "Missing primary key: invoice_no")
    df = df[~missing]
    dup = df.duplicated(["invoice_no", "line_type"])
    reject(df[dup], "invoices", "Duplicate invoice number + line type")
    df = df[~dup].copy()

    df["client_id"] = ident(col(df, "client_id"), link=True)
    df["project_id"] = ident(col(df, "project_id"), link=True)
    df["status"] = std(df, "status", INVOICE_STATUSES)
    df["payment_method"] = std(df, "payment_method", PAYMENT_METHODS)
    inv, due, paid = (date(col(df, c)) for c in ("invoice_date", "due_date", "payment_date"))
    due = due.where(inv.isna() | due.isna() | (due >= inv))                # due, paid >= invoice date
    paid = paid.where(inv.isna() | paid.isna() | (paid >= inv))

    df["original_currency"], df["amount_orig"], df["amount_usd"] = money(df, "currency", "amount")
    df["tax_rate"] = num(df, "tax_rate", lo=0, hi=1)
    df["tax_amount_usd"] = (df["amount_usd"] * df["tax_rate"]).round(2)    # precompute
    df["total_amount_usd"] = (df["amount_usd"] + df["tax_amount_usd"]).fillna(df["amount_usd"]).round(2)
    df["days_to_pay"] = (paid - inv).dt.days.astype("Int64")
    overdue = df["status"].str.lower().eq("overdue").fillna(False).astype(bool)
    df["is_overdue"] = ((paid.notna() & due.notna() & (paid > due)) | overdue).astype("Int64")
    df["invoice_date"], df["due_date"], df["payment_date"] = fmt(inv), fmt(due), fmt(paid)
    return df[["invoice_no", "line_type", "client_id", "project_id", "invoice_date",
               "due_date", "payment_date", "status", "payment_method",
               "original_currency", "amount_orig", "amount_usd", "tax_rate",
               "tax_amount_usd", "total_amount_usd", "days_to_pay", "is_overdue"]]


def transform_support_tickets(df):
    df = primary_key(df, "ticket_id", "support_tickets")
    df["client_id"] = ident(col(df, "client_id"), link=True)
    df["agent_id"] = ident(col(df, "agent_id"), link=True)
    df["priority"] = std(df, "priority", PRIORITIES)
    df["category"] = col(df, "category").str.title()
    df["channel"] = col(df, "channel").str.lower()
    df["subject"] = col(df, "subject")
    created, resolved = date(col(df, "created_at")), date(col(df, "resolved_at"))
    resolved = resolved.where(created.isna() | resolved.isna() | (resolved >= created))
    df["created_at"], df["resolved_at"] = fmt(created, time=True), fmt(resolved, time=True)
    df["first_response_min"] = num(df, "first_response_min", lo=0)
    df["csat"] = num(df, "csat", lo=1, hi=5)
    df["resolution_time_min"] = ((resolved - created).dt.total_seconds() / 60).round(2)   # precompute
    meta = col(df, "meta").map(parse_json)                                  # split the JSON field
    df["meta_tags"] = meta.map(lambda d: ", ".join(map(str, d["tags"]))
                               if isinstance(d.get("tags"), list) else pd.NA)
    df["meta_reopened"] = meta.map(
        lambda d: int(str(d.get("reopened", False)).lower() in ("true", "1", "yes")))
    return df[["ticket_id", "client_id", "agent_id", "created_at", "resolved_at",
               "priority", "category", "channel", "subject", "first_response_min",
               "resolution_time_min", "csat", "meta_tags", "meta_reopened"]]


def transform_usage(df, seen_ids):
    df = df.rename(columns={"timestamp": "event_ts", "customer_id": "client_id"})
    df = primary_key(df, "event_id", "usage_events")
    dup = df["event_id"].isin(seen_ids)                                     # duplicate in another file
    reject(df[dup], "usage_events", "Duplicate event_id in another file")
    df = df[~dup].copy()
    seen_ids.update(df["event_id"])

    df["client_id"] = ident(col(df, "client_id"), link=True)
    df["user_id"] = ident(col(df, "user_id"))
    df["event_ts"] = fmt(date(col(df, "event_ts")), time=True)
    if "duration_s" in df.columns:                                          # convert seconds -> ms
        df["duration_ms"] = num(df, "duration_s", lo=0) * 1000
    else:
        df["duration_ms"] = num(df, "duration_ms", lo=0)
    df["bytes_processed"] = num(df, "bytes_processed", lo=0).round().astype("Int64")
    df["cost_usd"] = num(df, "cost_usd", lo=0)
    df["product"] = std(df, "product", PRODUCTS)
    df["event_type"] = col(df, "event_type").str.lower()
    status = col(df, "status_code").str.lower().replace({"success": "200", "ok": "200"})
    df["status_code"] = pd.to_numeric(status, errors="coerce").round().astype("Int64")
    df["is_error"] = df["status_code"].ge(400).astype("Int64").where(df["status_code"].notna())
    df["country"] = country_code(col(df, "country"))
    payload = col(df, "payload").map(parse_json)                            # split the JSON field
    for name in ("rows", "cols"):
        df[f"payload_{name}"] = pd.to_numeric(
            payload.map(lambda d: d.get(name)), errors="coerce").round().astype("Int64")
    df["payload_region"] = payload.map(lambda d: d.get("region", pd.NA))
    return df[["event_id", "event_ts", "client_id", "user_id", "product", "event_type",
               "duration_ms", "bytes_processed", "cost_usd", "status_code", "is_error",
               "country", "payload_rows", "payload_cols", "payload_region"]]


# PIPELINE (parents first, so the keys of the children can be checked)
TABLES = {"employees": transform_employees, "clients": transform_clients,
          "projects": transform_projects, "timesheets": transform_timesheets,
          "invoices": transform_invoices, "support_tickets": transform_support_tickets}

UNKNOWN_ROWS = {
    "employees": {"employee_id": UNKNOWN_KEY, "department": "Unknown", "job_level": "Unknown",
                  "work_location": "Unknown", "manager_id": UNKNOWN_KEY,
                  "primary_skill": "Unknown", "employment_status": "Unknown"},
    "clients": {"client_id": UNKNOWN_KEY, "account_type": "Unknown", "industry": "Unknown",
                "status": "Unknown", "account_manager_id": UNKNOWN_KEY,
                "is_test_account": 0, "is_possible_duplicate": 0},
    "projects": {"project_id": UNKNOWN_KEY, "client_id": UNKNOWN_KEY, "lead_employee_id": UNKNOWN_KEY,
                 "service_type": "Unknown", "status": "Unknown"},
}




def main():
    if not RAW.exists():
        sys.exit(f"Raw folder does not exist: {RAW}")
    for folder in (CLEAN, USAGE_CLEAN, REPORTS, REJECTED):
        folder.mkdir(parents=True, exist_ok=True)
    for file in REJECTED.glob("*_rejected.csv"):                            # fresh run, fresh rejects
        file.unlink()

    cleaned, key_log = {}, []
    for table, transform in TABLES.items():
        files = list(RAW.rglob(f"{table}.csv"))
        if not files:
            print(f"[SKIP] {table}.csv not found")
            continue
        df = enforce_keys(table, transform(read_csv(files[0])), cleaned, key_log)
        if table in UNKNOWN_ROWS and not df.iloc[:, 0].eq(UNKNOWN_KEY).any():
            extra = df.iloc[0:0].copy()
            extra.loc[0] = pd.NA
            for k, v in UNKNOWN_ROWS[table].items():
                extra.loc[0, k] = v
            df = pd.concat([df, extra], ignore_index=True)
        save(df, CLEAN / f"{table}.csv")
        cleaned[table] = df
        print(f"[OK] {table}: {len(df):,} rows")

    seen_ids, usage = set(), []
    for file in sorted(RAW.rglob("usage_events_*.csv")):
        df = enforce_keys("usage_events", transform_usage(read_csv(file), seen_ids), cleaned, key_log)
        save(df, USAGE_CLEAN / file.name)
        usage.append(df)
        print(f"[OK] {file.name}: {len(df):,} rows")
    if usage:
        cleaned["usage_events"] = pd.concat(usage, ignore_index=True)

    missing = [{"table": t, "column": c, "rows": len(df), "missing": int(df[c].isna().sum()),
                "missing_percent": round(df[c].isna().mean() * 100, 2) if len(df) else 0}
               for t, df in cleaned.items() for c in df.columns]
    pd.DataFrame(missing).to_csv(REPORTS / "missing_values_report.csv", index=False, encoding="utf-8-sig")
    keys = pd.DataFrame(key_log, columns=["table", "foreign_key", "rows", "missing_fk", "orphan_fk"])
    keys = keys.groupby(["table", "foreign_key"], as_index=False).sum()
    keys.to_csv(REPORTS / "key_integrity_report.csv", index=False, encoding="utf-8-sig")
    print(f"\nDone. Clean tables: {CLEAN}\nReports: {REPORTS}\nRejected rows: {REJECTED}")
    print("Keys remapped to Unknown (-1):", int((keys.missing_fk + keys.orphan_fk).sum()))


if __name__ == "__main__":
    main()