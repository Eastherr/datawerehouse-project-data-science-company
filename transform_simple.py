"""ETL transform: raw CSV files -> clean CSV files ready for the data warehouse."""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------
# 1. FOLDERS AND CONSTANTS
# ---------------------------------------------------------
BASE = Path(__file__).resolve().parent
if not (BASE / "data" / "raw").exists():
    BASE = BASE.parent
RAW = BASE / "data" / "raw"
CLEAN = BASE / "data" / "transformed"
USAGE_CLEAN = CLEAN / "usage_events"
REPORTS = BASE / "data" / "reports"
REJECTED = BASE / "data" / "rejected"

MISSING = {"", "nan", "none", "null", "na", "n/a", "?", "??", "-", "unknown"}
ID_WIDTH = 4  # numeric IDs are zero-padded: 32 -> 0032

# Lower-case raw value -> final value. Final values map to themselves automatically.
DEPARTMENTS = {"support": "Customer Support", "de": "Data Engineering",
               "data eng": "Data Engineering", "engineering": "Data Engineering",
               "data sci.": "Data Science", "ds": "Data Science"}
SERVICES = {"bi": "BI Dashboarding", "dashboards": "BI Dashboarding",
            "cv": "Computer Vision", "etl": "ETL/Pipeline Build",
            "pipeline build": "ETL/Pipeline Build",
            "machine learning": "ML Model Development",
            "ml dev": "ML Model Development", "ml model dev.": "ML Model Development",
            "training": "Training/Workshop", "workshop": "Training/Workshop"}
STATUSES = {"closed": "Completed", "done": "Completed", "ongoing": "In Progress",
            "wip": "In Progress", "canceled": "Cancelled"}
ROLES = {"sr. consultant": "Senior Consultant", "ds": "Data Scientist",
         "mle": "ML Engineer", "ml eng.": "ML Engineer", "pm": "PM"}
INVOICE_STATUSES = {"settled": "Paid", "late": "Overdue", "open": "Pending",
                    "void": "Cancelled", "canceled": "Cancelled"}
LINE_TYPES = {"api usage fees": "API Usage", "data license": "Dataset License",
              "dataset licence": "Dataset License"}
PAYMENT_METHODS = {"ach": "ACH", "bank transfer": "Wire Transfer",
                   "wire": "Wire Transfer", "cc": "Credit Card",
                   "card": "Credit Card", "paypal": "PayPal"}
PRIORITIES = {"p1": "Critical", "urgent": "Critical", "urgewnt": "Critical",
              "p2": "High", "p3": "Medium", "normal": "Medium", "p4": "Low"}
PRODUCTS = {"auto-ml": "AutoML", "automlk": "AutoML", "auto ml": "AutoML",
            "notebook hub": "NotebookHub"}
CLIENT_STATUSES = {"a": "Active"}
ACCOUNT_TYPES = {"smb": "SMB"}
INDUSTRIES = {"university": "Academia", "academic": "Academia", "edu": "Education",
              "gov": "Government", "public sector": "Government",
              "telco": "Telecom", "telecommunications": "Telecom",
              "oil & gas": "Energy", "energy & utilities": "Energy",
              "it": "Technology", "software": "Technology", "tech": "Technology",
              "mfg": "Manufacturing", "industrial": "Manufacturing",
              "health care": "Healthcare", "health": "Healthcare",
              "supply chain": "Logistics", "logistics & transport": "Logistics",
              "e-commerce": "Retail", "retail & e-commerce": "Retail",
              "fin.": "Finance", "financial services": "Finance"}
SIZE_BANDS = ["1", "2-10", "11-50", "51-250", "251-1000", "1000+"]
COUNTRIES = {
    "UNITED STATES": "US", "USA": "US", "U.S.": "US",
    "UNITED KINGDOM": "GB", "UK": "GB", "GBR": "GB",
    "GERMANY": "DE", "DEUTSCHLAND": "DE", "DEU": "DE",
    "FRANCE": "FR", "FRA": "FR", "CANADA": "CA", "CAN": "CA",
    "INDIA": "IN", "IND": "IN", "MOROCCO": "MA", "MAR": "MA",
    "ALGERIA": "DZ", "DZA": "DZ", "UAE": "AE", "ARE": "AE",
    "UNITED ARAB EMIRATES": "AE", "NETHERLANDS": "NL", "HOLLAND": "NL",
    "NLD": "NL", "EGYPT": "EG", "EGY": "EG", "SAUDI ARABIA": "SA",
    "SAU": "SA", "KSA": "SA", "SPAIN": "ES", "ESP": "ES", "ITALY": "IT", "ITA": "IT",
}
CURRENCIES = {"USD": "USD", "US$": "USD", "$": "USD", "EUR": "EUR", "EURO": "EUR",
              "€": "EUR", "GBP": "GBP", "£": "GBP", "DZD": "DZD", "DA": "DZD",
              "AED": "AED"}
CURRENCY_HINTS = [(r"\$|USD", "USD"), (r"€|EUR", "EUR"), (r"£|GBP", "GBP"),
                  (r"\bDZD\b|\bDA\b", "DZD"), (r"\bAED\b", "AED")]
TO_USD = {"USD": 1, "EUR": 1.08, "GBP": 1.27, "AED": .2723, "DZD": .0074}
YES_NO = {"Y": 1, "YES": 1, "TRUE": 1, "1": 1, "N": 0, "NO": 0, "FALSE": 0, "0": 0}


# ---------------------------------------------------------
# 2. HELPER FUNCTIONS
# ---------------------------------------------------------
def read_csv(path):
    """Read everything as text (pandas must not guess types); lower-case headers."""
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
    """Trimmed text column; missing spellings become NA; absent column -> all NA."""
    if name not in df.columns:
        return pd.Series(pd.NA, index=df.index, dtype="string")
    s = df[name].astype("string").str.strip()
    return s.mask(s.str.lower().isin(MISSING))


def ident(s, link=False):
    """Clean an ID. link=True (employee/project/client): strip prefix, pad digits."""
    s = s.str.replace(r"\.0$", "", regex=True)
    if link:
        s = s.str.replace(r"^[A-Za-z]{1,3}[-_ ]?(?=\d)", "", regex=True)
        digits = s.str.fullmatch(r"\d+", na=False)
        s.loc[digits] = s.loc[digits].str.zfill(ID_WIDTH)
    return s


def std(df, name, mapping=None):
    """Standardize a category: mapped values keep their exact spelling, others Title Case."""
    s = col(df, name)
    mapping = mapping or {}
    mapping = {**{v.lower(): v for v in mapping.values()}, **mapping}
    return s.str.lower().map(mapping).fillna(s.str.title()).astype("string")


def number(series):
    """Parse 1,200.50 / 1.200,50 / $500 / 2.5K into floats."""
    def parse(value):
        if pd.isna(value):
            return np.nan
        s = str(value).strip().upper()
        mult = 1
        m = re.fullmatch(r"(.*\d)\s*([KM])", s)
        if m:
            s, mult = m.group(1), (1_000 if m.group(2) == "K" else 1_000_000)
        s = re.sub(r"USD|US\$|EURO|EUR|DZD|DA|GBP|AED|[$€£\s]", "", s)
        if "," in s and "." in s:
            if s.rfind(",") > s.rfind("."):
                s = s.replace(".", "").replace(",", ".")
            else:
                s = s.replace(",", "")
        elif "," in s:
            s = s.replace(",", "." if len(s.split(",")[-1]) in (1, 2) else "")
        try:
            return float(s) * mult
        except ValueError:
            return np.nan
    return series.map(parse).astype(float)


def date(series):
    """Parse dates / unix timestamps; whole seconds only; invalid or < year 2000 -> NaT."""
    s = series.str.replace(r"^(\d{4})/(\d{2})/(\d{2})", r"\1-\2-\3", regex=True)
    iso = s.str.match(r"\d{4}-\d{2}-\d{2}", na=False)   # 2022-01-02 is Jan 2nd, never Feb 1st
    result = pd.to_datetime(s.where(iso), errors="coerce", utc=True, format="ISO8601")
    other = pd.to_datetime(s.where(~iso), errors="coerce", utc=True, format="mixed", dayfirst=True)
    result = result.fillna(other)                         # 05/03/2021 is read day-first
    for length, unit in ((10, "s"), (13, "ms")):
        m = s.str.fullmatch(r"\d+", na=False) & s.str.len().eq(length)
        result.loc[m] = pd.to_datetime(pd.to_numeric(s[m]), unit=unit,
                                       errors="coerce", utc=True)
    result = result.dt.tz_localize(None).dt.floor("s")
    return result.where(result.dt.year >= 2000)


def money(df, currency_col, amount_col):
    """Return (currency, original amount, amount in USD). Unknown currency -> no USD."""
    raw = col(df, amount_col).str.upper()
    currency = col(df, currency_col).str.upper().map(CURRENCIES)
    for pattern, code in CURRENCY_HINTS:      # infer from the amount text if needed
        currency = currency.mask(currency.isna() & raw.str.contains(pattern, na=False), code)
    currency = currency.fillna("UNKNOWN")
    amount = number(col(df, amount_col))
    amount = amount.where(amount >= 0)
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


def signup_date(s):
    """clients.csv: 07-31-2016 is MM-DD-YYYY (slashes 29/08/2016 are DD/MM/YYYY), 20160412 is YYYYMMDD."""
    dash = s.str.fullmatch(r"\d{2}-\d{2}-\d{4}", na=False)
    fixed = pd.to_datetime(s.where(dash), format="%m-%d-%Y", errors="coerce").dt.strftime("%Y-%m-%d")
    s = s.mask(dash, fixed).astype("string")
    return date(s.str.replace(r"^(\d{4})(\d{2})(\d{2})$", r"\1-\2-\3", regex=True))


def parse_json(value):
    try:
        obj = json.loads(value)
    except (TypeError, ValueError):
        return {}
    return obj if isinstance(obj, dict) else {}


def reject(df, table, reason):
    if df.empty:
        return
    REJECTED.mkdir(parents=True, exist_ok=True)
    path = REJECTED / f"{table}_rejected.csv"
    df.assign(_reject_reason=reason).to_csv(
        path, mode="a", header=not path.exists(), index=False, encoding="utf-8-sig")


def primary_key(df, key, table, link=False):
    """Reject rows with a missing or duplicate primary key."""
    df = df.copy()
    df[key] = ident(col(df, key), link)
    missing = df[key].isna()
    reject(df[missing], table, f"Missing primary key: {key}")
    df = df[~missing]
    dup = df.duplicated(key)
    reject(df[dup], table, f"Duplicate primary key: {key}")
    return df[~dup].copy()


def save(df, path):
    try:
        df.to_csv(path, index=False, encoding="utf-8-sig", date_format="%d/%m/%Y %H:%M:%S")
    except PermissionError:
        sys.exit(f"Cannot write {path.name}: close it (Excel / preview) and run again.")


# ---------------------------------------------------------
# 3. TABLE TRANSFORMATIONS
# ---------------------------------------------------------
def transform_clients(df):
    df = primary_key(df, "client_id", "clients", link=True)
    df["account_type"] = std(df, "account_type", ACCOUNT_TYPES)
    df["industry"] = std(df, "industry", INDUSTRIES)
    df["company_size_band"] = size_band(col(df, "company_size_band"))
    staff = number(col(df, "employee_count"))
    df["employee_count"] = staff.where(staff.between(1, 1_000_000)).round().astype("Int64")
    revenue = number(col(df, "annual_revenue"))             # all amounts are USD ($, "USD", plain)
    df["annual_revenue_usd"] = revenue.where(revenue >= 0).round(2)
    df["country"] = country_code(col(df, "country"))
    df["signup_date"] = signup_date(col(df, "signup_date")).dt.strftime("%d/%m/%Y")
    df["status"] = std(df, "status", CLIENT_STATUSES)
    df["acquisition_channel"] = col(df, "acquisition_channel").str.title()
    manager = ident(col(df, "account_manager_id"), link=True)
    df["account_manager_id"] = manager.where(manager.str.fullmatch(r"\d+", na=False))  # "-1" -> NA

    email = (col(df, "contact_email").str.lower().str.replace(",", ".", regex=False)
             .str.replace("@@", "@", regex=False)
             .str.replace(r"^(contact\d+)(?=[a-z])", r"\1@", regex=True))  # fix gmail,com / missing @
    df["contact_email"] = email.where(email.str.fullmatch(r"[^@\s]+@[^@\s]+\.[a-z]{2,}", na=False))

    phone = col(df, "contact_phone")                        # keep digits (+ prefix when international)
    digits = phone.str.replace(r"\D", "", regex=True)
    intl = phone.str.startswith("+", na=False) | digits.str.startswith("00", na=False)
    digits = digits.str.replace(r"^00", "", regex=True)
    df["contact_phone"] = digits.mask(intl, "+" + digits).where(digits.str.len().between(7, 15))

    df["gdpr_consent"] = col(df, "gdpr_consent").str.upper().map(YES_NO).astype("Int64")
    df["notes"] = col(df, "notes")
    df["is_test_account"] = df["notes"].str.contains("test account", case=False, na=False).astype("Int64")
    return df[["client_id", "account_type", "industry", "company_size_band", "employee_count",
               "annual_revenue_usd", "country", "signup_date", "status", "acquisition_channel",
               "account_manager_id", "contact_email", "contact_phone", "gdpr_consent",
               "notes", "is_test_account"]]


def transform_employees(df):
    df = primary_key(df, "employee_id", "employees", link=True)
    df["manager_id"] = ident(col(df, "manager_id"), link=True)
    df["department"] = std(df, "department", DEPARTMENTS)
    df["job_level"] = col(df, "job_level").str.upper()
    df["work_location"] = col(df, "work_location").str.title()
    df["employment_status"] = col(df, "employment_status").str.title()
    df["hire_date"] = date(col(df, "hire_date")).dt.strftime("%d/%m/%Y")
    salary = number(col(df, "annual_salary"))
    df["annual_salary"] = salary.where(salary > 0)

    skills = col(df, "skills").str.lower().str.replace(r"[|;]", ",", regex=True)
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
    end = end.where(start.isna() | end.isna() | (end >= start))
    df["start_date"], df["end_date"] = start.dt.strftime("%d/%m/%Y"), end.dt.strftime("%d/%m/%Y")
    df["original_currency"], df["budget_orig"], df["budget_usd"] = money(df, "currency", "budget")
    team = number(col(df, "team_size"))
    df["team_size"] = team.where(team > 0).round().astype("Int64")
    hours = number(col(df, "hours_logged"))
    df["hours_logged"] = hours.where(hours >= 0)
    score = number(col(df, "satisfaction_score"))
    df["satisfaction_score"] = score.where(score.between(1, 10))
    return df[["project_id", "client_id", "lead_employee_id", "service_type",
               "start_date", "end_date", "status", "original_currency", "budget_orig",
               "budget_usd", "team_size", "hours_logged", "satisfaction_score"]]


def transform_timesheets(df):
    df = primary_key(df, "entry_id", "timesheets")
    df["employee_id"] = ident(col(df, "employee_id"), link=True)
    df["project_id"] = ident(col(df, "project_id"), link=True)
    df["role"] = std(df, "role", ROLES)
    df["work_date"] = date(col(df, "work_date")).dt.strftime("%d/%m/%Y")
    hours = number(col(df, "hours"))
    df["hours"] = hours.where(hours.between(0, 24, inclusive="right"))
    rate = number(col(df, "hourly_rate"))
    df["hourly_rate"] = rate.where(rate > 0)

    flag = col(df, "billable").str.upper().map(YES_NO).astype("Int64")
    df["is_billable"] = flag
    billable = flag.eq(1).fillna(False).astype(bool)
    free = flag.eq(0).fillna(False).astype(bool)
    # billable -> hours * rate | not billable -> 0 | unknown -> NA
    df["billable_amount"] = (df["hours"] * df["hourly_rate"]).where(billable).mask(free, 0.0)
    df["notes"] = (col(df, "notes").str.replace("r\ufffdunion", "réunion", regex=False)
                   .str.replace("ï¿½", "é", regex=False))
    return df[["entry_id", "employee_id", "project_id", "work_date", "role", "hours",
               "hourly_rate", "is_billable", "billable_amount", "notes"]]


def transform_invoices(df):
    # invoice_no repeats when an invoice has several line items -> key is (invoice_no, line_type)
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
    due = due.where(inv.isna() | due.isna() | (due >= inv))
    paid = paid.where(inv.isna() | paid.isna() | (paid >= inv))

    currency, amount, usd = money(df, "currency", "amount")
    tax = number(col(df, "tax_rate"))
    tax = tax.where(tax.between(0, 1))
    tax_usd = (usd * tax).round(2)
    df["original_currency"], df["amount_orig"], df["amount_usd"] = currency, amount, usd
    df["tax_rate"], df["tax_amount_usd"] = tax, tax_usd
    df["total_amount_usd"] = (usd + tax_usd).fillna(usd).round(2)

    df["days_to_pay"] = (paid - inv).dt.days
    status_overdue = df["status"].str.lower().eq("overdue").fillna(False).astype(bool)
    late = (paid.notna() & due.notna() & (paid > due)) | status_overdue
    df["is_overdue"] = late.astype("Int64")
    df["invoice_date"], df["due_date"], df["payment_date"] = (
        inv.dt.strftime("%d/%m/%Y"), due.dt.strftime("%d/%m/%Y"), paid.dt.strftime("%d/%m/%Y"))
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
    df["created_at"], df["resolved_at"] = created.dt.strftime("%d/%m/%Y %H:%M:%S"), resolved.dt.strftime("%d/%m/%Y %H:%M:%S")
    first = number(col(df, "first_response_min"))
    df["first_response_min"] = first.where(first >= 0)
    csat = number(col(df, "csat"))
    df["csat"] = csat.where(csat.between(1, 5))
    df["resolution_time_min"] = ((resolved - created).dt.total_seconds() / 60).round(2)

    meta = col(df, "meta").map(parse_json)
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
    dup = df["event_id"].isin(seen_ids)
    reject(df[dup], "usage_events", "Duplicate event_id in another file")
    df = df[~dup].copy()
    seen_ids.update(df["event_id"])

    df["client_id"] = ident(col(df, "client_id"), link=True)
    df["user_id"] = ident(col(df, "user_id"))
    df["event_ts"] = date(col(df, "event_ts"))
    if "duration_s" in df.columns:
        duration = number(col(df, "duration_s")) * 1000
    else:
        duration = number(col(df, "duration_ms"))
    df["duration_ms"] = duration.where(duration >= 0)
    size = number(col(df, "bytes_processed"))
    df["bytes_processed"] = size.where(size >= 0).round().astype("Int64")
    cost = number(col(df, "cost_usd"))
    df["cost_usd"] = cost.where(cost >= 0)

    df["product"] = std(df, "product", PRODUCTS)
    df["event_type"] = col(df, "event_type").str.lower()
    status = col(df, "status_code").str.lower().replace({"success": "200", "ok": "200"})
    df["status_code"] = pd.to_numeric(status, errors="coerce").round().astype("Int64")
    df["is_error"] = df["status_code"].ge(400).astype("Int64").where(df["status_code"].notna())

    df["country"] = country_code(col(df, "country"))

    payload = col(df, "payload").map(parse_json)
    for name in ("rows", "cols"):
        df[f"payload_{name}"] = pd.to_numeric(
            payload.map(lambda d: d.get(name)), errors="coerce").round().astype("Int64")
    df["payload_region"] = payload.map(lambda d: d.get("region", pd.NA))
    return df[["event_id", "event_ts", "client_id", "user_id", "product", "event_type",
               "duration_ms", "bytes_processed", "cost_usd", "status_code", "is_error",
               "country", "payload_rows", "payload_cols", "payload_region"]]


# ---------------------------------------------------------
# 4. PIPELINE
# ---------------------------------------------------------
TABLES = {
    "clients": transform_clients,
    "employees": transform_employees,
    "projects": transform_projects,
    "timesheets": transform_timesheets,
    "invoices": transform_invoices,
    "support_tickets": transform_support_tickets,
}
FOREIGN_KEYS = [  # (child, fk column, parent, parent key)
    ("employees", "manager_id", "employees", "employee_id"),
    ("projects", "lead_employee_id", "employees", "employee_id"),
    ("timesheets", "employee_id", "employees", "employee_id"),
    ("timesheets", "project_id", "projects", "project_id"),
    ("invoices", "project_id", "projects", "project_id"),
    ("support_tickets", "agent_id", "employees", "employee_id"),
    ("clients", "account_manager_id", "employees", "employee_id"),
    ("projects", "client_id", "clients", "client_id"),
    ("invoices", "client_id", "clients", "client_id"),
    ("support_tickets", "client_id", "clients", "client_id"),
    ("usage_events", "client_id", "clients", "client_id"),
]


def main():
    if not RAW.exists():
        sys.exit(f"Raw folder does not exist: {RAW}")
    for folder in (CLEAN, USAGE_CLEAN, REPORTS, REJECTED):
        folder.mkdir(parents=True, exist_ok=True)
    for file in REJECTED.glob("*_rejected.csv"):  # fresh rejected files each run
        file.unlink()

    cleaned = {}
    for table, transform in TABLES.items():
        files = list(RAW.rglob(f"{table}.csv"))
        if not files:
            print(f"[SKIP] {table}.csv not found")
            continue
        cleaned[table] = transform(read_csv(files[0]))
        save(cleaned[table], CLEAN / f"{table}.csv")
        print(f"[OK] {table}: {len(cleaned[table]):,} rows")

    seen_ids, usage = set(), []
    for file in sorted(RAW.rglob("usage_events_*.csv")):
        result = transform_usage(read_csv(file), seen_ids)
        save(result, USAGE_CLEAN / file.name)
        usage.append(result)
        print(f"[OK] {file.name}: {len(result):,} rows")
    if usage:
        cleaned["usage_events"] = pd.concat(usage, ignore_index=True)

    # Reports: missing values and foreign-key integrity
    missing = [{"table": t, "column": c, "rows": len(df), "missing": int(df[c].isna().sum()),
                "missing_percent": round(df[c].isna().mean() * 100, 2) if len(df) else 0}
               for t, df in cleaned.items() for c in df.columns]
    keys = []
    for child, fk, parent, pk in FOREIGN_KEYS:
        if child in cleaned and parent in cleaned:
            values = cleaned[child][fk]
            keys.append({"table": child, "foreign_key": fk, "rows": len(values),
                         "missing_fk": int(values.isna().sum()),
                         "orphan_fk": int((values.notna() & ~values.isin(cleaned[parent][pk])).sum())})
    pd.DataFrame(missing).to_csv(REPORTS / "missing_values_report.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(keys).to_csv(REPORTS / "key_integrity_report.csv", index=False, encoding="utf-8-sig")
    print(f"\nDone. Clean tables: {CLEAN}\nReports: {REPORTS}\nRejected rows: {REJECTED}")


if __name__ == "__main__":
    main()