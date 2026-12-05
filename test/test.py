"""Verify that transformed tables are clean and ready to load into the DW.
Run:  python verify_transformed.py   (exit code 1 if any check fails)
"""
import sys
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
if not (BASE / "data" / "transformed").exists():
    BASE = BASE.parent
CLEAN = BASE / "data" / "transformed"

EPS = 1e-9
MISSING = {"nan", "none", "null", "na", "n/a", "?", "??", "-"}
ID_BAD = r"^[A-Za-z]-?\d|\.0$"                       # leftover prefix or ".0"
DATE_OK = r"^\d{4}-\d{2}-\d{2}( \d{2}:\d{2}:\d{2})?$"
FLAG = {"0", "1"}
CUR = {"USD", "EUR", "GBP", "AED", "DZD", "UNKNOWN"}
CANON = ["BI Dashboarding", "ETL/Pipeline Build", "ML Model Development",
         "Computer Vision", "Training/Workshop", "ML Engineer", "PM", "ACH",
         "PayPal", "Wire Transfer", "Credit Card", "AutoML", "NotebookHub", "SMB"]

# pk: unique + not null | ids: no prefix/.0 | dates | order: (a <= b)
# ranges: (min, max) | allowed: fixed values | regex | fks: col -> (table, col)
RULES = {
    "clients": dict(
        pk=["client_id"], ids=["client_id", "account_manager_id"], dates=["signup_date"],
        ranges={"employee_count": (1, 1_000_000), "annual_revenue_usd": (0, None)},
        allowed={"gdpr_consent": FLAG, "is_test_account": FLAG,
                 "company_size_band": {"1", "2-10", "11-50", "51-250", "251-1000", "1000+"},
                 "status": {"Active", "Churned", "Inactive", "Lead", "Lost", "On Hold",
                            "Prospect", "Suspended"}},
        regex={"country": r"^[A-Z]{2}$", "contact_email": r"^[^@\s]+@[^@\s]+\.[a-z]{2,}$",
               "contact_phone": r"^\+?\d{7,15}$"},
        fks={"account_manager_id": ("employees", "employee_id")}),
    "employees": dict(
        pk=["employee_id"], ids=["employee_id", "manager_id"], dates=["hire_date"],
        ranges={"annual_salary": (EPS, None)},
        fks={"manager_id": ("employees", "employee_id")}),
    "projects": dict(
        pk=["project_id"], ids=["project_id", "client_id", "lead_employee_id"],
        dates=["start_date", "end_date"], order=[("start_date", "end_date")],
        ranges={"budget_orig": (0, None), "budget_usd": (0, None),
                "team_size": (EPS, None), "hours_logged": (0, None),
                "satisfaction_score": (1, 10)},
        allowed={"original_currency": CUR},
        fks={"lead_employee_id": ("employees", "employee_id"),
             "client_id": ("clients", "client_id")}),
    "timesheets": dict(
        pk=["entry_id"], ids=["employee_id", "project_id"], dates=["work_date"],
        ranges={"hours": (EPS, 24), "hourly_rate": (EPS, None),
                "billable_amount": (0, None)},
        allowed={"is_billable": FLAG},
        fks={"employee_id": ("employees", "employee_id"),
             "project_id": ("projects", "project_id")}),
    "invoices": dict(
        pk=["invoice_no", "line_type"], ids=["client_id", "project_id"],
        dates=["invoice_date", "due_date", "payment_date"],
        order=[("invoice_date", "due_date"), ("invoice_date", "payment_date")],
        ranges={"amount_orig": (0, None), "amount_usd": (0, None),
                "tax_rate": (0, 1), "tax_amount_usd": (0, None),
                "total_amount_usd": (0, None), "days_to_pay": (0, None)},
        allowed={"original_currency": CUR, "is_overdue": FLAG,
                 "status": {"Paid", "Overdue", "Pending", "Cancelled"}},
        fks={"project_id": ("projects", "project_id"),
             "client_id": ("clients", "client_id")}),
    "support_tickets": dict(
        pk=["ticket_id"], ids=["client_id", "agent_id"],
        dates=["created_at", "resolved_at"], order=[("created_at", "resolved_at")],
        ranges={"first_response_min": (0, None), "resolution_time_min": (0, None),
                "csat": (1, 5)},
        allowed={"meta_reopened": FLAG,
                 "priority": {"Critical", "High", "Medium", "Low"}},
        fks={"agent_id": ("employees", "employee_id"),
             "client_id": ("clients", "client_id")}),
    "usage_events": dict(
        pk=["event_id"], ids=["client_id"], dates=["event_ts"],
        ranges={"duration_ms": (0, None), "bytes_processed": (0, None),
                "cost_usd": (0, None), "status_code": (100, 599)},
        allowed={"is_error": FLAG},
        regex={"country": r"^[A-Z]{2}$"},
        fks={"client_id": ("clients", "client_id")}),
}


def load(table):
    if table == "usage_events":
        files = sorted((CLEAN / "usage_events").glob("*.csv"))
        parts = [pd.read_csv(f, dtype=str, keep_default_na=False, na_values=[""],
                             encoding="utf-8-sig") for f in files]
        return pd.concat(parts, ignore_index=True) if parts else None
    f = CLEAN / f"{table}.csv"
    if not f.exists():
        return None
    return pd.read_csv(f, dtype=str, keep_default_na=False, na_values=[""],
                       encoding="utf-8-sig")


def verify(table, df, r, data):
    errs, warns = [], []
    if df.empty:
        errs.append("table is empty")

    # Primary key: present and unique
    nulls = int(df[r["pk"]].isna().any(axis=1).sum())
    dups = int(df.duplicated(r["pk"]).sum())
    if nulls: errs.append(f"{nulls} null primary keys {r['pk']}")
    if dups: errs.append(f"{dups} duplicate primary keys {r['pk']}")

    # Text hygiene: no padding, no leftover missing tokens, no wrong casing
    for c in df.columns:
        s = df[c].dropna()
        bad = int(((s != s.str.strip()) | s.str.lower().isin(MISSING)).sum())
        if bad: errs.append(f"{c}: {bad} padded/missing-token values")
        for canon in CANON:
            wrong = s[(s.str.lower() == canon.lower()) & (s != canon)]
            if len(wrong): errs.append(f"{c}: '{wrong.iloc[0]}' should be '{canon}'")

    # IDs
    for c in r.get("ids", []):
        bad = int(df[c].str.contains(ID_BAD, na=False).sum()
                  + df[c].str.fullmatch(r"\d{1,3}", na=False).sum())
        if bad: errs.append(f"{c}: {bad} IDs with prefix, '.0' or not padded to 4 digits")

    # Dates: format, then order
    for c in r.get("dates", []):
        bad = int((df[c].notna() & ~df[c].str.match(DATE_OK, na=False)).sum())
        if bad: errs.append(f"{c}: {bad} values not in YYYY-MM-DD format")
    for a, b in r.get("order", []):
        da, db = pd.to_datetime(df[a], errors="coerce"), pd.to_datetime(df[b], errors="coerce")
        bad = int((da > db).sum())
        if bad: errs.append(f"{bad} rows where {a} > {b}")

    # Numeric ranges
    for c, (lo, hi) in r.get("ranges", {}).items():
        num = pd.to_numeric(df[c], errors="coerce")
        nonnum = int((df[c].notna() & num.isna()).sum())
        out = 0
        if lo is not None: out += int((num < lo).sum())
        if hi is not None: out += int((num > hi).sum())
        if nonnum: errs.append(f"{c}: {nonnum} non-numeric values")
        if out: errs.append(f"{c}: {out} values outside [{lo}, {hi}]")

    # Allowed values / regex
    for c, ok in r.get("allowed", {}).items():
        bad = df[c].dropna()[~df[c].dropna().isin(ok)].unique()[:5]
        if len(bad): errs.append(f"{c}: unexpected values {list(bad)}")
    for c, pat in r.get("regex", {}).items():
        bad = int((df[c].notna() & ~df[c].str.match(pat, na=False)).sum())
        if bad: errs.append(f"{c}: {bad} values not matching {pat}")

    # Foreign keys (missing is OK -> mapped to Unknown (-1) at load; orphans are not)
    for c, (ptable, pcol) in r.get("fks", {}).items():
        parent = data.get(ptable)
        if parent is None:
            continue
        orphan = int((df[c].notna() & ~df[c].isin(parent[pcol].dropna())).sum())
        if orphan: warns.append(f"{c}: {orphan} orphan values not in {ptable}.{pcol} (-> Unknown at load)")
    return errs, warns


def main():
    data = {t: load(t) for t in RULES}
    failed = 0
    for table, rules in RULES.items():
        df = data[table]
        if df is None:
            print(f"[FAIL] {table}: file not found")
            failed += 1
            continue
        errs, warns = verify(table, df, rules, data)
        print(f"[{'FAIL' if errs else 'PASS'}] {table}: {len(df):,} rows")
        for e in errs:
            print(f"    - {e}")
        for w in warns:
            print(f"    ~ WARN {w}")
        failed += bool(errs)
    print("\nAll tables ready to load." if not failed else f"\n{failed} table(s) failed.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()