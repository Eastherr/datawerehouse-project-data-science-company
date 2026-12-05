"""Verify the transformed tables are ready to load + print the head of every CSV.
   python test.py          -> heads + checks      |  python test.py nohead -> checks only
"""
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
if not (BASE / "data" / "transformed").exists():
    BASE = BASE.parent
CLEAN = BASE / "data" / "transformed"
HEAD_ROWS = 0 if "nohead" in sys.argv else 5
pd.set_option("display.width", 220, "display.max_columns", None, "display.max_colwidth", 26)

# ---- the rules (they apply by COLUMN NAME, in whatever table the column appears) ----
EXPECTED_COLS = {
    "clients": ["client_id", "account_type", "industry", "company_size_band", "employee_count",
                "annual_revenue_usd", "country", "signup_date", "status", "acquisition_channel",
                "account_manager_id", "contact_email", "contact_phone", "gdpr_consent", "notes",
                "is_test_account", "is_possible_duplicate"],
    "employees": ["employee_id", "department", "job_level", "hire_date", "annual_salary",
                  "work_location", "manager_id", "skills", "primary_skill", "employment_status"],
    "projects": ["project_id", "client_id", "lead_employee_id", "service_type", "start_date",
                 "end_date", "status", "original_currency", "budget_orig", "budget_usd",
                 "team_size", "hours_logged", "satisfaction_score"],
    "timesheets": ["entry_id", "employee_id", "project_id", "work_date", "role", "hours",
                   "hourly_rate", "is_billable", "billable_amount", "notes"],
    "invoices": ["invoice_no", "line_type", "client_id", "project_id", "invoice_date", "due_date",
                 "payment_date", "status", "payment_method", "original_currency", "amount_orig",
                 "amount_usd", "tax_rate", "tax_amount_usd", "total_amount_usd", "days_to_pay",
                 "is_overdue"],
    "support_tickets": ["ticket_id", "client_id", "agent_id", "created_at", "resolved_at",
                        "priority", "category", "channel", "subject", "first_response_min",
                        "resolution_time_min", "csat", "meta_tags", "meta_reopened"],
    "usage_events": ["event_id", "event_ts", "client_id", "user_id", "product", "event_type",
                     "duration_ms", "bytes_processed", "cost_usd", "status_code", "is_error",
                     "country", "payload_rows", "payload_cols", "payload_region"],
}
PK = {"clients": ["client_id"], "employees": ["employee_id"], "projects": ["project_id"],
      "timesheets": ["entry_id"], "invoices": ["invoice_no", "line_type"],
      "support_tickets": ["ticket_id"], "usage_events": ["event_id"]}
FK = [("employees", "manager_id", "employees.employee_id"), ("clients", "account_manager_id", "employees.employee_id"),
      ("projects", "lead_employee_id", "employees.employee_id"), ("projects", "client_id", "clients.client_id"),
      ("timesheets", "employee_id", "employees.employee_id"), ("timesheets", "project_id", "projects.project_id"),
      ("invoices", "project_id", "projects.project_id"), ("invoices", "client_id", "clients.client_id"),
      ("support_tickets", "agent_id", "employees.employee_id"), ("support_tickets", "client_id", "clients.client_id"),
      ("usage_events", "client_id", "clients.client_id")]
PADDED_IDS = "employee_id manager_id client_id project_id lead_employee_id agent_id account_manager_id".split()
INT_COLS = {"employee_count", "team_size", "days_to_pay", "bytes_processed",
            "status_code", "payload_rows", "payload_cols"}
DATE_FMT = r"^\d{4}-\d{2}-\d{2}( \d{2}:\d{2}:\d{2})?$"          # ISO 8601 (*_date / *_at / *_ts)
ORDER = [("start_date", "end_date"), ("invoice_date", "due_date"),
         ("invoice_date", "payment_date"), ("created_at", "resolved_at")]
E = 1e-9
RANGE = {**{c: (0, None) for c in "annual_revenue_usd budget_orig budget_usd hours_logged billable_amount amount_orig "
            "amount_usd tax_amount_usd total_amount_usd days_to_pay first_response_min resolution_time_min "
            "duration_ms bytes_processed cost_usd payload_rows payload_cols".split()},
         **{c: (E, None) for c in "annual_salary team_size hourly_rate".split()},
         "employee_count": (1, 1e6), "satisfaction_score": (1, 10), "hours": (E, 24),
         "tax_rate": (0, 1), "csat": (1, 5), "status_code": (100, 599)}
FLAG = {"0", "1"}
ALLOWED = {**{c: FLAG for c in "gdpr_consent is_test_account is_possible_duplicate is_billable is_overdue "
              "meta_reopened is_error".split()},
           "original_currency": {"USD", "EUR", "GBP", "AED", "DZD", "UNKNOWN"},
           "company_size_band": {"1", "2-10", "11-50", "51-250", "251-1000", "1000+"},
           "priority": {"Critical", "High", "Medium", "Low"},
           "clients.status": {"Active", "Churned", "Inactive", "Lead", "Lost", "On Hold",
                              "Prospect", "Suspended", "Unknown"},
           "invoices.status": {"Paid", "Overdue", "Pending", "Cancelled"}}
REGEX = {"country": r"^[A-Z]{2}$", "contact_email": r"^[^@\s]+@[^@\s]+\.[a-z]{2,}$", "contact_phone": r"^\+?\d{7,15}$"}
MISSING = {"nan", "none", "null", "na", "n/a", "?", "??", "-"}
CANON = ["BI Dashboarding", "ETL/Pipeline Build", "ML Model Development", "ML Engineer", "PM", "ACH",
         "PayPal", "AutoML", "NotebookHub", "SMB", "API"]         # standard names must keep their casing
FREE_TEXT = {"notes", "subject", "meta_tags", "skills", "primary_skill", "contact_email", "event_type"}


def read(path, **kw):
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""], encoding="utf-8-sig", **kw)


def load(table):
    if table == "usage_events":
        files = sorted((CLEAN / "usage_events").glob("*.csv"))
        return pd.concat([read(f) for f in files], ignore_index=True) if files else None
    return read(CLEAN / f"{table}.csv") if (CLEAN / f"{table}.csv").exists() else None


def verify(table, df, data):
    errs, warns = [], []
    if df.empty:
        errs.append("table is empty")
    missing_cols = sorted(set(EXPECTED_COLS[table]) - set(df.columns))
    if missing_cols:
        errs.append(f"missing expected columns: {missing_cols}")
        return errs, warns

    n = int(df[PK[table]].isna().any(axis=1).sum() + df.duplicated(PK[table]).sum())
    if n:
        errs.append(f"{n} null or duplicate primary keys {PK[table]}")

    for c in df.columns:
        s = df[c].dropna()
        if ((s != s.str.strip()) | s.str.lower().isin(MISSING)).any():
            errs.append(f"{c}: padded values or leftover missing tokens")
        if c not in FREE_TEXT:
            for k in CANON:
                bad = s[(s.str.lower() == k.lower()) & (s != k)]
                if len(bad):
                    errs.append(f"{c}: '{bad.iloc[0]}' should be '{k}'")
        if c in PADDED_IDS:                                    # 32 must be 0032, no prefix, no ".0", "-1" ok
            n = int((s.str.contains(r"^[A-Za-z]-?\d|\.0$") | s.str.fullmatch(r"\d{1,3}")).sum())
            if n:
                errs.append(f"{c}: {n} IDs with prefix, '.0' or not padded to 4 digits")
        if c in INT_COLS:
            n = int((~s.str.fullmatch(r"\d+")).sum())
            if n:
                errs.append(f"{c}: {n} non-integer values (e.g. '.0' floats)")
        if c.endswith(("_date", "_at", "_ts")):
            n = int((~s.str.match(DATE_FMT)).sum())
            if n:
                errs.append(f"{c}: {n} dates not in YYYY-MM-DD format")
            dt = pd.to_datetime(s, errors="coerce", format="ISO8601")
            old = int((dt.isna() | (dt.dt.year < 2000)).sum())
            if old:
                errs.append(f"{c}: {old} invalid dates or year < 2000")
        if c in RANGE:
            lo, hi = RANGE[c]
            x = pd.to_numeric(s, errors="coerce")
            n = int(x.isna().sum() + (x < lo).sum() + ((x > hi).sum() if hi is not None else 0))
            if n:
                errs.append(f"{c}: {n} non-numeric values or values outside [{lo}, {hi}]")
        ok = ALLOWED.get(c) or ALLOWED.get(f"{table}.{c}")
        if ok and (~s.isin(ok)).any():
            errs.append(f"{c}: unexpected values {list(s[~s.isin(ok)].unique()[:5])}")
        if c in REGEX and (~s.str.match(REGEX[c])).any():
            errs.append(f"{c}: {int((~s.str.match(REGEX[c])).sum())} values not matching {REGEX[c]}")

    for a, b in ORDER:
        if a in df and b in df:
            n = int((pd.to_datetime(df[a], errors="coerce", format="ISO8601")
                     > pd.to_datetime(df[b], errors="coerce", format="ISO8601")).sum())
            if n:
                errs.append(f"{n} rows where {a} > {b}")

    # Cross-column business math checks
    if table == "timesheets":
        h = pd.to_numeric(df["hours"], errors="coerce")
        r = pd.to_numeric(df["hourly_rate"], errors="coerce")
        b = pd.to_numeric(df["billable_amount"], errors="coerce")
        bad_b = (df["is_billable"] == "1") & h.notna() & r.notna() & (b.isna() | (b - (h * r).round(2)).abs().gt(0.01))
        bad_f = (df["is_billable"] == "0") & b.notna() & b.ne(0)
        if (bad_b | bad_f).any():
            errs.append(f"{int((bad_b | bad_f).sum())} rows with inconsistent billable_amount")
    elif table == "invoices":
        amt = pd.to_numeric(df["amount_usd"], errors="coerce")
        rate = pd.to_numeric(df["tax_rate"], errors="coerce")
        tax = pd.to_numeric(df["tax_amount_usd"], errors="coerce")
        tot = pd.to_numeric(df["total_amount_usd"], errors="coerce")
        bad_tax = amt.notna() & rate.notna() & (tax.isna() | (tax - (amt * rate).round(2)).abs().gt(0.01))
        bad_tot = amt.notna() & (tot.isna() | (tot - (amt + tax.fillna(0)).round(2)).abs().gt(0.01))
        if (bad_tax | bad_tot).any():
            errs.append(f"{int((bad_tax | bad_tot).sum())} rows with inconsistent tax/total USD")
    elif table == "usage_events":
        sc = pd.to_numeric(df["status_code"], errors="coerce")
        bad_err = sc.notna() & (df["is_error"] != sc.ge(400).astype(int).astype(str))
        if bad_err.any():
            errs.append(f"{int(bad_err.sum())} rows where is_error does not match status_code")

    for child, c, target in FK:                                # keys: no NULL, and -1 MUST exist in parent
        ptable, pcol = target.split(".")
        if child != table or data.get(ptable) is None:
            continue
        orphan = int((df[c].notna() & ~df[c].isin(data[ptable][pcol].dropna())).sum())
        if df[c].isna().any() or orphan:
            errs.append(f"{c}: {int(df[c].isna().sum())} NULL and {orphan} orphan keys (missing parent / -1)")
        if df[c].eq("-1").any():
            warns.append(f"{c}: {int(df[c].eq('-1').sum())} rows use the Unknown member (-1)")
    return errs, warns


def main():
    if HEAD_ROWS:
        for f in sorted(CLEAN.rglob("*.csv")):
            print(f"\n=== {f.relative_to(CLEAN)} (first {HEAD_ROWS} rows) ===")
            print(read(f, nrows=HEAD_ROWS))
        print("\n" + "=" * 20 + " CHECKS " + "=" * 20)

    data, failed = {t: load(t) for t in PK}, 0
    for table, df in data.items():
        if df is None:
            print(f"[FAIL] {table}: file not found")
            failed += 1
            continue
        errs, warns = verify(table, df, data)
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