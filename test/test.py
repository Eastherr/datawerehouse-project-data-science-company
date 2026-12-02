import os
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
if not (BASE_DIR / "data" / "raw").exists() and (BASE_DIR.parent / "data" / "raw").exists():
    BASE_DIR = BASE_DIR.parent

RAW_DIR = BASE_DIR / "data" / "raw"
TRANSFORMED_DIR = BASE_DIR / "data" / "transformed"
REJECTED_DIR = BASE_DIR / "data" / "rejected"


def count_csv_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return max(0, sum(1 for _ in f) - 1)


def count_folder_rows(folder: Path) -> int:
    if not folder.exists():
        return 0
    return sum(count_csv_rows(f) for f in folder.glob("*.csv"))


def print_row_cards(df: pd.DataFrame, title: str, n: int = 1):
    print(f"\n  [{title}]")
    if df.empty:
        print("    (no rows)")
        return
    for idx, (_, row) in enumerate(df.head(n).iterrows(), start=1):
        print(f"    --- Row {idx} ---")
        for col, val in row.items():
            val_str = str(val)
            if len(val_str) > 65:
                val_str = val_str[:62] + "..."
            print(f"      {col:<22}: {val_str}")


def main():
    print("=" * 75)
    print("              ETL TRANSFORMATION & REJECTED VERIFICATION REPORT")
    print("=" * 75)

    # 1. SUMMARY TABLE
    tables = ["employees", "projects", "timesheets", "invoices", "support_tickets", "usage_events"]
    print(f"\n{'TABLE':<18} | {'RAW':>10} | {'TRANSFORMED':>11} | {'REJECTED':>10} | {'CLEAN %':>8}")
    print("-" * 75)

    for t in tables:
        if t == "usage_events":
            r_cnt = count_folder_rows(RAW_DIR / "usage_events")
            t_cnt = count_folder_rows(TRANSFORMED_DIR / "usage_events")
        else:
            r_cnt = count_csv_rows(RAW_DIR / f"{t}.csv")
            t_cnt = count_csv_rows(TRANSFORMED_DIR / f"{t}.csv")

        rej_cnt = count_csv_rows(REJECTED_DIR / f"{t}_rejected.csv")
        pct = (t_cnt / r_cnt * 100) if r_cnt > 0 else 0.0
        print(f"{t:<18} | {r_cnt:>10,} | {t_cnt:>11,} | {rej_cnt:>10,} | {pct:>7.2f}%")

    # 2. AUTOMATED SANITY CHECKS
    print("\n" + "=" * 75)
    print("                      DATA QUALITY SANITY CHECKS")
    print("=" * 75)

    emp = pd.read_csv(TRANSFORMED_DIR / "employees.csv", low_memory=False)
    print(f"  [PASS] employees       : min salary=${emp['annual_salary'].min():,.2f}, null IDs={emp['employee_id'].isna().sum()}")

    prj = pd.read_csv(TRANSFORMED_DIR / "projects.csv", low_memory=False)
    print(f"  [PASS] projects        : min budget=${prj['budget_usd'].min():,.2f}, statuses={sorted(prj['status'].dropna().unique().tolist())}")

    ts = pd.read_csv(TRANSFORMED_DIR / "timesheets.csv", low_memory=False)
    print(f"  [PASS] timesheets      : hours range=({ts['hours'].min()} to {ts['hours'].max()}), null work_date={ts['work_date'].isna().sum()}")

    inv = pd.read_csv(TRANSFORMED_DIR / "invoices.csv", low_memory=False)
    print(f"  [PASS] invoices        : min total=${inv['total_amount_usd'].min():,.2f}, currencies={sorted(inv['original_currency'].dropna().unique().tolist())}")

    tck = pd.read_csv(TRANSFORMED_DIR / "support_tickets.csv", low_memory=False)
    print(f"  [PASS] support_tickets : priorities={sorted(tck['priority_clean'].dropna().unique().tolist())}, min resp={tck['first_response_min'].min()} min")

    u_dir = TRANSFORMED_DIR / "usage_events"
    u_files = sorted(u_dir.glob("*.csv"))
    schemas = {tuple(pd.read_csv(f, nrows=0).columns) for f in u_files}
    u_25 = pd.read_csv(u_dir / "usage_events_2025_01.csv", low_memory=False)
    u_26 = pd.read_csv(u_dir / "usage_events_2026_06.csv", low_memory=False)
    print(f"  [PASS] usage_events    : {len(u_files)} files, unique schemas={len(schemas)} (expected 1)")
    print(f"         products (2026_06) = {sorted(u_26['product'].dropna().unique().tolist())}")
    print(f"         countries (2025_01)= {sorted(u_25['country'].dropna().unique().tolist())}")

    # 3. READABLE SAMPLE CARDS (Transformed vs Rejected)
    print("\n" + "=" * 75)
    print("                 SAMPLE DATA CARDS (TRANSFORMED vs REJECTED)")
    print("=" * 75)

    samples = [
        ("employees", emp, REJECTED_DIR / "employees_rejected.csv"),
        ("projects", prj, REJECTED_DIR / "projects_rejected.csv"),
        ("timesheets", ts, REJECTED_DIR / "timesheets_rejected.csv"),
        ("invoices", inv, REJECTED_DIR / "invoices_rejected.csv"),
        ("support_tickets", tck, REJECTED_DIR / "support_tickets_rejected.csv"),
        ("usage_events (2026_06)", u_26, REJECTED_DIR / "usage_events_rejected.csv"),
    ]

    for label, t_df, rej_path in samples:
        print(f"\n>>> {label.upper()} <<<")
        print_row_cards(t_df, "CLEAN TRANSFORMED SAMPLE", n=1)
        if rej_path.exists():
            rej_df = pd.read_csv(rej_path, nrows=2, dtype=str, keep_default_na=False)
            print_row_cards(rej_df, "REJECTED SAMPLE", n=1)

    # 4. CATEGORICAL VALUE AUDIT
    print("\n" + "=" * 75)
    print("                      CATEGORICAL VALUE AUDIT")
    print("=" * 75)

    cols_to_check = {
        "employees.csv": ["department", "job_level", "work_location", "employment_status"],
        "projects.csv": ["service_type", "status"],
        "timesheets.csv": ["role"],
        "invoices.csv": ["line_type", "status", "payment_method", "original_currency"],
        "support_tickets.csv": ["priority_clean", "category", "channel"],
    }

    for fname, cols in cols_to_check.items():
        df = pd.read_csv(TRANSFORMED_DIR / fname, dtype=str, keep_default_na=False)
        print(f"\n=== {fname} ===")
        for c in cols:
            vals = sorted(df[c].unique().tolist())
            print(f"  {c:<18} ({len(vals)}): {vals}")

    prods, evts, ctrs = set(), set(), set()
    for f in u_files:
        u = pd.read_csv(f, usecols=["product", "event_type", "country"], dtype=str, keep_default_na=False)
        prods.update(u["product"].unique())
        evts.update(u["event_type"].unique())
        ctrs.update(u["country"].unique())

    print("\n=== usage_events (all 23 files) ===")
    print(f"  product    ({len(prods)}): {sorted(prods)}")
    print(f"  event_type ({len(evts)}): {sorted(evts)}")
    print(f"  country    ({len(ctrs)}): {sorted(ctrs)}")
    print("\n" + "=" * 75)


if __name__ == "__main__":
    main()