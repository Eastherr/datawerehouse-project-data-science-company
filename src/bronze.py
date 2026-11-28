import os
import csv
from datetime import datetime
import pandas as pd

# ==========================================================
# TODO 1: Configure your input & bronze output folders
# ==========================================================
RAW_INPUT_DIR = "data/raw"       # Where your original downloaded files sit
BRONZE_DIR = "data/bronze"       # Output folder for raw Bronze files

# Map logical table names to filenames (set sep=None to auto-detect , or ;)
SOURCE_FILES = {
    "employees":       {"file": "employees.csv",       "sep": None},
    "projects":        {"file": "projects.csv",        "sep": None},
    "timesheets":      {"file": "timesheets.csv",      "sep": ";"},   # Known ; delimiter
    "invoices":        {"file": "invoices.csv",        "sep": None},
    "support_tickets": {"file": "support_tickets.csv", "sep": None},
    "usage_events":    {"file": "usage_events.csv",    "sep": None},
    # "clients":       {"file": "clients.csv",         "sep": None}, # Uncomment when ready
}


def detect_delimiter(filepath: str) -> str:
    """Auto-detects comma, semicolon, or tab delimiter from the first line."""
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        sample = f.readline()
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def extract_file(table_name: str, filepath: str, sep: str | None = None) -> pd.DataFrame:
    """Extracts a raw file into a DataFrame without altering raw values."""
    ext = os.path.splitext(filepath)[1].lower()

    if ext == ".json":
        df = pd.read_json(filepath, dtype=str)
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(filepath, dtype=str)
    else:
        delimiter = sep if sep else detect_delimiter(filepath)
        df = pd.read_csv(filepath, sep=delimiter, dtype=str, keep_default_na=False)

    # Add Bronze audit metadata
    df["_ingested_at"] = datetime.utcnow().isoformat()
    df["_source_file"] = os.path.basename(filepath)
    return df


def run_bronze_extract():
    os.makedirs(BRONZE_DIR, exist_ok=True)
    print("=== BRONZE EXTRACT STARTED ===")

    for table_name, cfg in SOURCE_FILES.items():
        in_path = os.path.join(RAW_INPUT_DIR, cfg["file"])
        if not os.path.exists(in_path):
            print(f"[SKIP] File not found: {in_path}")
            continue

        df = extract_file(table_name, in_path, cfg.get("sep"))
        out_path = os.path.join(BRONZE_DIR, f"{table_name}.csv")
        df.to_csv(out_path, index=False)

        print(f"[OK] {table_name}: {len(df)} rows | {len(df.columns)} cols -> {out_path}")

    print("=== BRONZE EXTRACT COMPLETE ===")


if __name__ == "__main__":
    run_bronze_extract()