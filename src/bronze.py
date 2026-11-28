import os
import csv
from datetime import datetime, timezone
import pandas as pd

RAW_DIR = "data-incoming"
BRONZE_DIR = "data/bronze"
BRONZE_USAGE_DIR = os.path.join(BRONZE_DIR, "usage_events")


def detect_delimiter(filepath: str) -> str:
    """Detects whether a CSV uses ';' or ',' based on the header line."""
    with open(filepath, "r", encoding="utf-8-sig", errors="replace") as f:
        header = f.readline()

    try:
        return csv.Sniffer().sniff(header, delimiters=",;\t|").delimiter
    except csv.Error:
        return ";" if header.count(";") > header.count(",") else ","


def extract_single_csv(in_path: str, out_path: str) -> tuple[int, list[str], str]:
    """Reads a raw CSV strictly as text and writes it to Bronze with audit metadata."""
    sep = detect_delimiter(in_path)

    df = pd.read_csv(
        in_path,
        sep=sep,
        dtype=str,
        keep_default_na=False,   # Keeps 'NA', 'nan', '' as literal raw strings
        encoding="utf-8-sig",
        encoding_errors="replace"
    )

    df["_ingested_at"] = datetime.now(timezone.utc).isoformat()
    df["_source_file"] = os.path.basename(in_path)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # Standardize output CSV delimiter to comma while keeping raw cell values intact
    df.to_csv(out_path, index=False, encoding="utf-8")

    return len(df), list(df.columns), sep


def run_bronze_extraction():
    if not os.path.exists(RAW_DIR):
        raise FileNotFoundError(f"Input folder not found: {RAW_DIR}")

    os.makedirs(BRONZE_DIR, exist_ok=True)
    os.makedirs(BRONZE_USAGE_DIR, exist_ok=True)

    print("=== BRONZE EXTRACTION STARTED ===")
    total_files = 0
    total_rows = 0
    usage_schemas = {}

    for fname in sorted(os.listdir(RAW_DIR)):
        in_path = os.path.join(RAW_DIR, fname)

        # Safely skip directories (e.g. 'place'), non-CSV files, or empty 0-byte files
        if not os.path.isfile(in_path):
            print(f"[SKIP] Not a file: {fname}")
            continue
        if not fname.lower().endswith(".csv"):
            print(f"[SKIP] Non-CSV file: {fname}")
            continue
        if os.path.getsize(in_path) == 0:
            print(f"[SKIP] Empty file (0 bytes): {fname}")
            continue

        # Route monthly usage_events files into data/bronze/usage_events/
        if fname.startswith("usage_events_"):
            out_path = os.path.join(BRONZE_USAGE_DIR, fname)
        else:
            out_path = os.path.join(BRONZE_DIR, fname)

        row_count, cols, sep = extract_single_csv(in_path, out_path)
        total_files += 1
        total_rows += row_count

        if fname.startswith("usage_events_"):
            usage_schemas.setdefault(tuple(cols[:-2]), []).append(fname)

        print(f"[OK] {fname:<28} | sep='{sep}' | rows={row_count:>8,} | cols={len(cols)}")

    print("\n=== EXTRACTION SUMMARY ===")
    print(f"Files extracted : {total_files}")
    print(f"Total rows      : {total_rows:,}")

    if len(usage_schemas) > 1:
        print("\n[INFO] Multiple schemas detected in usage_events (kept raw in Bronze):")
        for idx, (schema_cols, fnames) in enumerate(usage_schemas.items(), start=1):
            print(f"  Schema {idx} ({len(fnames)} files, e.g. {fnames[0]}): {list(schema_cols)}")

    print("=== BRONZE EXTRACTION COMPLETE ===")


if __name__ == "__main__":
    run_bronze_extraction()