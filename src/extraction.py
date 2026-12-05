"""EXTRACTION: makes sure every source CSV is in data/raw/ and reports what is there.
The ZIP is optional; loose files such as clients.csv are copied into data/raw/."""
import csv
import shutil
import sys
import time
import zipfile
from pathlib import Path, PurePosixPath

SCRIPT_DIR = Path(__file__).resolve().parent

# CSV files delivered OUTSIDE the zip (looked for in the project folder, then in ./data/)
EXTRA_FILES = ["clients.csv"]


def find_project_folder():
    """The project folder: this script's folder, else its parent - whichever has the data."""
    for folder in (SCRIPT_DIR, SCRIPT_DIR.parent):
        if ((folder / "raw_data.zip").exists() or any((folder / n).exists() for n in EXTRA_FILES)
                or any((folder / "data" / "raw").rglob("*.csv"))):
            return folder
    return SCRIPT_DIR


BASE_DIR = find_project_folder()
ZIP_FILE = BASE_DIR / "raw_data.zip"
RAW_FOLDER = BASE_DIR / "data" / "raw"
REPORT_FILE = BASE_DIR / "extraction_report.csv"
# Every one of these must exist in data/raw after extraction (usage_events_*.csv too)
REQUIRED = ["clients", "employees", "projects", "timesheets", "invoices", "support_tickets"]


def safe_relative_path(name):
    """Path inside data/raw (drops the 'raw_data/' prefix); refuses unsafe paths."""
    path = PurePosixPath(name.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe archive path: {name}")
    parts = path.parts[1:] if path.parts and path.parts[0] == "raw_data" else path.parts
    return Path(*parts) if parts else None


def count_rows(path):
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
        return max(sum(1 for _ in csv.reader(f)) - 1, 0)  # minus the header


def log(report, source, target, size, status, message=""):
    rows = count_rows(target) if status == "Success" else ""
    report.append({"source_file": source, "extracted_file": target.name if target else "",
                   "size_bytes": size, "rows": rows, "status": status, "message": message})
    print(f"[{status.upper()}] {source}" + (f" - {message}" if message else ""))


def main():
    start = time.time()
    report = []
    print("Starting data extraction...")
    print("Project folder:", BASE_DIR)
    if not any(RAW_FOLDER.rglob("*.csv")) and not ZIP_FILE.exists() \
            and not any((BASE_DIR / n).exists() for n in EXTRA_FILES):
        sys.exit(f"No data found: no CSV files in data/raw, no raw_data.zip, no clients.csv in\n"
                 f"  {SCRIPT_DIR}\n  {SCRIPT_DIR.parent}")
    RAW_FOLDER.mkdir(parents=True, exist_ok=True)

    # 1. Extract the CSV files from the ZIP
    if ZIP_FILE.exists():
        with zipfile.ZipFile(ZIP_FILE) as zf:
            bad = zf.testzip()
            if bad is not None:
                sys.exit(f"Corrupted file inside ZIP: {bad}")
            print("ZIP integrity check passed.")
            for info in zf.infolist():
                if info.is_dir() or not info.filename.lower().endswith(".csv"):
                    continue
                try:
                    relative = safe_relative_path(info.filename)
                    if relative is None:
                        continue
                    target = RAW_FOLDER / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    log(report, info.filename, target, info.file_size, "Success")
                except Exception as error:  # one bad file must not stop the others
                    log(report, info.filename, None, info.file_size, "Failed", str(error))
    else:
        print(f"No {ZIP_FILE.name} - using the CSV files already in data/raw.")

    # 2. Copy the loose files (e.g. clients.csv) into data/raw
    for name in EXTRA_FILES:
        found = next((p for p in (BASE_DIR / name, BASE_DIR / "data" / name) if p.exists()), None)
        if found is None:
            continue  # maybe it was inside the ZIP; step 3 checks
        try:
            target = RAW_FOLDER / name
            if found.resolve() == target.resolve():
                continue
            replaced = target.exists()
            shutil.copyfile(found, target)
            log(report, str(found.relative_to(BASE_DIR)), target, found.stat().st_size, "Success",
                "replaced the version from the ZIP" if replaced else "copied from outside the ZIP")
        except Exception as error:
            log(report, name, None, 0, "Failed", str(error))

    # 3. Report the files that were already in data/raw (no ZIP case)
    done = {r["extracted_file"] for r in report}
    for path in sorted(RAW_FOLDER.rglob("*.csv")):
        if path.name not in done:
            log(report, str(path.relative_to(BASE_DIR)), path, path.stat().st_size, "Success",
                "already in data/raw")

    # 4. Make sure nothing is missing
    missing = [t for t in REQUIRED if not list(RAW_FOLDER.rglob(f"{t}.csv"))]
    if not list(RAW_FOLDER.rglob("usage_events_*.csv")):
        missing.append("usage_events_*")

    # 5. Report + summary
    with open(REPORT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["source_file", "extracted_file", "size_bytes",
                                               "rows", "status", "message"])
        writer.writeheader()
        writer.writerows(report)

    failed = sum(r["status"] == "Failed" for r in report)
    print("\n========== EXTRACTION SUMMARY ==========")
    print("Extracted:", len(report) - failed, "| Failed:", failed)
    print("Missing required files:", missing or "none")
    print("Time:", round(time.time() - start, 2), "seconds")
    print("Raw data folder:", RAW_FOLDER)
    print("Report:", REPORT_FILE)
    if failed or missing:
        sys.exit("Extraction finished WITH PROBLEMS - fix them before running the transformation.")
    print("Extraction completed successfully!")


if __name__ == "__main__":
    main()