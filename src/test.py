import os

folder = "data-incoming"
for fname in sorted(os.listdir(folder)):
    path = os.path.join(folder, fname)
    if os.path.isfile(path):
        print(f"\n=== {fname} ===")
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for _ in range(3):  # prints header + first 2 rows
                line = f.readline()
                if not line:
                    break
                print(line.strip())