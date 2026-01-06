from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path("structure_output")
INPUT = ROOT / "eh0830-Aplus_structure.jsonl"
OUTPUT = ROOT / "eh0830-Aplus_structure.csv"

if not INPUT.exists():
    raise SystemExit(f"Input file not found: {INPUT}")

rows: list[tuple[str, str]] = []
with INPUT.open("r", encoding="utf-8") as source:
    for raw in source:
        line = raw.strip()
        if not line:
            continue
        record = json.loads(line)
        for image_file in record.get("image_list", []):
            if "_" not in image_file:
                continue
            post_id, image_name = image_file.split("_", 1)
            rows.append((post_id, image_name))

def extract_numeric(value: str) -> int:
    match = re.match(r"(\d+)", value)
    if not match:
        return 0
    return int(match.group(1))

sorted_rows = sorted(
    rows,
    key=lambda item: (extract_numeric(item[0]), extract_numeric(item[1]), item[1]),
)

with OUTPUT.open("w", encoding="utf-8", newline="") as dest:
    writer = csv.writer(dest)
    writer.writerow(["post_id", "image_name", "url", "first_image"])
    for post_id, image_name in sorted_rows:
        url = f"https://example-media.test/{post_id}/{image_name}"
        writer.writerow([post_id, image_name, url, ""])  # first_image intentionally blank
