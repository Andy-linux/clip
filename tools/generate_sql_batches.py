"""Generate SQL batch files for querying tags in CoreDB.

Usage:
  python tools/generate_sql_batches.py --csv <path/to/tag_id_map_progress.csv> --batch-size 500 --outdir temp/sql_batches

Generates files: temp/sql_batches/batch_001.sql, batch_002.sql, ...
Each file contains a single SELECT statement of this form:

SELECT v.tag, t.id AS tag_id, a.flag
FROM (
  SELECT 'tag1' AS tag UNION ALL SELECT 'tag2' ...
) v
LEFT JOIN CoreDB.`tags` t ON t.tag = v.tag
LEFT JOIN CoreDB.`artist_check_5000` a ON a.name = v.tag;

This script only builds SQL files and does not execute them.
"""
from __future__ import annotations
import csv
import os
import argparse
from math import ceil


def escape_tag(t: str) -> str:
    # Escape single quote for safe SQL literal
    return t.replace("'", "''")


def chunk_list(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i+n]


def build_sql_for_batch(tags: list[str]) -> str:
    # Build the SELECT ... UNION ALL list
    parts = []
    for tag in tags:
        parts.append("SELECT '{}' AS tag".format(escape_tag(tag)))
    inner = " UNION ALL ".join(parts)
    sql = (
        "SELECT v.tag, t.id AS tag_id, a.flag\n"
        "FROM (\n  {}\n) v\n"
        "LEFT JOIN CoreDB.`tags` t ON t.tag = v.tag\n"
        "LEFT JOIN CoreDB.`artist_check_5000` a ON a.name = v.tag;".format(inner)
    )
    return sql


def main(csv_path: str, batch_size: int, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    tags: list[str] = []
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        if 'tag' not in reader.fieldnames:
            raise SystemExit('CSV must have header `tag`')
        for row in reader:
            t = row['tag']
            tags.append(t)
    total = len(tags)
    batches = list(chunk_list(tags, batch_size))
    for i, batch in enumerate(batches, start=1):
        fname = os.path.join(outdir, f"batch_{i:03d}.sql")
        sql = build_sql_for_batch(batch)
        with open(fname, 'w', encoding='utf-8') as wf:
            wf.write(sql)
    print(f"Wrote {len(batches)} SQL batch files to {outdir} (total tags: {total})")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--csv', required=True, help='Path to CSV file')
    p.add_argument('--batch-size', type=int, default=500, help='Tags per batch')
    p.add_argument('--outdir', default='temp/sql_batches', help='Output directory for SQL batches')
    args = p.parse_args()
    main(args.csv, args.batch_size, args.outdir)