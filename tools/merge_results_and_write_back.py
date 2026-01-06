"""Merge SQL batch results and overwrite CSV (Option B).

Usage:
  python tools/merge_results_and_write_back.py --csv <path/to/tag_id_map_progress.csv> --results-dir temp/sql_results --backup-dir temp/backup

Behavior (Option B):
- Create backup of original CSV before writing.
- For each tag in original CSV, if a result exists in results CSVs, write back `tag_id` and `flag` (empty string if null).
- If no result exists for a tag (shouldn't happen if every batch contains that tag), write empty values per Option B.
- Preserve original CSV order and other columns.
"""
from __future__ import annotations
import csv
import os
import argparse
from datetime import datetime


def read_all_results(results_dir: str) -> dict:
    # expect CSV files with headers: tag,tag_id,flag
    mapping: dict[str, tuple[str, str]] = {}
    for fname in sorted(os.listdir(results_dir)):
        if not fname.lower().endswith('.csv'):
            continue
        path = os.path.join(results_dir, fname)
        with open(path, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for r in reader:
                tag = r.get('tag')
                if tag is None:
                    continue
                tag_id = r.get('tag_id') or ''
                flag = r.get('flag') or ''
                mapping[tag] = (tag_id, flag)
    return mapping


def backup_csv(csv_path: str, backup_dir: str) -> str:
    os.makedirs(backup_dir, exist_ok=True)
    ts = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
    base = os.path.basename(csv_path)
    out = os.path.join(backup_dir, f"{base}.bak.{ts}")
    with open(csv_path, 'rb') as rf, open(out, 'wb') as wf:
        wf.write(rf.read())
    return out


def main(csv_path: str, results_dir: str, backup_dir: str):
    # read original CSV
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames
    if fieldnames is None:
        raise SystemExit('No header found')
    # backup
    bak = backup_csv(csv_path, backup_dir)
    print(f'Backup saved to {bak}')
    # read results
    mapping = read_all_results(results_dir)

    # ensure tag_id,flag exist in fieldnames; if not, add
    if 'tag_id' not in fieldnames:
        fieldnames.append('tag_id')
    if 'flag' not in fieldnames:
        fieldnames.append('flag')

    # update rows per Option B
    updated_count = 0
    for r in rows:
        tag = r.get('tag')
        if tag is None:
            continue
        if tag in mapping:
            tag_id, flag = mapping[tag]
            r['tag_id'] = tag_id
            r['flag'] = flag
            updated_count += 1
        else:
            # Option B: write empty values
            r['tag_id'] = ''
            r['flag'] = ''

    # write back atomically
    tmp_out = csv_path + '.tmp'
    with open(tmp_out, 'w', newline='', encoding='utf-8') as wf:
        writer = csv.DictWriter(wf, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_out, csv_path)
    print(f'Wrote {len(rows)} rows to {csv_path}, updated {updated_count} rows from results in {results_dir}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--csv', required=True)
    p.add_argument('--results-dir', default='temp/sql_results')
    p.add_argument('--backup-dir', default='temp/backup')
    args = p.parse_args()
    main(args.csv, args.results_dir, args.backup_dir)