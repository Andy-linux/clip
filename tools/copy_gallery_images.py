#!/usr/bin/env python3
"""Copy selected gallery images while preserving per-post folders."""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Optional, Sequence

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Copy files listed in a CSV from multiple gallery dataset folders "
            "into a single output tree that mirrors each post_id folder."
        )
    )
    parser.add_argument(
        "--csv",
        "-c",
        type=Path,
        required=True,
        help="Path to the CSV that contains post_id and image_name columns.",
    )
    parser.add_argument(
        "--sources",
        "-s",
        type=Path,
        nargs="+",
        default=(
            Path(r"D:\\workspace\\vlm\\restricted-interleave\\gallery\\data\\gallery_20250731"),
            Path(r"D:\\workspace\\vlm\\restricted-interleave\\gallery\\data\\gallery_20250831"),
        ),
        help="Dataset roots that may contain the post folders listed in the CSV.",
    )
    parser.add_argument(
        "--dest",
        "-d",
        type=Path,
        default=Path(r"D:\\workspace\\clip\\input\\eh0830-Aplus"),
        help="Directory where the matched images will be copied (per-post folders kept).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Stop after processing this many rows (useful for quick tests).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would happen without writing any files.",
    )
    parser.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Always copy even when the destination file already exists.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-row logs and only print the final summary.",
    )
    return parser.parse_args()

def find_source_file(post_id: str, image_name: str, roots: Sequence[Path]) -> Optional[Path]:
    file_name = f"{post_id}_{image_name}"
    for root in roots:
        candidate = root / post_id / file_name
        if candidate.exists():
            return candidate
    return None

def log(msg: str, quiet: bool) -> None:
    if not quiet:
        print(msg)

def main() -> None:
    args = parse_args()
    if not args.csv.exists():
        print(f"CSV file does not exist: {args.csv}")
        sys.exit(1)

    existing_source_roots = [root for root in args.sources if root.exists()]
    if not existing_source_roots:
        print("None of the supplied source directories exist. Aborting.")
        sys.exit(1)

    counters = Counter()
    missing_entries: list[str] = []
    error_entries: list[str] = []
    processed_posts: set[str] = set()

    log(
        f"Reading {args.csv} and copying into {args.dest} (dry-run={args.dry_run}).",
        args.quiet,
    )

    with args.csv.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if args.limit is not None and counters["processed"] >= args.limit:
                break

            post_id = row.get("post_id", "").strip()
            image_name = row.get("image_name", "").strip()
            if not post_id or not image_name:
                counters["skipped"] += 1
                continue

            counters["processed"] += 1
            processed_posts.add(post_id)
            log(f"[{counters['processed']}] {post_id}/{image_name}", args.quiet)

            file_name = f"{post_id}_{image_name}"
            source_file = find_source_file(post_id, image_name, existing_source_roots)
            if source_file is None:
                counters["missing"] += 1
                missing_entries.append(f"{post_id}/{file_name}")
                continue

            dest_dir = args.dest / post_id
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_file = dest_dir / file_name

            if dest_file.exists() and not args.no_skip_existing:
                source_stat = source_file.stat()
                dest_stat = dest_file.stat()
                if source_stat.st_size == dest_stat.st_size and source_stat.st_mtime <= dest_stat.st_mtime:
                    counters["skipped_existing"] += 1
                    continue

            try:
                if not args.dry_run:
                    shutil.copy2(source_file, dest_file)
                counters["copied"] += 1
            except Exception as exc:
                counters["errors"] += 1
                error_entries.append(f"{post_id}/{file_name}: {exc}")

    print_summary(
        counters,
        missing_entries,
        error_entries,
        len(processed_posts),
        args.limit,
    )

def print_summary(
    counters: Counter,
    missing_entries: list[str],
    error_entries: list[str],
    unique_posts: int,
    limit: Optional[int],
) -> None:
    print("\nSummary")
    print("-" * 40)
    processed = counters.get("processed", 0)
    limit_reached = limit is not None and processed >= limit
    print(f"Processed rows: {processed}{' (limit reached)' if limit_reached else ''}")
    print(f"Unique posts seen: {unique_posts}")
    print(f"Copied: {counters.get('copied', 0)}")
    print(f"Skipped existing: {counters.get('skipped_existing', 0)}")
    print(f"Missing files: {len(missing_entries)}")
    print(f"Errors: {len(error_entries)}")
    if missing_entries:
        print("First missing entries:")
        for entry in missing_entries[:5]:
            print(f"  {entry}")
    if error_entries:
        print("First errors:")
        for entry in error_entries[:5]:
            print(f"  {entry}")

if __name__ == "__main__":
    main()
