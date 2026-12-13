from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
from pathlib import Path
from typing import List

import pyarrow as pa
import pyarrow.parquet as pq

# ==============================================================================
# DEFAULTS
# ==============================================================================
DEFAULT_DATASET = "danish_dynaword"
DEFAULT_INPUT_DIR = r"C:\LLMDatasets\danish_dynaword_clean"
DEFAULT_DB = Path(__file__).resolve().parent / "distil_jobs.db"
DEFAULT_MAX_MB = 100.0       # Split any pending shard larger than this
DEFAULT_TARGET_MB = 75.0     # Target compressed size per split part
READ_BATCH_ROWS = 64         # Keep RAM usage low even on huge documents
DEFAULT_DRY_RUN = False       # Set to False when ready to actually split & update DB


# ==============================================================================


def _get_uncompressed_bytes(pf: pq.ParquetFile) -> int:
    total = 0
    for rg in range(pf.metadata.num_row_groups):
        row_group = pf.metadata.row_group(rg)
        for col in range(row_group.num_columns):
            total += row_group.column(col).total_uncompressed_size
    return max(total, 1)


def split_parquet_file(src_path: Path, target_mb: float) -> List[Path]:
    """Streams src_path into ~target_mb parts named <stem>_part000.parquet, etc."""
    file_bytes = src_path.stat().st_size
    pf = pq.ParquetFile(src_path)
    schema = pf.schema_arrow
    total_uncomp = _get_uncompressed_bytes(pf)

    # Estimate uncompressed bytes per part using this file's actual compression ratio
    est_parts = max(2, int(round(file_bytes / (target_mb * 1024 * 1024))))
    target_uncomp_per_part = max(total_uncomp // est_parts, 1)

    stem = src_path.stem
    out_dir = src_path.parent
    created_parts: List[Path] = []

    part_idx = 0
    cur_uncomp = 0
    cur_rows = 0

    def _open_writer(idx: int):
        final_p = out_dir / f"{stem}_part{idx:03d}.parquet"
        tmp_p = out_dir / f"{stem}_part{idx:03d}.parquet.tmp"
        w = pq.ParquetWriter(tmp_p, schema, compression="zstd", compression_level=3)
        return w, tmp_p, final_p

    writer, tmp_path, final_path = _open_writer(part_idx)

    try:
        for batch in pf.iter_batches(batch_size=READ_BATCH_ROWS):
            if len(batch) == 0:
                continue
            tbl = pa.Table.from_batches([batch], schema=schema)
            batch_bytes = tbl.nbytes

            if cur_rows > 0 and (cur_uncomp + batch_bytes > target_uncomp_per_part):
                writer.close()
                os.replace(tmp_path, final_path)
                created_parts.append(final_path)

                part_idx += 1
                writer, tmp_path, final_path = _open_writer(part_idx)
                cur_uncomp = 0
                cur_rows = 0
                pa.default_memory_pool().release_unused()

            writer.write_table(tbl)
            cur_uncomp += batch_bytes
            cur_rows += len(batch)

        writer.close()
        if cur_rows > 0:
            os.replace(tmp_path, final_path)
            created_parts.append(final_path)
        elif tmp_path.exists():
            tmp_path.unlink()
    except BaseException:
        try:
            writer.close()
        except Exception:
            pass
        for p in created_parts + [tmp_path]:
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
        raise

    return created_parts


def main() -> None:
    parser = argparse.ArgumentParser(description="Split oversized pending Parquet shards and update distil_jobs.db")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--input-dir", default=DEFAULT_INPUT_DIR)
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--max-mb", type=float, default=DEFAULT_MAX_MB)
    parser.add_argument("--target-mb", type=float, default=DEFAULT_TARGET_MB)

    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=DEFAULT_DRY_RUN,
        help="Preview what would be split without modifying files or DB",
    )
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    db_path = Path(args.db)
    backup_dir = in_dir / "_oversized_backup"

    if not in_dir.is_dir():
        raise SystemExit(f"Input directory not found: {in_dir}")
    if not db_path.is_file():
        raise SystemExit(f"SQLite DB not found: {db_path}")

    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000;")

    rows = conn.execute(
        "SELECT shard_name, status FROM shards WHERE dataset=? ORDER BY shard_name",
        (args.dataset,),
    ).fetchall()
    status_map = {r["shard_name"]: r["status"] for r in rows}

    max_bytes = int(args.max_mb * 1024 * 1024)
    candidates = sorted(p for p in in_dir.iterdir() if p.is_file() and p.suffix == ".parquet")

    to_split = []
    for p in candidates:
        size = p.stat().st_size
        if size <= max_bytes:
            continue
        st = status_map.get(p.name, "pending")
        if st != "pending":
            print(f"[Skip]  {p.name} ({size / (1024**2):.1f} MB) — status is '{st}' in DB")
            continue
        to_split.append((p, size))

    if not to_split:
        print(f"No pending shards over {args.max_mb:.0f} MB found in {in_dir}.")
        conn.close()
        return

    print(f"Found {len(to_split)} pending shard(s) over {args.max_mb:.0f} MB:")
    for p, size in to_split:
        est = max(2, int(round(size / (args.target_mb * 1024 * 1024))))
        print(f"  - {p.name}: {size / (1024**2):.1f} MB -> ~{est} parts (~{args.target_mb:.0f} MB each)")

    if args.dry_run:
        print("\nDry run complete. Re-run without --dry-run to execute.")
        conn.close()
        return

    backup_dir.mkdir(parents=True, exist_ok=True)

    for p, size in to_split:
        print(f"\nSplitting {p.name} ({size / (1024**2):.1f} MB)...")
        parts = split_parquet_file(p, args.target_mb)
        part_sizes = [f"{pt.stat().st_size / (1024**2):.1f} MB" for pt in parts]
        print(f"  Created {len(parts)} parts: {', '.join(part_sizes)}")

        # Move original out of input_dir so distil_server won't re-seed it on restart
        backup_dst = backup_dir / p.name
        shutil.move(str(p), str(backup_dst))

        # Update SQLite atomically
        with conn:
            conn.execute(
                "DELETE FROM shards WHERE dataset=? AND shard_name=?",
                (args.dataset, p.name),
            )
            for pt in parts:
                conn.execute(
                    "INSERT OR IGNORE INTO shards (dataset, shard_name, status) VALUES (?, ?, 'pending')",
                    (args.dataset, pt.name),
                )
        print(f"  Moved original to {backup_dst} and registered {len(parts)} parts in DB.")

    conn.close()
    print("\nDone. You can restart distil_server.py (or let workers claim the new parts immediately).")


if __name__ == "__main__":
    main()
