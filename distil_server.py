from __future__ import annotations

import argparse
import json
import os
import sqlite3
import ssl
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import parse_qs, urlparse

# ==============================================================================
# CONFIGURATION
# ==============================================================================
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 9012
DEFAULT_CERT = "fullchain.pem"
DEFAULT_KEY = "privkey.pem"
MAX_WORKERS = 16                 # Persistent worker threads for concurrent I/O

DB_FILE = Path(__file__).resolve().parent / "distil_jobs.db"
LEGACY_JSON_FILE = Path(__file__).resolve().parent / "distil_jobs.json"
LEASE_SECONDS = 30 * 60          # 30-minute lease (extended on every heartbeat)
DISTIL_API_KEY = ""              # Optional shared secret (or pass --api-key)
STREAM_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MB streaming chunks
MAX_K = 64

DATASETS_CONFIG = {
    "ebib1800": {
        "input_dir": r"C:\LLMDatasets\ebib1800_shards",
        "output_dir": r"E:\LLMDatasets\qwen_distil\raw_qwen_p99_k64\ebib1800",
        "shard_count": 1,
        "seq_len": 4096,
        "stride": 2048,
    },
    "danish_dynaword": {
        "input_dir": r"C:\LLMDatasets\danish_dynaword_clean",
        "output_dir": r"E:\LLMDatasets\qwen_distil\raw_qwen_p99_k64\danish_dynaword",
        "shard_count": 50,
        "seq_len": 4096,
        "stride": 2048,
    },
    "climbmix": {
        "input_dir": r"C:\LLMDatasets\base_data_climbmix",
        "output_dir": r"E:\LLMDatasets\qwen_distil\raw_qwen_p99_k64\climbmix",
        "shard_count": 300,
        "seq_len": 2048,
        "stride": 2048,
    },
}
# ==============================================================================

_LOCK = threading.Lock()
_ACTIVE_API_KEY = DISTIL_API_KEY
_DB_CONN: sqlite3.Connection | None = None
_DISCONNECT_ERRORS = (
    BrokenPipeError,
    ConnectionResetError,
    ConnectionAbortedError,
    ssl.SSLError,
    OSError,
)


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _disable_windows_quickedit() -> None:
    if os.name != "nt":
        return
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-10)
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, (mode.value & ~0x0040) | 0x0080)
    except Exception:
        pass


def _get_db() -> sqlite3.Connection:
    global _DB_CONN
    if _DB_CONN is None:
        conn = sqlite3.connect(str(DB_FILE), check_same_thread=False, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        _DB_CONN = conn
    return _DB_CONN


def _init_db() -> None:
    db_existed = DB_FILE.is_file()
    conn = _get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS datasets (
            name TEXT PRIMARY KEY,
            seq_len INTEGER NOT NULL,
            stride INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS shards (
            dataset TEXT NOT NULL,
            shard_name TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            worker_id TEXT,
            worker_version TEXT,
            gpu_info TEXT,
            claimed_at REAL,
            lease_until REAL,
            updated_at REAL,
            completed_at REAL,
            tokens_done INTEGER NOT NULL DEFAULT 0,
            tok_per_sec REAL NOT NULL DEFAULT 0.0,
            avg_k REAL NOT NULL DEFAULT 0.0,
            progress_pct REAL NOT NULL DEFAULT 0.0,
            eta_sec REAL,
            size_bytes INTEGER NOT NULL DEFAULT 0,
            parts_done INTEGER NOT NULL DEFAULT 0,
            health_json TEXT,
            PRIMARY KEY (dataset, shard_name)
        );
    """)

    # Seamless schema upgrades for existing distil_jobs.db
    existing_cols = {r["name"] for r in conn.execute("PRAGMA table_info(shards)").fetchall()}
    for col, col_def in (
        ("eta_sec", "REAL"),
        ("worker_version", "TEXT"),
        ("parts_done", "INTEGER NOT NULL DEFAULT 0"),
        ("health_json", "TEXT"),
    ):
        if col not in existing_cols:
            conn.execute(f"ALTER TABLE shards ADD COLUMN {col} {col_def};")
            log(f"[Migration] Added {col} column to shards table")

    # Seed datasets & shards from DATASETS_CONFIG
    for name, cfg in DATASETS_CONFIG.items():
        conn.execute(
            "INSERT OR REPLACE INTO datasets (name, seq_len, stride) VALUES (?, ?, ?)",
            (name, cfg["seq_len"], cfg["stride"]),
        )
        in_dir = cfg.get("input_dir", "")
        if os.path.isdir(in_dir):
            shard_names = sorted(f for f in os.listdir(in_dir) if f.endswith(".parquet"))
        else:
            shard_names = [f"shard_{i:05d}.parquet" for i in range(cfg["shard_count"])]
        for shard_name in shard_names:
            conn.execute(
                "INSERT OR IGNORE INTO shards (dataset, shard_name) VALUES (?, ?)",
                (name, shard_name),
            )

    # One-time migration from legacy distil_jobs.json if DB is brand new
    if not db_existed and LEGACY_JSON_FILE.is_file():
        try:
            with open(LEGACY_JSON_FILE, "r", encoding="utf-8") as f:
                legacy = json.load(f)
            migrated = 0
            for ds_name, ds in legacy.get("datasets", {}).items():
                for shard_name, s in ds.get("shards", {}).items():
                    conn.execute(
                        """
                        INSERT INTO shards (
                            dataset, shard_name, status, worker_id, gpu_info,
                            claimed_at, lease_until, updated_at, completed_at,
                            tokens_done, tok_per_sec, avg_k, progress_pct, size_bytes
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(dataset, shard_name) DO UPDATE SET
                            status=excluded.status,
                            worker_id=excluded.worker_id,
                            gpu_info=excluded.gpu_info,
                            claimed_at=excluded.claimed_at,
                            lease_until=excluded.lease_until,
                            updated_at=excluded.updated_at,
                            completed_at=excluded.completed_at,
                            tokens_done=excluded.tokens_done,
                            tok_per_sec=excluded.tok_per_sec,
                            avg_k=excluded.avg_k,
                            progress_pct=excluded.progress_pct,
                            size_bytes=excluded.size_bytes
                        """,
                        (
                            ds_name,
                            shard_name,
                            s.get("status", "pending"),
                            s.get("worker_id"),
                            s.get("gpu_info"),
                            s.get("claimed_at"),
                            s.get("lease_until"),
                            s.get("updated_at"),
                            s.get("completed_at"),
                            int(s.get("tokens_done") or 0),
                            float(s.get("tok_per_sec") or 0.0),
                            float(s.get("avg_k") or 0.0),
                            float(s.get("progress_pct") or (100.0 if s.get("status") == "done" else 0.0)),
                            int(s.get("size_bytes") or 0),
                        ),
                    )
                    migrated += 1
            log(f"[Migration] Imported {migrated} shards from {LEGACY_JSON_FILE.name} into {DB_FILE.name}")
        except Exception as e:
            log(f"[Migration Warning] Could not import {LEGACY_JSON_FILE.name}: {e}")

    conn.commit()


def _expire_stale_leases(conn: sqlite3.Connection, now: float) -> None:
    conn.execute(
        """
        UPDATE shards
        SET status='pending', worker_id=NULL, lease_until=NULL,
            tok_per_sec=0.0, progress_pct=0.0, eta_sec=NULL
        WHERE status IN ('in_progress', 'uploading')
          AND COALESCE(lease_until, 0) < ?
        """,
        (now,),
    )


def _sync_existing_outputs() -> None:
    """Marks shards as 'done' on startup if their legacy single-file output parquet already exists on disk."""
    try:
        import numpy as np
        import pyarrow.parquet as pq
    except ImportError:
        np = None
        pq = None

    now = time.time()
    with _LOCK:
        conn = _get_db()
        for ds_name, cfg in DATASETS_CONFIG.items():
            out_dir = cfg.get("output_dir", "")
            if not out_dir or not os.path.isdir(out_dir):
                continue

            rows = conn.execute(
                "SELECT shard_name, status, worker_id, tokens_done, completed_at FROM shards WHERE dataset=?",
                (ds_name,),
            ).fetchall()

            for r in rows:
                shard_name = r["shard_name"]
                if r["status"] == "done":
                    continue
                base_name = os.path.splitext(shard_name)[0]
                out_path = os.path.join(out_dir, f"{base_name}_p99_k{MAX_K}.parquet")
                if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
                    size_bytes = os.path.getsize(out_path)
                    tokens_done = int(r["tokens_done"] or 0)
                    if pq is not None and not tokens_done:
                        try:
                            pf = pq.ParquetFile(out_path)
                            tokens_done = int(
                                np.sum(pf.read(columns=["num_tokens"]).column("num_tokens").to_numpy())
                            )
                        except Exception:
                            pass
                    conn.execute(
                        """
                        UPDATE shards
                        SET status='done',
                            worker_id=COALESCE(worker_id, 'local_disk'),
                            size_bytes=?,
                            tokens_done=?,
                            parts_done=MAX(parts_done, 1),
                            lease_until=NULL,
                            tok_per_sec=0.0,
                            progress_pct=100.0,
                            eta_sec=NULL,
                            updated_at=?,
                            completed_at=COALESCE(completed_at, ?)
                        WHERE dataset=? AND shard_name=?
                        """,
                        (size_bytes, tokens_done, now, os.path.getmtime(out_path), ds_name, shard_name),
                    )
                    log(
                        f"[Startup Sync] {ds_name}/{shard_name} already on disk -> done "
                        f"({size_bytes / (1024**3):.2f} GB, {tokens_done:,} toks)"
                    )
        conn.commit()


def get_status() -> Dict[str, Any]:
    now = time.time()
    with _LOCK:
        conn = _get_db()
        _expire_stale_leases(conn, now)
        conn.commit()

        ds_rows = conn.execute("SELECT name, seq_len, stride FROM datasets ORDER BY name").fetchall()
        shard_rows = conn.execute("SELECT * FROM shards ORDER BY dataset, shard_name").fetchall()

    datasets: Dict[str, Any] = {
        r["name"]: {"seq_len": r["seq_len"], "stride": r["stride"], "shards": {}}
        for r in ds_rows
    }
    worker_map: Dict[str, Dict[str, Any]] = {}

    for r in shard_rows:
        ds_name = r["dataset"]
        shard_name = r["shard_name"]
        s = dict(r)
        raw_health = s.pop("health_json", None)
        if ds_name in datasets:
            datasets[ds_name]["shards"][shard_name] = s

        wid = s.get("worker_id")
        if s["status"] in ("in_progress", "uploading") and wid:
            last_seen = s.get("updated_at") or s.get("claimed_at") or now
            is_up = (s["status"] == "uploading")
            health_obj = None
            if raw_health:
                try:
                    health_obj = json.loads(raw_health)
                except Exception:
                    health_obj = None
            worker_map[wid] = {
                "worker_id": wid,
                "worker_version": s.get("worker_version") or "-",
                "gpu_info": s.get("gpu_info") or "",
                "dataset": ds_name,
                "shard_name": shard_name,
                "state": "uploading" if is_up else "distilling",
                "uploading": f"{ds_name}/{shard_name}" if is_up else "",
                "tokens_done": s.get("tokens_done", 0),
                "tok_per_sec": 0.0 if is_up else s.get("tok_per_sec", 0.0),
                "avg_k": s.get("avg_k", 0.0),
                "progress_pct": float(s.get("progress_pct", 0.0)),
                "eta_sec": s.get("eta_sec"),
                "parts_done": int(s.get("parts_done") or 0),
                "last_ping_sec": max(0, int(now - last_seen)),
                "lease_left_sec": max(0, int((s.get("lease_until") or 0) - now)),
                "health": health_obj,
            }

    summary = {}
    for ds_name, ds in datasets.items():
        shards = ds["shards"]
        done = sum(1 for s in shards.values() if s["status"] == "done")
        in_prog = sum(1 for s in shards.values() if s["status"] in ("in_progress", "uploading"))
        pending = sum(1 for s in shards.values() if s["status"] == "pending")
        tot_toks = sum(int(s.get("tokens_done", 0)) for s in shards.values())
        tot_bytes = sum(int(s.get("size_bytes", 0)) for s in shards.values())
        live_tps = sum(
            float(s.get("tok_per_sec", 0.0))
            for s in shards.values()
            if s["status"] == "in_progress"
        )
        summary[ds_name] = {
            "seq_len": ds["seq_len"],
            "stride": ds["stride"],
            "total": len(shards),
            "done": done,
            "in_progress": in_prog,
            "pending": pending,
            "tokens_done": tot_toks,
            "size_gb": round(tot_bytes / (1024 ** 3), 2),
            "live_tok_per_sec": round(live_tps, 1),
        }

    return {
        "server_time": now,
        "summary": summary,
        "active_workers": sorted(worker_map.values(), key=lambda w: w["worker_id"]),
        "datasets": datasets,
    }


def claim_job(body: Dict[str, Any]) -> Dict[str, Any]:
    worker_id = str(body.get("worker_id") or "unknown_worker").strip()
    worker_version = str(body.get("worker_version") or "").strip() or None
    gpu_info = str(body.get("gpu_info") or "").strip()
    req_dataset = str(body.get("dataset") or "").strip()
    now = time.time()

    if req_dataset in ("", "auto"):
        candidate_datasets = list(DATASETS_CONFIG.keys())
    else:
        if req_dataset not in DATASETS_CONFIG:
            return {"job": None, "error": f"Unknown dataset: {req_dataset}"}
        candidate_datasets = [req_dataset]

    with _LOCK:
        conn = _get_db()
        _expire_stale_leases(conn, now)

        # 1. Resume an existing in_progress or uploading lease owned by this worker
        for dataset in candidate_datasets:
            row = conn.execute(
                """
                SELECT shard_name FROM shards
                WHERE dataset=? AND status IN ('in_progress', 'uploading') AND worker_id=?
                ORDER BY shard_name LIMIT 1
                """,
                (dataset, worker_id),
            ).fetchone()
            if row:
                ds = conn.execute("SELECT seq_len, stride FROM datasets WHERE name=?", (dataset,)).fetchone()
                shard_name = row["shard_name"]
                conn.execute(
                    """
                    UPDATE shards
                    SET lease_until=?, updated_at=?, gpu_info=?,
                        worker_version=COALESCE(?, worker_version)
                    WHERE dataset=? AND shard_name=?
                    """,
                    (now + LEASE_SECONDS, now, gpu_info, worker_version, dataset, shard_name),
                )
                conn.commit()
                return {
                    "job": {
                        "dataset": dataset,
                        "shard_name": shard_name,
                        "seq_len": ds["seq_len"],
                        "stride": ds["stride"],
                    }
                }

        # 2. Claim next pending shard in DATASETS_CONFIG order
        for dataset in candidate_datasets:
            row = conn.execute(
                """
                SELECT shard_name FROM shards
                WHERE dataset=? AND status='pending'
                ORDER BY shard_name LIMIT 1
                """,
                (dataset,),
            ).fetchone()
            if row:
                ds = conn.execute("SELECT seq_len, stride FROM datasets WHERE name=?", (dataset,)).fetchone()
                shard_name = row["shard_name"]
                conn.execute(
                    """
                    UPDATE shards
                    SET status='in_progress', worker_id=?, worker_version=?, gpu_info=?,
                        claimed_at=?, updated_at=?, lease_until=?, progress_pct=0.0, eta_sec=NULL
                    WHERE dataset=? AND shard_name=?
                    """,
                    (worker_id, worker_version, gpu_info, now, now, now + LEASE_SECONDS, dataset, shard_name),
                )
                conn.commit()
                ver_tag = f" v{worker_version}" if worker_version else ""
                log(f"[Claim] {worker_id}{ver_tag} ({gpu_info}) -> {dataset}/{shard_name}")
                return {
                    "job": {
                        "dataset": dataset,
                        "shard_name": shard_name,
                        "seq_len": ds["seq_len"],
                        "stride": ds["stride"],
                    }
                }

        conn.commit()
        return {"job": None}


def heartbeat_job(body: Dict[str, Any]) -> Dict[str, Any]:
    worker_id = str(body.get("worker_id") or "").strip()
    dataset = str(body.get("dataset") or "").strip()
    shard_name = str(body.get("shard_name") or "").strip()
    now = time.time()

    with _LOCK:
        conn = _get_db()
        row = conn.execute(
            "SELECT status, worker_id, worker_version, gpu_info, tokens_done, tok_per_sec, avg_k, progress_pct, eta_sec, health_json "
            "FROM shards WHERE dataset=? AND shard_name=?",
            (dataset, shard_name),
        ).fetchone()
        if not row:
            return {"ok": False, "error": "Shard not found"}

        if row["status"] == "done":
            return {"ok": True, "already_done": True}

        req_status = str(body.get("status") or "in_progress").strip()
        new_status = "uploading" if req_status == "uploading" else "in_progress"

        if "eta_sec" in body:
            eta_val = float(body["eta_sec"]) if body["eta_sec"] is not None else None
        else:
            eta_val = row["eta_sec"]

        health_val = row["health_json"]
        if isinstance(body.get("health"), dict):
            health_val = json.dumps(body["health"], ensure_ascii=False)

        conn.execute(
            """
            UPDATE shards
            SET status=?,
                worker_id=?,
                worker_version=?,
                gpu_info=?,
                tokens_done=?,
                tok_per_sec=?,
                avg_k=?,
                progress_pct=?,
                eta_sec=?,
                health_json=?,
                updated_at=?,
                lease_until=?
            WHERE dataset=? AND shard_name=?
            """,
            (
                new_status,
                worker_id or row["worker_id"],
                str(body["worker_version"]) if "worker_version" in body else row["worker_version"],
                str(body["gpu_info"]) if "gpu_info" in body else row["gpu_info"],
                int(body["tokens_done"]) if "tokens_done" in body else row["tokens_done"],
                float(body["tok_per_sec"]) if "tok_per_sec" in body else row["tok_per_sec"],
                float(body["avg_k"]) if "avg_k" in body else row["avg_k"],
                float(body["progress_pct"]) if "progress_pct" in body else row["progress_pct"],
                eta_val,
                health_val,
                now,
                now + LEASE_SECONDS,
                dataset,
                shard_name,
            ),
        )
        conn.commit()
        return {"ok": True, "lease_until": now + LEASE_SECONDS}


def complete_job(body: Dict[str, Any]) -> Dict[str, Any]:
    worker_id = str(body.get("worker_id") or "").strip()
    dataset = str(body.get("dataset") or "").strip()
    shard_name = str(body.get("shard_name") or "").strip()
    now = time.time()

    with _LOCK:
        conn = _get_db()
        row = conn.execute(
            "SELECT worker_id, tokens_done, size_bytes, avg_k, parts_done FROM shards WHERE dataset=? AND shard_name=?",
            (dataset, shard_name),
        ).fetchone()
        if not row:
            return {"ok": False, "error": "Shard not found"}

        tokens_done = int(body["tokens_done"]) if "tokens_done" in body else row["tokens_done"]
        size_bytes = int(body["size_bytes"]) if ("size_bytes" in body and int(body["size_bytes"] or 0) > 0) else row["size_bytes"]
        avg_k = float(body["avg_k"]) if "avg_k" in body else row["avg_k"]
        parts_done = int(body["parts_done"]) if "parts_done" in body else max(int(row["parts_done"] or 0), 1)

        conn.execute(
            """
            UPDATE shards
            SET status='done',
                worker_id=?,
                tokens_done=?,
                size_bytes=?,
                avg_k=?,
                parts_done=?,
                tok_per_sec=0.0,
                progress_pct=100.0,
                eta_sec=NULL,
                lease_until=NULL,
                updated_at=?,
                completed_at=?
            WHERE dataset=? AND shard_name=?
            """,
            (worker_id or row["worker_id"], tokens_done, size_bytes, avg_k, parts_done, now, now, dataset, shard_name),
        )
        conn.commit()
        log(
            f"[Done]  {worker_id} finished {dataset}/{shard_name} "
            f"({parts_done} part(s), {tokens_done:,} toks, {size_bytes / (1024**3):.2f} GB)"
        )
        return {"ok": True}


def reset_shard(body: Dict[str, Any]) -> Dict[str, Any]:
    dataset = str(body.get("dataset") or "").strip()
    shard_name = str(body.get("shard_name") or "").strip()
    now = time.time()

    with _LOCK:
        conn = _get_db()
        cur = conn.execute(
            """
            UPDATE shards
            SET status='pending', worker_id=NULL, lease_until=NULL,
                tok_per_sec=0.0, progress_pct=0.0, eta_sec=NULL,
                parts_done=0, size_bytes=0, updated_at=?
            WHERE dataset=? AND shard_name=?
            """,
            (now, dataset, shard_name),
        )
        conn.commit()
        if cur.rowcount == 0:
            return {"ok": False, "error": "Shard not found"}
        log(f"[Reset] {dataset}/{shard_name} -> pending")
        return {"ok": True}


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Distillation Job Monitor</title>
<style>
  body { background:#121418; color:#dcdfe4; font-family:"Segoe UI",sans-serif; margin:0; padding:20px; }
  .header { display:flex; align-items:center; justify-content:space-between; margin-bottom:16px; }
  h1 { margin:0; font-size:22px; color:#e6e9ef; }
  h2 { margin:24px 0 10px 0; font-size:16px; color:#abb2bf; }
  .server-pill { display:inline-flex; align-items:center; gap:8px; padding:5px 12px; border-radius:20px; font-family:"Cascadia Code",Consolas,monospace; font-size:12px; font-weight:bold; background:#1b1f27; border:1px solid #2e3440; }
  .dot { width:9px; height:9px; border-radius:50%; display:inline-block; }
  .dot-ok { background:#98c379; box-shadow:0 0 6px #98c379; }
  .dot-warn { background:#e5c07b; box-shadow:0 0 6px #e5c07b; }
  .dot-err { background:#e06c75; box-shadow:0 0 6px #e06c75; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(280px, 1fr)); gap:14px; }
  .card { background:#1b1f27; border:1px solid #2e3440; border-radius:8px; padding:14px; }
  .card-title { font-weight:bold; font-size:15px; margin-bottom:6px; color:#61afef; }
  .bar-bg { background:#101216; height:10px; border-radius:5px; overflow:hidden; margin:8px 0; }
  .bar-fill { background:#98c379; height:100%; transition:width 0.3s; }
  .prog-wrap { display:flex; align-items:center; gap:8px; min-width:130px; }
  .mini-bar-bg { flex:1; background:#101216; height:8px; border-radius:4px; overflow:hidden; }
  .mini-bar-fill { background:#61afef; height:100%; transition:width 0.3s; }
  .mini-bar-fill.done { background:#98c379; }
  .mini-bar-fill.uploading { background:#c678dd; }
  .meta { font-family:"Cascadia Code",Consolas,monospace; font-size:12px; color:#abb2bf; line-height:1.6; }
  table { width:100%; border-collapse:collapse; background:#1b1f27; border:1px solid #2e3440; font-family:"Cascadia Code",Consolas,monospace; font-size:12px; }
  th, td { padding:7px 10px; border-bottom:1px solid #262b34; text-align:left; }
  th { background:#21252d; color:#abb2bf; }
  .badge { padding:2px 7px; border-radius:4px; font-weight:bold; font-size:11px; }
  .pending { background:#2c313c; color:#abb2bf; }
  .in_progress { background:#2b5b84; color:#ffffff; }
  .uploading { background:#5c3a75; color:#e5c6ff; }
  .done { background:#1f4d2e; color:#98c379; }
  .pill { display:inline-block; padding:2px 6px; border-radius:999px; font-size:11px; font-weight:bold; margin-right:4px; }
  .pill-ok { background:#1f4d2e; color:#98c379; }
  .pill-warn { background:#47351b; color:#e5c07b; }
  .pill-crit { background:#5c2020; color:#e06c75; }
  .worker-row { cursor:pointer; }
  .worker-row:hover { background:#242933; }
  select, button { background:#242830; color:#e6e9ef; border:1px solid #3a404d; border-radius:4px; padding:4px 10px; cursor:pointer; }
  button:hover { background:#303642; }
  .toolbar { display:flex; gap:10px; align-items:center; margin-bottom:10px; }
  #health-modal { display:none; position:fixed; inset:0; background:rgba(0,0,0,0.68); z-index:999; align-items:center; justify-content:center; }
  #health-modal.open { display:flex; }
  .health-card { background:#1b1f27; border:1px solid #3a404d; border-radius:10px; width:min(660px, 92vw); max-height:85vh; overflow:auto; padding:18px 20px; }
  .hbar-bg { background:#101216; border-radius:5px; height:8px; overflow:hidden; margin:4px 0 10px; }
  .hbar-fill { height:100%; border-radius:5px; }
  .err-log { background:#101216; border:1px solid #2e3440; border-radius:6px; padding:10px; max-height:240px; overflow:auto; font-family:"Cascadia Code",Consolas,monospace; font-size:12px; line-height:1.5; }
</style>
</head>
<body>
  <div class="header">
    <h1>Qwen3-8B Distillation Job Monitor</h1>
    <div id="server-pill" class="server-pill"><span class="dot dot-warn"></span><span>Connecting...</span></div>
  </div>
  <div id="summary" class="grid"></div>

  <h2>Active Workers <span style="font-size:12px;font-weight:normal;color:#7f848e;">(click any row for memory, disk &amp; error log)</span></h2>
  <table>
    <thead><tr><th>Worker</th><th>Version</th><th>GPU</th><th>Dataset / Shard</th><th>Progress</th><th>ETA</th><th>Tokens</th><th>Speed</th><th>Avg K</th><th>Health</th><th>Last Ping</th><th>State</th></tr></thead>
    <tbody id="workers-body"><tr><td colspan="12">No active workers</td></tr></tbody>
  </table>

  <h2>Shards</h2>
  <div class="toolbar">
    <label>Dataset: <select id="ds-filter" onchange="renderShards()"></select></label>
    <label>Status:
      <select id="status-filter" onchange="renderShards()">
        <option value="all">All</option>
        <option value="in_progress">In Progress</option>
        <option value="uploading">Uploading</option>
        <option value="pending">Pending</option>
        <option value="done">Done</option>
      </select>
    </label>
    <span id="last-upd" class="meta"></span>
  </div>
  <table>
    <thead><tr><th>Shard</th><th>Status</th><th>Progress</th><th>Worker</th><th>Parts</th><th>Tokens</th><th>Speed</th><th>Avg K</th><th>Size</th><th>Action</th></tr></thead>
    <tbody id="shards-body"></tbody>
  </table>

  <div id="health-modal" onclick="if(event.target===this) closeHealthModal()">
    <div class="health-card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
        <h3 id="hm-title" style="margin:0;color:#61afef;">Worker Health</h3>
        <button onclick="closeHealthModal()">✕</button>
      </div>
      <div id="hm-body"></div>
    </div>
  </div>

<script>
let LAST_DATA = null;
let LAST_OK_TS = 0;
const WORKER_MAP = {};

function escHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}
function fmtNum(n) { return (n || 0).toLocaleString(); }
function fmtBytes(b) { return b ? (b / (1024**3)).toFixed(2) + " GB" : "-"; }
function fmtEta(sec) {
  if (sec === null || sec === undefined || sec < 0) return "--";
  const s = Math.floor(sec);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m`;
  return `${m}m ${String(r).padStart(2, "0")}s`;
}
function fmtProg(pct, status) {
  const p = Math.max(0, Math.min(100, status === "done" ? 100 : (pct || 0)));
  const cls = status === "done" ? "mini-bar-fill done" : (status === "uploading" ? "mini-bar-fill uploading" : "mini-bar-fill");
  return `<div class="prog-wrap">
    <div class="mini-bar-bg"><div class="${cls}" style="width:${p.toFixed(1)}%"></div></div>
    <span>${p.toFixed(1)}%</span>
  </div>`;
}
function fmtPing(sec) {
  const dot = sec < 60 ? "dot-ok" : (sec < 180 ? "dot-warn" : "dot-err");
  const txt = sec < 60 ? `${sec}s ago` : `${Math.floor(sec/60)}m ${sec%60}s ago`;
  return `<span class="dot ${dot}" style="margin-right:6px;"></span>${txt}`;
}
function renderHealthPills(w) {
  WORKER_MAP[w.worker_id] = w;
  const h = w.health;
  if (!h) return '<span style="color:#7f848e">-</span>';
  const pills = [];
  if (h.disks && h.disks.length) {
    const minDisk = h.disks.reduce((a, b) => (a.free_gb < b.free_gb ? a : b));
    const cls = minDisk.free_gb < 15 ? "pill-crit" : (minDisk.free_gb < 30 ? "pill-warn" : "pill-ok");
    pills.push(`<span class="pill ${cls}">${escHtml(minDisk.label)} ${minDisk.free_gb}G</span>`);
  }
  if (h.ram) {
    const cls = h.ram.used_pct > 92 ? "pill-crit" : (h.ram.used_pct > 85 ? "pill-warn" : "pill-ok");
    pills.push(`<span class="pill ${cls}">RAM ${h.ram.used_pct}%</span>`);
  }
  if (h.errors && h.errors.length) {
    pills.push(`<span class="pill pill-warn">${h.errors.length} err</span>`);
  }
  return pills.join("");
}
function openHealthModal(workerId) {
  const w = WORKER_MAP[workerId];
  const h = w && w.health;
  document.getElementById("hm-title").textContent = `${workerId} — ${w?.gpu_info || ""}`;
  if (!h) {
    document.getElementById("hm-body").innerHTML = '<p class="meta">No health telemetry received yet (requires distil.py v1.1.0+).</p>';
    document.getElementById("health-modal").classList.add("open");
    return;
  }
  const barCol = (pct, warn=85, crit=92) => pct >= crit ? "#e06c75" : (pct >= warn ? "#e5c07b" : "#98c379");
  let html = "";
  if (h.ram) {
    const swapTxt = h.ram.swap_total_gb > 0 ? ` (Swap ${h.ram.swap_used_gb}/${h.ram.swap_total_gb} GB)` : "";
    html += `<div class="meta"><strong>System RAM:</strong> ${h.ram.used_gb} / ${h.ram.total_gb} GB (${h.ram.used_pct}%)${swapTxt}</div>
      <div class="hbar-bg"><div class="hbar-fill" style="width:${h.ram.used_pct}%;background:${barCol(h.ram.used_pct)}"></div></div>`;
  }
  if (h.vram) {
    html += `<div class="meta"><strong>GPU VRAM:</strong> ${h.vram.used_gb} / ${h.vram.total_gb} GB (${h.vram.used_pct}%)</div>
      <div class="hbar-bg"><div class="hbar-fill" style="width:${h.vram.used_pct}%;background:${barCol(h.vram.used_pct, 90, 97)}"></div></div>`;
  }
  if (h.disks && h.disks.length) {
    html += `<div class="meta" style="margin-top:10px;"><strong>Disks</strong></div>`;
    for (const d of h.disks) {
      const col = d.free_gb < 15 ? "#e06c75" : (d.free_gb < 30 ? "#e5c07b" : "#98c379");
      html += `<div class="meta">${escHtml(d.label)} (${escHtml(d.path)}) — <strong>${d.free_gb} GB free</strong> / ${d.total_gb} GB (${d.used_pct}%)</div>
        <div class="hbar-bg"><div class="hbar-fill" style="width:${d.used_pct}%;background:${col}"></div></div>`;
    }
  }
  const errs = (h.errors || []).slice().reverse();
  html += `<div class="meta" style="margin-top:12px;margin-bottom:6px;"><strong>Recent Warnings &amp; Errors (${errs.length})</strong></div>`;
  html += errs.length
    ? `<div class="err-log">${errs.map(e => `<div><span style="color:#7f848e;">[${escHtml(e.ts)}]</span> ${escHtml(e.msg)}</div>`).join("")}</div>`
    : `<div class="err-log" style="color:#98c379;">No warnings or errors logged.</div>`;
  document.getElementById("hm-body").innerHTML = html;
  document.getElementById("health-modal").classList.add("open");
}
function closeHealthModal() { document.getElementById("health-modal").classList.remove("open"); }

async function requeue(ds, shard) {
  if (!confirm(`Reset ${ds}/${shard} back to pending?`)) return;
  await fetch("/api/distil/reset", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({dataset: ds, shard_name: shard})
  });
  refresh();
}

function renderShards() {
  if (!LAST_DATA) return;
  const dsName = document.getElementById("ds-filter").value;
  const stFilter = document.getElementById("status-filter").value;
  const ds = LAST_DATA.datasets[dsName];
  const tbody = document.getElementById("shards-body");
  if (!ds) { tbody.innerHTML = ""; return; }

  const rows = [];
  for (const [name, s] of Object.entries(ds.shards)) {
    if (stFilter !== "all" && s.status !== stFilter) continue;
    rows.push(`<tr>
      <td>${name}</td>
      <td><span class="badge ${s.status}">${s.status}</span></td>
      <td>${fmtProg(s.progress_pct, s.status)}</td>
      <td>${s.worker_id || "-"}</td>
      <td>${s.parts_done || 0}</td>
      <td>${fmtNum(s.tokens_done)}</td>
      <td>${s.tok_per_sec ? fmtNum(Math.round(s.tok_per_sec)) + " tok/s" : "-"}</td>
      <td>${s.avg_k ? s.avg_k.toFixed(1) : "-"}</td>
      <td>${fmtBytes(s.size_bytes)}</td>
      <td>${s.status !== "pending" ? `<button onclick="requeue('${dsName}','${name}')">Requeue</button>` : ""}</td>
    </tr>`);
  }
  tbody.innerHTML = rows.join("") || '<tr><td colspan="10">No matching shards</td></tr>';
}

async function refresh() {
  const pill = document.getElementById("server-pill");
  try {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 4000);
    const res = await fetch("/api/distil/status", { signal: ctrl.signal });
    clearTimeout(timer);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    LAST_DATA = data;
    LAST_OK_TS = Date.now();

    pill.innerHTML = `<span class="dot dot-ok"></span><span>Server Alive &bull; ${new Date().toLocaleTimeString()}</span>`;

    const sumEl = document.getElementById("summary");
    sumEl.innerHTML = Object.entries(data.summary).map(([name, s]) => {
      const pct = s.total ? ((s.done / s.total) * 100).toFixed(1) : "0.0";
      return `<div class="card">
        <div class="card-title">${name} (${s.done}/${s.total} — ${pct}%)</div>
        <div class="bar-bg"><div class="bar-fill" style="width:${pct}%"></div></div>
        <div class="meta">
          In Progress: ${s.in_progress} | Pending: ${s.pending}<br>
          Tokens: ${fmtNum(s.tokens_done)} | Size: ${s.size_gb} GB<br>
          Live Speed: ${fmtNum(Math.round(s.live_tok_per_sec))} tok/s | Win: ${s.seq_len}/${s.stride}
        </div>
      </div>`;
    }).join("");

    const dsSel = document.getElementById("ds-filter");
    if (dsSel.options.length === 0) {
      for (const name of Object.keys(data.datasets)) {
        const opt = document.createElement("option");
        opt.value = name; opt.textContent = name;
        if (name === "danish_dynaword") opt.selected = true;
        dsSel.appendChild(opt);
      }
    }

    const wBody = document.getElementById("workers-body");
    if (data.active_workers.length === 0) {
      wBody.innerHTML = '<tr><td colspan="12">No active workers</td></tr>';
    } else {
      wBody.innerHTML = data.active_workers.map(w => `<tr class="worker-row" onclick="openHealthModal('${escHtml(w.worker_id)}')">
        <td>${escHtml(w.worker_id)}</td>
        <td>${escHtml(w.worker_version)}</td>
        <td>${escHtml(w.gpu_info || "-")}</td>
        <td>${escHtml(w.dataset)}/${escHtml(w.shard_name)}</td>
        <td>${fmtProg(w.progress_pct, w.state === "uploading" ? "uploading" : "in_progress")}</td>
        <td>${fmtEta(w.eta_sec)}</td>
        <td>${fmtNum(w.tokens_done)}</td>
        <td>${w.tok_per_sec ? fmtNum(Math.round(w.tok_per_sec)) + " tok/s" : "-"}</td>
        <td>${w.avg_k ? w.avg_k.toFixed(1) : "-"}</td>
        <td>${renderHealthPills(w)}</td>
        <td>${fmtPing(w.last_ping_sec)}</td>
        <td><span class="badge ${w.state === "uploading" ? "uploading" : "in_progress"}">${w.state}</span></td>
      </tr>`).join("");
    }

    renderShards();
    document.getElementById("last-upd").textContent = "Updated: " + new Date().toLocaleTimeString();
  } catch (e) {
    const ago = LAST_OK_TS ? Math.floor((Date.now() - LAST_OK_TS) / 1000) : null;
    pill.innerHTML = `<span class="dot dot-err"></span><span>Server Offline${ago !== null ? ` (${ago}s)` : ""}</span>`;
  }
}

refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>
"""


class DistilHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        if args and isinstance(args[0], str):
            if "/api/distil/status" in args[0] or "/api/distil/heartbeat" in args[0]:
                return
        super().log_message(format, *args)

    def _send_cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Distil-Key")

    def _send_json(self, code: int, data: Any) -> None:
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(code)
            self._send_cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except _DISCONNECT_ERRORS:
            pass

    def _check_key(self) -> bool:
        if not _ACTIVE_API_KEY:
            return True
        return self.headers.get("X-Distil-Key", "").strip() == _ACTIVE_API_KEY

    def do_OPTIONS(self) -> None:
        try:
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()
        except _DISCONNECT_ERRORS:
            pass

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path in ("/", "/distil"):
            content = DASHBOARD_HTML.encode("utf-8")
            try:
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            except _DISCONNECT_ERRORS:
                pass
            return

        if path == "/api/distil/status":
            self._send_json(200, get_status())
            return

        if path == "/api/distil/input":
            if not self._check_key():
                self._send_json(401, {"error": "Invalid X-Distil-Key"})
                return
            dataset = query.get("dataset", [""])[0].strip()
            shard = os.path.basename(query.get("shard", [""])[0].strip())
            cfg = DATASETS_CONFIG.get(dataset)
            if not cfg or not shard.endswith(".parquet"):
                self._send_json(400, {"error": "Invalid dataset or shard"})
                return

            fpath = os.path.join(cfg["input_dir"], shard)
            if not os.path.isfile(fpath):
                self._send_json(404, {"error": f"Input shard not found: {fpath}"})
                return

            fsize = os.path.getsize(fpath)
            log(f"[Download] Serving {dataset}/{shard} ({fsize / (1024**2):.1f} MB)")
            try:
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(fsize))
                self.end_headers()
                with open(fpath, "rb") as f:
                    while True:
                        chunk = f.read(STREAM_CHUNK_BYTES)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
            except _DISCONNECT_ERRORS:
                pass
            return

        if path == "/health":
            self._send_json(200, {"status": "ok"})
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path

        if not self._check_key():
            self._send_json(401, {"error": "Invalid X-Distil-Key"})
            return

        length = int(self.headers.get("Content-Length", 0))
        try:
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))
        except _DISCONNECT_ERRORS:
            return
        except Exception as e:
            self._send_json(400, {"error": f"Invalid JSON: {e}"})
            return

        if path == "/api/distil/claim":
            self._send_json(200, claim_job(body))
        elif path == "/api/distil/heartbeat":
            self._send_json(200, heartbeat_job(body))
        elif path == "/api/distil/complete":
            self._send_json(200, complete_job(body))
        elif path == "/api/distil/reset":
            self._send_json(200, reset_shard(body))
        else:
            self._send_json(404, {"error": "Unknown endpoint"})

    def do_PUT(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path not in ("/api/distil/upload", "/api/distil/upload_part"):
            self._send_json(404, {"error": "Unknown endpoint"})
            return
        if not self._check_key():
            self._send_json(401, {"error": "Invalid X-Distil-Key"})
            return

        dataset = query.get("dataset", [""])[0].strip()
        shard = os.path.basename(query.get("shard", [""])[0].strip())
        worker_id = query.get("worker_id", ["unknown"])[0].strip()

        cfg = DATASETS_CONFIG.get(dataset)
        if not cfg or not shard.endswith(".parquet"):
            self._send_json(400, {"error": "Invalid dataset or shard"})
            return

        content_length = int(self.headers.get("Content-Length", 0))
        if content_length <= 0:
            self._send_json(400, {"error": "Missing or zero Content-Length"})
            return

        out_dir = cfg["output_dir"]
        os.makedirs(out_dir, exist_ok=True)
        base_name = os.path.splitext(shard)[0]

        is_part = (path == "/api/distil/upload_part")
        if is_part:
            part_idx = int(query.get("part_idx", ["0"])[0] or 0)
            final_path = os.path.join(out_dir, f"{base_name}_part{part_idx:04d}_p99_k{MAX_K}.parquet")
        else:
            final_path = os.path.join(out_dir, f"{base_name}_p99_k{MAX_K}.parquet")

        tmp_path = final_path + f".{worker_id}.tmp"
        log(
            f"[Upload Start] {worker_id} -> {dataset}/{os.path.basename(final_path)} "
            f"({content_length / (1024**3):.2f} GB)"
        )

        received = 0
        t0 = time.perf_counter()
        try:
            with open(tmp_path, "wb") as out_f:
                remaining = content_length
                while remaining > 0:
                    chunk = self.rfile.read(min(STREAM_CHUNK_BYTES, remaining))
                    if not chunk:
                        break
                    out_f.write(chunk)
                    received += len(chunk)
                    remaining -= len(chunk)

            if received != content_length:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                self._send_json(400, {"error": f"Incomplete upload: {received}/{content_length} bytes"})
                return

            for attempt in range(10):
                try:
                    os.replace(tmp_path, final_path)
                    break
                except PermissionError:
                    if attempt == 9:
                        raise
                    time.sleep(0.1 * (attempt + 1))

            dt = max(time.perf_counter() - t0, 1e-6)
            mbps = (received / (1024 ** 2)) / dt
            log(
                f"[Upload Done]  {worker_id} -> {final_path} "
                f"({received / (1024**3):.2f} GB @ {mbps:.1f} MB/s)"
            )

            if is_part:
                now = time.time()
                with _LOCK:
                    conn = _get_db()
                    conn.execute(
                        """
                        UPDATE shards
                        SET parts_done = MAX(parts_done, ?),
                            size_bytes = size_bytes + ?,
                            updated_at = ?,
                            lease_until = ?
                        WHERE dataset=? AND shard_name=?
                        """,
                        (part_idx + 1, received, now, now + LEASE_SECONDS, dataset, shard),
                    )
                    conn.commit()
            else:
                tokens_done = int(query.get("tokens_done", ["0"])[0] or 0)
                avg_k = float(query.get("avg_k", ["0"])[0] or 0.0)
                complete_job({
                    "worker_id": worker_id,
                    "dataset": dataset,
                    "shard_name": shard,
                    "tokens_done": tokens_done,
                    "size_bytes": received,
                    "avg_k": avg_k,
                })

            self._send_json(200, {"ok": True, "path": final_path, "size_bytes": received})
        except _DISCONNECT_ERRORS as e:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            log(f"[Upload Disconnected] {worker_id} {dataset}/{shard}: {e}")
        except Exception as e:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            log(f"[Upload Error] {worker_id} {dataset}/{shard}: {e}")
            self._send_json(500, {"error": str(e)})


class PooledHTTPSServer(HTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address,
        RequestHandlerClass,
        ssl_context: ssl.SSLContext,
        max_workers: int = MAX_WORKERS,
    ):
        self.ssl_context = ssl_context
        self._pool = ThreadPoolExecutor(max_workers=max_workers)
        super().__init__(server_address, RequestHandlerClass)

    def process_request(self, request, client_address):
        self._pool.submit(self._handle_connection, request, client_address)

    def _handle_connection(self, request, client_address):
        ssl_sock = None
        try:
            request.settimeout(5.0)
            ssl_sock = self.ssl_context.wrap_socket(request, server_side=True)
            ssl_sock.settimeout(120.0)
            self.finish_request(ssl_sock, client_address)
        except (ssl.SSLError, TimeoutError, ConnectionError, OSError):
            pass
        except Exception:
            self.handle_error(ssl_sock or request, client_address)
        finally:
            for s in (ssl_sock, request):
                if s is not None:
                    try:
                        s.close()
                    except Exception:
                        pass

    def server_close(self):
        self._pool.shutdown(wait=False)
        super().server_close()


def main() -> None:
    global _ACTIVE_API_KEY
    _disable_windows_quickedit()

    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Standalone HTTPS Distillation Job & Data Server")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--cert", default=str(script_dir / DEFAULT_CERT))
    parser.add_argument("--key", default=str(script_dir / DEFAULT_KEY))
    parser.add_argument("--api-key", default=DISTIL_API_KEY, help="Optional X-Distil-Key shared secret")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help="Thread pool size")
    args = parser.parse_args()

    _ACTIVE_API_KEY = args.api_key

    if not os.path.isfile(args.cert) or not os.path.isfile(args.key):
        print(f"Error: SSL cert/key not found:\n  cert: {args.cert}\n  key : {args.key}", file=sys.stderr)
        sys.exit(1)

    with _LOCK:
        _init_db()
    _sync_existing_outputs()

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certfile=args.cert, keyfile=args.key)

    server = PooledHTTPSServer(
        (args.host, args.port),
        DistilHandler,
        context,
        max_workers=args.workers,
    )

    log(f"Distillation HTTPS Server : https://{args.host}:{args.port}/")
    log(f"SQLite DB                 : {DB_FILE}")
    log(f"SSL cert                  : {args.cert}")
    log(f"Worker thread pool        : {args.workers}")
    log(f"API key protection        : {'ENABLED' if _ACTIVE_API_KEY else 'disabled'}")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log("Shutting down.")
        server.server_close()
        if _DB_CONN is not None:
            _DB_CONN.close()


if __name__ == "__main__":
    main()
