from __future__ import annotations

import json
import os
import sqlite3
import ssl
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

import pyarrow.parquet as pq

# ==============================================================================
# CONFIGURATION
# ==============================================================================
HOST = "0.0.0.0"
PORT = 9012
USE_HTTPS = True
CERT_FILE = r"C:\certs\server.crt"
KEY_FILE = r"C:\certs\server.key"

DB_PATH = Path(__file__).resolve().parent / "distil_jobs.db"
LEASE_TIMEOUT_SEC = 1800  # 30 min without heartbeat -> reclaim shard

# Processed in order: workers move to climbmix automatically when danish_dynaword finishes
DATASETS: List[Dict[str, str]] = [
    {
        "name": "danish_dynaword",
        "input_dir": r"C:\LLMDatasets\danish_dynaword_clean",
        "output_dir": r"E:\LLMDatasets\qwen_distil\raw_qwen_p99_k64\danish_dynaword",
    },
    {
        "name": "climbmix",
        "input_dir": r"C:\LLMDatasets\climbmix_clean",
        "output_dir": r"E:\LLMDatasets\qwen_distil\raw_qwen_p99_k64\climbmix",
    },
]
# ==============================================================================

DATASET_MAP: Dict[str, Dict[str, str]] = {d["name"]: d for d in DATASETS}
DATASET_ORDER: Dict[str, int] = {d["name"]: i for i, d in enumerate(DATASETS)}
DB_LOCK = threading.Lock()


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def init_db() -> None:
    with DB_LOCK:
        conn = get_conn()
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS shards (
                    dataset TEXT NOT NULL,
                    shard_name TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    worker_id TEXT,
                    progress REAL DEFAULT 0.0,
                    num_tokens INTEGER DEFAULT 0,
                    num_parts INTEGER DEFAULT 0,
                    updated_at REAL DEFAULT 0.0,
                    PRIMARY KEY (dataset, shard_name)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workers (
                    worker_id TEXT PRIMARY KEY,
                    gpu_info TEXT,
                    version TEXT,
                    dataset TEXT,
                    shard_name TEXT,
                    stage TEXT,
                    progress REAL DEFAULT 0.0,
                    tok_per_sec REAL DEFAULT 0.0,
                    eta_sec REAL,
                    last_seen REAL DEFAULT 0.0,
                    health_json TEXT
                )
                """
            )
            for stmt in (
                "ALTER TABLE workers ADD COLUMN health_json TEXT",
                "ALTER TABLE shards ADD COLUMN num_parts INTEGER DEFAULT 0",
            ):
                try:
                    conn.execute(stmt)
                except sqlite3.OperationalError:
                    pass
        conn.close()


def _count_parquet_tokens(path: Path) -> int:
    try:
        tbl = pq.read_table(path, columns=["num_tokens"])
        return int(sum(tbl["num_tokens"].to_pylist()))
    except Exception:
        return 0


def sync_datasets_and_outputs() -> None:
    with DB_LOCK:
        conn = get_conn()
        with conn:
            for ds in DATASETS:
                name = ds["name"]
                in_dir = Path(ds["input_dir"])
                out_dir = Path(ds["output_dir"])
                out_dir.mkdir(parents=True, exist_ok=True)
                if not in_dir.is_dir():
                    log(f"[Warn] Input dir missing for {name}: {in_dir}")
                    continue

                for p in sorted(in_dir.glob("*.parquet")):
                    conn.execute(
                        "INSERT OR IGNORE INTO shards (dataset, shard_name, status) VALUES (?, ?, 'pending')",
                        (name, p.name),
                    )

                # Sync legacy single-file outputs already on disk (e.g. 0009_p99_k64.parquet)
                rows = conn.execute(
                    "SELECT shard_name, status FROM shards WHERE dataset=? AND status!='done'",
                    (name,),
                ).fetchall()
                for r in rows:
                    stem = Path(r["shard_name"]).stem
                    legacy_out = out_dir / f"{stem}_p99_k64.parquet"
                    if legacy_out.is_file():
                        toks = _count_parquet_tokens(legacy_out)
                        conn.execute(
                            "UPDATE shards SET status='done', progress=100.0, num_tokens=?, num_parts=1, updated_at=? "
                            "WHERE dataset=? AND shard_name=?",
                            (toks, time.time(), name, r["shard_name"]),
                        )
                        log(f"[Startup Sync] {name}/{r['shard_name']} already on disk -> done ({toks:,} tokens)")
        conn.close()


def reclaim_stale_leases(conn: sqlite3.Connection) -> None:
    cutoff = time.time() - LEASE_TIMEOUT_SEC
    stale = conn.execute(
        "SELECT dataset, shard_name, worker_id FROM shards "
        "WHERE status IN ('in_progress', 'uploading') AND updated_at < ?",
        (cutoff,),
    ).fetchall()
    for r in stale:
        conn.execute(
            "UPDATE shards SET status='pending', worker_id=NULL, updated_at=? WHERE dataset=? AND shard_name=?",
            (time.time(), r["dataset"], r["shard_name"]),
        )
        log(f"[Lease Expired] Requeued {r['dataset']}/{r['shard_name']} (was {r['worker_id']})")


DASHBOARD_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<title>Qwen3-8B Distillation Monitor</title>
<style>
  body { background:#0b1020; color:#e5e7eb; font-family:system-ui,sans-serif; margin:20px; }
  h1,h2 { margin:14px 0 8px; }
  table { border-collapse:collapse; width:100%; margin-bottom:20px; font-size:13px; }
  th,td { border-bottom:1px solid #1f2937; padding:7px 10px; text-align:left; }
  th { color:#9ca3af; font-weight:600; }
  .pill { display:inline-block; padding:2px 7px; border-radius:999px; font-size:11px; font-weight:600; margin-right:4px; }
  .pill-ok   { background:#143627; color:#6ee7b7; }
  .pill-warn { background:#452c0c; color:#fcd34d; }
  .pill-crit { background:#4c141c; color:#fca5a5; }
  .worker-row { cursor:pointer; }
  .worker-row:hover { background:rgba(255,255,255,0.04); }
  button { background:#1f2937; color:#e5e7eb; border:1px solid #374151; border-radius:5px; padding:3px 8px; cursor:pointer; }
  button:hover { background:#374151; }
  #health-modal {
    display:none; position:fixed; inset:0; background:rgba(0,0,0,0.65);
    z-index:999; align-items:center; justify-content:center;
  }
  #health-modal.open { display:flex; }
  .health-card {
    background:#111827; border:1px solid #374151; border-radius:10px;
    width:min(640px, 92vw); max-height:85vh; overflow:auto; padding:18px 20px;
  }
  .hbar-bg { background:#1f2937; border-radius:6px; height:8px; overflow:hidden; margin:4px 0 10px; }
  .hbar-fill { height:100%; border-radius:6px; }
  .err-log {
    background:#0b1020; border:1px solid #1f2937; border-radius:6px;
    padding:10px; max-height:220px; overflow:auto; font-family:monospace; font-size:12px;
  }
</style>
</head>
<body>
<h1>Qwen3-8B Distillation Monitor</h1>
<div id="datasets"></div>
<h2>Workers (click row for health)</h2>
<table>
  <thead><tr><th>Worker</th><th>GPU</th><th>Shard</th><th>Stage</th><th>Progress</th><th>Tok/s</th><th>Health</th><th>Seen</th></tr></thead>
  <tbody id="workers"></tbody>
</table>
<h2>Shards</h2>
<div style="margin-bottom:8px;">
  Dataset: <select id="ds-filter" onchange="refresh()"></select>
</div>
<table>
  <thead><tr><th>Shard</th><th>Status</th><th>Worker</th><th>Progress</th><th>Parts</th><th>Tokens</th><th>Action</th></tr></thead>
  <tbody id="shards"></tbody>
</table>

<div id="health-modal" onclick="if(event.target===this) closeHealthModal()">
  <div class="health-card">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
      <h3 id="hm-title" style="margin:0;">Worker Health</h3>
      <button onclick="closeHealthModal()">✕</button>
    </div>
    <div id="hm-body"></div>
  </div>
</div>

<script>
const _workerHealthMap = {};
let _initFilter = false;

function escHtml(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function renderHealthPills(w) {
  _workerHealthMap[w.worker_id] = w;
  const h = w.health;
  if (!h) return '<span style="color:#6b7280">—</span>';
  const pills = [];
  if (h.disks && h.disks.length) {
    const minDisk = h.disks.reduce((a, b) => (a.free_gb < b.free_gb ? a : b));
    const cls = minDisk.free_gb < 15 ? 'pill-crit' : (minDisk.free_gb < 30 ? 'pill-warn' : 'pill-ok');
    pills.push(`<span class="pill ${cls}">${escHtml(minDisk.label)} ${minDisk.free_gb}G free</span>`);
  }
  if (h.ram) {
    const cls = h.ram.used_pct > 92 ? 'pill-crit' : (h.ram.used_pct > 85 ? 'pill-warn' : 'pill-ok');
    pills.push(`<span class="pill ${cls}">RAM ${h.ram.used_pct}%</span>`);
  }
  if (h.errors && h.errors.length) {
    pills.push(`<span class="pill pill-warn">${h.errors.length} err</span>`);
  }
  return pills.join('');
}

function openHealthModal(workerId) {
  const w = _workerHealthMap[workerId];
  const h = w && w.health;
  document.getElementById('hm-title').textContent = `${workerId} — ${w?.gpu_info || ''}`;
  if (!h) {
    document.getElementById('hm-body').innerHTML = '<p style="color:#9ca3af;">No health telemetry yet.</p>';
    document.getElementById('health-modal').classList.add('open');
    return;
  }
  const barColor = (pct, warn=85, crit=92) => pct >= crit ? '#ef4444' : (pct >= warn ? '#f59e0b' : '#10b981');
  let html = '';
  if (h.ram) {
    const swapTxt = h.ram.swap_total_gb > 0 ? ` (Swap ${h.ram.swap_used_gb}/${h.ram.swap_total_gb} GB)` : '';
    html += `<div><strong>System RAM:</strong> ${h.ram.used_gb} / ${h.ram.total_gb} GB (${h.ram.used_pct}%)${swapTxt}</div>
      <div class="hbar-bg"><div class="hbar-fill" style="width:${h.ram.used_pct}%;background:${barColor(h.ram.used_pct)}"></div></div>`;
  }
  if (h.vram) {
    html += `<div><strong>GPU VRAM:</strong> ${h.vram.used_gb} / ${h.vram.total_gb} GB (${h.vram.used_pct}%)</div>
      <div class="hbar-bg"><div class="hbar-fill" style="width:${h.vram.used_pct}%;background:${barColor(h.vram.used_pct, 90, 97)}"></div></div>`;
  }
  if (h.disks && h.disks.length) {
    html += `<div style="margin-top:12px;"><strong>Disks</strong></div>`;
    for (const d of h.disks) {
      const col = d.free_gb < 15 ? '#ef4444' : (d.free_gb < 30 ? '#f59e0b' : '#10b981');
      html += `<div style="font-size:13px;">${escHtml(d.label)} (${escHtml(d.path)}) — <strong>${d.free_gb} GB free</strong> / ${d.total_gb} GB (${d.used_pct}% used)</div>
        <div class="hbar-bg"><div class="hbar-fill" style="width:${d.used_pct}%;background:${col}"></div></div>`;
    }
  }
  const errs = (h.errors || []).slice().reverse();
  html += `<div style="margin-top:14px;margin-bottom:6px;"><strong>Recent Warnings & Errors (${errs.length})</strong></div>`;
  html += errs.length
    ? `<div class="err-log">${errs.map(e => `<div><span style="color:#9ca3af;">[${escHtml(e.ts)}]</span> ${escHtml(e.msg)}</div>`).join('')}</div>`
    : `<div class="err-log" style="color:#6ee7b7;">No warnings or errors logged.</div>`;
  document.getElementById('hm-body').innerHTML = html;
  document.getElementById('health-modal').classList.add('open');
}

function closeHealthModal() { document.getElementById('health-modal').classList.remove('open'); }

async function requeue(ds, shard) {
  await fetch('/api/distil/requeue', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({dataset: ds, shard_name: shard})
  });
  refresh();
}

async function refresh() {
  const res = await fetch('/api/status');
  const data = await res.json();
  const sel = document.getElementById('ds-filter');
  if (!_initFilter) {
    sel.innerHTML = data.datasets.map(d => `<option value="${escHtml(d.name)}">${escHtml(d.name)}</option>`).join('');
    _initFilter = true;
  }
  document.getElementById('datasets').innerHTML = data.datasets.map(d =>
    `<span class="pill pill-ok">${escHtml(d.name)}: ${d.done}/${d.total} done (${d.in_progress} active, ${(d.tokens/1e6).toFixed(1)}M tok)</span>`
  ).join(' ');

  const now = Date.now() / 1000;
  document.getElementById('workers').innerHTML = data.workers.map(w => {
    const age = Math.max(0, Math.round(now - w.last_seen));
    return `<tr class="worker-row" onclick="openHealthModal('${escHtml(w.worker_id)}')">
      <td>${escHtml(w.worker_id)} <span style="color:#6b7280">${escHtml(w.version || '')}</span></td>
      <td>${escHtml(w.gpu_info || '')}</td>
      <td>${escHtml(w.dataset || '')}/${escHtml(w.shard_name || '')}</td>
      <td>${escHtml(w.stage || '')}</td>
      <td>${(w.progress || 0).toFixed(1)}%</td>
      <td>${Math.round(w.tok_per_sec || 0).toLocaleString()}</td>
      <td>${renderHealthPills(w)}</td>
      <td>${age}s ago</td>
    </tr>`;
  }).join('');

  const curDs = sel.value;
  const shards = data.shards.filter(s => s.dataset === curDs);
  document.getElementById('shards').innerHTML = shards.map(s => `<tr>
    <td>${escHtml(s.shard_name)}</td>
    <td>${escHtml(s.status)}</td>
    <td>${escHtml(s.worker_id || '')}</td>
    <td>${(s.progress || 0).toFixed(1)}%</td>
    <td>${s.num_parts || 0}</td>
    <td>${(s.num_tokens || 0).toLocaleString()}</td>
    <td>${s.status !== 'pending' ? `<button onclick="requeue('${escHtml(s.dataset)}','${escHtml(s.shard_name)}')">Requeue</button>` : ''}</td>
  </tr>`).join('');
}

refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>
"""


class DistilHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return  # Keep console clean

    def _send_json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)

        if parsed.path == "/":
            body = DASHBOARD_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/status":
            with DB_LOCK:
                conn = get_conn()
                reclaim_stale_leases(conn)
                conn.commit()
                shard_rows = [dict(r) for r in conn.execute("SELECT * FROM shards ORDER BY dataset, shard_name").fetchall()]
                worker_rows = []
                for r in conn.execute("SELECT * FROM workers ORDER BY last_seen DESC").fetchall():
                    d = dict(r)
                    d["health"] = json.loads(d["health_json"]) if d.get("health_json") else None
                    d.pop("health_json", None)
                    worker_rows.append(d)
                conn.close()

            ds_summary = []
            for ds in DATASETS:
                s = [r for r in shard_rows if r["dataset"] == ds["name"]]
                ds_summary.append({
                    "name": ds["name"],
                    "total": len(s),
                    "done": sum(1 for r in s if r["status"] == "done"),
                    "in_progress": sum(1 for r in s if r["status"] in ("in_progress", "uploading")),
                    "tokens": sum(int(r["num_tokens"] or 0) for r in s),
                })
            self._send_json({"datasets": ds_summary, "workers": worker_rows, "shards": shard_rows})
            return

        if parsed.path == "/api/distil/download":
            ds = qs.get("dataset", [""])[0]
            shard = os.path.basename(qs.get("shard", [""])[0])
            if ds not in DATASET_MAP or not shard:
                self._send_json({"error": "invalid dataset/shard"}, 400)
                return
            src = Path(DATASET_MAP[ds]["input_dir"]) / shard
            if not src.is_file():
                self._send_json({"error": "not found"}, 404)
                return
            size = src.stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            with open(src, "rb") as f:
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
            return

        self._send_json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        data = self._read_json()

        if parsed.path == "/api/distil/claim":
            worker_id = data.get("worker_id", "unknown")
            gpu_info = data.get("gpu_info", "")
            version = data.get("version", "")
            now = time.time()

            with DB_LOCK:
                conn = get_conn()
                with conn:
                    reclaim_stale_leases(conn)
                    # Resume if this worker already holds a shard
                    row = conn.execute(
                        "SELECT dataset, shard_name FROM shards WHERE worker_id=? AND status IN ('in_progress','uploading') LIMIT 1",
                        (worker_id,),
                    ).fetchone()
                    if not row:
                        # Claim next pending shard in DATASETS priority order (danish_dynaword -> climbmix)
                        for ds in DATASETS:
                            row = conn.execute(
                                "SELECT dataset, shard_name FROM shards WHERE dataset=? AND status='pending' ORDER BY shard_name LIMIT 1",
                                (ds["name"],),
                            ).fetchone()
                            if row:
                                break
                    if not row:
                        conn.close()
                        self._send_json({"job": None})
                        return

                    ds_name, shard_name = row["dataset"], row["shard_name"]
                    conn.execute(
                        "UPDATE shards SET status='in_progress', worker_id=?, updated_at=? WHERE dataset=? AND shard_name=?",
                        (worker_id, now, ds_name, shard_name),
                    )
                    conn.execute(
                        """
                        INSERT INTO workers (worker_id, gpu_info, version, dataset, shard_name, stage, progress, last_seen)
                        VALUES (?, ?, ?, ?, ?, 'claimed', 0.0, ?)
                        ON CONFLICT(worker_id) DO UPDATE SET
                            gpu_info=excluded.gpu_info, version=excluded.version,
                            dataset=excluded.dataset, shard_name=excluded.shard_name,
                            stage='claimed', last_seen=excluded.last_seen
                        """,
                        (worker_id, gpu_info, version, ds_name, shard_name, now),
                    )
                conn.close()

            log(f"[Claim] {worker_id} -> {ds_name}/{shard_name}")
            self._send_json({"job": {"dataset": ds_name, "shard_name": shard_name}})
            return

        if parsed.path == "/api/distil/heartbeat":
            worker_id = data.get("worker_id", "unknown")
            ds_name = data.get("dataset", "")
            shard_name = data.get("shard_name", "")
            stage = data.get("stage", "distilling")
            progress = float(data.get("progress", 0.0))
            tok_per_sec = float(data.get("tok_per_sec", 0.0))
            eta_sec = data.get("eta_sec")
            health = data.get("health")
            health_json = json.dumps(health) if isinstance(health, dict) else None
            now = time.time()

            with DB_LOCK:
                conn = get_conn()
                with conn:
                    conn.execute(
                        "UPDATE shards SET status=?, progress=?, updated_at=? WHERE dataset=? AND shard_name=? AND worker_id=?",
                        ("uploading" if stage == "uploading" else "in_progress", progress, now, ds_name, shard_name, worker_id),
                    )
                    conn.execute(
                        """
                        INSERT INTO workers (worker_id, dataset, shard_name, stage, progress, tok_per_sec, eta_sec, last_seen, health_json)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(worker_id) DO UPDATE SET
                            dataset=excluded.dataset, shard_name=excluded.shard_name, stage=excluded.stage,
                            progress=excluded.progress, tok_per_sec=excluded.tok_per_sec,
                            eta_sec=excluded.eta_sec, last_seen=excluded.last_seen,
                            health_json=COALESCE(excluded.health_json, workers.health_json)
                        """,
                        (worker_id, ds_name, shard_name, stage, progress, tok_per_sec, eta_sec, now, health_json),
                    )
                conn.close()
            self._send_json({"ok": True})
            return

        if parsed.path == "/api/distil/complete":
            worker_id = data.get("worker_id", "")
            ds_name = data.get("dataset", "")
            shard_name = data.get("shard_name", "")
            num_tokens = int(data.get("num_tokens", 0))
            num_parts = int(data.get("num_parts", 0))
            now = time.time()

            with DB_LOCK:
                conn = get_conn()
                with conn:
                    conn.execute(
                        "UPDATE shards SET status='done', progress=100.0, num_tokens=?, num_parts=?, updated_at=? "
                        "WHERE dataset=? AND shard_name=?",
                        (num_tokens, num_parts, now, ds_name, shard_name),
                    )
                    conn.execute(
                        "UPDATE workers SET stage='idle', progress=100.0, last_seen=? WHERE worker_id=?",
                        (now, worker_id),
                    )
                conn.close()
            log(f"[Complete] {ds_name}/{shard_name} by {worker_id} ({num_parts} parts, {num_tokens:,} tokens)")
            self._send_json({"ok": True})
            return

        if parsed.path == "/api/distil/requeue":
            ds_name = data.get("dataset", "")
            shard_name = data.get("shard_name", "")
            with DB_LOCK:
                conn = get_conn()
                with conn:
                    conn.execute(
                        "UPDATE shards SET status='pending', worker_id=NULL, progress=0.0, updated_at=? WHERE dataset=? AND shard_name=?",
                        (time.time(), ds_name, shard_name),
                    )
                conn.close()
            log(f"[Reset] {ds_name}/{shard_name} -> pending")
            self._send_json({"ok": True})
            return

        self._send_json({"error": "not found"}, 404)

    def do_PUT(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)

        if parsed.path != "/api/distil/upload_part":
            self._send_json({"error": "not found"}, 404)
            return

        ds = qs.get("dataset", [""])[0]
        shard = os.path.basename(qs.get("shard", [""])[0])
        part_idx = int(qs.get("part_idx", ["0"])[0])
        length = int(self.headers.get("Content-Length", "0"))

        if ds not in DATASET_MAP or not shard or length <= 0:
            self._send_json({"error": "invalid upload_part parameters"}, 400)
            return

        out_dir = Path(DATASET_MAP[ds]["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(shard).stem
        final_path = out_dir / f"{stem}_part{part_idx:04d}_p99_k64.parquet"
        tmp_path = out_dir / f"{stem}_part{part_idx:04d}_p99_k64.parquet.tmp"

        remaining = length
        try:
            with open(tmp_path, "wb") as f:
                while remaining > 0:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise IOError("Unexpected EOF during part upload")
                    f.write(chunk)
                    remaining -= len(chunk)
            os.replace(tmp_path, final_path)
        except Exception as e:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            log(f"[Upload Error] {ds}/{shard} part {part_idx}: {e}")
            self._send_json({"error": str(e)}, 500)
            return

        log(f"[Part Saved] {ds}/{final_path.name} ({length / (1024 ** 2):.1f} MB)")
        self._send_json({"ok": True, "file": final_path.name})


def main() -> None:
    init_db()
    sync_datasets_and_outputs()
    server = ThreadingHTTPServer((HOST, PORT), DistilHandler)
    if USE_HTTPS and Path(CERT_FILE).is_file() and Path(KEY_FILE).is_file():
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile=CERT_FILE, keyfile=KEY_FILE)
        server.socket = ctx.wrap_socket(server.socket, server_side=True)
        proto = "https"
    else:
        proto = "http"
    log(f"Distillation server listening on {proto}://{HOST}:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
