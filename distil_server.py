from __future__ import annotations

import argparse
import json
import os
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

QUEUE_FILE = Path(__file__).resolve().parent / "distil_jobs.json"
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


def _atomic_save(data: Dict[str, Any]) -> None:
    tmp_path = QUEUE_FILE.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, QUEUE_FILE)


def _init_default_state() -> Dict[str, Any]:
    datasets: Dict[str, Any] = {}
    for name, cfg in DATASETS_CONFIG.items():
        in_dir = cfg.get("input_dir", "")
        if os.path.isdir(in_dir):
            shard_names = sorted(f for f in os.listdir(in_dir) if f.endswith(".parquet"))
        else:
            shard_names = [f"shard_{i:05d}.parquet" for i in range(cfg["shard_count"])]

        shards = {
            shard_name: {
                "status": "pending",
                "worker_id": None,
                "gpu_info": None,
                "claimed_at": None,
                "lease_until": None,
                "updated_at": None,
                "completed_at": None,
                "tokens_done": 0,
                "tok_per_sec": 0.0,
                "avg_k": 0.0,
                "progress_pct": 0.0,
                "size_bytes": 0,
            }
            for shard_name in shard_names
        }
        datasets[name] = {
            "seq_len": cfg["seq_len"],
            "stride": cfg["stride"],
            "shards": shards,
        }
    return {"updated_at": time.time(), "datasets": datasets}


def _load_state() -> Dict[str, Any]:
    if not QUEUE_FILE.is_file():
        state = _init_default_state()
        _atomic_save(state)
        return state
    with open(QUEUE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _expire_stale_leases(state: Dict[str, Any], now: float) -> bool:
    changed = False
    for ds in state.get("datasets", {}).values():
        for s in ds.get("shards", {}).values():
            if s.get("status") == "in_progress" and (s.get("lease_until") or 0) < now:
                s["status"] = "pending"
                s["worker_id"] = None
                s["lease_until"] = None
                s["tok_per_sec"] = 0.0
                s["progress_pct"] = 0.0
                changed = True
    return changed


def _sync_existing_outputs(state: Dict[str, Any]) -> bool:
    """Marks shards as 'done' on startup if their output parquet already exists on disk."""
    try:
        import numpy as np
        import pyarrow.parquet as pq
    except ImportError:
        np = None
        pq = None

    changed = False
    now = time.time()
    for ds_name, cfg in DATASETS_CONFIG.items():
        ds = state.get("datasets", {}).get(ds_name)
        out_dir = cfg.get("output_dir", "")
        if not ds or not out_dir or not os.path.isdir(out_dir):
            continue

        for shard_name, s in ds.get("shards", {}).items():
            if s.get("status") == "done":
                if s.get("progress_pct", 0.0) != 100.0:
                    s["progress_pct"] = 100.0
                    changed = True
                continue
            base_name = os.path.splitext(shard_name)[0]
            out_path = os.path.join(out_dir, f"{base_name}_p99_k{MAX_K}.parquet")
            if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
                s["status"] = "done"
                s["worker_id"] = s.get("worker_id") or "local_disk"
                s["size_bytes"] = os.path.getsize(out_path)
                s["lease_until"] = None
                s["tok_per_sec"] = 0.0
                s["progress_pct"] = 100.0
                s["updated_at"] = now
                s["completed_at"] = s.get("completed_at") or os.path.getmtime(out_path)
                if pq is not None and not s.get("tokens_done"):
                    try:
                        pf = pq.ParquetFile(out_path)
                        s["tokens_done"] = int(
                            np.sum(pf.read(columns=["num_tokens"]).column("num_tokens").to_numpy())
                        )
                    except Exception:
                        pass
                print(
                    f"[Startup Sync] {ds_name}/{shard_name} already on disk -> done "
                    f"({s['size_bytes'] / (1024**3):.2f} GB, {s['tokens_done']:,} toks)",
                    flush=True,
                )
                changed = True
    return changed


def get_status() -> Dict[str, Any]:
    now = time.time()
    with _LOCK:
        state = _load_state()
        if _expire_stale_leases(state, now):
            state["updated_at"] = now
            _atomic_save(state)

        summary = {}
        active_workers = []
        for ds_name, ds in state.get("datasets", {}).items():
            shards = ds.get("shards", {})
            done = sum(1 for s in shards.values() if s["status"] == "done")
            in_prog = sum(1 for s in shards.values() if s["status"] == "in_progress")
            pending = sum(1 for s in shards.values() if s["status"] == "pending")
            tot_toks = sum(int(s.get("tokens_done", 0)) for s in shards.values())
            tot_bytes = sum(int(s.get("size_bytes", 0)) for s in shards.values())
            live_tps = sum(
                float(s.get("tok_per_sec", 0.0))
                for s in shards.values()
                if s["status"] == "in_progress"
            )
            summary[ds_name] = {
                "seq_len": ds.get("seq_len"),
                "stride": ds.get("stride"),
                "total": len(shards),
                "done": done,
                "in_progress": in_prog,
                "pending": pending,
                "tokens_done": tot_toks,
                "size_gb": round(tot_bytes / (1024 ** 3), 2),
                "live_tok_per_sec": round(live_tps, 1),
            }
            for shard_name, s in shards.items():
                if s["status"] == "in_progress":
                    active_workers.append({
                        "worker_id": s.get("worker_id"),
                        "gpu_info": s.get("gpu_info") or "",
                        "dataset": ds_name,
                        "shard_name": shard_name,
                        "tokens_done": s.get("tokens_done", 0),
                        "tok_per_sec": s.get("tok_per_sec", 0.0),
                        "avg_k": s.get("avg_k", 0.0),
                        "progress_pct": float(s.get("progress_pct", 0.0)),
                        "lease_left_sec": max(0, int((s.get("lease_until") or 0) - now)),
                    })

        return {
            "server_time": now,
            "summary": summary,
            "active_workers": active_workers,
            "datasets": state.get("datasets", {}),
        }


def claim_job(body: Dict[str, Any]) -> Dict[str, Any]:
    worker_id = str(body.get("worker_id") or "unknown_worker").strip()
    gpu_info = str(body.get("gpu_info") or "").strip()
    dataset = str(body.get("dataset") or "").strip()
    exclude_shard = str(body.get("exclude_shard") or "").strip()
    now = time.time()

    with _LOCK:
        state = _load_state()
        _expire_stale_leases(state, now)

        ds = state.get("datasets", {}).get(dataset)
        if not ds:
            return {"job": None, "error": f"Unknown dataset: {dataset}"}

        # Resume an existing lease for this worker, skipping any shard currently uploading
        for shard_name, s in ds["shards"].items():
            if shard_name == exclude_shard:
                continue
            if s["status"] == "in_progress" and s.get("worker_id") == worker_id:
                s["lease_until"] = now + LEASE_SECONDS
                s["updated_at"] = now
                state["updated_at"] = now
                _atomic_save(state)
                return {
                    "job": {
                        "dataset": dataset,
                        "shard_name": shard_name,
                        "seq_len": ds["seq_len"],
                        "stride": ds["stride"],
                    }
                }

        # Claim next pending shard
        for shard_name, s in ds["shards"].items():
            if shard_name == exclude_shard:
                continue
            if s["status"] == "pending":
                s["status"] = "in_progress"
                s["worker_id"] = worker_id
                s["gpu_info"] = gpu_info
                s["claimed_at"] = now
                s["updated_at"] = now
                s["lease_until"] = now + LEASE_SECONDS
                s["progress_pct"] = 0.0
                state["updated_at"] = now
                _atomic_save(state)
                print(f"[Claim] {worker_id} ({gpu_info}) -> {dataset}/{shard_name}", flush=True)
                return {
                    "job": {
                        "dataset": dataset,
                        "shard_name": shard_name,
                        "seq_len": ds["seq_len"],
                        "stride": ds["stride"],
                    }
                }

        return {"job": None}


def heartbeat_job(body: Dict[str, Any]) -> Dict[str, Any]:
    worker_id = str(body.get("worker_id") or "").strip()
    dataset = str(body.get("dataset") or "").strip()
    shard_name = str(body.get("shard_name") or "").strip()
    now = time.time()

    with _LOCK:
        state = _load_state()
        s = state.get("datasets", {}).get(dataset, {}).get("shards", {}).get(shard_name)
        if not s:
            return {"ok": False, "error": "Shard not found"}

        # Never let a late heartbeat revert a completed shard back to in_progress
        if s.get("status") == "done":
            return {"ok": True, "already_done": True}

        s["status"] = "in_progress"
        s["worker_id"] = worker_id or s.get("worker_id")
        if "gpu_info" in body:
            s["gpu_info"] = str(body["gpu_info"])
        if "tokens_done" in body:
            s["tokens_done"] = int(body["tokens_done"])
        if "tok_per_sec" in body:
            s["tok_per_sec"] = float(body["tok_per_sec"])
        if "avg_k" in body:
            s["avg_k"] = float(body["avg_k"])
        if "progress_pct" in body:
            s["progress_pct"] = float(body["progress_pct"])
        s["updated_at"] = now
        s["lease_until"] = now + LEASE_SECONDS
        state["updated_at"] = now
        _atomic_save(state)
        return {"ok": True, "lease_until": s["lease_until"]}


def complete_job(body: Dict[str, Any]) -> Dict[str, Any]:
    worker_id = str(body.get("worker_id") or "").strip()
    dataset = str(body.get("dataset") or "").strip()
    shard_name = str(body.get("shard_name") or "").strip()
    now = time.time()

    with _LOCK:
        state = _load_state()
        s = state.get("datasets", {}).get(dataset, {}).get("shards", {}).get(shard_name)
        if not s:
            return {"ok": False, "error": "Shard not found"}

        s["status"] = "done"
        s["worker_id"] = worker_id or s.get("worker_id")
        if "tokens_done" in body:
            s["tokens_done"] = int(body["tokens_done"])
        if "size_bytes" in body:
            s["size_bytes"] = int(body["size_bytes"])
        if "avg_k" in body:
            s["avg_k"] = float(body["avg_k"])
        s["tok_per_sec"] = 0.0
        s["progress_pct"] = 100.0
        s["lease_until"] = None
        s["updated_at"] = now
        s["completed_at"] = now
        state["updated_at"] = now
        _atomic_save(state)
        print(
            f"[Done]  {worker_id} finished {dataset}/{shard_name} "
            f"({s['tokens_done']:,} toks, {s['size_bytes'] / (1024**3):.2f} GB)",
            flush=True,
        )
        return {"ok": True}


def reset_shard(body: Dict[str, Any]) -> Dict[str, Any]:
    dataset = str(body.get("dataset") or "").strip()
    shard_name = str(body.get("shard_name") or "").strip()
    now = time.time()

    with _LOCK:
        state = _load_state()
        s = state.get("datasets", {}).get(dataset, {}).get("shards", {}).get(shard_name)
        if not s:
            return {"ok": False, "error": "Shard not found"}

        s["status"] = "pending"
        s["worker_id"] = None
        s["lease_until"] = None
        s["tok_per_sec"] = 0.0
        s["progress_pct"] = 0.0
        s["updated_at"] = now
        state["updated_at"] = now
        _atomic_save(state)
        print(f"[Reset] {dataset}/{shard_name} -> pending", flush=True)
        return {"ok": True}


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Distillation Job Monitor</title>
<style>
  body { background:#121418; color:#dcdfe4; font-family:"Segoe UI",sans-serif; margin:0; padding:20px; }
  h1 { margin:0 0 16px 0; font-size:22px; color:#e6e9ef; }
  h2 { margin:24px 0 10px 0; font-size:16px; color:#abb2bf; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(280px, 1fr)); gap:14px; }
  .card { background:#1b1f27; border:1px solid #2e3440; border-radius:8px; padding:14px; }
  .card-title { font-weight:bold; font-size:15px; margin-bottom:6px; color:#61afef; }
  .bar-bg { background:#101216; height:10px; border-radius:5px; overflow:hidden; margin:8px 0; }
  .bar-fill { background:#98c379; height:100%; transition:width 0.3s; }
  .prog-wrap { display:flex; align-items:center; gap:8px; min-width:130px; }
  .mini-bar-bg { flex:1; background:#101216; height:8px; border-radius:4px; overflow:hidden; }
  .mini-bar-fill { background:#61afef; height:100%; transition:width 0.3s; }
  .mini-bar-fill.done { background:#98c379; }
  .meta { font-family:"Cascadia Code",Consolas,monospace; font-size:12px; color:#abb2bf; line-height:1.6; }
  table { width:100%; border-collapse:collapse; background:#1b1f27; border:1px solid #2e3440; font-family:"Cascadia Code",Consolas,monospace; font-size:12px; }
  th, td { padding:7px 10px; border-bottom:1px solid #262b34; text-align:left; }
  th { background:#21252d; color:#abb2bf; }
  .badge { padding:2px 7px; border-radius:4px; font-weight:bold; font-size:11px; }
  .pending { background:#2c313c; color:#abb2bf; }
  .in_progress { background:#2b5b84; color:#ffffff; }
  .done { background:#1f4d2e; color:#98c379; }
  select, button { background:#242830; color:#e6e9ef; border:1px solid #3a404d; border-radius:4px; padding:4px 10px; cursor:pointer; }
  button:hover { background:#303642; }
  .toolbar { display:flex; gap:10px; align-items:center; margin-bottom:10px; }
</style>
</head>
<body>
  <h1>Qwen3-8B Distillation Job Monitor</h1>
  <div id="summary" class="grid"></div>

  <h2>Active Workers</h2>
  <table>
    <thead><tr><th>Worker</th><th>GPU</th><th>Dataset / Shard</th><th>Progress</th><th>Tokens</th><th>Speed</th><th>Avg K</th><th>Lease Left</th></tr></thead>
    <tbody id="workers-body"><tr><td colspan="8">No active workers</td></tr></tbody>
  </table>

  <h2>Shards</h2>
  <div class="toolbar">
    <label>Dataset: <select id="ds-filter" onchange="renderShards()"></select></label>
    <label>Status:
      <select id="status-filter" onchange="renderShards()">
        <option value="all">All</option>
        <option value="in_progress">In Progress</option>
        <option value="pending">Pending</option>
        <option value="done">Done</option>
      </select>
    </label>
    <span id="last-upd" class="meta"></span>
  </div>
  <table>
    <thead><tr><th>Shard</th><th>Status</th><th>Progress</th><th>Worker</th><th>Tokens</th><th>Speed</th><th>Avg K</th><th>Size</th><th>Action</th></tr></thead>
    <tbody id="shards-body"></tbody>
  </table>

<script>
let LAST_DATA = null;

function fmtNum(n) { return (n || 0).toLocaleString(); }
function fmtBytes(b) { return b ? (b / (1024**3)).toFixed(2) + " GB" : "-"; }
function fmtProg(pct, status) {
  const p = Math.max(0, Math.min(100, status === "done" ? 100 : (pct || 0)));
  const cls = status === "done" ? "mini-bar-fill done" : "mini-bar-fill";
  return `<div class="prog-wrap">
    <div class="mini-bar-bg"><div class="${cls}" style="width:${p.toFixed(1)}%"></div></div>
    <span>${p.toFixed(1)}%</span>
  </div>`;
}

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
      <td>${fmtNum(s.tokens_done)}</td>
      <td>${s.tok_per_sec ? fmtNum(Math.round(s.tok_per_sec)) + " tok/s" : "-"}</td>
      <td>${s.avg_k ? s.avg_k.toFixed(1) : "-"}</td>
      <td>${fmtBytes(s.size_bytes)}</td>
      <td>${s.status !== "pending" ? `<button onclick="requeue('${dsName}','${name}')">Requeue</button>` : ""}</td>
    </tr>`);
  }
  tbody.innerHTML = rows.join("") || '<tr><td colspan="9">No matching shards</td></tr>';
}

async function refresh() {
  try {
    const res = await fetch("/api/distil/status");
    const data = await res.json();
    LAST_DATA = data;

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
      wBody.innerHTML = '<tr><td colspan="8">No active workers</td></tr>';
    } else {
      wBody.innerHTML = data.active_workers.map(w => `<tr>
        <td>${w.worker_id}</td>
        <td>${w.gpu_info}</td>
        <td>${w.dataset}/${w.shard_name}</td>
        <td>${fmtProg(w.progress_pct, "in_progress")}</td>
        <td>${fmtNum(w.tokens_done)}</td>
        <td>${fmtNum(Math.round(w.tok_per_sec))} tok/s</td>
        <td>${w.avg_k ? w.avg_k.toFixed(1) : "-"}</td>
        <td>${Math.floor(w.lease_left_sec / 60)}m ${w.lease_left_sec % 60}s</td>
      </tr>`).join("");
    }

    renderShards();
    document.getElementById("last-upd").textContent = "Updated: " + new Date().toLocaleTimeString();
  } catch (e) {
    console.error(e);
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
        self.send_response(code)
        self._send_cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _check_key(self) -> bool:
        if not _ACTIVE_API_KEY:
            return True
        return self.headers.get("X-Distil-Key", "").strip() == _ACTIVE_API_KEY

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path in ("/", "/distil"):
            content = DASHBOARD_HTML.encode("utf-8")
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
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
            print(f"[Download] Serving {dataset}/{shard} ({fsize / (1024**2):.1f} MB)", flush=True)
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
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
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

        if path != "/api/distil/upload":
            self._send_json(404, {"error": "Unknown endpoint"})
            return
        if not self._check_key():
            self._send_json(401, {"error": "Invalid X-Distil-Key"})
            return

        dataset = query.get("dataset", [""])[0].strip()
        shard = os.path.basename(query.get("shard", [""])[0].strip())
        worker_id = query.get("worker_id", ["unknown"])[0].strip()
        tokens_done = int(query.get("tokens_done", ["0"])[0] or 0)
        avg_k = float(query.get("avg_k", ["0"])[0] or 0.0)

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
        final_path = os.path.join(out_dir, f"{base_name}_p99_k{MAX_K}.parquet")
        tmp_path = final_path + f".{worker_id}.tmp"

        print(
            f"[Upload Start] {worker_id} -> {dataset}/{os.path.basename(final_path)} "
            f"({content_length / (1024**3):.2f} GB)",
            flush=True,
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

            os.replace(tmp_path, final_path)
            dt = max(time.perf_counter() - t0, 1e-6)
            mbps = (received / (1024 ** 2)) / dt
            print(
                f"[Upload Done]  {worker_id} -> {final_path} "
                f"({received / (1024**3):.2f} GB @ {mbps:.1f} MB/s)",
                flush=True,
            )

            complete_job({
                "worker_id": worker_id,
                "dataset": dataset,
                "shard_name": shard,
                "tokens_done": tokens_done,
                "size_bytes": received,
                "avg_k": avg_k,
            })
            self._send_json(200, {"ok": True, "path": final_path, "size_bytes": received})
        except Exception as e:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            print(f"[Upload Error] {worker_id} {dataset}/{shard}: {e}", flush=True)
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
        state = _load_state()
        if _sync_existing_outputs(state):
            state["updated_at"] = time.time()
            _atomic_save(state)

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certfile=args.cert, keyfile=args.key)

    server = PooledHTTPSServer(
        (args.host, args.port),
        DistilHandler,
        context,
        max_workers=args.workers,
    )

    print(f"Distillation HTTPS Server : https://{args.host}:{args.port}/")
    print(f"Queue file                : {QUEUE_FILE}")
    print(f"SSL cert                  : {args.cert}")
    print(f"Worker thread pool        : {args.workers}")
    print(f"API key protection        : {'ENABLED' if _ACTIVE_API_KEY else 'disabled'}")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
