from __future__ import annotations

import collections
import json
import os
import shutil
import socket
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import requests
import torch
import urllib3
from transformers import AutoModelForCausalLM, AutoTokenizer

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ==============================================================================
# CONFIGURATION
# ==============================================================================
DISTIL_VERSION = "1.1.0"
SERVER_URL = "https://sg.otiumcode.com:9012"
VERIFY_SSL = False
WORKER_ID = socket.gethostname()

MODEL_ID = "Qwen/Qwen3-8B"
SCRATCH_DIR = os.path.expanduser("~/.cache/qwen_distil_scratch")

READ_BATCH_ROWS = 32         # Low RAM on long documents
FLUSH_ROWS = 64              # Frequent PyArrow flush + memory release
CHECKPOINT_SEC = 1800        # Upload & clear local part every 30 minutes
HEARTBEAT_SEC = 30

MAX_SEQ_LEN = 2048
STRIDE = 1536
BATCH_WINDOWS = 4            # Adjust per GPU VRAM (e.g. 4 for 4090, 8-12 for 5090/6000)
TOP_K = 64
TOP_P = 0.99
# ==============================================================================

_ERROR_LOG: collections.deque = collections.deque(maxlen=50)
_ERROR_KEYWORDS = ("error", "warning", "retry", "failed", "traceback", "exception")

OUT_SCHEMA = pa.schema([
    ("input_ids", pa.list_(pa.int32())),
    ("num_tokens", pa.int32()),
    ("topk_indices", pa.list_(pa.int32())),
    ("topk_probs", pa.list_(pa.float16())),
])


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    if any(k in msg.lower() for k in _ERROR_KEYWORDS):
        _ERROR_LOG.append({"ts": ts, "msg": msg})
    print(f"[{ts}] {msg}", flush=True)


def _disk_stats(path: str) -> Optional[Dict[str, Any]]:
    try:
        total, used, free = shutil.disk_usage(path)
        return {
            "path": path,
            "free_gb": round(free / (1024 ** 3), 1),
            "total_gb": round(total / (1024 ** 3), 1),
            "used_pct": round((used / max(total, 1)) * 100.0, 1),
        }
    except OSError:
        return None


def _ram_stats() -> Optional[Dict[str, Any]]:
    try:
        info: Dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(":")] = int(parts[1])
        total_kb = info.get("MemTotal", 0)
        avail_kb = info.get("MemAvailable", info.get("MemFree", 0))
        if total_kb <= 0:
            return None
        used_kb = max(total_kb - avail_kb, 0)
        swap_total_kb = info.get("SwapTotal", 0)
        swap_used_kb = max(swap_total_kb - info.get("SwapFree", 0), 0)
        return {
            "used_gb": round(used_kb / (1024 ** 2), 1),
            "total_gb": round(total_kb / (1024 ** 2), 1),
            "used_pct": round((used_kb / total_kb) * 100.0, 1),
            "swap_used_gb": round(swap_used_kb / (1024 ** 2), 1),
            "swap_total_gb": round(swap_total_kb / (1024 ** 2), 1),
        }
    except Exception:
        return None


def _vram_stats() -> Optional[Dict[str, Any]]:
    try:
        free_b, total_b = torch.cuda.mem_get_info(0)
        used_b = max(total_b - free_b, 0)
        return {
            "used_gb": round(used_b / (1024 ** 3), 1),
            "total_gb": round(total_b / (1024 ** 3), 1),
            "used_pct": round((used_b / max(total_b, 1)) * 100.0, 1),
        }
    except Exception:
        return None


def collect_health() -> Dict[str, Any]:
    disks: List[Dict[str, Any]] = []
    sd = _disk_stats(SCRATCH_DIR)
    if sd:
        sd["label"] = "scratch"
        disks.append(sd)
    for letter in ("c", "d", "e"):
        mnt = f"/mnt/{letter}"
        if os.path.isdir(mnt):
            d = _disk_stats(mnt)
            if d:
                d["label"] = f"{letter.upper()}:"
                disks.append(d)
    return {
        "disks": disks,
        "ram": _ram_stats(),
        "vram": _vram_stats(),
        "errors": list(_ERROR_LOG),
    }


def send_heartbeat(
    dataset: str,
    shard_name: str,
    stage: str,
    progress: float,
    tok_per_sec: float = 0.0,
    eta_sec: Optional[float] = None,
) -> None:
    try:
        requests.post(
            f"{SERVER_URL}/api/distil/heartbeat",
            json={
                "worker_id": WORKER_ID,
                "dataset": dataset,
                "shard_name": shard_name,
                "stage": stage,
                "progress": round(progress, 2),
                "tok_per_sec": round(tok_per_sec, 1),
                "eta_sec": round(eta_sec, 1) if eta_sec is not None else None,
                "health": collect_health(),
            },
            verify=VERIFY_SSL,
            timeout=15,
        )
    except Exception as e:
        log(f"[Warning] Heartbeat failed: {e}")


def download_shard(dataset: str, shard_name: str, dst: Path) -> None:
    if dst.is_file() and dst.stat().st_size > 0:
        return
    tmp = dst.with_suffix(".parquet.dl")
    log(f"[Download] {dataset}/{shard_name} -> {dst.name}")
    with requests.get(
        f"{SERVER_URL}/api/distil/download",
        params={"dataset": dataset, "shard": shard_name},
        stream=True,
        verify=VERIFY_SSL,
        timeout=300,
    ) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
    os.replace(tmp, dst)


def upload_part_file(dataset: str, shard_name: str, part_idx: int, part_path: Path, overall_pct: float) -> None:
    size_bytes = part_path.stat().st_size
    size_mb = size_bytes / (1024 ** 2)
    stop_hb = threading.Event()

    def _hb_loop() -> None:
        while not stop_hb.wait(15.0):
            send_heartbeat(dataset, shard_name, "uploading", overall_pct)

    hb_thread = threading.Thread(target=_hb_loop, daemon=True)
    hb_thread.start()

    try:
        for attempt in range(1, 6):
            try:
                log(f"[Upload Part] {dataset}/{shard_name} part {part_idx:04d} ({size_mb:.1f} MB) attempt {attempt}")
                with open(part_path, "rb") as f:
                    r = requests.put(
                        f"{SERVER_URL}/api/distil/upload_part",
                        params={"dataset": dataset, "shard": shard_name, "part_idx": str(part_idx)},
                        data=f,
                        headers={"Content-Length": str(size_bytes)},
                        verify=VERIFY_SSL,
                        timeout=1800,
                    )
                r.raise_for_status()
                log(f"[Upload OK] {dataset}/{shard_name} part {part_idx:04d}")
                return
            except Exception as e:
                log(f"[Retry] Upload part {part_idx:04d} failed (attempt {attempt}): {e}")
                time.sleep(min(10 * attempt, 60))
        raise RuntimeError(f"Failed to upload part {part_idx:04d} after 5 attempts")
    finally:
        stop_hb.set()
        hb_thread.join(timeout=2.0)


def load_model():
    log(f"Loading {MODEL_ID} on CUDA...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
    )
    model.eval()
    return tokenizer, model


@torch.inference_mode()
def distill_windows(model, windows: List[List[int]]) -> List[Dict[str, Any]]:
    max_len = max(len(w) for w in windows)
    pad_id = 0
    input_ids = torch.full((len(windows), max_len), pad_id, dtype=torch.long, device="cuda")
    attn_mask = torch.zeros((len(windows), max_len), dtype=torch.long, device="cuda")
    for i, w in enumerate(windows):
        input_ids[i, : len(w)] = torch.tensor(w, dtype=torch.long)
        attn_mask[i, : len(w)] = 1

    logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
    probs = torch.softmax(logits.float(), dim=-1)
    top_probs, top_idx = torch.topk(probs, k=TOP_K, dim=-1)

    # Zero out tail beyond TOP_P (always keep at least top-1)
    cum = torch.cumsum(top_probs, dim=-1)
    keep = (cum - top_probs) < TOP_P
    keep[..., 0] = True
    top_probs = (top_probs * keep).to(torch.float16).cpu().numpy()
    top_idx = top_idx.to(torch.int32).cpu().numpy()

    rows: List[Dict[str, Any]] = []
    for i, w in enumerate(windows):
        n = len(w)
        rows.append({
            "input_ids": w,
            "num_tokens": n,
            "topk_indices": top_idx[i, :n].reshape(-1).tolist(),
            "topk_probs": top_probs[i, :n].reshape(-1).tolist(),
        })
    return rows


def process_shard(tokenizer, model, dataset: str, shard_name: str) -> None:
    os.makedirs(SCRATCH_DIR, exist_ok=True)
    stem = Path(shard_name).stem
    in_path = Path(SCRATCH_DIR) / f"{dataset}__{shard_name}"
    ckpt_path = Path(SCRATCH_DIR) / f"{dataset}__{stem}.ckpt.json"

    download_shard(dataset, shard_name, in_path)
    pf = pq.ParquetFile(in_path)
    total_docs = pf.metadata.num_rows
    text_col = "text" if "text" in pf.schema_arrow.names else pf.schema_arrow.names[0]

    docs_done = 0
    next_part_idx = 0
    total_tokens = 0
    if ckpt_path.is_file():
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        docs_done = int(ckpt.get("docs_done", 0))
        next_part_idx = int(ckpt.get("next_part_idx", 0))
        total_tokens = int(ckpt.get("total_tokens", 0))
        log(f"[Resume] {dataset}/{shard_name} at doc {docs_done:,}/{total_docs:,} (next part {next_part_idx:04d})")

    part_path = Path(SCRATCH_DIR) / f"{dataset}__{stem}.part_{next_part_idx:04d}.parquet"
    writer = pq.ParquetWriter(part_path, OUT_SCHEMA, compression="zstd", compression_level=3)
    part_rows_written = 0
    row_buf: List[Dict[str, Any]] = []
    window_buf: List[List[int]] = []

    t_start = time.time()
    t_last_ckpt = t_start
    t_last_hb = 0.0
    tokens_session = 0
    seen_docs = 0

    def _flush_buf() -> None:
        nonlocal part_rows_written
        if not row_buf:
            return
        tbl = pa.Table.from_pylist(row_buf, schema=OUT_SCHEMA)
        writer.write_table(tbl)
        part_rows_written += len(row_buf)
        row_buf.clear()
        pa.default_memory_pool().release_unused()

    def _commit_part(cur_docs: int) -> None:
        nonlocal writer, part_path, next_part_idx, part_rows_written, t_last_ckpt
        _flush_buf()
        writer.close()
        if part_rows_written > 0:
            pct = (cur_docs / max(total_docs, 1)) * 100.0
            upload_part_file(dataset, shard_name, next_part_idx, part_path, pct)
            part_path.unlink(missing_ok=True)
            next_part_idx += 1
            ckpt_path.write_text(
                json.dumps({"docs_done": cur_docs, "next_part_idx": next_part_idx, "total_tokens": total_tokens}),
                encoding="utf-8",
            )
        else:
            part_path.unlink(missing_ok=True)
        part_rows_written = 0
        t_last_ckpt = time.time()
        part_path = Path(SCRATCH_DIR) / f"{dataset}__{stem}.part_{next_part_idx:04d}.parquet"
        writer = pq.ParquetWriter(part_path, OUT_SCHEMA, compression="zstd", compression_level=3)

    def _run_windows() -> None:
        nonlocal total_tokens, tokens_session
        if not window_buf:
            return
        out = distill_windows(model, window_buf)
        for r in out:
            total_tokens += r["num_tokens"]
            tokens_session += r["num_tokens"]
            row_buf.append(r)
        window_buf.clear()
        if len(row_buf) >= FLUSH_ROWS:
            _flush_buf()

    try:
        for batch in pf.iter_batches(batch_size=READ_BATCH_ROWS, columns=[text_col]):
            texts = batch.column(0).to_pylist()
            for text in texts:
                seen_docs += 1
                if seen_docs <= docs_done:
                    continue
                if not text:
                    continue
                ids = tokenizer.encode(text, add_special_tokens=False)
                if not ids:
                    continue
                for start in range(0, len(ids), STRIDE):
                    win = ids[start : start + MAX_SEQ_LEN]
                    if len(win) < 16 and start > 0:
                        break
                    window_buf.append(win)
                    if len(window_buf) >= BATCH_WINDOWS:
                        _run_windows()
                    if start + MAX_SEQ_LEN >= len(ids):
                        break

                now = time.time()
                if now - t_last_hb >= HEARTBEAT_SEC:
                    elapsed = max(now - t_start, 1e-3)
                    tps = tokens_session / elapsed
                    pct = (seen_docs / max(total_docs, 1)) * 100.0
                    send_heartbeat(dataset, shard_name, "distilling", pct, tps)
                    t_last_hb = now

                if now - t_last_ckpt >= CHECKPOINT_SEC:
                    _run_windows()
                    _commit_part(seen_docs)

        # Finalize remaining windows & upload last part
        _run_windows()
        _flush_buf()
        writer.close()
        if part_rows_written > 0:
            upload_part_file(dataset, shard_name, next_part_idx, part_path, 100.0)
            next_part_idx += 1
        part_path.unlink(missing_ok=True)
    except BaseException:
        try:
            writer.close()
        except Exception:
            pass
        raise

    requests.post(
        f"{SERVER_URL}/api/distil/complete",
        json={
            "worker_id": WORKER_ID,
            "dataset": dataset,
            "shard_name": shard_name,
            "num_tokens": total_tokens,
            "num_parts": next_part_idx,
        },
        verify=VERIFY_SSL,
        timeout=30,
    ).raise_for_status()

    in_path.unlink(missing_ok=True)
    ckpt_path.unlink(missing_ok=True)
    log(f"[Done] {dataset}/{shard_name} ({next_part_idx} parts, {total_tokens:,} tokens)")


def main() -> None:
    gpu_info = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    tokenizer, model = load_model()
    log(f"Worker {WORKER_ID} ({gpu_info}) v{DISTIL_VERSION} ready.")

    while True:
        try:
            r = requests.post(
                f"{SERVER_URL}/api/distil/claim",
                json={"worker_id": WORKER_ID, "gpu_info": gpu_info, "version": DISTIL_VERSION},
                verify=VERIFY_SSL,
                timeout=30,
            )
            r.raise_for_status()
            job = r.json().get("job")
            if not job:
                log("No pending shards across all datasets. Sleeping 60s...")
                time.sleep(60)
                continue
            process_shard(tokenizer, model, job["dataset"], job["shard_name"])
        except KeyboardInterrupt:
            log("Clean exit.")
            break
        except Exception as e:
            log(f"[Error] Worker loop exception: {e}")
            time.sleep(15)


if __name__ == "__main__":
    main()
