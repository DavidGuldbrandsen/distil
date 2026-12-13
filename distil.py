from __future__ import annotations

import collections
import http.client
import json
import os
import queue
import shutil
import socket
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ==============================================================================
# CONFIGURATION
# ==============================================================================
DISTIL_VERSION = "1.1.0"

SERVER_URL = "https://sg.otiumcode.com:9012"
ACTIVE_DATASET = "auto"               # "auto" = finish danish_dynaword, then climbmix
DISTIL_API_KEY = ""
INSECURE_TLS = False

MODEL_REPO_ID = "Qwen/Qwen3-8B-Base"
MODEL_PATH = os.path.expanduser("~/models/Qwen3-8B-Base")
SCRATCH_DIR = os.path.expanduser("~/.cache/qwen_distil_scratch")

MIN_K = 4
MAX_K = 64
CUM_PROB_TARGET = 0.99

HEARTBEAT_INTERVAL_SEC = 30.0
UPLOAD_HEARTBEAT_SEC = 15.0           # Report live upload progress & keep lease alive
CHECKPOINT_INTERVAL_SEC = 1800.0      # Upload & clear local part every 30 minutes
FLUSH_ROWS = 256
SORT_BUFFER_SIZE = 512                # Standard path (RTX 6000 / 4090 / other)
STREAM_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MB
UPLOAD_MAX_RETRIES = 30               # ~15 minutes of retry tolerance if server restarts

# RTX 5090-only tuning (ignored on RTX 6000 / 4090)
SORT_BUFFER_WINDOWS_5090 = 1024
PREFETCH_BATCHES_5090 = 4
COMPILE_LOGIT_HEAD_5090 = True
COMPILE_TRANSFORMER_5090 = False
# ==============================================================================

PARQUET_SCHEMA = pa.schema([
    ("source", pa.string()),
    ("num_tokens", pa.int32()),
    ("overlap_len", pa.int32()),
    ("qwen_tokens", pa.binary()),
    ("topk_counts", pa.binary()),
    ("topk_ids", pa.binary()),
    ("topk_logits", pa.binary()),
    ("logsumexp", pa.binary()),
])

_ARANGE_MAX_K = np.arange(MAX_K, dtype=np.uint8)[None, :]
_COMPILED_LOGIT_HEAD: Optional[Callable] = None
_ERROR_LOG: collections.deque = collections.deque(maxlen=50)
_ERROR_KEYWORDS = ("error", "warning", "retry", "failed", "traceback", "exception")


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


def _fmt_progress_bar(pct: float, width: int = 20) -> str:
    filled = int(round(width * max(0.0, min(100.0, pct)) / 100.0))
    return "[" + ("█" * filled) + ("░" * (width - filled)) + "]"


def _fmt_eta(seconds: float) -> str:
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m"
    return f"{m}m {sec:02d}s"


def _build_schema_with_metadata(
    worker_id: str,
    gpu_info: str,
    inference_mode: str,
    dataset: str,
    shard_name: str,
    seq_len: int,
    stride: int,
) -> pa.Schema:
    """Attaches provenance metadata to the Parquet footer without altering any columns."""
    meta = {
        b"distil_version": DISTIL_VERSION.encode("utf-8"),
        b"distil_worker_id": worker_id.encode("utf-8"),
        b"distil_gpu_info": gpu_info.encode("utf-8"),
        b"distil_inference_mode": inference_mode.encode("utf-8"),
        b"distil_model_repo_id": MODEL_REPO_ID.encode("utf-8"),
        b"distil_dataset": dataset.encode("utf-8"),
        b"distil_shard_name": shard_name.encode("utf-8"),
        b"distil_seq_len": str(seq_len).encode("utf-8"),
        b"distil_stride": str(stride).encode("utf-8"),
        b"distil_min_k": str(MIN_K).encode("utf-8"),
        b"distil_max_k": str(MAX_K).encode("utf-8"),
        b"distil_cum_prob_target": str(CUM_PROB_TARGET).encode("utf-8"),
        b"distil_created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()).encode("utf-8"),
    }
    return PARQUET_SCHEMA.with_metadata(meta)


def ensure_model_weights(repo_id: str, local_dir: str) -> str:
    """Downloads the model directly into local_dir if weights are missing."""
    model_dir = Path(local_dir)
    has_config = (model_dir / "config.json").is_file()
    has_weights = any(model_dir.glob("*.safetensors")) or any(model_dir.glob("*.bin"))
    if has_config and has_weights:
        return str(model_dir)

    log(f"Model weights not found in {model_dir}. Downloading {repo_id}...")
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        log("Error: huggingface_hub is required. Install with: pip install huggingface_hub")
        sys.exit(1)

    model_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, local_dir=str(model_dir))
    log(f"✓ Downloaded {repo_id} to {model_dir}")
    return str(model_dir)


def load_teacher_model(model_dir: str, compile_transformer: bool = False) -> AutoModelForCausalLM:
    """Loads BF16 weights with minimal CPU RAM overhead."""
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
            device_map="cuda:0",
            local_files_only=True,
        )
    except ImportError:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
            local_files_only=True,
        ).to("cuda")
    model.eval()
    if compile_transformer:
        model.model = torch.compile(model.model, dynamic=True)
    return model


def _make_ssl_context() -> ssl.SSLContext:
    if INSECURE_TLS:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return ctx
    return ssl.create_default_context()


def _api_headers(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if DISTIL_API_KEY:
        headers["X-Distil-Key"] = DISTIL_API_KEY
    if extra:
        headers.update(extra)
    return headers


def api_post(path: str, payload: Dict[str, Any], timeout: float = 30.0) -> Dict[str, Any]:
    url = SERVER_URL.rstrip("/") + path
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=_api_headers(), method="POST")
    with urllib.request.urlopen(req, context=_make_ssl_context(), timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_shard(dataset: str, shard_name: str, dest_path: Path) -> bool:
    qs = urllib.parse.urlencode({"dataset": dataset, "shard": shard_name})
    url = f"{SERVER_URL.rstrip('/')}/api/distil/input?{qs}"
    tmp_path = dest_path.with_suffix(".parquet.dl")

    for attempt in range(1, 6):
        try:
            headers = {"X-Distil-Key": DISTIL_API_KEY} if DISTIL_API_KEY else {}
            req = urllib.request.Request(url, headers=headers, method="GET")
            t0 = time.perf_counter()
            received = 0
            with urllib.request.urlopen(req, context=_make_ssl_context(), timeout=120.0) as resp:
                with open(tmp_path, "wb") as f:
                    while True:
                        chunk = resp.read(STREAM_CHUNK_BYTES)
                        if not chunk:
                            break
                        f.write(chunk)
                        received += len(chunk)
            os.replace(tmp_path, dest_path)
            dt = max(time.perf_counter() - t0, 1e-6)
            log(
                f"[Download] {dataset}/{shard_name} "
                f"({received / (1024**2):.1f} MB @ {(received / (1024**2)) / dt:.1f} MB/s)"
            )
            return True
        except Exception as e:
            log(f"[Download Retry {attempt}/5] {dataset}/{shard_name}: {e}")
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            time.sleep(min(5 * attempt, 20))
    return False


def upload_part(
    dataset: str,
    shard_name: str,
    worker_id: str,
    gpu_info: str,
    part_idx: int,
    part_path: Path,
    tokens_done: int,
    avg_k: float,
    overall_pct: float,
) -> bool:
    """Uploads a single checkpoint part via PUT /api/distil/upload_part and deletes it locally on success."""
    parsed = urllib.parse.urlparse(SERVER_URL)
    host = parsed.hostname or "localhost"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    qs = urllib.parse.urlencode({
        "dataset": dataset,
        "shard": shard_name,
        "worker_id": worker_id,
        "part_idx": str(part_idx),
    })
    req_path = f"/api/distil/upload_part?{qs}"
    file_size = max(part_path.stat().st_size, 1)

    up_state = {"sent": 0, "t0": time.perf_counter()}
    stop_hb = threading.Event()

    def _upload_hb_loop() -> None:
        while not stop_hb.is_set():
            sent = up_state["sent"]
            elapsed = max(time.perf_counter() - up_state["t0"], 1e-6)
            part_pct = min(99.9, (sent / file_size) * 100.0)
            bps = sent / elapsed
            eta_sec = ((file_size - sent) / bps) if bps > 0 else None

            if sent > 0:
                mbps = bps / (1024 ** 2)
                eta_str = _fmt_eta(eta_sec) if eta_sec is not None else "--"
                bar = _fmt_progress_bar(part_pct)
                log(
                    f"  [Upload Part {part_idx:04d}] {bar} {part_pct:5.1f}% | "
                    f"{sent / (1024**2):.1f}/{file_size / (1024**2):.1f} MB @ {mbps:.1f} MB/s | ETA {eta_str}"
                )

            try:
                api_post("/api/distil/heartbeat", {
                    "worker_id": worker_id,
                    "worker_version": DISTIL_VERSION,
                    "gpu_info": gpu_info,
                    "dataset": dataset,
                    "shard_name": shard_name,
                    "status": "uploading",
                    "tokens_done": tokens_done,
                    "tok_per_sec": 0.0,
                    "avg_k": round(avg_k, 2),
                    "progress_pct": round(overall_pct, 1),
                    "eta_sec": round(eta_sec, 1) if eta_sec is not None else None,
                    "health": collect_health(),
                }, timeout=5.0)
            except Exception as e:
                log(f"  [Upload Heartbeat Warning] {e}")
            stop_hb.wait(UPLOAD_HEARTBEAT_SEC)

    hb_t = threading.Thread(target=_upload_hb_loop, daemon=True)
    hb_t.start()

    try:
        log(f"[Upload Part Start] {dataset}/{shard_name} part {part_idx:04d} ({file_size / (1024**2):.1f} MB)")
        for attempt in range(1, UPLOAD_MAX_RETRIES + 1):
            conn = None
            try:
                up_state["sent"] = 0
                up_state["t0"] = time.perf_counter()
                if parsed.scheme == "https":
                    conn = http.client.HTTPSConnection(host, port, timeout=180, context=_make_ssl_context())
                else:
                    conn = http.client.HTTPConnection(host, port, timeout=180)

                headers = {
                    "Content-Type": "application/octet-stream",
                    "Content-Length": str(file_size),
                }
                if DISTIL_API_KEY:
                    headers["X-Distil-Key"] = DISTIL_API_KEY

                conn.putrequest("PUT", req_path)
                for k, v in headers.items():
                    conn.putheader(k, v)
                conn.endheaders()

                with open(part_path, "rb") as f:
                    while True:
                        chunk = f.read(STREAM_CHUNK_BYTES)
                        if not chunk:
                            break
                        conn.send(chunk)
                        up_state["sent"] += len(chunk)

                resp = conn.getresponse()
                body = resp.read().decode("utf-8", errors="replace")
                if resp.status == 200:
                    dt = max(time.perf_counter() - up_state["t0"], 1e-6)
                    mbps = (file_size / (1024 ** 2)) / dt
                    log(
                        f"[Upload Part Done] {dataset}/{shard_name} part {part_idx:04d} "
                        f"({file_size / (1024**2):.1f} MB @ {mbps:.1f} MB/s)"
                    )
                    if part_path.exists():
                        try:
                            part_path.unlink()
                        except OSError:
                            pass
                    return True
                raise RuntimeError(f"HTTP {resp.status}: {body}")
            except Exception as e:
                log(f"[Upload Part Retry {attempt}/{UPLOAD_MAX_RETRIES}] {dataset}/{shard_name} part {part_idx:04d}: {e}")
                time.sleep(min(10 * attempt, 30))
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

        log(f"[Upload Part FAILED] {dataset}/{shard_name} part {part_idx:04d} kept at {part_path}")
        return False
    finally:
        stop_hb.set()
        hb_t.join(timeout=2.0)


def pack_18bit(ids: np.ndarray) -> bytes:
    """Packs uint32 token IDs (< 262144) into lo16 bytes + packed 2-bit hi2 bytes."""
    arr = np.asarray(ids, dtype=np.uint32).ravel()
    lo16 = (arr & 0xFFFF).astype("<u2").tobytes()
    hi2 = ((arr >> 16) & 0x03).astype(np.uint8)
    pad = (-len(hi2)) % 4
    if pad:
        hi2 = np.pad(hi2, (0, pad), mode="constant")
    h = hi2.reshape(-1, 4)
    packed_hi = (h[:, 0] | (h[:, 1] << 2) | (h[:, 2] << 4) | (h[:, 3] << 6)).astype(np.uint8).tobytes()
    return lo16 + packed_hi


def auto_tune_vram() -> Tuple[str, float, int, int]:
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    if vram_gb >= 64.0:
        return props.name, vram_gb, 16384, 4096
    if vram_gb >= 30.0:
        return props.name, vram_gb, 12288, 2048
    return props.name, vram_gb, 4096, 512


def _get_total_text_bytes(in_path: Path) -> int:
    pf_meta = pq.ParquetFile(in_path)
    cols = pf_meta.schema_arrow.names
    text_col_idx = cols.index("text") if "text" in cols else 0
    return max(
        sum(
            pf_meta.metadata.row_group(rg).column(text_col_idx).total_uncompressed_size
            for rg in range(pf_meta.metadata.num_row_groups)
        ),
        1,
    )


# ==============================================================================
# STANDARD PATH (RTX PRO 6000 / RTX 4090 / other GPUs — unchanged inference)
# ==============================================================================
def iter_doc_windows(
    in_path: Path,
    tokenizer: AutoTokenizer,
    seq_len: int,
    stride: int,
    start_doc_idx: int = 0,
):
    """Yields (doc_idx, [(src, overlap, win_ids, byte_credit), ...]) starting from start_doc_idx."""
    pf = pq.ParquetFile(in_path)
    cols = pf.schema_arrow.names
    text_col = "text" if "text" in cols else cols[0]
    has_source = "source" in cols
    read_cols = [text_col, "source"] if has_source else [text_col]
    pending_skipped_bytes = 0.0
    doc_idx = 0

    for batch in pf.iter_batches(batch_size=512, columns=read_cols):
        batch_len = len(batch)
        if doc_idx + batch_len <= start_doc_idx:
            doc_idx += batch_len
            continue

        texts = batch.column(text_col).to_pylist()
        sources = batch.column("source").to_pylist() if has_source else [""] * batch_len

        for text, src in zip(texts, sources):
            cur_idx = doc_idx
            doc_idx += 1
            if cur_idx < start_doc_idx:
                continue
            if not text or not isinstance(text, str):
                continue

            doc_bytes = float(len(text.encode("utf-8")))
            ids = tokenizer.encode(text, add_special_tokens=False)
            n = len(ids)
            if n < 2:
                pending_skipped_bytes += doc_bytes
                continue

            wins = []
            start = 0
            while start < n:
                end = min(start + seq_len, n)
                win = ids[start:end]
                if len(win) < 2:
                    break
                overlap = 0 if start == 0 else max(0, seq_len - stride)
                wins.append((src or "", overlap, win))
                if end == n:
                    break
                start += stride

            if not wins:
                pending_skipped_bytes += doc_bytes
                continue

            credit = doc_bytes / len(wins)
            doc_items = []
            for idx, (w_src, w_ov, w_toks) in enumerate(wins):
                c = credit + (pending_skipped_bytes if idx == 0 else 0.0)
                if idx == 0:
                    pending_skipped_bytes = 0.0
                doc_items.append((w_src, w_ov, w_toks, c))
            yield (cur_idx, doc_items)


@torch.inference_mode()
def distill_batch(
    model: AutoModelForCausalLM,
    batch_items: List[Tuple[str, int, List[int], float]],
    logit_chunk: int,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Runs one padded batch through Qwen3-8B and extracts variable-K top logits."""
    bsz = len(batch_items)
    lengths = [len(x[2]) for x in batch_items]
    max_len = max(lengths)

    input_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    for i, (_, _, toks, _) in enumerate(batch_items):
        L = len(toks)
        input_ids[i, :L] = torch.tensor(toks, dtype=torch.long)
        attention_mask[i, :L] = 1
    input_ids = input_ids.to("cuda", non_blocking=True)
    attention_mask = attention_mask.to("cuda", non_blocking=True)

    base_out = model.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        return_dict=True,
    )
    hidden = base_out.last_hidden_state
    lm_head = model.lm_head

    flat_h_list = [hidden[i, :lengths[i]] for i in range(bsz)]
    flat_h = torch.cat(flat_h_list, dim=0)
    total_toks = flat_h.shape[0]

    all_counts = np.empty(total_toks, dtype=np.uint8)
    all_lse = np.empty(total_toks, dtype=np.float32)
    ids_chunks: List[np.ndarray] = []
    logits_chunks: List[np.ndarray] = []

    for start in range(0, total_toks, logit_chunk):
        end = min(start + logit_chunk, total_toks)
        logits = lm_head(flat_h[start:end])

        lse = torch.logsumexp(logits.float(), dim=-1)

        top_vals, top_idx = torch.topk(logits, k=MAX_K, dim=-1, largest=True, sorted=True)
        probs = torch.exp(top_vals.float() - lse.unsqueeze(-1))
        cum_probs = torch.cumsum(probs, dim=-1)

        below = (cum_probs < CUM_PROB_TARGET).sum(dim=-1) + 1
        k_counts = torch.clamp(below, min=MIN_K, max=MAX_K).to(torch.uint8)

        arange_k = torch.arange(MAX_K, device=logits.device).unsqueeze(0)
        keep_mask = arange_k < k_counts.unsqueeze(1)

        kept_ids = top_idx[keep_mask].to(torch.int32).cpu().numpy().astype(np.uint32)
        kept_logits = top_vals[keep_mask].to(torch.float16).cpu().numpy()

        all_counts[start:end] = k_counts.cpu().numpy()
        all_lse[start:end] = lse.cpu().numpy()
        ids_chunks.append(kept_ids)
        logits_chunks.append(kept_logits)

    flat_ids = np.concatenate(ids_chunks) if ids_chunks else np.empty(0, dtype=np.uint32)
    flat_logits = np.concatenate(logits_chunks) if logits_chunks else np.empty(0, dtype=np.float16)

    rows: List[Dict[str, Any]] = []
    tok_offset = 0
    cand_offset = 0
    total_k_sum = 0

    for (src, overlap, toks, _), L in zip(batch_items, lengths):
        counts = all_counts[tok_offset : tok_offset + L]
        lse_slice = all_lse[tok_offset : tok_offset + L]
        m = int(counts.sum())

        row_ids = flat_ids[cand_offset : cand_offset + m]
        row_logits = flat_logits[cand_offset : cand_offset + m]

        rows.append({
            "source": src,
            "num_tokens": L,
            "overlap_len": overlap,
            "qwen_tokens": pack_18bit(np.asarray(toks, dtype=np.uint32)),
            "topk_counts": counts.tobytes(),
            "topk_ids": pack_18bit(row_ids),
            "topk_logits": row_logits.tobytes(),
            "logsumexp": lse_slice.tobytes(),
        })
        tok_offset += L
        cand_offset += m
        total_k_sum += m

    return rows, total_toks, total_k_sum


def process_shard_standard(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    worker_id: str,
    gpu_info: str,
    dataset: str,
    shard_name: str,
    seq_len: int,
    stride: int,
    batch_tokens: int,
    logit_chunk: int,
    in_path: Path,
    out_prefix: Path,
) -> Tuple[int, float, int]:
    total_text_bytes = _get_total_text_bytes(in_path)
    schema = _build_schema_with_metadata(
        worker_id, gpu_info, "standard", dataset, shard_name, seq_len, stride
    )

    ckpt_path = out_prefix.with_suffix(".ckpt.json")

    def _part_path(idx: int) -> Path:
        return Path(f"{out_prefix}.part_{idx:04d}.parquet")

    start_doc_idx = 0
    part_idx = 0
    tokens_done = 0
    k_sum = 0
    bytes_done = 0.0
    prior_elapsed = 0.0

    if ckpt_path.is_file():
        try:
            with open(ckpt_path, "r", encoding="utf-8") as f:
                ckpt = json.load(f)
            start_doc_idx = int(ckpt["next_doc_idx"])
            part_idx = int(ckpt.get("next_part_idx", 0))
            tokens_done = int(ckpt["tokens_done"])
            k_sum = int(ckpt["k_sum"])
            bytes_done = float(ckpt["bytes_done"])
            prior_elapsed = float(ckpt.get("elapsed_sec", 0.0))
            resume_pct = min(99.9, (bytes_done / total_text_bytes) * 100.0)
            log(
                f"[Resume] {dataset}/{shard_name} from {resume_pct:.1f}% "
                f"(doc {start_doc_idx:,}, {tokens_done:,} toks, next part {part_idx:04d})"
            )
        except Exception as e:
            log(f"[Resume Warning] Ignoring invalid checkpoint {ckpt_path.name}: {e}")

    t0 = time.perf_counter()
    last_hb = t0
    last_ckpt_time = t0
    session_tokens_start = tokens_done

    row_buf: List[Dict[str, Any]] = []
    batch_items: List[Tuple[str, int, List[int], float]] = []
    batch_max_len = 0
    hb_thread: Optional[threading.Thread] = None

    cur_part_tmp = Path(f"{_part_path(part_idx)}.tmp")
    writer = pq.ParquetWriter(cur_part_tmp, schema, compression="zstd", compression_level=3)
    part_has_rows = False

    def _send_heartbeat(payload: Dict[str, Any]) -> None:
        try:
            api_post("/api/distil/heartbeat", payload, timeout=3.0)
        except Exception as e:
            log(f"  [Heartbeat Warning] {e}")

    def _flush_rows() -> None:
        nonlocal part_has_rows
        if not row_buf:
            return
        table = pa.Table.from_pylist(row_buf, schema=schema)
        writer.write_table(table)
        row_buf.clear()
        pa.default_memory_pool().release_unused()
        part_has_rows = True

    def _commit_and_upload_part(next_doc_idx: int, is_final: bool = False) -> None:
        nonlocal writer, cur_part_tmp, part_idx, part_has_rows, last_ckpt_time
        _flush_rows()
        if not part_has_rows:
            return

        writer.close()
        final_part = _part_path(part_idx)
        os.replace(cur_part_tmp, final_part)

        now = time.perf_counter()
        pct = 100.0 if is_final else min(99.9, (bytes_done / total_text_bytes) * 100.0)
        avg_k = k_sum / max(tokens_done, 1)

        if not upload_part(
            dataset, shard_name, worker_id, gpu_info, part_idx, final_part, tokens_done, avg_k, pct
        ):
            raise RuntimeError(f"Failed to upload part {part_idx:04d} for {dataset}/{shard_name}")

        part_idx += 1
        if not is_final:
            ckpt_tmp = ckpt_path.with_suffix(".ckpt.json.tmp")
            with open(ckpt_tmp, "w", encoding="utf-8") as f:
                json.dump({
                    "next_doc_idx": next_doc_idx,
                    "next_part_idx": part_idx,
                    "tokens_done": tokens_done,
                    "k_sum": k_sum,
                    "bytes_done": bytes_done,
                    "elapsed_sec": prior_elapsed + (now - t0),
                }, f, indent=2)
            os.replace(ckpt_tmp, ckpt_path)

            cur_part_tmp = Path(f"{_part_path(part_idx)}.tmp")
            writer = pq.ParquetWriter(cur_part_tmp, schema, compression="zstd", compression_level=3)
            part_has_rows = False
            last_ckpt_time = time.perf_counter()

    def _run_batch() -> None:
        nonlocal tokens_done, k_sum, last_hb, batch_max_len, bytes_done, hb_thread
        if not batch_items:
            return
        batch_credit = sum(x[3] for x in batch_items)
        rows, n_toks, n_k = distill_batch(model, batch_items, logit_chunk)
        row_buf.extend(rows)
        tokens_done += n_toks
        k_sum += n_k
        bytes_done += batch_credit
        batch_items.clear()
        batch_max_len = 0

        if len(row_buf) >= FLUSH_ROWS:
            _flush_rows()

        now = time.perf_counter()
        if now - last_hb >= HEARTBEAT_INTERVAL_SEC:
            session_elapsed = max(now - t0, 1e-6)
            total_elapsed = prior_elapsed + session_elapsed
            tps = (tokens_done - session_tokens_start) / session_elapsed
            avg_k = k_sum / max(tokens_done, 1)
            pct = min(99.9, (bytes_done / total_text_bytes) * 100.0)
            eta_sec = (total_elapsed * (100.0 - pct) / pct) if pct > 0.1 else None
            eta_str = _fmt_eta(eta_sec) if eta_sec is not None else "--"
            bar = _fmt_progress_bar(pct)
            log(
                f"  [{dataset}/{shard_name}] {bar} {pct:5.1f}% | "
                f"{tokens_done:,} toks | {tps:,.0f} tok/s | avg_k={avg_k:.1f} | ETA {eta_str}"
            )
            if hb_thread is None or not hb_thread.is_alive():
                payload = {
                    "worker_id": worker_id,
                    "worker_version": DISTIL_VERSION,
                    "gpu_info": gpu_info,
                    "dataset": dataset,
                    "shard_name": shard_name,
                    "status": "in_progress",
                    "tokens_done": tokens_done,
                    "tok_per_sec": round(tps, 1),
                    "avg_k": round(avg_k, 2),
                    "progress_pct": round(pct, 1),
                    "eta_sec": round(eta_sec, 1) if eta_sec is not None else None,
                    "health": collect_health(),
                }
                hb_thread = threading.Thread(target=_send_heartbeat, args=(payload,), daemon=True)
                hb_thread.start()
            last_hb = now

    def _iter_sorted_doc_chunks():
        buf: List[Tuple[str, int, List[int], float]] = []
        last_doc = start_doc_idx - 1
        for doc_idx, doc_items in iter_doc_windows(in_path, tokenizer, seq_len, stride, start_doc_idx):
            buf.extend(doc_items)
            last_doc = doc_idx
            if len(buf) >= SORT_BUFFER_SIZE:
                buf.sort(key=lambda x: len(x[2]))
                yield (buf, last_doc)
                buf = []
        if buf:
            buf.sort(key=lambda x: len(x[2]))
            yield (buf, last_doc)

    last_doc_seen = start_doc_idx
    try:
        for chunk_items, last_doc_idx in _iter_sorted_doc_chunks():
            last_doc_seen = last_doc_idx
            for item in chunk_items:
                L = len(item[2])
                new_max = max(batch_max_len, L)
                if batch_items and ((len(batch_items) + 1) * new_max > batch_tokens):
                    _run_batch()
                    new_max = L
                batch_items.append(item)
                batch_max_len = new_max

            if time.perf_counter() - last_ckpt_time >= CHECKPOINT_INTERVAL_SEC:
                _run_batch()
                _commit_and_upload_part(last_doc_idx + 1, is_final=False)

        _run_batch()
        _commit_and_upload_part(last_doc_seen + 1, is_final=True)
    finally:
        try:
            writer.close()
        except Exception:
            pass
        if cur_part_tmp.exists():
            try:
                cur_part_tmp.unlink()
            except OSError:
                pass

    if ckpt_path.exists():
        try:
            ckpt_path.unlink()
        except OSError:
            pass

    dt = max(prior_elapsed + (time.perf_counter() - t0), 1e-6)
    avg_k = k_sum / max(tokens_done, 1)
    log(
        f"✓ Finished {dataset}/{shard_name}: {part_idx} part(s), {tokens_done:,} toks in {dt:.1f}s "
        f"({tokens_done / dt:,.0f} tok/s, avg_k={avg_k:.1f})"
    )
    return tokens_done, avg_k, part_idx


# ==============================================================================
# RTX 5090 OPTIMIZED PATH (3-stage pipeline + compiled logit head + part upload)
# ==============================================================================
def _chunk_topk_and_lse_impl(
    hidden_chunk: torch.Tensor,
    lm_head: torch.nn.Module,
    min_k: int,
    max_k: int,
    cum_prob_target: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    logits = lm_head(hidden_chunk)
    lse = torch.logsumexp(logits.float(), dim=-1)

    top_vals, top_idx = torch.topk(logits, k=max_k, dim=-1, largest=True, sorted=True)
    probs = torch.exp(top_vals.float() - lse.unsqueeze(-1))
    cum_probs = torch.cumsum(probs, dim=-1)

    below = (cum_probs < cum_prob_target).sum(dim=-1) + 1
    k_counts = torch.clamp(below, min=min_k, max=max_k).to(torch.uint8)

    return (
        top_idx.to(torch.int32),
        top_vals.to(torch.float16),
        k_counts,
        lse,
    )


def _get_5090_logit_head() -> Callable:
    global _COMPILED_LOGIT_HEAD
    if _COMPILED_LOGIT_HEAD is None:
        _COMPILED_LOGIT_HEAD = (
            torch.compile(_chunk_topk_and_lse_impl)
            if COMPILE_LOGIT_HEAD_5090
            else _chunk_topk_and_lse_impl
        )
    return _COMPILED_LOGIT_HEAD


def iter_doc_windows_5090(
    in_path: Path,
    tokenizer: AutoTokenizer,
    seq_len: int,
    stride: int,
    start_doc_idx: int = 0,
):
    """Batched Rust tokenization + sliding window extraction with byte credits."""
    pf = pq.ParquetFile(in_path)
    cols = pf.schema_arrow.names
    text_col = "text" if "text" in cols else cols[0]
    has_source = "source" in cols
    read_cols = [text_col, "source"] if has_source else [text_col]
    pending_skipped_bytes = 0.0
    doc_idx = 0

    for batch in pf.iter_batches(batch_size=512, columns=read_cols):
        batch_len = len(batch)
        if doc_idx + batch_len <= start_doc_idx:
            doc_idx += batch_len
            continue

        raw_texts = batch.column(text_col).to_pylist()
        raw_sources = batch.column("source").to_pylist() if has_source else [""] * batch_len

        valid_texts: List[str] = []
        valid_sources: List[str] = []
        valid_indices: List[int] = []
        valid_bytes: List[float] = []

        for text, src in zip(raw_texts, raw_sources):
            cur_idx = doc_idx
            doc_idx += 1
            if cur_idx < start_doc_idx:
                continue
            if text and isinstance(text, str):
                valid_texts.append(text)
                valid_sources.append(src or "")
                valid_indices.append(cur_idx)
                valid_bytes.append(float(len(text.encode("utf-8"))))

        if not valid_texts:
            continue

        encoded = tokenizer(valid_texts, add_special_tokens=False)["input_ids"]

        for cur_idx, ids, src, doc_bytes in zip(valid_indices, encoded, valid_sources, valid_bytes):
            n = len(ids)
            if n < 2:
                pending_skipped_bytes += doc_bytes
                continue

            wins = []
            start = 0
            while start < n:
                end = min(start + seq_len, n)
                win = ids[start:end]
                if len(win) < 2:
                    break
                overlap = 0 if start == 0 else max(0, seq_len - stride)
                wins.append((src, overlap, win))
                if end == n:
                    break
                start += stride

            if not wins:
                pending_skipped_bytes += doc_bytes
                continue

            credit = doc_bytes / len(wins)
            doc_items = []
            for idx, (w_src, w_ov, w_toks) in enumerate(wins):
                c = credit + (pending_skipped_bytes if idx == 0 else 0.0)
                if idx == 0:
                    pending_skipped_bytes = 0.0
                doc_items.append((w_src, w_ov, w_toks, c))
            yield (cur_idx, doc_items)


@torch.inference_mode()
def distill_batch_gpu_5090(
    model: AutoModelForCausalLM,
    batch_items: List[Tuple[str, int, List[int], float]],
    logit_chunk: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Tuple[str, int, List[int], float]], List[int]]:
    """Runs one batch on 5090 with pinned H2D, fused causal SDPA on uniform batches, and single D2H sync."""
    bsz = len(batch_items)
    lengths = [len(x[2]) for x in batch_items]
    max_len = max(lengths)
    uniform = (min(lengths) == max_len)

    cpu_ids = torch.zeros((bsz, max_len), dtype=torch.long, pin_memory=True)
    for i, (_, _, toks, _) in enumerate(batch_items):
        cpu_ids[i, : len(toks)] = torch.as_tensor(toks, dtype=torch.long)
    input_ids = cpu_ids.to("cuda", non_blocking=True)

    if uniform:
        attention_mask = None
    else:
        cpu_mask = torch.zeros((bsz, max_len), dtype=torch.long, pin_memory=True)
        for i, L in enumerate(lengths):
            cpu_mask[i, :L] = 1
        attention_mask = cpu_mask.to("cuda", non_blocking=True)

    base_out = model.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        return_dict=True,
    )
    hidden = base_out.last_hidden_state

    if uniform:
        flat_h = hidden.reshape(-1, hidden.shape[-1])
    else:
        flat_h = torch.cat([hidden[i, : lengths[i]] for i in range(bsz)], dim=0)

    total_toks = flat_h.shape[0]
    lm_head = model.lm_head
    logit_fn = _get_5090_logit_head()

    out_idx = torch.empty((total_toks, MAX_K), dtype=torch.int32, device="cuda")
    out_vals = torch.empty((total_toks, MAX_K), dtype=torch.float16, device="cuda")
    out_counts = torch.empty((total_toks,), dtype=torch.uint8, device="cuda")
    out_lse = torch.empty((total_toks,), dtype=torch.float32, device="cuda")

    for start in range(0, total_toks, logit_chunk):
        end = min(start + logit_chunk, total_toks)
        idx, vals, cnt, lse = logit_fn(
            flat_h[start:end], lm_head, MIN_K, MAX_K, CUM_PROB_TARGET
        )
        out_idx[start:end] = idx
        out_vals[start:end] = vals
        out_counts[start:end] = cnt
        out_lse[start:end] = lse

    return (
        out_idx.cpu().numpy(),
        out_vals.cpu().numpy(),
        out_counts.cpu().numpy(),
        out_lse.cpu().numpy(),
        batch_items,
        lengths,
    )


def pack_batch_rows_5090(
    all_idx: np.ndarray,
    all_vals: np.ndarray,
    all_counts: np.ndarray,
    all_lse: np.ndarray,
    batch_items: List[Tuple[str, int, List[int], float]],
    lengths: List[int],
) -> Tuple[List[Dict[str, Any]], int, int, float]:
    """Runs on CPU writer thread: applies variable-K mask in NumPy and packs 18-bit IDs."""
    rows: List[Dict[str, Any]] = []
    tok_offset = 0
    total_toks = 0
    total_k_sum = 0
    batch_bytes = 0.0

    for (src, overlap, toks, credit), L in zip(batch_items, lengths):
        end = tok_offset + L
        counts = all_counts[tok_offset:end]
        lse_slice = all_lse[tok_offset:end]
        idx_slice = all_idx[tok_offset:end]
        vals_slice = all_vals[tok_offset:end]

        mask = _ARANGE_MAX_K < counts[:, None]
        row_ids = idx_slice[mask].astype(np.uint32)
        row_logits = vals_slice[mask]

        rows.append({
            "source": src,
            "num_tokens": L,
            "overlap_len": overlap,
            "qwen_tokens": pack_18bit(np.asarray(toks, dtype=np.uint32)),
            "topk_counts": counts.tobytes(),
            "topk_ids": pack_18bit(row_ids),
            "topk_logits": row_logits.tobytes(),
            "logsumexp": lse_slice.tobytes(),
        })

        tok_offset = end
        total_toks += L
        total_k_sum += int(row_ids.size)
        batch_bytes += credit

    return rows, total_toks, total_k_sum, batch_bytes


def process_shard_5090(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    worker_id: str,
    gpu_info: str,
    dataset: str,
    shard_name: str,
    seq_len: int,
    stride: int,
    batch_tokens: int,
    logit_chunk: int,
    in_path: Path,
    out_prefix: Path,
) -> Tuple[int, float, int]:
    total_text_bytes = _get_total_text_bytes(in_path)
    schema = _build_schema_with_metadata(
        worker_id, gpu_info, "5090_optimized", dataset, shard_name, seq_len, stride
    )

    ckpt_path = out_prefix.with_suffix(".ckpt.json")

    def _part_path(idx: int) -> Path:
        return Path(f"{out_prefix}.part_{idx:04d}.parquet")

    start_doc_idx = 0
    part_idx = 0
    tokens_done_init = 0
    k_sum_init = 0
    bytes_done_init = 0.0
    prior_elapsed = 0.0

    if ckpt_path.is_file():
        try:
            with open(ckpt_path, "r", encoding="utf-8") as f:
                ckpt = json.load(f)
            start_doc_idx = int(ckpt["next_doc_idx"])
            part_idx = int(ckpt.get("next_part_idx", 0))
            tokens_done_init = int(ckpt["tokens_done"])
            k_sum_init = int(ckpt["k_sum"])
            bytes_done_init = float(ckpt["bytes_done"])
            prior_elapsed = float(ckpt.get("elapsed_sec", 0.0))
            resume_pct = min(99.9, (bytes_done_init / total_text_bytes) * 100.0)
            log(
                f"[Resume] {dataset}/{shard_name} from {resume_pct:.1f}% "
                f"(doc {start_doc_idx:,}, {tokens_done_init:,} toks, next part {part_idx:04d})"
            )
        except Exception as e:
            log(f"[Resume Warning] Ignoring invalid checkpoint {ckpt_path.name}: {e}")

    t0 = time.perf_counter()
    batch_q: queue.Queue = queue.Queue(maxsize=PREFETCH_BATCHES_5090)
    write_q: queue.Queue = queue.Queue(maxsize=PREFETCH_BATCHES_5090)
    errors: List[BaseException] = []
    stop_event = threading.Event()

    stats: Dict[str, Any] = {
        "tokens_done": tokens_done_init,
        "k_sum": k_sum_init,
        "bytes_done": bytes_done_init,
    }

    def _emit_sorted_batches(buf: List[Tuple[str, int, List[int], float]], next_doc_idx: int) -> None:
        buf.sort(key=lambda x: len(x[2]), reverse=True)
        batches: List[List[Tuple[str, int, List[int], float]]] = []
        cur_batch: List[Tuple[str, int, List[int], float]] = []
        cur_max = 0
        for item in buf:
            if stop_event.is_set():
                return
            L = len(item[2])
            new_max = max(cur_max, L)
            if cur_batch and ((len(cur_batch) + 1) * new_max > batch_tokens):
                batches.append(cur_batch)
                cur_batch = [item]
                cur_max = L
            else:
                cur_batch.append(item)
                cur_max = new_max
        if cur_batch:
            batches.append(cur_batch)

        for i, b in enumerate(batches):
            if stop_event.is_set():
                return
            boundary = next_doc_idx if (i == len(batches) - 1) else None
            batch_q.put((b, boundary))

    def producer_worker() -> None:
        try:
            win_buf: List[Tuple[str, int, List[int], float]] = []
            last_doc = start_doc_idx - 1
            for doc_idx, doc_items in iter_doc_windows_5090(
                in_path, tokenizer, seq_len, stride, start_doc_idx
            ):
                if stop_event.is_set():
                    break
                win_buf.extend(doc_items)
                last_doc = doc_idx
                if len(win_buf) >= SORT_BUFFER_WINDOWS_5090:
                    _emit_sorted_batches(win_buf, last_doc + 1)
                    win_buf.clear()
            if win_buf and not stop_event.is_set():
                _emit_sorted_batches(win_buf, last_doc + 1)
        except BaseException as e:
            errors.append(e)
            stop_event.set()
        finally:
            batch_q.put(None)

    def writer_worker() -> None:
        nonlocal part_idx
        row_buf: List[Dict[str, Any]] = []
        last_hb = t0
        last_ckpt_time = t0
        hb_thread: Optional[threading.Thread] = None

        cur_part_tmp = Path(f"{_part_path(part_idx)}.tmp")
        writer = pq.ParquetWriter(cur_part_tmp, schema, compression="zstd", compression_level=3)
        part_has_rows = False

        def _send_hb(payload: Dict[str, Any]) -> None:
            try:
                api_post("/api/distil/heartbeat", payload, timeout=3.0)
            except Exception as e:
                log(f"  [Heartbeat Warning] {e}")

        def _flush_rows() -> None:
            nonlocal part_has_rows
            if not row_buf:
                return
            table = pa.Table.from_pylist(row_buf, schema=schema)
            writer.write_table(table)
            row_buf.clear()
            pa.default_memory_pool().release_unused()
            part_has_rows = True

        def _commit_and_upload_part(next_doc_idx: int, is_final: bool = False) -> None:
            nonlocal writer, cur_part_tmp, part_idx, part_has_rows, last_ckpt_time
            _flush_rows()
            if not part_has_rows:
                return

            writer.close()
            final_part = _part_path(part_idx)
            os.replace(cur_part_tmp, final_part)

            now = time.perf_counter()
            pct = 100.0 if is_final else min(99.9, (stats["bytes_done"] / total_text_bytes) * 100.0)
            avg_k = stats["k_sum"] / max(stats["tokens_done"], 1)

            if not upload_part(
                dataset, shard_name, worker_id, gpu_info, part_idx, final_part, stats["tokens_done"], avg_k, pct
            ):
                raise RuntimeError(f"Failed to upload part {part_idx:04d} for {dataset}/{shard_name}")

            part_idx += 1
            if not is_final:
                ckpt_tmp = ckpt_path.with_suffix(".ckpt.json.tmp")
                with open(ckpt_tmp, "w", encoding="utf-8") as f:
                    json.dump({
                        "next_doc_idx": next_doc_idx,
                        "next_part_idx": part_idx,
                        "tokens_done": stats["tokens_done"],
                        "k_sum": stats["k_sum"],
                        "bytes_done": stats["bytes_done"],
                        "elapsed_sec": prior_elapsed + (now - t0),
                    }, f, indent=2)
                os.replace(ckpt_tmp, ckpt_path)

                cur_part_tmp = Path(f"{_part_path(part_idx)}.tmp")
                writer = pq.ParquetWriter(cur_part_tmp, schema, compression="zstd", compression_level=3)
                part_has_rows = False
                last_ckpt_time = time.perf_counter()

        last_boundary = start_doc_idx
        try:
            while True:
                item = write_q.get()
                if item is None:
                    break
                all_idx, all_vals, all_counts, all_lse, batch_items, lengths, boundary_doc = item
                if boundary_doc is not None:
                    last_boundary = boundary_doc
                rows, n_toks, n_k, n_bytes = pack_batch_rows_5090(
                    all_idx, all_vals, all_counts, all_lse, batch_items, lengths
                )
                row_buf.extend(rows)
                stats["tokens_done"] += n_toks
                stats["k_sum"] += n_k
                stats["bytes_done"] += n_bytes

                if len(row_buf) >= FLUSH_ROWS:
                    _flush_rows()

                now = time.perf_counter()
                if now - last_hb >= HEARTBEAT_INTERVAL_SEC:
                    session_elapsed = max(now - t0, 1e-6)
                    total_elapsed = prior_elapsed + session_elapsed
                    tps = (stats["tokens_done"] - tokens_done_init) / session_elapsed
                    avg_k = stats["k_sum"] / max(stats["tokens_done"], 1)
                    pct = min(99.9, (stats["bytes_done"] / total_text_bytes) * 100.0)
                    eta_sec = (total_elapsed * (100.0 - pct) / pct) if pct > 0.1 else None
                    eta_str = _fmt_eta(eta_sec) if eta_sec is not None else "--"
                    bar = _fmt_progress_bar(pct)
                    log(
                        f"  [{dataset}/{shard_name}] {bar} {pct:5.1f}% | "
                        f"{stats['tokens_done']:,} toks | {tps:,.0f} tok/s | avg_k={avg_k:.1f} | ETA {eta_str}"
                    )
                    if hb_thread is None or not hb_thread.is_alive():
                        payload = {
                            "worker_id": worker_id,
                            "worker_version": DISTIL_VERSION,
                            "gpu_info": gpu_info,
                            "dataset": dataset,
                            "shard_name": shard_name,
                            "status": "in_progress",
                            "tokens_done": stats["tokens_done"],
                            "tok_per_sec": round(tps, 1),
                            "avg_k": round(avg_k, 2),
                            "progress_pct": round(pct, 1),
                            "eta_sec": round(eta_sec, 1) if eta_sec is not None else None,
                            "health": collect_health(),
                        }
                        hb_thread = threading.Thread(target=_send_hb, args=(payload,), daemon=True)
                        hb_thread.start()
                    last_hb = now

                if boundary_doc is not None and (now - last_ckpt_time >= CHECKPOINT_INTERVAL_SEC):
                    _commit_and_upload_part(boundary_doc, is_final=False)

            if not errors:
                _commit_and_upload_part(last_boundary, is_final=True)
        except BaseException as e:
            errors.append(e)
            stop_event.set()
        finally:
            try:
                writer.close()
            except Exception:
                pass
            if cur_part_tmp.exists():
                try:
                    cur_part_tmp.unlink()
                except OSError:
                    pass

    prod_t = threading.Thread(target=producer_worker, daemon=True)
    write_t = threading.Thread(target=writer_worker, daemon=True)
    prod_t.start()
    write_t.start()

    try:
        while True:
            pkt = batch_q.get()
            if pkt is None or stop_event.is_set():
                break
            batch_items, boundary_doc = pkt
            gpu_result = distill_batch_gpu_5090(model, batch_items, logit_chunk)
            write_q.put((*gpu_result, boundary_doc))
    except BaseException as e:
        errors.append(e)
        stop_event.set()
    finally:
        write_q.put(None)
        prod_t.join()
        write_t.join()

    if errors:
        raise errors[0]

    if ckpt_path.exists():
        try:
            ckpt_path.unlink()
        except OSError:
            pass

    dt = max(prior_elapsed + (time.perf_counter() - t0), 1e-6)
    tokens_done = stats["tokens_done"]
    avg_k = stats["k_sum"] / max(tokens_done, 1)
    log(
        f"✓ Finished {dataset}/{shard_name}: {part_idx} part(s), {tokens_done:,} toks in {dt:.1f}s "
        f"({tokens_done / dt:,.0f} tok/s, avg_k={avg_k:.1f})"
    )
    return tokens_done, avg_k, part_idx


# ==============================================================================
# MAIN WORKER LOOP
# ==============================================================================
def main() -> None:
    if not torch.cuda.is_available():
        log("Error: CUDA GPU is required.")
        sys.exit(1)

    scratch = Path(SCRATCH_DIR)
    scratch.mkdir(parents=True, exist_ok=True)

    gpu_name, vram_gb, batch_tokens, logit_chunk = auto_tune_vram()
    is_5090 = "5090" in gpu_name
    worker_id = socket.gethostname()
    gpu_info = f"{gpu_name} ({vram_gb:.1f} GB)"

    model_dir = ensure_model_weights(MODEL_REPO_ID, MODEL_PATH)

    log(f"Loading Qwen teacher (BF16, sdpa, strict offline) from: {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tokenizer.model_max_length = int(1e9)
    model = load_teacher_model(model_dir, compile_transformer=(is_5090 and COMPILE_TRANSFORMER_5090))
    log(f"✓ Loaded {type(model).__name__} on {gpu_name}")

    mode_label = (
        "RTX 5090 Optimized (3-stage pipeline + compiled logit head)"
        if is_5090
        else "Standard (RTX 6000 / 4090 / default)"
    )
    log(f"Distil Version   : {DISTIL_VERSION}")
    log(f"Worker ID        : {worker_id} ({gpu_info})")
    log(f"Inference Mode   : {mode_label}")
    log(f"Server           : {SERVER_URL}")
    log(f"Dataset          : {ACTIVE_DATASET}")
    log(f"Storage Mode     : STREAMING PART UPLOAD ({scratch})")
    log(f"Auto Batch/Chunk : {batch_tokens} / {logit_chunk}")
    log(f"Part Upload      : every {CHECKPOINT_INTERVAL_SEC / 60:.0f} min")

    process_fn = process_shard_5090 if is_5090 else process_shard_standard

    try:
        while True:
            try:
                resp = api_post("/api/distil/claim", {
                    "worker_id": worker_id,
                    "worker_version": DISTIL_VERSION,
                    "gpu_info": gpu_info,
                    "dataset": ACTIVE_DATASET,
                })
            except Exception as e:
                log(f"[Claim Error] {e}. Retrying in 15s...")
                time.sleep(15)
                continue

            job = resp.get("job")
            if not job:
                log("No pending shards left. Waiting 60s...")
                time.sleep(60)
                continue

            dataset = job["dataset"]
            shard_name = job["shard_name"]
            seq_len = int(job["seq_len"])
            stride = int(job["stride"])

            log(f"▶ Claimed {dataset}/{shard_name} (win={seq_len}/{stride})")
            in_path = scratch / f"{dataset}__{shard_name}"
            base_name = os.path.splitext(shard_name)[0]
            out_prefix = scratch / f"{dataset}__{base_name}_p99_k{MAX_K}"

            if not in_path.is_file():
                if not download_shard(dataset, shard_name, in_path):
                    log("Failed to download input shard. Retrying in 30s...")
                    time.sleep(30)
                    continue

            try:
                tokens_done, avg_k, parts_done = process_fn(
                    model=model,
                    tokenizer=tokenizer,
                    worker_id=worker_id,
                    gpu_info=gpu_info,
                    dataset=dataset,
                    shard_name=shard_name,
                    seq_len=seq_len,
                    stride=stride,
                    batch_tokens=batch_tokens,
                    logit_chunk=logit_chunk,
                    in_path=in_path,
                    out_prefix=out_prefix,
                )
            except Exception as e:
                log(f"[Shard Error] {dataset}/{shard_name}: {e}. Retrying in 30s...")
                time.sleep(30)
                continue

            for attempt in range(1, 10):
                try:
                    api_post("/api/distil/complete", {
                        "worker_id": worker_id,
                        "dataset": dataset,
                        "shard_name": shard_name,
                        "tokens_done": tokens_done,
                        "avg_k": round(avg_k, 2),
                        "parts_done": parts_done,
                    }, timeout=30.0)
                    break
                except Exception as e:
                    log(f"[Complete Retry {attempt}/9] {dataset}/{shard_name}: {e}")
                    time.sleep(10)

            if in_path.exists():
                try:
                    in_path.unlink()
                except OSError:
                    pass

    except KeyboardInterrupt:
        log("Clean exit.")


if __name__ == "__main__":
    main()
