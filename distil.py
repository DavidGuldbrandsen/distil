from __future__ import annotations

import http.client
import json
import os
import socket
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ==============================================================================
# CONFIGURATION
# ==============================================================================
SERVER_URL = "https://sg.otiumcode.com:9012"
ACTIVE_DATASET = "danish_dynaword"
DISTIL_API_KEY = ""
INSECURE_TLS = False

MODEL_REPO_ID = "Qwen/Qwen3-8B-Base"
MODEL_PATH = os.path.expanduser("~/models/Qwen3-8B-Base")
SCRATCH_DIR = os.path.expanduser("~/.cache/qwen_distil_scratch")

MIN_K = 4
MAX_K = 64
CUM_PROB_TARGET = 0.99

HEARTBEAT_INTERVAL_SEC = 30.0
CHECKPOINT_INTERVAL_SEC = 3600.0      # Save checkpoint at least every 60 minutes
CHECKPOINT_INTERVAL_PCT = 10.0        # Save checkpoint at least every 10% progress
FLUSH_ROWS = 256
SORT_BUFFER_SIZE = 512
STREAM_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MB
UPLOAD_MAX_RETRIES = 30               # ~15 minutes of retry tolerance if server restarts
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


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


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


def load_teacher_model(model_dir: str) -> AutoModelForCausalLM:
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


def upload_shard(
    dataset: str,
    shard_name: str,
    worker_id: str,
    out_path: Path,
    tokens_done: int,
    avg_k: float,
) -> None:
    parsed = urllib.parse.urlparse(SERVER_URL)
    host = parsed.hostname or "localhost"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    qs = urllib.parse.urlencode({
        "dataset": dataset,
        "shard": shard_name,
        "worker_id": worker_id,
        "tokens_done": str(tokens_done),
        "avg_k": f"{avg_k:.2f}",
    })
    req_path = f"/api/distil/upload?{qs}"
    file_size = out_path.stat().st_size

    for attempt in range(1, UPLOAD_MAX_RETRIES + 1):
        conn = None
        try:
            t0 = time.perf_counter()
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

            with open(out_path, "rb") as f:
                while True:
                    chunk = f.read(STREAM_CHUNK_BYTES)
                    if not chunk:
                        break
                    conn.send(chunk)

            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            if resp.status == 200:
                dt = max(time.perf_counter() - t0, 1e-6)
                mbps = (file_size / (1024 ** 2)) / dt
                log(
                    f"[Upload Done] {dataset}/{shard_name} "
                    f"({file_size / (1024**3):.2f} GB @ {mbps:.1f} MB/s)"
                )
                if out_path.exists():
                    try:
                        out_path.unlink()
                    except OSError:
                        pass
                return
            raise RuntimeError(f"HTTP {resp.status}: {body}")
        except Exception as e:
            log(f"[Upload Retry {attempt}/{UPLOAD_MAX_RETRIES}] {dataset}/{shard_name}: {e}")
            time.sleep(min(10 * attempt, 30))
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    log(f"[Upload FAILED] {dataset}/{shard_name} kept at {out_path}")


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


def _merge_part_files(part_paths: List[Path], out_path: Path) -> None:
    """Combines checkpoint part files into the final output Parquet with low RAM usage."""
    if len(part_paths) == 1:
        os.replace(part_paths[0], out_path)
        return

    tmp_merged = out_path.with_suffix(".parquet.merge.tmp")
    writer = pq.ParquetWriter(tmp_merged, PARQUET_SCHEMA, compression="zstd", compression_level=3)
    try:
        for p in part_paths:
            pf = pq.ParquetFile(p)
            for rg in range(pf.metadata.num_row_groups):
                writer.write_table(pf.read_row_group(rg))
    finally:
        writer.close()

    os.replace(tmp_merged, out_path)
    for p in part_paths:
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass


def process_shard(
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
    out_path: Path,
) -> Tuple[int, float]:
    pf_meta = pq.ParquetFile(in_path)
    cols = pf_meta.schema_arrow.names
    text_col_idx = cols.index("text") if "text" in cols else 0
    total_text_bytes = max(
        sum(
            pf_meta.metadata.row_group(rg).column(text_col_idx).total_uncompressed_size
            for rg in range(pf_meta.metadata.num_row_groups)
        ),
        1,
    )
    del pf_meta

    ckpt_path = out_path.with_suffix(".ckpt.json")
    part_prefix = out_path.with_suffix("")

    def _part_path(idx: int) -> Path:
        return Path(f"{part_prefix}.part_{idx:04d}.parquet")

    # Attempt to resume from existing checkpoint
    start_doc_idx = 0
    part_idx = 0
    tokens_done = 0
    k_sum = 0
    bytes_done = 0.0
    prior_elapsed = 0.0
    part_files: List[Path] = []

    if ckpt_path.is_file():
        try:
            with open(ckpt_path, "r", encoding="utf-8") as f:
                ckpt = json.load(f)
            n_parts = int(ckpt.get("next_part_idx", 0))
            expected_parts = [_part_path(i) for i in range(n_parts)]
            if n_parts > 0 and all(p.is_file() for p in expected_parts):
                start_doc_idx = int(ckpt["next_doc_idx"])
                part_idx = n_parts
                tokens_done = int(ckpt["tokens_done"])
                k_sum = int(ckpt["k_sum"])
                bytes_done = float(ckpt["bytes_done"])
                prior_elapsed = float(ckpt.get("elapsed_sec", 0.0))
                part_files = expected_parts
                resume_pct = min(99.9, (bytes_done / total_text_bytes) * 100.0)
                log(
                    f"[Resume] {dataset}/{shard_name} from {resume_pct:.1f}% "
                    f"(doc {start_doc_idx:,}, {tokens_done:,} toks, {n_parts} saved part(s))"
                )
        except Exception as e:
            log(f"[Resume Warning] Ignoring invalid checkpoint {ckpt_path.name}: {e}")

    t0 = time.perf_counter()
    last_hb = t0
    last_ckpt_time = t0
    last_ckpt_pct = min(99.9, (bytes_done / total_text_bytes) * 100.0)
    session_tokens_start = tokens_done

    row_buf: List[Dict[str, Any]] = []
    batch_items: List[Tuple[str, int, List[int], float]] = []
    batch_max_len = 0
    hb_thread: Optional[threading.Thread] = None

    cur_part_tmp = Path(f"{_part_path(part_idx)}.tmp")
    writer = pq.ParquetWriter(cur_part_tmp, PARQUET_SCHEMA, compression="zstd", compression_level=3)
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
        table = pa.Table.from_pylist(row_buf, schema=PARQUET_SCHEMA)
        writer.write_table(table)
        row_buf.clear()
        part_has_rows = True

    def _save_checkpoint(next_doc_idx: int) -> None:
        nonlocal writer, cur_part_tmp, part_idx, part_has_rows, last_ckpt_time, last_ckpt_pct
        _flush_rows()
        if not part_has_rows:
            return

        writer.close()
        final_part = _part_path(part_idx)
        os.replace(cur_part_tmp, final_part)
        part_files.append(final_part)

        now = time.perf_counter()
        pct = min(99.9, (bytes_done / total_text_bytes) * 100.0)
        part_idx += 1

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

        log(
            f"[Checkpoint] {dataset}/{shard_name} saved {final_part.name} "
            f"at {pct:.1f}% (doc {next_doc_idx:,} | {tokens_done:,} toks)"
        )

        cur_part_tmp = Path(f"{_part_path(part_idx)}.tmp")
        writer = pq.ParquetWriter(cur_part_tmp, PARQUET_SCHEMA, compression="zstd", compression_level=3)
        part_has_rows = False
        last_ckpt_time = now
        last_ckpt_pct = pct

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
            eta_str = _fmt_eta(total_elapsed * (100.0 - pct) / pct) if pct > 0.1 else "--"
            bar = _fmt_progress_bar(pct)
            log(
                f"  [{dataset}/{shard_name}] {bar} {pct:5.1f}% | "
                f"{tokens_done:,} toks | {tps:,.0f} tok/s | avg_k={avg_k:.1f} | ETA {eta_str}"
            )
            if hb_thread is None or not hb_thread.is_alive():
                payload = {
                    "worker_id": worker_id,
                    "gpu_info": gpu_info,
                    "dataset": dataset,
                    "shard_name": shard_name,
                    "tokens_done": tokens_done,
                    "tok_per_sec": round(tps, 1),
                    "avg_k": round(avg_k, 2),
                    "progress_pct": round(pct, 1),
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

    try:
        for chunk_items, last_doc_idx in _iter_sorted_doc_chunks():
            for item in chunk_items:
                L = len(item[2])
                new_max = max(batch_max_len, L)
                if batch_items and ((len(batch_items) + 1) * new_max > batch_tokens):
                    _run_batch()
                    new_max = L
                batch_items.append(item)
                batch_max_len = new_max

            # Check if a checkpoint is due (only flush at clean document-chunk boundaries)
            now = time.perf_counter()
            pct = min(99.9, (bytes_done / total_text_bytes) * 100.0)
            if (now - last_ckpt_time >= CHECKPOINT_INTERVAL_SEC) or (pct - last_ckpt_pct >= CHECKPOINT_INTERVAL_PCT):
                _run_batch()
                _save_checkpoint(last_doc_idx + 1)

        _run_batch()
        _flush_rows()
    finally:
        writer.close()

    if part_has_rows or not part_files:
        final_part = _part_path(part_idx)
        os.replace(cur_part_tmp, final_part)
        part_files.append(final_part)
    elif cur_part_tmp.exists():
        try:
            cur_part_tmp.unlink()
        except OSError:
            pass

    if len(part_files) > 1:
        log(f"[Merge] Combining {len(part_files)} checkpoint parts for {dataset}/{shard_name}...")
    _merge_part_files(part_files, out_path)

    if ckpt_path.exists():
        try:
            ckpt_path.unlink()
        except OSError:
            pass

    dt = max(prior_elapsed + (time.perf_counter() - t0), 1e-6)
    avg_k = k_sum / max(tokens_done, 1)
    log(
        f"✓ Finished {dataset}/{shard_name}: {tokens_done:,} toks in {dt:.1f}s "
        f"({tokens_done / dt:,.0f} tok/s, avg_k={avg_k:.1f})"
    )
    return tokens_done, avg_k


def main() -> None:
    if not torch.cuda.is_available():
        log("Error: CUDA GPU is required.")
        sys.exit(1)

    scratch = Path(SCRATCH_DIR)
    scratch.mkdir(parents=True, exist_ok=True)

    gpu_name, vram_gb, batch_tokens, logit_chunk = auto_tune_vram()
    worker_id = socket.gethostname()
    gpu_info = f"{gpu_name} ({vram_gb:.1f} GB)"

    model_dir = ensure_model_weights(MODEL_REPO_ID, MODEL_PATH)

    log(f"Loading Qwen teacher (eager BF16, sdpa, strict offline) from: {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tokenizer.model_max_length = int(1e9)
    model = load_teacher_model(model_dir)
    log(f"✓ Loaded {type(model).__name__} on {gpu_name}")

    log(f"Worker ID        : {worker_id} ({gpu_info})")
    log(f"Server           : {SERVER_URL}")
    log(f"Dataset          : {ACTIVE_DATASET}")
    log(f"Storage Mode     : REMOTE HTTPS PUSH ({scratch})")
    log(f"Auto Batch/Chunk : {batch_tokens} / {logit_chunk}")
    log(f"Checkpoints      : every {CHECKPOINT_INTERVAL_PCT:.0f}% or {CHECKPOINT_INTERVAL_SEC / 60:.0f} min")

    upload_thread: Optional[threading.Thread] = None
    uploading_shard: Optional[str] = None

    try:
        while True:
            active_upload = uploading_shard if (upload_thread is not None and upload_thread.is_alive()) else None
            try:
                resp = api_post("/api/distil/claim", {
                    "worker_id": worker_id,
                    "gpu_info": gpu_info,
                    "dataset": ACTIVE_DATASET,
                    "exclude_shard": active_upload or "",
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
            out_path = scratch / f"{dataset}__{base_name}_p99_k{MAX_K}.parquet"

            if not in_path.is_file():
                if not download_shard(dataset, shard_name, in_path):
                    log("Failed to download input shard. Retrying in 30s...")
                    time.sleep(30)
                    continue

            tokens_done, avg_k = process_shard(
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
                out_path=out_path,
            )

            # Free input shard immediately to minimize scratch disk usage
            if in_path.exists():
                try:
                    in_path.unlink()
                except OSError:
                    pass

            # Wait for any previous background upload before starting the next
            if upload_thread is not None and upload_thread.is_alive():
                upload_thread.join()

            uploading_shard = shard_name
            upload_thread = threading.Thread(
                target=upload_shard,
                args=(dataset, shard_name, worker_id, out_path, tokens_done, avg_k),
                daemon=False,
            )
            upload_thread.start()

    except KeyboardInterrupt:
        log("Interrupted. Waiting for any active upload to finish...")
        if upload_thread is not None and upload_thread.is_alive():
            upload_thread.join()
        log("Clean exit.")


if __name__ == "__main__":
    main()
