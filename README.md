# Qwen3-8B Distributed Distillation Pipeline

Distributed variable-K knowledge distillation pipeline for **Qwen3-8B-Base**. Coordinates heterogeneous GPUs (RTX PRO 6000, 5090, 4090) over HTTPS, compresses teacher logits to 18-bit packed Zstd Parquet shards (keeping candidates until $\sum P \ge 0.99$, $4 \le K \le 64$), and includes a visual shard inspector.

## Repository Files

| File | Role | Target Machine |
| :--- | :--- | :--- |
| `distil_server.py` | Standalone HTTPS job queue, live web monitor, and shard file server | Central host (Windows 11) |
| `distil.py` | Zero-argument GPU worker that claims, distills, and uploads shards | Any CUDA GPU worker (WSL2 / Linux) |
| `distil_inspector.py` | PyQt6 visual inspector for 18-bit packed distillation Parquet shards | Desktop (Windows / Linux) |
| `requirements.txt` | Python dependencies for **`distil.py`** (CUDA 12.8 PyTorch + HF + PyArrow) | GPU workers |

---

## 1. Server (`distil_server.py`)

Uses Python's standard library (`ThreadingHTTPServer` + `ssl`) with per-thread TLS handshakes, atomic `distil_jobs.json` state, and 30-minute auto-expiring worker leases. On startup, it scans the configured output directories and automatically marks any pre-existing `*_p99_k64.parquet` files as `done`.

### Setup & Run
1. Place valid TLS certificates (`fullchain.pem` and `privkey.pem`) in the repository directory.
2. Verify dataset paths in `DATASETS_CONFIG` at the top of `distil_server.py`.
3. Start the server:
   ```bash
   python distil_server.py --port 9012
   ```
   *(Optional: pass `--api-key <secret>` to require an `X-Distil-Key` header on all API calls.)*
4. Open the live dashboard at `https://<your-host>:9012/`.

### Endpoints
* `GET /` — Live web dashboard (dataset progress, active workers, requeue button)
* `GET /health` — Health check
* `GET /api/distil/status` — JSON queue state
* `GET /api/distil/input?dataset=...&shard=...` — Streams raw input `.parquet` to remote workers
* `POST /api/distil/claim` — Claims next pending shard (or resumes worker's existing lease)
* `POST /api/distil/heartbeat` — Extends lease and updates live token/speed metrics
* `POST /api/distil/complete` — Marks a local-disk shard complete
* `PUT /api/distil/upload?...` — Receives streaming distilled `.parquet` from remote workers, atomically saves it, and marks the shard `done`

---

## 2. Running `distil.py` on a New PC

`distil.py` runs strictly offline against a local copy of `Qwen3-8B-Base` and requires **no CLI arguments**. You do **not** need to copy any dataset shards to the new PC—the worker will pull input shards from `distil_server.py` over HTTPS and stream finished shards back automatically.

### Prerequisites
* NVIDIA GPU with CUDA drivers installed (Linux or WSL2).
* At least **50 GB of free disk space** (~16 GB for the `Qwen3-8B-Base` weights + ~30 GB scratch space in `~/.cache/qwen_distil_scratch` for active shards).

### Step-by-Step Setup
1. **Clone the repository:**
   ```bash
   git clone <your-repo-url> ~/distil
   cd ~/distil
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --extra-index-url [https://download.pytorch.org/whl/cu128](https://download.pytorch.org/whl/cu128) -r requirements.txt
   ```

3. **Place `Qwen3-8B-Base` at `~/models/Qwen3-8B-Base`:**
   * **Option A (Download from Hugging Face):**
     ```bash
     pip install huggingface_hub
     huggingface-cli download Qwen/Qwen3-8B-Base --local-dir ~/models/Qwen3-8B-Base
     ```
   * **Option B (Copy from an existing PC over LAN/SSH):**
     ```bash
     mkdir -p ~/models
     scp -r user@main-pc:~/models/Qwen3-8B-Base ~/models/
     ```

4. **Verify configuration (optional):**
   Check `SERVER_URL` and `ACTIVE_DATASET` at the top of `distil.py` (defaults to `https://sg.otiumcode.com:9012` and `danish_dynaword`).

5. **Start the worker:**
   ```bash
   python3 -u distil.py
   ```

### Automatic Behavior
* **Worker ID:** Reads `socket.gethostname()` from the OS.
* **VRAM Auto-Tuning:** Detects GPU memory on startup and selects batch/chunk sizes automatically:
  * >= 64 GB (RTX PRO 6000): `16384` batch tokens / `4096` logit chunk
  * >= 30 GB (RTX 5090): `12288` batch tokens / `2048` logit chunk
  * < 30 GB (RTX 4090): `4096` batch tokens / `1024` logit chunk
* **Storage Mode:**
  * **Local Disk:** If the configured `/mnt/c` and `/mnt/e` paths exist locally (e.g., WSL2 on the server host), reads/writes directly to disk and skips HTTP transfers.
  * **Remote HTTPS Push:** On any other PC, downloads the input shard to `~/.cache/qwen_distil_scratch`, distills it locally, and streams the finished `.parquet` back via `PUT /api/distil/upload` in a background thread while the GPU immediately claims the next shard. Local scratch files are deleted automatically after upload confirmation.

---

## 3. Inspector (`distil_inspector.py`)

GUI tool for verifying distilled Parquet shards, unpacking 18-bit token IDs, and inspecting per-token top-K probabilities and cumulative coverage.

```bash
python distil_inspector.py
```
*(Requires `PyQt6`, `numpy`, `pyarrow`, and `transformers` in the desktop environment.)*

---

## Output Parquet Schema

Each distilled shard is saved as `<shard_name>_p99_k64.parquet` (Zstd level 3) with exact 1-file-per-shard parity:

| Column | Type | Description |
| :--- | :--- | :--- |
| `source` | `string` | Document source identifier |
| `num_tokens` | `int32` | Number of tokens $N$ in the sequence window |
| `overlap_len` | `int32` | Leading overlap tokens from the previous stride window |
| `qwen_tokens` | `binary` | $[N]$ input token IDs, 18-bit packed (`lo16` + packed `hi2`) |
| `topk_counts` | `binary` | $[N]$ `uint8` count $K_i$ of stored candidates per token ($M = \sum K_i$) |
| `topk_ids` | `binary` | $[M]$ candidate token IDs, 18-bit packed (`lo16` + packed `hi2`) |
| `topk_logits` | `binary` | $[M]$ `float16` raw teacher logits for each kept candidate |
| `logsumexp` | `binary` | $[N]$ `float32` full-vocabulary $\log\sum\exp(z)$ for exact probability reconstruction |
