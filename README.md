# llama-forkd

Zero-copy KV-cache branching daemon and leader-follower coding search over `llama.cpp` for a single consumer GPU (RTX 4090, 24 GB VRAM).

## Why

On a single consumer GPU, autoregressive decode at `batch=1` is memory-bandwidth-bound. For a dense model, reading the weights once can serve `B = 4..8` parallel reasoning branches for a fraction of the wall-clock cost of running them sequentially.

Stock `llama-server` duplicates shared prompt prefixes across concurrent slots: at `P = 16–20k` tokens, `B = 4` exhausts a 24 GB card's KV pool and re-prefills the prefix on every branch. `llama-forkd` wraps `libllama.so` directly and exposes `llama_memory_seq_cp` / `llama_memory_seq_rm` over a newline-delimited JSON protocol:

- `prefill` — evaluate a shared codebase/task prefix once into `seq 0`
- `fork` — zero-copy clone `seq 0` (or a surviving Round-1 leader) into `N` branch sequences in `< 5 ms`
- `extend` — append branch-specific prompts or test-failure feedback in-place
- `generate_batch` — lockstep batched decode with per-branch seeds, optional `branch_done` streaming events, and mid-decode `cancel` / `cancel_all` so CPU verifiers can abort remaining GPU branches the instant one candidate passes tests
- `prune` — immediately reclaim KV cells of losing branches

## Measured Results (Single RTX 4090, Devstral Small 2 24B `Q4_K_M`)

### 1. Aider Polyglot Python (first 12 exercises, 2-round budget, `git worktree` + `pytest`)

Comparing **B = 1 sequential** (greedy, up to 2 rounds) vs **B = 4 zero-copy leader-follower fork with streaming early-cancel** (if Round 1 fails, prune losers, extend the highest-scoring survivor's warm KV with its `pytest` error, and fork 4 parallel repairs):

| Exercise | Prefix tok | `B = 1` (2-rd) | `B = 4` zero-copy fork + early-cancel | Canceled |
|---|---:|---|---|---:|
| `affine-cipher` | 1,815 | FAIL (`36.8 s`, 2 rds) | **PASS** (`19.9 s`, 1 rd, `168 t/s`) | 1 |
| `beer-song` | 8,174 | PASS (`30.4 s`, 2 rds) | **PASS** (`18.2 s`, 1 rd, `148 t/s`) | 0 |
| `book-store` | 1,979 | FAIL (`43.9 s`, 2 rds) | **PASS** (`27.9 s`, 1 rd, `171 t/s`) | 0 |
| `bottle-song` | 1,701 | FAIL (`26.4 s`, 2 rds) | **PASS** (`36.6 s`, 2 rds, R2 fork `0.42 ms`) | 0 |
| `bowling` | 4,078 | FAIL (`45.9 s`, 2 rds) | FAIL (`58.9 s`, 2 rds) | 0 |
| `connect` | 1,172 | FAIL (`29.9 s`, 2 rds) | FAIL (`49.5 s`, 2 rds) | 0 |
| `dominoes` | 1,859 | FAIL (`32.3 s`, 2 rds) | **PASS** (`21.5 s`, 1 rd, `157 t/s`) | 1 |
| `dot-dsl` | 1,595 | FAIL (`33.6 s`, 2 rds) | **PASS** (`33.8 s`, 2 rds, R2 fork `0.34 ms`) | 0 |
| `food-chain` | 2,388 | FAIL (`31.9 s`, 2 rds) | **PASS** (`49.5 s`, 2 rds, R2 fork `0.51 ms`) | 0 |
| `forth` | 3,217 | FAIL (`34.5 s`, 2 rds) | FAIL (`56.4 s`, 2 rds) | 0 |
| `go-counting` | 1,726 | FAIL (`43.7 s`, 2 rds) | **PASS** (`27.4 s`, 1 rd, `164 t/s`) | 1 |
| `grade-school` | 2,215 | PASS (`12.3 s`, 1 rd) | **PASS** (`11.2 s`, 1 rd, `172 t/s`) | 2 |
| **TOTAL** | — | **2 / 12 (16.7%)** in `401.5 s` | **9 / 12 (75.0%)** in **`410.7 s` (+2.3% wall)** | 5 |

**4.5× more solves in virtually identical wall-clock time** (`+2.3%`): zero-copy batched decode + Round-1 hits avoiding Round 2 + streaming early-cancel offsetting the 4× branch width.

### 2. Zero-Copy Prefix Scaling (`llama_fork_bench`, `q8_0` KV, FlashAttention, 192 gen tok/branch)

| Model & Shared Prefix `P` | `B = 1` | `B = 4` | `B = 8` | `B = 8` vs `B = 1` |
|---|---:|---:|---:|---|
| **Devstral Small 2** (24B dense, `Q4_K_M`), `P = 4k` | `54.3 t/s` (`3.54 s`) | `189.2 t/s` (`4.06 s`) | **`351.6 t/s`** (`4.37 s`, fork `1.2 ms`) | **6.48× tok/s in 1.23× wall** |
| **Devstral Small 2** (24B dense, `Q4_K_M`), `P = 16k` | `45.0 t/s` (`4.27 s`) | `156.0 t/s` (`4.92 s`) | **`275.4 t/s`** (`5.58 s`, fork `4.4 ms`) | **6.12× tok/s in 1.31× wall** |
| **Devstral Small 2** (24B dense, `Q4_K_M`), `P = 32k` | `32.7 t/s` (`5.87 s`) | `118.8 t/s` (`6.46 s`) | **`209.5 t/s`** (`7.33 s`, fork `11.8 ms`) | **6.41× tok/s in 1.25× wall** |
| **Inkling 2 Mini** (26.4B MoE 3× loop, `IQ4_NL`), `P = 4k` | `67.1 t/s` (`2.86 s`) | `150.6 t/s` (`5.10 s`) | **`225.9 t/s`** (`6.80 s`, fork `2.0 ms`) | **3.37× tok/s in 2.38× wall** |
| **Inkling 2 Mini** (26.4B MoE 3× loop, `IQ4_NL`), `P = 16k` | `55.9 t/s` (`3.44 s`) | `101.5 t/s` (`7.57 s`) | **`148.0 t/s`** (`10.38 s`, fork `8.4 ms`) | **2.65× tok/s in 3.02× wall** |

## Quickstart

```bash
# 1. Build forkd against an existing llama.cpp checkout with libllama.so
LLAMA_CPP_DIR=/path/to/llama.cpp ./cpp/build.sh

# 2. Run unit tests (no GPU required)
uv run pytest

# 3. Run Aider Polyglot Python eval (B=1 vs B=4 zero-copy leader-follower + early cancel)
uv run llama-forkd-eval \
  --forkd ./cpp/forkd \
  --model /path/to/Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf \
  --polyglot-dir /path/to/polyglot-benchmark \
  --limit 12
```

## License

MIT — Hiina `<hiina@hiina.space>`
