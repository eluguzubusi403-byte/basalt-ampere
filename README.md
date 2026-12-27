<a id="en"></a>
# Amperite v0.11.0 — Basalt for NVIDIA Ampere (`sm_86`)

**English** | [فارسی](#fa)

> **Source correction.** The previous `main` commit `c9a83cb` mistakenly published the older `v0.7.1` source (`5a9ac471`). This tree replaces it with the actual running **Amperite `v0.11.0`** source snapshot: the engine binary `/home/admin/basalt-amperite/bin/basalt` reports `v0.11.0` (Release, built 2026-12-26 on this box).

**What this repository is:** the `sm_86` Amperite source snapshot that built and ran on the test server. It matches upstream [`Artiik373/amperite`](https://github.com/Artiik373/amperite) commit `7bef0be35f` (`mistral5: compact expert slots and native IQ dense execution`, 2026-12-25T10:23:05+01:00) except for one local compile fix in `amperite/sm86/models/mistral5/engine.cpp` (around line 2804: `reinterpret_cast<const unsigned long long*>` for `nat_grp_ptr_d` in `K::native_expert_grouped`). Upstream HEAD `3f3f20a743` is newer and is not the source/binary measured here. CMake project version is `0.11.0`.

**Repository cleanup:** only the root `README.md` remains as a Markdown file. All other `.md` files and obsolete documentation/benchmark images (`docs/assets/`, `docs/img/`) were removed. The tree contains no local build directories, binaries, logs, benchmark outputs, caches, or backups; source/UI images remain under `assets/`, `serve/web/`, and `src/platform/basalt.ico`.

> **Benchmark scope:** the single-card table below is **engine-level** `basalt-bench` output on one GPU at a time. The two-card tables are **HTTP server** measurements (`/v1/chat/completions`, different flags/contexts and prompt lengths). They are not directly comparable with each other.

## Hardware and software

| | |
|---|---|
| GPUs | NVIDIA GeForce **RTX 3060 12 GB** (GPU0, 28 SM, 170 W) + **RTX 3060 Ti 8 GB** (GPU1, 38 SM, 200 W) — Ampere `sm_86`; no P2P between the two GeForce cards on this host, two-card peer traffic uses pinned host memory |
| CPU | 2× Intel Xeon E5-2680 v4 — 28 physical cores / 56 threads, AVX2, no AVX-512 |
| RAM | **94 GiB** host RAM (~101.2 GB total) |
| Storage | NVMe SSD |
| OS | Ubuntu x86-64 |
| CUDA / driver | CUDA toolkit `13.5` (`/usr/local/cuda-13.5`, toolkit `13.5.37`), runtime `13.5`, driver `620.73.04` |
| Model packs tested | `Qwen4-35B-A3B-NVFP4.basalt` (~33 GiB), `Qwen3.8-FN-IQ3_S-mtp.basalt` (~83 GiB), `LeanQwen-35B-A3B-NVFP4.basalt` (~33 GiB, production/two-card HTTP) |
| Production service | `basalt-server` runs the LeanQwen pack with `--gpu 1,0 --gpu-mode peer --prefill 16384 --max-context 65536 --max-running 2 --drafter dflash2 --kv int8 --spec 12` on port `8391` |

The two single-card benchmarked/validated models are `Qwen4-35B-A3B-NVFP4` and `Qwen3.8-FN-IQ3_S-mtp`; `LeanQwen-35B-A3B-NVFP4` is the production pack and is additionally measured through the two-card HTTP path.

## Single-card engine benchmarks (v0.11.0)

Protocol on each card separately:

```bash
export CUDA_VISIBLE_DEVICES=0,1
export LD_LIBRARY_PATH=/usr/local/cuda-13.5/lib64
./bin/basalt-bench --model <pack> -p 128 -t conv -r 3 --seed 1 -o json \
  -- --gpu 0        # RTX 3060 12 GB; use --gpu 1 for RTX 3060 Ti 8 GB
```

Engine `v0.11.0` Release (`/home/admin/basalt-amperite/bin/basalt`; a rebuilt v0.11.0-compatible bench wrapper was pointed at it with `BASALT_BENCH_ENGINE`). JSON flags: context `8192`, KV `fp16`, speculation `8`, one slot; `pp128` = `engine_tok_s`, decode = `tg conv` `tok_s`. Values are mean ± sample standard deviation over 3 repetitions.

| Model / pack | GPU | Load weights / ready | pp128 (t/s) | Decode conv (t/s) | Accept | Draft len | Cache hit | VRAM expert cache | Reported `ram_experts_mib` | Slots |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B-NVFP4` | RTX 3060 12 GB (GPU0) | 6 s / 14 s (21.7 GiB) | 344.5 ± 23.6 | 116.1 ± 4.5 | 60.3% | 3.04 | 93.3% | 7.55 GiB (7729 MiB) | 11.57 GiB (11848 MiB) | 4580 |
| `Qwen4-35B-A3B-NVFP4` | RTX 3060 Ti 8 GB (GPU1) | 4 s / 11 s (21.7 GiB) | 297.2 ± 3.6 | 90.9 ± 4.1 | 60.0% | 2.91 | 75.2% | 3.58 GiB (3670 MiB) | 15.54 GiB (15909 MiB) | 2175 |
| `Qwen3.8-FN-IQ3_S-mtp` | RTX 3060 12 GB (GPU0) | 26 s / 39 s (54.5 GiB) | 106.9 ± 1.8 | 47.4 ± 1.9 | 70.5% | 2.22 | 60.7% | 5.52 GiB (5653 MiB) | 44.80 GiB (45875 MiB) | 2861 |
| `Qwen3.8-FN-IQ3_S-mtp` | RTX 3060 Ti 8 GB (GPU1) | 27 s / 35 s (52.4 GiB) | 103.9 ± 0.6 | 39.2 ± 0.8 | 75.7% | 2.22 | 34.7% | 1.52 GiB (1559 MiB) | 46.74 GiB (47859 MiB) | 779 |

- Load weights / ready are from the benchmark logs (`loading weights ... done` / `engine ready in`); the GiB value is what the benchmark reported loading. No expert spilled to SSD in any run (`spill_experts=0`).
- VRAM is tight after loading: `vram_free_mib` was 548 / 534 MiB for Qwen4 GPU0 / GPU1, and 834 / 830 MiB for Qwen3.8 GPU0 / GPU1.
- The engine's live placement line (`peer_tier`) reported: Qwen4 GPU0 7.5 GiB VRAM + 9.3 GiB RAM (45% / 55%), GPU1 3.6 + 13.3 GiB (21% / 79%); Qwen3.8 GPU0 5.5 + 41.3 GiB (12% / 88%), GPU1 1.5 + 45.3 GiB (3% / 97%); totals 16.9 GiB (Qwen4) and 46.8 GiB (Qwen3.8) in all. The table's `ram_experts_mib` column is the engine's reported RAM expert arena, not the live RAM figure.
- Qwen4 cache hit rate: GPU0 `92.8 / 93.8 / 93.3%`, GPU1 `74.7 / 75.7 / 75.1%`. Qwen3.8 cache hit rate: GPU0 `58.9 / 62.4 / 60.7%`, GPU1 `33.5 / 35.2 / 35.3%`.
- Qwen3.8's `engine_info.quant` is reported as `Unknown` by this v0.11.0 build (Qwen4 reports `NVFP4`); the named pack loads and runs normally.
- Raw per-run values (decode t/s | pp128 t/s):
  - Qwen4 GPU0: `115.038 / 112.167 / 121.028` | `363.014 / 352.550 / 318.000`
  - Qwen4 GPU1: `87.099 / 95.182 / 90.372` | `300.567 / 293.358 / 297.753`
  - Qwen3.8 GPU0: `47.245 / 45.490 / 49.372` | `104.950 / 107.287 / 108.384`
  - Qwen3.8 GPU1: `39.496 / 38.318 / 39.880` | `104.126 / 103.247 / 104.399`

## Comparison with measured v0.7.1 (single-card)

Baseline measured on the same host on 2026-12-26 with `/home/admin/basalt-cuda/bin/basalt` (`0.7.1` Release, source `5a9ac471`, bench wrapper commit `6a988e8084`) under the same `-p 128 -t conv -r 3 --seed 1` protocol. This is a measured-baseline comparison, not a same-binary A/B. The old root README's published numbers (e.g. `268 / 181 / 110 / 80`) were inconsistent with those measured v0.7.1 runs and are not used here.

| Model / GPU | v0.7.1 pp128 (t/s) | v0.11.0 pp128 (t/s) | Change | v0.7.1 decode (t/s) | v0.11.0 decode (t/s) | Change |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 / RTX 3060 12 GB (GPU0) | 186.4 ± 3.9 | 344.5 ± 23.6 | **+84.8%** | 61.9 ± 3.1 | 116.1 ± 4.5 | **+87.6%** |
| Qwen4 / RTX 3060 Ti 8 GB (GPU1) | 174.2 ± 4.2 | 297.2 ± 3.6 | **+70.6%** | 50.6 ± 0.5 | 90.9 ± 4.1 | **+79.6%** |
| Qwen3.8 / RTX 3060 12 GB (GPU0) | 113.8 ± 2.6 | 106.9 ± 1.8 | **-6.1%** | 42.0 ± 0.2 | 47.4 ± 1.9 | **+12.9%** |
| Qwen3.8 / RTX 3060 Ti 8 GB (GPU1) | 104.3 ± 5.3 | 103.9 ± 0.6 | **-0.4%** | 36.2 ± 0.7 | 39.2 ± 0.8 | **+8.3%** |

In short: v0.11.0 raises Qwen4 single-card decode by ~80–88% and pp128 by ~71–85%; Qwen3.8 decode improves ~8–13%, while prefill stays roughly flat (-6.1% on GPU0, -0.4% on GPU1). v0.7.1 resource logs for the same runs: expert-cache slots `4160 / 1790 / 3022 / 931`, VRAM cache `7021 / 3021 / 5963 / 1864 MiB`, cache hit rates `90.4 / 65.2 / 61.0 / 32.9%` (order: Qwen4 GPU0, Qwen4 GPU1, Qwen3.8 GPU0, Qwen3.8 GPU1).

## Two-card HTTP server measurements (v0.11.0)

These are **two-card HTTP API** measurements on the same host (`/v1/chat/completions`, `temperature=0`, non-streaming; numbers from server `timings`). They are not comparable to the single-card engine table above. Where GPU tests needed the production service stopped, `basalt-server` was restored afterwards. Decode medians are over 5 runs (Qwen4/LeanQwen v0.11.0) or 3 runs (Qwen3.8 and v0.7.1/Strata) with ~180–213-token prompts and `max_tokens=512`; prefill uses short prompts and prompts around 6.5k–7.3k tokens (6,517–7,316 tokens in these runs; the older v0.7.1/Strata 6k-word fixture was ~7.3k tokens).

| Model | v0.11.0 flags | Load weights / ready | Decode median (t/s) | Short prefill (t/s) | Prefill ~6.5k–7.3k tok (t/s) | GPU util mean GPU0 / GPU1 |
|---|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B (`NVFP4`) | `--gpu 1,0 --gpu-mode peer --prefill 16384 --max-context 65536 --max-running 2 --drafter dflash2 --kv int8 --spec 8` | 32.6 GiB in 12.8 s / ~25 s | 156.7 (runs 144.8–161.7) | 851.6 | 3560.7 (6,517 tok) | 83.6% / 96.9% |
| LeanQwen-35B-A3B (`NVFP4`, production) | same flags with `--spec 12` (systemd, port 8391) | 32.6 GiB in 13.7 s / not recorded | 160.1 (runs 157.7–169.2) | 906.1 | 3570.4 (6,517 tok) | 81.8% / 96.8% |
| Qwen3.8-Flash-Next (`IQ3_S-MTP`) | `--gpu 1,0 --gpu-mode peer --kv int8 --max-context 16384` | 63.2 GiB in 34.1 s / 50 s | 58.8 (runs 52.7–61.4) | 186.0 | 742.7 (7,316 tok) | — |

- **Qwen4-35B-A3B:** prefill buckets (tokens → t/s): `1,624 → 1542.9`, `4,983 → 3410.4`, `6,517 → 3560.7`, `10,235 → 4053.6`, `13,538 → 4310.6`, `20,713 → 4739.9`, `26,955 → 4874.9`, `43,108 → 5027.1`, `61,668 → 4923.0`. Needle-in-a-haystack at 27k and 41k tokens returned `ALPHA-7391`. Two fresh prompt slots decoded at median 113.5 t/s aggregate; two concurrent ~6.8k-token prefills gave 3381.2 t/s aggregate.
- **LeanQwen-35B-A3B (production, post-reboot):** prefill buckets: `1,589 → 2109.1`, `4,983 → 3357.1`, `6,517 → 3570.4`, `10,235 → 4023.7`, `13,277 → 4389.0`, `20,713 → 4825.2`, `26,955 → 5028.3`, `40,788 → 5334.4`, `57,173 → 5204.0`. Needle at 27k and 40.8k tokens returned `ALPHA-7391`. Two fresh prompt slots: median 122.6 t/s aggregate decode; two concurrent ~6.8k-token prefills: 3363.5 t/s aggregate.
- **Qwen3.8-Flash-Next:** prefill runs at ~7.3k tokens: `743.3 / 742.1 t/s`; decode during prefill median `62.3 t/s`. No long-context scaling or needle run was recorded for this run.

### Two-card HTTP comparison: v0.7.1 vs v0.11.0 vs Strata 0.2.35

For reference, the measured v0.7.1 two-card HTTP baseline (same host, 2026-12-26) and measured Strata 0.2.35 results on the same box:

| Model | Engine / note | Load | Decode median (t/s) | Short prefill (t/s) | Prefill ~6.5k–7.3k tok (t/s) |
|---|---|---:|---:|---:|---:|
| Qwen4-35B-A3B | Basalt v0.7.1 (`--kv int8 --max-context 16384 --gpu 1,0 --gpu-mode peer`, spec 8, 1 slot) | 23 s | 93.7 | 458.2 | 422.3 (7,288 tok) |
| Qwen4-35B-A3B | **Amperite v0.11.0** (table above; ctx 65536, 2 slots) | 12.8 s weights / ~25 s ready | **156.7** | **851.6** | **3560.7** (6,517 tok) |
| Qwen4-35B-A3B | Strata 0.2.35 Balanced (Q4-lite, different quantization) | 37 s | 76.4 | 280.4 | 1269.9 (~7.3k tok) |
| LeanQwen-35B-A3B | Basalt v0.7.1 (same flags as Qwen4 v0.7.1) | 22 s | 78.6 | 437.3 | 421.6 (7,286 tok) |
| LeanQwen-35B-A3B | **Amperite v0.11.0** production (ctx 65536, 2 slots, spec 12) | 13.7 s weights / n/r | **160.1** | **906.1** | **3570.4** (6,517 tok) |
| Qwen3.8-Flash-Next | Basalt v0.7.1 (`--kv int8 --max-context 16384 --gpu 1,0 --gpu-mode peer`, spec 8, 1 slot) | 40 s | 55.5 | 191.3 | 721.6 (7,317 tok) |
| Qwen3.8-Flash-Next | **Amperite v0.11.0** (`--kv int8 --max-context 16384`, default spec 8, 1 slot) | 34.1 s weights / 50 s ready | **58.8** | 186.0 | 742.7 (7,316 tok) |
| Qwen3.8-Flash-Next | Strata 0.2.35 IQ3_S | 71 s | 44.8 | 159.7 | **1051.7** (7,317 tok) |
| Inkling 2 Mini | Strata 0.2.35 SQ-20 (no Basalt run for comparison; draft off, probe 1.00×) | 137 s | 29.1 | 230.9 | 134.1 (9,027 tok) |

- **v0.11.0 vs v0.7.1 (two-card HTTP):** Qwen4 decode `93.7 → 156.7 t/s` (**+67.2%**), 6k-word prefill `422.3 → 3560.7 t/s` (**~8.4×**); LeanQwen decode `78.6 → 160.1 t/s` (**+103.7%**), prefill `421.6 → 3570.4 t/s` (**~8.5×**); Qwen3.8 decode `55.5 → 58.8 t/s` (**+5.9%**), 6k-word prefill `721.6 → 742.7 t/s` (**+2.9%**), short prefill `191.3 → 186.0 t/s` (-2.8%), and load `40 → 50 s` to ready.
- **v0.11.0 vs Strata 0.2.35:** Qwen4 v0.11.0 is faster in load, decode, and 6k prefill, but the Strata Qwen4 pack is a different quantization (`Balanced`/Q4-lite), so that row is not quantization-matched. Qwen3.8 v0.11.0 is faster to load and decode and faster on short prefill, while Strata is still faster at the 6k-word prefill (`1051.7` vs `742.7 t/s`).
- **Caveats:** v0.11.0 Qwen4/LeanQwen runs used `--max-context 65536`, `--max-running 2` and a 6,517-token prompt bucket, whereas the v0.7.1/Strata runs used a 6k-word prompt (~7.3k tokens) with `--max-context 16384` (and Strata's own auto-drafting); the Qwen3.8 v0.11.0 run used `--max-context 16384` with 7,316 tokens, making it the closest direct comparison. Prompts differ in exact content between the scripts, so decode medians are comparative across engines, not identical-output A/B runs.

## Build on Ampere

Requirements: NVIDIA Ampere `sm_86` (RTX 30 / A-series; other GPUs are refused), CUDA 13.5 (`/usr/local/cuda-13.5`), CMake 3.24+ (3.30+ for presets), Ninja, GCC 13+ on Linux (VS 2022 on Windows), and Python 3.12–3.14 with `uv` for the server Python environment.

```bash
export CUDA_HOME=/usr/local/cuda-13.5
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DBASALT_MODELS="mistral5;qwen4exp;museglimmer" \
  -DBASALT_BUILD_BENCH=OFF
cmake --build build -j 3 --target basalt
uv sync            # creates .venv with the server's Python dependencies
```

`cmake/target_arch.cmake` enforces `sm_86`; CUDA is found through `CUDA_HOME`/`nvcc`. The running build used the options above and the resulting binary is `bin/basalt` (`v0.11.0`). Note: on this box a full all-target build hit a compile error in `basalt-gguf` (`src/artifact/gguf_reader.cpp:44`, `basalt::TensorInfo` passed to `block_geometry(uint32_t, ...)`), while `--target basalt` builds successfully; build the `basalt` target explicitly. Because `BASALT_BUILD_BENCH=OFF` here, the `basalt-bench` wrapper used for the measurements was rebuilt separately and pointed at that `bin/basalt` via `BASALT_BENCH_ENGINE`.

## Run

```bash
export CUDA_VISIBLE_DEVICES=0,1
export LD_LIBRARY_PATH=/usr/local/cuda-13.5/lib64
export BASALT_HC_WCACHE=1

# Two-card replacement for the production service (peer mode; GPU1 = RTX 3060 Ti 8 GB is logical main, GPU0 = 12 GB peer)
./bin/basalt serve \
  --model /home/admin/models/LeanQwen-35B-A3B-NVFP4.basalt \
  --gpu 1,0 --gpu-mode peer --prefill 16384 --max-context 65536 \
  --max-running 2 --drafter dflash2 --kv int8 --spec 12 \
  --host 0.0.0.0 --port 8391

# Single-card engine benchmark example (with the separately built v0.11.0 bench wrapper; use --gpu 0 or --gpu 1)
./bin/basalt-bench --model /home/admin/models/Qwen4-35B-A3B-NVFP4.basalt \
  -p 128 -t conv -r 3 --seed 1 -o json -- --gpu 0
```

The tested production service is `/etc/systemd/system/basalt-server.service` with the environment variables above; after benchmark runs it was restored and `/health` reported `loaded: true` on port `8391`.

## Using the API

The server exposes OpenAI-compatible endpoints (`/v1/chat/completions`, `/v1/models`, `/health`) and an Anthropic-compatible `/v1/messages` endpoint, plus the bundled web UI. The model id is whatever `/v1/models` reports (for the production LeanQwen service it is `hf`).

```bash
curl -s http://127.0.0.1:8391/health
curl -s http://127.0.0.1:8391/v1/models

curl -s http://127.0.0.1:8391/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Explain a B-tree."}],
       "max_tokens":256,"temperature":0.6}'
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8391/v1", api_key="none")
response = client.chat.completions.create(
    model="Qwen4-35B-A3B",   # use the id returned by /v1/models
    messages=[{"role": "user", "content": "Explain a B-tree."}],
)
print(response.choices[0].message.content)
```

There is no API key by default; start the server with `--api-key` (or `--api-key-file`) if it is reachable by untrusted clients. From another machine, bind `--host 0.0.0.0` and use `http://<server-ip>:8391/v1`.

## Known limitations

- Only `sm_86` is built/tested here (Ubuntu x86-64). Windows, more than two GPUs, RTX 50-series cards, and `--gpu-mode tensor` were not validated on this box; upstream v0.11.0 tensor mode targets `sm_120` hardware.
- VRAM is tight. After single-card load, free VRAM was 0.5–0.8 GiB; with the two-card production model loaded, GPU0 sits around `11409 / 12288 MiB` and GPU1 around `7299 / 8192 MiB`.
- Decode speed depends strongly on expert cache hit rate and placement: Qwen4 hit 93.3% on GPU0 vs 75.2% on GPU1; Qwen3.8 keeps most experts in host RAM (live split 41.3 / 45.3 GiB; reported `ram_experts_mib` arena 44.8 / 46.7 GiB) with a small VRAM cache (5.5 / 1.5 GiB) and hit only 60.7% / 34.7%.
- The two GeForce cards have no P2P on this host; peer mode exchanges data through pinned host memory. `basalt-gguf` is not buildable on this snapshot with the default compiler (`gguf_reader.cpp:44`), so build the `basalt` target explicitly.
- `Mistral 5 Nano` and `Muse Glimmer 1.5` are present in the source/build but are not part of these two-model single-card benchmarks; on this box the current Mistral 5 pack could only load on GPU0 (12 GB), not GPU1 (8 GB).
- The v0.7.1 baseline above replaces the inconsistent numbers in the previous root README; single-card engine numbers and two-card HTTP numbers are different methodologies and should be read separately.

## Credits and license

Amperite is a fork of [Basalt](https://github.com/jesdga95/basalt) (MIT) by Jesús Gulfo, forked via [Adamant](https://github.com/nixcat-dev/adamant) and [Strata](https://github.com/Niko1221/Strata), maintained upstream at [Artiik373/amperite](https://github.com/Artiik373/amperite). Kernels and methods are adapted from [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp), [Infernix](https://github.com/Wallawalla47/Infernix), [NInfer](https://github.com/Neroued/ninfer), [QTIP](https://arxiv.org/abs/2406.11235) / [exllamav3](https://github.com/turboderp-org/exllamav3), [MS (Mad Shift)](https://doi.org/10.5281/zenodo.24145285), and [LoopCD](https://arxiv.org/abs/2610.02185). See [`LICENSE`](LICENSE) (MIT) and [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES).

---

<a id="fa"></a>
# Amperite نسخهٔ 0.11.0 — Basalt برای NVIDIA Ampere (`sm_86`)

[English](#en) | **فارسی**

> **اصلاح سورس:** کامیت قبلی `main` یعنی `c9a83cb` به‌اشتباه سورس نسخهٔ قدیمی `v0.7.1` (از `5a9ac471`) را منتشر کرده بود. این درخت جایگزین آن با snapshot واقعی سورس **Amperite `v0.11.0`** در حال اجراست؛ باینری موتور `/home/admin/basalt-amperite/bin/basalt` نسخهٔ `v0.11.0` را گزارش می‌دهد (Release، ساخته‌شده در ۲۰۲۶-۱۲-۲۶ روی همین سرور).

**این مخزن چیست:** snapshot سورس Amperite برای `sm_86` که روی سرور تست build و اجرا شده است. این درخت با upstream [`Artiik373/amperite`](https://github.com/Artiik373/amperite) کامیت `7bef0be35f` (`mistral5: compact expert slots and native IQ dense execution`، ۲۰۲۶-۱۲-۲۵) یکسان است، به‌جز یک اصلاح کامپایل محلی در `amperite/sm86/models/mistral5/engine.cpp` (حدود خط ۲۸۰۴: استفاده از `reinterpret_cast<const unsigned long long*>` برای `nat_grp_ptr_d` در `K::native_expert_grouped`). HEAD فعلی upstream یعنی `3f3f20a743` جدیدتر است و سورس/باینری اندازه‌گیری‌شدهٔ اینجا نیست. نسخهٔ CMake پروژه `0.11.0` است.

**پاکسازی مخزن:** فقط `README.md` ریشه به‌عنوان فایل Markdown باقی مانده است. بقیهٔ فایل‌های `.md` و تصاویر مستندات/بنچمارک منسوخ (`docs/assets/` و `docs/img/`) حذف شدند. درخت شامل build محلی، باینری، لاگ، خروجی بنچمارک، کش یا backup نیست؛ تصاویر موردنیاز سورس/رابط کاربری در `assets/`، `serve/web/` و `src/platform/basalt.ico` باقی مانده‌اند.

> **دامنهٔ بنچمارک‌ها:** جدول تک‌کارت زیر خروجی **سطح موتور** از `basalt-bench` روی هر کارت به‌صورت جداگانه است. جدول‌های دوکارت اندازه‌گیری **سرور HTTP** (`/v1/chat/completions` با فلگ‌ها/context و طول پرامپت متفاوت) هستند و مستقیماً با جدول تک‌کارت قابل مقایسه نیستند.

## سخت‌افزار و نرم‌افزار

| | |
|---|---|
| کارت‌های گرافیک | NVIDIA GeForce **RTX 3060 12 GB** (GPU0، ۲۸ SM، ۱۷۰ وات) + **RTX 3060 Ti 8 GB** (GPU1، ۳۸ SM، ۲۰۰ وات) — Ampere `sm_86`؛ روی این سیستم P2P بین دو کارت GeForce برقرار نیست و تبادل دوکارتی peer از pinned host RAM انجام می‌شود |
| CPU | ۲× Intel Xeon E5-2680 v4 — ۲۸ هسته فیزیکی / ۵۶ رشته، AVX2، بدون AVX-512 |
| RAM | **۹۴ GiB** حافظهٔ میزبان (حدود ۱۰۱.۲ گیگابایت کل) |
| ذخیره‌سازی | NVMe SSD |
| سیستم‌عامل | Ubuntu x86-64 |
| CUDA / درایور | CUDA toolkit `13.5` (`/usr/local/cuda-13.5`، toolkit `13.5.37`)، runtime `13.5`، درایور `620.73.04` |
| پک‌های تست‌شده | `Qwen4-35B-A3B-NVFP4.basalt` (~۳۳ GiB)، `Qwen3.8-FN-IQ3_S-mtp.basalt` (~۸۳ GiB)، `LeanQwen-35B-A3B-NVFP4.basalt` (~۳۳ GiB، پروداکشن/HTTP دوکارتی) |
| سرویس پروداکشن | `basalt-server` پک LeanQwen را با `--gpu 1,0 --gpu-mode peer --prefill 16384 --max-context 65536 --max-running 2 --drafter dflash2 --kv int8 --spec 12` روی پورت `8391` اجرا می‌کند |

دو مدل اعتبارسنجی‌شده در بنچمارک تک‌کارت `Qwen4-35B-A3B-NVFP4` و `Qwen3.8-FN-IQ3_S-mtp` هستند؛ `LeanQwen-35B-A3B-NVFP4` پک پروداکشن است و علاوه بر آن از مسیر HTTP دوکارتی اندازه‌گیری شده است.

## بنچمارک‌های تک‌کارت موتور (v0.11.0)

پروتکل روی هر کارت به‌صورت جداگانه:

```bash
export CUDA_VISIBLE_DEVICES=0,1
export LD_LIBRARY_PATH=/usr/local/cuda-13.5/lib64
./bin/basalt-bench --model <pack> -p 128 -t conv -r 3 --seed 1 -o json \
  -- --gpu 0        # RTX 3060 12 GB؛ برای RTX 3060 Ti 8 GB از --gpu 1 استفاده کنید
```

موتور `v0.11.0` Release (`/home/admin/basalt-amperite/bin/basalt`؛ یک wrapper سازگار با v0.11.0 از طریق `BASALT_BENCH_ENGINE` به همین موتور وصل بود). فلگ‌های JSON: context برابر `8192`، KV برابر `fp16`، speculation برابر `8`، یک اسلات؛ `pp128` = `engine_tok_s` و decode = `tg conv` `tok_s`. مقادیر میانگین ± انحراف معیار نمونه در ۳ تکرار هستند.

| مدل / پک | کارت | لود وزن / آماده | pp128 (t/s) | Decode conv (t/s) | پذیرش | طول draft | نرخ hit کش | کش expert در VRAM | مقدار گزارش‌شدهٔ `ram_experts_mib` | اسلات‌ها |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B-NVFP4` | RTX 3060 12 GB (GPU0) | ۶ / ۱۴ ثانیه (۲۱.۷ GiB) | 344.5 ± 23.6 | 116.1 ± 4.5 | 60.3% | 3.04 | 93.3% | 7.55 GiB (7729 MiB) | 11.57 GiB (11848 MiB) | 4580 |
| `Qwen4-35B-A3B-NVFP4` | RTX 3060 Ti 8 GB (GPU1) | ۴ / ۱۱ ثانیه (۲۱.۷ GiB) | 297.2 ± 3.6 | 90.9 ± 4.1 | 60.0% | 2.91 | 75.2% | 3.58 GiB (3670 MiB) | 15.54 GiB (15909 MiB) | 2175 |
| `Qwen3.8-FN-IQ3_S-mtp` | RTX 3060 12 GB (GPU0) | ۲۶ / ۳۹ ثانیه (۵۴.۵ GiB) | 106.9 ± 1.8 | 47.4 ± 1.9 | 70.5% | 2.22 | 60.7% | 5.52 GiB (5653 MiB) | 44.80 GiB (45875 MiB) | 2861 |
| `Qwen3.8-FN-IQ3_S-mtp` | RTX 3060 Ti 8 GB (GPU1) | ۲۷ / ۳۵ ثانیه (۵۲.۴ GiB) | 103.9 ± 0.6 | 39.2 ± 0.8 | 75.7% | 2.22 | 34.7% | 1.52 GiB (1559 MiB) | 46.74 GiB (47859 MiB) | 779 |

- لود وزن / آماده از لاگ بنچمارک (`loading weights ... done` و `engine ready in`) است؛ مقدار GiB همان چیزی است که بنچمارک گزارش کرده. در هیچ اجرایی expert روی SSD نیفتاد (`spill_experts=0`).
- VRAM پس از لود تنگ است: `vram_free_mib` برای Qwen4 روی GPU0/GPU1 برابر 548/534 MiB و برای Qwen3.8 برابر 834/830 MiB بود.
- خط جای‌گیری زندهٔ موتور (`peer_tier`) این بود: Qwen4 روی GPU0 برابر ۷.۵ GiB VRAM + ۹.۳ GiB RAM (۴۵٪ / ۵۵٪) و روی GPU1 برابر ۳.۶ + ۱۳.۳ GiB (۲۱٪ / ۷۹٪)؛ Qwen3.8 روی GPU0 برابر ۵.۵ + ۴۱.۳ GiB (۱۲٪ / ۸۸٪) و روی GPU1 برابر ۱.۵ + ۴۵.۳ GiB (۳٪ / ۹۷٪)؛ مجموعاً ۱۶.۹ GiB (Qwen4) و ۴۶.۸ GiB (Qwen3.8) در کل. ستون `ram_experts_mib` جدول همان مقدار گزارش‌شدهٔ موتور برای حافظهٔ expert در RAM است، نه مقدار زندهٔ RAM.
- نرخ hit کش Qwen4: GPU0 برابر `92.8 / 93.8 / 93.3%` و GPU1 برابر `74.7 / 75.7 / 75.1%`. نرخ hit کش Qwen3.8: GPU0 برابر `58.9 / 62.4 / 60.7%` و GPU1 برابر `33.5 / 35.2 / 35.3%`.
- در این بیلد v0.11.0 مقدار `engine_info.quant` برای Qwen3.8 برابر `Unknown` گزارش می‌شود (Qwen4 برابر `NVFP4`)؛ پک نام‌برده عادی لود و اجرا می‌شود.
- مقادیر خام هر اجرا (decode بر حسب t/s | pp128 بر حسب t/s):
  - Qwen4 GPU0: `115.038 / 112.167 / 121.028` | `363.014 / 352.550 / 318.000`
  - Qwen4 GPU1: `87.099 / 95.182 / 90.372` | `300.567 / 293.358 / 297.753`
  - Qwen3.8 GPU0: `47.245 / 45.490 / 49.372` | `104.950 / 107.287 / 108.384`
  - Qwen3.8 GPU1: `39.496 / 38.318 / 39.880` | `104.126 / 103.247 / 104.399`

## مقایسه با v0.7.1 اندازه‌گیری‌شده (تک‌کارت)

خط پایه در همان روز ۲۰۲۶-۱۲-۲۶ روی همین سرور با `/home/admin/basalt-cuda/bin/basalt` (`0.7.1` Release، سورس `5a9ac471`، wrapper با commit `6a988e8084`) و با همان پروتکل `-p 128 -t conv -r 3 --seed 1` اندازه‌گیری شد. این مقایسه با خط پایهٔ اندازه‌گیری‌شده است، نه A/B با یک باینری واحد. اعداد منتشرشدهٔ README قدیمی (مثلاً `268 / 181 / 110 / 80`) با اجراهای واقعی v0.7.1 ناسازگار بودند و اینجا مبنا قرار نگرفته‌اند.

| مدل / کارت | pp128 در v0.7.1 | pp128 در v0.11.0 | تغییر | Decode در v0.7.1 | Decode در v0.11.0 | تغییر |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 / RTX 3060 12 GB (GPU0) | 186.4 ± 3.9 | 344.5 ± 23.6 | **+84.8%** | 61.9 ± 3.1 | 116.1 ± 4.5 | **+87.6%** |
| Qwen4 / RTX 3060 Ti 8 GB (GPU1) | 174.2 ± 4.2 | 297.2 ± 3.6 | **+70.6%** | 50.6 ± 0.5 | 90.9 ± 4.1 | **+79.6%** |
| Qwen3.8 / RTX 3060 12 GB (GPU0) | 113.8 ± 2.6 | 106.9 ± 1.8 | **-6.1%** | 42.0 ± 0.2 | 47.4 ± 1.9 | **+12.9%** |
| Qwen3.8 / RTX 3060 Ti 8 GB (GPU1) | 104.3 ± 5.3 | 103.9 ± 0.6 | **-0.4%** | 36.2 ± 0.7 | 39.2 ± 0.8 | **+8.3%** |

خلاصه: v0.11.0 در Qwen4 تک‌کارت decode را حدود ۸۰ تا ۸۸ درصد و pp128 را حدود ۷۱ تا ۸۵ درصد بهتر کرده است؛ Qwen3.8 در decode حدود ۸ تا ۱۳ درصد بهتر شده و prefill تقریباً ثابت مانده است (GPU0 حدود ۶.۱٪ کمتر، GPU1 حدود ۰.۴٪ کمتر). منابع v0.7.1 در همین اجراها: اسلات‌های کش expert `4160 / 1790 / 3022 / 931`، کش VRAM `7021 / 3021 / 5963 / 1864 MiB` و نرخ hit `90.4 / 65.2 / 61.0 / 32.9%` (به‌ترتیب Qwen4 GPU0، Qwen4 GPU1، Qwen3.8 GPU0، Qwen3.8 GPU1).

## اندازه‌گیری‌های HTTP دوکارتی سرور (v0.11.0)

این اعداد **HTTP API دوکارتی** روی همین سرور هستند (`/v1/chat/completions`، `temperature=0`، غیراستریم؛ اعداد از `timings` سرور). اینها با جدول تک‌کارت سطح موتور قابل مقایسه نیستند. هرجا تست GPU نیاز به توقف سرویس پروداکشن داشت، `basalt-server` پس از آن دوباره فعال شد. میانهٔ decode روی ۵ اجرا (Qwen4/LeanQwen در v0.11.0) یا ۳ اجرا (Qwen3.8 و v0.7.1/Strata) با پرامپت‌های حدود ۱۸۰ تا ۲۱۳ توکن و `max_tokens=512` است؛ prefill با پرامپت کوتاه و پرامپت‌های حدود ۶.۵k تا ۷.۳k توکن اندازه‌گیری شده است (در این اجراها ۶٬۵۱۷ تا ۷٬۳۱۶ توکن؛ فیکسچر ۶۰۰۰ کلمه‌ای قدیمی/Strata حدود ۷.۳k توکن بود).

| مدل | فلگ‌های v0.11.0 | لود وزن / آماده | میانه Decode (t/s) | Prefill کوتاه (t/s) | Prefill ~۶.۵k–۷.۳k توکن (t/s) | میانگین مصرف GPU0 / GPU1 |
|---|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B (`NVFP4`) | `--gpu 1,0 --gpu-mode peer --prefill 16384 --max-context 65536 --max-running 2 --drafter dflash2 --kv int8 --spec 8` | ۳۲.۶ GiB در ۱۲.۸ ثانیه / ~۲۵ ثانیه | 156.7 (اجراها 144.8–161.7) | 851.6 | 3560.7 (۶٬۵۱۷ توکن) | 83.6% / 96.9% |
| LeanQwen-35B-A3B (`NVFP4`، پروداکشن) | همان فلگ‌ها با `--spec 12` (systemd، پورت 8391) | ۳۲.۶ GiB در ۱۳.۷ ثانیه / ثبت نشده | 160.1 (اجراها 157.7–169.2) | 906.1 | 3570.4 (۶٬۵۱۷ توکن) | 81.8% / 96.8% |
| Qwen3.8-Flash-Next (`IQ3_S-MTP`) | `--gpu 1,0 --gpu-mode peer --kv int8 --max-context 16384` | ۶۳.۲ GiB در ۳۴.۱ ثانیه / ۵۰ ثانیه | 58.8 (اجراها 52.7–61.4) | 186.0 | 742.7 (۷٬۳۱۶ توکن) | — |

- **Qwen4-35B-A3B:** سطل‌های prefill (توکن ← t/s): `1,624 → 1542.9`، `4,983 → 3410.4`، `6,517 → 3560.7`، `10,235 → 4053.6`، `13,538 → 4310.6`، `20,713 → 4739.9`، `26,955 → 4874.9`، `43,108 → 5027.1`، `61,668 → 4923.0`. تست سوزن در انبار کاه در ۲۷k و ۴۱k توکن کد `ALPHA-7391` را دقیق برگرداند. دو اسلات با پرامپت تازه در decode میانهٔ تجمعی 113.5 t/s دادند؛ دو prefill هم‌زمان ~۶.۸k توکنی 3381.2 t/s تجمعی دادند.
- **LeanQwen-35B-A3B (پروداکشن، پس از ریبوت):** سطل‌های prefill: `1,589 → 2109.1`، `4,983 → 3357.1`، `6,517 → 3570.4`، `10,235 → 4023.7`، `13,277 → 4389.0`، `20,713 → 4825.2`، `26,955 → 5028.3`، `40,788 → 5334.4`، `57,173 → 5204.0`. تست سوزن در ۲۷k و ۴۰.۸k توکن کد `ALPHA-7391` را برگرداند. دو اسلات با پرامپت تازه: میانهٔ 122.6 t/s تجمعی decode؛ دو prefill هم‌زمان ~۶.۸k توکنی: 3363.5 t/s تجمعی.
- **Qwen3.8-Flash-Next:** اجراهای prefill حدود ۷.۳k توکن: `743.3 / 742.1 t/s`؛ میانهٔ decode در زمان prefill برابر `62.3 t/s`. برای این اجرا scaling طولانی یا تست سوزن ثبت نشده است.

### مقایسهٔ HTTP دوکارتی: v0.7.1 در برابر v0.11.0 در برابر Strata 0.2.35

برای مرجع، خط پایهٔ اندازه‌گیری‌شدهٔ v0.7.1 (همین سرور، ۲۰۲۶-۱۲-۲۶) و نتایج اندازه‌گیری‌شدهٔ Strata 0.2.35:

| مدل | موتور / یادداشت | لود | میانه Decode (t/s) | Prefill کوتاه (t/s) | Prefill ~۶.۵k–۷.۳k توکن (t/s) |
|---|---|---:|---:|---:|---:|
| Qwen4-35B-A3B | Basalt v0.7.1 (`--kv int8 --max-context 16384 --gpu 1,0 --gpu-mode peer`، spec 8، ۱ اسلات) | ۲۳ ثانیه | 93.7 | 458.2 | 422.3 (۷٬۲۸۸ توکن) |
| Qwen4-35B-A3B | **Amperite v0.11.0** (جدول بالا؛ ctx برابر 65536، ۲ اسلات) | ۱۲.۸ ثانیه لود وزن / ~۲۵ ثانیه آماده | **156.7** | **851.6** | **3560.7** (۶٬۵۱۷ توکن) |
| Qwen4-35B-A3B | Strata 0.2.35 Balanced (Q4-lite، کوانتیزاسیون متفاوت) | ۳۷ ثانیه | 76.4 | 280.4 | 1269.9 (~۷.۳k توکن) |
| LeanQwen-35B-A3B | Basalt v0.7.1 (همان فلگ‌های Qwen4 v0.7.1) | ۲۲ ثانیه | 78.6 | 437.3 | 421.6 (۷٬۲۸۶ توکن) |
| LeanQwen-35B-A3B | **Amperite v0.11.0** پروداکشن (ctx برابر 65536، ۲ اسلات، spec 12) | ۱۳.۷ ثانیه لود وزن / ثبت نشده | **160.1** | **906.1** | **3570.4** (۶٬۵۱۷ توکن) |
| Qwen3.8-Flash-Next | Basalt v0.7.1 (`--kv int8 --max-context 16384 --gpu 1,0 --gpu-mode peer`، spec 8، ۱ اسلات) | ۴۰ ثانیه | 55.5 | 191.3 | 721.6 (۷٬۳۱۷ توکن) |
| Qwen3.8-Flash-Next | **Amperite v0.11.0** (`--kv int8 --max-context 16384`، پیش‌فرض spec 8، ۱ اسلات) | ۳۴.۱ ثانیه لود وزن / ۵۰ ثانیه آماده | **58.8** | 186.0 | 742.7 (۷٬۳۱۶ توکن) |
| Qwen3.8-Flash-Next | Strata 0.2.35 IQ3_S | ۷۱ ثانیه | 44.8 | 159.7 | **1051.7** (۷٬۳۱۷ توکن) |
| Inkling 2 Mini | Strata 0.2.35 SQ-20 (برای مقایسه اجرای Basalt ندارد؛ draft خاموش، probe برابر 1.00×) | ۱۳۷ ثانیه | 29.1 | 230.9 | 134.1 (۹٬۰۲۷ توکن) |

- **v0.11.0 در برابر v0.7.1 (HTTP دوکارتی):** Qwen4 در decode از `93.7 → 156.7 t/s` (**+67.2%**) و در prefill (۶٬۵۱۷ توکن) از `422.3 → 3560.7 t/s` (**~۸.۴×**)؛ LeanQwen در decode از `78.6 → 160.1 t/s` (**+103.7%**) و در prefill از `421.6 → 3570.4 t/s` (**~۸.۵×**)؛ Qwen3.8 در decode از `55.5 → 58.8 t/s` (**+5.9%**)، در prefill حدود ۷.۳k توکن از `721.6 → 742.7 t/s` (**+2.9%**)، در prefill کوتاه از `191.3 → 186.0 t/s` (-۲.۸٪) و در زمان لود تا آماده شدن از `40 → 50 s` تغییر کرده است.
- **v0.11.0 در برابر Strata 0.2.35:** Qwen4 با v0.11.0 در لود، decode و prefill حدود ۶.۵k توکن سریع‌تر است، اما پک Qwen4 در Strata کوانتیزاسیون متفاوتی دارد (`Balanced`/Q4-lite) و هم‌کوانت نیست. Qwen3.8 با v0.11.0 در لود، decode و prefill کوتاه سریع‌تر است، اما Strata در prefill ۶k کلمه (حدود ۷.۳k توکن) هنوز سریع‌تر است (`1051.7` در برابر `742.7 t/s`).
- **ملاحظات مقایسه:** اجراهای Qwen4/LeanQwen در v0.11.0 از `--max-context 65536`، `--max-running 2` و سطل ۶٬۵۱۷ توکنی استفاده کرده‌اند، در حالی که اجراهای v0.7.1 و Strata از فیکسچر ۶۰۰۰ کلمه‌ای (حدود ۷.۳k توکن) و `--max-context 16384` (و drafting خودکار Strata) استفاده کرده‌اند؛ اجرای Qwen3.8 در v0.11.0 با `--max-context 16384` و ۷٬۳۱۶ توکن نزدیک‌ترین مقایسهٔ مستقیم است. متن دقیق پرامپت‌ها بین اسکریپت‌ها متفاوت است، پس میانه‌های decode مقایسه‌ای بین موتورها هستند، نه A/B با خروجی یکسان.

## Build روی Ampere

پیش‌نیازها: NVIDIA Ampere با `sm_86` (سری RTX 30 / A؛ کارت‌های دیگر رد می‌شوند)، CUDA 13.5 (`/usr/local/cuda-13.5`)، CMake 3.24+ (برای presetها 3.30+)، Ninja، GCC 13+ روی لینوکس (VS 2022 روی ویندوز) و Python 3.12 تا 3.14 همراه با `uv` برای محیط پایتون سرور.

```bash
export CUDA_HOME=/usr/local/cuda-13.5
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DBASALT_MODELS="mistral5;qwen4exp;museglimmer" \
  -DBASALT_BUILD_BENCH=OFF
cmake --build build -j 3 --target basalt
uv sync            # ساخت .venv با وابستگی‌های پایتون سرور
```

`cmake/target_arch.cmake` معماری `sm_86` را اعمال می‌کند و CUDA از طریق `CUDA_HOME`/`nvcc` پیدا می‌شود. بیلد در حال اجرا از گزینه‌های بالا استفاده کرده و باینری حاصل `bin/basalt` (`v0.11.0`) است. نکته: روی این سرور build کامل همهٔ targetها در `basalt-gguf` به خطای کامپایل خورد (`src/artifact/gguf_reader.cpp:44`، ارسال `basalt::TensorInfo` به `block_geometry(uint32_t, ...)`)؛ اما `--target basalt` با موفقیت build می‌شود؛ پس target مشخص `basalt` را build کنید. چون اینجا `BASALT_BUILD_BENCH=OFF` بود، wrapper مورد استفاده در اندازه‌گیری‌ها (`basalt-bench`) جداگانه بازسازی شد و از طریق `BASALT_BENCH_ENGINE` به همان `bin/basalt` وصل شد.

## اجرا

```bash
export CUDA_VISIBLE_DEVICES=0,1
export LD_LIBRARY_PATH=/usr/local/cuda-13.5/lib64
export BASALT_HC_WCACHE=1

# جایگزین دوکارتی سرویس پروداکشن (حالت peer؛ GPU1 یعنی RTX 3060 Ti 8 GB کارت اصلی منطقی و GPU0 یعنی 12 GB کارت peer است)
./bin/basalt serve \
  --model /home/admin/models/LeanQwen-35B-A3B-NVFP4.basalt \
  --gpu 1,0 --gpu-mode peer --prefill 16384 --max-context 65536 \
  --max-running 2 --drafter dflash2 --kv int8 --spec 12 \
  --host 0.0.0.0 --port 8391

# نمونهٔ بنچمارک تک‌کارت موتور (با wrapper جداگانهٔ v0.11.0؛ از --gpu 0 یا --gpu 1 استفاده کنید)
./bin/basalt-bench --model /home/admin/models/Qwen4-35B-A3B-NVFP4.basalt \
  -p 128 -t conv -r 3 --seed 1 -o json -- --gpu 0
```

سرویس پروداکشن تست‌شده `/etc/systemd/system/basalt-server.service` با متغیرهای محیطی بالاست؛ بعد از اجرای بنچمارک‌ها دوباره فعال شد و `/health` روی پورت `8391` مقدار `loaded: true` را برگرداند.

## استفاده از API

سرور endpointهای سازگار با OpenAI (`/v1/chat/completions`، `/v1/models`، `/health`) و endpoint سازگار با Anthropic یعنی `/v1/messages` را همراه با رابط وب داخلی ارائه می‌دهد. شناسهٔ مدل همان چیزی است که `/v1/models` برمی‌گرداند (برای سرویس پروداکشن LeanQwen برابر `hf` است).

```bash
curl -s http://127.0.0.1:8391/health
curl -s http://127.0.0.1:8391/v1/models

curl -s http://127.0.0.1:8391/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Explain a B-tree."}],
       "max_tokens":256,"temperature":0.6}'
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8391/v1", api_key="none")
response = client.chat.completions.create(
    model="Qwen4-35B-A3B",   # شناسه‌ای که /v1/models برمی‌گرداند
    messages=[{"role": "user", "content": "Explain a B-tree."}],
)
print(response.choices[0].message.content)
```

به‌صورت پیش‌فرض API key وجود ندارد؛ اگر سرور برای کلاینت‌های غیرمطمئن در دسترس است با `--api-key` یا `--api-key-file` آن را فعال کنید. برای دسترسی از سیستم دیگر، سرور را با `--host 0.0.0.0` اجرا کنید و `http://<server-ip>:8391/v1` را به‌عنوان base URL بدهید.

## محدودیت‌های شناخته‌شده

- فقط `sm_86` اینجا build/تست شده است (Ubuntu x86-64). ویندوز، بیش از دو کارت، سری RTX 50 و `--gpu-mode tensor` روی این سرور اعتبارسنجی نشده‌اند؛ حالت tensor در upstream v0.11.0 برای سخت‌افزار `sm_120` است.
- VRAM تنگ است. پس از لود تک‌کارت حدود ۰.۵ تا ۰.۸ GiB آزاد بود؛ با مدل پروداکشن دوکارتی، GPU0 حدود `11409 / 12288 MiB` و GPU1 حدود `7299 / 8192 MiB` اشغال است.
- سرعت decode به نرخ hit کش expert و جای‌گیری وابسته است: Qwen4 روی GPU0 نرخ 93.3% در برابر 75.2% روی GPU1 دارد؛ Qwen3.8 بیشتر expertها را در host RAM نگه می‌دارد (تفکیک زندهٔ 41.3 / 45.3 GiB؛ مقدار گزارش‌شدهٔ `ram_experts_mib` برابر 44.8 / 46.7 GiB) و کش VRAM کوچکی دارد (5.5 / 1.5 GiB) و نرخ hit آن 60.7% / 34.7% است.
- بین دو کارت GeForce روی این سرور P2P وجود ندارد و حالت peer از pinned host memory استفاده می‌کند. target `basalt-gguf` در این snapshot با کامپایلر پیش‌فرض build نمی‌شود (`gguf_reader.cpp:44`)؛ پس target `basalt` را صریحاً build کنید.
- `Mistral 5 Nano` و `Muse Glimmer 1.5` در سورس/بیلد هستند اما بخشی از بنچمارک‌های تک‌کارت دو مدل اعتبارسنجی‌شده نیستند؛ روی این سرور پک فعلی Mistral 5 فقط روی GPU0 (12GB) لود شد و روی GPU1 (8GB) لود نشد.
- خط پایهٔ v0.7.1 بالا جای اعداد ناسازگار README قدیمی را گرفته است؛ اعداد تک‌کارت موتور و اعداد HTTP دوکارتی دو روش متفاوت‌اند و باید جداگانه خوانده شوند.

## اعتبارها و مجوز

Amperite یک fork از [Basalt](https://github.com/jesdga95/basalt) (MIT) از Jesús Gulfo است که از مسیر [Adamant](https://github.com/nixcat-dev/adamant) و [Strata](https://github.com/Niko1221/Strata) fork شده و upstream آن [Artiik373/amperite](https://github.com/Artiik373/amperite) است. کرنل‌ها و روش‌ها از [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)، [Infernix](https://github.com/Wallawalla47/Infernix)، [NInfer](https://github.com/Neroued/ninfer)، [QTIP](https://arxiv.org/abs/2406.11235) / [exllamav3](https://github.com/turboderp-org/exllamav3)، [MS (Mad Shift)](https://doi.org/10.5281/zenodo.24145285) و [LoopCD](https://arxiv.org/abs/2610.02185) اقتباس شده‌اند. فایل‌های [`LICENSE`](LICENSE) (MIT) و [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES) را ببینید.
