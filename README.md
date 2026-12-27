<a id="en"></a>
# Basalt Ampere (RTX 30 series, sm_86) port

**English** | [فارسی](#fa)

> **Basalt, rekindled for Ampere.**
>
> A local inference engine for large language models - now running on the **RTX 3060** and **RTX 3060 Ti**, two consumer cards that were never meant to carry a 35B model.
>
> 19.9 GiB of Qwen4 weights, 51.3 GiB of Qwen3.8 weights. 94 GiB of RAM. 42-62 tokens per second decode on a single card. No cloud.

![Platform](https://img.shields.io/badge/tested%20on-Ubuntu%20x86--64-orange)
![GPU](https://img.shields.io/badge/GPU-RTX%2030%20series%20(Ampere%20sm__86)-76B900?logo=nvidia&logoColor=white)
![Models](https://img.shields.io/badge/validated%20models-2-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**What this repository is:** a source snapshot of Basalt with the Ampere (`sm_86`) port and the confirmed `sm_86` optimizations applied. Current source `main` is `5a9ac471` (`v0.7.1`, engine binary built 2026-12-25). This repository is kept clean: `README.md` is the only Markdown file.

## Latest changes vs the previous GitHub version

The current tree adds the work after the previously published snapshot:

- **`d804e97e` (`qwen4exp:load-both-drafters`)** — when a pack contains MTP, the MTP drafter is loaded even if `dflash2` is also selected; the Qwen4 benchmark logs show both `mtp` and `dflash2` draft heads loaded.
- **`d04b062b`, merged into `main` as `5a9ac471`** — consolidation of the nine confirmed `sm_86` optimizations (J3-J9), 41 files, `+5381 / -2331` lines:
  - **Prefill:** opt-in FP16 Tensor Core expert backend (`BASALT_MOE_FP16_BACKEND` / per-layer / verify controls), vectorized W1 dequantization (32-bit scale/code loads, `half2`, `uint4` stores), int8 MMA for `gr_up_mix_q_kernel<1>` (`m16n8k32 s8`, `UM_ST=2`, `__launch_bounds__(256,3)`), and H4 dual-GPU split with staged transfer (`BASALT_GR_SPLIT`, ratio `0.30`, no P2P).
  - **Decode:** HC weight cache (`BASALT_HC_WCACHE` / `_PAD`, `hc_fp8_mix_wcache_build`, `down_small_cached`), Q8P T2 (`BASALT_Q8P_T2`), Q8P T3 (`BASALT_Q8P_T3`), E4M3-to-BF16 bitwise path (`BASALT_HC_FP8_BF16_BITS`), and valid-column skip (`BASALT_HC_WCACHE_SKIP`, `wcache_skip`).
  - **Instrumentation and tests:** J9 Launch Marks (`BASALT_LAUNCH_MARKS` / `_STRIDE` / `_FUSED_LAYER`) and diagnostics, plus `i8row_t3_chain_parity` and updated `narrow_bf16_parity`.
  - All J3-J9 changes are opt-in and default off; no rejected J8-B/J10-B/J10-D changes are included. The benchmarks below use the default path (no `BASALT_*` environment opt-in).
- **Repository cleanup:** all extra Markdown files were removed (85 files from the previous GitHub tree: `AGENTS.md`, `CONTRIBUTING.md`, `README.fa.md`, `README.upstream.md`, `docs/**/*.md`, `tools/migrations/README.md`); this bilingual `README.md` replaces them. `.gitignore` also ignores backup files (`*.bak-*`).

The earlier Ampere port work remains in the tree: `sm_86` in `cmake/target_arch.cmake`, cp.async rings replacing TMA in `hc_fp8_mix.cu` and `moe_fp4.cu`, two-BF16-MMA emulation of FP8 MMA below `sm_120`, `gdn_window.cu` split-path fix, `fused_gr.cu` window FP8 dispatch, `record_layer.cpp` verify deadlock fix, and `narrow_bf16.cuh` / `pdl.hpp` support.

## Hardware and software

| | |
|---|---|
| GPUs | NVIDIA GeForce **RTX 3060 12 GB** (GPU0, 28 SMs, 170 W) + **RTX 3060 Ti 8 GB** (GPU1, 38 SMs, 200 W) - Ampere, `sm_86` |
| CPU | 2x Intel Xeon E5-2680 v4 - 28 physical cores / 56 threads, AVX2, no AVX-512 |
| RAM | **94 GiB** (~101.2 GB total; earlier docs said 62 GiB) |
| Storage | NVMe SSD |
| OS | Ubuntu x86-64 (Windows and RTX 50-series untested) |
| CUDA | 13.5 toolkit (`/usr/local/cuda-13.5`), driver `620.73.04`, CUDA runtime `13.5` |
| Model packs | `Qwen4-35B-A3B-NVFP4.basalt` (34.4 GB on disk, 19.9 GiB loaded) and `Qwen3.8-FN-IQ3_S-mtp.basalt` (88.4 GB on disk, 51.3 GiB loaded) |
| Not tested | Windows, more than 2 GPUs, tensor mode, RTX 50 series |

## Single-GPU benchmarks (current build)

Protocol on both cards individually:

```bash
export CUDA_VISIBLE_DEVICES=0,1
export LD_LIBRARY_PATH=/usr/local/cuda-13.5/lib64
./bin/basalt-bench --model <pack> -p 128 -t conv -r 3 --seed 1 -o json \
  --logs <log-dir> -- --gpu 0        # RTX 3060 12 GB; use --gpu 1 for RTX 3060 Ti 8 GB
```

Engine `v0.7.1` Release, CUDA toolkit `13.5.37`, driver `620.73.04`; benchmark defaults: context 8192, KV `fp16`, speculation 8, one slot. Values are mean ± sample standard deviation over 3 repetitions (`pp128` = engine `engine_tok_s`, decode = `tg conv` `tok_s`). The `commit` field in the JSON (`6a988e8084`) comes from the older `basalt-bench` wrapper binary; the engine binary is `/home/admin/basalt-cuda/bin/basalt` built 2026-12-25 from source `5a9ac471`.

| Model | GPU | Load / ready | pp128 (t/s) | Decode conv (t/s) | Accept | Draft len | Decode hit rate | Expert residency (VRAM / RAM) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen4-35B-A3B-NVFP4` | RTX 3060 12 GB (GPU0) | 7 s / 13 s | 186.4 ± 3.9 | 61.9 ± 3.1 | 64.5% | 2.31 | 90.0-90.8% | 6.9 GiB (41%) / 10.0 GiB (59%) |
| `Qwen4-35B-A3B-NVFP4` | RTX 3060 Ti 8 GB (GPU1) | 8 s / 12 s | 174.2 ± 4.2 | 50.6 ± 0.5 | 67.9% | 2.45 | 64.6-65.5% | 3.0 GiB (18%) / 13.9 GiB (82%) |
| `Qwen3.8-FN-IQ3_S-mtp` | RTX 3060 12 GB (GPU0) | 23 s / 27 s | 113.8 ± 2.6 | 42.0 ± 0.2 | 72.3% | 2.20 | 60.0-62.1% | 5.9 GiB (13%) / 41.0 GiB (87%) |
| `Qwen3.8-FN-IQ3_S-mtp` | RTX 3060 Ti 8 GB (GPU1) | 21 s / 26 s | 104.3 ± 5.3 | 36.2 ± 0.7 | 72.4% | 2.17 | 31.8-33.4% | 1.9 GiB (4%) / 45.0 GiB (96%) |

- **Qwen4 pack:** 4160 expert-cache slots on the 3060, 1790 on the 3060 Ti; SSD/file expert residency was `0.0 GiB (0%)` in all runs.
- **Qwen3.8 pack:** 3022 expert-cache slots on the 3060, 931 on the 3060 Ti; SSD/file expert residency was `0.0 GiB (0%)` in all runs (the pack fits in 94 GiB host RAM, unlike earlier 62 GiB notes). Most of it is pinned host RAM (41.0-45.0 GiB) with a small VRAM cache, so decode is sensitive to the cache hit rate: 60-62% on GPU0 vs 32-33% on GPU1.
- VRAM is tight after load (about 0.46-0.47 GiB free while serving).
- Per-run values (decode t/s | pp128 engine t/s):
  - Qwen4 GPU0: `59.4 / 60.9 / 65.3` | `182.3 / 186.6 / 190.2`
  - Qwen4 GPU1: `50.2 / 50.6 / 51.1` | `169.5 / 175.7 / 177.5`
  - Qwen3.8 GPU0: `41.7 / 42.2 / 42.1` | `110.8 / 115.6 / 115.1`
  - Qwen3.8 GPU1: `35.4 / 36.5 / 36.7` | `98.1 / 107.3 / 107.5`

## Comparison with the previous GitHub version

Previous values are from the previous GitHub snapshot's port matrix (`docs/ampere/README.md`, removed in this cleanup) using the same `basalt-bench -p 128 -t conv -r 3 --seed 1` fixture. The old root README also had a secondary table listing 78 t/s (3060) and 67 t/s (3060 Ti) for Qwen4; those historical values were inconsistent with its own port-report table, so the port-report matrix is used here. These are published-value comparisons, not a same-binary A/B re-run.

| Model / GPU | Previous pp128 | Current pp128 | Change | Previous decode | Current decode | Change |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 / RTX 3060 12 GB | 268 ± 5 | 186.4 ± 3.9 | -30.5% | 87 ± 2 | 61.9 ± 3.1 | -28.9% |
| Qwen4 / RTX 3060 Ti 8 GB | 181 ± 5 | 174.2 ± 4.2 | -3.7% | 67 ± 2 | 50.6 ± 0.5 | -24.5% |
| Qwen3.8 / RTX 3060 12 GB | 110 ± 3 | 113.8 ± 2.6 | +3.5% | 34 ± 0 | 42.0 ± 0.2 | +23.5% |
| Qwen3.8 / RTX 3060 Ti 8 GB | 80 ± 2 | 104.3 ± 5.3 | +30.4% | 29 ± 0 | 36.2 ± 0.7 | +24.8% |

In short: **Qwen3.8 single-card decode improved ~23-25% on both cards** (and prefill by +3.5% / +30.4%), while **Qwen4 does not reproduce the previous single-card numbers** with the current default build (decode -24.5% to -28.9%, pp128 -3.7% to -30.5%). The current tree also loads both MTP and dflash2 drafters for the Qwen4 pack, and expert placement/hit rate strongly affects decode; the old binary was not re-run in this session, so the difference is reported as measured rather than attributed to one cause. Previous two-card numbers were not re-measured here.

## Strata comparison (same host, both cards, HTTP API)

These are **two-card** HTTP measurements from the same box (taken 2026-12-26), not directly comparable to the single-card engine-level table above. OpenAI-compatible `/v1/chat/completions`, `temperature=0`: 3 decode runs with ~180-213-token prompts and `max_tokens=512` (some stop earlier), 2 prefill runs with a 6k-word prompt (~7.3k tokens) and `max_tokens=32`; load time is until the server reports ready.

- **Basalt v0.7.1:** `--gpu 1,0 --gpu-mode peer --kv int8 --max-context 16384` (default `spec=8`, `max-running=1`; Ti main, 3060 helper).
- **Strata 0.2.35:** `--context 16384 --kv int8 --gpu-roles 0=helper,1=main --tune skip --vision off`.

| Model | Engine | Load (s) | Decode median (t/s) | Prefill 6k median (t/s) |
|---|---|---:|---:|---:|
| Qwen4-35B-A3B | Basalt NVFP4 | 23 | **93.7** | 422.3 |
| Qwen4-35B-A3B | Strata Balanced (Q4-lite, different quantization) | 37 | 76.4 | **1269.9** |
| Qwen3.8-Flash-Next | Basalt IQ3_S-MTP | 40 | **55.5** | 721.6 |
| Qwen3.8-Flash-Next | Strata IQ3_S | 71 | 44.8 | **1051.7** |

- On this two-card HTTP run Basalt was faster at load and decode for both models; Strata was much faster at the 6k-token prefill. The Qwen4 Strata pack is a different quantization (`Balanced` / Q4-lite), so that row is not quantization-matched; the Qwen3.8 IQ3_S pair is closer.
- Basalt decode varied with expert-cache residency: Qwen4 logged ~98% hit rate in that run, Qwen3.8 ~28-56%. A previous two-card HTTP A/B on the same box (older snapshot, Qwen3.8 IQ3_S) measured Strata 45.8 t/s at 8K context and 35.3 t/s at 256K, versus Basalt 37.3 t/s at 8K; read decode numbers together with hit rate/placement.

## Build on Ampere

```bash
cmake -S . -B build-sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=all
cmake --build build-sm86 -j 3 --target basalt
```

`cmake/target_arch.cmake` includes `sm_86`; CUDA is found through `CUDA_HOME`/`nvcc`. On the test box the toolkit is `/usr/local/cuda-13.5` and the binary lands in `bin/basalt`.

## Run

```bash
export LD_LIBRARY_PATH=/usr/local/cuda-13.5/lib64
M=/home/admin/models/Qwen4-35B-A3B-NVFP4.basalt

# benchmark one card
./bin/basalt-bench --model "$M" -p 128 -t conv -r 3 --seed 1 \
  -- --gpu 1,0 --gpu-mode peer

# OpenAI-compatible server on port 8391
CUDA_VISIBLE_DEVICES=0,1 ./bin/basalt serve --model "$M" \
  --gpu 1,0 --gpu-mode split --max-context 8192 --max-running 16 \
  --host 127.0.0.1 --port 8391
```

`--gpu-mode` matters: `peer` is the fast mode for one stream, `split` is for concurrent requests. `--max-running` sets the slot count. `--gpu-mode tensor` is refused for this model ("not built").

## Using the API

The server speaks the OpenAI API (and an Anthropic-style endpoint) with no API key by default. The model id is what `/v1/models` reports:

```bash
curl -s http://127.0.0.1:8391/v1/models

curl -s http://127.0.0.1:8391/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Explain a B-tree."}],
       "max_tokens":256,"temperature":0.6}'
```

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8391/v1", api_key="none")
r = c.chat.completions.create(
    model="Qwen4-35B-A3B",
    messages=[{"role": "user", "content": "Explain a B-tree."}],
)
print(r.choices[0].message.content)
```

From another machine, start the server with `--host 0.0.0.0` and use `http://<server-ip>:8391/v1` as the base URL.

## Known limitations

- FP8 MMA is emulated below `sm_120` with two BF16 MMAs; the last bits can differ from an `sm_90` build.
- Verify side branches are off on Ampere (the deadlock fix).
- The `sm_120`-only paths (native FP8 MMA, TMA, PDL) are not exercised on this box.
- VRAM is tight: about 0.46-0.47 GiB free with the serve path loaded.
- Decode speed swings with expert placement and cache hit rate (see the single-card table above).
- The J3-J9 `BASALT_*` optimizations are opt-in and default off; the results above are the default path.
- `--gpu-mode tensor` is not built for this model.
- Current Qwen4 single-card measurements are below the previous GitHub README's published numbers; see the comparison table.

## Credits and license

This work is based on [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo, MIT licensed - the [`LICENSE`](LICENSE) file is kept. The Ampere port changes are documented in this repository.

---

<a id="fa"></a>
# پورت Basalt برای Ampere (سری ۳۰، sm_86)

[English](#en) | **فارسی**

> **بازالت، دوباره روشن - این بار روی Ampere.**
>
> موتور استنتاج محلی برای مدل‌های زبانی بزرگ؛ حالا روی **RTX 3060** و **RTX 3060 Ti** - دو کارت مصرفی که قرار نبود یک مدل ۳۵B را حمل کنند.
>
> ۱۹.۹ GiB وزن Qwen4، ۵۱.۳ GiB وزن Qwen3.8. ۹۴ GiB رم. ۴۲ تا ۶۲ توکن بر ثانیه decode روی تک‌کارت. بدون ابر.

![Platform](https://img.shields.io/badge/tested%20on-Ubuntu%20x86--64-orange)
![GPU](https://img.shields.io/badge/GPU-RTX%2030%20series%20(Ampere%20sm__86)-76B900?logo=nvidia&logoColor=white)
![Models](https://img.shields.io/badge/validated%20models-2-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**این مخزن چیست:** یک snapshot از سورس Basalt به‌همراه پورت Ampere (`sm_86`) و بهینه‌سازی‌های تأییدشده `sm_86`. شاخه `main` فعلی روی `5a9ac471` است (`v0.7.1`، باینری موتور build شده در ۲۰۲۶-۱۲-۲۵). این مخزن تمیز نگه داشته می‌شود: `README.md` تنها فایل Markdown آن است.

## آخرین تغییرات نسبت به نسخه قبلی GitHub

درخت فعلی کارهای بعد از snapshot قبلی را اضافه می‌کند:

- **`d804e97e` (`qwen4exp:load-both-drafters`)** — اگر پک MTP داشته باشد، drafter مربوط به MTP حتی وقتی `dflash2` هم انتخاب شده بارگذاری می‌شود؛ لاگ‌های بنچمارک Qwen4 بارگذاری هر دو draft head (`mtp` و `dflash2`) را نشان می‌دهند.
- **`d04b062b` که با `5a9ac471` در `main` merge شد** — یکپارچه‌سازی نُه بهینه‌سازی تأییدشده `sm_86` (J3-J9) در ۴۱ فایل با `+5381 / -2331` خط:
  - **Prefill:** بک‌اند اختیاری FP16 Tensor Core برای expertها (`BASALT_MOE_FP16_BACKEND` / کنترل‌های per-layer و verify)، برداری‌سازی dequantization وزن‌های W1 (بارگذاری ۳۲ بیتی scale/code، `half2`، ذخیره `uint4`)، MMA نوع int8 برای `gr_up_mix_q_kernel<1>` (`m16n8k32 s8`، `UM_ST=2`، `__launch_bounds__(256,3)`) و split دوکارتی H4 با انتقال staged (`BASALT_GR_SPLIT`، نسبت `0.30`، بدون P2P).
  - **Decode:** کش وزن HC (`BASALT_HC_WCACHE` / `_PAD`، `hc_fp8_mix_wcache_build`، `down_small_cached`)، Q8P T2 (`BASALT_Q8P_T2`)، Q8P T3 (`BASALT_Q8P_T3`)، مسیر بیت‌به‌بیت E4M3 به BF16 (`BASALT_HC_FP8_BF16_BITS`) و skip ستون‌های معتبر (`BASALT_HC_WCACHE_SKIP`، `wcache_skip`).
  - **ابزار اندازه‌گیری و تست‌ها:** J9 Launch Marks (`BASALT_LAUNCH_MARKS` / `_STRIDE` / `_FUSED_LAYER`) و تشخیص‌ها، به‌همراه `i8row_t3_chain_parity` و نسخه به‌روزشده `narrow_bf16_parity`.
  - همه تغییرات J3-J9 اختیاری و به‌صورت پیش‌فرض خاموش‌اند؛ هیچ‌کدام از تغییرات ردشده J8-B/J10-B/J10-D وارد نشده‌اند. بنچمارک‌های زیر با مسیر پیش‌فرض (بدون هیچ env opt-in مربوط به `BASALT_*`) گرفته شده‌اند.
- **تمیزکاری مخزن:** همه فایل‌های Markdown اضافه حذف شدند (۸۵ فایل از درخت قبلی GitHub: `AGENTS.md`، `CONTRIBUTING.md`، `README.fa.md`، `README.upstream.md`، `docs/**/*.md`، `tools/migrations/README.md`) و این `README.md` دوزبانه جای آن‌ها را گرفت. `.gitignore` هم فایل‌های پشتیبان (`*.bak-*`) را نادیده می‌گیرد.

کارهای اولیه پورت Ampere هنوز در درخت هستند: `sm_86` در `cmake/target_arch.cmake`، حلقه‌های cp.async به‌جای TMA در `hc_fp8_mix.cu` و `moe_fp4.cu`، شبیه‌سازی FP8 MMA زیر `sm_120` با دو MMA از BF16، رفع باگ مسیر split در `gdn_window.cu`، dispatch پنجره‌ای FP8 در `fused_gr.cu`، رفع deadlock در `record_layer.cpp` و پشتیبانی `narrow_bf16.cuh` / `pdl.hpp`.

## سخت‌افزار و نرم‌افزار

| | |
|---|---|
| کارت‌های گرافیک | NVIDIA GeForce **RTX 3060 12 GB** (GPU0، ۲۸ SM، ۱۷۰ وات) + **RTX 3060 Ti 8 GB** (GPU1، ۳۸ SM، ۲۰۰ وات) - Ampere، `sm_86` |
| CPU | 2x Intel Xeon E5-2680 v4 - ۲۸ هسته فیزیکی / ۵۶ رشته، AVX2، بدون AVX-512 |
| RAM | **۹۴ GiB** (حدود ۱۰۱.۲ گیگابایت کل؛ مستندات قبلی ۶۲ GiB نوشته بودند) |
| ذخیره‌سازی | NVMe SSD |
| سیستم‌عامل | Ubuntu x86-64 (ویندوز و سری RTX 50 تست نشده‌اند) |
| CUDA | toolkit 13.5 (`/usr/local/cuda-13.5`)، درایور `620.73.04`، runtime `13.5` |
| پک‌های مدل | `Qwen4-35B-A3B-NVFP4.basalt` (۳۴.۴ گیگابایت روی دیسک، ۱۹.۹ GiB بارگذاری‌شده) و `Qwen3.8-FN-IQ3_S-mtp.basalt` (۸۸.۴ گیگابایت روی دیسک، ۵۱.۳ GiB بارگذاری‌شده) |
| تست نشده | ویندوز، بیش از ۲ کارت، حالت tensor، سری RTX 50 |

## بنچمارک تک‌کارت (build فعلی)

پروتکل روی هر دو کارت به‌صورت جداگانه:

```bash
export CUDA_VISIBLE_DEVICES=0,1
export LD_LIBRARY_PATH=/usr/local/cuda-13.5/lib64
./bin/basalt-bench --model <pack> -p 128 -t conv -r 3 --seed 1 -o json \
  --logs <log-dir> -- --gpu 0        # RTX 3060 12 GB؛ برای RTX 3060 Ti 8 GB از --gpu 1 استفاده کنید
```

موتور `v0.7.1` Release، CUDA toolkit `13.5.37`، درایور `620.73.04`؛ پیش‌فرض‌های بنچمارک: context برابر ۸۱۹۲، KV `fp16`، speculation برابر ۸، یک اسلات. مقادیر میانگین ± انحراف معیار نمونه در ۳ تکرار هستند (`pp128` = `engine_tok_s`، decode = `tg conv` `tok_s`). فیلد `commit` در JSON (`6a988e8084`) مربوط به باینری قدیمی‌تر `basalt-bench` است؛ باینری موتور همان `/home/admin/basalt-cuda/bin/basalt` ساخته‌شده در ۲۰۲۶-۱۲-۲۵ از سورس `5a9ac471` است.

| مدل | کارت | لود / آماده | pp128 (t/s) | Decode conv (t/s) | پذیرش | طول draft | نرخ hit کش | جای expertها (VRAM / RAM) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen4-35B-A3B-NVFP4` | RTX 3060 12 GB (GPU0) | ۷ / ۱۳ ثانیه | 186.4 ± 3.9 | 61.9 ± 3.1 | 64.5% | 2.31 | 90.0-90.8% | 6.9 GiB (41%) / 10.0 GiB (59%) |
| `Qwen4-35B-A3B-NVFP4` | RTX 3060 Ti 8 GB (GPU1) | ۸ / ۱۲ ثانیه | 174.2 ± 4.2 | 50.6 ± 0.5 | 67.9% | 2.45 | 64.6-65.5% | 3.0 GiB (18%) / 13.9 GiB (82%) |
| `Qwen3.8-FN-IQ3_S-mtp` | RTX 3060 12 GB (GPU0) | ۲۳ / ۲۷ ثانیه | 113.8 ± 2.6 | 42.0 ± 0.2 | 72.3% | 2.20 | 60.0-62.1% | 5.9 GiB (13%) / 41.0 GiB (87%) |
| `Qwen3.8-FN-IQ3_S-mtp` | RTX 3060 Ti 8 GB (GPU1) | ۲۱ / ۲۶ ثانیه | 104.3 ± 5.3 | 36.2 ± 0.7 | 72.4% | 2.17 | 31.8-33.4% | 1.9 GiB (4%) / 45.0 GiB (96%) |

- **پک Qwen4:** ۴۱۶۰ اسلات کش expert روی 3060 و ۱۷۹۰ اسلات روی 3060 Ti؛ جای‌گیری expert روی فایل/SSD در همه اجراها `0.0 GiB (0%)` بود.
- **پک Qwen3.8:** ۳۰۲۲ اسلات کش expert روی 3060 و ۹۳۱ اسلات روی 3060 Ti؛ جای‌گیری روی فایل/SSD در همه اجراها `0.0 GiB (0%)` بود (پک در ۹۴ GiB رم میزبان جا می‌شود، برخلاف یادداشت‌های قبلی با ۶۲ GiB). بیشتر آن در RAM پین‌شده است (۴۱.۰ تا ۴۵.۰ GiB) و کش VRAM کوچک است، پس decode به نرخ hit وابسته است: ۶۰ تا ۶۲ درصد روی GPU0 در برابر ۳۲ تا ۳۳ درصد روی GPU1.
- بعد از لود، VRAM تنگ است (حدود ۰.۴۶ تا ۰.۴۷ GiB آزاد هنگام سرو).
- مقادیر خام هر تکرار (decode بر حسب t/s | pp128 موتور بر حسب t/s):
  - Qwen4 GPU0: `59.4 / 60.9 / 65.3` | `182.3 / 186.6 / 190.2`
  - Qwen4 GPU1: `50.2 / 50.6 / 51.1` | `169.5 / 175.7 / 177.5`
  - Qwen3.8 GPU0: `41.7 / 42.2 / 42.1` | `110.8 / 115.6 / 115.1`
  - Qwen3.8 GPU1: `35.4 / 36.5 / 36.7` | `98.1 / 107.3 / 107.5`

## مقایسه با نسخه قبلی GitHub

مقادیر قبلی از ماتریس گزارش پورت در snapshot قبلی GitHub (`docs/ampere/README.md` که در تمیزکاری حذف شد) با همان بنچمارک `basalt-bench -p 128 -t conv -r 3 --seed 1` آمده‌اند. README قدیمی در جدول دیگری اعداد ۷۸ (3060) و ۶۷ (3060 Ti) را برای Qwen4 داشت؛ چون با جدول گزارش خودش ناسازگار بود، اینجا جدول گزارش پورت مبنا قرار گرفته است. این مقایسه اعداد منتشرشده است، نه A/B با باینری یکسان.

| مدل / کارت | pp128 قبلی | pp128 فعلی | تغییر | Decode قبلی | Decode فعلی | تغییر |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 / RTX 3060 12 GB | 268 ± 5 | 186.4 ± 3.9 | -30.5% | 87 ± 2 | 61.9 ± 3.1 | -28.9% |
| Qwen4 / RTX 3060 Ti 8 GB | 181 ± 5 | 174.2 ± 4.2 | -3.7% | 67 ± 2 | 50.6 ± 0.5 | -24.5% |
| Qwen3.8 / RTX 3060 12 GB | 110 ± 3 | 113.8 ± 2.6 | +3.5% | 34 ± 0 | 42.0 ± 0.2 | +23.5% |
| Qwen3.8 / RTX 3060 Ti 8 GB | 80 ± 2 | 104.3 ± 5.3 | +30.4% | 29 ± 0 | 36.2 ± 0.7 | +24.8% |

خلاصه: **decode تک‌کارت Qwen3.8 روی هر دو کارت حدود ۲۳ تا ۲۵ درصد بهتر شد** (و prefill به‌ترتیب +۳.۵٪ و +۳۰.۴٪)، اما **Qwen4 با build پیش‌فرض فعلی اعداد تک‌کارت قبلی را بازتولید نمی‌کند** (decode بین ۲۴.۵٪ تا ۲۸.۹٪ کمتر، pp128 بین ۳.۷٪ تا ۳۰.۵٪ کمتر). درخت فعلی هر دو drafter مربوط به MTP و dflash2 را برای پک Qwen4 بارگذاری می‌کند و جای‌گیری/hit کش expert روی decode اثر زیادی دارد؛ باینری قدیمی در این نشست دوباره اجرا نشد، پس تفاوت فقط به‌عنوان نتیجه اندازه‌گیری‌شده گزارش می‌شود و علت واحدی به آن نسبت داده نمی‌شود. اعداد دوکارتی قبلی در این نشست دوباره گرفته نشدند.

## مقایسه با Strata (همان میزبان، هر دو کارت، HTTP API)

این اعداد **دوکارتی** و از طریق HTTP روی همین ماشین هستند (تاریخ ۲۰۲۶-۱۲-۲۶) و مستقیماً با جدول تک‌کارت موتور در بالا قابل مقایسه نیستند. API سازگار با OpenAI در `/v1/chat/completions` با `temperature=0`: ۳ اجرا decode با پرامپت حدود ۱۸۰ تا ۲۱۳ توکن و `max_tokens=512` (بعضی زودتر تمام شدند)، ۲ اجرا prefill با پرامپت ۶۰۰۰ کلمه‌ای (حدود ۷.۳ هزار توکن) و `max_tokens=32`؛ زمان لود تا آماده اعلام شدن سرور است.

- **Basalt v0.7.1:** `--gpu 1,0 --gpu-mode peer --kv int8 --max-context 16384` (پیش‌فرض `spec=8`، `max-running=1`؛ کارت اصلی Ti و 3060 به‌عنوان helper).
- **Strata 0.2.35:** `--context 16384 --kv int8 --gpu-roles 0=helper,1=main --tune skip --vision off`.

| مدل | موتور | لود (ثانیه) | میانه Decode (t/s) | میانه Prefill 6k (t/s) |
|---|---|---:|---:|---:|
| Qwen4-35B-A3B | Basalt NVFP4 | ۲۳ | **93.7** | 422.3 |
| Qwen4-35B-A3B | Strata Balanced (Q4-lite، کوانتیزاسیون متفاوت) | ۳۷ | 76.4 | **1269.9** |
| Qwen3.8-Flash-Next | Basalt IQ3_S-MTP | ۴۰ | **55.5** | 721.6 |
| Qwen3.8-Flash-Next | Strata IQ3_S | ۷۱ | 44.8 | **1051.7** |

- در این اجرای دوکارتی HTTP، Basalt در لود و decode هر دو مدل سریع‌تر بود؛ Strata در prefill پرامپت ۶ هزار توکنی خیلی سریع‌تر بود. پک Qwen4 در Strata کوانتیزاسیون متفاوتی دارد (`Balanced` / Q4-lite)، پس آن ردیف هم‌کوانت نیست؛ جفت Qwen3.8 IQ3_S نزدیک‌تر است.
- decode در Basalt با جای‌گیری کش expert نوسان داشت: Qwen4 در آن اجرا حدود ۹۸٪ نرخ hit داشت، Qwen3.8 حدود ۲۸ تا ۵۶ درصد. یک A/B قدیمی‌تر دوکارتی HTTP روی همین ماشین (snapshot قدیمی‌تر، Qwen3.8 IQ3_S) برای Strata در context 8K مقدار 45.8 t/s و در 256K مقدار 35.3 t/s را در برابر Basalt با 37.3 t/s در 8K اندازه گرفت؛ اعداد decode را همراه نرخ hit و جای‌گیری بخوانید.

## Build روی Ampere

```bash
cmake -S . -B build-sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=all
cmake --build build-sm86 -j 3 --target basalt
```

`cmake/target_arch.cmake` شامل `sm_86` است و CUDA از طریق `CUDA_HOME`/`nvcc` پیدا می‌شود. روی جعبه تست toolkit در `/usr/local/cuda-13.5` است و باینری در `bin/basalt` ساخته می‌شود.

## اجرا

```bash
export LD_LIBRARY_PATH=/usr/local/cuda-13.5/lib64
M=/home/admin/models/Qwen4-35B-A3B-NVFP4.basalt

# بنچمارک یک کارت
./bin/basalt-bench --model "$M" -p 128 -t conv -r 3 --seed 1 \
  -- --gpu 1,0 --gpu-mode peer

# سرور سازگار با OpenAI روی پورت 8391
CUDA_VISIBLE_DEVICES=0,1 ./bin/basalt serve --model "$M" \
  --gpu 1,0 --gpu-mode split --max-context 8192 --max-running 16 \
  --host 127.0.0.1 --port 8391
```

انتخاب `--gpu-mode` مهم است: `peer` برای یک استریم سریع‌تر است و `split` برای درخواست‌های هم‌زمان. `--max-running` تعداد اسلات‌هاست. `--gpu-mode tensor` برای این مدل رد می‌شود ("not built").

## استفاده از API

سرور API سازگار با OpenAI (و یک endpoint به سبک Anthropic) را بدون API key صحبت می‌کند. شناسه مدل همان چیزی است که `/v1/models` برمی‌گرداند:

```bash
curl -s http://127.0.0.1:8391/v1/models

curl -s http://127.0.0.1:8391/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Explain a B-tree."}],
       "max_tokens":256,"temperature":0.6}'
```

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8391/v1", api_key="none")
r = c.chat.completions.create(
    model="Qwen4-35B-A3B",
    messages=[{"role": "user", "content": "Explain a B-tree."}],
)
print(r.choices[0].message.content)
```

از سیستم دیگر، سرور را با `--host 0.0.0.0` بالا بیاورید و `http://<server-ip>:8391/v1` را به‌عنوان base URL بدهید.

## محدودیت‌های شناخته‌شده

- FP8 MMA زیر `sm_120` با دو MMA از BF16 شبیه‌سازی می‌شود؛ بیت‌های آخر می‌توانند با build `sm_90` تفاوت داشته باشند.
- شاخه‌های کناری verify روی Ampere خاموش‌اند (رفع deadlock).
- مسیرهای مخصوص `sm_120` (FP8 MMA بومی، TMA، PDL) روی این جعبه اجرا نشده‌اند.
- VRAM تنگ است: حدود ۰.۴۶ تا ۰.۴۷ GiB آزاد با مسیر serve لودشده.
- سرعت decode با جای‌گیری expert و نرخ hit کش نوسان دارد (جدول تک‌کارت بالا را ببینید).
- بهینه‌سازی‌های J3-J9 با envهای `BASALT_*` اختیاری‌اند و پیش‌فرض خاموش؛ نتایج بالا با مسیر پیش‌فرض هستند.
- `--gpu-mode tensor` برای این مدل build نشده است.
- اندازه‌گیری‌های تک‌کارت فعلی Qwen4 از اعداد منتشرشده README قبلی GitHub کمتر است؛ جدول مقایسه را ببینید.

## اعتبار و مجوز

این کار بر پایه [Basalt](https://github.com/jesdga95/basalt) اثر Jesús Gulfo است، با مجوز MIT - فایل [`LICENSE`](LICENSE) حفظ شده است. تغییرات پورت Ampere در همین مخزن مستند شده‌اند.
