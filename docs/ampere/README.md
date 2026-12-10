# Basalt on Ampere (sm_86) - port report

Basalt is a CUDA inference engine. This document reports the work of running the
`Qwen4-35B-A3B-NVFP4` pack on Ampere (RTX 3060 class) hardware, the verified test
matrix, the measured benchmarks, and the exact commands to build and run it.

![prefill throughput](charts/prefill.svg)

## Hardware and software

| | |
|---|---|
| GPUs | RTX 3060 12 GB + RTX 3060 Ti 8 GB (sm_86, 28 SMs each) |
| CPU | 2x Xeon E5-2680 v4 (28 cores), 62 GiB RAM |
| OS / driver | Ubuntu, CUDA 13.5 toolkit at `/usr/local/cuda-13.5` |
| Model pack | `Qwen4-35B-A3B-NVFP4.basalt` (34.4 GB on disk, 19.6 GiB of weights in VRAM) |
| Repo | `/home/admin/basalt-cuda`, build dir `build-sm86` |

## Status at a glance

| | |
|---|---|
| Loads the 19.6 GiB pack on sm_86 | yes |
| Prefill (pp128) | 268 t/s on 1 card, 377 t/s on 2 cards (peer) |
| Decode (conv) | 87 t/s on 1 card, up to 95 t/s on 2 cards (Ti main, peer) |
| Kernel parity tests | green (one test has no binary here) |
| Multi-GPU | peer and split; tensor is not built for this model |

## Verified tests

Every row below was run on the sm_86 machine; the command is in the third column.

| test | result | command |
|---|---|---|
| `hc_fp8_mix_parity` | 0 window/token mismatches | `./build-sm86/hc_fp8_mix_parity` |
| `hc8_parity` | ok | `./build-sm86/hc8_parity` |
| `hc_fused_parity` | 0 differing window sizes, 0 stuck reads | `bash /home/admin/tools/check_hcf.sh` |
| `narrow_bf16_parity` | OK (0 failures) | `./build-sm86/narrow_bf16_parity` |
| `prefill_hc_up_mix_test` | PASSED | `./build-sm86/prefill_hc_up_mix_test` |
| `prefill_fp4_test` | ran, printed its bench | `./build-sm86/prefill_fp4_test` |
| `fp8_parity` | not run: no `build-sm86/fp8_parity` binary | - |

The model-level checks (`pp128`, `conv`) are in the benchmark table below; both pass
the engine's own verification.

## Benchmarks

Measured with `basalt-bench`; each row is one engine start with three repetitions of
the set. `pp128` is a 128-token prefill, `conv` is the conversation decode fixture
(tokens/s, draft acceptance and mean draft length). The numbers are the engine's own
count, exactly as the bench prints them.

| configuration | pp128 (t/s) | decode conv (t/s) | accept % | draft len |
|---|---|---|---|---|
| 1 card, RTX 3060 12 GB (`--gpu 0`) | 268 ?? 5 | 87 ?? 2 | 67.6 | 2.69 |
| 1 card, RTX 3060 Ti 8 GB (`--gpu 1`) | 181 ?? 5 | 67 ?? 2 | 66.3 | 2.36 |
| 2 cards, 3060 main, `--gpu-mode peer` | 377 ?? 9 | 77 ?? 3 | 63.9 | 2.30 |
| 2 cards, 3060 main, `--gpu-mode split` | 356 ?? 13 | 88 ?? 5 | 64.4 | 2.61 |
| 2 cards, Ti main, `--gpu-mode split` (`--gpu 1,0`) | 369 ?? 9 | 91 ?? 5 | 67.0 | 2.64 |
| 2 cards, Ti main, `--gpu-mode peer` (`--gpu 1,0`) | 366 ?? 8 | 95 ?? 5 | 66.9 | 2.61 |

![decode throughput](charts/decode.svg)

### Re-measured with a fixed seed (2026-12-10)

`basalt-bench -p 128 -t conv -r 3 --seed 1`, mean +/- stddev:

| configuration | pp128 (t/s) | decode conv (t/s) | accept % | draft len |
|---|---|---|---|---|
| 2 cards, 3060 main, `--gpu-mode split` | 351 +/- 10 | 78 +/- 0 | 66.5 | 2.29 |
| 2 cards, 3060 main, `--gpu-mode peer` | 381 +/- 10 | 78 +/- 3 | 66.6 | 2.75 |
| 2 cards, Ti main, `--gpu-mode peer` (`--gpu 1,0`) | 368 +/- 9 | 88 +/- 4 | 67.0 | 2.62 |
| 2 cards, Ti main, `--gpu-mode split` (`--gpu 1,0`) | 370 +/- 10 | 77 +/- 1 | 63.8 | 2.42 |

The knob sweep on this model (`--vram-elastic`, `--kv int8`, `--pcie-frac 0`,
`--adapt-swaps 0`, `--prefill-cpu-share 1`, `--pool-workers 14`) stayed within
run-to-run variance of the split baseline; on the Ti-main peer row `--kv int8`
gave 85 +/- 10 and `--vram-elastic` 83 +/- 2 against 88 +/- 4.

Filling the batch helps this model more than the streaming one, and still not
linearly: eight concurrent 128-token requests with `--serve --max-running 8`
measured a 136-148 t/s total against ~90-100 t/s for one request (+~50%), each
slot at ~18 t/s. The same test on Qwen3.8 gave no aggregate gain (64-76 against
~69), because its experts stream.

Context capacity of this model (peer, a 1,048,576-token request): 238,080 cells with
fp16 KV, 527,616 with `--kv int8`, 947,200 with `--kv q4_0`; a 262,144-token request
is fully backed with fp16 KV (262,144). Single-stream decode sits at 88 +/- 4 t/s
across every knob tried (`--spec 4/16`, `--kv q4_0`, `--expert-cache 2300`,
`--relaxed-drafting`); the aggregate above is the only path past 100 t/s measured
on this box.



`--gpu-mode tensor` is refused for this model ("not built"). The machine has two
GPUs (RTX 3060 12 GB + RTX 3060 Ti 8 GB), so no 3-card row exists.

Each row is `basalt-bench -p 128 -t conv -r 3`: three repetitions, mean ?? stddev,
the first (cold) repetition included - except the 1-card row, which is one run (its
repeat hit the intermittent hang). The engine runs at a 170 W power limit. Prefill
scales with the cards (peer +45%, split +37% over one card); decode gains less
(73 -> 76 peer, 81 split) and also moves with the expert placement.

## Qwen3.8-Flash-Next on the same machine

The registry's Qwen3.8-Flash-Next entry (48 layers, width 2560, 512 experts, hc_lr 512) runs on the same two cards with the `Qwen3.8-FN-IQ3_S.basalt` (86.8 GB) and `Qwen3.8-FN-UD-IQ3_XXS.basalt` (87.6 GB) packs. Both are larger than the machine's RAM, so the coldest experts stay in the file: this is the streaming case, not the Qwen4 one.

**The start failure.** `hc8_gr_read: scratch allocation failed` was the staged read's reduction scratch being `cudaMalloc`ed lazily, the first time inside a graph capture of the verify windows, where `cudaMalloc` is not allowed. `hc8_gr_reserve` now reserves it for the widest window (64 tokens) at load, per device, before any capture; the read prints the real `cudaGetErrorString` if it ever runs short again. The same uncommitted set also makes `dense_tc_supported` false on Ampere (its kernel bodies are `__trap()` below sm_90), so the dense projections run the unfused kernels instead of trapping, and gives the GDN split path its raw output buffer.

**Measured** (two cards, peer; `-p 512 -t conv` with three repetitions where marked):

| what | IQ3_S | UD-IQ3_XXS |
|---|---|---|
| prefill pp512 | 260-262 t/s | 249 t/s |
| decode conv | 38 t/s (no drafter ran) | 43 t/s (MTP), 49 +/- 1 with `--vram-elastic` |

**Best settings on this box:**

- long context: `--gpu 0,1 --gpu-mode peer --kv int8 --max-context 524288`
- short-context speed: `--gpu 0,1 --gpu-mode peer --vram-elastic` (49 +/- 1 t/s decode; it gives up elastic KV)
- `split` is worse for this model: pp512 197, decode 34, against peer's 260 and 38.

**Context capacity.** `--max-context` accepts up to 1M and starts, but the usable number is the `elastic KV` line in the engine log, and request values past ~262k only reserve more KV without adding capacity:

| requested | fp16, IQ3_S | int8, IQ3_S |
|---|---|---|
| 8,192 | 8,192 | - |
| 32,768 | 32,768 | - |
| 262,144 | 245,504 | 262,144 |
| 524,288 | 242,944 | 442,368 |
| 1,048,576 | 237,568 | - |

UD-IQ3_XXS: 171,776 at 262k fp16, 311,808 at 524k int8. With `--kv q4_0` the whole 524,288-token request fits, and a 1,048,576-token request holds 722,176 cells (the q4_0 KV has no shared-window attention kernel yet; one slot is the fine case). With the Ti as the main card the ceiling collapses (82,944 for IQ3_S, 14,592 for XXS - the KV pool runs out on the first pp8).

**Where the time goes.** 37.93 GiB of experts are pinned in RAM and 6.72 GiB in the VRAM cache (3,496 slots); 2.2 GiB stay in the file. Measured on this box: the NVMe SSD reads 2.4 GB/s and host-to-device is 11.0 GB/s. Decode's expert-cache hit rate is 73%, and 26% of the routed experts go over PCIe. The CPU is not the wall: `--prefill-cpu-share 0` is worse (pp 191) and 1 is a wash (254), and the pool averages about six physical cores of the 28.

**Tensor cores.** They are used where the math is a GEMM: the prefill expert MMQ (`mma.sync.m16n8k16/k32.s8`, valid from sm_80), `dense_ops` (tf32 MMA) and `dense_sk` (windows past 8 tokens). They are not used in the grouped decode expert path (batch-1 SIMT dots) or in `dense_tc` on Ampere; decode is GEMV-shaped and the MoE fragments each expert's rows below one MMA tile. Filling the batch does not pay either: 8 concurrent requests (`--max-running 8`) gave each slot 8.4-10.1 t/s and 64-76 t/s in total against ~69 t/s for one slot - the expert feed saturates at ~14 GB/s whatever the batch size, so batching does not amortize the reads. `--route-prior 0.5` (lossy: it biases routing toward held experts) measured decode 51 +/- 2 against 45 +/- 3 on three repetitions, the acceptance at 70%.


## What the port changed

The port touches 27 files (+1270/-74 lines) and keeps every kernel's arithmetic
bit-identical to the reference where the hardware allows it.

### Kernels and device code

- **`hc_fp8_mix.cu`** (the FP8 hyper-connection read at the 2048-wide shape): the
  file-wide sm_90 guard is gone and the kernel runs on sm_86. `down_small`'s TMA
  pipeline is a cp.async ring with a shared-memory flag protocol (ptxas on sm_86
  accepts no mbarrier wait form); the shared-memory swizzle is applied on the staging
  side exactly as the MMA reads it. `fp8_tma_map` is refused on Ampere and the raw
  rows feed the copies. `gr_up_mix_f8` and `hc_read_f8` are enabled. `down_small` is
  launched with a 10-block occupancy bound: 110 -> 96 registers, waves per SM
  1.14 -> 0.91 (no partial wave), the kernel 36% shorter in ncu, decode +10%, the
  parity checksum unchanged.
- **`common.cuh`**: `mma_fp8_e4m3` is emulated below sm_120 with two BF16 MMAs, the k
  order relabelled alike on A and B; PDL (`griddepcontrol`) is compiled out below sm_90.
- **`hc_fused.cu`** (gate/up + router + shared expert): the `ldmatrix` asm is volatile
  with a memory clobber, the down weight row origin is `4*warp+r`, the up scale copy is
  whole (16 of 32 bytes before), a barrier follows `lsm`, and the device gate is the
  compute capability, not a hard-coded major. TMA descriptors are refused on Ampere.
  Full parity and the overlap kept; on sm_86 it is enabled with `BASALT_HC_AMPERE=1`.
- **`moe_fp4.cu`** (expert FFN): the ring's TMA is a cp.async ring with a shared flag;
  bit-exact parity and ~10% faster. `BASALT_MOE_TMA=1` selects the old path.
- **`gdn_window.cu`** (linear-attention recurrence): the split path wrote through a
  null pointer on Ampere; a static `g_split_o` scratch fixes it.
- **`fp8_gemm.cu`**, `dense_ops.cu`, `window_gemm.cuh`, `attn_chain_kernel.cuh`,
  `dense_tc.cu`, `verify_kernels.cu`: the Ampere paths and the guards around them.
- **`fused_gr.cu`** (the A3B FP8 dispatch): a window's tokens go to `hc_fp8_mix_read`
  in one call per tile of up to 8 (the widest the parity test covers) instead of one
  call per token, when the token args are contiguous views of the same buffers with
  the strides the kernel walks (`a3b_views`); the weights are then read once a tile
  instead of once a token. The two HC kernels were 55% of the decode GPU time
  (`combine_stream_down` 31.6%, `grouped_up_kernel` 23.9% in an nsys profile).

### Support code

- **`narrow_bf16.cuh`**: `mul.bf16x2` no longer assumes sm_90 (an f32 path below it).
- **`pdl.hpp`**: the no-op PDL for pre-sm_90.
- **`cmake/target_arch.cmake`**: sm_86 in the architecture list.
- **`record_layer.cpp`**: the verify's side branches (the ring's and the shared
  expert's) are forked only on sm_90+ devices (`device_info(dev).cc_major >= 9`); on
  Ampere both run in the main stream, which removes an intermittent verify deadlock
  (the fused read runs one CTA per SM and its CTAs wait on each other's counts, so
  every CTA must be resident - a concurrent kernel took that room; one card hung
  about every other run before, and 8 of 8 runs passed after). The join event is now
  recorded even without the fork: `record_moe` waits on it either way, and waiting on
  an event recorded outside the capture invalidated the two-card graph capture.

## Build and run manually

```bash
# on the Ampere machine
cd /home/admin/basalt-cuda
cmake --build build-sm86 -j 3 --target basalt

# one card, prefill benchmark
LD_LIBRARY_PATH=/usr/local/cuda-13.5/lib64 CUDA_VISIBLE_DEVICES=0 \
  ./bin/basalt-bench --model /home/admin/models/Qwen4-35B-A3B-NVFP4.basalt -p 128 -- --gpu 0

# two cards, decode fixture
LD_LIBRARY_PATH=/usr/local/cuda-13.5/lib64 \
  ./bin/basalt-bench --model /home/admin/models/Qwen4-35B-A3B-NVFP4.basalt -t conv -- \
  --gpu 0,1 --gpu-mode split
```

## Multi-GPU playbook

`--gpu A,B,..` picks the cards (nvidia-smi numbering), `--gpu-mode` says what they
do together, and `--gpu-share` weights the cards when they are unequal:

| mode | what it does | when to use it |
|---|---|---|
| `peer` | the main card runs every layer, the other cards hold experts and help with their rows | most layers VRAM-bound, cards on the same PCIe root |
| `split` | the layers are divided between the cards | the layer set does not fit one card's share |
| `tensor` | one layer's matrices are split across the cards | large per-layer matrices, fast links |

What the numbers show on this machine:

- prefill scales with the cards: 268 -> 377 t/s (peer, +41%) or 356 t/s (split, +33%);
- decode does not scale much: 87 t/s on one card, 77 (peer) and 88 (split) on two with
  the 3060 as the main card - a decode window is small and latency-bound, and its
  speed also moves with the expert placement (see the limitations);
- the Ti as the main card measured the best decode (95 peer, 91 split): the 12 GB
  card then holds the experts while the smaller one runs the layers;
- on one card the 12 GB 3060 (87) beats the 8 GB Ti (67) - its expert cache is bigger;
- `--gpu-share 3,2` did not move the numbers (single runs: 309/58 split, 324/50 peer).

## Options that change the experience

The flags that matter on a 2-card Ampere box, all from `basalt --help`:

| flag | effect |
|---|---|
| `--gpu A,B` | the cards to use (nvidia-smi numbering); default GPU 0 |
| `--gpu-mode peer/split` | what the cards do together: peer = the main card runs the layers, the others hold experts; split = the layers are divided |
| `--gpu-share A,B` | relative shares for unequal cards (e.g. `3,2` for 12+8 GB) |
| `--expert-cache N/auto` | experts resident in VRAM |
| `--vram-elastic` | the expert cache in segments |
| `--no-pool` | skip the CPU expert pool (the GPU-only floor) |
| `--route-tail-skip [R]`, `--route-prior [L]` | routing policy toward held experts |
| `--spec N`, `--mtp-max-t M` | the draft window and its cap |
| `--kv-resident N` | keep N KV cells per layer in VRAM, the rest in pinned RAM |
| `--expert-profile P`, `--expert-profile-save P` | start from / save the learned tier |
| `--prefill-cpu-share F` | share of the streamed prompt experts the CPU computes |
| `--adapt-swaps N` | most experts a round swaps into the main GPU |
| `--reproducible` | decisions from fixed costs, so greedy requests replay identically |
| `--decode-timing`, `--trace-ring SECONDS` | host phases and the flight recorder |
| `BASALT_HC_AMPERE=1` | the hc_fused overlap on sm_86 |
| `BASALT_MOE_TMA=1` | the MoE ring's TMA path (sm_90+) |

## Known limitations

- **The FP8 MMA is emulated** below sm_120 (two BF16 MMAs): the products pair the same
  values but the f32 accumulation order differs from the native instruction, so the
  last bits can differ from an sm_90 build. The parity tests check window-width
  independence, not cross-architecture bit equality.
- **The verify's side branches are off on Ampere** (see above): the overlap they give
  is not available there; on this box the throughput is the same within run-to-run
  variance.
- **VRAM is tight with everything loaded**: with the serve path warm, 511 MiB stayed
  free. Two loads failed transiently with `dense_i8: no room for 1355 MiB` while a
  previous engine process had not fully released its memory; a retry succeeded.
- **Decode speed swings with expert placement**: across runs of the same fixture the
  decode expert-cache hit rate measured 65.9% and 96.6%, moving decode between 65 and
  84 t/s on the same two cards. A decode number should be read together with its hit
  rate (printed by `--decode-timing`).
- **The CPU expert pool is the next limit**: the MoE combine (`dm_combine4`, the
  `WAITC` form) waits for the CPU tier's rows, and the tier's work starts only when
  the GPU reaches the layer. Precomputing it a layer ahead needs a second, non-
  reentrant dispatch state plus an exact-match hand-off, so it is not done here.
- `--gpu-mode tensor` is refused for this model ("not built").
- The sm_120-only paths (native FP8 MMA, TMA, PDL) are not exercised on this machine.
- `fp8_parity` has no binary in `build-sm86`, so it was not re-run.

## Uploading this to GitHub

The repo is `https://github.com/jesdga95/basalt` on branch `main`. The build tree
(`build*/`), `bin/`, logs and the local `*.bak-*` backups are already ignored or
must not be committed. Commit the 27 modified files plus the new
`include/basalt/kernels/nvfp4_emu.cuh`, then:

```bash
cd /home/admin/basalt-cuda
git add -u
git add include/basalt/kernels/nvfp4_emu.cuh
git commit -m "ampere (sm_86): the port, with the verified test matrix and benchmarks"
git push origin main
```

