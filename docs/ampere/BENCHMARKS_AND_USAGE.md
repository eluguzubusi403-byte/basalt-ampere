# Qwen4-35B-A3B-NVFP4 on RTX 3060 (Ampere, sm_86) - benchmarks and usage

One document for the numbers measured on this box and for how to run the engine by hand and
connect to its API. The port report (what changed in the code) is `docs/ampere/README.md`;
this file is the measurement and operations companion.

## Hardware and software

| | |
|---|---|
| GPUs | RTX 3060 12 GB + RTX 3060 Ti 8 GB (sm_86, 28 SMs each, PCIe) |
| CPU | 2x Xeon E5-2680 v4 (28 physical cores), AVX2, no AVX-512 |
| RAM | 62 GiB |
| OS / driver | Ubuntu, CUDA 13.5 toolkit at `/usr/local/cuda-13.5` |
| Model pack | `Qwen4-35B-A3B-NVFP4.basalt` (~34.4 GB on disk, ~19.9 GiB of weights loaded) |

The expert kernels run on AVX-2 here (the engine warns once at start: no AVX-512).

## Build

The build directory on this machine is `build-sm86`:

```bash
cd /home/admin/basalt-cuda
cmake --build build-sm86 -j 3 --target basalt
```

For a fresh checkout see `docs/building.md` (the sm_86 architecture is already in the
project's arch list; the CUDA toolkit is found through `CUDA_HOME`/`nvcc`).

## Run by hand

Every command below passes the two cards as `--gpu 1,0` (nvidia-smi order: 1 = the Ti, the
main card, 0 = the 3060, the peer) and needs the CUDA libraries on the path:

```bash
cd /home/admin/basalt-cuda
export LD_LIBRARY_PATH=/usr/local/cuda-13.5/lib64
M=/home/admin/models/Qwen4-35B-A3B-NVFP4.basalt
```

Benchmark (the standard decode fixture, 3 repetitions, fixed seed):

```bash
./bin/basalt-bench --model $M -p 128 -t conv -r 3 --seed 1 --logs /tmp/q4 \
  -- --gpu 1,0 --gpu-mode peer
```

Server (OpenAI-compatible API on port 8391; `--host 0.0.0.0` if other machines must reach it):

```bash
CUDA_VISIBLE_DEVICES=0,1 ./bin/basalt serve --model $M \
  --gpu 1,0 --gpu-mode split --max-context 8192 --max-running 16 \
  --host 127.0.0.1 --port 8391
```

The `--gpu-mode` choice matters: `peer` is fastest for one stream, `split` is fastest when
several requests run at once (see the serving table). `--max-running` is the slot count.

## Connect to the API

The server speaks the OpenAI API (and an Anthropic-style endpoint), with no API key by
default. The model id is the one `/v1/models` reports (`Qwen4-35B-A3B`).

```bash
curl -s http://127.0.0.1:8391/v1/models

curl -s http://127.0.0.1:8391/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Explain a B-tree."}],
       "max_tokens":256,"temperature":0.6}'
```

With the OpenAI Python client:

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8391/v1", api_key="none")
r = c.chat.completions.create(model="Qwen4-35B-A3B",
                             messages=[{"role": "user", "content": "Explain a B-tree."}])
print(r.choices[0].message.content)
```

From another machine on the network, start the server with `--host 0.0.0.0` and use
`http://192.168.10.252:8391/v1` as the base URL.

## Benchmarks

All decode numbers are the engine's own count, `basalt-bench -p 128 -t conv -r 3 --seed 1`
unless noted. Model load is ~18-20 s; each fixture run decodes ~1000-1200 tokens.

### Single stream

| configuration | decode (t/s) | accept % | draft len |
|---|---:|---:|---:|
| Ti main + peer (default this box) | **90 +/- 4** | 66.6 | 2.57 |
| Ti main + peer, 9 repetitions (earlier session) | 91 +/- 5 | 66.5 | 2.57 |
| Ti main + peer, without the DM MoE tail | 87 +/- 5 | - | - |
| Ti main + split | 77 +/- 1 | 63.8 | 2.42 |
| RTX 3060 alone (12 GB) | 78 | 67.6 | 2.69 |
| RTX 3060 Ti alone (8 GB) | 67 | 66.3 | 2.36 |
| no speculation (`--spec 0`) | 48 | - | - |

Speculation is worth ~1.9x over plain decode. The 12 GB card wins solo because expert
residency matters more than the faster chip.

### Tuning knobs - all neutral on this build

3 reps, seed 1, against the 90 +/- 4 baseline: `--spec 4/6/10/12/16` (85/87/90/90/90;
the cap does not bind), `--drafter dflash2` (88), `--mtp-max-t 4/6` (84/87),
`--relaxed-drafting` (89), `--kv int8` (87), `--route-prior 0.5` (89),
`--route-tail-skip` (89), `--gpu-share 0.4,0.6 / 0.5,0.5 / 0.6,0.4 / 0.35,0.65`
(91/88/89/87). Nothing beat the baseline beyond its noise band (87-91).

### Serving (aggregate)

128-token requests, 128 completion tokens each, one server per row, `split` unless noted.
"steady" is the aggregate decode rate from the server's live lines; "wall" is the client's
end-to-end tokens/second.

| slots | ctx | wall (t/s) | steady (t/s) | per slot |
|---:|---:|---:|---:|---:|
| 4 | 8192 | 23.2 | ~154 | 29-40 |
| 8 | 8192 | 40.4 | ~144 | ~18 |
| 16 | 8192 | 62.7 | ~240 | ~11-15 |
| 24 | 8192 | 75.3 | ~232 | ~9-10 |
| 32 | 8192 | 79.8 | ~215 | ~3.7-7 |
| 24 | 4096 | 78.9 | ~250 | - |
| 32 | 4096 | 88.6 | ~253 | - |
| 16 (peer) | 8192 | 54.6 | ~205 | ~10-13 |

Reading: more slots raise the aggregate but lower each user's speed; 4 users get ~34 t/s
each, not 90/4. The context is the slot budget: at 8192 the expert cache loses 32 slots to
the KV sessions (hit 92% -> 80%), at 4096 the same 32 slots keep it (hit ~92%). The sweet
spot is 16 slots at 8192 ctx (~240 t/s) or 32 slots at 4096 ctx (~253 t/s).

### Context capacity

A 1,048,576-token request: 238,080 cells with fp16 KV, 527,616 with `--kv int8`, 947,200
with `--kv q4_0`. A 262,144-token request is fully backed with fp16 KV.

## Publishing this checkout

The tree carries untracked `*.bak-*` backups that must not be published (they are now in
`.gitignore`), and `docs/ampere/README.md` may have local edits of your own.

```bash
cd /home/admin/basalt-cuda
git status --short          # check: only intended files
git add .gitignore docs/ampere/BENCHMARKS_AND_USAGE.md
git commit -m "ampere docs: Qwen4 benchmarks and usage"
git push origin main        # the existing remote: github.com/jesdga95/basalt
```

To publish to a different repository instead:

```bash
git remote add pub https://github.com/<user>/<repo>.git
git push pub main
```

