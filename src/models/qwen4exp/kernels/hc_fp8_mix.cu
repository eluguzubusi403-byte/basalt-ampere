// src/models/qwen4exp/kernels/hc_fp8_mix.cu - the hyper-connection read of a verify window at the 2048-wide shape (hc_lr 256)
// as NInfer's FP8 gated-residual mix chain (Apache-2.0, see THIRD_PARTY_LICENSES), ported verbatim from ninfer
// src/ops/gated_residual/mix/fp8/rtx5090/{fused_prefill.cuh (combine_stream_encode), small.cuh (down_small,
// finish_small_down, grouped_up_kernel), shapes/fused_h2048.cu} and
// mix/fp8/kernel/output.cuh.  The stream route of a few tokens is Basalt's: NInfer's (small_mix.cuh) computes in BF16 on
// CUDA cores, so a token's bits would depend on its window's size.
//
// The matrices are the pack's hc_fp8 copies (E4M3 codes, one BF16 scale a row, rounded once from the checkpoint's BF16).
// The chain at m tokens:
//   m <= 2:   combine_stream_down (the encoded route's combine, codes, down product and SiLU in one kernel) +
//             grouped_up_kernel quantizing the rank vector itself: the same bits as the route below
//   m > 2:    combine_stream_encode (R', the norms, E4M3 codes per K segment, injection dots) + down_small (TMA) +
//             finish_small_down (silu, E4M3 rank vector) + the up product with the fused gate/mix epilogue:
//             grouped_up_kernel in tiles of 16 columns
// Every width takes the same K segments (16 a stream row) and the same up kernel: a token's bits do not depend on its
// window.
//
// Where Basalt's state differs from NInfer's, only the loads and stores at the boundary change: the residual R and
// the block output are FP32 rows (the block output may be the routed experts' combine, formed here), the injection
// coefficients are carried raw (gate 2 sigmoid(inj / 4) applied where read), the norm gain is the FP32 (1 + w), the
// normalized rows the epilogues read are a BF16 copy the combine writes, and the mixed rows are FP32.
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include "basalt/kernels/fp8_tma/fp8_gemm.cuh"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <mutex>
#include <unordered_map>

namespace basalt::kernels {
namespace {
using namespace fp8_tma;
using Bf = __nv_bfloat16;
using Pair = __nv_bfloat162;

template <int Width, int Rank>
struct Geometry {
    static constexpr int kWidth = Width, kRank = Rank, kStreams = 4;
    static constexpr int kTotal = Width * kStreams;
};
using Hc2048 = Geometry<2048, 256>;
using G = Hc2048;

constexpr int kMaxColumns = 512;   // NInfer's fused medium route (kMedium)

// ---- Basalt's inputs ------------------------------------------------------------------------------------------------

enum class Mode { None, Block, Parts };   // R' = R; R + bo * gate; R + (sum_j w_j parts_j + shared) * gate

struct Inputs {
    const float* R;
    float* R_out;
    const float* bo;        // [m][H]
    const float* c_parts;   // [m][c_k][H]
    const float* c_w;       // [m][c_k]
    const float* c_shared;  // [m][H] or null
    int c_k;
    const float* inj_prev;  // [m][4], raw
    const float* w_norm;    // [4H], (1 + w)
    float epsilon;
    int columns;
};

__device__ __forceinline__ float gate_of(const Inputs& o, int row) { return 2.F * sigmoid(o.inj_prev[row] * .25F); }

// Eight consecutive block-output values of token t at feature d.
template <Mode M>
__device__ __forceinline__ void block8(const Inputs& o, int t, int d, float (&b)[8]) {
    if constexpr (M == Mode::Block) {
        const float4 lo = load_vec<float4>(o.bo + (std::int64_t) t * G::kWidth + d);
        const float4 hi = load_vec<float4>(o.bo + (std::int64_t) t * G::kWidth + d + 4);
        b[0] = lo.x; b[1] = lo.y; b[2] = lo.z; b[3] = lo.w; b[4] = hi.x; b[5] = hi.y; b[6] = hi.z; b[7] = hi.w;
    } else if constexpr (M == Mode::Parts) {
        const float* p = o.c_parts + (std::int64_t) t * o.c_k * G::kWidth + d;
        const float* w = o.c_w + t * o.c_k;
        float4 lo = load_vec<float4>(p), hi = load_vec<float4>(p + 4);
        const float w0 = w[0];
        b[0] = lo.x * w0; b[1] = lo.y * w0; b[2] = lo.z * w0; b[3] = lo.w * w0;
        b[4] = hi.x * w0; b[5] = hi.y * w0; b[6] = hi.z * w0; b[7] = hi.w * w0;
        for (int j = 1; j < o.c_k; ++j) {
            lo = load_vec<float4>(p + (std::int64_t) j * G::kWidth);
            hi = load_vec<float4>(p + (std::int64_t) j * G::kWidth + 4);
            const float wj = w[j];
            b[0] = fmaf(lo.x, wj, b[0]); b[1] = fmaf(lo.y, wj, b[1]); b[2] = fmaf(lo.z, wj, b[2]); b[3] = fmaf(lo.w, wj, b[3]);
            b[4] = fmaf(hi.x, wj, b[4]); b[5] = fmaf(hi.y, wj, b[5]); b[6] = fmaf(hi.z, wj, b[6]); b[7] = fmaf(hi.w, wj, b[7]);
        }
        if (o.c_shared != nullptr) {
            lo = load_vec<float4>(o.c_shared + (std::int64_t) t * G::kWidth + d);
            hi = load_vec<float4>(o.c_shared + (std::int64_t) t * G::kWidth + d + 4);
            b[0] += lo.x; b[1] += lo.y; b[2] += lo.z; b[3] += lo.w; b[4] += hi.x; b[5] += hi.y; b[6] += hi.z; b[7] += hi.w;
        }
    }
}

// combine_pack: eight values of residual row `row` (token t, stream row % 4) at feature d, updated; `dest` takes them
// (null: none).  Adds their squares to sum.
template <Mode M>
__device__ __forceinline__ void combine8(const Inputs& o, int t, std::int64_t row, int d, float (&v)[8], float& sum,
                                         float* dest) {
    const float* in = o.R + row * G::kWidth + d;
    const float4 lo = load_vec<float4>(in), hi = load_vec<float4>(in + 4);
    v[0] = lo.x; v[1] = lo.y; v[2] = lo.z; v[3] = lo.w; v[4] = hi.x; v[5] = hi.y; v[6] = hi.z; v[7] = hi.w;
    if constexpr (M != Mode::None) {
        float b[8];
        block8<M>(o, t, d, b);
        const float gate = gate_of(o, (int) row);
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = fmaf(b[i], gate, v[i]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += v[i] * v[i];
    if (dest != nullptr) {
        store_vec(dest + row * G::kWidth + d, make_float4(v[0], v[1], v[2], v[3]));
        store_vec(dest + row * G::kWidth + d + 4, make_float4(v[4], v[5], v[6], v[7]));
    }
}

// normalize_pair over FP32 values and the FP32 gain (1 + w): the normalized BF16 words
__device__ __forceinline__ Bf16x8Pack normalize8(const float (&v)[8], const float* gain, float inverse) {
    const float4 g0 = load_vec<float4>(gain), g1 = load_vec<float4>(gain + 4);
    const float w[8]{g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    Bf16x8Pack r;
#pragma unroll
    for (int p = 0; p < 4; ++p)
        r.pair[p] = __floats2bfloat162_rn(v[2 * p] * inverse * w[2 * p], v[2 * p + 1] * inverse * w[2 * p + 1]);
    return r;
}

// ---- outputs (mix/fp8/kernel/output.cuh) ----------------------------------------------------------------------------

struct UpOutput {
    const Bf* z;     // the normalized rows, BF16 [m][4H]
    float* x;        // the mixed rows, FP32 [m][H]
    int columns;
};

// Store adjacent FP32 sigmoid values in 8-feature groups. Rotate the shared-memory bank groups by feature block so MMA
// writers and output readers can use vectors.
struct PackedGateOutput {
    template <int Tokens>
    __device__ static int at(int row, int token) {
        static_assert(Tokens % 8 == 0);
        return ((row / 8) * (Tokens / 8) + token / 8) * 64 + ((token % 8) ^ ((row / 8) % 4)) * 8 + row % 8;
    }

    template <class S>
    __device__ static void store(UpOutput o, const float* shared, int first, int token0) {
        constexpr int Features = S::kBlockRows / G::kStreams;
        constexpr int Tokens = S::kBlockTokens, Vectors = Features / 8;
        static_assert(S::kBlockRows % (G::kStreams * 8) == 0);
        for (int i = threadIdx.x; i < Tokens * Vectors; i += S::kThreads) {
            const int t = i / Vectors, d = i % Vectors * 8;
            const auto token = std::int64_t(token0) + t;
            if (token < o.columns) {
                float2 acc[4]{};
#pragma unroll
                for (int stream = 0; stream < G::kStreams; ++stream) {
                    const auto* z = o.z + token * G::kTotal + stream * G::kWidth + first / G::kStreams + d;
                    const uint4 bits = load_vec<uint4>(z);
                    const auto residual = load_vec<Bf16x8Pack>(&bits);
                    const auto* source = shared + at<Tokens>(stream * Features + d, t);
                    const auto lo = load_vec<float4>(source);
                    const auto hi = load_vec<float4>(source + 4);
                    const float2 gates[4]{{lo.x, lo.y}, {lo.z, lo.w}, {hi.x, hi.y}, {hi.z, hi.w}};
#pragma unroll
                    for (int pair = 0; pair < 4; ++pair) {
                        const auto x = __bfloat1622float2(residual.pair[pair]);
                        acc[pair].x += __fmul_rn(gates[pair].x, x.x);
                        acc[pair].y += __fmul_rn(gates[pair].y, x.y);
                    }
                }
                float* out = o.x + token * G::kWidth + first / G::kStreams + d;
                store_vec(out, make_float4(acc[0].x * .25F, acc[0].y * .25F, acc[1].x * .25F, acc[1].y * .25F));
                store_vec(out + 4, make_float4(acc[2].x * .25F, acc[2].y * .25F, acc[3].x * .25F, acc[3].y * .25F));
            }
        }
    }
};

// Pairwise, 8x8 microtiles match A8 MMA lanes.
template <bool Coalesced = false>
struct A8UpEpilogue {
    struct GateInput {
        float2 normalized;
        float2 weight_scale;
    };

    template <class S>
    static constexpr int kSharedBytes = S::kBlockRows * S::kBlockTokens * 4;

    template <int Tokens>
    __device__ static int at(int r, int t) {
        static_assert(Tokens % 8 == 0);
        return ((r / 8) * (Tokens / 8) + t / 8) * 64 + (t % 8) * 8 + r % 8;
    }

    template <class S, bool GuardGates, class A, class LoadGateInput>
    __device__ __forceinline__ static void finish(UpOutput o, unsigned char* storage, A& values, int first, int token0,
                                                  LoadGateInput load) {
        constexpr int Rows = S::kBlockRows, Tokens = S::kBlockTokens, F = Rows / 4;
        static_assert(Rows % (4 * 8) == 0);
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        const int wr = warp % S::kWarpsRows, wt = warp / S::kWarpsRows;
        auto* c = reinterpret_cast<float*>(storage);
        const auto store = [&](int r, int t, int token, float x, float y) {
            if (!GuardGates || token < o.columns) {
                const auto gate = load(r, t, token);
                *reinterpret_cast<float2*>(c + at<Tokens>(r, t)) =
                    make_float2(sigmoid(x * gate.weight_scale.x) * gate.normalized.x,
                                sigmoid(y * gate.weight_scale.y) * gate.normalized.y);
            }
        };
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int t = wt * S::kWarpTokens + mt * 16 + (lane >> 2);
            const int token = GuardGates ? token0 + t : min(token0 + t, o.columns - 1);
            const int next = GuardGates ? token0 + t + 8 : min(token0 + t + 8, o.columns - 1);
#pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr) {
                const int r = wr * S::kWarpRows + mr * 8 + 2 * (lane & 3);
                const auto& v = values[mt][mr];
                store(r, t, token, v[0], v[1]);
                store(r, t + 8, next, v[2], v[3]);
            }
        }
        __syncthreads();
        for (int tile = warp; tile < Tokens / 8 * (F / 8); tile += S::kThreads / 32) {
            const int t = tile / (F / 8) * 8 + (lane >> 2), d = tile % (F / 8) * 8 + 2 * (lane & 3);
            if (token0 + t < o.columns) {
                float2 sum{0, 0};
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const auto x = *reinterpret_cast<const float2*>(c + at<Tokens>(s * F + d, t));
                    sum.x += x.x;
                    sum.y += x.y;
                }
                *reinterpret_cast<float2*>(o.x + std::int64_t(token0 + t) * G::kWidth + first / 4 + d) =
                    make_float2(sum.x * .25F, sum.y * .25F);
            }
        }
    }

    template <class S, bool Full, class A>
    __device__ void finish_tile(UpOutput o, unsigned char* storage, A& values, int first, int token0, int, int) const {
        if constexpr (Coalesced) {
            constexpr int Tokens = S::kBlockTokens;
            const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
            const int wr = warp % S::kWarpsRows, wt = warp / S::kWarpsRows;
            auto* c = reinterpret_cast<float*>(storage);
#pragma unroll
            for (int mt = 0; mt < S::kMmaTokens; ++mt) {
                const int t = wt * S::kWarpTokens + mt * 16 + lane / 4;
#pragma unroll
                for (int mr = 0; mr < S::kMmaRows; ++mr) {
                    const int r = wr * S::kWarpRows + mr * 8 + 2 * (lane % 4);
                    const auto& v = values[mt][mr];
                    store_vec(c + PackedGateOutput::template at<Tokens>(r, t), make_float2(sigmoid(v[0]), sigmoid(v[1])));
                    store_vec(c + PackedGateOutput::template at<Tokens>(r, t + 8), make_float2(sigmoid(v[2]), sigmoid(v[3])));
                }
            }
            __syncthreads();
            // Full describes the encoded tile and can include private padding.
            PackedGateOutput::template store<S>(o, c, first, token0);
        } else {
            const auto load = [&](int row, int, int token) {
                constexpr int Features = S::kBlockRows / 4;
                const int stream = row / Features, d = first / 4 + row % Features;
                const auto z = load_vec<Pair>(o.z + (std::int64_t(token) * 4 + stream) * G::kWidth + d);
                return GateInput{__bfloat1622float2(z), make_float2(1.F, 1.F)};
            };
            finish<S, false>(o, storage, values, first, token0, load);
        }
    }
};

// ---- m > 2: the combine and the encoded down (fused_prefill.cuh, small.cuh) ---------------------------------------

template <int Parts, int Rows>
struct Segment : G {
    static constexpr int kSegmentPartitions = Parts, kSegmentK = kTotal / Parts;
    static constexpr int kSmallRows = Rows, kUpGroup = kRank;
    static constexpr bool kTokenMajorPartials = true;
};

// One CTA owns a stream. Each K segment supplies its scale and BF16 injection partials to the down reduction.
template <class S, Mode M, bool Inject>
__global__ __launch_bounds__(256) void combine_stream_encode(Inputs o, const Bf* weight, std::uint8_t* codes,
                                                             float* controls, Bf* normalized) {
    constexpr int H = S::kWidth, Parts = S::kSegmentPartitions, LocalParts = Parts / 4;
    static_assert(Parts >= 4 && Parts <= 32);
    constexpr int WarpsPerPart = 8 / LocalParts;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, t = blockIdx.x / 4, s = blockIdx.x % 4;
    const int start = (t * 4 + s) * H + tid * 8;
    float sum = 0;
    const int row = t * 4 + s;
    float v[8];
    // a programmatic launch: the down kernel's blocks are scheduled at once and wait for this grid themselves
    if (tid == 0) trigger_dependents();
    wait_for_dependencies();
    combine8<M>(o, t, row, tid * 8, v, sum, M != Mode::None || o.R_out != o.R ? o.R_out : nullptr);
    __shared__ float sums[8], inverse, warp_maxima[8], warp_dots[4][8], segment_scales[LocalParts];
    sum = block_reduce_sum<256>(sum, sums);
    if (tid == 0) inverse = rsqrtf(sum * (1.F / H) + o.epsilon);
    __syncthreads();
    const Bf16x8Pack xn = normalize8(v, o.w_norm + s * H + tid * 8, inverse);
    store_vec(normalized + start, load_vec<uint4>(&xn));
    float2 x[4];
    float maximum = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        x[p] = __bfloat1622float2(xn.pair[p]);
        maximum = fmaxf(maximum, fmaxf(fabsf(x[p].x), fabsf(x[p].y)));
    }
    if constexpr (Inject) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto w = load_vec<Bf16x8Pack>(weight + (j * 4 + s) * H + tid * 8);
            float a = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                auto y = __bfloat1622float2(w.pair[p]);
                a = fmaf(x[p].x, y.x, a);
                a = fmaf(x[p].y, y.y, a);
            }
            a = warp_reduce_sum(a);
            if (lane == 0) warp_dots[j][warp] = a;
        }
    }
    maximum = warp_max(maximum);
    if (lane == 0) warp_maxima[warp] = maximum;
    __syncthreads();
    const int part = warp / WarpsPerPart, idx = t * Parts + s * LocalParts + part;
    if (warp % WarpsPerPart == 0) {
        if (lane == 0) {
            maximum = warp_maxima[warp];
#pragma unroll
            for (int i = 1; i < WarpsPerPart; ++i) maximum = fmaxf(maximum, warp_maxima[warp + i]);
            controls[idx] = segment_scales[part] = maximum / 448.F;
        }
        if constexpr (Inject)
            if (lane < 4) {
                float a = warp_dots[lane][warp];
#pragma unroll
                for (int i = 1; i < WarpsPerPart; ++i) a += warp_dots[lane][warp + i];
                controls[o.columns * Parts + idx * 4 + lane] = a;
            }
    }
    __syncthreads();
    const float inv = segment_scales[part] > 0 ? 1.F / segment_scales[part] : 0;
    alignas(8) std::uint16_t bits[4];
#pragma unroll
    for (int p = 0; p < 4; ++p)
        bits[p] = __nv_cvt_float2_to_fp8x2(make_float2(x[p].x * inv, x[p].y * inv), __NV_SATFINITE, __NV_E4M3);
    store_vec(codes + start, load_vec<uint2>(bits));
}

template <class Sg, int Columns>
struct SmallDownSchedule : Fp8A8TmaMmaSchedule<Columns, Sg::kSmallRows, 128, Columns / 16, Sg::kSmallRows / 16, 2, 1> {
    static constexpr std::size_t kPartialBytes = std::size_t(Sg::kRank) * Sg::kSegmentPartitions * Columns * sizeof(float);
};

// The raw source rows for the Ampere path (the tensor maps are sm_90+ only): the activation matrix [tokens][x_stride]
// and the weight matrix [rows][w_stride], both E4M3 bytes with k contiguous.
struct DownRaw {
    const std::uint8_t* x = nullptr;
    const std::uint8_t* w = nullptr;
    int x_stride = 0, w_stride = 0, tokens = 0;
};
// Every CTA owns one fixed row/K partition and publishes raw FP32 partials.
template <class Sg, int Columns>
__global__ __launch_bounds__(SmallDownSchedule<Sg, Columns>::kThreads, 10) void down_small(
    const __grid_constant__ Fp8TmaDescriptors maps, DownRaw raw, float* partials) {
    if (threadIdx.x == 0) trigger_dependents();
    using S = SmallDownSchedule<Sg, Columns>;
    constexpr int Rows = S::kBlockRows, K = S::kBlockK, Stages = S::kStages;
    constexpr int Steps = Sg::kSegmentK / K;
    static_assert(Sg::kSegmentK % K == 0 && Sg::kRank % Rows == 0);
    extern __shared__ __align__(128) unsigned char storage[];
    auto* x = storage;
    auto* w = x + Stages * Columns * K;
    auto* full = reinterpret_cast<std::uint64_t*>(storage + S::kStorageBytes);
    auto* empty = full + Stages;
    const int row = blockIdx.x / Sg::kSegmentPartitions * Rows;
    const int first_k = blockIdx.x % Sg::kSegmentPartitions * Steps;
    const int token0 = Sg::kTokenMajorPartials ? blockIdx.y * Columns : 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < Stages; ++stage) {
            cta_mbarrier_init(full + stage, 1);
            cta_mbarrier_init(empty + stage, S::kConsumerWarps);
        }
        cta_mbarrier_fence_init();
    }
#else
    // no mbarrier wait forms below sm_90: shared flags (full published by the producer, empty counted by the consumers)
    int* const fullf = reinterpret_cast<int*>(storage + S::kStorageBytes);
    int* const emptyf = fullf + Stages;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < Stages; ++stage) {
            fullf[stage] = 0;
            emptyf[stage] = S::kConsumerWarps;
        }
    }
#endif
    __syncthreads();
    if (threadIdx.x < S::kProducerThreads) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (threadIdx.x == 0) {
#pragma unroll
            for (int kt = 0; kt < Steps; ++kt) {
                const int stage = kt % Stages;
                cta_mbarrier_wait(empty + stage, 1U ^ ((kt / Stages) & 1U));
                cta_mbarrier_arrive_expect_tx(full + stage, (Columns + Rows) * K);
                tma_load_2d(x + stage * Columns * K, maps.activation.get(), (first_k + kt) * K, token0, full + stage);
                tma_load_2d(w + stage * Rows * K, maps.weight.get(), (first_k + kt) * K, row, full + stage);
            }
        }
#else
        // the tensor map's boxes as plain rows, staged by this warp with cp.async
        const int lane = threadIdx.x & 31;
        for (int kt = 0; kt < Steps; ++kt) {
            const int stage = kt % Stages;
            if (lane == 0) {
                while (atomicAdd(emptyf + stage, 0) < S::kConsumerWarps) {}
                atomicExch(emptyf + stage, 0);
            }
            __syncwarp();
            const int kk = (first_k + kt) * K;
#pragma unroll
            for (int c = lane * 16; c < Columns * K; c += 32 * 16) {
                const int cr = c / K, ck = c % K;
                const int tk = token0 + cr;
                cp_async_zfill<16, Cache::cg>(
                    x + stage * Columns * K + cr * K + fp8_mma_shared_byte<S>(cr, ck),
                    raw.x + (size_t) (tk < raw.tokens ? tk : raw.tokens - 1) * raw.x_stride + kk + ck,
                    tk < raw.tokens ? 16 : 0);
            }
#pragma unroll
            for (int c = lane * 16; c < Rows * K; c += 32 * 16) {
                const int cr = c / K, ck = c % K;
                cp_async<16, Cache::cg>(w + stage * Rows * K + cr * K + fp8_mma_shared_byte<S>(cr, ck),
                                        raw.w + (size_t) (row + cr) * raw.w_stride + kk + ck);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();
            if (lane == 0) {
                __threadfence_block();
                fullf[stage] = kt / Stages + 1;
            }
        }
#endif
        return;
    }
    const int warp = (threadIdx.x - S::kProducerThreads) / 32, lane = threadIdx.x % 32;
    float sum[S::kMmaTokens][S::kMmaRows][4]{};
#pragma unroll
    for (int kt = 0; kt < Steps; ++kt) {
        const int stage = kt % Stages;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        cta_mbarrier_wait(full + stage, (kt / Stages) & 1U);
#else
        const int want = kt / Stages + 1;
        while (*(volatile int*) (fullf + stage) < want) {}
        __threadfence_block();
#endif
        fp8_mma_compute_stage<S>(x + stage * Columns * K, w + stage * Rows * K, sum, warp, lane);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        cta_fence_reads_before_refill();
        __syncwarp();
        if (lane == 0) cta_mbarrier_arrive(empty + stage);
#else
        __syncwarp();
        if (lane == 0) {
            __threadfence_block();
            atomicAdd(emptyf + stage, 1);
        }
#endif
    }
#pragma unroll
    for (int mt = 0; mt < S::kMmaTokens; ++mt) {
        const int token = warp / S::kWarpsRows * S::kWarpTokens + mt * 16 + lane / 4;
#pragma unroll
        for (int mr = 0; mr < S::kMmaRows; ++mr) {
            const int r = warp % S::kWarpsRows * S::kWarpRows + mr * 8 + 2 * (lane % 4);
            constexpr int TokenStride = Sg::kTokenMajorPartials ? Sg::kSegmentPartitions * Sg::kRank : Rows;
            const int part = blockIdx.x % Sg::kSegmentPartitions;
            auto* out = Sg::kTokenMajorPartials
                            ? partials + ((token0 + token) * Sg::kSegmentPartitions + part) * Sg::kRank + row + r
                            : partials + blockIdx.x * Columns * Rows + token * Rows + r;
            *reinterpret_cast<float2*>(out) = make_float2(sum[mt][mr][0], sum[mt][mr][1]);
            *reinterpret_cast<float2*>(out + 8 * TokenStride) = make_float2(sum[mt][mr][2], sum[mt][mr][3]);
        }
    }
}

// ---- BASALT_HC_WCACHE=1: the down weight's E4M3 -> BF16 decode cached once ----------------------------------------
//
// On sm86 the FP8 MMA is emulated: mma_fp8_e4m3 decodes both operand fragments to BF16 and runs two BF16 MMAs.  The
// weight (the B operand) is constant across reads, so its four decoded registers per (CTA, k step, mma row, lane)
// are decoded once at registration and loaded as 16 bytes in the kernel.  The A operand keeps the online decode.
// The cached values are exactly what pair(b0, 0), pair(b0, 2), pair(b1, 0), pair(b1, 2) produced, so the MMAs and
// their k relabeling are unchanged and the output is bit for bit the same.
// BASALT_HC_WCACHE=1 builds the caches and runs the cached kernel; BASALT_HC_WCACHE_PAD=1 builds them and keeps the
// old kernel (the VRAM-equalized control: the expert cache is the same in both arms); unset = no caches at all.
// The caches are built at verifier init (the weights are loaded, graph capture has not started).
namespace {
std::mutex g_wmu;
float* g_dbg_partials[2] = {nullptr, nullptr};   // BASALT_HC_WCACHE_DEBUG: both kernels' partials, compared at exit
std::unordered_map<const void*, unsigned*>& wcache_map() {
    static std::unordered_map<const void*, unsigned*> m;
    return m;
}
int wcache_mode() {   // 0 off, 1 build only (control), 2 build and use
    static const int mode = [] {
        const char* e = std::getenv("BASALT_HC_WCACHE");
        if (e != nullptr && e[0] == '1') return 2;
        const char* p = std::getenv("BASALT_HC_WCACHE_PAD");
        return p != nullptr && p[0] == '1' ? 1 : 0;
    }();
    return mode;
}
bool wcache_use() { return wcache_mode() == 2; }   // run the cached kernel
bool wcache_skip() {   // BASALT_HC_WCACHE_SKIP=1: the A rows of a window narrower than 9 tokens that are padding
    static const bool on = [] {   // (ldmatrix.x4 regs 1 and 3 come from rows 8-15 only) are written as BF16 zero
        const char* e = std::getenv("BASALT_HC_WCACHE_SKIP");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}
const unsigned* wcache_find(const void* codes) {
    if (!wcache_use()) return nullptr;
    std::lock_guard<std::mutex> lock(g_wmu);
    const auto it = wcache_map().find(codes);
    return it == wcache_map().end() ? nullptr : it->second;
}
}  // namespace

// One block per (row block, K partition) of the down GEMM: stage the 16x128 weight tile exactly as down_small's
// producer does on Ampere, then run the same ldmatrix + pair the consumer would, storing the four decoded registers
// per (k step, mma row, lane).  The layout is [CTA][16 k steps][2 mma rows][32 lanes][4 registers].
template <class Sg, int Columns>
__global__ void down_wcache_kernel(const std::uint8_t* w, unsigned* cache) {
    using S = SmallDownSchedule<Sg, Columns>;
    constexpr int Rows = S::kBlockRows, K = S::kBlockK, Steps = Sg::kSegmentK / K;
    extern __shared__ __align__(128) unsigned char storage[];
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x / Sg::kSegmentPartitions * Rows;
    const int first_k = blockIdx.x % Sg::kSegmentPartitions * Steps;
    for (int kt = 0; kt < Steps; ++kt) {
        for (int c = lane * 16; c < Rows * K; c += 32 * 16) {
            const int cr = c / K, ck = c % K;
            *reinterpret_cast<uint4*>(storage + cr * K + fp8_mma_shared_byte<S>(cr, ck)) =
                *reinterpret_cast<const uint4*>(w + (size_t) (row + cr) * G::kTotal + (first_k + kt) * K + ck);
        }
        __syncwarp();
        for (int k_step = 0; k_step < S::kMmaK; ++k_step) {
            for (int mma_row = 0; mma_row < S::kMmaRows; ++mma_row) {
                const int brow = mma_row * 8 + (lane & 7);
                const int logical_byte = k_step * 32 + ((lane >> 3) & 1) * 16;
                const int phys = fp8_mma_shared_byte<S>(brow, logical_byte);
                unsigned b0 = 0, b1 = 0;
                ldmatrix_x2(b0, b1, smem_addr(storage + brow * K + phys));
                unsigned* out = cache +
                                ((((size_t) blockIdx.x * (Steps * S::kMmaK) + (kt * S::kMmaK + k_step)) * S::kMmaRows +
                                  mma_row) * 32 + lane) * 4;
                out[0] = e4m3x2_bf16x2(b0 & 0xffffu);
                out[1] = e4m3x2_bf16x2(b0 >> 16);
                out[2] = e4m3x2_bf16x2(b1 & 0xffffu);
                out[3] = e4m3x2_bf16x2(b1 >> 16);
            }
        }
        __syncwarp();
    }
}

// The shared bytes of the cached down kernel: the x stages only (the weight no longer goes through shared).
template <class Sg, int Columns>
constexpr int down_cached_shared_bytes() {
    using S = SmallDownSchedule<Sg, Columns>;
    return S::kStages * Columns * S::kBlockK + 2 * S::kStages * (int) sizeof(int);
}

// down_small with the weight's decode cached: the producer stages x only and the consumer loads the weight's decoded
// registers.  Same block, grid, stages, barriers, MMA order and accumulators as down_small.
template <class Sg, int Columns, bool Skip = false>
__global__ __launch_bounds__(SmallDownSchedule<Sg, Columns>::kThreads, 10) void down_small_cached(
    const __grid_constant__ Fp8TmaDescriptors maps, DownRaw raw, float* partials, const unsigned* wcache) {
    if (threadIdx.x == 0) trigger_dependents();
    (void) maps;   // the x path below is the Ampere cp.async path
    using S = SmallDownSchedule<Sg, Columns>;
    constexpr int Rows = S::kBlockRows, K = S::kBlockK, Stages = S::kStages;
    constexpr int Steps = Sg::kSegmentK / K;
    extern __shared__ __align__(128) unsigned char storage[];
    auto* x = storage;
    int* const fullf = reinterpret_cast<int*>(storage + Stages * Columns * K);
    int* const emptyf = fullf + Stages;
    const int row = blockIdx.x / Sg::kSegmentPartitions * Rows;
    const int first_k = blockIdx.x % Sg::kSegmentPartitions * Steps;
    const int token0 = Sg::kTokenMajorPartials ? blockIdx.y * Columns : 0;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < Stages; ++stage) {
            fullf[stage] = 0;
            emptyf[stage] = S::kConsumerWarps;
        }
    }
    __syncthreads();
    if (threadIdx.x < S::kProducerThreads) {
        const int lane = threadIdx.x & 31;
        for (int kt = 0; kt < Steps; ++kt) {
            const int stage = kt % Stages;
            if (lane == 0) {
                while (atomicAdd(emptyf + stage, 0) < S::kConsumerWarps) {}
                atomicExch(emptyf + stage, 0);
            }
            __syncwarp();
            const int kk = (first_k + kt) * K;
#pragma unroll
            for (int c = lane * 16; c < Columns * K; c += 32 * 16) {
                const int cr = c / K, ck = c % K;
                const int tk = token0 + cr;
                cp_async_zfill<16, Cache::cg>(
                    x + stage * Columns * K + cr * K + fp8_mma_shared_byte<S>(cr, ck),
                    raw.x + (size_t) (tk < raw.tokens ? tk : raw.tokens - 1) * raw.x_stride + kk + ck,
                    tk < raw.tokens ? 16 : 0);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();
            if (lane == 0) {
                __threadfence_block();
                fullf[stage] = kt / Stages + 1;
            }
        }
        return;
    }
    const int warp = (threadIdx.x - S::kProducerThreads) / 32, lane = threadIdx.x % 32;
    float sum[S::kMmaTokens][S::kMmaRows][4]{};
    const unsigned* wc = wcache + (size_t) blockIdx.x * Steps * S::kMmaK * S::kMmaRows * 32 * 4;
    for (int kt = 0; kt < Steps; ++kt) {
        const int stage = kt % Stages;
        const int want = kt / Stages + 1;
        while (*(volatile int*) (fullf + stage) < want) {}
        __threadfence_block();
        {
            const unsigned* wcs = wc + (size_t) (kt * S::kMmaK) * S::kMmaRows * 32 * 4;
            const int a_row_offset = (lane & 7) + (((lane >> 3) & 1) << 3);
            const int a_column_byte = ((lane >> 4) & 1) * 16;
            // ldmatrix.x4 gives regs 1 and 3 from token rows 8-15 only: with a window narrower than 9 tokens those
            // rows are padding (the producer zero fills them) and their BF16 is zero, so the decode is skipped
            // whole-warp.  Regs 0 and 2 mix valid and padding rows by lane, where a branch saves no issue slots.
            const bool hi_valid = !Skip || token0 + 8 < raw.tokens;
            unsigned a[2][4];
            const auto load_a = [&](int k_step, unsigned (&f)[4]) {
                const int logical_byte = k_step * 32 + a_column_byte;
                const int phys = fp8_mma_shared_byte<S>(a_row_offset, logical_byte);
                ldmatrix_x4(f[0], f[1], f[2], f[3],
                            smem_addr(x + stage * Columns * K + a_row_offset * K + phys));
            };
            load_a(0, a[0]);
#pragma unroll
            for (int k_step = 0; k_step < S::kMmaK; ++k_step) {
                const int aslot = k_step & 1;
                if (k_step + 1 < S::kMmaK) load_a(k_step + 1, a[aslot ^ 1]);
                const unsigned a0l = e4m3x2_bf16x2(a[aslot][0] & 0xffffu);
                const unsigned a0h = e4m3x2_bf16x2(a[aslot][0] >> 16);
                const unsigned a2l = e4m3x2_bf16x2(a[aslot][2] & 0xffffu);
                const unsigned a2h = e4m3x2_bf16x2(a[aslot][2] >> 16);
                unsigned a1l = 0, a1h = 0, a3l = 0, a3h = 0;
                if (hi_valid) {
                    a1l = e4m3x2_bf16x2(a[aslot][1] & 0xffffu);
                    a1h = e4m3x2_bf16x2(a[aslot][1] >> 16);
                    a3l = e4m3x2_bf16x2(a[aslot][3] & 0xffffu);
                    a3h = e4m3x2_bf16x2(a[aslot][3] >> 16);
                }
#pragma unroll
                for (int mma_row = 0; mma_row < S::kMmaRows; ++mma_row) {
                    const unsigned* src = wcs + ((size_t) k_step * S::kMmaRows + mma_row) * 32 * 4 + lane * 4;
                    const unsigned b0 = src[0], b1 = src[1], b2 = src[2], b3 = src[3];
                    mma_bf16(sum[0][mma_row][0], sum[0][mma_row][1], sum[0][mma_row][2], sum[0][mma_row][3],
                             a0l, a1l, a0h, a1h, b0, b1);
                    mma_bf16(sum[0][mma_row][0], sum[0][mma_row][1], sum[0][mma_row][2], sum[0][mma_row][3],
                             a2l, a3l, a2h, a3h, b2, b3);
                }
            }
        }
        __syncwarp();
        if (lane == 0) {
            __threadfence_block();
            atomicAdd(emptyf + stage, 1);
        }
    }
#pragma unroll
    for (int mt = 0; mt < S::kMmaTokens; ++mt) {
        const int token = warp / S::kWarpsRows * S::kWarpTokens + mt * 16 + lane / 4;
#pragma unroll
        for (int mr = 0; mr < S::kMmaRows; ++mr) {
            const int r = warp % S::kWarpsRows * S::kWarpRows + mr * 8 + 2 * (lane % 4);
            constexpr int TokenStride = Sg::kTokenMajorPartials ? Sg::kSegmentPartitions * Sg::kRank : Rows;
            const int part = blockIdx.x % Sg::kSegmentPartitions;
            auto* out = Sg::kTokenMajorPartials
                            ? partials + ((token0 + token) * Sg::kSegmentPartitions + part) * Sg::kRank + row + r
                            : partials + blockIdx.x * Columns * Rows + token * Rows + r;
            *reinterpret_cast<float2*>(out) = make_float2(sum[mt][mr][0], sum[mt][mr][1]);
            *reinterpret_cast<float2*>(out + 8 * TokenStride) = make_float2(sum[mt][mr][2], sum[mt][mr][3]);
        }
    }
}
template <class Sg>
inline int down_control_elements(int columns, bool injection) {
    return columns * Sg::kSegmentPartitions * (injection ? Sg::kStreams + 1 : 1);
}

// The compact TMA route puts every rank row of a token/partition together.  `injection` takes the raw dots.
template <class Sg, bool Injection, int PartialColumns>
__global__ __launch_bounds__(Sg::kUpGroup) void finish_small_down(const float* partial, const Bf* weights,
                                                                  const float* control, std::uint8_t* codes,
                                                                  float* scales, float* injection, int columns) {
    if (threadIdx.x == 0) trigger_dependents();
    wait_for_dependencies();
    const int tid = threadIdx.x, token = blockIdx.y, group = blockIdx.x;
    const int row = group * Sg::kUpGroup + tid;
    float sum = 0;
#pragma unroll
    for (int part = 0; part < Sg::kSegmentPartitions; ++part) {
        const int index = (token * Sg::kSegmentPartitions + part) * Sg::kRank + row;
        sum = fmaf(partial[index], control[token * Sg::kSegmentPartitions + part], sum);
    }
    const float value = silu(sum * __bfloat162float(weights[row]) * .25F);
    const float maximum = block_max_broadcast<Sg::kUpGroup>(fabsf(value));
    const float scale = maximum > 0 ? maximum / 448.F : 0.F;
    const float inverse = scale > 0 ? 1.F / scale : 0.F;
    codes[token * Sg::kRank + row] = __nv_cvt_float_to_fp8(value * inverse, __NV_SATFINITE, __NV_E4M3);
    if (tid == 0) scales[token * (Sg::kRank / Sg::kUpGroup) + group] = scale;
    if constexpr (Injection) {
        if (group == 0 && tid < Sg::kStreams) {
            float dot = 0;
#pragma unroll
            for (int part = 0; part < Sg::kSegmentPartitions; ++part)
                dot += control[columns * Sg::kSegmentPartitions + (token * Sg::kSegmentPartitions + part) * Sg::kStreams + tid];
            injection[token * Sg::kStreams + tid] = dot;
        }
    }
}

// ---- the up products --------------------------------------------------------------------------------------------

template <class Sg, int Tokens>
struct GroupedUpSchedule : Fp8A8MmaSchedule<Tokens, 32, Sg::kUpGroup, Tokens / 16, 64 / Tokens, 2, 2, Cache::cg,
                                            Cache::ca, Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast> {
    static constexpr int kStages = Sg::kRank == Sg::kUpGroup ? 1 : 2;
    static constexpr int kScaleOffset = kStages * (Tokens + 32) * Sg::kUpGroup;
    static constexpr int kWeightScaleOffset = kScaleOffset + Tokens * (Sg::kRank / Sg::kUpGroup) * 4;
    static constexpr int kNormalizedOffset = kWeightScaleOffset + 32 * 2;
    static constexpr int kSharedBytes = kNormalizedOffset + Tokens * 32 * 2;
};

// Scales and normalized values enter shared memory with the first K group.
// Latent (the stream route): the rank vector arrives as FP32 values (finish_small_down's SiLU outputs) and is quantized
// here as finish_small_down quantizes it; the staged rows are copied to `updated`.
template <class Sg, int Tokens, bool Latent, bool Bits = false>
__global__ __launch_bounds__(128, 2) void grouped_up_kernel(const std::uint8_t* input, const float* input_scales,
                                                            const std::uint8_t* weights, const Bf* weight_scales,
                                                            UpOutput output, const float* latent, const float* staged,
                                                            float* updated) {
    using S = GroupedUpSchedule<Sg, Tokens>;
    constexpr int Rows = S::kBlockRows, Group = Sg::kUpGroup, Groups = Sg::kRank / Group;
    constexpr int Threads = S::kThreads;
    static_assert(Sg::kRank % Group == 0);
    static_assert(A8UpEpilogue<>::template kSharedBytes<S> <= S::kScaleOffset);
    auto* shared = shared_storage<S::kSharedBytes>();
    auto* x = shared;
    auto* w = x + S::kStages * Tokens * Group;
    auto* scales = reinterpret_cast<float*>(shared + S::kScaleOffset);
    auto* row_scales = reinterpret_cast<Bf*>(shared + S::kWeightScaleOffset);
    auto* normalized = reinterpret_cast<Bf*>(shared + S::kNormalizedOffset);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int row_begin = blockIdx.x * Rows;
    if constexpr (!Latent) {   // blockIdx.y: the window's tile of Tokens columns (a column's products are its own)
        const int c0 = (int) blockIdx.y * Tokens;
        input += (std::size_t) c0 * Sg::kRank;
        input_scales += (std::size_t) c0 * Groups;
        output.z += (std::int64_t) c0 * Sg::kTotal;
        output.x += (std::int64_t) c0 * Sg::kWidth;
        output.columns = min(Tokens, output.columns - c0);
    }
    const auto stage_weight = [&](int slot, int group) {
#pragma unroll
        for (int i = 0; i < Rows * (Group / 16) / Threads; ++i) {
            const int row = tid / (Group / 16) + i * Threads / (Group / 16);
            const int k = tid % (Group / 16) * 16;
            const int parent = row / (Rows / 4) * Sg::kWidth + row_begin / 4 + row % (Rows / 4);
            cp_async<16, Cache::cg>(w + (slot * Rows + row) * Group + fp8_mma_shared_byte<S>(row, k),
                                    weights + parent * Sg::kRank + group * Group + k);
        }
    };
    const auto stage_input = [&](int slot, int group) {
#pragma unroll
        for (int i = 0; i < (Latent ? 0 : Tokens * (Group / 16) / Threads); ++i) {
            const int row = tid / (Group / 16) + i * Threads / (Group / 16);
            const int k = tid % (Group / 16) * 16;
            const bool valid = row < output.columns;
            cp_async_zfill<16, Cache::ca>(x + (slot * Tokens + row) * Group + fp8_mma_shared_byte<S>(row, k),
                                          input + (valid ? row : 0) * Sg::kRank + group * Group + k, valid ? 16 : 0);
        }
        if (group == 0) {
            if (!Latent && tid < Tokens * Groups / 4) {
                const int bytes = min(16, max(0, (output.columns * Groups - tid * 4) * 4));
                cp_async_zfill<16, Cache::ca>(scales + tid * 4, input_scales + (bytes ? tid * 4 : 0), bytes);
            }
            if (tid < Sg::kStreams)
                cp_async<16, Cache::ca>(row_scales + tid * (Rows / Sg::kStreams),
                                        weight_scales + tid * Sg::kWidth + row_begin / Sg::kStreams);
            if (tid < Tokens * Sg::kStreams) {
                const int token = tid / Sg::kStreams, stream = tid % Sg::kStreams;
                const bool valid = token < output.columns;
                cp_async_zfill<16, Cache::ca>(
                    normalized + A8UpEpilogue<>::template at<Tokens>(stream * (Rows / Sg::kStreams), token),
                    output.z + std::int64_t(valid ? token : 0) * Sg::kTotal + stream * Sg::kWidth + row_begin / Sg::kStreams,
                    valid ? 16 : 0);
            }
        }
    };
    const auto stage = [&](int slot, int group) {
        stage_weight(slot, group);
        stage_input(slot, group);
        cp_commit();
    };
    // Weight reads are independent of the preceding down projection.
    stage_weight(0, 0);
    if constexpr (Groups > 1) stage_weight(1, 1);
    // the next kernel (the q8_1 rows, then the attention or the MoE) stages its weights while this one finishes
    if (threadIdx.x == 0) trigger_dependents();
    wait_for_dependencies();
    stage_input(0, 0);
    cp_commit();
    if constexpr (Latent) {
        static_assert(Groups == 1 && 2 * Threads == Sg::kRank);
        __shared__ float maxima[Threads / 32];
        for (int t = 0; t < output.columns; ++t) {
            const float v0 = latent[t * Sg::kRank + tid], v1 = latent[t * Sg::kRank + Threads + tid];
            const float m = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
            if (lane == 0) maxima[warp] = m;
            __syncthreads();
            float maximum = maxima[0];
#pragma unroll
            for (int i = 1; i < Threads / 32; ++i) maximum = fmaxf(maximum, maxima[i]);
            const float scale = maximum > 0 ? maximum / 448.F : 0.F;
            const float inverse = scale > 0 ? 1.F / scale : 0.F;
            x[t * Group + fp8_mma_shared_byte<S>(t, tid)] = __nv_cvt_float_to_fp8(v0 * inverse, __NV_SATFINITE, __NV_E4M3);
            x[t * Group + fp8_mma_shared_byte<S>(t, Threads + tid)] =
                __nv_cvt_float_to_fp8(v1 * inverse, __NV_SATFINITE, __NV_E4M3);
            if (tid == 0) scales[t] = scale;
            __syncthreads();
        }
        if (staged != nullptr && tid < 32 * output.columns) {
            const int t = tid / 32, stream = tid % 32 / 8, f = tid % 8;
            const std::int64_t at = std::int64_t(t) * Sg::kTotal + stream * Sg::kWidth + row_begin / Sg::kStreams + f;
            updated[at] = staged[at];
        }
    }
    if constexpr (Groups > 1) {
        stage_input(1, 1);
        cp_commit();
    }
    float sum[S::kMmaTokens][S::kMmaRows][4]{};
#pragma unroll
    for (int group = 0; group < Groups; ++group) {
        const int slot = group % S::kStages;
        if (group + 2 <= Groups)
            cp_wait<1>();
        else
            cp_wait<0>();
        __syncthreads();
        float value[S::kMmaTokens][S::kMmaRows][4]{};
        fp8_mma_compute_stage<S, Bits>(x + slot * Tokens * Group, w + slot * Rows * Group, value, warp, lane);
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int token = warp / S::kWarpsRows * S::kWarpTokens + mt * 16 + lane / 4;
            const float s0 = scales[token * Groups + group];
            const float s1 = scales[(token + 8) * Groups + group];
#pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr) {
                sum[mt][mr][0] = fmaf(value[mt][mr][0], s0, sum[mt][mr][0]);
                sum[mt][mr][1] = fmaf(value[mt][mr][1], s0, sum[mt][mr][1]);
                sum[mt][mr][2] = fmaf(value[mt][mr][2], s1, sum[mt][mr][2]);
                sum[mt][mr][3] = fmaf(value[mt][mr][3], s1, sum[mt][mr][3]);
            }
        }
        __syncthreads();
        if (group + 2 < Groups) stage(slot, group + 2);
    }
    const auto load = [&](int row, int token, int) {
        const auto z = load_vec<Pair>(normalized + A8UpEpilogue<>::template at<Tokens>(row, token));
        return typename A8UpEpilogue<>::GateInput{__bfloat1622float2(z),
                                                  __bfloat1622float2(*reinterpret_cast<const Pair*>(row_scales + row))};
    };
    A8UpEpilogue<>::template finish<S, true>(output, shared, sum, row_begin, 0, load);
}

// ---- m <= 2: the stream route ---------------------------------------------------------------------------------------
//
// The encoded route's arithmetic at a few tokens in two kernels, so a token's bits do not depend on its window's size:
// its rows, E4M3 codes and segment scales are formed as combine_stream_encode forms them, its down partials are
// down_small's MMA chains (16 k32 steps a K segment; the window's other rows are zero), finish_small_down's reduction
// and SiLU follow in the same CTA, and grouped_up_kernel quantizes the rank vector and runs the up product.

constexpr int kStreamColumns = 2;
constexpr int kDownParts = 16, kDownSegmentK = G::kTotal / kDownParts, kDownSteps = kDownSegmentK / 32;
constexpr int kDownRowsPerCta = 8, kDownWeightBytes = kDownRowsPerCta * G::kTotal;
static_assert(kDownParts == Segment<16, 16>::kSegmentPartitions && G::kRank / kDownRowsPerCta == 32);

template <int Columns>
constexpr int stream_down_shared_bytes() { return kDownWeightBytes + Columns * G::kTotal; }

// J3-G3-B: the seven stage marks of combine_stream_down, per CTA (device clock, ns).  BASALT_CSD_TIMING=1
// selects the timed instantiation; the buffer is dumped to BASALT_CSD_CSV at exit.
__device__ __forceinline__ unsigned long long csd_timer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ unsigned long long g_csd_ts[32 * 8];
bool csd_timing_on() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_CSD_TIMING");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return on;
}

// One CTA owns eight rank rows and every K segment.  Its 1024 threads form four 256-thread groups, a stream each, that
// repeat combine_stream_encode's CTA for every token; warps 0..15 then run a K segment's MMA chain each.  The staged and
// normalized rows are written by lane `blockIdx.x` of every warp (the 32 CTAs share the writes); the injection dots by
// CTA j for the injection row j.
template <int Columns, Mode M, bool Inject, bool Timed = false>
__global__ __launch_bounds__(1024, 1) void combine_stream_down(Inputs o, const std::uint8_t* down_codes,
                                                                const Bf* down_scales, const Bf* inject_w, float* staged,
                                                                Bf* normalized, float* values, float* inject_out) {
    constexpr int H = G::kWidth, R = G::kRank, K = G::kTotal, Parts = kDownParts, Rows = kDownRowsPerCta;
    extern __shared__ __align__(16) unsigned char storage[];
    std::uint8_t* weights = storage;                     // [part][k32 step][row][32], then the partials
    std::uint8_t* codes = storage + kDownWeightBytes;    // [Columns][K]
    __shared__ float sums[Columns][4][8], inverse[Columns][4], maxima[Columns][32], dots[Columns][32], scales[Columns][Parts], inject_parts[Columns][Parts];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, s = tid / 256, i = tid % 256;
    const int row0 = blockIdx.x * Rows;
    // thread 0 reads the marks; no barrier is added (thread 0 reads its own shared writes at the end)
    __shared__ unsigned long long s_ts[Timed ? 8 : 1];
    const auto mark = [&](int k) {
        if constexpr (Timed)
            if (tid == 0) s_ts[k] = csd_timer();
    };
    mark(0);   // entry
    // the CTA's down rows, before the wait
    for (int c = tid; c < Rows * K / 16; c += 1024) {
        const int g = c / (K / 16), kc = c % (K / 16);   // row, 16-byte chunk of the row
        const int part = kc / (kDownSegmentK / 16), step = kc / 2 % kDownSteps, half = kc % 2;
        cp_async<16, Cache::cg>(weights + ((part * kDownSteps + step) * Rows + g) * 32 + half * 16,
                                down_codes + (std::size_t) (row0 + g) * K + kc * 16);
    }
    cp_commit();
    mark(1);   // staging issued
    const bool injects = Inject && blockIdx.x < 4;
    uint4 iw{};
    if (injects) iw = load_ldg<uint4>(inject_w + (blockIdx.x * 4 + s) * H + i * 8);
    if (tid == 0) trigger_dependents();
    wait_for_dependencies();
    const bool writer = lane == (int) blockIdx.x;
    // The window's tokens run each phase together (every token's loads in flight at once, three barriers for the whole
    // window); a token's arithmetic is the same chain whatever the window's width.
    float v[Columns][8], sum[Columns];
#pragma unroll
    for (int t = 0; t < Columns; ++t) {
        sum[t] = 0;
        combine8<M>(o, t, t * 4 + s, i * 8, v[t], sum[t], staged != nullptr && writer ? staged : nullptr);
        // block_reduce_sum<256> over the stream's group
        sum[t] = warp_reduce_sum(sum[t]);
        if (lane == 0) sums[t][s][i / 32] = sum[t];
    }
    __syncthreads();
    mark(2);   // the block reduction's sums written
    if (i < 32) {
#pragma unroll
        for (int t = 0; t < Columns; ++t) {
            float x = i < 8 ? sums[t][s][i] : 0.0f;
            x = warp_reduce_sum<8>(x);
            if (i == 0) inverse[t][s] = rsqrtf(x * (1.F / H) + o.epsilon);
        }
    }
    __syncthreads();
    mark(3);   // inverse (rsqrt) ready
    Bf16x8Pack xn[Columns];
#pragma unroll
    for (int t = 0; t < Columns; ++t) {
        const int row = t * 4 + s;
        xn[t] = normalize8(v[t], o.w_norm + s * H + i * 8, inverse[t][s]);
        if (writer) store_vec(normalized + (std::int64_t) row * H + i * 8, load_vec<uint4>(&xn[t]));
        float2 x[4];
        float maximum = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            x[p] = __bfloat1622float2(xn[t].pair[p]);
            maximum = fmaxf(maximum, fmaxf(fabsf(x[p].x), fabsf(x[p].y)));
        }
        if (injects) {
            const auto w = load_vec<Bf16x8Pack>(&iw);
            float a = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                auto y = __bfloat1622float2(w.pair[p]);
                a = fmaf(x[p].x, y.x, a);
                a = fmaf(x[p].y, y.y, a);
            }
            a = warp_reduce_sum(a);
            if (lane == 0) dots[t][warp] = a;
        }
        maximum = warp_max(maximum);
        if (lane == 0) maxima[t][warp] = maximum;
    }
    __syncthreads();
    mark(4);   // normalize + injection dots done
    const int part = warp / 2;   // the stream's segment (two warps a segment)
#pragma unroll
    for (int t = 0; t < Columns; ++t) {
        const float scale = fmaxf(maxima[t][2 * part], maxima[t][2 * part + 1]) / 448.F;
        if (tid == part * 64) {
            scales[t][part] = scale;
            if (injects) inject_parts[t][part] = dots[t][2 * part] + dots[t][2 * part + 1];
        }
        const float inv = scale > 0 ? 1.F / scale : 0;
        alignas(8) std::uint16_t bits[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 x = __bfloat1622float2(xn[t].pair[p]);
            bits[p] = __nv_cvt_float2_to_fp8x2(make_float2(x.x * inv, x.y * inv), __NV_SATFINITE, __NV_E4M3);
        }
        store_vec(codes + t * K + s * H + i * 8, load_vec<uint2>(bits));
    }
    if (injects && tid < Columns) {
        float dot = 0;
#pragma unroll
        for (int part = 0; part < Parts; ++part) dot += inject_parts[tid][part];
        inject_out[tid * 4 + blockIdx.x] = dot;
    }
    cp_wait<0>();
    __syncthreads();
    mark(5);   // scales and codes written; the MMA chain starts
    const int g = lane / 4, q = lane % 4;
    float c[4]{};
    if (warp < Parts) {
#pragma unroll
        for (int j = 0; j < kDownSteps; ++j) {
            const std::uint8_t* wf = weights + ((warp * kDownSteps + j) * Rows + g) * 32;
            unsigned a0 = 0, a2 = 0;
            if (g < Columns) {
                const std::uint8_t* xr = codes + g * K + warp * kDownSegmentK + 32 * j;
                a0 = *reinterpret_cast<const unsigned*>(xr + 4 * q);
                a2 = *reinterpret_cast<const unsigned*>(xr + 16 + 4 * q);
            }
            mma_fp8_e4m3(c[0], c[1], c[2], c[3], a0, 0U, a2, 0U, *reinterpret_cast<const unsigned*>(wf + 4 * q),
                         *reinterpret_cast<const unsigned*>(wf + 16 + 4 * q));
        }
    }
    __syncthreads();   // the weights are read: their space takes the partials [part][Columns][Rows]
    float* partial = reinterpret_cast<float*>(storage);
    if (warp < Parts && g < Columns) {
        partial[(warp * Columns + g) * Rows + 2 * q] = c[0];
        partial[(warp * Columns + g) * Rows + 2 * q + 1] = c[1];
    }
    __syncthreads();
    mark(6);   // the MMA chain's partials are in shared; the final reduction starts
    if (tid < Columns * Rows) {
        const int t = tid / Rows, r = tid % Rows;
        float sum = 0;
#pragma unroll
        for (int part = 0; part < Parts; ++part) sum = fmaf(partial[(part * Columns + t) * Rows + r], scales[t][part], sum);
        values[t * R + row0 + r] = silu(sum * __bfloat162float(down_scales[row0 + r]) * .25F);
    }
    mark(7);   // thread 0's end (no closing barrier exists; the tail is sampled, not CTA-wide)
    if constexpr (Timed) {
        if (tid == 0) {
#pragma unroll
            for (int k = 0; k < 8; ++k) g_csd_ts[blockIdx.x * 8 + k] = s_ts[k];
        }
    }
}

// ---- scratch, registry, dispatch ----------------------------------------------------------------------------------

struct Scratch {
    std::uint8_t* codes;   // [m][4H] down activations, then (aliased) [m][R] up activations
    float* controls;       // segment scales, injection partials, then the up scales
    float* partials;
    Bf* normalized;        // [m][4H]
    float* staged;         // [m][4H] (stream route)
};
constexpr std::size_t kCodesBytes = (std::size_t) kMaxColumns * G::kTotal;
constexpr std::size_t kControlBytes = (std::size_t) kMaxColumns * (16 * 5 + 1) * 4;
constexpr std::size_t kPartialBytes = (std::size_t) G::kRank * 16 * kMaxColumns * sizeof(float);   // 16 K segments
constexpr std::size_t kNormalizedBytes = (std::size_t) kMaxColumns * G::kTotal * 2;
constexpr std::size_t kStagedBytes = (std::size_t) 4 * G::kTotal * 4;
constexpr std::size_t kSlotBytes = kCodesBytes + kControlBytes + kPartialBytes + kNormalizedBytes + kStagedBytes;
constexpr int kSlots = 2;

struct Fp8Copy {
    const std::uint8_t* codes;
    const std::uint16_t* scales;
};
std::mutex g_mu;
std::unordered_map<const void*, Fp8Copy> g_copies;
std::unordered_map<int, char*> g_scratch;   // by device
int g_slot = 0;

// the current device's scratch, allocated with its first copy (the reads may run inside a graph capture)
char* scratch_base(bool allocate) {
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lock(g_mu);
    char*& base = g_scratch[dev];
    if (base == nullptr && allocate && cudaMalloc(&base, kSlots * kSlotBytes) != cudaSuccess) base = nullptr;
    if (base == nullptr) {
        basalt::log::error("basalt", "hc read: no VRAM for the reads' scratch on CUDA%d", dev);
        std::abort();
    }
    return base;
}

Scratch scratch() {
    char* base = scratch_base(false);
    char* p = base + (std::size_t) g_slot * kSlotBytes;
    g_slot = (g_slot + 1) % kSlots;
    Scratch s;
    s.codes = reinterpret_cast<std::uint8_t*>(p);
    s.controls = reinterpret_cast<float*>(p + kCodesBytes);
    s.partials = reinterpret_cast<float*>(p + kCodesBytes + kControlBytes);
    s.normalized = reinterpret_cast<Bf*>(p + kCodesBytes + kControlBytes + kPartialBytes);
    s.staged = reinterpret_cast<float*>(p + kCodesBytes + kControlBytes + kPartialBytes + kNormalizedBytes);
    return s;
}

// every window width takes the same K segments (an E4M3 scale per 512 values of a stream row): a token's rounding does
// not depend on the window it is in
template <class F>
decltype(auto) with_segments(int, F f) {
    return f.template operator()<Segment<16, 16>, 16>();
}

template <class F>
decltype(auto) with_mode(Mode m, F&& f) {
    switch (m) {
    case Mode::None: return f.template operator()<Mode::None>();
    case Mode::Block: return f.template operator()<Mode::Block>();
    default: return f.template operator()<Mode::Parts>();
    }
}

// BASALT_HC_STAMPS=1: one ring per card of GPU stamps (ns) around the HC read's kernels, printed at exit as
// mean / median / p95 per interval.  The route of a read fixes the boundaries:
//   stream  (T <= 2): 0 start, 1 after combine_stream_down, 2 after grouped_up, 3 after q8_1
//   encoded (T > 2):  0 start, 1 after combine_stream_encode, 2 after down_small, 3 after finish_small_down,
//                     4 after grouped_up, 5 after q8_1
// Test only; the stamps are graph nodes, so they serialize with the kernels.  Under CUDA graph capture the slots
// are baked at capture time and the ring is not chronological - run with --no-capture for per-read data.
// Each card has its own ring and its timestamps are only compared within that card (%globaltimer differs across
// cards).  BASALT_HC_STAMPS_CSV=<path> keeps the raw ring for review.
namespace {
constexpr int kHcsReads = 1024, kHcsPer = 6, kHcsDev = 8;
__device__ unsigned long long g_hcs_stamps[kHcsReads * kHcsPer];   // per device: every GPU has its own copy

int64_t hcs_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct HcStamps {
    unsigned long long* d[kHcsDev]{};   // the symbol's address on each card, resolved on first use there
    unsigned long long* h = nullptr;
    // host metadata per (card, slot): the read the host last stamped there (meaningful on the no-capture path)
    unsigned char* route = nullptr;    // 0 stream, 1 encoded
    unsigned char* q8 = nullptr;
    unsigned char* pdl = nullptr;
    unsigned short* toks = nullptr;
    int64_t* host_ns = nullptr;
    int64_t reads = 0, stream_reads = 0, encoded_reads = 0, q8_reads = 0, pdl_reads = 0;
    double enqueue_ms = 0;
    int cur = 0;    // the card of the read being stamped
    int slot = 0;
    bool on = false;
    HcStamps() {
        const char* e = std::getenv("BASALT_HC_STAMPS");
        on = e != nullptr && e[0] == '1';
        if (!on) return;
        h = (unsigned long long*) std::malloc((size_t) kHcsReads * kHcsPer * 8);
        const size_t n = (size_t) kHcsDev * kHcsReads;
        route = (unsigned char*) std::calloc(n, 1);
        q8 = (unsigned char*) std::calloc(n, 1);
        pdl = (unsigned char*) std::calloc(n, 1);
        toks = (unsigned short*) std::calloc(n, 2);
        host_ns = (int64_t*) std::calloc(n, 8);
    }
    void begin(int route_, int toks_) {
        if (!on) return;
        if (cudaGetDevice(&cur) != cudaSuccess) { (void) cudaGetLastError(); on = false; return; }
        slot = (int) (reads % kHcsReads);
        const size_t i = (size_t) cur * kHcsReads + slot;
        route[i] = (unsigned char) route_;
        toks[i] = (unsigned short) toks_;
        q8[i] = 0;
        pdl[i] = pdl_state().on ? 1 : 0;
        host_ns[i] = hcs_now_ns();
        if (route_ == 0) ++stream_reads; else ++encoded_reads;
        if (pdl[i] != 0) ++pdl_reads;
    }
    void stamp(int k, cudaStream_t s) {
        if (!on) return;
        if (d[cur] == nullptr) {
            void* sym = nullptr;
            if (cudaGetSymbolAddress(&sym, g_hcs_stamps) != cudaSuccess) { (void) cudaGetLastError(); return; }
            d[cur] = (unsigned long long*) sym;   // the symbol's copy on the current device
        }
        gpu_stamp(d[cur], slot * kHcsPer + k, s);
    }
    void mark_q8(bool had) {
        if (!on) return;
        q8[(size_t) cur * kHcsReads + slot] = had ? 1 : 0;
        if (had) ++q8_reads;
    }
    void enqueue(std::chrono::steady_clock::time_point t0) {
        if (on) enqueue_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    void done() { if (on) ++reads; }
    static void stats(std::vector<double>& v) {
        if (v.empty()) return;
        std::sort(v.begin(), v.end());
        double sum = 0;
        for (double x : v) sum += x;
        std::fprintf(stderr, " n %zu mean %.3f median %.3f p95 %.3f", v.size(), sum / (double) v.size(),
                     v[v.size() / 2], v[(size_t) ((double) v.size() * 0.95)]);
    }
    ~HcStamps() {
        if (csd_timing_on()) {   // J3-G3-B: the timed combine_stream_down's per-CTA marks of its last launch
            int save = 0;
            if (cudaGetDevice(&save) != cudaSuccess) { (void) cudaGetLastError(); save = 0; }
            unsigned long long ts[32 * 8] = {};
            if (cudaMemcpyFromSymbol(ts, g_csd_ts, sizeof ts) == cudaSuccess) {
                const char* p = std::getenv("BASALT_CSD_CSV");
                FILE* f = p != nullptr && p[0] != '\0' ? std::fopen(p, "w") : nullptr;
                if (f != nullptr) {
                    cudaDeviceProp dp{};
                    int sms = 0;
                    const char* nm = "?";
                    if (cudaGetDeviceProperties(&dp, save) == cudaSuccess) { nm = dp.name; sms = dp.multiProcessorCount; }
                    std::fprintf(f, "# device=%d name=%s sms=%d clock_ns=1024\n", save, nm, sms);
                    std::fprintf(f, "cta,stage,ns\n");
                    for (int c = 0; c < 32; ++c)
                        for (int k = 0; k < 8; ++k) std::fprintf(f, "%d,%d,%llu\n", c, k, ts[c * 8 + k]);
                    std::fclose(f);
                }
            }
            (void) cudaSetDevice(save);
        }
        if (!on || h == nullptr) return;
        int save = 0;
        if (cudaGetDevice(&save) != cudaSuccess) { (void) cudaGetLastError(); save = 0; }
        const char* csvp = std::getenv("BASALT_HC_STAMPS_CSV");
        FILE* csv = csvp != nullptr && csvp[0] != '\0' ? std::fopen(csvp, "w") : nullptr;
        if (csv != nullptr)
            std::fprintf(csv, "dev,slot,route,T,q8,pdl,host_ns,s0_ns,s1_ns,s2_ns,s3_ns,s4_ns,s5_ns\n");
        const char* names[2][5] = {{"down", "up", "q8", nullptr, nullptr},
                                  {"encode", "down", "finish", "up", "q8"}};
        std::fprintf(stderr, "[HCS] %lld reads, stream %lld, encoded %lld, q8 %lld, pdl %lld, host enqueue %.3f ms/read\n",
                     (long long) reads, (long long) stream_reads, (long long) encoded_reads, (long long) q8_reads,
                     (long long) pdl_reads, reads > 0 ? enqueue_ms / (double) reads : 0.0);
        for (int dev = 0; dev < kHcsDev; ++dev) {
            if (d[dev] == nullptr) continue;
            if (cudaSetDevice(dev) != cudaSuccess) { (void) cudaGetLastError(); continue; }
            (void) cudaDeviceSynchronize();
            (void) cudaMemcpy(h, d[dev], (size_t) kHcsReads * kHcsPer * 8, cudaMemcpyDeviceToHost);
            std::vector<double> t[2][5];
            int64_t n = 0, nt[2] = {0, 0}, q8n = 0;
            for (int i = 0; i < kHcsReads; ++i) {
                const size_t j = (size_t) dev * kHcsReads + i;
                if (host_ns[j] == 0) continue;   // never stamped on this card
                const int rt = route[j];
                ++n;
                ++nt[rt];
                if (q8[j] != 0) ++q8n;
                if (csv != nullptr)
                    std::fprintf(csv, "%d,%d,%d,%d,%d,%d,%lld,%llu,%llu,%llu,%llu,%llu,%llu\n", dev, i, rt, (int) toks[j],
                                 (int) q8[j], (int) pdl[j], (long long) host_ns[j], h[i * kHcsPer], h[i * kHcsPer + 1],
                                 h[i * kHcsPer + 2], h[i * kHcsPer + 3], h[i * kHcsPer + 4], h[i * kHcsPer + 5]);
                for (int k = 0; k < (rt == 0 ? 3 : 5); ++k) {
                    const unsigned long long a = h[i * kHcsPer + k], b = h[i * kHcsPer + k + 1];
                    if (b > a) t[rt][k].push_back((double) (b - a) / 1e6);
                }
            }
            std::fprintf(stderr, "[HCS] card %d: %lld reads (stream %lld, encoded %lld, q8 %lld)\n", dev, (long long) n,
                         (long long) nt[0], (long long) nt[1], (long long) q8n);
            for (int rt = 0; rt < 2; ++rt)
                for (int k = 0; k < (rt == 0 ? 3 : 5); ++k) {
                    if (t[rt][k].empty()) continue;
                    std::fprintf(stderr, "[HCS] card %d %-7s %-7s", dev, rt == 0 ? "stream" : "encoded", names[rt][k]);
                    stats(t[rt][k]);
                    std::fprintf(stderr, "\n");
                }
        }
        (void) cudaSetDevice(save);
        if (csv != nullptr) std::fclose(csv);
        if (g_dbg_partials[0] != nullptr) {
            const std::size_t n = (std::size_t) G::kRank * 16 * 16;
            std::vector<float> p0(n), p1(n);
            (void) cudaMemcpy(p0.data(), g_dbg_partials[0], n * 4, cudaMemcpyDeviceToHost);
            (void) cudaMemcpy(p1.data(), g_dbg_partials[1], n * 4, cudaMemcpyDeviceToHost);
            std::size_t bad = 0, first = n;
            for (std::size_t i = 0; i < n; ++i)
                if (p0[i] != p1[i]) {
                    if (first == n) first = i;
                    ++bad;
                }
            std::fprintf(stderr, "[HCWC] partials compare: %zu of %zu differ", bad, n);
            if (first < n)
                std::fprintf(stderr, ", first at token %zu part %zu row %zu: %.9g vs %.9g", first / (16 * 256),
                             first / 256 % 16, first % 256, p0[first], p1[first]);
            std::fprintf(stderr, "\n");
        }
        std::free(h);
        std::free(route);
        std::free(q8);
        std::free(pdl);
        std::free(toks);
        std::free(host_ns);
    }
};
HcStamps& hc_stamps() {
    static HcStamps s;
    return s;
}
}  // namespace

struct Read {
    Inputs in;
    Fp8Copy down, up;
    const Bf* inject;    // [4][4H] or null
    float* inject_out;   // [m][4] raw dots
    float* mixed;        // [m][H]
};

void launch_stream(const Read& r, Mode mode, Scratch s, cudaStream_t stream) {
    HcStamps& hcs = hc_stamps();
    hcs.stamp(0, stream);
    const int m = r.in.columns;
    const bool stage = mode != Mode::None || r.in.R_out != r.in.R;
    float* values = s.partials;   // [m][R] the SiLU outputs
    with_mode(mode, [&]<Mode M>() {
        const auto submit = [&]<int Columns, bool Inject>() {
            const auto go = [&]<bool Timed>() {
                constexpr auto kernel = combine_stream_down<Columns, M, Inject, Timed>;
                const int bytes = prepare_shared<stream_down_shared_bytes<Columns>(), kernel, true>();
                // the caller's PdlScope says whether the read follows a kernel (and takes its plain launch here)
                launch_pdl(kernel, dim3(G::kRank / kDownRowsPerCta), dim3(1024), (std::size_t) bytes, stream, r.in,
                           (const std::uint8_t*) r.down.codes, reinterpret_cast<const Bf*>(r.down.scales), r.inject,
                           stage ? s.staged : nullptr, s.normalized, values, r.inject_out);
                FP8_TMA_CUDA_CHECK(cudaGetLastError());
            };
            if (csd_timing_on()) go.template operator()<true>();
            else go.template operator()<false>();
        };
        const auto columns = [&]<bool Inject>() {
            switch (m) {
            case 1: return submit.template operator()<1, Inject>();
            default: return submit.template operator()<2, Inject>();
            }
        };
        if (r.inject != nullptr)
            columns.template operator()<true>();
        else
            columns.template operator()<false>();
    });
    hcs.stamp(1, stream);
    using Sg = Segment<16, 16>;
    using S = GroupedUpSchedule<Sg, 16>;
    constexpr auto kernel = grouped_up_kernel<Sg, 16, true>;
    const int bytes = prepare_shared<S::kSharedBytes, kernel>();
    FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kTotal / S::kBlockRows), dim3(S::kThreads), std::size_t(bytes), stream}, kernel,
                                   (const std::uint8_t*) nullptr, (const float*) nullptr, r.up.codes,
                                   reinterpret_cast<const Bf*>(r.up.scales), UpOutput{s.normalized, r.mixed, m},
                                   (const float*) values, (const float*) (stage ? s.staged : nullptr), r.in.R_out));
    hcs.stamp(2, stream);
}

template <class Sg, int T, bool Inject>
void launch_encoded_segments(const Read& r, Scratch s, cudaStream_t stream) {
    const int m = r.in.columns;
    using D = SmallDownSchedule<Sg, T>;
#if BASALT_CUDA_CC >= 900
    const Fp8TmaDescriptors maps{fp8_tma_map(s.codes, m, G::kTotal, D::kBlockTokens, D::kBlockK),
                                 fp8_tma_map(r.down.codes, G::kRank, G::kTotal, D::kBlockRows, D::kBlockK)};
#else
    const Fp8TmaDescriptors maps{};   // no tensor maps on Ampere: the raw rows below feed the copies
#endif
    const DownRaw raw{s.codes, r.down.codes, G::kTotal, G::kTotal, m};
    const dim3 grid(G::kRank / D::kBlockRows * Sg::kSegmentPartitions, div_up(m, T));
    const unsigned* wc = wcache_find(r.down.codes);
    if (wc != nullptr) {
        const auto run = [&]<bool Skip>() {
            constexpr auto kernel = down_small_cached<Sg, T, Skip>;
            const int bytes = prepare_shared<down_cached_shared_bytes<Sg, T>(), kernel, true>();
            if (g_dbg_partials[0] != nullptr) {   // BASALT_HC_WCACHE_DEBUG: the old kernel beside it, compared at exit
                constexpr auto base = down_small<Sg, T>;
                const int base_bytes = prepare_shared<D::kSharedBytes, base, true>();
                base<<<grid, D::kThreads, base_bytes, stream>>>(maps, raw, g_dbg_partials[0]);
                kernel<<<grid, D::kThreads, bytes, stream>>>(maps, raw, g_dbg_partials[1], wc);
            }
            kernel<<<grid, D::kThreads, bytes, stream>>>(maps, raw, s.partials, wc);
        };
        if (wcache_skip()) run.template operator()<true>();
        else run.template operator()<false>();
    } else {
        constexpr auto kernel = down_small<Sg, T>;
        const int bytes = prepare_shared<D::kSharedBytes, kernel, true>();
        kernel<<<grid, D::kThreads, bytes, stream>>>(maps, raw, s.partials);
    }
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
    hc_stamps().stamp(2, stream);
    // The reduction consumes only partials and controls: its output replaces down's codes.
    const int controls = down_control_elements<Sg>(m, Inject);
    FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kRank / Sg::kUpGroup, m), dim3(Sg::kUpGroup), 0, stream},
                                   finish_small_down<Sg, Inject, T>, (const float*) s.partials,
                                   reinterpret_cast<const Bf*>(r.down.scales), (const float*) s.controls, s.codes,
                                   s.controls + controls, r.inject_out, m));
    hc_stamps().stamp(3, stream);
}

void launch_encoded(const Read& r, Mode mode, Scratch s, cudaStream_t stream) {
    const int m = r.in.columns;
    const bool inject = r.inject != nullptr;
    HcStamps& hcs = hc_stamps();
    hcs.stamp(0, stream);
    with_mode(mode, [&]<Mode M>() {
        const auto submit = [&]<bool Inject>() {
            with_segments(m, [&]<class Sg, int T>() {
                // the caller's PdlScope says whether the read follows a kernel (and takes its plain launch here)
                launch_pdl(combine_stream_encode<Sg, M, Inject>, dim3(m * G::kStreams), dim3(256), 0, stream, r.in,
                           r.inject, s.codes, s.controls, s.normalized);
                FP8_TMA_CUDA_CHECK(cudaGetLastError());
                hcs.stamp(1, stream);
                launch_encoded_segments<Sg, T, Inject>(r, s, stream);
            });
        };
        if (inject)
            submit.template operator()<true>();
        else
            submit.template operator()<false>();
    });
    const int controls = with_segments(m, [&]<class Sg, int>() { return down_control_elements<Sg>(m, inject); });
    const std::uint8_t* ucodes = s.codes;
    const float* uscales = s.controls + controls;
    const UpOutput output{s.normalized, r.mixed, m};
    // the up product in tiles of 16 columns (blockIdx.y), for every window width the same kernel and bits a column
    using Sg = Segment<16, 16>;
    static const bool bit_conv = [] {   // BASALT_HC_FP8_BF16_BITS=1: the bit transform instead of the float round trip
        const char* e = std::getenv("BASALT_HC_FP8_BF16_BITS");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    const auto launch_up = [&]<bool Bits>() {
        using S = GroupedUpSchedule<Sg, 16>;
        constexpr auto kernel = grouped_up_kernel<Sg, 16, false, Bits>;
        const int bytes = prepare_shared<S::kSharedBytes, kernel>();
        FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kTotal / S::kBlockRows, (unsigned) div_up(m, 16)), dim3(S::kThreads),
                                             std::size_t(bytes), stream},
                                            kernel, ucodes, uscales, r.up.codes, reinterpret_cast<const Bf*>(r.up.scales), output,
                                            (const float*) nullptr, (const float*) nullptr, (float*) nullptr));
    };
    if (bit_conv) launch_up.template operator()<true>();
    else launch_up.template operator()<false>();
    hcs.stamp(4, stream);
}

}  // namespace

bool hc_fp8_mix_wcache_wanted() { return wcache_mode() != 0; }

void hc_fp8_mix_wcache_build(const void* codes, int rows, int cols) {
    if (wcache_mode() == 0 || rows != G::kRank || cols != G::kTotal) return;
    {
        std::lock_guard<std::mutex> lock(g_wmu);
        if (wcache_map().count(codes) != 0) return;
    }
    using Sg = Segment<16, 16>;
    using S = SmallDownSchedule<Sg, 16>;
    constexpr std::size_t kWords =
        (std::size_t) (G::kRank / S::kBlockRows * Sg::kSegmentPartitions) * (Sg::kSegmentK / 32) * S::kMmaRows * 32 * 4;
    unsigned* cache = nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    if (cudaMalloc((void**) &cache, kWords * 4) != cudaSuccess) {
        (void) cudaGetLastError();
        basalt::log::warn("basalt", "hc weight cache: no room for %zu MiB; the online decode stays", kWords * 4 >> 20);
        return;
    }
    down_wcache_kernel<Sg, 16><<<G::kRank / S::kBlockRows * Sg::kSegmentPartitions, 32, S::kBlockRows * S::kBlockK>>>(
        (const std::uint8_t*) codes, cache);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaFree(cache);
        basalt::log::warn("basalt", "hc weight cache: the decode kernel failed; the online decode stays");
        return;
    }
    {
        std::lock_guard<std::mutex> lock(g_wmu);
        wcache_map()[codes] = cache;
    }
    const char* dbg = std::getenv("BASALT_HC_WCACHE_DEBUG");
    if (dbg != nullptr && dbg[0] == '1' && g_dbg_partials[0] == nullptr) {
        const std::size_t bytes = (std::size_t) G::kRank * Sg::kSegmentPartitions * 16 * sizeof(float);
        if (cudaMalloc((void**) &g_dbg_partials[0], bytes) != cudaSuccess ||
            cudaMalloc((void**) &g_dbg_partials[1], bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            g_dbg_partials[0] = g_dbg_partials[1] = nullptr;
        }
    }
    basalt::log::info("basalt", "hc weight cache: down %dx%d decoded once in %.2f ms (+%zu MiB)", rows, cols,
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                      kWords * 4 >> 20);
}

void hc_fp8_mix_register(const void* w, const std::uint8_t* codes, const std::uint16_t* scales) {
    scratch_base(true);
    std::lock_guard<std::mutex> lock(g_mu);
    g_copies[w] = Fp8Copy{codes, scales};
}

bool hc_fp8_mix_has(const void* w) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_copies.count(w) != 0;
}

bool hc_fp8_mix_read(const HcFusedArgs& a, void* stream_) {
    const cudaStream_t stream = (cudaStream_t) stream_;
    Read r{};
    {
        std::lock_guard<std::mutex> lock(g_mu);
        const auto d = g_copies.find(a.w_down), u = g_copies.find(a.w_up);
        if (d == g_copies.end() || u == g_copies.end()) return false;
        r.down = d->second;
        r.up = u->second;
    }
    if (a.T < 1 || a.T > kMaxColumns || a.n_embd != G::kWidth || (a.apply && a.inj_prev == nullptr) ||
        (a.w_inject != nullptr && a.inject_out == nullptr)) {
        basalt::log::error("basalt", "hc read: invalid read (%d tokens at width %d)", a.T, a.n_embd);
        std::abort();
    }
    r.in = Inputs{a.R, a.R_out, a.bo_prev, a.c_parts, a.c_w, a.c_shared, a.c_k, a.inj_prev, a.w_norm, a.eps, a.T};
    r.inject = reinterpret_cast<const Bf*>(a.w_inject);
    r.inject_out = a.w_inject != nullptr ? a.inject_out : nullptr;
    r.mixed = a.mixed;
    const Mode mode = !a.apply ? Mode::None : a.c_parts != nullptr ? Mode::Parts : Mode::Block;
    const Scratch s = scratch();
    HcStamps& hcs = hc_stamps();
    const auto t_enq = std::chrono::steady_clock::now();
    const bool streamed = a.T <= kStreamColumns;
    hcs.begin(streamed ? 0 : 1, a.T);
    if (streamed) {
        launch_stream(r, mode, s, stream);
    } else {
        launch_encoded(r, mode, s, stream);
    }
    if (a.xq != nullptr) native_quantize_q8_1(a.mixed, a.xq, a.n_embd, a.T, stream);
    hcs.mark_q8(a.xq != nullptr);
    hcs.stamp(streamed ? 3 : 5, stream);
    hcs.enqueue(t_enq);
    hcs.done();
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
    return true;
}

}  // namespace basalt::kernels

