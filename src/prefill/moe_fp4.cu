// src/prefill/moe_fp4.cu - see include/basalt/prefill/moe_fp4.hpp.
// The block-scaled MMA wrapper and the tile structure (64-token tiles x 128 weight rows, eight warps, activation
// fragments through ldmatrix, scale registers per 64-wide K step) follow Infernix's grouped NVFP4 GEMM
// (src/ops/offloaded_sparse_moe/cuda/wide_expert.cuh, src/ops/common/mma.cuh).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "basalt/prefill/moe_fp4.hpp"

#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/nvfp4_emu.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <vector>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::prefill::fp4 {
namespace {

constexpr int kRowsPerBlock = 128;
constexpr int kKTile = 128;                         // values per pipeline stage
constexpr int kStages = 2;
constexpr int kACodeBytes = kTileTokens * kKTile / 2;   // 4096
constexpr int kAScaleBytes = kTileTokens * kKTile / 16; // 512
constexpr int kAStage = kACodeBytes + kAScaleBytes;     // 4608
constexpr int kBRowBytes = kKTile / 64 * 36;            // 72
constexpr int kBRowStride = 80;                         // 16B-aligned row stride in smem (allows 8B alignment shift, conflict-free)
constexpr int kBStage = kRowsPerBlock * kBRowStride;    // 10240
constexpr int kBlockTiles = 2;                          // 64-token tiles per GEMM block
// TWO: a stage holds both activation terms of its 128 columns and the weights once, three stages (99 KB a block at most)
template <int TM> __host__ __device__ constexpr int stages() { return TM == 1 ? kStages : 3; }
template <int TM> __host__ __device__ constexpr int smem_bytes() { return stages<TM>() * (TM * kBlockTiles * kAStage + kBStage); }
constexpr int kThreads = 256;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill fp4: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// c += A (16 tokens x 64 values, E2M1 with a UE4M3 scale per 16) * B (64 x 8 weight rows, same format)
__device__ __forceinline__ void mma_fp4(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                        unsigned sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr unsigned short kId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(kId), "h"(kId),
                   "r"(sfb), "h"(kId), "h"(kId));
#else
    basalt::kernels::nvfp4_mma_emu_tc(c, a, b0, b1, sfa, sfb);
#endif
}

__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// the byte of a 64-byte tile row holding logical byte lb of row rr: the four 16-byte chunks rotate with the row so
// that eight rows of an ldmatrix read different banks
__device__ __forceinline__ int swz(int rr, int lb) { return (((lb >> 4) ^ ((rr >> 1) & 3)) << 4) + (lb & 15); }

// ------------------------------------------------------------------------------------------ planning

__global__ void plan_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ tile_off) {
    if (threadIdx.x != 0) return;
    int t = 0;
    for (int j = 0; j < n; ++j) {
        tile_off[j] = t;
        t += (bounds[j + 1] - bounds[j] + kTileTokens - 1) / kTileTokens;
    }
    tile_off[n] = t;
}

// tile_off and blk_off of n experts (n <= 1024): one block, a scan of each expert's tiles and blocks
__global__ void plan_blocks_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ tile_off,
                                   int32_t* __restrict__ blk_off, int32_t* __restrict__ blk_gate, int gate_tiles) {
    __shared__ int32_t ts[1024], bs[1024], gs[1024];
    const int j = threadIdx.x;
    const int cnt = j < n ? bounds[j + 1] - bounds[j] : 0;
    ts[j] = (cnt + kTileTokens - 1) / kTileTokens;
    bs[j] = (cnt + kBlockTiles * kTileTokens - 1) / (kBlockTiles * kTileTokens);
    gs[j] = (cnt + gate_tiles * kTileTokens - 1) / (gate_tiles * kTileTokens);
    __syncthreads();
    for (int o = 1; o < (int) blockDim.x; o <<= 1) {   // inclusive scans
        const int32_t a = j >= o ? ts[j - o] : 0, b = j >= o ? bs[j - o] : 0, c = j >= o ? gs[j - o] : 0;
        __syncthreads();
        ts[j] += a;
        bs[j] += b;
        gs[j] += c;
        __syncthreads();
    }
    if (j < n) {
        tile_off[j + 1] = ts[j];
        blk_off[j + 1] = bs[j];
        if (blk_gate) blk_gate[j + 1] = gs[j];
    }
    if (j == 0) {
        tile_off[0] = 0;
        blk_off[0] = 0;
        if (blk_gate) blk_gate[0] = 0;
    }
}

__global__ void rebase_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ out) {
    const int i = threadIdx.x;
    if (i <= n) out[i] = bounds[i] - bounds[0];
}

// ---------------------------------------------------------------------------------------- quantizer

// The widths built: rows of 2560 / 640 values (an MoE's expert input and output), 5120 / 17408 (a dense MLP's); NBL = the
// 16-value blocks per lane.
// One warp per row: token scale g = amax / (6 * 448); per 16 values a UE4M3 scale of block amax / (6 g); codes
// round to nearest even on x / (scale * g).  A sub-block's 8 bytes hold value j in the low nibble of byte j and value
// j + 8 in the high one (the layout of an NVFP4 weight sub-block).  TOKENS: row r goes to the token planes (codes
// [rows][cols / 2], then scales [rows][cols / 16], gs[r]), else to its expert's tile.  The arithmetic is the same.
// An E2M1 code's magnitude (the low three bits)
__device__ __forceinline__ float e2m1_mag(unsigned c) {
    const unsigned m = c & 7u;
    if (m < 2u) return 0.5f * (float) m;
    return ((m & 1u) ? 1.5f : 1.0f) * (float) (1u << ((m >> 1) - 1u));
}

// 16 values times inv into E2M1 codes (the sub-block layout below)
__device__ __forceinline__ void e2m1_block(const float* x, float inv, uint32_t* w) {
    w[0] = w[1] = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t c = (basalt::kernels::kv4_e2m1_code(x[j + 8] * inv) << 4) | basalt::kernels::kv4_e2m1_code(x[j] * inv);
        w[j >> 2] |= c << (8 * (j & 3));
    }
}

// A sub-block's 16 dequantized values (codes w, scale sd_g) subtracted from x: the residual the second term rounds
__device__ __forceinline__ float e2m1_residual(float* x, const uint32_t* w, float sd_g) {
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const unsigned c = (w[(j & 7) >> 2] >> (8 * (j & 3) + (j >= 8 ? 4 : 0))) & 15u;
        const float d = e2m1_mag(c) * sd_g;
        x[j] -= (c & 8u) ? -d : d;
        m = fmaxf(m, fabsf(x[j]));
    }
    return m;
}

// TWO: each row as two terms, its FP4 rounding and the FP4 rounding of what that leaves (one token scale): the planes
// hold 2 * cols values a row, the k-tiles alternating first term / second term of the same 128 columns, so a product
// over them with each weight k-tile used twice is the product with x to about 8 bits.
// 16 consecutive values of a row as floats: FP32, or FP16 (uint16_t bits)
__device__ __forceinline__ void ld16(const float* p, float (&v)[16]) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float4 t = reinterpret_cast<const float4*>(p)[q];
        v[4 * q] = t.x; v[4 * q + 1] = t.y; v[4 * q + 2] = t.z; v[4 * q + 3] = t.w;
    }
}
__device__ __forceinline__ void ld16(const uint16_t* p, float (&v)[16]) {
    const uint4 u0 = reinterpret_cast<const uint4*>(p)[0], u1 = reinterpret_cast<const uint4*>(p)[1];
    const uint32_t words[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&words[q]));
        v[2 * q] = f.x; v[2 * q + 1] = f.y;
    }
}

template <int NBL, bool TOKENS, bool TWO = false, class XT = float>
__global__ void quantize_kernel(const XT* __restrict__ x, const int32_t* __restrict__ ids,
                                const int32_t* __restrict__ bounds, const int32_t* __restrict__ tile_off, int n,
                                uint8_t* __restrict__ a4, float* __restrict__ gs, int cols, int64_t ld, int64_t rows) {
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    int64_t pos = r, tile = 0;
    int rr = 0;
    if (!TOKENS) {
        int lo = 0, hi = n;   // the segment: last j with bounds[j] <= r
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (bounds[mid] <= r) lo = mid; else hi = mid;
        }
        pos = (int64_t) tile_off[lo] * kTileTokens + (r - bounds[lo]);
        tile = pos / kTileTokens;
        rr = (int) (pos % kTileTokens);
    }
    const int nkt = (cols + kKTile - 1) / kKTile * (TWO ? 2 : 1), nb = cols / 16;
    const XT* xr = x + (ids ? ids[r] : r) * ld;
    float bm[NBL];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        float m = 0.0f;
        if (b < nb) {
            float v[16];
            ld16(xr + 16 * b, v);
#pragma unroll
            for (int j = 0; j < 16; ++j) m = fmaxf(m, fabsf(v[j]));
        }
        bm[i] = m;
        amax = fmaxf(amax, m);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float g = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gs[pos] = g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
    uint8_t* tbase = a4 + tile * ((int64_t) nkt * kAStage);
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        if (b >= nb) continue;
        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(bm[i] * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
        const float sd_g = sd * g;
        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
        uint32_t w[2] = {0, 0};
        if constexpr (TWO) {
            float x[16];
            ld16(xr + 16 * b, x);
            e2m1_block(x, inv, w);
            {   // the second term: the residual, its own E4M3 scale per 16 (largest |value| to 6)
                const float m2 = e2m1_residual(x, w, sd_g);
                const __nv_fp8_storage_t sb2 = __nv_cvt_float_to_fp8(m2 * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                const float sd2 = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb2, __NV_E4M3)));
                const float sd2_g = sd2 * g;
                const float raw_inv2 = sd2_g > 0.0f ? 1.0f / sd2_g : 0.0f;
                const float inv2 = isfinite(raw_inv2) ? raw_inv2 : 0.0f;
                uint32_t w2[2];
                e2m1_block(x, inv2, w2);
                // logical block (2 kt + t) * 8 + b % 8 of 2 nb
                const int b1 = (b / 8) * 16 + (b % 8), b2 = b1 + 8;
                if (TOKENS) {
                    *(uint2*) (a4 + r * cols + 8 * b1) = make_uint2(w[0], w[1]);
                    *(uint2*) (a4 + r * cols + 8 * b2) = make_uint2(w2[0], w2[1]);
                    a4[rows * cols + r * 2 * nb + b1] = (uint8_t) sb;
                    a4[rows * cols + r * 2 * nb + b2] = (uint8_t) sb2;
                } else {
                    const int lb = (b % 8) * 8;
                    uint8_t* k1 = tbase + (int64_t) (2 * (b / 8)) * kAStage;
                    uint8_t* k2 = k1 + kAStage;
                    *(uint2*) (k1 + rr * 64 + swz(rr, lb)) = make_uint2(w[0], w[1]);
                    k1[kACodeBytes + rr * 8 + (b % 8)] = (uint8_t) sb;
                    *(uint2*) (k2 + rr * 64 + swz(rr, lb)) = make_uint2(w2[0], w2[1]);
                    k2[kACodeBytes + rr * 8 + (b % 8)] = (uint8_t) sb2;
                }
                continue;
            }
        } else {
            float v[16];
            ld16(xr + 16 * b, v);
#pragma unroll
            for (int j = 0; j < 16; ++j) v[j] *= inv;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t c = (basalt::kernels::kv4_e2m1_code(v[j + 8]) << 4) | basalt::kernels::kv4_e2m1_code(v[j]);
                w[j >> 2] |= c << (8 * (j & 3));
            }
        }
        if (TOKENS) {
            *(uint2*) (a4 + r * (cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
            a4[rows * (cols / 2) + r * nb + b] = (uint8_t) sb;
            continue;
        }
        const int kt = b / 8, lb = (b % 8) * 8;
        uint8_t* ktp = tbase + (int64_t) kt * kAStage;
        *(uint2*) (ktp + rr * 64 + swz(rr, lb)) = make_uint2(w[0], w[1]);
        ktp[kACodeBytes + rr * 8 + (b % 8)] = (uint8_t) sb;
    }
}

// ----------------------------------------------------------------------------------------------- GEMM

// Single-pass fp16 -> two-term FP4 quantizer for small NBL (e.g. cols = 1152 -> NBL = 3): loads each 16-value sub-block
// once as two uint4s (32 B) into registers, finds row amax, then quantizes both FP4 terms without re-reading global memory.
template <int NBL>
__global__ void quantize_f16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ bounds,
                                    const int32_t* __restrict__ tile_off, int n, uint8_t* __restrict__ a4,
                                    float* __restrict__ gs, int cols, int64_t ld, int64_t rows) {
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows || r >= bounds[n]) return;   // rows past the sorted ones belong to no expert (pairs left out)
    int lo = 0, hi = n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (bounds[mid] <= r) lo = mid; else hi = mid;
    }
    const int64_t pos = (int64_t) tile_off[lo] * kTileTokens + (r - bounds[lo]);
    const int64_t tile = pos / kTileTokens;
    const int rr = (int) (pos % kTileTokens);
    const int nkt = cols / kKTile * 2, nb = cols / 16;
    const uint16_t* xr = x + r * ld;

    float xv[NBL][16];
    float bm[NBL];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        float m = 0.0f;
        if (b < nb) {
            const uint4* p = (const uint4*) (xr + 16 * b);
            const uint4 u0 = p[0], u1 = p[1];
            const uint32_t words[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&words[q]));
                xv[i][2 * q] = fv.x;
                xv[i][2 * q + 1] = fv.y;
                m = fmaxf(m, fmaxf(fabsf(fv.x), fabsf(fv.y)));
            }
        }
        bm[i] = m;
        amax = fmaxf(amax, m);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float g = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gs[pos] = g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
    uint8_t* tbase = a4 + tile * ((int64_t) nkt * kAStage);
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        if (b >= nb) continue;
        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(bm[i] * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
        const float sd_g = sd * g;
        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
        uint32_t w[2] = {0, 0};
        e2m1_block(xv[i], inv, w);
        const float m2 = e2m1_residual(xv[i], w, sd_g);
        const __nv_fp8_storage_t sb2 = __nv_cvt_float_to_fp8(m2 * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float sd2 = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb2, __NV_E4M3)));
        const float sd2_g = sd2 * g;
        const float raw_inv2 = sd2_g > 0.0f ? 1.0f / sd2_g : 0.0f;
        const float inv2 = isfinite(raw_inv2) ? raw_inv2 : 0.0f;
        uint32_t w2[2];
        e2m1_block(xv[i], inv2, w2);
        const int lb = (b % 8) * 8;
        uint8_t* k1 = tbase + (int64_t) (2 * (b / 8)) * kAStage;
        uint8_t* k2 = k1 + kAStage;
        *(uint2*) (k1 + rr * 64 + swz(rr, lb)) = make_uint2(w[0], w[1]);
        k1[kACodeBytes + rr * 8 + (b % 8)] = (uint8_t) sb;
        *(uint2*) (k2 + rr * 64 + swz(rr, lb)) = make_uint2(w2[0], w2[1]);
        k2[kACodeBytes + rr * 8 + (b % 8)] = (uint8_t) sb2;
    }
}

struct GemmArgs {
    const uint8_t* blob[kMaxExperts];
    size_t w_off;
    int w_cols, half;
    const uint8_t* a4;        // tiles, or (GATHER) the token codes
    const uint8_t* a4s;       // GATHER: the token sub-block scales
    const float* gs;
    const int32_t* bounds;
    const int32_t* tile_off;
    const int32_t* ids;       // GATHER: row -> token
    float* dst;
    uint16_t* dst_f16;
    int64_t ld_dst;
    size_t tail_off;          // SWIGLU: the blob's {s_gate, s_up, s_down, -}
    const uint8_t* base;      // FLAT: expert j's blob at base + j * stride (or blobs[j]), its blocks from blk_off
    size_t stride;
    const unsigned long long* blobs;
    const int32_t* blk_off;
    int n;
    const int32_t* dst_ids;   // FLAT: output row r to dst row dst_ids[r] (null: r)
    float cg, cu;             // FLAT SWIGLU: the softcaps (each applied when > 0)
    int gelu;                 // FLAT SWIGLU: the tail-scaled GELU gate in place of the SwiGLU
};

// The weight row behind B tile row sr of block rb: 128 consecutive rows, or (SWIGLU) the block's 64 gate rows and the
// 64 up rows of the same outputs
template <bool SWIGLU> __device__ __forceinline__ int64_t b_row(int rb, int sr, int half) {
    if (!SWIGLU) return (int64_t) rb * kRowsPerBlock + sr;
    return sr < 64 ? (int64_t) rb * 64 + sr : (int64_t) half + rb * 64 + (sr - 64);
}
// The first B tile row of a warp's n-tile r: with SWIGLU, tiles 0-1 are gate rows and 2-3 the up rows of the same outputs
template <bool SWIGLU> __device__ __forceinline__ int b_tile_row(int warp_n, int r) {
    if (!SWIGLU) return warp_n * 32 + r * 8;
    return r < 2 ? warp_n * 16 + r * 8 : 64 + warp_n * 16 + (r - 2) * 8;
}

// mmq::swiglu's tail-scaled SwiGLU in the instructions of its fast-math build (FTZ products, ex2 and rcp
// approximations, the division as a reciprocal product), so h is the same bits
__device__ __forceinline__ float swiglu_tail(float g, float u, float4 s);

// mmq::swiglu's softcapped form: (cg tanh(g / cg)) sigmoid(g) (cu tanh(u / cu)) s_down, g and u tail-scaled
// (either softcap <= 0 leaves that branch uncapped; both 0: the plain tail-scaled SwiGLU)
__device__ __forceinline__ float swiglu_cap(float g, float u, float4 s, float cg, float cu, float inv_cg, float inv_cu) {
    if (!(cg > 0.0f) && !(cu > 0.0f)) return swiglu_tail(g, u, s);
    g *= s.x;
    u *= s.y;
    float gc = g;
    if (cg > 0.0f) {
        float tg;
        asm("tanh.approx.f32 %0, %1;" : "=f"(tg) : "f"(g * inv_cg));
        gc = cg * tg;
    }
    float uc = u;
    if (cu > 0.0f) {
        float tu;
        asm("tanh.approx.f32 %0, %1;" : "=f"(tu) : "f"(u * inv_cu));
        uc = cu * tu;
    }
    float t, e, d, sig;
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(sig) : "f"(d));
    return __fmul_rn(__fmul_rn(gc, sig), uc) * s.z;
}

// The tail-scaled GELU gate (tanh form): gelu_tanh(g s_gate) (u s_up) s_down
__device__ __forceinline__ float gelu_gate(float g, float u, float4 s) {
    g *= s.x;
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * (u * s.y) * s.z;
}
// The FLAT gate/up product's activation: the GELU gate or the softcapped SwiGLU
__device__ __forceinline__ float flat_gate(const GemmArgs& a, float g, float u, float4 s, float inv_cg, float inv_cu) {
    return a.gelu ? gelu_gate(g, u, s) : swiglu_cap(g, u, s, a.cg, a.cu, inv_cg, inv_cu);
}

__device__ __forceinline__ float swiglu_tail(float g, float u, float4 s) {
    float g1, u1, t, e, d, rc, q, p, h;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(g1) : "f"(g), "f"(s.x));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(u1) : "f"(u), "f"(s.y));
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g1));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rc) : "f"(d));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(q) : "f"(g1), "f"(rc));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(p) : "f"(u1), "f"(q));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(h) : "f"(s.z), "f"(p));
    return h;
}

// One pipeline stage: the block's activation tiles (runs of the tiled planes, or GATHER: each row's token codes, their
// 16-byte chunks swizzled as quantize() places them, and its scales) and the block's weight rows
template <bool GATHER, bool SWIGLU, int TM = 1>
__device__ __forceinline__ void load_stage(int stage, int kt, uint8_t* smem, const uint8_t* a_src, size_t tile_stride,
                                           int ntiles, const uint8_t* const* a_code, const int* a_dst,
                                           const uint8_t* a_scale, int s_dst, const uint8_t* w_src, size_t row_bytes,
                                           int rb, int half) {
    // kt is a weight k-tile; term u of it is activation k-tile TM kt + u, at as + u * kBlockTiles * kAStage
    uint8_t* as0 = smem + stage * TM * kBlockTiles * kAStage;
    uint8_t* bs = smem + stages<TM>() * TM * kBlockTiles * kAStage + stage * kBStage;
#pragma unroll
    for (int u = 0; u < TM; ++u) {
        uint8_t* as = as0 + u * kBlockTiles * kAStage;
        const int ka = TM * kt + u;
        if (GATHER) {   // chunk i of a thread lies in tile i, its scale row in tile threadIdx.x / 64
#pragma unroll
            for (int i = 0; i < kBlockTiles * kTileTokens * 4 / kThreads; ++i)
                if (i < ntiles) cp_async16(as + a_dst[i], a_code[i] + (size_t) ka * 64);
            if ((int) threadIdx.x < ntiles * kTileTokens) cp_async8(as + s_dst, a_scale + (size_t) ka * 8);
        } else {
            for (int i = threadIdx.x; i < ntiles * (kAStage / 16); i += kThreads) {
                const int t = i / (kAStage / 16), c = i % (kAStage / 16);
                cp_async16(as + t * kAStage + 16 * c, a_src + t * tile_stride + (size_t) ka * kAStage + 16 * c);
            }
        }
    }
    // 256 threads cover 128 B rows (2 threads per row): 4x cp_async16 (.cg) + 1x cp_async8, shifted by 8B in smem when src is 8 mod 16
    {
        const int row = (int) threadIdx.x >> 1, part = (int) threadIdx.x & 1;
        const uint8_t* src = w_src + (size_t) b_row<SWIGLU>(rb, row, half) * row_bytes + (size_t) kt * kBRowBytes;
        const int odd = (int) (((uintptr_t) src >> 3) & 1u);
        uint8_t* dst = bs + row * kBRowStride;
        if (!odd) {
            if (part == 0) {
                cp_async16(dst + 0, src + 0);
                cp_async16(dst + 16, src + 16);
                cp_async16(dst + 32, src + 32);
            } else {
                cp_async16(dst + 48, src + 48);
                cp_async8(dst + 64, src + 64);
            }
        } else {
            if (part == 0) {
                cp_async8(dst + 8, src + 0);
                cp_async16(dst + 16, src + 8);
                cp_async16(dst + 32, src + 24);
            } else {
                cp_async16(dst + 48, src + 40);
                cp_async16(dst + 64, src + 56);
            }
        }
    }
}

// One block: up to two consecutive 64-token tiles of an expert x 128 weight rows; each warp owns one tile's 64 tokens
// and 32 rows, so a weight fragment feeds four token groups.  GATHER: a row's activations are its token's (token planes,
// row -> token from ids); SWIGLU: the gate/up product's outputs leave as the tail-scaled SwiGLU of each gate/up pair.
// Every output keeps the same MMA chain over K as the plain product of one tile, so the products are the same bits.
// TWO (FLAT only): the activations are two terms a row (quantize's TWO planes: 2 * w_cols values), each weight k-tile
// used for both.
template <bool GATHER, bool SWIGLU, bool FLAT = false, bool TWO = false>
__global__ __launch_bounds__(kThreads, 1) void gemm_kernel(const GemmArgs a) {
    constexpr int TM = TWO ? 2 : 1, NS = stages<TM>();
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kBlockTiles * kTileTokens];
    int j = blockIdx.z, tp = blockIdx.y;
    const int rb = blockIdx.x;
    if (FLAT) {   // block y of the layer's blocks: its expert (the last j with blk_off[j] <= y) and its place there
        const int y = blockIdx.y;
        if (y >= a.blk_off[a.n]) return;
        int lo = 0, hi = a.n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
        }
        j = lo;
        tp = y - a.blk_off[lo];
    }
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kBlockTiles * kTileTokens;   // the block's first row inside the expert
    if (first >= cnt) return;
    const int ntiles = first + kTileTokens < cnt ? 2 : 1;
    const int nkt = (a.w_cols + kKTile - 1) / kKTile;   // weight k-tiles (TM activation k-tiles each); the last may be half
    const size_t row_bytes = (size_t) (a.w_cols / 64) * 36;
    const size_t tile_stride = (size_t) TM * nkt * kAStage;
    const uint8_t* blob = !FLAT ? a.blob[j] : a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride;
    const uint8_t* w_src = blob + a.w_off;
    const int64_t tile0 = GATHER ? 0 : a.tile_off[j] + kBlockTiles * tp;
    const uint8_t* a_src = GATHER ? nullptr : a.a4 + tile0 * (int64_t) tile_stride;
    const int64_t brow0 = a.bounds[j] + first;          // the block's first absolute row
    const uint8_t* a_code[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    int a_dst[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    const uint8_t* a_scale = nullptr;
    int s_dst = 0;
    if (GATHER) {
        // a padded row reads the block's first token: its outputs are never stored
        if (threadIdx.x < kBlockTiles * kTileTokens)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kBlockTiles * kTileTokens * 4 / kThreads; ++i) {
            const int c = (int) threadIdx.x + i * kThreads, r = c >> 2, q = c & 3, rr = r % kTileTokens;
            a_code[i] = a.a4 + (size_t) tok_s[r] * (size_t) (TM * a.w_cols / 2) + 16 * q;
            a_dst[i] = (r / kTileTokens) * kAStage + rr * 64 + ((q ^ ((rr >> 1) & 3)) << 4);
        }
        if (threadIdx.x < kBlockTiles * kTileTokens) {
            const int r = threadIdx.x;
            a_scale = a.a4s + (size_t) tok_s[r] * (size_t) (TM * a.w_cols / 16);
            s_dst = (r / kTileTokens) * kAStage + kACodeBytes + (r % kTileTokens) * 8;
        }
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;   // tile x 4 row quarters
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);

    float acc[4][4][4] = {};
#pragma unroll
    for (int s = 0; s < NS - 1; ++s) {
        if (s < nkt)
            load_stage<GATHER, SWIGLU, TM>(s, s, smem, a_src, tile_stride, ntiles, a_code, a_dst, a_scale, s_dst, w_src,
                                       row_bytes, rb, a.half);
        cp_commit();
    }
    for (int kt = 0; kt < nkt; ++kt) {
        cp_wait<NS - 2>();
        __syncthreads();
        if (kt + NS - 1 < nkt)
            load_stage<GATHER, SWIGLU, TM>((kt + NS - 1) % NS, kt + NS - 1, smem, a_src, tile_stride, ntiles,
                                       a_code, a_dst, a_scale, s_dst, w_src, row_bytes, rb, a.half);
        cp_commit();
        if (!live) continue;
        const int stage = kt % NS;
        const uint8_t* as0 = smem + stage * TM * kBlockTiles * kAStage + warp_m * kAStage;
        const uint8_t* bs = smem + NS * TM * kBlockTiles * kAStage + stage * kBStage;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            if (s == 1 && kt == nkt - 1 && (a.w_cols & (kKTile - 1))) break;   // a half last k-tile
            unsigned b0[4], b1[4], sb[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
                const int odd = (int) (((uintptr_t) (w_src + (size_t) b_row<SWIGLU>(rb, sr, a.half) * row_bytes + (size_t) kt * kBRowBytes) >> 3) & 1u);
                const uint8_t* p = bs + sr * kBRowStride + (odd << 3) + s * 36;
                b0[r] = *(const uint32_t*) (p + 4 + 4 * tig);
                b1[r] = *(const uint32_t*) (p + 20 + 4 * tig);
                // scale bytes: bit 7 ignored, 0x7F (NaN in hardware) as 0
                unsigned v = *(const uint32_t*) p & 0x7f7f7f7fu;
                sb[r] = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
            }
#pragma unroll
            for (int u = 0; u < TM; ++u) {   // the weight fragments serve both terms
                const uint8_t* as = as0 + u * kBlockTiles * kAStage;
                unsigned af[4][4], asc[4];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const int row = mt * 16 + a_row;
                    ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                                smem_addr(as + row * 64 + swz(row, s * 32 + a_col)));
                    asc[mt] = *(const uint32_t*) (as + kACodeBytes + (mt * 16 + sfa_row) * 8 + 4 * s);
                }
#pragma unroll
                for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                    for (int r = 0; r < 4; ++r) mma_fp4(acc[mt][r], af[mt], b0[r], b1[r], asc[mt], sb[r]);
            }
        }
    }
    cp_wait<0>();
    if (!live) return;

    const int tl = kBlockTiles * tp + warp_m;   // this warp's tile inside the expert
    const int64_t tile = tile0 + warp_m;
    const int64_t row0 = a.bounds[j] + (int64_t) tl * kTileTokens;
    float4 tail = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (SWIGLU) tail = *(const float4*) (blob + a.tail_off);
    const float inv_cg = (SWIGLU && a.cg > 0.0f) ? 1.0f / a.cg : 0.0f;
    const float inv_cu = (SWIGLU && a.cu > 0.0f) ? 1.0f / a.cu : 0.0f;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = mt * 16 + group + 8 * h;
            if (tl * kTileTokens + t >= cnt) continue;
            const float g = GATHER ? a.gs[tok_s[warp_m * kTileTokens + t]] : a.gs[tile * kTileTokens + t];
            if (FLAT && SWIGLU) {
                float* out = a.dst + (row0 + t) * a.ld_dst + rb * 64 + warp_n * 16 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 2; ++r)
                    *(float2*) (out + 8 * r) =
                        make_float2(flat_gate(a, acc[mt][r][2 * h] * g, acc[mt][r + 2][2 * h] * g, tail, inv_cg, inv_cu),
                                    flat_gate(a, acc[mt][r][2 * h + 1] * g, acc[mt][r + 2][2 * h + 1] * g, tail, inv_cg, inv_cu));
            } else if (FLAT) {
                const int64_t orow = a.dst_ids ? a.dst_ids[row0 + t] : row0 + t;
                float* out = a.dst + orow * a.ld_dst + rb * kRowsPerBlock + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r) *(float2*) (out + 8 * r) = make_float2(acc[mt][r][2 * h] * g, acc[mt][r][2 * h + 1] * g);
            } else if (SWIGLU) {
                // the gate/up product's values as the plain product stores them, then mmq::swiglu's arithmetic
                float* out = a.dst + (row0 + t) * a.ld_dst + rb * 64 + warp_n * 16 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 2; ++r)
                    *(float2*) (out + 8 * r) =
                        make_float2(swiglu_tail(__fmul_rn(acc[mt][r][2 * h], g), __fmul_rn(acc[mt][r + 2][2 * h], g), tail),
                                    swiglu_tail(__fmul_rn(acc[mt][r][2 * h + 1], g), __fmul_rn(acc[mt][r + 2][2 * h + 1], g), tail));
            } else {
                float* out = a.dst + (row0 + t) * a.ld_dst + rb * kRowsPerBlock + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r) *(float2*) (out + 8 * r) = make_float2(acc[mt][r][2 * h] * g, acc[mt][r][2 * h + 1] * g);
            }
        }
}

// 256 weight rows x 128 tokens (2 tiles), 2 activation terms, 2 pipeline stages (76 KiB smem): halves activation
// loads across N-blocks and doubles MMA density per stage (8 warps, each 64 tokens x 64 rows = 4x8 MMA tiles).
constexpr int kRows256 = 256;
constexpr int kBRowStride256 = 112;   // a k-tile's 72 bytes from any 4-byte offset in whole 16-byte chunks; 28 words: no bank conflicts
constexpr int kBStage256 = kRows256 * kBRowStride256;                // 28672
constexpr int kSmem256 = 2 * (2 * kBlockTiles * kAStage + kBStage256); // 94208

template <bool SWIGLU> __device__ __forceinline__ int64_t b_row256(int rb, int sr, int half) {
    if (!SWIGLU) return (int64_t) rb * kRows256 + sr;
    return sr < 128 ? (int64_t) rb * 128 + sr : (int64_t) half + rb * 128 + (sr - 128);
}
template <bool SWIGLU> __device__ __forceinline__ int b_tile_row256(int warp_n, int r) {
    if (!SWIGLU) return warp_n * 64 + r * 8;
    return r < 4 ? warp_n * 32 + r * 8 : 128 + warp_n * 32 + (r - 4) * 8;
}

template <bool GATHER, bool SWIGLU>
__device__ __forceinline__ void load_stage256(int stage, int kt, uint8_t* smem, const uint8_t* a_src, size_t tile_stride,
                                              int ntiles, const uint8_t* const* a_code, const int* a_dst,
                                              const uint8_t* a_scale, int s_dst, const uint8_t* w_src, size_t row_bytes,
                                              int rb, int half) {
    uint8_t* as0 = smem + stage * 2 * kBlockTiles * kAStage;
    uint8_t* bs = smem + 2 * 2 * kBlockTiles * kAStage + stage * kBStage256;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        uint8_t* as = as0 + u * kBlockTiles * kAStage;
        const int ka = 2 * kt + u;
        if (GATHER) {
#pragma unroll
            for (int i = 0; i < kBlockTiles * kTileTokens * 4 / kThreads; ++i)
                if (i < ntiles) cp_async16(as + a_dst[i], a_code[i] + (size_t) ka * 64);
            if ((int) threadIdx.x < ntiles * kTileTokens) cp_async8(as + s_dst, a_scale + (size_t) ka * 8);
        } else {
            for (int i = threadIdx.x; i < ntiles * (kAStage / 16); i += kThreads) {
                const int t = i / (kAStage / 16), c = i % (kAStage / 16);
                cp_async16(as + t * kAStage + 16 * c, a_src + t * tile_stride + (size_t) ka * kAStage + 16 * c);
            }
        }
    }
    // A row's k-tile as the 16-byte chunks that hold it (rows 4-byte aligned: five or six), eight lanes a row, coalesced
#pragma unroll
    for (int p = 0; p < kRows256 / (kThreads / 8); ++p) {
        const int row = p * (kThreads / 8) + (int) (threadIdx.x >> 3), c = (int) (threadIdx.x & 7);
        const uintptr_t src = (uintptr_t) (w_src + (size_t) b_row256<SWIGLU>(rb, row, half) * row_bytes + (size_t) kt * kBRowBytes);
        const int shift = (int) (src & 15u);
        if (c < (shift + kBRowBytes + 15) / 16) cp_async16(bs + row * kBRowStride256 + 16 * c, (const void*) (src - shift + 16 * c));
    }
}

template <bool GATHER, bool SWIGLU>
__global__ __launch_bounds__(kThreads, 1) void gemm_kernel_256(const GemmArgs a) {
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kBlockTiles * kTileTokens];
    const int rb = blockIdx.x, y = blockIdx.y;
    if (y >= a.blk_off[a.n]) return;
    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
    }
    const int j = lo, tp = y - a.blk_off[lo];
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kBlockTiles * kTileTokens;
    if (first >= cnt) return;
    const int ntiles = first + kTileTokens < cnt ? 2 : 1;
    const int nkt = (a.w_cols + kKTile - 1) / kKTile;   // the last may be half
    const size_t row_bytes = (size_t) (a.w_cols / 64) * 36;
    const size_t tile_stride = (size_t) 2 * nkt * kAStage;
    const uint8_t* blob = a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride;
    const uint8_t* w_src = blob + a.w_off;
    const int64_t tile0 = GATHER ? 0 : a.tile_off[j] + kBlockTiles * tp;
    const uint8_t* a_src = GATHER ? nullptr : a.a4 + tile0 * (int64_t) tile_stride;
    const int64_t brow0 = a.bounds[j] + first;
    const uint8_t* a_code[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    int a_dst[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    const uint8_t* a_scale = nullptr;
    int s_dst = 0;
    if (GATHER) {
        if (threadIdx.x < kBlockTiles * kTileTokens)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kBlockTiles * kTileTokens * 4 / kThreads; ++i) {
            const int c = (int) threadIdx.x + i * kThreads, r = c >> 2, q = c & 3, rr = r % kTileTokens;
            a_code[i] = a.a4 + (size_t) tok_s[r] * (size_t) (2 * a.w_cols / 2) + 16 * q;
            a_dst[i] = (r / kTileTokens) * kAStage + rr * 64 + ((q ^ ((rr >> 1) & 3)) << 4);
        }
        if (threadIdx.x < kBlockTiles * kTileTokens) {
            const int r = threadIdx.x;
            a_scale = a.a4s + (size_t) tok_s[r] * (size_t) (2 * a.w_cols / 16);
            s_dst = (r / kTileTokens) * kAStage + kACodeBytes + (r % kTileTokens) * 8;
        }
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);

    int row_shift[8];   // each fragment row's weight row start, mod 16
#pragma unroll
    for (int r = 0; r < 8; ++r)
        row_shift[r] = (int) (((uintptr_t) w_src + (uintptr_t) b_row256<SWIGLU>(rb, b_tile_row256<SWIGLU>(warp_n, r) + group, a.half) *
                               row_bytes) & 15u);

    float acc[4][8][4] = {};
    load_stage256<GATHER, SWIGLU>(0, 0, smem, a_src, tile_stride, ntiles, a_code, a_dst, a_scale, s_dst, w_src, row_bytes, rb,
                                  a.half);
    cp_commit();
    for (int kt = 0; kt < nkt; ++kt) {
        const bool has_next = kt + 1 < nkt;
        if (has_next) {
            load_stage256<GATHER, SWIGLU>((kt + 1) & 1, kt + 1, smem, a_src, tile_stride, ntiles, a_code, a_dst, a_scale, s_dst,
                                          w_src, row_bytes, rb, a.half);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        if (live) {
            const int stage = kt & 1;
            const uint8_t* as0 = smem + stage * 2 * kBlockTiles * kAStage + warp_m * kAStage;
            const uint8_t* bs = smem + 2 * 2 * kBlockTiles * kAStage + stage * kBStage256;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                if (s == 1 && kt == nkt - 1 && (a.w_cols & (kKTile - 1))) break;   // a half last k-tile
                unsigned b0[8], b1[8], sb[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int sr = b_tile_row256<SWIGLU>(warp_n, r) + group;
                    // the row's k-tile sits at its source address's offset in its 16-byte chunk (a k-tile is 72 bytes)
                    const uint8_t* p = bs + sr * kBRowStride256 + ((row_shift[r] + 8 * kt) & 15) + s * 36;
                    b0[r] = *(const uint32_t*) (p + 4 + 4 * tig);
                    b1[r] = *(const uint32_t*) (p + 20 + 4 * tig);
                    unsigned v = *(const uint32_t*) p & 0x7f7f7f7fu;
                    sb[r] = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
                }
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const uint8_t* as = as0 + u * kBlockTiles * kAStage;
                    unsigned af[4][4], asc[4];
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        const int row = mt * 16 + a_row;
                        ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                                    smem_addr(as + row * 64 + swz(row, s * 32 + a_col)));
                        asc[mt] = *(const uint32_t*) (as + kACodeBytes + (mt * 16 + sfa_row) * 8 + 4 * s);
                    }
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                        for (int r = 0; r < 8; ++r) mma_fp4(acc[mt][r], af[mt], b0[r], b1[r], asc[mt], sb[r]);
                }
            }
        }
        if (has_next) __syncthreads();
    }
    if (!live) return;

    const int tl = kBlockTiles * tp + warp_m;
    const int64_t tile = tile0 + warp_m;
    const int64_t row0 = a.bounds[j] + (int64_t) tl * kTileTokens;
    float4 tail = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (SWIGLU) tail = *(const float4*) (blob + a.tail_off);
    const float inv_cg = (SWIGLU && a.cg > 0.0f) ? 1.0f / a.cg : 0.0f;
    const float inv_cu = (SWIGLU && a.cu > 0.0f) ? 1.0f / a.cu : 0.0f;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = mt * 16 + group + 8 * h;
            if (tl * kTileTokens + t >= cnt) continue;
            const float g = GATHER ? a.gs[tok_s[warp_m * kTileTokens + t]] : a.gs[tile * kTileTokens + t];
            if (SWIGLU && a.dst_f16) {
                uint16_t* out = a.dst_f16 + (row0 + t) * a.ld_dst + rb * 128 + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const __half2 h2 = __floats2half2_rn(
                        flat_gate(a, acc[mt][r][2 * h] * g, acc[mt][r + 4][2 * h] * g, tail, inv_cg, inv_cu),
                        flat_gate(a, acc[mt][r][2 * h + 1] * g, acc[mt][r + 4][2 * h + 1] * g, tail, inv_cg, inv_cu));
                    *reinterpret_cast<uint32_t*>(out + 8 * r) = *reinterpret_cast<const uint32_t*>(&h2);
                }
            } else if (SWIGLU) {
                float* out = a.dst + (row0 + t) * a.ld_dst + rb * 128 + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    *(float2*) (out + 8 * r) =
                        make_float2(flat_gate(a, acc[mt][r][2 * h] * g, acc[mt][r + 4][2 * h] * g, tail, inv_cg, inv_cu),
                                    flat_gate(a, acc[mt][r][2 * h + 1] * g, acc[mt][r + 4][2 * h + 1] * g, tail, inv_cg, inv_cu));
            } else if (a.dst_f16) {
                const int64_t orow = a.dst_ids ? a.dst_ids[row0 + t] : row0 + t;
                uint16_t* out = a.dst_f16 + orow * a.ld_dst + rb * kRows256 + warp_n * 64 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const __half2 h2 = __floats2half2_rn(acc[mt][r][2 * h] * g, acc[mt][r][2 * h + 1] * g);
                    *reinterpret_cast<uint32_t*>(out + 8 * r) = *reinterpret_cast<const uint32_t*>(&h2);
                }
            } else {
                const int64_t orow = a.dst_ids ? a.dst_ids[row0 + t] : row0 + t;
                float* out = a.dst + orow * a.ld_dst + rb * kRows256 + warp_n * 64 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 8; ++r) *(float2*) (out + 8 * r) = make_float2(acc[mt][r][2 * h] * g, acc[mt][r][2 * h + 1] * g);
            }
        }
}

__global__ void tails_kernel(GemmArgs a, size_t off, int n, float* dst) {
    const int j = threadIdx.x;
    if (j < n) ((float4*) dst)[j] = *(const float4*) (a.blob[j] + off);
}

// ----------------------------------------------------------------- host-sync-free flat NVFP4 batch

struct BatchGemmArgs {
    const uint8_t* blob[kMaxBatch];
    size_t w_off;
    int w_cols, half, n;
    const uint8_t* a4;
    const uint8_t* a4s;
    const float* gs;
    const int32_t* bounds;
    const int32_t* tile_off;
    const int32_t* blk_off;
    const int32_t* ids;
    uint16_t* dst_bf16;
    float* dst;
    int64_t ld_dst;
    size_t tail_off;
};

template <bool GATHER, bool SWIGLU>
__global__ __launch_bounds__(kThreads, 1) void batch_gemm_kernel(const BatchGemmArgs a) {
    constexpr int TM = 1, NS = stages<TM>();
    const int b0 = a.blk_off[0], b_end = a.blk_off[a.n];
    const int y = b0 + (int) blockIdx.y;
    if (y >= b_end) return;

    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kBlockTiles * kTileTokens];

    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
    }
    const int j = lo, tp = y - a.blk_off[lo];
    const int rb = (int) blockIdx.x;
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kBlockTiles * kTileTokens;
    if (first >= cnt) return;
    const int ntiles = first + kTileTokens < cnt ? 2 : 1;
    const int nkt = (a.w_cols + kKTile - 1) / kKTile;
    const size_t row_bytes = (size_t) (a.w_cols / 64) * 36;
    const size_t tile_stride = (size_t) nkt * kAStage;
    const uint8_t* blob = a.blob[j];
    const uint8_t* w_src = blob + a.w_off;
    const int64_t tile0 = GATHER ? 0 : (int64_t) a.tile_off[j] + kBlockTiles * tp;
    const uint8_t* a_src = GATHER ? nullptr : a.a4 + tile0 * (int64_t) tile_stride;
    const int64_t brow0 = a.bounds[j] + first;
    const uint8_t* a_code[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    int a_dst[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    const uint8_t* a_scale = nullptr;
    int s_dst = 0;
    if (GATHER) {
        if (threadIdx.x < kBlockTiles * kTileTokens)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kBlockTiles * kTileTokens * 4 / kThreads; ++i) {
            const int c = (int) threadIdx.x + i * kThreads, r = c >> 2, q = c & 3, rr = r % kTileTokens;
            a_code[i] = a.a4 + (size_t) tok_s[r] * (size_t) (a.w_cols / 2) + 16 * q;
            a_dst[i] = (r / kTileTokens) * kAStage + rr * 64 + ((q ^ ((rr >> 1) & 3)) << 4);
        }
        if (threadIdx.x < kBlockTiles * kTileTokens) {
            const int r = threadIdx.x;
            a_scale = a.a4s + (size_t) tok_s[r] * (size_t) (a.w_cols / 16);
            s_dst = (r / kTileTokens) * kAStage + kACodeBytes + (r % kTileTokens) * 8;
        }
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);

    float acc[4][4][4] = {};
#pragma unroll
    for (int s = 0; s < NS - 1; ++s) {
        if (s < nkt)
            load_stage<GATHER, SWIGLU, TM>(s, s, smem, a_src, tile_stride, ntiles, a_code, a_dst, a_scale, s_dst, w_src,
                                           row_bytes, rb, a.half);
        cp_commit();
    }
    for (int kt = 0; kt < nkt; ++kt) {
        cp_wait<NS - 2>();
        __syncthreads();
        if (kt + NS - 1 < nkt)
            load_stage<GATHER, SWIGLU, TM>((kt + NS - 1) % NS, kt + NS - 1, smem, a_src, tile_stride, ntiles,
                                           a_code, a_dst, a_scale, s_dst, w_src, row_bytes, rb, a.half);
        cp_commit();
        if (!live) continue;
        const int stage = kt % NS;
        const uint8_t* as = smem + stage * kBlockTiles * kAStage + warp_m * kAStage;
        const uint8_t* bs = smem + NS * kBlockTiles * kAStage + stage * kBStage;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            unsigned b0r[4], b1r[4], sb[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
                const int odd = (int) (((uintptr_t) (w_src + (size_t) b_row<SWIGLU>(rb, sr, a.half) * row_bytes + (size_t) kt * kBRowBytes) >> 3) & 1u);
                const uint8_t* p = bs + sr * kBRowStride + (odd << 3) + s * 36;
                b0r[r] = *(const uint32_t*) (p + 4 + 4 * tig);
                b1r[r] = *(const uint32_t*) (p + 20 + 4 * tig);
                unsigned v = *(const uint32_t*) p & 0x7f7f7f7fu;
                sb[r] = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
            }
            unsigned af[4][4], asc[4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int row = mt * 16 + a_row;
                ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                            smem_addr(as + row * 64 + swz(row, s * 32 + a_col)));
                asc[mt] = *(const uint32_t*) (as + kACodeBytes + (mt * 16 + sfa_row) * 8 + 4 * s);
            }
#pragma unroll
            for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                for (int r = 0; r < 4; ++r) mma_fp4(acc[mt][r], af[mt], b0r[r], b1r[r], asc[mt], sb[r]);
        }
    }
    cp_wait<0>();
    if (!live) return;

    const int tl = kBlockTiles * tp + warp_m;
    const int64_t tile = tile0 + warp_m;
    const int64_t row0 = a.bounds[j] + (int64_t) tl * kTileTokens;
    float4 tail = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (SWIGLU) tail = *(const float4*) (blob + a.tail_off);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = mt * 16 + group + 8 * h;
            if (tl * kTileTokens + t >= cnt) continue;
            const float g = GATHER ? a.gs[tok_s[warp_m * kTileTokens + t]] : a.gs[tile * kTileTokens + t];
            if constexpr (SWIGLU) {
                uint16_t* out = a.dst_bf16 + (row0 + t) * a.ld_dst + rb * 64 + warp_n * 16 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float v0 = swiglu_tail(__fmul_rn(acc[mt][r][2 * h], g), __fmul_rn(acc[mt][r + 2][2 * h], g), tail);
                    const float v1 = swiglu_tail(__fmul_rn(acc[mt][r][2 * h + 1], g), __fmul_rn(acc[mt][r + 2][2 * h + 1], g), tail);
                    const __nv_bfloat162 bf2 = __floats2bfloat162_rn(v0, v1);
                    *reinterpret_cast<uint32_t*>(out + 8 * r) = *reinterpret_cast<const uint32_t*>(&bf2);
                }
            } else {
                float* out = a.dst + (row0 + t) * a.ld_dst + rb * kRowsPerBlock + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r) *(float2*) (out + 8 * r) = make_float2(acc[mt][r][2 * h] * g, acc[mt][r][2 * h + 1] * g);
            }
        }
}

// Single-pass BF16 -> FP4 quantizer for cols = 640 or 512 (NBL = 2 or 1): reads each row once into registers (half the traffic of FP32
// and no second global load), placing tiles directly at tile_off[lo] for rows [bounds[0], bounds[n]).
template <int kCols>
__global__ void quantize_bf16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ bounds,
                                         const int32_t* __restrict__ tile_off, int n, uint8_t* __restrict__ a4,
                                         float* __restrict__ gs) {
    constexpr int kNb = kCols / 16, kNkt = kCols / kKTile, kNbl = (kNb + 31) / 32;
    const int64_t r0 = bounds[0], r1 = bounds[n];
    const int lane = threadIdx.x & 31;
    const int64_t warp_id = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int64_t warp_stride = (int64_t) gridDim.x * (blockDim.x >> 5);
    for (int64_t r = r0 + warp_id; r < r1; r += warp_stride) {
        int lo = 0, hi = n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (bounds[mid] <= r) lo = mid; else hi = mid;
        }
        const int64_t pos = (int64_t) tile_off[lo] * kTileTokens + (r - bounds[lo]);
        const int64_t tile = pos / kTileTokens;
        const int rr = (int) (pos % kTileTokens);
        const uint16_t* xr = x + r * kCols;

        float xv[kNbl][16];
        float bm[kNbl];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < kNbl; ++i) {
            const int b = lane + 32 * i;
            float m = 0.0f;
            if (b < kNb) {
                const uint4* p = reinterpret_cast<const uint4*>(xr + 16 * b);
                const uint4 u0 = p[0], u1 = p[1];
                const uint32_t words[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[q]));
                    xv[i][2 * q] = f2.x;
                    xv[i][2 * q + 1] = f2.y;
                    m = fmaxf(m, fmaxf(fabsf(f2.x), fabsf(f2.y)));
                }
            }
            bm[i] = m;
            amax = fmaxf(amax, m);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float g = amax * (1.0f / (6.0f * 448.0f));
        if (lane == 0) gs[pos] = g;
        const float inv_g = amax > 0.0f ? 1.0f / g : 0.0f;
        uint8_t* tbase = a4 + tile * ((int64_t) kNkt * kAStage);
#pragma unroll
        for (int i = 0; i < kNbl; ++i) {
            const int b = lane + 32 * i;
            if (b >= kNb) continue;
            const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(bm[i] * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
            const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
            const float inv = sd > 0.0f ? 1.0f / (sd * g) : 0.0f;
            uint32_t w[2];
            e2m1_block(xv[i], inv, w);
            const int kt = b / 8, lb = (b % 8) * 8;
            uint8_t* ktp = tbase + (int64_t) kt * kAStage;
            *(uint2*) (ktp + rr * 64 + swz(rr, lb)) = make_uint2(w[0], w[1]);
            ktp[kACodeBytes + rr * 8 + (b % 8)] = (uint8_t) sb;
        }
    }
}

template <bool GATHER, bool SWIGLU> void launch_batch(const BatchGemmArgs& a, dim3 grid, cudaStream_t s) {
    static std::atomic<bool> configured[64];
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if (!configured[dev].load(std::memory_order_acquire)) {
        ck(cudaFuncSetAttribute(batch_gemm_kernel<GATHER, SWIGLU>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                smem_bytes<1>()), "smem");
        configured[dev].store(true, std::memory_order_release);
    }
    batch_gemm_kernel<GATHER, SWIGLU><<<grid, kThreads, smem_bytes<1>(), s>>>(a);
    ck(cudaGetLastError(), "batch_gemm");
}


// ------------------------------------------------------------------- TMA expert batch (Qwen4-35B-A3B widths)
// The schedule of NInfer's shape-specialised NVFP4 expert kernel (h2048_i512_e256_k8, src/ops/moe/kernels/cuda/
// block_scaled/nvfp4/rtx5090/tma.cuh and h2048_tma.cu): a producer warp beside eight consumer warps over a two-stage
// mbarrier full/empty pipeline, the weight tile by TMA (K 256 a stage), persistent blocks that walk the layer's tiles
// with the producer running ahead into the next tile while the consumers store the last, the gate/up tile 128 tokens
// x 64 gate rows x the same 64 up rows, the down tile 128 tokens x 128 rows leaving through a per-warp staging tile.
// Adapted to the pack: a weight row's stage is four in-place NVFP4 blocks (scales then codes, 144 bytes, one TMA box
// per row run, one tensor map per expert), the activations are the token planes (gathered per row by cp.async) and the
// tiled H planes, and every output keeps the plain kernels' MMA chain over K, so the products are the same bits.
// Adapted from NInfer (Neroued and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
namespace tma {

constexpr int kStep = 256;                      // K values a stage
constexpr int kStepBytes = kStep / 64 * 36;     // a weight row's four blocks of one stage
constexpr int kStages = 2;

constexpr int kGateTiles = 3;   // 64-token tiles a gate/up block (the down keeps two)

template <bool GATE> struct Shape {
    static constexpr int bt = GATE ? kGateTiles : 2;   // 64-token tiles a block
    static constexpr int kCols = bt * kTileTokens;     // tokens a block
    static constexpr int kAStageBytes = 2 * bt * kAStage;   // [k-tile of the stage][token tile][4608]
    static constexpr int features = GATE ? 64 : 128;   // weight rows per branch
    static constexpr int branches = GATE ? 2 : 1;
    static constexpr int row_warps = GATE ? 2 : 4, token_warps = GATE ? kGateTiles * 2 : 2;
    static constexpr int warps = row_warps * token_warps, threads = (warps + 1) * 32;
    static constexpr int warp_cols = kCols / token_warps, warp_feat = features / row_warps;
    static constexpr int mt = warp_cols / 16, nt = warp_feat / 8;
    static constexpr int b_bytes = branches * features * kStepBytes;
    // GATE: the stage's token scales [token][16] (one 16-byte read a row), after the weights
    static constexpr int s_bytes = GATE ? kCols * 16 : 0;
    static constexpr int stage = kAStageBytes + b_bytes + s_bytes;
    static constexpr int epi_stride = warp_feat + 4;
    static constexpr int epi = GATE ? 0 : 16 * epi_stride * warps * (int) sizeof(float);
    static constexpr int smem = kStages * stage + epi + 2 * kStages * 8;
};

// The maps as kernel-argument bytes at the 64-byte boundary the hardware needs: CUtensorMap's own alignment is stricter
// than a by-value argument can carry on every host compiler (MSVC)
struct alignas(64) MapBytes {
    unsigned long long w[16];
};
static_assert(sizeof(MapBytes) == sizeof(CUtensorMap), "a map argument is the descriptor's size");

struct Maps {
    MapBytes w[kMaxBatch];
};
static_assert(sizeof(CUtensorMap) == 16 * sizeof(unsigned long long), "a map slot is the descriptor's size");

struct Args {
    const uint8_t* blob[kMaxBatch];
    int n, rows, half, k;
    const uint8_t* a4;      // GATE: token codes; down: tiled H planes
    const uint8_t* a4s;     // GATE: token scales
    const float* gs;
    const int32_t* bounds;
    const int32_t* tile_off;
    const int32_t* blk_off;     // the down's two-tile blocks
    const int32_t* blk_gate;    // the gate/up's blocks of kGateTiles tiles
    const int32_t* ids;
    uint16_t* h;
    float* dm;
    int64_t ld;
    size_t tail_off;
    size_t w_off;            // the expert matrix's offset in the blob (below sm_90 the weight copy needs it)
    uint16_t* dm16;           // down: BF16 rows, else FP32 rows in dm
};

#if BASALT_CUDA_CC >= 900
__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
    asm volatile("{\n.reg .pred done;\nwait_loop_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra wait_done_%=;\nbra wait_loop_%=;\nwait_done_%=:\n}\n"
                 :
                 : "r"(smem_addr(b)), "r"(phase), "r"(0x989680u)
                 : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_addr(b)), "r"(bytes) : "memory");
}
// the barrier's arrival once every cp.async this thread issued has landed
__device__ __forceinline__ void cp_arrive(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :
                 : "r"(smem_addr(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_addr(bar))
                 : "memory");
}

// A stage's generic-proxy reads ordered before its async-proxy refill
__device__ __forceinline__ void fence_reads() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
#else
// Ampere: the same two-stage ring with shared-memory flags instead of mbarriers (ptxas 13.5 accepts no mbarrier
// wait form on sm_86). full: published by the producer once its cp.async group has landed. empty: consumer
// arrivals; the producer resets it after it has seen one from every consumer warp.
__device__ __forceinline__ void flag_wait(const volatile int* f, int want) {
    while (*f < want) {}
    __threadfence_block();
}
__device__ __forceinline__ void flag_publish(volatile int* f, int v) {
    __threadfence_block();
    *f = v;
}
__device__ __forceinline__ void empty_wait(int* c, int warps) {
    while (atomicAdd(c, 0) < warps) {}
    atomicExch(c, 0);
}
#endif

template <bool GATE>
__global__ __launch_bounds__(Shape<GATE>::threads, 1) void kernel(const __grid_constant__ Maps maps,
                                                                  const __grid_constant__ Args a) {
    using S = Shape<GATE>;
    const int row_tiles = a.rows / S::features;
    const int32_t* const bo = GATE ? a.blk_gate : a.blk_off;
    const int b0 = bo[0];
    const int tasks = (bo[a.n] - b0) * row_tiles;
    if ((int) blockIdx.x >= tasks) return;
    extern __shared__ __align__(1024) uint8_t smem[];
#if BASALT_CUDA_CC >= 900
    uint64_t* full = reinterpret_cast<uint64_t*>(smem + kStages * S::stage + S::epi);
    uint64_t* empty = full + kStages;
#else
    volatile int* full = reinterpret_cast<volatile int*>(smem + kStages * S::stage + S::epi);
    int* empty = const_cast<int*>(full + kStages);
#endif
    const int steps = a.k / kStep;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < kStages; ++s) {
#if BASALT_CUDA_CC >= 900
            mbar_init(full + s, 33);   // the producer's 32 cp.async arrivals and the TMA bytes' arrival
            mbar_init(empty + s, S::warps);
#else
            full[s] = 0;
            empty[s] = S::warps;       // the first fill of a stage needs no consumer arrival yet
#endif
        }
#if BASALT_CUDA_CC >= 900
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // task -> expert j, its block tp, the row tile rb (row tiles of one block run together: they share its activations)
    auto job = [&](int task, int& j, int& tp, int& rb) {
        const int y = b0 + task / row_tiles;
        rb = task % row_tiles;
        int lo = 0, hi = a.n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (bo[mid] <= y) lo = mid; else hi = mid;
        }
        j = lo;
        tp = y - bo[lo];
    };
    const size_t tile_stride = (size_t) (a.k / kKTile) * kAStage;

    if (warp == 0) {   // producer
        int step = 0;
        for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
            int j, tp, rb;
            job(task, j, tp, rb);
            const int row0 = a.bounds[j], cnt = a.bounds[j + 1] - row0, first = tp * S::kCols;
            const int ntiles = min(S::bt, (cnt - first + kTileTokens - 1) / kTileTokens);
#if BASALT_CUDA_CC >= 900
            const CUtensorMap* wm = reinterpret_cast<const CUtensorMap*>(&maps.w[j]);
#endif
            const uint8_t* code[S::bt * 2] = {};
            const uint8_t* scale[S::bt * 2] = {};
            const uint8_t* a_src = nullptr;
            if constexpr (GATE) {
#pragma unroll
                for (int i = 0; i < S::bt * 2; ++i) {
                    const int r = lane + 32 * i;
                    // a padded row reads the block's first token: its outputs are never stored
                    const int tok = a.ids[row0 + first + (first + r < cnt ? r : 0)];
                    code[i] = a.a4 + (size_t) tok * (size_t) (a.k / 2);
                    scale[i] = a.a4s + (size_t) tok * (size_t) (a.k / 16);
                }
            } else {
                a_src = a.a4 + (size_t) (a.tile_off[j] + S::bt * tp) * tile_stride;
            }
            for (int kt = 0; kt < steps; ++kt, ++step) {
                const int stage = step % kStages;
#if BASALT_CUDA_CC >= 900
                mbar_wait(empty + stage, ((step / kStages) & 1) ^ 1);
#else
                if (lane == 0) empty_wait(empty + stage, S::warps);
                __syncwarp();
#endif
                uint8_t* as = smem + stage * S::stage;
                uint8_t* bs = as + S::kAStageBytes;
#if BASALT_CUDA_CC >= 900
                if (lane == 0) {
                    mbar_expect_tx(full + stage, S::b_bytes);
#pragma unroll
                    for (int b = 0; b < S::branches; ++b)
                        tma_load_2d(bs + b * S::features * kStepBytes, wm, kt * kStepBytes,
                                    (b ? a.half : 0) + rb * S::features, full + stage);
                }
#else
                // the tensor map's box as plain rows: kStepBytes of each weight row, same smem layout
                {
                    const size_t row_bytes = (size_t) (a.k / 64) * 36;
#pragma unroll
                    for (int b = 0; b < S::branches; ++b)
                        for (int r = lane; r < S::features; r += 32) {
                            const uint8_t* src = a.blob[j] + a.w_off +
                                (size_t) ((b ? a.half : 0) + rb * S::features + r) * row_bytes + (size_t) kt * kStepBytes;
                            uint8_t* dst = bs + (b * S::features + r) * kStepBytes;
#pragma unroll
                            for (int c = 0; c < kStepBytes; c += 16) cp_async16(dst + c, src + c);
                        }
                }
#endif
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int ka = 2 * kt + u;
                    if constexpr (GATE) {
#pragma unroll
                        for (int i = 0; i < S::bt * 2; ++i) {
                            const int r = lane + 32 * i;
                            if (r >= ntiles * kTileTokens) continue;
                            const int q = r % kTileTokens;
                            uint8_t* dst = as + (u * S::bt + r / kTileTokens) * kAStage;
#pragma unroll
                            for (int c = 0; c < 4; ++c)
                                cp_async16(dst + q * 64 + ((c ^ ((q >> 1) & 3)) << 4), code[i] + (size_t) ka * 64 + 16 * c);
                            if (u == 0) cp_async16(bs + S::b_bytes + r * 16, scale[i] + (size_t) kt * 16);
                        }
                    } else {
                        for (int c = lane; c < ntiles * (kAStage / 16); c += 32) {
                            const int tt = c / (kAStage / 16), off = c % (kAStage / 16);
                            cp_async16(as + (u * S::bt + tt) * kAStage + 16 * off,
                                       a_src + tt * tile_stride + (size_t) ka * kAStage + 16 * off);
                        }
                    }
                }
#if BASALT_CUDA_CC >= 900
                cp_arrive(full + stage);
#else
                cp_commit();
                cp_wait<0>();
                __syncwarp();
                if (lane == 0) flag_publish(full + stage, step / kStages + 1);
#endif
            }
        }
        return;
    }

    // consumers
    const int cw = warp - 1, warp_m = cw / S::row_warps, warp_n = cw % S::row_warps;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
    const int col_begin = warp_m * S::warp_cols;
    int step = 0;
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
        int j, tp, rb;
        job(task, j, tp, rb);
        const int row0 = a.bounds[j], cnt = a.bounds[j + 1] - row0, first = tp * S::kCols;
        const int columns = min(S::kCols, cnt - first);
        float acc[S::mt][S::branches][S::nt][4] = {};
        for (int kt = 0; kt < steps; ++kt, ++step) {
            const int stage = step % kStages;
#if BASALT_CUDA_CC >= 900
            mbar_wait(full + stage, (step / kStages) & 1);
#else
            flag_wait(full + stage, step / kStages + 1);
#endif
            if (col_begin < columns) {
                const uint8_t* as0 = smem + stage * S::stage;
                const uint8_t* bs = as0 + S::kAStageBytes;
#pragma unroll
                for (int hh = 0; hh < kStep / 64; ++hh) {
                    const int u = hh >> 1, s = hh & 1;
                    unsigned af[S::mt][4], asc[S::mt];
#pragma unroll
                    for (int m = 0; m < S::mt; ++m) {
                        const int base = col_begin + m * 16;
                        if (base >= columns) continue;
                        const uint8_t* as = as0 + (u * S::bt + base / kTileTokens) * kAStage;
                        const int q0 = base % kTileTokens, row = q0 + a_row;
                        ldmatrix_x4(af[m][0], af[m][1], af[m][2], af[m][3], smem_addr(as + row * 64 + swz(row, s * 32 + a_col)));
                        if constexpr (GATE) asc[m] = *(const uint32_t*) (bs + S::b_bytes + (base + sfa_row) * 16 + u * 8 + 4 * s);
                        else asc[m] = *(const uint32_t*) (as + kACodeBytes + (q0 + sfa_row) * 8 + 4 * s);
                    }
#pragma unroll
                    for (int b = 0; b < S::branches; ++b)
#pragma unroll
                        for (int n = 0; n < S::nt; ++n) {
                            const uint8_t* p = bs + (b * S::features + warp_n * S::warp_feat + n * 8 + group) * kStepBytes + hh * 36;
                            const unsigned w0 = *(const uint32_t*) (p + 4 + 4 * tig);
                            const unsigned w1 = *(const uint32_t*) (p + 20 + 4 * tig);
                            // scale bytes: bit 7 ignored, 0x7F (NaN in hardware) as 0
                            const unsigned v = *(const uint32_t*) p & 0x7f7f7f7fu;
                            const unsigned sb = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
#pragma unroll
                            for (int m = 0; m < S::mt; ++m)
                                if (col_begin + m * 16 < columns) mma_fp4(acc[m][b][n], af[m], w0, w1, asc[m], sb);
                        }
                }
            }
#if BASALT_CUDA_CC >= 900
            fence_reads();
            __syncwarp();
            if (lane == 0) mbar_arrive(empty + stage);
#else
            __syncwarp();
            if (lane == 0) {
                __threadfence_block();
                atomicAdd(empty + stage, 1);
            }
#endif
        }
        if (col_begin >= columns) continue;
        if constexpr (GATE) {
            const float4 tail = *(const float4*) (a.blob[j] + a.tail_off);
#pragma unroll
            for (int m = 0; m < S::mt; ++m)
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int col = col_begin + m * 16 + group + 8 * p;
                    if (col >= columns) continue;
                    const int64_t row = row0 + first + col;
                    const float g = a.gs[a.ids[row]];
                    uint16_t* out = a.h + row * a.ld + rb * S::features + warp_n * S::warp_feat + 2 * tig;
#pragma unroll
                    for (int n = 0; n < S::nt; ++n) {
                        const float v0 = swiglu_tail(__fmul_rn(acc[m][0][n][2 * p], g), __fmul_rn(acc[m][1][n][2 * p], g), tail);
                        const float v1 = swiglu_tail(__fmul_rn(acc[m][0][n][2 * p + 1], g), __fmul_rn(acc[m][1][n][2 * p + 1], g), tail);
                        const __nv_bfloat162 bf2 = __floats2bfloat162_rn(v0, v1);
                        *reinterpret_cast<uint32_t*>(out + 8 * n) = *reinterpret_cast<const uint32_t*>(&bf2);
                    }
                }
        } else {
            // one warp stages 16 tokens at a time and stores whole 16-byte runs of each output row
            float* tile = reinterpret_cast<float*>(smem + kStages * S::stage) + cw * 16 * S::epi_stride;
            const int64_t tile0 = (int64_t) a.tile_off[j] + S::bt * tp;
#pragma unroll
            for (int m = 0; m < S::mt; ++m) {
                const int base = col_begin + m * 16;
                if (base >= columns) break;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int fc = group + 8 * p, col = base + fc;
                    const float g = col < columns ? a.gs[(tile0 + col / kTileTokens) * kTileTokens + col % kTileTokens] : 0.0f;
#pragma unroll
                    for (int n = 0; n < S::nt; ++n)
                        *reinterpret_cast<float2*>(tile + fc * S::epi_stride + n * 8 + 2 * tig) =
                            make_float2(acc[m][0][n][2 * p] * g, acc[m][0][n][2 * p + 1] * g);
                }
                __syncwarp();
#pragma unroll
                for (int idx = lane; idx < 16 * (S::warp_feat / 4); idx += 32) {
                    const int lc = idx / (S::warp_feat / 4), r4 = (idx % (S::warp_feat / 4)) * 4;
                    const int col = base + lc;
                    if (col >= columns) continue;
                    const int64_t row = row0 + first + col;
                    const int f = rb * S::features + warp_n * S::warp_feat + r4;
                    const float4 v = *reinterpret_cast<const float4*>(tile + lc * S::epi_stride + r4);
                    if (a.dm16) {
                        const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
                        *reinterpret_cast<uint2*>(a.dm16 + row * a.ld + f) =
                            make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
                    } else {
                        *reinterpret_cast<float4*>(a.dm + row * a.ld + f) = v;
                    }
                }
                __syncwarp();
            }
        }
    }
}

#if BASALT_CUDA_CC >= 900
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* q = nullptr;
        cudaDriverEntryPointQueryResult r{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r) != cudaSuccess ||
            r != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(q);
    }();
    return f;
}
#endif

// widths the TMA kernels take: whole stages, 16-byte weight rows
bool fits(int n_embd, int ff) { return n_embd % kStep == 0 && ff % kStep == 0 && ff % 64 == 0 && n_embd % 128 == 0; }

// One product of the batch: the weight matrix at blob + w_off of map_rows rows of k values
template <bool GATE> void launch(const Args& a, int map_rows, size_t w_off, int64_t total_rows, cudaStream_t s) {
    using S = Shape<GATE>;
    if (std::getenv("BASALT_MOE_TMA_TRACE") != nullptr)
        std::fprintf(stderr, "moe_fp4 ring: %s experts=%d rows=%d k=%d\n", GATE ? "gate" : "down", a.n, a.rows, a.k);
    static thread_local Maps maps;
#if BASALT_CUDA_CC >= 900
    const EncodeFn f = encode_fn();
    if (f == nullptr) {
        basalt::log::error("basalt", "prefill fp4: cuTensorMapEncodeTiled is unavailable");
        std::exit(1);
    }
    const uint64_t row_bytes = (uint64_t) a.k / 64 * 36;
    for (int j = 0; j < a.n; ++j) {
        const uint8_t* base = a.blob[j] + w_off;
        if (((uintptr_t) base & 15u) != 0) {
            basalt::log::error("basalt", "prefill fp4: an expert matrix is not 16-byte aligned");
            std::exit(1);
        }
        const cuuint64_t dim[2] = {row_bytes, (cuuint64_t) map_rows}, str[1] = {row_bytes};
        const cuuint32_t box[2] = {(cuuint32_t) kStepBytes, (cuuint32_t) S::features}, es[2] = {1, 1};
        if (f(reinterpret_cast<CUtensorMap*>(&maps.w[j]), CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t*>(base), dim, str, box, es,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
              GATE ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE,
              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
            basalt::log::error("basalt", "prefill fp4: expert tensor map failed");
            std::exit(1);
        }
    }
#else
    (void) map_rows;   // no tensor map on Ampere: the kernel reads the rows through a.w_off
#endif
    static std::atomic<int> sms[64];
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if (sms[dev].load(std::memory_order_acquire) == 0) {
        ck(cudaFuncSetAttribute(kernel<GATE>, cudaFuncAttributeMaxDynamicSharedMemorySize, S::smem), "smem");
        int c = 0;
        ck(cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, dev), "sm count");
        sms[dev].store(c, std::memory_order_release);
    }
    const int64_t tasks = max_blocks(total_rows, a.n) * (a.rows / S::features);
    const unsigned grid = (unsigned) std::min<int64_t>(tasks, sms[dev].load(std::memory_order_acquire));
    Args aa = a;
    aa.w_off = w_off;
    kernel<GATE><<<grid, S::threads, S::smem, s>>>(maps, aa);
    ck(cudaGetLastError(), "tma expert gemm");
}

}  // namespace tma

}  // namespace

bool tma_fits(int n_embd, int ff) {
    if (!tma::fits(n_embd, ff)) return false;
#if BASALT_CUDA_CC >= 900
    return true;
#else
    // Ampere: the ring now runs cp.async with shared-memory flags; opt-in while it is being verified
    static const bool on = [] {
        const char* e = std::getenv("BASALT_MOE_TMA");
        return e != nullptr && e[0] == '1';
    }();
    return on;
#endif
}

size_t a4_bytes(int64_t rows, int64_t cols, int experts) {
    return (size_t) ((rows + kTileTokens - 1) / kTileTokens + experts) * (size_t) ((cols + kKTile - 1) / kKTile) * kAStage;
}
size_t scale_count(int64_t rows, int experts) {
    return (size_t) ((rows + kTileTokens - 1) / kTileTokens + experts) * kTileTokens;
}

void plan(const int32_t* bounds, int n, int32_t* tile_off, void* stream) {
    plan_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(bounds, n, tile_off);
    ck(cudaGetLastError(), "plan");
}

void plan_blocks(const int32_t* bounds, int n, int32_t* tile_off, int32_t* blk_off, void* stream, int32_t* blk_gate) {
    if (n <= 0 || n > 1024) { basalt::log::error("basalt", "prefill fp4: %d experts to plan", n); std::exit(1); }
#if BASALT_CUDA_CC >= 900
    plan_blocks_kernel<<<1, (n + 31) / 32 * 32, 0, (cudaStream_t) stream>>>(bounds, n, tile_off, blk_off, blk_gate, tma::kGateTiles);
#else
    (void) tile_off; (void) blk_off;
    plan_blocks_kernel<<<1, (n + 31) / 32 * 32, 0, (cudaStream_t) stream>>>(bounds, n, tile_off, blk_off, blk_gate, 3);
#endif
    ck(cudaGetLastError(), "plan blocks");
}

void rebase(const int32_t* bounds, int n, int32_t* out, void* stream) {
    rebase_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(bounds, n, out);
    ck(cudaGetLastError(), "rebase");
}

void quantize(const float* x, const int32_t* ids, const int32_t* bounds, const int32_t* tile_off, int n, void* a4,
              float* gs, int64_t cols, int64_t ld, int64_t rows, void* stream, bool two) {
    if (rows <= 0) return;
    const unsigned grid = (unsigned) ((rows + 7) / 8);
    const cudaStream_t s = (cudaStream_t) stream;
    if (two) {
        if (cols == 1152) quantize_kernel<3, false, true><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
        else if (cols == 704) quantize_kernel<2, false, true><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
        else { basalt::log::error("basalt", "prefill fp4: %lld columns (two terms)", (long long) cols); std::exit(1); }
    } else if (cols == 2560) quantize_kernel<5, false><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else if (cols == 2048) quantize_kernel<4, false><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else if (cols == 512) quantize_kernel<1, false><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else if (cols == 640) quantize_kernel<2, false><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else if (cols == 5120) quantize_kernel<10, false><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else if (cols == 17408) quantize_kernel<34, false><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else { basalt::log::error("basalt", "prefill fp4: %lld columns", (long long) cols); std::exit(1); }
    ck(cudaGetLastError(), "quantize");
}

void quantize_f16(const uint16_t* x, const int32_t* bounds, const int32_t* tile_off, int n, void* a4,
                  float* gs, int64_t cols, int64_t ld, int64_t rows, void* stream) {
    if (rows <= 0) return;
    const unsigned grid = (unsigned) ((rows + 7) / 8);
    const cudaStream_t s = (cudaStream_t) stream;
    if (cols == 1152) quantize_f16_kernel<3><<<grid, 256, 0, s>>>(x, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else if (cols == 512) quantize_f16_kernel<1><<<grid, 256, 0, s>>>(x, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else { basalt::log::error("basalt", "prefill fp4: %lld fp16 columns", (long long) cols); std::exit(1); }
    ck(cudaGetLastError(), "quantize_f16");
}

void quantize_tokens_f16(const uint16_t* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream) {
    if (tokens <= 0) return;
    const unsigned grid = (unsigned) ((tokens + 7) / 8);
    const cudaStream_t s = (cudaStream_t) stream;
    if (cols == 2560) quantize_kernel<5, true, false, uint16_t><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
    else if (cols == 2048) quantize_kernel<4, true, false, uint16_t><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
    else { basalt::log::error("basalt", "prefill fp4: %lld FP16 token columns", (long long) cols); std::exit(1); }
    ck(cudaGetLastError(), "quantize tokens f16");
}

size_t token_bytes(int64_t tokens, int64_t cols) { return (size_t) tokens * (size_t) (cols / 2 + cols / 16); }

void quantize_tokens(const float* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream,
                     bool two) {
    if (tokens <= 0) return;
    const unsigned grid = (unsigned) ((tokens + 7) / 8);
    const cudaStream_t s = (cudaStream_t) stream;
    if (two) {
        if (cols == 2304) quantize_kernel<5, true, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
        else if (cols == 2048) quantize_kernel<4, true, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
        else if (cols == 2816) quantize_kernel<6, true, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
        else { basalt::log::error("basalt", "prefill fp4: %lld token columns (two terms)", (long long) cols); std::exit(1); }
    } else if (cols == 2560) quantize_kernel<5, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
    else if (cols == 2048) quantize_kernel<4, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
    else if (cols == 512) quantize_kernel<1, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
    else if (cols == 640) quantize_kernel<2, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
    else { basalt::log::error("basalt", "prefill fp4: %lld columns", (long long) cols); std::exit(1); }
    ck(cudaGetLastError(), "quantize tokens");
}

void gather_tails(const Product& p, size_t tail_off, float* dst, void* stream) {
    GemmArgs a{};
    for (int j = 0; j < p.n; ++j) a.blob[j] = p.blob[j];
    tails_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(a, tail_off, p.n, dst);
    ck(cudaGetLastError(), "tails");
}

// the shared-memory opt-in is per device and per kernel (a layer split runs these on several, from different threads)
template <bool GATHER, bool SWIGLU, bool FLAT = false, bool TWO = false> void launch(const GemmArgs& a, dim3 grid, cudaStream_t s) {
    static std::atomic<bool> configured[64];
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if (!configured[dev].load(std::memory_order_acquire)) {
        ck(cudaFuncSetAttribute(gemm_kernel<GATHER, SWIGLU, FLAT, TWO>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                smem_bytes<TWO ? 2 : 1>()), "smem");
        configured[dev].store(true, std::memory_order_release);
    }
    gemm_kernel<GATHER, SWIGLU, FLAT, TWO><<<grid, kThreads, smem_bytes<TWO ? 2 : 1>(), s>>>(a);
    ck(cudaGetLastError(), "gemm");
}
template <bool GATHER, bool SWIGLU> void launch256(const GemmArgs& a, dim3 grid, cudaStream_t s) {
    static std::atomic<bool> configured[64];
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if (!configured[dev].load(std::memory_order_acquire)) {
        ck(cudaFuncSetAttribute(gemm_kernel_256<GATHER, SWIGLU>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem256), "smem");
        configured[dev].store(true, std::memory_order_release);
    }
    gemm_kernel_256<GATHER, SWIGLU><<<grid, kThreads, kSmem256, s>>>(a);
    ck(cudaGetLastError(), "gemm256");
}

void run(const Product& p, void* stream) {
    if (p.base || p.blobs) {   // a layer's experts in one launch
        if (p.n <= 0 || p.blocks <= 0) return;
        if ((p.ids != nullptr) != p.swiglu || !p.blk_off) {
            basalt::log::error("basalt", "prefill fp4: a layer's experts need blk_off and token rows with the gate");
            std::exit(1);
        }
        const bool wide = p.two && p.w_rows % kRows256 == 0;
        if (p.w_cols % 64 || (!wide && (p.w_cols / 64 * 36) % 8)) {
            basalt::log::error("basalt", "prefill fp4: %lld weight columns (whole 64-value blocks; the 128-row tiles take 8-byte rows)",
                               (long long) p.w_cols);
            std::exit(1);
        }
        GemmArgs a{};
        a.w_off = p.w_off; a.w_cols = (int) p.w_cols; a.half = (int) (p.w_rows / 2); a.a4 = (const uint8_t*) p.a4;
        a.gs = p.gs; a.bounds = p.bounds; a.tile_off = p.tile_off; a.ids = p.ids; a.dst = p.dst; a.dst_f16 = p.dst_f16; a.ld_dst = p.ld_dst;
        a.tail_off = p.tail_off;
        a.a4s = p.ids ? (const uint8_t*) p.a4 + (size_t) p.tokens * (size_t) ((p.two ? 2 : 1) * p.w_cols / 2) : nullptr;
        a.base = p.base; a.stride = p.stride; a.blobs = p.blobs; a.blk_off = p.blk_off; a.n = p.n; a.dst_ids = p.dst_ids;
        a.cg = p.gate_softcap; a.cu = p.up_softcap; a.gelu = p.gelu;
        const dim3 grid((unsigned) (p.w_rows / kRowsPerBlock), (unsigned) p.blocks, 1);
        if (p.two) {
            if (wide) {
                const dim3 grid256((unsigned) (p.w_rows / kRows256), (unsigned) p.blocks, 1);
                if (p.swiglu) launch256<true, true>(a, grid256, (cudaStream_t) stream);
                else launch256<false, false>(a, grid256, (cudaStream_t) stream);
            } else {
                if (p.swiglu) launch<true, true, true, true>(a, grid, (cudaStream_t) stream);
                else launch<false, false, true, true>(a, grid, (cudaStream_t) stream);
            }
        } else if (p.swiglu) launch<true, true, true>(a, grid, (cudaStream_t) stream);
        else launch<false, false, true>(a, grid, (cudaStream_t) stream);
        return;
    }
    if (p.n <= 0 || p.max_rows <= 0) return;
    if ((p.ids != nullptr) != p.swiglu || p.gelu || p.w_cols % kKTile) {
        basalt::log::error("basalt", "prefill fp4: token rows go with the SwiGLU output only (whole k-tiles, no GELU)");
        std::exit(1);
    }
    GemmArgs a{};
    for (int j = 0; j < p.n; ++j) a.blob[j] = p.blob[j];
    a.w_off = p.w_off; a.w_cols = (int) p.w_cols; a.half = (int) (p.w_rows / 2); a.a4 = (const uint8_t*) p.a4;
    a.gs = p.gs; a.bounds = p.bounds; a.tile_off = p.tile_off; a.ids = p.ids; a.dst = p.dst; a.ld_dst = p.ld_dst;
    a.tail_off = p.tail_off;
    a.a4s = p.ids ? (const uint8_t*) p.a4 + (size_t) p.tokens * (size_t) (p.w_cols / 2) : nullptr;
    const int block_rows = kBlockTiles * kTileTokens;
    const dim3 grid((unsigned) (p.w_rows / kRowsPerBlock), (unsigned) ((p.max_rows + block_rows - 1) / block_rows),
                    (unsigned) p.n);
    if (p.swiglu) launch<true, true>(a, grid, (cudaStream_t) stream);
    else launch<false, false>(a, grid, (cudaStream_t) stream);
}

int run_length(const Group& g, int i0, int64_t row_cap) {
    int n = 1;
    int64_t rows = g.bounds_host[i0 + 1] - g.bounds_host[i0];
    while (i0 + n < g.n && rows + (g.bounds_host[i0 + n + 1] - g.bounds_host[i0 + n]) <= row_cap) {
        rows += g.bounds_host[i0 + n + 1] - g.bounds_host[i0 + n];
        ++n;
    }
    return n;
}

void run_experts(const Group& g, int i0, int n, void* stream) {
    const int kN = g.n_embd, kFF = g.ff;
    if (kN <= 0 || kFF <= 0) { basalt::log::error("basalt", "prefill fp4: the group names no expert widths"); std::exit(1); }
    const int32_t* bh = g.bounds_host + i0;
    const int64_t r0 = bh[0], nr = bh[n] - r0;
    int64_t maxr = 0;
    for (int i = 0; i < n; ++i) maxr = std::max<int64_t>(maxr, bh[i + 1] - bh[i]);
    Product gu;   // gate/up from the token planes, straight to this run's H rows
    for (int i = 0; i < n; ++i) gu.blob[i] = g.blob[i0 + i];
    gu.w_off = 0; gu.w_rows = 2 * kFF; gu.w_cols = kN; gu.n = n;
    gu.a4 = g.a4x; gu.gs = g.gsx; gu.ids = g.ids; gu.tokens = g.tokens; gu.bounds = g.bounds_dev + i0;
    gu.swiglu = true; gu.tail_off = g.tail_off;
    gu.dst = g.h - r0 * kFF; gu.ld_dst = kFF; gu.max_rows = maxr;
    run(gu, stream);
    rebase(g.bounds_dev + i0, n, g.rel, stream);   // this run's own row bounds
    plan(g.rel, n, g.toh, stream);
    quantize(g.h, nullptr, g.rel, g.toh, n, g.a4h, g.gsh, kFF, kFF, nr, stream);
    Product dn;
    for (int i = 0; i < n; ++i) dn.blob[i] = gu.blob[i];
    dn.w_off = g.down_off; dn.w_rows = kN; dn.w_cols = kFF; dn.n = n;
    dn.a4 = g.a4h; dn.gs = g.gsh; dn.bounds = g.rel; dn.tile_off = g.toh;
    dn.dst = g.dm + r0 * kN; dn.ld_dst = kN; dn.max_rows = maxr;
    run(dn, stream);
}

int run_group(const Group& g, int64_t row_cap, void* stream) {
    int runs = 0;
    for (int i0 = 0; i0 < g.n;) {
        const int n = run_length(g, i0, row_cap);
        run_experts(g, i0, n, stream);
        i0 += n;
        ++runs;
    }
    return runs;
}

void run_batch(const Batch& b, void* stream) {
    if (b.n <= 0 || b.total_rows <= 0) return;
    if (b.n > kMaxBatch) {
        basalt::log::error("basalt", "prefill fp4: batch of %d experts exceeds %d", b.n, kMaxBatch);
        std::exit(1);
    }
    const int kN = b.n_embd, kFF = b.ff;
    if (kN <= 0 || kFF <= 0) { basalt::log::error("basalt", "prefill fp4: the batch names no expert widths"); std::exit(1); }
    const cudaStream_t s = (cudaStream_t) stream;
    const int64_t blocks = max_blocks(b.total_rows, b.n);
    const unsigned qblocks = (unsigned) std::min<int64_t>(1024, (b.total_rows + 7) / 8);

    const bool fits_tma = tma_fits(kN, kFF);
    if (const char* tr = std::getenv("BASALT_TRACE_MOE_ROUTE"); tr != nullptr && tr[0] == '1')
        fprintf(stderr, "[FP4-BATCH] TMA=%d kN=%d kFF=%d experts=%d rows=%lld BASALT_MOE_TMA=%s\n",
                (int) fits_tma, kN, kFF, b.n, (long long) b.total_rows,
                std::getenv("BASALT_MOE_TMA") ? std::getenv("BASALT_MOE_TMA") : "-");
    if (fits_tma) {
        tma::Args a{};
        for (int j = 0; j < b.n; ++j) a.blob[j] = b.blob[j];
        a.n = b.n; a.bounds = b.bounds; a.tile_off = b.tile_off; a.blk_off = b.blk_off; a.blk_gate = b.blk_gate; a.ids = b.ids;
        a.rows = kFF; a.half = kFF; a.k = kN;
        a.a4 = (const uint8_t*) b.a4x;
        a.a4s = (const uint8_t*) b.a4x + (size_t) b.tokens * (size_t) (kN / 2);
        a.gs = b.gsx; a.h = b.h_bf16; a.ld = kFF; a.tail_off = b.tail_off;
        tma::launch<true>(a, 2 * kFF, 0, b.total_rows, s);
        if (kFF == 512) quantize_bf16_kernel<512><<<qblocks, 256, 0, s>>>(b.h_bf16, b.bounds, b.tile_off, b.n, (uint8_t*) b.a4h, b.gsh);
        else quantize_bf16_kernel<640><<<qblocks, 256, 0, s>>>(b.h_bf16, b.bounds, b.tile_off, b.n, (uint8_t*) b.a4h, b.gsh);
        ck(cudaGetLastError(), "quantize_bf16");
        a.rows = kN; a.half = 0; a.k = kFF;
        a.a4 = (const uint8_t*) b.a4h; a.a4s = nullptr; a.gs = b.gsh; a.h = nullptr; a.dm = b.dm; a.ld = kN;
        a.dm16 = b.dm16;
        tma::launch<false>(a, kN, b.down_off, b.total_rows, s);
        return;
    }

    BatchGemmArgs gu{};
    for (int j = 0; j < b.n; ++j) gu.blob[j] = b.blob[j];
    gu.w_off = 0; gu.w_cols = kN; gu.half = kFF; gu.n = b.n;
    gu.a4 = (const uint8_t*) b.a4x;
    gu.a4s = (const uint8_t*) b.a4x + (size_t) b.tokens * (size_t) (kN / 2);
    gu.gs = b.gsx;
    gu.bounds = b.bounds; gu.tile_off = b.tile_off; gu.blk_off = b.blk_off;
    gu.ids = b.ids;
    gu.dst_bf16 = b.h_bf16; gu.ld_dst = kFF; gu.tail_off = b.tail_off;
    launch_batch<true, true>(gu, dim3((unsigned) (2 * kFF / kRowsPerBlock), (unsigned) blocks, 1), s);

    if (kFF == 512) quantize_bf16_kernel<512><<<qblocks, 256, 0, s>>>(b.h_bf16, b.bounds, b.tile_off, b.n, (uint8_t*) b.a4h, b.gsh);
    else quantize_bf16_kernel<640><<<qblocks, 256, 0, s>>>(b.h_bf16, b.bounds, b.tile_off, b.n, (uint8_t*) b.a4h, b.gsh);
    ck(cudaGetLastError(), "quantize_bf16");

    BatchGemmArgs dn{};
    for (int j = 0; j < b.n; ++j) dn.blob[j] = b.blob[j];
    dn.w_off = b.down_off; dn.w_cols = kFF; dn.half = kN / 2; dn.n = b.n;
    dn.a4 = (const uint8_t*) b.a4h; dn.gs = b.gsh;
    dn.bounds = b.bounds; dn.tile_off = b.tile_off; dn.blk_off = b.blk_off;
    dn.dst = b.dm; dn.ld_dst = kN;
    launch_batch<false, false>(dn, dim3((unsigned) (kN / kRowsPerBlock), (unsigned) blocks, 1), s);
}

void warm() {
    cudaFuncAttributes a;
    (void) cudaFuncGetAttributes(&a, rebase_kernel);
    (void) cudaGetLastError();
}

// ===================== Ampere FP16 backend (experiment) =====================
// BASALT_MOE_FP16_BACKEND=1 BASALT_MOE_FP16_LAYER=n: layer n's NVFP4 experts run as
// dequantized FP16 products through cuBLAS instead of the emulated FP4 MMA.
// BASALT_MOE_FP16_VERIFY=1 also prints the H-rounding scale difference against quantize().
namespace {

__device__ __forceinline__ float e2m1_val(unsigned c) { return ((c & 8u) ? -1.0f : 1.0f) * e2m1_mag(c); }

void ck_blas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        basalt::log::error("basalt", "prefill fp16: %s: cublas %d", what, (int) st);
        std::exit(1);
    }
}

// one expert's weight matrix [rows, cols] from the blob rows (36 B per 64 values: 4 E4M3 scales, 32 code bytes)
// vectorized: 32-bit scale/code loads, half2 scaling, two 16-byte stores (the same rounding as before)
__global__ void wdeq_kernel(const uint8_t* __restrict__ src, __half* __restrict__ dst, int rows, int cols) {
    const int bpr = cols / 16;
    const long b = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= (long) rows * bpr) return;
    const int r = (int) (b / bpr), bb = (int) (b % bpr);
    const uint8_t* grp = src + (size_t) r * ((size_t) (cols / 64) * 36) + (size_t) (bb / 4) * 36;
    const uint32_t sbits = *(const uint32_t*) grp;   // 4 aligned E4M3 scale bytes
    const __half2 sc2 = __half2half2(__float2half(__half2float(
        __nv_cvt_fp8_to_halfraw((uint8_t) (sbits >> (8 * (bb % 4))), __NV_E4M3))));
    const uint32_t* cw = (const uint32_t*) (grp + 4 + (size_t) (bb % 4) * 8);   // 8 code bytes, 4-aligned
    const uint32_t w0 = cw[0], w1 = cw[1];
    __half2 lo[4], hi[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint8_t b0 = (uint8_t) (j < 2 ? (w0 >> (16 * j)) : (w1 >> (16 * (j - 2))));
        const uint8_t b1 = (uint8_t) (j < 2 ? (w0 >> (16 * j + 8)) : (w1 >> (16 * (j - 2) + 8)));
        lo[j] = __hmul2(__halves2half2(__float2half(e2m1_val(b0 & 0xF)), __float2half(e2m1_val(b1 & 0xF))), sc2);
        hi[j] = __hmul2(__halves2half2(__float2half(e2m1_val(b0 >> 4)), __float2half(e2m1_val(b1 >> 4))), sc2);
    }
    uint4* o = (uint4*) (dst + (size_t) r * cols + (size_t) bb * 16);
    o[0] = *reinterpret_cast<uint4*>(lo);
    o[1] = *reinterpret_cast<uint4*>(hi);
}

// rows of the token planes: output row i is token ids[r0 + i]
__global__ void adeq_kernel(const uint8_t* __restrict__ a4, const uint8_t* __restrict__ a4s,
                            const int32_t* __restrict__ ids, __half* __restrict__ dst,
                            int r0, int rows, int cols) {
    const int bpr = cols / 16;
    const long b = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= (long) rows * bpr) return;
    const int i = (int) (b / bpr), bb = (int) (b % bpr);
    const int tok = ids[r0 + i];
    const float sc = __half2float(__nv_cvt_fp8_to_halfraw(a4s[(size_t) tok * bpr + bb], __NV_E4M3));
    const uint8_t* c = a4 + (size_t) tok * (cols / 2) + (size_t) bb * 8;
    __half* o = dst + (size_t) i * cols + (size_t) bb * 16;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        o[k] = __float2half(e2m1_val(c[k] & 0xF) * sc);
        o[k + 8] = __float2half(e2m1_val(c[k] >> 4) * sc);
    }
}

// gate/up epilogue: H[row][c] = swiglu_tail(Cg g, Cu g, tail) for c in [0, ff)
__global__ void gu_epi_kernel(const float* __restrict__ c, const float* __restrict__ gs,
                             const int32_t* __restrict__ ids, const float4* __restrict__ tailp,
                             float* __restrict__ h, int r0, int base, int rows, int ff) {
    const int t = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows || col >= ff) return;
    const float g = gs[ids[r0 + t]];
    const float4 s = *tailp;
    const float* row = c + (size_t) t * 2 * ff;
    h[(size_t) (r0 + t - base) * ff + col] = swiglu_tail(__fmul_rn(row[col], g), __fmul_rn(row[ff + col], g), s);
}

// the FP4 rounding of H as quantize() does it, kept as fp16 (code x block scale) plus the token scale
__global__ void h_round_kernel(const float* __restrict__ h, __half* __restrict__ a2,
                               float* __restrict__ gsh, int r0, int rows, int ff) {
    const int r = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= rows || lane >= ff / 16) return;
    const float* xr = h + (size_t) (r0 + r) * ff + lane * 16;
    float xv[16], bm = 0, amax = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) { xv[i] = xr[i]; bm = fmaxf(bm, fabsf(xv[i])); }
    amax = bm;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float g = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gsh[r0 + r] = g;
    const float inv_g = amax > 0.0f ? 1.0f / g : 0.0f;
    const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(bm * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
    const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
    const float inv = sd > 0.0f ? 1.0f / (sd * g) : 0.0f;
    uint32_t w[2];
    e2m1_block(xv, inv, w);
    __half* o = a2 + (size_t) r * ff + lane * 16;
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = __float2half(e2m1_val((w[i / 8] >> (4 * (i % 8))) & 0xF) * sd);
}

__global__ void cmp_max_kernel(const float* __restrict__ a, const float* __restrict__ b, int n, float* __restrict__ out) {
    float m = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        m = fmaxf(m, fabsf(a[i] - b[i]));
    if (m > 0) atomicMax((int*) out, __float_as_int(m));
}

__global__ void dn_epi_kernel(const float* __restrict__ c, const float* __restrict__ gsh,
                             float* __restrict__ dm, int r0, int g0, int rows, int cols, int64_t ld) {
    const int t = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows || col >= cols) return;
    dm[(size_t) (r0 + t) * ld + col] = c[(size_t) t * cols + col] * gsh[g0 + t];
}

}  // namespace

bool fp16_backend_wanted(int64_t layer) {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_MOE_FP16_BACKEND");
        return e != nullptr && e[0] == '1';
    }();
    static const int target = [] {
        const char* e = std::getenv("BASALT_MOE_FP16_LAYER");
        return e != nullptr ? atoi(e) : -1;
    }();
    return on && (target < 0 || (int64_t) target == layer);
}

void run_fp16(const Group& g, int64_t row_cap, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    const int kN = g.n_embd, kFF = g.ff, n = g.n;
    if (kN <= 0 || kFF <= 0 || n <= 0) return;
    int64_t maxr = 0;
    for (int j = 0; j < n; ++j) maxr = std::max<int64_t>(maxr, g.bounds_host[j + 1] - g.bounds_host[j]);
    if (maxr <= 0) return;
    static int cur_n = 0;
    static int64_t cur_m = 0, cur_rows = 0;
    static __half *dWgu = nullptr, *dWd = nullptr, *dA = nullptr, *dA2 = nullptr;
    static float *dC = nullptr, *dD = nullptr, *dGs = nullptr;
    if (cur_n != kN || cur_m < maxr || cur_rows < g.bounds_host[n]) {
        if (dWgu != nullptr) {
            cudaFree(dWgu); cudaFree(dWd); cudaFree(dA); cudaFree(dA2); cudaFree(dC); cudaFree(dD); cudaFree(dGs);
        }
        cur_n = kN; cur_m = maxr; cur_rows = g.bounds_host[n];
        ck(cudaMalloc(&dWgu, (size_t) 2 * kFF * kN * 2), "fp16 wgu");
        ck(cudaMalloc(&dWd, (size_t) kN * kFF * 2), "fp16 wd");
        ck(cudaMalloc(&dA, (size_t) maxr * kN * 2), "fp16 a");
        ck(cudaMalloc(&dA2, (size_t) maxr * kFF * 2), "fp16 a2");
        ck(cudaMalloc(&dC, (size_t) maxr * 2 * kFF * 4), "fp16 c");
        ck(cudaMalloc(&dD, (size_t) maxr * kN * 4), "fp16 d");
        ck(cudaMalloc(&dGs, (size_t) cur_rows * 4), "fp16 gs");
    }
    static cublasHandle_t bh = nullptr;
    if (bh == nullptr) {
        cublasStatus_t st = cublasCreate(&bh);
        if (st != CUBLAS_STATUS_SUCCESS) { basalt::log::error("basalt", "fp16 backend: cublasCreate %d", (int) st); std::exit(1); }
        cublasSetMathMode(bh, CUBLAS_DEFAULT_MATH);
    }
    cublasSetStream(bh, s);
    const float one = 1.f, zero = 0.f;
    const bool verify = [] {
        const char* e = std::getenv("BASALT_MOE_FP16_VERIFY");
        return e != nullptr && e[0] == '1';
    }();
    for (int i0 = 0; i0 < n;) {
        const int rn = run_length(g, i0, row_cap);
        const int base = g.bounds_host[i0];
        for (int j = i0; j < i0 + rn; ++j) {
            const int32_t r0 = g.bounds_host[j], rows = g.bounds_host[j + 1] - r0;
            if (rows <= 0) continue;
            const uint8_t* blob = g.blob[j];
            const long nbw = (long) 2 * kFF * kN / 16;
            wdeq_kernel<<<(int) ((nbw + 255) / 256), 256, 0, s>>>(blob, dWgu, 2 * kFF, kN);
            const long nba = (long) rows * (kN / 16);
            adeq_kernel<<<(int) ((nba + 255) / 256), 256, 0, s>>>(
                (const uint8_t*) g.a4x, (const uint8_t*) g.a4x + (size_t) g.tokens * (kN / 2),
                g.ids, dA, r0, rows, kN);
            ck_blas(cublasGemmEx(bh, CUBLAS_OP_T, CUBLAS_OP_N, 2 * kFF, rows, kN, &one,
                                dWgu, CUDA_R_16F, kN, dA, CUDA_R_16F, kN, &zero,
                                dC, CUDA_R_32F, 2 * kFF, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "fp16 gu");
            gu_epi_kernel<<<dim3((kFF + 255) / 256, rows), 256, 0, s>>>(
                dC, g.gsx, g.ids, (const float4*) (blob + g.tail_off), g.h, r0, base, rows, kFF);
            h_round_kernel<<<(rows + 7) / 8, 256, 0, s>>>(g.h, dA2, dGs, r0 - base, rows, kFF);
            const long nbd = (long) kN * kFF / 16;
            wdeq_kernel<<<(int) ((nbd + 255) / 256), 256, 0, s>>>(blob + g.down_off, dWd, kN, kFF);
            ck_blas(cublasGemmEx(bh, CUBLAS_OP_T, CUBLAS_OP_N, kN, rows, kFF, &one,
                                dWd, CUDA_R_16F, kFF, dA2, CUDA_R_16F, kFF, &zero,
                                dD, CUDA_R_32F, kN, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "fp16 dn");
            dn_epi_kernel<<<dim3((kN + 255) / 256, rows), 256, 0, s>>>(
                dD, dGs, g.dm, r0, r0 - base, rows, kN, kN);
        }
        if (verify) {
            // the official quantize of the same H rows of this run, its gsh against ours
            const int64_t rows_run = g.bounds_host[i0 + rn] - base;
            static float* dGsh_ref = nullptr;
            static void* dA4h_ref = nullptr;
            static int32_t* dRel = nullptr;
            static int32_t* dToh = nullptr;
            static float* dMax = nullptr;
            if (dGsh_ref == nullptr) {
                const int64_t rows_total = g.bounds_host[n] - g.bounds_host[0];
                const size_t a4h_bytes = (size_t) ((rows_total + 63) / 64 + n) * (size_t) (kFF / 128) * kAStage;
                ck(cudaMalloc(&dGsh_ref, (size_t) (rows_total + 64 * (n + 1)) * 4), "verify gsh");
                ck(cudaMalloc(&dA4h_ref, a4h_bytes), "verify a4h");
                ck(cudaMalloc(&dRel, 1025 * 4), "verify rel");
                ck(cudaMalloc(&dToh, 1025 * 4), "verify toh");
                ck(cudaMalloc(&dMax, 4), "verify max");
            }
            rebase(g.bounds_dev + i0, rn, dRel, s);
            plan(dRel, rn, dToh, s);
            quantize(g.h, nullptr, dRel, dToh, rn, dA4h_ref, dGsh_ref, kFF, kFF, (int) rows_run, s);
            ck(cudaStreamSynchronize(s), "verify sync");
            ck(cudaMemsetAsync(dMax, 0, 4, s), "verify memset");
            cmp_max_kernel<<<8, 256, 0, s>>>(dGsh_ref, dGs, (int) rows_run, dMax);
            float md = 0;
            ck(cudaMemcpyAsync(&md, dMax, 4, cudaMemcpyDeviceToHost, s), "verify read");
            ck(cudaStreamSynchronize(s), "verify read sync");
            fprintf(stderr, "[FP16-VERIFY] run %d experts %d rows %lld max |gsh - quantize.gsh| = %.3e\n",
                    i0, rn, (long long) rows_run, md);
        }
        i0 += rn;
    }
}


// The fused batch path's variant: H is BF16 and the rows are absolute (Batch's layout).
namespace {

__global__ void gu_epi_bf16_kernel(const float* __restrict__ c, const float* __restrict__ gs,
                                  const int32_t* __restrict__ ids, const float4* __restrict__ tailp,
                                  uint16_t* __restrict__ h, int r0, int rows, int ff) {
    const int t = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows || col >= ff) return;
    const float g = gs[ids[r0 + t]];
    const float4 s = *tailp;
    const float* row = c + (size_t) t * 2 * ff;
    const float v = swiglu_tail(__fmul_rn(row[col], g), __fmul_rn(row[ff + col], g), s);
    h[(size_t) (r0 + t) * ff + col] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

__global__ void h_round_bf16_kernel(const uint16_t* __restrict__ h, __half* __restrict__ a2,
                                    float* __restrict__ gsh, int r0, int rows, int ff) {
    const int r = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= rows || lane >= ff / 16) return;
    const uint16_t* xr = h + (size_t) (r0 + r) * ff + lane * 16;
    float xv[16], bm = 0, amax = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) { xv[i] = __bfloat162float(__ushort_as_bfloat16(xr[i])); bm = fmaxf(bm, fabsf(xv[i])); }
    amax = bm;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float g = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gsh[r0 + r] = g;
    const float inv_g = amax > 0.0f ? 1.0f / g : 0.0f;
    const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(bm * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
    const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
    const float inv = sd > 0.0f ? 1.0f / (sd * g) : 0.0f;
    uint32_t w[2];
    e2m1_block(xv, inv, w);
    __half* o = a2 + (size_t) r * ff + lane * 16;
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = __float2half(e2m1_val((w[i / 8] >> (4 * (i % 8))) & 0xF) * sd);
}

}  // namespace

void run_batch_fp16(const Batch& b, int64_t layer, void* stream) {
    if (grouped_gemm_wanted(layer) && run_batch_fp16_grouped(b, stream)) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const int kN = b.n_embd, kFF = b.ff, n = b.n;
    if (kN <= 0 || kFF <= 0 || n <= 0) return;
    static int32_t* bh = nullptr;
    static int bh_cap = 0;
    static cudaEvent_t ev_bounds = nullptr;
    if (bh_cap < n + 1) {
        if (bh != nullptr) cudaFreeHost(bh);
        ck(cudaMallocHost(&bh, (size_t) (n + 1) * 4), "fp16b bounds");
        bh_cap = n + 1;
    }
    if (ev_bounds == nullptr) ck(cudaEventCreateWithFlags(&ev_bounds, cudaEventDisableTiming), "fp16b event");
    ck(cudaMemcpyAsync(bh, b.bounds, (size_t) (n + 1) * 4, cudaMemcpyDeviceToHost, s), "fp16b bounds copy");
    ck(cudaEventRecord(ev_bounds, s), "fp16b bounds event");
    ck(cudaEventSynchronize(ev_bounds), "fp16b bounds wait");
    int64_t maxr = 0;
    for (int j = 0; j < n; ++j) maxr = std::max<int64_t>(maxr, bh[j + 1] - bh[j]);
    if (maxr <= 0) return;
    static int cur_nb = 0;
    static int64_t cur_mb = 0;
    static __half *dWgu = nullptr, *dWd = nullptr, *dAb = nullptr, *dA2b = nullptr;
    static float *dCb = nullptr, *dDb = nullptr, *dGsb = nullptr;
    if (cur_nb != kN || cur_mb < maxr) {
        if (dWgu != nullptr) {
            cudaFree(dWgu); cudaFree(dWd); cudaFree(dAb); cudaFree(dA2b); cudaFree(dCb); cudaFree(dDb); cudaFree(dGsb);
        }
        cur_nb = kN; cur_mb = maxr;
        ck(cudaMalloc(&dWgu, (size_t) 2 * kFF * kN * 2), "fp16b wgu");
        ck(cudaMalloc(&dWd, (size_t) kN * kFF * 2), "fp16b wd");
        ck(cudaMalloc(&dAb, (size_t) maxr * kN * 2), "fp16b a");
        ck(cudaMalloc(&dA2b, (size_t) maxr * kFF * 2), "fp16b a2");
        ck(cudaMalloc(&dCb, (size_t) maxr * 2 * kFF * 4), "fp16b c");
        ck(cudaMalloc(&dDb, (size_t) maxr * kN * 4), "fp16b d");
        ck(cudaMalloc(&dGsb, (size_t) b.total_rows * 4), "fp16b gs");
    }
    static cublasHandle_t bh2 = nullptr;
    if (bh2 == nullptr) {
        cublasStatus_t st = cublasCreate(&bh2);
        if (st != CUBLAS_STATUS_SUCCESS) { basalt::log::error("basalt", "fp16 backend: cublasCreate %d", (int) st); std::exit(1); }
        cublasSetMathMode(bh2, CUBLAS_DEFAULT_MATH);
    }
    cublasSetStream(bh2, s);
    const float one = 1.f, zero = 0.f;
    for (int j = 0; j < n; ++j) {
        const int32_t r0 = bh[j], rows = bh[j + 1] - r0;
        if (rows <= 0) continue;
        const uint8_t* blob = b.blob[j];
        const long nbw = (long) 2 * kFF * kN / 16;
        wdeq_kernel<<<(int) ((nbw + 255) / 256), 256, 0, s>>>(blob, dWgu, 2 * kFF, kN);
        const long nba = (long) rows * (kN / 16);
        adeq_kernel<<<(int) ((nba + 255) / 256), 256, 0, s>>>(
            (const uint8_t*) b.a4x, (const uint8_t*) b.a4x + (size_t) b.tokens * (kN / 2),
            b.ids, dAb, r0, rows, kN);
        ck_blas(cublasGemmEx(bh2, CUBLAS_OP_T, CUBLAS_OP_N, 2 * kFF, rows, kN, &one,
                            dWgu, CUDA_R_16F, kN, dAb, CUDA_R_16F, kN, &zero,
                            dCb, CUDA_R_32F, 2 * kFF, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "fp16b gu");
        gu_epi_bf16_kernel<<<dim3((kFF + 255) / 256, rows), 256, 0, s>>>(
            dCb, b.gsx, b.ids, (const float4*) (blob + b.tail_off), b.h_bf16, r0, rows, kFF);
        h_round_bf16_kernel<<<(rows + 7) / 8, 256, 0, s>>>(b.h_bf16, dA2b, dGsb, r0, rows, kFF);
        const long nbd = (long) kN * kFF / 16;
        wdeq_kernel<<<(int) ((nbd + 255) / 256), 256, 0, s>>>(blob + b.down_off, dWd, kN, kFF);
        ck_blas(cublasGemmEx(bh2, CUBLAS_OP_T, CUBLAS_OP_N, kN, rows, kFF, &one,
                            dWd, CUDA_R_16F, kFF, dA2b, CUDA_R_16F, kFF, &zero,
                            dDb, CUDA_R_32F, kN, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "fp16b dn");
        dn_epi_kernel<<<dim3((kN + 255) / 256, rows), 256, 0, s>>>(
            dDb, dGsb, b.dm, r0, r0, rows, kN, kN);
    }
}


// ===================== grouped gate/up for the fused batch path (experiment) =====================
// BASALT_MOE_GROUPED_GEMM=1 BASALT_MOE_GROUP_SIZE=G BASALT_MOE_GROUPED_LAYER=n: the gate/up GEMMs
// of up to G experts go out as one cublasGemmGroupedBatchedEx call (singleton groups, no padding);
// the down product stays per expert. Returns false (nothing computed) when its scratch does not fit.
bool grouped_gemm_wanted(int64_t layer) {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_MOE_GROUPED_GEMM");
        return e != nullptr && e[0] == '1';
    }();
    static const int target = [] {
        const char* e = std::getenv("BASALT_MOE_GROUPED_LAYER");
        return e != nullptr ? atoi(e) : -1;
    }();
    return on && (target < 0 || (int64_t) target == layer);
}

int grouped_gemm_size() {
    static const int v = [] {
        const char* e = std::getenv("BASALT_MOE_GROUP_SIZE");
        const int n = e != nullptr ? atoi(e) : 16;
        return n < 2 ? 16 : n;
    }();
    return v;
}

bool run_batch_fp16_grouped(const Batch& b, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    const int kN = b.n_embd, kFF = b.ff, n = b.n;
    const int G = grouped_gemm_size();
    std::vector<int32_t> bh((size_t) n + 1);
    if (cudaMemcpyAsync(bh.data(), b.bounds, (size_t) (n + 1) * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess) {
        basalt::log::error("basalt", "prefill fp16 grouped: reading the batch bounds failed");
        std::exit(1);
    }
    int64_t maxr = 0;
    for (int j = 0; j < n; ++j) maxr = std::max<int64_t>(maxr, bh[j + 1] - bh[j]);
    if (maxr <= 0) return true;
    static __half *gW = nullptr, *gWd = nullptr, *gA = nullptr, *gA2 = nullptr;
    static float *gC = nullptr, *gD = nullptr, *gGs = nullptr;
    static const void** dPa = nullptr;
    static const void** dPb = nullptr;
    static void** dPc = nullptr;
    static int64_t cap_rows = 0;
    static int cap_g = 0;
    if (cap_g < G || cap_rows < (int64_t) G * maxr) {
        if (gW != nullptr) {
            cudaFree(gW); cudaFree(gWd); cudaFree(gA); cudaFree(gA2); cudaFree(gC); cudaFree(gD); cudaFree(gGs);
            cudaFree((void*) dPa); cudaFree((void*) dPb); cudaFree(dPc);
            gW = nullptr; dPa = nullptr;
        }
        cap_g = G; cap_rows = (int64_t) G * maxr;
        if (cudaMalloc(&gW, (size_t) G * 2 * kFF * kN * 2) != cudaSuccess ||
            cudaMalloc(&gWd, (size_t) kN * kFF * 2) != cudaSuccess ||
            cudaMalloc(&gA, (size_t) cap_rows * kN * 2) != cudaSuccess ||
            cudaMalloc(&gA2, (size_t) maxr * kFF * 2) != cudaSuccess ||
            cudaMalloc(&gC, (size_t) cap_rows * 2 * kFF * 4) != cudaSuccess ||
            cudaMalloc(&gD, (size_t) maxr * kN * 4) != cudaSuccess ||
            cudaMalloc(&gGs, (size_t) b.total_rows * 4) != cudaSuccess ||
            cudaMalloc((void**) &dPa, (size_t) cap_g * 8) != cudaSuccess ||
            cudaMalloc((void**) &dPb, (size_t) cap_g * 8) != cudaSuccess ||
            cudaMalloc((void**) &dPc, (size_t) cap_g * 8) != cudaSuccess) {
            basalt::log::error("basalt", "prefill fp16 grouped: scratch does not fit, the plain loop runs");
            cudaFree(gW); cudaFree(gWd); cudaFree(gA); cudaFree(gA2); cudaFree(gC); cudaFree(gD); cudaFree(gGs);
            cudaFree((void*) dPa); cudaFree((void*) dPb); cudaFree(dPc);
            gW = nullptr; dPa = nullptr;
            cap_g = 0;
            cap_rows = 0;
            (void) cudaGetLastError();
            return false;
        }
    }
    static cublasHandle_t gh = nullptr;
    if (gh == nullptr) {
        if (cublasCreate(&gh) != CUBLAS_STATUS_SUCCESS) { basalt::log::error("basalt", "fp16 grouped: cublasCreate"); std::exit(1); }
        cublasSetMathMode(gh, CUBLAS_DEFAULT_MATH);
    }
    cublasSetStream(gh, s);
    static std::vector<cublasOperation_t> ta, tb;
    static std::vector<int> gm, gn, gk, lda, ldb, ldc, gsz;
    static std::vector<float> alph, bet;
    static std::vector<const void*> hA, hB;
    static std::vector<void*> hC;
    ta.assign((size_t) G, CUBLAS_OP_T); tb.assign((size_t) G, CUBLAS_OP_N);
    gm.assign((size_t) G, 2 * kFF); gk.assign((size_t) G, kN);
    lda.assign((size_t) G, kN); ldb.assign((size_t) G, kN); ldc.assign((size_t) G, 2 * kFF);
    gsz.assign((size_t) G, 1); alph.assign((size_t) G, 1.f); bet.assign((size_t) G, 0.f);
    gn.assign((size_t) G, 0); hA.assign((size_t) G, nullptr); hB.assign((size_t) G, nullptr); hC.assign((size_t) G, nullptr);

    const float one = 1.f, zero = 0.f;
    const long nbw = (long) 2 * kFF * kN / 16;
    const long nbd = (long) kN * kFF / 16;
    std::vector<int> mem;
    for (int j = 0; j < n; ++j) {
        if (bh[j + 1] - bh[j] <= 0) continue;
        mem.push_back(j);
        if ((int) mem.size() < G && j + 1 < n) continue;
        const int live = (int) mem.size();
        int64_t so = 0;
        for (int i = 0; i < live; ++i) {
            const int jj = mem[(size_t) i];
            const int32_t r0 = bh[jj], rows = bh[jj + 1] - r0;
            wdeq_kernel<<<(int) ((nbw + 255) / 256), 256, 0, s>>>(b.blob[jj], gW + (size_t) i * 2 * kFF * kN, 2 * kFF, kN);
            const long nba = (long) rows * (kN / 16);
            adeq_kernel<<<(int) ((nba + 255) / 256), 256, 0, s>>>(
                (const uint8_t*) b.a4x, (const uint8_t*) b.a4x + (size_t) b.tokens * (kN / 2), b.ids, gA + so * kN, r0, rows, kN);
            hA[(size_t) i] = gW + (size_t) i * 2 * kFF * kN;
            hB[(size_t) i] = gA + so * kN;
            hC[(size_t) i] = gC + so * 2 * kFF;
            gn[(size_t) i] = rows;
            so += rows;
        }
        ck(cudaMemcpyAsync((void*) dPa, hA.data(), (size_t) live * 8, cudaMemcpyHostToDevice, s), "grouped pa");
        ck(cudaMemcpyAsync((void*) dPb, hB.data(), (size_t) live * 8, cudaMemcpyHostToDevice, s), "grouped pb");
        ck(cudaMemcpyAsync((void*) dPc, hC.data(), (size_t) live * 8, cudaMemcpyHostToDevice, s), "grouped pc");
        ck_blas(cublasGemmGroupedBatchedEx(gh, ta.data(), tb.data(), gm.data(), gn.data(), gk.data(), alph.data(),
                                          dPa, CUDA_R_16F, lda.data(), dPb, CUDA_R_16F, ldb.data(), bet.data(),
                                          dPc, CUDA_R_16F, ldc.data(), live, gsz.data(), CUBLAS_COMPUTE_32F),
                "grouped gu");
        int64_t so2 = 0;
        for (int i = 0; i < live; ++i) {
            const int jj = mem[(size_t) i];
            const int32_t r0 = bh[jj], rows = bh[jj + 1] - r0;
            gu_epi_bf16_kernel<<<dim3((kFF + 255) / 256, rows), 256, 0, s>>>(
                gC + so2 * 2 * kFF, b.gsx, b.ids, (const float4*) (b.blob[jj] + b.tail_off), b.h_bf16, r0, rows, kFF);
            h_round_bf16_kernel<<<(rows + 7) / 8, 256, 0, s>>>(b.h_bf16, gA2, gGs, r0, rows, kFF);
            wdeq_kernel<<<(int) ((nbd + 255) / 256), 256, 0, s>>>(b.blob[jj] + b.down_off, gWd, kN, kFF);
            ck_blas(cublasGemmEx(gh, CUBLAS_OP_T, CUBLAS_OP_N, kN, rows, kFF, &one,
                                gWd, CUDA_R_16F, kFF, gA2, CUDA_R_16F, kFF, &zero,
                                gD, CUDA_R_32F, kN, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "grouped dn");
            dn_epi_kernel<<<dim3((kN + 255) / 256, rows), 256, 0, s>>>(gD, gGs, b.dm, r0, r0, rows, kN, kN);
            so2 += rows;
        }
        mem.clear();
    }
    return true;
}

}  // namespace basalt::prefill::fp4
