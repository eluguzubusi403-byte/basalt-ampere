// include/basalt/kernels/nvfp4_emu.cuh - the block-scaled NVFP4 MMA of m16n8k64 (e2m1 x e2m1, ue4m3 scales,
// scale_vec::4X) emulated from the documented fragment layout, for cards without FP4 tensor cores.
//
// A (16 x 64): four .b32 a thread, 32 codes; B (64 x 8): two .b32, 16 codes; C/D: four .f32.
//   row/col of A: row = groupID (i < 8 or 16 <= i < 24) else groupID + 8,
//                 col = tig*8 + (i & 7) (+32 for i >= 16)
//   row/col of B: row = tig*8 + (i & 7) (+32 for i >= 8), col = groupID
//   row/col of C: row = groupID (i < 2) else groupID + 8, col = tig*2 + (i & 1)
// The scale byte of chunk q (16 K values) lives in sfa of lanes %4 == 0 (row groupID) and %4 == 1 (row groupID + 8),
// and in sfb of lanes %4 == 0 (column groupID); byte q of that register is chunk q's scale.
//
// The exchange gathers a whole 8-value run per shuffle instead of one value: 4 shuffles per (half, lane group)
// against 64 per MMA step, then the products in registers.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace basalt::kernels {

__device__ __forceinline__ float nvfp4_e2m1_value(unsigned code) {
    const unsigned m = code & 7;
    // magnitudes 0 .5 1 1.5 2 3 4 6 without exp2: m >= 2 is 2^(m/2 - 1) * (1 + (m & 1) / 2)
    const float mag = m < 2 ? 0.5f * (float) m
                           : __int_as_float((unsigned) (((m >> 1) + 126) << 23)) * (1.0f + 0.5f * (float) (m & 1));
    return (code & 8) ? -mag : mag;
}

__device__ __forceinline__ float nvfp4_ue4m3_value(unsigned b) {
    const int e = (int) ((b >> 3) & 15), m = (int) (b & 7);
    if (e == 0) return (float) m * 1.953125e-03f;
    return __int_as_float((unsigned) (e + 120) << 23) * (1.f + 0.125f * (float) m);
}

/// c += A * B with the block scales; the same arguments as the sm_120 instruction.
__device__ __forceinline__ void nvfp4_mma_emu(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                             unsigned sfb) {
    const int lane = threadIdx.x & 31, group = lane >> 2, tig = lane & 3;
    const unsigned mask = 0xffffffffu;
    float sa_g[4], sa_g8[4], sb_c0[4], sb_c1[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        sa_g[q] = nvfp4_ue4m3_value((__shfl_sync(mask, sfa, group * 4 + 0) >> (8 * q)) & 0xff);
        sa_g8[q] = nvfp4_ue4m3_value((__shfl_sync(mask, sfa, group * 4 + 1) >> (8 * q)) & 0xff);
        sb_c0[q] = nvfp4_ue4m3_value((__shfl_sync(mask, sfb, (tig * 2) * 4 + 0) >> (8 * q)) & 0xff);
        sb_c1[q] = nvfp4_ue4m3_value((__shfl_sync(mask, sfb, (tig * 2 + 1) * 4 + 0) >> (8 * q)) & 0xff);
    }
    float acc[4] = {c[0], c[1], c[2], c[3]};
#pragma unroll
    for (int half = 0; half < 2; ++half)
#pragma unroll
        for (int tk = 0; tk < 4; ++tk) {
            // one shuffle brings the eight codes of a run: A rows groupID / groupID + 8, B columns tig*2 / tig*2 + 1
            const unsigned al = __shfl_sync(mask, a[2 * half + 0], group * 4 + tk);
            const unsigned ah = __shfl_sync(mask, a[2 * half + 1], group * 4 + tk);
            const unsigned v0 = __shfl_sync(mask, half ? b1 : b0, (tig * 2) * 4 + tk);
            const unsigned v1 = __shfl_sync(mask, half ? b1 : b0, (tig * 2 + 1) * 4 + tk);
            const int q = 2 * half + tk / 2;   // the 16-value chunk of this run
            const float sg = sa_g[q], sg8 = sa_g8[q], sc0 = sb_c0[q], sc1 = sb_c1[q];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const float fl = nvfp4_e2m1_value((al >> (4 * n)) & 0xf) * sg;
                const float fh = nvfp4_e2m1_value((ah >> (4 * n)) & 0xf) * sg8;
                const float g0 = nvfp4_e2m1_value((v0 >> (4 * n)) & 0xf) * sc0;
                const float g1 = nvfp4_e2m1_value((v1 >> (4 * n)) & 0xf) * sc1;
                acc[0] = fmaf(fl, g0, acc[0]);
                acc[1] = fmaf(fl, g1, acc[1]);
                acc[2] = fmaf(fh, g0, acc[2]);
                acc[3] = fmaf(fh, g1, acc[3]);
            }
        }
    c[0] = acc[0];
    c[1] = acc[1];
    c[2] = acc[2];
    c[3] = acc[3];
}

// The same product on the BF16 tensor cores every sm_80+ card has: the E2M1 fragments are dequantized
// into the m16n8k16.bf16 layout (a0/a1: k 0-7 of rows groupID / groupID + 8, a2/a3: k 8-15; b0/b1 the two
// k halves of column groupID) and four MMAs accumulate K = 64.  A k-step is exactly one 16-value chunk, so
// its scale is one byte.
__device__ __forceinline__ unsigned nvfp4_bf16_pair(unsigned v, int j0, int j1, float sc) {
    const float x = nvfp4_e2m1_value((v >> (4 * j0)) & 0xf) * sc;
    const float y = nvfp4_e2m1_value((v >> (4 * j1)) & 0xf) * sc;
    const __nv_bfloat162 h = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ void nvfp4_mma_emu_tc(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                                unsigned sfb) {
    const int lane = threadIdx.x & 31, group = lane >> 2, tig = lane & 3;
    const unsigned mask = 0xffffffffu;
    float sa_g[4], sa_g8[4], sb_c0[4], sb_c1[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        sa_g[q] = nvfp4_ue4m3_value((__shfl_sync(mask, sfa, group * 4 + 0) >> (8 * q)) & 0xff);
        sa_g8[q] = nvfp4_ue4m3_value((__shfl_sync(mask, sfa, group * 4 + 1) >> (8 * q)) & 0xff);
        sb_c0[q] = nvfp4_ue4m3_value((__shfl_sync(mask, sfb, (tig * 2) * 4 + 0) >> (8 * q)) & 0xff);
        sb_c1[q] = nvfp4_ue4m3_value((__shfl_sync(mask, sfb, (tig * 2 + 1) * 4 + 0) >> (8 * q)) & 0xff);
    }
    float acc[4] = {c[0], c[1], c[2], c[3]};
    const int j0 = 2 * tig, j1 = j0 + 1;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int half = s >> 1, tk0 = 2 * (s & 1), tk1 = tk0 + 1;   // the lane groups holding k 0-7 / 8-15 of the step
        const unsigned alo = a[2 * half + 0], ahi = a[2 * half + 1], breg = half ? b1 : b0;
        const unsigned al0 = __shfl_sync(mask, alo, group * 4 + tk0), al1 = __shfl_sync(mask, alo, group * 4 + tk1);
        const unsigned ah0 = __shfl_sync(mask, ahi, group * 4 + tk0), ah1 = __shfl_sync(mask, ahi, group * 4 + tk1);
        const unsigned bs0 = __shfl_sync(mask, breg, group * 4 + tk0), bs1 = __shfl_sync(mask, breg, group * 4 + tk1);
        const unsigned A0 = nvfp4_bf16_pair(al0, j0, j1, sa_g[s]);
        const unsigned A1 = nvfp4_bf16_pair(ah0, j0, j1, sa_g8[s]);
        const unsigned A2 = nvfp4_bf16_pair(al1, j0, j1, sa_g[s]);
        const unsigned A3 = nvfp4_bf16_pair(ah1, j0, j1, sa_g8[s]);
        const unsigned B0 = nvfp4_bf16_pair(bs0, j0, j1, 1.0f);
        const unsigned B1 = nvfp4_bf16_pair(bs1, j0, j1, 1.0f);
        float dct[4] = {0.f, 0.f, 0.f, 0.f};
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(dct[0]), "+f"(dct[1]), "+f"(dct[2]), "+f"(dct[3])
            : "r"(A0), "r"(A1), "r"(A2), "r"(A3), "r"(B0), "r"(B1));
        // the B scale after the sum, each output column's own: one rounding fewer than folding it in
        acc[0] = fmaf(dct[0], sb_c0[s], acc[0]);
        acc[1] = fmaf(dct[1], sb_c1[s], acc[1]);
        acc[2] = fmaf(dct[2], sb_c0[s], acc[2]);
        acc[3] = fmaf(dct[3], sb_c1[s], acc[3]);
    }
    c[0] = acc[0];
    c[1] = acc[1];
    c[2] = acc[2];
    c[3] = acc[3];
}

}  // namespace basalt::kernels
