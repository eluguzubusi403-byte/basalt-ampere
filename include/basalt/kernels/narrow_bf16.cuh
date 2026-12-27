// include/basalt/kernels/narrow_bf16.cuh - FP8 E4M3 and FP4 E2M1 codes as bf16x2 for a kernel's mma operands.  Device
// code only (no kernel): include from a .cu.
//
// Every E4M3 and E2M1 value is exact in bf16.  `cvt.rn.bf16x2.e4m3x2` and `cvt.rn.bf16x2.e2m1x2` (one instruction
// each) need PTX ISA 9.2, CUDA 13.2: the ptxas of CUDA 13.0 and 13.1 rejects them.  There the codes go to f16x2
// (`cvt.rn.f16x2.*`, also exact) and each half widens through f32 to bf16, which gives the same bits, NaNs included.
// tests/kernels/narrow_bf16_parity.cu compares the two ways on every input.
#pragma once

#include <cuda_runtime.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
#define BASALT_CVT_BF16X2_NARROW 0   // the conversions are sm_89+ whatever the toolkit
#elif defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define BASALT_CVT_BF16X2_NARROW 1
#else
#define BASALT_CVT_BF16X2_NARROW 0
#endif

namespace basalt::kernels {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
// an E4M3 byte as float: subnormal m * 2^-9, normal (1 + m/8) * 2^(e-7), NaN kept
__device__ __forceinline__ float e4m3_byte_to_float(unsigned b) {
    const int e = (int) ((b >> 3) & 15), m = (int) (b & 7);
    float v = e == 0 ? (float) m * 1.953125e-03f : (1.0f + 0.125f * (float) m) * exp2f((float) (e - 7));
    if (e == 15 && m == 7) v = __int_as_float(0x7fc00000);
    return (b & 128) ? -v : v;
}
__device__ __forceinline__ float e2m1_nibble_to_float(unsigned n) {
    const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return (n & 8) ? -mag[n & 7] : mag[n & 7];
}
// two floats as bf16x2 (the low half the second operand), round to nearest
__device__ __forceinline__ unsigned bf16x2_of(float lo, float hi) {
    unsigned h;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(hi), "f"(lo));
    return h;
}
#endif

__device__ __forceinline__ float2 bf16x2_to_float2(unsigned h) {
    float2 f;
    f.x = __uint_as_float(h << 16);
    f.y = __uint_as_float(h & 0xffff0000u);
    return f;
}

/// f16x2 as bf16x2, for values bf16 holds exactly (each half through f32)
__device__ __forceinline__ unsigned f16x2_bf16x2(unsigned f) {
    unsigned h;
    asm("{\n"
        ".reg .f16 l, u;\n"
        ".reg .f32 a, b;\n"
        "mov.b32 {l, u}, %1;\n"
        "cvt.f32.f16 a, l;\n"
        "cvt.f32.f16 b, u;\n"
        "cvt.rn.bf16x2.f32 %0, b, a;\n"
        "}\n"
        : "=r"(h)
        : "r"(f));
    return h;
}

/// two E4M3 bytes (the low 16 bits of x, the low byte the lower half) as bf16x2 through f16x2
__device__ __forceinline__ unsigned e4m3x2_bf16x2_via_f16(unsigned x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
    return bf16x2_of(e4m3_byte_to_float(x & 0xff), e4m3_byte_to_float((x >> 8) & 0xff));
#else
    unsigned f;
    const unsigned short v = (unsigned short) x;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f) : "h"(v));
    return f16x2_bf16x2(f);
#endif
}

/// the four bytes of w, each two E2M1 codes (the low nibble the lower half), as bf16x2 through f16x2
__device__ __forceinline__ void e2m1x8_bf16x2_via_f16(unsigned w, unsigned (&h)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned byte = (w >> (8 * i)) & 0xff;
        h[i] = bf16x2_of(e2m1_nibble_to_float(byte & 15), e2m1_nibble_to_float((byte >> 4) & 15));
    }
#else
    unsigned f[4];
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3])
        : "r"(w));
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = f16x2_bf16x2(f[i]);
#endif
}

/// two E4M3 bytes (the low 16 bits of x, the low byte the lower half) as bf16x2 (exact)
__device__ __forceinline__ unsigned e4m3x2_bf16x2(unsigned x) {
#if BASALT_CVT_BF16X2_NARROW
    unsigned h;
    const unsigned short v = (unsigned short) x;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(v));
    return h;
#else
    return e4m3x2_bf16x2_via_f16(x);
#endif
}

/// the same two E4M3 bytes as bf16x2, by bit manipulation only (the exact value of e4m3_byte_to_float,
/// then bf16x2_of: every E4M3 value is exact in bf16): normals rebias the exponent and shift the mantissa,
/// subnormals normalize m * 2^-9, zero keeps its sign and the one NaN is canonical with its sign.
__device__ __forceinline__ unsigned e4m3x2_bf16x2_bits(unsigned x) {
    unsigned out = 0;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const unsigned b = (x >> (8 * half)) & 0xffu;
        const unsigned s = (b & 0x80u) << 8;   // the sign at bit 15
        const unsigned e = (b >> 3) & 0xfu, m = b & 0x7u;
        unsigned v;
        if (e == 0) {
            if (m == 0) {
                v = 0;                         // +-0: the sign is added below
            } else {                           // subnormal m * 2^-9: normalize the three bits of m
                const unsigned k = m >= 4 ? 2 : m >= 2 ? 1 : 0;
                v = ((k + 118u) << 7) | ((m << (7 - k)) & 0x7fu);
            }
        } else if (e == 15 && m == 7) {
            // the current path's cvt.rn.bf16x2.f32 canonicalizes to 0x7fff and drops the sign (measured, sm86)
            out |= 0x7fffu << (16 * half);
            continue;
        } else {
            v = ((e + 120u) << 7) | (m << 4);   // normal: bias 7 -> 127, three mantissa bits to seven
        }
        out |= (s | v) << (16 * half);
    }
    return out;
}

/// the four bytes of w, each two E2M1 codes (the low nibble the lower half), as bf16x2 times the bf16x2 scale sc (exact:
/// a code times a UE4M3 scale has at most five significant bits)
__device__ __forceinline__ void e2m1x8_bf16x2_scaled(unsigned w, unsigned sc, unsigned (&h)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
    unsigned t[4];
    e2m1x8_bf16x2_via_f16(w, t);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 a = bf16x2_to_float2(t[i]), b = bf16x2_to_float2(sc);
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(h[i]) : "f"(a.y * b.y), "f"(a.x * b.x));
    }
#elif BASALT_CVT_BF16X2_NARROW
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        ".reg .b32 t0, t1, t2, t3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.bf16x2.e2m1x2 t0, b0;\n"
        "cvt.rn.bf16x2.e2m1x2 t1, b1;\n"
        "cvt.rn.bf16x2.e2m1x2 t2, b2;\n"
        "cvt.rn.bf16x2.e2m1x2 t3, b3;\n"
        "mul.rn.bf16x2 %0, t0, %5;\n"
        "mul.rn.bf16x2 %1, t1, %5;\n"
        "mul.rn.bf16x2 %2, t2, %5;\n"
        "mul.rn.bf16x2 %3, t3, %5;\n"
        "}\n"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(w), "r"(sc));
#else
    unsigned t[4];
    e2m1x8_bf16x2_via_f16(w, t);
#pragma unroll
    for (int i = 0; i < 4; ++i) asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(h[i]) : "r"(t[i]), "r"(sc));
#endif
}

}  // namespace basalt::kernels
