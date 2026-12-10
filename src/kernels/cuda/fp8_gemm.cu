// src/kernels/cuda/fp8_gemm.cu - see include/basalt/kernels/fp8_gemm.hpp.  NInfer's row-scaled A8 TMA GEMM and its
// activation quantizer (ninfer src/ops/linear/kernels/fp8/fp8_a8.cu, fp8_a8_tma_mma.cuh; Apache-2.0).
#include "basalt/log.hpp"
#include "basalt/kernels/fp8_gemm.hpp"
#include "basalt/kernels/fp8_tma/fp8_gemm.cuh"

#include <cuda.h>

#if BASALT_CUDA_CC >= 900
namespace basalt::kernels {
namespace fp8_tma {

namespace {
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(fp);
    }();
    return f;
}
}  // namespace

TmaMap fp8_tma_map(const std::uint8_t* pointer, int rows, int k, int block_rows, int block_k) {
    CUtensorMap result{};
    const cuuint64_t dimensions[]{static_cast<cuuint64_t>(k), static_cast<cuuint64_t>(rows)};
    const cuuint64_t strides[]{static_cast<cuuint64_t>(k)};
    const cuuint32_t box[]{static_cast<cuuint32_t>(block_k), static_cast<cuuint32_t>(block_rows)};
    const cuuint32_t steps[]{1, 1};
    const auto swizzle = block_k == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
    const EncodeFn f = encode_fn();
    // Copy the represented E4M3 bytes; the row scales remain explicit epilogue operands.
    if (f == nullptr || f(&result, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<std::uint8_t*>(pointer), dimensions,
                          strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        basalt::log::error("basalt", "fp8 gemm: FP8 TMA descriptor for [%d x %d] (box %d x %d) failed", rows, k, block_rows,
                     block_k);
        std::abort();
    }
    TmaMap m;
    std::memcpy(&m, &result, sizeof m);
    return m;
}

}  // namespace fp8_tma

namespace {
using namespace fp8_tma;

template <class In>
__device__ __forceinline__ float2 load_pair(const In* x, std::int64_t pair) {
    if constexpr (std::is_same_v<In, float>)
        return reinterpret_cast<const float2*>(x)[pair];
    else
        return bf16x2_bits_to_float2(reinterpret_cast<const std::uint32_t*>(x)[pair]);
}

// ninfer fp8_a8_quantize_kernel: one CTA a token, amax / 448 as the token's scale, E4M3 codes saturated.
template <class In, int Threads>
__global__ __launch_bounds__(Threads, 2) void fp8_a8_quantize_kernel(const In* __restrict__ input, int k,
                                                                     std::uint8_t* __restrict__ codes,
                                                                     float* __restrict__ scales) {
    constexpr int warps = Threads / 32;
    __shared__ float warp_maxima[warps];
    __shared__ float token_scale;
    const int token = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int pairs_per_token = k / 2;
    const std::int64_t base = static_cast<std::int64_t>(token) * pairs_per_token;
    auto* output_pairs = reinterpret_cast<std::uint16_t*>(codes + static_cast<std::int64_t>(token) * k);
    float maximum = 0.0F;
    for (int pair = tid; pair < pairs_per_token; pair += Threads) {
        const float2 v = load_pair(input, base + pair);
        maximum = fmaxf(maximum, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    maximum = warp_max(maximum);
    if (lane == 0) warp_maxima[warp] = maximum;
    __syncthreads();
    if (warp == 0) {
        maximum = lane < warps ? warp_maxima[lane] : 0.0F;
        maximum = warp_max(maximum);
        if (lane == 0) token_scale = maximum > 0.0F ? maximum / 448.0F : 0.0F;
    }
    __syncthreads();
    const float scale = token_scale;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    for (int pair = tid; pair < pairs_per_token; pair += Threads) {
        const float2 v = load_pair(input, base + pair);
        output_pairs[pair] = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inverse, v.y * inverse), __NV_SATFINITE, __NV_E4M3);
    }
    if (tid == 0) scales[token] = scale;
}

struct LinearF32Output {
    float* data;
    std::int32_t rows;
    __device__ __forceinline__ void store(int row, int token, float value) const {
        data[static_cast<std::int64_t>(token) * rows + row] = value;
    }
};

// The plain projection: NInfer's RTX 5090 tile tiers (32x64 for short windows, 64x128 mid, 128x128 bulk).
using Thin = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>;
using Mid = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
using Bulk = Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>;

template <class Output>
void gemm(const Fp8A8Gemm& g, Output out, cudaStream_t s) {
    const Fp8A8Operands p{g.x, g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales), g.rows, g.k, g.tokens};
    if (g.tokens <= 32 || g.rows % 128 != 0)
        launch_fp8_a8_tma_mma<Thin>(p, out, LinearIdentityEpilogue{}, s);
    else if (g.tokens <= 256)
        launch_fp8_a8_tma_mma<Mid>(p, out, LinearIdentityEpilogue{}, s);
    else
        launch_fp8_a8_tma_mma<Bulk>(p, out, LinearIdentityEpilogue{}, s);
}

void check(const Fp8A8Gemm& g) {
    if (g.x == nullptr || g.x_scales == nullptr || g.w == nullptr || g.w_scales == nullptr || g.tokens <= 0 ||
        g.k % 128 != 0 || g.rows % 64 != 0) {
        basalt::log::error("basalt", "fp8 gemm: invalid operands (rows %d, k %d, tokens %d)", g.rows, g.k, g.tokens);
        std::abort();
    }
}
}  // namespace

void fp8_a8_quantize_bf16(const std::uint16_t* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    fp8_a8_quantize_kernel<__nv_bfloat16, 256><<<tokens, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), k, codes, scales);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void fp8_a8_quantize_f32(const float* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    fp8_a8_quantize_kernel<float, 256><<<tokens, 256, 0, (cudaStream_t) stream>>>(x, k, codes, scales);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void fp8_a8_gemm_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream) {
    check(g);
    gemm(g, LinearBf16Output{reinterpret_cast<__nv_bfloat16*>(y), g.rows}, (cudaStream_t) stream);
}

void fp8_a8_gemm_f32(const Fp8A8Gemm& g, float* y, void* stream) {
    check(g);
    gemm(g, LinearF32Output{y, g.rows}, (cudaStream_t) stream);
}

void fp8_a8_swiglu_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream_) {
    check(g);
    const auto stream = (cudaStream_t) stream_;
    const Fp8A8Operands p{g.x, g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales), g.rows, g.k, g.tokens};
    const LinearBf16Output out{reinterpret_cast<__nv_bfloat16*>(y), g.rows / 2};
    if (g.tokens <= 64) {
        using S = Fp8A8T16R64K128;
        launch_fp8_a8_mma<S>(p, out, SwiGluTokenMajorMmaEpilogue{}, stream, SwiGluTokenMajorMmaRows<S>{});
        return;
    }
    const auto launch = [&]<class Schedule> {
        using S = Schedule;
        launch_fp8_a8_tma_mma<S>(p, out, SwiGluTokenMajorMmaEpilogue{}, stream, nullptr, SwiGluTokenMajorMmaRows<S>{});
    };
    if (g.tokens <= 256)
        launch.template operator()<Fp8A8TmaMmaSchedule<32, 64, 128, 2, 2, 2, 2>>();
    else if (g.tokens <= 512)
        launch.template operator()<Fp8A8TmaMmaSchedule<64, 64, 128, 2, 4, 2, 2>>();
    else if (g.tokens < 2048)
        launch.template operator()<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 2>>();
    else
        launch.template operator()<Fp8A8TmaMmaSchedule<128, 128, 128, 4, 4, 2, 1>>();
}

void fp8_a8_shared_down_f32(const Fp8A8Gemm& g, const float* beta, const float* routed, float* y, void* stream_) {
    check(g);
    const auto stream = (cudaStream_t) stream_;
    const Fp8A8Operands p{g.x, g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales), g.rows, g.k, g.tokens};
    const SharedF32Output out{y, beta, routed, g.rows};
    if (g.tokens <= 64) {
        using S = Fp8A8T16R64K128;
        launch_fp8_a8_mma<S>(p, out, SharedA8Epilogue{}, stream);
    } else if (g.tokens <= 256) {
        using S = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 4, 2, 2>;
        launch_fp8_a8_tma_mma<S>(p, out, SharedA8Epilogue{}, stream, nullptr);
    } else {
        using S = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 2>;
        launch_fp8_a8_tma_mma<S>(p, out, SharedA8Epilogue{}, stream, nullptr);
    }
}

}  // namespace basalt::kernels

#else  // below sm_90 there are no FP8 tensor cores: the entry points refuse instead of running

#include <cstdlib>

namespace basalt::kernels {

namespace {

[[noreturn]] void fp8_unavailable(const char* what) {
    basalt::log::error("basalt", "%s needs FP8 tensor cores (sm_89+)", what);
    std::abort();
}

// E4M3 (FN) byte as float: subnormal m * 2^-9, normal (1 + m/8) * 2^(e-7)
__device__ __forceinline__ float e4m3_to_float(unsigned b) {
    const int e = (int) ((b >> 3) & 15), m = (int) (b & 7);
    const float v = e == 0 ? (float) m * 1.953125e-03f : (1.f + 0.125f * (float) m) * exp2f((float) (e - 7));
    return (b & 128) ? -v : v;
}
__device__ __forceinline__ unsigned bf16x2_pack(float lo, float hi) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float bf16_scale(const std::uint16_t* s, int r) {
    return s == nullptr ? 1.f : __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(s + r));
}
__device__ __forceinline__ void mma_bf16(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                        unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// one warp: 16 tokens x 8 weight rows of C, K in 16-value steps on the BF16 tensor cores
template <class Out>
__global__ void fp8_gemm_kernel(const Fp8A8Gemm g, Out* y, int ld) {
    const int lane = threadIdx.x & 31;
    const int t0 = (int) blockIdx.y * 16, r0 = (int) blockIdx.x * 8;
    const int group = lane >> 2, tig = lane & 3;
    const int kk0 = tig * 2, kk1 = kk0 + 8;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k0 = 0; k0 < g.k; k0 += 16) {
        const int ta = min(t0 + group, g.tokens - 1), tb = min(t0 + group + 8, g.tokens - 1);
        const int ra = min(r0 + group, g.rows - 1);
        const int ka = k0 + kk0, kb = k0 + kk1;
        const unsigned a0 = bf16x2_pack(e4m3_to_float(g.x[(size_t) ta * g.k + ka]), e4m3_to_float(g.x[(size_t) ta * g.k + ka + 1]));
        const unsigned a1 = bf16x2_pack(e4m3_to_float(g.x[(size_t) tb * g.k + ka]), e4m3_to_float(g.x[(size_t) tb * g.k + ka + 1]));
        const unsigned a2 = bf16x2_pack(e4m3_to_float(g.x[(size_t) ta * g.k + kb]), e4m3_to_float(g.x[(size_t) ta * g.k + kb + 1]));
        const unsigned a3 = bf16x2_pack(e4m3_to_float(g.x[(size_t) tb * g.k + kb]), e4m3_to_float(g.x[(size_t) tb * g.k + kb + 1]));
        const unsigned b0 = bf16x2_pack(e4m3_to_float(g.w[(size_t) ra * g.k + ka]), e4m3_to_float(g.w[(size_t) ra * g.k + ka + 1]));
        const unsigned b1 = bf16x2_pack(e4m3_to_float(g.w[(size_t) ra * g.k + kb]), e4m3_to_float(g.w[(size_t) ra * g.k + kb + 1]));
        mma_bf16(acc, a0, a1, a2, a3, b0, b1);
    }
    const int t = t0 + group;
    if (t >= g.tokens) return;
    const float xs = g.x_scales ? g.x_scales[t] : 1.f;
    const int r = r0 + tig * 2;
    if (r < g.rows) y[(size_t) t * ld + r] = (Out) (acc[0] * xs * bf16_scale(g.w_scales, r));
    if (r + 1 < g.rows) y[(size_t) t * ld + r + 1] = (Out) (acc[1] * xs * bf16_scale(g.w_scales, r + 1));
    if (t + 8 < g.tokens) {
        const float xs8 = g.x_scales ? g.x_scales[t + 8] : 1.f;
        if (r < g.rows) y[(size_t) (t + 8) * ld + r] = (Out) (acc[2] * xs8 * bf16_scale(g.w_scales, r));
        if (r + 1 < g.rows) y[(size_t) (t + 8) * ld + r + 1] = (Out) (acc[3] * xs8 * bf16_scale(g.w_scales, r + 1));
    }
}

}  // namespace

// one block a row: amax over the row, the E4M3 codes at amax/448, the scale in FP32
template <class In>
__device__ __forceinline__ float as_float(In v) {
    if constexpr (sizeof(In) == 2) return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&v));
    else return (float) v;
}
template <class In>
__global__ void fp8_quantize_kernel(const In* __restrict__ x, int k, std::uint8_t* __restrict__ codes,
                                    float* __restrict__ scales, int tokens) {
    const int row = (int) blockIdx.x;
    if (row >= tokens) return;
    __shared__ float red[32];
    const In* xr = x + (size_t) row * k;
    float amax = 0.f;
    for (int i = threadIdx.x; i < k; i += blockDim.x) amax = fmaxf(amax, fabsf(as_float(xr[i])));
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.f;
        for (int w = 0; w < (int) blockDim.x / 32; ++w) m = fmaxf(m, red[w]);
        red[0] = m / 448.f;
        scales[row] = red[0];
    }
    __syncthreads();
    const float sc = red[0], inv = sc > 0.f ? 1.f / sc : 0.f;
    for (int i = threadIdx.x; i < k; i += blockDim.x)
        codes[(size_t) row * k + i] = (std::uint8_t) __nv_cvt_float_to_fp8(as_float(xr[i]) * inv, __NV_SATFINITE, __NV_E4M3);
}
__global__ void fp8_swiglu_combine(const float* __restrict__ prod, std::uint16_t* __restrict__ y, int tokens, int width,
                                  int ld) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) tokens * width) return;
    const int t = (int) (i / width), j = (int) (i % width);
    const float g = prod[(size_t) t * ld + j], u = prod[(size_t) t * ld + width + j];
    y[i] = __bfloat16_as_ushort(__float2bfloat16(g / (1.f + expf(-g)) * u));
}
__global__ void fp8_shared_down_combine(const float* __restrict__ prod, const float* __restrict__ beta,
                                       const float* __restrict__ routed, float* __restrict__ y, size_t n, int rows) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float b = beta[i / rows];
    y[i] = (routed ? routed[i] : 0.f) + b * prod[i];
}

void fp8_a8_quantize_bf16(const std::uint16_t* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    if (tokens <= 0 || k <= 0) return;
    fp8_quantize_kernel<__nv_bfloat16><<<tokens, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), k, codes, scales, tokens);
}
void fp8_a8_quantize_f32(const float* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    if (tokens <= 0 || k <= 0) return;
    fp8_quantize_kernel<float><<<tokens, 256, 0, (cudaStream_t) stream>>>(x, k, codes, scales, tokens);
}
void fp8_a8_gemm_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream) {
    if (g.tokens <= 0 || g.rows <= 0 || g.k <= 0) return;
    const dim3 grid((g.rows + 7) / 8, (g.tokens + 15) / 16);
    fp8_gemm_kernel<__nv_bfloat16><<<grid, 32, 0, (cudaStream_t) stream>>>(g, reinterpret_cast<__nv_bfloat16*>(y), g.rows);
}
void fp8_a8_gemm_f32(const Fp8A8Gemm& g, float* y, void* stream) {
    if (g.tokens <= 0 || g.rows <= 0 || g.k <= 0) return;
    const dim3 grid((g.rows + 7) / 8, (g.tokens + 15) / 16);
    fp8_gemm_kernel<float><<<grid, 32, 0, (cudaStream_t) stream>>>(g, y, g.rows);
}
void fp8_a8_swiglu_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream) {
    if (g.tokens <= 0 || g.rows <= 0 || g.k <= 0) return;
    const int width = g.rows / 2;
    float* tmp = nullptr;
    cudaMalloc(&tmp, (size_t) g.tokens * g.rows * sizeof(float));
    fp8_a8_gemm_f32(g, tmp, stream);
    const size_t n = (size_t) g.tokens * width;
    fp8_swiglu_combine<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(tmp, y, g.tokens, width, g.rows);
    cudaFree(tmp);
}
void fp8_a8_shared_down_f32(const Fp8A8Gemm& g, const float* beta, const float* routed, float* y, void* stream) {
    if (g.tokens <= 0 || g.rows <= 0 || g.k <= 0) return;
    float* tmp = nullptr;
    cudaMalloc(&tmp, (size_t) g.tokens * g.rows * sizeof(float));
    fp8_a8_gemm_f32(g, tmp, stream);
    const size_t n = (size_t) g.tokens * g.rows;
    fp8_shared_down_combine<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(tmp, beta, routed, y, n, g.rows);
    cudaFree(tmp);
}

}  // namespace basalt::kernels

#endif
