// tests/kernels/i8row_t3_chain_parity.cpp - the Q projection's column dispatch to the tensor-core chain,
// bitwise, at NC = 2, 3 and 4.
//
// WHY IT EXISTS.  BASALT_Q8P_T3 (and now BASALT_Q8P_T2) make one call site (the Q projection in
// record_qsa.cpp) take native_i8row_mmvq_chain at exactly three (two) columns instead of the narrow dp4a gemv.
// The header says every shape of the chain gives the same value, but nothing checked the int8-row form at
// these column counts on the exact shapes.  This test compares the two entry points bitwise at ncols = 2, 3
// and 4, on the Q projection's shape (2048 -> 8192) and the out projection's (4096 -> 2048), checks both
// against a float64 chain, and keeps a sentinel guard past the ncols output columns: the chain may stage
// eight columns but may write only ncols.
//
//     build/i8row_t3_chain_parity

#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)

namespace {

using namespace basalt::kernels;

struct Q81 { __half2 ds; int8_t qs[32]; };   // the kernel's Q81Block: fp16 scale and sum, then 32 int8 codes

struct Shape { int n_in, n_out; };

constexpr int kGuard = 2;   // output columns past ncols that must stay untouched
constexpr float kSentinel = -12345.0f;

bool one(const Shape& sh, int ncols) {
    const int nb = sh.n_in / 32;                     // q8_1 blocks a column
    const size_t wn = (size_t) sh.n_out * sh.n_in;   // int8 codes, then one fp32 scale a row
    std::mt19937 rng(4321u + (unsigned) sh.n_in + (unsigned) ncols);
    std::uniform_int_distribution<int> wd(-127, 127), xd(-127, 127);
    std::uniform_real_distribution<float> scl(1e-4f, 1e-1f), act(1e-3f, 5e-2f);
    std::vector<int8_t> w(wn);
    std::vector<float> sc((size_t) sh.n_out);
    for (auto& v : w) v = (int8_t) wd(rng);
    for (auto& v : sc) v = scl(rng);
    std::vector<Q81> x((size_t) ncols * nb);
    for (auto& b : x) {
        for (auto& q : b.qs) q = (int8_t) xd(rng);
        const float d = act(rng);
        b.ds = __floats2half2_rn(d, d * 64.0f);
    }

    int8_t* dw = nullptr;
    Q81* dx = nullptr;
    float* dy = nullptr;
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    CK(cudaMalloc(&dw, wn + sc.size() * sizeof(float)));
    CK(cudaMalloc(&dx, x.size() * sizeof(Q81)));
    const size_t yn = (size_t) ncols * sh.n_out, yall = yn + (size_t) kGuard * sh.n_out;
    CK(cudaMalloc(&dy, yall * sizeof(float)));
    CK(cudaMemcpy(dw, w.data(), wn, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw + wn, sc.data(), sc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, x.data(), x.size() * sizeof(Q81), cudaMemcpyHostToDevice));

    std::vector<float> fill(yall, kSentinel), y0(yn), y1(yn), guard(yall);
    CK(cudaMemcpy(dy, fill.data(), yall * sizeof(float), cudaMemcpyHostToDevice));
    native_i8row_mmvq(dw, dx, dy, sh.n_in, sh.n_out, ncols, st);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(y0.data(), dy, yn * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(guard.data(), dy, yall * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = yn; i < yall; ++i) {
        if (guard[i] != kSentinel) {
            std::fprintf(stderr, "n_in %d n_out %d T %d: the narrow path wrote past its columns at %zu\n",
                         sh.n_in, sh.n_out, ncols, i);
            return false;
        }
    }
    CK(cudaMemcpy(dy, fill.data(), yall * sizeof(float), cudaMemcpyHostToDevice));
    native_i8row_mmvq_chain(dw, dx, dy, sh.n_in, sh.n_out, ncols, st);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(y1.data(), dy, yn * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(guard.data(), dy, yall * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = yn; i < yall; ++i) {
        if (guard[i] != kSentinel) {
            std::fprintf(stderr, "n_in %d n_out %d T %d: the chain wrote past its columns at %zu\n",
                         sh.n_in, sh.n_out, ncols, i);
            return false;
        }
    }

    bool ok = true;
    for (size_t i = 0; i < yn && ok; ++i) {
        if (std::memcmp(&y0[i], &y1[i], sizeof(float)) != 0) {
            std::fprintf(stderr, "n_in %d n_out %d T %d: element %zu differs: %.9g vs %.9g\n",
                         sh.n_in, sh.n_out, ncols, i, y0[i], y1[i]);
            ok = false;
        }
    }
    // every column of the multi-column call against a one-column call of the same bytes
    std::vector<float> ys(yn);
    for (int c = 0; c < ncols && ok; ++c) {
        native_i8row_mmvq(dw, (const Q81*) dx + (size_t) c * nb, dy + (size_t) c * sh.n_out, sh.n_in, sh.n_out, 1, st);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(ys.data() + (size_t) c * sh.n_out, dy + (size_t) c * sh.n_out, sh.n_out * sizeof(float),
                      cudaMemcpyDeviceToHost));
        for (int r = 0; r < sh.n_out; ++r) {
            if (std::memcmp(&ys[(size_t) c * sh.n_out + r], &y0[(size_t) c * sh.n_out + r], sizeof(float)) != 0) {
                std::fprintf(stderr, "n_in %d n_out %d T %d: column %d row %d differs from the one-column call: "
                             "%.9g vs %.9g\n", sh.n_in, sh.n_out, ncols, c, r, ys[(size_t) c * sh.n_out + r],
                             y0[(size_t) c * sh.n_out + r]);
                ok = false;
                break;
            }
        }
    }
    // the float64 chain: the same sum, so a NaN or a dropped term fails here
    for (int c = 0; c < ncols && ok; ++c) {
        for (int r = 0; r < sh.n_out && ok; ++r) {
            double ref = 0.0;
            for (int b = 0; b < nb; ++b) {
                int dot = 0;
                for (int k = 0; k < 32; ++k)
                    dot += (int) w[(size_t) r * sh.n_in + b * 32 + k] * (int) x[(size_t) c * nb + b].qs[k];
                ref += (double) __low2float(x[(size_t) c * nb + b].ds) * (double) dot;
            }
            ref *= (double) sc[r];
            const double got = y1[(size_t) c * sh.n_out + r];
            if (!std::isfinite(got) || std::fabs(got - ref) > 1e-3 * (1.0 + std::fabs(ref))) {
                std::fprintf(stderr, "n_in %d n_out %d T %d: y[%d][%d] %.9g vs float64 %.9g\n",
                             sh.n_in, sh.n_out, ncols, c, r, got, ref);
                ok = false;
            }
        }
    }
    CK(cudaFree(dw));
    CK(cudaFree(dx));
    CK(cudaFree(dy));
    CK(cudaStreamDestroy(st));
    return ok;
}

}  // namespace

int main() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaSetDevice(dev) != cudaSuccess) {
        std::fprintf(stderr, "no CUDA device\n");
        return 77;
    }
    const Shape shapes[] = {{2048, 8192}, {4096, 2048}};
    bool ok = true;
    for (const Shape& sh : shapes)
        for (int t = 2; t <= 4 && ok; ++t) ok = one(sh, t);
    if (!ok) return 1;
    std::printf("PASS: i8row narrow vs chain bitwise at NC 2, 3, 4 on 2048->8192 and 4096->2048, no write past ncols\n");
    return 0;
}
