// src/models/qwen4exp/kernels/fused_gr.cu - see include/basalt/models/qwen4exp/kernels/fused_gr.hpp.
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "smem_opt_in.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "basalt/log.hpp"

#include "basalt/models/qwen4exp/shape.hpp"

namespace basalt::kernels {
using models::qwen4exp::kFlash;
using models::qwen4exp::kMoe;
using models::qwen4exp::kMoeShape;
using models::qwen4exp::kA3b;
using models::qwen4exp::kA3bShape;
using models::qwen4exp::kShapeCount;
using models::qwen4exp::shape_index;
static_assert(kShapeCount == 3, "each shape has its own copy of this file's code below and a case in each entry point");

// the code once for each shape: Flash-Next's copy is the code it always had, the others have their own widths
#define Q4_NS q4_flash
#define Q4_SHAPE kFlash
#include "fused_gr_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_moe
#define Q4_SHAPE kMoe
#include "fused_gr_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_a3b
#define Q4_SHAPE kA3b
#include "fused_gr_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
// the 2048-wide shape's matrices are the pack's FP8 rows (read by hc_fp8, NInfer's FP8 mix chain, one token at a time)
// or its 8-bit copies (the copy of the body above)
static void a3b_fp8_read(const FusedGrArgs& a, void* stream) {
    HcFusedArgs h;
    h.T = 1;
    h.n_embd = 2048;
    h.R = a.R;
    h.R_out = a.R_out != nullptr ? a.R_out : const_cast<float*>(a.R);
    h.apply = a.apply;
    h.bo_prev = a.bo_prev;
    h.inj_prev = a.inj_prev;
    h.w_norm = a.w_norm;
    h.w_down = a.w_down;
    h.w_up = a.w_up;
    h.w_inject = a.w_inject;
    h.eps = a.eps;
    h.inject_out = a.inject_out;
    h.mixed = a.mixed;
    if (!hc_fp8_mix_read(h, stream)) {
        basalt::log::error("basalt", "fused_gr_read: the FP8 read refused its arguments");
        std::exit(1);
    }
}
static void a3b_read(const FusedGrArgs& a, void* stream) {
    if (hc_fp8_mix_has(a.w_down)) a3b_fp8_read(a, stream);
    else q4_a3b::fused_gr_read(a, stream);
}
// Whether a[t0..t0+len) are contiguous views of the same buffers, one token apart, with the strides the FP8 read
// walks (its rows are 2048 wide, 4 rows a token).
static bool a3b_views(const FusedGrArgs* a, int t0, int len) {
    constexpr long kRow = 2048, kHC = 4;
    const FusedGrArgs& f = a[t0];
    const FusedGrArgs& n1 = a[t0 + 1];
    if (f.R_out == nullptr || n1.R_out == nullptr || f.bo_prev == nullptr || n1.bo_prev == nullptr ||
        f.inj_prev == nullptr || n1.inj_prev == nullptr || f.inject_out == nullptr || n1.inject_out == nullptr ||
        f.mixed == nullptr || n1.mixed == nullptr)
        return false;
    const long sR = (long) (n1.R - f.R), sRo = (long) (n1.R_out - f.R_out), sBo = (long) (n1.bo_prev - f.bo_prev),
               sInj = (long) (n1.inj_prev - f.inj_prev), sIo = (long) (n1.inject_out - f.inject_out),
               sMi = (long) (n1.mixed - f.mixed);
    if (sR != kHC * kRow || sRo != kHC * kRow || sBo != kRow || sInj != kHC || sIo != kHC || sMi != kRow) return false;
    for (int t = t0; t < t0 + len; ++t) {
        const long d = t - t0;
        const FusedGrArgs& b = a[t];
        if (b.apply != f.apply || b.eps != f.eps || b.w_norm != f.w_norm || b.w_down != f.w_down || b.w_up != f.w_up ||
            b.w_inject != f.w_inject)
            return false;
        if (d > 0 && (b.R != f.R + d * sR || b.R_out != f.R_out + d * sRo || b.bo_prev != f.bo_prev + d * sBo ||
                      b.inj_prev != f.inj_prev + d * sInj || b.inject_out != f.inject_out + d * sIo ||
                      b.mixed != f.mixed + d * sMi))
            return false;
    }
    return true;
}

static void a3b_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf,
                           int stamp_i0) {
    if (n_tok <= 0 || !hc_fp8_mix_has(a[0].w_down)) return q4_a3b::fused_gr_read_multi(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
    // one read per tile of the window: a token's bits do not depend on the window's width (hc_fp8_mix_parity), and the
    // weights are read once a tile instead of once a token
    constexpr int kBatch = 8;   // the widest window the parity test covers
    for (int t0 = 0; t0 < n_tok; t0 += kBatch) {
        const int len = std::min(kBatch, n_tok - t0);
        if (len == 1 || !a3b_views(a, t0, len)) {
            for (int t = t0; t < t0 + len; ++t) a3b_fp8_read(a[t], stream);
            continue;
        }
        const FusedGrArgs& f = a[t0];
        HcFusedArgs h;
        h.T = len;
        h.n_embd = 2048;
        h.R = f.R;
        h.R_out = f.R_out;
        h.apply = f.apply;
        h.bo_prev = f.bo_prev;
        h.inj_prev = f.inj_prev;
        h.w_norm = f.w_norm;
        h.w_down = f.w_down;
        h.w_up = f.w_up;
        h.w_inject = f.w_inject;
        h.eps = f.eps;
        h.inject_out = f.inject_out;
        h.mixed = f.mixed;
        if (!hc_fp8_mix_read(h, stream)) {
            basalt::log::error("basalt", "fused_gr_read: the FP8 read refused its arguments");
            std::exit(1);
        }
    }
}

// the entry points, to the active shape's copy
void fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf, int stamp_i0) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::fused_gr_read_multi(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0); break;
        case kA3bShape: a3b_read_multi(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0); break;
        default: q4_flash::fused_gr_read_multi(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
    }
}
bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    switch (shape_index()) {
        case kMoeShape: return q4_moe::fused_gr_supported(n_embd, hc, hc_lr);
        case kA3bShape: return q4_a3b::fused_gr_supported(n_embd, hc, hc_lr);
        default: return q4_flash::fused_gr_supported(n_embd, hc, hc_lr);
    }
}
void fused_gr_read(const FusedGrArgs& a, void* stream) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::fused_gr_read(a, stream); break;
        case kA3bShape: a3b_read(a, stream); break;
        default: q4_flash::fused_gr_read(a, stream);
    }
}
int fused_gr_variant() {
    switch (shape_index()) {
        case kMoeShape: return q4_moe::fused_gr_variant();
        case kA3bShape: return q4_a3b::fused_gr_variant();
        default: return q4_flash::fused_gr_variant();
    }
}
void fused_gr_check() {
    switch (shape_index()) {
        case kMoeShape: q4_moe::fused_gr_check(); break;
        case kA3bShape: q4_a3b::fused_gr_check(); break;
        default: q4_flash::fused_gr_check();
    }
}

}  // namespace basalt::kernels
