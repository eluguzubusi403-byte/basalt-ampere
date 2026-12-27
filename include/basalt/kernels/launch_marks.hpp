#pragma once

#include <cstdint>

namespace basalt::kernels {

// J9-A instrumentation (BASALT_LAUNCH_MARKS=1, default off): thread-0 entry/exit marks of the shared chain's
// kernels, stored in a per-label ring.  For one launch,
//   T_marked = max_cta(end) - min_cta(start)
// is an inner envelope and a lower bound of the kernel's duration - never the kernel time.
//
// Every record index is decided on the device at execution time; a captured graph bakes only the constants
// (label, base, stride, ring), so each replay appends its own record:
//   ctr[cbase + cta]                          per-CTA launch counter, one writer (thread 0 of that CTA)
//   rows[(base + (k % ring) * stride + cta) * 3] = {k, start, end}
// A label is one kernel of one (instance, layer, T) chain, with its own fixed stride (>= its max grid) and
// storage; a row is valid only if k > k_max(label, cta) - ring.
enum class MarkKernel : int {
    q8_in = 0,        // q8_1 input quantization
    i8row_gemv,       // gate/up GEMV
    bf16_gemv,        // gate-input GEMV, one token
    bf16_gemv_multi,  // gate-input GEMV, several tokens
    bf16_gemv_pair,   // gate-input GEMV fused with the router
    sigmoid_gate,     // sigmoid gate + scale
    expert_rows,      // expert-row q8_1 quantization
    q8p_gate,         // T=4 Q8P chain, gate projection
    q8p_up,           // T=4 Q8P chain, up projection
    q8p_down,         // T=4 Q8P chain, down projection
    fused_down,       // T<=3 fused SwiGLU + quantization + down projection (opt-in: BASALT_LAUNCH_MARKS_FUSED_LAYER)
    kCount
};
const char* mark_kernel_name(MarkKernel k);

struct LaunchMarkArgs {
    unsigned long long* rows;
    unsigned long long* ctr;
    int label;
    int base;    // row base of the label
    int cbase;   // counter base of the label
    int stride;  // fixed CTA stride of the label (>= its max grid)
    int ring;    // launches kept per label
};

bool launch_marks_on();
void launch_marks_init();  // allocate before any graph capture
void launch_marks_dump();           // write the CSV and the summary

/// The mark arguments of one launch of `kid` with `grid` CTAs - `rows == nullptr` when not recording.
LaunchMarkArgs launch_mark_args(MarkKernel kid, int grid);

/// Sets the kernel id the marked launches inside its lifetime report (nested tags restore the previous one).
class LaunchMarkTag {
public:
    explicit LaunchMarkTag(MarkKernel k);
    ~LaunchMarkTag();
    LaunchMarkTag(const LaunchMarkTag&) = delete;
    LaunchMarkTag& operator=(const LaunchMarkTag&) = delete;

private:
    MarkKernel prev_;
};

/// The kernel id of the enclosing tag scope (the q8p pair's default when none is set).
MarkKernel launch_mark_tag();

/// Sets the (instance, layer, T) namespace of the launches inside its lifetime (no-op when the flag is off).
class LaunchMarkScope {
public:
    LaunchMarkScope(int layer, int n);
    ~LaunchMarkScope();
    LaunchMarkScope(const LaunchMarkScope&) = delete;
    LaunchMarkScope& operator=(const LaunchMarkScope&) = delete;

private:
    int prev_ns_ = -1;
    bool active_ = false;
};

/// Whether a mark namespace is active (the launch wrappers then pick their marked instantiation).
bool launch_mark_active();

}  // namespace basalt::kernels

#if defined(__CUDACC__)
// The mark helpers, shared by every instrumented kernel.  k lives in thread 0's own register: a PDL-overlapped
// next launch of the same kernel may advance the counter early, but never this thread's copy.
namespace basalt::kernels {

__device__ __forceinline__ unsigned long long lm_timer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}
__device__ __forceinline__ unsigned lm_cta() {
    // the CTA's linear id: 2-D launches (the Q8P chain's (columns, tiles), the sigmoid's (x, tokens)) must not collide
    return blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
}
__device__ __forceinline__ unsigned long long* lm_row(const LaunchMarkArgs& m, unsigned long long k) {
    // ring is a power of two (kRing): a mask, not a 64-bit modulo
    return m.rows + ((size_t) m.base + ((size_t) (k & (unsigned long long) (m.ring - 1))) * m.stride + lm_cta()) * 3;
}
__device__ __forceinline__ void lm_enter(const LaunchMarkArgs& m, unsigned long long& k) {
    if (threadIdx.x != 0) return;
    unsigned long long* c = m.ctr + (size_t) m.cbase + lm_cta();
    k = *c;
    *c = k + 1;
    unsigned long long* row = lm_row(m, k);
    row[1] = lm_timer();
    row[0] = k + 1;  // the commit: 0 means never written
}
__device__ __forceinline__ void lm_exit(const LaunchMarkArgs& m, unsigned long long k) {
    if (threadIdx.x != 0) return;
    lm_row(m, k)[2] = lm_timer();
}

}  // namespace basalt::kernels
#endif
