// src/models/qwen4exp/prefill/gr_split.inc - H4's two-card split of the hc up-mix, integrated into the engine.
//
// Test feature, off by default (BASALT_GR_SPLIT=1):
//   BASALT_GR_SPLIT=1          turn it on
//   BASALT_GR_SPLIT_LAYER=12   which layer(s) split: "12", "12,20,28", or "all"/-1 (default 12)
//   BASALT_GR_SPLIT_RATIO=0.3  share of the Y tiles on the helper card (default 0.30, the H4 optimum)
//   BASALT_GR_SPLIT_CHECK=1    bitwise check of every split output against the full run (slow, test only)
//   BASALT_GR_SPLIT_STATS=1    one timing line per split
//
// The Y axis of gr_up_mix_q_kernel is cut by token rows: the main card runs tiles [0, total - s) with y_base 0, the
// helper card [total - s, total) with y_base total - s (s = round(ratio * total), from the real grid).  The helper's
// input rows are staged D2H -> pinned -> H2D and its output rows back the same way, all asynchronous and overlapped
// with the main card's kernel; the engine stream waits only on the final copy before the next kernel reads the
// outputs.  Buffers (device, pinned, streams, events) are allocated once and reused across layers and chunks.
// When anything cannot be set up the caller runs the ordinary full path; a failure after the launches syncs both
// cards first, so the full run overwrites the outputs with nothing of the split still pending.
namespace grs {

struct Cfg {
    bool on = false;
    std::vector<int> layers;
    double ratio = 0.30;
    bool check = false, stats = false;
};

inline Cfg read_cfg() {
    Cfg c;
    const char* e = std::getenv("BASALT_GR_SPLIT");
    c.on = e != nullptr && e[0] == '1';
    e = std::getenv("BASALT_GR_SPLIT_LAYER");
    const std::string list = e != nullptr ? e : "12";
    if (list == "all" || list == "-1") {
        c.layers.push_back(-1);
    } else {
        for (size_t at = 0; at < list.size();) {
            size_t end = list.find(',', at);
            if (end == std::string::npos) end = list.size();
            c.layers.push_back(std::atoi(list.substr(at, end - at).c_str()));
            at = end + 1;
        }
    }
    e = std::getenv("BASALT_GR_SPLIT_RATIO");
    if (e != nullptr) c.ratio = std::atof(e);
    e = std::getenv("BASALT_GR_SPLIT_CHECK");
    c.check = e != nullptr && e[0] == '1';
    e = std::getenv("BASALT_GR_SPLIT_STATS");
    c.stats = e != nullptr && e[0] == '1';
    return c;
}
inline const Cfg& cfg() {
    static const Cfg c = read_cfg();
    return c;
}
inline bool layer_on(int64_t l) {
    const Cfg& c = cfg();
    if (!c.on) return false;
    for (int v : c.layers)
        if (v < 0 || (int64_t) v == l) return true;
    return false;
}
inline void note_once(const char* why, int64_t layer) {
    static std::atomic<int> left{8};
    if (left.fetch_sub(1) > 0) std::fprintf(stderr, "[GRS] layer %lld: %s\n", (long long) layer, why);
}

// The reusable state of the split: buffers for the longest chunk seen, one stream per card plus a copy stream on
// the main card, and the events that keep consecutive splits off each other's shared staging buffers.
struct Runtime {
    std::mutex mu;
    bool ready = false, failed = false;
    int main_dev = -1, helper_dev = -1;
    int64_t cap = 0;   // token rows the buffers hold
    bool cap_mx = false;
    // the helper card's copies of everything the kernel reads, and where its outputs go
    int8_t *lq = nullptr, *wq = nullptr;
    float *ls = nullptr, *rs = nullptr, *w = nullptr, *mx = nullptr;
    uint16_t *R = nullptr, *m16 = nullptr, *mh = nullptr;
    void* ws = nullptr;
    // pinned host: the staged rows in and out, the reference images (check), the weights (once)
    uint8_t *in = nullptr, *out = nullptr, *ref = nullptr, *wp = nullptr;
    size_t in_bytes = 0, out_bytes = 0, wq_n = 0, ws_n = 0, wn_n = 0;
    size_t off_ls = 0, off_R = 0, off_rs = 0, off_m16 = 0, off_mh = 0, off_mx = 0;
    cudaStream_t hs = nullptr, copy = nullptr;
    cudaEvent_t e_in_ready = nullptr, e_in_done = nullptr, e_hs = nullptr, e_copy = nullptr;
    cudaEvent_t t_m0 = nullptr, t_m1 = nullptr, t_cin0 = nullptr, t_cin1 = nullptr, t_cout0 = nullptr, t_cout1 = nullptr;
    cudaEvent_t t_hin0 = nullptr, t_hin1 = nullptr, t_hk0 = nullptr, t_hk1 = nullptr, t_hout1 = nullptr;
    // the split's timings, summed over its calls
    double st_main = 0, st_help = 0, st_in_d2h = 0, st_in_h2d = 0, st_out_d2h = 0, st_out_h2d = 0, st_wall = 0;
    int64_t calls = 0, bad = 0;
    // the weights last staged: each half of each layer has its own up rows, scales and norm weights
    const void *last_wq = nullptr, *last_ws = nullptr, *last_w = nullptr;
    bool last_f8 = false;
};

inline Runtime& rt() {
    static Runtime r;
    return r;
}

inline double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline void ev_ms(cudaEvent_t a, cudaEvent_t b, double& acc) {
    float ms = 0.0f;
    if (a != nullptr && b != nullptr && cudaEventElapsedTime(&ms, a, b) == cudaSuccess) acc += (double) ms;
}
inline bool wait_event(cudaStream_t s, cudaEvent_t e) {
    if (cudaStreamWaitEvent(s, e, 0) == cudaSuccess) return true;
    (void) cudaGetLastError();
    return false;   // an event never recorded is complete, so a wait that cannot be queued is skippable
}
inline long long diff_bytes(const uint8_t* a, const uint8_t* b, size_t n) {
    long long bad = 0;
    for (size_t i = 0; i < n; ++i) bad += a[i] != b[i];
    return bad;
}

// restores the calling thread's device however the scope is left (the engine's thread must end on its own card)
struct CurrentDevice {
    int dev = 0;
    CurrentDevice() { cudaGetDevice(&dev); }
    ~CurrentDevice() { cudaSetDevice(dev); }
    CurrentDevice(const CurrentDevice&) = delete;
    CurrentDevice& operator=(const CurrentDevice&) = delete;
};

// drops every buffer, stream and event; the caller has synced what it needs
inline void free_all(Runtime& r) {
    if (r.hs != nullptr) cudaStreamSynchronize(r.hs);
    if (r.copy != nullptr) cudaStreamSynchronize(r.copy);
    cudaFree(r.lq); cudaFree(r.wq); cudaFree(r.ls); cudaFree(r.rs); cudaFree(r.w); cudaFree(r.mx);
    cudaFree(r.R); cudaFree(r.m16); cudaFree(r.mh);
    if (r.ws != nullptr) cudaFree(r.ws);
    cudaFreeHost(r.in); cudaFreeHost(r.out); cudaFreeHost(r.ref); cudaFreeHost(r.wp);
    if (r.hs != nullptr) cudaStreamDestroy(r.hs);
    if (r.copy != nullptr) cudaStreamDestroy(r.copy);
    cudaEvent_t evs[] = {r.e_in_ready, r.e_in_done, r.e_hs, r.e_copy, r.t_m0, r.t_m1, r.t_cin0, r.t_cin1, r.t_cout0,
                         r.t_cout1, r.t_hin0, r.t_hin1, r.t_hk0, r.t_hk1, r.t_hout1};
    for (cudaEvent_t e : evs)
        if (e != nullptr) cudaEventDestroy(e);
    r.hs = r.copy = nullptr;
    r.e_in_ready = r.e_in_done = r.e_hs = r.e_copy = nullptr;
    r.t_m0 = r.t_m1 = r.t_cin0 = r.t_cin1 = r.t_cout0 = r.t_cout1 = nullptr;
    r.t_hin0 = r.t_hin1 = r.t_hk0 = r.t_hk1 = r.t_hout1 = nullptr;
    r.lq = r.wq = nullptr; r.ls = r.rs = r.w = r.mx = nullptr; r.R = r.m16 = r.mh = nullptr; r.ws = nullptr;
    r.in = r.out = r.ref = r.wp = nullptr;
    r.wq_n = r.ws_n = r.wn_n = 0;
    r.last_wq = r.last_ws = r.last_w = nullptr;
    r.cap = 0; r.cap_mx = false; r.ready = false;
    (void) cudaGetLastError();
}

// (Re)allocates for T token rows; the current device is restored before returning.
inline bool ensure(Runtime& r, int64_t T, bool need_mx, bool check) {
    if (r.failed) return false;
    int cur = 0;
    cudaGetDevice(&cur);
    int nd = 0;
    cudaGetDeviceCount(&nd);
    if (nd < 2) { r.failed = true; return false; }
    if (r.ready && T <= r.cap && (!need_mx || r.cap_mx)) return true;
    free_all(r);
    r.main_dev = cur;
    r.helper_dev = (cur + 1) % nd;
    cudaSetDevice(r.main_dev);
    bool ok = cudaStreamCreateWithFlags(&r.copy, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreate(&r.e_in_ready) == cudaSuccess && cudaEventCreate(&r.e_in_done) == cudaSuccess &&
              cudaEventCreate(&r.e_copy) == cudaSuccess;
    if (cfg().stats || cfg().check)
        ok = ok && cudaEventCreate(&r.t_m0) == cudaSuccess && cudaEventCreate(&r.t_m1) == cudaSuccess &&
             cudaEventCreate(&r.t_cin0) == cudaSuccess && cudaEventCreate(&r.t_cin1) == cudaSuccess &&
             cudaEventCreate(&r.t_cout0) == cudaSuccess && cudaEventCreate(&r.t_cout1) == cudaSuccess;
    cudaSetDevice(r.helper_dev);
    ok = ok && cudaStreamCreateWithFlags(&r.hs, cudaStreamNonBlocking) == cudaSuccess;   // e_hs is recorded there
    ok = ok && cudaEventCreate(&r.e_hs) == cudaSuccess;
    if (cfg().stats || cfg().check)
        ok = ok && cudaEventCreate(&r.t_hin0) == cudaSuccess && cudaEventCreate(&r.t_hin1) == cudaSuccess &&
             cudaEventCreate(&r.t_hk0) == cudaSuccess && cudaEventCreate(&r.t_hk1) == cudaSuccess &&
             cudaEventCreate(&r.t_hout1) == cudaSuccess;
    auto dalloc = [&](void** p, size_t bytes) {
        if (ok) ok = cudaMalloc(p, bytes ? bytes : 1) == cudaSuccess;
    };
    dalloc((void**) &r.lq, (size_t) T * LR);
    dalloc((void**) &r.R, (size_t) T * D * 2);
    dalloc((void**) &r.ls, (size_t) T * 4);
    dalloc((void**) &r.rs, (size_t) T * HC * 4);
    dalloc((void**) &r.m16, (size_t) T * N * 2);
    dalloc((void**) &r.mh, (size_t) T * N * 2);
    if (need_mx) dalloc((void**) &r.mx, (size_t) T * N * 4);
    r.off_ls = (size_t) T * LR;                    // sections, in bytes: lq | ls | R | rs
    r.off_R = r.off_ls + (size_t) T * 4;
    r.off_rs = r.off_R + (size_t) T * D * 2;
    r.in_bytes = r.off_rs + (size_t) T * HC * 4;
    r.off_m16 = 0;
    r.off_mh = (size_t) T * N * 2;
    r.off_mx = r.off_mh + (size_t) T * N * 2;
    r.out_bytes = r.off_mx + (need_mx ? (size_t) T * N * 4 : 0);
    ok = ok && cudaHostAlloc((void**) &r.in, r.in_bytes, cudaHostAllocDefault) == cudaSuccess;
    ok = ok && cudaHostAlloc((void**) &r.out, r.out_bytes, cudaHostAllocDefault) == cudaSuccess;
    if (check) ok = ok && cudaHostAlloc((void**) &r.ref, r.out_bytes, cudaHostAllocDefault) == cudaSuccess;
    (void) cudaGetLastError();
    if (!ok) {
        free_all(r);
        r.failed = true;
        cudaSetDevice(cur);
        return false;
    }
    r.cap = T;
    r.cap_mx = need_mx;
    r.ready = true;
    cudaSetDevice(cur);
    return true;
}

// The weights the kernel reads (constant across calls) go to the helper card once per allocation set.
template <bool F8>
inline bool stage_weights(Runtime& r, const int8_t* wq, const void* ws_, const float* w, cudaStream_t stream) {
    if (r.wq != nullptr && r.last_wq == (const void*) wq && r.last_ws == ws_ && r.last_w == (const void*) w &&
        r.last_f8 == F8)
        return true;
    const CurrentDevice dev0;
    cudaSetDevice(r.main_dev);
    r.wq_n = (size_t) D * LR;
    r.ws_n = F8 ? (size_t) D * 2 : (size_t) D * 4;
    r.wn_n = (size_t) HC * N * 4;
    bool ok = r.wp != nullptr || cudaHostAlloc((void**) &r.wp, r.wq_n + r.ws_n + r.wn_n, cudaHostAllocDefault) == cudaSuccess;
    ok = ok && cudaMemcpyAsync(r.wp, wq, r.wq_n, cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
         cudaMemcpyAsync(r.wp + r.wq_n, ws_, r.ws_n, cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
         cudaMemcpyAsync(r.wp + r.wq_n + r.ws_n, w, r.wn_n, cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
         cudaStreamSynchronize(stream) == cudaSuccess;
    cudaSetDevice(r.helper_dev);
    ok = ok && (r.wq != nullptr || cudaMalloc((void**) &r.wq, r.wq_n) == cudaSuccess) &&
         (r.ws != nullptr || cudaMalloc(&r.ws, r.ws_n) == cudaSuccess) &&
         (r.w != nullptr || cudaMalloc((void**) &r.w, r.wn_n) == cudaSuccess);
    ok = ok && cudaMemcpyAsync(r.wq, r.wp, r.wq_n, cudaMemcpyHostToDevice, r.hs) == cudaSuccess &&
         cudaMemcpyAsync(r.ws, r.wp + r.wq_n, r.ws_n, cudaMemcpyHostToDevice, r.hs) == cudaSuccess &&
         cudaMemcpyAsync(r.w, r.wp + r.wq_n + r.ws_n, r.wn_n, cudaMemcpyHostToDevice, r.hs) == cudaSuccess &&
         cudaStreamSynchronize(r.hs) == cudaSuccess;
    (void) cudaGetLastError();
    if (ok) { r.last_wq = wq; r.last_ws = ws_; r.last_w = w; r.last_f8 = F8; }
    return ok;
}

// One split of layer `layer`'s hc up-mix.  False: nothing was left pending and the caller runs the full path.
template <bool F8, bool ILP>
bool run(int64_t layer, const float* lo, int8_t* lq, float* ls, const int8_t* wq, const void* ws_, const uint16_t* R,
         const float* rs, const float* w, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T,
         cudaStream_t stream) {
    if (!layer_on(layer)) return false;
    const int64_t total = (T + UM_BM - 1) / UM_BM;
    if (T <= 0 || total < 2) return false;
    const CurrentDevice dev0;
    {
        static bool once = false;
        if (!once) {
            once = true;
            const Cfg& c = cfg();
            std::fprintf(stderr, "[GRS] on=%d, %zu layer entries, ratio %.2f, check %d, stats %d\n", (int) c.on,
                         c.layers.size(), c.ratio, (int) c.check, (int) c.stats);
        }
    }
    Runtime& r = rt();
    std::lock_guard<std::mutex> lk(r.mu);
    if (!ensure(r, T, mixed != nullptr, cfg().check)) { note_once("the helper card's buffers could not be made: full path", layer); return false; }
    if (!stage_weights<F8>(r, wq, ws_, w, stream)) { note_once("the weights could not be staged: full path", layer); return false; }
    int s = (int) std::llround(cfg().ratio * (double) total);
    s = std::max(1, std::min((int) total - 1, s));
    const int y0 = (int) total - s;
    const int64_t rows0 = T - (int64_t) y0 * UM_BM;
    if (rows0 <= 0) { note_once("no helper rows: full path", layer); return false; }
    const bool timed = cfg().stats || cfg().check;
    const double t_wall = now_ms();
    bool ok = true;
    // consecutive splits share the staging buffers: each stream waits for the other side's last use of them
    ok = ok && wait_event(r.copy, r.e_hs);
    ok = ok && wait_event(r.hs, r.e_copy);

    gr_silu_q_kernel<F8><<<(unsigned) ((T + 7) / 8), 256, 0, stream>>>(lo, lq, ls, T);
    ok = ok && cudaGetLastError() == cudaSuccess;

    if (cfg().check) {   // the full run's images first, to compare the split against them afterwards
        gr_up_mix_q_kernel<F8, ILP><<<dim3((unsigned) (N / UM_BD), (unsigned) total), 256, UM_SMEM, stream>>>(
            lq, ls, wq, ws_, R, rs, w, mixed, mixed16, mixed_h, T, 0);
        ok = ok && cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(stream) == cudaSuccess;
        if (ok && mixed16) ok = cudaMemcpy(r.ref + r.off_m16, mixed16, (size_t) T * N * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
        if (ok && mixed_h) ok = cudaMemcpy(r.ref + r.off_mh, mixed_h, (size_t) T * N * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
        if (ok && mixed) ok = cudaMemcpy(r.ref + r.off_mx, mixed, (size_t) T * N * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    }

    // ---- the helper's input rows: D2H on the main card's copy stream, then H2D on the helper
    ok = ok && cudaEventRecord(r.e_in_ready, stream) == cudaSuccess && wait_event(r.copy, r.e_in_ready);
    if (ok && timed) ok = cudaEventRecord(r.t_cin0, r.copy) == cudaSuccess;
    if (ok)
        ok = cudaMemcpyAsync(r.in, lq + (size_t) y0 * UM_BM * LR, (size_t) rows0 * LR, cudaMemcpyDeviceToHost, r.copy) == cudaSuccess &&
             cudaMemcpyAsync(r.in + r.off_ls, ls + (size_t) y0 * UM_BM, (size_t) rows0 * 4, cudaMemcpyDeviceToHost, r.copy) == cudaSuccess &&
             cudaMemcpyAsync(r.in + r.off_R, R + (size_t) y0 * UM_BM * D, (size_t) rows0 * D * 2, cudaMemcpyDeviceToHost, r.copy) == cudaSuccess &&
             cudaMemcpyAsync(r.in + r.off_rs, rs + (size_t) y0 * UM_BM * HC, (size_t) rows0 * HC * 4, cudaMemcpyDeviceToHost, r.copy) == cudaSuccess;
    if (ok && timed) ok = cudaEventRecord(r.t_cin1, r.copy) == cudaSuccess;
    if (ok) ok = cudaEventRecord(r.e_in_done, r.copy) == cudaSuccess;

    // ---- the main card's share, at once with all of the helper's staging
    if (ok) {
        if (timed) ok = cudaEventRecord(r.t_m0, stream) == cudaSuccess;
        gr_up_mix_q_kernel<F8, ILP><<<dim3((unsigned) (N / UM_BD), (unsigned) y0), 256, UM_SMEM, stream>>>(
            lq, ls, wq, ws_, R, rs, w, mixed, mixed16, mixed_h, T, 0);
        ok = ok && cudaGetLastError() == cudaSuccess;
        if (timed) ok = ok && cudaEventRecord(r.t_m1, stream) == cudaSuccess;
    }
    cudaSetDevice(r.helper_dev);
    ok = ok && wait_event(r.hs, r.e_in_done);
    if (ok) {
        if (timed) ok = cudaEventRecord(r.t_hin0, r.hs) == cudaSuccess;
        ok = cudaMemcpyAsync(r.lq + (size_t) y0 * UM_BM * LR, r.in, (size_t) rows0 * LR, cudaMemcpyHostToDevice, r.hs) == cudaSuccess &&
             cudaMemcpyAsync(r.ls + (size_t) y0 * UM_BM, r.in + r.off_ls, (size_t) rows0 * 4, cudaMemcpyHostToDevice, r.hs) == cudaSuccess &&
             cudaMemcpyAsync(r.R + (size_t) y0 * UM_BM * D, r.in + r.off_R, (size_t) rows0 * D * 2, cudaMemcpyHostToDevice, r.hs) == cudaSuccess &&
             cudaMemcpyAsync(r.rs + (size_t) y0 * UM_BM * HC, r.in + r.off_rs, (size_t) rows0 * HC * 4, cudaMemcpyHostToDevice, r.hs) == cudaSuccess;
        if (timed) ok = ok && cudaEventRecord(r.t_hin1, r.hs) == cudaSuccess && cudaEventRecord(r.t_hk0, r.hs) == cudaSuccess;
        gr_up_mix_q_kernel<F8, ILP><<<dim3((unsigned) (N / UM_BD), (unsigned) s), 256, UM_SMEM, r.hs>>>(
            r.lq, r.ls, r.wq, r.ws, r.R, r.rs, r.w, r.mx, r.m16, r.mh, T, y0);
        ok = ok && cudaGetLastError() == cudaSuccess;
        if (timed) ok = ok && cudaEventRecord(r.t_hk1, r.hs) == cudaSuccess;
        if (mixed16) ok = ok && cudaMemcpyAsync(r.out + r.off_m16, r.m16 + (size_t) y0 * UM_BM * N, (size_t) rows0 * N * 2, cudaMemcpyDeviceToHost, r.hs) == cudaSuccess;
        if (mixed_h) ok = ok && cudaMemcpyAsync(r.out + r.off_mh, r.mh + (size_t) y0 * UM_BM * N, (size_t) rows0 * N * 2, cudaMemcpyDeviceToHost, r.hs) == cudaSuccess;
        if (mixed) ok = ok && cudaMemcpyAsync(r.out + r.off_mx, r.mx + (size_t) y0 * UM_BM * N, (size_t) rows0 * N * 4, cudaMemcpyDeviceToHost, r.hs) == cudaSuccess;
        if (timed) ok = ok && cudaEventRecord(r.t_hout1, r.hs) == cudaSuccess;
        ok = ok && cudaEventRecord(r.e_hs, r.hs) == cudaSuccess;
    }
    // ---- the helper's output rows back to the main card's buffers (rows the main kernel does not write)
    cudaSetDevice(r.main_dev);
    ok = ok && wait_event(r.copy, r.e_hs);
    if (ok) {
        if (timed) ok = cudaEventRecord(r.t_cout0, r.copy) == cudaSuccess;
        if (mixed16) ok = ok && cudaMemcpyAsync(mixed16 + (size_t) y0 * UM_BM * N, r.out + r.off_m16, (size_t) rows0 * N * 2, cudaMemcpyHostToDevice, r.copy) == cudaSuccess;
        if (mixed_h) ok = ok && cudaMemcpyAsync(mixed_h + (size_t) y0 * UM_BM * N, r.out + r.off_mh, (size_t) rows0 * N * 2, cudaMemcpyHostToDevice, r.copy) == cudaSuccess;
        if (mixed) ok = ok && cudaMemcpyAsync(mixed + (size_t) y0 * UM_BM * N, r.out + r.off_mx, (size_t) rows0 * N * 4, cudaMemcpyHostToDevice, r.copy) == cudaSuccess;
        if (timed) ok = ok && cudaEventRecord(r.t_cout1, r.copy) == cudaSuccess;
        ok = ok && cudaEventRecord(r.e_copy, r.copy) == cudaSuccess && wait_event(stream, r.e_copy);
    }
    if (!ok) {   // nothing may still be writing the outputs while the full path overwrites them
        const cudaError_t e = cudaGetLastError();
        cudaStreamSynchronize(stream);
        cudaStreamSynchronize(r.copy);
        cudaSetDevice(r.helper_dev);
        cudaStreamSynchronize(r.hs);
        cudaSetDevice(dev0.dev);
        (void) cudaGetLastError();
        static std::atomic<int> left{8};
        if (left.fetch_sub(1) > 0)
            std::fprintf(stderr, "[GRS] layer %lld: the split's copies or launches failed (%s): full path\n",
                         (long long) layer, cudaGetErrorString(e));
        return false;
    }
    ++r.calls;
    if (timed) {
        cudaStreamSynchronize(stream);
        cudaStreamSynchronize(r.copy);
        cudaSetDevice(r.helper_dev);
        cudaStreamSynchronize(r.hs);
        cudaSetDevice(dev0.dev);
        double c_main = 0, c_help = 0, c_in0 = 0, c_in1 = 0, c_out0 = 0, c_out1 = 0;
        ev_ms(r.t_m0, r.t_m1, c_main);
        ev_ms(r.t_hk0, r.t_hk1, c_help);
        ev_ms(r.t_cin0, r.t_cin1, c_in0);
        ev_ms(r.t_hin0, r.t_hin1, c_in1);
        ev_ms(r.t_hk1, r.t_hout1, c_out0);
        ev_ms(r.t_cout0, r.t_cout1, c_out1);
        r.st_main += c_main; r.st_help += c_help; r.st_in_h2d += c_in1; r.st_out_d2h += c_out0; r.st_out_h2d += c_out1;
        const double wall = now_ms() - t_wall;
        r.st_wall += wall;
        long long bad = -1;
        if (cfg().check) {
            bad = 0;
            // whole images, both cards' ranges: the engine's buffers against the full run's
            auto cmp = [&](const char* what, const void* dev, size_t ref_off, size_t bytes, size_t elem) {
                size_t done = 0;
                long long first = -1;
                while (done < bytes) {
                    const size_t n = std::min(r.out_bytes, bytes - done);
                    if (cudaMemcpy(r.out, (const uint8_t*) dev + done, n, cudaMemcpyDeviceToHost) != cudaSuccess) return;
                    for (size_t i = 0; i < n; i += elem)
                        if (std::memcmp(r.out + i, r.ref + ref_off + done + i, elem) != 0) {
                            ++bad;
                            if (first < 0) {
                                first = (long long) ((done + i) / elem);
                                unsigned got = 0, want = 0;
                                std::memcpy(&got, r.out + i, std::min<size_t>(elem, 4));
                                std::memcpy(&want, r.ref + ref_off + done + i, std::min<size_t>(elem, 4));
                                std::fprintf(stderr, "[GRS]   %s at %lld: got 0x%08x want 0x%08x\n", what, first, got,
                                             want);
                            }
                        }
                    done += n;
                }
                if (first >= 0)
                    std::fprintf(stderr, "[GRS]   %s: first mismatch at element %lld (row %lld, col %lld)\n", what,
                                 first, first / N, first % N);
            };
            if (mixed16) cmp("mixed16", mixed16, r.off_m16, (size_t) T * N * 2, 2);
            if (mixed_h) cmp("mixed_h", mixed_h, r.off_mh, (size_t) T * N * 2, 2);
            if (mixed) cmp("mixed", mixed, r.off_mx, (size_t) T * N * 4, 4);
            if (bad != 0) r.bad += (int64_t) bad;
        }
        std::fprintf(stderr,
                     "[GRS] layer %lld %s: s=%d/%lld, main %.2f ms, helper %.2f ms, in %.2f+%.2f, out %.2f+%.2f, wall %.2f ms%s\n",
                     (long long) layer, F8 ? "F8" : "i8", s, (long long) total, c_main, c_help, c_in0, c_in1, c_out0,
                     c_out1, wall,
                     cfg().check ? (bad == 0 ? ", check pass" : ", CHECK FAIL") : "");
    }
    return true;
}

}  // namespace grs
