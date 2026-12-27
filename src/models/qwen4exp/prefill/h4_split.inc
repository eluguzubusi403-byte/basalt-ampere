// src/models/qwen4exp/prefill/h4_split.inc - H4's two-GPU split harness of gr_up_mix_q_kernel, inside this TU and
// test-only (--test-gr-up-split).  No production path changes.
//
// On the first matching gr_up_mix_q launch the harness
//   1. takes the call's real arguments (int8 activations and their row scales, the 8-bit hc up rows and their scales,
//      the residual rows R, their row scales rs, the norm weights w, and the output images) - nothing is synthesized;
//   2. gives each card its own stream (the engine's own stream on the main card, a second stream there for the staged
//      host copies, one stream on the helper card) and allocates one pinned host buffer per direction, once;
//   3. runs the same kernel on both cards at once, the helper taking the tail of the Y axis (y_base),
//      GPU0/helper: y_base = total - s, grid.y = s;  GPU1/main: y_base = 0, grid.y = total - s;
//   4. stages the helper's input rows to it through pinned memory and its output rows back into the main card's
//      buffers, overlapping both with the main card's kernel, and times every stage with that device's events plus
//      the host clock;
//   5. checks each split output against the full run's, bitwise;
//   6. prints one row per split and exits (unless --test-gr-up-no-exit).
//
// Devices: the main card is the one the call's buffers live on (the engine's device); the helper is the other
// visible card (--test-gr-up-helper overrides).  Tiles are Y tiles of UM_BM token rows, so the split is by tokens.
namespace h4 {

using basalt::core::diagnostics;
using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
inline size_t align256(size_t n) { return (n + 255) & ~(size_t) 255; }

// The engine's stdout is the bench's request protocol: the harness reports on stderr (the engine's log) and, when
// BASALT_H4_OUT names a file, appends the same lines there.
inline void say(const char* fmt, ...) {
    static std::FILE* out = nullptr;
    static bool opened = false;
    if (!opened) {
        opened = true;
        const char* p = std::getenv("BASALT_H4_OUT");
        if (p != nullptr && p[0] != '\0') out = std::fopen(p, "a");
    }
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    const int n = std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    const size_t len = n > 0 ? std::min((size_t) n, sizeof buf - 1) : 0;
    std::fwrite(buf, 1, len, stderr);
    std::fflush(stderr);
    if (out != nullptr) {
        std::fwrite(buf, 1, len, out);
        std::fflush(out);
    }
}

struct Row {
    int s = 0;   // tiles on the helper card
    double main_ms = 0, helper_ms = 0;                    // kernel time, per card
    double in_d2h = 0, in_h2d = 0, out_d2h = 0, out_h2d = 0;   // staged transfers
    double wall = 0, wait = 0;                            // host clock: whole pass, and its final waits
    long long bad = -1;                                  // mismatched output elements
    int errors = 0, reps = 0;
    bool checked = false, pass = false;
    double compute() const { return main_ms > helper_ms ? main_ms : helper_ms; }
    double transfers() const { return in_d2h + in_h2d + out_d2h + out_h2d; }
};

struct DevInfo {
    int id = -1;
    std::string name;
    size_t free0 = 0, free_min = 0, total = 0;
};

inline bool dev_info(DevInfo& d) {
    cudaDeviceProp p{};
    if (cudaSetDevice(d.id) != cudaSuccess) return false;
    if (cudaGetDeviceProperties(&p, d.id) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    d.name = p.name;
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    d.free0 = d.free_min = f;
    d.total = t;
    return true;
}

inline void* dev_alloc(DevInfo& d, size_t bytes, const char* what) {
    cudaSetDevice(d.id);
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, bytes ? bytes : 1);
    if (e != cudaSuccess) {
        say("[H4] cudaMalloc %s (%zu B) on device %d failed: %s\n", what, bytes, d.id, cudaGetErrorString(e));
        (void) cudaGetLastError();
        return nullptr;
    }
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) == cudaSuccess && f < d.free_min) d.free_min = f;
    return p;
}

struct Cleanup {
    std::vector<std::pair<int, void*>> dev;
    std::vector<void*> host;
    ~Cleanup() {
        for (size_t i = 0; i < dev.size(); ++i) {
            cudaSetDevice(dev[i].first);
            cudaFree(dev[i].second);
        }
        for (size_t i = 0; i < host.size(); ++i) cudaFreeHost(host[i]);
    }
    void* dev_add(int d, void* p) {
        if (p) dev.push_back(std::make_pair(d, p));
        return p;
    }
    void* host_add(void* p) {
        if (p) host.push_back(p);
        return p;
    }
};

inline void* pin_alloc(size_t bytes) {
    void* p = nullptr;
    if (cudaHostAlloc(&p, bytes ? bytes : 1, cudaHostAllocDefault) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    return p;
}

template <class T>
inline long long diff(const T* a, const T* b, size_t n) {
    long long bad = 0;
    for (size_t i = 0; i < n; ++i) bad += a[i] != b[i];
    return bad;
}

inline void event_ms(cudaEvent_t a, cudaEvent_t b, double& acc) {
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, a, b) == cudaSuccess) acc += (double) ms;
}

// wait for e on s; if the runtime refuses a cross-device wait, the host waits instead (same dependency, later)
inline bool wait_event(cudaStream_t s, cudaEvent_t e) {
    if (cudaStreamWaitEvent(s, e, 0) == cudaSuccess) return true;
    (void) cudaGetLastError();
    return cudaEventSynchronize(e) == cudaSuccess;
}

inline std::vector<int> ratios_for(int64_t total) {
    const auto& cfg = diagnostics().gr_up_split;
    std::vector<int> out;
    if (cfg.tiles.empty()) {
        // the H4 matrix scaled to this Y axis (0, ~16, 18, 20, 22, 24, 28 of 33) plus both single-card ends
        static const double frac[] = {0.0, 0.485, 0.545, 0.606, 0.667, 0.727, 0.848, 1.0};
        for (double f : frac) out.push_back((int) std::llround(f * (double) total));
    } else {
        out = cfg.tiles;
    }
    std::vector<int> uniq;
    for (int v : out) {
        v = std::max(0, std::min((int) total, v));
        if (std::find(uniq.begin(), uniq.end(), v) == uniq.end()) uniq.push_back(v);
    }
    return uniq;
}

template <bool F8, bool ILP>
void run(const int8_t* lq, const float* ls, const int8_t* wq, const void* ws_, const uint16_t* R, const float* rs,
         const float* w, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, cudaStream_t stream) {
    auto& cfg = diagnostics().gr_up_split;
    if (!cfg.on) return;
    static bool done = false;
    static int calls = 0;
    if (done) return;
    if (calls++ < cfg.skip) return;
    done = true;

    const int64_t total = (T + UM_BM - 1) / UM_BM;
    if (T <= 0 || total <= 0) return;
    { int dv = -1; cudaGetDevice(&dv); say("[H4] device at entry: %d\n", dv); }

    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 2) {
        say("[H4] needs two CUDA devices\n");
        (void) cudaGetLastError();
        return;
    }
    int main_dev = 0;
    {
        cudaPointerAttributes at{};
        if (cudaPointerGetAttributes(&at, lq) == cudaSuccess && at.type == cudaMemoryTypeDevice) main_dev = at.device;
        else {
            (void) cudaGetLastError();
            cudaGetDevice(&main_dev);
        }
    }
    const int helper_dev = cfg.helper >= 0 ? cfg.helper : (main_dev + 1) % n_dev;
    if (helper_dev == main_dev || helper_dev < 0 || helper_dev >= n_dev) {
        say("[H4] bad helper device %d (main %d)\n", helper_dev, main_dev);
        return;
    }

    say("\n[H4] gr_up_mix_q split harness: T=%lld, Y tiles=%lld x %d rows, main device %d, helper device %d, "
                "F8=%d ILP=%d\n",
                (long long) T, (long long) total, UM_BM, main_dev, helper_dev, (int) F8, (int) ILP);

    // the inputs of this call are complete once the engine's stream is
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        say("[H4] engine stream sync failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return;
    }
    cudaSetDevice(main_dev);
    cudaDeviceSynchronize();
    cudaSetDevice(helper_dev);
    cudaDeviceSynchronize();
    (void) cudaGetLastError();

    DevInfo dm, dh;
    dm.id = main_dev;
    dh.id = helper_dev;
    if (!dev_info(dm) || !dev_info(dh)) {
        say("[H4] device info failed\n");
        return;
    }
    say("[H4] main   %d: %s  free %zu MiB / %zu MiB\n[H4] helper %d: %s  free %zu MiB / %zu MiB\n", dm.id,
                dm.name.c_str(), dm.free0 >> 20, dm.total >> 20, dh.id, dh.name.c_str(), dh.free0 >> 20,
                dh.total >> 20);

    Cleanup fl;
    cudaStream_t copy = nullptr, hs = nullptr;
    cudaEvent_t m0 = nullptr, m1 = nullptr, c_in0 = nullptr, c_in1 = nullptr, c_out0 = nullptr, c_out1 = nullptr;
    cudaEvent_t h_in0 = nullptr, h_in1 = nullptr, h_k0 = nullptr, h_k1 = nullptr, h_out1 = nullptr;
    bool ok = true;
    auto fail = [&] {
        ok = false;
        say("[H4] setup failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        (void) cudaGetLastError();
    };

    cudaSetDevice(main_dev);
    ok = ok && cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking) == cudaSuccess;
    ok = ok && cudaEventCreate(&m0) == cudaSuccess && cudaEventCreate(&m1) == cudaSuccess;
    ok = ok && cudaEventCreate(&c_in0) == cudaSuccess && cudaEventCreate(&c_in1) == cudaSuccess;
    ok = ok && cudaEventCreate(&c_out0) == cudaSuccess && cudaEventCreate(&c_out1) == cudaSuccess;
    cudaSetDevice(helper_dev);
    ok = ok && cudaStreamCreateWithFlags(&hs, cudaStreamNonBlocking) == cudaSuccess;
    ok = ok && cudaEventCreate(&h_in0) == cudaSuccess && cudaEventCreate(&h_in1) == cudaSuccess;
    ok = ok && cudaEventCreate(&h_k0) == cudaSuccess && cudaEventCreate(&h_k1) == cudaSuccess;
    ok = ok && cudaEventCreate(&h_out1) == cudaSuccess;
    if (!ok) {
        fail();
        return;
    }

    // ---- the helper's copies of everything the kernel reads (the weights once, the rows per split)
    const size_t lq_n = (size_t) T * LR;              // int8/E4M3 rows
    const size_t R_n = (size_t) T * D;                // bf16 elements
    const size_t out_n = (size_t) T * N;              // elements of each output image
    const size_t wq_n = (size_t) D * LR;
    const size_t ws_n = F8 ? (size_t) D * 2 : (size_t) D * 4;
    const size_t wn_n = (size_t) HC * N * 4;
    int8_t* lq_h = (int8_t*) fl.dev_add(helper_dev, dev_alloc(dh, lq_n, "helper lq"));
    float* ls_h = (float*) fl.dev_add(helper_dev, dev_alloc(dh, (size_t) T * 4, "helper ls"));
    uint16_t* R_h = (uint16_t*) fl.dev_add(helper_dev, dev_alloc(dh, R_n * 2, "helper R"));
    float* rs_h = (float*) fl.dev_add(helper_dev, dev_alloc(dh, (size_t) T * HC * 4, "helper rs"));
    int8_t* wq_h = (int8_t*) fl.dev_add(helper_dev, dev_alloc(dh, wq_n, "helper wq"));
    void* ws_h = fl.dev_add(helper_dev, dev_alloc(dh, ws_n, "helper ws"));
    float* w_h = (float*) fl.dev_add(helper_dev, dev_alloc(dh, wn_n, "helper w"));
    uint16_t* m16_h = (uint16_t*) fl.dev_add(helper_dev, dev_alloc(dh, out_n * 2, "helper mixed16"));
    uint16_t* mh_h = (uint16_t*) fl.dev_add(helper_dev, dev_alloc(dh, out_n * 2, "helper mixed_h"));
    float* mx_h = mixed ? (float*) fl.dev_add(helper_dev, dev_alloc(dh, out_n * 4, "helper mixed")) : nullptr;
    if (!lq_h || !ls_h || !R_h || !rs_h || !wq_h || !ws_h || !w_h || !m16_h || !mh_h || (mixed && !mx_h)) {
        say("[H4] no room for the helper's buffers\n");
        return;
    }

    // ---- pinned host: in (rows), out (rows), ref (the full run's images), weights
    const size_t off_lq = 0;
    const size_t off_ls = align256(off_lq + lq_n);
    const size_t off_R = align256(off_ls + (size_t) T * 4);
    const size_t off_rs = align256(off_R + R_n * 2);
    const size_t in_bytes = align256(off_rs + (size_t) T * HC * 4);
    const size_t off_m16 = 0;
    const size_t off_mh = align256(off_m16 + out_n * 2);
    const size_t off_mx = align256(off_mh + out_n * 2);
    const size_t out_bytes = align256(off_mx + (mixed ? out_n * 4 : 0));
    uint8_t* in_pin = (uint8_t*) fl.host_add(pin_alloc(in_bytes));
    uint8_t* out_pin = (uint8_t*) fl.host_add(pin_alloc(out_bytes));
    uint8_t* ref_pin = (uint8_t*) fl.host_add(pin_alloc(out_bytes));
    uint8_t* w_pin = (uint8_t*) fl.host_add(pin_alloc(wq_n + ws_n + wn_n));
    if (!in_pin || !out_pin || !w_pin || (cfg.check && !ref_pin)) {
        say("[H4] no pinned host memory\n");
        return;
    }
    uint8_t* const in_lq = in_pin + off_lq;
    uint8_t* const in_ls = in_pin + off_ls;
    uint8_t* const in_R = in_pin + off_R;
    uint8_t* const in_rs = in_pin + off_rs;
    uint8_t* const out_m16 = out_pin + off_m16;
    uint8_t* const out_mh = out_pin + off_mh;
    uint8_t* const out_mx = out_pin + off_mx;
    uint8_t* const ref_m16 = ref_pin + off_m16;
    uint8_t* const ref_mh = ref_pin + off_mh;
    uint8_t* const ref_mx = ref_pin + off_mx;
    const size_t pinned_bytes = in_bytes + out_bytes + (cfg.check ? out_bytes : 0) + wq_n + ws_n + wn_n;

    // ---- the constant weights to the helper, once
    cudaSetDevice(main_dev);
    ok = ok && cudaMemcpyAsync(w_pin, wq, wq_n, cudaMemcpyDeviceToHost, copy) == cudaSuccess;
    ok = ok && cudaMemcpyAsync(w_pin + wq_n, ws_, ws_n, cudaMemcpyDeviceToHost, copy) == cudaSuccess;
    ok = ok && cudaMemcpyAsync(w_pin + wq_n + ws_n, w, wn_n, cudaMemcpyDeviceToHost, copy) == cudaSuccess;
    ok = ok && cudaStreamSynchronize(copy) == cudaSuccess;
    cudaSetDevice(helper_dev);
    ok = ok && cudaMemcpyAsync(wq_h, w_pin, wq_n, cudaMemcpyHostToDevice, hs) == cudaSuccess;
    ok = ok && cudaMemcpyAsync(ws_h, w_pin + wq_n, ws_n, cudaMemcpyHostToDevice, hs) == cudaSuccess;
    ok = ok && cudaMemcpyAsync(w_h, w_pin + wq_n + ws_n, wn_n, cudaMemcpyHostToDevice, hs) == cudaSuccess;
    ok = ok && cudaStreamSynchronize(hs) == cudaSuccess;
    if (!ok) {
        fail();
        return;
    }
    say("[H4] helper-resident: weights %.1f MiB, rows %.1f MiB; pinned %.1f MiB\n",
                (double) (wq_n + ws_n + wn_n) / 1048576.0,
                (double) (lq_n + R_n * 2 + (size_t) T * 4 + (size_t) T * HC * 4 + out_n * 2 * 2 +
                          (mixed ? out_n * 4 : 0)) /
                    1048576.0,
                (double) pinned_bytes / 1048576.0);

    // ---- the reference: the production launch (the full Y axis, y_base = 0) into the engine's own output buffers
    if (cfg.check) {
        cudaSetDevice(main_dev);
        gr_up_mix_q_kernel<F8, ILP>
            <<<dim3((unsigned) (N / UM_BD), (unsigned) total), 256, UM_SMEM, stream>>>(lq, ls, wq, ws_, R, rs, w, mixed,
                                                                                      mixed16, mixed_h, T, 0);
        ok = ok && cudaGetLastError() == cudaSuccess;
        ok = ok && cudaStreamSynchronize(stream) == cudaSuccess;
        if (ok && mixed16) ok = ok && cudaMemcpy(ref_m16, mixed16, out_n * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
        if (ok && mixed_h) ok = ok && cudaMemcpy(ref_mh, mixed_h, out_n * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
        if (ok && mixed) ok = ok && cudaMemcpy(ref_mx, mixed, out_n * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        if (!ok) {
            fail();
            return;
        }
    }

    const std::vector<int> ratios = ratios_for(total);
    std::vector<Row> rows(ratios.size());

    // one pass of a split: stage in, both kernels at once, stage out; the host clock spans the whole thing
    auto one = [&](size_t ri, Row* acc) {
        const int s = ratios[ri];
        const int y0 = (int) total - s;
        const int64_t rows0 = T - (int64_t) y0 * UM_BM;   // the helper's token rows
        const bool do_main = y0 > 0, do_help = s > 0 && rows0 > 0;
        const Clock::time_point t0 = Clock::now();
        cudaSetDevice(main_dev);
        if (do_help) {
            cudaEventRecord(c_in0, copy);
            cudaMemcpyAsync(in_lq, lq + (size_t) y0 * UM_BM * LR, (size_t) rows0 * LR, cudaMemcpyDeviceToHost, copy);
            cudaMemcpyAsync(in_ls, ls + (size_t) y0 * UM_BM, (size_t) rows0 * 4, cudaMemcpyDeviceToHost, copy);
            cudaMemcpyAsync(in_R, R + (size_t) y0 * UM_BM * D, (size_t) rows0 * D * 2, cudaMemcpyDeviceToHost, copy);
            cudaMemcpyAsync(in_rs, rs + (size_t) y0 * UM_BM * HC, (size_t) rows0 * HC * 4, cudaMemcpyDeviceToHost,
                            copy);
            cudaEventRecord(c_in1, copy);
        }
        if (do_main) {
            cudaEventRecord(m0, stream);
            gr_up_mix_q_kernel<F8, ILP>
                <<<dim3((unsigned) (N / UM_BD), (unsigned) y0), 256, UM_SMEM, stream>>>(lq, ls, wq, ws_, R, rs, w,
                                                                                        mixed, mixed16, mixed_h, T, 0);
            cudaEventRecord(m1, stream);
        }
        cudaSetDevice(helper_dev);
        if (do_help) {
            wait_event(hs, c_in1);
            cudaEventRecord(h_in0, hs);
            cudaMemcpyAsync(lq_h + (size_t) y0 * UM_BM * LR, in_lq, (size_t) rows0 * LR, cudaMemcpyHostToDevice, hs);
            cudaMemcpyAsync(ls_h + (size_t) y0 * UM_BM, in_ls, (size_t) rows0 * 4, cudaMemcpyHostToDevice, hs);
            cudaMemcpyAsync(R_h + (size_t) y0 * UM_BM * D, in_R, (size_t) rows0 * D * 2, cudaMemcpyHostToDevice, hs);
            cudaMemcpyAsync(rs_h + (size_t) y0 * UM_BM * HC, in_rs, (size_t) rows0 * HC * 4, cudaMemcpyHostToDevice,
                            hs);
            cudaEventRecord(h_in1, hs);
            cudaEventRecord(h_k0, hs);
            gr_up_mix_q_kernel<F8, ILP>
                <<<dim3((unsigned) (N / UM_BD), (unsigned) s), 256, UM_SMEM, hs>>>(lq_h, ls_h, wq_h, ws_h, R_h, rs_h,
                                                                                  w_h, mx_h, m16_h, mh_h, T, y0);
            cudaEventRecord(h_k1, hs);
            cudaMemcpyAsync(out_m16, m16_h + (size_t) y0 * UM_BM * N, (size_t) rows0 * N * 2,
                            cudaMemcpyDeviceToHost, hs);
            cudaMemcpyAsync(out_mh, mh_h + (size_t) y0 * UM_BM * N, (size_t) rows0 * N * 2, cudaMemcpyDeviceToHost, hs);
            if (mixed)
                cudaMemcpyAsync(out_mx, mx_h + (size_t) y0 * UM_BM * N, (size_t) rows0 * N * 4,
                                cudaMemcpyDeviceToHost, hs);
            cudaEventRecord(h_out1, hs);
        }
        cudaSetDevice(main_dev);
        if (do_help) {
            wait_event(copy, h_out1);
            cudaEventRecord(c_out0, copy);
            cudaMemcpyAsync(mixed16 + (size_t) y0 * UM_BM * N, out_m16, (size_t) rows0 * N * 2, cudaMemcpyHostToDevice,
                            copy);
            cudaMemcpyAsync(mixed_h + (size_t) y0 * UM_BM * N, out_mh, (size_t) rows0 * N * 2, cudaMemcpyHostToDevice,
                            copy);
            if (mixed)
                cudaMemcpyAsync(mixed + (size_t) y0 * UM_BM * N, out_mx, (size_t) rows0 * N * 4,
                                cudaMemcpyHostToDevice, copy);
            cudaEventRecord(c_out1, copy);
        }
        const Clock::time_point t1 = Clock::now();
        if (do_main) cudaStreamSynchronize(stream);
        if (do_help) {
            cudaStreamSynchronize(copy);
            cudaSetDevice(helper_dev);
            cudaStreamSynchronize(hs);
            cudaSetDevice(main_dev);
        }
        if (acc == nullptr) return;
        const double wall = ms_since(t0), wait = ms_since(t1);
        acc->s = s;
        acc->wall += wall;
        acc->wait += wait;
        if (do_main) event_ms(m0, m1, acc->main_ms);
        if (do_help) {
            event_ms(h_k0, h_k1, acc->helper_ms);
            event_ms(c_in0, c_in1, acc->in_d2h);
            event_ms(h_in0, h_in1, acc->in_h2d);
            event_ms(h_k1, h_out1, acc->out_d2h);
            event_ms(c_out0, c_out1, acc->out_h2d);
        }
        acc->reps++;
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            acc->errors++;
            (void) cudaGetLastError();
        }
    };

    // ---- correctness, one pass per ratio: the engine's buffers hold the two cards' ranges after the pass, and are
    // compared whole against the full run's images (a tile written twice or not at all shows here)
    if (cfg.check) {
        for (size_t ri = 0; ri < ratios.size(); ++ri) {
            Row& r = rows[ri];
            one(ri, nullptr);
            r.checked = true;
            long long bad = 0;
            if (mixed16) {
                if (cudaMemcpy(out_m16, mixed16, out_n * 2, cudaMemcpyDeviceToHost) != cudaSuccess) bad = -1;
                else bad += diff((const uint16_t*) out_m16, (const uint16_t*) ref_m16, out_n);
            }
            if (bad >= 0 && mixed_h) {
                if (cudaMemcpy(out_m16, mixed_h, out_n * 2, cudaMemcpyDeviceToHost) != cudaSuccess) bad = -1;
                else bad += diff((const uint16_t*) out_m16, (const uint16_t*) ref_mh, out_n);
            }
            if (bad >= 0 && mixed) {
                if (cudaMemcpy(out_mx, mixed, out_n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) bad = -1;
                else bad += diff((const float*) out_mx, (const float*) ref_mx, out_n);
            }
            r.bad = bad;
            r.pass = bad == 0;
        }
    }

    // ---- the measured passes, the splits interleaved (the order reverses every repetition)
    const int reps = std::max(1, cfg.repeats), warm = std::max(0, cfg.warmup);
    for (int rep = 0; rep < warm + reps; ++rep) {
        basalt::core::progress_beat();   // the harness runs inside a layer: keep the serve watchdog fed
        const bool rev = (rep & 1) != 0;
        for (size_t k = 0; k < ratios.size(); ++k) {
            const size_t ri = rev ? ratios.size() - 1 - k : k;
            one(ri, rep >= warm ? &rows[ri] : nullptr);
        }
    }

    // ---- the report
    for (size_t ri = 0; ri < rows.size(); ++ri) {
        Row& r = rows[ri];
        const double n = r.reps > 0 ? (double) r.reps : 1.0;
        r.main_ms /= n;
        r.helper_ms /= n;
        r.in_d2h /= n;
        r.in_h2d /= n;
        r.out_d2h /= n;
        r.out_h2d /= n;
        r.wall /= n;
        r.wait /= n;
    }
    const Row* base = nullptr;
    for (const Row& r : rows)
        if (r.s == 0) base = &r;
    if (base == nullptr) base = &rows[0];
    const double ti_wall = base->wall;
    say("[H4] %-4s %9s %9s %8s %8s %8s %8s %9s %9s %8s %8s %6s\n", "s", "main_ms", "help_ms", "in_d2h",
                "in_h2d", "out_d2h", "out_h2d", "compute", "wall_ms", "wait_ms", "speedup", "check");
    int best = -1;
    for (size_t ri = 0; ri < rows.size(); ++ri) {
        Row& r = rows[ri];
        const double sp = r.wall > 0 ? ti_wall / r.wall : 0.0;
        say("[H4] %-4d %9.3f %9.3f %8.3f %8.3f %8.3f %8.3f %9.3f %9.3f %8.3f %8.3fx %6s\n", r.s, r.main_ms,
                    r.helper_ms, r.in_d2h, r.in_h2d, r.out_d2h, r.out_h2d, r.compute(), r.wall, r.wait, sp,
                    r.checked ? (r.pass ? "pass" : "FAIL") : "-");
        if (r.errors > 0) say("[H4]   s=%d: %d CUDA errors\n", r.s, r.errors);
        if (r.s > 0 && r.s < (int) total && (best < 0 || r.wall < rows[(size_t) best].wall)) best = (int) ri;
    }
    if (best >= 0)
        say("[H4] best split s=%d: wall %.3f ms, %.2fx the full Ti run, %.1f%% shorter\n", rows[(size_t) best].s,
            rows[(size_t) best].wall, ti_wall / rows[(size_t) best].wall,
            100.0 * (1.0 - rows[(size_t) best].wall / ti_wall));
    say("[H4] full Ti wall %.3f ms; free at the end: main %zu MiB, helper %zu MiB\n", ti_wall,
                dm.free_min >> 20, dh.free_min >> 20);

    { int dv = -1; cudaGetDevice(&dv); say("[H4] device at exit: %d\n", dv); }
    if (cfg.exit_after) std::exit(0);
}

}  // namespace h4
