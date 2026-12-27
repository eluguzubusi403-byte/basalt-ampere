#include "basalt/kernels/launch_marks.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace basalt::kernels {
namespace {

constexpr int kRing = 2;                  // launches kept per label
constexpr int kRec = 3;                   // u64 per row: k, start, end
constexpr int kMaxLabels = 2048;          // the label cap; recording stops beyond it (no wrap)
constexpr size_t kMaxRecords = 1u << 14;  // 16384 rows = 384 KiB
constexpr size_t kMaxCtr = 1u << 13;      // 8192 counters = 64 KiB

const char* const kNames[(int) MarkKernel::kCount] = {"q8_in",     "i8row_gemv",   "bf16_gemv", "bf16_gemv_multi",
                                                     "bf16_gemv_pair", "sigmoid_gate", "expert_rows", "q8p_gate",
                                                     "q8p_up", "q8p_down", "fused_down"};

struct Pool {
    bool on = false;
    bool ready = false;
    int dev = -1;
    int instance = 0;
    int ns = -1;  // the namespace of the scope in flight, -1 outside
    int next_ns = 0;
    int next_label = 0;
    int layer_stride = 8;  // BASALT_LAUNCH_MARKS_STRIDE: sample every Nth layer (1 = all)
    int fused_layer = -2;  // BASALT_LAUNCH_MARKS_FUSED_LAYER: unset = fused_down off; -1 = all sampled layers; >=0 = only that layer
    size_t used_rec = 0, used_ctr = 0;
    bool overflow = false;
    std::map<std::tuple<int, int, int>, int> ns_of;  // (instance, layer, T) -> namespace
    std::vector<int> ns_layer, ns_tok, ns_inst;
    std::map<int, int> label_of_key;  // ns * kCount + kernel -> label
    std::vector<int> stride, base, cbase, lab_ns, lab_kid;
    unsigned long long* rows = nullptr;
    unsigned long long* ctr = nullptr;

    void init() {
        if (ready) return;
        const char* e = std::getenv("BASALT_LAUNCH_MARKS");
        if (e == nullptr || e[0] != '1') return;
        if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return; }
        if (cudaMalloc((void**) &rows, kMaxRecords * kRec * sizeof(unsigned long long)) != cudaSuccess) {
            (void) cudaGetLastError();
            rows = nullptr;
            return;
        }
        if (cudaMemset(rows, 0, kMaxRecords * kRec * sizeof(unsigned long long)) != cudaSuccess) (void) cudaGetLastError();
        if (cudaMalloc((void**) &ctr, kMaxCtr * sizeof(unsigned long long)) != cudaSuccess) {
            (void) cudaGetLastError();
            ctr = nullptr;
            return;
        }
        if (cudaMemset(ctr, 0, kMaxCtr * sizeof(unsigned long long)) != cudaSuccess) (void) cudaGetLastError();
        const char* ls = std::getenv("BASALT_LAUNCH_MARKS_STRIDE");
        if (ls != nullptr && ls[0] != '\0' && std::atoi(ls) > 0) layer_stride = std::atoi(ls);
        const char* fl = std::getenv("BASALT_LAUNCH_MARKS_FUSED_LAYER");
        if (fl != nullptr && fl[0] != '\0') fused_layer = std::atoi(fl);
        instance = ++s_instances;
        on = true;
        ready = true;
    }
    static int s_instances;

    int namespace_of(int layer, int n) {
        const auto key = std::make_tuple(instance, layer, n);
        auto it = ns_of.find(key);
        if (it != ns_of.end()) return it->second;
        const int id = next_ns++;
        ns_of.emplace(key, id);
        ns_layer.push_back(layer);
        ns_tok.push_back(n);
        ns_inst.push_back(instance);
        return id;
    }

    int label(MarkKernel kid, int grid) {
        if (ns < 0 || grid < 1) return -1;
        const int key = ns * (int) MarkKernel::kCount + (int) kid;
        auto it = label_of_key.find(key);
        if (it != label_of_key.end()) {
            const int id = it->second;
            if (stride[(size_t) id] != grid) {  // a label's grid is fixed; a change would alias its rows
                if (!overflow)
                    std::fprintf(stderr, "[LM] label %d (%s) saw grid %d after %d; recording stops\n", id,
                                 mark_kernel_name(kid), grid, stride[(size_t) id]);
                overflow = true;
                return -1;
            }
            return id;
        }
        if (next_label >= kMaxLabels || used_rec + (size_t) kRing * grid > kMaxRecords || used_ctr + grid > kMaxCtr) {
            if (!overflow)
                std::fprintf(stderr, "[LM] the pool is full (%d labels, %zu rows, %zu counters); recording stops\n",
                             next_label, used_rec, used_ctr);
            overflow = true;
            return -1;
        }
        const int id = next_label++;
        stride.push_back(grid);
        base.push_back((int) used_rec);
        cbase.push_back((int) used_ctr);
        lab_ns.push_back(ns);
        lab_kid.push_back((int) kid);
        used_rec += (size_t) kRing * grid;
        used_ctr += (size_t) grid;
        label_of_key.emplace(key, id);
        return id;
    }

    ~Pool() {
        if (!ready) return;
        int save = -1;
        (void) cudaGetDevice(&save);
        if (cudaSetDevice(dev) != cudaSuccess) { (void) cudaGetLastError(); return; }
        (void) cudaDeviceSynchronize();
        std::vector<unsigned long long> h((size_t) used_rec * kRec, 0), hc(used_ctr, 0);
        if (cudaMemcpy(h.data(), rows, h.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(hc.data(), ctr, hc.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            if (save >= 0) (void) cudaSetDevice(save);
            return;
        }
        if (save >= 0) (void) cudaSetDevice(save);
        const char* pre = std::getenv("BASALT_LAUNCH_MARKS_CSV");
        FILE* csv = pre != nullptr && pre[0] != '\0' ? std::fopen((std::string(pre) + "_marks.csv").c_str(), "w") : nullptr;
        if (csv != nullptr) std::fprintf(csv, "label,instance,layer,T,kernel,launch,cta,start_ns,end_ns\n");
        int64_t written = 0;
        for (int id = 0; id < next_label; ++id) {
            const int st = stride[(size_t) id];
            // per-launch envelope over the CTAs: T_marked = max(end) - min(start)
            std::map<unsigned long long, std::pair<unsigned long long, unsigned long long>> per;
            std::map<unsigned long long, int> cnt;
            for (int b = 0; b < st; ++b) {
                const unsigned long long kmax = hc[(size_t) cbase[(size_t) id] + b];
                if (kmax == 0) continue;
                for (int r = 0; r < kRing; ++r) {
                    const size_t row = (size_t) base[(size_t) id] + (size_t) r * st + b;
                    const unsigned long long kr = h[row * kRec];
                    if (kr == 0) continue;  // never written
                    const unsigned long long k = kr - 1;
                    if (k + (unsigned long long) kRing < kmax) continue;  // overwritten
                    const unsigned long long a = h[row * kRec + 1], z = h[row * kRec + 2];
                    if (z < a) continue;  // torn
                    auto& p = per[k];
                    if (cnt[k] == 0 || a < p.first) p.first = a;
                    if (cnt[k] == 0 || z > p.second) p.second = z;
                    ++cnt[k];
                    if (csv != nullptr) {
                        const int nsi = lab_ns[(size_t) id];
                        std::fprintf(csv, "%d,%d,%d,%d,%s,%llu,%d,%llu,%llu\n", id, ns_inst[(size_t) nsi],
                                     ns_layer[(size_t) nsi], ns_tok[(size_t) nsi],
                                     mark_kernel_name((MarkKernel) lab_kid[(size_t) id]), k, b, a, z);
                    }
                    ++written;
                }
            }
            std::vector<double> tm;
            for (const auto& [k, p] : per)
                if (cnt[k] == st) tm.push_back((double) (p.second - p.first));
            if (tm.empty()) continue;
            std::sort(tm.begin(), tm.end());
            const int nsi = lab_ns[(size_t) id];
            std::fprintf(stderr, "[LM] %-15s layer %2d T %d: %3zu launches, T_marked median %7.2f us p95 %7.2f us\n",
                         mark_kernel_name((MarkKernel) lab_kid[(size_t) id]), ns_layer[(size_t) nsi],
                         ns_tok[(size_t) nsi], tm.size(), tm[tm.size() / 2] / 1e3,
                         tm[(size_t) ((double) (tm.size() - 1) * 0.95)] / 1e3);
        }
        std::fprintf(stderr, "[LM] %lld rows written, %d labels, %d namespaces, %zu of %zu rows, %zu of %zu counters\n",
                     (long long) written, next_label, next_ns, used_rec, kMaxRecords, used_ctr, kMaxCtr);
        if (csv != nullptr) std::fclose(csv);
    }
};
int Pool::s_instances = 0;

Pool& pool() {
    static Pool p;
    return p;
}

thread_local MarkKernel g_tag = MarkKernel::q8p_gate;  // the enclosing LaunchMarkTag

}  // namespace

const char* mark_kernel_name(MarkKernel k) {
    const int i = (int) k;
    return i >= 0 && i < (int) MarkKernel::kCount ? kNames[i] : "?";
}

bool launch_marks_on() { return pool().on; }

void launch_marks_init() { pool().init(); }

void launch_marks_dump() { /* the pool dumps itself at exit; kept for an explicit call */ }

bool launch_mark_active() { return pool().on && pool().ns >= 0; }

MarkKernel launch_mark_tag() { return g_tag; }

LaunchMarkTag::LaunchMarkTag(MarkKernel k) : prev_(g_tag) { g_tag = k; }

LaunchMarkTag::~LaunchMarkTag() { g_tag = prev_; }

LaunchMarkArgs launch_mark_args(MarkKernel kid, int grid) {
    LaunchMarkArgs a{};
    Pool& p = pool();
    if (!p.on || p.ns < 0) return a;
    if (kid == MarkKernel::fused_down && p.fused_layer != -1 &&
        p.ns_layer[(size_t) p.ns] != p.fused_layer)
        return a;   // J9-I: fused_down is opt-in per pass (BASALT_LAUNCH_MARKS_FUSED_LAYER)
    const int id = p.label(kid, grid);
    if (id < 0) return a;
    a.rows = p.rows;
    a.ctr = p.ctr;
    a.label = id;
    a.base = p.base[(size_t) id];
    a.cbase = p.cbase[(size_t) id];
    a.stride = p.stride[(size_t) id];
    a.ring = kRing;
    return a;
}

LaunchMarkScope::LaunchMarkScope(int layer, int n) {
    Pool& p = pool();
    if (!p.on) return;
    if (layer % p.layer_stride != 0) return;
    prev_ns_ = p.ns;
    p.ns = p.namespace_of(layer, n);
    active_ = true;
}

LaunchMarkScope::~LaunchMarkScope() {
    if (!active_) return;
    pool().ns = prev_ns_;
}

}  // namespace basalt::kernels
