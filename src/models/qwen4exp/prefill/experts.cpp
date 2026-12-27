#include "experts.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/core/peer_experts.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::execute() {
    if (trace_moe_route()) {
        const basalt::kernels::cpu::ExpertLayout& lay = basalt::kernels::cpu::expert_layout();
        fprintf(stderr, "[FP4-ROUTE] layer=%d T=%lld mmq=%d fp4=%d fused=%d fp4_fused=%d stream_all=%d ppc=%d native=%d tail=%d gu=%d dt=%d up=%d branch=%s\n",
                (int) l, (long long) m.T, (int) use_mmq, (int) fp4_l, (int) fused_l, (int) fp4_fused_l,
                (int) stream_all, ppc != nullptr, (int) lay.native, (int) lay.fmt[(size_t) l].tail,
                mmq_gt, mmq_dt, mmq_ut,
                fused_l ? "fused" : (fp4_fused_l ? "fp4_fused" : "group"));
    }
    if (fused_l) {
        if (!fused()) return false;
    } else if (fp4_fused_l) {
        if (!fp4_fused()) return false;
    } else {
        Group group(*this);
        if (!group.execute()) {
            if (cpu_fut.valid()) (void) cpu_fut.get();
            if (peer_now) {
                std::string jerr;
                (void) ppc->share->join(m.cs, jerr);
                peer_now = false;
            }
            return false;
        }
    }
    return finish();
}

bool Prefill::Run::Chunk::Experts::Group::execute() {
    if (!group()) return false;
    if (!cpu_start()) return false;
    prepare_products();
    if (!peer_experts()) return false;
    if (!start_staging()) return false;
    return walk();
}

// one expert's products from its blob on the device; `slot` (a ring slot, or -1 for a resident
// expert) is released once the blob is read
bool Prefill::Run::Chunk::Experts::Group::compute(size_t j, const uint8_t* blob_dev, int slot) {
    core::progress_beat();   // a layer is its experts: one landing is progress, so a drive-bound layer is not a stall
    if (fp4_l) return compute_fp4(j, blob_dev, slot);
    if (use_mmq) return compute_mmq(j, blob_dev, slot);
    return compute_fp16(j, blob_dev, slot);
}

}  // namespace basalt::prefill
