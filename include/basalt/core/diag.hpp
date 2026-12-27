// include/basalt/core/diag.hpp - the engine's diagnostic switches, set from the command line before any work starts.
#pragma once

#include <map>
#include <string>
#include <vector>
#include <vector>

namespace basalt::core {

struct Diag {
    bool profile = false;      ///< --profile: per-stage GPU stamps of the verify window (turns PDL off; not for A/B)
    bool wait_stats = false;   ///< --wait-stats: the MoE tail's wait counters, one report per 200 windows
    bool decode_timing = false;   ///< --decode-timing: the per-request decode timing line
    bool gap_warnings = false;      ///< --gap-warnings[=N|all]: a warning line per decode gap over N ms (50), rate-limited; all: no per-slot limit
    double gap_warnings_bar_ms = 50;
    bool gap_warnings_all = false;
    double trace_ring_s = 0;   ///< --trace-ring SECONDS (0-60): > 0 runs the flight recorder, dumping on request
    std::string trace_dir;     ///< --trace-dir DIR: where the dumps go (default: basalt-traces)
    double trace_gap_ms = 0;   ///< --trace-gap-ms MS: a decode gap of MS or more dumps the flight recorder (at most once a minute)
    std::string draft_log;     ///< --draft-log FILE: one line per verify window (width, accepted, ms)
    std::string dec_profile;   ///< --dec-profile FILE: one CSV row per decode window (spans and host phases)
    bool zero_doorbell = false;   ///< --force-zero-doorbell: every window on the zero-doorbell graph (a scheduling test)
    bool main_card_bits = false;   ///< --diag-main-card-bits: a stage on another card computes the main card's bits (its cuBLAS algorithms, the SM count its kernels plan by): the bitwise A/B of a peer or a split against one card
    std::map<std::string, double> exp;   ///< --exp NAME=V: short-lived experiment gates, removed when they resolve
    /// --test-gr-up-split: H4's two-GPU split harness of the prefill hc up-mix kernel (test only; no
    /// production path reads it).  The harness runs on the first matching launch, prints its table and exits.
    struct GrUpSplit {
        bool on = false;          ///< the harness runs
        bool check = true;        ///< --test-gr-up-no-check: skip the bitwise check against the full run
        bool exit_after = false;  ///< --test-gr-up-exit: leave the engine after the table (default: keep running)
        int repeats = 30;         ///< measured passes per split
        int warmup = 20;          ///< unmeasured passes per split
        int helper = -1;          ///< the helper card; -1: the other visible card
        int skip = 0;             ///< matching calls to skip before the harness runs
        std::vector<int> tiles;   ///< tiles on the helper card; empty: the default fractions of the Y axis
    };
    GrUpSplit gr_up_split;
};

inline Diag& diagnostics() {
    static Diag d;
    return d;
}

// The value of experiment gate `name` (--exp name=V), or `def` when it was not given.
inline double exp_flag(const char* name, double def = 0.0) {
    const auto& m = diagnostics().exp;
    const auto it = m.find(name);
    return it == m.end() ? def : it->second;
}

}  // namespace basalt::core
