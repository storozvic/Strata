// F1 (pullrequestreview-6161284980): build_loop_schedule's step count is the serving contract — the batch host must
// walk plan.size() steps, not le_ - lb_ physical layers. This CPU test includes the production
// include/strata/kernels/loop_schedule.inc (build_loop_schedule + loop_extra_*_slot counts, the same translation
// unit compiled into loop_adapter.cu) and locks the schedule invariants that F1
// broke: size, per-pass layer order, extra-slot carves, anchor/mprev flags, the materialize/pending formula, and the
// old-walk arithmetic (first wrong layer at core_end - lo; unserved steps when the range ends at core_end).
// No CUDA: loop_adapter.hpp is plain C++ and the shared functions touch only the g_pub config.
#include "strata/kernels/loop_adapter.hpp"
#include <algorithm>
namespace strata::kernels {
LoopAdapter g_pub;
#include "strata/kernels/loop_schedule.inc"  // the production implementation, compiled verbatim into
// loop_adapter.cu: g_pub (declared above) must exist first; the invariants guard serving code.
}  // namespace strata::kernels

#include <cstdio>
#include <set>
#include <vector>

using namespace strata::kernels;

static int g_fail = 0;
static void check(bool ok, const char* what, int64_t n_layers, int64_t I, int passes, int64_t lo, int64_t hi) {
    if (!ok) {
        std::printf("FAIL: %s (L=%lld I=%lld T=%d lo=%lld hi=%lld)\n", what, (long long) n_layers, (long long) I,
                    passes, (long long) lo, (long long) hi);
        ++g_fail;
    }
}

int main() {
    size_t cases = 0, step_checks = 0;
    const int64_t cores[][2] = {{16, 32}, {0, 12}, {8, 40}};
    for (const auto& cr : cores) {
        const int64_t A = cr[0], B = cr[1];
        for (int64_t n_layers : {24, 48, 96}) {
            if (B > n_layers) continue;
            for (int64_t I : {1, 2, 4, 8}) {
                for (int passes = 1; passes <= 8; ++passes) {
                    g_pub.is_loaded = passes > 1;
                    g_pub.num_passes = passes;
                    g_pub.core_start = (int) A;
                    g_pub.core_end = (int) B;
                    for (int64_t lo = 0; lo < n_layers; ++lo) {
                        for (int64_t hi = lo + 1; hi <= n_layers; ++hi) {
                            const auto plan = build_loop_schedule(n_layers, I, lo, hi);
                            const bool loaded = passes > 1;
                            const bool covers = loaded && lo <= A && hi >= B;
                            const int64_t T = loaded ? passes : 1;

                            // 1. Size pin: base range + one core pass per extra pass.
                            const int64_t expected = (hi - lo) + (covers ? (B - A) * (T - 1) : 0);
                            check((int64_t) plan.size() == expected, "plan size", n_layers, I, passes, lo, hi);

                            // 2. Unloaded parity: plain list, pass 0, base ordinals.
                            if (!loaded) {
                                for (size_t k = 0; k < plan.size(); ++k) {
                                    const LoopStep& s = plan[k];
                                    const bool q = s.layer % I == I - 1;
                                    check(s.layer == lo + (int64_t) k && s.pass == 0 && s.core_step == -1 &&
                                              s.qsa_slot == (q ? s.layer / I : -1) &&
                                              s.gdn_slot == (q ? -1 : s.layer - s.layer / I),
                                          "unloaded plain parity", n_layers, I, passes, lo, hi);
                                }
                            }

                            // 3. Per-pass order: pass 0 asc [lo,min(hi,B)), then p=1..T-1 asc [A,B), then coda asc.
                            {
                                int64_t prev = -1;
                                int expect_pass = 0;   // monotonic 0..T-1 phase before the coda
                                bool coda = false;
                                int extra_seen = 0;    // count of pass p-1 -> p transitions
                                for (size_t k = 0; k < plan.size(); ++k) {
                                    const LoopStep& s = plan[k];
                                    if (s.pass == expect_pass) {
                                        // continue current pass
                                    } else if (!coda && s.pass == expect_pass + 1) {
                                        ++expect_pass;
                                        ++extra_seen;
                                        prev = -1;
                                    } else if (covers && !coda && expect_pass == T - 1 && s.pass == 0 &&
                                               s.layer == B) {
                                        coda = true;  // single documented return to pass 0 for the coda
                                        expect_pass = 0;
                                        prev = -1;
                                    } else {
                                        check(false, "pass sequence", n_layers, I, passes, lo, hi);
                                    }
                                    check(s.layer > prev, "layers ascending within a pass", n_layers, I, passes, lo, hi);
                                    prev = s.layer;
                                    if (s.pass >= 1)
                                        check(s.core_step == (int) (s.layer - A) && s.run_cross_pass_mixer,
                                              "core_step/mixer on extra pass", n_layers, I, passes, lo, hi);
                                    if (s.pass == 0)
                                        check(s.core_step == -1 && !s.run_cross_pass_mixer && !s.run_workspace_entry,
                                              "no extra flags on pass 0", n_layers, I, passes, lo, hi);
                                }
                                check(extra_seen == (covers ? T - 1 : 0), "extra pass transition count", n_layers, I,
                                      passes, lo, hi);
                                // A covering window with hi == B has an empty coda: the last extra
                                // step is the stage exit, so no pass-0 return is expected.
                                check(!covers || coda || hi == B, "coda visit after last extra pass", n_layers, I,
                                      passes, lo, hi);
                                // run_workspace_entry exactly once per extra pass, at core_step 0.
                                for (int p = 1; covers && p < T; ++p) {
                                    int n_wse = 0;
                                    for (const auto& s : plan)
                                        if (s.pass == p && s.run_workspace_entry) {
                                            ++n_wse;
                                            check(s.core_step == 0, "workspace_entry at core_step 0", n_layers, I,
                                                  passes, lo, hi);
                                        }
                                    check(n_wse == 1, "workspace_entry exactly once per extra pass", n_layers, I,
                                          passes, lo, hi);
                                }
                            }

                            // 4. Extra slot carves: contiguous, start at the stage base end, once each.
                            {
                                std::set<int64_t> g_ex, q_ex;
                                int64_t g_min = -1, q_min = -1, n_g = 0, n_q = 0;
                                for (const auto& s : plan) {
                                    if (s.pass >= 1) {
                                        if (s.gdn_slot >= 0) {
                                            g_ex.insert(s.gdn_slot);
                                            g_min = g_min < 0 ? s.gdn_slot : std::min(g_min, s.gdn_slot);
                                            ++n_g;
                                        }
                                        if (s.qsa_slot >= 0) {
                                            q_ex.insert(s.qsa_slot);
                                            q_min = q_min < 0 ? s.qsa_slot : std::min(q_min, s.qsa_slot);
                                            ++n_q;
                                        }
                                    }
                                }
                                // Loaded but not covering: the schedule uses no extra slots even when
                                // loop_extra_*_slots (allocation) over-reserves for a partial core overlap.
                                if (loaded && !covers) check(n_g == 0 && n_q == 0, "no extra slots when uncovered",
                                                             n_layers, I, passes, lo, hi);
                                else check(n_g == loop_extra_gdn_slots(lo, hi, I) &&
                                               (n_g == 0 || (g_min == hi - hi / I && (int64_t) g_ex.size() == n_g &&
                                                             *g_ex.rbegin() == g_min + n_g - 1)),
                                           "extra GDN carve contiguous", n_layers, I, passes, lo, hi);
                                else_check_qsa:;
                                if (loaded && !covers) {
                                } else if (n_q != loop_extra_qsa_slots(lo, hi, I) ||
                                           (n_q != 0 &&
                                            (q_min != hi / I || (int64_t) q_ex.size() != n_q ||
                                             *q_ex.rbegin() != q_min + n_q - 1)))
                                    check(false, "extra QSA carve contiguous", n_layers, I, passes, lo, hi);
                                // Extra ordinals never alias base ordinals of the same window.
                                for (const auto& s : plan) {
                                    if (s.pass == 0) {
                                        if (s.gdn_slot >= 0) check(!g_ex.count(s.gdn_slot), "GDN alias base/extra",
                                                                   n_layers, I, passes, lo, hi);
                                        if (s.qsa_slot >= 0) check(!q_ex.count(s.qsa_slot), "QSA alias base/extra",
                                                                   n_layers, I, passes, lo, hi);
                                    }
                                }
                            }

                            // 5. Anchor/mprev flags.
                            {
                                int n_before = 0, n_after = 0, n_mprev = 0;
                                for (const auto& s : plan) {
                                    n_before += s.save_anchor_before;
                                    n_after += s.save_anchor_after;
                                    n_mprev += s.save_mprev_after;
                                }
                                check(n_before == (loaded && lo == A ? 1 : 0), "save_anchor_before count",
                                      n_layers, I, passes, lo, hi);
                                check(n_after == (loaded && lo < A && hi >= B ? 1 : 0), "save_anchor_after count",
                                      n_layers, I, passes, lo, hi);
                                check(n_mprev == (covers ? T : 0), "save_mprev_after one per pass", n_layers, I,
                                      passes, lo, hi);
                            }

                            // 6. Materialize/pending formula on the final array.
                            for (size_t k = 0; k < plan.size(); ++k) {
                                const LoopStep& s = plan[k];
                                const bool next_needs_r =
                                    k + 1 < plan.size() &&
                                    (plan[k + 1].run_workspace_entry || plan[k + 1].run_cross_pass_mixer ||
                                     plan[k + 1].save_anchor_before);
                                const bool stage_exit = (k + 1 == plan.size() && hi < n_layers);
                                const bool expect_mat =
                                    (s.layer == n_layers - 1 && s.pass == 0) || stage_exit || s.save_anchor_after ||
                                    s.save_mprev_after || next_needs_r;
                                check(s.materialize_after == expect_mat, "materialize_after formula", n_layers, I,
                                      passes, lo, hi);
                                if (k > 0)
                                    check(s.pending_before == !plan[k - 1].materialize_after,
                                          "pending_before complement", n_layers, I, passes, lo, hi);
                                ++step_checks;
                            }

                            // 7. F1 arithmetic pin: fixed walk steps == plan.size() visits every step;
                            //    old walk (lb_ + k, k < le_ - lb_) first diverges at B - lo when the plan
                            //    extends past the physical range (hi > B); with hi == B the old walk range
                            //    never sees a wrong layer - it just leaves B-lo steps unserved.
                            if (loaded) {
                                int64_t first_old = -1;
                                for (int64_t k = 0; k < hi - lo; ++k)
                                    if (plan[(size_t) k].layer != lo + k) {
                                        first_old = k;
                                        break;
                                    }
                                check(first_old == (covers && hi > B ? B - lo : -1),
                                      "old le_-lb_ walk first mismatch", n_layers, I, passes, lo, hi);
                                for (size_t k = 0; k < plan.size(); ++k)
                                    check(plan[k].pass >= 0 && plan[k].layer >= 0, "fixed walk visits plan[k]",
                                          n_layers, I, passes, lo, hi);
                            }
                            ++cases;
                        }
                    }
                }
            }
        }
    }
    if (g_fail) {
        std::printf("F3: %d FAILURES over %zu cases\n", g_fail, cases);
        return 1;
    }
    std::printf("PASS: F3 schedule invariants: %zu cases (3 core ranges x 3 L x 4 I x T=1..8 x all lo/hi), %zu step checks\n",
                cases, step_checks);
    return 0;
}
