// F1 (pullrequestreview-6161284980): build_loop_schedule's step count is the serving contract — the batch host must
// walk plan.size() steps, not le_ - lb_ physical layers. This CPU test extracts build_loop_schedule and the
// loop_extra_*_slot counts verbatim from src/kernels/cuda/loop_adapter.cu and locks the schedule invariants that F1
// broke: size, per-pass layer order, extra-slot carves, anchor/mprev flags, the materialize/pending formula, and the
// old-walk arithmetic (first wrong layer at core_end - lo; unserved steps when the range ends at core_end).
// No CUDA: loop_adapter.hpp is plain C++ and the extracted functions touch only the g_pub config.
#include "strata/kernels/loop_adapter.hpp"
#include <algorithm>
namespace strata::kernels {
LoopAdapter g_pub;
int64_t loop_extra_gdn_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_gdn = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l) {
        if ((l % I) != (I - 1)) ++n_core_gdn;
    }
    return n_core_gdn * (int64_t) la.extra_passes();
}

int64_t loop_extra_qsa_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_qsa = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l) {
        if ((l % I) == (I - 1)) ++n_core_qsa;
    }
    return n_core_qsa * (int64_t) la.extra_passes();
}

std::vector<LoopStep> build_loop_schedule(int64_t n_layers, int64_t qsa_interval, int64_t layer_lo, int64_t layer_hi) {
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    if (layer_hi < 0 || layer_hi > n_layers) layer_hi = n_layers;
    if (layer_lo < 0) layer_lo = 0;

    std::vector<int64_t> base_gdn((size_t) n_layers, -1);
    std::vector<int64_t> base_qsa((size_t) n_layers, -1);
    int64_t gi = 0, qi = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        if ((l % I) == (I - 1)) base_qsa[(size_t) l] = qi++;
        else base_gdn[(size_t) l] = gi++;
    }

    const LoopAdapter& la = g_pub;
    std::vector<LoopStep> out;
    if (!la.loaded()) {
        out.reserve((size_t) (layer_hi - layer_lo));
        for (int64_t l = layer_lo; l < layer_hi; ++l) {
            LoopStep s;
            s.layer = l;
            s.pass = 0;
            s.gdn_slot = base_gdn[(size_t) l];
            s.qsa_slot = base_qsa[(size_t) l];
            s.materialize_after = (l == n_layers - 1) || (l == layer_hi - 1 && layer_hi < n_layers);
            s.pending_before = (l > layer_lo);
            out.push_back(s);
        }
        return out;
    }

    int64_t next_extra_gdn = layer_hi - layer_hi / I;
    int64_t next_extra_qsa = layer_hi / I;
    for (int64_t l = layer_lo; l < std::min<int64_t>(layer_hi, (int64_t) la.core_end); ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        s.save_anchor_before = (layer_lo == la.core_start && l == la.core_start);
        s.save_anchor_after = (l == la.core_start - 1 && layer_hi >= la.core_end);
        s.save_mprev_after = (l == la.core_end - 1 && layer_lo <= la.core_start);
        out.push_back(s);
    }
    if (layer_lo <= la.core_start && layer_hi >= la.core_end) {
        for (int p = 1; p < la.num_passes; ++p) {
            for (int i = 0; i < la.core_len(); ++i) {
                const int64_t l = la.core_start + i;
                LoopStep s;
                s.layer = l;
                s.pass = p;
                s.core_step = i;
                if ((l % I) == (I - 1)) s.qsa_slot = next_extra_qsa++;
                else s.gdn_slot = next_extra_gdn++;
                s.run_workspace_entry = (i == 0);
                s.run_cross_pass_mixer = true;
                s.save_mprev_after = (i == la.core_len() - 1);
                out.push_back(s);
            }
        }
    }
    for (int64_t l = std::max<int64_t>(layer_lo, (int64_t) la.core_end); l < layer_hi; ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        out.push_back(s);
    }

    for (size_t idx = 0; idx < out.size(); ++idx) {
        LoopStep& cur = out[idx];
        const bool next_needs_r =
            (idx + 1 < out.size()) &&
            (out[idx + 1].run_workspace_entry || out[idx + 1].run_cross_pass_mixer || out[idx + 1].save_anchor_before);
        const bool stage_exit = (idx + 1 == out.size() && layer_hi < n_layers);
        cur.materialize_after = (cur.layer == n_layers - 1 && cur.pass == 0) || stage_exit || cur.save_anchor_after ||
                                cur.save_mprev_after || next_needs_r;
        cur.pending_before = (idx > 0) && !out[idx - 1].materialize_after;
    }
    return out;
}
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
