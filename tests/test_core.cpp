#include "../any_gram/_core.cpp"
#include <cassert>

template <typename IdxT>
void check_owned_unpack(uint32_t V) {
    uint32_t tokens[] = {0, 1, V - 1, 0, 1, V - 1, 1, V - 1, 2, 1, V - 1, 2};
    uint32_t lens[] = {6, 6};
    auto* m = static_cast<AnyGramModel<IdxT>*>(
        fit_impl<IdxT>(tokens, lens, 2, V, 0, 1e5, 1e-4, 4, 0));
    assert(m);
    uint32_t bad_prefix[] = {V, 0, 1, 2};
    std::vector<double> probs(V);
    assert(ag_next_probs(m, bad_prefix, 4, 3, 1, probs.data()) < 0);
    assert(ag_next_probs_cache(m, bad_prefix, 4, 3, 1, probs.data()) < 0);
    const int orders[] = {1, 3, 0};
    double expected[3][12], actual[12];
    for (int i = 0; i < 3; ++i)
        ag_score(m, tokens, lens, 2, orders[i], 4, expected[i]);
    if constexpr (sizeof(IdxT) == 8) {
        m->F.link.resize(m->n_states);
        m->F.root_trans.resize(V + 1);
        for (size_t v = 0; v < m->n_states; ++v) m->F.link.storage[v] = int64_t(m->link32[v]) - 1;
        for (uint32_t w = 0; w <= V; ++w) m->F.root_trans.storage[w] = m->root32[w];
        m->link32.release(); m->root32.release();
    }
    const auto* root = m->F.root_trans.data();
    const auto* edges = m->F.edge_td.data();
    for (int i = 0; i < 3; ++i) {
        ag_score(m, tokens, lens, 2, orders[i], 4, actual);
        assert(std::equal(actual, actual + 12, expected[i]));
    }
    m->unpack(4);
    assert(m->flat_nodes.size() == m->n_states + 1);
    if (sizeof(IdxT) == 8) assert(m->F.root_trans.data() == root);
    if (V >= 65535) assert(m->F.edge_td.data() == edges);
    for (int round = 0; round < 2; ++round) {
        m->unpack(4);
        for (int i = 0; i < 3; ++i) {
            ag_score(m, tokens, lens, 2, orders[i], 4, actual);
            assert(std::equal(actual, actual + 12, expected[i]));
        }
        if (!round) { m->compact(4); m->compact(4); m->unpack(4); }
    }
    double loo_c[12], loo_u[12];
    for (int i = 0; i < 3; ++i) {
        for (double thr : {0.0, 0.5, 1.0}) {
            m->compact(4);
            assert(ag_score_loo(m, tokens, lens, 2, orders[i], thr, 4, loo_c) > 0.0);
            m->unpack(4);
            assert(ag_score_loo(m, tokens, lens, 2, orders[i], thr, 4, loo_u) > 0.0);
            for (int j = 0; j < 12; ++j) assert(std::fabs(loo_c[j] - loo_u[j]) < 1e-12);
        }
    }
    delete m;
}

void check_bridge_row() {
    using Model = AnyGramModel<uint32_t>;
    uint32_t tokens[] = {0, 2, 1, 2, 0, 3, 1, 3};
    uint32_t lens[] = {2, 2, 2, 2};
    auto* m = static_cast<Model*>(fit_impl<uint32_t>(tokens, lens, 4, 5, 0, 1e5, 1e-4, 1, 0));
    assert(m);
    for (int order : {2, 3, 0}) {
        if (order) m->prepare_top(order, 1);
        Model::View<true> vw(*m);
        Model::Cursor bridge{vw.root(1), 1, 1}, source{vw.root(0), 1, 1};
        const double* D = order == 2 ? m->D_top : m->discounts_at(2);
        auto correction = m->bridge_intersection<true, false>(vw, nullptr, bridge.v_rep,
                                                              source.v_rep, 1, order == 2, D);
        Model::BridgeMemo memo;
        memo.first = &correction;
        double sum = 0.;
        for (uint32_t z = 0; z < 5; ++z) {
            double p = 0., b = 1.;
            m->del_bridge_layer<true, false>(vw, nullptr, bridge, source, 1, 0, z, 2,
                                             z == 2 || z == 3, order, memo, p, b);
            assert(std::abs(b - D[1] / 2.) < 1e-12);
            sum += p + b * m->p1[z];
        }
        assert(std::abs(sum - 1.) < 1e-12);
    }
    delete m;
    std::puts("Shared-follower bridge normalization: passed");
}

template <typename IdxT>
void check_bridge_bank() {
    using Model = AnyGramModel<IdxT>;
    typename Model::BridgeBank bank(1);
    const IdxT base = sizeof(IdxT) == 8 ? IdxT((1ULL << 32) + 7) : IdxT(7);
    auto probe = [&](IdxT a, IdxT b, uint32_t m, double value, bool shared) {
        bool miss = false;
        auto result = bank.get(0, a, b, m, [&] {
            miss = true;
            return typename Model::BridgeDelta{value, shared};
        });
        assert(result.value == value && result.shared == shared);
        return miss;
    };
    assert(probe(base, 9, 2, 0., true));
    assert(probe(9, base, 2, 0., false));
    assert(probe(base, 9, 3, -1., true));
    assert(probe(base, 8, 2, -2., true));
    assert(probe(7, 8, 4, -3., true));
    assert(probe(7, 8, 4, -3., true));
    assert(!probe(base, 9, 2, 0., true));
    assert(!probe(9, base, 2, 0., false));
    assert(!probe(base, 9, 3, -1., true));
    assert(!probe(base, 8, 2, -2., true));

    typename Model::BridgeBank concurrent(256);
    parallel_for(8, 8, [&](size_t, size_t, int t) {
        for (size_t i = 0; i < 8192; ++i) {
            size_t h = i % 256;
            uint32_t k = (t + i / 256) % 6;
            double want = double(h * 6 + k);
            auto result = concurrent.get(h, base + h, 9 + k / 2, 2 + k % 2, [&] {
                return typename Model::BridgeDelta{want, bool(k % 2)};
            });
            assert(result.value == want && result.shared == bool(k % 2));
        }
    });
}

void check_bridge_memo() {
    using Model = AnyGramModel<uint32_t>;
    uint32_t tokens[] = {0,1,2, 0,1,3, 4,1,2, 4,1,3, 5,1,2, 5,1,2, 6,1,3, 6,1,3};
    uint32_t lens[] = {3, 3, 3, 3, 3, 3, 3, 3};
    auto* m = static_cast<Model*>(fit_impl<uint32_t>(tokens, lens, 8, 7, 0, 1e5, 1e-4, 1, 0));
    assert(m);
    Model::View<true> vw(*m);
    m->ensure_loo_meta(vw);
    Model::ExclTable ex;
    Model::BridgeMemo memo;
    memo.rows.resize(1);
    const double D[] = {0.5, 0.5, 0.5};
    auto delta = [&](uint32_t x, uint32_t y) {
        uint32_t a = vw.trans(vw.root(x), 1), b = vw.trans(vw.root(y), 1);
        return m->bridge_delta<true, true>(vw, &ex, a, b, 2, 1, true, D, memo);
    };
    ex.reset(0, 0, 0);
    assert(delta(0, 4) == -1.0);
    assert(delta(0, 5) == -0.5);
    assert(delta(5, 6) == 0.0);
    assert(memo.rows[0].heavy.cost == 2 && memo.rows[0].heavy.source == vw.trans(vw.root(4), 1));
    ++memo.doc;
    std::vector<uint32_t> matched;
    m->build_matched_excl(vw, 1, 4, ex, matched);
    assert(delta(0, 4) == -0.5);
    assert(delta(0, 5) == 0.0);
    ++memo.doc;
    ex.reset(0, 0, 0);
    assert(delta(0, 4) == -1.0);
    delete m;
    std::puts("Bridge cache collision and fold isolation: passed");
}

void check_bridge_changes() {
    using Model = AnyGramModel<uint32_t>;
    std::vector<uint32_t> tokens, lens;
    for (uint32_t d = 0; d < 4; ++d) {
        size_t beg = tokens.size();
        for (uint32_t y = 4; y <= 7; ++y) {
            if (y >= 4 + d) tokens.insert(tokens.end(), {8 + d, 0, 1, y});
            if (!d || y % 2) tokens.insert(tokens.end(), {8 + d, 2, 3, y});
        }
        lens.push_back(tokens.size() - beg);
    }
    auto* m = static_cast<Model*>(fit_impl<uint32_t>(tokens.data(), lens.data(), 4, 12, 0, 1e5, 1e-4, 1, 0));
    assert(m);
    Model::View<true> vw(*m);
    m->ensure_loo_meta(vw);
    uint32_t a = vw.root(1), b = vw.root(3);
    assert(vw.len(a) == 2 && vw.len(b) == 2);
    Model::ExclTable ex;
    std::vector<uint32_t> matched;
    m->build_matched_excl(vw, 1, 1 + lens[0], ex, matched);
    const double D[] = {0.4, 0.85, 1.3};
    for (bool tracked : {false, true}) {
        if (tracked) {
            for (auto v : {a, b}) m->ensure_cont_cache<true>(vw, ex, v, *ex.find_node(v));
            unsigned mask = 0;
            ex.for_changes(*ex.find_node(a), [&](const auto& e) {
                assert(e.tok >= 4 && e.tok <= 6);
                assert(e.before == e.tok - 3 && e.after == e.tok - 4 && e.lost == (e.tok == 4));
                mask |= 1u << (e.tok - 4);
            });
            assert(mask == 7);  // 4 -> 3 stays in the same discount bucket.
        }
        for (bool raw : {false, true}) {
            Model::BridgeMemo memo;
            for (uint32_t depth : {1u, 2u}) {
                // After exclusion only 5 and 7 survive on both sides. At depth 1 the rows are implicit.
                double want = Model::merge_discount(1, raw ? 3 : 1, D)
                            + Model::merge_discount(raw || depth == 2 ? 3 : 1, raw ? 3 : 1, D);
                double got = m->bridge_delta<true, true>(vw, &ex, a, b, depth, 1, raw, D, memo);
                assert(std::abs(got - want) < 1e-12);
            }
        }
    }
    delete m;
    std::puts("LOO bridge bucket changes and implicit rows: passed");
}

void check_cache_bridge_row() {
    using Model = AnyGramModel<uint32_t>;
    Model::PrefixCache pc;
    Model::FlatMap<uint32_t, 64> scratch;
    std::vector<Model::PrefixCache::Layer> path;
    for (uint32_t x = 0; x < 2; ++x) {
        pc.trie_edge.upsert(pc.make_key(0, x)) = x + 1;
        pc.nodes.push_back({0, 0, -1});
        for (uint32_t y = 2 + 3 * x; y < 8 + 3 * x; ++y) pc.update_node(pc.nodes.back(), y);
    }
    assert(pc.union_size(1, 2, scratch) == 9);
    const uint32_t doc[] = {0}, split[] = {4, 1};
    constexpr double prior = 1. / 12, gate = 0.375;
    for (uint32_t limit : {1u, 2u, UINT32_MAX}) {
        double sum = 0.;
        for (uint32_t y = 0; y < 12; ++y) {
            double keep;
            pc.query_only(prior, gate, doc, 1, y, limit, path, keep);
            double p = pc.bridge(path, 0, split, 2, y, limit, prior, gate, scratch);
            double a = y >= 2 && y < 8, b = y >= 5 && y < 11;
            double f = limit == 1 ? 1. : gate;
            double want = (9 * prior + f * std::max(0., a + b - 0.5)) / (9 + f * (12 - 4.5));
            if (limit >= 2) {
                f = limit == 2 ? 1. : gate;
                want = (6 * want + f * a * 0.5) / (6 + f * 3);
            }
            assert(std::abs(p - want) < 1e-12);
            sum += p;
        }
        assert(std::abs(sum - 1.) < 1e-12);
    }
    std::puts("Cache bridge union and finite top: passed");
}

void check_cache_match_depth() {
    using Model = AnyGramModel<uint32_t>;
    Model::PrefixCache pc;
    std::vector<Model::PrefixCache::Layer> path;
    uint32_t doc[12];
    for (uint32_t limit : {2u, UINT32_MAX}) {
        for (unsigned mask = 0; mask < (1u << 12); ++mask) {
            pc.reset();
            size_t prev = 0;
            for (uint32_t i = 0; i < 12; ++i) {
                doc[i] = (mask >> i) & 1u;
                double keep;
                pc.query_only(.5, .5, doc, i, doc[i], limit, path, keep);
                size_t depth = path.size() - 1;
                assert(depth <= prev + 1 && depth <= limit);
                prev = depth;
                pc.update_only(doc, i, doc[i], limit);
            }
        }
    }
    std::puts("Lazy suffix match depth bound: passed");
}

void check_interval_products() {
    AnyGramModel<uint32_t> m;
    m.D_cont.assign(260, {0.9, 1.2, 1.4});
    for (size_t i = 0; i + 1 < m.D_cont.size(); ++i)
        m.D_cont.mut(i)[0] = (i % 73 == 0 || (i >= 64 && i < 72))
                                ? 1e-100 : 0.8 + double(i % 19) / 100.0;
    m.D_cont.mut(m.D_cont.size() - 1) = {0.5, 0.5, 0.5};
    m.prepare_products();
    for (uint32_t a : {1U, 2U, 31U, 32U, 33U, 74U, 127U, 259U, 260U, 261U, 1000000000U}) {
        for (uint32_t length : {1U, 2U, 4U, 31U, 32U, 64U, 300U}) {
            long double expected = 1;
            for (uint32_t h = a; h < a + length; ++h) expected *= m.discounts_at(size_t(h) + 1)[0];
            double want = double(expected), got = m.interval_product(a, a + length - 1);
            assert(got >= 0 && got <= 1);
            assert(std::abs(got - want) <= std::max(1e-320, std::abs(want) * 1e-12));
        }
    }
    std::puts("Full-order interval products: passed");
}

void check_deep_hld_fallback() {
    // Two docs sharing a 5000-token run produce ST(T^R) depth > 512, exercising the HLD LCA
    // fallback inside build_weiner_links.
    constexpr size_t L = 5000;
    std::vector<uint32_t> toks;
    toks.reserve(2 * L + 2);
    toks.push_back(1);
    toks.insert(toks.end(), L, 0);
    toks.push_back(2);
    toks.insert(toks.end(), L, 0);
    uint32_t lens[] = {uint32_t(L + 1), uint32_t(L + 1)};
    auto* m = static_cast<AnyGramModel<uint32_t>*>(
        fit_impl<uint32_t>(toks.data(), lens, 2, 4, 0, 1e5, 1e-4, 4, 0));
    assert(m);
    // Walk 0^1 .. 0^L from root: 0^1..0^(L-1) have left neighbors {0,1,2} (c* = 3);
    // 0^L has left neighbors {1,2} (c* = 2).
    AnyGramModel<uint32_t>::View<true> vw(*m);
    uint32_t v = vw.root(0);
    for (size_t k = 1; k <= L; ++k) {
        assert(v > 0 && v < m->n_states);
        assert(vw.len(v) == int32_t(k));
        assert(vw.cstar(v) == (k < L ? 3U : 2U));
        if (k < L) v = vw.trans(v, 0);
    }
    uint32_t probe[] = {0, 0, 0, 0, 0, 0};
    uint32_t plens[] = {6};
    double bits = ag_score(m, probe, plens, 1, 0, 4, nullptr);
    assert(std::isfinite(bits) && bits > 0.0);
    delete m;
    std::puts("Deep tree HLD fallback: passed");
}

int main() {
    for (size_t n : {size_t(0), size_t(1), size_t(2), size_t(8), size_t(1) << 31,
                     (size_t(1) << 32) + 7, (size_t(1) << 40) + 123}) {
        int nt = worker_count(n, 8);
        assert(nt == (n < 8 ? std::max(1, int(n)) : 8));
        assert(worker_count(n, 0) == 1 && worker_count(n, -1) == 1);
        std::atomic<size_t> total{0};
        std::atomic<unsigned> workers{0};
        parallel_for(n, 8, [&](size_t lo, size_t hi, int t) {
            assert(lo <= hi && hi <= n);
            total.fetch_add(hi - lo);
            workers.fetch_or(1U << t);
        });
        assert(total == n && workers == (1U << nt) - 1);
        total = 0;
        parallel_dynamic(n, n / 32 + 1, 8, [&](size_t lo, size_t hi) {
            assert(lo <= hi && hi <= n);
            total.fetch_add(hi - lo);
        });
        assert(total == n);
    }
    std::puts("Large task-count scheduling: passed");
    check_interval_products();
    check_bridge_row();
    check_bridge_bank<uint32_t>();
    check_bridge_bank<uint64_t>();
    std::puts("Shared bridge table keys, collisions and publication: passed");
    check_bridge_memo();
    check_bridge_changes();
    check_cache_bridge_row();
    check_cache_match_depth();
    for (uint32_t V : {16U, 70000U}) {
        check_owned_unpack<uint32_t>(V);
        check_owned_unpack<uint64_t>(V);
    }
    std::puts("Owned compact arrays unpack: passed");
    check_deep_hld_fallback();
}
