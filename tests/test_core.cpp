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
    for (uint32_t V : {16U, 70000U}) {
        check_owned_unpack<uint32_t>(V);
        check_owned_unpack<uint64_t>(V);
    }
    std::puts("Owned compact arrays unpack: passed");
    check_deep_hld_fallback();
}
