#include "../any_gram/_core.cpp"
#include <cassert>

template <typename IdxT>
void check_owned_unpack(uint32_t V) {
    uint32_t tokens[] = {0, 1, V - 1, 0, 1, V - 1, 1, V - 1, 2, 1, V - 1, 2};
    uint32_t lens[] = {6, 6};
    auto* m = static_cast<AnyGramModel<IdxT>*>(
        fit_impl<IdxT>({tokens, lens, 2}, V, 0, 1e5, 1e-4, 4, 0));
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

void check_mkn_rows() {
    const double D[] = {.25, .75, 1.25};
    Counts1to4 exact;
    DiscountBuckets buckets;
    const uint64_t counts[] = {0, 1, 1, 2, 3, 4, 4, 5, uint64_t(1) << 33};
    for (uint64_t count : counts) {
        exact.add(count);
        buckets.add(count);
    }
    assert(exact.n[0] == 2 && exact.n[1] == 1 && exact.n[2] == 1 && exact.n[3] == 2);
    assert(buckets.sum(D) == 2 * .25 + .75 + 5 * 1.25);
    assert(merge_discount(1, 1, D) == .75 - 2 * .25);
    assert(merge_discount(0, 3, D) == 0.);

    const auto empty = CountRow{}.layer(D);
    assert(empty.direct == 0. && empty.keep == 1.);

    // Enumerate the row {a:1, b:2, c:4}; compare a redirect b -> a with two new a's.
    const CountRow a{7, 1, 2.25};
    const auto redirect = a.edited(7, 3, 2, D);
    const auto inject = a.edited(9, 3, 0, D);
    assert(redirect.discount_sum == 2.5 && inject.discount_sum == 3.25);
    assert(redirect.layer(D).direct == 1.75 / 7 && inject.layer(D).keep == 3.25 / 9);
    double mass = 0.;
    for (uint64_t c : {0u, 1u, 2u, 4u}) mass += CountRow{7, c, 2.25}.layer(D).direct;
    assert(std::abs(mass + a.layer(D).keep - 1.) < 1e-15);

    // Upper and lower layers do not commute. Use explicit interpolation as the oracle.
    Affine chain = a.layer(D);
    chain.append(empty);
    chain.append(redirect.layer(D));
    chain.append_interval(.375, 2, true);
    chain.append_interval(.25, 3, false);
    const auto pred = chain.apply(.2);
    const double tail = .625 / 2 + .375 * (.25 * .2);
    const double want = (.75 + 2.25 * ((1.75 + 2.5 * tail) / 7)) / 7;
    assert(std::abs(pred.p - want) < 1e-15);
    assert(std::abs(pred.backoff - 2.25 / 7 * (2.5 / 7) * .375 * .25) < 1e-15);
    std::puts("MKN row edits, normalization and affine composition: passed");
}

void check_statistics() {
    using Model = AnyGramModel<uint32_t>;
    uint32_t tokens[] = {0,1,2, 3,1,2, 3,1,2, 4,1,5};
    uint32_t lens[] = {3,3,3,3};
    auto* m = static_cast<Model*>(fit_impl<uint32_t>({tokens, lens, 4}, 6, 0, 1e5, 1e-4, 1, 0));
    assert(m);
    m->prepare_top(2, 1);
    Model::View<true> vw(*m);
    m->ensure_loo_meta(vw);
    Model::ExclTable ex;
    std::vector<uint32_t> buf;
    m->build_matched_excl(vw, 1, 4, ex, buf);
    const Model::Statistics<true, false> full{vw, nullptr};
    const Model::Statistics<true, true> fold{vw, &ex};
    assert(full.totals().tokens == 12 && fold.totals().tokens == 9);
    assert(full.active_vocab() == 6 && fold.active_vocab() == 5);
    assert(full.alive(vw.root(0)) && !fold.alive(vw.root(0)));
    assert(full.root_continuations(1) == 3 && fold.root_continuations(1) == 2);

    // Removing 0,1,2 leaves two copies of 3,1,2 but only one distinct left neighbor of 1,2.
    const uint32_t v = vw.root(1), dst = vw.trans(v, 2);
    assert(full.occ(dst) == 3 && fold.occ(dst) == 2);
    assert(full.cstar(1, dst) == 2 && fold.cstar(1, dst) == 1);
    assert(full.edge(v, 1, 2).count == 2 && fold.edge(v, 1, 2).count == 1);
    // An exact walk must stop at the first miss, even when the suffix 1,2 survives.
    assert(fold.walk(0, tokens + 1, 2) == dst && !fold.walk(0, tokens, 3));
    auto bridge = Model::Cursor::exact(full.next(0, 0), 1, vw.S_rep);
    assert(bridge.in_leaf);
    bridge.extend_exact(full, 1);
    assert(bridge.in_leaf && bridge.l == 2 && bridge.leaf_next(vw) == 2);
    bridge.extend_exact(full, 3);
    assert(bridge.l == 0);
    std::unordered_map<uint32_t, double> sums;
    const auto raw = fold.node_raw(v, 1, 2, sums);
    const auto cont = fold.node_cont(v, 1, m->discounts_at(2));
    assert(raw.total == 3 && raw.count == 2 && cont.total == 2 && cont.degree == 2);
    assert(std::abs(raw.discount_sum - (m->D_top[0] + m->D_top[1])) < 1e-14);
    assert(std::abs(cont.discount_sum - 2 * m->discounts_at(2)[0]) < 1e-14);
    assert(full.node_raw(v, 1, 2, sums).total == 4);
    delete m;
    std::puts("Full and excluded rows: raw counts, continuation counts and support: passed");
}

void check_fold_selection() {
    using Model = AnyGramModel<uint32_t>;
    const uint32_t train[] = {0,1,2, 3,4,5}, lens[] = {3,0,3};
    auto* m = static_cast<Model*>(fit_impl<uint32_t>({train, lens, 3}, 6, 0, 1e5, 1e-4, 1, 0));
    assert(m);
    Model::View<true> vw(*m);
    m->ensure_loo_meta(vw);
    const uint32_t query[] = {3,4,5, 0,1,2}, length[] = {6};
    const Documents docs(query, length, 1);
    Model::MatchState match;
    auto collect = [&] { match.collect(vw, docs[0], length[0]); };
    // Overlapping hits cover exactly half per candidate. Break ties in training order.
    assert(m->select_fold(vw, docs, 0, match, 0.5, 1, collect));
    assert(match.coverage.count == 6 && match.excluded.e_beg == 1 && match.excluded.excl_len == 3);
    assert(!m->select_fold(vw, docs, 0, match, 0.51, 1, collect));
    assert(match.excluded.excl_len == 0 && !match.excluded.uni_cnt.get(0));
    delete m;
    std::puts("Unique-span coverage, fold ties and reset: passed");
}

void check_candidate_index() {
    using Model = AnyGramModel<uint32_t>;
    uint32_t train[] = {1, 2, 2, 3}, lens[] = {4};
    auto* m = static_cast<Model*>(fit_impl<uint32_t>({train, lens, 1}, 128, 0, 1e5, 1e-4, 1, 0));
    assert(m);
    Model::View<true> vw(*m);
    uint32_t words[] = {2, 0, 2, 3};
    std::vector<uint32_t> pieces = {3, 2, 3, 3, 2, 1, 1, 2, 2};
    for (uint32_t i = 0; i < 230; ++i) pieces.push_back(i % 101);
    uint32_t offsets[] = {0, 5, 7, 9, 239};
    Model::CandidateIndex splits(words, pieces.data(), offsets, 4);
    const bool found = splits.index_sources(vw);
    assert(found && splits.valid(128));
    assert(!splits.head[0] && splits.head[2] == 3 && splits.next[3] == 1 && !splits.next[1]);
    splits.count_pieces();
    for (size_t c : {0u, 2u, 3u}) {
        const auto* seq = splits.sequence(c);
        const auto* end = seq + splits.length(c);
        std::vector<uint32_t> expected, actual;
        for (auto p = seq; p < end; ++p) {
            const auto& entry = splits.mult[p - pieces.data()];
            assert(entry.previous == std::count(seq, p, *p));
            assert(entry.total == std::count(seq, end, *p));
            if (!entry.previous) expected.push_back(*p);
        }
        splits.for_distinct(c, [&](uint32_t x, uint32_t count) {
            actual.push_back(x);
            assert(count == std::count(seq, end, x));
        });
        assert(expected == actual);
    }
    delete m;
    std::puts("Candidate grouping, first occurrences and multiplicities: passed");
}

template <bool LOO>
void check_step_trace() {
    using Model = AnyGramModel<uint32_t>;
    uint32_t tokens[] = {0,1,2,3,4,5,6,7,8,9,2,3,4,5,
                         0,1,2,3,4,5,6,7,8,9,2,3,4,6,
                         2,3,4,6,7,8,7,8,7,8,7,8,1,0};
    uint32_t lens[] = {14,14,14};
    auto* m = static_cast<Model*>(fit_impl<uint32_t>({tokens, lens, 3}, 11, 0, 1e5, 1e-4, 1, 0));
    assert(m);
    for (int order : {1, 2, 3, 5, 9, 10, 0}) {
        if (order) m->prepare_top(order, 1);
        Model::View<true> vw(*m);
        m->ensure_loo_meta(vw);
        Model::ExclTable fold;
        std::vector<uint32_t> matched;
        if constexpr (LOO) m->build_matched_excl(vw, 1, 15, fold, matched);
        auto* ex = LOO ? &fold : nullptr;
        const Model::Statistics<true, LOO> stats{vw, ex};
        const auto totals = stats.totals();
        Model::BridgeMemo memo;
        Model::StepOut out(order, memo.raw_sd);
        const uint32_t limit = order ? std::min(Model::kDeleteHorizon, uint32_t(order - 1))
                                     : Model::kDeleteHorizon;
        assert(out.max_tail == limit);
        assert(out.use_up1 == (!order || (order >= 2 && order <= 9)));
        for (unsigned d = 0; d < 3; ++d) {
            Model::Cursor st;
            const auto* doc = tokens + 14 * d;
            for (uint32_t i = 0; i < 14; ++i) {
                const auto before = st;
                const auto predicted = m->score_step(
                    stats, st, doc[i], i == 0, order, totals, Model::StepTrace(out));
                auto plain = before;
                const auto direct = m->score_step(stats, plain, doc[i], i == 0, order, totals);
                assert(predicted.p == direct.p && predicted.backoff == direct.backoff);
                if (!i) assert(out.up_lim == 0);
                // Re-score each suffix independently. Below the finite top all layers are continuation rows.
                for (uint32_t t = 0; t < std::min(i, limit); ++t) {
                    Model::Cursor suffix;
                    for (uint32_t j = i - t; j < i; ++j)
                        suffix.advance(stats, doc[j], 0);
                    const auto tail = m->score_step(stats, suffix, doc[i], false, 0, totals);
                    assert(std::abs(out.tail[t].p - tail.p) < 1e-14);
                    assert(std::abs(out.tail[t].backoff - tail.backoff) < 1e-14);
                    const auto restored = out.restore({.125, .625}, t);
                    assert(std::abs(restored.p - (.125 + .625 * tail.p)) < 1e-14);
                    assert(std::abs(restored.backoff - .625 * tail.backoff) < 1e-14);
                }
                if (!out.use_up1) continue;
                // The new suffix is absent: only the source row enters the inserted layer.
                for (uint32_t t = 0; t < std::min(before.l, limit); ++t) {
                    const Model::Cursor missing{};
                    const auto source = vw.root(doc[i - t - 1]);
                    const auto full = m->del_score_restored(
                        stats, before, &missing, 1, doc[i], t, source, true, order, memo);
                    const auto up = out.upper_at(t);
                    auto fast = up.upper;
                    fast.append(m->del_bridge_layer(
                        stats, missing, before, t + 1, t, doc[i], up.wdeg, up.wz, order, memo));
                    assert(std::abs(fast.direct - full.direct) < 1e-14);
                    assert(std::abs(fast.keep - full.keep) < 1e-14);
                }
            }
        }
    }
    delete m;
}

void check_bridge_row() {
    using Model = AnyGramModel<uint32_t>;
    uint32_t tokens[] = {0, 2, 1, 2, 0, 3, 1, 3};
    uint32_t lens[] = {2, 2, 2, 2};
    auto* m = static_cast<Model*>(fit_impl<uint32_t>({tokens, lens, 4}, 5, 0, 1e5, 1e-4, 1, 0));
    assert(m);
    for (int order : {2, 3, 0}) {
        if (order) m->prepare_top(order, 1);
        Model::View<true> vw(*m);
        Model::Cursor bridge{vw.root(1), 1, 1}, source{vw.root(0), 1, 1};
        const double* D = order == 2 ? m->D_top : m->discounts_at(2);
        const Model::Statistics<true, false> stats{vw, nullptr};
        auto correction = m->bridge_intersection(stats, bridge.v_rep, source.v_rep, 1, order == 2, D);
        Model::BridgeMemo memo;
        memo.first = &correction;
        double sum = 0.;
        for (uint32_t z = 0; z < 5; ++z) {
            const auto row = m->del_bridge_layer(
                stats, bridge, source, 1, 0, z, 2, z == 2 || z == 3, order, memo);
            assert(std::abs(row.keep - D[1] / 2.) < 1e-12);
            sum += row.direct + row.keep * m->p1[z];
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
    auto* m = static_cast<Model*>(fit_impl<uint32_t>({tokens, lens, 8}, 7, 0, 1e5, 1e-4, 1, 0));
    assert(m);
    Model::View<true> vw(*m);
    m->ensure_loo_meta(vw);
    Model::ExclTable ex;
    Model::BridgeMemo memo;
    memo.rows.resize(1);
    const double D[] = {0.5, 0.5, 0.5};
    const Model::Statistics<true, true> stats{vw, &ex};
    auto delta = [&](uint32_t x, uint32_t y) {
        uint32_t a = vw.trans(vw.root(x), 1), b = vw.trans(vw.root(y), 1);
        return m->bridge_delta(stats, a, b, 2, 1, true, D, memo);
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
    auto* m = static_cast<Model*>(fit_impl<uint32_t>({tokens.data(), lens.data(), 4}, 12, 0, 1e5, 1e-4, 1, 0));
    assert(m);
    Model::View<true> vw(*m);
    m->ensure_loo_meta(vw);
    uint32_t a = vw.root(1), b = vw.root(3);
    assert(vw.len(a) == 2 && vw.len(b) == 2);
    Model::ExclTable ex;
    std::vector<uint32_t> matched;
    m->build_matched_excl(vw, 1, 1 + lens[0], ex, matched);
    const double D[] = {0.4, 0.85, 1.3};
    const Model::Statistics<true, true> stats{vw, &ex};
    for (bool tracked : {false, true}) {
        if (tracked) {
            for (auto v : {a, b}) stats.context<true>(v, stats.correction(v));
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
                double want = merge_discount(1, raw ? 3 : 1, D)
                            + merge_discount(raw || depth == 2 ? 3 : 1, raw ? 3 : 1, D);
                double got = m->bridge_delta(stats, a, b, depth, 1, raw, D, memo);
                assert(std::abs(got - want) < 1e-12);
            }
        }
    }
    delete m;
    std::puts("LOO bridge bucket changes and implicit rows: passed");
}

void check_cache_mix() {
    const auto empty = CacheMix::unigram(1., 0, 0);
    assert(empty.apply(.25, 0) == .25);
    const auto start = empty.prefix_gradient({.25, 1.}, 0, .25, {.25, 1.});
    assert(start.length_cost == 0. && start.support_gain == 0.);

    // Differentiate the full log score with a fixed suffix path, varying Z and U separately.
    constexpr double p = .17, Z = 9., R = .12, K = .6, h = 1e-4;
    constexpr uint32_t U = 4;
    for (double b : {0., .375, 1.}) {
        const auto root = CacheMix::unigram(b, Z, U);
        for (uint32_t c : {0u, 1u, 4u}) {
            auto log_score = [&](double z, double u, double count) {
                double num = u * p + b * std::max(0., count - .5);
                return std::log2(R + K * num / (u + b * (z - u / 2)));
            };
            const double r = root.apply(p, c);
            const CacheScore out(R + K * r, K);
            assert(std::abs(out.bits + log_score(Z, U, c)) < 1e-14);
            const auto grad = root.prefix_gradient({p, b}, U, r, out);
            double dz = (log_score(Z + h, U, c) - log_score(Z - h, U, c)) / (2 * h);
            double du = (log_score(Z, U + h, c) - log_score(Z, U - h, c)) / (2 * h);
            assert(std::abs(grad.length_cost + dz) < 1e-10);
            assert(std::abs(grad.support_gain - du) < 1e-10);
            for (double add : {0., 1., 20.}) {
                double gain = log_score(Z, U, c + add) - log_score(Z, U, c);
                assert(std::abs(root.hit_gain(c, add, out) - gain) < 1e-14);
            }
        }
    }
    const auto root = CacheMix::unigram(1., 1, 1);
    for (double clipped : {0., 1e-300, 1.}) {
        auto grad = root.prefix_gradient({clipped, 1.}, 1, clipped, {clipped, 1.});
        assert(grad.length_cost == 0. && grad.support_gain == 0.);
    }
    std::puts("Cache forward score, hit difference and prefix derivatives: passed");
}

void check_cache_bridge_row() {
    PrefixCache pc;
    FlatMap<uint32_t, 64> scratch;
    std::vector<PrefixCache::Layer> path;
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
            pc.query_only(prior, gate, doc, 1, y, limit, path);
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
    PrefixCache pc;
    std::vector<PrefixCache::Layer> path;
    uint32_t doc[12];
    for (uint32_t limit : {2u, UINT32_MAX}) {
        for (unsigned mask = 0; mask < (1u << 12); ++mask) {
            pc.reset();
            size_t prev = 0;
            for (uint32_t i = 0; i < 12; ++i) {
                doc[i] = (mask >> i) & 1u;
                pc.query_only(.5, .5, doc, i, doc[i], limit, path);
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

void check_compact_layout() {
    constexpr size_t n = 65 * 256 + 3;
    auto value = [](size_t i) { return uint32_t(i % 257); };
    auto keep = [](size_t i) { return i % 64 == 63 || i % 512 == 0; };
    std::vector<uint64_t> offsets(n + 1);
    for (size_t i = 0; i < n; ++i) {
        const uint64_t span = i / 256 % 2 == 0 ? 65536 : 65535;
        offsets[i + 1] = offsets[i] + (i % 256 == 0 ? span : 0);
    }
    for (int threads : {1, 4}) {
        SparseU8<uint32_t> counts;
        RankBits bits;
        CompactCSR csr;
        counts.build(n, value, threads);
        bits.build(n, keep, threads);
        csr.build(n, [&](size_t i) { return offsets[i]; }, threads);
        size_t rank = 0;
        for (size_t i = 0; i < n; ++i) {
            assert(counts[i] == value(i));
            assert(bits.contains(i) == keep(i) && bits.rank(i) == rank);
            rank += keep(i);
            assert(csr.offset(i) == offsets[i]);
        }
        assert(bits.count() == rank && csr.offset(n) == offsets[n]);
    }
    std::puts("Sparse counts, rank prefixes and CSR block boundaries: passed");
}

template <typename PosT, typename TokT>
void check_suffix_order() {
    BigVec<TokT> text = {3, 1, 2, 1, 2, 1, 3};
    text.insert(text.end(), 129, 1);
    text.insert(text.end(), {2, 1, 2, 1});
    const size_t n = text.size();
    text.resize(n + 8, 0);
    std::vector<size_t> sorted(n);
    for (size_t i = 0; i < n; ++i) sorted[i] = i;
    const auto end = text.begin() + n;
    std::sort(sorted.begin(), sorted.end(), [&](size_t a, size_t b) {
        return std::lexicographical_compare(text.begin() + a, end, text.begin() + b, end);
    });
    BigVec<PosT> sa, offsets, lcp;
    size_t last;
    parallel_sa_lcp(text, n, 3, 4, sa, offsets, last, lcp);
    assert(sa.size() == n && lcp.size() == n && last < n && sorted[last] == n - 1);
    for (size_t r = 0; r < n; ++r) {
        assert(size_t(sa[r]) == sorted[r]);
        size_t k = 0;
        if (r) {
            const size_t a = sorted[r - 1], b = sorted[r];
            while (a + k < n && b + k < n && text[a + k] == text[b + k]) ++k;
        }
        assert(size_t(lcp[r]) == k);
    }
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
        fit_impl<uint32_t>({toks.data(), lens, 2}, 4, 0, 1e5, 1e-4, 4, 0));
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
    check_compact_layout();
    check_suffix_order<uint32_t, uint16_t>();
    check_suffix_order<U40, uint32_t>();
    std::puts("Suffix array and LCP versus lexicographic ordering: passed");
    check_mkn_rows();
    check_interval_products();
    check_statistics();
    check_fold_selection();
    check_candidate_index();
    check_step_trace<false>();
    check_step_trace<true>();
    std::puts("Forward cuts and shifted upper segments versus replay, with and without LOO: passed");
    check_bridge_row();
    check_bridge_bank<uint32_t>();
    check_bridge_bank<uint64_t>();
    std::puts("Shared bridge table keys, collisions and publication: passed");
    check_bridge_memo();
    check_bridge_changes();
    check_cache_mix();
    check_cache_bridge_row();
    check_cache_match_depth();
    for (uint32_t V : {16U, 70000U}) {
        check_owned_unpack<uint32_t>(V);
        check_owned_unpack<uint64_t>(V);
    }
    std::puts("Owned compact arrays unpack: passed");
    check_deep_hld_fallback();
}
