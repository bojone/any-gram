#undef NDEBUG
#include "../any_gram/_core.cpp"
#include <cassert>

using ProbeV1 = const char* (*)(const uint32_t*, const uint32_t*, size_t, uint32_t, int, uint32_t, double*);
using SplitsV1 = const char* (*)(const uint32_t*, const uint32_t*, size_t, uint32_t, int, uint32_t, int,
                                 const uint32_t*, const uint32_t*, const uint32_t*, size_t, double*);
static_assert(std::is_same_v<decltype(&ag_bp_probe_v1), ProbeV1>);
static_assert(std::is_same_v<decltype(&ag_bp_splits_v1), SplitsV1>);

void check_schedule() {
    for (int fail : {1, 0}) {
        try {
            ag::parallel_for(4, 4, [fail](size_t, size_t, int tid) {
                if (tid == fail) throw std::range_error("worker");
            });
            assert(false);
        } catch (const std::range_error& e) {
            assert(std::string(e.what()) == "worker");
        }
    }
    for (size_t n : {0ULL, 1ULL, 9ULL, 1ULL << 31, (1ULL << 32) + 7, (1ULL << 40) + 123}) {
        for (bool dynamic : {false, true}) {
            std::mutex mu;
            std::vector<std::pair<size_t, size_t>> spans;
            auto record = [&](size_t lo, size_t hi, int = 0) {
                std::lock_guard<std::mutex> lock(mu);
                spans.emplace_back(lo, hi);
            };
            if (dynamic) ag::parallel_dynamic(n, n / 32 + 1, 6, record);
            else ag::parallel_for(n, 6, record);
            std::sort(spans.begin(), spans.end());
            size_t end = 0;
            for (auto [lo, hi] : spans) {
                assert(lo == end && hi > lo);
                end = hi;
            }
            assert(end == n);
            if (n >= 32) assert(spans.size() == (dynamic ? 32 : 6));
        }
    }
}

template <typename T> void check_hld() {
    constexpr size_t n = 100000;
    ag::BigVec<T> link(n + 3), top;
    for (size_t i = 1; i < n; ++i) link[i] = T(i + 1);
    link[n] = 0;
    link[n + 1] = n / 2;
    link[n + 2] = n + 1;
    ag::build_hld(link, top);
    for (size_t i = 0; i <= n; ++i) assert(top[i] == 0);
    assert(top[n + 1] == n + 1 && top[n + 2] == n + 1);
}

void check_products() {
    ag::Discounts d;
    std::array<double, ag::Discounts::n_param> gates;
    for (size_t i = 0; i < gates.size(); ++i) gates[i] = 0.1 + (i % 7) * 0.05;
    d.set_from_gates(gates.data());
    for (size_t b = 0; b < d.n_bins; ++b) {
        for (uint32_t lo : {1u, 6u, 7u, 16u, 1000000000u}) {
            double expected = 1;
            for (uint32_t hi = lo; hi < lo + 1024; ++hi) {
                expected *= d.at(hi + 1, b)[0];
                assert(std::abs(d.product(lo, hi, b) - expected) <= std::max(1e-320, expected * 1e-12));
            }
        }
    }
}

void check_descending_lcp() {
    constexpr size_t n = 1024;
    std::array<uint32_t, n + 2> lcp{};
    for (size_t i = 1; i < n; ++i) lcp[i] = uint32_t(n - i);
    lcp[n + 1] = 1;
    std::vector<ag::ChunkRange> chunks{{0, n + 2, -1}};
    std::vector<ag::GiantBucket> giants;
    std::vector<size_t> base;
    const size_t depth = ag::count_suffix_states<uint32_t, uint32_t, 1ULL << 30>(
        lcp.data(), chunks, giants, 1, base);
    assert(depth == n - 1);
}

void check_sparse_slots() {
    using Map = ag::PerturbTurboBase<uint64_t>::SparseEdgeMap;
    constexpr uint64_t states = 1ULL << 39, v = states - 1;
    for (size_t slots : {size_t(4), size_t(1) << 26}) {
        Map map;
        map.init(states, ag::kMaxVocab);
        const uint64_t value = (2ULL << Map::kKindShift) | (slots - 1);
        map.build(v % Map::kShards, {{v, ag::kMaxVocab - 1, value}, {v - Map::kShards, 0, 0}}, slots);
        assert(map.find(v, ag::kMaxVocab - 1) == value);
        assert(map.find(v - Map::kShards, 0) == 0);
        assert(map.find(v, 0) == Map::kMiss);
    }
}

int main() {
    check_sparse_slots();
    check_descending_lcp();
    check_schedule();
    check_hld<uint32_t>();
    check_hld<uint64_t>();
    check_products();
    ag::parallel_for(2, 2, [](size_t, size_t, int) {
        std::vector<uint32_t> order;
        ag::PerturbTurboBase<uint32_t>::parallel_bucket_sort_desc(
            16384, 2, 1, [](size_t i) { return i; }, order);
        assert(order.size() == 16383);
        for (size_t i = 0; i < order.size(); ++i) assert(order[i] == 16383 - i);
    });

    const uint32_t ids[] = {0, 2, 0, 1}, lengths[] = {2, 2};
    ag::Session* model = nullptr;
    assert(!ag_new(ids, lengths, 2, 3, 2, &model));

    auto score = [&] {
        double bits = 0;
        assert(!ag_bits(model, ids, lengths, 2, 0, -1.0, true, nullptr, &bits));
        assert(std::isfinite(bits));
    };
    std::thread worker(score);
    score();
    worker.join();
    assert(!ag_set_threads(model, UINT32_MAX));
    assert(model->threads == 256 && model->fitted().threads == 256);
    assert(!ag_set_threads(model, 1));
    assert(model->threads == 1 && model->fitted().threads == 1);

    const uint32_t rule[] = {2, 0, 1}, offsets[] = {0, 1, 3};
    double delta = 0;
    assert(!ag_delta_bits(model, rule, offsets, 1, 1, false, true, &delta));
    assert(std::abs(delta + std::log2(20001.0 * 20003 / 9)) <= 1e-12);
    ag_free(model);
}
