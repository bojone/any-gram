// Scores a stream of uint32 document lengths and IDs. Each document starts at
// <s>; the final </s> is not charged. Durations exclude loading and file I/O.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "lm/model.hh"
#include "lm/virtual_interface.hh"

using Clock = std::chrono::steady_clock;

struct Documents {
    std::vector<size_t> offsets;
    std::vector<uint32_t> tokens;

    Documents(const char* path, size_t vocab_size) {
        std::ifstream f(path, std::ios::binary);
        uint32_t n = 0;
        if (!f.read(reinterpret_cast<char*>(&n), sizeof(n)) || !n)
            throw std::runtime_error("missing or empty evaluation stream");
        std::vector<uint32_t> lengths(n);
        if (!f.read(reinterpret_cast<char*>(lengths.data()), n * sizeof(uint32_t)))
            throw std::runtime_error("missing document lengths");
        offsets.resize(size_t(n) + 1);
        for (size_t d = 0; d < n; ++d) offsets[d + 1] = offsets[d] + lengths[d];
        tokens.resize(offsets.back());
        if (!f.read(reinterpret_cast<char*>(tokens.data()), tokens.size() * sizeof(uint32_t)) ||
            f.peek() != EOF || tokens.empty() || *std::max_element(tokens.begin(), tokens.end()) >= vocab_size)
            throw std::runtime_error("invalid token stream or vocabulary size");
    }
};

static double score(const lm::base::Model& model, const std::vector<lm::WordIndex>& ids,
                    const Documents& docs, int threads) {
    const size_t n = docs.offsets.size() - 1;
    const double to_bits = -1.0 / std::log10(2.0);
    std::vector<double> bits(n, 0.0);
    std::atomic<size_t> next{0};
    auto worker = [&] {
        lm::ngram::State state, out;
        for (;;) {
            const size_t start = next.fetch_add(8, std::memory_order_relaxed);
            if (start >= n) break;
            for (size_t d = start; d < std::min(start + 8, n); ++d) {
                model.BeginSentenceWrite(&state);
                double loss = 0.0;
                for (size_t i = docs.offsets[d]; i < docs.offsets[d + 1]; ++i) {
                    loss += model.BaseFullScore(&state, ids[docs.tokens[i]], &out).prob * to_bits;
                    state = out;
                }
                bits[d] = loss;
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < threads; ++i) pool.emplace_back(worker);
    worker();
    for (auto& th : pool) th.join();
    return std::accumulate(bits.begin(), bits.end(), 0.0);
}

int main(int argc, char** argv) try {
    if (argc != 6) {
        std::fprintf(stderr, "usage: %s model.klm vocab_size threads repeats eval.bin\n", argv[0]);
        return 1;
    }
    const size_t vocab_size = std::stoul(argv[2]);
    const int threads = std::stoi(argv[3]), repeats = std::stoi(argv[4]);
    if (threads < 1 || repeats < 0) throw std::invalid_argument("invalid threads or repeats");
    Documents docs(argv[5], vocab_size);
    lm::ngram::Config cfg;
    auto start = Clock::now();
    std::unique_ptr<lm::base::Model> model(lm::ngram::LoadVirtual(argv[1], cfg));
    const double load_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    std::vector<lm::WordIndex> ids(vocab_size);
    for (size_t w = 0; w < vocab_size; ++w) ids[w] = model->BaseVocabulary().Index(std::to_string(w));

    const double bits = score(*model, ids, docs, threads);
    std::printf("%.17g %zu %.6f", bits, docs.tokens.size(), load_ms);
    for (int r = 0; r < repeats; ++r) {
        start = Clock::now();
        const double check = score(*model, ids, docs, threads);
        const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
        if (check != bits) throw std::runtime_error("inconsistent score across repetitions");
        std::printf(" %.9f", elapsed);
    }
    std::puts("");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "kenlm_scorer: %s\n", e.what());
    return 1;
}
