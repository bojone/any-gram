// Multi-threaded C++ scorer for KenLM binary models (probing / trie) on pre-tokenized uint32 docs.
// Usage: kenlm_scorer <model.klm> <vocab_size> <n_threads> <max_docs_per_bin> <eval.bin>...
// Scores P(w_i | w_0..w_{i-1}) with <s> at document start and WITHOUT charging </s>,
// matching any-gram's evaluation protocol.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "lm/model.hh"
#include "lm/virtual_interface.hh"

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: %s <model.klm> <V> <threads> <max_docs> <eval.bin>...\n", argv[0]);
        return 1;
    }
    lm::ngram::Config cfg;
    auto t_load = std::chrono::steady_clock::now();
    std::unique_ptr<lm::base::Model> model(lm::ngram::LoadVirtual(argv[1], cfg));
    double load_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_load).count();
    const uint32_t V = static_cast<uint32_t>(std::stoul(argv[2]));
    const size_t n_threads = static_cast<size_t>(std::max(1, std::stoi(argv[3])));
    const size_t max_docs = static_cast<size_t>(std::stoull(argv[4]));

    std::vector<lm::WordIndex> ids(V);
    const auto& vocab = model->BaseVocabulary();
    for (uint32_t w = 0; w < V; ++w) ids[w] = vocab.Index(std::to_string(w));

    double total = 0.0;
    size_t total_toks = 0;
    const double inv_log10_2 = 1.0 / std::log10(2.0);  // KenLM stores log10 probabilities
    for (int arg = 5; arg < argc; ++arg) {
        std::ifstream fin(argv[arg], std::ios::binary);
        uint32_t n_docs = 0;
        fin.read(reinterpret_cast<char*>(&n_docs), 4);
        std::vector<uint32_t> lens(n_docs);
        fin.read(reinterpret_cast<char*>(lens.data()), size_t(n_docs) * 4);
        std::vector<size_t> off(size_t(n_docs) + 1, 0);
        for (size_t d = 0; d < n_docs; ++d) off[d + 1] = off[d] + lens[d];
        std::vector<uint32_t> flat(off[n_docs]);
        fin.read(reinterpret_cast<char*>(flat.data()), flat.size() * 4);
        if (max_docs > 0 && max_docs < n_docs) {
            n_docs = static_cast<uint32_t>(max_docs);
            lens.resize(n_docs);
            flat.resize(off[n_docs]);
        }

        std::vector<double> doc_bits(n_docs, 0.0);
        size_t step = (size_t(n_docs) + n_threads - 1) / n_threads;
        std::vector<std::thread> pool;
        for (size_t t = 0; t < n_threads; ++t) {
            size_t lo = std::min(size_t(n_docs), t * step), hi = std::min(size_t(n_docs), lo + step);
            pool.emplace_back([&, lo, hi]() {
                lm::ngram::State st, out;
                for (size_t d = lo; d < hi; ++d) {
                    model->BeginSentenceWrite(&st);
                    double bits = 0.0;
                    for (uint32_t i = 0; i < lens[d]; ++i) {
                        bits -= model->BaseFullScore(&st, ids[flat[off[d] + i]], &out).prob * inv_log10_2;
                        st = out;
                    }
                    doc_bits[d] = bits;
                }
            });
        }
        for (auto& th : pool) th.join();
        for (double b : doc_bits) total += b;
        total_toks += flat.size();
    }
    std::printf("%.8f %zu %.3f\n", total, total_toks, load_ms);
    return 0;
}
