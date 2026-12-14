// any-gram: unified any-order Modified Kneser-Ney language model (orders 1..infinity).
//
// Model family (Shrinkage-MKN, identical definition for every order n and n -> infinity):
//   - Level k = n (finite n only) uses raw counts c(h_{n-1}, w); every lower level k = 2..n-1
//     (and every level k >= 2 when n = infinity) uses left-continuation counts c*(h_{k-1}, w).
//   - Per-order Chen & Goodman discounts are shrunk toward a corpus-wide pooled prior D_glob
//     with weight n_{k,r+1} / (n_{k,r+1} + m_prior). All evidence-bearing orders are estimated;
//     orders without effective evidence use D_glob, with no fixed order cutoff. Continuation
//     discounts are capped at D_glob via a suffix minimum: low orders keep their smaller discounts,
//     while high-order Good-Turing drift toward 1 is clipped to the prior plateau.
//   - Because the global prior and per-order continuation discounts depend only on the corpus
//     (not on n), any finite-n model and the infinity-gram model share identical distributions
//     at all orders < n, and AnyGram(n) == AnyGram(inf) once n > l + 1, where l is the longest
//     matched suffix length of the test prefix.
//
// Index: repeat-only Suffix Automaton built via Suffix Tree duality (SA(T^R) + ST(T^R) + Weiner).
//   - The reversed stream T^R = reverse(SEP doc_0 SEP ... SEP) has suffix tree ST(T^R) whose
//     internal nodes are strictly isomorphic to the repeated states S_rep (occ >= 2) of the
//     forward SAM F: parent == link, string depth == len, leaf count == occ, and non-EOS branch
//     count == c*(s_{L_max}(v)). Unique prefixes (occ == 1) need no state table and follow the
//     raw token stream directly.
//   - Forward transitions on S_rep equal the Weiner links of ST(T^R), computed in parallel per
//     right-extension token via BWT bucket sort, FM-index LF mapping, and HLD LCA in O(E_rep / nt).
//   - Non-longest-suffix lemma: for a repeated state v covering (L_min, L_max], every non-maximal
//     substring s_k (L_min < k < L_max) shares endpos with s_{k+1}, so its left neighbor is unique:
//     c*(s_k) = 1, c*(s_k w) = 1[trans(v, w) != 0], sum_w c* = deg_non_sep(v), and
//     gamma_cont(s_k) = D_{k+1,1} when deg_non_sep(v) > 0 (else 1). Non-maximal intervals [a, b]
//     are skipped in O(1) via the telescoping sum (1 - P_b / P_{a-1}) of prefix products P_m.

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef AG_PYTHON_EXT
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

inline double now_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void log_stage(int verbose, const char* stage, double t0) {
    if (!verbose) return;
    std::fprintf(stderr, "[any-gram] %s done in %.1fs\n", stage, now_sec() - t0);
    std::fflush(stderr);
}

#ifdef _WIN32
#define AG_API __declspec(dllexport)
#else
#define AG_API __attribute__((visibility("default")))
#endif

#if defined(__GNUC__) || defined(__clang__)
#define AG_PREFETCH(ptr, rw) __builtin_prefetch((ptr), (rw), 1)
#else
#define AG_PREFETCH(ptr, rw) ((void)0)
#endif

constexpr char MAGIC[8] = {'A', 'N', 'Y', 'G', 'R', 'A', 'M', '1'};

// Vector during construction; zero-copy view into an mmap region after load().
template <typename T>
struct Vec {
    std::vector<T> storage;
    const T* ptr = nullptr;
    size_t len = 0;

    void assign(size_t n, const T& v) { storage.assign(n, v); ptr = nullptr; }
    void assign(const T* first, const T* last) { storage.assign(first, last); ptr = nullptr; }
    void resize(size_t n) { storage.resize(n); ptr = nullptr; }
    void release() { std::vector<T>().swap(storage); ptr = nullptr; len = 0; }
    void own() {
        if (ptr) { storage.assign(ptr, ptr + len); ptr = nullptr; }
    }
    size_t size() const { return ptr ? len : storage.size(); }
    bool empty() const { return size() == 0; }
    const T* data() const { return ptr ? ptr : storage.data(); }
    const T* active_ptr() const { return empty() ? nullptr : data(); }
    T& mut(size_t i) { return storage[i]; }
    const T& operator[](size_t i) const { return (ptr ? ptr : storage.data())[i]; }

    bool map(const char*& cur, const char* end) {
        if (cur + sizeof(uint64_t) > end) return false;
        uint64_t n;
        std::memcpy(&n, cur, sizeof(n));
        cur += sizeof(n);
        if (n > static_cast<size_t>(end - cur) / sizeof(T)) return false;
        size_t bytes = static_cast<size_t>(n) * sizeof(T), padded = (bytes + 7) & ~size_t(7);
        if (padded < bytes || padded > static_cast<size_t>(end - cur))
            return false;
        ptr = reinterpret_cast<const T*>(cur);
        len = n;
        cur += padded;
        return true;
    }
};

struct MMapFile {
    const char* addr = nullptr;
    size_t size = 0;
#ifdef _WIN32
    HANDLE hfile = INVALID_HANDLE_VALUE, hmap = nullptr;
#else
    int fd = -1;
#endif

    bool open(const char* path) {
#ifdef _WIN32
        hfile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hfile == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER sz;
        if (!GetFileSizeEx(hfile, &sz)) return false;
        size = static_cast<size_t>(sz.QuadPart);
        hmap = CreateFileMappingA(hfile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hmap) return false;
        addr = static_cast<const char*>(MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, 0));
        return addr != nullptr;
#else
        fd = ::open(path, O_RDONLY);
        if (fd < 0) return false;
        struct stat st;
        if (fstat(fd, &st) != 0) return false;
        size = static_cast<size_t>(st.st_size);
        void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) { addr = nullptr; return false; }
        addr = static_cast<const char*>(p);
        return true;
#endif
    }

    MMapFile() = default;
    MMapFile(const MMapFile&) = delete;
    MMapFile& operator=(const MMapFile&) = delete;

    void close() {
#ifdef _WIN32
        if (addr) UnmapViewOfFile(addr);
        if (hmap) CloseHandle(hmap);
        if (hfile != INVALID_HANDLE_VALUE) CloseHandle(hfile);
#else
        if (addr) munmap(const_cast<char*>(addr), size);
        if (fd >= 0) ::close(fd);
#endif
        addr = nullptr;
        size = 0;
#ifndef _WIN32
        fd = -1;
#endif
    }

    ~MMapFile() { close(); }
};

int worker_count(size_t n, int requested) {
    return static_cast<int>(std::min(std::max(size_t(1), n), size_t(std::max(1, requested))));
}

int clamp_threads(int n_threads) { return std::max(1, std::min(n_threads, 256)); }

void parallel_for(size_t n, int n_threads, const std::function<void(size_t, size_t, int)>& fn) {
    n_threads = worker_count(n, n_threads);
    if (n_threads == 1 || n <= 1) {
        fn(0, n, 0);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(n_threads - 1);
    size_t step = (n + n_threads - 1) / n_threads;
    for (int t = 1; t < n_threads; ++t) {
        size_t lo = std::min(n, size_t(t) * step), hi = std::min(n, lo + step);
        pool.emplace_back([=, &fn]() { if (lo < hi) fn(lo, hi, t); });
    }
    fn(0, std::min(n, step), 0);
    for (auto& th : pool) th.join();
}

// Work-stealing block scheduler for loops with skewed per-item cost (SAM states ordered by
// length, or documents of heterogeneous length). Each item is still processed independently.
void parallel_dynamic(size_t n, size_t block, int n_threads,
                      const std::function<void(size_t, size_t)>& fn) {
    n_threads = worker_count(n, n_threads);
    if (n_threads == 1 || n <= block) {
        fn(0, n);
        return;
    }
    std::atomic<size_t> next{0};
    auto worker = [&]() {
        for (size_t lo = next.fetch_add(block, std::memory_order_relaxed); lo < n;
             lo = next.fetch_add(block, std::memory_order_relaxed))
            fn(lo, std::min(n, lo + block));
    };
    std::vector<std::thread> pool;
    pool.reserve(n_threads - 1);
    for (int t = 1; t < n_threads; ++t) pool.emplace_back(worker);
    worker();
    for (auto& th : pool) th.join();
}

struct Blob {
    uint64_t count;
    const char* data;
    size_t bytes;
};

template <typename T>
Blob as_blob(const Vec<T>& v) {
    return {static_cast<uint64_t>(v.size()), reinterpret_cast<const char*>(v.data()),
            v.size() * sizeof(T)};
}

// Streams header + length-prefixed arrays to disk in parallel 32 MiB chunks. Writeback is pipelined
// in 128 MiB windows (kick async flush of the current window, wait and evict the previous one) so
// dirty pages stay bounded (~2 GiB) instead of stalling the writer at the kernel dirty_ratio.
bool write_blobs_parallel(const char* path, const char* hdr, size_t hdr_bytes,
                          const std::vector<Blob>& blobs, int n_threads) {
#ifdef _WIN32
    (void)n_threads;
    std::ofstream os(path, std::ios::binary);
    if (!os) return false;
    os.write(hdr, hdr_bytes);
    for (const auto& b : blobs) {
        os.write(reinterpret_cast<const char*>(&b.count), sizeof(b.count));
        if (b.bytes) os.write(b.data, b.bytes);
        if (b.bytes & 7) { const char zero[8] = {}; os.write(zero, 8 - (b.bytes & 7)); }
    }
    os.close();
    return !os.fail();
#else
    int fd = ::open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    struct Chunk { uint64_t off; const char* data; size_t len; };
    std::vector<Chunk> data_chunks = {{0, hdr, hdr_bytes}};
    std::vector<uint64_t> counts(blobs.size());
    constexpr size_t CHUNK = 32ULL << 20;
    uint64_t off = hdr_bytes;
    for (size_t i = 0; i < blobs.size(); ++i) {
        const auto& b = blobs[i];
        counts[i] = b.count;
        data_chunks.push_back({off, reinterpret_cast<const char*>(&counts[i]), sizeof(uint64_t)});
        off += 8;
        for (size_t p = 0; p < b.bytes; p += CHUNK)
            data_chunks.push_back({off + p, b.data + p, std::min(CHUNK, b.bytes - p)});
        size_t padded = (b.bytes + 7) & ~size_t(7);
        if (padded > b.bytes) {
            static const char zero[8] = {};
            data_chunks.push_back({off + b.bytes, zero, padded - b.bytes});
        }
        off += padded;
    }
    bool ok = ::ftruncate(fd, static_cast<off_t>(off)) == 0;
    auto pwrite_full = [&](uint64_t dst, const char* src, size_t n) {
        size_t done = 0;
        while (done < n) {
            ssize_t w = ::pwrite(fd, src + done, n - done, static_cast<off_t>(dst + done));
            if (w < 0) { if (errno == EINTR) continue; return false; }
            done += static_cast<size_t>(w);
        }
        return true;
    };

    constexpr size_t WINDOW = 128ULL << 20;
    int io_threads = std::max(1, std::min(n_threads, 16));
    std::atomic<bool> io_ok{true};
    parallel_for(data_chunks.size(), io_threads, [&](size_t lo, size_t hi, int) {
        uint64_t prev_off = 0, prev_len = 0, win_off = 0, win_len = 0;
        auto flush_window = [&](uint64_t o, uint64_t n, bool wait) {
#ifdef __linux__
            if (!n) return;
            int flags = SYNC_FILE_RANGE_WRITE;
            if (wait) flags |= SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WAIT_AFTER;
            ::sync_file_range(fd, static_cast<off_t>(o), static_cast<off_t>(n), flags);
            if (wait) ::posix_fadvise(fd, static_cast<off_t>(o), static_cast<off_t>(n), POSIX_FADV_DONTNEED);
#else
            (void)o; (void)n; (void)wait;
#endif
        };
        for (size_t i = lo; i < hi && io_ok.load(std::memory_order_relaxed); ++i) {
            const auto& c = data_chunks[i];
            if (!pwrite_full(c.off, c.data, c.len)) { io_ok.store(false); break; }
            if (!win_len) win_off = c.off;
            win_len += c.len;
            if (win_len >= WINDOW) {
                flush_window(prev_off, prev_len, true);
                flush_window(win_off, win_len, false);
                prev_off = win_off; prev_len = win_len; win_len = 0;
            }
        }
        flush_window(prev_off, prev_len, true);
        flush_window(win_off, win_len, true);
    });
    ok = ok && io_ok.load() && ::close(fd) == 0;
    return ok;
#endif
}

struct Counts1to4 {
    // Chen & Goodman requires exact frequency-of-frequency counts n_1, n_2, n_3, n_4 (not n_{>=4}).
    uint64_t n[4] = {0, 0, 0, 0};
    inline void add(uint64_t c, uint64_t mult = 1) {
        if (c >= 1 && c <= 4) n[c - 1] += mult;
    }
};

template <typename T>
void chen_goodman(const T* counts, double* out3) {
    double n1 = double(counts[0]), n2 = double(counts[1]);
    double n3 = double(counts[2]), n4 = double(counts[3]);
    if (n1 == 0.0 || n2 == 0.0) {
        out3[0] = out3[1] = out3[2] = 0.5;
        return;
    }
    double y = n1 / (n1 + 2.0 * n2);
    double d1 = 1.0 - 2.0 * y * (n2 / n1);
    double d2 = n3 > 0.0 ? 2.0 - 3.0 * y * (n3 / n2) : d1;
    double d3 = (n4 > 0.0 && n3 > 0.0) ? 3.0 - 4.0 * y * (n4 / n3) : d2;
    if (!(d1 > 0.0 && d1 <= 1.0 && d2 > 0.0 && d2 <= 2.0 && d3 > 0.0 && d3 <= 3.0)) d1 = d2 = d3 = y;
    out3[0] = d1; out3[1] = d2; out3[2] = d3;
}

inline double clip_discount(double d, int r) {
    return std::max(0.0, std::min(double(r + 1), d));
}

inline double disc_of(uint64_t c, const double* D) {
    return c ? (c == 1 ? D[0] : (c == 2 ? D[1] : D[2])) : 0.0;
}

inline double discounted(uint64_t c, const double* D) {
    return c ? std::max(double(c) - disc_of(c, D), 0.0) : 0.0;
}

void shrink_discounts(const Counts1to4& counts, const double* prior, double strength, double* out) {
    double local[3];
    chen_goodman(counts.n, local);
    for (int r = 0; r < 3; ++r) {
        double s = double(counts.n[r + 1]), w = s / (s + strength);
        out[r] = clip_discount(w * local[r] + (1.0 - w) * prior[r], r);
    }
}

// IdxT is uint32_t for corpora with 3M < 2^32 (up to ~5 GB text) and uint64_t beyond, so state IDs,
// edge offsets, and occurrence counts never overflow on tens/hundreds of GB. Every outgoing edge is
// packed into a single uint64_t as (tok << TOK_SHIFT) | dst (TOK_SHIFT = 32 or 40, supporting
// vocab_size < 2^23 and up to 2^40 states); lexicographic uint64_t sorting orders edges by token.
template <typename IdxT>
struct SAM {
    using LinkT = std::make_signed_t<IdxT>;
    static constexpr int TOK_SHIFT = sizeof(IdxT) == 4 ? 32 : 40;
    static constexpr uint64_t DST_MASK = (1ULL << TOK_SHIFT) - 1;

    Vec<LinkT> link, len;
    Vec<IdxT> occ;
    Vec<IdxT> root_trans, edge_head;
    Vec<uint64_t> edge_td;

    static inline uint32_t tok_of(uint64_t td) { return static_cast<uint32_t>(td >> TOK_SHIFT); }
    static inline IdxT dst_of(uint64_t td) { return static_cast<IdxT>(td & DST_MASK); }
    static inline uint64_t pack_edge(uint32_t w, IdxT dst) {
        return (uint64_t(w) << TOK_SHIFT) | uint64_t(dst);
    }
};

// Lossless compact containers for the zero-copy mmap-able .agm layout.
constexpr uint8_t OV = 255;

template <typename ValT>
inline ValT overflow_lookup(const Vec<uint64_t>& oi, const Vec<ValT>& ov, size_t i) {
    size_t lo = 0, hi = oi.size();
    while (lo < hi) {
        size_t mid = (lo + hi) >> 1;
        if (oi[mid] < i) lo = mid + 1; else hi = mid;
    }
    return ov[lo];
}

template <typename ValT>
void concat_overflow(std::vector<std::vector<uint64_t>>& ti,
                     std::vector<std::vector<ValT>>& tv,
                     Vec<uint64_t>& oi, Vec<ValT>& ov, int nt) {
    std::vector<size_t> off(nt + 1, 0);
    for (int t = 0; t < nt; ++t) off[t + 1] = off[t] + ti[t].size();
    oi.assign(off[nt], 0);
    ov.assign(off[nt], ValT(0));
    parallel_for(nt, nt, [&](size_t lo, size_t hi, int) {
        for (int t = static_cast<int>(lo); t < static_cast<int>(hi); ++t) {
            std::copy(ti[t].begin(), ti[t].end(), oi.storage.begin() + off[t]);
            std::copy(tv[t].begin(), tv[t].end(), ov.storage.begin() + off[t]);
        }
    });
}

// Values < 255 inline in one byte; >= 255 (under 0.1% of states) in a sorted overflow table.
template <typename WideT>
struct SparseU8 {
    Vec<uint8_t> main;
    Vec<uint64_t> ov_idx;
    Vec<WideT> ov_val;

    inline WideT operator[](size_t i) const {
        uint8_t x = main[i];
        return x != OV ? static_cast<WideT>(x) : overflow_lookup(ov_idx, ov_val, i);
    }

    void release() { main.release(); ov_idx.release(); ov_val.release(); }

    template <typename Getter>
    void build(size_t n, Getter value_at, int n_threads) {
        main.assign(n, 0);
        int nt = worker_count(n, n_threads);
        std::vector<std::vector<uint64_t>> ti(nt);
        std::vector<std::vector<WideT>> tv(nt);
        uint8_t* mp = main.storage.data();
        parallel_for(n, nt, [&](size_t lo, size_t hi, int t) {
            for (size_t i = lo; i < hi; ++i) {
                WideT val = value_at(i);
                if (static_cast<uint64_t>(val) < OV) mp[i] = static_cast<uint8_t>(val);
                else { mp[i] = OV; ti[t].push_back(i); tv[t].push_back(val); }
            }
        });
        concat_overflow(ti, tv, ov_idx, ov_val, nt);
    }
};

inline uint64_t popcnt64(uint64_t x) {
    x -= (x >> 1) & 0x5555555555555555ULL;
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (x * 0x0101010101010101ULL) >> 56;
}

inline uint32_t ctz64(uint64_t x) {
#ifdef _MSC_VER
    unsigned long idx;
    _BitScanForward64(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(__builtin_ctzll(x));
#endif
}

// Poppy rank bitvector: 1 bit/item plus two-level popcount prefixes for O(1) dense-index lookup.
struct RankBlock {
    uint64_t base;
    uint16_t sub[8];
};

struct RankBits {
    Vec<uint64_t> bits;
    Vec<RankBlock> rb;

    void release() { bits.release(); rb.release(); }
    size_t count() const { return rb.empty() ? 0 : static_cast<size_t>(rb[rb.size() - 1].base); }
    inline bool contains(size_t i) const { return (bits[i >> 6] >> (i & 63)) & 1; }
    inline size_t word_pos(size_t w) const {
        const RankBlock& blk = rb[w >> 3];
        return blk.base + blk.sub[w & 7];
    }
    inline size_t rank(size_t i) const {
        return word_pos(i >> 6) + popcnt64(bits[i >> 6] & ((1ULL << (i & 63)) - 1));
    }

    template <typename Pred>
    void build(size_t n, Pred keep, int n_threads) {
        const size_t nw = (n + 63) / 64, nsb = (nw + 7) / 8;
        bits.assign(nw, 0);
        uint64_t* bp = bits.storage.data();
        parallel_for(nw, n_threads, [&](size_t lo, size_t hi, int) {
            for (size_t w = lo; w < hi; ++w) {
                uint64_t b = 0, base = w << 6;
                size_t lim = std::min<size_t>(64, n - base);
                for (size_t j = 0; j < lim; ++j)
                    if (keep(base + j)) b |= 1ULL << j;
                bp[w] = b;
            }
        });
        rb.assign(nsb + 1, RankBlock{});
        uint64_t acc = 0;
        for (size_t sb = 0; sb < nsb; ++sb) {
            rb.storage[sb].base = acc;
            uint16_t sub = 0;
            for (size_t j = 0; j < 8 && ((sb << 3) + j) < nw; ++j) {
                rb.storage[sb].sub[j] = sub;
                sub += static_cast<uint16_t>(popcnt64(bp[(sb << 3) + j]));
            }
            acc += sub;
        }
        rb.storage[nsb].base = acc;
    }

    bool map(const char*& cur, const char* end, size_t n) {
        const size_t nw = (n + 63) / 64;
        return bits.map(cur, end) && bits.size() == nw && rb.map(cur, end) &&
               rb.size() == (nw + 7) / 8 + 1;
    }
};

// CSR offsets: exact uint64_t base every 256 states + uint16_t block-local offsets (2 B/state).
// A 256-state block averages ~380 edges; the rare blocks spanning >= 65536 edges are flagged in a
// block bitmask and store their exact 64-bit offsets in a dense side array. Querying offset(v) is
// a single uint16_t load plus an add on the hot path.
struct CompactCSR {
    Vec<uint64_t> blk_off;
    Vec<uint16_t> local;
    Vec<uint64_t> heavy_blk, heavy_off;  // heavy_off holds 257 uint64_t entries per heavy block

    void release() { blk_off.release(); local.release(); heavy_blk.release(); heavy_off.release(); }

    inline uint64_t offset(size_t v) const {
        size_t b = v >> 8;
        if (heavy_blk.empty() || !((heavy_blk[b >> 6] >> (b & 63)) & 1))
            return blk_off[b] + local[v];
        size_t rank = 0, w = b >> 6;
        for (size_t i = 0; i < w; ++i) rank += popcnt64(heavy_blk[i]);
        rank += popcnt64(heavy_blk[w] & ((1ULL << (b & 63)) - 1));
        return heavy_off[rank * 257 + (v & 255)];
    }

    template <typename Getter>
    void build(size_t S, Getter head_at, int n_threads) {
        if (S == 0) return;
        const size_t NB = (S >> 8) + 1;
        local.assign(S + 1, 0);
        blk_off.assign(NB, 0);
        int nt = worker_count(NB, n_threads);
        std::vector<std::vector<uint64_t>> th(nt);
        std::vector<uint8_t> flags(NB, 0);
        uint16_t* lp = local.storage.data();
        uint64_t* bp = blk_off.storage.data();
        parallel_for(NB, nt, [&](size_t lo, size_t hi, int t) {
            for (size_t b = lo; b < hi; ++b) {
                size_t v0 = b << 8, v1 = std::min(S, v0 + 256);
                uint64_t base = static_cast<uint64_t>(head_at(v0));
                bp[b] = base;
                if (static_cast<uint64_t>(head_at(v1)) - base >= 65536) {
                    flags[b] = 1;
                    for (size_t v = v0; v <= v1; ++v) th[t].push_back(static_cast<uint64_t>(head_at(v)));
                } else {
                    size_t vend = (b + 1 == NB) ? S + 1 : v1;
                    for (size_t v = v0; v < vend; ++v)
                        lp[v] = static_cast<uint16_t>(static_cast<uint64_t>(head_at(v)) - base);
                }
            }
        });
        heavy_blk.assign((NB + 63) / 64, 0);
        size_t n_heavy = 0;
        for (size_t b = 0; b < NB; ++b)
            if (flags[b]) { heavy_blk.storage[b >> 6] |= 1ULL << (b & 63); ++n_heavy; }
        heavy_off.assign(n_heavy * 257, 0);
        if (n_heavy) {
            size_t pos = 0;
            for (int t = 0; t < nt; ++t) {
                std::copy(th[t].begin(), th[t].end(), heavy_off.storage.begin() + pos);
                pos += th[t].size();
            }
        }
    }
};

// Pack edges into 6-byte (uint16_t tok, uint32_t dst) when vocab < 65535 and dst IDs <= 2^32;
// otherwise leave the raw uint64_t edge array untouched.
template <typename IdxT>
void pack_edges6(Vec<uint64_t>& td, Vec<uint8_t>& p6, uint32_t V, size_t max_dst) {
    if (V >= 65535 || max_dst > UINT32_MAX || td.empty()) return;
    const size_t E = td.size();
    // Forward in-place packing: writing [6e, 6e+6) never touches unread slot e+1 at 8(e+1).
    uint8_t* out = reinterpret_cast<uint8_t*>(td.storage.data());
    for (size_t e = 0; e < E; ++e) {
        uint64_t td_e = td.storage[e];
        uint16_t t = static_cast<uint16_t>(SAM<IdxT>::tok_of(td_e));
        uint32_t d = static_cast<uint32_t>(td_e);
        std::memcpy(out + 6 * e, &t, 2);
        std::memcpy(out + 6 * e + 2, &d, 4);
    }
#if defined(__linux__) && defined(MADV_DONTNEED)
    uintptr_t pg_lo = (reinterpret_cast<uintptr_t>(out) + 6 * E + 4095) & ~uintptr_t(4095);
    uintptr_t pg_hi = (reinterpret_cast<uintptr_t>(out) + td.storage.capacity() * 8) & ~uintptr_t(4095);
    if (pg_hi > pg_lo) ::madvise(reinterpret_cast<void*>(pg_lo), pg_hi - pg_lo, MADV_DONTNEED);
#endif
    p6.assign(out, out + 6 * E);
    td.release();
}

// Group states 1..n by key_of(v) in [0, n_buckets) (key < 0 skips the state) into CSR arrays.
template <typename IdxT, typename KeyFn>
void group_by_key(size_t n, size_t n_buckets, KeyFn key_of, std::vector<IdxT>& head,
                  std::vector<IdxT>& arr) {
    head.assign(n_buckets + 1, 0);
    for (size_t v = 1; v <= n; ++v) {
        int64_t k = key_of(v);
        if (k >= 0) ++head[static_cast<size_t>(k) + 1];
    }
    for (size_t b = 1; b <= n_buckets; ++b) head[b] += head[b - 1];
    arr.resize(static_cast<size_t>(head[n_buckets]));
    std::vector<IdxT> cur(head.begin(), head.end() - 1);
    for (size_t v = 1; v <= n; ++v) {
        int64_t k = key_of(v);
        if (k >= 0) arr[cur[static_cast<size_t>(k)]++] = static_cast<IdxT>(v);
    }
}

// Parallel counting sort of indices 0..n-1 into buckets [0, n_buckets); key_of(i) < 0 skips i.
template <typename IdxT, typename KeyFn>
void parallel_bucket_sort(size_t n, size_t n_buckets, int n_threads, KeyFn key_of,
                          std::vector<IdxT>& off, std::vector<IdxT>& out) {
    const int nt = (n_buckets > 262144) ? std::min(worker_count(n, n_threads), 8)
                                        : worker_count(n, n_threads);
    std::vector<IdxT> cnt(size_t(nt) * n_buckets, 0);
    parallel_for(n, nt, [&](size_t lo, size_t hi, int t) {
        IdxT* c = cnt.data() + size_t(t) * n_buckets;
        for (size_t i = lo; i < hi; ++i) {
            int64_t k = key_of(i);
            if (k >= 0) ++c[static_cast<size_t>(k)];
        }
    });
    off.assign(n_buckets + 1, 0);
    IdxT acc = 0;
    for (size_t b = 0; b < n_buckets; ++b) {
        off[b] = acc;
        for (int t = 0; t < nt; ++t) {
            IdxT& cell = cnt[size_t(t) * n_buckets + b];
            IdxT v = cell; cell = acc; acc += v;
        }
    }
    off[n_buckets] = acc;
    out.resize(static_cast<size_t>(acc));
    IdxT* op = out.data();
    parallel_for(n, nt, [&](size_t lo, size_t hi, int t) {
        IdxT* c = cnt.data() + size_t(t) * n_buckets;
        for (size_t i = lo; i < hi; ++i) {
            int64_t k = key_of(i);
            if (k >= 0) op[c[static_cast<size_t>(k)]++] = static_cast<IdxT>(i);
        }
    });
}

// Parallel Suffix Array + Kasai LCP on reversed token stream T[0..M-1] (values shifted by +1 into
// [1..alpha], with T[M..M+7] = 0 sentinels). Resolves most suffixes in one parallel 5-token
// (uint16_t) or 3-token (uint32_t) bucket pass + depth-32 tie-breaker, then runs O(M log M)
// parallel prefix doubling only on residual ties.
template <typename IdxT, typename TokT>
void parallel_sa_lcp(const std::vector<TokT>& T, size_t M, uint32_t alpha, int n_threads,
                     std::vector<IdxT>& sa, std::vector<IdxT>& b_off, IdxT& rank_of_last,
                     std::vector<IdxT>& lcp) {
    const TokT* tp = T.data();
    const size_t NB = size_t(alpha) + 1;
    const int nt = worker_count(M, n_threads);
    constexpr uint32_t H0 = (sizeof(TokT) == 2) ? 5 : 3;

    // 1. Parallel 1-gram counting sort
    parallel_bucket_sort(M, NB, n_threads, [&](size_t i) -> int64_t { return tp[i]; }, b_off, sa);
    IdxT* sap = sa.data();

    // 2. Parallel per-bucket 5/3-token refinement + depth-32 quick compare for small ties
    std::vector<IdxT> isa(M);
    IdxT* isap = isa.data();
    struct Unres { IdxT lo, hi; };
    std::vector<std::vector<Unres>> unres_t(nt);
    std::vector<uint32_t> buckets;
    buckets.reserve(NB);
    for (size_t b = 0; b < NB; ++b) if (b_off[b + 1] > b_off[b]) buckets.push_back(uint32_t(b));
    std::sort(buckets.begin(), buckets.end(), [&](uint32_t a, uint32_t b) {
        return (b_off[a + 1] - b_off[a]) > (b_off[b + 1] - b_off[b]);
    });
    auto key_next = [&](IdxT p) -> uint64_t {
        if constexpr (sizeof(TokT) == 2) {
            return (uint64_t(tp[p + 1]) << 48) | (uint64_t(tp[p + 2]) << 32) |
                   (uint64_t(tp[p + 3]) << 16) | uint64_t(tp[p + 4]);
        } else {
            return (uint64_t(tp[p + 1]) << 32) | uint64_t(tp[p + 2]);
        }
    };
    std::atomic<size_t> next_b{0};
    parallel_for(nt, nt, [&](size_t, size_t, int tid) {
        std::vector<std::pair<uint64_t, IdxT>> buf;
        auto& uq = unres_t[tid];
        while (true) {
            size_t bi = next_b.fetch_add(1, std::memory_order_relaxed);
            if (bi >= buckets.size()) break;
            uint32_t b = buckets[bi];
            IdxT lo = b_off[b], hi = b_off[b + 1], len = hi - lo;
            if (len == 1) { isap[sap[lo]] = lo; continue; }
            buf.resize(len);
            for (IdxT i = 0; i < len; ++i) { IdxT p = sap[lo + i]; buf[i] = {key_next(p), p}; }
            std::sort(buf.begin(), buf.end());
            IdxT i = 0;
            while (i < len) {
                IdxT j = i + 1;
                while (j < len && buf[j].first == buf[i].first) ++j;
                if (j - i == 1) {
                    IdxT p = buf[i].second;
                    sap[lo + i] = p;
                    isap[p] = lo + i;
                } else {
                    for (IdxT k = i; k < j; ++k) sap[lo + k] = buf[k].second;
                    if (j - i <= 64) {
                        auto cmp32 = [&](IdxT a, IdxT b_) -> int {
                            for (uint32_t d = H0; d < 32; ++d) {
                                if (tp[a + d] != tp[b_ + d]) return tp[a + d] < tp[b_ + d] ? -1 : 1;
                                if (tp[a + d] == 0) return 0;
                            }
                            return 0;
                        };
                        std::sort(sap + lo + i, sap + lo + j,
                                  [&](IdxT a, IdxT b_) { return cmp32(a, b_) < 0; });
                        IdxT x = lo + i;
                        while (x < lo + j) {
                            IdxT y = x + 1;
                            while (y < lo + j && cmp32(sap[x], sap[y]) == 0) ++y;
                            if (y - x == 1) isap[sap[x]] = x;
                            else {
                                for (IdxT k = x; k < y; ++k) isap[sap[k]] = y - 1;
                                uq.push_back({x, y});
                            }
                            x = y;
                        }
                    } else {
                        for (IdxT k = i; k < j; ++k) isap[sap[lo + k]] = lo + j - 1;
                        uq.push_back({lo + i, lo + j});
                    }
                }
                i = j;
            }
        }
    });
    std::vector<Unres> large, small;
    for (auto& v : unres_t) {
        for (const auto& u : v) {
            if (u.hi - u.lo > 64) large.push_back(u);
            else small.push_back(u);
        }
    }
    std::vector<std::vector<Unres>>().swap(unres_t);

    // 3. Parallel prefix doubling on unresolved ties only (strict O(M log M) worst-case)
    size_t h = H0;
    while (!large.empty() || !small.empty()) {
        std::vector<std::vector<Unres>> next_l(nt), next_s(nt);
        std::vector<std::vector<std::pair<IdxT, IdxT>>> upd_t(nt);
        if (large.size() > 1) {
            std::sort(large.begin(), large.end(), [](const Unres& a, const Unres& b) {
                return (a.hi - a.lo) > (b.hi - b.lo);
            });
        }
        auto process_block = [&](const Unres& blk, std::vector<std::pair<IdxT, IdxT>>& buf,
                                 std::vector<Unres>& nl, std::vector<Unres>& ns,
                                 std::vector<std::pair<IdxT, IdxT>>& up) {
            IdxT lo = blk.lo, hi = blk.hi, len = hi - lo;
            if (len == 2) {
                IdxT p0 = sap[lo], p1 = sap[lo + 1];
                IdxT r0 = (size_t(p0) + h < M) ? (isap[size_t(p0) + h] + 1) : 0;
                IdxT r1 = (size_t(p1) + h < M) ? (isap[size_t(p1) + h] + 1) : 0;
                if (r0 != r1) {
                    if (r0 > r1) { sap[lo] = p1; sap[lo + 1] = p0; }
                    up.push_back({sap[lo], lo});
                } else {
                    ns.push_back({lo, hi});
                }
                return;
            }
            std::pair<IdxT, IdxT> sbuf[16];
            std::pair<IdxT, IdxT>* bp;
            if (len <= 16) {
                bp = sbuf;
                for (IdxT i = 0; i < len; ++i) {
                    IdxT p = sap[lo + i];
                    bp[i] = {(size_t(p) + h < M) ? (isap[size_t(p) + h] + 1) : 0, p};
                }
                for (IdxT i = 1; i < len; ++i) {
                    auto cur = bp[i];
                    IdxT j = i;
                    while (j > 0 && bp[j - 1] > cur) { bp[j] = bp[j - 1]; --j; }
                    bp[j] = cur;
                }
            } else {
                buf.resize(len);
                bp = buf.data();
                for (IdxT i = 0; i < len; ++i) {
                    IdxT p = sap[lo + i];
                    bp[i] = {(size_t(p) + h < M) ? (isap[size_t(p) + h] + 1) : 0, p};
                }
                std::sort(bp, bp + len);
            }
            IdxT i = 0;
            while (i < len) {
                IdxT j = i + 1;
                while (j < len && bp[j].first == bp[i].first) ++j;
                IdxT new_rk = lo + j - 1;
                for (IdxT k = i; k < j; ++k) {
                    IdxT p = bp[k].second;
                    sap[lo + k] = p;
                    if (j < len) up.push_back({p, new_rk});
                }
                if (j - i > 64) nl.push_back({lo + i, lo + j});
                else if (j - i > 1) ns.push_back({lo + i, lo + j});
                i = j;
            }
        };
        std::atomic<size_t> nxt_l{0}, nxt_s{0};
        parallel_for(nt, nt, [&](size_t, size_t, int tid) {
            std::vector<std::pair<IdxT, IdxT>> buf;
            auto& nl = next_l[tid];
            auto& ns = next_s[tid];
            auto& up = upd_t[tid];
            while (true) {
                size_t idx = nxt_l.fetch_add(1, std::memory_order_relaxed);
                if (idx >= large.size()) break;
                process_block(large[idx], buf, nl, ns, up);
            }
            constexpr size_t BATCH = 512;
            while (true) {
                size_t lo = nxt_s.fetch_add(BATCH, std::memory_order_relaxed);
                if (lo >= small.size()) break;
                size_t hi = std::min(small.size(), lo + BATCH);
                for (size_t idx = lo; idx < hi; ++idx) process_block(small[idx], buf, nl, ns, up);
            }
        });
        parallel_for(nt, nt, [&](size_t lo, size_t hi, int) {
            for (size_t t = lo; t < hi; ++t)
                for (const auto& kv : upd_t[t]) isap[kv.first] = kv.second;
        });
        large.clear();
        small.clear();
        size_t tot_l = 0, tot_s = 0;
        for (int t = 0; t < nt; ++t) { tot_l += next_l[t].size(); tot_s += next_s[t].size(); }
        large.reserve(tot_l);
        small.reserve(tot_s);
        for (int t = 0; t < nt; ++t) {
            large.insert(large.end(), next_l[t].begin(), next_l[t].end());
            small.insert(small.end(), next_s[t].begin(), next_s[t].end());
        }
        h *= 2;
    }
    rank_of_last = isap[M - 1];

    // 4. Parallel Kasai LCP in O(M / nt)
    lcp.assign(M, 0);
    IdxT* lcpp = lcp.data();
    parallel_for(M, nt, [&](size_t lo, size_t hi, int) {
        size_t k = 0;
        for (size_t i = lo; i < hi; ++i) {
            IdxT r = isap[i];
            if (r == 0) { k = 0; continue; }
            size_t j = sap[r - 1];
            while (tp[i + k] == tp[j + k] && tp[i + k] != 0) ++k;
            lcpp[r] = static_cast<IdxT>(k);
            if (k) --k;
        }
    });
}

constexpr size_t HEADER_BYTES = 64;

struct ModelBase {
    uint32_t V = 0;
    int32_t order = 0;  // 0 = infinity; n >= 1 = finite n-gram
    double m_prior = 1e5;
    double eps = 1e-4;
    double D_glob[3] = {0.5, 0.5, 0.5};
    int io_threads = 1;

    virtual ~ModelBase() = default;
    virtual bool save(const char* path) const = 0;
    virtual void unpack(int n_threads) = 0;
    virtual void prepare_top(int32_t q_order, int n_threads) = 0;
    virtual double score_tokens(const uint32_t* tokens, const uint32_t* lens, size_t n_docs,
                                int32_t order, double loo_threshold, int n_threads,
                                double* out_bits) const = 0;
    virtual int64_t sample(const uint32_t* prefix, size_t prefix_len, size_t max_tokens,
                           int32_t q_order, double temperature, int64_t eos_token, uint64_t seed,
                           double* out_probs, uint32_t* out_tokens) const = 0;
};

// Narrow a wide Vec to uint32_t (+ bias) when its maximum fits, releasing the source on success.
template <typename WideT>
void build_slim32(Vec<WideT>& raw, Vec<uint32_t>& out, uint64_t bias, int n_threads) {
    const size_t n = raw.size();
    int nt = worker_count(n, n_threads);
    std::vector<uint64_t> tmax(nt, 0);
    const WideT* rp = raw.data();
    const int64_t b = static_cast<int64_t>(bias);
    parallel_for(n, nt, [&](size_t lo, size_t hi, int t) {
        uint64_t m = 0;
        for (size_t i = lo; i < hi; ++i)
            m = std::max(m, static_cast<uint64_t>(static_cast<int64_t>(rp[i]) + b));
        tmax[t] = m;
    });
    uint64_t mx = 0;
    for (int t = 0; t < nt; ++t) mx = std::max(mx, tmax[t]);
    if (mx >= UINT32_MAX) return;
    out.assign(n, 0);
    uint32_t* op = out.storage.data();
    parallel_for(n, nt, [&](size_t lo, size_t hi, int) {
        for (size_t i = lo; i < hi; ++i)
            op[i] = static_cast<uint32_t>(static_cast<int64_t>(rp[i]) + b);
    });
    raw.release();
}

// Cache-line-aligned AoS state for unpack=True: packs all per-state query fields into 32 B (32-bit)
// or 64 B (64-bit) so each suffix-link hop touches a single cache line instead of 5-7 arrays.
template <typename IdxT>
struct alignas(sizeof(IdxT) == 4 ? 32 : 64) FlatNode {
    using LinkT = std::make_signed_t<IdxT>;
    IdxT edge_begin;
    LinkT link;
    LinkT len;
    IdxT occ;
    IdxT tot_cs;
    uint32_t cstar;
    double gamma;
};
static_assert(sizeof(FlatNode<uint32_t>) == 32 && sizeof(FlatNode<uint64_t>) == 64);

template <typename IdxT>
struct AnyGramModel : ModelBase {
    using LinkT = std::make_signed_t<IdxT>;

    // Repeat-only SAM F (root + all occ >= 2 states, 0..n_states-1). Outgoing edges targeting a
    // unique corpus suffix (occ == 1 at stream position pos) are encoded as n_states + pos and
    // followed directly along corpus16/corpus32 without storing the ~77% unique-prefix states.
    SAM<IdxT> F;  // flat arrays during build and after unpack(); released by compact()
    Vec<uint32_t> link32, root32;
    SparseU8<LinkT> len_c;
    SparseU8<IdxT> occ_c, tot_cs_c;
    SparseU8<uint32_t> cstar_c;  // c*(longest string of repeated state v) <= V + 1
    CompactCSR csr;
    Vec<uint8_t> edge6;
    RankBits gamma_idx;
    Vec<double> gamma_vals;
    Vec<uint16_t> corpus16;
    Vec<uint32_t> corpus32;
    size_t n_states = 0;
    size_t corpus_len = 0;

    Vec<uint32_t> cstar;
    Vec<IdxT> tot_cs;
    Vec<double> gamma_cont;
    Vec<FlatNode<IdxT>> flat_nodes;
    // Lazily built per queried finite order n on repeated states covering length n-1.
    RankBits top_idx;
    Vec<double> top_vals;
    Vec<double> p_emp, p1;
    MMapFile mmap;

    int32_t top_order = -1;  // which finite order top_vals / D_top are currently prepared for
    Vec<std::array<double, 3>> D_cont;
    double D_top[3] = {0.5, 0.5, 0.5};
    std::vector<double> prefix_products;
    std::vector<long double> prefix_logs;
    long double log_prior = 0;
    mutable uint64_t loo_total_tokens = 0;
    mutable uint64_t loo_tot_c1 = 0;
    mutable std::atomic<bool> loo_meta_ready{false};
    mutable std::mutex loo_meta_mu;

    static inline double closed_gamma(IdxT tot, uint32_t deg, const double* D) {
        return (tot == deg) ? D[0] : disc_of(static_cast<uint64_t>(tot), D) / double(tot);
    }

    const double* discounts_at(size_t k) const {
        return D_cont[std::min(k - 2, D_cont.size() - 1)].data();
    }

    void prepare_products() {
        const size_t n = D_cont.size();
        prefix_products.assign(n + 1, 1.0);
        prefix_logs.assign(n + 1, 0.0L);
        log_prior = std::log((long double)D_glob[0]);
        double product = 1.0;
        for (size_t h = 1; h <= n; ++h) {
            if (((h - 1) & 31) == 0) product = 1.0;
            double d = D_cont[h - 1][0];
            prefix_products[h] = product *= d;
            prefix_logs[h] = prefix_logs[h - 1] + std::log((long double)d);
        }
    }

    inline double interval_product(uint32_t a, uint32_t b) const {
        if (a == b) return discounts_at(size_t(a) + 1)[0];
        const size_t last = prefix_products.size() - 1;
        if (b <= last && ((a - 1) >> 5) == ((b - 1) >> 5)) {
            double den = ((a - 1) & 31) ? prefix_products[a - 1] : 1.0;
            double num = prefix_products[b];
            if (std::min(den, num) >= std::numeric_limits<double>::min()) return num / den;
        }
        size_t lo = std::min<size_t>(a - 1, last), hi = std::min<size_t>(b, last);
        size_t tail = (size_t(b) - hi) - (size_t(a) - 1 - lo);
        long double logp = prefix_logs[hi] - prefix_logs[lo] + tail * log_prior;
        return double(std::exp(std::min(0.0L, logp)));
    }

#ifdef _MSC_VER
#define AG_RESTRICT __restrict
#else
#define AG_RESTRICT __restrict__
#endif

    // Query view with base pointers hoisted once; Compact selects the succinct mmap layout vs
    // unpacked flat arrays at compile time.
    template <bool Compact>
    struct View {
        const AnyGramModel& m;
        const size_t S_rep;
        const FlatNode<IdxT>* nodes = nullptr;
        const LinkT* link_w = nullptr;
        const uint32_t *link_32 = nullptr, *root_32 = nullptr;
        const IdxT* root_w = nullptr;
        const uint8_t* edge6;
        const uint64_t* edge_td;
        const uint16_t* corpus16_p;
        const uint32_t* corpus32_p;

        explicit View(const AnyGramModel& model)
            : m(model), S_rep(model.n_states),
              edge6(model.edge6.active_ptr()), edge_td(model.F.edge_td.data()),
              corpus16_p(model.corpus16.active_ptr()), corpus32_p(model.corpus32.active_ptr()) {
            if constexpr (Compact) {
                link_32 = model.link32.active_ptr();
                root_32 = model.root32.active_ptr();
                link_w = model.F.link.active_ptr();
                root_w = model.F.root_trans.active_ptr();
            } else {
                nodes = model.flat_nodes.data();
                root_w = model.F.root_trans.data();
            }
        }

        inline void prefetch_node(size_t v) const {
            if constexpr (!Compact) AG_PREFETCH(nodes + v, 0);
        }
        inline LinkT link(size_t v) const {
            if constexpr (Compact) return link_32 ? static_cast<LinkT>(link_32[v]) - 1 : link_w[v];
            else return nodes[v].link;
        }
        inline LinkT len(size_t v) const {
            if constexpr (Compact) return m.len_c[v];
            else return nodes[v].len;
        }
        inline IdxT root(size_t w) const {
            if constexpr (Compact) return root_32 ? static_cast<IdxT>(root_32[w]) : root_w[w];
            else return root_w[w];
        }
        inline uint32_t cstar(size_t v) const {
            if constexpr (Compact) return m.cstar_c[v];
            else return nodes[v].cstar;
        }
        inline IdxT occ(size_t v) const {
            if constexpr (Compact) return m.occ_c[v];
            else return nodes[v].occ;
        }
        inline IdxT occ_any(IdxT dst) const {
            return static_cast<size_t>(dst) < S_rep ? occ(dst) : IdxT(1);
        }
        inline IdxT tot_cs(size_t v) const {
            if constexpr (Compact) return m.tot_cs_c[v];
            else return nodes[v].tot_cs;
        }
        inline double gamma(size_t v, IdxT tot, const double* D) const {
            if constexpr (!Compact) return nodes[v].gamma;
            if (m.gamma_idx.contains(v)) return m.gamma_vals[m.gamma_idx.rank(v)];
            return closed_gamma(tot, deg_non_sep(static_cast<IdxT>(v)), D);
        }
        template <typename Fn>
        inline auto with_corpus(Fn&& fn) const {
            return corpus16_p ? fn(corpus16_p) : fn(corpus32_p);
        }
        inline uint32_t corpus_at(size_t pos) const {
            return corpus16_p ? static_cast<uint32_t>(corpus16_p[pos]) : corpus32_p[pos];
        }
        inline bool slice_equals(size_t beg, const uint32_t* doc, uint32_t L) const {
            return with_corpus([&](const auto* cp) {
                for (uint32_t i = 0; i < L; ++i)
                    if (cp[beg + i] != doc[i]) return false;
                return true;
            });
        }
        inline uint32_t slice_lcp(size_t pa, size_t pb, uint32_t n) const {
            return with_corpus([&](const auto* cp) {
                uint32_t i = 0;
                while (i < n && cp[pa + i] == cp[pb + i]) ++i;
                return i;
            });
        }
        inline int slice_cmp(size_t pa, size_t pb, uint32_t n) const {
            uint32_t i = slice_lcp(pa, pb, n);
            return i == n ? 0 : (corpus_at(pa + i) < corpus_at(pb + i) ? -1 : 1);
        }
        inline uint64_t eoff(size_t v) const {
            if constexpr (Compact) return m.csr.offset(v);
            else return static_cast<uint64_t>(nodes[v].edge_begin);
        }
        inline uint32_t etok(size_t e) const {
            if constexpr (Compact) if (edge6) { uint16_t t; std::memcpy(&t, edge6 + 6 * e, 2); return t; }
            return SAM<IdxT>::tok_of(edge_td[e]);
        }
        inline IdxT edst(size_t e) const {
            if constexpr (Compact) if (edge6) { uint32_t d; std::memcpy(&d, edge6 + 6 * e + 2, 4); return static_cast<IdxT>(d); }
            return SAM<IdxT>::dst_of(edge_td[e]);
        }
        inline IdxT trans(IdxT v, uint32_t w) const {
            if (v == 0) return root(w);
            uint64_t lo = eoff(v), hi = eoff(v + 1);
            if (hi - lo <= 8) {
                for (; lo < hi; ++lo)
                    if (etok(lo) == w) return edst(lo);
                return 0;
            }
            while (lo < hi) {
                uint64_t mid = (lo + hi) >> 1;
                uint32_t t = etok(mid);
                if (t < w) lo = mid + 1;
                else if (t > w) hi = mid;
                else return edst(mid);
            }
            return 0;
        }
        inline IdxT sep_dst(IdxT v) const {
            uint64_t eb = eoff(v), ee = eoff(v + 1);
            return (ee > eb && etok(ee - 1) == m.V) ? edst(ee - 1) : 0;
        }
        inline uint64_t non_sep_end(IdxT v) const { return eoff(v + 1) - (sep_dst(v) ? 1 : 0); }
        inline uint32_t deg_non_sep(IdxT v) const {
            return static_cast<uint32_t>(non_sep_end(v) - eoff(v));
        }
        inline IdxT eff_count(IdxT v) const {
            IdxT sd = sep_dst(v);
            return occ(v) - (sd ? occ_any(sd) : 0);
        }
    };

    void estimate_discounts(const std::vector<IdxT>& sa, const std::vector<IdxT>& leaf_parent,
                            int n_threads) {
        const size_t S_rep = F.len.size(), M = sa.size();
        const int nt = worker_count(M, n_threads);
        std::vector<size_t> maxima(nt, 1);
        parallel_for(S_rep - 1, nt, [&](size_t lo, size_t hi, int t) {
            size_t longest = 1;
            for (size_t v = lo + 1; v <= hi; ++v) {
                uint32_t c = cstar[v];
                if (c >= 2 && c <= 4) longest = std::max(longest, size_t(F.len[v]));
            }
            maxima[t] = longest;
        });
        const size_t last = *std::max_element(maxima.begin(), maxima.end());
        const size_t hot = std::min<size_t>(last + 1, 256);
        std::vector<Counts1to4> hist(last + 1);
        {
            std::vector<std::array<int64_t, 4>> local(size_t(nt) * hot);
            std::vector<std::array<std::atomic<int64_t>, 4>> shared(last + 1 - hot);
            for (auto& row : shared)
                for (auto& x : row) x.store(0, std::memory_order_relaxed);
            auto add = [&](std::array<int64_t, 4>* part, size_t k, size_t r, int delta) {
                if (k < hot) part[k][r] += delta;
                else shared[k - hot][r].fetch_add(delta, std::memory_order_relaxed);
            };
            parallel_for(S_rep - 1, nt, [&](size_t lo, size_t hi, int t) {
                auto* part = local.data() + size_t(t) * hot;
                for (size_t v = lo + 1; v <= hi; ++v) {
                    size_t len = size_t(F.len[v]);
                    uint32_t c = cstar[v];
                    size_t a = std::max<size_t>(2, size_t(F.len[F.link[v]]) + 1);
                    size_t b = std::min(last, len - (c > 1));
                    if (a <= b) {
                        add(part, a, 0, 1);
                        if (b < last) add(part, b + 1, 0, -1);
                    }
                    if (len >= 2 && c >= 2 && c <= 4) add(part, len, c - 1, 1);
                }
            });
            parallel_for(M, nt, [&](size_t lo, size_t hi, int t) {
                auto* part = local.data() + size_t(t) * hot;
                for (size_t i = lo; i < hi; ++i) {
                    size_t a = std::max<size_t>(2, size_t(F.len[leaf_parent[i]]) + 1);
                    size_t b = std::min(last, M - size_t(sa[i]));
                    if (a <= b) {
                        add(part, a, 0, 1);
                        if (b < last) add(part, b + 1, 0, -1);
                    }
                }
            });
            int64_t running = 0;
            for (size_t k = 2; k <= last; ++k) {
                std::array<int64_t, 4> row{};
                if (k < hot) {
                    for (int t = 0; t < nt; ++t)
                        for (int r = 0; r < 4; ++r) row[r] += local[size_t(t) * hot + k][r];
                } else {
                    for (int r = 0; r < 4; ++r) row[r] = shared[k - hot][r].load(std::memory_order_relaxed);
                }
                running += row[0];
                hist[k].n[0] = static_cast<uint64_t>(running);
                for (int r = 1; r < 4; ++r) hist[k].n[r] = static_cast<uint64_t>(row[r]);
            }
        }
        std::fill_n(D_glob, 3, 0.5);
        uint64_t scale = 0;
        for (size_t k = 2; k <= last; ++k) scale = std::max(scale, hist[k].n[1]);
        if (scale) {
            long double pool[4] = {};
            for (size_t k = 2; k <= last; ++k) {
                long double w = (long double)hist[k].n[1] / scale;
                for (int r = 0; r < 4; ++r) pool[r] += w * hist[k].n[r];
            }
            chen_goodman(pool, D_glob);
        }
        const std::array<double, 3> prior = {D_glob[0], D_glob[1], D_glob[2]};
        D_cont.assign(last, prior);
        for (size_t k = 2; k <= last; ++k)
            shrink_discounts(hist[k], D_glob, m_prior, D_cont.mut(k - 2).data());
        for (size_t i = D_cont.size() - 1; i-- > 0;)
            for (int r = 0; r < 3; ++r)
                D_cont.mut(i)[r] = std::min(D_cont[i][r], D_cont[i + 1][r]);
        while (D_cont.size() > 1 && D_cont[D_cont.size() - 2] == prior) D_cont.storage.pop_back();
        prepare_products();
        top_order = -1;
        top_idx.release();
        top_vals.release();
    }

    void compact(int n_threads) {
        const FlatNode<IdxT>* fn = flat_nodes.active_ptr();
        const size_t S = fn ? n_states : (n_states = F.len.size());
        auto len_at = [&](size_t v) -> LinkT { return fn ? fn[v].len : F.len[v]; };
        auto occ_at = [&](size_t v) -> IdxT { return fn ? fn[v].occ : F.occ[v]; };
        auto cs_at = [&](size_t v) -> uint32_t { return fn ? fn[v].cstar : cstar[v]; };
        auto tot_at = [&](size_t v) -> IdxT { return fn ? fn[v].tot_cs : tot_cs[v]; };
        auto gam_at = [&](size_t v) -> double { return fn ? fn[v].gamma : gamma_cont[v]; };
        auto head_at = [&](size_t v) -> IdxT { return fn ? fn[v].edge_begin : F.edge_head[v]; };
        if (fn) {
            F.link.resize(S);
            parallel_for(S, n_threads, [&](size_t lo, size_t hi, int) {
                for (size_t v = lo; v < hi; ++v) F.link.storage[v] = fn[v].link;
            });
        }
        // ~84% of S_rep states have gamma_cont == D1 (all cs == 1) or disc(tot)/tot (deg_non_sep == 1);
        // store explicit doubles only for the remaining ~16% via RankBits.
        gamma_idx.build(S, [&](size_t v) {
            if (v == 0) return false;
            IdxT tot = tot_at(v);
            if (tot == 0) return false;
            IdxT eb = head_at(v), ee = head_at(v + 1);
            uint32_t deg = static_cast<uint32_t>(
                ee - eb - (ee > eb && SAM<IdxT>::tok_of(F.edge_td[ee - 1]) == V ? 1 : 0));
            if (tot != deg && deg != 1) return true;
            const double* D = discounts_at(size_t(len_at(v)) + 1);
            return gam_at(v) != closed_gamma(tot, deg, D);
        }, n_threads);
        gamma_vals.assign(gamma_idx.count(), 1.0);
        const size_t nw = gamma_idx.bits.size();
        const uint64_t* gb = gamma_idx.bits.data();
        double* gv = gamma_vals.storage.data();
        parallel_for(nw, n_threads, [&](size_t lo, size_t hi, int) {
            for (size_t w = lo; w < hi; ++w) {
                uint64_t b = gb[w];
                if (!b) continue;
                size_t pos = gamma_idx.word_pos(w), base = w << 6;
                while (b) {
                    gv[pos++] = gam_at(base + ctz64(b));
                    b &= b - 1;
                }
            }
        });
        gamma_cont.release();
        build_slim32(F.link, link32, 1, n_threads);
        len_c.build(S, len_at, n_threads); F.len.release();
        build_slim32(F.root_trans, root32, 0, n_threads);
        occ_c.build(S, occ_at, n_threads); F.occ.release();
        cstar_c.build(S, cs_at, n_threads); cstar.release();
        tot_cs_c.build(S, tot_at, n_threads); tot_cs.release();
        csr.build(S, head_at, n_threads); F.edge_head.release();
        flat_nodes.release();
        pack_edges6<IdxT>(F.edge_td, edge6, V, n_states + corpus_len);
    }

    // Expand succinct arrays into cache-line-aligned AoS FlatNodes for maximum scoring throughput.
    void unpack(int n_threads) override {
        if (!csr.local.active_ptr()) return;
        const size_t S = n_states;
        const View<true> vw(*this);
        const size_t E = static_cast<size_t>(csr.offset(S));
        flat_nodes.resize(S + 1);
        F.root_trans.resize(V + 1);
        F.edge_td.resize(E);
        FlatNode<IdxT>* fn = flat_nodes.storage.data();
        fn[S] = FlatNode<IdxT>{static_cast<IdxT>(E), -1, 0, 0, 0, 0, 1.0};
        parallel_for(E, n_threads, [&](size_t lo, size_t hi, int) {
            for (size_t e = lo; e < hi; ++e)
                F.edge_td.storage[e] = SAM<IdxT>::pack_edge(vw.etok(e), vw.edst(e));
        });
        parallel_for(std::max(S, size_t(V) + 1), n_threads, [&](size_t lo, size_t hi, int) {
            for (size_t v = lo; v < hi; ++v) {
                if (v < S) {
                    LinkT L_v = vw.len(v);
                    IdxT t = vw.tot_cs(v);
                    double g = (v > 0 && t > 0) ? vw.gamma(v, t, discounts_at(size_t(L_v) + 1)) : 1.0;
                    fn[v] = FlatNode<IdxT>{
                        static_cast<IdxT>(csr.offset(v)), vw.link(v), L_v, vw.occ(v), t, vw.cstar(v), g
                    };
                }
                if (v <= V) F.root_trans.storage[v] = vw.root(v);
            }
        });
        F.link.release(); link32.release(); len_c.release(); root32.release(); edge6.release();
        occ_c.release(); cstar_c.release(); tot_cs_c.release(); csr.release();
        gamma_idx.release(); gamma_vals.release();
        corpus16.own(); corpus32.own();
        p_emp.own(); p1.own(); D_cont.own();
        mmap.close();
    }

    void prepare_top(int32_t q_order, int n_threads) override {
        if (top_order == q_order || q_order < 2 || n_states == 0) return;
        if (csr.local.active_ptr()) prepare_top_impl<true>(q_order, n_threads);
        else prepare_top_impl<false>(q_order, n_threads);
        top_order = q_order;
    }

    template <bool Compact>
    void prepare_top_impl(int32_t q_order, int n_threads) {
        const View<Compact> vw(*this);
        const size_t S = n_states;
        std::vector<Counts1to4> part(n_threads);
        std::vector<uint64_t> ge2_part(n_threads, 0);
        parallel_for(S - 1, n_threads, [&](size_t lo, size_t hi, int t) {
            Counts1to4 local;
            uint64_t sum_ge2 = 0;
            for (size_t idx = lo; idx < hi; ++idx) {
                IdxT v = static_cast<IdxT>(idx + 1);
                int64_t L_hi = vw.len(v), L_lo = vw.len(vw.link(v)) + 1;
                if (L_lo <= q_order && L_hi >= q_order) {
                    uint64_t oc = static_cast<uint64_t>(vw.occ(v));
                    local.add(oc);
                    sum_ge2 += oc;
                }
            }
            part[t] = local;
            ge2_part[t] = sum_ge2;
        });
        Counts1to4 cg_raw;
        uint64_t occ_ge2_sum = 0;
        for (int t = 0; t < n_threads; ++t) {
            for (int r = 0; r < 4; ++r) cg_raw.n[r] += part[t].n[r];
            occ_ge2_sum += ge2_part[t];
        }
        // Exact identity: total length-q_order occurrences in T[0..M-1] is M - q_order + 1.
        cg_raw.n[0] = (corpus_len >= static_cast<size_t>(q_order))
                          ? (corpus_len - static_cast<size_t>(q_order) + 1 - occ_ge2_sum)
                          : 0;
        shrink_discounts(cg_raw, D_glob, m_prior, D_top);
        for (int r = 0; r < 3; ++r) D_top[r] = std::min(D_top[r], D_glob[r]);
        const LinkT h = static_cast<LinkT>(q_order - 1);
        top_idx.build(S, [&](size_t v) { return v > 0 && vw.len(v) >= h && vw.len(vw.link(v)) < h; },
                      n_threads);
        const size_t nw = top_idx.bits.size();
        const uint64_t* tb = top_idx.bits.data();
        top_vals.assign(top_idx.count(), 1.0);
        double* tv = top_vals.storage.data();
        parallel_dynamic(nw, 64, n_threads, [&](size_t lo, size_t hi) {
            for (size_t w = lo; w < hi; ++w) {
                uint64_t b = tb[w];
                if (!b) continue;
                size_t pos = top_idx.word_pos(w), base = w << 6;
                while (b) {
                    IdxT v = static_cast<IdxT>(base + ctz64(b));
                    b &= b - 1;
                    IdxT C = vw.eff_count(v);
                    if (C > 0) {
                        uint32_t r1 = 0, r2 = 0, r3 = 0;
                        uint64_t eb = vw.eoff(v), ee = vw.eoff(v + 1) - (vw.sep_dst(v) ? 1 : 0);
                        for (uint64_t e = eb; e < ee; ++e) {
                            IdxT oc = vw.occ_any(vw.edst(e));
                            r1 += (oc == 1); r2 += (oc == 2); r3 += (oc >= 3);
                        }
                        tv[pos] = (D_top[0] * r1 + D_top[1] * r2 + D_top[2] * r3) / double(C);
                    }
                    ++pos;
                }
            }
        });
    }

    bool save(const char* path) const override {
        char hdr[HEADER_BYTES];
        char* p = hdr;
        auto put = [&](const void* src, size_t n) { std::memcpy(p, src, n); p += n; };
        const uint32_t flags = sizeof(IdxT) == 8 ? 1U : 0U, reserved = 0;
        put(MAGIC, 8);
        put(&V, sizeof(V));
        put(&order, sizeof(order));
        put(&m_prior, sizeof(m_prior));
        put(&eps, sizeof(eps));
        put(D_glob, sizeof(D_glob));
        put(&flags, sizeof(flags));
        put(&reserved, sizeof(reserved));

        // A handle expanded via unpack() holds FlatNodes; compact them again before saving.
        if (!csr.local.active_ptr() && !flat_nodes.empty())
            const_cast<AnyGramModel*>(this)->compact(io_threads);

        uint8_t lay[8] = {
            static_cast<uint8_t>(link32.active_ptr() ? 4 : sizeof(LinkT)),
            static_cast<uint8_t>(root32.active_ptr() ? 4 : sizeof(IdxT)),
            static_cast<uint8_t>(edge6.active_ptr() ? 6 : 8),
            static_cast<uint8_t>(V < 65535 ? 2 : 4),
            0, 0, 0, 0
        };
        Vec<uint8_t> layout;
        layout.assign(lay, lay + 8);
        std::vector<Blob> blobs = {
            as_blob(layout),
            link32.active_ptr() ? as_blob(link32) : as_blob(F.link),
            as_blob(len_c.main), as_blob(len_c.ov_idx), as_blob(len_c.ov_val),
            root32.active_ptr() ? as_blob(root32) : as_blob(F.root_trans),
            as_blob(occ_c.main), as_blob(occ_c.ov_idx), as_blob(occ_c.ov_val),
            as_blob(csr.blk_off), as_blob(csr.local), as_blob(csr.heavy_blk), as_blob(csr.heavy_off),
            edge6.active_ptr() ? as_blob(edge6) : as_blob(F.edge_td),
            as_blob(cstar_c.main), as_blob(cstar_c.ov_idx), as_blob(cstar_c.ov_val),
            as_blob(tot_cs_c.main), as_blob(tot_cs_c.ov_idx), as_blob(tot_cs_c.ov_val),
            as_blob(gamma_idx.bits), as_blob(gamma_idx.rb), as_blob(gamma_vals),
            lay[3] == 2 ? as_blob(corpus16) : as_blob(corpus32),
            as_blob(p_emp), as_blob(p1), as_blob(D_cont)
        };
        return write_blobs_parallel(path, hdr, sizeof(hdr), blobs, io_threads);
    }

    template <typename WideT>
    static bool map_slim(Vec<WideT>& raw, Vec<uint32_t>& slim, const char*& cur, const char* end,
                         uint8_t w, size_t n) {
        if (w == 4) return slim.map(cur, end) && slim.size() == n;
        return w == sizeof(WideT) && raw.map(cur, end) && raw.size() == n;
    }

    template <typename WideT>
    static bool map_sparse(SparseU8<WideT>& s, const char*& cur, const char* end, size_t n) {
        return s.main.map(cur, end) && s.main.size() == n && s.ov_idx.map(cur, end) &&
               s.ov_val.map(cur, end) && s.ov_idx.size() == s.ov_val.size();
    }

    bool load(const char* path) {
        if (!mmap.open(path)) return false;
        const char* cur = mmap.addr;
        const char* end = mmap.addr + mmap.size;
        if (static_cast<size_t>(end - cur) < HEADER_BYTES + 16) return false;
        auto take = [&](void* dst, size_t n) { std::memcpy(dst, cur, n); cur += n; };
        cur += 8;
        take(&V, sizeof(V));
        take(&order, sizeof(order));
        take(&m_prior, sizeof(m_prior));
        take(&eps, sizeof(eps));
        take(D_glob, sizeof(D_glob));
        cur += 8;
        if (V == 0 || V >= (1U << 23) || order < 0 || !(m_prior > 0) || !(eps > 0)) return false;
        Vec<uint8_t> layout;
        if (!layout.map(cur, end) || layout.size() < 8 || end - cur < 8) return false;
        const uint8_t* lay = layout.data();
        uint64_t S = 0;
        std::memcpy(&S, cur, 8);
        if (S == 0 || !map_slim(F.link, link32, cur, end, lay[0], S) ||
            !map_sparse(len_c, cur, end, S) ||
            !map_slim(F.root_trans, root32, cur, end, lay[1], V + 1) ||
            !map_sparse(occ_c, cur, end, S))
            return false;
        n_states = S;
        if (!csr.blk_off.map(cur, end) || csr.blk_off.size() != (S >> 8) + 1 ||
            !csr.local.map(cur, end) || csr.local.size() != S + 1 ||
            !csr.heavy_blk.map(cur, end) || !csr.heavy_off.map(cur, end))
            return false;
        size_t n_heavy = 0;
        for (size_t i = 0; i < csr.heavy_blk.size(); ++i) n_heavy += popcnt64(csr.heavy_blk[i]);
        if (csr.heavy_off.size() != n_heavy * 257) return false;
        if (lay[2] == 6) {
            if (!edge6.map(cur, end) || edge6.size() % 6 != 0) return false;
        } else if (lay[2] != 8 || !F.edge_td.map(cur, end)) {
            return false;
        }
        if (!map_sparse(cstar_c, cur, end, S) || !map_sparse(tot_cs_c, cur, end, S) ||
            !gamma_idx.map(cur, end, S) || !gamma_vals.map(cur, end) ||
            gamma_vals.size() != gamma_idx.count())
            return false;
        if (lay[3] == 2) {
            if (!corpus16.map(cur, end)) return false;
            corpus_len = corpus16.size();
        } else if (lay[3] == 4) {
            if (!corpus32.map(cur, end)) return false;
            corpus_len = corpus32.size();
        } else {
            return false;
        }
        if (!p_emp.map(cur, end) || p_emp.size() != V || !p1.map(cur, end) || p1.size() != V ||
            !D_cont.map(cur, end) || D_cont.empty() || cur != end)
            return false;
        for (size_t k = 0; k < D_cont.size(); ++k) {
            const auto& d = D_cont[k];
            if (!(d[0] > 0.0 && d[0] <= 1.0 && d[1] >= 0.0 && d[1] <= 2.0 &&
                  d[2] >= 0.0 && d[2] <= 3.0)) return false;
        }
        const auto& tail = D_cont[D_cont.size() - 1];
        if (!std::equal(tail.begin(), tail.end(), D_glob)) return false;
        prepare_products();
        top_order = -1;
        return true;
    }

    double score_tokens(const uint32_t* tokens, const uint32_t* lens, size_t n_docs,
                        int32_t q_order, double loo_threshold, int n_threads,
                        double* out_bits) const override {
        if (n_states == 0 && loo_threshold >= 0.0) return -1.0;
        if (csr.local.active_ptr())
            return score_impl<true>(tokens, lens, n_docs, q_order, loo_threshold, n_threads, out_bits);
        return score_impl<false>(tokens, lens, n_docs, q_order, loo_threshold, n_threads, out_bits);
    }

    struct ExclEdge { uint32_t tok, cnt; int32_t next; };
    struct ExclNode {
        uint32_t occ_e = 0, eff_e = 0, d_cstar = 0, lost_deg = 0;
        uint32_t tok0 = UINT32_MAX, cnt0 = 0;
        int32_t edge_head = -1;
        IdxT tot_cs_loo = 0;
        double gamma_cont_loo = 1.0, gamma_top_loo = 1.0;
        bool cont_cached = false, top_cached = false;
    };
    template <typename K, size_t InitCap = 1024>
    struct FlatMap {
        std::vector<K> skey;
        std::vector<uint32_t> sval;  // 0 = empty slot
        size_t cnt = 0, mask = 0;

        static inline size_t hash(K k) {
            uint64_t x = static_cast<uint64_t>(k);
            x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
            x ^= x >> 27; x *= 0x94d049bb133111ebULL;
            return static_cast<size_t>(x ^ (x >> 31));
        }
        void clear() {
            if (mask) std::memset(sval.data(), 0, (mask + 1) * sizeof(uint32_t));
            cnt = 0;
        }
        void grow() {
            auto ok = std::move(skey);
            auto ov = std::move(sval);
            size_t cap = ok.empty() ? InitCap : ok.size() * 2;
            skey.assign(cap, 0);
            sval.assign(cap, 0);
            mask = cap - 1;
            for (size_t j = 0; j < ok.size(); ++j) {
                if (!ov[j]) continue;
                size_t i = hash(ok[j]) & mask;
                while (sval[i]) i = (i + 1) & mask;
                skey[i] = ok[j]; sval[i] = ov[j];
            }
        }
        inline uint32_t get(K k) const {
            if (!mask) return 0;
            size_t i = hash(k) & mask;
            while (uint32_t v = sval[i]) {
                if (skey[i] == k) return v;
                i = (i + 1) & mask;
            }
            return 0;
        }
        inline uint32_t& upsert(K k) {
            if (!mask || (cnt + 1) * 10 > (mask + 1) * 6) grow();
            size_t i = hash(k) & mask;
            while (sval[i] && skey[i] != k) i = (i + 1) & mask;
            if (!sval[i]) { skey[i] = k; ++cnt; }
            return sval[i];
        }
    };
    struct MatchHit { size_t end; uint32_t cnt; int64_t last_end; };
    struct ExclTable {
        FlatMap<IdxT, 4096> node_idx;
        std::vector<ExclNode> nodes;
        std::vector<IdxT> node_keys;
        FlatMap<uint32_t> uni_cnt, uni_cs_loo;
        std::vector<ExclEdge> edges;
        std::vector<uint32_t> parent, indeg, queue;
        size_t e_beg = 0, e_end = 0;
        uint32_t excl_len = 0;
        uint64_t lost_c1 = 0;

        void reset(uint32_t Le, size_t beg, size_t end) {
            node_idx.clear(); nodes.clear(); node_keys.clear();
            uni_cnt.clear(); uni_cs_loo.clear(); edges.clear();
            parent.clear(); indeg.clear(); queue.clear();
            e_beg = beg; e_end = end; excl_len = Le; lost_c1 = 0;
        }
        inline ExclNode* find_node(IdxT k) { uint32_t v = node_idx.get(k); return v ? &nodes[v - 1] : nullptr; }
        inline const ExclNode* find_node(IdxT k) const { uint32_t v = node_idx.get(k); return v ? &nodes[v - 1] : nullptr; }
        inline uint32_t get_node(IdxT k) {
            uint32_t& slot = node_idx.upsert(k);
            if (!slot) { slot = static_cast<uint32_t>(nodes.size()) + 1; nodes.emplace_back(); node_keys.push_back(k); }
            return slot - 1;
        }
        inline bool is_excl_leaf(size_t pos) const { return e_beg < e_end && pos >= e_beg && pos < e_end; }
        inline uint32_t sub_cnt(size_t S_rep, IdxT dst, uint32_t cnt) const {
            return (static_cast<size_t>(dst) >= S_rep && !is_excl_leaf(static_cast<size_t>(dst) - S_rep)) ? 0 : cnt;
        }
        inline void add_next(ExclNode& nd, uint32_t w, uint32_t cnt = 1) {
            if (nd.tok0 == UINT32_MAX) { nd.tok0 = w; nd.cnt0 = cnt; return; }
            if (nd.tok0 == w) { nd.cnt0 += cnt; return; }
            for (int32_t e = nd.edge_head; e >= 0; e = edges[size_t(e)].next)
                if (edges[size_t(e)].tok == w) { edges[size_t(e)].cnt += cnt; return; }
            int32_t ei = static_cast<int32_t>(edges.size());
            edges.push_back({w, cnt, nd.edge_head});
            nd.edge_head = ei;
        }
        inline uint32_t next_cnt(const ExclNode& nd, uint32_t w) const {
            if (nd.tok0 == w) return nd.cnt0;
            for (int32_t e = nd.edge_head; e >= 0; e = edges[size_t(e)].next)
                if (edges[size_t(e)].tok == w) return edges[size_t(e)].cnt;
            return 0;
        }
        template <typename Fn>
        inline void for_edges(const ExclNode& nd, Fn fn) const {
            if (nd.tok0 != UINT32_MAX) fn(nd.tok0, nd.cnt0);
            for (int32_t e = nd.edge_head; e >= 0; e = edges[size_t(e)].next)
                fn(edges[size_t(e)].tok, edges[size_t(e)].cnt);
        }
    };

    template <bool Compact, bool LOO>
    static inline bool alive_dst(const View<Compact>& vw, const ExclTable* ex, IdxT dst,
                                 const ExclNode** out_nd = nullptr) {
        if (!dst) return false;
        if constexpr (!LOO) return true;
        if (static_cast<size_t>(dst) >= vw.S_rep)
            return !ex->is_excl_leaf(static_cast<size_t>(dst) - vw.S_rep);
        const ExclNode* nd = ex->find_node(dst);
        if (out_nd) *out_nd = nd;
        return !nd || nd->occ_e < static_cast<uint32_t>(vw.occ(dst));
    }

    template <bool LOO = false, bool Compact>
    inline IdxT cstar_at(const View<Compact>& vw, LinkT k, IdxT dst, const ExclNode* nd) const {
        if (static_cast<size_t>(dst) >= n_states)
            return (static_cast<size_t>(dst) - n_states == static_cast<size_t>(k)) ? 0 : 1;
        if (vw.len(dst) != k + 1) return 1;
        uint32_t cs = vw.cstar(dst);
        if constexpr (LOO) {
            uint32_t dc = nd ? nd->d_cstar : 0;
            cs = cs > dc ? cs - dc : 0;
        }
        return static_cast<IdxT>(cs);
    }

    template <bool LOO = false, bool Compact>
    inline IdxT cstar_ext(const View<Compact>& vw, const ExclTable* ex, LinkT k, IdxT dst) const {
        const ExclNode* nd = nullptr;
        return alive_dst<Compact, LOO>(vw, ex, dst, &nd) ? cstar_at<LOO>(vw, k, dst, nd) : 0;
    }

    // Streaming automaton cursor shared by score_impl(), next_probs(), and generate().
    struct Hit { IdxT dst = 0, rep = 0; uint32_t len = 0, rep_len = 0; };
    struct Cursor {
        IdxT v_rep = 0;
        uint32_t l_rep = 0, l = 0;
        bool in_leaf = false;
        size_t leaf_pos = 0;

        template <bool Compact>
        inline uint32_t leaf_next(const View<Compact>& vw, size_t M, uint32_t V_) const {
            return (in_leaf && leaf_pos + 1 < M) ? vw.corpus_at(leaf_pos + 1) : V_;
        }

        template <bool Compact, bool LOO = false>
        inline void apply_hits(const View<Compact>& vw, const ExclTable* ex, uint32_t w, uint32_t nw, Hit hit) {
            const size_t S_rep = vw.S_rep;
            auto finish_rep = [&]() {
                if (hit.rep) {
                    v_rep = hit.rep; l_rep = hit.rep_len;
                } else {
                    IdxT rd = vw.root(w);
                    if (static_cast<size_t>(rd) < S_rep && alive_dst<Compact, LOO>(vw, ex, rd)) {
                        v_rep = rd; l_rep = 1;
                    } else { v_rep = 0; l_rep = 0; }
                }
            };
            if (in_leaf && nw == w) {
                ++leaf_pos; ++l; finish_rep();
            } else {
                if (!hit.dst) {
                    IdxT rd = vw.root(w);
                    if (alive_dst<Compact, LOO>(vw, ex, rd)) { hit.dst = rd; hit.len = 1; }
                }
                if (!hit.dst) {
                    in_leaf = false; v_rep = 0; l_rep = 0; l = 0;
                } else if (static_cast<size_t>(hit.dst) < S_rep) {
                    in_leaf = false; v_rep = hit.dst; l_rep = hit.len; l = hit.len;
                } else {
                    in_leaf = true; leaf_pos = static_cast<size_t>(hit.dst) - S_rep; l = hit.len;
                    if (hit.len == 1) { v_rep = 0; l_rep = 0; }
                    else finish_rep();
                }
            }
        }

        template <bool Compact>
        void advance(const View<Compact>& vw, uint32_t w, int32_t q_order, size_t M, uint32_t V_) {
            if (q_order == 1) return;
            if (q_order >= 2 && l >= static_cast<uint32_t>(q_order - 1)) {
                uint32_t hn = static_cast<uint32_t>(q_order - 1);
                if (l_rep >= hn) {
                    while (v_rep != 0 && vw.len(vw.link(v_rep)) >= static_cast<LinkT>(hn))
                        v_rep = static_cast<IdxT>(vw.link(v_rep));
                    in_leaf = false; l_rep = hn;
                }
                l = hn;
            }
            uint32_t nw = leaf_next(vw, M, V_);
            Hit hit;
            IdxT cur = v_rep;
            uint32_t k = l_rep;
            while (k >= 1 && cur != 0) {
                if (IdxT cdst = vw.trans(cur, w)) {
                    if (!hit.dst) { hit.dst = cdst; hit.len = k + 1; }
                    if (static_cast<size_t>(cdst) < vw.S_rep) { hit.rep = cdst; hit.rep_len = k + 1; break; }
                }
                cur = static_cast<IdxT>(vw.link(cur));
                k = static_cast<uint32_t>(vw.len(cur));
            }
            apply_hits(vw, nullptr, w, nw, hit);
        }
    };

    template <bool Compact>
    void ensure_loo_meta(const View<Compact>& vw) const {
        if (loo_meta_ready.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(loo_meta_mu);
        if (loo_meta_ready.load(std::memory_order_relaxed)) return;
        uint64_t nt = 0, tc1 = 0;
        for (uint32_t w = 0; w < V; ++w) {
            if (IdxT rw = vw.root(w)) {
                nt += static_cast<uint64_t>(vw.occ_any(rw));
                tc1 += static_cast<uint64_t>(cstar_ext(vw, nullptr, 0, rw));
            }
        }
        loo_total_tokens = nt;
        loo_tot_c1 = tc1;
        loo_meta_ready.store(true, std::memory_order_release);
    }

    // Build per-document exclusion counts by recording each position's representative state
    // and merging bottom-up via Kahn topological order on the induced suffix-link tree.
    template <bool Compact>
    void build_excl_table(const View<Compact>& vw, const uint32_t* excl, uint32_t Le,
                          ExclTable& ex, size_t known_beg, size_t known_end,
                          uint32_t leaf_from = UINT32_MAX) const {
        ex.reset(Le, known_beg, known_end);
        const size_t M = corpus_len;
        Cursor st;
        uint32_t last_vi = UINT32_MAX;

        for (uint32_t i = 0; i < Le; ++i) {
            uint32_t w = excl[i];
            ex.uni_cnt.upsert(w) += 1;
            st.advance(vw, w, 0, M, V);
            IdxT rv = st.v_rep;
            if (!rv) { last_vi = UINT32_MAX; continue; }
            uint32_t vi = ex.get_node(rv);
            last_vi = vi;
            ExclNode& nd = ex.nodes[vi];
            if (i >= leaf_from && st.l_rep == i + 1 && static_cast<uint32_t>(vw.len(rv)) == i + 1)
                nd.d_cstar += 1;
            if (st.in_leaf && st.l > st.l_rep && st.l_rep >= 1 && i >= st.l_rep &&
                static_cast<uint32_t>(vw.len(rv)) == st.l_rep && ex.is_excl_leaf(st.leaf_pos))
                nd.d_cstar += 1;
            nd.occ_e += 1;
            if (i + 1 < Le) ex.add_next(nd, excl[i + 1]);
        }

        // Expand ancestors in BFS-like order (ex.nodes grows as parents are created).
        ex.parent.assign(ex.nodes.size(), UINT32_MAX);
        ex.indeg.assign(ex.nodes.size(), 0);
        for (size_t vi = 0; vi < ex.nodes.size(); ++vi) {
            IdxT p = static_cast<IdxT>(vw.link(ex.node_keys[vi]));
            if (!p) continue;
            uint32_t pi = ex.get_node(p);
            if (pi >= ex.parent.size()) { ex.parent.push_back(UINT32_MAX); ex.indeg.push_back(0); }
            ex.parent[vi] = pi;
            ex.indeg[pi] += 1;
        }
        const size_t n_nodes = ex.nodes.size();
        for (uint32_t vi = 0; vi < n_nodes; ++vi)
            if (ex.indeg[vi] == 0) ex.queue.push_back(vi);
        for (size_t qi = 0; qi < ex.queue.size(); ++qi) {
            uint32_t vi = ex.queue[qi], pi = ex.parent[vi];
            if (pi == UINT32_MAX) continue;
            ex.nodes[pi].occ_e += ex.nodes[vi].occ_e;
            ex.for_edges(ex.nodes[vi], [&](uint32_t tok, uint32_t cnt) {
                ex.add_next(ex.nodes[pi], tok, cnt);
            });
            if (--ex.indeg[pi] == 0) ex.queue.push_back(pi);
        }

        for (auto& nd : ex.nodes) nd.eff_e = (Le > 1) ? nd.occ_e : 0;
        if (Le > 1) {
            for (uint32_t vi = last_vi; vi != UINT32_MAX; vi = ex.parent[vi])
                ex.nodes[vi].eff_e -= 1;
        }
        for (size_t vi = 0; vi < n_nodes; ++vi) {
            if (ex.parent[vi] != UINT32_MAX &&
                ex.nodes[vi].occ_e >= static_cast<uint32_t>(vw.occ(ex.node_keys[vi])))
                ex.nodes[ex.parent[vi]].d_cstar += 1;
        }
        for (size_t j = 0; j < ex.uni_cnt.sval.size(); ++j) {
            if (!ex.uni_cnt.sval[j]) continue;
            uint32_t w = ex.uni_cnt.skey[j];
            IdxT rw = vw.root(w);
            uint32_t cs0 = static_cast<uint32_t>(cstar_ext(vw, nullptr, 0, rw));
            uint32_t cs1 = static_cast<uint32_t>(cstar_ext<true>(vw, &ex, 0, rw));
            if (cs1 != cs0) { ex.uni_cs_loo.upsert(w) = cs1 + 1; ex.lost_c1 += (cs0 - cs1); }
        }
    }

    template <bool Compact>
    void ensure_cont_cache(const View<Compact>& vw, ExclTable& ex, IdxT cur,
                           ExclNode& nd) const {
        if (nd.cont_cached) return;
        const LinkT k = vw.len(cur);
        const double* D = discounts_at(size_t(k) + 1);
        IdxT tot0 = vw.tot_cs(cur);
        double s_disc = tot0 > 0 ? vw.gamma(cur, tot0, D) * double(tot0) : 0.0;
        int64_t tot1 = static_cast<int64_t>(tot0);
        uint32_t lost = 0;
        ex.for_edges(nd, [&](uint32_t tok, uint32_t) {
            IdxT d2 = vw.trans(cur, tok);
            if (!d2) return;
            if (!alive_dst<Compact, true>(vw, &ex, d2)) ++lost;
            IdxT cs0 = cstar_ext(vw, nullptr, k, d2), cs1 = cstar_ext<true>(vw, &ex, k, d2);
            if (cs1 != cs0) {
                tot1 -= static_cast<int64_t>(cs0) - static_cast<int64_t>(cs1);
                s_disc += disc_of(static_cast<uint64_t>(cs1), D) - disc_of(static_cast<uint64_t>(cs0), D);
            }
        });
        nd.tot_cs_loo = tot1 > 0 ? static_cast<IdxT>(tot1) : 0;
        nd.gamma_cont_loo = (tot1 > 0) ? std::max(0.0, s_disc) / double(tot1) : 1.0;
        nd.lost_deg = lost;
        nd.cont_cached = true;
    }

    template <bool Compact>
    double top_gamma_loo(const View<Compact>& vw, ExclTable& ex, IdxT cur,
                         ExclNode& nd, IdxT C0, IdxT C1) const {
        if (!nd.top_cached) {
            double sd = top_vals[top_idx.rank(cur)] * double(C0);
            ex.for_edges(nd, [&](uint32_t tok, uint32_t cnt) {
                IdxT d2 = vw.trans(cur, tok);
                if (!d2) return;
                uint64_t o0 = static_cast<uint64_t>(vw.occ_any(d2));
                uint32_t sub = ex.sub_cnt(n_states, d2, cnt);
                uint64_t o1 = o0 > sub ? o0 - sub : 0;
                sd += disc_of(o1, D_top) - disc_of(o0, D_top);
            });
            nd.gamma_top_loo = std::max(0.0, sd) / double(C1);
            nd.top_cached = true;
        }
        return nd.gamma_top_loo;
    }

    template <bool Compact>
    bool find_exact_doc(const View<Compact>& vw, const uint32_t* doc, uint32_t L,
                        size_t& out_beg, size_t& out_end,
                        uint32_t* out_leaf_from = nullptr) const {
        const size_t S_rep = n_states, M = corpus_len;
        IdxT rv = vw.root(V);
        if (!rv || static_cast<size_t>(rv) >= S_rep) return false;
        Cursor st;
        st.v_rep = rv; st.l_rep = 1; st.l = 1;
        uint32_t leaf_from = UINT32_MAX;
        for (uint32_t i = 0; i < L; ++i) {
            st.advance(vw, doc[i], 0, M, V);
            if (st.l != i + 2) return false;
            if (st.in_leaf && leaf_from == UINT32_MAX) leaf_from = i;
        }
        if (st.in_leaf) {
            if (st.leaf_pos + 1 >= M || vw.corpus_at(st.leaf_pos + 1) != V) return false;
            out_end = st.leaf_pos + 1;
            out_beg = out_end - L;
            if (out_leaf_from) *out_leaf_from = leaf_from;
            return true;
        }
        IdxT sd = vw.sep_dst(st.v_rep);
        if (!sd) return false;
        if (static_cast<size_t>(sd) >= S_rep) {
            out_end = static_cast<size_t>(sd) - S_rep;
            out_beg = out_end - L;
        } else {
            out_beg = 0;
            out_end = 0;
        }
        return true;
    }

    template <bool Compact>
    bool find_matched_doc(const View<Compact>& vw, const uint32_t* doc, uint32_t L,
                          double threshold, std::unordered_map<size_t, MatchHit>& hits,
                          size_t& out_beg, size_t& out_end) const {
        hits.clear();
        const size_t M = corpus_len;
        Cursor st;
        size_t cbeg = 0, cend = 0;
        for (uint32_t i = 0; i < L; ++i) {
            st.advance(vw, doc[i], 0, M, V);
            if (st.in_leaf) {
                size_t pos = st.leaf_pos, beg, end;
                if (pos >= cbeg && pos < cend) { beg = cbeg; end = cend; }
                else {
                    beg = pos; while (beg > 0 && vw.corpus_at(beg - 1) != V) --beg;
                    end = pos + 1; while (end < M && vw.corpus_at(end) != V) ++end;
                    cbeg = beg; cend = end;
                }
                auto& h = hits.try_emplace(beg, MatchHit{end, 0, -1}).first->second;
                int64_t lo = std::max(static_cast<int64_t>(i) - static_cast<int64_t>(st.l) + 1,
                                      h.last_end + 1);
                if (lo <= static_cast<int64_t>(i)) {
                    h.cnt += static_cast<uint32_t>(static_cast<int64_t>(i) - lo + 1);
                    h.last_end = static_cast<int64_t>(i);
                }
            }
        }
        size_t best_beg = 0;
        MatchHit best{0, 0, -1};
        for (const auto& kv : hits)
            if (kv.second.cnt > best.cnt || (kv.second.cnt == best.cnt && kv.first < best_beg)) {
                best_beg = kv.first; best = kv.second;
            }
        if (best.cnt > 0 && double(best.cnt) >= threshold * double(L)) {
            out_beg = best_beg; out_end = best.end;
            return true;
        }
        return false;
    }

    template <bool Compact, bool LOO>
    inline double score_step(const View<Compact>& vw, ExclTable* ex, Cursor& st, uint32_t w,
                             bool doc_start, int32_t q_order, uint64_t n1, uint64_t tc1) const {
        const size_t S_rep = n_states, M = corpus_len;
        uint32_t nw = st.leaf_next(vw, M, V);
        Hit hit;
        double p;
        if (q_order == 1 || doc_start) {
            if constexpr (LOO) {
                IdxT rw = vw.root(w);
                uint64_t cw = rw ? static_cast<uint64_t>(vw.occ_any(rw)) : 0;
                uint64_t ce = ex->uni_cnt.get(w);
                p = (double(cw > ce ? cw - ce : 0) + eps) / (double(n1) + eps * double(V));
            } else {
                p = p_emp[w];
            }
        } else {
            p = 0.0;
            double prod = 1.0;
            uint32_t k;
            IdxT cur = st.v_rep;
            auto record_hit = [&](IdxT dst, bool dst_ok, uint32_t k_len) {
                if (!dst_ok || hit.rep) return;
                if (!hit.dst) { hit.dst = dst; hit.len = k_len + 1; }
                if (static_cast<size_t>(dst) < S_rep) { hit.rep = dst; hit.rep_len = k_len + 1; }
            };
            auto apply_interval = [&](IdxT u, ExclNode* nd_u, bool dst_ok, uint32_t k_lo, uint32_t k_hi) {
                uint32_t deg = vw.deg_non_sep(u);
                if constexpr (LOO) {
                    if (nd_u) {
                        ensure_cont_cache(vw, *ex, u, *nd_u);
                        deg = deg > nd_u->lost_deg ? deg - nd_u->lost_deg : 0;
                    }
                }
                if (deg > 0) {
                    double P = interval_product(k_lo, k_hi);
                    if (dst_ok) p += prod * ((1.0 - P) / double(deg));
                    prod *= P;
                }
            };

            if (q_order >= 2 && st.l >= uint32_t(q_order - 1)) {
                uint32_t hn = static_cast<uint32_t>(q_order - 1);
                k = static_cast<uint32_t>(q_order - 2);
                if (st.l_rep >= hn) {
                    while (cur != 0 && vw.len(vw.link(cur)) >= static_cast<LinkT>(hn))
                        cur = static_cast<IdxT>(vw.link(cur));
                    st.in_leaf = false; st.v_rep = cur; st.l_rep = hn; st.l = hn;
                    IdxT top_dst = 0;
                    ExclNode* nd_top = nullptr;
                    if (cur != 0) {
                        IdxT C0 = vw.eff_count(cur);
                        top_dst = vw.trans(cur, w);
                        if constexpr (LOO) {
                            nd_top = ex->find_node(cur);
                            uint32_t eff_e = nd_top ? nd_top->eff_e : 0;
                            IdxT C1 = C0 > static_cast<IdxT>(eff_e) ? C0 - static_cast<IdxT>(eff_e) : 0;
                            if (C1 > 0) {
                                uint64_t cw0 = top_dst ? static_cast<uint64_t>(vw.occ_any(top_dst)) : 0;
                                uint32_t ne = nd_top ? ex->next_cnt(*nd_top, w) : 0;
                                uint32_t ce = ex->sub_cnt(S_rep, top_dst, ne);
                                p = discounted(cw0 > ce ? cw0 - ce : 0, D_top) / double(C1);
                                prod = nd_top ? top_gamma_loo(vw, *ex, cur, *nd_top, C0, C1)
                                              : top_vals[top_idx.rank(cur)];
                            }
                        } else if (C0 > 0) {
                            IdxT cw = top_dst ? vw.occ_any(top_dst) : 0;
                            p = discounted(static_cast<uint64_t>(cw), D_top) / double(C0);
                            prod = top_vals[top_idx.rank(cur)];
                        }
                    }
                    bool top_ok = alive_dst<Compact, LOO>(vw, ex, top_dst);
                    record_hit(top_dst, top_ok, hn);
                    if (cur != 0) {
                        IdxT lk = static_cast<IdxT>(vw.link(cur));
                        uint32_t lk_len = static_cast<uint32_t>(vw.len(lk));
                        if (k > lk_len) apply_interval(cur, nd_top, top_ok, lk_len + 1, k);
                        cur = lk; k = lk_len;
                    }
                } else {
                    st.l = hn;
                    if (nw < V) {
                        if (w == nw) p = discounted(1, D_top);
                        prod = D_top[0];
                    }
                }
            } else {
                k = (q_order >= 2) ? std::min(st.l, static_cast<uint32_t>(q_order - 2)) : st.l;
            }

            if (st.in_leaf && k > st.l_rep) {
                if (nw < V) {
                    double P = interval_product(st.l_rep + 1, k);
                    if (w == nw) p += prod * (1.0 - P);
                    prod *= P;
                }
                k = st.l_rep;
            }

            // Walk each ancestor of cur on S_rep exactly once, recording transition hits.
            while (k >= 1 && cur != 0) {
                IdxT lk = static_cast<IdxT>(vw.link(cur));
                if (lk) vw.prefetch_node(lk);
                ExclNode* nd_cur = nullptr;
                if constexpr (LOO) nd_cur = ex->find_node(cur);
                IdxT cdst = vw.trans(cur, w);
                const ExclNode* nd_dst = nullptr;
                bool dst_ok = alive_dst<Compact, LOO>(vw, ex, cdst, &nd_dst);
                record_hit(cdst, dst_ok, k);
                uint32_t lk_len = static_cast<uint32_t>(vw.len(lk)), k_hi = k;
                if (vw.len(cur) == static_cast<LinkT>(k)) {
                    const double* D = discounts_at(size_t(k) + 1);
                    IdxT tot_u = vw.tot_cs(cur);
                    double gam = tot_u > 0 ? vw.gamma(cur, tot_u, D) : 1.0;
                    if constexpr (LOO) {
                        if (nd_cur) {
                            ensure_cont_cache(vw, *ex, cur, *nd_cur);
                            tot_u = nd_cur->tot_cs_loo;
                            gam = nd_cur->gamma_cont_loo;
                        }
                    }
                    if (tot_u > 0) {
                        IdxT csw = dst_ok ? cstar_at<LOO>(vw, static_cast<LinkT>(k), cdst, nd_dst) : 0;
                        p += prod * (discounted(static_cast<uint64_t>(csw), D) / double(tot_u));
                        prod *= gam;
                    }
                    --k_hi;
                }
                if (k_hi > lk_len) apply_interval(cur, nd_cur, dst_ok, lk_len + 1, k_hi);
                cur = lk; k = lk_len;
            }

            if constexpr (LOO) {
                double p1_w = 1.0 / double(V);
                if (tc1 > 0) {
                    uint32_t v = ex->uni_cs_loo.get(w);
                    uint32_t cs = v ? v - 1
                                    : static_cast<uint32_t>(cstar_ext(vw, nullptr, 0, vw.root(w)));
                    p1_w = (1.0 - eps) * (double(cs) / double(tc1)) + eps / double(V);
                }
                p += prod * p1_w;
            } else {
                p += prod * p1[w];
            }
        }
        double bits = std::max(0.0, -std::log2(std::max(p, 1e-300)));
        if (q_order != 1) st.template apply_hits<Compact, LOO>(vw, ex, w, nw, hit);
        return bits;
    }

    template <bool Compact, bool LOO>
    double score_doc(const View<Compact>& vw, ExclTable* ex, const uint32_t* doc, uint32_t L,
                     int32_t q_order, double* out_bits) const {
        uint64_t n1 = 0, tc1 = 0;
        if constexpr (LOO) {
            n1 = loo_total_tokens > ex->excl_len ? loo_total_tokens - ex->excl_len : 0;
            tc1 = loo_tot_c1 > ex->lost_c1 ? loo_tot_c1 - ex->lost_c1 : 0;
        }
        double acc = 0.0;
        Cursor st;
        for (uint32_t i = 0; i < L; ++i) {
            uint32_t w = doc[i];
            if (w >= V) return -1.0;
            double bits = score_step<Compact, LOO>(vw, ex, st, w, i == 0, q_order, n1, tc1);
            if (out_bits) out_bits[i] = bits;
            acc += bits;
        }
        return acc;
    }

    template <bool Compact>
    double score_impl(const uint32_t* AG_RESTRICT tokens, const uint32_t* AG_RESTRICT lens,
                      size_t n_docs, int32_t q_order, double loo_threshold, int n_threads,
                      double* AG_RESTRICT out_bits) const {
        const View<Compact> vw(*this);
        const bool use_loo = (loo_threshold >= 0.0);
        if (use_loo) ensure_loo_meta(vw);
        std::vector<size_t> doc_off(n_docs + 1, 0);
        for (size_t d = 0; d < n_docs; ++d) doc_off[d + 1] = doc_off[d] + lens[d];
        std::vector<size_t> nonempty;
        for (size_t d = 0; d < n_docs; ++d) if (lens[d] > 0) nonempty.push_back(d);
        std::sort(nonempty.begin(), nonempty.end(),
                  [&](size_t a, size_t b) { return lens[a] > lens[b]; });

        // Verify whether the query matches the stored training stream SEP doc_0 SEP ... SEP.
        // If so, skip per-doc exact searches and derive prefix uniqueness from neighbor LCPs.
        auto doc_beg = [&](size_t d) { return doc_off[d] + d + 1; };
        bool own_corpus = use_loo && !nonempty.empty() && (doc_off[n_docs] + n_docs + 1 == corpus_len) &&
                          vw.corpus_at(0) == V;
        std::vector<uint32_t> doc_leaf_from;
        if (own_corpus) {
            std::atomic<int> ok{1};
            parallel_for(n_docs, n_threads, [&](size_t lo, size_t hi, int) {
                for (size_t d = lo; d < hi && ok.load(std::memory_order_relaxed); ++d) {
                    size_t beg = doc_beg(d);
                    if (vw.corpus_at(beg + lens[d]) != V || !vw.slice_equals(beg, tokens + doc_off[d], lens[d]))
                        ok.store(0, std::memory_order_relaxed);
                }
            });
            own_corpus = (ok.load(std::memory_order_relaxed) != 0);
        }
        if (own_corpus) {
            doc_leaf_from.assign(n_docs, UINT32_MAX);
            std::vector<size_t> lex(nonempty.begin(), nonempty.end());
            std::sort(lex.begin(), lex.end(), [&](size_t a, size_t b) {
                int c = vw.slice_cmp(doc_beg(a), doc_beg(b), std::min(lens[a], lens[b]));
                return c != 0 ? c < 0 : lens[a] < lens[b];
            });
            std::vector<uint32_t> adj_lcp(lex.size(), 0);
            if (lex.size() > 1) {
                parallel_for(lex.size() - 1, n_threads, [&](size_t lo, size_t hi, int) {
                    for (size_t j = lo; j < hi; ++j)
                        adj_lcp[j] = vw.slice_lcp(doc_beg(lex[j]), doc_beg(lex[j + 1]),
                                                  std::min(lens[lex[j]], lens[lex[j + 1]]));
                });
            }
            parallel_for(lex.size(), n_threads, [&](size_t lo, size_t hi, int) {
                for (size_t j = lo; j < hi; ++j) {
                    uint32_t ml = std::max(j > 0 ? adj_lcp[j - 1] : 0,
                                           j + 1 < lex.size() ? adj_lcp[j] : 0);
                    if (ml < lens[lex[j]]) doc_leaf_from[lex[j]] = ml;
                }
            });
        }

        std::vector<double> doc_bits(n_docs, 0.0);
        std::atomic<int> bad_tok{0};

        parallel_dynamic(nonempty.size(), use_loo ? 4 : 8, n_threads, [&](size_t lo, size_t hi) {
            ExclTable ex;
            std::vector<uint32_t> matched_buf;
            std::unordered_map<size_t, MatchHit> match_hits;
            for (size_t idx = lo; idx < hi; ++idx) {
                size_t d = nonempty[idx];
                const uint32_t* doc = tokens + doc_off[d];
                uint32_t L = lens[d];
                double* dst = out_bits ? out_bits + doc_off[d] : nullptr;
                if (use_loo) {
                    if (std::any_of(doc, doc + L, [&](uint32_t t) { return t >= V; })) {
                        bad_tok.store(1, std::memory_order_relaxed);
                        continue;
                    }
                    if (own_corpus) {
                        build_excl_table(vw, doc, L, ex, doc_beg(d), doc_beg(d) + L, doc_leaf_from[d]);
                        doc_bits[d] = score_doc<Compact, true>(vw, &ex, doc, L, q_order, dst);
                        continue;
                    }
                    size_t mbeg = 0, mend = 0;
                    uint32_t leaf_from = UINT32_MAX;
                    bool exact = find_exact_doc(vw, doc, L, mbeg, mend, &leaf_from);
                    if (exact || find_matched_doc(vw, doc, L, loo_threshold, match_hits, mbeg, mend)) {
                        const uint32_t* excl = doc;
                        uint32_t Le = L;
                        if (!exact) {
                            Le = static_cast<uint32_t>(mend - mbeg);
                            matched_buf.resize(Le);
                            for (uint32_t t = 0; t < Le; ++t) matched_buf[t] = vw.corpus_at(mbeg + t);
                            excl = matched_buf.data();
                            size_t fb = 0, fe = 0;
                            find_exact_doc(vw, excl, Le, fb, fe, &leaf_from);
                        }
                        build_excl_table(vw, excl, Le, ex, mbeg, mend, leaf_from);
                        doc_bits[d] = score_doc<Compact, true>(vw, &ex, doc, L, q_order, dst);
                        continue;
                    }
                }
                double b = score_doc<Compact, false>(vw, nullptr, doc, L, q_order, dst);
                if (b < 0.0) bad_tok.store(1, std::memory_order_relaxed);
                doc_bits[d] = b;
            }
        });
        if (bad_tok.load(std::memory_order_relaxed)) return -1.0;
        double total = 0.0;
        for (size_t d = 0; d < n_docs; ++d) total += doc_bits[d];
        return total;
    }

    template <bool Compact>
    void fill_next_probs(const View<Compact>& vw, const Cursor& st, bool doc_start,
                         int32_t q_order, double* out) const {
        if (q_order == 1 || doc_start) { std::copy_n(p_emp.data(), V, out); return; }
        std::fill_n(out, V, 0.0);
        const auto* discounts = D_cont.data();
        const size_t last_discount = D_cont.size() - 1;
        const uint32_t nw = st.leaf_next(vw, corpus_len, V);
        double prod = 1.0;
        IdxT cur = st.v_rep;
        uint32_t k;
        bool in_leaf = st.in_leaf;

        auto add_uniform = [&](IdxT u, uint32_t k_lo, uint32_t k_hi) {
            uint64_t eb = vw.eoff(u), ee = vw.non_sep_end(u);
            if (ee == eb) return;
            double P = interval_product(k_lo, k_hi), share = prod * (1.0 - P) / double(ee - eb);
            for (uint64_t e = eb; e < ee; ++e) out[vw.etok(e)] += share;
            prod *= P;
        };

        if (q_order >= 2 && st.l >= static_cast<uint32_t>(q_order - 1)) {
            uint32_t hn = static_cast<uint32_t>(q_order - 1);
            k = static_cast<uint32_t>(q_order - 2);
            if (st.l_rep >= hn) {
                while (cur != 0 && vw.len(vw.link(cur)) >= static_cast<LinkT>(hn))
                    cur = static_cast<IdxT>(vw.link(cur));
                in_leaf = false;
                if (IdxT C = cur ? vw.eff_count(cur) : 0) {
                    double inv_c = 1.0 / double(C);
                    for (uint64_t e = vw.eoff(cur), ee = vw.non_sep_end(cur); e < ee; ++e)
                        out[vw.etok(e)] +=
                            discounted(static_cast<uint64_t>(vw.occ_any(vw.edst(e))), D_top) * inv_c;
                    prod = top_vals[top_idx.rank(cur)];
                }
                if (cur != 0) {
                    IdxT lk = static_cast<IdxT>(vw.link(cur));
                    uint32_t lk_len = static_cast<uint32_t>(vw.len(lk));
                    if (k > lk_len) add_uniform(cur, lk_len + 1, k);
                    cur = lk; k = lk_len;
                }
            } else if (nw < V) {
                out[nw] += discounted(1, D_top); prod = D_top[0];
            }
        } else {
            k = (q_order >= 2) ? std::min(st.l, static_cast<uint32_t>(q_order - 2)) : st.l;
        }

        if (in_leaf && k > st.l_rep) {
            if (nw < V) {
                double P = interval_product(st.l_rep + 1, k);
                out[nw] += prod * (1.0 - P); prod *= P;
            }
            k = st.l_rep;
        }

        while (k >= 1 && cur != 0) {
            IdxT lk = static_cast<IdxT>(vw.link(cur));
            uint32_t lk_len = static_cast<uint32_t>(vw.len(lk)), k_hi = k;
            if (vw.len(cur) == static_cast<LinkT>(k)) {
                if (IdxT tot_u = vw.tot_cs(cur)) {
                    const double* D = discounts[std::min<size_t>(k - 1, last_discount)].data();
                    double scale = prod / double(tot_u);
                    for (uint64_t e = vw.eoff(cur), ee = vw.non_sep_end(cur); e < ee; ++e)
                        out[vw.etok(e)] +=
                            scale * discounted(static_cast<uint64_t>(cstar_ext(vw, nullptr, LinkT(k), vw.edst(e))), D);
                    prod *= vw.gamma(cur, tot_u, D);
                }
                --k_hi;
            }
            if (k_hi > lk_len) add_uniform(cur, lk_len + 1, k_hi);
            cur = lk; k = lk_len;
        }
        for (uint32_t w = 0; w < V; ++w) out[w] += prod * p1[w];
    }

    static inline double rand_u01(uint64_t& s) {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return double((z ^ (z >> 31)) >> 11) * (1.0 / 9007199254740992.0);
    }

    template <bool Compact>
    int64_t sample_impl(const uint32_t* prefix, size_t prefix_len, size_t max_tokens,
                        int32_t q_order, double temperature, int64_t eos_token, uint64_t seed,
                        double* out_probs, uint32_t* out_tokens) const {
        const View<Compact> vw(*this);
        Cursor st;
        for (size_t i = 0; i < prefix_len; ++i) {
            if (prefix[i] >= V) return -1;
            st.advance(vw, prefix[i], q_order, corpus_len, V);
        }
        if (out_probs) {
            fill_next_probs(vw, st, prefix_len == 0, q_order, out_probs);
            return 0;
        }
        std::vector<double> probs(V);
        uint64_t rng = seed;
        size_t gen = 0;
        for (; gen < max_tokens; ++gen) {
            fill_next_probs(vw, st, prefix_len + gen == 0, q_order, probs.data());
            uint32_t next_w = V - 1;
            if (temperature == 0.0) {
                next_w = static_cast<uint32_t>(
                    std::max_element(probs.begin(), probs.end()) - probs.begin());
            } else {
                double sum = 1.0;
                if (temperature != 1.0) {
                    double pmax = *std::max_element(probs.begin(), probs.end());
                    double inv_max = pmax > 0.0 ? 1.0 / pmax : 1.0, inv_t = 1.0 / temperature;
                    sum = 0.0;
                    for (uint32_t w = 0; w < V; ++w)
                        sum += (probs[w] = probs[w] > 0.0 ? std::pow(probs[w] * inv_max, inv_t) : 0.0);
                }
                double r = rand_u01(rng) * sum;
                for (uint32_t w = 0; w < V; ++w) {
                    if (r < probs[w]) { next_w = w; break; }
                    r -= probs[w];
                }
            }
            out_tokens[gen] = next_w;
            if (eos_token >= 0 && static_cast<int64_t>(next_w) == eos_token) return int64_t(gen + 1);
            st.advance(vw, next_w, q_order, corpus_len, V);
        }
        return static_cast<int64_t>(gen);
    }

    int64_t sample(const uint32_t* prefix, size_t prefix_len, size_t max_tokens, int32_t q_order,
                   double temperature, int64_t eos_token, uint64_t seed, double* out_probs,
                   uint32_t* out_tokens) const override {
        if (csr.local.active_ptr())
            return sample_impl<true>(prefix, prefix_len, max_tokens, q_order, temperature,
                                     eos_token, seed, out_probs, out_tokens);
        return sample_impl<false>(prefix, prefix_len, max_tokens, q_order, temperature, eos_token,
                                  seed, out_probs, out_tokens);
    }
};

// Parallel Suffix Tree ST(T^R): 1-gram bucket boundaries b_off[b] all have lcp == 0, so
// non-overlapping chunks of whole 1-gram buckets build independent subtrees below root 0.
// Internal nodes == forward repeat-only SAM states S_rep (occ >= 2):
// parent = link, string depth = len, leaf count = occ, non-EOS branch count = cstar.
// Releases lcp once built and returns the exact maximum topological tree depth.
template <typename IdxT>
size_t build_suffix_tree(const std::vector<IdxT>& sa, const std::vector<IdxT>& b_off,
                         std::vector<IdxT>& lcp, int n_threads,
                         std::vector<std::make_signed_t<IdxT>>& st_link,
                         std::vector<std::make_signed_t<IdxT>>& st_len,
                         std::vector<IdxT>& st_occ, std::vector<uint32_t>& st_cstar,
                         std::vector<IdxT>& leaf_parent) {
    using LinkT = std::make_signed_t<IdxT>;
    const size_t M = sa.size();
    struct Range { size_t lo, hi; };
    const int st_nt = worker_count(M, n_threads);
    std::vector<Range> st_chunks;
    {
        const size_t target = std::max<size_t>(65536, M / std::max<size_t>(1, size_t(st_nt) * 2));
        size_t cur_lo = 0;
        for (size_t b = 1; b < b_off.size(); ++b) {
            size_t end_b = static_cast<size_t>(b_off[b]);
            if (end_b > cur_lo && (end_b - cur_lo >= target || b + 1 == b_off.size())) {
                st_chunks.push_back({cur_lo, end_b});
                cur_lo = end_b;
            }
        }
        if (cur_lo < M) st_chunks.push_back({cur_lo, M});
    }
    struct ChunkST {
        std::vector<IdxT> link, occ;
        std::vector<LinkT> len;
        std::vector<uint32_t> cstar;
        size_t max_depth = 1;
    };
    const size_t n_chunks = st_chunks.size();
    std::vector<ChunkST> cst(n_chunks);
    std::vector<size_t> chunk_order(n_chunks);
    for (size_t c = 0; c < n_chunks; ++c) chunk_order[c] = c;
    std::sort(chunk_order.begin(), chunk_order.end(), [&](size_t a, size_t b) {
        return (st_chunks[a].hi - st_chunks[a].lo) > (st_chunks[b].hi - st_chunks[b].lo);
    });
    leaf_parent.assign(M, 0);
    {
        struct Frame { IdxT id, l; LinkT d; uint32_t deg; bool has_eos; };
        std::atomic<size_t> nxt_c{0};
        const IdxT* sap = sa.data();
        const IdxT* lcpp = lcp.data();
        IdxT* lpp = leaf_parent.data();
        const int c_nt = worker_count(n_chunks, n_threads);
        parallel_for(c_nt, c_nt, [&](size_t, size_t, int) {
            std::vector<Frame> stk;
            stk.reserve(4096);
            while (true) {
                size_t ci = nxt_c.fetch_add(1, std::memory_order_relaxed);
                if (ci >= n_chunks) break;
                size_t c = chunk_order[ci];
                size_t lo = st_chunks[c].lo, hi = st_chunks[c].hi;
                auto& out = cst[c];
                size_t est = (hi - lo) / 3 + 16;
                out.link.reserve(est); out.len.reserve(est);
                out.occ.reserve(est); out.cstar.reserve(est);
                stk.clear();
                stk.push_back({0, static_cast<IdxT>(lo), 0, 0, false});
                size_t md = 1;
                auto close_top = [&](size_t r_excl, LinkT next_d, IdxT& last_popped, IdxT& lb) {
                    Frame top = stk.back();
                    stk.pop_back();
                    size_t idx = size_t(top.id) - 1;
                    out.len[idx] = top.d;
                    out.occ[idx] = static_cast<IdxT>(r_excl - top.l);
                    out.cstar[idx] = top.deg - (top.has_eos ? 1U : 0U);
                    if (stk.back().d >= next_d) {
                        out.link[idx] = stk.back().id;
                        ++stk.back().deg;
                        last_popped = 0;
                    } else {
                        last_popped = top.id;
                        lb = top.l;
                    }
                };
                for (size_t i = lo; i < hi; ++i) {
                    LinkT lc = (i == lo) ? 0 : static_cast<LinkT>(lcpp[i]);
                    IdxT lb = (i == lo) ? static_cast<IdxT>(lo) : static_cast<IdxT>(i - 1);
                    IdxT last_popped = 0;
                    while (stk.back().d > lc) close_top(i, lc, last_popped, lb);
                    if (i > lo && stk.back().d < lc) {
                        IdxT nid = static_cast<IdxT>(out.link.size() + 1);
                        out.link.push_back(0); out.len.push_back(lc);
                        out.occ.push_back(0); out.cstar.push_back(0);
                        if (last_popped != 0) {
                            out.link[size_t(last_popped) - 1] = nid;
                            stk.push_back({nid, lb, lc, 1, false});
                        } else {
                            lpp[i - 1] = nid;
                            stk.push_back({nid, lb, lc, 1, M - size_t(sap[i - 1]) == size_t(lc)});
                        }
                        if (stk.size() > md) md = stk.size();
                    }
                    LinkT nxt_lc = (i + 1 < hi) ? static_cast<LinkT>(lcpp[i + 1]) : 0;
                    if (nxt_lc <= stk.back().d) {
                        lpp[i] = stk.back().id;
                        ++stk.back().deg;
                        if (M - size_t(sap[i]) == size_t(stk.back().d)) stk.back().has_eos = true;
                    }
                }
                IdxT lp = 0, lb = 0;
                while (stk.size() > 1) close_top(hi, 0, lp, lb);
                out.max_depth = md;
            }
        });
    }
    std::vector<IdxT>().swap(lcp);

    std::vector<size_t> chunk_base(n_chunks + 1, 1);
    size_t max_depth = 1;
    for (size_t c = 0; c < n_chunks; ++c) {
        chunk_base[c + 1] = chunk_base[c] + cst[c].link.size();
        max_depth = std::max(max_depth, cst[c].max_depth);
    }
    const size_t S_rep = chunk_base[n_chunks];
    st_link.resize(S_rep); st_len.resize(S_rep);
    st_occ.resize(S_rep); st_cstar.resize(S_rep);
    st_link[0] = -1; st_len[0] = 0; st_occ[0] = static_cast<IdxT>(M); st_cstar[0] = 0;
    {
        std::atomic<size_t> nxt_c{0};
        LinkT* lkp = st_link.data();
        LinkT* lnp = st_len.data();
        IdxT* ocp = st_occ.data();
        uint32_t* csp = st_cstar.data();
        IdxT* lpp = leaf_parent.data();
        const int c_nt = worker_count(n_chunks, n_threads);
        parallel_for(c_nt, c_nt, [&](size_t, size_t, int) {
            while (true) {
                size_t ci = nxt_c.fetch_add(1, std::memory_order_relaxed);
                if (ci >= n_chunks) break;
                size_t c = chunk_order[ci];
                size_t base = chunk_base[c], shift = base - 1, cnt = cst[c].link.size();
                auto& src = cst[c];
                for (size_t j = 0; j < cnt; ++j) {
                    IdxT lk = src.link[j];
                    lkp[base + j] = lk ? static_cast<LinkT>(lk + shift) : 0;
                    lnp[base + j] = src.len[j];
                    ocp[base + j] = src.occ[j];
                    csp[base + j] = src.cstar[j];
                }
                std::vector<IdxT>().swap(src.link);
                std::vector<LinkT>().swap(src.len);
                std::vector<IdxT>().swap(src.occ);
                std::vector<uint32_t>().swap(src.cstar);
                if (shift) {
                    for (size_t i = st_chunks[c].lo; i < st_chunks[c].hi; ++i)
                        if (lpp[i]) lpp[i] = static_cast<IdxT>(lpp[i] + shift);
                }
            }
        });
    }
    return max_depth;
}

// Heavy-Light Decomposition on ST(T^R), invoked only for pathological trees with depth > 512.
template <typename IdxT>
void build_hld(const std::vector<std::make_signed_t<IdxT>>& st_link, std::vector<IdxT>& hld_top) {
    const size_t S_rep = st_link.size();
    hld_top.assign(S_rep, 0);
    std::vector<IdxT> c_head, c_arr;
    group_by_key(S_rep - 1, S_rep, [&](size_t v) -> int64_t { return static_cast<int64_t>(st_link[v]); },
                 c_head, c_arr);
    std::vector<IdxT> bfs;
    bfs.reserve(S_rep);
    bfs.push_back(0);
    for (size_t qi = 0; qi < bfs.size(); ++qi) {
        IdxT u = bfs[qi];
        for (IdxT ei = c_head[u]; ei < c_head[u + 1]; ++ei) bfs.push_back(c_arr[ei]);
    }
    std::vector<IdxT> sz(S_rep, 1), heavy(S_rep, 0);
    for (size_t qi = S_rep; qi-- > 1;) {
        IdxT v = bfs[qi], p = static_cast<IdxT>(st_link[v]);
        sz[p] += sz[v];
        if (!heavy[p] || sz[v] > sz[heavy[p]]) heavy[p] = v;
    }
    for (size_t qi = 0; qi < S_rep; ++qi) {
        IdxT u = bfs[qi];
        for (IdxT ei = c_head[u]; ei < c_head[u + 1]; ++ei) {
            IdxT c = c_arr[ei];
            hld_top[c] = (c == heavy[u]) ? hld_top[u] : c;
        }
    }
}

// Parallel Virtual-Tree Weiner Links: build exact sorted CSR edges and root transitions of S_rep
// in O(E_rep / nt), releasing bwt_pos once scattered. Natural corpora have max depth ~150-220, so
// 3-line direct-climb LCA needs zero auxiliary memory; pathological deep trees (>512) use HLD.
template <typename IdxT>
void build_weiner_links(const std::vector<IdxT>& sa, const std::vector<IdxT>& b_off,
                        IdxT rank_of_last, const std::vector<IdxT>& bwt_off,
                        std::vector<IdxT>& bwt_pos,
                        const std::vector<std::make_signed_t<IdxT>>& st_link,
                        const std::vector<std::make_signed_t<IdxT>>& st_len,
                        const std::vector<IdxT>& leaf_parent, uint32_t vocab_size,
                        size_t max_depth, int n_threads, Vec<IdxT>& edge_head,
                        Vec<uint64_t>& edge_td, Vec<IdxT>& root_trans) {
    using LinkT = std::make_signed_t<IdxT>;
    const size_t M = sa.size(), S_rep = st_link.size(), NW = size_t(vocab_size) + 1;
    const uint32_t SEP = vocab_size;
    const IdxT* sap = sa.data();
    const IdxT* bp = bwt_pos.data();
    const LinkT* lk_p = st_link.data();
    const LinkT* ln_p = st_len.data();
    const IdxT* lp_p = leaf_parent.data();

    auto lf_of = [&](uint32_t w, IdxT k) -> IdxT {
        IdxT base = b_off[w + 1] + k;
        if (w == SEP && base >= rank_of_last) ++base;
        return base;
    };
    std::vector<uint32_t> tok_order;
    tok_order.reserve(NW);
    for (uint32_t w = 0; w <= vocab_size; ++w)
        if (bwt_off[w + 1] > bwt_off[w]) tok_order.push_back(w);
    std::sort(tok_order.begin(), tok_order.end(), [&](uint32_t a, uint32_t b) {
        return (bwt_off[a + 1] - bwt_off[a]) > (bwt_off[b + 1] - bwt_off[b]);
    });

    auto run_passes = [&](auto&& lca) {
        struct VFrame { IdxT node, first_k; };
        auto walk = [&](uint32_t w, std::vector<VFrame>& vstk, bool need_dst, auto&& emit) {
            IdxT beg = bwt_off[w], cnt = bwt_off[w + 1] - beg;
            const IdxT* pos_list = bp + beg;
            vstk.clear();
            vstk.push_back({0, 0});
            auto flush_node = [&](IdxT top_node, IdxT fk, IdxT lk_k, IdxT stop_anc) {
                IdxT dst = 0;
                if (need_dst) {
                    dst = (fk == lk_k) ? static_cast<IdxT>(S_rep + M - size_t(sap[pos_list[fk]]))
                                       : lca(lp_p[lf_of(w, fk)], lp_p[lf_of(w, lk_k)]);
                }
                for (IdxT x = top_node; x != stop_anc; x = static_cast<IdxT>(lk_p[x])) emit(x, dst);
            };
            for (IdxT k = 0; k < cnt; ++k) {
                IdxT u = lp_p[pos_list[k]];
                if (u == vstk.back().node) continue;
                IdxT anc = lca(vstk.back().node, u), last_fk = k;
                while (ln_p[vstk.back().node] > ln_p[anc]) {
                    VFrame top = vstk.back();
                    vstk.pop_back();
                    IdxT stop = ln_p[vstk.back().node] >= ln_p[anc] ? vstk.back().node : anc;
                    flush_node(top.node, top.first_k, k - 1, stop);
                    last_fk = top.first_k;
                }
                if (vstk.back().node != anc) vstk.push_back({anc, last_fk});
                if (vstk.back().node != u) vstk.push_back({u, k});
            }
            while (vstk.size() > 1) {
                VFrame top = vstk.back();
                vstk.pop_back();
                flush_node(top.node, top.first_k, cnt - 1, vstk.back().node);
            }
        };

        std::vector<std::atomic<uint32_t>> deg_a(S_rep);
        for (size_t v = 0; v < S_rep; ++v) deg_a[v].store(0, std::memory_order_relaxed);
        const int wn_nt = worker_count(tok_order.size(), n_threads);
        std::atomic<size_t> next_t{0};
        parallel_for(wn_nt, wn_nt, [&](size_t, size_t, int) {
            std::vector<VFrame> vstk; vstk.reserve(4096);
            while (true) {
                size_t ti = next_t.fetch_add(1, std::memory_order_relaxed);
                if (ti >= tok_order.size()) break;
                walk(tok_order[ti], vstk, false, [&](IdxT x, IdxT) {
                    deg_a[x].fetch_add(1, std::memory_order_relaxed);
                });
            }
        });
        edge_head.resize(S_rep + 1);
        IdxT* ehd = edge_head.storage.data();
        IdxT E_rep = 0;
        for (size_t v = 0; v < S_rep; ++v) {
            ehd[v] = E_rep;
            E_rep += deg_a[v].load(std::memory_order_relaxed);
            deg_a[v].store(0, std::memory_order_relaxed);
        }
        ehd[S_rep] = E_rep;
        edge_td.resize(E_rep);
        uint64_t* etd = edge_td.storage.data();
        next_t.store(0);
        parallel_for(wn_nt, wn_nt, [&](size_t, size_t, int) {
            std::vector<VFrame> vstk; vstk.reserve(4096);
            while (true) {
                size_t ti = next_t.fetch_add(1, std::memory_order_relaxed);
                if (ti >= tok_order.size()) break;
                uint32_t w = tok_order[ti];
                walk(w, vstk, true, [&](IdxT x, IdxT dst) {
                    IdxT pos = ehd[x] + deg_a[x].fetch_add(1, std::memory_order_relaxed);
                    etd[pos] = SAM<IdxT>::pack_edge(w, dst);
                });
            }
        });
    };

    if (max_depth <= 512) {
        run_passes([&](IdxT u, IdxT v) -> IdxT {
            while (u != v) {
                if (ln_p[u] > ln_p[v]) u = static_cast<IdxT>(lk_p[u]);
                else v = static_cast<IdxT>(lk_p[v]);
            }
            return u;
        });
    } else {
        std::vector<IdxT> hld_top;
        build_hld<IdxT>(st_link, hld_top);
        const IdxT* top_p = hld_top.data();
        run_passes([&](IdxT u, IdxT v) -> IdxT {
            while (top_p[u] != top_p[v]) {
                if (ln_p[top_p[u]] < ln_p[top_p[v]]) std::swap(u, v);
                u = static_cast<IdxT>(lk_p[top_p[u]]);
            }
            return ln_p[u] < ln_p[v] ? u : v;
        });
    }
    std::vector<IdxT>().swap(bwt_pos);

    const IdxT* ehd = edge_head.storage.data();
    uint64_t* etd = edge_td.storage.data();
    parallel_dynamic(S_rep - 1, 2048, n_threads, [&](size_t lo, size_t hi) {
        for (size_t v = lo + 1; v <= hi; ++v) {
            size_t s = ehd[v], e = ehd[v + 1];
            if (e - s <= 1) continue;
            if (e - s <= 32) {
                for (size_t i = s + 1; i < e; ++i) {
                    uint64_t td = etd[i];
                    size_t j = i;
                    while (j > s && etd[j - 1] > td) { etd[j] = etd[j - 1]; --j; }
                    etd[j] = td;
                }
            } else {
                std::sort(etd + s, etd + e);
            }
        }
    });
    root_trans.assign(vocab_size + 1, 0);
    for (uint32_t w = 0; w <= vocab_size; ++w) {
        IdxT lo = b_off[w + 1], hi = b_off[w + 2];
        if (lo == hi) continue;
        if (hi - lo == 1) {
            root_trans.mut(w) = static_cast<IdxT>(S_rep + M - 1 - size_t(sap[lo]));
        } else {
            IdxT u = lp_p[lo];
            while (lk_p[u] > 0) u = static_cast<IdxT>(lk_p[u]);
            root_trans.mut(w) = u;
        }
    }
}

template <typename IdxT>
ModelBase* fit_impl(const uint32_t* tokens, const uint32_t* lens, size_t n_docs, uint32_t vocab_size,
                    int32_t order, double m_prior, double eps, int n_threads, int verbose) {
    if (order < 0 || vocab_size == 0 || vocab_size >= (1U << 23) || !(m_prior > 0.0) || !(eps > 0.0))
        return nullptr;
    n_threads = clamp_threads(n_threads);
    auto* m = new AnyGramModel<IdxT>();
    m->V = vocab_size;
    m->order = order;
    m->m_prior = m_prior;
    m->eps = eps;
    m->io_threads = n_threads;

    std::vector<size_t> doc_off(n_docs + 1, 0);
    for (size_t d = 0; d < n_docs; ++d) doc_off[d + 1] = doc_off[d] + lens[d];
    const size_t N = doc_off[n_docs];

    // Single-root placeholder for order=1 and empty corpora, so compact()/save() stay uniform.
    auto init_trivial = [&]() {
        m->F.root_trans.assign(vocab_size + 1, 0);
        m->F.link.assign(1, -1);
        m->F.len.assign(1, 0);
        m->F.occ.assign(1, 0);
        m->F.edge_head.assign(2, 0);
        m->cstar.assign(1, 0);
        m->tot_cs.assign(1, 0);
        m->gamma_cont.assign(1, 1.0);
        m->p1.assign(vocab_size, 1.0 / double(vocab_size));
        m->D_cont.assign(1, {0.5, 0.5, 0.5});
        m->prepare_products();
    };

    std::atomic<int> bad{0};
    parallel_for(N, n_threads, [&](size_t lo, size_t hi, int) {
        for (size_t i = lo; i < hi && !bad.load(std::memory_order_relaxed); ++i)
            if (tokens[i] >= vocab_size) bad.store(1, std::memory_order_relaxed);
    });
    if (bad.load(std::memory_order_relaxed)) { delete m; return nullptr; }

    if (order == 1 || N + n_docs == 0) {
        init_trivial();
        if (N == 0) {
            m->p_emp.assign(vocab_size, 1.0 / double(vocab_size));
        } else {
            m->p_emp.assign(vocab_size, 0.0);
            for (size_t i = 0; i < N; ++i) m->p_emp.mut(tokens[i]) += 1.0;
            double denom = double(N) + eps * double(vocab_size);
            for (uint32_t w = 0; w < vocab_size; ++w) m->p_emp.mut(w) = (m->p_emp[w] + eps) / denom;
        }
        m->compact(n_threads);
        return m;
    }

    const uint32_t SEP = vocab_size;
    const size_t M = N + n_docs + 1;  // SEP doc_0 SEP ... doc_{D-1} SEP

    // 1. Reversed stream T^R (+1 shifted, 0 sentinel) -> parallel SA + Kasai LCP.
    double t_stage = now_sec();
    const bool use_t16 = (vocab_size < 65535);
    std::vector<uint16_t> T16;
    std::vector<uint32_t> T32;
    auto fill_rev = [&](auto& T) {
        using TokT = typename std::decay_t<decltype(T)>::value_type;
        T.assign(M + 8, 0);
        size_t pos = 0;
        const TokT sep_s = static_cast<TokT>(SEP + 1);
        for (size_t d = n_docs; d-- > 0;) {
            T[pos++] = sep_s;
            const uint32_t* p = tokens + doc_off[d] + lens[d];
            const uint32_t* beg = tokens + doc_off[d];
            while (p != beg) T[pos++] = static_cast<TokT>(*--p + 1);
        }
        T[pos++] = sep_s;
    };
    std::vector<IdxT> sa, b_off, lcp;
    IdxT rank_of_last = 0;
    if (use_t16) {
        fill_rev(T16);
        parallel_sa_lcp<IdxT, uint16_t>(T16, M, SEP + 1, n_threads, sa, b_off, rank_of_last, lcp);
    } else {
        fill_rev(T32);
        parallel_sa_lcp<IdxT, uint32_t>(T32, M, SEP + 1, n_threads, sa, b_off, rank_of_last, lcp);
    }
    log_stage(verbose, "Suffix array & LCP", t_stage);
    t_stage = now_sec();

    // 2. Parallel Suffix Tree ST(T^R) -> S_rep states (link, len, occ, cstar) + leaf_parent.
    std::vector<IdxT> leaf_parent;
    size_t max_depth = build_suffix_tree<IdxT>(sa, b_off, lcp, n_threads, m->F.link.storage,
                                               m->F.len.storage, m->F.occ.storage,
                                               m->cstar.storage, leaf_parent);
    const size_t S_rep = m->F.link.storage.size();
    m->n_states = S_rep;
    log_stage(verbose, "Suffix tree", t_stage);
    t_stage = now_sec();

    // 3. Parallel BWT bucket sort (then release T) + Parallel Virtual-Tree Weiner Links.
    std::vector<IdxT> bwt_off, bwt_pos;
    auto run_bwt = [&](auto& T) {
        const auto* tp = T.data();
        const IdxT* sap = sa.data();
        parallel_bucket_sort(M, size_t(vocab_size) + 1, n_threads,
                             [&](size_t i) -> int64_t {
                                 return sap[i] > 0 ? int64_t(tp[sap[i] - 1] - 1) : -1;
                             },
                             bwt_off, bwt_pos);
        std::decay_t<decltype(T)>().swap(T);
    };
    if (use_t16) run_bwt(T16);
    else run_bwt(T32);
    build_weiner_links<IdxT>(sa, b_off, rank_of_last, bwt_off, bwt_pos, m->F.link.storage,
                             m->F.len.storage, leaf_parent, vocab_size, max_depth, n_threads,
                             m->F.edge_head, m->F.edge_td, m->F.root_trans);
    log_stage(verbose, "Weiner links", t_stage);
    t_stage = now_sec();

    m->estimate_discounts(sa, leaf_parent, n_threads);
    std::vector<IdxT>().swap(sa);
    std::vector<IdxT>().swap(leaf_parent);

    // Store raw stream SEP doc_0 SEP ... doc_{D-1} SEP for O(1) unique-suffix continuation.
    m->corpus_len = M;
    auto fill_corpus = [&](auto* dst) {
        size_t pos = 0;
        dst[pos++] = SEP;
        for (size_t d = 0; d < n_docs; ++d) {
            const uint32_t* p = tokens + doc_off[d];
            for (uint32_t i = 0; i < lens[d]; ++i) dst[pos++] = p[i];
            dst[pos++] = SEP;
        }
    };
    if (vocab_size < 65535) {
        m->corpus16.resize(M);
        fill_corpus(m->corpus16.storage.data());
    } else {
        m->corpus32.resize(M);
        fill_corpus(m->corpus32.storage.data());
    }

    // Fused single pass: per-state continuation sums tot_cs[v] and gamma_cont[v] on S_rep.
    m->tot_cs.assign(S_rep, 0);
    m->gamma_cont.assign(S_rep, 1.0);
    parallel_for(S_rep - 1, n_threads, [&](size_t lo, size_t hi, int) {
        for (size_t idx = lo; idx < hi; ++idx) {
            IdxT v = static_cast<IdxT>(idx + 1);
            int64_t L_v = m->F.len[v];
            IdxT eb = m->F.edge_head[v], ee = m->F.edge_head[v + 1];
            IdxT tot = 0;
            uint32_t c1 = 0, c2 = 0, c3 = 0;
            for (IdxT e = eb; e < ee; ++e) {
                uint64_t td = m->F.edge_td[e];
                if (SAM<IdxT>::tok_of(td) == SEP) continue;
                IdxT dst = SAM<IdxT>::dst_of(td);
                IdxT cs = static_cast<size_t>(dst) < S_rep
                              ? ((m->F.len[dst] == L_v + 1) ? m->cstar[dst] : 1)
                              : ((static_cast<size_t>(dst) - S_rep == static_cast<size_t>(L_v)) ? 0 : 1);
                tot += cs;
                c1 += (cs == 1); c2 += (cs == 2); c3 += (cs >= 3);
            }
            m->tot_cs.mut(v) = tot;
            if (tot > 0) {
                const double* D = m->discounts_at(size_t(L_v) + 1);
                m->gamma_cont.mut(v) = (D[0] * c1 + D[1] * c2 + D[2] * c3) / double(tot);
            }
        }
    });

    // Unigram levels: empirical (doc-initial / order-1) and KN continuation unigram p1.
    m->p_emp.assign(vocab_size, 0.0);
    m->p1.assign(vocab_size, 0.0);
    double tot_c1 = 0.0;
    for (uint32_t w = 0; w < vocab_size; ++w) {
        IdxT vw = m->F.root_trans[w];
        if (!vw) continue;
        double cs;
        if (static_cast<size_t>(vw) < S_rep) {
            m->p_emp.mut(w) = double(m->F.occ[vw]);
            cs = (m->F.len[vw] == 1) ? double(m->cstar[vw]) : 1.0;
        } else {
            m->p_emp.mut(w) = 1.0;
            cs = 1.0;  // pos >= 1 since T[0] == SEP, so original len = pos + 1 >= 2 != 1
        }
        m->p1.mut(w) = cs;
        tot_c1 += cs;
    }
    double denom_emp = double(N) + eps * double(vocab_size);
    for (uint32_t w = 0; w < vocab_size; ++w) {
        m->p_emp.mut(w) = (m->p_emp[w] + eps) / denom_emp;
        double pc = tot_c1 > 0.0 ? m->p1[w] / tot_c1 : 1.0 / double(vocab_size);
        m->p1.mut(w) = (1.0 - eps) * pc + eps / double(vocab_size);
    }
    log_stage(verbose, "Discounts & backoff", t_stage);
    t_stage = now_sec();
    m->compact(n_threads);
    log_stage(verbose, "Compact index", t_stage);
    return m;
}

int32_t resolve_query_order(ModelBase* m, int32_t query_order, int n_threads) {
    if (!m || query_order < 0) return -1;
    int32_t order = query_order == 0 ? m->order : query_order;
    if (m->order >= 1 && (order < 1 || order > m->order)) return -1;
    if (order >= 2 && m->order != 1) m->prepare_top(order, clamp_threads(n_threads));
    return order;
}

}  // namespace

extern "C" {

AG_API void* ag_fit(const uint32_t* tokens, const uint32_t* lens, size_t n_docs, uint32_t vocab_size,
                    int32_t order, double m_prior, double eps, int n_threads, int verbose) {
    size_t N = 0;
    for (size_t d = 0; d < n_docs; ++d) N += lens[d];
    if (N + n_docs + 1 < ((1ULL << 32) - 32) / 3)
        return fit_impl<uint32_t>(tokens, lens, n_docs, vocab_size, order, m_prior, eps, n_threads,
                                  verbose);
    return fit_impl<uint64_t>(tokens, lens, n_docs, vocab_size, order, m_prior, eps, n_threads,
                              verbose);
}

AG_API void ag_free(void* handle) { delete static_cast<ModelBase*>(handle); }

AG_API void ag_unpack(void* handle, int n_threads) {
    if (auto* m = static_cast<ModelBase*>(handle)) m->unpack(clamp_threads(n_threads));
}

AG_API int ag_save(const void* handle, const char* path) {
    const auto* m = static_cast<const ModelBase*>(handle);
    return (m && m->save(path)) ? 0 : -1;
}

AG_API void* ag_load(const char* path) {
    uint32_t flags = 0;
    {
        std::ifstream is(path, std::ios::binary);
        char hdr[HEADER_BYTES];
        if (!is.read(hdr, sizeof(hdr))) return nullptr;
        if (std::memcmp(hdr, MAGIC, 8) != 0) return nullptr;
        std::memcpy(&flags, hdr + HEADER_BYTES - 8, sizeof(flags));
    }
    if (flags > 1U) return nullptr;
    auto load_as = [&](auto idx_tag) -> void* {
        using IdxT = decltype(idx_tag);
        auto* m = new AnyGramModel<IdxT>();
        if (!m->load(path)) { delete m; return nullptr; }
        m->io_threads = 8;
        return m;
    };
    return (flags & 1U) ? load_as(uint64_t{}) : load_as(uint32_t{});
}

// Test hook: force the 64-bit index path on small corpora to verify 32/64-bit bit-parity.
AG_API void* ag_fit_64(const uint32_t* tokens, const uint32_t* lens, size_t n_docs,
                       uint32_t vocab_size, int32_t order, double m_prior, double eps,
                       int n_threads, int verbose) {
    return fit_impl<uint64_t>(tokens, lens, n_docs, vocab_size, order, m_prior, eps, n_threads,
                              verbose);
}

AG_API int ag_get_order(const void* handle) { return static_cast<const ModelBase*>(handle)->order; }
AG_API uint32_t ag_get_vocab_size(const void* handle) {
    return static_cast<const ModelBase*>(handle)->V;
}
AG_API double ag_get_m_prior(const void* handle) {
    return static_cast<const ModelBase*>(handle)->m_prior;
}
AG_API double ag_get_eps(const void* handle) { return static_cast<const ModelBase*>(handle)->eps; }

AG_API void ag_get_global_discount(const void* handle, double* out3) {
    const auto* m = static_cast<const ModelBase*>(handle);
    out3[0] = m->D_glob[0]; out3[1] = m->D_glob[1]; out3[2] = m->D_glob[2];
}

// Per-token log2 probabilities at query_order (0 = model's fitted order; >= 1 = evaluate the same
// corpus model at that finite order, provided query_order <= fitted order or fitted order is inf).
// Total bits (-sum log2 p) at query_order, optionally writing per-token bits into out_bits.
AG_API double ag_score(void* handle, const uint32_t* tokens, const uint32_t* lens, size_t n_docs,
                       int32_t query_order, int n_threads, double* out_bits) {
    auto* m = static_cast<ModelBase*>(handle);
    int32_t order = resolve_query_order(m, query_order, n_threads);
    if (order < 0) return -1.0;
    return m->score_tokens(tokens, lens, n_docs, order, -1.0, clamp_threads(n_threads), out_bits);
}

AG_API double ag_score_loo(void* handle, const uint32_t* tokens, const uint32_t* lens,
                           size_t n_docs, int32_t query_order, double loo_threshold, int n_threads,
                           double* out_bits) {
    auto* m = static_cast<ModelBase*>(handle);
    int32_t order = resolve_query_order(m, query_order, n_threads);
    if (order < 0 || !std::isfinite(loo_threshold) || loo_threshold > 1.0) return -1.0;
    return m->score_tokens(tokens, lens, n_docs, order, loo_threshold, clamp_threads(n_threads),
                           out_bits);
}

AG_API int ag_next_probs(void* handle, const uint32_t* prefix, size_t prefix_len,
                         int32_t query_order, int n_threads, double* out_probs) {
    auto* m = static_cast<ModelBase*>(handle);
    int32_t order = resolve_query_order(m, query_order, n_threads);
    if (order < 0 || !out_probs) return -1;
    return m->sample(prefix, prefix_len, 0, order, 1.0, -1, 0, out_probs, nullptr) == 0 ? 0 : -1;
}

AG_API int64_t ag_generate(void* handle, const uint32_t* prefix, size_t prefix_len,
                           size_t max_tokens, int32_t query_order, double temperature,
                           int64_t eos_token, uint64_t seed, int n_threads, uint32_t* out_tokens) {
    auto* m = static_cast<ModelBase*>(handle);
    if (!(temperature >= 0.0)) return -1;
    int32_t order = resolve_query_order(m, query_order, n_threads);
    if (order < 0) return -1;
    return m->sample(prefix, prefix_len, max_tokens, order, temperature, eos_token, seed, nullptr,
                     out_tokens);
}

}  // extern "C"

#ifdef AG_PYTHON_EXT
PyMODINIT_FUNC PyInit__core(void) {
    static PyModuleDef def = {PyModuleDef_HEAD_INIT, "any_gram._core", nullptr, -1, nullptr};
    return PyModule_Create(&def);
}
#endif
