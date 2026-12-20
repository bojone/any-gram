// any-gram: one Modified Kneser-Ney model for every order from 1 to infinity.
//
// Search for "// [N]" to jump to a chapter or "// [N.M]" for a section.
// Start at [3.2] for the probability model or [8.7] for the deletion scan.
//
//   1. Foundations               parallel_for, Vec, FlatMap
//   2. Suffix index              parallel_sa_lcp, build_suffix_tree, build_weiner_links
//   3. Probability               DiscountBuckets, CountRow, MknRow, Affine, Prediction
//   4. Document cache            CacheMix, PrefixCache
//   5. Model and training        fit_impl, AnyGramModel, View, save, load
//   6. Statistics and exclusion  Statistics, Cursor, build_excl_table
//   7. Prediction                StepTrace, score_step, score_doc, sample_impl
//   8. Deletion perturbation     del_score_step, del_score_restored, DeletionScan::run
//   9. Public API                fit_dispatch, ag_fit, ag_score, ag_score_delete_words

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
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
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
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

#ifdef _WIN32
#define AG_API __declspec(dllexport)
#else
#define AG_API __attribute__((visibility("default")))
#endif

#ifdef _MSC_VER
#define AG_RESTRICT __restrict
#else
#define AG_RESTRICT __restrict__
#endif

namespace {

// ============================================================================
// [1] Foundations
// ============================================================================

// [1.1] Timing and thread scheduling

inline double now_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline void log_stage(int verbose, const char* stage, double t0) {
    if (!verbose) return;
    std::fprintf(stderr, "[any-gram] %s done in %.1fs\n", stage, now_sec() - t0);
    std::fflush(stderr);
}

inline int worker_count(size_t n, int requested) {
    return static_cast<int>(std::min(std::max(size_t(1), n), size_t(std::max(1, requested))));
}

inline int clamp_threads(int n_threads) { return std::max(1, std::min(n_threads, 256)); }

inline void parallel_for(size_t n, int n_threads, const std::function<void(size_t, size_t, int)>& fn) {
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
inline void parallel_dynamic(size_t n, size_t block, int n_threads,
                             const std::function<void(size_t, size_t)>& fn) {
    n_threads = worker_count(n / block + (n % block != 0), n_threads);
    if (n_threads == 1) {
        fn(0, n);
        return;
    }
    std::atomic<size_t> next{0};
    parallel_for(n_threads, n_threads, [&](size_t, size_t, int) {
        for (size_t lo = next.fetch_add(block, std::memory_order_relaxed); lo < n;
             lo = next.fetch_add(block, std::memory_order_relaxed))
            fn(lo, std::min(n, lo + block));
    });
}

// [1.2] Allocation, mapped arrays and block I/O

constexpr char MAGIC[8] = {'A', 'N', 'Y', 'G', 'R', 'A', 'M', '2'};
constexpr size_t HEADER_BYTES = 64;

// Each .agm array starts with a uint64_t element count and ends on an 8-byte boundary.
constexpr size_t blob_padding(size_t bytes) { return (8 - bytes % 8) % 8; }

inline void discard_unused_pages(void* data, size_t used, size_t capacity) {
#if defined(__linux__) && defined(MADV_DONTNEED)
    uintptr_t pg_lo = (reinterpret_cast<uintptr_t>(data) + used + 4095) & ~uintptr_t(4095);
    uintptr_t pg_hi = (reinterpret_cast<uintptr_t>(data) + capacity) & ~uintptr_t(4095);
    if (pg_hi > pg_lo) ::madvise(reinterpret_cast<void*>(pg_lo), pg_hi - pg_lo, MADV_DONTNEED);
#else
    (void)data; (void)used; (void)capacity;
#endif
}

// OS-backed allocator for large arrays (>= 1 MiB): every deallocation returns pages directly
// to the kernel instead of lingering in per-thread malloc arenas, and on Linux enables
// Transparent Huge Pages for large anonymous mappings. Small allocations use std::allocator.
template <typename T>
struct BigAlloc {
    using value_type = T;
    static constexpr size_t kThreshold = 1u << 20;

    BigAlloc() = default;
    template <typename U>
    BigAlloc(const BigAlloc<U>&) noexcept {}

    T* allocate(size_t n) {
        if (n > SIZE_MAX / sizeof(T)) throw std::bad_alloc();
        const size_t bytes = n * sizeof(T);
        if (bytes < kThreshold) return std::allocator<T>{}.allocate(n);
#ifdef _WIN32
        void* p = VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!p) throw std::bad_alloc();
        return static_cast<T*>(p);
#else
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
#ifdef MADV_HUGEPAGE
        madvise(p, bytes, MADV_HUGEPAGE);
#endif
        return static_cast<T*>(p);
#endif
    }

    void deallocate(T* p, size_t n) noexcept {
        const size_t bytes = n * sizeof(T);
        if (bytes < kThreshold) { std::allocator<T>{}.deallocate(p, n); return; }
#ifdef _WIN32
        VirtualFree(p, 0, MEM_RELEASE);
#else
        munmap(p, bytes);
#endif
    }

    template <typename U>
    bool operator==(const BigAlloc<U>&) const noexcept { return true; }
    template <typename U>
    bool operator!=(const BigAlloc<U>&) const noexcept { return false; }
};

template <typename T>
using BigVec = std::vector<T, BigAlloc<T>>;

// Vector during construction; zero-copy view into an mmap region after load().
template <typename T>
struct Vec {
    BigVec<T> storage;
    const T* ptr = nullptr;
    size_t len = 0;

    void assign(size_t n, const T& v) { storage.assign(n, v); ptr = nullptr; }
    void assign(const T* first, const T* last) { storage.assign(first, last); ptr = nullptr; }
    void resize(size_t n) { storage.resize(n); ptr = nullptr; }
    void release() { BigVec<T>().swap(storage); ptr = nullptr; len = 0; }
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
        const size_t bytes = static_cast<size_t>(n) * sizeof(T);
        const size_t padded = bytes + blob_padding(bytes);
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
inline bool write_blobs_parallel(const char* path, const char* hdr, size_t hdr_bytes,
                                 const std::vector<Blob>& blobs, int n_threads) {
#ifdef _WIN32
    (void)n_threads;
    std::ofstream os(path, std::ios::binary);
    if (!os) return false;
    os.write(hdr, hdr_bytes);
    for (const auto& b : blobs) {
        os.write(reinterpret_cast<const char*>(&b.count), sizeof(b.count));
        if (b.bytes) os.write(b.data, b.bytes);
        if (size_t pad = blob_padding(b.bytes)) {
            const char zero[8] = {};
            os.write(zero, pad);
        }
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
        const size_t pad = blob_padding(b.bytes);
        if (pad) {
            static const char zero[8] = {};
            data_chunks.push_back({off + b.bytes, zero, pad});
        }
        off += b.bytes + pad;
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

// [1.3] Sparse counts with reusable storage

template <typename K, size_t InitCap = 1024>
struct FlatMap {
    std::vector<K> skey;
    std::vector<uint32_t> sval, used;  // 0 = empty slot
    size_t cnt = 0, mask = 0;

    static inline size_t hash(K k) {
        uint64_t x = static_cast<uint64_t>(k);
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL;
        return static_cast<size_t>(x ^ (x >> 31));
    }
    void clear() {
        if (mask) {
            if (sval.size() > InitCap * 4 && used.size() * 4 < InitCap) {
                skey.assign(InitCap, 0);
                sval.assign(InitCap, 0);
                mask = InitCap - 1;
            } else if (used.size() * 8 < sval.size()) {
                for (uint32_t i : used) sval[i] = 0;
            } else {
                std::memset(sval.data(), 0, (mask + 1) * sizeof(uint32_t));
            }
        }
        used.clear();
        cnt = 0;
    }
    void grow() {
        auto ok = std::move(skey);
        auto ov = std::move(sval);
        size_t cap = ok.empty() ? InitCap : ok.size() * 2;
        skey.assign(cap, 0);
        sval.assign(cap, 0);
        used.clear();
        mask = cap - 1;
        for (size_t j = 0; j < ok.size(); ++j) {
            if (!ov[j]) continue;
            size_t i = hash(ok[j]) & mask;
            while (sval[i]) i = (i + 1) & mask;
            skey[i] = ok[j]; sval[i] = ov[j];
            used.push_back(static_cast<uint32_t>(i));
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
        if (!sval[i]) {
            skey[i] = k;
            used.push_back(static_cast<uint32_t>(i));
            ++cnt;
        }
        return sval[i];
    }
};

// ============================================================================
// [2] Suffix index
// ============================================================================

// Index: repeat-only Suffix Automaton built via Suffix Tree duality (SA(T^R) + ST(T^R) + Weiner).
//   - The reversed stream T^R = reverse(SEP doc_0 SEP ... SEP) has suffix tree ST(T^R) whose
//     internal nodes are strictly isomorphic to the repeated states S_rep (occ >= 2) of the
//     forward SAM F: parent == link, string depth == len, leaf count == occ, and non-EOS branch
//     count == c*(s_{L_max}(v)). Unique prefixes (occ == 1) need no state table and follow the
//     raw token stream directly.
//   - Forward transitions on S_rep equal the Weiner links of ST(T^R), computed in parallel per
//     right-extension token via BWT bucket sort, FM-index LF mapping, and direct-climb LCA (with
//     automatic HLD fallback on pathological trees of depth > 512) in O(E_rep / nt).
//   - Non-longest-suffix lemma: for a repeated state v covering (L_min, L_max], every non-maximal
//     substring s_k (L_min < k < L_max) shares endpos with s_{k+1}, so its left neighbor is unique:
//     c*(s_k) = 1, c*(s_k w) = 1[trans(v, w) != 0], sum_w c* = deg_non_sep(v), and
//     gamma_cont(s_k) = D_{k+1,1} when deg_non_sep(v) > 0 (else 1). Non-maximal intervals [a, b]
//     are skipped in O(1) via the telescoping sum (1 - P_b / P_{a-1}) of prefix products P_m.

// [2.1] Field widths, edge representation and compact arrays

// 5-byte unsigned 40-bit integer (range 0..2^40-1, ~1.1T) for smooth build-time memory above 2^32.
// Byte-aligned (alignof == 1, sizeof == 5) so concurrent writes to adjacent array elements never race.
struct U40 {
    uint8_t b[5];
    constexpr U40() : b{0, 0, 0, 0, 0} {}
    inline U40(uint64_t v) {
        uint32_t lo = static_cast<uint32_t>(v);
        std::memcpy(b, &lo, 4);
        b[4] = static_cast<uint8_t>(v >> 32);
    }
    inline operator uint64_t() const {
        uint32_t lo;
        std::memcpy(&lo, b, 4);
        return uint64_t(lo) | (uint64_t(b[4]) << 32);
    }
    inline U40& operator+=(uint64_t d) { return *this = uint64_t(*this) + d; }
    inline U40& operator++() { return *this = uint64_t(*this) + 1; }
    inline U40 operator++(int) { U40 t = *this; ++*this; return t; }
};
static_assert(sizeof(U40) == 5 && alignof(U40) == 1 && std::is_trivially_copyable_v<U40>);

// IdxT is uint32_t for corpora with M < 2^31 - 64 (up to ~2.1B tokens / ~10 GB text, with automatic
// wider fallback if E_rep > 2^32 - 1) and uint64_t beyond; build-time arrays independently pick
// uint32_t vs 5-byte U40 per field (PosT, StateT, EdgeT) so peak RSS grows smoothly up to 2^40.
// Every outgoing edge packs into uint64_t as (tok << TOK_SHIFT) | dst (TOK_SHIFT = 32 or 40).
template <typename IdxT>
struct SAM {
    using LinkT = std::make_signed_t<IdxT>;
    static constexpr int TOK_SHIFT = sizeof(IdxT) == 4 ? 32 : 40;
    static constexpr uint64_t DST_MASK = (1ULL << TOK_SHIFT) - 1;

    Vec<LinkT> link;
    Vec<IdxT> root_trans;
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
        const size_t nw = (n + 63) / 64;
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
        index();
    }

    void index() {
        const size_t nw = bits.size(), nsb = (nw + 7) / 8;
        const auto* bp = bits.data();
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
    discard_unused_pages(out, 6 * E, td.storage.capacity() * sizeof(uint64_t));
    p6.assign(out, out + 6 * E);
    td.release();
}

// Narrow a generated sequence into uint32_t (+ bias) when its max fits, releasing wide_out;
// otherwise materialize wide_out if not already populated.
template <typename WideT, typename GetFn>
void build_slim32(size_t n, GetFn get, Vec<WideT>& wide_out, Vec<uint32_t>& slim_out,
                  uint64_t bias, int n_threads) {
    int nt = worker_count(n, n_threads);
    std::vector<uint64_t> tmax(nt, 0);
    const int64_t b = static_cast<int64_t>(bias);
    parallel_for(n, nt, [&](size_t lo, size_t hi, int t) {
        uint64_t m = 0;
        for (size_t i = lo; i < hi; ++i)
            m = std::max(m, static_cast<uint64_t>(static_cast<int64_t>(get(i)) + b));
        tmax[t] = m;
    });
    uint64_t mx = 0;
    for (int t = 0; t < nt; ++t) mx = std::max(mx, tmax[t]);
    if (mx < UINT32_MAX) {
        slim_out.assign(n, 0);
        uint32_t* op = slim_out.storage.data();
        parallel_for(n, nt, [&](size_t lo, size_t hi, int) {
            for (size_t i = lo; i < hi; ++i)
                op[i] = static_cast<uint32_t>(static_cast<int64_t>(get(i)) + b);
        });
        wide_out.release();
    } else if (wide_out.empty()) {
        wide_out.resize(n);
        WideT* wp = wide_out.storage.data();
        parallel_for(n, nt, [&](size_t lo, size_t hi, int) {
            for (size_t i = lo; i < hi; ++i) wp[i] = static_cast<WideT>(get(i));
        });
    }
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

// [2.2] Bucket sorting and suffix order on the reversed stream

// Group states 1..n by key_of(v) in [0, n_buckets) (key < 0 skips the state) into CSR arrays.
template <typename IdxT, typename KeyFn>
void group_by_key(size_t n, size_t n_buckets, KeyFn key_of, BigVec<IdxT>& head,
                  BigVec<IdxT>& arr) {
    head.assign(n_buckets + 1, 0);
    for (size_t v = 1; v <= n; ++v) {
        int64_t k = key_of(v);
        if (k >= 0) ++head[static_cast<size_t>(k) + 1];
    }
    for (size_t b = 1; b <= n_buckets; ++b) head[b] += static_cast<uint64_t>(head[b - 1]);
    arr.resize(static_cast<size_t>(head[n_buckets]));
    BigVec<IdxT> cur(head.begin(), head.end() - 1);
    for (size_t v = 1; v <= n; ++v) {
        int64_t k = key_of(v);
        if (k >= 0) arr[static_cast<size_t>(cur[static_cast<size_t>(k)]++)] = static_cast<IdxT>(v);
    }
}

// Parallel counting sort of indices 0..n-1 into buckets [0, n_buckets); key_of(i) < 0 skips i.
template <typename IdxT, typename KeyFn>
void parallel_bucket_sort(size_t n, size_t n_buckets, int n_threads, KeyFn key_of,
                          BigVec<IdxT>& off, BigVec<IdxT>& out) {
    const int nt = (n_buckets > 262144) ? std::min(worker_count(n, n_threads), 8)
                                        : worker_count(n, n_threads);
    BigVec<IdxT> cnt(size_t(nt) * n_buckets, 0);
    parallel_for(n, nt, [&](size_t lo, size_t hi, int t) {
        IdxT* c = cnt.data() + size_t(t) * n_buckets;
        for (size_t i = lo; i < hi; ++i) {
            int64_t k = key_of(i);
            if (k >= 0) ++c[static_cast<size_t>(k)];
        }
    });
    off.assign(n_buckets + 1, 0);
    size_t acc = 0;
    for (size_t b = 0; b < n_buckets; ++b) {
        off[b] = static_cast<IdxT>(acc);
        for (int t = 0; t < nt; ++t) {
            IdxT& cell = cnt[size_t(t) * n_buckets + b];
            size_t v = static_cast<size_t>(cell);
            cell = static_cast<IdxT>(acc);
            acc += v;
        }
    }
    off[n_buckets] = static_cast<IdxT>(acc);
    out.resize(acc);
    IdxT* op = out.data();
    parallel_for(n, nt, [&](size_t lo, size_t hi, int t) {
        IdxT* c = cnt.data() + size_t(t) * n_buckets;
        for (size_t i = lo; i < hi; ++i) {
            int64_t k = key_of(i);
            if (k >= 0) op[static_cast<size_t>(c[static_cast<size_t>(k)]++)] = static_cast<IdxT>(i);
        }
    });
}

// Parallel Suffix Array + Kasai LCP on reversed token stream T[0..M-1] (values shifted by +1 into
// [1..alpha], with T[M..M+7] = 0 sentinels). Resolves most suffixes in one parallel 5-token
// (uint16_t) or 3-token (uint32_t) bucket pass + depth-32 tie-breaker, then runs O(M log M)
// parallel prefix doubling only on residual ties.
template <typename PosT, typename TokT>
void parallel_sa_lcp(const BigVec<TokT>& T, size_t M, uint32_t alpha, int n_threads,
                     BigVec<PosT>& sa, BigVec<PosT>& b_off, size_t& rank_of_last,
                     BigVec<PosT>& lcp) {
    const TokT* tp = T.data();
    const size_t NB = size_t(alpha) + 1;
    const int nt = worker_count(M, n_threads);
    constexpr uint32_t H0 = (sizeof(TokT) == 2) ? 5 : 3;

    // 1. Parallel 1-gram counting sort
    parallel_bucket_sort(M, NB, n_threads, [&](size_t i) -> int64_t { return tp[i]; }, b_off, sa);
    PosT* sap = sa.data();

    // 2. Parallel per-bucket 5/3-token refinement + depth-32 quick compare for small ties
    BigVec<PosT> isa(M);
    PosT* isap = isa.data();
    struct Unres { PosT lo, hi; };
    std::vector<std::vector<Unres>> unres_t(nt);
    std::vector<Unres> tasks;
    tasks.reserve(NB);
    const size_t split_thresh = std::max<size_t>(262144, M / std::max<size_t>(1, size_t(nt)));
    {
        BigVec<PosT> sub_off, sub_idx, tmp;
        for (size_t b = 0; b < NB; ++b) {
            size_t lo = static_cast<size_t>(b_off[b]), hi = static_cast<size_t>(b_off[b + 1]), len = hi - lo;
            if (len == 0) continue;
            if (len == 1) { isap[static_cast<size_t>(sap[lo])] = static_cast<PosT>(lo); continue; }
            if (len <= split_thresh) { tasks.push_back({static_cast<PosT>(lo), static_cast<PosT>(hi)}); continue; }
            // Split oversized 1-gram buckets in parallel by 2nd token so no single bucket stalls many cores.
            parallel_bucket_sort(len, NB, n_threads,
                                 [&](size_t i) -> int64_t { return tp[static_cast<size_t>(sap[lo + i]) + 1]; },
                                 sub_off, sub_idx);
            tmp.resize(len);
            parallel_for(len, nt, [&](size_t s0, size_t s1, int) {
                for (size_t i = s0; i < s1; ++i) tmp[i] = sap[lo + static_cast<size_t>(sub_idx[i])];
            });
            parallel_for(len, nt, [&](size_t s0, size_t s1, int) {
                std::memcpy(sap + lo + s0, tmp.data() + s0, (s1 - s0) * sizeof(PosT));
            });
            const size_t sub_target = std::max<size_t>(16384, split_thresh / 4);
            size_t cur_lo = lo;
            for (size_t s = 0; s < NB; ++s) {
                size_t end_s = lo + static_cast<size_t>(sub_off[s + 1]);
                if (end_s > cur_lo && (end_s - cur_lo >= sub_target || s + 1 == NB)) {
                    tasks.push_back({static_cast<PosT>(cur_lo), static_cast<PosT>(end_s)});
                    cur_lo = end_s;
                }
            }
        }
    }
    std::sort(tasks.begin(), tasks.end(), [](const Unres& a, const Unres& b) {
        return (uint64_t(a.hi) - uint64_t(a.lo)) > (uint64_t(b.hi) - uint64_t(b.lo));
    });
    auto key_next = [&](size_t p) -> uint64_t {
        if constexpr (sizeof(TokT) == 2) {
            return (uint64_t(tp[p + 1]) << 48) | (uint64_t(tp[p + 2]) << 32) |
                   (uint64_t(tp[p + 3]) << 16) | uint64_t(tp[p + 4]);
        } else {
            return (uint64_t(tp[p + 1]) << 32) | uint64_t(tp[p + 2]);
        }
    };
    std::atomic<size_t> next_b{0};
    parallel_for(nt, nt, [&](size_t, size_t, int tid) {
        BigVec<std::pair<uint64_t, PosT>> buf;
        auto& uq = unres_t[tid];
        while (true) {
            size_t bi = next_b.fetch_add(1, std::memory_order_relaxed);
            if (bi >= tasks.size()) break;
            size_t lo = static_cast<size_t>(tasks[bi].lo), hi = static_cast<size_t>(tasks[bi].hi), len = hi - lo;
            if (len == 1) { isap[static_cast<size_t>(sap[lo])] = static_cast<PosT>(lo); continue; }
            buf.resize(len);
            for (size_t i = 0; i < len; ++i) { PosT p = sap[lo + i]; buf[i] = {key_next(static_cast<size_t>(p)), p}; }
            std::sort(buf.begin(), buf.end());
            size_t i = 0;
            while (i < len) {
                size_t j = i + 1;
                while (j < len && buf[j].first == buf[i].first) ++j;
                if (j - i == 1) {
                    PosT p = buf[i].second;
                    sap[lo + i] = p;
                    isap[static_cast<size_t>(p)] = static_cast<PosT>(lo + i);
                } else {
                    for (size_t k = i; k < j; ++k) sap[lo + k] = buf[k].second;
                    if (j - i <= 64) {
                        auto cmp32 = [&](PosT pa, PosT pb) -> int {
                            size_t a = static_cast<size_t>(pa), b_ = static_cast<size_t>(pb);
                            for (uint32_t d = H0; d < 32; ++d) {
                                if (tp[a + d] != tp[b_ + d]) return tp[a + d] < tp[b_ + d] ? -1 : 1;
                                if (tp[a + d] == 0) return 0;
                            }
                            return 0;
                        };
                        std::sort(sap + lo + i, sap + lo + j,
                                  [&](PosT a, PosT b_) { return cmp32(a, b_) < 0; });
                        size_t x = lo + i;
                        while (x < lo + j) {
                            size_t y = x + 1;
                            while (y < lo + j && cmp32(sap[x], sap[y]) == 0) ++y;
                            if (y - x == 1) isap[static_cast<size_t>(sap[x])] = static_cast<PosT>(x);
                            else {
                                PosT rk = static_cast<PosT>(y - 1);
                                for (size_t k = x; k < y; ++k) isap[static_cast<size_t>(sap[k])] = rk;
                                uq.push_back({static_cast<PosT>(x), static_cast<PosT>(y)});
                            }
                            x = y;
                        }
                    } else {
                        PosT rk = static_cast<PosT>(lo + j - 1);
                        for (size_t k = i; k < j; ++k) isap[static_cast<size_t>(sap[lo + k])] = rk;
                        uq.push_back({static_cast<PosT>(lo + i), static_cast<PosT>(lo + j)});
                    }
                }
                i = j;
            }
        }
    });
    std::vector<Unres> large, small;
    for (auto& v : unres_t) {
        for (const auto& u : v) {
            if (uint64_t(u.hi) - uint64_t(u.lo) > 64) large.push_back(u);
            else small.push_back(u);
        }
    }
    std::vector<std::vector<Unres>>().swap(unres_t);

    // 3. Parallel prefix doubling on unresolved ties only (strict O(M log M) worst-case)
    size_t h = H0;
    while (!large.empty() || !small.empty()) {
        std::vector<std::vector<Unres>> next_l(nt), next_s(nt);
        std::vector<std::vector<std::pair<PosT, PosT>>> upd_t(nt);
        if (large.size() > 1) {
            std::sort(large.begin(), large.end(), [](const Unres& a, const Unres& b) {
                return (uint64_t(a.hi) - uint64_t(a.lo)) > (uint64_t(b.hi) - uint64_t(b.lo));
            });
        }
        auto process_block = [&](const Unres& blk, BigVec<std::pair<uint64_t, PosT>>& buf,
                                 std::vector<Unres>& nl, std::vector<Unres>& ns,
                                 std::vector<std::pair<PosT, PosT>>& up) {
            size_t lo = static_cast<size_t>(blk.lo), hi = static_cast<size_t>(blk.hi), len = hi - lo;
            if (len == 2) {
                PosT p0 = sap[lo], p1 = sap[lo + 1];
                uint64_t r0 = (static_cast<size_t>(p0) + h < M) ? (uint64_t(isap[static_cast<size_t>(p0) + h]) + 1) : 0;
                uint64_t r1 = (static_cast<size_t>(p1) + h < M) ? (uint64_t(isap[static_cast<size_t>(p1) + h]) + 1) : 0;
                if (r0 != r1) {
                    if (r0 > r1) { sap[lo] = p1; sap[lo + 1] = p0; }
                    up.push_back({sap[lo], static_cast<PosT>(lo)});
                } else {
                    ns.push_back(blk);
                }
                return;
            }
            std::pair<uint64_t, PosT> sbuf[16];
            std::pair<uint64_t, PosT>* bp;
            if (len <= 16) {
                bp = sbuf;
                for (size_t i = 0; i < len; ++i) {
                    PosT p = sap[lo + i];
                    bp[i] = {(static_cast<size_t>(p) + h < M) ? (uint64_t(isap[static_cast<size_t>(p) + h]) + 1) : 0, p};
                }
                for (size_t i = 1; i < len; ++i) {
                    auto cur = bp[i];
                    size_t j = i;
                    while (j > 0 && bp[j - 1] > cur) { bp[j] = bp[j - 1]; --j; }
                    bp[j] = cur;
                }
            } else {
                buf.resize(len);
                bp = buf.data();
                for (size_t i = 0; i < len; ++i) {
                    PosT p = sap[lo + i];
                    bp[i] = {(static_cast<size_t>(p) + h < M) ? (uint64_t(isap[static_cast<size_t>(p) + h]) + 1) : 0, p};
                }
                std::sort(bp, bp + len);
            }
            size_t i = 0;
            while (i < len) {
                size_t j = i + 1;
                while (j < len && bp[j].first == bp[i].first) ++j;
                PosT new_rk = static_cast<PosT>(lo + j - 1);
                for (size_t k = i; k < j; ++k) {
                    PosT p = bp[k].second;
                    sap[lo + k] = p;
                    if (j < len) up.push_back({p, new_rk});
                }
                if (j - i > 64) nl.push_back({static_cast<PosT>(lo + i), static_cast<PosT>(lo + j)});
                else if (j - i > 1) ns.push_back({static_cast<PosT>(lo + i), static_cast<PosT>(lo + j)});
                i = j;
            }
        };
        std::atomic<size_t> nxt_l{0}, nxt_s{0};
        parallel_for(nt, nt, [&](size_t, size_t, int tid) {
            BigVec<std::pair<uint64_t, PosT>> buf;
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
                for (const auto& kv : upd_t[t]) isap[static_cast<size_t>(kv.first)] = kv.second;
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
    rank_of_last = static_cast<size_t>(isap[M - 1]);

    // 4. Parallel Kasai LCP in O(M / nt)
    lcp.assign(M, 0);
    PosT* lcpp = lcp.data();
    parallel_for(M, nt, [&](size_t lo, size_t hi, int) {
        size_t k = 0;
        for (size_t i = lo; i < hi; ++i) {
            size_t r = static_cast<size_t>(isap[i]);
            if (r == 0) { k = 0; continue; }
            size_t j = static_cast<size_t>(sap[r - 1]);
            while (tp[i + k] == tp[j + k] && tp[i + k] != 0) ++k;
            lcpp[r] = static_cast<PosT>(k);
            if (k) --k;
        }
    });
}

// [2.3] From adjacent common prefixes to the repeat tree

// Parallel Suffix Tree ST(T^R): 1-gram bucket boundaries b_off[b] all have lcp == 0, so
// non-overlapping chunks of whole 1-gram buckets build independent subtrees below root 0.
// Internal nodes == forward repeat-only SAM states S_rep (occ >= 2):
// parent = link (unsigned StateT, st_link[0] = 0 placeholder), string depth = len,
// leaf count = occ, non-EOS branch count = cstar. Releases lcp once built and returns
// the exact maximum topological tree depth, or SIZE_MAX if S_rep overflows StateT.
template <typename PosT, typename StateT, uint64_t MaxStates>
size_t build_suffix_tree(const BigVec<PosT>& sa, const BigVec<PosT>& b_off,
                         BigVec<PosT>& lcp, int n_threads,
                         BigVec<StateT>& st_link, BigVec<PosT>& st_len,
                         BigVec<PosT>& st_occ, BigVec<uint32_t>& st_cstar,
                         BigVec<StateT>& leaf_parent) {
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
        BigVec<StateT> link;
        BigVec<PosT> len, occ;
        BigVec<uint32_t> cstar;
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
    std::atomic<int> state_ov{0};
    {
        struct Frame { size_t id, l, d; uint32_t deg; bool has_eos; };
        std::atomic<size_t> nxt_c{0};
        const PosT* sap = sa.data();
        const PosT* lcpp = lcp.data();
        StateT* lpp = leaf_parent.data();
        const int c_nt = worker_count(n_chunks, n_threads);
        parallel_for(c_nt, c_nt, [&](size_t, size_t, int) {
            std::vector<Frame> stk;
            stk.reserve(4096);
            while (!state_ov.load(std::memory_order_relaxed)) {
                size_t ci = nxt_c.fetch_add(1, std::memory_order_relaxed);
                if (ci >= n_chunks) break;
                size_t c = chunk_order[ci];
                size_t lo = st_chunks[c].lo, hi = st_chunks[c].hi;
                auto& out = cst[c];
                size_t est = (hi - lo) / 3 + 16;
                out.link.reserve(est); out.len.reserve(est);
                out.occ.reserve(est); out.cstar.reserve(est);
                stk.clear();
                stk.push_back({0, lo, 0, 0, false});
                size_t md = 1;
                auto close_top = [&](size_t r_excl, size_t next_d, size_t& last_popped, size_t& lb) {
                    Frame top = stk.back();
                    stk.pop_back();
                    size_t idx = top.id - 1;
                    out.len[idx] = static_cast<PosT>(top.d);
                    out.occ[idx] = static_cast<PosT>(r_excl - top.l);
                    out.cstar[idx] = top.deg - (top.has_eos ? 1U : 0U);
                    if (stk.back().d >= next_d) {
                        out.link[idx] = static_cast<StateT>(stk.back().id);
                        ++stk.back().deg;
                        last_popped = 0;
                    } else {
                        last_popped = top.id;
                        lb = top.l;
                    }
                };
                for (size_t i = lo; i < hi; ++i) {
                    size_t lc = (i == lo) ? 0 : static_cast<size_t>(lcpp[i]);
                    size_t lb = (i == lo) ? lo : (i - 1);
                    size_t last_popped = 0;
                    while (stk.back().d > lc) close_top(i, lc, last_popped, lb);
                    if (i > lo && stk.back().d < lc) {
                        size_t nid = out.link.size() + 1;
                        if (nid >= MaxStates) { state_ov.store(1, std::memory_order_relaxed); break; }
                        out.link.push_back(0); out.len.push_back(static_cast<PosT>(lc));
                        out.occ.push_back(0); out.cstar.push_back(0);
                        if (last_popped != 0) {
                            out.link[last_popped - 1] = static_cast<StateT>(nid);
                            stk.push_back({nid, lb, lc, 1, false});
                        } else {
                            lpp[i - 1] = static_cast<StateT>(nid);
                            stk.push_back({nid, lb, lc, 1, M - static_cast<size_t>(sap[i - 1]) == lc});
                        }
                        if (stk.size() > md) md = stk.size();
                    }
                    size_t nxt_lc = (i + 1 < hi) ? static_cast<size_t>(lcpp[i + 1]) : 0;
                    if (nxt_lc <= stk.back().d) {
                        lpp[i] = static_cast<StateT>(stk.back().id);
                        ++stk.back().deg;
                        if (M - static_cast<size_t>(sap[i]) == stk.back().d) stk.back().has_eos = true;
                    }
                }
                size_t lp = 0, lb = 0;
                while (stk.size() > 1) close_top(hi, 0, lp, lb);
                out.max_depth = md;
            }
        });
    }
    BigVec<PosT>().swap(lcp);

    std::vector<size_t> chunk_base(n_chunks + 1, 1);
    size_t max_depth = 1;
    for (size_t c = 0; c < n_chunks; ++c) {
        chunk_base[c + 1] = chunk_base[c] + cst[c].link.size();
        max_depth = std::max(max_depth, cst[c].max_depth);
    }
    const size_t S_rep = chunk_base[n_chunks];
    if (state_ov.load(std::memory_order_relaxed) || S_rep >= MaxStates) return SIZE_MAX;
    st_link.resize(S_rep); st_len.resize(S_rep);
    st_occ.resize(S_rep); st_cstar.resize(S_rep);
    st_link[0] = 0; st_len[0] = 0; st_occ[0] = static_cast<PosT>(M); st_cstar[0] = 0;
    {
        std::atomic<size_t> nxt_c{0};
        StateT* lkp = st_link.data();
        PosT* lnp = st_len.data();
        PosT* ocp = st_occ.data();
        uint32_t* csp = st_cstar.data();
        StateT* lpp = leaf_parent.data();
        const int c_nt = worker_count(n_chunks, n_threads);
        parallel_for(c_nt, c_nt, [&](size_t, size_t, int) {
            while (true) {
                size_t ci = nxt_c.fetch_add(1, std::memory_order_relaxed);
                if (ci >= n_chunks) break;
                size_t c = chunk_order[ci];
                size_t base = chunk_base[c], shift = base - 1, cnt = cst[c].link.size();
                auto& src = cst[c];
                for (size_t j = 0; j < cnt; ++j) {
                    size_t lk = static_cast<size_t>(src.link[j]);
                    lkp[base + j] = lk ? static_cast<StateT>(lk + shift) : StateT(0);
                    lnp[base + j] = src.len[j];
                    ocp[base + j] = src.occ[j];
                    csp[base + j] = src.cstar[j];
                }
                BigVec<StateT>().swap(src.link);
                BigVec<PosT>().swap(src.len);
                BigVec<PosT>().swap(src.occ);
                BigVec<uint32_t>().swap(src.cstar);
                if (shift) {
                    for (size_t i = st_chunks[c].lo; i < st_chunks[c].hi; ++i)
                        if (size_t lp_i = static_cast<size_t>(lpp[i])) lpp[i] = static_cast<StateT>(lp_i + shift);
                }
            }
        });
    }
    return max_depth;
}

// [2.4] From suffix links to forward transitions

// Heavy-Light Decomposition on ST(T^R), invoked only for pathological trees with depth > 512.
template <typename StateT>
void build_hld(const BigVec<StateT>& st_link, BigVec<StateT>& hld_top) {
    const size_t S_rep = st_link.size();
    hld_top.assign(S_rep, 0);
    BigVec<StateT> c_head, c_arr;
    group_by_key(S_rep - 1, S_rep,
                 [&](size_t v) -> int64_t { return static_cast<int64_t>(static_cast<uint64_t>(st_link[v])); },
                 c_head, c_arr);
    BigVec<StateT> bfs;
    bfs.reserve(S_rep);
    bfs.push_back(0);
    for (size_t qi = 0; qi < bfs.size(); ++qi) {
        size_t u = static_cast<size_t>(bfs[qi]);
        for (size_t ei = static_cast<size_t>(c_head[u]), ee = static_cast<size_t>(c_head[u + 1]); ei < ee; ++ei)
            bfs.push_back(c_arr[ei]);
    }
    BigVec<StateT> sz(S_rep, 1), heavy(S_rep, 0);
    for (size_t qi = S_rep; qi-- > 1;) {
        size_t v = static_cast<size_t>(bfs[qi]), p = static_cast<size_t>(st_link[v]);
        sz[p] += static_cast<uint64_t>(sz[v]);
        if (!static_cast<size_t>(heavy[p]) || sz[v] > sz[static_cast<size_t>(heavy[p])])
            heavy[p] = static_cast<StateT>(v);
    }
    for (size_t qi = 0; qi < S_rep; ++qi) {
        size_t u = static_cast<size_t>(bfs[qi]);
        size_t hu = static_cast<size_t>(heavy[u]);
        for (size_t ei = static_cast<size_t>(c_head[u]), ee = static_cast<size_t>(c_head[u + 1]); ei < ee; ++ei) {
            size_t c = static_cast<size_t>(c_arr[ei]);
            hld_top[c] = (c == hu) ? hld_top[u] : static_cast<StateT>(c);
        }
    }
}

// Parallel Virtual-Tree Weiner Links: build exact sorted CSR edges and root transitions of S_rep
// in O(E_rep / nt), releasing bwt_pos once scattered. Natural corpora have max depth ~150-220, so
// 3-line direct-climb LCA needs zero auxiliary memory; pathological deep trees (>512) use HLD.
template <typename PosT, typename StateT, typename EdgeT, typename IdxT>
bool build_weiner_links(const BigVec<PosT>& sa, const BigVec<PosT>& b_off,
                        size_t rank_of_last, const BigVec<PosT>& bwt_off,
                        BigVec<PosT>& bwt_pos, const BigVec<StateT>& st_link,
                        const BigVec<PosT>& st_len, const BigVec<StateT>& leaf_parent,
                        uint32_t vocab_size, size_t max_depth, int n_threads,
                        BigVec<EdgeT>& edge_head, Vec<uint64_t>& edge_td,
                        Vec<IdxT>& root_trans) {
    const size_t M = sa.size(), S_rep = st_link.size(), NW = size_t(vocab_size) + 1;
    const uint32_t SEP = vocab_size;
    const PosT* sap = sa.data();
    const PosT* bp = bwt_pos.data();
    const StateT* lk_p = st_link.data();
    const PosT* ln_p = st_len.data();
    const StateT* lp_p = leaf_parent.data();

    auto lf_of = [&](uint32_t w, size_t k) -> size_t {
        size_t base = static_cast<size_t>(b_off[w + 1]) + k;
        if (w == SEP && base >= rank_of_last) ++base;
        return base;
    };
    std::vector<uint32_t> tok_order;
    tok_order.reserve(NW);
    for (uint32_t w = 0; w <= vocab_size; ++w)
        if (bwt_off[w + 1] > bwt_off[w]) tok_order.push_back(w);
    std::sort(tok_order.begin(), tok_order.end(), [&](uint32_t a, uint32_t b) {
        return (uint64_t(bwt_off[a + 1]) - uint64_t(bwt_off[a])) >
               (uint64_t(bwt_off[b + 1]) - uint64_t(bwt_off[b]));
    });

    auto run_passes = [&](auto&& lca) {
        struct VFrame { size_t node, first_k; };
        auto walk = [&](uint32_t w, std::vector<VFrame>& vstk, bool need_dst, auto&& emit) {
            size_t beg = static_cast<size_t>(bwt_off[w]);
            size_t cnt = static_cast<size_t>(bwt_off[w + 1]) - beg;
            const PosT* pos_list = bp + beg;
            vstk.clear();
            vstk.push_back({0, 0});
            auto flush_node = [&](size_t top_node, size_t fk, size_t lk_k, size_t stop_anc) {
                IdxT dst = 0;
                if (need_dst) {
                    dst = (fk == lk_k)
                              ? static_cast<IdxT>(S_rep + M - static_cast<size_t>(sap[static_cast<size_t>(pos_list[fk])]))
                              : static_cast<IdxT>(lca(static_cast<size_t>(lp_p[lf_of(w, fk)]),
                                                      static_cast<size_t>(lp_p[lf_of(w, lk_k)])));
                }
                for (size_t x = top_node; x != stop_anc; x = static_cast<size_t>(lk_p[x])) emit(x, dst);
            };
            for (size_t k = 0; k < cnt; ++k) {
                size_t u = static_cast<size_t>(lp_p[static_cast<size_t>(pos_list[k])]);
                if (u == vstk.back().node) continue;
                size_t anc = lca(vstk.back().node, u), last_fk = k;
                while (ln_p[vstk.back().node] > ln_p[anc]) {
                    VFrame top = vstk.back();
                    vstk.pop_back();
                    size_t stop = ln_p[vstk.back().node] >= ln_p[anc] ? vstk.back().node : anc;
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

        BigVec<std::atomic<uint32_t>> deg_a(S_rep);
        for (size_t v = 0; v < S_rep; ++v) deg_a[v].store(0, std::memory_order_relaxed);
        const int wn_nt = worker_count(tok_order.size(), n_threads);
        std::atomic<size_t> next_t{0};
        parallel_for(wn_nt, wn_nt, [&](size_t, size_t, int) {
            std::vector<VFrame> vstk; vstk.reserve(4096);
            while (true) {
                size_t ti = next_t.fetch_add(1, std::memory_order_relaxed);
                if (ti >= tok_order.size()) break;
                walk(tok_order[ti], vstk, false, [&](size_t x, IdxT) {
                    deg_a[x].fetch_add(1, std::memory_order_relaxed);
                });
            }
        });
        constexpr uint64_t MAX_E = (sizeof(IdxT) == 4) ? uint64_t(UINT32_MAX) : ((1ULL << 40) - 1);
        bool edge_overflow = false;
        edge_head.resize(S_rep + 1);
        EdgeT* ehd = edge_head.data();
        size_t E_rep = 0;
        for (size_t v = 0; v < S_rep; ++v) {
            if (E_rep > MAX_E) { edge_overflow = true; break; }
            ehd[v] = static_cast<EdgeT>(E_rep);
            E_rep += deg_a[v].load(std::memory_order_relaxed);
            deg_a[v].store(0, std::memory_order_relaxed);
        }
        if (edge_overflow || E_rep > MAX_E) return false;
        ehd[S_rep] = static_cast<EdgeT>(E_rep);
        edge_td.resize(E_rep);
        uint64_t* etd = edge_td.storage.data();
        next_t.store(0);
        parallel_for(wn_nt, wn_nt, [&](size_t, size_t, int) {
            std::vector<VFrame> vstk; vstk.reserve(4096);
            while (true) {
                size_t ti = next_t.fetch_add(1, std::memory_order_relaxed);
                if (ti >= tok_order.size()) break;
                uint32_t w = tok_order[ti];
                walk(w, vstk, true, [&](size_t x, IdxT dst) {
                    size_t pos = static_cast<size_t>(ehd[x]) + deg_a[x].fetch_add(1, std::memory_order_relaxed);
                    etd[pos] = SAM<IdxT>::pack_edge(w, dst);
                });
            }
        });
        return true;
    };

    bool ok_edges = (max_depth <= 512)
        ? run_passes([&](size_t u, size_t v) -> size_t {
              while (u != v) {
                  if (ln_p[u] > ln_p[v]) u = static_cast<size_t>(lk_p[u]);
                  else v = static_cast<size_t>(lk_p[v]);
              }
              return u;
          })
        : [&]() {
              BigVec<StateT> hld_top;
              build_hld<StateT>(st_link, hld_top);
              const StateT* top_p = hld_top.data();
              return run_passes([&](size_t u, size_t v) -> size_t {
                  while (top_p[u] != top_p[v]) {
                      if (ln_p[static_cast<size_t>(top_p[u])] < ln_p[static_cast<size_t>(top_p[v])]) std::swap(u, v);
                      u = static_cast<size_t>(lk_p[static_cast<size_t>(top_p[u])]);
                  }
                  return ln_p[u] < ln_p[v] ? u : v;
              });
          }();
    BigVec<PosT>().swap(bwt_pos);
    if (!ok_edges) return false;

    const EdgeT* ehd = edge_head.data();
    uint64_t* etd = edge_td.storage.data();
    parallel_dynamic(S_rep - 1, 2048, n_threads, [&](size_t lo, size_t hi) {
        for (size_t v = lo + 1; v <= hi; ++v) {
            size_t s = static_cast<size_t>(ehd[v]), e = static_cast<size_t>(ehd[v + 1]);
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
        size_t lo = static_cast<size_t>(b_off[w + 1]), hi = static_cast<size_t>(b_off[w + 2]);
        if (lo == hi) continue;
        if (hi - lo == 1) {
            root_trans.mut(w) = static_cast<IdxT>(S_rep + M - 1 - static_cast<size_t>(sap[lo]));
        } else {
            size_t u = static_cast<size_t>(lp_p[lo]);
            while (static_cast<size_t>(lk_p[u]) > 0) u = static_cast<size_t>(lk_p[u]);
            root_trans.mut(w) = static_cast<IdxT>(u);
        }
    }
    return true;
}

// ============================================================================
// [3] Probability
// ============================================================================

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

// [3.1] Estimating discounts and applying them to a row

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

// Applying discounts groups all counts >= 3, unlike the exact histogram used to fit them.
struct DiscountBuckets {
    uint32_t once = 0, twice = 0, three_plus = 0;

    void add(uint64_t count) {
        once += count == 1;
        twice += count == 2;
        three_plus += count >= 3;
    }

    double sum(const double* D) const {
        return D[0] * once + D[1] * twice + D[2] * three_plus;
    }
};

inline double disc_of(uint64_t c, const double* D) {
    return c ? (c == 1 ? D[0] : (c == 2 ? D[1] : D[2])) : 0.0;
}

inline double merge_discount(uint64_t a, uint64_t b, const double* D) {
    return disc_of(a + b, D) - disc_of(a, D) - disc_of(b, D);
}

inline double discounted(uint64_t c, const double* D) {
    return c ? std::max(double(c) - disc_of(c, D), 0.0) : 0.0;
}

inline void shrink_discounts(const Counts1to4& counts, const double* prior, double strength, double* out) {
    double local[3];
    chen_goodman(counts.n, local);
    for (int r = 0; r < 3; ++r) {
        double s = double(counts.n[r + 1]), w = s / (s + strength);
        out[r] = clip_discount(w * local[r] + (1.0 - w) * prior[r], r);
    }
}

// [3.2] Composing a backoff chain and evaluating its loss

// A complete global prediction. The cache needs the backoff mass even when p is tiny.
struct Prediction {
    double p, backoff;

    // With the upper rows fixed, a change in the base reaches p through their product.
    Prediction shift_base(double delta) const { return {std::max(0.0, p + backoff * delta), backoff}; }
};

// An unfinished backoff chain p -> direct + keep*p. The empty chain is the identity.
struct Affine {
    double direct = 0.0, keep = 1.0;

    // Compose from longest history to shortest. Reassociating keep products can erase
    // a subnormal backoff mass before the cache takes its fourth root (docs/perturbation.md §6.1).
    void append(Affine lower) {
        direct += keep * lower.direct;
        keep *= lower.keep;
    }

    // Implicit suffixes with the same uniform follower set telescope in one step.
    void append_interval(double product, uint32_t degree, bool hit) {
        if (hit) direct += keep * ((1.0 - product) / double(degree));
        keep *= product;
    }

    Prediction apply(Prediction lower) const {
        return {direct + keep * lower.p, keep * lower.backoff};
    }
    Prediction apply(double base) const { return apply({base, 1.0}); }
};

// A row shared by every target. Keep the stored gamma for prediction: converting
// it to a discount sum and back can change the last bit.
struct MknRow {
    uint64_t total = 0;
    double gamma = 1.0;
    const double* D = nullptr;

    double mass(uint64_t count) const { return discounted(count, D); }
    double discount_sum() const { return gamma * double(total); }
    Affine layer(uint64_t count) const {
        if (!total) return {};
        return {mass(count) / double(total), gamma};
    }
};

// Edits need the unnormalized sum since both the numerator and denominator can change.
struct CountRow {
    uint64_t total = 0, count = 0;
    double discount_sum = 0.0;

    Affine layer(const double* D) const {
        if (!total) return {};
        return MknRow{total, discount_sum / double(total), D}.layer(count);
    }

    // Redirecting an existing follower removes its old discount. An injected edge has removed = 0.
    CountRow edited(uint64_t new_total, uint64_t new_count, uint64_t removed, const double* D) const {
        const double sum = discount_sum - disc_of(count, D) - disc_of(removed, D) + disc_of(new_count, D);
        return {new_total, new_count, std::max(0.0, sum)};
    }
};

constexpr double kProbFloor = 1e-300;
inline double token_bits(double p) {
    return std::max(0.0, -std::log2(std::max(p, kProbFloor)));
}

// ============================================================================
// [4] Document cache
// ============================================================================

// [4.1] Half-count interpolation, finite hits and prefix gradients

// For a fixed suffix path P = R + K*r, retain P and K = dP/dr at the frequency layer r.
struct CacheScore {
    double p, suffix_keep, bits;
    CacheScore(double p, double K) : p(p), suffix_keep(K), bits(token_bits(p)) {}
};

struct PrefixGradient { double length_cost, support_gain; };

struct CacheMix {
    static constexpr double discount = 0.5;
    double keep, scale;

    // M(p) = (U*p + f*mass(c)) / B,  B = U + f*(Z - discount*U).
    static double mass(double c) { return std::max(0.0, c - discount); }
    double direct(double c) const { return scale * mass(c); }
    double apply(double p, double c) const { return keep * p + direct(c); }

    static CacheMix make(double f, double Z, uint32_t U) {
        if (!Z) return {1.0, 0.0};
        const double inv = 1.0 / (U + f * (Z - discount * U));
        return {U * inv, f * inv};
    }
    static CacheMix unigram(double b, double Z, uint32_t U) {
        return make(std::max(0.0, b), Z, U);
    }
    static double gate(double b) { return std::sqrt(std::sqrt(std::max(0.0, b))); }
    static CacheMix suffix(double gate, uint32_t depth, uint32_t limit, double Z, uint32_t U) {
        return make(depth == limit ? 1.0 : gate, Z, U);
    }

    // Frequency-layer perturbations (docs/perturbation.md §6.4), with suffix rows fixed.
    // A repeat pays no further discount. With B frozen, P + delta can exceed one.
    double hit_gain(uint32_t c, double added, const CacheScore& out) const {
        const double delta = out.suffix_keep * scale * (c ? added : mass(added));
        return delta > 0.0 ? out.bits + std::log2(std::max(out.p + delta, kProbFloor)) : 0.0;
    }

    // (-d log2(P)/dZ, +d log2(P)/dU) on the original path, before adding hits.
    PrefixGradient prefix_gradient(Prediction global, uint32_t U, double r, const CacheScore& out) const {
        if (!U || !(out.p > kProbFloor && out.p < 1.0)) return {};
        constexpr double inv_ln2 = 1.44269504088896340736;
        const double slope = out.suffix_keep * inv_ln2 / out.p;
        return {slope * scale * r,
                slope * (keep / U) * (global.p - (1.0 - discount * global.backoff) * r)};
    }
};

// Depth one contains every adjacent pair in the prefix. An empty replacement
// row is the identity; an absent replacement requests the ordinary replay.
struct PairRow {
    double total, count;
    uint32_t support;

    CacheMix mix(double gate, uint32_t limit) const {
        return CacheMix::suffix(gate, 1, limit, total, support);
    }
};

struct PairResponse {
    PairRow row;
    double lower, gate;
    uint32_t limit;
    CacheScore out;

    double gain(PairRow edited) const {
        const auto mix = row.mix(gate, limit);
        const double before = mix.apply(lower, row.count);
        const double after = edited.mix(gate, limit).apply(lower, edited.count);
        const double upper = out.suffix_keep / mix.keep;
        return out.bits - token_bits(out.p + upper * (after - before));
    }
};

// [4.2] Document frequencies and the lazy suffix trie

struct PrefixCache {
    struct TrieNode { uint32_t Z, U; int32_t fhead; };
    struct Foll { uint32_t tok, cnt; int32_t next; };
    FlatMap<uint32_t> uni_idx;
    FlatMap<uint64_t, 4096> trie_edge;
    std::vector<TrieNode> nodes;
    std::vector<Foll> foll;
    std::vector<uint32_t> matched;

    void reset() {
        uni_idx.clear();
        trie_edge.clear(); nodes.clear(); foll.clear();
    }
    static inline uint64_t make_key(uint32_t parent, uint32_t tok) {
        return (uint64_t(parent) << 24) | uint64_t(tok);
    }
    static inline uint32_t max_depth_for(int32_t q_order) {
        return q_order == 0 ? UINT32_MAX : static_cast<uint32_t>(q_order - 1);
    }
    inline uint32_t uni_count(uint32_t w) const { return uni_idx.get(w); }
    inline uint32_t uni_distinct() const { return static_cast<uint32_t>(uni_idx.used.size()); }
    inline uint32_t foll_count(uint32_t nid, uint32_t w) const {
        for (int32_t f = nodes[nid - 1].fhead; f >= 0; f = foll[f].next)
            if (foll[f].tok == w) return foll[f].cnt;
        return 0u;
    }
    inline uint32_t update_node(TrieNode& nd, uint32_t w) {
        ++nd.Z;
        for (int32_t f = nd.fhead; f >= 0; f = foll[f].next)
            if (foll[f].tok == w) return foll[f].cnt++;
        int32_t fid = static_cast<int32_t>(foll.size());
        foll.push_back({w, 1u, nd.fhead});
        nd.fhead = fid;
        ++nd.U;
        return 0;
    }
    struct Layer { uint32_t node, count; };
    CacheScore query_only(double p, double gate, const uint32_t* doc, uint32_t pos,
                          uint32_t w, uint32_t max_depth, std::vector<Layer>& path) const {
        path.clear();
        path.push_back({0, 0});
        double keep = 1.0;
        for (uint32_t d = 1, lim = std::min(pos, max_depth); d <= lim; ++d) {
            uint32_t nxt = trie_edge.get(make_key(path.back().node, doc[pos - d]));
            if (!nxt) break;
            const auto& nd = nodes[nxt - 1];
            const auto mix = CacheMix::suffix(gate, d, max_depth, nd.Z, nd.U);
            uint32_t count = foll_count(nxt, w);
            path.push_back({nxt, count});
            p = mix.apply(p, count);
            keep *= mix.keep;
        }
        return {p, keep};
    }
    inline uint32_t union_size(uint32_t a, uint32_t b, FlatMap<uint32_t, 64>& scratch) const {
        if (!a) return b ? nodes[b - 1].U : 0u;
        if (!b || a == b) return nodes[a - 1].U;
        if (nodes[a - 1].U > nodes[b - 1].U) std::swap(a, b);
        uint32_t u = nodes[b - 1].U;
        if (nodes[a - 1].U <= 4) {
            for (int32_t f = nodes[a - 1].fhead; f >= 0; f = foll[f].next)
                u += !foll_count(b, foll[f].tok);
        } else {
            scratch.clear();
            for (int32_t f = nodes[a - 1].fhead; f >= 0; f = foll[f].next)
                scratch.upsert(foll[f].tok) = 1;
            u += nodes[a - 1].U;
            for (int32_t f = nodes[b - 1].fhead; f >= 0; f = foll[f].next)
                u -= scratch.get(foll[f].tok);
        }
        return u;
    }
    // [4.3] Replay a split against the original prefix

    // The first piece uses the original path. Later pieces inject the source count
    // even when the edited suffix itself has no node in the original trie.
    inline double split_suffix(const std::vector<Layer>& path, const uint32_t* doc, uint32_t pos,
                               const uint32_t* seq, uint32_t j, uint32_t cw, uint32_t limit,
                               double p, double gate, const std::optional<PairRow>& first = {}) const {
        uint32_t x = seq[j];
        if (!j) {
            for (uint32_t d = 1; d < path.size(); ++d) {
                const auto& layer = path[d];
                const auto& nd = nodes[layer.node - 1];
                uint32_t c = x == doc[pos] ? 0 : foll_count(layer.node, x);
                uint32_t u = nd.U - (c && layer.count);
                p = CacheMix::suffix(gate, d, limit, nd.Z, u).apply(p, c + layer.count);
            }
            return p;
        }
        uint32_t cur = 0;
        for (uint32_t d = 1, end = std::min(pos + j, limit); d <= end; ++d) {
            uint32_t h = d <= j ? seq[j - d] : doc[pos - (d - j)];
            if (d == 1 || cur) cur = trie_edge.get(make_key(cur, h));
            if (d == 1 && first) {
                p = first->mix(gate, limit).apply(p, first->count);
                continue;
            }
            uint32_t add = d <= j ? cw : (d - j < path.size() ? path[d - j].count : 0u);
            if (!cur && !add) break;
            uint32_t c = cur ? foll_count(cur, x) : 0;
            double Z = (cur ? nodes[cur - 1].Z : 0) + double(add);
            uint32_t U = (cur ? nodes[cur - 1].U : 0) + (add && !c);
            p = CacheMix::suffix(gate, d, limit, Z, U).apply(p, c + double(add));
        }
        return p;
    }
    // The path and follower rows are valid only before this position updates the cache.
    inline double bridge(const std::vector<Layer>& path, uint32_t t, const uint32_t* seq,
                         uint32_t k, uint32_t w, uint32_t limit, double p, double gate,
                         FlatMap<uint32_t, 64>& scratch, const std::optional<PairRow>& first = {}) const {
        // The SAM bridge can change the gate even below the inserted layers.
        for (uint32_t d = 1; d <= t && d < path.size(); ++d) {
            const auto& nd = nodes[path[d].node - 1];
            p = CacheMix::suffix(gate, d, limit, nd.Z, nd.U).apply(p, path[d].count);
        }
        if (t >= path.size()) return p;
        uint32_t cur = path[t].node;
        Layer source = t + 1 < path.size() ? path[t + 1] : Layer{};
        const uint32_t shift = k - 1;
        for (uint32_t j = 1; j <= std::min(shift, limit - t); ++j) {
            if (cur || j == 1) cur = trie_edge.get(make_key(cur, seq[k - j]));
            if (t == 0 && j == 1 && first) {
                p = first->mix(gate, limit).apply(p, first->count);
                continue;
            }
            if (!cur && !source.node) return p;
            double Z = source.node ? nodes[source.node - 1].Z : 0;
            double count = source.count;
            if (cur) {
                Z += nodes[cur - 1].Z;
                count += foll_count(cur, w);
            }
            uint32_t U = union_size(cur, source.node, scratch);
            p = CacheMix::suffix(gate, t + j, limit, Z, U).apply(p, count);
        }
        // Shift old upper layers, discarding overflow and re-gating the new finite top.
        if (shift < limit - t) {
            for (uint32_t d = t + 1; d < path.size() && d <= limit - shift; ++d) {
                const auto& nd = nodes[path[d].node - 1];
                p = CacheMix::suffix(gate, d + shift, limit, nd.Z, nd.U).apply(p, path[d].count);
            }
        }
        return p;
    }
    // [4.4] Update the original path and mix full distributions

    // Each suffix visits a distinct node. Use its pre-update counts exactly once.
    template <bool Mix>
    inline double update_trie(const uint32_t* doc, uint32_t pos, uint32_t w,
                              uint32_t max_depth, double p = 0.0, double gate = 1.0) {
        uint32_t cur = 0;
        for (uint32_t d = 1, lim = std::min(pos, max_depth); d <= lim; ++d) {
            uint32_t& slot = trie_edge.upsert(make_key(cur, doc[pos - d]));
            if (!slot) {
                slot = static_cast<uint32_t>(nodes.size()) + 1;
                int32_t fid = static_cast<int32_t>(foll.size());
                foll.push_back({w, 1u, -1});
                nodes.push_back({1u, 1u, fid});
                break;
            }
            cur = slot;
            auto& nd = nodes[cur - 1];
            const uint32_t U = nd.U, Z = nd.Z;
            const uint32_t count = update_node(nd, w);
            if constexpr (Mix) p = CacheMix::suffix(gate, d, max_depth, Z, U).apply(p, count);
        }
        return p;
    }
    inline void update_only(const uint32_t* doc, uint32_t pos, uint32_t w, uint32_t max_depth) {
        ++uni_idx.upsert(w);
        update_trie<false>(doc, pos, w, max_depth);
    }
    inline double mix_and_update(Prediction global, const uint32_t* doc, uint32_t pos,
                                 uint32_t w, uint32_t max_depth) {
        const auto root = CacheMix::unigram(global.backoff, pos, uni_distinct());
        const uint32_t count = uni_idx.upsert(w)++;
        const double r = root.apply(global.p, count);
        return update_trie<true>(doc, pos, w, max_depth, r, CacheMix::gate(global.backoff));
    }
    inline void mix_probs(double b, const uint32_t* hist, uint32_t pos, uint32_t max_depth,
                          uint32_t V_, double* out) {
        if (pos == 0) return;
        const auto root = CacheMix::unigram(b, pos, uni_distinct());
        for (uint32_t w = 0; w < V_; ++w) out[w] *= root.keep;
        for (uint32_t i : uni_idx.used)
            out[uni_idx.skey[i]] += root.direct(uni_idx.sval[i]);
        if (max_depth == 0) return;
        const double gate = CacheMix::gate(b);
        uint32_t lim = std::min(pos, max_depth), cur = 0;
        matched.clear();
        for (uint32_t d = 1; d <= lim; ++d) {
            uint32_t nxt = trie_edge.get(make_key(cur, hist[pos - d]));
            if (!nxt) break;
            matched.push_back(nxt);
            cur = nxt;
        }
        if (matched.empty()) return;
        std::vector<double> w_node(matched.size());
        double prod = 1.0;
        for (size_t j = matched.size(); j-- > 0;) {
            const auto& nd = nodes[matched[j] - 1];
            const auto mix = CacheMix::suffix(gate, uint32_t(j + 1), max_depth, nd.Z, nd.U);
            w_node[j] = prod * mix.scale;
            prod *= mix.keep;
        }
        for (uint32_t w = 0; w < V_; ++w) out[w] *= prod;
        for (size_t j = 0; j < matched.size(); ++j) {
            double wj = w_node[j];
            for (int32_t f = nodes[matched[j] - 1].fhead; f >= 0; f = foll[f].next)
                out[foll[f].tok] += wj * CacheMix::mass(foll[f].cnt);
        }
    }
};

// ============================================================================
// [5] Model and training
// ============================================================================

// [5.1] Training pipeline and width-independent model interface

struct ModelBase {
    uint32_t V = 0;
    double m_prior = 1e5;
    double eps = 1e-4;
    double D_glob[3] = {0.5, 0.5, 0.5};
    int io_threads = 1;

    virtual ~ModelBase() = default;
    virtual bool save(const char* path) const = 0;
    virtual void unpack(int n_threads) = 0;
    virtual void prepare_top(int32_t q_order, int n_threads) = 0;
    virtual double score_tokens(const uint32_t* tokens, const uint32_t* lens, size_t n_docs,
                                int32_t order, double loo_threshold, bool use_cache,
                                int n_threads, double* out_bits, bool use_cls = false) const = 0;
    virtual int64_t sample(const uint32_t* prefix, size_t prefix_len, size_t max_tokens,
                           int32_t q_order, double temperature, int64_t eos_token, uint64_t seed,
                           bool use_cache, double* out_probs, uint32_t* out_tokens, bool use_cls = false) const = 0;
    virtual int score_delete_words(const uint32_t* tokens, const uint32_t* lens, size_t n_docs,
                                   const uint32_t* cand_w, const uint32_t* split_toks,
                                   const uint32_t* split_offs, size_t n_cands, int32_t q_order,
                                   double loo_threshold, bool use_cache, int n_threads,
                                   double* out_left, double* out_right, uint64_t* out_counts, bool use_cls = false) = 0;
};

// Flat input offsets exclude separators; training positions include the initial SEP and one per document.
struct Documents {
    const uint32_t *tokens, *lens;
    std::vector<size_t> offsets, nonempty;
    std::vector<uint32_t> leaf_from;
    std::atomic<size_t> next{0};

    Documents(const uint32_t* tokens, const uint32_t* lens, size_t n)
        : tokens(tokens), lens(lens), offsets(n + 1, 0) {
        for (size_t d = 0; d < n; ++d) offsets[d + 1] = offsets[d] + lens[d];
    }

    size_t size() const { return offsets.size() - 1; }
    size_t total() const { return offsets.back(); }
    size_t corpus_begin(size_t d) const { return offsets[d] + d + 1; }
    const uint32_t* operator[](size_t d) const { return tokens + offsets[d]; }
    bool own_corpus() const { return !leaf_from.empty(); }

    bool valid(uint32_t vocab, int threads) const {
        std::atomic<bool> ok{true};
        parallel_for(total(), threads, [&](size_t lo, size_t hi, int) {
            if (lo < hi && std::any_of(tokens + lo, tokens + hi, [&](uint32_t w) { return w >= vocab; }))
                ok.store(false, std::memory_order_relaxed);
        });
        return ok.load(std::memory_order_relaxed);
    }

    void schedule() {
        for (size_t d = 0; d < size(); ++d) if (lens[d]) nonempty.push_back(d);
        std::sort(nonempty.begin(), nonempty.end(), [&](size_t a, size_t b) { return lens[a] > lens[b]; });
    }

    // Each worker keeps its scratch space across batches.
    template <class Visit>
    void consume(size_t batch, Visit visit) {
        for (;;) {
            const size_t lo = next.fetch_add(batch, std::memory_order_relaxed);
            if (lo >= nonempty.size()) return;
            const size_t hi = std::min(lo + batch, nonempty.size());
            for (size_t i = lo; i < hi; ++i) visit(nonempty[i]);
        }
    }
};

template <typename IdxT>
struct AnyGramModel;

// Borrowed only during the training callback, before the suffix array is released.
template <class PosT, class StateT>
struct SuffixTreeView {
    const PosT* sa;
    const StateT *parent, *link;
    const PosT *occ, *buckets;
    size_t length, states, boundaries;
};

// One distinct x.h.y casts one vote for y in row (h, class(x)). Keep just enough
// positions to recover x after class induction. A first-symbol bucket has a single writer.
template <class IdxT>
struct ClassEvidence {
    static constexpr IdxT leaf = IdxT(1) << (8 * sizeof(IdxT) - 1);
    struct Witness { IdxT node, pos; };
    std::vector<std::vector<Witness>> blocks;
    const double cost;
    const uint32_t floor;

    // A row with T pooled types earns at most T/e nats. Keep the calibrated
    // selection budget independent of the number of occupied classes.
    explicit ClassEvidence(size_t length)
        : cost(std::log(32.0 * std::max<size_t>(1, length))),
          floor(uint32_t(std::exp(1.0) * cost) + 1) {}

    template <class PosT, class StateT>
    void collect(SuffixTreeView<PosT, StateT> tree, int nt) {
        std::vector<size_t> starts{0};
        const size_t batch = std::max<size_t>(1, tree.length / (8 * nt));
        for (size_t b = 1; b < tree.boundaries; ++b) {
            const size_t end = tree.buckets[b];
            if (end - starts.back() >= batch || end == tree.length) starts.push_back(end);
        }
        std::vector<uint8_t> seen(tree.states);
        blocks.resize(starts.size() - 1);
        parallel_dynamic(blocks.size(), 1, nt, [&](size_t lo, size_t hi) {
            for (size_t j = lo; j < hi; ++j) {
                auto& out = blocks[j];
                for (size_t i = starts[j]; i < starts[j + 1]; ++i) {
                    const IdxT u = IdxT(tree.parent[i]), pos = IdxT(tree.length - 1 - tree.sa[i]);
                    if (u && tree.occ[u] >= floor && tree.sa[i]) out.push_back({leaf | u, pos});
                    for (IdxT v = u; v && !seen[v]; v = IdxT(tree.link[v])) {
                        seen[v] = 1;
                        const IdxT parent = IdxT(tree.link[v]);
                        if (parent && tree.occ[parent] >= floor) out.push_back({v, pos});
                    }
                }
                out.shrink_to_fit();
            }
        });
    }
};

template <typename IdxT, typename PosT = IdxT, typename StateT = IdxT, class Observe = std::nullptr_t>
ModelBase* fit_impl(const Documents& docs, uint32_t vocab_size, int32_t order,
                    double m_prior, double eps, int n_threads, int verbose,
                    bool trainer_mode = false, bool* out_overflow = nullptr, Observe observe = nullptr) {
    using LinkT = std::make_signed_t<IdxT>;
    using EdgeT = std::conditional_t<sizeof(IdxT) == 4, uint32_t, U40>;
    if (order < 0 || vocab_size == 0 || vocab_size >= (1U << 23) || !(m_prior > 0.0) || !(eps > 0.0))
        return nullptr;
    n_threads = clamp_threads(n_threads);
    if (!docs.valid(vocab_size, n_threads)) return nullptr;
    const size_t N = docs.total(), n_docs = docs.size();
    auto* m = new AnyGramModel<IdxT>();
    m->V = vocab_size;
    m->m_prior = m_prior;
    m->eps = eps;
    m->io_threads = n_threads;

    if (N + n_docs == 0) {
        m->F.root_trans.assign(vocab_size + 1, 0);
        m->p1.assign(vocab_size, 1.0 / double(vocab_size));
        m->D_cont.assign(1, {0.5, 0.5, 0.5});
        m->prepare_products();
        m->p_emp.assign(vocab_size, 1.0 / double(vocab_size));
        m->classes.labels.assign(vocab_size, 0);
        m->compact_from(1, n_threads,
                        [](size_t) { return LinkT(-1); }, [](size_t) { return LinkT(0); },
                        [](size_t) { return IdxT(0); }, [](size_t) { return uint32_t(0); },
                        [](size_t) { return IdxT(0); }, [](size_t) { return 1.0; },
                        [](size_t) { return IdxT(0); });
        return m;
    }

    const uint32_t SEP = vocab_size;
    const size_t M = N + n_docs + 1;  // SEP doc_0 SEP ... doc_{D-1} SEP

    // 1. Reversed stream T^R (+1 shifted, 0 sentinel) -> parallel SA + Kasai LCP.
    double t_stage = now_sec();
    const bool use_t16 = (vocab_size < 65535);
    BigVec<uint16_t> T16;
    BigVec<uint32_t> T32;
    auto fill_rev = [&](auto& T) {
        using TokT = typename std::decay_t<decltype(T)>::value_type;
        T.assign(M + 8, 0);
        const TokT sep_s = static_cast<TokT>(SEP + 1);
        TokT* tp = T.data();
        parallel_for(n_docs, n_threads, [&](size_t lo, size_t hi, int) {
            for (size_t d = lo; d < hi; ++d) {
                size_t pos = (N - docs.offsets[d + 1]) + (n_docs - 1 - d);
                tp[pos++] = sep_s;
                const uint32_t* p = docs[d] + docs.lens[d];
                const uint32_t* beg = docs[d];
                while (p != beg) tp[pos++] = static_cast<TokT>(*--p + 1);
            }
        });
        tp[M - 1] = sep_s;
    };
    BigVec<PosT> sa, b_off, lcp;
    size_t rank_of_last = 0;
    if (use_t16) {
        fill_rev(T16);
        parallel_sa_lcp<PosT, uint16_t>(T16, M, SEP + 1, n_threads, sa, b_off, rank_of_last, lcp);
    } else {
        fill_rev(T32);
        parallel_sa_lcp<PosT, uint32_t>(T32, M, SEP + 1, n_threads, sa, b_off, rank_of_last, lcp);
    }
    log_stage(verbose, "Suffix array & LCP", t_stage);
    t_stage = now_sec();

    // 2. Parallel Suffix Tree ST(T^R) -> S_rep states (link, len, occ, cstar) + leaf_parent.
    constexpr uint64_t kMaxStates = (sizeof(StateT) == 4)
                                        ? (sizeof(IdxT) == 4 ? (1ULL << 31) : (uint64_t(UINT32_MAX) - 1))
                                        : (1ULL << 40);
    BigVec<StateT> st_link, leaf_parent;
    BigVec<PosT> st_len, st_occ;
    BigVec<uint32_t> st_cstar;
    size_t max_depth = build_suffix_tree<PosT, StateT, kMaxStates>(sa, b_off, lcp, n_threads, st_link,
                                                                   st_len, st_occ, st_cstar, leaf_parent);
    if (max_depth == SIZE_MAX) {
        if (out_overflow) *out_overflow = true;
        delete m;
        return nullptr;
    }
    const size_t S_rep = st_link.size();
    m->n_states = S_rep;
    log_stage(verbose, "Suffix tree", t_stage);
    t_stage = now_sec();

    // 3. Parallel BWT bucket sort (then release T) + Parallel Virtual-Tree Weiner Links.
    BigVec<PosT> bwt_off, bwt_pos;
    auto run_bwt = [&](auto& T) {
        const auto* tp = T.data();
        const PosT* sap = sa.data();
        parallel_bucket_sort(M, size_t(vocab_size) + 1, n_threads,
                             [&](size_t i) -> int64_t {
                                 size_t s = static_cast<size_t>(sap[i]);
                                 return s > 0 ? int64_t(tp[s - 1] - 1) : -1;
                             },
                             bwt_off, bwt_pos);
        std::decay_t<decltype(T)>().swap(T);
    };
    if (use_t16) run_bwt(T16);
    else run_bwt(T32);
    BigVec<EdgeT> st_ehd;
    if (!build_weiner_links<PosT, StateT, EdgeT, IdxT>(sa, b_off, rank_of_last, bwt_off, bwt_pos,
                                                       st_link, st_len, leaf_parent, vocab_size,
                                                       max_depth, n_threads, st_ehd,
                                                       m->F.edge_td, m->F.root_trans)) {
        if (out_overflow) *out_overflow = true;
        delete m;
        return nullptr;
    }
    log_stage(verbose, "Weiner links", t_stage);
    t_stage = now_sec();

    m->estimate_discounts(sa, leaf_parent, st_link, st_len, st_cstar, n_threads);
    const SuffixTreeView<PosT, StateT> tree{sa.data(), leaf_parent.data(), st_link.data(),
                                           st_occ.data(), b_off.data(), M, S_rep, b_off.size()};
    ClassEvidence<IdxT> evidence(M);
    evidence.collect(tree, n_threads);
    if constexpr (!std::is_null_pointer_v<Observe>) observe(static_cast<const AnyGramModel<IdxT>*>(m), tree, n_threads);
    // Release SA and leaf_parent immediately before allocating corpus/FlatNodes.
    BigVec<PosT>().swap(sa);
    BigVec<StateT>().swap(leaf_parent);

    // Store raw stream SEP doc_0 SEP ... doc_{D-1} SEP in parallel for O(1) unique-suffix continuation.
    m->corpus_len = M;
    auto fill_corpus = [&](auto* dst) {
        dst[0] = SEP;
        parallel_for(n_docs, n_threads, [&](size_t lo, size_t hi, int) {
            for (size_t d = lo; d < hi; ++d) {
                size_t pos = docs.corpus_begin(d);
                const uint32_t* p = docs[d];
                for (uint32_t i = 0; i < docs.lens[d]; ++i) dst[pos + i] = p[i];
                dst[pos + docs.lens[d]] = SEP;
            }
        });
    };
    if (vocab_size < 65535) {
        m->corpus16.resize(M);
        fill_corpus(m->corpus16.storage.data());
    } else {
        m->corpus32.resize(M);
        fill_corpus(m->corpus32.storage.data());
    }

    // Unigram levels: empirical (doc-initial / order-1) and KN continuation unigram p1.
    m->p_emp.assign(vocab_size, 0.0);
    m->p1.assign(vocab_size, 0.0);
    double tot_c1 = 0.0;
    for (uint32_t w = 0; w < vocab_size; ++w) {
        IdxT vw = m->F.root_trans[w];
        if (!vw) continue;
        double cs;
        if (static_cast<size_t>(vw) < S_rep) {
            m->p_emp.mut(w) = double(static_cast<uint64_t>(st_occ[vw]));
            cs = (static_cast<uint64_t>(st_len[vw]) == 1) ? double(st_cstar[vw]) : 1.0;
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

    // Fused single pass: per-state continuation sums tot_cs[v] and gamma_cont[v] on S_rep.
    // In trainer_mode (compact=False), write FlatNodes directly without allocating tot/gamma arrays.
    FlatNode<IdxT>* fn = nullptr;
    BigVec<PosT> st_tot;
    BigVec<double> st_gam;
    if (trainer_mode) {
        m->flat_nodes.resize(S_rep + 1);
        fn = m->flat_nodes.storage.data();
        fn[0] = FlatNode<IdxT>{static_cast<IdxT>(static_cast<uint64_t>(st_ehd[0])), LinkT(-1), 0,
                               static_cast<IdxT>(static_cast<uint64_t>(st_occ[0])), 0, st_cstar[0], 1.0};
        fn[S_rep] = FlatNode<IdxT>{static_cast<IdxT>(static_cast<uint64_t>(st_ehd[S_rep])), LinkT(-1),
                                   0, 0, 0, 0, 1.0};
    } else {
        st_tot.assign(S_rep, 0);
        st_gam.assign(S_rep, 1.0);
    }
    parallel_for(S_rep - 1, n_threads, [&](size_t lo, size_t hi, int) {
        for (size_t idx = lo; idx < hi; ++idx) {
            size_t v = idx + 1;
            uint64_t L_v = static_cast<uint64_t>(st_len[v]);
            size_t eb = static_cast<size_t>(st_ehd[v]), ee = static_cast<size_t>(st_ehd[v + 1]);
            uint64_t tot = 0;
            DiscountBuckets buckets;
            for (size_t e = eb; e < ee; ++e) {
                uint64_t td = m->F.edge_td[e];
                if (SAM<IdxT>::tok_of(td) == SEP) continue;
                size_t dst = static_cast<size_t>(SAM<IdxT>::dst_of(td));
                uint64_t cs = dst < S_rep
                                  ? ((static_cast<uint64_t>(st_len[dst]) == L_v + 1) ? st_cstar[dst] : 1ULL)
                                  : ((dst - S_rep == L_v) ? 0ULL : 1ULL);
                tot += cs;
                buckets.add(cs);
            }
            const double gam = tot ? buckets.sum(m->discounts_at(size_t(L_v) + 1)) / double(tot) : 1.0;
            if (trainer_mode) {
                fn[v] = FlatNode<IdxT>{static_cast<IdxT>(eb),
                                       static_cast<LinkT>(static_cast<uint64_t>(st_link[v])),
                                       static_cast<LinkT>(L_v),
                                       static_cast<IdxT>(static_cast<uint64_t>(st_occ[v])),
                                       static_cast<IdxT>(tot), st_cstar[v], gam};
            } else {
                st_tot[v] = static_cast<PosT>(tot);
                st_gam[v] = gam;
            }
        }
    });
    log_stage(verbose, "Discounts & backoff", t_stage);
    t_stage = now_sec();
    if (trainer_mode) {
        log_stage(verbose, "Trainer view", t_stage);
    } else {
        m->compact_from(
            S_rep, n_threads,
            [&](size_t v) -> LinkT { return v == 0 ? LinkT(-1) : static_cast<LinkT>(static_cast<uint64_t>(st_link[v])); },
            [&](size_t v) -> LinkT { return static_cast<LinkT>(static_cast<uint64_t>(st_len[v])); },
            [&](size_t v) -> IdxT { return static_cast<IdxT>(static_cast<uint64_t>(st_occ[v])); },
            [&](size_t v) -> uint32_t { return st_cstar[v]; },
            [&](size_t v) -> IdxT { return static_cast<IdxT>(static_cast<uint64_t>(st_tot[v])); },
            [&](size_t v) -> double { return st_gam[v]; },
            [&](size_t v) -> IdxT { return static_cast<IdxT>(static_cast<uint64_t>(st_ehd[v])); });
        log_stage(verbose, "Compact index", t_stage);
    }
    t_stage = now_sec();
    BigVec<PosT>().swap(st_occ); BigVec<PosT>().swap(st_len); BigVec<PosT>().swap(st_tot);
    BigVec<StateT>().swap(st_link); BigVec<EdgeT>().swap(st_ehd);
    BigVec<uint32_t>().swap(st_cstar); BigVec<double>().swap(st_gam);
    if (!m->build_classes(evidence, n_threads)) {
        if (out_overflow) *out_overflow = true;
        delete m;
        return nullptr;
    }
    log_stage(verbose, "Class index", t_stage);
    return m;
}

// [5.2] Model state and the two physical views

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
    mutable uint64_t loo_active_vocab = 0;
    mutable std::vector<uint32_t> loo_root_cs;
    mutable std::atomic<bool> doc_starts_ready{false};
    mutable std::vector<size_t> doc_starts;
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
#if defined(__GNUC__) || defined(__clang__)
            if constexpr (!Compact) __builtin_prefetch(nodes + v, 0, 1);
#else
            (void)v;
#endif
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
        inline uint64_t edge_slot(IdxT v, uint32_t w) const {
            uint64_t lo = eoff(v), hi = eoff(v + 1);
            if (hi - lo <= 8) {
                for (; lo < hi; ++lo)
                    if (etok(lo) == w) return lo;
                return UINT64_MAX;
            }
            while (lo < hi) {
                uint64_t mid = (lo + hi) >> 1;
                uint32_t t = etok(mid);
                if (t < w) lo = mid + 1;
                else if (t > w) hi = mid;
                else return mid;
            }
            return UINT64_MAX;
        }
        inline IdxT trans(IdxT v, uint32_t w, uint64_t* slot = nullptr) const {
            if (v == 0) return root(w);
            const uint64_t e = edge_slot(v, w);
            if (slot) *slot = e;
            return e == UINT64_MAX ? 0 : edst(e);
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

    // [5.3] Discount estimation across orders

    template <typename PosT, typename StateT>
    void estimate_discounts(
        const BigVec<PosT>& sa, const BigVec<StateT>& leaf_parent, const BigVec<StateT>& st_link,
        const BigVec<PosT>& st_len, const BigVec<uint32_t>& st_cstar, int n_threads) {
        const size_t S_rep = st_len.size(), M = sa.size();
        const int nt = worker_count(M, n_threads);
        std::vector<size_t> maxima(nt, 1);
        parallel_for(S_rep - 1, nt, [&](size_t lo, size_t hi, int t) {
            size_t longest = 1;
            for (size_t v = lo + 1; v <= hi; ++v) {
                uint32_t c = st_cstar[v];
                if (c >= 2 && c <= 4) longest = std::max(longest, static_cast<size_t>(st_len[v]));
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
                    size_t len = static_cast<size_t>(st_len[v]);
                    uint32_t c = st_cstar[v];
                    size_t a = std::max<size_t>(2, static_cast<size_t>(st_len[static_cast<size_t>(st_link[v])]) + 1);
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
                    size_t a = std::max<size_t>(2, static_cast<size_t>(st_len[static_cast<size_t>(leaf_parent[i])]) + 1);
                    size_t b = std::min(last, M - static_cast<size_t>(sa[i]));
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

    // [5.4] Conversion between mapped and flat layouts

    template <typename LinkFn, typename LenFn, typename OccFn, typename CsFn,
              typename TotFn, typename GamFn, typename HeadFn>
    void compact_from(size_t S, int n_threads, LinkFn link_at, LenFn len_at, OccFn occ_at,
                      CsFn cs_at, TotFn tot_at, GamFn gam_at, HeadFn head_at) {
        n_states = S;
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
        build_slim32(S, link_at, F.link, link32, 1, n_threads);
        len_c.build(S, len_at, n_threads);
        build_slim32(F.root_trans.size(), [&](size_t i) { return F.root_trans[i]; }, F.root_trans,
                     root32, 0, n_threads);
        occ_c.build(S, occ_at, n_threads);
        cstar_c.build(S, cs_at, n_threads);
        tot_cs_c.build(S, tot_at, n_threads);
        csr.build(S, head_at, n_threads);
        flat_nodes.release();
        pack_edges6<IdxT>(F.edge_td, edge6, V, n_states + corpus_len);
    }

    void compact(int n_threads) {
        const FlatNode<IdxT>* fn = flat_nodes.active_ptr();
        if (!fn) return;
        compact_from(n_states, n_threads,
                     [&](size_t v) -> LinkT { return fn[v].link; },
                     [&](size_t v) -> LinkT { return fn[v].len; },
                     [&](size_t v) -> IdxT { return fn[v].occ; },
                     [&](size_t v) -> uint32_t { return fn[v].cstar; },
                     [&](size_t v) -> IdxT { return fn[v].tot_cs; },
                     [&](size_t v) -> double { return fn[v].gamma; },
                     [&](size_t v) -> IdxT { return fn[v].edge_begin; });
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
        classes.own();
        mmap.close();
    }

    // [5.5] Raw-count weights for a finite top order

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
                        DiscountBuckets buckets;
                        for (uint64_t e = vw.eoff(v), end = vw.non_sep_end(v); e < end; ++e)
                            buckets.add(vw.occ_any(vw.edst(e)));
                        tv[pos] = buckets.sum(D_top) / double(C);
                    }
                    ++pos;
                }
            }
        });
    }

    // [5.6] Model serialization and mapping

    bool save(const char* path) const override {
        char hdr[HEADER_BYTES];
        char* p = hdr;
        auto put = [&](const void* src, size_t n) { std::memcpy(p, src, n); p += n; };
        const uint32_t flags = sizeof(IdxT) == 8 ? 1U : 0U, reserved = 0;
        put(MAGIC, 8);
        put(&V, sizeof(V));
        put(&classes.groups, sizeof(classes.groups));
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
            1, 0, 0, 0  // Local class directory (edge ranges, root hints and member counts).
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
            as_blob(p_emp), as_blob(p1), as_blob(D_cont),
            as_blob(classes.labels), as_blob(classes.bottom.small), as_blob(classes.bottom.large),
            as_blob(classes.ids), as_blob(classes.states), as_blob(classes.rows),
            as_blob(classes.slots.small), as_blob(classes.slots.large), as_blob(classes.pool),
            as_blob(classes.ranges), as_blob(classes.hints),
            {K, reinterpret_cast<const char*>(classes.members.data()), K * sizeof(uint32_t)}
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
        if (std::memcmp(cur, MAGIC, 8)) return false;
        cur += 8;
        take(&V, sizeof(V));
        take(&classes.groups, sizeof(classes.groups));
        if (!classes.groups || classes.groups > K) return false;
        take(&m_prior, sizeof(m_prior));
        take(&eps, sizeof(eps));
        take(D_glob, sizeof(D_glob));
        uint32_t flags, reserved;
        take(&flags, sizeof(flags));
        take(&reserved, sizeof(reserved));
        if (flags != (sizeof(IdxT) == 8 ? 1U : 0U) || reserved || V == 0 || V >= (1U << 23) ||
            !(m_prior > 0) || !std::isfinite(m_prior) || !(eps > 0) || !std::isfinite(eps)) return false;
        Vec<uint8_t> layout;
        if (!layout.map(cur, end) || layout.size() != 8 || end - cur < 8) return false;
        const uint8_t* lay = layout.data();
        if (lay[4] != 1 || lay[5] || lay[6] || lay[7]) return false;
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
            !csr.heavy_blk.map(cur, end) || csr.heavy_blk.size() != (csr.blk_off.size() + 63) / 64 ||
            !csr.heavy_off.map(cur, end))
            return false;
        size_t n_heavy = 0;
        for (size_t i = 0; i < csr.heavy_blk.size(); ++i) n_heavy += popcnt64(csr.heavy_blk[i]);
        if (csr.heavy_off.size() != n_heavy * 257) return false;
        if (lay[2] == 6) {
            if (!edge6.map(cur, end) || edge6.size() % 6 != 0) return false;
        } else if (lay[2] != 8 || !F.edge_td.map(cur, end)) {
            return false;
        }
        if (csr.offset(S) != (lay[2] == 6 ? edge6.size() / 6 : F.edge_td.size())) return false;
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
        if (corpus_len > (1ULL << 40) || S > (1ULL << 40)) return false;
        const View<true> vw(*this);
        for (size_t w = 0; w <= V; ++w) if (vw.root(w) >= S + corpus_len) return false;
        if (!p_emp.map(cur, end) || p_emp.size() != V || !p1.map(cur, end) || p1.size() != V ||
            !D_cont.map(cur, end) || D_cont.empty())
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
        return classes.load(vw, cur, end, io_threads);
    }

    // [5.7] Class induction. Each distinct bigram has unit weight, as in a KN continuation.
    // Move a word to maximize I(class(left); right) with the right vocabulary intact.
    static constexpr unsigned K = 64;
    using Evidence = ClassEvidence<IdxT>;

    struct ClassTotals { IdxT total, support; };
    struct Votes {
        uint64_t total, support;
        uint32_t count;

        // Each distinct follower consumes one vote for discovery. Only repeated votes
        // transfer mass from the word model to the half-discounted class row.
        Affine posterior() const {
            if (total == support) return {};
            const double evidence = double(total - support);
            const double mass = CacheMix::mass(count) * (evidence / (total - CacheMix::discount * support));
            return {mass / total, double(support) / total};
        }
    };

    template <bool Compact, class Emit>
    static void successors(const View<Compact>& vw, IdxT v, Emit emit) {
        if (!v) return;
        if (v >= vw.S_rep) {
            const size_t pos = size_t(v) - vw.S_rep + 1;
            if (pos < vw.m.corpus_len && vw.corpus_at(pos) < vw.m.V) emit(vw.corpus_at(pos));
            return;
        }
        for (size_t e = vw.eoff(v), end = vw.non_sep_end(v); e < end; ++e) emit(vw.etok(e));
    }

    template <bool Compact>
    static unsigned partition(const View<Compact>& vw, Vec<uint8_t>& labels) {
        const uint32_t V = vw.m.V;
        labels.assign(V, 0);
        std::vector<uint32_t> words, degree(V);
        for (uint32_t w = 0; w < V; ++w) {
            const IdxT v = vw.root(w);
            if (v && v < vw.S_rep) degree[w] = vw.deg_non_sep(v);
            else successors(vw, v, [&](uint32_t) { ++degree[w]; });
            if (degree[w]) words.push_back(w);
        }
        if (words.empty()) return 1;
        std::sort(words.begin(), words.end(), [&](auto a, auto b) {
            return degree[a] != degree[b] ? degree[a] > degree[b] : a < b;
        });
        const unsigned cap = std::min(K, unsigned(words.size()));
        auto phi = [](uint64_t n) { return n ? double(n) * std::log(double(n)) : 0.; };
        std::vector<double> gain(words.size() + 1);
        for (size_t i = 0; i < gain.size(); ++i) gain[i] = phi(i + 1) - phi(i);
        struct alignas(64) Follower { double add[K]; uint32_t count[K]; };
        // For sparse token IDs do not allocate 64 counters per unused ID.
        std::vector<uint32_t> dense;
        size_t size = V;
        if (V > vw.m.corpus_len) {
            dense.resize(V);
            size = 0;
            for (size_t w = 0; w < V; ++w) if (vw.root(w)) dense[w] = uint32_t(size++);
        }
        std::vector<Follower> rows(size);
        auto follower = [&](uint32_t y) -> Follower& { return rows[dense.empty() ? y : dense[y]]; };
        std::array<uint64_t, K> totals{};
        for (unsigned pass = 0; pass < 2; ++pass) {
            for (unsigned i = 0; i < words.size(); ++i) {
                const uint32_t w = words[i], old = labels[w];
                const IdxT v = vw.root(w);
                unsigned best = i;
                if (pass || i >= cap) {
                    std::array<double, K> delta{};
                    double stay = 0.;
#if defined(__GNUC__) || defined(__clang__)
                    size_t next = 8;
                    const size_t start = degree[w] > next ? vw.eoff(v) : 0;
#endif
                    successors(vw, v, [&](uint32_t y) {
#if defined(__GNUC__) || defined(__clang__)
                        if (next < degree[w]) {
                            const auto& future = follower(vw.etok(start + next++));
                            for (unsigned g = 0; g < K; g += 8) __builtin_prefetch(future.add + g);
                            if (pass) __builtin_prefetch(&future.count[old]);
                        }
#endif
                        const auto& row = follower(y);
                        if (pass) stay += gain[row.count[old] - 1];
                        for (unsigned g = 0; g < K; ++g) delta[g] += row.add[g];
                    });
                    // In the second pass evaluate the old class with w removed.
                    if (pass) delta[old] = stay;
                    for (unsigned g = 0; g < cap; ++g) {
                        const auto n = totals[g] - (pass && g == old ? degree[w] : 0);
                        delta[g] -= phi(n + degree[w]) - phi(n);
                    }
                    best = unsigned(std::max_element(delta.begin(), delta.begin() + cap) - delta.begin());
                }
                if (pass && best == old) continue;
                if (pass) totals[old] -= degree[w];
                totals[best] += degree[w];
                labels.mut(w) = uint8_t(best);
                successors(vw, v, [&](uint32_t y) {
                    auto& row = follower(y);
                    if (pass) row.add[old] = gain[--row.count[old]];
                    row.add[best] = gain[++row.count[best]];
                });
            }
        }
        std::array<uint8_t, K> used{};
        for (auto g : labels.storage) used[g] = 1;
        unsigned groups = 0;
        for (auto& id : used) if (id) id = uint8_t(groups++);
        for (auto& g : labels.storage) g = used[g];
        return groups;
    }

    // [5.8] Class columns. Only the active states and the exceptional values need rank indexes.
    template <class T>
    struct ByteTable {
        Vec<uint8_t> small;
        Vec<T> large;
        RankBits escaped;

        T operator[](size_t i) const { return small[i] == 255 ? large[escaped.rank(i)] : small[i]; }
        void index(int nt) {
            escaped.build(small.size(), [&](size_t i) { return small[i] == 255; }, nt);
        }
        void pack(const std::vector<T>& values, int nt) {
            small.resize(values.size());
            parallel_for(values.size(), nt, [&](size_t lo, size_t hi, int) {
                for (size_t i = lo; i < hi; ++i) small.mut(i) = uint8_t(std::min<T>(255, values[i]));
            });
            index(nt);
            large.resize(escaped.count());
            parallel_for(escaped.bits.size(), nt, [&](size_t lo, size_t hi, int) {
                for (size_t w = lo; w < hi; ++w) {
                    size_t p = escaped.word_pos(w);
                    for (auto b = escaped.bits[w]; b; b &= b - 1) large.mut(p++) = values[w * 64 + ctz64(b)];
                }
            });
        }
        bool map(const char*& cur, const char* end, int nt) {
            if (!small.map(cur, end) || !large.map(cur, end)) return false;
            index(nt);
            return large.size() == escaped.count();
        }
        void own() { small.own(); large.own(); }
    };

    struct ClassIndex {
        static constexpr IdxT multi = IdxT(1) << (sizeof(IdxT) * 8 - 1);
        static constexpr IdxT wide = multi >> 1;
        struct State { uint64_t mask; IdxT first, bias; };
        static_assert(sizeof(State) == 8 + 2 * sizeof(IdxT));
        Vec<uint8_t> labels;
        ByteTable<uint32_t> bottom;
        Vec<IdxT> ids;
        Vec<State> states;
        Vec<ClassTotals> rows;
        ByteTable<IdxT> slots;
        Vec<uint32_t> pool;

        // These compact projections keep opening the class index local: inspecting
        // even a single word edge per selected state faults in widely scattered pages.
        struct Range { IdxT begin, end; };
        struct Hint { IdxT index, total; double gamma; };
        static_assert(sizeof(Hint) == 8 + 2 * sizeof(IdxT));
        Vec<Range> ranges;
        Vec<Hint> hints;
        std::array<uint32_t, K> members{};
        uint32_t groups = 1;
        std::array<ClassTotals, K> roots{};
        std::vector<Affine> root_mix;

        // Only occupied 256-state pages need a second-level bitmap.
        struct Active {
            RankBits pages, states;
            size_t local(size_t v) const { return 256 * pages.rank(v >> 8) + (v & 255); }
            bool contains(size_t v) const { return pages.contains(v >> 8) && states.contains(local(v)); }
            size_t rank(size_t v) const { return states.rank(local(v)); }
        } active;

        void index_states(size_t n) {
            auto& pages = active.pages;
            auto& bits = active.states;
            pages.bits.assign((n + 16383) / 16384, 0);
            for (size_t i = 0; i < ids.size(); ++i) pages.bits.mut(ids[i] >> 14) |= 1ULL << ((ids[i] >> 8) & 63);
            pages.index();
            bits.bits.assign(pages.count() * 4, 0);
            for (size_t i = 0; i < ids.size(); ++i) {
                const size_t v = active.local(ids[i]);
                bits.bits.mut(v >> 6) |= 1ULL << (v & 63);
            }
            bits.index();
        }
        bool enabled() const { return groups > 1 && groups < labels.size(); }
        static size_t offset(uint64_t mask, uint64_t bit) { return popcnt64(mask & (bit - 1)); }
        const ClassTotals& row(const State& s, uint64_t bit) const {
            return rows[s.first + offset(s.mask, bit)];
        }
        uint32_t count(size_t id, unsigned g, size_t edge) const {
            const auto span = ranges[id];
            if (edge < span.begin || edge >= span.end) return 0;
            const IdxT code = slots[IdxT(states[id].bias + edge)];
            if (!code) return 0;
            if (!(code & multi)) return (code - 1) % K == g ? uint32_t(1 + (code - 1) / K) : 0;
            const auto* block = pool.data() + (code & (wide - 1));
            const uint64_t mask = block[0] | (uint64_t(block[1]) << 32), bit = 1ULL << g;
            if (!(mask & bit)) return 0;
            const size_t j = offset(mask, bit);
            return code & wide ? block[2 + j] : (block[2 + j / 4] >> (8 * (j % 4))) & 255;
        }

        void prepare_roots(size_t V, int nt) {
            root_mix.resize(groups * 256);
            parallel_for(groups, nt, [&](size_t lo, size_t hi, int) {
                for (size_t g = lo; g < hi; ++g) {
                    auto& r = roots[g];
                    for (size_t w = 0; w < V; ++w) {
                        const auto c = bottom[g * V + w];
                        r.total += c;
                        r.support += c != 0;
                    }
                    for (unsigned c = 0; c < 256; ++c)
                        root_mix[256 * g + c] = Votes{r.total, r.support, c}.posterior();
                }
            });
        }

        template <bool Compact>
        void directory(const View<Compact>& vw) {
            const size_t V = vw.m.V;
            ranges.resize(ids.size());
            for (size_t j = 0; j < ids.size(); ++j) {
                const auto v = ids[j];
                ranges.mut(j) = {IdxT(vw.eoff(v)), IdxT(vw.non_sep_end(v))};
            }
            hints.resize(V);
            for (size_t w = 0; w < V; ++w) {
                const auto v = vw.root(w);
                auto& hint = hints.mut(w);
                hint = {IdxT(-1), 0, 1.};
                if (!v) continue;
                if (v < vw.S_rep) {
                    if (active.contains(v)) hint.index = IdxT(active.rank(v));
                    hint.total = vw.tot_cs(v);
                    if (hint.total) hint.gamma = vw.gamma(v, hint.total, vw.m.discounts_at(2));
                    members[labels[w]] += vw.eff_count(v) > 0;
                } else if (v - vw.S_rep + 1 < vw.m.corpus_len) {
                    members[labels[w]] += vw.corpus_at(v - vw.S_rep + 1) < V;
                }
            }
        }

        // A contiguous run of states consumes contiguous slices of all three
        // arrays. One rank lookup starts its overflow stream; adjacent runs must
        // meet exactly in the multi-class count pool, even across empty runs.
        bool valid_columns(uint32_t V, int nt) const {
            struct Slice { size_t first = 0, end = 0; bool valid = false; };
            constexpr size_t batch = 32;
            std::vector<Slice> slices((states.size() + batch - 1) / batch);
            nt = worker_count(1 + slots.small.size() / 65536, nt);
            parallel_dynamic(slices.size(), 1, nt, [&](size_t lo, size_t hi) {
                for (size_t b = lo; b < hi; ++b) {
                    const size_t begin = b * batch, end = std::min(begin + batch, states.size());
                    auto& slice = slices[b];
                    size_t e = IdxT(states[begin].bias + ranges[begin].begin);
                    size_t spill = slots.escaped.rank(e);
                    for (size_t j = begin; j < end; ++j) {
                        const size_t last = e + (ranges[j].end - ranges[j].begin);
                        const auto allowed = states[j].mask;
                        for (; e < last; ++e) {
                            const auto byte = slots.small[e];
                            if (!byte) continue;
                            const IdxT code = byte == 255 ? slots.large[spill++] : byte;
                            if (!(code & multi)) {
                                if (!(allowed & (1ULL << ((code - 1) % K))) || (code - 1) / K >= V) return;
                                continue;
                            }
                            const size_t p = code & (wide - 1);
                            if (p + 2 > pool.size() || (slice.end && p != slice.end)) return;
                            if (!slice.end) slice.first = p;
                            const uint64_t mask = pool[p] | (uint64_t(pool[p + 1]) << 32);
                            const auto n = popcnt64(mask);
                            if ((mask & ~allowed) || n < 2) return;
                            slice.end = p + 2 + ((code & wide) ? n : (n + 3) / 4);
                        }
                    }
                    slice.valid = true;
                }
            });
            size_t next = 0;
            for (const auto& slice : slices) {
                if (!slice.valid) return false;
                if (!slice.end) continue;
                if (slice.first != next) return false;
                next = slice.end;
            }
            return next == pool.size();
        }

        bool load(const View<true>& vw, const char* cur, const char* end, int nt) {
            const uint32_t V = vw.m.V;
            Vec<uint32_t> counts;
            if (!labels.map(cur, end) || labels.size() != V || groups > V ||
                !bottom.map(cur, end, nt) || bottom.small.size() != (enabled() ? size_t(groups) * V : 0) ||
                !ids.map(cur, end) || !states.map(cur, end) || states.size() != ids.size() ||
                !rows.map(cur, end) || !slots.map(cur, end, nt) || !pool.map(cur, end) ||
                !ranges.map(cur, end) || ranges.size() != ids.size() ||
                !hints.map(cur, end) || hints.size() != (enabled() ? V : 0) ||
                !counts.map(cur, end) || counts.size() != K || cur != end) return false;
            std::copy_n(counts.data(), K, members.begin());
            uint64_t used = 0;
            for (size_t w = 0; w < V; ++w) {
                if (labels[w] >= groups) return false;
                used |= 1ULL << labels[w];
            }
            if (popcnt64(used) != groups || (!enabled() && !ids.empty())) return false;
            for (size_t j = 0; j < ids.size(); ++j)
                if (!ids[j] || ids[j] >= vw.S_rep || (j && ids[j] <= ids[j - 1])) return false;
            index_states(vw.S_rep);
            const auto edge_count = vw.eoff(vw.S_rep);
            size_t nrows = 0, edges = 0;
            for (size_t j = 0; j < ids.size(); ++j) {
                const auto range = ranges[j];
                const auto& s = states[j];
                if (range.begin >= range.end || range.end > edge_count || range.end - range.begin > V ||
                    (j && range.begin < ranges[j - 1].end) || !s.mask || (s.mask & ~used) ||
                    s.first != nrows || IdxT(s.bias + range.begin) != edges) return false;
                nrows += popcnt64(s.mask);
                if (nrows > rows.size()) return false;
                for (size_t i = s.first; i < nrows; ++i) {
                    if (!rows[i].support || rows[i].support > V || rows[i].total <= rows[i].support) return false;
                }
                edges += range.end - range.begin;
            }
            if (nrows != rows.size() || edges != slots.small.size() || !valid_columns(V, nt)) return false;
            if (enabled()) {
                for (size_t w = 0; w < V; ++w) {
                    const auto& hint = hints[w];
                    if ((hint.index != IdxT(-1) && (hint.index >= ids.size() || ids[hint.index] != vw.root(w))) ||
                        !(hint.gamma >= 0. && hint.gamma <= 1.)) return false;
                }
                for (auto n : members) if (n > V) return false;
                prepare_roots(V, nt);
            }
            return true;
        }

        void own() {
            labels.own(); bottom.own(); ids.own(); states.own(); rows.own(); slots.own(); pool.own();
            ranges.own(); hints.own();
        }
    } classes;

    // For h fixed, a ticket (g,y) represents one distinct type x.h.y with class(x)=g.
    // The pooled prior excludes the held-out type. Ignore y if it has no remaining vote.
    static constexpr unsigned class_shift = 23;
    static constexpr uint32_t token_mask = (1u << class_shift) - 1;
    struct ClassWork {
        std::vector<uint32_t> pooled;
        struct Cell { uint32_t y, g, count; };
        std::vector<Cell> cells;
        std::vector<ClassTotals> rows;

        uint64_t select(uint32_t* first, uint32_t* end, double cost) {
            std::sort(first, end);
            while (end != first && end[-1] == UINT32_MAX) --end;
            cells.clear(); rows.clear();
            for (auto p = first; p < end; ++p) ++pooled[*p & token_mask];
            uint64_t mask = 0;
            for (auto p = first; p < end;) {
                const size_t start = cells.size();
                const auto* begin = p;
                const auto g = *p >> class_shift;
                do {
                    const auto key = *p;
                    const auto* from = p++;
                    while (p < end && *p == key) ++p;
                    cells.push_back({key & token_mask, g, uint32_t(p - from)});
                } while (p < end && *p >> class_shift == g);
                const IdxT z = IdxT(p - begin), u = IdxT(cells.size() - start);
                double gain = 0.;
                if (z > u) {
                    const double n = double(z - 1), keep = u / n;
                    const double scale = (1. - keep) * (end - first - 1) / (n - .5 * u);
                    for (size_t j = start; j < cells.size(); ++j) {
                        const auto c = cells[j].count, r = pooled[cells[j].y];
                        if (c == 1) {
                            if (r > 1) gain += std::log((u - 1) / n);
                        } else if (n > u) gain += c * std::log(keep + scale * (c - 1.5) / (r - 1));
                    }
                }
                if (gain <= cost) cells.resize(start);
                else {
                    mask |= 1ULL << g;
                    rows.push_back({z, u});
                }
            }
            for (auto p = first; p < end; ++p) pooled[*p & token_mask] = 0;
            return mask;
        }
    };

    template <bool Compact>
    bool collect_class_rows(const View<Compact>& vw, Evidence& evidence, int nt) {
        RankBits candidates;
        candidates.build(n_states, [&](size_t v) { return v && vw.tot_cs(v) >= evidence.floor; }, nt);
        const size_t nr = candidates.count();
        std::vector<IdxT> ids;
        std::vector<size_t> start{0};
        for (size_t i = 0; i < candidates.bits.size(); ++i) {
            for (auto b = candidates.bits[i]; b; b &= b - 1) {
                const IdxT v = IdxT(64 * i + ctz64(b));
                ids.push_back(v);
                start.push_back(start.back() + vw.tot_cs(v));
            }
        }
        std::vector<uint32_t> tickets(start.back(), UINT32_MAX);
        auto tail = start;
        std::atomic<bool> valid{true};
        parallel_dynamic(evidence.blocks.size(), 1, nt, [&](size_t lo, size_t hi) {
            for (size_t j = lo; j < hi; ++j) {
                for (auto [node, pos] : evidence.blocks[j]) {
                    const bool unique = (node & Evidence::leaf) != 0;
                    const IdxT u = unique ? node ^ Evidence::leaf : IdxT(vw.link(node));
                    if (!candidates.contains(u) || pos < IdxT(vw.len(u))) continue;
                    const auto x = vw.corpus_at(pos - vw.len(u));
                    if (x == V) continue;
                    const uint32_t key = uint32_t(classes.labels[x]) << class_shift;
                    const size_t r = candidates.rank(u);
                    auto vote = [&](uint32_t y) {
                        if (tail[r] < start[r + 1]) tickets[tail[r]++] = key | y;
                        else valid.store(false, std::memory_order_relaxed);
                    };
                    if (!unique) successors(vw, node, vote);
                    else if (vw.corpus_at(pos + 1) < V) vote(vw.corpus_at(pos + 1));
                }
                evidence.blocks[j].clear();
                evidence.blocks[j].shrink_to_fit();
            }
        });

        if (!valid.load()) return false;

        // Each batch emits its own ordered slice. Prefix sums in the final concatenation
        // make both the column offsets and the file bytes independent of scheduling.
        struct Batch {
            std::vector<IdxT> ids, codes;
            std::vector<typename ClassIndex::State> states;
            std::vector<ClassTotals> rows;
            std::vector<uint32_t> pool;
        };
        constexpr size_t batch = 64;
        std::vector<Batch> chunks((nr + batch - 1) / batch);
        parallel_for(chunks.size(), nt, [&](size_t lo, size_t hi, int) {
            ClassWork work;
            work.pooled.resize(V);
            std::vector<uint32_t> ordinal(V);
            std::vector<uint64_t> masks;
            std::vector<uint8_t> width;
            for (size_t j = lo; j < hi; ++j) {
                auto& out = chunks[j];
                for (size_t i = j * batch; i < std::min(nr, j * batch + batch); ++i) {
                    const uint64_t mask = work.select(tickets.data() + start[i], tickets.data() + tail[i], evidence.cost);
                    if (!mask) continue;
                    const auto v = ids[i];
                    const size_t begin = vw.eoff(v), degree = vw.deg_non_sep(v), base = out.codes.size();
                    out.ids.push_back(v);
                    out.states.push_back({mask, IdxT(out.rows.size()), IdxT(base - begin)});
                    out.rows.insert(out.rows.end(), work.rows.begin(), work.rows.end());
                    out.codes.resize(base + degree);
                    masks.assign(degree, 0);
                    width.assign(degree, 0);
                    for (uint32_t e = 0; e < degree; ++e) ordinal[vw.etok(begin + e)] = e;
                    for (auto cell : work.cells) {
                        const auto e = ordinal[cell.y];
                        masks[e] |= 1ULL << cell.g;
                        if (cell.count > 255) width[e] = 1;
                    }
                    // A single class fits directly in the edge code. Several classes share
                    // a 64-bit mask and a vector of byte or full-width counts in mask order.
                    for (size_t e = 0; e < degree; ++e) {
                        const uint64_t bits = masks[e];
                        if (!(bits & (bits - 1))) continue;
                        const auto n = popcnt64(bits);
                        if (out.pool.size() >= ClassIndex::wide) {
                            valid.store(false, std::memory_order_relaxed);
                            return;
                        }
                        out.codes[base + e] = ClassIndex::multi | (width[e] ? ClassIndex::wide : 0) | IdxT(out.pool.size());
                        out.pool.push_back(uint32_t(bits));
                        out.pool.push_back(uint32_t(bits >> 32));
                        out.pool.resize(out.pool.size() + (width[e] ? n : (n + 3) / 4));
                    }
                    for (auto cell : work.cells) {
                        const auto e = ordinal[cell.y];
                        auto& code = out.codes[base + e];
                        if (!(code & ClassIndex::multi)) code = 1 + (cell.count - 1) * K + cell.g;
                        else {
                            const auto p = (code & (ClassIndex::wide - 1)) + 2;
                            const auto k = ClassIndex::offset(masks[e], 1ULL << cell.g);
                            if (width[e]) out.pool[p + k] = cell.count;
                            else out.pool[p + k / 4] |= cell.count << (8 * (k % 4));
                        }
                    }
                }
            }
        });
        if (!valid.load()) return false;
        std::vector<IdxT> codes;
        size_t n_codes = 0, n_pool = 0, n_rows = 0;
        for (const auto& b : chunks) {
            n_codes += b.codes.size();
            n_pool += b.pool.size();
            n_rows += b.rows.size();
        }
        if (n_pool > ClassIndex::wide || n_rows > std::numeric_limits<IdxT>::max()) return false;
        codes.reserve(n_codes);
        classes.pool.storage.reserve(n_pool);
        classes.rows.storage.reserve(n_rows);
        for (auto& b : chunks) {
            for (auto& state : b.states) {
                state.first += IdxT(classes.rows.size());
                state.bias += IdxT(codes.size());
            }
            for (auto& code : b.codes) if (code & ClassIndex::multi) code += IdxT(classes.pool.size());
            auto append = [](auto& dest, const auto& source) { dest.insert(dest.end(), source.begin(), source.end()); };
            append(classes.ids.storage, b.ids);
            append(classes.states.storage, b.states);
            append(classes.rows.storage, b.rows);
            append(codes, b.codes);
            append(classes.pool.storage, b.pool);
            b = {};
        }
        classes.slots.pack(codes, nt);
        classes.index_states(n_states);
        return true;
    }

    bool build_classes(Evidence& evidence, int nt) {
        if (csr.local.active_ptr()) return build_classes(View<true>(*this), evidence, nt);
        return build_classes(View<false>(*this), evidence, nt);
    }

    template <bool Compact>
    bool build_classes(const View<Compact>& vw, Evidence& evidence, int nt) {
        classes.groups = partition(vw, classes.labels);
        if (!classes.enabled()) return true;
        {
            std::vector<uint32_t> counts(size_t(classes.groups) * V);
            for (uint32_t x = 0; x < V; ++x) {
                const size_t base = size_t(classes.labels[x]) * V;
                successors(vw, vw.root(x), [&](uint32_t y) { ++counts[base + y]; });
            }
            classes.bottom.pack(counts, nt);
        }
        if (!collect_class_rows(vw, evidence, nt)) return false;
        classes.directory(vw);
        classes.prepare_roots(V, nt);
        return true;
    }

    // ============================================================================
    // [6] Statistics and exclusion
    // ============================================================================

    // [6.1] Unigram bases and the sparse exclusion table

    double empirical_base(double count, double total) const {
        return (count + eps) / (total + eps * double(V));
    }

    double continuation_base(uint32_t count, uint64_t total) const {
        return total ? (1.0 - eps) * (double(count) / double(total)) + eps / double(V)
                     : 1.0 / double(V);
    }

    struct ExclEdge { uint32_t tok, cnt; int32_t next; };

    struct ExclNode {
        uint32_t occ_e = 0, eff_e = 0, d_cstar = 0;
        uint32_t tok0 = UINT32_MAX, cnt0 = 0;
        int32_t edge_head = -1;

        // Fold counts are fixed during scoring. Only their worker-local derived values are lazy.
        mutable uint32_t lost_deg = 0;
        mutable IdxT tot_cs_loo = 0;
        mutable double gamma_cont_loo = 1.0, gamma_top_loo = 1.0;
        mutable bool cont_cached = false, top_cached = false, delta_cached = false;
        mutable uint32_t delta_begin = 0;  // 1-based; zero with delta_cached means no bucket changed.
    };

    struct ExclTable {
        FlatMap<IdxT, 4096> node_idx;
        std::vector<ExclNode> nodes;
        std::vector<IdxT> node_keys;
        FlatMap<uint32_t> uni_cnt, uni_cs_loo;
        struct Change { uint32_t tok; uint8_t before, after; bool lost, last; };
        mutable std::vector<Change> changes;
        std::vector<ExclEdge> edges;
        std::vector<uint32_t> parent, indeg, queue;

        // A suffix ends at the same position as its child. One witness per node
        // therefore suffices to recover x for every shortest history x.h -> h.
        struct UniqueType { IdxT context; uint32_t left, right; };
        uint32_t class_depth = 0;
        std::vector<uint32_t> witness;
        std::vector<UniqueType> unique;
        size_t e_beg = 0, e_end = 0;
        uint32_t excl_len = 0;
        uint64_t lost_c1 = 0, lost_vocab = 0;

        void reset(uint32_t Le, size_t beg, size_t end) {
            node_idx.clear(); nodes.clear(); node_keys.clear();
            uni_cnt.clear(); uni_cs_loo.clear(); edges.clear(); changes.clear();
            parent.clear(); indeg.clear(); queue.clear();
            witness.clear(); unique.clear();
            e_beg = beg; e_end = end; excl_len = Le; lost_c1 = lost_vocab = 0;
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
        inline void for_changes(const ExclNode& nd, Fn fn) const {
            if (!nd.delta_begin) return;
            for (size_t i = nd.delta_begin - 1;; ++i) {
                fn(changes[i]);
                if (changes[i].last) break;
            }
        }
        template <typename Fn>
        inline void for_edges(const ExclNode& nd, Fn fn) const {
            if (nd.tok0 != UINT32_MAX) fn(nd.tok0, nd.cnt0);
            for (int32_t e = nd.edge_head; e >= 0; e = edges[size_t(e)].next)
                fn(edges[size_t(e)].tok, edges[size_t(e)].cnt);
        }
    };

    struct FoldTotals { uint64_t tokens, continuations; };

    // [6.2] Query a row with or without a document removed

    // Compact selects storage; LOO selects the corpus. Both feed the same row queries.
    template <bool Compact, bool LOO>
    struct Statistics {
        const View<Compact>& vw;
        const ExclTable* ex;

        FoldTotals totals() const {
            const auto& m = vw.m;
            if constexpr (!LOO) return {m.loo_total_tokens, m.loo_tot_c1};
            return {m.loo_total_tokens > ex->excl_len ? m.loo_total_tokens - ex->excl_len : 0,
                    m.loo_tot_c1 > ex->lost_c1 ? m.loo_tot_c1 - ex->lost_c1 : 0};
        }

        uint64_t active_vocab() const {
            return vw.m.loo_active_vocab - (LOO ? ex->lost_vocab : 0);
        }

        uint32_t root_continuations(uint32_t w) const {
            // A zero override is stored as one; a missing key means no change.
            const uint32_t v = LOO && ex->lost_c1 ? ex->uni_cs_loo.get(w) : 0;
            return v ? v - 1 : vw.m.loo_root_cs[w];
        }

        double empirical(uint32_t w, FoldTotals fold) const {
            if constexpr (!LOO) return vw.m.p_emp[w];
            const IdxT root = vw.root(w);
            const uint64_t count = root ? vw.occ_any(root) : 0;
            const uint32_t lost = ex->uni_cnt.get(w);
            return vw.m.empirical_base(count > lost ? count - lost : 0, fold.tokens);
        }

        double continuation(uint32_t w, FoldTotals fold) const {
            if constexpr (!LOO) return vw.m.p1[w];
            return vw.m.continuation_base(root_continuations(w), fold.continuations);
        }

        const ExclNode* correction(IdxT v) const { return LOO ? ex->find_node(v) : nullptr; }
        bool live_leaf(size_t pos) const { return !LOO || !ex->is_excl_leaf(pos); }

        bool alive(IdxT dst, const ExclNode** out = nullptr) const {
            if (!dst) return false;
            if constexpr (!LOO) return true;
            if (size_t(dst) >= vw.S_rep) return live_leaf(size_t(dst) - vw.S_rep);
            const ExclNode* nd = correction(dst);
            if (out) *out = nd;
            return !nd || nd->occ_e < static_cast<uint32_t>(vw.occ(dst));
        }

        // Reuse the lookup made by alive() when the caller also needs the transition for its cursor.
        IdxT cstar_at(LinkT k, IdxT dst, const ExclNode* nd) const {
            if (size_t(dst) >= vw.S_rep) return size_t(dst) - vw.S_rep == size_t(k) ? 0 : 1;
            if (vw.len(dst) != k + 1) return 1;
            const uint32_t cs = vw.cstar(dst);
            const uint32_t lost = nd ? nd->d_cstar : 0;
            return cs > lost ? cs - lost : 0;
        }

        IdxT cstar(LinkT k, IdxT dst) const {
            const ExclNode* nd = nullptr;
            return alive(dst, &nd) ? cstar_at(k, dst, nd) : 0;
        }

        // Exact extensions never back off. Zero is the root on entry and a miss on return.
        IdxT next(IdxT v, uint32_t w, const ExclNode** nd = nullptr) const {
            if (size_t(v) < vw.S_rep) {
                const IdxT dst = vw.trans(v, w);
                return alive(dst, nd) ? dst : 0;
            }
            const size_t pos = size_t(v) - vw.S_rep + 1;
            return pos < vw.m.corpus_len && vw.corpus_at(pos) == w && live_leaf(pos) ? v + 1 : 0;
        }

        IdxT walk(IdxT v, const uint32_t* seq, uint32_t length) const {
            for (uint32_t i = 0; i < length; ++i) {
                v = next(v, seq[i]);
                if (!v) break;
            }
            return v;
        }

        struct Edge { IdxT dst; uint32_t count; };
        Edge edge(IdxT v, uint32_t depth, uint32_t w, bool need_count = true) const {
            const ExclNode* nd = nullptr;
            const IdxT dst = next(v, w, &nd);
            return {dst, dst && need_count ? uint32_t(cstar_at(LinkT(depth), dst, nd)) : 0};
        }

        // A raw edge loses occurrences of (parent, tok); a state loses all its excluded visits.
        uint64_t raw_at(IdxT dst, const ExclNode* parent, uint32_t tok) const {
            if (!dst) return 0;
            const uint64_t count = vw.occ_any(dst);
            if constexpr (!LOO) return count;
            const uint32_t lost = parent ? ex->sub_cnt(vw.S_rep, dst, ex->next_cnt(*parent, tok)) : 0;
            return count > lost ? count - lost : 0;
        }

        uint64_t occ(IdxT dst, IdxT parent = 0, uint32_t tok = 0) const {
            const ExclNode* nd = nullptr;
            if (!alive(dst, parent ? nullptr : &nd)) return 0;
            if (parent) return raw_at(dst, correction(parent), tok);
            return vw.occ_any(dst) - (nd ? nd->occ_e : 0);
        }

        struct Context {
            const View<Compact>& vw;
            IdxT v;
            const ExclNode* nd;

            uint32_t degree() const {
                const uint32_t degree = vw.deg_non_sep(v), lost = nd ? nd->lost_deg : 0;
                return degree > lost ? degree - lost : 0;
            }

            MknRow weights(const double* D) const {
                if (nd) return {nd->tot_cs_loo, nd->gamma_cont_loo, D};
                const IdxT total = vw.tot_cs(v);
                return {total, total ? vw.gamma(v, total, D) : 1.0, D};
            }
        };

        template <bool Track>
        Context context(IdxT v, const ExclNode* nd) const {
            if (nd && !nd->cont_cached) ensure_cont_cache<Track>(v, *nd);
            return {vw, v, nd};
        }

        struct ContInfo {
            uint64_t total = 0;
            double discount_sum = 0.0;
            uint32_t degree = 0;

            CountRow target(uint64_t count) const { return {total, count, discount_sum}; }
        };

        ContInfo node_cont(IdxT v, uint32_t len, const double* D) const {
            const ExclNode* nd = nullptr;
            if (!alive(v, &nd) || !len) return {};
            if (size_t(v) >= vw.S_rep) {
                const size_t pos = size_t(v) - vw.S_rep;
                return pos + 1 < vw.m.corpus_len && vw.corpus_at(pos + 1) < vw.m.V
                    ? ContInfo{1, D[0], 1} : ContInfo{};
            }
            const auto row = context<true>(v, nd);
            const uint32_t degree = row.degree();
            if (vw.len(v) != LinkT(len)) return {degree, D[0] * double(degree), degree};
            const auto weights = row.weights(D);
            return {weights.total, weights.discount_sum(), degree};
        }

        MknRow top_weights(IdxT v, const ExclNode* nd) const {
            const IdxT total = vw.eff_count(v), lost = nd ? nd->eff_e : 0;
            if (total <= lost) return {0, 1.0, vw.m.D_top};
            return {total - lost, top_gamma(v, nd, total, total - lost), vw.m.D_top};
        }

        // An edited context can reach the finite top from a depth without a precomputed gamma.
        CountRow node_raw(IdxT v, uint32_t len, uint32_t target,
                          std::unordered_map<IdxT, double>& raw_sd) const {
            const ExclNode* nd = nullptr;
            if (!alive(v, &nd)) return {};
            const auto& m = vw.m;
            if (size_t(v) >= vw.S_rep) {
                const size_t pos = size_t(v) - vw.S_rep;
                if (pos + 1 >= m.corpus_len || vw.corpus_at(pos + 1) >= m.V) return {};
                return {1, vw.corpus_at(pos + 1) == target ? 1ULL : 0ULL, m.D_top[0]};
            }
            const uint64_t count = occ(vw.trans(v, target), v, target);
            if (m.top_order >= 2 && len == uint32_t(m.top_order - 1)) {
                const auto row = top_weights(v, nd);
                return {row.total, count, row.discount_sum()};
            }
            const IdxT total = vw.eff_count(v), lost = nd ? nd->eff_e : 0;
            if (total <= lost) return {};
            const IdxT kept = total - lost;

            const uint64_t begin = vw.eoff(v), end = vw.non_sep_end(v);
            if (end - begin < 16) {
                DiscountBuckets buckets;
                for (uint64_t e = begin; e < end; ++e) buckets.add(occ(vw.edst(e), v, vw.etok(e)));
                return {kept, count, buckets.sum(m.D_top)};
            }
            // Only the full-corpus sum is reusable across folds.
            double sum;
            if (auto it = raw_sd.find(v); it != raw_sd.end()) {
                sum = it->second;
            } else {
                DiscountBuckets buckets;
                for (uint64_t e = begin; e < end; ++e) buckets.add(vw.occ_any(vw.edst(e)));
                sum = buckets.sum(m.D_top);
                if (raw_sd.size() < 65536) raw_sd.emplace(v, sum);
            }
            if (nd) sum = raw_discount_sum_loo(v, *nd, sum);
            return {kept, count, sum};
        }

    private:
        double top_gamma(IdxT v, const ExclNode* nd, IdxT total, IdxT kept) const {
            const auto& m = vw.m;
            if (!nd) return m.top_vals[m.top_idx.rank(v)];
            if (!nd->top_cached) {
                const double sum = m.top_vals[m.top_idx.rank(v)] * double(total);
                nd->gamma_top_loo = raw_discount_sum_loo(v, *nd, sum) / double(kept);
                nd->top_cached = true;
            }
            return nd->gamma_top_loo;
        }

        double raw_discount_sum_loo(IdxT v, const ExclNode& nd, double sum) const {
            ex->for_edges(nd, [&](uint32_t tok, uint32_t cnt) {
                const IdxT dst = vw.trans(v, tok);
                if (!dst) return;
                const uint64_t before = vw.occ_any(dst);
                const uint32_t sub = ex->sub_cnt(vw.S_rep, dst, cnt);
                sum += disc_of(before > sub ? before - sub : 0, vw.m.D_top) - disc_of(before, vw.m.D_top);
            });
            return std::max(0.0, sum);
        }

        template <bool Track>
        void ensure_cont_cache(IdxT cur, const ExclNode& nd) const {
            const LinkT k = vw.len(cur);
            const double* D = vw.m.discounts_at(size_t(k) + 1);
            const IdxT total = vw.tot_cs(cur);
            double sum = total ? vw.gamma(cur, total, D) * double(total) : 0.0;
            int64_t kept = static_cast<int64_t>(total);
            uint32_t lost = 0;
            const size_t start = ex->changes.size();
            if constexpr (Track) nd.delta_cached = start < UINT32_MAX;
            ex->for_edges(nd, [&](uint32_t tok, uint32_t) {
                const IdxT dst = vw.trans(cur, tok);
                if (!dst) return;
                const ExclNode* target = nullptr;
                const bool live = alive(dst, &target);
                if (!live) ++lost;
                const IdxT before = cstar_at(k, dst, nullptr);
                const IdxT after = live ? cstar_at(k, dst, target) : 0;
                if constexpr (Track) {
                    if (nd.delta_cached && (!live || (after != before && after < 3)))
                        ex->changes.push_back({tok, uint8_t(std::min<IdxT>(before, 3)), uint8_t(after), !live, false});
                }
                if (after != before) {
                    kept -= int64_t(before) - int64_t(after);
                    sum += disc_of(after, D) - disc_of(before, D);
                }
            });
            nd.tot_cs_loo = kept > 0 ? static_cast<IdxT>(kept) : 0;
            nd.gamma_cont_loo = kept > 0 ? std::max(0.0, sum) / double(kept) : 1.0;
            if constexpr (Track) {
                if (start < ex->changes.size()) {
                    nd.delta_begin = static_cast<uint32_t>(start + 1);
                    ex->changes.back().last = true;
                }
            }
            nd.lost_deg = lost;
            nd.cont_cached = true;
        }
    };

    // [6.3] Match a history or extend an exact suffix

    // Streaming automaton cursor shared by score_impl(), next_probs(), and generate().
    struct Hit {
        IdxT dst = 0, rep = 0;
        uint32_t len = 0, rep_len = 0;

        // Descending depths: the first live transition and first repeated one are the longest.
        void record(IdxT next, uint32_t depth, size_t states) {
            if (rep) return;
            if (!dst) { dst = next; len = depth + 1; }
            if (size_t(next) < states) { rep = next; rep_len = depth + 1; }
        }
    };

    struct Cursor {
        IdxT v_rep = 0;
        uint32_t l_rep = 0, l = 0;
        bool in_leaf = false;
        size_t leaf_pos = 0;

        static Cursor exact(IdxT dst, uint32_t depth, size_t states) {
            if (!dst) return {};
            if (size_t(dst) < states) return {dst, depth, depth, false, 0};
            return {0, 0, depth, true, size_t(dst) - states};
        }

        template <bool Compact, bool LOO>
        void extend_exact(const Statistics<Compact, LOO>& stats, uint32_t w) {
            const size_t states = stats.vw.S_rep;
            const IdxT v = in_leaf ? IdxT(states + leaf_pos) : v_rep;
            *this = exact(stats.next(v, w), l + 1, states);
        }

        template <bool Compact>
        uint32_t leaf_next(const View<Compact>& vw) const {
            return in_leaf && leaf_pos + 1 < vw.m.corpus_len ? vw.corpus_at(leaf_pos + 1) : vw.m.V;
        }

        // A finite top exists only if the full n-1 history is available.
        template <bool Compact>
        bool trim(const View<Compact>& vw, int32_t order) {
            if (order < 2 || l < uint32_t(order - 1)) return false;
            l = uint32_t(order - 1);
            if (l_rep >= l) {
                v_rep = vw.m.clamp_len(vw, v_rep, l);
                l_rep = l;
                in_leaf = false;
            }
            return true;
        }

        // Keep the longest live transition and its longest repeated suffix, including the root edge.
        template <bool Compact, bool LOO>
        void apply_hits(const Statistics<Compact, LOO>& stats, uint32_t w, uint32_t next, Hit hit) {
            const auto& vw = stats.vw;
            if (!hit.rep) {
                const IdxT root = vw.root(w);
                if (stats.alive(root)) hit.record(root, 0, vw.S_rep);
            }
            if (in_leaf && next == w) {
                ++leaf_pos;
                ++l;
            } else {
                l = hit.len;
                in_leaf = hit.dst && size_t(hit.dst) >= vw.S_rep;
                if (in_leaf) leaf_pos = size_t(hit.dst) - vw.S_rep;
            }
            v_rep = hit.rep;
            l_rep = hit.rep_len;
        }

        template <bool Compact, bool LOO>
        void advance(const Statistics<Compact, LOO>& stats, uint32_t w, int32_t order) {
            if (order == 1) return;
            const auto& vw = stats.vw;
            trim(vw, order);
            const uint32_t next = in_leaf && !stats.live_leaf(leaf_pos) ? vw.m.V : leaf_next(vw);
            Hit hit;
            IdxT v = v_rep;
            uint32_t k = l_rep;
            while (v && k && !hit.rep) {
                const IdxT link = IdxT(vw.link(v));
                if (link) vw.prefetch_node(link);
                if (IdxT dst = stats.next(v, w)) hit.record(dst, k, vw.S_rep);
                v = link;
                k = uint32_t(vw.len(v));
            }
            apply_hits(stats, w, next, hit);
        }

        template <bool Compact>
        void advance(const View<Compact>& vw, uint32_t w, int32_t order = 0) {
            advance(Statistics<Compact, false>{vw, nullptr}, w, order);
        }

        // A state spans depths [lo, depth]. Only its leading row can be non-uniform.
        struct Span {
            enum Kind { Raw, Continuation, Uniform } kind;
            IdxT node;  // Zero denotes the unique suffix, never a root row.
            uint32_t lo, depth;
            uint32_t uniform_end() const { return depth - (kind != Uniform); }
        };

        // Pop the longest span from a copy of the cursor, leaving its parent for the next iteration.
        template <bool Compact>
        Span pop(const View<Compact>& vw, bool raw) {
            const uint32_t k = l;
            if (in_leaf) {
                in_leaf = false;
                l = l_rep;
                return {raw ? Span::Raw : Span::Uniform, 0, l + 1, k};
            }
            const IdxT v = v_rep;
            v_rep = IdxT(vw.link(v));
            if (v_rep) vw.prefetch_node(v_rep);
            l = l_rep = uint32_t(vw.len(v_rep));
            const auto kind = raw ? Span::Raw : vw.len(v) == LinkT(k) ? Span::Continuation : Span::Uniform;
            return {kind, v, l + 1, k};
        }
    };

    template <bool Compact>
    IdxT clamp_len(const View<Compact>& vw, IdxT nd, uint32_t len) const {
        while (nd != 0 && static_cast<size_t>(nd) < n_states &&
               vw.len(vw.link(nd)) >= static_cast<LinkT>(len))
            nd = static_cast<IdxT>(vw.link(nd));
        return nd;
    }

    template <bool Compact>
    IdxT cursor_node(const View<Compact>& vw, const Cursor& c, uint32_t len) const {
        if (c.l < len || len == 0) return 0;
        return (c.in_leaf && c.l_rep < len) ? static_cast<IdxT>(n_states + c.leaf_pos)
                                            : clamp_len(vw, c.v_rep, len);
    }

    template <bool Compact>
    void step_below_top(
        const View<Compact>& vw, const Cursor& st, IdxT nd, uint32_t hn, IdxT& cur, uint32_t& k) const {
        if (hn == 0) { k = 0; cur = 0; return; }
        k = hn - 1;
        if (!(st.in_leaf && st.l_rep < hn)) {
            cur = nd;
            if (cur && vw.len(vw.link(cur)) >= static_cast<LinkT>(k))
                cur = static_cast<IdxT>(vw.link(cur));
        }
    }

    // [6.4] Corpus metadata and per-document deductions

    template <bool Compact>
    void ensure_loo_meta(const View<Compact>& vw) const {
        if (loo_meta_ready.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(loo_meta_mu);
        if (loo_meta_ready.load(std::memory_order_relaxed)) return;
        uint64_t nt = 0, tc1 = 0, av = 0;
        const Statistics<Compact, false> full{vw, nullptr};
        loo_root_cs.assign(V, 0);
        for (uint32_t w = 0; w < V; ++w) {
            if (IdxT rw = vw.root(w)) {
                uint32_t cs = static_cast<uint32_t>(full.cstar(0, rw));
                loo_root_cs[w] = cs;
                nt += static_cast<uint64_t>(vw.occ_any(rw));
                tc1 += cs;
                ++av;
            }
        }
        loo_total_tokens = nt;
        loo_tot_c1 = tc1;
        loo_active_vocab = av;
        loo_meta_ready.store(true, std::memory_order_release);
    }

    template <bool Compact>
    void ensure_doc_starts(const View<Compact>& vw, int n_threads) const {
        if (doc_starts_ready.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(loo_meta_mu);
        if (doc_starts_ready.load(std::memory_order_relaxed)) return;
        const int nt = worker_count(corpus_len, n_threads);
        std::vector<std::vector<size_t>> parts(nt);
        parallel_for(corpus_len, nt, [&](size_t lo, size_t hi, int tid) {
            for (size_t i = lo; i < hi; ++i)
                if (vw.corpus_at(i) == V) parts[tid].push_back(i);
        });
        doc_starts.clear();
        for (const auto& p : parts) doc_starts.insert(doc_starts.end(), p.begin(), p.end());
        doc_starts_ready.store(true, std::memory_order_release);
    }

    // Build per-document exclusion counts by recording each position's representative state
    // and merging bottom-up via Kahn topological order on the induced suffix-link tree.
    template <bool Compact>
    void build_excl_table(
        const View<Compact>& vw, const uint32_t* excl, uint32_t Le, ExclTable& ex, size_t known_beg,
        size_t known_end, uint32_t leaf_from) const {
        ex.reset(Le, known_beg, known_end);
        Cursor st;
        uint32_t last_vi = UINT32_MAX;

        for (uint32_t i = 0; i < Le; ++i) {
            uint32_t w = excl[i];
            ex.uni_cnt.upsert(w) += 1;
            st.advance(vw, w);
            IdxT rv = st.v_rep;
            if (!rv) { last_vi = UINT32_MAX; continue; }
            uint32_t vi = ex.get_node(rv);
            last_vi = vi;
            if (ex.class_depth && vi == ex.witness.size()) ex.witness.push_back(i);
            ExclNode& nd = ex.nodes[vi];
            if (i >= leaf_from && st.l_rep == i + 1 && static_cast<uint32_t>(vw.len(rv)) == i + 1)
                nd.d_cstar += 1;
            if (st.in_leaf && st.l > st.l_rep && st.l_rep >= 1 && i >= st.l_rep &&
                static_cast<uint32_t>(vw.len(rv)) == st.l_rep && ex.is_excl_leaf(st.leaf_pos)) {
                nd.d_cstar += 1;
                if (st.l_rep <= ex.class_depth && i + 1 < Le && classes.active.contains(rv))
                    ex.unique.push_back({rv, excl[i - st.l_rep], excl[i + 1]});
            }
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
            if (pi >= ex.parent.size()) {
                ex.parent.push_back(UINT32_MAX);
                ex.indeg.push_back(0);
                if (ex.class_depth) ex.witness.push_back(ex.witness[vi]);
            }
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
        const Statistics<Compact, true> stats{vw, &ex};
        for (uint32_t j : ex.uni_cnt.used) {
            uint32_t w = ex.uni_cnt.skey[j];
            IdxT rw = vw.root(w);
            const ExclNode* nd_r = nullptr;
            bool al = stats.alive(rw, &nd_r);
            if (al && (!nd_r || nd_r->d_cstar == 0)) continue;
            uint32_t cs0 = loo_root_cs[w];
            uint32_t cs1 = al ? static_cast<uint32_t>(stats.cstar_at(0, rw, nd_r)) : 0;
            if (cs1 != cs0) {
                ex.uni_cs_loo.upsert(w) = cs1 + 1;
                ex.lost_c1 += cs0 - cs1;
                ex.lost_vocab += (cs1 == 0);
            }
        }
    }

    // [6.5] Select the training document to exclude

    template <bool Compact>
    bool find_exact_doc(
        const View<Compact>& vw, const uint32_t* doc, uint32_t L, size_t& out_beg, size_t& out_end,
        uint32_t* out_leaf_from = nullptr) const {
        const size_t S_rep = n_states, M = corpus_len;
        IdxT rv = vw.root(V);
        if (!rv || static_cast<size_t>(rv) >= S_rep) return false;
        Cursor st;
        st.v_rep = rv; st.l_rep = 1; st.l = 1;
        uint32_t leaf_from = UINT32_MAX;
        for (uint32_t i = 0; i < L; ++i) {
            st.advance(vw, doc[i]);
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

    struct Coverage {
        uint32_t count = 0, end = 0;

        // Matches arrive in increasing end order. Only the uncovered suffix adds coverage.
        void add(uint32_t i, uint32_t length) {
            count += std::min(length, i + 1 - end);
            end = i + 1;
        }
    };

    struct MatchState {
        struct LeafHit { uint32_t i, length; size_t pos; };
        struct Candidate { size_t begin, end; Coverage coverage; };
        std::vector<LeafHit> hits;
        Coverage coverage;
        FlatMap<size_t, 512> index;
        std::vector<Candidate> candidates;
        std::vector<uint32_t> buffer;
        ExclTable excluded;

        void record(uint32_t i, const Cursor& st) {
            if (!st.in_leaf) return;
            hits.push_back({i, st.l, st.leaf_pos});
            coverage.add(i, st.l);
        }

        template <bool Compact>
        void collect(const View<Compact>& vw, const uint32_t* doc, uint32_t length) {
            Cursor st;
            for (uint32_t i = 0; i < length; ++i) {
                st.advance(vw, doc[i]);
                record(i, st);
            }
        }
    };

    template <bool Compact>
    bool find_matched_doc(const View<Compact>& vw, MatchState& match, double minimum, int threads) const {
        if (!match.coverage.count || match.coverage.count < minimum) return false;
        ensure_doc_starts(vw, std::min(threads, 8));
        match.index.clear();
        match.candidates.clear();
        size_t begin = 0, end = 0;
        for (const auto& hit : match.hits) {
            if (hit.pos < begin || hit.pos >= end) {
                auto it = std::upper_bound(doc_starts.begin(), doc_starts.end(), hit.pos);
                begin = it == doc_starts.begin() ? 0 : *(it - 1) + 1;
                end = it == doc_starts.end() ? corpus_len : *it;
            }
            auto& slot = match.index.upsert(begin);
            if (!slot) {
                match.candidates.push_back({begin, end, {}});
                slot = uint32_t(match.candidates.size());
            }
            match.candidates[slot - 1].coverage.add(hit.i, hit.length);
        }
        const auto& candidates = match.candidates;
        auto less = [](const auto& a, const auto& b) {
            if (a.coverage.count != b.coverage.count) return a.coverage.count < b.coverage.count;
            return a.begin > b.begin;
        };
        const auto best = std::max_element(candidates.begin(), candidates.end(), less);
        if (best == candidates.end() || best->coverage.count < minimum) return false;
        build_matched_excl(vw, best->begin, best->end, match.excluded, match.buffer);
        return true;
    }

    // The scoring path may collect coverage as a byproduct of its first pass.
    template <bool Compact, class Collect>
    bool select_fold(const View<Compact>& vw, const Documents& docs, size_t d, MatchState& match,
                     double threshold, int threads, Collect collect) const {
        size_t begin = docs.corpus_begin(d), end = begin + docs.lens[d];
        uint32_t leaf_from = docs.own_corpus() ? docs.leaf_from[d] : UINT32_MAX;
        if (docs.own_corpus() || find_exact_doc(vw, docs[d], docs.lens[d], begin, end, &leaf_from)) {
            build_excl_table(vw, docs[d], docs.lens[d], match.excluded, begin, end, leaf_from);
            return true;
        }
        match.hits.clear();
        match.coverage = {};
        collect();
        if (find_matched_doc(vw, match, threshold * docs.lens[d], threads)) return true;
        match.excluded.reset(0, 0, 0);
        return false;
    }

    // A coverage match selects a training document, whose unique SEP-prefixed spans
    // determine which document-start predecessors disappear in this fold.
    template <bool Compact>
    void build_matched_excl(
        const View<Compact>& vw, size_t beg, size_t end, ExclTable& ex, std::vector<uint32_t>& buf) const {
        vw.with_corpus([&](const auto* p) { buf.assign(p + beg, p + end); });
        const uint32_t len = static_cast<uint32_t>(end - beg);
        uint32_t leaf_from = UINT32_MAX;
        size_t fb = 0, fe = 0;
        find_exact_doc(vw, buf.data(), len, fb, fe, &leaf_from);
        build_excl_table(vw, buf.data(), len, ex, beg, end, leaf_from);
    }

    // Verify whether the query matches the stored training stream SEP doc_0 SEP ... SEP.
    // If so, derive prefix uniqueness via parallel first-token bucketing + in-bucket neighbor LCPs.
    template <bool Compact>
    void detect_own_corpus(const View<Compact>& vw, Documents& docs, int n_threads) const {
        if (docs.nonempty.empty() || docs.total() + docs.size() + 1 != corpus_len || vw.corpus_at(0) != V)
            return;
        std::atomic<bool> ok{true};
        parallel_for(docs.size(), n_threads, [&](size_t lo, size_t hi, int) {
            for (size_t d = lo; d < hi && ok.load(std::memory_order_relaxed); ++d) {
                size_t beg = docs.corpus_begin(d);
                if (vw.corpus_at(beg + docs.lens[d]) != V || !vw.slice_equals(beg, docs[d], docs.lens[d]))
                    ok.store(false, std::memory_order_relaxed);
            }
        });
        if (!ok.load(std::memory_order_relaxed)) return;
        docs.leaf_from.assign(docs.size(), UINT32_MAX);
        // Bucket non-empty docs by their first token: cross-bucket LCP is 0, so buckets sort in parallel.
        std::vector<size_t> b_off(size_t(V) + 1, 0);
        for (size_t d : docs.nonempty) ++b_off[docs[d][0] + 1];
        for (size_t b = 1; b <= V; ++b) b_off[b] += b_off[b - 1];
        std::vector<size_t> b_cur = b_off, b_docs(docs.nonempty.size());
        for (size_t d : docs.nonempty) b_docs[b_cur[docs[d][0]]++] = d;
        std::vector<uint32_t> active_b;
        auto after_first = [&](size_t d) { return docs.corpus_begin(d) + 1; };
        for (uint32_t b = 0; b < V; ++b) {
            size_t lo = b_off[b], hi = b_off[b + 1];
            if (hi == lo + 1) docs.leaf_from[b_docs[lo]] = 0;
            else if (hi > lo + 1) active_b.push_back(b);
        }
        std::sort(active_b.begin(), active_b.end(), [&](uint32_t a, uint32_t b) {
            return (b_off[a + 1] - b_off[a]) > (b_off[b + 1] - b_off[b]);
        });
        parallel_dynamic(active_b.size(), 4, n_threads, [&](size_t lo, size_t hi) {
            std::vector<uint32_t> lcp;
            for (size_t bi = lo; bi < hi; ++bi) {
                uint32_t b = active_b[bi];
                size_t a = b_off[b], e = b_off[b + 1], n = e - a;
                std::sort(b_docs.begin() + a, b_docs.begin() + e, [&](size_t x, size_t y) {
                    uint32_t lx = docs.lens[x], ly = docs.lens[y];
                    uint32_t m = std::min(lx, ly);
                    int c = (m > 1) ? vw.slice_cmp(after_first(x), after_first(y), m - 1) : 0;
                    return c != 0 ? c < 0 : lx < ly;
                });
                lcp.resize(n - 1);
                for (size_t j = 0; j + 1 < n; ++j) {
                    size_t dx = b_docs[a + j], dy = b_docs[a + j + 1];
                    uint32_t m = std::min(docs.lens[dx], docs.lens[dy]);
                    lcp[j] = 1u + (m > 1 ? vw.slice_lcp(after_first(dx), after_first(dy), m - 1) : 0u);
                }
                for (size_t j = 0; j < n; ++j) {
                    uint32_t ml = std::max(j > 0 ? lcp[j - 1] : 0u, j + 1 < n ? lcp[j] : 0u);
                    size_t d = b_docs[a + j];
                    if (ml < docs.lens[d]) docs.leaf_from[d] = ml;
                }
            }
        });
    }

    // [6.6] The class partition and selected rows stay fixed across folds. Remove a
    // vote only when the excluded document takes the last occurrence of its type.
    struct ClassFold {
        struct Loss { uint32_t total = 0, vanished = 0; };
        FlatMap<uint64_t, 64> row_ids, cells;
        std::vector<Loss> losses;
        FlatMap<uint32_t> dropped;
        std::array<ClassTotals, K> roots{};
        std::array<uint32_t, K> members{};

        template <bool Compact, bool LOO>
        void reset(const Statistics<Compact, LOO>& stats, bool with_higher) {
            const auto& vw = stats.vw;
            const auto& index = vw.m.classes;
            roots = index.roots;
            members = index.members;
            dropped.clear();
            row_ids.clear();
            cells.clear();
            losses.clear();
            if (!stats.ex) return;
            const auto& ex = *stats.ex;
            for (auto slot : ex.uni_cnt.used) {
                const uint32_t x = ex.uni_cnt.skey[slot], g = index.labels[x];
                const auto v = vw.root(x);
                auto remove = [&](uint32_t y) {
                    const uint32_t key = g * vw.m.V + y;
                    --roots[g].total;
                    if (++dropped.upsert(key) == index.bottom[key]) --roots[g].support;
                };
                if (v >= vw.S_rep) {
                    const auto y = vw.corpus_at(v - vw.S_rep + 1);
                    if (y < vw.m.V) { --members[g]; remove(y); }
                } else if (const auto* nd = ex.find_node(v)) {
                    if (nd->eff_e && nd->eff_e == vw.eff_count(v)) --members[g];
                    ex.for_edges(*nd, [&](uint32_t y, uint32_t) { if (!stats.next(v, y)) remove(y); });
                }
            }
            if (!with_higher || !ex.class_depth) return;
            auto drop = [&](IdxT u, uint32_t x, uint32_t y) {
                const auto state_id = index.active.rank(u);
                const auto& s = index.states[state_id];
                const auto g = index.labels[x];
                if (!(s.mask & (1ULL << g))) return;
                const auto edge = vw.edge_slot(u, y);
                auto& id = row_ids.upsert(uint64_t(u) * K + g);
                if (!id) {
                    losses.emplace_back();
                    id = uint32_t(losses.size());
                }
                auto& loss = losses[id - 1];
                ++loss.total;
                if (++cells.upsert(edge * K + g) == index.count(state_id, g, edge)) ++loss.vanished;
            };
            for (const auto& t : ex.unique) drop(t.context, t.left, t.right);
            for (size_t j = 0; j < ex.nodes.size(); ++j) {
                if (ex.parent[j] == UINT32_MAX) continue;
                const IdxT u = ex.node_keys[ex.parent[j]];
                if (!index.active.contains(u) || uint64_t(vw.len(u)) > ex.class_depth) continue;
                // A coverage match can exclude a document different from the query.
                const auto x = vw.corpus_at(ex.e_beg + ex.witness[j] - vw.len(u));
                if (!(index.states[index.active.rank(u)].mask & (1ULL << index.labels[x]))) continue;
                const IdxT v = ex.node_keys[j];
                const bool gone = ex.nodes[j].occ_e == vw.occ(v);
                ex.for_edges(ex.nodes[j], [&](uint32_t y, uint32_t) {
                    if (gone || !stats.next(v, y)) drop(u, x, y);
                });
            }
        }

        Votes root(const AnyGramModel& m, uint32_t g, uint32_t w) const {
            const uint32_t key = g * m.V + w;
            return {roots[g].total, roots[g].support, m.classes.bottom[key] - dropped.get(key)};
        }
        Votes adjust(IdxT v, uint32_t g, uint64_t edge, Votes votes) const {
            if (auto id = row_ids.get(uint64_t(v) * K + g)) {
                const auto& loss = losses[id - 1];
                votes.total -= loss.total;
                votes.support -= loss.vanished;
                votes.count -= cells.get(edge * K + g);
            }
            return votes;
        }
    };

    // ============================================================================
    // [7] Prediction
    // ============================================================================

    // [7.1] Forward records at deletion cuts

    static constexpr uint32_t kDeleteHorizon = 8;

    struct Up1Slot { Affine upper; uint32_t wdeg, wz; };

    // Contract at cut t: tail[t] covers depths 0..t, upper covers the layers above the bridge.
    // All candidates at this target read the same records before the next score_step.
    struct StepOut {
        const uint32_t max_tail;
        const bool use_up1;
        std::unordered_map<IdxT, double>& raw_sd;
        Prediction tail[kDeleteHorizon] = {};
        Up1Slot up[kDeleteHorizon] = {};
        uint32_t up_lim = 0;

        static uint32_t horizon(int32_t order) {
            return order ? std::min(kDeleteHorizon, uint32_t(order - 1)) : kDeleteHorizon;
        }

        // A one-step shift must include the new finite top, or keep the unbounded upper chain.
        StepOut(int32_t order, std::unordered_map<IdxT, double>& sums)
            : max_tail(horizon(order)), use_up1(!order || (order > 1 && uint32_t(order - 1) <= kDeleteHorizon)),
              raw_sd(sums) {}

        Up1Slot upper_at(uint32_t t) const { return t < up_lim ? up[t] : Up1Slot{}; }
        Prediction restore(Affine upper, uint32_t t) const { return upper.apply(tail[t]); }
    };

    // The recorder lives for one prediction. Fold original rows bottom-up and shifted rows top-down.
    struct StepTrace {
        StepOut& out;
        Affine lower[kDeleteHorizon], shifted[kDeleteHorizon], high;
        struct Source { uint32_t degree; bool hit; };
        Source source[kDeleteHorizon + 1] = {};

        explicit StepTrace(StepOut& output) : out(output) { out.up_lim = 0; }

        bool needs_shifted() const { return out.use_up1; }
        bool needs_source(uint32_t depth) const { return out.use_up1 && depth <= out.max_tail; }
        void record_source(uint32_t depth, uint32_t degree, bool hit) {
            source[depth] = {degree, degree > 0 && hit};
        }

        void record_layer(uint32_t depth, Affine layer) {
            if (depth < out.max_tail) {
                lower[depth] = layer;
                if (out.use_up1) shifted[depth] = layer;
            } else if (out.use_up1) high.append(layer);
        }

        void record_interval(const AnyGramModel& model, uint32_t lo, uint32_t hi, uint32_t degree,
                             bool hit, bool shifted_hit, bool source_hit) {
            const double inv = 1.0 / double(degree);
            const uint32_t limit = out.max_tail;
            auto uniform = [&](uint32_t k, bool seen) {
                const double d = model.discounts_at(size_t(k) + 1)[0];
                return Affine{seen ? (1.0 - d) * inv : 0.0, d};
            };
            for (uint32_t k = lo; k <= hi && k < limit; ++k) {
                lower[k] = uniform(k, hit);
                if (out.use_up1) {
                    shifted[k] = uniform(k + 1, shifted_hit);
                    source[k] = {degree, source_hit};
                }
            }
            if (out.use_up1 && hi >= limit) {
                if (lo <= limit) source[limit] = {degree, source_hit};
                const double p = model.interval_product(std::max(lo, limit) + 1, hi + 1);
                high.append({shifted_hit ? (1.0 - p) * inv : 0.0, p});
            }
        }

        template <bool Compact, bool LOO>
        void finish(const Statistics<Compact, LOO>& stats, const Cursor& st, uint32_t w,
                    int32_t order, double base) const {
            const uint32_t limit = out.max_tail;
            if (!limit) return;
            out.tail[0] = {base, 1.0};
            for (uint32_t t = 1; t < limit; ++t)
                out.tail[t] = lower[t].apply(out.tail[t - 1]);
            if (!out.use_up1) return;

            // Shifting by one puts the old depth n-2 at the new raw-count top.
            const uint32_t top = order ? limit - 1 : limit;
            out.up_lim = std::min(st.l, top);
            if (!out.up_lim) return;
            Affine upper;
            if (order && st.l >= top) {
                const auto& model = stats.vw.m;
                const auto nd = model.cursor_node(stats.vw, st, top);
                upper = stats.node_raw(nd, top, w, out.raw_sd).layer(model.D_top);
            } else {
                upper = out.up_lim == limit ? high : shifted[out.up_lim];
            }
            for (uint32_t k = out.up_lim; k > 0; --k) {
                out.up[k - 1] = {upper, source[k].degree, source[k].hit};
                if (k > 1) upper.append(shifted[k - 1]);
            }
        }
    };

    // [7.2] One backoff walk, two consumers: a single word and the full vocabulary

    using Span = typename Cursor::Span;

    // A rule bound to one prefix may redistribute 1-gamma among live continuation
    // edges and refine the base. The word chain owns gamma and the cache gate.
    struct WordRows {
        double direct(Span, uint64_t, uint32_t, Affine layer) const { return layer.direct; }
        double finish(Affine chain, uint32_t, double base) const { return chain.apply(base).p; }

        // Optional indexes must agree with the original edge slots and row weights.
        template <bool Compact>
        IdxT lookup(const View<Compact>& vw, Span span, uint32_t w, uint64_t& slot) const {
            return vw.trans(span.node, w, &slot);
        }
        template <class Context>
        MknRow weights(const Context& ctx, uint32_t, const double* D) const { return ctx.weights(D); }
    };

    // A class layer changes only the distribution of the direct mass 1-gamma.
    // The bottom row instead refines the normalized continuation unigram.
    template <bool LOO>
    struct ClassRows : WordRows {
        const AnyGramModel& m;
        const ClassFold* fold;
        const uint32_t* doc;
        size_t pos;

        template <class Context>
        MknRow weights(const Context& ctx, uint32_t k, const double* D) const {
            if (k != 1) return ctx.weights(D);
            const auto& h = m.classes.hints[doc[pos - 1]];
            return {h.total, h.gamma, D};
        }
        double direct(Span span, uint64_t edge, uint32_t, Affine layer) const {
            if (pos <= span.depth) return layer.direct;
            const auto& index = m.classes;
            IdxT id;
            if (span.depth == 1) {
                id = index.hints[doc[pos - 1]].index;
                if (id == IdxT(-1)) return layer.direct;
            } else {
                if (!index.active.contains(span.node)) return layer.direct;
                id = IdxT(index.active.rank(span.node));
            }
            const auto& s = index.states[id];
            const auto g = index.labels[doc[pos - span.depth - 1]];
            const uint64_t bit = 1ULL << g;
            if (!(s.mask & bit)) return layer.direct;
            const auto r = index.row(s, bit);
            Votes votes{r.total, r.support, index.count(id, g, edge)};
            if constexpr (LOO) votes = fold->adjust(span.node, g, edge, votes);
            const auto mix = votes.posterior();
            return mix.keep * layer.direct + (1. - layer.keep) * mix.direct;
        }
        double finish(Affine chain, uint32_t y, double base) const {
            const auto& index = m.classes;
            const auto g = index.labels[doc[pos - 1]];
            if constexpr (LOO) chain.append(fold->root(m, g, y).posterior());
            else {
                const auto c = index.bottom[g * m.V + y];
                const auto r = index.roots[g];
                chain.append(c < 256 ? index.root_mix[256 * g + c] : Votes{r.total, r.support, c}.posterior());
            }
            return chain.apply(base).p;
        }
    };

    // Each span has at most one explicit MKN row, followed by a uniform interval.
    // A trace may need the source degree even when that interval is empty.
    template <bool Compact, bool LOO, class Rows, class Trace, class Visit>
    void walk_rows(const Statistics<Compact, LOO>& stats, Cursor& st, uint32_t next, int32_t order,
                   const Rows& rows, const Trace& trace, Visit visit) const {
        constexpr bool record = !std::is_null_pointer_v<Trace>;
        const auto& vw = stats.vw;
        bool raw = st.trim(vw, order);
        for (Cursor path = st; path.l; raw = false) {
            const auto span = path.pop(vw, raw);
            const auto [kind, v, lo, k] = span;
            if (!v) {
                if (next < V) visit(span, nullptr, raw ? MknRow{1, D_top[0], D_top} : MknRow{}, 1);
                continue;
            }
            const auto* nd = stats.correction(v);
            MknRow row;
            if (kind == Span::Raw) row = stats.top_weights(v, nd);

            bool need_degree = lo <= span.uniform_end();
            if constexpr (record) need_degree |= kind == Span::Continuation && trace.needs_source(k);
            uint32_t degree = 0;
            if (kind != Span::Raw || need_degree) {
                const auto ctx = stats.template context<record>(v, nd);
                if (kind == Span::Continuation) {
                    const auto* D = discounts_at(size_t(k) + 1);
                    if constexpr (LOO) row = ctx.weights(D);
                    else row = rows.weights(ctx, k, D);
                }
                if (need_degree) degree = ctx.degree();
            }
            visit(span, nd, row, degree);
        }
    }

    template <bool Compact, bool LOO, class Trace = std::nullptr_t, class Rows = WordRows>
    Prediction score_step(const Statistics<Compact, LOO>& stats, Cursor& st, uint32_t w, bool doc_start,
                          int32_t order, FoldTotals totals, Trace&& trace = nullptr, const Rows& rows = {}) const {
        constexpr bool record = !std::is_null_pointer_v<std::remove_reference_t<Trace>>;
        const auto& vw = stats.vw;
        const uint32_t next = st.leaf_next(vw);
        if (order == 1 || doc_start) {
            if (order != 1) st.apply_hits(stats, w, next, {});
            return {stats.empirical(w, totals), 1.0};
        }

        Hit hit;
        Affine chain;
        walk_rows(stats, st, next, order, rows, trace, [&](Span span, const ExclNode* nd, MknRow row, uint32_t degree) {
            const auto [kind, v, lo, k] = span;
            const auto hi = span.uniform_end();
            uint64_t slot = 0;
            const IdxT dst = v ? rows.lookup(vw, span, w, slot) : 0;
            const ExclNode* target = nullptr;
            const bool live = v ? stats.alive(dst, &target) : w == next;
            if (v && live) hit.record(dst, k, n_states);
            bool shifted = live;
            if (kind == Span::Raw) {
                chain = row.layer(v ? stats.raw_at(dst, nd, w) : uint64_t(live));
            } else if (v) {
                bool need_count = kind == Span::Continuation;
                if constexpr (record) need_count |= trace.needs_shifted();
                const IdxT count = live && need_count ? stats.cstar_at(LinkT(k), dst, target) : 0;
                shifted = count > 0;  // A live edge can have no left predecessor at the corpus boundary.
                if (row.total) {
                    auto layer = row.layer(count);
                    if (live) layer.direct = rows.direct(span, slot, w, layer);
                    chain.append(layer);
                    if constexpr (record) trace.record_layer(k, layer);
                }
                if constexpr (record) {
                    if (kind == Span::Continuation && trace.needs_source(k)) trace.record_source(k, degree, live);
                }
            }
            if (degree && lo <= hi) {
                chain.append_interval(interval_product(lo, hi), degree, live);
                if constexpr (record) trace.record_interval(*this, lo, hi, degree, live, shifted,
                                                            live && (v || stats.live_leaf(st.leaf_pos + 1)));
            }
        });
        const double base = stats.continuation(w, totals);
        if constexpr (record) trace.finish(stats, st, w, order, rows.finish({}, w, base));
        st.apply_hits(stats, w, next, hit);
        return {rows.finish(chain, w, base), chain.keep};
    }

    // [7.3] Document scoring and leave-one-out matching

    template <bool Compact, bool LOO, bool Classes>
    double score_doc(const Statistics<Compact, LOO>& stats, const uint32_t* doc, uint32_t length,
                     int32_t order, double* out, PrefixCache* cache, ClassFold* fold, MatchState* match = nullptr) const {
        if constexpr (Classes && LOO) fold->reset(stats, true);
        const FoldTotals totals = LOO ? stats.totals() : FoldTotals{};
        const uint32_t limit = PrefixCache::max_depth_for(order);
        if (cache) cache->reset();
        double sum = 0.0;
        Cursor st;
        for (uint32_t i = 0; i < length; ++i) {
            const uint32_t w = doc[i];
            const auto rows = [&] {
                if constexpr (Classes) return ClassRows<LOO>{{}, *this, fold, doc, i};
                else return WordRows{};
            }();
            const auto pred = score_step(stats, st, w, i == 0, order, totals, nullptr, rows);
            const double bits = token_bits(cache ? cache->mix_and_update(pred, doc, i, w, limit) : pred.p);
            if (out) out[i] = bits;
            sum += bits;
            if (match) match->record(i, st);
        }
        return sum;
    }

    template <bool Compact, bool Classes>
    double score_impl(
        const uint32_t* AG_RESTRICT tokens, const uint32_t* AG_RESTRICT lens, size_t n_docs, int32_t q_order,
        double loo_threshold, bool use_cache, int n_threads, double* AG_RESTRICT out_bits) const {
        const View<Compact> vw(*this);
        const bool loo = loo_threshold >= 0.0;
        Documents docs(tokens, lens, n_docs);
        docs.schedule();
        if (loo) {
            ensure_loo_meta(vw);
            detect_own_corpus(vw, docs, n_threads);
        }
        const bool fused = !q_order && loo_threshold > 0.0;
        std::vector<double> doc_bits(n_docs, 0.0);
        const size_t batch = loo ? 4 : 8;
        const int nt = worker_count((docs.nonempty.size() + batch - 1) / batch, n_threads);
        parallel_for(nt, nt, [&](size_t, size_t, int) {
            MatchState match;
            std::conditional_t<Classes, ClassFold, std::nullptr_t> scratch{};
            ClassFold* correction = nullptr;
            if constexpr (Classes) {
                correction = &scratch;
                if (loo && !classes.states.empty())
                    match.excluded.class_depth = q_order ? uint32_t(q_order - 2) : UINT32_MAX;
            }
            PrefixCache pc;
            PrefixCache* cache = use_cache ? &pc : nullptr;
            const Statistics<Compact, false> full{vw, nullptr};
            const Statistics<Compact, true> fold{vw, &match.excluded};
            docs.consume(batch, [&](size_t d) {
                const uint32_t* doc = docs[d];
                const uint32_t length = lens[d];
                double* out = out_bits ? out_bits + docs.offsets[d] : nullptr;
                if (std::any_of(doc, doc + length, [&](uint32_t w) { return w >= V; })) {
                    doc_bits[d] = -1.0;
                    return;
                }
                // At unbounded order a clean document needs only one pass for scoring and matching.
                auto score_full = [&](MatchState* trace) {
                    return score_doc<Compact, false, Classes>(full, doc, length, q_order, out, cache, correction, trace);
                };
                const bool matched = loo && select_fold(vw, docs, d, match, loo_threshold, n_threads, [&] {
                    if (fused) doc_bits[d] = score_full(&match);
                    else match.collect(vw, doc, length);
                });
                if (matched)
                    doc_bits[d] = score_doc<Compact, true, Classes>(fold, doc, length, q_order, out, cache, correction);
                else if (!fused) doc_bits[d] = score_full(nullptr);
            });
        });
        double total = 0.0;
        for (double bits : doc_bits) {
            if (bits < 0.0) return -1.0;
            total += bits;
        }
        return total;
    }

    double score_tokens(
        const uint32_t* tokens, const uint32_t* lens, size_t n_docs, int32_t q_order,
        double loo_threshold, bool use_cache, int n_threads, double* out_bits, bool use_cls = false) const override {
        auto run = [&](auto tag) {
            constexpr bool C = decltype(tag)::value;
            if (use_cls && q_order != 1 && classes.enabled())
                return score_impl<C, true>(tokens, lens, n_docs, q_order, loo_threshold, use_cache, n_threads, out_bits);
            return score_impl<C, false>(tokens, lens, n_docs, q_order, loo_threshold, use_cache, n_threads, out_bits);
        };
        return csr.local.active_ptr() ? run(std::true_type{}) : run(std::false_type{});
    }

    // [7.4] Full distributions and sampling

    template <bool Compact, class Rows = WordRows>
    double fill_next_probs(const View<Compact>& vw, Cursor st, bool doc_start, int32_t order,
                           double* out, const Rows& rows = {}) const {
        if (order == 1 || doc_start) {
            std::copy_n(p_emp.data(), V, out);
            return 1.0;
        }
        std::fill_n(out, V, 0.0);
        const Statistics<Compact, false> stats{vw, nullptr};
        const uint32_t next = st.leaf_next(vw);
        double prod = 1.0;
        walk_rows(stats, st, next, order, rows, nullptr, [&](Span span, const ExclNode*, MknRow row, uint32_t degree) {
            const auto [kind, v, lo, k] = span;
            const auto hi = span.uniform_end();
            const uint64_t begin = v ? vw.eoff(v) : 0;
            if (row.total) {
                // Scale once per unmodified row, preserving the distribution's multiplication order.
                const double scale = prod / double(row.total);
                if (!v) out[next] = row.mass(1);
                else for (uint64_t e = begin, end = vw.non_sep_end(v); e < end; ++e) {
                    const auto w = vw.etok(e);
                    const auto dst = vw.edst(e);
                    const auto count = kind == Span::Raw ? vw.occ_any(dst) : stats.cstar(LinkT(k), dst);
                    if constexpr (!std::is_same_v<Rows, WordRows>) {
                        if (kind == Span::Continuation) {
                            out[w] += prod * rows.direct(span, e, w, row.layer(count));
                            continue;
                        }
                    }
                    out[w] += scale * row.mass(count);
                }
                prod *= row.gamma;
            }
            if (degree && lo <= hi) {
                const double p = interval_product(lo, hi), share = prod * (1.0 - p) / double(degree);
                if (!v) out[next] += share;
                else for (uint64_t e = begin; e < begin + degree; ++e) out[vw.etok(e)] += share;
                prod *= p;
            }
        });
        for (uint32_t w = 0; w < V; ++w) out[w] = rows.finish({out[w], prod}, w, p1[w]);
        return prod;
    }

    static double rand_u01(uint64_t& s) {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return double((z ^ (z >> 31)) >> 11) * (1.0 / 9007199254740992.0);
    }

    template <bool Compact, class RowsAt = std::nullptr_t>
    int64_t sample_impl(
        const uint32_t* prefix, size_t prefix_len, size_t max_tokens, int32_t q_order,
        double temperature, int64_t eos_token, uint64_t seed, bool use_cache, double* out_probs,
        uint32_t* out_tokens, RowsAt rows_at = nullptr) const {
        constexpr bool custom = !std::is_null_pointer_v<RowsAt>;
        const bool remember = !out_probs && (custom || use_cache);
        const View<Compact> vw(*this);
        Cursor st;
        const uint32_t max_d = PrefixCache::max_depth_for(q_order);
        PrefixCache pc;
        std::vector<uint32_t> hist;
        if (remember) hist.reserve(prefix_len + max_tokens);
        // Only the global cursor has a finite horizon. Bind the rule to the full prefix.
        const size_t start = q_order > 0 && prefix_len > max_d ? prefix_len - max_d : 0;
        for (size_t i = 0; i < prefix_len; ++i) {
            if (prefix[i] >= V) return -1;
            if (i >= start) st.advance(vw, prefix[i], q_order);
            if (use_cache) pc.update_only(prefix, static_cast<uint32_t>(i), prefix[i], max_d);
            if (remember) hist.push_back(prefix[i]);
        }
        auto predict = [&](const uint32_t* history, size_t length, double* out) {
            const auto rows = [&] {
                if constexpr (custom) return rows_at(history, length);
                else return WordRows{};
            }();
            const double backoff = fill_next_probs(vw, st, !length, q_order, out, rows);
            if (use_cache) pc.mix_probs(backoff, history, uint32_t(length), max_d, V, out);
        };
        if (out_probs) {
            predict(prefix, prefix_len, out_probs);
            return 0;
        }
        std::vector<double> probs(V);
        uint64_t rng = seed;
        size_t gen = 0;
        for (; gen < max_tokens; ++gen) {
            predict(hist.data(), prefix_len + gen, probs.data());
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
            st.advance(vw, next_w, q_order);
            if (use_cache) pc.update_only(hist.data(), static_cast<uint32_t>(hist.size()), next_w, max_d);
            if (remember) hist.push_back(next_w);
        }
        return static_cast<int64_t>(gen);
    }

    int64_t sample(
        const uint32_t* prefix, size_t prefix_len, size_t max_tokens, int32_t q_order,
        double temperature, int64_t eos_token, uint64_t seed, bool use_cache, double* out_probs,
        uint32_t* out_tokens, bool use_cls = false) const override {
        auto run = [&](auto tag) {
            constexpr bool C = decltype(tag)::value;
            auto rows = [&](const uint32_t* history, size_t length) {
                return ClassRows<false>{{}, *this, nullptr, history, length};
            };
            if (use_cls && q_order != 1 && classes.enabled())
                return sample_impl<C>(prefix, prefix_len, max_tokens, q_order, temperature, eos_token,
                                      seed, use_cache, out_probs, out_tokens, rows);
            return sample_impl<C>(prefix, prefix_len, max_tokens, q_order, temperature, eos_token,
                                  seed, use_cache, out_probs, out_tokens);
        };
        return csr.local.active_ptr() ? run(std::true_type{}) : run(std::false_type{});
    }

    // ============================================================================
    // [8] Deletion perturbation
    // ============================================================================

    // [8.1] Candidate indexing and output gains

    // All candidates at a position share this pre-update snapshot.
    struct Target {
        const uint32_t* doc;
        uint32_t pos, word;
        bool has_next;
        Cursor ct;
        Prediction global{};
        double bits = 0.0;
        uint32_t count = 0, distinct = 0;
        PrefixGradient through{};
    };

    // A base rule receives the actual predecessor and target on each side of a split.
    // Original positions are shared; only piece and follower cuts belong to a candidate.
    struct BaseCut {
        enum Site { Original, Piece, Follower } site;
        uint32_t previous, word;
        uint32_t cid = UINT32_MAX, piece = 0;
        bool alive = false;
    };

    struct WordEdits {
        static constexpr bool changes_base = false, changes_cache = false;
    };

    struct BridgeDelta {
        double value = 0.0;
        bool shared = false;
    };

    // Whole-corpus lookups are shared across folds. Exclusion is applied only when reading them.
    struct CandidateIndex {
        const uint32_t *words, *pieces, *offsets;
        size_t size;
        std::vector<uint32_t> head, next;  // one-based links; zero ends a source's list
        std::vector<IdxT> root, pair_dst, suffix_dst;
        std::vector<BridgeDelta> first;
        struct Multiplicity { uint32_t total, previous; };
        std::vector<Multiplicity> mult;

        CandidateIndex(const uint32_t* w, const uint32_t* p, const uint32_t* off, size_t n)
            : words(w), pieces(p), offsets(off), size(n) {}

        uint32_t length(size_t c) const { return offsets[c + 1] - offsets[c]; }
        uint32_t shift(size_t c) const { return length(c) - 1; }
        const uint32_t* sequence(size_t c) const { return pieces + offsets[c]; }

        bool valid(uint32_t vocab) const {
            for (size_t c = 0; c < size; ++c) {
                if (words[c] >= vocab || offsets[c + 1] < offsets[c] || length(c) < 2) return false;
                for (uint32_t i = offsets[c]; i < offsets[c + 1]; ++i)
                    if (pieces[i] >= vocab) return false;
            }
            return true;
        }

        template <bool Compact>
        bool index_sources(const View<Compact>& vw) {
            head.assign(vw.m.V, 0);
            next.assign(size + 1, 0);
            root.resize(size);
            bool any = false;
            for (size_t c = 0; c < size; ++c) {
                const uint32_t w = words[c];
                root[c] = vw.root(w);
                if (!root[c]) continue;
                next[c + 1] = head[w];
                head[w] = static_cast<uint32_t>(c + 1);
                any = true;
            }
            return any;
        }

        void count_pieces() {
            mult.resize(offsets[size]);
            FlatMap<uint32_t, 64> counts;
            for (size_t c = 0; c < size; ++c) {
                if (!root[c]) continue;
                counts.clear();
                for (uint32_t i = offsets[c]; i < offsets[c + 1]; ++i)
                    mult[i].previous = counts.upsert(pieces[i])++;
                for (uint32_t i = offsets[c]; i < offsets[c + 1]; ++i)
                    mult[i].total = counts.get(pieces[i]);
            }
        }

        template <typename Fn>
        void for_distinct(size_t c, Fn visit) const {
            for (uint32_t i = offsets[c]; i < offsets[c + 1]; ++i)
                if (!mult[i].previous) visit(pieces[i], mult[i].total);
        }
    };

    template <bool Compact>
    void prepare_contexts(
        const View<Compact>& vw, CandidateIndex& splits, int32_t q_order, int n_threads) const {
        const Statistics<Compact, false> full{vw, nullptr};
        const size_t n = splits.offsets[splits.size];
        splits.pair_dst.resize(n);
        splits.suffix_dst.resize(n);
        splits.first.resize(n);
        parallel_for(splits.size, n_threads, [&](size_t lo, size_t hi, int) {
            for (size_t c = lo; c < hi; ++c) {
                const IdxT source = splits.root[c];
                if (!source) continue;
                const uint32_t start = splits.offsets[c], k = splits.length(c);
                const auto* seq = splits.sequence(c);
                for (uint32_t j = 1; j < k; ++j) {
                    if (IdxT prev = vw.root(seq[j - 1]))
                        splits.pair_dst[start + j] = full.next(prev, seq[j]);
                }
                // At t=0 every occurrence of a split shares the same pair of original rows.
                for (uint32_t m = 1; m < k; ++m) {
                    const uint32_t slot = start + m - 1;
                    const IdxT suffix = full.walk(0, seq + (k - m), m);
                    splits.suffix_dst[slot] = suffix;
                    if (q_order && m >= uint32_t(q_order)) continue;
                    if (!suffix || size_t(suffix) >= n_states || size_t(source) >= n_states) continue;
                    const bool raw = m + 1 == uint32_t(q_order);
                    splits.first[slot] = bridge_intersection(
                        full, suffix, source, m, raw, raw ? D_top : discounts_at(m + 1));
                }
            }
        });
    }

    struct DeletionGains {
        std::vector<double> left, right;
        std::vector<uint64_t> counts;

        explicit DeletionGains(size_t size) : left(size), right(size), counts(size) {}

        void add_to(double* out_left, double* out_right, uint64_t* out_counts) const {
            for (size_t c = 0; c < counts.size(); ++c) {
                out_left[c] += left[c];
                out_right[c] += right[c];
                out_counts[c] += counts[c];
            }
        }
    };

    // [8.2] Exact uncached unigram gains

    // At order one, every unchanged occurrence of x has the same probability ratio
    // within a fold. Pool by excluded count (or excluded length for clipped zeros).
    struct UnigramDeletion {
        using Histogram = std::unordered_map<uint64_t, uint64_t>;
        std::vector<Histogram> hist;
        std::vector<uint64_t> freq;
        uint32_t vocab;
        double eps;
        bool may_clip;

        template <bool Compact>
        void prepare(const View<Compact>& vw, const CandidateIndex& splits, int nt) {
            vocab = vw.m.V;
            eps = vw.m.eps;
            may_clip = eps <= kProbFloor * double(vw.m.loo_total_tokens) * splits.offsets[splits.size];
            freq.resize(vocab + 1);
            for (uint32_t x = 0; x < vocab; ++x)
                if (IdxT r = vw.root(x)) freq[x] = vw.occ_any(r);
            freq[vocab] = vw.m.loo_total_tokens;
            hist.resize(nt);
        }

        double base(uint32_t x, uint32_t excluded) const {
            return double(freq[x] - excluded) + (x == vocab ? eps * vocab : eps);
        }

        // An unseen token's effective numerator depends on the fold denominator.
        uint32_t unseen_bin(uint32_t x) const { return vocab + 1 + x; }
        double unseen_gain(double den, double new_den, double added) const {
            double next = std::log(std::max(eps, kProbFloor * new_den));
            if (added) return std::log(eps + added) - next;
            return next - std::log(std::max(eps, kProbFloor * den));
        }

        void accumulate(int tid, const FlatMap<uint32_t>& query, uint32_t length,
                        const FlatMap<uint32_t>& excluded, uint32_t removed,
                        const CandidateIndex& splits, DeletionGains& gains) {
            auto pool = [&](uint32_t x, uint32_t drop, uint32_t mass) {
                hist[tid][(uint64_t(x) << 32) | drop] += mass;
            };
            if (removed == freq[vocab]) {
                for (uint32_t j : query.used) {
                    for (uint32_t ch = splits.head[query.skey[j]]; ch; ch = splits.next[ch]) {
                        gains.counts[ch - 1] += query.sval[j];
                        gains.left[ch - 1] -= double(query.sval[j]) * splits.shift(ch - 1) * std::log2(vocab);
                    }
                }
                return;
            }
            pool(vocab, removed, length);
            const double den = base(vocab, removed);
            uint32_t unseen = 0;
            for (uint32_t j : query.used) {
                uint32_t x = query.skey[j], hits = query.sval[j], drop = excluded.get(x);
                if (may_clip && freq[x] == drop) {
                    pool(unseen_bin(x), removed, hits);
                    unseen += hits;
                } else pool(x, drop, hits);
            }
            if (unseen) pool(unseen_bin(vocab), removed, unseen);
            auto visit = [&](uint32_t w, uint32_t hits) {
                if (!splits.head[w]) return;
                double drop = excluded.get(w), f = double(freq[w]) - drop;
                for (uint32_t ch = splits.head[w]; ch; ch = splits.next[ch]) {
                    uint32_t c = ch - 1;
                    double s = splits.shift(c);
                    double new_den = den + s * f;
                    double l = token_bits((f + eps) / den);
                    double r = hits * std::log1p(s * freq[w] / den)
                             + (length - hits) * std::log1p(s * drop / new_den);
                    double pooled_den = den + s * freq[w];
                    if (unseen && drop)
                        r += unseen * (unseen_gain(den, new_den, 0) - unseen_gain(den, pooled_den, 0));
                    splits.for_distinct(c, [&](uint32_t x, uint32_t m) {
                        uint32_t ex = excluded.get(x);
                        double u = (x == w ? eps : base(x, ex)) + m * f;
                        l -= m * token_bits(u / new_den);
                        if (!drop || x == w) return;
                        if (may_clip && freq[x] == ex) {
                            double folded = f ? unseen_gain(den, new_den, m * f) : 0.0;
                            r += query.get(x) * (folded - unseen_gain(den, pooled_den, m * double(freq[w])));
                        } else r -= query.get(x) * std::log1p(m * drop / u);
                    });
                    gains.left[c] += hits * l;
                    gains.right[c] += r;
                    gains.counts[c] += hits;
                }
            };
            for (uint32_t j : query.used) {
                visit(query.skey[j], query.sval[j]);
            }
            if (&query != &excluded) {
                for (uint32_t j : excluded.used) {
                    uint32_t w = excluded.skey[j];
                    if (!query.get(w)) visit(w, 0);
                }
            }
        }

        void finish(const CandidateIndex& splits, int nt, double* right) {
            for (size_t t = 1; t < hist.size(); ++t)
                for (auto [key, mass] : hist[t]) hist[0][key] += mass;
            std::vector<std::vector<std::pair<double, double>>> bins((vocab + 1) * (may_clip ? 2 : 1));
            for (auto [key, mass] : hist[0]) {
                uint32_t x = uint32_t(key >> 32);
                bins[x].emplace_back(base(std::min(x, vocab), uint32_t(key)), double(mass));
            }
            auto gain = [&](uint32_t x, double increase, double extra) {
                double sum = 0.0;
                for (auto [u, mass] : bins[x]) sum += mass * std::log1p(increase / u);
                if (x == vocab) sum = -sum;
                if (may_clip) {
                    for (auto [z, mass] : bins[unseen_bin(x)])
                        sum += mass * unseen_gain(z, z + extra, x == vocab ? 0.0 : increase);
                }
                return sum;
            };
            parallel_for(splits.size, nt, [&](size_t lo, size_t hi, int) {
                for (size_t c = lo; c < hi; ++c) {
                    uint32_t w = splits.words[c];
                    double f = double(freq[w]);
                    if (!f) continue;
                    double extra = splits.shift(c) * f;
                    double g = gain(vocab, extra, extra);
                    splits.for_distinct(c, [&](uint32_t x, uint32_t m) {
                        if (x != w) g += gain(x, m * f, extra);
                    });
                    right[c] = (right[c] + g) / std::log(2.0);
                }
            });
        }
    };

    // [8.3] Left: predict each piece of the replacement

    static uint32_t est_cap(uint32_t c1, uint32_t c2, uint64_t parent_cs) {
        if (c1 == 0 || c2 == 0) return 0;
        const uint64_t population = std::max<uint64_t>({parent_cs, c1, c2});
        return uint32_t((uint64_t(c1) * c2 + population / 2) / population);
    }

    struct AncCache {
        struct Hop { IdxT node, first; uint32_t count, parent; bool hit; };
        Hop path[32];
        uint32_t size = 0;

        // Each piece visits a subsequence of the original suffix chain, longest first.
        const Hop* find(IdxT node, uint32_t& i) const {
            while (i < size && path[i].node != node) ++i;
            return i < size ? &path[i++] : nullptr;
        }
    };

    // Predict seq[j] given the history cursor and the first j pieces of this split.
    template <bool Compact, bool LOO, class Edits>
    Prediction del_score_step(
        const Statistics<Compact, LOO>& stats, const Cursor& st, const Target& x, const CandidateIndex& splits,
        uint32_t cid, uint32_t j, int32_t order, bool alive, uint32_t source_cs,
        std::unordered_map<IdxT, double>& raw_sd, AncCache& anc, FoldTotals totals, const Edits& edits) const {
        const auto& vw = stats.vw;
        const auto* seq = splits.sequence(cid);
        const uint32_t w = x.word, piece = seq[j];
        auto source_occ = [&] { return alive ? stats.occ(splits.root[cid]) : 0; };
        if (order == 1 || (!j && !x.pos)) {
            const uint32_t mult = splits.mult.empty()
                ? uint32_t(std::count(seq, seq + splits.length(cid), piece))
                : splits.mult[splits.offsets[cid] + j].total;
            const double added = double(source_occ());
            const double base = piece == w ? 0.0 : double(stats.occ(vw.root(piece)));
            return {empirical_base(base + mult * added, totals.tokens + splits.shift(cid) * added), 1.0};
        }

        const bool redirect = j == 0, same = redirect && piece == w;
        const uint32_t top = order ? uint32_t(order - 1) : UINT32_MAX;
        Affine chain;
        uint32_t k = st.l;
        IdxT cur = st.v_rep;

        // 1. The finite raw top combines h tokens of history with the last min(j, top) pieces.
        const uint32_t used = std::min(j, top), h = top - used;
        if (order && k >= h) {
            IdxT src = cursor_node(vw, st, h);
            if (h && !stats.alive(src)) src = 0;
            const IdxT dst = h && !src ? 0 : stats.walk(src, seq + (j - used), used);
            const auto row = stats.node_raw(clamp_len(vw, dst, top), top, piece, raw_sd);
            uint64_t incoming = 0;
            if (!same) {
                if (!h) incoming = source_occ();
                else if (size_t(src) >= n_states) incoming = st.leaf_next(vw) == w;
                else if (src) incoming = stats.occ(vw.trans(src, w), src, w);
            }
            const uint64_t total = redirect ? row.total : row.total + incoming;
            chain = row.edited(total, row.count + incoming, redirect ? incoming : 0, D_top).layer(D_top);
            step_below_top(vw, st, src, h, cur, k);
        }

        // Only contexts strictly inside the split have an exactly known predecessor.
        auto append_row = [&](IdxT node, uint32_t depth, uint32_t incoming, uint64_t population,
                              int known = -1) -> uint32_t {
            const double* D = discounts_at(size_t(depth) + 1);
            if (!node) {
                if (incoming) chain.append(CountRow{incoming, incoming, disc_of(incoming, D)}.layer(D));
                return 0;
            }
            if (known < 0) node = clamp_len(vw, node, depth);
            const auto row = stats.node_cont(node, depth, D);
            const uint32_t count = known < 0 ? stats.edge(node, depth, piece).count : uint32_t(known);
            const uint32_t overlap = depth < j
                ? uint32_t(incoming && stats.walk(0, seq + (j - depth - 1), depth + 2))
                : est_cap(count, incoming, population);
            const uint64_t merged = uint64_t(count) + incoming - overlap;
            const uint64_t total = redirect ? (row.total > overlap ? row.total - overlap : merged)
                                            : row.total + incoming - overlap;
            chain.append(row.target(count).edited(total, merged, redirect ? incoming : 0, D).layer(D));
            return row.degree;
        };
        auto interval = [&](uint32_t degree, bool hit, uint32_t lo, uint32_t hi) {
            if (degree) chain.append_interval(interval_product(lo, hi), degree, hit);
        };

        // 2. History-crossing contexts. A unique suffix has a single possible continuation.
        if (st.in_leaf && k > st.l_rep) {
            const size_t start = st.leaf_pos + 1;
            if (stats.live_leaf(st.leaf_pos) && start < corpus_len) {
                const bool source = vw.corpus_at(start) == w;
                const bool matched = start + j < corpus_len && vw.slice_equals(start, seq, j);
                const uint32_t next = matched ? vw.corpus_at(start + j) : V;
                if (source || next < V) {
                    const bool extra = j && source && next < V && next != piece;
                    interval(1 + extra, source || next == piece, st.l_rep + 1 + j, k + j);
                }
            }
            k = st.l_rep;
        }
        uint32_t index = 0;
        while (k && cur) {
            const IdxT link = IdxT(vw.link(cur));
            if (link) vw.prefetch_node(link);
            const uint32_t floor = uint32_t(vw.len(link));
            const bool longest = vw.len(cur) == LinkT(k);
            const uint32_t hi = k - longest;
            typename AncCache::Hop hop;
            int known = -1;
            if (const auto* cached = j ? anc.find(cur, index) : nullptr) {
                hop = *cached;
            } else {
                const auto source = stats.edge(cur, k, w, longest);
                const auto first = seq[0] == w ? source : stats.edge(cur, k, seq[0], longest && redirect);
                const uint32_t parent = source.count && first.dst ? uint32_t(stats.cstar(k - 1, cur)) : 0;
                hop = {cur, first.dst, source.count, parent, source.dst != 0};
                if (redirect) {
                    known = int(first.count);
                    if (anc.size < std::size(anc.path)) anc.path[anc.size++] = hop;
                }
            }
            IdxT dst = redirect ? cur : hop.first;
            if (j > 1 && dst) dst = stats.walk(dst, seq + 1, j - 1);
            if (dst || hop.hit) {
                uint32_t degree = 0;
                if (longest) degree = append_row(dst, k + j, same ? 0 : hop.count, hop.parent, known);
                if (hi > floor && redirect) {
                    if (!longest) degree = stats.node_cont(cur, hi, D_glob).degree;
                    if (!same && hop.first && hop.hit && degree > 1) --degree;
                    interval(degree, hop.first || hop.hit, floor + 1, hi);
                } else if (hi > floor) {
                    // The shifted interval can cross several states of the destination chain.
                    const uint32_t stop = floor + j;
                    uint32_t end = hi + j;
                    IdxT v = clamp_len(vw, dst, end);
                    while (end > stop) {
                        const IdxT below = v && size_t(v) < n_states ? IdxT(vw.link(v)) : 0;
                        const uint32_t lo = below ? std::max(uint32_t(vw.len(below)), stop) : stop;
                        const bool hit = v && stats.next(v, piece);
                        degree = stats.node_cont(v, end, D_glob).degree;
                        interval(degree + (hop.hit && !hit), hit || hop.hit, lo + 1, end);
                        end = lo;
                        v = below;
                    }
                }
            }
            cur = link;
            k = floor;
        }

        // 3. Suffixes contained in the split. The last pair also determines the unigram edit.
        const IdxT pair = splits.pair_dst[splits.offsets[cid] + j];
        const ExclNode* correction = nullptr;
        const bool pair_alive = j && stats.alive(pair, &correction);
        for (uint32_t m = std::min(j, top - 1); m; --m) {
            const uint32_t incoming = m == j ? source_cs : uint32_t(alive);
            if (m == 1) {
                const int count = pair_alive ? int(stats.cstar_at(1, pair, correction)) : 0;
                append_row(vw.root(seq[j - 1]), m, incoming, stats.active_vocab(), count);
            } else {
                append_row(stats.walk(0, seq + (j - m), m), m, incoming, stats.active_vocab());
            }
        }

        // 4. Continuation unigram base.
        uint32_t count = stats.root_continuations(piece);
        uint64_t total = totals.continuations;
        if (redirect && !same) {
            const uint32_t overlap = est_cap(count, source_cs, stats.active_vocab());
            count += source_cs - overlap;
            total = total > overlap ? total - overlap : count;
        } else if (j && alive && !pair_alive) {
            ++count;
            ++total;
        }
        double base = continuation_base(count, total);
        if constexpr (Edits::changes_base) {
            uint32_t prev = j ? seq[j - 1] : x.doc[x.pos - 1];
            if (!j && prev == w) prev = seq[splits.shift(cid)];
            const BaseCut cut{BaseCut::Piece, prev, piece, cid, j, alive};
            base = edits.base(stats, splits, cut, base);
        }
        return chain.apply(base);
    }

    // [8.4] Right: follower intersections and fold corrections

    struct BridgeBank {
        struct Cell {
            std::atomic<IdxT> base{0};
            IdxT source = 0;
            uint32_t depth = 0;
            bool shared = false;
            double value = 0.0;
        };
        std::vector<std::array<Cell, 4>> sets;

        explicit BridgeBank(size_t limit) {
            size_t n = 1;
            while (n <= limit / 2) n *= 2;
            if (limit) sets = std::vector<std::array<Cell, 4>>(n);
        }

        template <class Compute>
        inline BridgeDelta get(size_t hash, IdxT a, IdxT b, uint32_t m, Compute compute) {
            // Repeated states exclude both sentinels. A published slot is never overwritten.
            constexpr IdxT writing = std::numeric_limits<IdxT>::max();
            for (auto& cell : sets[hash & (sets.size() - 1)]) {
                IdxT tag = cell.base.load(std::memory_order_acquire);
                if (tag == a && cell.source == b && cell.depth == m)
                    return {cell.value, cell.shared};
                if (!tag && cell.base.compare_exchange_strong(tag, writing, std::memory_order_relaxed)) {
                    auto result = compute();
                    cell.source = b; cell.depth = m;
                    cell.shared = result.shared; cell.value = result.value;
                    cell.base.store(a, std::memory_order_release);
                    return result;
                }
            }
            return compute();
        }
    };

    struct BridgeMemo {
        BridgeBank* bank = nullptr;
        struct Entry {
            IdxT base = 0, source = 0;
            uint32_t depth = 0, cost = 0;
            size_t doc = SIZE_MAX;
            BridgeDelta global;
            double folded = 0.0;
        };
        struct Bucket { Entry recent, heavy; };
        std::vector<Bucket> rows;
        std::unordered_map<IdxT, double> raw_sd;
        const BridgeDelta* first = nullptr;
        size_t doc = 0;
    };

    template <bool Compact, bool LOO>
    BridgeDelta bridge_intersection(
        const Statistics<Compact, LOO>& stats, IdxT base, IdxT source, uint32_t m, bool raw,
        const double* D) const {
        const auto& vw = stats.vw;
        auto degree = [&](IdxT v) { return size_t(v) < n_states ? vw.deg_non_sep(v) : 1u; };
        const Statistics<Compact, false> full{vw, nullptr};
        const uint32_t da = degree(base), db = degree(source);
        const bool scan_base = da <= db;
        const IdxT small = scan_base ? base : source, large = scan_base ? source : base;
        BridgeDelta sum;
        auto visit = [&](IdxT u0, IdxT v0) {
            IdxT a = scan_base ? u0 : v0, b = scan_base ? v0 : u0;
            if (!a || !b) return;
            uint64_t x = raw ? stats.occ(a) : stats.cstar(m, a);
            uint64_t u = raw ? stats.occ(b) : stats.alive(b);
            if (x && u) {
                sum.value += merge_discount(x, u, D);
                sum.shared = true;
            }
        };
        if (size_t(small) < n_states) {
            uint64_t lo = vw.eoff(small), end = lo + std::min(da, db);
            if (size_t(large) < n_states && std::max(da, db) <= 16 * uint64_t(std::min(da, db))) {
                uint64_t p = vw.eoff(large), hi = p + std::max(da, db);
                for (uint64_t i = lo; i < end && p < hi; ++i) {
                    uint32_t y = vw.etok(i);
                    while (p < hi && vw.etok(p) < y) ++p;
                    if (p < hi && vw.etok(p) == y) visit(vw.edst(i), vw.edst(p++));
                }
            } else {
                for (uint64_t i = lo; i < end; ++i) visit(vw.edst(i), full.next(large, vw.etok(i)));
            }
        } else {
            size_t pos = size_t(small) - n_states + 1;
            const uint32_t w = pos < corpus_len ? vw.corpus_at(pos) : V;
            if (w < V) visit(small + 1, full.next(large, w));
        }
        return sum;
    }

    template <bool Compact, bool LOO>
    double bridge_delta(
        const Statistics<Compact, LOO>& stats, IdxT a, IdxT b, uint32_t m, uint32_t t, bool raw,
        const double* D, BridgeMemo& memo) const {
        const auto& vw = stats.vw;
        if (!a || !b) return 0.0;
        if (size_t(a) >= n_states || size_t(b) >= n_states)
            return bridge_intersection(stats, a, b, m, raw, D).value;
        // The query order is fixed per call. Depth distinguishes implicit contexts in one state.
        if (memo.rows.empty()) {
            size_t buckets = 1;
            const size_t limit = memo.bank ? 8192 : 16384;
            while (buckets < n_states && buckets < limit) buckets *= 2;
            memo.rows.resize(buckets);
        }
        uint64_t key = (uint64_t(a) << 32) ^ uint64_t(b) ^ (uint64_t(m) * 0x9e3779b97f4a7c15ULL);
        const size_t hash = FlatMap<uint64_t>::hash(key);
        auto& bucket = memo.rows[hash & (memo.rows.size() - 1)];
        auto match = [&](const auto& e) { return e.base == a && e.source == b && e.depth == m; };
        auto& slot = match(bucket.heavy) ? bucket.heavy : bucket.recent;
        if (!match(slot)) {
            if (slot.cost > bucket.heavy.cost) bucket.heavy = slot;
            slot.cost = t ? std::min(vw.deg_non_sep(a), vw.deg_non_sep(b)) : 0;
            slot.base = a; slot.source = b; slot.depth = m; slot.doc = SIZE_MAX;
            auto compute = [&] {
                return bridge_intersection(Statistics<Compact, false>{vw, nullptr}, a, b, m, raw, D);
            };
            if (!t) slot.global = memo.first[m - 1];
            else if (memo.bank && slot.cost >= 16) slot.global = memo.bank->get(hash, a, b, m, compute);
            else slot.global = compute();
        }
        if (!LOO || !slot.global.shared) return slot.global.value;
        if (slot.doc == memo.doc) return slot.folded;
        const Statistics<Compact, false> full{vw, nullptr};
        double value = slot.global.value;
        // J(A,B) -> J(A,B') -> J(A',B'): a follower touched on both sides is counted once.
        const auto* nb = stats.ex->find_node(b);
        if (!raw && nb && nb->delta_cached) {
            if (nb->lost_deg) stats.ex->for_changes(*nb, [&](const auto& e) {
                if (!e.lost) return;
                IdxT ay = vw.trans(a, e.tok);
                if (ay) value -= merge_discount(full.cstar(m, ay), 1, D);
            });
        } else if (nb) stats.ex->for_edges(*nb, [&](uint32_t y, uint32_t) {
            IdxT by = vw.trans(b, y);
            if (!by) return;
            uint64_t before = raw ? uint64_t(vw.occ_any(by)) : 1;
            uint64_t after = raw ? stats.occ(by) : stats.alive(by);
            if (before == after || after >= 3) return;
            IdxT ay = vw.trans(a, y);
            if (!ay) return;
            uint64_t x = raw ? uint64_t(vw.occ_any(ay)) : full.cstar(m, ay);
            value += merge_discount(x, after, D) - merge_discount(x, before, D);
        });
        const auto* na = stats.ex->find_node(a);
        if (!raw && na && na->delta_cached) {
            const bool longest = vw.len(a) == LinkT(m);
            stats.ex->for_changes(*na, [&](const auto& e) {
                if (!longest && !e.lost) return;
                if (!stats.alive(vw.trans(b, e.tok))) return;
                value += merge_discount(longest ? e.after : 0, 1, D)
                       - merge_discount(longest ? e.before : 1, 1, D);
            });
        } else if (na) stats.ex->for_edges(*na, [&](uint32_t y, uint32_t) {
            IdxT ay = vw.trans(a, y);
            if (!ay) return;
            uint64_t before = raw ? uint64_t(vw.occ_any(ay)) : full.cstar(m, ay);
            uint64_t after = raw ? stats.occ(ay) : stats.cstar(m, ay);
            if (before == after || after >= 3) return;
            IdxT by = vw.trans(b, y);
            if (!by) return;
            uint64_t u = raw ? stats.occ(by) : stats.alive(by);
            if (u) value += merge_discount(after, u, D) - merge_discount(before, u, D);
        });
        slot.doc = memo.doc;
        slot.folded = value;
        return value;
    }

    // [8.5] Right: restore the upper chain and insert bridge layers

    // Evaluate a restored bridge layer (suffix a_{k-j}..a_{k-1}.R_t) at post-deletion length m = t + j.
    // When advance_bc is non-null, advances *advance_bc by token z in place reusing the same lookup.
    template <bool Compact, bool LOO>
    Affine del_bridge_layer(
        const Statistics<Compact, LOO>& stats, const Cursor& bc, const Cursor& wc, uint32_t m,
        uint32_t t, uint32_t z, uint32_t wdeg, bool wz_alive, int32_t q_order, BridgeMemo& memo,
        Cursor* advance_bc = nullptr) const {
        const auto& vw = stats.vw;
        if (q_order >= 2 && m == static_cast<uint32_t>(q_order - 1)) {
            IdxT a = cursor_node(vw, bc, m), b = cursor_node(vw, wc, t + 1);
            const auto rv = stats.node_raw(a, m, z, memo.raw_sd);
            const auto rw = stats.node_raw(b, t + 1, z, memo.raw_sd);
            double sum = rv.discount_sum + rw.discount_sum;
            if (rv.total && rw.total) {
                // The target alone covers the intersection only if it exhausts one row.
                sum += (rv.count == rv.total || rw.count == rw.total)
                    ? merge_discount(rv.count, rw.count, D_top)
                    : bridge_delta(stats, a, b, m, t, true, D_top, memo);
            }
            if (advance_bc) advance_bc->l = 0;
            return CountRow{rv.total + rw.total, rv.count + rw.count, std::max(0.0, sum)}.layer(D_top);
        }
        const double* D = discounts_at(size_t(m) + 1);
        IdxT bnd = cursor_node(vw, bc, m);
        auto ci = stats.node_cont(bnd, m, D);
        const auto edge = ci.total ? stats.edge(bnd, m, z) : typename Statistics<Compact, LOO>::Edge{};
        if (advance_bc) *advance_bc = Cursor::exact(edge.dst, m + 1, n_states);
        const uint32_t cs0 = edge.count;
        const uint64_t count = uint64_t(cs0) + (wz_alive ? 1u : 0u);
        double sum = ci.discount_sum + D[0] * double(wdeg);
        if (ci.total && wdeg) {
            if ((wdeg == 1 && wz_alive) || (ci.degree == 1 && cs0)) {
                if (wz_alive && cs0) sum += merge_discount(cs0, 1, D);
            } else {
                sum += bridge_delta(stats, bnd, cursor_node(vw, wc, t + 1), m, t, false, D, memo);
            }
        }
        return CountRow{ci.total + wdeg, count, std::max(0.0, sum)}.layer(D);
    }

    // Affine map above depth t: shifted upper segment followed by the inserted bridge layers.
    template <bool Compact, bool LOO>
    Affine del_score_restored(
        const Statistics<Compact, LOO>& stats, const Cursor& st, const Cursor* bcs,
        uint32_t shift, uint32_t z, uint32_t t, IdxT w_root, bool w_alive, int32_t q_order,
        BridgeMemo& memo) const {
        const auto& vw = stats.vw;
        const uint32_t top = q_order ? uint32_t(q_order - 1) : UINT32_MAX;
        if (t >= top) return {};
        const uint32_t bridges = std::min(shift, top - t);
        Affine chain;
        uint32_t k = st.l;
        IdxT cur = st.v_rep;
        bool need_source = w_alive && k > t && t + 1 < top;
        uint32_t degree = 0;
        bool hit = false;

        // The raw top belongs either to the shifted chain or to the outermost bridge.
        if (q_order && top - t <= shift) {
            k = t;
        } else if (q_order && k >= top - shift) {
            const uint32_t depth = top - shift;
            const IdxT node = cursor_node(vw, st, depth);
            chain = stats.node_raw(node, depth, z, memo.raw_sd).layer(D_top);
            step_below_top(vw, st, node, depth, cur, k);
        }

        // Collect the source support at depth t+1 on the way down, if visited.
        const uint32_t floor = std::max(st.l_rep, t);
        if (st.in_leaf && k > floor) {
            const auto next = st.leaf_next(vw);
            const bool live = next < V && stats.live_leaf(st.leaf_pos);
            if (live) chain.append_interval(interval_product(floor + 1 + shift, k + shift), 1, next == z);
            if (need_source && floor == t) {
                degree = live;
                hit = live && next == z && stats.live_leaf(st.leaf_pos + 1);
                need_source = false;
            }
            k = floor;
        }
        while (k > t && cur) {
            const IdxT link = IdxT(vw.link(cur));
            if (link) vw.prefetch_node(link);
            const uint32_t below = uint32_t(vw.len(link));
            const bool longest = vw.len(cur) == LinkT(k);
            const double* D = longest ? discounts_at(size_t(k) + 1) : D_glob;
            const auto row = stats.node_cont(cur, k, D);
            const auto edge = stats.edge(cur, k, z);
            if (longest) chain.append(row.target(edge.count).layer(D));
            const uint32_t lo = std::max(below, t) + 1, hi = k - longest;
            if (lo <= hi && row.degree)
                chain.append_interval(interval_product(lo + shift, hi + shift), row.degree, edge.count > 0);
            if (need_source && below <= t) {
                degree = row.degree;
                hit = degree && edge.dst;
                need_source = false;
            }
            cur = link;
            k = below;
        }
        if (need_source) {
            const IdxT src = t ? cursor_node(vw, st, t + 1) : w_root;
            degree = stats.node_cont(src, t + 1, D_glob).degree;
            hit = degree && stats.next(src, z);
        }
        for (uint32_t j = bridges; j; --j)
            chain.append(del_bridge_layer(stats, bcs[j - 1], st, t + j, t, z, degree, hit, q_order, memo));
        return chain;
    }

    // [8.6] Document-wide effects beyond the bridge window

    struct PrefixReplay {
        struct PrefixCut { PrefixGradient through; int32_t delta; };
        struct ActiveEntry { uint32_t cid, mult, next; };

        const CandidateIndex& splits;
        std::vector<double>& right;
        const uint32_t limit;
        PrefixCache cache;
        std::vector<PrefixCache::Layer> path;
        FlatMap<uint32_t, 64> union_scratch;
        std::vector<PrefixCut> cuts;
        FlatMap<uint32_t> active_head;
        std::vector<ActiveEntry> active_pool;
        PrefixGradient before;

        PrefixReplay(const CandidateIndex& splits, DeletionGains& gains, int32_t order, bool enabled)
            : splits(splits), right(gains.right), limit(PrefixCache::max_depth_for(order)),
              cuts(enabled ? splits.size : 0) {}

        void reset() {
            cache.reset();
            active_head.clear();
            active_pool.clear();
            before = {};
            // Each cut is overwritten on its source's first occurrence, before any read.
        }

        template <class Edits>
        void score_prefix(Target& x, const Edits& edits) {
            x.count = cache.uni_count(x.word);
            x.distinct = cache.uni_distinct();
            const auto root = CacheMix::unigram(x.global.backoff, x.pos, x.distinct);
            const double r = root.apply(x.global.p, x.count);
            const auto out = cache.query_only(r, CacheMix::gate(x.global.backoff), x.doc, x.pos,
                                              x.word, limit, path);
            x.bits = out.bits;
            const auto grad = root.prefix_gradient(x.global, x.distinct, r, out);
            x.through = {before.length_cost + grad.length_cost, before.support_gain + grad.support_gain};

            for (uint32_t e = active_head.get(x.word); e; e = active_pool[e - 1].next) {
                const auto& entry = active_pool[e - 1];
                const uint32_t cid = entry.cid;
                const double added = double(entry.mult) * cache.uni_count(splits.words[cid]);
                right[cid] += root.hit_gain(x.count, added, out);
                if (!x.count) {
                    // The added type remains new through this prediction, not the next one.
                    auto& cut = cuts[cid];
                    right[cid] += x.through.support_gain - cut.through.support_gain;
                    --cut.delta;
                }
            }
            if constexpr (Edits::changes_cache) {
                if (x.pos && limit) {
                    PairRow row{};
                    if (path.size() > 1) {
                        const auto& nd = cache.nodes[path[1].node - 1];
                        row = {double(nd.Z), double(path[1].count), nd.U};
                    }
                    const PairResponse response{row, r, CacheMix::gate(x.global.backoff), limit, out};
                    edits.feedback(x, cache, response, right);
                }
            }
        }

        // Both source positions belong to the left gain. Charge only the open interval.
        void close_interval(uint32_t cid, uint32_t count) {
            const auto& cut = cuts[cid];
            right[cid] += cut.delta * (before.support_gain - cut.through.support_gain)
                        - double(splits.shift(cid)) * count * (before.length_cost - cut.through.length_cost);
        }

        void activate(uint32_t cid, const Target& x, uint32_t distinct_after) {
            cuts[cid].delta = int32_t(distinct_after) - int32_t(x.distinct) - 1;
            splits.for_distinct(cid, [&](uint32_t piece, uint32_t mult) {
                if (piece == x.word) return;
                auto& head = active_head.upsert(piece);
                active_pool.push_back({cid, mult, head});
                head = static_cast<uint32_t>(active_pool.size());
            });
        }

        // At cut j, seq[j-1] predicts seq[j] or, when j == length, the first follower.
        template <class Edits>
        std::optional<PairRow> pair(const Edits& edits, const Target& x, uint32_t cid, uint32_t j) {
            if constexpr (Edits::changes_cache) {
                if (j) return edits.pair(cache, splits, x, cid, j, union_scratch);
            }
            return {};
        }

        template <class Edits, class Predict>
        double split_bits(const Target& x, uint32_t cid, const Edits& edits, Predict predict) {
            const uint32_t* seq = splits.sequence(cid);
            uint64_t length = x.pos + uint64_t(splits.shift(cid)) * x.count;
            uint32_t distinct = x.distinct;
            if (x.count) {
                close_interval(cid, x.count);
                distinct = uint32_t(int64_t(distinct) + cuts[cid].delta);
            }
            cuts[cid].through = x.through;

            double bits = 0.0;
            for (uint32_t j = 0; j < splits.length(cid); ++j) {
                const auto global = predict(j);
                const auto [total, prev] = splits.mult[splits.offsets[cid] + j];
                const uint64_t count = (seq[j] == x.word ? 0u : cache.uni_count(seq[j]))
                                     + uint64_t(total) * x.count + prev;
                double p = CacheMix::unigram(global.backoff, length, distinct).apply(global.p, count);
                if (limit) p = cache.split_suffix(path, x.doc, x.pos, seq, j, x.count,
                                                   limit, p, CacheMix::gate(global.backoff), pair(edits, x, cid, j));
                bits += token_bits(p);
                ++length;
                if (!count) ++distinct;
            }
            if (!x.count) activate(cid, x, distinct);
            return bits;
        }

        template <class Edits>
        double bridge(const Target& x, uint32_t cid, uint32_t t, Prediction restored, const Edits& edits) {
            const double b = restored.backoff;
            const double r = CacheMix::unigram(b, x.pos, x.distinct).apply(restored.p, x.count);
            const auto k = splits.length(cid);
            return cache.bridge(path, t, splits.sequence(cid), k, x.word, limit,
                                r, CacheMix::gate(b), union_scratch, pair(edits, x, cid, t ? 0 : k));
        }

        void commit(const Target& x) {
            before = x.through;
            cache.update_only(x.doc, x.pos, x.word, limit);
        }

        void finish() {
            for (uint32_t slot : cache.uni_idx.used) {
                const uint32_t w = cache.uni_idx.skey[slot];
                for (uint32_t ch = splits.head[w]; ch; ch = splits.next[ch])
                    close_interval(ch - 1, cache.uni_idx.sval[slot]);
            }
        }
    };

    // [8.6.1] Fixed-class perturbation: correct the base at all three cuts. The
    // higher-order allocation is frozen; the original word bridges carry the change.
    struct ClassEdits {
        static constexpr bool changes_base = true, changes_cache = true;
        ClassFold fold;
        struct Rival { uint32_t source, cid, next; double share; };
        FlatMap<uint32_t, 64> heads;
        std::vector<Rival> rivals;

        template <class Stats>
        void reset(const Stats& stats) {
            fold.reset(stats, false);
            heads.clear();
            rivals.clear();
        }

        template <class Stats>
        double base(const Stats& stats, const CandidateIndex& splits, BaseCut cut, double p) const {
            const auto& m = stats.vw.m;
            const auto g = m.classes.labels[cut.previous];
            auto r = fold.root(m, g, cut.word);
            if (cut.site == BaseCut::Piece && cut.alive && cut.word != splits.words[cut.cid]) {
                if (!cut.piece) {
                    const auto n = fold.root(m, g, splits.words[cut.cid]).count;
                    const auto shared = est_cap(r.count, n, fold.members[g]);
                    r.total -= shared;
                    if (r.count && n) --r.support;
                    r.count += n - shared;
                } else if (!stats.alive(splits.pair_dst[splits.offsets[cut.cid] + cut.piece])) {
                    ++r.total;
                    if (!r.count++) ++r.support;
                }
            }
            return r.posterior().apply(p).p;
        }

        // The expanded prefix changes both endpoints of old pairs. Insert the
        // internal pairs of every completed split and of the current partial split.
        std::optional<PairRow> pair(const PrefixCache& cache, const CandidateIndex& splits, const Target& x,
                                    uint32_t cid, uint32_t j, FlatMap<uint32_t, 64>& scratch) const {
            if (splits.mult[splits.offsets[cid] + j - 1].total <= 1) return {};
            const auto* seq = splits.sequence(cid);
            const auto k = splits.length(cid), w = splits.words[cid], h = seq[j - 1];
            const auto y = j == k ? x.word : seq[j];
            if (j == k) j = 0;
            const auto prev = x.pos ? (x.doc[x.pos - 1] == w ? seq[k - 1] : x.doc[x.pos - 1]) : UINT32_MAX;
            const auto a = cache.trie_edge.get(cache.make_key(0, h));
            const auto b = h == seq[k - 1] ? cache.trie_edge.get(cache.make_key(0, w)) : 0;
            auto hits = [&](uint32_t t) {
                return (a ? cache.foll_count(a, t) : 0) + (b ? cache.foll_count(b, t) : 0);
            };
            uint32_t u = cache.union_size(a, b, scratch);
            double z = (a ? cache.nodes[a - 1].Z : 0.) + (b ? cache.nodes[b - 1].Z : 0.);
            double c = hits(y);
            const auto moved = hits(w), cw = cache.uni_count(w);
            if (moved) --u;
            scratch.clear();
            auto insert = [&](uint32_t t, uint32_t n) {
                if (!n) return;
                if (!hits(t)) {
                    auto& seen = scratch.upsert(t);
                    if (!seen) ++u;
                    seen = 1;
                }
                z += n;
                if (t == y) c += n;
            };
            z -= moved;
            insert(seq[0], moved + (j && prev == h));
            for (uint32_t t = 1; t < k; ++t) if (seq[t - 1] == h) insert(seq[t], cw + (t < j));
            return PairRow{z, c, u};
        }

        // A new first pair competes with existing followers of the first piece.
        // Only the excess over the old parent frequency is charged to that pair.
        template <class Stats>
        void activate(const Stats& stats, const CandidateIndex& splits, uint32_t cid) {
            const auto start = splits.offsets[cid];
            if (splits.mult[start].total != 1 || splits.pair_dst[start + 1]) return;
            const auto a = splits.pieces[start], w = splits.words[cid];
            const auto n = stats.occ(splits.root[cid]), m = stats.occ(stats.vw.root(a));
            if (n <= m || !m) return;
            auto& head = heads.upsert(a);
            rivals.push_back({w, cid, head, double(n - m) / n});
            head = uint32_t(rivals.size());
        }
        void feedback(const Target& x, const PrefixCache& cache, const PairResponse& response,
                      std::vector<double>& right) const {
            if (rivals.empty()) return;
            for (auto e = heads.get(x.doc[x.pos - 1]); e; e = rivals[e - 1].next) {
                const auto& rival = rivals[e - 1];
                if (rival.source == x.word) continue;
                auto row = response.row;
                row.total += cache.uni_count(rival.source);
                ++row.support;
                right[rival.cid] += rival.share * response.gain(row);
            }
        }
    };

    // [8.7] One scan for all active candidates in a document

    template <bool Compact, bool LOO, class Edits = WordEdits>
    struct DeletionScan {
        Edits edits;
        double base_delta = 0.0;

        struct PendingBridge {
            uint32_t pos, cid;
            size_t offset;
            bool alive;
        };

        const AnyGramModel& model;
        const Statistics<Compact, LOO> stats;
        const CandidateIndex& splits;
        DeletionGains& gains;
        const int32_t order;
        const bool use_cache;
        BridgeMemo memo;
        StepOut step;
        PrefixReplay prefix;
        std::vector<PendingBridge> pending;
        std::array<std::vector<Cursor>, kDeleteHorizon> windows;

        DeletionScan(const View<Compact>& vw, const ExclTable* ex, const CandidateIndex& splits,
                     DeletionGains& gains, int32_t order, bool use_cache, BridgeBank& bank, const Edits& rule)
            : edits(rule), model(vw.m), stats{vw, ex}, splits(splits), gains(gains), order(order), use_cache(use_cache),
              step(order, memo.raw_sd), prefix(splits, gains, order, use_cache) {
            if (!bank.sets.empty()) memo.bank = &bank;
        }

        Prediction restore(const Target& x, const PendingBridge& event, uint32_t t,
                           Cursor* cursors, bool more) {
            const uint32_t cid = event.cid, shift = splits.shift(cid);
            memo.first = splits.first.data() + splits.offsets[cid];
            Affine chain;
            if (step.use_up1 && shift == 1) {
                const auto up = step.upper_at(t);
                chain = up.upper;
                chain.append(model.del_bridge_layer(
                    stats, cursors[0], x.ct, t + 1, t, x.word, event.alive ? up.wdeg : 0,
                    event.alive && up.wz, order, memo, more ? cursors : nullptr));
            } else {
                chain = model.del_score_restored(
                    stats, x.ct, cursors, shift, x.word, t, splits.root[cid], event.alive, order, memo);
                if (more) {
                    for (uint32_t j = 0; j < shift; ++j)
                        if (cursors[j].l) cursors[j].extend_exact(stats, x.word);
                }
            }
            if constexpr (Edits::changes_base) {
                if (!t) {
                    const BaseCut cut{BaseCut::Follower, splits.sequence(cid)[shift], x.word, cid, 0, event.alive};
                    return chain.apply(edits.base(stats, splits, cut, step.tail[0].p));
                }
                return step.restore(chain, t).shift_base(base_delta);
            }
            return step.restore(chain, t);
        }

        void score_right(const Target& x) {
            size_t kept = 0;
            for (const auto event : pending) {
                const uint32_t cid = event.cid;
                if (splits.words[cid] == x.word) continue;
                const uint32_t t = x.pos - event.pos - 1;
                Cursor* cursors = windows[event.pos % kDeleteHorizon].data() + event.offset;
                // The immediate predecessor can change even if both word histories miss.
                bool global = x.ct.l > t || (Edits::changes_base && !t);
                for (uint32_t j = 0; j < splits.shift(cid) && !global; ++j) global = cursors[j].l != 0;
                // The path includes depth zero. Its match depth can grow by at most one, just like t.
                if (!global && (!use_cache || t >= prefix.path.size())) continue;
                const bool more = t + 1 < step.max_tail && x.has_next;
                if (more) pending[kept++] = event;

                const auto restored = global ? restore(x, event, t, cursors, more) : x.global;
                const double p = use_cache ? prefix.bridge(x, cid, t, restored, edits) : restored.p;
                gains.right[cid] += x.bits - token_bits(p);
            }
            pending.resize(kept);
        }

        void open_window(std::vector<Cursor>& window, uint32_t pos, uint32_t cid, bool alive) {
            // The next split of the same source may reallocate this slot. Keep offsets, not pointers.
            pending.push_back({pos, cid, window.size(), alive});
            for (uint32_t j = 0; j < splits.shift(cid); ++j) {
                const IdxT dst = splits.suffix_dst[splits.offsets[cid] + j];
                window.push_back(Cursor::exact(stats.alive(dst) ? dst : 0, j + 1, stats.vw.S_rep));
            }
        }

        void score_left(const Target& x, FoldTotals totals) {
            const uint32_t head = splits.head[x.word];
            const uint32_t w_rcs = stats.root_continuations(x.word);
            const bool alive = stats.alive(splits.root[head - 1]);
            auto& window = windows[x.pos % kDeleteHorizon];
            window.clear();
            for (uint32_t ch = head; ch; ch = splits.next[ch]) {
                const uint32_t cid = ch - 1;
                ++gains.counts[cid];
                if (step.max_tail && x.has_next) open_window(window, x.pos, cid, alive);
                const auto* seq = splits.sequence(cid);
                const Cursor* history = &x.ct;
                Cursor rebuilt;
                if constexpr (Edits::changes_base) {
                    // Adjacent copies of an absent source share the previous replacement as history.
                    if (!alive && x.pos && x.doc[x.pos - 1] == x.word) {
                        for (uint32_t k = 0; k < splits.length(cid); ++k) rebuilt.advance(stats, seq[k], order);
                        history = &rebuilt;
                    }
                }
                AncCache anc;
                auto predict = [&](uint32_t j) {
                    return model.del_score_step(stats, *history, x, splits, cid, j, order, alive, w_rcs,
                                                memo.raw_sd, anc, totals, edits);
                };
                double cost = 0.0;
                if (use_cache) {
                    if constexpr (Edits::changes_cache) {
                        if (!x.count) edits.activate(stats, splits, cid);
                    }
                    cost = prefix.split_bits(x, cid, edits, predict);
                } else for (uint32_t j = 0; j < splits.length(cid); ++j) cost += token_bits(predict(j).p);
                gains.left[cid] += x.bits - cost;
            }
        }

        void run(size_t d, const uint32_t* doc, uint32_t length, uint32_t first_src) {
            const auto totals = stats.totals();
            memo.doc = d;
            if constexpr (Edits::changes_base || Edits::changes_cache) edits.reset(stats);
            pending.clear();
            if (use_cache) prefix.reset();
            Cursor st;
            for (uint32_t i = 0; i < length; ++i) {
                const uint32_t w = doc[i];
                if (i < first_src || (!use_cache && pending.empty() && !splits.head[w])) {
                    st.advance(stats, w, order);
                    if (use_cache) prefix.cache.update_only(doc, i, w, prefix.limit);
                    continue;
                }

                Target x{doc, i, w, i + 1 < length, st};
                x.global = pending.empty()
                    ? model.score_step(stats, st, w, i == 0, order, totals)
                    : model.score_step(stats, st, w, i == 0, order, totals, StepTrace(step));
                if constexpr (Edits::changes_base) {
                    if (i) {
                        const BaseCut cut{BaseCut::Original, doc[i - 1], w};
                        const double p = pending.empty() ? stats.continuation(w, totals) : step.tail[0].p;
                        base_delta = edits.base(stats, splits, cut, p) - p;
                        x.global = x.global.shift_base(base_delta);
                    }
                }
                if (use_cache) prefix.score_prefix(x, edits);
                else x.bits = token_bits(x.global.p);

                // At distance eight the old and new sources share a ring slot. Consume it first.
                score_right(x);
                if (splits.head[w]) score_left(x, totals);
                if (use_cache) prefix.commit(x);
            }
            if (use_cache) prefix.finish();
        }
    };

    // [8.8] Parallel scoring and reduction across documents

    template <bool Compact, bool LOO, class Edits = WordEdits>
    int score_delete_words_impl(
        const uint32_t* tokens, const uint32_t* lens, size_t n_docs, const uint32_t* cand_w,
        const uint32_t* split_toks, const uint32_t* split_offs, size_t n_cands, int32_t q_order,
        double loo_threshold, bool use_cache, int n_threads, double* out_left, double* out_right,
        uint64_t* out_counts, const Edits& rule = {}) const {
        const View<Compact> vw(*this);
        ensure_loo_meta(vw);
        std::fill_n(out_left, n_cands, 0.0);
        std::fill_n(out_right, n_cands, 0.0);
        std::fill_n(out_counts, n_cands, uint64_t(0));

        CandidateIndex splits(cand_w, split_toks, split_offs, n_cands);
        if (!splits.valid(V)) return -1;
        if (n_docs == 0) return 0;

        Documents docs(tokens, lens, n_docs);
        if (!docs.valid(V, n_threads)) return -1;
        if (!splits.index_sources(vw)) return 0;
        docs.schedule();
        if (docs.nonempty.empty()) return 0;
        if constexpr (LOO) detect_own_corpus(vw, docs, n_threads);
        const bool own_corpus = docs.own_corpus();

        const int nt = worker_count(docs.nonempty.size(), n_threads);
        const bool exact_uni = q_order == 1 && !use_cache;
        UnigramDeletion uni{};
        if (exact_uni || use_cache) splits.count_pieces();
        if (exact_uni) uni.prepare(vw, splits, nt);
        if (q_order != 1) prepare_contexts(vw, splits, q_order, n_threads);

        std::vector<DeletionGains> partial;
        partial.reserve(nt);
        for (int t = 0; t < nt; ++t) partial.emplace_back(n_cands);
        const size_t limit = std::min<size_t>(std::min(nt, 32) * 8192, docs.total() / 64);
        BridgeBank bank(StepOut::horizon(q_order) > 1 && nt > 1 && n_states > 8192 ? limit : 0);

        parallel_for(nt, nt, [&](size_t tid, size_t, int) {
            auto& gains = partial[tid];
            FlatMap<uint32_t> query_counts;
            MatchState match;
            auto& ex = match.excluded;
            DeletionScan<Compact, LOO, Edits> scan(vw, LOO ? &ex : nullptr, splits, gains, q_order,
                                                   use_cache, bank, rule);
            docs.consume(4, [&](size_t d) {
                const uint32_t* doc = docs[d];
                const uint32_t L = docs.lens[d];
                uint32_t first_src = 0;
                // Exact unigram gains include a count shift even in documents without a source.
                if (!exact_uni) {
                    while (first_src < L && !splits.head[doc[first_src]]) ++first_src;
                    if (first_src == L) return;
                }
                if constexpr (LOO) {
                    if (!(own_corpus && exact_uni))
                        select_fold(vw, docs, d, match, loo_threshold, n_threads,
                                    [&] { match.collect(vw, doc, L); });
                }
                if (exact_uni) {
                    query_counts.clear();
                    for (uint32_t i = 0; i < L; ++i) ++query_counts.upsert(doc[i]);
                    uni.accumulate(tid, query_counts, L, own_corpus ? query_counts : ex.uni_cnt,
                                   own_corpus ? L : ex.excl_len, splits, gains);
                    return;
                }
                scan.run(d, doc, L, first_src);
            });
        });
        for (const auto& gains : partial) gains.add_to(out_left, out_right, out_counts);
        if (exact_uni) uni.finish(splits, nt, out_right);
        return 0;
    }

    int score_delete_words(
        const uint32_t* tokens, const uint32_t* lens, size_t n_docs, const uint32_t* cand_w,
        const uint32_t* split_toks, const uint32_t* split_offs, size_t n_cands, int32_t q_order,
        double loo_threshold, bool use_cache, int n_threads, double* out_left, double* out_right,
        uint64_t* out_counts, bool use_cls = false) override {
        auto run = [&](auto comp_tag, auto loo_tag) {
            constexpr bool C = decltype(comp_tag)::value, LOO = decltype(loo_tag)::value;
            if (use_cls && q_order != 1 && classes.enabled())
                return score_delete_words_impl<C, LOO, ClassEdits>(
                    tokens, lens, n_docs, cand_w, split_toks, split_offs, n_cands, q_order,
                    loo_threshold, use_cache, n_threads, out_left, out_right, out_counts);
            return score_delete_words_impl<C, LOO>(
                tokens, lens, n_docs, cand_w, split_toks, split_offs, n_cands, q_order,
                loo_threshold, use_cache, n_threads, out_left, out_right, out_counts);
        };
        const bool comp = csr.local.active_ptr() != nullptr;
        return (loo_threshold >= 0.0)
                   ? (comp ? run(std::true_type{}, std::true_type{}) : run(std::false_type{}, std::true_type{}))
                   : (comp ? run(std::true_type{}, std::false_type{}) : run(std::false_type{}, std::false_type{}));
    }

};

#undef AG_RESTRICT

// ============================================================================
// [9] Public API
// ============================================================================

// [9.1] Build and query order dispatch

// Smooth 4-tier per-field index width dispatch (zero 64-bit memory cliff):
//   Tier 0 (M < 2^31 - 64, ~0-10 GB):      IdxT=u32, PosT=u32, StateT=u32, EdgeT=u32 (~37 B/tok)
//   Tier 1 (M < 2^32 - 64, ~10-20 GB):     IdxT=u64, PosT=u32, StateT=u32, EdgeT=U40 (~38 B/tok)
//   Tier 2 (M >= 2^32, S_rep < 2^32 - 1):  IdxT=u64, PosT=U40, StateT=u32, EdgeT=U40 (~39 B/tok, up to ~60 GB)
//   Tier 3 (S_rep >= 2^32 - 1, up to 5TB): IdxT=u64, PosT=U40, StateT=U40, EdgeT=U40 (~41 B/tok)
ModelBase* fit_dispatch(const uint32_t* tokens, const uint32_t* lens, size_t n_docs,
                        uint32_t vocab_size, int32_t order, double m_prior, double eps,
                        int n_threads, int verbose, bool trainer_mode, int forced_tier = -1) {
    const Documents docs(tokens, lens, n_docs);
    const size_t M = docs.total() + n_docs + 1;
    if (M >= (1ULL << 40) - 64 || forced_tier > 3) return nullptr;
    int tier = forced_tier;
    if (tier < 0) {
        if (M < (1ULL << 31) - 64) tier = 0;
        else if (M < (1ULL << 32) - 64) tier = 1;
        else if (M < 11000000000ULL) tier = 2;  // Repeated states usually still fit in 32 bits.
        else tier = 3;
    }
    constexpr decltype(&fit_impl<uint32_t>) builders[] = {
        fit_impl<uint32_t, uint32_t, uint32_t>,
        fit_impl<uint64_t, uint32_t, uint32_t>,
        fit_impl<uint64_t, U40, uint32_t>,
        fit_impl<uint64_t, U40, U40>,
    };
    bool overflow = false;
    auto build = [&](int width) {
        return builders[width](docs, vocab_size, order, m_prior, eps, n_threads, verbose,
                               trainer_mode, &overflow, nullptr);
    };
    auto* model = build(tier);
    if (overflow && forced_tier < 0 && (tier == 0 || tier == 2)) return build(tier + 1);
    return model;
}

int32_t resolve_query_order(ModelBase* m, int32_t query_order, int n_threads, double loo = -1.0) {
    if (!m || query_order < 0 || !std::isfinite(loo) || loo > 1.0) return -1;
    if (query_order >= 2) m->prepare_top(query_order, clamp_threads(n_threads));
    return query_order;
}

}  // namespace

// [9.2] C entry points. The fit order slot is retained for ABI compatibility only.

extern "C" {

AG_API void* ag_fit(const uint32_t* tokens, const uint32_t* lens, size_t n_docs, uint32_t vocab_size,
                    int32_t order, double m_prior, double eps, int n_threads, int verbose) {
    return fit_dispatch(tokens, lens, n_docs, vocab_size, order, m_prior, eps, n_threads, verbose,
                        false);
}

AG_API void* ag_fit_trainer(const uint32_t* tokens, const uint32_t* lens, size_t n_docs,
                            uint32_t vocab_size, int32_t order, double m_prior, double eps,
                            int n_threads, int verbose) {
    return fit_dispatch(tokens, lens, n_docs, vocab_size, order, m_prior, eps, n_threads, verbose,
                        true);
}

// Query options: bit 0 = online cache, bit 1 = class-conditioned rows.
AG_API int ag_score_delete_words_ex(void* handle, const uint32_t* tokens, const uint32_t* lens,
                                   size_t n_docs, const uint32_t* cand_w, const uint32_t* split_toks,
                                   const uint32_t* split_offs, size_t n_cands, int32_t query_order,
                                   double loo_threshold, int n_threads, double* out_left, double* out_right,
                                   uint64_t* out_counts, int options) {
    auto* m = static_cast<ModelBase*>(handle);
    const int32_t order = resolve_query_order(m, query_order, n_threads, loo_threshold);
    if (order < 0 || (options & ~3)) return -1;
    return m->score_delete_words(tokens, lens, n_docs, cand_w, split_toks, split_offs, n_cands,
                                 order, loo_threshold, options & 1, clamp_threads(n_threads), out_left,
                                 out_right, out_counts, options & 2);
}

AG_API int ag_score_delete_words(void* handle, const uint32_t* tokens, const uint32_t* lens,
                                 size_t n_docs, const uint32_t* cand_w, const uint32_t* split_toks,
                                 const uint32_t* split_offs, size_t n_cands, int32_t query_order,
                                 double loo_threshold, int n_threads, double* out_left,
                                 double* out_right, uint64_t* out_counts) {
    return ag_score_delete_words_ex(handle, tokens, lens, n_docs, cand_w, split_toks, split_offs,
                                    n_cands, query_order, loo_threshold, n_threads, out_left, out_right,
                                    out_counts, 0);
}

AG_API int ag_score_delete_words_cache(void* handle, const uint32_t* tokens, const uint32_t* lens,
                                       size_t n_docs, const uint32_t* cand_w,
                                       const uint32_t* split_toks, const uint32_t* split_offs,
                                       size_t n_cands, int32_t query_order, double loo_threshold,
                                       int n_threads, double* out_left, double* out_right,
                                       uint64_t* out_counts) {
    return ag_score_delete_words_ex(handle, tokens, lens, n_docs, cand_w, split_toks, split_offs,
                                    n_cands, query_order, loo_threshold, n_threads, out_left, out_right,
                                    out_counts, 1);
}

AG_API void ag_free(void* handle) { delete static_cast<ModelBase*>(handle); }

AG_API void ag_unpack(void* handle, int n_threads) {
    if (auto* m = static_cast<ModelBase*>(handle)) m->unpack(clamp_threads(n_threads));
}

AG_API int ag_save(const void* handle, const char* path) {
    const auto* m = static_cast<const ModelBase*>(handle);
    return (m && m->save(path)) ? 0 : -1;
}

AG_API void* ag_load_threads(const char* path, int n_threads) {
    uint32_t flags = 0;
    {
        std::ifstream is(path, std::ios::binary);
        char hdr[HEADER_BYTES];
        if (!is.read(hdr, sizeof(hdr))) return nullptr;
        if (std::memcmp(hdr, MAGIC, 8)) return nullptr;
        std::memcpy(&flags, hdr + HEADER_BYTES - 8, sizeof(flags));
    }
    if (flags > 1U) return nullptr;
    auto load_as = [&](auto idx_tag) -> void* {
        using IdxT = decltype(idx_tag);
        auto* m = new AnyGramModel<IdxT>();
        m->io_threads = clamp_threads(n_threads);
        if (!m->load(path)) { delete m; return nullptr; }
        return m;
    };
    return (flags & 1U) ? load_as(uint64_t{}) : load_as(uint32_t{});
}

AG_API void* ag_load(const char* path) { return ag_load_threads(path, 8); }

// Test hooks: force any build width tier (0..3) on small/medium corpora to verify bit-parity & RSS.
AG_API void* ag_fit_tier(const uint32_t* tokens, const uint32_t* lens, size_t n_docs,
                         uint32_t vocab_size, int32_t order, double m_prior, double eps,
                         int n_threads, int verbose, int tier, int trainer_mode) {
    if (tier < 0) return nullptr;
    return fit_dispatch(tokens, lens, n_docs, vocab_size, order, m_prior, eps, n_threads, verbose,
                        trainer_mode != 0, tier);
}

AG_API void* ag_fit_64(const uint32_t* tokens, const uint32_t* lens, size_t n_docs,
                       uint32_t vocab_size, int32_t order, double m_prior, double eps,
                       int n_threads, int verbose) {
    return ag_fit_tier(tokens, lens, n_docs, vocab_size, order, m_prior, eps, n_threads, verbose,
                       3, 0);
}

AG_API int ag_get_order(const void*) { return 0; }  // Compatibility with older bindings.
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

// query_order = 0 selects the unbounded model. Finite queries share the same index.
// Total bits (-sum log2 p) at query_order, optionally writing per-token bits into out_bits.
AG_API double ag_score_ex(void* handle, const uint32_t* tokens, const uint32_t* lens,
                       size_t n_docs, int32_t query_order, double loo_threshold,
                       int n_threads, double* out_bits, int options) {
    auto* m = static_cast<ModelBase*>(handle);
    const int32_t order = resolve_query_order(m, query_order, n_threads, loo_threshold);
    if (order < 0 || (options & ~3)) return -1.;
    return m->score_tokens(tokens, lens, n_docs, order, loo_threshold, options & 1,
                           clamp_threads(n_threads), out_bits, options & 2);
}

AG_API int64_t ag_sample_ex(void* handle, const uint32_t* prefix, size_t prefix_len,
                            size_t max_tokens, int32_t query_order, double temperature,
                            int64_t eos_token, uint64_t seed, int n_threads,
                            double* out_probs, uint32_t* out_tokens, int options) {
    auto* m = static_cast<ModelBase*>(handle);
    const int32_t order = resolve_query_order(m, query_order, n_threads);
    if (order < 0 || (options & ~3) || !(temperature >= 0.) || (!out_probs && !out_tokens)) return -1;
    return m->sample(prefix, prefix_len, max_tokens, order, temperature, eos_token, seed,
                     options & 1, out_probs, out_tokens, options & 2);
}

AG_API double ag_score(void* handle, const uint32_t* tokens, const uint32_t* lens, size_t n_docs,
                       int32_t query_order, int n_threads, double* out_bits) {
    return ag_score_ex(handle, tokens, lens, n_docs, query_order, -1., n_threads, out_bits, 0);
}

AG_API double ag_score_loo(void* handle, const uint32_t* tokens, const uint32_t* lens,
                           size_t n_docs, int32_t query_order, double loo_threshold, int n_threads,
                           double* out_bits) {
    return ag_score_ex(handle, tokens, lens, n_docs, query_order, loo_threshold, n_threads, out_bits, 0);
}

AG_API double ag_score_cache(void* handle, const uint32_t* tokens, const uint32_t* lens,
                             size_t n_docs, int32_t query_order, double loo_threshold,
                             int n_threads, double* out_bits) {
    return ag_score_ex(handle, tokens, lens, n_docs, query_order, loo_threshold, n_threads, out_bits, 1);
}

AG_API int ag_next_probs(void* handle, const uint32_t* prefix, size_t prefix_len,
                         int32_t query_order, int n_threads, double* out_probs) {
    return int(ag_sample_ex(handle, prefix, prefix_len, 0, query_order, 1., -1, 0,
                            n_threads, out_probs, nullptr, 0));
}

AG_API int ag_next_probs_cache(void* handle, const uint32_t* prefix, size_t prefix_len,
                               int32_t query_order, int n_threads, double* out_probs) {
    return int(ag_sample_ex(handle, prefix, prefix_len, 0, query_order, 1., -1, 0,
                            n_threads, out_probs, nullptr, 1));
}

AG_API int64_t ag_generate(void* handle, const uint32_t* prefix, size_t prefix_len,
                           size_t max_tokens, int32_t query_order, double temperature,
                           int64_t eos_token, uint64_t seed, int n_threads, uint32_t* out_tokens) {
    return ag_sample_ex(handle, prefix, prefix_len, max_tokens, query_order, temperature, eos_token,
                        seed, n_threads, nullptr, out_tokens, 0);
}

AG_API int64_t ag_generate_cache(void* handle, const uint32_t* prefix, size_t prefix_len,
                                 size_t max_tokens, int32_t query_order, double temperature,
                                 int64_t eos_token, uint64_t seed, int n_threads,
                                 uint32_t* out_tokens) {
    return ag_sample_ex(handle, prefix, prefix_len, max_tokens, query_order, temperature, eos_token,
                        seed, n_threads, nullptr, out_tokens, 1);
}

}  // extern "C"

// [9.3] Python extension

#ifdef AG_PYTHON_EXT
PyMODINIT_FUNC PyInit__core(void) {
    static PyModuleDef def = {PyModuleDef_HEAD_INIT, "any_gram._core", nullptr, -1, nullptr};
    return PyModule_Create(&def);
}
#endif
