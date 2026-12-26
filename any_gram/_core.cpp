// _core.cpp — Single-File Production Engine for any-gram 0.2.0
//
// Section Map (exact line ranges):
//   [1]  L89-421      Foundations, Math, sigmoid/accum_fgh, ThreadPool, Locks, BigAlloc, ZeroBuf, Maps
//   [1b] L422-1292    AGMLE1 v4 SectionTable I/O (incl. CLASS sec_tag 3), xxHash64, MappedVec, OvTable, 5-Mode CompactSeq
//   [2]  L1293-2619   Parallel Repeat-Only Suffix Index (EdgeStore Pack10_30/20_28, FlatNode24, ColdNode12, PackedRep, DocsCorpusView)
//   [3]  L2620-3525   84-Param 4-Bin LOO-MLE Discounts, select_hash_docs, solve_box_lm<NP>, Box-Newton & ChainKernels
//   [4]  L3526-4440   Online Document-Prefix Cache (16-Param PatriciaTrie, MixPlan, Split/Bridge)
//   [4b] L4441-4683   Word-Class Modeling (24-Param 256->64 Hierarchical LOO-MLE)
//   [5]  L4684-10966  ModelBase, CompactModel ([5.1]-[5.11]: ClsIndex, EdgeAccel, ExclTable, Scoring/ntp/gen, fit_cache, fit_cls, I/O, build)
//   [6]  L10967-19697 Perturbation Foundations & Dual-Instantiated PerturbTurboEngine ([6.1]-[6.9]: 4-Quadrant & Order-1)
//   [7]  L19698-20048 Session (std::variant<FittedState, PendingWords>) & C ABI (16 extern "C" ag_* exports)
//
// Core Invariant Contracts:
//   1. Zero-Sampling, Order-Invariant Determinism: No random sampling and zero document-order dependence across
//      base fit, fit_cache, scoring, and perturbation; 64-bit content-hash whole-group selection (select_hash_docs),
//      deterministic merge/bucket ordering, and IEEE-754 TwoSum / Neumaier / Kahan reductions.
//   2. AGMLE1 v4 SectionTable Safety Boundary: Single 64-byte aligned read-only zero-copy mmap format; loader enforces
//      strict tag monotonicity, contiguous bounds, overflow checks, parent-link DAG acyclicity (len(v) > len(link(v))),
//      edge/overflow range validity, and optional parallel xxHash64 verification.
//   3. Dual-Segment Node & 3-State Layout: State IDs partition into [0, n_hot) FlatNode24 (24B) + [n_hot, n_states)
//      ColdNode12 (12B) for occ >= 3 (0 = root), [n_states, leaf_base) Pair2 (occ == 2), and [leaf_base, leaf_base + M)
//      Leaf (occ == 1); sorted edges pack into Pack10_30 (5B) / Pack20_28 (6B) / Raw8 with single OvTable.
//   4. PerturbTurboEngine Zero-Double-Count Contract: exact=False freezes 84-param D* and splits global adjoints into
//      4 Emit paths -> 3 Settle primitives with strict row_locs/loc_occ isolation (no duplicate contribution across
//      local vs global channels) and E4 Bit-1 y_raw != w guard preventing self-edge double counting.
#ifndef AG_LIN_THRESH
#define AG_LIN_THRESH 12
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <shared_mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <type_traits>
#include <unistd.h>
#if !defined(_WIN32)
#include <pthread.h>
#endif
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>
#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif

static inline void ag_trim_heap() {
#if defined(__linux__) && defined(__GLIBC__)
  ::malloc_trim(0);
#endif
}

#ifndef AG_API
#define AG_API __attribute__((visibility("default")))
#endif

namespace ag {
#if defined(__linux__) && defined(__GLIBC__)
static struct AgMallocTuner {
  AgMallocTuner() noexcept {
    ::mallopt(M_ARENA_MAX, 4);
    ::mallopt(M_MMAP_THRESHOLD, 131072);
    ::mallopt(M_TRIM_THRESHOLD, 65536);
  }
} g_ag_malloc_tuner;
#endif

// ============================================================================
// [1] Foundations, Math, Parallel, Locks, BigAlloc, ZeroBuf, Maps
// ============================================================================
using Id = uint32_t;
using Word = uint32_t;
using D3 = std::array<double, 3>;
constexpr double kUnigramEps = 1e-4;
constexpr double kLn2 = 0.693147180559945309417232121458176568, kInvLn2 = 1.442695040888963407359924681001892137, kProbFloor = 1e-300;
constexpr uint32_t kMaxVocab = (1u << 23) - 1, kNone32 = UINT32_MAX, kShared32 = UINT32_MAX - 1;
template <bool Base2> static inline double fast_neg_log(double p) {
  if (__builtin_expect(p >= 1.0, 0)) return 0.0;
  if (__builtin_expect(p <= kProbFloor, 0)) return Base2 ? 996.578428466208704361 : -std::log(kProbFloor);
  uint64_t u;
  std::memcpy(&u, &p, 8);
  const uint64_t mant = u & 0x000FFFFFFFFFFFFFULL, adj = (mant >= 0x0006A09E667F3BCDULL) ? 1ULL : 0ULL;
  const int64_t e = int64_t((u >> 52) & 0x7FFu) - 1023 + int64_t(adj);
  u = ((1023ULL - adj) << 52) | mant;
  double m;
  std::memcpy(&m, &u, 8);
  const double f = (m - 1.0) / (m + 1.0), f2 = f * f, f4 = f2 * f2, f8 = f4 * f4;
  const double s = ((1.0 + f2 * (1.0 / 3.0)) + f4 * ((1.0 / 5.0) + f2 * (1.0 / 7.0))) +
                   f8 * (((1.0 / 9.0) + f2 * (1.0 / 11.0)) + f4 * ((1.0 / 13.0) + f2 * (1.0 / 15.0)));
  const double neg = Base2 ? -(double(e) + (2.0 * kInvLn2 * f) * s) : -(double(e) * kLn2 + (2.0 * f) * s);
  return neg > 0.0 ? neg : 0.0;
}

inline double token_bits(double p) { return fast_neg_log<true>(p); }
static inline double fast_neg_ln(double p) { return fast_neg_log<false>(p); }

inline double sigmoid(double x) {
  const double e = std::exp(x >= 0.0 ? -x : x);
  return x >= 0.0 ? (1.0 / (1.0 + e)) : (e / (1.0 + e));
}

template <size_t NP>
inline void accum_fgh(double p, const double* dp, double& dbits, double* dg, double (&dh)[NP][NP]) {
  dbits += token_bits(p);
  if (p > 1e-50 && std::isfinite(p)) {
    const double inv_p = 1.0 / p;
    double gc[NP];
    for (size_t j = 0; j < NP; ++j) {
      double gj = -dp[j] * inv_p;
      if (!std::isfinite(gj)) gj = 0.0;
      dg[j] += gj * kInvLn2;
      gc[j] = std::max(-1e6, std::min(1e6, gj));
    }
    for (size_t j = 0; j < NP; ++j) {
      const double gj = gc[j];
      if (gj == 0.0) continue;
      for (size_t k = j; k < NP; ++k) dh[j][k] += gj * gc[k];
    }
  }
}

inline int clamp_threads(int nt) { return std::max(1, std::min(nt, 256)); }
inline int worker_count(size_t n, int req) {
  return static_cast<int>(std::min(std::max<size_t>(1, n), static_cast<size_t>(std::max(1, req))));
}

inline uint64_t popcnt64(uint64_t x) {
  x -= (x >> 1) & 0x5555555555555555ULL;
  x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
  return (((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56;
}

inline uint32_t ctz64(uint64_t x) { return static_cast<uint32_t>(__builtin_ctzll(x)); }
inline uint64_t mix64(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

template <typename T> inline size_t bsearch_le(const T* beg, size_t len, T key) {
  size_t lo = 0;
  while (len > 1) { const size_t half = len >> 1; lo += (beg[lo + half] <= key) ? half : 0; len -= half; } return lo;
}

struct ThreadPool {
  struct Task {
    void (*fn)(void*, size_t, size_t, int) = nullptr;
    void* ctx = nullptr;
    size_t n = 0, step = 0;
    int n_threads = 1;
  };

  std::mutex run_mu, mu;
  std::condition_variable cv_work, cv_done;
  std::vector<std::thread> workers;
  Task cur{};
  uint64_t gen = 0;
  int active = 0;
  bool stop = false;
  std::exception_ptr err;
  static inline thread_local bool in_pool = false;
  ~ThreadPool() {
    std::lock_guard<std::mutex> run_lk(run_mu);
    { std::lock_guard<std::mutex> lk(mu); stop = true; ++gen; }
    cv_work.notify_all();
    for (auto& w : workers) if (w.joinable()) w.join();
  }

  void worker_loop(int tid) {
    uint64_t my_gen = 0;
    for (;;) {
      Task t{};
      {
        std::unique_lock<std::mutex> lk(mu);
        cv_work.wait(lk, [&] { return stop || gen != my_gen; });
        my_gen = gen;
        if (stop) return;
        if (tid >= cur.n_threads) continue;
        t = cur;
      }
      in_pool = true;
      std::exception_ptr lerr;
      try {
        const size_t lo = std::min(t.n, size_t(tid) * t.step), hi = std::min(t.n, lo + t.step);
        if (lo < hi) t.fn(t.ctx, lo, hi, tid);
      } catch (...) { lerr = std::current_exception(); }
      in_pool = false;
      { std::lock_guard<std::mutex> lk(mu); if (lerr && !err) err = lerr; if (--active == 0) cv_done.notify_one(); }
    }
  }

  [[gnu::noinline]] void run_erased(size_t n, int n_threads, void (*fn)(void*, size_t, size_t, int), void* ctx) {
    std::lock_guard<std::mutex> run_lk(run_mu);
    const size_t step = (n + size_t(n_threads) - 1) / size_t(n_threads);
    {
      std::lock_guard<std::mutex> lk(mu);
      while (int(workers.size()) < n_threads - 1) {
        const int tid = int(workers.size()) + 1;
        workers.emplace_back([this, tid]() { worker_loop(tid); });
      }
      cur = {fn, ctx, n, step, n_threads};
      active = n_threads - 1;
      err = nullptr;
      ++gen;
    }
    cv_work.notify_all();
    in_pool = true;
    std::exception_ptr merr;
    try { fn(ctx, size_t(0), std::min(n, step), 0); } catch (...) { merr = std::current_exception(); }
    in_pool = false;
    std::exception_ptr werr;
    { std::unique_lock<std::mutex> lk(mu); cv_done.wait(lk, [&] { return active == 0; }); werr = err; err = nullptr; }
    if (merr) std::rethrow_exception(merr);
    if (werr) std::rethrow_exception(werr);
  }
};

struct PoolHolder {
  std::atomic<ThreadPool*> p{nullptr};
  PoolHolder() {
    p.store(new ThreadPool(), std::memory_order_release);
#if !defined(_WIN32)
    ::pthread_atfork(nullptr, nullptr, &PoolHolder::on_child);
#endif
  }

  ~PoolHolder() { delete p.exchange(nullptr, std::memory_order_acq_rel); }
  static PoolHolder& inst() { static PoolHolder h; return h; }
  static void on_child() noexcept {
    ThreadPool::in_pool = false;
    inst().p.store(nullptr, std::memory_order_relaxed);
  }

  ThreadPool& get() {
    ThreadPool* cur = p.load(std::memory_order_acquire);
    if (__builtin_expect(!cur, 0)) {
      ThreadPool* fresh = new ThreadPool();
      if (!p.compare_exchange_strong(cur, fresh, std::memory_order_acq_rel, std::memory_order_acquire)) delete fresh;
      else cur = fresh;
    }
    return *cur;
  }
};

inline ThreadPool& global_pool() { return PoolHolder::inst().get(); }
template <typename Fn> inline void parallel_for(size_t n, int n_threads, Fn&& fn) {
  if (!n) return;
  n_threads = worker_count(n, n_threads);
  if (n_threads <= 1 || n <= 1 || ThreadPool::in_pool) { fn(size_t(0), n, 0); return; }
  using F = std::remove_reference_t<Fn>;
  global_pool().run_erased(n, n_threads, [](void* p, size_t lo, size_t hi, int tid) { (*static_cast<F*>(p))(lo, hi, tid); }, &fn);
}

template <typename Fn> inline void steal_range(std::atomic<size_t>& nxt, size_t n, size_t blk, Fn&& fn) {
  for (size_t lo = nxt.fetch_add(blk, std::memory_order_relaxed); lo < n; lo = nxt.fetch_add(blk, std::memory_order_relaxed))
    for (size_t i = lo, hi = std::min(n, lo + blk); i < hi; ++i) fn(i);
}

template <typename MakeState, typename Fn>
inline void steal_chunks_tls(size_t n, size_t blk, int n_threads, MakeState&& mk, Fn&& fn) {
  if (!n) return;
  const int nt = worker_count((n + blk - 1) / blk, n_threads);
  std::atomic<size_t> nxt{0};
  parallel_for(size_t(nt), nt, [&](size_t, size_t, int tid) { auto st = mk(tid); steal_range(nxt, n, blk, [&](size_t i) { fn(i, tid, st); }); });
}

template <typename Fn> inline void steal_chunks(size_t n, size_t blk, int n_threads, Fn&& fn) {
  steal_chunks_tls(n, blk, n_threads, [](int) { return 0; }, [&](size_t i, int tid, int&) { fn(i, tid); });
}

template <typename Fn> inline void parallel_dynamic(size_t n, size_t block, int n_threads, Fn&& fn) {
  if (!n) return;
  const int nt = worker_count((n + block - 1) / block, n_threads);
  if (nt == 1) { fn(size_t(0), n); return; }
  std::atomic<size_t> next{0};
  parallel_for(size_t(nt), nt, [&](size_t, size_t, int) {
    for (size_t lo = next.fetch_add(block, std::memory_order_relaxed); lo < n; lo = next.fetch_add(block, std::memory_order_relaxed))
      fn(lo, std::min(n, lo + block));
  });
}

template <typename T> inline void zero_parallel(T* p, size_t n, int n_threads) {
  parallel_for(n, n_threads, [&](size_t lo, size_t hi, int) { std::memset(p + lo, 0, (hi - lo) * sizeof(T)); });
}

struct alignas(64) TTASLock {
  std::atomic<uint8_t> flag{0};
  inline void lock() noexcept {
    while (flag.exchange(1u, std::memory_order_acquire))
      while (flag.load(std::memory_order_relaxed)) {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
      }
  }

  inline void unlock() noexcept { flag.store(0u, std::memory_order_release); }
};

template <typename T> struct BigAlloc {
  using value_type = T;
  static constexpr size_t kThreshold = 1u << 20;
  BigAlloc() = default;
  template <typename U> BigAlloc(const BigAlloc<U>&) noexcept {}
  T* allocate(size_t n) {
    if (n > SIZE_MAX / sizeof(T)) throw std::bad_alloc();
    const size_t bytes = n * sizeof(T);
    if (bytes < kThreshold) return std::allocator<T>{}.allocate(n);
    void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) throw std::bad_alloc();
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    ::madvise(p, bytes, MADV_HUGEPAGE);
#endif
    return static_cast<T*>(p);
  }

  void deallocate(T* p, size_t n) noexcept {
    if (n * sizeof(T) < kThreshold) std::allocator<T>{}.deallocate(p, n);
    else ::munmap(p, n * sizeof(T));
  }

  template <typename U> void construct(U* p) noexcept(std::is_nothrow_default_constructible_v<U>) {
    ::new (static_cast<void*>(p)) U;
  }

  template <typename U, typename... Args> void construct(U* p, Args&&... args) {
    ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
  }

  template <typename U> bool operator==(const BigAlloc<U>&) const noexcept { return true; }
  template <typename U> bool operator!=(const BigAlloc<U>&) const noexcept { return false; }
};

template <typename T> struct ZeroBuf {
  static_assert(std::is_trivially_copyable_v<T>);

  static constexpr size_t kMmapThresh = 1u << 20;
  T* ptr = nullptr;
  size_t len = 0;
  bool mapped = false;
  ZeroBuf() = default;
  ~ZeroBuf() { reset(); }
  ZeroBuf(const ZeroBuf&) = delete;
  ZeroBuf& operator=(const ZeroBuf&) = delete;
  void reset() noexcept {
    if (!ptr) return;
    if (mapped) ::munmap(ptr, len * sizeof(T));
    else std::free(ptr);
    ptr = nullptr;
    len = 0;
    mapped = false;
  }

  void alloc_zero(size_t n) {
    reset();
    if (!n) return;
    if (n > SIZE_MAX / sizeof(T)) throw std::bad_alloc();
    const size_t bytes = n * sizeof(T);
    if (bytes >= kMmapThresh) {
      void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (p == MAP_FAILED) throw std::bad_alloc();
#if defined(__linux__) && defined(MADV_HUGEPAGE)
      ::madvise(p, bytes, MADV_HUGEPAGE);
#endif
      ptr = static_cast<T*>(p);
      mapped = true;
    } else {
      void* p = std::calloc(n, sizeof(T));
      if (!p) throw std::bad_alloc();
      ptr = static_cast<T*>(p);
      mapped = false;
    }
    len = n;
  }

  inline T* data() { return ptr; }
  inline const T* data() const { return ptr; }
  inline size_t size() const { return len; }
  inline T& operator[](size_t i) { return ptr[i]; }
  inline const T& operator[](size_t i) const { return ptr[i]; }
};

template <typename T> using BigVec = std::vector<T, BigAlloc<T>>;
template <typename T>
inline void madvise_dontneed_inner([[maybe_unused]] BigVec<T>& v, [[maybe_unused]] size_t lo,
                                   [[maybe_unused]] size_t hi) {
#if defined(__linux__) && defined(MADV_DONTNEED)
  if (hi <= lo || v.size() * sizeof(T) < BigAlloc<T>::kThreshold) return;
  static const uintptr_t kPage = [] {
    const long ps = ::sysconf(_SC_PAGESIZE);
    return (ps > 0 && (ps & (ps - 1)) == 0) ? static_cast<uintptr_t>(ps) : uintptr_t(4096);
  }();
  const uintptr_t a0 = (reinterpret_cast<uintptr_t>(v.data() + lo) + kPage - 1) & ~(kPage - 1);
  const uintptr_t a1 = reinterpret_cast<uintptr_t>(v.data() + hi) & ~(kPage - 1);
  if (a1 > a0) ::madvise(reinterpret_cast<void*>(a0), a1 - a0, MADV_DONTNEED);
#endif
}

// ============================================================================
// [1b] AGMLE1 v4 SectionTable I/O, xxHash64 Checksum & Zero-Copy mmap Primitives
// ============================================================================
constexpr char kAgmleMagic[8] = {'A', 'G', 'M', 'L', 'E', '1', '\0', '\0'};
constexpr uint32_t kAgmleVersion = 4u, kFormatFlatMmap = 0u, kFormatCompactDisk = 1u;
constexpr uint8_t kFlagHasLooInf = 1u << 0, kFlagHasDeg1Inline = 1u << 1, kFlagHasCompactSeq = 1u << 2,
                  kFlagHasFlat24 = 1u << 3, kFlagHasDocCache = 1u << 4, kFlagHasChecksum = 1u << 5,
                  kFlagHasCold12 = 1u << 6, kFlagHasCls = 1u << 7;
constexpr size_t kBlobAlign = 64, kHashBlock = 1ULL << 20, kMaxSections = 256;
constexpr size_t blob_pad64(size_t bytes) { return (kBlobAlign - (bytes & (kBlobAlign - 1))) & (kBlobAlign - 1); }
constexpr uint32_t sec_tag(uint32_t grp, uint32_t id, bool opt = false) {
  return (uint32_t(opt) << 31) | (grp << 8) | id;
}

constexpr uint32_t kSecFlatNodes = sec_tag(0, 0), kSecEdges = sec_tag(0, 1), kSecOvIdx = sec_tag(0, 2), kSecOvVal = sec_tag(0, 3);
constexpr uint32_t kSecPair2 = sec_tag(0, 4), kSecCorpusMain = sec_tag(0, 5), kSecCorpusAux = sec_tag(0, 6);
constexpr uint32_t kSecRootTrans = sec_tag(0, 7), kSecRootCs = sec_tag(0, 8), kSecRootOcc = sec_tag(0, 9), kSecDocStarts = sec_tag(0, 10);
constexpr uint32_t kSecColdNodes = sec_tag(1, 0), kSecDocCache = sec_tag(2, 0, true);
constexpr uint32_t kSecClsMeta = sec_tag(3, 0, true), kSecClsParams = sec_tag(3, 1, true), kSecClsLabels = sec_tag(3, 2, true), kSecClsFineMap = sec_tag(3, 3, true);
constexpr uint32_t kSecClsBotCSmall = sec_tag(3, 4, true), kSecClsBotCLarge = sec_tag(3, 5, true);
constexpr uint32_t kSecClsLv64Ids = sec_tag(3, 6, true), kSecClsLv64States = sec_tag(3, 7, true), kSecClsLv64Rows = sec_tag(3, 8, true);
constexpr uint32_t kSecClsLv64SlotsSmall = sec_tag(3, 9, true), kSecClsLv64SlotsLarge = sec_tag(3, 10, true), kSecClsLv64Pool = sec_tag(3, 11, true);
constexpr uint32_t kSecClsBotFSmall = sec_tag(3, 12, true), kSecClsBotFLarge = sec_tag(3, 13, true);
constexpr uint32_t kSecClsLv256Ids = sec_tag(3, 14, true), kSecClsLv256States = sec_tag(3, 15, true), kSecClsLv256Rows = sec_tag(3, 16, true);
constexpr uint32_t kSecClsLv256SlotsSmall = sec_tag(3, 17, true), kSecClsLv256SlotsLarge = sec_tag(3, 18, true), kSecClsLv256Pool = sec_tag(3, 19, true);
struct SectionEntry {
  uint32_t tag, elem_bytes;
  uint64_t count, offset;
};
static_assert(sizeof(SectionEntry) == 24);

enum class EdgeMode : uint8_t { Raw8 = 0, Pack20_28 = 1, Pack16_32 = 2, Pack10_30 = 3 };
enum class EdgeSpec : uint8_t { Runtime = 0, Pack20_28 = 1, Pack10_30 = 2 };
template <typename Fn> inline decltype(auto) dispatch_edge_mode(EdgeMode m, Fn&& fn) {
  if (m == EdgeMode::Pack20_28) return fn(std::integral_constant<EdgeMode, EdgeMode::Pack20_28>{});
  if (m == EdgeMode::Pack10_30) return fn(std::integral_constant<EdgeMode, EdgeMode::Pack10_30>{});
  if (m == EdgeMode::Pack16_32) return fn(std::integral_constant<EdgeMode, EdgeMode::Pack16_32>{});
  return fn(std::integral_constant<EdgeMode, EdgeMode::Raw8>{});
}

inline EdgeMode select_edge_mode(uint32_t V, size_t max_dst_bound) {
  if (V < 1024u && max_dst_bound <= (1ULL << 30)) return EdgeMode::Pack10_30;
  return (V < (1u << 20) && max_dst_bound <= (1ULL << 28)) ? EdgeMode::Pack20_28
       : (V < 65536u && max_dst_bound <= (1ULL << 32)) ? EdgeMode::Pack16_32 : EdgeMode::Raw8;
}

inline uint8_t edge_byte_width(EdgeMode m) { return m == EdgeMode::Pack10_30 ? 5u : (m != EdgeMode::Raw8 ? 6u : 8u); }
inline size_t edge_pad_bytes(EdgeMode m) { return m == EdgeMode::Pack10_30 ? 3u : (m != EdgeMode::Raw8 ? 2u : 0u); }
inline uint64_t load_u64_unaligned(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
inline uint64_t load_u48(const uint8_t* p6, size_t idx) {
  return load_u64_unaligned(p6 + 6 * idx) & 0xFFFFFFFFFFFFULL;
}

inline uint64_t load_u40(const uint8_t* p5, size_t idx) { return load_u64_unaligned(p5 + 5 * idx) & 0xFFFFFFFFFFULL; }
inline void store_u48_ptr(uint8_t* dst, uint64_t v48) {
  const uint32_t lo = uint32_t(v48);
  const uint16_t hi = uint16_t(v48 >> 32);
  std::memcpy(dst, &lo, 4);
  std::memcpy(dst + 4, &hi, 2);
}

inline void store_u40_ptr(uint8_t* dst, uint64_t v40) {
  const uint32_t lo = uint32_t(v40);
  std::memcpy(dst, &lo, 4);
  dst[4] = uint8_t(v40 >> 32);
}

inline void store_u48(uint8_t* p6, size_t idx, uint64_t v48) { store_u48_ptr(p6 + 6 * idx, v48); }
inline void store_u40(uint8_t* p5, size_t idx, uint64_t v40) { store_u40_ptr(p5 + 5 * idx, v40); }
inline uint64_t load_packed_edge(EdgeMode m, const uint8_t* p, size_t idx) {
  return m == EdgeMode::Pack10_30 ? load_u40(p, idx) : load_u48(p, idx);
}

inline void store_packed_edge(EdgeMode m, uint8_t* p, size_t idx, uint64_t v) {
  if (m == EdgeMode::Pack10_30) store_u40(p, idx, v);
  else store_u48(p, idx, v);
}

inline uint64_t pack_packed_edge(EdgeMode m, uint32_t tok, uint64_t dst) {
  return m == EdgeMode::Pack10_30 ? ((uint64_t(tok) << 30) | (dst & 0x3FFFFFFFULL))
       : (m == EdgeMode::Pack20_28 ? ((uint64_t(tok) << 28) | (dst & 0x0FFFFFFFULL)) : ((uint64_t(tok) << 32) | (dst & 0xFFFFFFFFULL)));
}

inline uint32_t tok_of_u40(uint64_t raw64) { return uint32_t((raw64 << 24) >> 54); }
template <typename IdxT> inline IdxT dst_of_u40(uint64_t raw64) { return static_cast<IdxT>(raw64 & 0x3FFFFFFFULL); }
inline uint32_t tok_of_packed_raw(EdgeMode m, uint64_t raw64) {
  return m == EdgeMode::Pack10_30 ? tok_of_u40(raw64) : uint32_t((raw64 << 16) >> (m == EdgeMode::Pack20_28 ? 44 : 48));
}

template <typename IdxT> inline IdxT dst_of_packed_raw(EdgeMode m, uint64_t raw64) {
  return m == EdgeMode::Pack10_30 ? dst_of_u40<IdxT>(raw64) : static_cast<IdxT>(raw64 & (m == EdgeMode::Pack20_28 ? 0x0FFFFFFFULL : 0xFFFFFFFFULL));
}

struct XXH64 {
  static constexpr uint64_t P1 = 0x9E3779B185EBCA87ULL, P2 = 0xC2B2AE3D27D4EB4FULL, P3 = 0x165667B19E3779F9ULL, P4 = 0x85EBCA77C2B2AE63ULL, P5 = 0x27D4EB2F165667C5ULL;
  uint64_t v1, v2, v3, v4, total = 0;
  uint8_t mem[32]{};
  size_t mlen = 0;
  explicit XXH64(uint64_t seed = 0) : v1(seed + P1 + P2), v2(seed + P2), v3(seed), v4(seed - P1) {}
  static inline uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
  static inline uint64_t rnd(uint64_t acc, uint64_t in) { return rotl(acc + in * P2, 31) * P1; }
  static inline uint64_t mrnd(uint64_t acc, uint64_t val) { return (acc ^ rnd(0, val)) * P1 + P4; }
  inline void stripe(const uint8_t* p) {
    v1 = rnd(v1, load_u64_unaligned(p));
    v2 = rnd(v2, load_u64_unaligned(p + 8));
    v3 = rnd(v3, load_u64_unaligned(p + 16));
    v4 = rnd(v4, load_u64_unaligned(p + 24));
  }

  void update(const void* data, size_t len) {
    if (!len) return;
    const auto* p = static_cast<const uint8_t*>(data);
    const uint8_t* end = p + len;
    total += len;
    if (mlen + len < 32) { std::memcpy(mem + mlen, p, len); mlen += len; return; }
    if (mlen) { std::memcpy(mem + mlen, p, 32 - mlen); stripe(mem); p += 32 - mlen; mlen = 0; }
    for (; p + 32 <= end; p += 32) stripe(p);
    if (p < end) { mlen = size_t(end - p); std::memcpy(mem, p, mlen); }
  }

  uint64_t digest() const {
    uint64_t h = (total >= 32) ? mrnd(mrnd(mrnd(mrnd(rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18), v1), v2), v3), v4) : (v3 + P5);
    h += total;
    const uint8_t* p = mem;
    const uint8_t* end = mem + mlen;
    for (; p + 8 <= end; p += 8) h = rotl(h ^ rnd(0, load_u64_unaligned(p)), 27) * P1 + P4;
    if (p + 4 <= end) {
      uint32_t u;
      std::memcpy(&u, p, 4);
      h = rotl(h ^ (uint64_t(u) * P1), 23) * P2 + P3;
      p += 4;
    }
    for (; p < end; ++p) h = rotl(h ^ (uint64_t(*p) * P5), 11) * P1;
    h ^= h >> 33;
    h *= P2;
    h ^= h >> 29;
    h *= P3;
    return h ^ (h >> 32);
  }
};

struct AgmleHeader {
  char magic[8];
  uint16_t version;
  uint8_t format_mode, idx_bytes, corpus_mode, edge_w, edge_mode, flags;
  uint16_t sep_code;
  uint8_t flat_bytes, reserved8;
  uint32_t V;
  double eps;
  uint64_t total_tokens, n_docs, n_states, n_pair2, corpus_len, tot_c1, n_inline;
  double loo_inf_bits, discounts[84];
  uint64_t checksum;
  uint64_t n_sections;
  uint64_t reserved64[6];
};
static_assert(sizeof(AgmleHeader) == 832 && (sizeof(AgmleHeader) % kBlobAlign) == 0);

struct HashSeg {
  uint64_t off;
  const char* data;
  size_t len;
};

inline uint64_t hash_agmle_parallel(const AgmleHeader& hdr, const HashSeg* segs, size_t n_segs, uint64_t data_len, int n_threads) {
  const size_t n_blk = size_t((data_len + kHashBlock - 1) / kHashBlock);
  std::vector<uint64_t> bhash(n_blk, 0);
  if (n_blk) {
    parallel_for(n_blk, std::min(n_threads, 16), [&](size_t lo, size_t hi, int) {
      size_t si = 0;
      if (n_segs > 1) {
        const uint64_t start_off = uint64_t(lo) * kHashBlock;
        size_t l = 0, r = n_segs;
        while (l + 1 < r) {
          const size_t mid = l + ((r - l) >> 1);
          if (segs[mid].off <= start_off) l = mid;
          else r = mid;
        }
        si = l;
      }
      for (size_t b = lo; b < hi; ++b) {
        const uint64_t b0 = uint64_t(b) * kHashBlock, b1 = std::min(data_len, b0 + kHashBlock);
        XXH64 st(0x9E3779B97F4A7C15ULL ^ uint64_t(b));
        while (si < n_segs && segs[si].off + segs[si].len <= b0) ++si;
        for (size_t j = si; j < n_segs && segs[j].off < b1; ++j) {
          const uint64_t s0 = std::max(b0, segs[j].off), s1 = std::min(b1, segs[j].off + segs[j].len);
          st.update(segs[j].data + (s0 - segs[j].off), size_t(s1 - s0));
        }
        bhash[b] = st.digest();
      }
    });
  }

  AgmleHeader h0 = hdr;
  h0.checksum = 0;
  XXH64 fin(data_len);
  fin.update(&h0, sizeof(h0));
  if (n_blk) fin.update(bhash.data(), n_blk * sizeof(uint64_t));
  return fin.digest();
}

struct MMapFile {
  const char* addr = nullptr;
  size_t size = 0;
  int fd = -1;
  MMapFile() = default;
  MMapFile(const MMapFile&) = delete;
  MMapFile& operator=(const MMapFile&) = delete;
  bool open(const char* path) {
    close();
    struct stat st;
    if ((fd = ::open(path, O_RDONLY)) < 0 || ::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
      close();
      return false;
    }
    size = static_cast<size_t>(st.st_size);
    void* p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) { close(); return false; }
    addr = static_cast<const char*>(p);
    return true;
  }

  void close() noexcept {
    if (addr) ::munmap(const_cast<char*>(addr), size);
    if (fd >= 0) ::close(fd);
    addr = nullptr;
    size = 0;
    fd = -1;
  }

  ~MMapFile() { close(); }
};

template <typename T> struct MappedVec {
  BigVec<T> storage;
  const T* ptr = nullptr;
  size_t len = 0;
  bool mapped = false;
  void sync() noexcept { if (!mapped) { ptr = storage.data(); len = storage.size(); } }
  void reset_owned() noexcept { mapped = false; sync(); }
  void assign(size_t n, const T& v) { storage.assign(n, v); reset_owned(); }
  void assign(const T* a, const T* b) { storage.assign(a, b); reset_owned(); }
  void resize(size_t n) { storage.resize(n); reset_owned(); }
  void clear() { storage.clear(); reset_owned(); }
  void release() { BigVec<T>().swap(storage); ptr = nullptr; len = 0; mapped = false; }
  void borrow(const T* p, size_t n) { BigVec<T>().swap(storage); ptr = p; len = n; mapped = true; }
  void swap(MappedVec& o) noexcept {
    storage.swap(o.storage);
    std::swap(ptr, o.ptr);
    std::swap(len, o.len);
    std::swap(mapped, o.mapped);
  }

  void swap(BigVec<T>& o) noexcept { storage.swap(o); reset_owned(); }
  inline size_t size() const { return len; } inline bool empty() const { return len == 0; }
  inline const T* data() const { return ptr; } inline T* mut_data() { return storage.data(); }
  inline const T& operator[](size_t i) const { return ptr[i]; } inline T& mut(size_t i) { return storage[i]; }
  inline const T& back() const { return ptr[len - 1]; } inline const T* begin() const { return ptr; } inline const T* end() const { return ptr + len; }
  bool map_sec(const char* base, const SectionEntry& s) {
    if (s.elem_bytes != sizeof(T)) return false;
    borrow(s.count ? reinterpret_cast<const T*>(base + s.offset) : nullptr, static_cast<size_t>(s.count));
    return true;
  }
};

struct Section {
  uint32_t tag, elem_bytes;
  uint64_t count;
  const char* data;
  size_t bytes;
};

template <typename Vec> inline Section as_sec(uint32_t tag, const Vec& v) {
  using T = std::decay_t<decltype(*v.data())>;
  return {tag, uint32_t(sizeof(T)), uint64_t(v.size()), reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T)};
}

inline bool write_sections_parallel(const char* path, AgmleHeader& hdr, std::vector<Section> secs, int n_threads) {
  if (secs.empty() || secs.size() > kMaxSections) return false;
  std::sort(secs.begin(), secs.end(), [](const Section& a, const Section& b) { return a.tag < b.tag; });
  for (size_t i = 1; i < secs.size(); ++i) if (secs[i].tag == secs[i - 1].tag) return false;
  const int fd = ::open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) return false;
  struct Chunk {
    uint64_t off;
    const char* data;
    size_t len;
  };

  constexpr size_t hdr_bytes = sizeof(AgmleHeader), kChunkBytes = 32ULL << 20, kWindow = 128ULL << 20;
  static const char kZero64[64] = {};
  const size_t tab_bytes = secs.size() * sizeof(SectionEntry), tab_pad = blob_pad64(tab_bytes);
  std::vector<SectionEntry> entries(secs.size());
  uint64_t off = hdr_bytes + tab_bytes + tab_pad;
  for (size_t i = 0; i < secs.size(); ++i) {
    entries[i] = {secs[i].tag, secs[i].elem_bytes, secs[i].count, off};
    off += secs[i].bytes + blob_pad64(secs[i].bytes);
  }

  std::vector<Chunk> chunks{{0, reinterpret_cast<const char*>(&hdr), hdr_bytes}};
  chunks.reserve(secs.size() * 2 + 8);
  std::vector<HashSeg> hsegs;
  hsegs.reserve(secs.size() * 2 + 4);
  const char* ep = reinterpret_cast<const char*>(entries.data());
  chunks.push_back({hdr_bytes, ep, tab_bytes});
  hsegs.push_back({0ULL, ep, tab_bytes});
  if (tab_pad) {
    chunks.push_back({hdr_bytes + tab_bytes, kZero64, tab_pad});
    hsegs.push_back({tab_bytes, kZero64, tab_pad});
  }

  for (size_t i = 0; i < secs.size(); ++i) {
    const auto& s = secs[i];
    const uint64_t so = entries[i].offset;
    if (s.bytes) hsegs.push_back({so - hdr_bytes, s.data, s.bytes});
    for (size_t p = 0; p < s.bytes; p += kChunkBytes) chunks.push_back({so + p, s.data + p, std::min(kChunkBytes, s.bytes - p)});
    if (const size_t pad = blob_pad64(s.bytes)) {
      chunks.push_back({so + s.bytes, kZero64, pad});
      hsegs.push_back({so + s.bytes - hdr_bytes, kZero64, pad});
    }
  }

  hdr.n_sections = uint64_t(secs.size());
  hdr.flags |= kFlagHasChecksum;
  hdr.checksum = hash_agmle_parallel(hdr, hsegs.data(), hsegs.size(), off - hdr_bytes, n_threads);
  const bool ok = (::ftruncate(fd, static_cast<off_t>(off)) == 0);
  std::atomic<bool> io_ok{ok};
  if (ok) parallel_for(chunks.size(), std::max(1, std::min(n_threads, 16)), [&](size_t lo, size_t hi, int) {
    uint64_t prev_off = 0, prev_len = 0, win_off = 0, win_len = 0;
    auto flush_win = [&]([[maybe_unused]] uint64_t o, [[maybe_unused]] uint64_t n, [[maybe_unused]] bool wait) {
#ifdef __linux__
      if (n) ::sync_file_range(fd, static_cast<off_t>(o), static_cast<off_t>(n),
                               SYNC_FILE_RANGE_WRITE | (wait ? (SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WAIT_AFTER) : 0));
#endif
    };
    for (size_t i = lo; i < hi && io_ok.load(std::memory_order_relaxed); ++i) {
      const auto& c = chunks[i];
      for (size_t done = 0; done < c.len; ) {
        const ssize_t w = ::pwrite(fd, c.data + done, c.len - done, static_cast<off_t>(c.off + done));
        if (w <= 0) {
          if (w < 0 && errno == EINTR) continue;
          io_ok.store(false, std::memory_order_relaxed);
          break;
        }
        done += static_cast<size_t>(w);
      }
      if (!io_ok.load(std::memory_order_relaxed)) break;
      if (!win_len) win_off = c.off;
      if ((win_len += c.len) >= kWindow) {
        flush_win(prev_off, prev_len, true);
        flush_win(win_off, win_len, false);
        prev_off = win_off;
        prev_len = win_len;
        win_len = 0;
      }
    }
    flush_win(prev_off, prev_len, true);
    flush_win(win_off, win_len, true);
  });
  const bool closed = (::close(fd) == 0);
  return ok && io_ok.load() && closed;
}

template <typename PosT, typename ValT = uint32_t> struct OvTable {
  MappedVec<PosT> idx;
  MappedVec<ValT> val;
  void clear() { idx.release(); val.release(); }
  bool empty() const { return idx.empty(); }
  size_t size() const { return idx.size(); }
  size_t mem_bytes() const { return idx.size() * sizeof(PosT) + val.size() * sizeof(ValT); }
  inline ValT get(PosT key) const {
    return __builtin_expect(!val.empty(), 1) ? val[bsearch_le(idx.data(), idx.size(), key)] : ValT(0);
  }

  bool validate(size_t n_lim, uint32_t shift = 0) const {
    if (idx.size() != val.size()) return false;
    for (size_t i = 0; i < idx.size(); ++i) {
      if (size_t(idx[i] >> shift) >= n_lim) return false;
      if (i && idx[i] <= idx[i - 1]) return false;
    }
    return true;
  }
};

template <typename SmallT, typename IdxT> struct CompactArr {
  static constexpr SmallT kOv = std::numeric_limits<SmallT>::max();
  BigVec<SmallT> lo;
  OvTable<IdxT> ov;
  void resize(size_t n) { lo.resize(n); }
  inline bool is_ov(size_t i) const { return lo[i] == kOv; }
  inline uint64_t get(size_t i) const {
    const SmallT x = lo[i];
    if constexpr (sizeof(SmallT) == sizeof(IdxT)) return uint64_t(x);
    else return __builtin_expect(x != kOv, 1) ? uint64_t(x) : uint64_t(ov.get(static_cast<IdxT>(i)));
  }

  inline void set_direct(size_t i, uint64_t val, [[maybe_unused]] std::vector<std::pair<IdxT, uint32_t>>& ov_out) {
    if constexpr (sizeof(SmallT) == sizeof(IdxT)) lo[i] = static_cast<SmallT>(val);
    else if (val < uint64_t(kOv)) lo[i] = static_cast<SmallT>(val);
    else { lo[i] = kOv; ov_out.emplace_back(static_cast<IdxT>(i), static_cast<uint32_t>(val)); }
  }

  void build_ov(std::vector<std::pair<IdxT, uint32_t>>& all) {
    if (all.empty()) return;
    std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    ov.idx.resize(all.size());
    ov.val.resize(all.size());
    IdxT* ip = ov.idx.mut_data();
    uint32_t* vp = ov.val.mut_data();
    for (size_t i = 0; i < all.size(); ++i) { ip[i] = all[i].first; vp[i] = all[i].second; }
  }
};

struct RankBits {
  struct Block {
    uint64_t base;
    uint16_t sub[8];
  };
  static_assert(sizeof(Block) == 24);

  MappedVec<uint64_t> bits;
  MappedVec<Block> rb;
  void release() { bits.release(); rb.release(); }
  inline size_t count() const { return rb.empty() ? 0 : static_cast<size_t>(rb.back().base); }
  inline bool test(size_t i) const { return ((bits[i >> 6] >> (i & 63)) & 1ULL) != 0ULL; }
  inline size_t word_pos(size_t w) const { return static_cast<size_t>(rb[w >> 3].base) + rb[w >> 3].sub[w & 7]; }
  inline size_t rank(size_t i) const {
    return word_pos(i >> 6) + static_cast<size_t>(popcnt64(bits[i >> 6] & ((1ULL << (i & 63)) - 1)));
  }

  void index() {
    const size_t nw = bits.size(), nsb = (nw + 7) / 8;
    const uint64_t* bp = bits.data();
    rb.assign(nsb + 1, Block{});
    uint64_t acc = 0;
    for (size_t sb = 0; sb < nsb; ++sb) {
      rb.mut(sb).base = acc;
      uint16_t sub = 0;
      for (size_t j = 0; j < 8 && ((sb << 3) + j) < nw; ++j) {
        rb.mut(sb).sub[j] = sub;
        sub += static_cast<uint16_t>(popcnt64(bp[(sb << 3) + j]));
      }
      acc += sub;
    }
    rb.mut(nsb).base = acc;
  }

  template <typename Pred> void build(size_t n, Pred keep, int n_threads) {
    const size_t nw = (n + 63) / 64;
    bits.assign(nw, 0);
    uint64_t* bp = bits.mut_data();
    parallel_for(nw, n_threads, [&](size_t lo, size_t hi, int) {
      for (size_t w = lo; w < hi; ++w) {
        uint64_t b = 0;
        for (size_t j = 0, base = w << 6, lim = std::min<size_t>(64, n - base); j < lim; ++j) if (keep(base + j)) b |= 1ULL << j;
        bp[w] = b;
      }
    });
    index();
  }
};
// 5 storage modes: 0=u8 (<=255), 2=u16 (<=65535), 3=u16+1bit (<=131071), 4=u16+u8 (<=2^24-1), 5=u8+sep_code (V=256).
struct CompactSeq {
  uint8_t mode = 0, sep_code = 0;
  uint32_t sep_val = 0;
  size_t n = 0;
  MappedVec<uint8_t> d8, hi8;
  MappedVec<uint16_t> d16;
  MappedVec<uint64_t> hi1;
  static inline uint8_t pick_mode(uint32_t mv) { return mv <= 255u ? 0 : mv <= 65535u ? 2 : mv <= 131071u ? 3 : 4; }
  static inline bool valid_mode(uint8_t m) { return m == 0 || m == 2 || m == 3 || m == 4 || m == 5; }
  inline bool is_byte_mode() const { return mode == 0 || mode == 5; }
  inline bool has_hi1() const { return mode == 3; }
  void clear() {
    n = 0;
    sep_code = 0;
    sep_val = 0;
    d8.release();
    hi8.release();
    d16.release();
    hi1.release();
  }

  void allocate(size_t len, uint32_t max_val, int n_threads = 1, int32_t unused_sep_code = -1) {
    clear();
    n = len;
    sep_val = max_val;
    if (unused_sep_code >= 0 && max_val == 256u && unused_sep_code <= 255) {
      mode = 5;
      sep_code = static_cast<uint8_t>(unused_sep_code);
    } else mode = pick_mode(max_val);
    if (!len) return;
    if (is_byte_mode()) d8.resize(len);
    else d16.resize(len);
    if (has_hi1()) {
      const size_t nw = (len + 63) >> 6;
      hi1.resize(nw);
      zero_parallel(hi1.mut_data(), nw, n_threads);
    }
    else if (mode == 4) hi8.resize(len);
  }

  size_t mem_bytes() const { return d8.size() + hi8.size() + d16.size() * 2 + hi1.size() * 8; }
  void release_range(size_t lo, size_t hi) {
    if (hi <= lo) return;
    if (is_byte_mode()) madvise_dontneed_inner(d8.storage, lo, hi);
    else madvise_dontneed_inner(d16.storage, lo, hi);
    if (has_hi1()) madvise_dontneed_inner(hi1.storage, (lo + 63) >> 6, hi >> 6);
    else if (mode == 4) madvise_dontneed_inner(hi8.storage, lo, hi);
  }

  template <typename Fn> static inline decltype(auto) dispatch_mode4(uint8_t m, Fn&& fn) {
    switch (m) {
      case 0: return fn(std::integral_constant<uint8_t, 0>{});
      case 2: return fn(std::integral_constant<uint8_t, 2>{});
      case 3: return fn(std::integral_constant<uint8_t, 3>{});
      default: return fn(std::integral_constant<uint8_t, 4>{});
    }
  }

  template <typename Fn> inline decltype(auto) with_reader(Fn&& fn) const {
    const uint8_t* p8 = d8.data();
    const uint8_t* h8 = hi8.data();
    const uint8_t sc = sep_code;
    const uint16_t* p16 = d16.data();
    const uint64_t* h1 = hi1.data();
    const uint32_t sv = sep_val;
    switch (mode) {
      case 0: return fn([=](size_t i) { return uint32_t(p8[i]); });
      case 2: return fn([=](size_t i) { return uint32_t(p16[i]); });
      case 3: return fn([=](size_t i) { return uint32_t(p16[i]) | (uint32_t((h1[i >> 6] >> (i & 63)) & 1ULL) << 16); });
      case 5: return fn([=](size_t i) { const uint8_t x = p8[i]; return x == sc ? sv : uint32_t(x); });
      default: return fn([=](size_t i) { return uint32_t(p16[i]) | (uint32_t(h8[i]) << 16); });
    }
  }

  inline uint32_t at(size_t pos) const { return with_reader([&](auto get) { return get(pos); }); }
  inline void copy_to_u32(size_t beg, size_t len, uint32_t* __restrict__ out) const {
    if (has_hi1()) {
      const uint16_t* p = d16.data() + beg;
      for (size_t i = 0; i < len; ++i) out[i] = p[i];
      const uint64_t* h1 = hi1.data();
      for (size_t pos = beg, off = 0; off < len; ) {
        const unsigned bit = unsigned(pos & 63u);
        const size_t take = std::min<size_t>(64u - bit, len - off);
        uint64_t mk = h1[pos >> 6] >> bit;
        if (take < 64u) mk &= (1ULL << take) - 1ULL;
        while (mk) { out[off + size_t(ctz64(mk))] |= 65536u; mk &= mk - 1ULL; }
        pos += take;
        off += take;
      }
      return;
    }
    with_reader([&](auto get) { for (size_t i = 0; i < len; ++i) out[i] = get(beg + i); });
  }

  template <typename Fn> inline void for_each_skip(size_t lo, size_t hi, size_t skip, Fn&& fn) const {
    with_reader([&](auto get) { for (size_t i = lo; i < hi; ++i) if (i != skip) fn(i, get(i)); });
  }

  inline uint32_t lcp(size_t pa, size_t pb, uint32_t lim) const {
    if (is_byte_mode()) {
      const uint8_t* a = d8.data() + pa;
      const uint8_t* b = d8.data() + pb;
      uint32_t i = 0;
      while (i < lim && a[i] == b[i]) ++i;
      return i;
    }
    if (mode == 2) {
      const uint16_t* a = d16.data() + pa;
      const uint16_t* b = d16.data() + pb;
      uint32_t i = 0;
      while (i < lim && a[i] == b[i]) ++i;
      return i;
    }
    return with_reader([&](auto get) { uint32_t i = 0; while (i < lim && get(pa + i) == get(pb + i)) ++i; return i; });
  }

  inline bool equals_u32(size_t beg, const uint32_t* doc, uint32_t L) const {
    return with_reader([&](auto get) { for (uint32_t i = 0; i < L; ++i) if (get(beg + i) != doc[i]) return false; return true; });
  }

  template <typename GenFn> void fill_by_word(int n_threads, GenFn&& sym_at) {
    if (!n) return;
    const size_t nw = (n + 63) >> 6;
    uint8_t* p8 = d8.mut_data();
    uint8_t* h8 = hi8.mut_data();
    uint16_t* p16 = d16.mut_data();
    uint64_t* h1 = hi1.mut_data();
    const bool map_sep = (mode == 5);
    const uint32_t sv = sep_val, sc = uint32_t(sep_code);
    dispatch_mode4(map_sep ? 0 : mode, [&](auto m_tag) {
      constexpr uint8_t MD = decltype(m_tag)::value;
      parallel_for(nw, n_threads, [&](size_t wlo, size_t whi, int) {
        for (size_t w = wlo; w < whi; ++w) {
          const size_t i0 = w << 6, i1 = std::min(n, i0 + 64);
          uint64_t bits = 0;
          for (size_t i = i0; i < i1; ++i) {
            uint32_t sym = sym_at(i);
            if (map_sep && sym == sv) sym = sc;
            if constexpr (MD == 0) p8[i] = uint8_t(sym);
            else p16[i] = uint16_t(sym);
            if constexpr (MD == 4) h8[i] = uint8_t(sym >> 16);
            else if constexpr (MD == 3) if (sym >> 16) bits |= 1ULL << (i - i0);
          }
          if constexpr (MD == 3) h1[w] = bits;
        }
      });
    });
  }

  template <typename DocsT> void fill_docs(const DocsT& docs, size_t M, uint32_t SEP, int n_threads, int32_t unused_sep_code) {
    allocate(M, SEP, n_threads, unused_sep_code);
    if (!M) return;
    uint8_t* p8 = d8.mut_data();
    uint8_t* h8 = hi8.mut_data();
    uint16_t* p16 = d16.mut_data();
    uint64_t* h1 = hi1.mut_data();
    const uint32_t sep_w = (mode == 5) ? uint32_t(sep_code) : SEP;
    dispatch_mode4((mode == 5) ? 0 : mode, [&](auto m_tag) {
      constexpr uint8_t MD = decltype(m_tag)::value;
      auto put = [&](size_t pos, uint32_t w, size_t wf, size_t wl) {
        if constexpr (MD == 0) p8[pos] = uint8_t(w);
        else p16[pos] = uint16_t(w);
        if constexpr (MD == 4) h8[pos] = uint8_t(w >> 16);
        else if constexpr (MD == 3) if (w >> 16) {
          const size_t wd = pos >> 6;
          const uint64_t b = 1ULL << (pos & 63);
          if (wd == wf || wd == wl) __atomic_fetch_or(&h1[wd], b, __ATOMIC_RELAXED);
          else h1[wd] |= b;
        }
      };
      put(0, sep_w, SIZE_MAX, SIZE_MAX);
      parallel_for(docs.size(), n_threads, [&](size_t lo, size_t hi, int) {
        if (lo >= hi) return;
        const size_t wf = docs.corpus_begin(lo) >> 6, wl = (docs.corpus_begin(hi - 1) + docs.lens[hi - 1]) >> 6;
        for (size_t d = lo; d < hi; ++d) {
          const size_t pos = docs.corpus_begin(d);
          const uint32_t* p = docs[d];
          const uint32_t L = docs.lens[d];
          for (uint32_t i = 0; i < L; ++i) put(pos + i, p[i], wf, wl);
          put(pos + L, sep_w, wf, wl);
        }
      });
    });
  }

  void append_sections(std::vector<Section>& secs) const {
    secs.push_back(is_byte_mode() ? as_sec(kSecCorpusMain, d8) : as_sec(kSecCorpusMain, d16));
    if (has_hi1()) secs.push_back(as_sec(kSecCorpusAux, hi1));
    else if (mode == 4) secs.push_back(as_sec(kSecCorpusAux, hi8));
  }

  bool map_sections(const char* base, const SectionEntry* main_s, const SectionEntry* aux_s, size_t len, uint8_t m_in, uint16_t sc, uint32_t sv) {
    clear();
    if (!main_s || !valid_mode(m_in) || len > (1ULL << 40) || (m_in == 5 && (sc > 255u || sv != 256u))) return false;
    mode = m_in;
    n = len;
    sep_code = static_cast<uint8_t>(sc);
    sep_val = sv;
    if (!(is_byte_mode() ? (d8.map_sec(base, *main_s) && d8.size() == len) : (d16.map_sec(base, *main_s) && d16.size() == len))) return false;
    if (has_hi1()) return aux_s && hi1.map_sec(base, *aux_s) && hi1.size() == (len ? ((len + 63) >> 6) : 0);
    if (mode == 4) return aux_s && hi8.map_sec(base, *aux_s) && hi8.size() == len;
    return aux_s == nullptr;
  }
};

template <typename K> inline uint32_t flat_hash32(K k) {
  if constexpr (sizeof(K) == 4) return static_cast<uint32_t>(k) * 2654435761u;
  else {
    uint64_t x = static_cast<uint64_t>(k);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    return static_cast<uint32_t>(x ^ (x >> 33));
  }
}

template <typename K, bool UseGen, uint32_t InitCap = 1024, bool PreAlloc = false> struct OpenHashTable {
  struct Entry {
    K key;
    uint32_t val;
  };

  static constexpr uint32_t kValMask = (1u << 24) - 1u, kGenShift = 24;
  std::vector<Entry> tab;
  std::vector<uint32_t> used;
  uint32_t mask = 0, shift = 32, cnt = 0, cur_gen = 1;
  OpenHashTable() { if constexpr (PreAlloc) init(InitCap); }
  void init(uint32_t cap = InitCap) {
    tab.assign(cap, Entry{K(0), 0u});
    used.clear();
    if constexpr (!UseGen && PreAlloc) used.reserve(cap / 2u);
    mask = cap - 1u;
    shift = 32u - static_cast<uint32_t>(__builtin_ctz(cap));
    cnt = 0;
    cur_gen = 1;
  }

  inline uint32_t probe(K k, bool& hit) const {
    const Entry* __restrict__ tp = tab.data();
    const uint32_t cg = cur_gen, m = mask;
    uint32_t i = UseGen ? (flat_hash32(k) >> shift) : (flat_hash32(k) & m);
    while (UseGen ? ((tp[i].val >> kGenShift) == cg) : (tp[i].val != 0u)) {
      if (tp[i].key == k) { hit = true; return i; }
      i = (i + 1u) & m;
    }
    hit = false;
    return i;
  }

  void clear() {
    if constexpr (UseGen) {
      if (tab.empty() || (tab.size() > 4096 && cnt < 1000)) { init(4096); return; }
      if (tab.size() > 2048 && cnt < 450) { init(2048); return; }
      if (++cur_gen >= 255u) { std::memset(tab.data(), 0, tab.size() * sizeof(Entry)); cur_gen = 1; }
    } else if (mask) {
      if (!PreAlloc && tab.size() > InitCap * 4 && used.size() * 4 < InitCap) { init(InitCap); return; }
      if (PreAlloc || used.size() * 8 < tab.size()) for (uint32_t i : used) tab[i].val = 0u;
      else std::memset(tab.data(), 0, tab.size() * sizeof(Entry));
      used.clear();
    }
    cnt = 0;
  }

  void grow() {
    if (tab.size() >= (1ULL << 31)) throw std::overflow_error("OpenHashTable capacity exceeded");
    const uint32_t ncap = tab.empty() ? InitCap : static_cast<uint32_t>(tab.size() * 2), og = cur_gen;
    auto old = std::move(tab);
    init(ncap);
    for (const auto& e : old) if (UseGen ? ((e.val >> kGenShift) == og) : (e.val != 0u)) {
      bool dummy;
      const uint32_t i = probe(e.key, dummy);
      if constexpr (UseGen) tab[i] = Entry{e.key, (1u << kGenShift) | (e.val & kValMask)};
      else { tab[i] = e; used.push_back(i); }
      ++cnt;
    }
  }

  inline uint32_t get(K k) const {
    if constexpr (!PreAlloc) if (!mask) return 0u;
    bool hit;
    const uint32_t i = probe(k, hit);
    return hit ? (UseGen ? (tab[i].val & kValMask) : tab[i].val) : 0u;
  }

  inline uint32_t& upsert(K k, bool& is_new) {
    if (__builtin_expect(!mask || (uint64_t(cnt) + 1ULL) * 10ULL > (uint64_t(mask) + 1ULL) * 6ULL, 0)) grow();
    bool hit;
    const uint32_t i = probe(k, hit);
    is_new = !hit;
    if (!hit) { tab[i].key = k; used.push_back(i); ++cnt; }
    return tab[i].val;
  }

  inline uint32_t& upsert(K k) { bool is_new; return upsert(k, is_new); }
  inline void set_nz(K k, uint32_t v) { bool is_new; upsert(k, is_new) = v; }
  inline uint32_t get_or_insert(K k, uint32_t new_val, bool& inserted) {
    if (__builtin_expect(new_val > kValMask, 0)) throw std::overflow_error("GenFlatMap value exceeds 24-bit limit");
    if (__builtin_expect(!mask || (uint64_t(cnt) + 1ULL) * 10ULL > (uint64_t(mask) + 1ULL) * 6ULL, 0)) grow();
    bool hit;
    const uint32_t i = probe(k, hit);
    if (hit) { inserted = false; return tab[i].val & kValMask; }
    tab[i] = Entry{k, (cur_gen << kGenShift) | (new_val & kValMask)};
    ++cnt;
    inserted = true;
    return new_val;
  }
};

template <typename K, size_t InitCap = 1024> using FlatMap = OpenHashTable<K, false, uint32_t(InitCap), false>;
template <typename K> using GenFlatMap = OpenHashTable<K, true, 4096u, false>;
struct DiscountBuckets {
  uint32_t once = 0, twice = 0, three_plus = 0;
  inline void move(uint64_t before, uint64_t after) {
    once += (after == 1) - (before == 1);
    twice += (after == 2) - (before == 2);
    three_plus += (after >= 3) - (before >= 3);
  }
  inline double sum(const D3& d) const { return d[0] * once + d[1] * twice + d[2] * three_plus; }
};

inline double disc_of(uint64_t c, const D3& d) { return c ? (c == 1 ? d[0] : (c == 2 ? d[1] : d[2])) : 0.0; }
inline const double* inv2049_tbl() {
  static const auto t = [] { std::array<double, 2049> a{}; for (uint32_t i = 1; i <= 2048; ++i) a[i] = 1.0 / double(i); return a; }();
  return t.data();
}

static inline double fast_inv_u32(uint32_t x) {
  return __builtin_expect(x <= 2048u, 1) ? inv2049_tbl()[x] : (1.0 / double(x));
}

struct Affine {
  double direct = 0.0, keep = 1.0;
  inline void append(double a, double b) { direct += keep * a; keep *= b; }
  inline void append(const Affine& o) { direct += keep * o.direct; keep *= o.keep; }
  inline void append_interval(double prod, uint32_t deg, bool hit) {
    if (hit) direct += keep * ((1.0 - prod) * fast_inv_u32(deg));
    keep *= prod;
  }

  inline double apply(double q) const { return direct + keep * q; }
};

struct Documents {
  const uint32_t* tokens;
  const uint32_t* lens;
  std::vector<size_t> offsets, nonempty;
  std::vector<uint32_t> leaf_from;
  std::atomic<size_t> next{0};
  Documents(const uint32_t* t, const uint32_t* l, size_t n) : tokens(t), lens(l), offsets(n + 1, 0) {
    for (size_t d = 0; d < n; ++d) offsets[d + 1] = offsets[d] + l[d];
  }

  size_t size() const { return offsets.size() - 1; } size_t total() const { return offsets.back(); }
  size_t corpus_begin(size_t d) const { return offsets[d] + d + 1; } const uint32_t* operator[](size_t d) const { return tokens + offsets[d]; }
  bool own_corpus() const { return !leaf_from.empty(); }
  bool valid(uint32_t vocab, int threads) const {
    std::atomic<bool> ok{true};
    parallel_for(total(), threads, [&](size_t lo, size_t hi, int) {
      if (lo < hi && std::any_of(tokens + lo, tokens + hi, [&](uint32_t w) { return w >= vocab; })) ok.store(false, std::memory_order_relaxed);
    });
    return ok.load(std::memory_order_relaxed);
  }

  void schedule() {
    for (size_t d = 0; d < size(); ++d) if (lens[d]) nonempty.push_back(d);
    std::sort(nonempty.begin(), nonempty.end(), [&](size_t a, size_t b) { return lens[a] > lens[b]; });
  }

  template <class Visit> void consume(size_t batch, Visit visit) {
    steal_range(next, nonempty.size(), batch, [&](size_t i) { visit(nonempty[i]); });
  }
};

struct Rule {
  // Both sides borrow the caller's token buffer for the duration of the native call.
  struct Side {
    const Word* ptr;
    size_t len;
    const Word* begin() const { return ptr; }
    const Word* end() const { return ptr + len; }
    Word operator[](size_t i) const { return ptr[i]; }
    bool operator==(Side b) const { return len == b.len && std::equal(begin(), end(), b.begin()); }
  };
  Side from, to;
  std::vector<size_t> border;
  Rule(const Word* a, size_t n, const Word* b, size_t m) : from{a, n}, to{b, m} {
    if (!n || !m) throw std::invalid_argument("empty replacement");
    if (n == 1) return;
    border.resize(n);
    for (size_t i = 1, k = 0; i < n; ++i) {
      while (k && a[i] != a[k]) k = border[k - 1];
      if (a[i] == a[k]) ++k;
      border[i] = k;
    }
  }

  bool can_overlap() const { return !border.empty() && border.back() != 0; }

  template <typename TokT, typename Emit> size_t scan_slice(const TokT* src, size_t len, Emit&& emit_range) const {
    const size_t m = from.len;
    size_t hits = 0, start = 0, k = 0;
    for (size_t i = 0; i < len; ++i) {
      const Word w = static_cast<Word>(src[i]);
      while (k && w != from[k]) k = border[k - 1];
      if (w == from[k] && ++k == m) { emit_range(start, i + 1 - m, true); start = i + 1; k = 0; ++hits; }
    }
    if (hits) emit_range(start, len, false);
    return hits;
  }
};

// ============================================================================
// [2] Parallel Repeat-Only Suffix Index (EdgeStore, FlatNode24, ColdNode12, PackedRep)
// ============================================================================
template <typename IdxT> struct EdgePack {
  static constexpr int TOK_SHIFT = sizeof(IdxT) == 4 ? 32 : 40;
  static constexpr uint64_t DST_MASK = (1ULL << TOK_SHIFT) - 1;
  static inline uint32_t tok_of(uint64_t td) { return static_cast<uint32_t>(td >> TOK_SHIFT); }
  static inline IdxT dst_of(uint64_t td) { return static_cast<IdxT>(td & DST_MASK); }
  static inline uint64_t pack(uint32_t w, IdxT dst) { return (uint64_t(w) << TOK_SHIFT) | uint64_t(dst); }
};

template <typename IdxT> struct EdgeStore {
  EdgeMode mode = EdgeMode::Raw8;
  size_t n_edges = 0;
  MappedVec<uint8_t> e6;
  MappedVec<uint64_t> e8;
  void allocate(size_t n, EdgeMode m) {
    clear();
    mode = m;
    n_edges = n;
    if (m != EdgeMode::Raw8) {
      if (n) {
        const size_t w = edge_byte_width(m), pad = edge_pad_bytes(m);
        e6.resize(n * w + pad);
        std::memset(e6.mut_data() + n * w, 0, pad);
      }
    } else e8.resize(n);
  }

  void clear() { n_edges = 0; e6.release(); e8.release(); }
  size_t size() const { return n_edges; } size_t mem_bytes() const { return e6.size() + e8.size() * sizeof(uint64_t); }
  inline void set_edge(size_t idx, uint32_t w, IdxT dst) {
    if (mode != EdgeMode::Raw8) store_packed_edge(mode, e6.mut_data(), idx, pack_packed_edge(mode, w, uint64_t(dst)));
    else e8.mut(idx) = EdgePack<IdxT>::pack(w, dst);
  }

  static inline uint32_t tok_of_buf(EdgeMode m, const uint8_t* p6, const uint64_t* p8, size_t idx) {
    return m != EdgeMode::Raw8 ? tok_of_packed_raw(m, load_u64_unaligned(p6 + size_t(edge_byte_width(m)) * idx)) : EdgePack<IdxT>::tok_of(p8[idx]);
  }

  static inline IdxT dst_of_buf(EdgeMode m, const uint8_t* p6, const uint64_t* p8, size_t idx) {
    return m != EdgeMode::Raw8 ? dst_of_packed_raw<IdxT>(m, load_u64_unaligned(p6 + size_t(edge_byte_width(m)) * idx)) : EdgePack<IdxT>::dst_of(p8[idx]);
  }

  inline uint32_t tok_at(size_t idx) const { return tok_of_buf(mode, e6.data(), e8.data(), idx); }
  inline IdxT dst_at(size_t idx) const { return dst_of_buf(mode, e6.data(), e8.data(), idx); }
  template <EdgeMode EM, bool WantIdx>
  static inline std::conditional_t<WantIdx, uint64_t, IdxT> find_impl(
      const uint8_t* p6, const uint64_t* p8, uint64_t lo, uint64_t hi, uint32_t w, IdxT* out_dst = nullptr) {
    constexpr bool is_pk = (EM != EdgeMode::Raw8);
    constexpr size_t stride = (EM == EdgeMode::Pack10_30) ? 5u : 6u;
    constexpr int lsh = (EM == EdgeMode::Pack10_30) ? 24 : (is_pk ? 16 : 0);
    constexpr int sh = (EM == EdgeMode::Pack10_30) ? 30 : (EM == EdgeMode::Pack20_28 ? 28 : (EM == EdgeMode::Pack16_32 ? 32 : EdgePack<IdxT>::TOK_SHIFT));
    constexpr int s_key = sh + lsh;
    constexpr uint64_t dmask = (1ULL << sh) - 1;
    const uint64_t target = uint64_t(w) << s_key;
    auto load_raw = [&](uint64_t i) -> uint64_t {
      if constexpr (is_pk) return load_u64_unaligned(p6 + stride * i);
      else return p8[i];
    };
    auto key_of = [](uint64_t raw) -> uint64_t {
      if constexpr (is_pk) return raw << lsh;
      else return raw;
    };
    auto pref = [&](uint64_t i) {
      if constexpr (is_pk) __builtin_prefetch(p6 + stride * i, 0, 1);
      else __builtin_prefetch(p8 + i, 0, 1);
    };
    auto miss = []() { if constexpr (WantIdx) return UINT64_MAX; else return IdxT(0); };
    auto hit = [&](uint64_t i, uint64_t raw) {
      const IdxT d = static_cast<IdxT>(raw & dmask);
      if constexpr (WantIdx) { if (out_dst) *out_dst = d; return i; } else return d;
    };
    uint64_t len = hi - lo;
    if constexpr (AG_LIN_THRESH > 0) {
      if (len <= uint64_t(AG_LIN_THRESH)) {
        for (; lo < hi; ++lo) {
          const uint64_t raw = load_raw(lo), u = key_of(raw);
          if (u >= target) return ((u >> s_key) == w) ? hit(lo, raw) : miss();
        }
        return miss();
      }
    } else if (!len) return miss();
    while (len >= 64) {
      const uint64_t half = len >> 1, q = half >> 1;
      pref(lo + q);
      pref(lo + half + q);
      lo += (key_of(load_raw(lo + half)) < target) ? half : 0;
      len -= half;
    }
    while (len > 1) {
      const uint64_t half = len >> 1;
      lo += (key_of(load_raw(lo + half)) < target) ? half : 0;
      len -= half;
    }
    uint64_t raw = load_raw(lo);
    if (key_of(raw) < target) { if (++lo >= hi) return miss(); raw = load_raw(lo); }
    return ((key_of(raw) >> s_key) == w) ? hit(lo, raw) : miss();
  }

  template <int Shift> static inline uint64_t find_u48(const uint8_t* p6, uint64_t lo, uint64_t hi, uint32_t w, IdxT* out_dst) {
    return find_impl<(Shift == 28 ? EdgeMode::Pack20_28 : EdgeMode::Pack16_32), true>(p6, nullptr, lo, hi, w, out_dst);
  }

  inline IdxT find_dst_runtime(uint64_t lo, uint64_t hi, uint32_t w) const {
    if (mode == EdgeMode::Pack20_28) return find_impl<EdgeMode::Pack20_28, false>(e6.data(), nullptr, lo, hi, w);
    if (mode == EdgeMode::Pack10_30) return find_impl<EdgeMode::Pack10_30, false>(e6.data(), nullptr, lo, hi, w);
    if (mode == EdgeMode::Pack16_32) return find_impl<EdgeMode::Pack16_32, false>(e6.data(), nullptr, lo, hi, w);
    return find_impl<EdgeMode::Raw8, false>(nullptr, e8.data(), lo, hi, w);
  }

  template <EdgeSpec ES> inline IdxT find_dst_spec(uint64_t lo, uint64_t hi, uint32_t w) const {
    if constexpr (ES == EdgeSpec::Pack20_28) return find_impl<EdgeMode::Pack20_28, false>(e6.data(), nullptr, lo, hi, w);
    else if constexpr (ES == EdgeSpec::Pack10_30) return find_impl<EdgeMode::Pack10_30, false>(e6.data(), nullptr, lo, hi, w);
    else return find_dst_runtime(lo, hi, w);
  }

  template <EdgeSpec ES> inline uint64_t find_slot_spec(uint64_t lo, uint64_t hi, uint32_t w, IdxT* out_dst) const {
    if constexpr (ES == EdgeSpec::Pack20_28) return find_impl<EdgeMode::Pack20_28, true>(e6.data(), nullptr, lo, hi, w, out_dst);
    else if constexpr (ES == EdgeSpec::Pack10_30) return find_impl<EdgeMode::Pack10_30, true>(e6.data(), nullptr, lo, hi, w, out_dst);
    else return find_range(lo, hi, w, out_dst);
  }

  inline uint64_t find_range(uint64_t lo, uint64_t hi, uint32_t w, IdxT* out_dst = nullptr) const {
    return dispatch_edge_mode(mode, [&](auto t) { return find_impl<decltype(t)::value, true>(e6.data(), e8.data(), lo, hi, w, out_dst); });
  }

  void append_sections(std::vector<Section>& secs) const {
    secs.push_back(mode != EdgeMode::Raw8 ? as_sec(kSecEdges, e6) : as_sec(kSecEdges, e8));
  }

  bool map_section(const char* base, const SectionEntry& s, EdgeMode m) {
    clear();
    mode = m;
    if (m != EdgeMode::Raw8) {
      if (!e6.map_sec(base, s)) return false;
      const size_t w = edge_byte_width(m), pad = edge_pad_bytes(m), sz = e6.size();
      if (!sz) { n_edges = 0; return true; }
      if (sz <= pad || (sz - pad) % w != 0) return false;
      n_edges = (sz - pad) / w;
      return true;
    }
    if (!e8.map_sec(base, s)) return false;
    n_edges = e8.size();
    return true;
  }
};
// FlatNode<uint32_t> (24B): occ_flags=[31:has_sep | 30:is_inl | 29..0:occ]; len16/cstar16/b1_16/b2_16 overflow to OvTable at 0xFFFF.
template <typename IdxT> struct FlatNode;
template <> struct FlatNode<uint32_t> {
  using LinkT = int32_t;
  uint32_t edge_begin;
  int32_t link;
  uint32_t occ_flags;
  uint16_t len16, cstar16;
  union {
    struct { uint32_t tot_cs; uint16_t b1_16, b2_16; } full;
    struct { uint8_t edge6[6]; uint16_t tot_cs16; } inl;
  };
};
static_assert(sizeof(FlatNode<uint32_t>) == 24 && alignof(FlatNode<uint32_t>) == 4);

// ColdNode12 (12B): w1=[31:is_inl | 30..24:len-1 | 23..20:occ | 19..16:cstar | 15:has_sep | 14..11:edge_cnt | 10..7:tot_cs | 6..4:b1 | 3..1:b2];
// when is_inl=1, {w0, w1[0..15]} holds packed 40/48-bit inline edge; when is_inl=0, w0 is edge_begin.
struct ColdNode12 {
  int32_t link;
  uint32_t w0, w1;
};
static_assert(sizeof(ColdNode12) == 12 && alignof(ColdNode12) == 4);

template <> struct alignas(64) FlatNode<uint64_t> {
  using LinkT = int64_t;
  uint64_t edge_begin;
  int64_t link, len;
  uint64_t occ, tot_cs;
  uint32_t cstar;
  union  {
    struct { uint32_t b1, b2; } bk;
    uint64_t inline_td;
  };
};
static_assert(sizeof(FlatNode<uint64_t>) == 64);

template <typename IdxT> struct Pair2 { IdxT p0, p1; };
static_assert(sizeof(Pair2<uint32_t>) == 8 && sizeof(Pair2<uint64_t>) == 16);

template <typename IdxT> struct PackedRep {
  uint8_t mode = 2;
  size_t n = 0;
  BigVec<uint16_t> lo16;
  BigVec<uint8_t> hi8;
  BigVec<uint64_t> hi1;
  BigVec<IdxT> raw;
  static inline size_t est_bytes(size_t M, size_t S_rep) {
    const size_t p2 = ((M + 63) >> 6) * sizeof(uint64_t);
    return (sizeof(IdxT) == 4 && S_rep <= (1ULL << 25)) ? (M * 3ULL + p2 * (S_rep <= (1ULL << 24) ? 1ULL : 2ULL)) : (M * sizeof(IdxT) + p2);
  }

  void clear() {
    n = 0;
    BigVec<uint16_t>().swap(lo16);
    BigVec<uint8_t>().swap(hi8);
    BigVec<uint64_t>().swap(hi1);
    BigVec<IdxT>().swap(raw);
  }

  void allocate(size_t len, size_t S_rep, int n_threads) {
    clear();
    n = len;
    if (!len) return;
    if constexpr (sizeof(IdxT) == 4) if (S_rep <= (1ULL << 25)) {
      mode = (S_rep <= (1ULL << 24)) ? 0 : 1;
      lo16.resize(len);
      hi8.resize(len);
      if (mode == 1) {
        const size_t nw = (len + 63) >> 6;
        hi1.resize(nw);
        zero_parallel(hi1.data(), nw, n_threads);
      }
      return;
    }
    mode = 2;
    raw.resize(len);
  }

  inline void prefetch_w(size_t pos) const {
    if (mode <= 1) { __builtin_prefetch(lo16.data() + pos, 1, 0); __builtin_prefetch(hi8.data() + pos, 1, 0); } else __builtin_prefetch(raw.data() + pos, 1, 0);
  }

  inline void set_mt(size_t pos, IdxT val) {
    if (mode <= 1) {
      const uint32_t v = static_cast<uint32_t>(val);
      lo16[pos] = static_cast<uint16_t>(v & 0xFFFFu);
      hi8[pos] = static_cast<uint8_t>((v >> 16) & 0xFFu);
      if (mode == 1 && (v >> 24)) __atomic_fetch_or(&hi1[pos >> 6], 1ULL << (pos & 63), __ATOMIC_RELAXED);
    } else raw[pos] = val;
  }

  inline IdxT at(size_t pos) const {
    if (mode <= 1) {
      uint32_t v = uint32_t(lo16[pos]) | (uint32_t(hi8[pos]) << 16);
      if (mode == 1) v |= static_cast<uint32_t>((hi1[pos >> 6] >> (pos & 63)) & 1ULL) << 24;
      return static_cast<IdxT>(v);
    }
    return raw[pos];
  }
};

struct P2BitSet {
  BigVec<uint64_t> bits;
  void allocate(size_t M, int n_threads) {
    const size_t nw = (M + 63) / 64;
    bits.resize(nw);
    zero_parallel(bits.data(), nw, n_threads);
  }

  void clear() { BigVec<uint64_t>().swap(bits); }
  inline void set_mt(size_t pos) { __atomic_fetch_or(&bits[pos >> 6], 1ULL << (pos & 63), __ATOMIC_RELAXED); }
  inline bool test(size_t pos) const { return !bits.empty() && (((bits[pos >> 6] >> (pos & 63)) & 1ULL) != 0ULL); }
};

template <typename IdxT> static inline bool keep_cached_rep_budget(size_t M, size_t S_rep) {
  return PackedRep<IdxT>::est_bytes(M, S_rep) <= (256ULL << 20);
}

template <typename IdxT> struct DocsCorpusView {
  const uint32_t* flat = nullptr;
  const IdxT* ds = nullptr;
  size_t n_docs = 0, M = 0;
  uint32_t SEP = 0;
  BigVec<uint32_t> doc_hint;
  void init(const uint32_t* fl, const IdxT* doc_starts, size_t nd, size_t m_len, uint32_t sep) {
    flat = fl;
    ds = doc_starts;
    n_docs = nd;
    M = m_len;
    SEP = sep;
    const size_t nb = (M >> 6) + 2;
    doc_hint.resize(nb);
    uint32_t* hp = doc_hint.data();
    for (size_t b = 0, d = 0; b < nb; ++b) {
      while (d < nd && size_t(ds[d + 1]) <= (b << 6)) ++d;
      hp[b] = static_cast<uint32_t>(d);
    }
  }

  void clear() { BigVec<uint32_t>().swap(doc_hint); flat = nullptr; ds = nullptr; n_docs = M = 0; }
  inline uint32_t at(size_t pos) const {
    if (pos == 0 || pos + 1 >= M) return SEP;
    size_t d = size_t(doc_hint[pos >> 6]);
    while (d < n_docs && size_t(ds[d + 1]) <= pos) ++d;
    return (pos == size_t(ds[d])) ? SEP : flat[pos - d - 1];
  }
};

template <typename IdxT, typename KeyFn>
void parallel_bucket_sort(size_t n, size_t n_buckets, int n_threads, KeyFn key_of, BigVec<IdxT>& off, BigVec<IdxT>& out) {
  const int nt = (n_buckets > 262144) ? std::min(worker_count(n, n_threads), 8) : worker_count(n, n_threads);
  BigVec<IdxT> cnt(size_t(nt) * n_buckets);
  const size_t step = (n + size_t(nt) - 1) / size_t(nt);
  auto each_part = [&](auto&& body) {
    parallel_for(size_t(nt), nt, [&](size_t t0, size_t t1, int) {
      for (size_t t = t0; t < t1; ++t) {
        const size_t lo = std::min(n, t * step);
        body(cnt.data() + t * n_buckets, lo, std::min(n, lo + step));
      }
    });
  };

  each_part([&](IdxT* c, size_t lo, size_t hi) {
    std::memset(c, 0, n_buckets * sizeof(IdxT));
    for (size_t i = lo; i < hi; ++i) { const int64_t k = key_of(i); if (k >= 0) ++c[size_t(k)]; }
  });
  off.resize(n_buckets + 1);
  size_t acc = 0;
  auto prefix_range = [&](size_t blo, size_t bhi, size_t cur) {
    for (size_t b = blo; b < bhi; ++b) {
      off[b] = static_cast<IdxT>(cur);
      for (int t = 0; t < nt; ++t) {
        IdxT& cell = cnt[size_t(t) * n_buckets + b];
        const size_t v = size_t(cell);
        cell = static_cast<IdxT>(cur);
        cur += v;
      }
    }
    return cur;
  };

  if (nt > 1 && n_buckets >= 1024) {
    const int pnt = worker_count(n_buckets / 256, nt);
    std::vector<size_t> bsum(size_t(pnt) + 1, 0);
    parallel_for(n_buckets, pnt, [&](size_t blo, size_t bhi, int tid) {
      size_t s = 0;
      for (int t = 0; t < nt; ++t) {
        const IdxT* c = cnt.data() + size_t(t) * n_buckets;
        for (size_t b = blo; b < bhi; ++b) s += size_t(c[b]);
      }
      bsum[size_t(tid) + 1] = s;
    });
    for (int t = 1; t <= pnt; ++t) bsum[size_t(t)] += bsum[size_t(t) - 1];
    acc = bsum[size_t(pnt)];
    parallel_for(n_buckets, pnt, [&](size_t blo, size_t bhi, int tid) { prefix_range(blo, bhi, bsum[size_t(tid)]); });
  } else acc = prefix_range(0, n_buckets, 0);
  off[n_buckets] = static_cast<IdxT>(acc);
  out.resize(acc);
  IdxT* op = out.data();
  each_part([&](IdxT* c, size_t lo, size_t hi) {
    for (size_t i = lo; i < hi; ++i) {
      const int64_t k = key_of(i);
      if (k >= 0) op[size_t(c[size_t(k)]++)] = static_cast<IdxT>(i);
    }
  });
}

template <int KeyBits, typename T, typename KeyFn> inline T* radix11_sort(T* a, T* b, size_t n, KeyFn key_of) {
  if (n <= 24) {
    for (size_t i = 1; i < n; ++i) {
      const T cur = a[i];
      const uint64_t ck = key_of(cur);
      size_t j = i;
      while (j > 0 && key_of(a[j - 1]) > ck) { a[j] = a[j - 1]; --j; }
      a[j] = cur;
    }
    return a;
  }

  if (n < 512) { std::sort(a, a + n); return a; }
  constexpr int Passes = (KeyBits + 10) / 11;
  size_t cnt[Passes][2048]{};
  for (size_t i = 0; i < n; ++i) {
    const uint64_t k = key_of(a[i]);
    for (int p = 0; p < Passes; ++p) ++cnt[p][(k >> (p * 11)) & 2047u];
  }

  T* src = a;
  T* dst = b;
  for (int p = 0; p < Passes; ++p) {
    size_t* c = cnt[p];
    const int lim = (p + 1 == Passes && KeyBits < Passes * 11) ? (1 << (KeyBits - p * 11)) : 2048;
    if (std::any_of(c, c + lim, [&](size_t v) { return v == n; })) continue;
    size_t sum = 0;
    for (int v = 0; v < lim; ++v) { const size_t t = c[v]; c[v] = sum; sum += t; }
    for (size_t i = 0, sh = size_t(p * 11); i < n; ++i) dst[c[(key_of(src[i]) >> sh) & 2047u]++] = src[i];
    std::swap(src, dst);
  }

  return src;
}

template <typename PosT, typename TokT>
void parallel_sa_lcp_bwt(BigVec<TokT>& T, size_t M, uint32_t alpha, int n_threads, BigVec<PosT>& sa, BigVec<PosT>& b_off, size_t& rank_of_last,
                         BigVec<PosT>& lcp, CompactSeq& bwt, size_t& idx_sa0, uint32_t orig_max_bwt = 0, const uint16_t* dec_map = nullptr,
                         int32_t unused_sep_code = -1) {
  if (!M) {
    sa.clear();
    b_off.assign(size_t(alpha) + 2, PosT(0));
    rank_of_last = 0;
    lcp.clear();
    bwt.clear();
    idx_sa0 = 0;
    return;
  }

  const TokT* tp = T.data();
  const size_t NB = size_t(alpha) + 1;
  const int nt = worker_count(M, n_threads);
  uint32_t H0 = 3, kbits = 32;
  int key_passes = 6;
  if constexpr (sizeof(TokT) == 1) { H0 = 8; kbits = 8; key_passes = (alpha < 128u) ? 5 : 6; }
  else if constexpr (sizeof(TokT) == 2) {
    if (alpha < 512u) { H0 = 8; kbits = 9; } else if (alpha < 4096u) { H0 = 6; kbits = 12; } else { H0 = 5; kbits = 16; }
  } else {
    if (alpha < (1u << 17)) { H0 = 4; kbits = 17; key_passes = 5; } else if (alpha < (1u << 21)) { H0 = 4; kbits = 21; }
  }

  uint32_t CMP_D = H0;
  while (CMP_D < 32u) CMP_D *= 2u;
  parallel_bucket_sort(M, NB, n_threads, [&](size_t i) -> int64_t { return tp[i]; }, b_off, sa);
  PosT* sap = sa.data();
  BigVec<PosT> isa(M);
  PosT* isap = isa.data();
  struct Unres { PosT lo, hi; };
  auto by_len_desc = [](const Unres& a, const Unres& b) {
    return (uint64_t(a.hi) - uint64_t(a.lo)) > (uint64_t(b.hi) - uint64_t(b.lo));
  };

  auto merge_vec = [](const std::vector<std::vector<Unres>>& src, std::vector<Unres>& dst) {
    dst.clear();
    size_t tot = 0;
    for (const auto& v : src) tot += v.size();
    dst.reserve(tot);
    for (const auto& v : src) dst.insert(dst.end(), v.begin(), v.end());
  };

  const size_t ntu = static_cast<size_t>(nt);
  std::vector<std::vector<Unres>> unres_t(ntu), def_t(ntu);
  std::vector<Unres> tasks;
  tasks.reserve(NB);
  const size_t split_thresh = (NB <= 1024) ? std::max<size_t>(131072, M / std::max<size_t>(1, size_t(nt) * 10))
                                           : std::max<size_t>(262144, M / std::max<size_t>(1, size_t(nt) * 6));
  BigVec<PosT> sub_off, sub_idx, tmp_s;
  for (size_t b = 0; b < NB; ++b) {
    const size_t lo = size_t(b_off[b]), hi = size_t(b_off[b + 1]), len = hi - lo;
    if (!len) continue;
    if (len <= split_thresh) {
      tasks.push_back({static_cast<PosT>(lo), static_cast<PosT>(hi)});
      continue;
    }
    parallel_bucket_sort(len, NB, n_threads, [&](size_t i) -> int64_t { return tp[size_t(sap[lo + i]) + 1]; }, sub_off, sub_idx);
    tmp_s.resize(len);
    parallel_for(len, nt, [&](size_t s0, size_t s1, int) { for (size_t i = s0; i < s1; ++i) tmp_s[i] = sap[lo + size_t(sub_idx[i])]; });
    parallel_for(len, nt, [&](size_t s0, size_t s1, int) { std::memcpy(sap + lo + s0, tmp_s.data() + s0, (s1 - s0) * sizeof(PosT)); });
    const size_t sub_target = std::max<size_t>(16384, split_thresh / 4);
    for (size_t s = 0, cur_lo = lo; s < NB; ++s) {
      const size_t end_s = lo + size_t(sub_off[s + 1]);
      if (end_s > cur_lo && (end_s - cur_lo >= sub_target || s + 1 == NB)) {
        tasks.push_back({static_cast<PosT>(cur_lo), static_cast<PosT>(end_s)});
        cur_lo = end_s;
      }
    }
  }

  BigVec<PosT>().swap(sub_off);
  BigVec<PosT>().swap(sub_idx);
  BigVec<PosT>().swap(tmp_s);
  std::sort(tasks.begin(), tasks.end(), by_len_desc);
  size_t heavy_end = 0;
  while (heavy_end < tasks.size() && (size_t(tasks[heavy_end].hi) - size_t(tasks[heavy_end].lo)) >= 2048) ++heavy_end;
  auto key_next = [&](size_t p) -> uint64_t {
    if constexpr (sizeof(TokT) == 1) {
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
      return __builtin_bswap64(load_u64_unaligned(tp + p + 1)) >> 8;
#else
      return load_u64_unaligned(tp + p + 1) >> 8;
#endif
    } else {
      uint64_t k = tp[p + 1];
      for (uint32_t d = 2; d < H0; ++d) k = (k << kbits) | uint64_t(tp[p + d]);
      return k;
    }
  };

  auto sort_runs = [&](size_t lo, size_t len, auto& buf, auto& tmp, auto&& fill, auto&& sort_fn, auto&& key_of, auto&& pos_of, auto&& on_run) {
    using E = typename std::decay_t<decltype(buf)>::value_type;
    E sbuf[32];
    E* bp_in = len <= 32 ? sbuf : (buf.resize(len), buf.data());
    if (len >= 512) tmp.resize(len);
    fill(bp_in);
    const E* bp = sort_fn(bp_in, len >= 512 ? tmp.data() : nullptr, len);
    for (size_t i = 0; i < len; ) {
      const uint64_t k0 = key_of(bp[i]);
      size_t j = i + 1;
      while (j < len && key_of(bp[j]) == k0) ++j;
      for (size_t k = i; k < j; ++k) sap[lo + k] = pos_of(bp[k]);
      on_run(lo + i, lo + j, j == len);
      i = j;
    }
  };

  std::atomic<size_t> next_h{0}, next_l{heavy_end};
  parallel_for(size_t(nt), nt, [&](size_t, size_t, int tid) {
    using KV = std::pair<uint64_t, PosT>;
    BigVec<KV> buf, tmp;
    auto& uq = unres_t[size_t(tid)];
    auto& dq = def_t[size_t(tid)];
    auto kv_key = [](const KV& x) { return x.first; };
    auto kv_pos = [](const KV& x) { return x.second; };
    auto kv_sort = [&](KV* a, KV* b, size_t n) {
      return key_passes == 5 ? radix11_sort<55>(a, b, n, kv_key) : radix11_sort<64>(a, b, n, kv_key);
    };
    auto set_rank = [&](size_t a, size_t b) {
      const PosT rk = static_cast<PosT>(b - 1);
      for (size_t k = a; k < b; ++k) isap[size_t(sap[k])] = rk;
    };
    auto cmpD = [&](PosT pa, PosT pb) -> int {
      for (uint32_t d = H0; d < CMP_D; ++d) {
        const TokT ta = tp[size_t(pa) + d], tb = tp[size_t(pb) + d];
        if (ta != tb) return ta < tb ? -1 : 1;
        if (!ta) return 0;
      }
      return 0;
    };
    auto run_task = [&](const Unres& tk) {
      const size_t lo = size_t(tk.lo), len = size_t(tk.hi) - lo;
      if (len == 1) { isap[size_t(sap[lo])] = static_cast<PosT>(lo); return; }
      sort_runs(lo, len, buf, tmp,
          [&](KV* bp_in) {
            for (size_t i = 0; i < len; ++i) {
              if (i + 16 < len) __builtin_prefetch(tp + size_t(sap[lo + i + 16]) + 1, 0, 0);
              const PosT p = sap[lo + i];
              bp_in[i] = {key_next(size_t(p)), p};
            }
          }, kv_sort, kv_key, kv_pos,
          [&](size_t a, size_t b, bool) {
            if (b - a == 1) { isap[size_t(sap[a])] = static_cast<PosT>(a); return; }
            if (b - a > 64) {
              set_rank(a, b);
              uq.push_back({static_cast<PosT>(a), static_cast<PosT>(b)});
              return;
            }
            std::sort(sap + a, sap + b, [&](PosT x, PosT y) { return cmpD(x, y) < 0; });
            for (size_t x = a; x < b; ) {
              size_t y = x + 1;
              while (y < b && cmpD(sap[x], sap[y]) == 0) ++y;
              set_rank(x, y);
              if (y - x > 1) dq.push_back({static_cast<PosT>(x), static_cast<PosT>(y)});
              x = y;
            }
          });
    };
    steal_range(next_h, heavy_end, 1, [&](size_t bi) { run_task(tasks[bi]); });
    steal_range(next_l, tasks.size(), 64, [&](size_t bi) { run_task(tasks[bi]); });
  });
  std::vector<Unres> large, small, deferred;
  for (auto& v : unres_t) for (const auto& u : v) ((uint64_t(u.hi) - uint64_t(u.lo) > 64) ? large : small).push_back(u);
  merge_vec(def_t, deferred);
  std::vector<std::vector<Unres>>().swap(unres_t);
  std::vector<std::vector<Unres>>().swap(def_t);
  for (size_t h = H0; !large.empty() || !small.empty() || !deferred.empty(); h *= 2) {
    if (h >= CMP_D && !deferred.empty()) {
      small.insert(small.end(), deferred.begin(), deferred.end());
      std::vector<Unres>().swap(deferred);
    }
    else if (large.empty() && small.empty() && !deferred.empty()) { h = CMP_D; small.swap(deferred); }
    std::vector<std::vector<Unres>> next_l(ntu), next_s(ntu), upd_t(ntu);
    if (large.size() > 1) std::sort(large.begin(), large.end(), by_len_desc);
    std::atomic<size_t> nxt_l{0}, nxt_s{0};
    parallel_for(size_t(nt), nt, [&](size_t, size_t, int tid) {
      constexpr bool is32 = (sizeof(PosT) == 4);
      using Elem = std::conditional_t<is32, uint64_t, std::pair<uint64_t, PosT>>;
      auto& nl = next_l[size_t(tid)];
      auto& ns = next_s[size_t(tid)];
      auto& up = upd_t[size_t(tid)];
      BigVec<Elem> buf, tmp;
      auto e_key = [](const Elem& e) -> uint64_t {
        if constexpr (is32) return e >> 32;
        else return e.first;
      };
      auto e_pos = [](const Elem& e) -> PosT {
        if constexpr (is32) return static_cast<PosT>(e);
        else return e.second;
      };
      auto e_sort = [&](Elem* a, Elem* b, size_t n) { return radix11_sort<(is32 ? 32 : 64)>(a, b, n, e_key); };
      auto rank_at = [&](PosT p) -> uint64_t {
        return (size_t(p) + h < M) ? (uint64_t(isap[size_t(p) + h]) + 1ULL) : 0ULL;
      };
      auto process_block = [&](const Unres& blk) {
        const size_t lo = size_t(blk.lo), len = size_t(blk.hi) - lo;
        if (len == 2) {
          const uint64_t r0 = rank_at(sap[lo]), r1 = rank_at(sap[lo + 1]);
          if (r0 != r1) {
            if (r0 > r1) std::swap(sap[lo], sap[lo + 1]);
            up.push_back({static_cast<PosT>(lo), static_cast<PosT>(lo + 1)});
          }
          else ns.push_back(blk);
          return;
        }
        sort_runs(lo, len, buf, tmp,
            [&](Elem* bp_in) {
              for (size_t i = 0; i < len; ++i) {
                if constexpr (is32) if (i + 16 < len) {
                  const size_t pn = size_t(sap[lo + i + 16]) + h;
                  if (pn < M) __builtin_prefetch(isap + pn, 0, 0);
                }
                const PosT p = sap[lo + i];
                const uint64_t rk = rank_at(p);
                if constexpr (is32) bp_in[i] = (rk << 32) | uint64_t(p);
                else bp_in[i] = {rk, p};
              }
            }, e_sort, e_key, e_pos,
            [&](size_t a, size_t b, bool at_end) {
              const Unres sub{static_cast<PosT>(a), static_cast<PosT>(b)};
              if (!at_end) up.push_back(sub);
              if (b - a > 64) nl.push_back(sub);
              else if (b - a > 1) ns.push_back(sub);
            });
      };
      steal_range(nxt_l, large.size(), 1, [&](size_t idx) { process_block(large[idx]); });
      steal_range(nxt_s, small.size(), 512, [&](size_t idx) { process_block(small[idx]); });
    });
    parallel_for(size_t(nt), nt, [&](size_t lo, size_t hi, int) {
      for (size_t t = lo; t < hi; ++t) {
        const auto& u = upd_t[t];
        for (size_t idx = 0; idx < u.size(); ++idx) {
          if (idx + 8 < u.size()) __builtin_prefetch(isap + size_t(sap[size_t(u[idx + 8].lo)]), 1, 0);
          const size_t a = size_t(u[idx].lo), b_ = size_t(u[idx].hi);
          const PosT rk = static_cast<PosT>(b_ - 1);
          for (size_t k = a; k < b_; ++k) {
            if (k + 16 < b_) __builtin_prefetch(isap + size_t(sap[k + 16]), 1, 0);
            isap[size_t(sap[k])] = rk;
          }
        }
      }
    });
    merge_vec(next_l, large);
    merge_vec(next_s, small);
  }

  rank_of_last = size_t(isap[M - 1]);
  PosT* phip = isap;
  phip[size_t(sap[0])] = static_cast<PosT>(M);
  parallel_for(M - 1, nt, [&](size_t lo, size_t hi, int) {
    for (size_t r = lo + 1; r <= hi; ++r) {
      if (r + 16 <= hi) __builtin_prefetch(phip + size_t(sap[r + 16]), 1, 0);
      phip[size_t(sap[r])] = sap[r - 1];
    }
  });
  parallel_for(M, nt, [&](size_t lo, size_t hi, int) {
    for (size_t i = lo, k = 0; i < hi; ++i) {
      const size_t j = size_t(phip[i]);
      if (j == M) { phip[i] = 0; k = 0; continue; }
      if (i + 16 < hi) {
        const size_t jn = size_t(phip[i + 16]);
        if (jn < M) __builtin_prefetch(tp + jn, 0, 0);
      }
      bool lcp_done = false;
      if constexpr (sizeof(TokT) == 1) {
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        while (i + k + 8 <= M && j + k + 8 <= M) {
          const uint64_t x = load_u64_unaligned(tp + i + k) ^ load_u64_unaligned(tp + j + k);
          if (x) { k += size_t(__builtin_ctzll(x) >> 3); lcp_done = true; break; }
          k += 8;
        }
#endif
      }
      if (!lcp_done) while (tp[i + k] == tp[j + k] && tp[i + k] != 0) ++k;
      phip[i] = static_cast<PosT>(k);
      if (k) --k;
    }
  });
  bwt.allocate(M, dec_map ? orig_max_bwt : (alpha - 1u), nt, unused_sep_code);
  std::atomic<size_t> sa0_pos{M};
  bwt.fill_by_word(nt, [&](size_t i) -> uint32_t {
    if (i + 16 < M) {
      const size_t sn = size_t(sap[i + 16]);
      if (sn > 0) __builtin_prefetch(tp + sn - 1, 0, 0);
    }
    const size_t s = size_t(sap[i]);
    if (s > 0) return dec_map ? uint32_t(dec_map[tp[s - 1]]) : (uint32_t(tp[s - 1]) - 1u);
    sa0_pos.store(i, std::memory_order_relaxed);
    return 0u;
  });
  idx_sa0 = sa0_pos.load(std::memory_order_relaxed);
  BigVec<TokT>().swap(T);
  lcp.resize(M);
  PosT* lcpp = lcp.data();
  parallel_for(M, nt, [&](size_t lo, size_t hi, int) {
    for (size_t r = lo; r < hi; ++r) {
      if (r + 16 < hi) __builtin_prefetch(phip + size_t(sap[r + 16]), 0, 0);
      lcpp[r] = phip[size_t(sap[r])];
    }
  });
}

struct ChunkRange {
  size_t lo, hi;
  int32_t giant_id;
};

struct GiantBucket { size_t lo, hi, c_first, c_last, node_id; };
static inline std::vector<size_t> order_chunks_desc(const std::vector<ChunkRange>& ch) {
  std::vector<size_t> ord(ch.size());
  std::iota(ord.begin(), ord.end(), 0);
  std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return (ch[a].hi - ch[a].lo) > (ch[b].hi - ch[b].lo); });
  return ord;
}

template <typename PosT, typename StateT, typename LenT, typename OccT, typename CstarT, uint64_t MaxStates>
size_t build_suffix_tree(const BigVec<PosT>& sa, const BigVec<PosT>& b_off, BigVec<PosT>& lcp_as_lp, uint32_t vocab_size, int n_threads,
                         BigVec<StateT>& st_link, CompactArr<LenT, StateT>& st_len, CompactArr<OccT, StateT>& st_occ, CompactArr<CstarT, StateT>& st_cstar,
                         std::vector<ChunkRange>& st_chunks, std::vector<size_t>& chunk_base, std::vector<GiantBucket>& giant_buckets, P2BitSet& has_p2) {
  const size_t M = sa.size();
  const int st_nt = worker_count(M, n_threads);
  st_chunks.clear();
  giant_buckets.clear();
  const size_t max_c_mem = std::max<size_t>(size_t(st_nt) * 2, (64ULL << 20) / std::max<size_t>(1, (size_t(vocab_size) + 1) * sizeof(PosT)));
  const size_t target = std::max<size_t>(65536, M / std::max<size_t>(1, std::min<size_t>(max_c_mem, size_t(st_nt) * 5)));
  const size_t giant_thresh = std::max<size_t>(262144, target * 2);
  const PosT* lcpp = lcp_as_lp.data();
  size_t cur_lo = 0;
  for (size_t b = 1; b < b_off.size(); ++b) {
    const size_t b_lo = size_t(b_off[b - 1]), b_hi = size_t(b_off[b]);
    if (b_hi - b_lo > giant_thresh) {
      if (b_lo > cur_lo) { st_chunks.push_back({cur_lo, b_lo, -1}); cur_lo = b_lo; }
      std::vector<size_t> cuts;
      for (size_t i = b_lo + 1, sub_lo = b_lo; i < b_hi; ++i) if (size_t(lcpp[i]) == 1 && i - sub_lo >= target) {
        cuts.push_back(i);
        sub_lo = i;
      }
      if (!cuts.empty()) {
        const int32_t gid = static_cast<int32_t>(giant_buckets.size());
        const size_t cf = st_chunks.size();
        size_t p = b_lo;
        for (size_t cut : cuts) { st_chunks.push_back({p, cut, gid}); p = cut; }
        st_chunks.push_back({p, b_hi, gid});
        giant_buckets.push_back({b_lo, b_hi, cf, st_chunks.size() - 1, 0});
        cur_lo = b_hi;
        continue;
      }
    }
    if (b_hi > cur_lo && (b_hi - cur_lo >= target || b + 1 == b_off.size())) {
      st_chunks.push_back({cur_lo, b_hi, -1});
      cur_lo = b_hi;
    }
  }

  if (cur_lo < M) st_chunks.push_back({cur_lo, M, -1});
  using OvPair = std::pair<StateT, uint32_t>;
  struct ChunkST {
    BigVec<StateT> link;
    BigVec<LenT> len;
    BigVec<OccT> occ;
    BigVec<CstarT> cstar;
    std::vector<OvPair> ov_len, ov_occ, ov_cstar;
    size_t max_depth = 1;
    uint32_t root_deg = 0;
    bool root_eos = false;
  };

  struct Frame {
    size_t id, l, d;
    uint32_t deg;
    bool has_eos;
  };

  const size_t n_chunks = st_chunks.size();
  std::vector<ChunkST> cst(n_chunks);
  has_p2.allocate(M, n_threads);
  const auto chunk_order = order_chunks_desc(st_chunks);
  std::atomic<int> state_ov{0};
  const PosT* sap = sa.data();
  PosT* lpp = lcp_as_lp.data();
  auto pack_small = []([[maybe_unused]] std::vector<OvPair>& ov_vec, [[maybe_unused]] size_t idx, uint64_t val, auto tag) {
    using ST = decltype(tag);
    if constexpr (sizeof(ST) == sizeof(PosT)) return static_cast<ST>(val);
    else if (val < uint64_t(std::numeric_limits<ST>::max())) return static_cast<ST>(val);
    else {
      ov_vec.emplace_back(static_cast<StateT>(idx), static_cast<uint32_t>(val));
      return std::numeric_limits<ST>::max();
    }
  };

  steal_chunks_tls(n_chunks, 1, n_threads,
      [](int) { std::vector<Frame> stk; stk.reserve(4096); return stk; },
      [&](size_t ci, int, std::vector<Frame>& stk) {
      if (state_ov.load(std::memory_order_relaxed)) return;
      const size_t c = chunk_order[ci], lo = st_chunks[c].lo, hi = st_chunks[c].hi, root_d = (st_chunks[c].giant_id >= 0) ? 1 : 0;
      auto& out = cst[c];
      const size_t est = (hi - lo) / (vocab_size <= 512u ? 4u : 6u) + 64u;
      out.link.reserve(est);
      out.len.reserve(est);
      out.occ.reserve(est);
      out.cstar.reserve(est);
      stk.clear();
      stk.push_back({0, lo, root_d, 0, false});
      size_t md = 1 + root_d, lc = root_d;
      bool pending_p2 = false;
      auto close_top = [&](size_t r_excl, size_t next_d, size_t& last_popped, size_t& lb) {
        const Frame top = stk.back();
        stk.pop_back();
        const size_t idx = top.id - 1;
        out.occ[idx] = pack_small(out.ov_occ, idx, r_excl - top.l, OccT{});
        out.cstar[idx] = pack_small(out.ov_cstar, idx, top.deg - (top.has_eos ? 1U : 0U), CstarT{});
        if (stk.back().d >= next_d) {
          out.link[idx] = static_cast<StateT>(stk.back().id);
          ++stk.back().deg;
          last_popped = 0;
        }
        else { last_popped = top.id; lb = top.l; }
      };
      for (size_t i = lo; i < hi; ++i) {
        const size_t nxt_lc = (i + 1 < hi) ? size_t(lpp[i + 1]) : root_d;
        lpp[i] = 0;
        size_t lb = (i == lo) ? lo : (i - 1), last_popped = 0;
        const bool use_pending = pending_p2;
        if (use_pending) { pending_p2 = false; lb = i - 2; } else while (stk.back().d > lc) close_top(i, lc, last_popped, lb);
        if (i > lo && stk.back().d < lc) {
          if (!last_popped && !use_pending && nxt_lc < lc) {
            has_p2.set_mt(M - 1 - size_t(sap[i - 1]));
            has_p2.set_mt(M - 1 - size_t(sap[i]));
            if (stk.back().d >= nxt_lc) {
              const StateT pid = static_cast<StateT>(stk.back().id);
              lpp[i - 1] = lpp[i] = pid;
              ++stk.back().deg;
            }
            else pending_p2 = true;
            md = std::max(md, stk.size() + 1 + root_d);
            lc = nxt_lc;
            continue;
          }
          const size_t idx = out.link.size(), nid = idx + 1;
          if (nid >= MaxStates) { state_ov.store(1, std::memory_order_relaxed); break; }
          out.link.push_back(StateT(0));
          out.len.push_back(pack_small(out.ov_len, idx, lc, LenT{}));
          out.occ.push_back(OccT(0));
          out.cstar.push_back(CstarT(0));
          bool eos0 = false;
          if (last_popped) out.link[last_popped - 1] = static_cast<StateT>(nid);
          else if (use_pending) lpp[i - 2] = lpp[i - 1] = static_cast<StateT>(nid);
          else { lpp[i - 1] = static_cast<StateT>(nid); eos0 = (M - size_t(sap[i - 1]) == lc); }
          stk.push_back({nid, lb, lc, 1, eos0});
          md = std::max(md, stk.size() + root_d);
        }
        if (nxt_lc <= stk.back().d) {
          lpp[i] = static_cast<StateT>(stk.back().id);
          ++stk.back().deg;
          if (M - size_t(sap[i]) == stk.back().d) stk.back().has_eos = true;
        }
        lc = nxt_lc;
      }
      size_t lp = 0, lb = 0;
      while (stk.size() > 1) close_top(hi, root_d, lp, lb);
      out.max_depth = md;
      out.root_deg = stk[0].deg;
      out.root_eos = stk[0].has_eos;
  });
  size_t next_id = 1;
  for (auto& gb : giant_buckets) gb.node_id = next_id++;
  chunk_base.assign(n_chunks + 1, next_id);
  size_t max_depth = 1;
  for (size_t c = 0; c < n_chunks; ++c) {
    chunk_base[c + 1] = chunk_base[c] + cst[c].link.size();
    max_depth = std::max(max_depth, cst[c].max_depth);
  }

  const size_t S_rep = chunk_base[n_chunks];
  if (state_ov.load(std::memory_order_relaxed) || S_rep >= MaxStates) return SIZE_MAX;
  auto merge_compact = [&](auto& dst_arr, auto get_vec, auto get_ov, auto init_roots) {
    using ST = typename std::decay_t<decltype(dst_arr.lo)>::value_type;
    dst_arr.resize(S_rep);
    std::vector<OvPair> all_ov;
    init_roots(all_ov);
    ST* dp = dst_arr.lo.data();
    steal_chunks(n_chunks, 1, n_threads, [&](size_t ci, int) {
      const size_t c = chunk_order[ci], base = chunk_base[c];
      auto& src = get_vec(cst[c]);
      if (!src.empty()) std::memcpy(dp + base, src.data(), src.size() * sizeof(ST));
      BigVec<ST>().swap(src);
    });
    for (size_t c = 0; c < n_chunks; ++c) {
      const StateT base = static_cast<StateT>(chunk_base[c]);
      auto& ov = get_ov(cst[c]);
      for (const auto& kv : ov) all_ov.emplace_back(static_cast<StateT>(base + kv.first), kv.second);
      std::vector<OvPair>().swap(ov);
    }
    dst_arr.build_ov(all_ov);
  };

  merge_compact(st_len, [](ChunkST& x) -> auto& { return x.len; }, [](ChunkST& x) -> auto& { return x.ov_len; }, [&](std::vector<OvPair>& ov) {
    st_len.set_direct(0, 0, ov);
    for (const auto& gb : giant_buckets) st_len.set_direct(gb.node_id, 1, ov);
  });
  merge_compact(st_occ, [](ChunkST& x) -> auto& { return x.occ; }, [](ChunkST& x) -> auto& { return x.ov_occ; }, [&](std::vector<OvPair>& ov) {
    st_occ.set_direct(0, M, ov);
    for (const auto& gb : giant_buckets) st_occ.set_direct(gb.node_id, gb.hi - gb.lo, ov);
  });
  merge_compact(st_cstar, [](ChunkST& x) -> auto& { return x.cstar; }, [](ChunkST& x) -> auto& { return x.ov_cstar; }, [&](std::vector<OvPair>& ov) {
    st_cstar.set_direct(0, 0, ov);
    for (const auto& gb : giant_buckets) {
      uint32_t deg = 0;
      bool eos = false;
      for (size_t c = gb.c_first; c <= gb.c_last; ++c) {
        deg += cst[c].root_deg;
        eos = eos || cst[c].root_eos;
      }
      st_cstar.set_direct(gb.node_id, deg - (eos ? 1u : 0u), ov);
    }
  });
  st_link.resize(S_rep);
  st_link[0] = 0;
  for (const auto& gb : giant_buckets) st_link[gb.node_id] = 0;
  StateT* lkp = st_link.data();
  steal_chunks(n_chunks, 1, n_threads, [&](size_t ci, int) {
    const size_t c = chunk_order[ci], base = chunk_base[c], cnt = cst[c].link.size();
    const StateT off = static_cast<StateT>(base - 1);
    const StateT parent_root = (st_chunks[c].giant_id >= 0) ? static_cast<StateT>(giant_buckets[size_t(st_chunks[c].giant_id)].node_id) : StateT(0);
    const StateT* src = cst[c].link.data();
    for (size_t j = 0; j < cnt; ++j) {
      const StateT lk = src[j];
      lkp[base + j] = lk ? static_cast<StateT>(lk + off) : parent_root;
    }
    if (cnt || parent_root) for (size_t i = st_chunks[c].lo, ie = st_chunks[c].hi; i < ie; ++i) {
      const StateT v = static_cast<StateT>(lpp[i]);
      lpp[i] = v ? static_cast<PosT>(v + off) : static_cast<PosT>(parent_root);
    }
    BigVec<StateT>().swap(cst[c].link);
  });
  return max_depth;
}

template <typename StateT> void build_hld(const BigVec<StateT>& st_link, BigVec<StateT>& hld_top) {
  const size_t S = st_link.size();
  hld_top.assign(S, 0);
  BigVec<StateT> c_head(S + 1, 0), bfs, sz(S, 1), heavy(S, 0);
  for (size_t v = 1; v < S; ++v) ++c_head[size_t(st_link[v]) + 1];
  for (size_t b = 1; b <= S; ++b) c_head[b] += c_head[b - 1];
  BigVec<StateT> c_arr(static_cast<size_t>(c_head[S])), cur(c_head.begin(), c_head.end() - 1);
  for (size_t v = 1; v < S; ++v) c_arr[size_t(cur[size_t(st_link[v])]++)] = static_cast<StateT>(v);
  bfs.reserve(S);
  bfs.push_back(0);
  for (size_t qi = 0; qi < bfs.size(); ++qi)
    for (size_t u = size_t(bfs[qi]), ei = size_t(c_head[u]), ee = size_t(c_head[u + 1]); ei < ee; ++ei) bfs.push_back(c_arr[ei]);
  for (size_t qi = S; qi-- > 1;) {
    const size_t v = size_t(bfs[qi]), p = size_t(st_link[v]);
    sz[p] += sz[v];
    if (!heavy[p] || sz[v] > sz[size_t(heavy[p])]) heavy[p] = static_cast<StateT>(v);
  }

  for (size_t qi = 0; qi < S; ++qi) {
    const size_t u = size_t(bfs[qi]), hu = size_t(heavy[u]);
    for (size_t ei = size_t(c_head[u]), ee = size_t(c_head[u + 1]); ei < ee; ++ei) {
      const size_t c = size_t(c_arr[ei]);
      hld_top[c] = (c == hu) ? hld_top[u] : static_cast<StateT>(c);
    }
  }
}

template <typename PosT, typename StateT, typename IdxT, typename LenT, typename OccT>
bool build_weiner_links(BigVec<PosT>& sa, const BigVec<PosT>& b_off, size_t rank_of_last, CompactSeq& bwt, size_t idx_sa0,
                        const std::vector<ChunkRange>& st_chunks, const std::vector<size_t>& chunk_base, const std::vector<GiantBucket>& giant_buckets,
                        const BigVec<StateT>& st_link, const CompactArr<LenT, StateT>& st_len, const CompactArr<OccT, StateT>& st_occ, const BigVec<StateT>& leaf_parent,
                        uint32_t vocab_size, size_t max_depth, int n_threads, BigVec<IdxT>& edge_head, EdgeStore<IdxT>& edges, BigVec<Pair2<IdxT>>& pair2,
                        BigVec<IdxT>& root_trans, std::vector<size_t>& out_giant_e_off, std::vector<size_t>& out_chunk_e_off, std::vector<size_t>& out_chunk_inl_off,
                        BigVec<uint8_t>& out_inl_e6, BigVec<uint64_t>& out_inl_e8, size_t& out_n_inline, PackedRep<IdxT>* scatter_rep = nullptr) {
  const size_t M = sa.size(), S_rep = st_link.size(), n_chunks = st_chunks.size(), NV = size_t(vocab_size) + 1;
  const uint32_t SEP = vocab_size;
  const PosT* sap = sa.data();
  const StateT *lk_p = st_link.data(), *lp_p = leaf_parent.data();
  auto ln_of = [&](size_t u) __attribute__((always_inline)) -> uint64_t { return st_len.get(u); };
  auto ordered_pair = [](IdxT a, IdxT b) -> Pair2<IdxT> { return a <= b ? Pair2<IdxT>{a, b} : Pair2<IdxT>{b, a}; };
  auto rev_pos = [&](size_t sa_i) -> IdxT { return static_cast<IdxT>(M - 1 - size_t(sap[sa_i])); };
  auto lf_step = [&](uint32_t w, size_t lf_base, size_t k) -> size_t {
    size_t b = lf_base + k;
    return (w == SEP && b >= rank_of_last) ? (b + 1) : b;
  };

  struct RootP2 {
    uint32_t w;
    Pair2<IdxT> pr;
    };
    struct RootLeaf { uint32_t w; IdxT pos;
  };

  std::vector<RootP2> root_p2;
  std::vector<RootLeaf> root_leaf;
  root_trans.assign(NV, 0);
  for (uint32_t w = 0; w <= vocab_size; ++w) {
    const size_t lo = size_t(b_off[w + 1]), hi = size_t(b_off[w + 2]);
    if (lo == hi) continue;
    if (hi - lo == 1) root_leaf.push_back({w, rev_pos(lo)});
    else if (hi - lo == 2) root_p2.push_back({w, ordered_pair(rev_pos(lo), rev_pos(lo + 1))});
    else {
      size_t u = size_t(lp_p[lo]);
      while (size_t(lk_p[u]) > 0) u = size_t(lk_p[u]);
      root_trans[w] = static_cast<IdxT>(u);
    }
  }

  BigVec<PosT> base_lf;
  if (n_chunks > 1) {
    base_lf.resize((n_chunks + 1) * NV);
    std::memset(base_lf.data(), 0, NV * sizeof(PosT));
    steal_chunks(n_chunks, 1, n_threads, [&](size_t c, int) {
      PosT* cnt = base_lf.data() + (c + 1) * NV;
      std::memset(cnt, 0, NV * sizeof(PosT));
      bwt.for_each_skip(st_chunks[c].lo, st_chunks[c].hi, idx_sa0, [&](size_t, uint32_t w) { ++cnt[w]; });
    });
    parallel_for(NV, worker_count((NV + 255) / 256, n_threads), [&](size_t wlo, size_t whi, int) {
      for (size_t c = 1; c <= n_chunks; ++c) {
        PosT* cur = base_lf.data() + c * NV;
        const PosT* prev = base_lf.data() + (c - 1) * NV;
        for (size_t w = wlo; w < whi; ++w) cur[w] = static_cast<PosT>(size_t(cur[w]) + size_t(prev[w]));
      }
    });
  }

  struct GiantEdgeInfo {
    uint32_t w;
    uint8_t kind;
    IdxT a, b;
  };

  std::vector<std::vector<GiantEdgeInfo>> giant_edges(giant_buckets.size());
  std::vector<size_t> giant_p2_cnt(giant_buckets.size(), 0);
  for (size_t g = 0; g < giant_buckets.size(); ++g) {
    const auto& gb = giant_buckets[g];
    const PosT* b0 = base_lf.data() + gb.c_first * NV;
    const PosT* b1 = base_lf.data() + (gb.c_last + 1) * NV;
    auto& ge = giant_edges[g];
    size_t p2c = 0;
    for (uint32_t w = 0; w <= vocab_size; ++w) {
      const size_t cnt = size_t(b1[w]) - size_t(b0[w]);
      if (!cnt) continue;
      const size_t lf_base = size_t(b_off[w + 1]) + size_t(b0[w]);
      if (cnt == 1) ge.push_back({w, 1, rev_pos(lf_step(w, lf_base, 0)), IdxT(0)});
      else if (cnt == 2) {
        const auto pr = ordered_pair(rev_pos(lf_step(w, lf_base, 0)), rev_pos(lf_step(w, lf_base, 1)));
        ge.push_back({w, 2, pr.p0, pr.p1});
        ++p2c;
      } else ge.push_back({w, 3, static_cast<IdxT>(lf_step(w, lf_base, 0)), static_cast<IdxT>(lf_step(w, lf_base, cnt - 1))});
    }
    giant_p2_cnt[g] = p2c;
  }

  const auto chunk_order = order_chunks_desc(st_chunks);
  struct VFrame { size_t node, first_k; };
  struct WalkScratch {
    std::vector<PosT> loc_off, cur_tmp;
    std::vector<uint32_t> active_w;
    BigVec<PosT> loc_pos;
    std::vector<VFrame> vstk;
    WalkScratch() { vstk.reserve(4096); }
  };

  auto bucket_chunk = [&](size_t c, WalkScratch& ws) {
    const size_t lo = st_chunks[c].lo, hi = st_chunks[c].hi;
    ws.active_w.clear();
    ws.loc_off.resize(NV + 1);
    size_t acc = 0;
    const PosT* b0 = (n_chunks > 1) ? (base_lf.data() + c * NV) : nullptr;
    const PosT* b1 = b0 ? (b0 + NV) : nullptr;
    if (!b0) {
      ws.cur_tmp.assign(NV, PosT(0));
      bwt.for_each_skip(lo, hi, idx_sa0, [&](size_t, uint32_t w) { ++ws.cur_tmp[w]; });
    }
    for (size_t w = 0; w < NV; ++w) {
      ws.loc_off[w] = static_cast<PosT>(acc);
      if (const size_t cnt = b0 ? (size_t(b1[w]) - size_t(b0[w])) : size_t(ws.cur_tmp[w])) {
        ws.active_w.push_back(uint32_t(w));
        acc += cnt;
      }
    }
    ws.loc_off[NV] = static_cast<PosT>(acc);
    ws.loc_pos.resize(acc);
    if (lo == hi || !acc) return;
    ws.cur_tmp.resize(NV);
    std::memcpy(ws.cur_tmp.data(), ws.loc_off.data(), NV * sizeof(PosT));
    PosT* cp = ws.cur_tmp.data();
    PosT* lp = ws.loc_pos.data();
    bwt.for_each_skip(lo, hi, idx_sa0, [&](size_t i, uint32_t w) { lp[size_t(cp[w]++)] = static_cast<PosT>(i); });
  };

  auto run_passes = [&](auto&& lca) -> bool {
    auto walk_chunk = [&](size_t c, bool need_dst, bool release_bwt_early, size_t S2_tot, size_t& cur_p2, Pair2<IdxT>* p2p,
                          WalkScratch& ws, auto&& emit) {
      bucket_chunk(c, ws);
      if (release_bwt_early) bwt.release_range(st_chunks[c].lo, st_chunks[c].hi);
      const size_t stop_root = (st_chunks[c].giant_id >= 0) ? giant_buckets[size_t(st_chunks[c].giant_id)].node_id : 0;
      const PosT* base_c = (n_chunks > 1) ? (base_lf.data() + c * NV) : nullptr;
      const PosT* pos_base = ws.loc_pos.data();
      for (uint32_t w : ws.active_w) {
        const size_t beg = ws.loc_off[w], cnt = ws.loc_off[w + 1] - beg;
        const PosT* pos_list = pos_base + beg;
        auto emit_chain = [&](size_t u, size_t stop, IdxT dst) {
          for (size_t x = u; x != stop; x = size_t(lk_p[x])) emit(x, w, dst);
        };
        auto leaf_dst = [&](size_t k) -> IdxT {
          return need_dst ? static_cast<IdxT>(S_rep + S2_tot + M - size_t(sap[size_t(pos_list[k])])) : IdxT(0);
        };
        auto p2_dst = [&](size_t k0, size_t k1) -> IdxT {
          if (!need_dst) { ++cur_p2; return IdxT(0); }
          p2p[cur_p2] = ordered_pair(static_cast<IdxT>(M - size_t(sap[size_t(pos_list[k0])])), static_cast<IdxT>(M - size_t(sap[size_t(pos_list[k1])])));
          return static_cast<IdxT>(S_rep + cur_p2++);
        };
        if (cnt == 1) {
          const size_t u = size_t(lp_p[size_t(pos_list[0])]);
          if (u != stop_root) emit_chain(u, stop_root, leaf_dst(0));
          continue;
        }
        if (cnt == 2) {
          const size_t u0 = size_t(lp_p[size_t(pos_list[0])]), u1 = size_t(lp_p[size_t(pos_list[1])]);
          if (u0 == u1) { if (u0 != stop_root) emit_chain(u0, stop_root, p2_dst(0, 1)); continue; }
          const size_t anc = (u0 != stop_root && u1 != stop_root) ? lca(u0, u1) : stop_root;
          if (u0 != anc) emit_chain(u0, anc, leaf_dst(0));
          if (u1 != anc) emit_chain(u1, anc, leaf_dst(1));
          if (anc != stop_root) emit_chain(anc, stop_root, p2_dst(0, 1));
          continue;
        }
        const size_t lf_base = size_t(b_off[w + 1]) + (base_c ? size_t(base_c[w]) : 0);
        ws.vstk.clear();
        ws.vstk.push_back({stop_root, 0});
        auto flush_node = [&](size_t top_node, size_t fk, size_t lk_k, size_t stop_anc) {
          if (top_node == stop_anc) return;
          IdxT dst = 0;
          if (lk_k == fk + 1) dst = p2_dst(fk, fk + 1);
          else if (need_dst) dst = (fk == lk_k) ? leaf_dst(fk)
                                                : static_cast<IdxT>(lca(size_t(lp_p[lf_step(w, lf_base, fk)]), size_t(lp_p[lf_step(w, lf_base, lk_k)])));
          emit_chain(top_node, stop_anc, dst);
        };
        for (size_t k = 0; k < cnt; ++k) {
          if (k + 12 < cnt) __builtin_prefetch(lp_p + size_t(pos_list[k + 12]), 0, 1);
          const size_t u = size_t(lp_p[size_t(pos_list[k])]);
          if (u == ws.vstk.back().node) continue;
          const size_t anc = lca(ws.vstk.back().node, u);
          size_t last_fk = k;
          while (ln_of(ws.vstk.back().node) > ln_of(anc)) {
            const VFrame top = ws.vstk.back();
            ws.vstk.pop_back();
            flush_node(top.node, top.first_k, k - 1, ln_of(ws.vstk.back().node) >= ln_of(anc) ? ws.vstk.back().node : anc);
            last_fk = top.first_k;
          }
          if (ws.vstk.back().node != anc) ws.vstk.push_back({anc, last_fk});
          if (ws.vstk.back().node != u) ws.vstk.push_back({u, k});
        }
        while (ws.vstk.size() > 1) {
          const VFrame top = ws.vstk.back();
          ws.vstk.pop_back();
          flush_node(top.node, top.first_k, cnt - 1, ws.vstk.back().node);
        }
      }
    };
    constexpr IdxT kFlagBit = IdxT(1) << (sizeof(IdxT) * 8 - 1), kValMask = ~kFlagBit;
    constexpr bool kIsFlat24 = (sizeof(IdxT) == 4);
    edge_head.resize(S_rep + 1);
    IdxT* ehd = edge_head.data();
    ehd[0] = 0;
    std::vector<size_t> chunk_E(n_chunks, 0), chunk_inl(n_chunks, 0), chunk_p2(n_chunks + 1, 0);
    const int c_nt = worker_count(n_chunks, n_threads);
    steal_chunks_tls(n_chunks, 1, c_nt, [](int) { return WalkScratch{}; }, [&](size_t ci, int, WalkScratch& ws) {
      const size_t c = chunk_order[ci], nlo = chunk_base[c], nhi = chunk_base[c + 1];
      if (nlo == nhi) return;
      std::memset(ehd + nlo, 0, (nhi - nlo) * sizeof(IdxT));
      size_t cnt_p2 = 0, cnt_e = 0;
      walk_chunk(c, false, false, 0, cnt_p2, nullptr, ws,
                 [&](size_t x, uint32_t w, IdxT) { ++ehd[x]; if (w == SEP) ehd[x] |= kFlagBit; ++cnt_e; });
      chunk_E[c] = cnt_e;
      chunk_p2[c + 1] = cnt_p2;
    });
    size_t p2_acc = 0;
    std::vector<size_t> giant_p2_base(giant_buckets.size(), 0);
    for (size_t g = 0; g < giant_buckets.size(); ++g) {
      giant_p2_base[g] = p2_acc;
      p2_acc += giant_p2_cnt[g];
    }
    for (size_t c = 0; c < n_chunks; ++c) {
      const size_t c_p2 = chunk_p2[c + 1];
      chunk_p2[c] = p2_acc;
      p2_acc += c_p2;
    }
    chunk_p2[n_chunks] = p2_acc;
    const size_t S2_walk = p2_acc, S2_tot = S2_walk + root_p2.size();
    const EdgeMode emode = select_edge_mode(vocab_size, S_rep + S2_tot + M);
    const bool can_inline = (S_rep > 1) && (!kIsFlat24 || emode != EdgeMode::Raw8), safe_cs16 = (vocab_size < 65534u);
    parallel_for(n_chunks, c_nt, [&](size_t clo, size_t chi, int) {
      for (size_t c = clo; c < chi; ++c) {
        if (can_inline) {
          size_t eo = 0, ni = 0;
          for (size_t v = chunk_base[c], ve = chunk_base[c + 1]; v < ve; ++v) {
            const IdxT raw = ehd[v];
            const size_t d = size_t(raw & kValMask);
            if (d == 1 && !(raw & kFlagBit) && (!kIsFlat24 || safe_cs16 || !st_occ.is_ov(v))) {
              ++ni;
              ehd[v] = kFlagBit;
            }
            else { eo += d; ehd[v] = static_cast<IdxT>(d); }
          }
          chunk_E[c] = eo;
          chunk_inl[c] = ni;
        } else for (size_t v = chunk_base[c], ve = chunk_base[c + 1]; v < ve; ++v) ehd[v] &= kValMask;
      }
    });
    size_t e_acc = 0, inl_acc = 0;
    out_giant_e_off.resize(giant_buckets.size());
    for (size_t g = 0; g < giant_buckets.size(); ++g) {
      out_giant_e_off[g] = e_acc;
      ehd[giant_buckets[g].node_id] = static_cast<IdxT>(e_acc);
      e_acc += giant_edges[g].size();
    }
    out_chunk_e_off.assign(n_chunks + 1, e_acc);
    out_chunk_inl_off.assign(n_chunks + 1, 0);
    for (size_t c = 0; c < n_chunks; ++c) {
      out_chunk_e_off[c + 1] = out_chunk_e_off[c] + chunk_E[c];
      out_chunk_inl_off[c] = inl_acc;
      inl_acc += chunk_inl[c];
    }
    out_chunk_inl_off[n_chunks] = inl_acc;
    const size_t E_out = out_chunk_e_off[n_chunks];
    out_n_inline = inl_acc;
    constexpr uint64_t MAX_E = kIsFlat24 ? uint64_t(0x7FFFFFFFu) : ((1ULL << 40) - 1);
    if (E_out > MAX_E || inl_acc > MAX_E || S_rep + S2_tot + M > (kIsFlat24 ? uint64_t(UINT32_MAX) : ((1ULL << 40) - 1))) return false;
    ehd[0] = 0;
    parallel_for(n_chunks, c_nt, [&](size_t clo, size_t chi, int) {
      for (size_t c = clo; c < chi; ++c) {
        size_t acc = out_chunk_e_off[c], iacc = out_chunk_inl_off[c];
        for (size_t v = chunk_base[c], ve = chunk_base[c + 1]; v < ve; ++v) {
          const IdxT raw = ehd[v];
          if (raw == kFlagBit) ehd[v] = kFlagBit | static_cast<IdxT>(iacc++);
          else { ehd[v] = static_cast<IdxT>(acc); acc += size_t(raw); }
        }
      }
    });
    ehd[S_rep] = static_cast<IdxT>(E_out);
    pair2.resize(S2_tot);
    Pair2<IdxT>* p2p = pair2.data();
    edges.allocate(E_out, emode);
    if (inl_acc) {
      if (emode != EdgeMode::Raw8) {
        const size_t ew = edge_byte_width(emode), epad = edge_pad_bytes(emode);
        out_inl_e6.resize(inl_acc * ew + epad);
        std::memset(out_inl_e6.data() + inl_acc * ew, 0, epad);
      } else out_inl_e8.resize(inl_acc);
    }
    if (scatter_rep) scatter_rep->allocate(M, S_rep, n_threads);
    for (size_t g = 0; g < giant_buckets.size(); ++g) {
      size_t pos = size_t(ehd[giant_buckets[g].node_id]), gp2 = giant_p2_base[g];
      for (const auto& ge : giant_edges[g]) {
        IdxT dst = (ge.kind == 1) ? static_cast<IdxT>(S_rep + S2_tot + size_t(ge.a))
                 : (ge.kind == 2) ? (p2p[gp2] = {ge.a, ge.b}, static_cast<IdxT>(S_rep + gp2++))
                 : static_cast<IdxT>(lca(size_t(lp_p[size_t(ge.a)]), size_t(lp_p[size_t(ge.b)])));
        edges.set_edge(pos++, ge.w, dst);
      }
      ehd[giant_buckets[g].node_id] = static_cast<IdxT>(pos);
    }
    std::vector<size_t> p2_order;
    p2_order.reserve(n_chunks);
    const size_t avg_ch = M / std::max<size_t>(1, n_chunks);
    for (int big = 1; big >= 0; --big)
      for (size_t c = 0; c < n_chunks; ++c) if ((st_chunks[c].hi - st_chunks[c].lo > 2 * avg_ch) == bool(big)) p2_order.push_back(c);
    uint8_t* e6p = edges.e6.mut_data();
    uint8_t* i6p = out_inl_e6.data();
    uint64_t* etd = edges.e8.mut_data();
    uint64_t* i8p = out_inl_e8.data();
    const bool is_pk = (emode != EdgeMode::Raw8);
    auto put = [&](uint8_t* p6, uint64_t* p8, size_t pos, uint32_t w, IdxT dst) {
      if (is_pk) store_packed_edge(emode, p6, pos, pack_packed_edge(emode, w, uint64_t(dst)));
      else p8[pos] = EdgePack<IdxT>::pack(w, dst);
    };
    std::unique_ptr<std::atomic<uint8_t>[]> lf_done;
    if (n_chunks > 1) {
      lf_done = std::make_unique<std::atomic<uint8_t>[]>(n_chunks + 1);
      for (size_t i = 0; i <= n_chunks; ++i) lf_done[i].store(0, std::memory_order_relaxed);
    }
    steal_chunks_tls(n_chunks, 1, c_nt, [](int) { return WalkScratch{}; }, [&](size_t ci, int, WalkScratch& ws) {
      const size_t c = p2_order[ci], nlo = chunk_base[c], nhi = chunk_base[c + 1];
      if (nlo < nhi) {
        size_t cur_p2 = chunk_p2[c];
        walk_chunk(c, true, true, S2_tot, cur_p2, p2p, ws,
                   [&](size_t x, uint32_t w, IdxT dst) {
                     const IdxT cur = ehd[x];
                     if (cur & kFlagBit) put(i6p, i8p, size_t(cur & kValMask), w, dst);
                     else { put(e6p, etd, size_t(cur), w, dst); ehd[x] = cur + 1; }
                   });
      } else bwt.release_range(st_chunks[c].lo, st_chunks[c].hi);
      if (n_chunks > 1) {
        auto rel_row = [&](size_t r) {
          const uint8_t need = (r == 0 || r == n_chunks) ? 1u : 2u;
          if (lf_done[r].fetch_add(1, std::memory_order_acq_rel) + 1u == need) madvise_dontneed_inner(base_lf, r * NV, (r + 1) * NV);
        };
        rel_row(c);
        rel_row(c + 1);
      }
      const size_t clo_r = st_chunks[c].lo, chi_r = st_chunks[c].hi;
      if (scatter_rep) for (size_t r = clo_r; r < chi_r; ++r) {
        if (r + 12 < chi_r) scatter_rep->prefetch_w(M - 1 - size_t(sap[r + 12]));
        scatter_rep->set_mt(M - 1 - size_t(sap[r]), static_cast<IdxT>(lp_p[r]));
      }
      madvise_dontneed_inner(sa, clo_r, chi_r);
    });
    for (const auto& rl : root_leaf) root_trans[rl.w] = static_cast<IdxT>(S_rep + S2_tot + size_t(rl.pos));
    for (size_t i = 0; i < root_p2.size(); ++i) {
      p2p[S2_walk + i] = root_p2[i].pr;
      root_trans[root_p2[i].w] = static_cast<IdxT>(S_rep + S2_walk + i);
    }
    return true;
  };

  const bool ok_edges = (max_depth <= 512)
      ? run_passes([&](size_t u, size_t v) -> size_t {
          while (u != v) { if (ln_of(u) > ln_of(v)) u = size_t(lk_p[u]); else v = size_t(lk_p[v]); } return u;
        })
      : [&]() {
          BigVec<StateT> hld_top;
          build_hld<StateT>(st_link, hld_top);
          const StateT* top_p = hld_top.data();
          return run_passes([&](size_t u, size_t v) -> size_t {
            while (top_p[u] != top_p[v]) {
              if (ln_of(size_t(top_p[u])) < ln_of(size_t(top_p[v]))) std::swap(u, v);
              u = size_t(lk_p[size_t(top_p[u])]);
            }
            return ln_of(u) < ln_of(v) ? u : v;
          });
        }();
  bwt.clear();
  BigVec<PosT>().swap(base_lf);
  return ok_edges;
}

// ============================================================================
// [3] 84-Param 4-Bin Discounts, select_hash_docs, solve_box_lm, Box-Newton & ChainKernels
// ============================================================================
struct Discounts {
  static constexpr uint32_t k_ord = 8, k_impl_cap = 64u;
  static constexpr size_t n_ord = k_ord - 1, n_bins = 4, n_param = n_ord * n_bins * 3;
  static constexpr double box_eps = 1e-4, reg_mu = 1e-4;
  static inline size_t rbin(uint64_t v) { return v <= 4u ? 0 : (v <= 32u ? 1 : (v <= 256u ? 2 : 3)); }
  static constexpr size_t pidx(size_t k, size_t b, size_t r) { return ((k - 2) * n_bins + b) * 3 + r; }
  static constexpr double lb(size_t) { return box_eps; }
  static constexpr double ub(size_t idx) { return double((idx % 3) + 1) - box_eps; }
  static constexpr double anchor(size_t idx) { return 0.5 * double((idx % 3) + 1); }
  std::array<double, n_param> params{};
  D3 d[n_bins][k_ord + 1]{};
  double inv_d0[n_bins][k_ord + 1]{}, inv_d[n_bins][k_ord + 1][3]{}, pref[n_bins][k_ord + 2]{}, tail_pow[n_bins][257]{}, prod_small[n_bins][17][17]{};
  static std::array<double, n_param> default_params() {
    std::array<double, n_param> p{};
    for (size_t i = 0; i < n_param; ++i) p[i] = anchor(i);
    return p;
  }

  static std::array<double, n_param> clamped(std::array<double, n_param> p) {
    for (size_t i = 0; i < n_param; ++i) p[i] = std::clamp(std::isfinite(p[i]) ? p[i] : anchor(i), lb(i), ub(i));
    return p;
  }

  Discounts() { set(default_params()); }
  explicit Discounts(const std::array<double, n_param>& p) { set(p); }
  void set(const std::array<double, n_param>& p) {
    params = clamped(p);
    for (size_t b = 0; b < n_bins; ++b) {
      for (size_t k = 2; k <= k_ord; ++k) {
        for (size_t r = 0; r < 3; ++r) {
          d[b][k][r] = params[pidx(k, b, r)];
          inv_d[b][k][r] = 1.0 / d[b][k][r];
        }
        inv_d0[b][k] = inv_d[b][k][0];
      }
      pref[b][2] = 1.0;
      for (size_t k = 2; k < k_ord; ++k) pref[b][k + 1] = pref[b][k] * d[b][k][0];
      tail_pow[b][0] = 1.0;
      for (int n = 1; n <= 256; ++n) tail_pow[b][n] = tail_pow[b][n - 1] * d[b][k_ord][0];
      for (uint32_t lo = 1; lo <= 16; ++lo) {
        double pr = 1.0;
        for (uint32_t hi = lo; hi <= 16; ++hi) prod_small[b][lo][hi] = (pr *= at(hi + 1, b)[0]);
      }
    }
  }

  inline const D3& at(uint32_t order, size_t b) const { return d[b][order < 2 ? k_ord : std::min(order, k_ord)]; }
  static inline uint32_t cap_hi(uint32_t lo, uint32_t hi) {
    return (uint64_t(hi) - uint64_t(lo) >= uint64_t(k_impl_cap)) ? uint32_t(uint64_t(lo) + uint64_t(k_impl_cap) - 1ULL) : hi;
  }

  inline double product(uint32_t lo, uint32_t hi, size_t b) const {
    if (lo > hi) return 1.0;
    lo = std::max(lo, 1u);
    if (hi <= 16u) return prod_small[b][lo][hi];
    const uint64_t hi_c = uint64_t(cap_hi(lo, hi));
    const uint64_t lo_ord = uint64_t(lo) + 1ULL, hi_ord = hi_c + 1ULL;
    if (hi_ord < uint64_t(k_ord)) return pref[b][hi_ord + 1ULL] / pref[b][lo_ord];
    return (lo_ord < uint64_t(k_ord) ? (pref[b][k_ord] / pref[b][lo_ord]) : 1.0) * tail_pow[b][hi_ord - std::max<uint64_t>(lo_ord, uint64_t(k_ord)) + 1ULL];
  }

  inline double up_step(uint32_t d_s, uint32_t hi_s, size_t b) const {
    return (hi_s - d_s < k_impl_cap) ? at(d_s + 1u, b)[0] : (d_s + 1u < k_ord ? (d[b][d_s + 1u][0] * inv_d0[b][k_ord]) : 1.0);
  }
};

static constexpr size_t kNP = Discounts::n_param;
[[gnu::always_inline]] static inline Affine eval_cont_layer(const D3& D, uint64_t c, double sd, double inv_tot) {
  return {c ? std::max(double(c) - disc_of(c, D), 0.0) * inv_tot : 0.0, std::min(1.0, sd * inv_tot)};
}

[[gnu::always_inline]] static inline Affine eval_cont_layer(
    const D3& D, uint64_t c, uint64_t b0, uint64_t b1, uint64_t b2, double inv_tot, double* out_sd = nullptr) {
  const double sd = double(b0) * D[0] + double(b1) * D[1] + double(b2) * D[2];
  if (out_sd) *out_sd = sd;
  return eval_cont_layer(D, c, sd, inv_tot);
}

[[gnu::always_inline]] static inline Affine eval_unif_interval(
    const Discounts& disc, uint32_t lo, uint32_t hi, uint32_t deg, bool live) {
  const double prod = disc.product(lo, hi, Discounts::rbin(deg));
  return {live ? (1.0 - prod) * fast_inv_u32(deg) : 0.0, prod};
}
// Layer packing: lo==0 => continuation node (hi=(bin<<8)|ko, b0/b1/b2=bucket counts, inv_val=1/tot);
// lo>0 => uniform interval [lo, hi] (b0=rbin, inv_val=hit ? 1/deg : 0).
struct Layer {
  uint32_t lo, hi, c, b0, b1, b2;
  double inv_val;
};
static_assert(sizeof(Layer) == 32);

struct TapeLayer {
  uint16_t lo, hi;
  uint32_t c, b0, b1, b2, denom;
};
static_assert(sizeof(TapeLayer) == 24);

struct PartTape {
  struct TokChunk {
    static constexpr size_t kTokCap = 4096, kLayCap = 45056;
    std::vector<double> q_base;
    std::vector<uint32_t> counts;
    BigVec<TapeLayer> layers;
    TokChunk() { q_base.reserve(kTokCap); counts.reserve(kTokCap); layers.reserve(kLayCap); }
  };

  struct Part {
    long double const_nats = 0.0L;
    std::vector<TokChunk> chunks;
    size_t n_tok = 0;
    static inline TapeLayer pack_lay(const Layer& L, uint32_t denom) {
      return (L.lo != 0u && L.hi >= 0xFFFFu) ? TapeLayer{0xFFFFu, 0xFFFFu, L.c, L.b0, L.lo, L.hi, denom}
                                             : TapeLayer{static_cast<uint16_t>(L.lo), static_cast<uint16_t>(L.hi), L.c, L.b0, L.b1, L.b2, denom};
    }
    inline void push_tok(double q, const Layer* lays, const uint32_t* denoms, uint32_t m_lay, bool reversed) {
      if (chunks.empty() || chunks.back().q_base.size() >= TokChunk::kTokCap || chunks.back().layers.size() + m_lay > TokChunk::kLayCap) {
        chunks.emplace_back();
        if (m_lay > TokChunk::kLayCap) chunks.back().layers.reserve(m_lay);
      }
      auto& ch = chunks.back();
      ch.q_base.push_back(q);
      ch.counts.push_back(m_lay);
      for (uint32_t s = 0; s < m_lay; ++s) {
        const uint32_t idx = reversed ? (m_lay - 1u - s) : s;
        ch.layers.push_back(pack_lay(lays[idx], denoms[idx]));
      }
      ++n_tok;
    }
  };

  std::vector<Part> parts;
  size_t total_tokens = 0;
  bool empty() const { for (const auto& pt : parts) if (pt.n_tok) return false; return true; }
  void release() { std::vector<Part>().swap(parts); total_tokens = 0; ag_trim_heap(); }
};

template <typename AtFn> static inline uint64_t hash_doc_content_fn(uint32_t len, AtFn&& at) {
  uint64_t h = mix64(uint64_t(len) ^ 0x9e3779b97f4a7c15ULL);
  for (uint32_t s = 0, ns = std::min(len, 16u); s < ns; ++s)
    h = mix64(h ^ (uint64_t(at((len <= 16u) ? s : uint32_t((uint64_t(s) * (len - 1u)) / 15u))) + 0x9e3779b97f4a7c15ULL));
  return h;
}

static inline uint64_t hash_doc_content(const uint32_t* doc, uint32_t len) {
  return hash_doc_content_fn(len, [&](uint32_t i) { return doc[i]; });
}

struct HashDocKey {
  uint64_t h;
  uint32_t len;
  size_t d;
};

static std::vector<size_t> finish_select_hash_docs(std::vector<HashDocKey>& keys, uint64_t budget_toks, uint64_t hash_cap, uint64_t* out_toks) {
  size_t keep = 0;
  uint64_t toks = 0;
  if (hash_cap < UINT64_MAX) { for (const auto& k : keys) if (k.h <= hash_cap) { toks += k.len; keys[keep++] = k; } }
  else {
    std::sort(keys.begin(), keys.end(), [](const HashDocKey& a, const HashDocKey& b) { return a.h < b.h; });
    for (; keep < keys.size() && toks < budget_toks;)
      for (const uint64_t kh = keys[keep].h; keep < keys.size() && keys[keep].h == kh; ++keep) toks += keys[keep].len;
  }

  std::sort(keys.begin(), keys.begin() + ptrdiff_t(keep), [](const HashDocKey& a, const HashDocKey& b) { return a.len > b.len; });
  std::vector<size_t> sel(keep);
  for (size_t i = 0; i < keep; ++i) sel[i] = keys[i].d;
  if (out_toks) *out_toks = toks;
  return sel;
}

template <typename LenFn, typename HashFn>
static inline std::vector<size_t> select_hash_docs(size_t n_docs, LenFn&& len_of, HashFn&& hash_of, uint64_t budget_toks, int threads,
    uint64_t* out_toks = nullptr, uint64_t hash_cap = UINT64_MAX) {
  std::vector<HashDocKey> keys;
  keys.reserve(n_docs);
  for (size_t d = 0; d < n_docs; ++d) if (const uint32_t l = len_of(d)) keys.push_back({0, l, d});
  if (!keys.empty()) parallel_for(keys.size(), worker_count(keys.size() / 256 + 1, threads), [&](size_t lo, size_t hi, int) {
    for (size_t i = lo; i < hi; ++i) keys[i].h = hash_of(keys[i].d);
  });
  return finish_select_hash_docs(keys, budget_toks, hash_cap, out_toks);
}

struct ExactEval {
  long double pure_bits = 0.0L, obj_nats = 0.0L;
  std::array<double, kNP> g{}, H_gn_diag{};
  std::vector<double> H_ex;
  void init(bool need_H = true) {
    pure_bits = obj_nats = 0.0L;
    g.fill(0.0);
    H_gn_diag.fill(0.0);
    if (need_H) H_ex.assign(kNP * kNP, 0.0);
    else H_ex.clear();
  }
};

static inline bool box_active(double x, double g, double lo, double hi, double tol) {
  return (x <= lo + tol && g > 0.0) || (x >= hi - tol && g < 0.0);
}

template <bool UseInvDiag = true>
static inline bool cholesky_factor(size_t n, const double* __restrict__ A, double diag_add, double* __restrict__ L, double eps = 1e-22) {
  for (size_t i = 0; i < n; ++i) {
    const double* __restrict__ Ai = A + i * n;
    double* __restrict__ Li = L + i * n;
    for (size_t j = 0; j < i; ++j) {
      const double* __restrict__ Lj = L + j * n;
      double s = Ai[j];
      for (size_t k = 0; k < j; ++k) s -= Li[k] * Lj[k];
      Li[j] = UseInvDiag ? (s * Lj[j]) : (s / Lj[j]);
    }
    double s = Ai[i] + diag_add;
    for (size_t k = 0; k < i; ++k) s -= Li[k] * Li[k];
    if (!(s > eps) || !std::isfinite(s)) return false;
    Li[i] = UseInvDiag ? (1.0 / std::sqrt(s)) : std::sqrt(s);
  }

  return true;
}

template <bool UseInvDiag = true>
static inline bool cholesky_solve_with_L(size_t n, const double* __restrict__ L, const double* __restrict__ b, double* __restrict__ x, double* __restrict__ y) {
  for (size_t i = 0; i < n; ++i) {
    const double* __restrict__ Li = L + i * n;
    double s = b[i];
    for (size_t k = 0; k < i; ++k) s -= Li[k] * y[k];
    y[i] = UseInvDiag ? (s * Li[i]) : (s / Li[i]);
  }

  for (size_t i = n; i-- > 0;) {
    double s = y[i];
    for (size_t k = i + 1; k < n; ++k) s -= L[k * n + i] * x[k];
    x[i] = UseInvDiag ? (s * L[i * n + i]) : (s / L[i * n + i]);
    if (!std::isfinite(x[i])) return false;
  }

  return true;
}

template <size_t N, bool UseInvDiag = true>
static inline bool cholesky_spd(const double* H, const double* b, double damp, double* x, double eps = 1e-22) {
  double L[N * N], y[N];
  return cholesky_factor<UseInvDiag>(N, H, damp, L, eps) && cholesky_solve_with_L<UseInvDiag>(N, L, b, x, y);
}

template <size_t NP> struct BoxLmOpts {
  std::array<double, NP> lb, ub;
  int max_iters = 20, max_tries = 8;
  double damp_init = 1e-2, max_step = 2.5, gnorm_tol = 1e-5, move_tol = 1e-6, act_tol = 0.0, qdec_tol = 0.0;
  double sc_cubic_tol = 0.0, sc_qdec_tol = 0.0, last_cubic_tol = 0.0, last_qdec_tol = 0.0;
  bool cheap_retry_f_only = false, allow_shortcut = false;
  explicit BoxLmOpts(double lo = -10.0, double hi = 10.0) { lb.fill(lo); ub.fill(hi); }
};

template <size_t NP> [[gnu::noinline]] static bool lm_propose_step(
    const std::array<double, NP>& x, const double* g, const double* H, const BoxLmOpts<NP>& opt,
    double& damp, std::array<double, NP>& cand, double& max_move, double& cubic, double& qdec) {
  double scale[NP], Hn[NP * NP], ng_s[NP], st_s[NP], step[NP], dth[NP];
  bool active[NP]{};
  for (size_t j = 0; j < NP; ++j) {
    if (!std::isfinite(g[j]) || !std::isfinite(H[j * NP + j])) return false;
    active[j] = box_active(x[j], g[j], opt.lb[j], opt.ub[j], 1e-12);
    scale[j] = std::sqrt(std::max(H[j * NP + j], 1e-6));
  }

  for (size_t i = 0; i < NP; ++i) {
    ng_s[i] = active[i] ? 0.0 : (-g[i] / scale[i]);
    for (size_t j = 0; j < NP; ++j) {
      if (!std::isfinite(H[i * NP + j])) return false;
      Hn[i * NP + j] = (active[i] || active[j]) ? (i == j ? 1.0 : 0.0) : (H[i * NP + j] / (scale[i] * scale[j]));
    }
  }

  while (!cholesky_spd<NP, false>(Hn, ng_s, damp, st_s, 1e-18)) {
    damp *= 10.0;
    if (damp > 1e8) return false;
  }

  double smax = 0.0;
  for (size_t j = 0; j < NP; ++j) {
    step[j] = active[j] ? 0.0 : (st_s[j] / scale[j]);
    smax = std::max(smax, std::abs(step[j]));
  }

  if (!std::isfinite(smax)) return false;
  const double sc = smax > opt.max_step ? (opt.max_step / smax) : 1.0;
  max_move = cubic = 0.0;
  for (size_t j = 0; j < NP; ++j) {
    cand[j] = std::clamp(x[j] + step[j] * sc, opt.lb[j], opt.ub[j]);
    dth[j] = cand[j] - x[j];
    const double mv = std::abs(dth[j]);
    max_move = std::max(max_move, mv);
    cubic += 0.5 * std::max(0.0, H[j * NP + j]) * mv * mv * std::min(1.0, mv);
  }

  double g_d = 0.0, d_H_d = 0.0;
  for (size_t i = 0; i < NP; ++i) {
    g_d += g[i] * dth[i];
    for (size_t j = 0; j < NP; ++j) d_H_d += dth[i] * H[i * NP + j] * dth[j];
  }

  qdec = -g_d - 0.5 * d_H_d;
  return std::isfinite(cubic) && std::isfinite(qdec);
}

template <size_t NP, typename EvalFn>
static inline double solve_box_lm(std::array<double, NP>& th, const BoxLmOpts<NP>& opt, EvalFn&& eval_fn) {
  auto proj_gn = [&](const std::array<double, NP>& x, const double* g) {
    double gn = 0.0;
    for (size_t j = 0; j < NP; ++j) if (!box_active(x[j], g[j], opt.lb[j], opt.ub[j], 1e-12)) gn = std::max(gn, std::abs(g[j]));
    return gn;
  };

  double f = 0.0, g[NP]{}, H[NP * NP]{}, damp = opt.damp_init;
  eval_fn(th, f, g, H, true);
  if (!std::isfinite(f)) return damp;
  for (int it = 0; it < opt.max_iters && proj_gn(th, g) >= opt.gnorm_tol; ++it) {
    std::array<double, NP> cand{};
    double max_move = 0.0, cubic = 0.0, qdec = 0.0;
    if (!lm_propose_step(th, g, H, opt, damp, cand, max_move, cubic, qdec)) break;
    if (opt.allow_shortcut && qdec >= 0.0 && (max_move < opt.move_tol || (cubic < opt.sc_cubic_tol && qdec < opt.sc_qdec_tol) ||
        (it + 1 == opt.max_iters && cubic < opt.last_cubic_tol && qdec < opt.last_qdec_tol))) {
          th = cand;
          break;
        }
    bool accepted = false;
    for (int tries = 0; tries < opt.max_tries; ++tries, damp *= 6.0) {
      if (tries > 0 && !lm_propose_step(th, g, H, opt, damp, cand, max_move, cubic, qdec)) break;
      const bool want_gh = !opt.cheap_retry_f_only || (tries == 0 && it + 1 < opt.max_iters);
      double nf = 0.0, ng[NP]{}, nH[NP * NP]{};
      eval_fn(cand, nf, ng, nH, want_gh);
      if (!(std::isfinite(nf) && nf < f)) continue;
      const double act = f - nf, rho = act / std::max(qdec, 1e-30);
      th = cand;
      f = nf;
      damp = rho > 0.75 ? std::max(1e-5, damp * 0.35) : (rho < 0.25 ? std::min(1e4, damp * 2.0) : damp);
      accepted = true;
      if (opt.act_tol > 0.0 && act < opt.act_tol && qdec < opt.qdec_tol) return damp;
      if (want_gh) { std::copy_n(ng, NP, g); std::copy_n(nH, NP * NP, H); }
      else if (it + 1 < opt.max_iters) {
        eval_fn(th, f, g, H, true);
        if (!std::isfinite(f)) return damp;
      }
      break;
    }
    if (!accepted || max_move < opt.move_tol) break;
  }

  return damp;
}

static inline void solve_box_newton_fast(const double* H_in, const double* g, const std::array<double, kNP>& cur,
                                         std::array<double, kNP>& cand_out) {
  size_t free_idx[kNP], nf = 0;
  double lo_f[kNP], hi_f[kNP], g_f[kNP], neg_g[kNP];
  for (size_t i = 0; i < kNP; ++i) {
    if (box_active(cur[i], g[i], Discounts::lb(i), Discounts::ub(i), 1e-11)) continue;
    free_idx[nf] = i;
    lo_f[nf] = Discounts::lb(i) - cur[i];
    hi_f[nf] = Discounts::ub(i) - cur[i];
    g_f[nf] = g[i];
    neg_g[nf] = -g[i];
    ++nf;
  }

  cand_out = cur;
  if (!nf) return;
  static thread_local std::vector<double> Hff, L, subA, subL;
  auto extract_lo = [](const double* src, size_t ld, const size_t* idx, size_t m, std::vector<double>& dst) {
    dst.resize(m * m);
    for (size_t a = 0; a < m; ++a) {
      const double* r = src + idx[a] * ld;
      double* d = dst.data() + a * m;
      for (size_t b = 0; b <= a; ++b) d[b] = r[idx[b]];
    }
  };

  extract_lo(H_in, kNP, free_idx, nf, Hff);
  L.resize(nf * nf);
  double min_diag = 1e300, max_diag = 0.0;
  for (size_t a = 0; a < nf; ++a) {
    min_diag = std::min(min_diag, Hff[a * nf + a]);
    max_diag = std::max(max_diag, std::abs(Hff[a * nf + a]));
    for (size_t b = a + 1; b < nf; ++b) Hff[a * nf + b] = Hff[b * nf + a];
  }

  bool ok = (min_diag > 1e-16) && cholesky_factor(nf, Hff.data(), 0.0, L.data());
  if (!ok) {
    double lam = (min_diag < 1e-6) ? (-min_diag + std::max(1e-4, 0.25 * std::abs(min_diag))) : std::max(1e-6, 1e-6 * max_diag);
    for (int tries = 0; tries < 16 && !ok; ++tries, lam *= 10.0)
      if (cholesky_factor(nf, Hff.data(), lam, L.data())) {
        ok = true;
        for (size_t a = 0; a < nf; ++a) Hff[a * nf + a] += lam;
      }
    if (!ok) {
      for (size_t a = 0; a < nf; ++a) {
        const double d = std::isfinite(Hff[a * nf + a]) ? std::max(1.0, std::abs(Hff[a * nf + a])) : 1.0;
        for (size_t b = 0; b < nf; ++b) Hff[a * nf + b] = (a == b ? d : 0.0);
      }
      ok = cholesky_factor(nf, Hff.data(), 0.0, L.data());
    }
  }

  double x[kNP], y[kNP];
  auto write_cand = [&]() {
    for (size_t a = 0; a < nf; ++a) {
      const double xa = std::isfinite(x[a]) ? x[a] : 0.0;
      cand_out[free_idx[a]] = std::clamp(cur[free_idx[a]] + xa, Discounts::lb(free_idx[a]), Discounts::ub(free_idx[a]));
    }
  };

  if (ok && cholesky_solve_with_L(nf, L.data(), neg_g, x, y)) {
    bool all_in = true;
    for (size_t a = 0; a < nf; ++a) if (x[a] < lo_f[a] || x[a] > hi_f[a]) { all_in = false; break; }
    if (all_in) { write_cand(); return; }
    for (size_t a = 0; a < nf; ++a) x[a] = std::clamp(x[a], lo_f[a], hi_f[a]);
  } else std::fill(x, x + nf, 0.0);
  auto row_grad = [&](size_t a) {
    const double* r = Hff.data() + a * nf;
    double s = g_f[a];
    for (size_t b = 0; b < nf; ++b) s += r[b] * x[b];
    return s;
  };

  for (int sw = 0; sw < 32; ++sw) {
    double max_dx = 0.0;
    for (size_t a = 0; a < nf; ++a) {
      const double diag = Hff[a * nf + a];
      const double raw_xn = (diag > 0.0 && std::isfinite(diag)) ? (-(row_grad(a) - diag * x[a]) / diag) : 0.0;
      const double xn = std::isfinite(raw_xn) ? std::clamp(raw_xn, lo_f[a], hi_f[a]) : 0.0;
      max_dx = std::max(max_dx, std::abs(xn - x[a]));
      x[a] = xn;
    }
    if (max_dx < 1e-12) break;
  }

  size_t act_idx[kNP];
  double rhs[kNP], dx[kNP];
  for (int as = 0; as < 12; ++as) {
    size_t m = 0;
    for (size_t a = 0; a < nf; ++a) {
      const double s = row_grad(a);
      if ((x[a] <= lo_f[a] + 1e-12 && s >= 0.0) || (x[a] >= hi_f[a] - 1e-12 && s <= 0.0)) continue;
      act_idx[m] = a;
      rhs[m] = -s;
      ++m;
    }
    if (!m) break;
    extract_lo(Hff.data(), nf, act_idx, m, subA);
    subL.resize(m * m);
    if (!cholesky_factor(m, subA.data(), 0.0, subL.data()) || !cholesky_solve_with_L(m, subL.data(), rhs, dx, y)) break;
    double alpha = 1.0, mv = 0.0;
    for (size_t p = 0; p < m; ++p) {
      const size_t a = act_idx[p];
      if (x[a] + dx[p] < lo_f[a] && dx[p] < -1e-15) alpha = std::min(alpha, (lo_f[a] - x[a]) / dx[p]);
      if (x[a] + dx[p] > hi_f[a] && dx[p] > 1e-15) alpha = std::min(alpha, (hi_f[a] - x[a]) / dx[p]);
    }
    for (size_t p = 0; p < m; ++p) {
      const size_t a = act_idx[p];
      const double raw_xn = x[a] + alpha * dx[p];
      const double xn = std::isfinite(raw_xn) ? std::clamp(raw_xn, lo_f[a], hi_f[a]) : x[a];
      mv = std::max(mv, std::abs(xn - x[a]));
      x[a] = xn;
    }
    if (alpha >= 1.0 - 1e-12 && mv < 1e-12) break;
  }

  write_cand();
}

static inline void add_regularization(const std::array<double, kNP>& p, ExactEval& out, bool add_hess = true) {
  long double reg_nats = 0.0L;
  for (size_t i = 0; i < kNP; ++i) {
    const double v = p[i] - Discounts::anchor(i);
    reg_nats += 0.5L * static_cast<long double>(Discounts::reg_mu) * static_cast<long double>(v) * static_cast<long double>(v);
    out.g[i] += Discounts::reg_mu * v;
    if (add_hess) out.H_ex[i * kNP + i] += Discounts::reg_mu;
  }

  out.obj_nats += reg_nats;
}

struct ContEval {
  size_t bi;
  uint32_t tr;
  double s_num, keep, dir;
};

static inline ContEval eval_cont_terms(const Discounts& fp, const Layer& L) {
  const size_t bin = L.hi >> 8, ko = L.hi & 0xFFu;
  const auto& dk = fp.d[bin][ko];
  const uint32_t tr = L.c ? (L.c < 3u ? L.c - 1u : 2u) : 3u;
  const double sn = L.b0 * dk[0] + L.b1 * dk[1] + L.b2 * dk[2];
  return {Discounts::pidx(ko, bin, 0), tr, sn, sn * L.inv_val, L.c ? (double(L.c) - dk[tr]) * L.inv_val : 0.0};
}

template <typename Fn> static inline void for_unif_params(const Discounts& fp, const Layer& L, Fn&& fn) {
  const size_t bin = L.b0;
  const uint32_t hi_e = Discounts::cap_hi(L.lo, L.hi);
  for (uint32_t l = L.lo, hl = std::min<uint32_t>(hi_e, Discounts::k_ord - 1); l <= hl; ++l) fn(Discounts::pidx(l, bin, 0), fp.inv_d0[bin][l], 1u);
  if (hi_e >= Discounts::k_ord)
    fn(Discounts::pidx(Discounts::k_ord, bin, 0), fp.inv_d0[bin][Discounts::k_ord], hi_e - std::max<uint32_t>(L.lo, Discounts::k_ord) + 1u);
}

template <bool Reversed>
static inline double forward_chain(const Discounts& fp, const Layer* lays, uint32_t m_lay, double q_in, double* pin_p, double* kp_p) {
  double p = q_in;
  pin_p[0] = p;
  for (uint32_t s = 0; s < m_lay; ++s) {
    const auto& L = Reversed ? lays[m_lay - 1u - s] : lays[s];
    if (L.lo == 0) {
      const auto ci = eval_cont_terms(fp, L);
      kp_p[s] = ci.keep;
      p = ci.dir + ci.keep * p;
    }
    else {
      const double k = fp.product(L.lo - 1, L.hi - 1, L.b0);
      kp_p[s] = k;
      p = (1.0 - k) * L.inv_val + k * p;
    }
    pin_p[s + 1] = p;
  }

  return p;
}

template <bool Reversed, typename OnCont, typename OnUnif>
static inline void walk_backward_layers(const Discounts& fp, const Layer* lays, uint32_t m_lay, uint32_t s_cnt,
                                        double w_init, double inv_p, const double* pin_p, const double* kp_p, OnCont&& on_cont, OnUnif&& on_unif) {
  double w = w_init;
  for (uint32_t s = s_cnt; s-- > 0;) {
    const auto& L = Reversed ? lays[m_lay - 1u - s] : lays[s];
    const double w_rel = w * inv_p, pin = pin_p[s];
    if (L.lo == 0) {
      const size_t bi = Discounts::pidx(L.hi & 0xFFu, L.hi >> 8, 0);
      on_cont(L, bi, L.c ? (L.c < 3u ? L.c - 1u : 2u) : 3u, w_rel * L.inv_val, pin);
    } else {
      const double dk_diff = (pin - L.inv_val) * kp_p[s] * w_rel;
      for_unif_params(fp, L, [&](size_t pid, double iv, uint32_t tc) { on_unif(pid, tc == 1u ? (dk_diff * iv) : (dk_diff * double(tc) * iv)); });
    }
    w *= kp_p[s];
  }
}

static inline void acc_cont_grad(const Layer& L, size_t bi, uint32_t tr, double sc, double pin, double* __restrict__ acc_g) {
  if (L.b0) acc_g[bi + 0] -= sc * (pin * double(L.b0) - (tr == 0 ? 1.0 : 0.0));
  if (L.b1) acc_g[bi + 1] -= sc * (pin * double(L.b1) - (tr == 1 ? 1.0 : 0.0));
  if (L.b2) acc_g[bi + 2] -= sc * (pin * double(L.b2) - (tr == 2 ? 1.0 : 0.0));
}

template <bool Reversed, bool NeedLog>
static inline uint32_t peel_top_unmatched(const Discounts& fp, const Layer* lays, uint32_t m_lay, double& k_peel_out,
                                          double* __restrict__ acc_g, double* __restrict__ acc_H, double* __restrict__ acc_H_gn_diag) {
  double k_peel = 1.0;
  uint32_t rem = m_lay;
  while (rem > 0) {
    const auto& L = Reversed ? lays[m_lay - rem] : lays[rem - 1u];
    if (L.lo == 0) {
      if (L.c != 0) break;
      const auto ci = eval_cont_terms(fp, L);
      if (k_peel * ci.keep < 1e-100) break;
      k_peel *= ci.keep;
      if (ci.s_num > kProbFloor) {
        const double inv_s = 1.0 / ci.s_num;
        const uint32_t bs[3] = {L.b0, L.b1, L.b2};
        double u[3]{};
        for (size_t a = 0; a < 3; ++a) if (bs[a]) u[a] = double(bs[a]) * inv_s;
        for (size_t a = 0; a < 3; ++a) if (bs[a]) {
          const size_t ia = ci.bi + a;
          const double ua = u[a], uaa = ua * ua;
          acc_g[ia] -= ua;
          acc_H_gn_diag[ia] += uaa;
          double* Ha = acc_H + ia * kNP;
          Ha[ia] += uaa;
          for (size_t b = a + 1; b < 3; ++b) if (bs[b]) Ha[ci.bi + b] += ua * u[b];
        }
      }
    } else {
      if (L.inv_val != 0.0) break;
      const double k_cur = fp.product(L.lo - 1, Discounts::cap_hi(L.lo, L.hi) - 1, L.b0);
      if (k_peel * k_cur < 1e-100) break;
      k_peel *= k_cur;
      for_unif_params(fp, L, [&](size_t pid, double iv, uint32_t tc) {
        const double ur = (tc == 1u) ? iv : (double(tc) * iv);
        acc_g[pid] -= ur;
        acc_H_gn_diag[pid] += ur * ur;
        acc_H[pid * kNP + pid] += ur * iv;
      });
    }
    --rem;
  }

  if constexpr (NeedLog) k_peel_out = k_peel;
  return rem;
}

template <bool Reversed, bool NeedLog> struct ChainGradOnlyKernel {
  const Discounts& fp;
  double p_in_stk[65], kp_stk[64];
  std::vector<double> p_in, kp;
  explicit ChainGradOnlyKernel(const Discounts& fp_) : fp(fp_) {}
  inline void eval_token(double q_in, const Layer* lays, uint32_t m_lay, double& acc_nats, double* __restrict__ acc_g) {
    if (!m_lay) { if constexpr (NeedLog) acc_nats += fast_neg_ln(q_in); return; }
    double* pin_p = p_in_stk;
    double* kp_p = kp_stk;
    if (__builtin_expect(m_lay > 64u, 0)) {
      if (p_in.size() <= m_lay) { p_in.resize(m_lay + 1); kp.resize(m_lay); } pin_p = p_in.data();
      kp_p = kp.data();
    }
    const double p = forward_chain<Reversed>(fp, lays, m_lay, q_in, pin_p, kp_p);
    if constexpr (NeedLog) acc_nats += fast_neg_ln(p);
    if (p <= kProbFloor) return;
    walk_backward_layers<Reversed>(fp, lays, m_lay, m_lay, 1.0 / p, 1.0, pin_p, kp_p,
                                   [&](const Layer& L, size_t bi, uint32_t tr, double sc, double pin) { acc_cont_grad(L, bi, tr, sc, pin, acc_g); },
                                   [&](size_t pid, double ur) { acc_g[pid] -= ur; });
  }
};

template <bool Reversed, bool NeedLog, bool AlreadyPeeled = false, bool NeedGnDiag = true> struct ChainExactKernel {
  static constexpr size_t kTriSz = kNP * (kNP + 1) / 2;
  static inline size_t tri_off(size_t r) { return (r * (r + 1)) >> 1; }
  const Discounts& fp;
  double tau_H;
  double u[kNP], dp_loc[kNP];
  std::vector<double> d2p, p_in_buf, keep_buf;
  uint16_t active[kNP];
  int16_t pos_of[kNP];
  double p_in_stk[65], keep_stk[64];
  explicit ChainExactKernel(const Discounts& fp_, double tau_H_ = 0.0)
      : fp(fp_), tau_H(tau_H_), d2p(kTriSz, 0.0) { std::memset(pos_of, -1, sizeof(pos_of)); }
  inline void eval_token(double q_in, const Layer* lays, uint32_t m_lay, double& acc_nats, double* __restrict__ acc_g,
                         double* __restrict__ acc_H_ex, double* __restrict__ acc_H_gn_diag) {
    double k_peel = 1.0;
    if constexpr (!AlreadyPeeled) if (tau_H > 0.0) {
      const uint32_t rem = peel_top_unmatched<Reversed, NeedLog>(
          fp, lays, m_lay, k_peel, acc_g, acc_H_ex, acc_H_gn_diag);
      if (rem == 0) { if constexpr (NeedLog) acc_nats += fast_neg_ln(k_peel * q_in); return; }
      if constexpr (Reversed) lays += (m_lay - rem);
      m_lay = rem;
    }
    uint32_t s_start = 0;
    double q_start = q_in;
    bool has_keep_buf = false;
    double* pin_ptr = p_in_stk;
    double* keep_ptr = keep_stk;
    if (tau_H > 0.0 && m_lay >= 2) {
      has_keep_buf = true;
      if (__builtin_expect(m_lay > 64u, 0)) {
        if (p_in_buf.size() < m_lay + 1) { p_in_buf.resize(m_lay + 1); keep_buf.resize(m_lay); }
        pin_ptr = p_in_buf.data();
        keep_ptr = keep_buf.data();
      }
      const double prob_tot = forward_chain<Reversed>(fp, lays, m_lay, q_in, pin_ptr, keep_ptr);
      if (prob_tot <= kProbFloor) {
        if constexpr (NeedLog) acc_nats += fast_neg_ln(k_peel * prob_tot);
        return;
      }
      const double thresh = tau_H * prob_tot;
      double w_top = 1.0;
      for (uint32_t s_top = m_lay; s_top-- > 0;) {
        w_top *= keep_ptr[s_top];
        if (w_top < thresh) { s_start = s_top; break; }
      }
      if (s_start > 0) {
        auto add_diag = [&](size_t pid, double ur) {
          const double u2 = ur * ur;
          acc_g[pid] -= ur;
          if constexpr (NeedGnDiag) acc_H_gn_diag[pid] += u2;
          acc_H_ex[pid * kNP + pid] += u2;
        };
        walk_backward_layers<Reversed>(fp, lays, m_lay, s_start, w_top, 1.0 / prob_tot, pin_ptr, keep_ptr,
            [&](const Layer& L, size_t bi, uint32_t tr, double sc, double pin) {
              const uint32_t bs[3] = {L.b0, L.b1, L.b2};
              for (uint32_t r = 0; r < 3; ++r) if (bs[r])
                add_diag(bi + r, sc * (pin * double(bs[r]) - (tr == r ? 1.0 : 0.0)));
            },
            [&](size_t pid, double ur) { add_diag(pid, ur); });
        q_start = pin_ptr[s_start];
      }
    }
    double prob = q_start, scale = 1.0, inv_scale = 1.0;
    size_t n_act = 0;
    double* __restrict__ d2 = d2p.data();
    auto ensure_act = [&](size_t idx) -> size_t {
      int16_t pos = pos_of[idx];
      if (pos < 0) {
        pos = static_cast<int16_t>(n_act);
        pos_of[idx] = pos;
        active[n_act] = uint16_t(idx);
        dp_loc[n_act] = 0.0;
        std::memset(d2 + tri_off(n_act), 0, (n_act + 1) * sizeof(double));
        ++n_act;
      }
      return size_t(pos);
    };
    auto add_cross = [&](size_t pa, double dba, size_t prev_act) {
      double* __restrict__ d2_pa = d2 + tri_off(pa);
      for (size_t r = 0, lim = std::min(pa, prev_act); r < lim; ++r) d2_pa[r] += dba * dp_loc[r];
      if (pa < prev_act) {
        d2_pa[pa] += 2.0 * dba * dp_loc[pa];
        for (size_t r = pa + 1; r < prev_act; ++r) d2[tri_off(r) + pa] += dba * dp_loc[r];
      }
    };
    auto step_scale = [&](size_t prev_act, double keep, const size_t* lp, const double* raw_cf, size_t nl, bool div_keep) {
      if (!prev_act) return;
      if (keep > 1e-12 && scale > 1e-150) {
        const double inv_k = 1.0 / keep, m = div_keep ? inv_k : 1.0;
        for (size_t qa = 0; qa < nl; ++qa) add_cross(lp[qa], raw_cf[qa] * m, prev_act);
        scale *= keep;
        inv_scale *= inv_k;
      } else {
        const double sf = scale * keep, m = div_keep ? scale : sf;
        for (size_t i = 0, lim = tri_off(prev_act); i < lim; ++i) d2[i] *= sf;
        for (size_t qa = 0; qa < nl; ++qa) add_cross(lp[qa], raw_cf[qa] * m, prev_act);
        for (size_t r = 0; r < prev_act; ++r) dp_loc[r] *= sf;
        scale = inv_scale = 1.0;
      }
    };
    for (uint32_t s = s_start; s < m_lay; ++s) {
      const auto& L = Reversed ? lays[m_lay - 1u - s] : lays[s];
      const size_t prev_act = n_act;
      if (L.lo == 0) {
        const auto ci = eval_cont_terms(fp, L);
        const double keep = has_keep_buf ? keep_ptr[s] : ci.keep;
        size_t lpos[3], nl = 0;
        double db[3], da[3];
        const uint32_t bs[3] = {L.b0, L.b1, L.b2};
        for (uint32_t r = 0; r < 3; ++r) if (bs[r]) {
          lpos[nl] = ensure_act(ci.bi + r);
          db[nl] = double(bs[r]) * L.inv_val;
          da[nl] = (ci.tr == r) ? -L.inv_val : 0.0;
          ++nl;
        }
        step_scale(prev_act, keep, lpos, db, nl, true);
        for (size_t qa = 0; qa < nl; ++qa) dp_loc[lpos[qa]] += (da[qa] + prob * db[qa]) * inv_scale;
        prob = ci.dir + keep * prob;
      } else {
        const double keep = has_keep_buf ? keep_ptr[s] : fp.product(L.lo - 1, Discounts::cap_hi(L.lo, L.hi) - 1, L.b0), diff = prob - L.inv_val;
        size_t lpos[Discounts::k_ord], nl = 0;
        double mult[Discounts::k_ord], invd[Discounts::k_ord], miv[Discounts::k_ord];
        for_unif_params(fp, L, [&](size_t pid, double iv, uint32_t tc) {
          lpos[nl] = ensure_act(pid);
          mult[nl] = double(tc);
          invd[nl] = iv;
          miv[nl] = mult[nl] * iv;
          ++nl;
        });
        step_scale(prev_act, keep, lpos, miv, nl, false);
        const double fac = diff * keep * inv_scale;
        for (size_t qa = 0; qa < nl; ++qa) {
          const size_t pa = lpos[qa];
          if (mult[qa] > 1.0) d2[tri_off(pa) + pa] += fac * mult[qa] * (mult[qa] - 1.0) * invd[qa] * invd[qa];
          for (size_t qb = qa + 1; qb < nl; ++qb) {
            const size_t pb = lpos[qb];
            d2[pa >= pb ? (tri_off(pa) + pb) : (tri_off(pb) + pa)] += fac * miv[qa] * miv[qb];
          }
          dp_loc[pa] += fac * miv[qa];
        }
        prob = (1.0 - keep) * L.inv_val + keep * prob;
      }
    }
    if constexpr (NeedLog) acc_nats += fast_neg_ln(k_peel * prob);
    if (prob > kProbFloor && n_act) {
      const double inv_p_s = scale / prob;
      for (size_t r = 0; r < n_act; ++r) {
        const double ur = dp_loc[r] * inv_p_s;
        u[r] = ur;
        const size_t ia = active[r];
        acc_g[ia] -= ur;
        if constexpr (NeedGnDiag) acc_H_gn_diag[ia] += ur * ur;
      }
      for (size_t r = 0; r < n_act; ++r) {
        const size_t ia = active[r];
        const double ur = u[r];
        const double* d2r = d2 + tri_off(r);
        double* Hrow = acc_H_ex + ia * kNP;
        for (size_t c = 0; c <= r; ++c) Hrow[active[c]] += ur * u[c] - d2r[c] * inv_p_s;
      }
    }
    for (size_t r = 0; r < n_act; ++r) pos_of[active[r]] = -1;
  }
};

static inline ExactEval eval_part_tape(const PartTape& ptape, const std::array<double, kNP>& p, int n_threads, double tau_H = 0.0) {
  const Discounts fp(p);
  constexpr size_t nsq = kNP * kNP;
  std::vector<const PartTape::TokChunk*> all_chunks;
  long double total_nats = 0.0L;
  for (const auto& pt : ptape.parts) {
    total_nats += pt.const_nats;
    for (const auto& ch : pt.chunks) all_chunks.push_back(&ch);
  }

  const size_t n_ch = all_chunks.size();
  struct Acc {
    long double nats = 0.0L;
    std::array<double, kNP> g_buf{}, H_gn_diag{};
    std::array<long double, kNP> g{};
    std::vector<double> H_buf = std::vector<double>(nsq, 0.0);
    std::vector<long double> H_ex = std::vector<long double>(nsq, 0.0L);
    inline void flush_g() { for (size_t a = 0; a < kNP; ++a) { g[a] += static_cast<long double>(g_buf[a]); g_buf[a] = 0.0; } }
    inline void flush_H() {
      double* __restrict__ b = H_buf.data();
      long double* __restrict__ h = H_ex.data();
      for (size_t t = 0; t < nsq; ++t) { h[t] += static_cast<long double>(b[t]); b[t] = 0.0; }
    }
  };

  const int nt = worker_count(n_ch, n_threads);
  std::vector<Acc> accs(static_cast<size_t>(nt));
  struct TLS {
    ChainExactKernel<false, true> kern;
    Layer stk[64];
    std::vector<Layer> vec;
  };

  steal_chunks_tls(n_ch, 1, nt, [&](int) { return TLS{ChainExactKernel<false, true>(fp, tau_H), {}, {}}; },
      [&](size_t ci, int tid, TLS& tls) {
        auto& acc = accs[size_t(tid)];
        const auto& ch = *all_chunks[ci];
        const double* qb = ch.q_base.data();
        const uint32_t* cnt = ch.counts.data();
        const TapeLayer* tlay = ch.layers.data();
        for (size_t i = 0, n = ch.q_base.size(), off = 0; i < n; ++i) {
          const uint32_t m_lay = cnt[i];
          Layer* lp = m_lay <= 64 ? tls.stk : (tls.vec.resize(m_lay), tls.vec.data());
          for (uint32_t s = 0; s < m_lay; ++s) {
            const auto& tl = tlay[off + s];
            const double iv = fast_inv_u32(tl.denom);
            lp[s] = __builtin_expect(tl.lo != 0xFFFFu, 1) ? Layer{tl.lo, tl.hi, tl.c, tl.b0, tl.b1, tl.b2, iv} : Layer{tl.b1, tl.b2, tl.c, tl.b0, 0u, 0u, iv};
          }
          double tok_nats = 0.0;
          tls.kern.eval_token(qb[i], lp, m_lay, tok_nats, acc.g_buf.data(), acc.H_buf.data(), acc.H_gn_diag.data());
          acc.nats += static_cast<long double>(tok_nats);
          off += m_lay;
          if ((i & 63u) == 63u) acc.flush_g();
        }
        acc.flush_g();
        acc.flush_H();
      });
  ExactEval out;
  out.init(true);
  std::array<long double, kNP> g_tot{};
  std::vector<long double> h_raw(nsq, 0.0L);
  for (const auto& acc : accs) {
    total_nats += acc.nats;
    for (size_t a = 0; a < kNP; ++a) { g_tot[a] += acc.g[a]; out.H_gn_diag[a] += acc.H_gn_diag[a]; }
    for (size_t t = 0; t < nsq; ++t) h_raw[t] += acc.H_ex[t];
  }

  out.pure_bits = total_nats * static_cast<long double>(kInvLn2);
  out.obj_nats = total_nats;
  for (size_t a = 0; a < kNP; ++a) {
    out.g[a] = double(g_tot[a]);
    out.H_ex[a * kNP + a] = double(h_raw[a * kNP + a]);
    for (size_t b = a + 1; b < kNP; ++b) out.H_ex[a * kNP + b] = out.H_ex[b * kNP + a] = double(h_raw[a * kNP + b] + h_raw[b * kNP + a]);
  }

  add_regularization(p, out, true);
  return out;
}

static inline ExactEval solve_part_tape(const PartTape& ptape, std::array<double, kNP>& cur, int n_threads, int max_iters, double tol, double tau_H = 0.0) {
  ExactEval ev;
  ev.init(true);
  if (ptape.empty()) {
    long double cn = 0.0L;
    for (const auto& pt : ptape.parts) cn += pt.const_nats;
    ev.pure_bits = cn * static_cast<long double>(kInvLn2);
    return ev;
  }

  auto eval_at = [&](const std::array<double, kNP>& x) { return eval_part_tape(ptape, x, n_threads, tau_H); };
  ev = eval_at(cur);
  std::array<double, kNP> cand{};
  for (int it = 0; it < max_iters; ++it) {
    solve_box_newton_fast(ev.H_ex.data(), ev.g.data(), cur, cand);
    bool cand_ok = true;
    double mv = 0.0;
    for (size_t i = 0; i < kNP; ++i) {
      if (!std::isfinite(cand[i])) { cand_ok = false; break; }
      mv = std::max(mv, std::abs(cand[i] - cur[i]));
    }
    if (!cand_ok) break;
    if (mv <= tol) { cur = cand; if (tol <= 1e-6) ev = eval_at(cur); break; }
    const long double fp_tol = 1e-11L * std::max(1.0L, std::abs(ev.obj_nats));
    const auto base_c = cand;
    bool accepted = false;
    for (double a = 1.0; a > 1e-4; a *= 0.5) {
      if (a < 1.0) for (size_t i = 0; i < kNP; ++i) cand[i] = std::clamp(cur[i] + a * (base_c[i] - cur[i]), Discounts::lb(i), Discounts::ub(i));
      ExactEval evn = eval_at(cand);
      if (std::isfinite(double(evn.obj_nats)) && evn.obj_nats <= ev.obj_nats + fp_tol) {
        cur = cand;
        ev = std::move(evn);
        accepted = true;
        break;
      }
    }
    if (!accepted) break;
  }

  return ev;
}

// ============================================================================
// [4] Online Document-Prefix Cache (16-Param PatriciaTrie, TwoSum AccFGH)
// ============================================================================
namespace doc_cache {
constexpr size_t kNP = 16;
constexpr uint32_t kLeafDepth = UINT32_MAX, kMaxTrieDepth = 64u, kDirectVMax = 262144u;
inline uint32_t max_depth_for(uint32_t order) { return order ? std::min(order - 1u, kMaxTrieDepth) : kMaxTrieDepth; }
constexpr double kBackoffFloor = 1e-12, kProbSaveFloor = 1e-35, kReg = 1e-3;
constexpr std::array<double, kNP> kInitTheta = {
  -1.0, 0.0, -0.5, -0.3, -1.0, -0.5, 0.0, -2.0, -0.5, -0.7, -2.5, -0.5, -1.0, -2.8, 0.0, -1.5
};

inline double pos_exp(double x) { return std::exp(std::max(-12.0, std::min(12.0, x))); }
inline double fast_pow_u(double k, uint32_t m) {
  double res = 1.0, base = k;
  for (uint32_t e = m; e; e >>= 1u) { if (e & 1u) res *= base; base *= base; }
  return res;
}

struct Cfg {
  double alpha[5]{}, beta[5]{}, delta[5]{}, eps_floor = 0.0, u0 = 0.0, eta = 0.0, alpha4_over_3 = 1.0;
  static constexpr int kIdxA[5] = {0, 3, 6, 9, 12}, kIdxB[5] = {1, 4, 7, 10, 10}, kIdxD[5] = {2, 5, 8, 11, 11};
  static constexpr int kIdxFloor = 13, kIdxU0 = 14, kIdxEta = 15;
};

inline Cfg decode_cfg(const std::array<double, kNP>& th) {
  Cfg c{};
  for (int b = 0; b < 4; ++b) {
    c.alpha[b] = pos_exp(th[size_t(3 * b)]);
    c.beta[b] = 2.0 * sigmoid(th[size_t(3 * b + 1)]);
    c.delta[b] = 0.999 * sigmoid(th[size_t(3 * b + 2)]);
  }

  c.alpha[4] = pos_exp(th[12]);
  c.beta[4] = c.beta[3];
  c.delta[4] = c.delta[3];
  c.alpha4_over_3 = c.alpha[4] / c.alpha[3];
  c.eps_floor = 0.5 * sigmoid(th[13]);
  c.u0 = pos_exp(th[14]);
  c.eta = pos_exp(th[15]);
  return c;
}

struct BinF {
  const Cfg& cfg;
  double log_b;
  double val[5]{};
  uint8_t ready = 1u;
  BinF(const Cfg& c, double lb) : cfg(c), log_b(lb) {
    val[0] = (lb == 0.0) ? cfg.alpha[0] : (cfg.alpha[0] * std::exp(cfg.beta[0] * lb));
  }

  inline double get(int bin) {
    const uint8_t bit = static_cast<uint8_t>(1u << bin);
    if (!(ready & bit)) {
      if (bin == 4 && (ready & 8u)) val[4] = val[3] * cfg.alpha4_over_3;
      else val[bin] = (log_b == 0.0) ? cfg.alpha[bin] : (cfg.alpha[bin] * std::exp(cfg.beta[bin] * log_b));
      ready |= bit;
    }
    return val[bin];
  }
};

template <typename Fn> inline void for_depth_bins(uint32_t d_lo, uint32_t d_hi, Fn&& fn) {
  if (d_lo <= 1u && d_hi >= 1u) fn(1, 1u);
  if (d_lo <= 2u && d_hi >= 2u) fn(2, 1u);
  if (d_lo <= 5u && d_hi >= 3u) fn(3, std::min(d_hi, 5u) - std::max(d_lo, 3u) + 1u);
  if (d_hi >= 6u) fn(4, d_hi - std::max(d_lo, 6u) + 1u);
}

template <bool NeedGrad> inline void apply_eps_floor(double& p, double* dp, double p_uni, const double* dp_uni, double ef) {
  const double p_suf = p;
  p = ef * p_uni + (1.0 - ef) * p_suf;
  if constexpr (NeedGrad) {
    for (size_t j = 0; j < kNP; ++j) dp[j] = ef * dp_uni[j] + (1.0 - ef) * dp[j];
    dp[Cfg::kIdxFloor] += (p_uni - p_suf) * ef * (1.0 - 2.0 * ef);
  }
}

struct AccSum {
  double hi = 0.0, lo = 0.0;
  inline void add(double x) {
    const double s = hi + x;
    if (!std::isfinite(s)) { hi = s; return; }
    const double v = s - hi, e = (hi - (s - v)) + (x - v);
    hi = s;
    lo += e;
  }

  inline void add(const AccSum& o) { add(o.hi); lo += o.lo; }
  inline double value() const { return hi + lo; }
};

struct AccFGH {
  AccSum bits{}, g[kNP]{}, h[kNP][kNP]{};
  inline void add(double dbits, const double* dg, const double (&dh)[kNP][kNP]) {
    bits.add(dbits);
    for (size_t j = 0; j < kNP; ++j) {
      g[j].add(dg[j]);
      for (size_t k = j; k < kNP; ++k) h[j][k].add(dh[j][k]);
    }
  }

  static inline void reduce(const std::vector<AccFGH>& accs, const std::array<double, kNP>& th,
                            double& out_f, double* out_g, double* out_h, bool need_gh) {
    AccFGH tot{};
    for (const auto& a : accs) {
      tot.bits.add(a.bits);
      if (need_gh) for (size_t j = 0; j < kNP; ++j) {
        tot.g[j].add(a.g[j]);
        for (size_t k = j; k < kNP; ++k) tot.h[j][k].add(a.h[j][k]);
      }
    }
    out_f = tot.bits.value();
    for (size_t j = 0; j < kNP; ++j) out_f += 0.5 * kReg * th[j] * th[j];
    if (need_gh) for (size_t j = 0; j < kNP; ++j) {
      out_g[j] = tot.g[j].value() + kReg * th[j];
      for (size_t k = j; k < kNP; ++k) out_h[j * kNP + k] = out_h[k * kNP + j] = tot.h[j][k].value() * kInvLn2 + (j == k ? kReg : 0.0);
    }
  }
};

using EdgeMap = OpenHashTable<uint64_t, false, 1024u, true>;
struct RootTable {
  struct Slot { uint32_t uni_cnt, child_nid; };
  std::vector<Slot> tab;
  std::vector<uint32_t> used;
  uint32_t V = 0;
  EdgeMap fb_uni, fb_d1;
  void init(uint32_t vocab) {
    if (V == vocab) return;
    if (V > 0) clear();
    V = vocab;
    if (V <= kDirectVMax) {
      tab.assign(V, {0u, 0u});
      used.clear();
      used.reserve(std::min<uint32_t>(V, 4096u));
    }
    else { std::vector<Slot>().swap(tab); std::vector<uint32_t>().swap(used); }
  }

  void clear() {
    if (V <= kDirectVMax) { for (uint32_t w : used) tab[w] = {0u, 0u}; used.clear(); }
    else { fb_uni.clear(); fb_d1.clear(); }
  }

  inline uint32_t distinct() const { return static_cast<uint32_t>((V <= kDirectVMax ? used : fb_uni.used).size()); }
  inline uint32_t uni_get(uint32_t w) const {
    return __builtin_expect(V <= kDirectVMax, 1) ? tab[w].uni_cnt : fb_uni.get(uint64_t(w));
  }

  inline uint32_t uni_get_and_inc(uint32_t w) {
    if (__builtin_expect(V <= kDirectVMax, 1)) {
      const uint32_t c = tab[w].uni_cnt;
      if (!c) used.push_back(w);
      tab[w].uni_cnt = c + 1u;
      return c;
    }
    uint32_t& c = fb_uni.upsert(uint64_t(w));
    const uint32_t old = c;
    c = old + 1u;
    return old;
  }

  template <typename Fn> inline void for_each_uni(Fn&& fn) const {
    if (__builtin_expect(V <= kDirectVMax, 1)) { for (uint32_t w : used) fn(w, tab[w].uni_cnt); }
    else { for (uint32_t idx : fb_uni.used) fn(static_cast<uint32_t>(fb_uni.tab[idx].key), fb_uni.tab[idx].val); }
  }

  inline uint32_t d1_get(uint32_t tok) const {
    return __builtin_expect(V <= kDirectVMax, 1) ? tab[tok].child_nid : fb_d1.get(uint64_t(tok));
  }

  inline void d1_set(uint32_t tok, uint32_t nid) {
    if (__builtin_expect(V <= kDirectVMax, 1)) tab[tok].child_nid = nid;
    else fb_d1.set_nz(uint64_t(tok), nid);
  }
};

struct Foll { uint32_t tok, cnt, next; };
struct PatriciaTrie {
  struct Node { uint32_t Z, U, depth, ref_pos, tok0, fhead; };
  EdgeMap edge;
  std::vector<Node> nodes;
  std::vector<Foll> foll;
  void reset() { edge.clear(); nodes.clear(); foll.clear(); }
  static inline uint64_t make_key(uint32_t parent, uint32_t tok) { return (uint64_t(parent) << 24) | uint64_t(tok); }
  inline uint32_t foll_count(const Node& nd, uint32_t w) const {
    if (nd.fhead == kNone32) return (w == nd.tok0) ? nd.Z : 0u;
    for (uint32_t f = nd.fhead; f != kNone32; f = foll[size_t(f)].next) if (foll[size_t(f)].tok == w) return foll[size_t(f)].cnt;
    return 0u;
  }

  inline uint32_t get_and_update_node(Node& nd, uint32_t w, uint32_t pos) {
    nd.ref_pos = pos;
    if (nd.fhead == kNone32) {
      if (w == nd.tok0) return nd.Z++;
      const uint32_t f0 = static_cast<uint32_t>(foll.size());
      foll.push_back({nd.tok0, nd.Z, kNone32});
      nd.fhead = f0 + 1u;
      foll.push_back({w, 1u, f0});
      ++nd.Z;
      ++nd.U;
      return 0u;
    }
    ++nd.Z;
    for (uint32_t f = nd.fhead; f != kNone32; f = foll[size_t(f)].next) if (foll[size_t(f)].tok == w) return foll[size_t(f)].cnt++;
    const uint32_t fid = static_cast<uint32_t>(foll.size());
    foll.push_back({w, 1u, nd.fhead});
    nd.fhead = fid;
    ++nd.U;
    return 0u;
  }

  inline uint32_t clone_foll(uint32_t head) {
    uint32_t nh = kNone32;
    for (uint32_t f = head; f != kNone32; f = foll[size_t(f)].next) {
      foll.push_back({foll[size_t(f)].tok, foll[size_t(f)].cnt, nh});
      nh = static_cast<uint32_t>(foll.size()) - 1u;
    }
    return nh;
  }

  inline uint32_t add_leaf(uint32_t pos, uint32_t w) {
    nodes.push_back({1u, 1u, kLeafDepth, pos, w, kNone32});
    return static_cast<uint32_t>(nodes.size());
  }

  inline uint32_t union_size(uint32_t a, uint32_t b, FlatMap<uint32_t, 64>& scratch) const {
    if (!a) return b ? nodes[b - 1u].U : 0u;
    if (!b || a == b) return nodes[a - 1u].U;
    const auto& na = nodes[a - 1u];
    const auto& nb = nodes[b - 1u];
    if (na.fhead == kNone32) return nb.U + (foll_count(nb, na.tok0) == 0u ? 1u : 0u);
    if (nb.fhead == kNone32) return na.U + (foll_count(na, nb.tok0) == 0u ? 1u : 0u);
    const Node& sm = (na.U <= nb.U) ? na : nb;
    const Node& lg = (na.U <= nb.U) ? nb : na;
    uint32_t u = lg.U;
    if (sm.U <= 4u) {
      for (uint32_t f = sm.fhead; f != kNone32; f = foll[size_t(f)].next) u += (foll_count(lg, foll[size_t(f)].tok) == 0u);
    } else {
      scratch.clear();
      for (uint32_t f = sm.fhead; f != kNone32; f = foll[size_t(f)].next) scratch.upsert(foll[size_t(f)].tok) = 1u;
      u += sm.U;
      for (uint32_t f = lg.fhead; f != kNone32; f = foll[size_t(f)].next) u -= scratch.get(foll[size_t(f)].tok);
    }
    return u;
  }
};

inline int bin_of_depth(uint32_t d) { return (d == 1u) ? 1 : ((d == 2u) ? 2 : ((d <= 5u) ? 3 : 4)); }
struct QueryPath {
  struct Seg {
    uint32_t nid, d_lo, d_hi, Z, U, old_c, ref_pos;
    uint8_t hit_last;
  };

  Seg segs[kMaxTrieDepth];
  uint32_t n_segs = 0, max_d = 0;
  inline void clear() { n_segs = 0; max_d = 0; }
};

struct QueryOut {
  double P = 0.0, p_uni = 0.0, K_eff = 1.0, k_0 = 1.0, dP_dlnb = 0.0;
  double f0 = 0.0, B0 = 0.0, p_clamped = 0.0, g_i = 0.0, u_i = 0.0;
  uint32_t U0 = 0, c0 = 0;
  bool had_suffix = false, valid_uni = false;
};

inline void apply_layer_adj(double& p, double& K_acc, double& dp_dlnb, const Cfg& cfg, int bin, double f, bool b_active,
                            double Z, double U_raw, double c, bool hit_last, uint32_t m_u, double u0_add = 0.0) {
  if (Z <= 0.0) return;
  const double delta = cfg.delta[bin], eta_act = (bin >= 1 && U_raw >= 2.0) ? cfg.eta : 0.0, U_eff = U_raw + u0_add;
  const double M = Z - delta * U_raw + eta_act;
  if (M <= 1e-15) return;
  const double inv_M = 1.0 / M;
  const double num = (c > 0.0 ? std::max(0.0, c - delta) : 0.0) + (hit_last ? eta_act : 0.0), q = num * inv_M;
  const double inv_denom = 1.0 / (U_eff + f * M), k = U_eff * inv_denom;
  const double K = (m_u == 1u) ? k : ((m_u == 2u) ? (k * k) : fast_pow_u(k, m_u));
  const double p_old = p;
  p = K * p_old + (1.0 - K) * q;
  K_acc *= K;
  if (b_active) {
    const double dK_dlnb = -double(m_u) * K * (1.0 - k) * cfg.beta[bin];
    dp_dlnb = K * dp_dlnb + (p_old - q) * dK_dlnb;
  }
}

template <bool NeedGrad> inline void apply_layer(double& p, double* dp, const Cfg& cfg, int bin, double f, double log_b,
            double Z, double U_raw, double c, bool hit_last, uint32_t m_u, double u0_add = 0.0) {
  if (Z <= 0.0) return;
  const double delta = cfg.delta[bin], eta_act = (bin >= 1 && U_raw >= 2.0) ? cfg.eta : 0.0, U_eff = U_raw + u0_add;
  const double M = Z - delta * U_raw + eta_act;
  if (M <= 1e-15) return;
  const double inv_M = 1.0 / M;
  const double num = (c > 0.0 ? std::max(0.0, c - delta) : 0.0) + (hit_last ? eta_act : 0.0), q = num * inv_M;
  const double inv_denom = 1.0 / (U_eff + f * M), k = U_eff * inv_denom;
  double K, dK_dk = 1.0;
  if (m_u == 1u) { K = k; }
  else {
    const double kp = (m_u == 2u) ? k : fast_pow_u(k, m_u - 1u);
    K = kp * k;
    if constexpr (NeedGrad) dK_dk = double(m_u) * kp;
  }

  const double p_old = p;
  p = K * p_old + (1.0 - K) * q;
  if constexpr (NeedGrad) {
    if (bin > 0) for (size_t j = 0; j < kNP; ++j) dp[j] *= K;
    const double diff_pq = p_old - q, coeff_f = diff_pq * dK_dk * (-k * M * inv_denom), beta = cfg.beta[bin];
    dp[Cfg::kIdxA[bin]] += coeff_f * f;
    dp[Cfg::kIdxB[bin]] += coeff_f * (f * log_b * beta * (1.0 - 0.5 * beta));
    const double dd_dth = delta * (1.0 - delta / 0.999), dk_dd = k * f * U_raw * inv_denom;
    const double dq_dd = (((c > 0.0 && c > delta) ? -1.0 : 0.0) + q * U_raw) * inv_M;
    dp[Cfg::kIdxD[bin]] += (diff_pq * dK_dk * dk_dd + (1.0 - K) * dq_dd) * dd_dth;
    if (eta_act > 0.0) {
      const double dk_deta = -k * f * inv_denom, dq_deta = ((hit_last ? 1.0 : 0.0) - q) * inv_M;
      dp[Cfg::kIdxEta] += (diff_pq * dK_dk * dk_deta + (1.0 - K) * dq_deta) * eta_act;
    }
    if (bin == 0 && u0_add > 0.0) dp[Cfg::kIdxU0] += diff_pq * dK_dk * ((f * M) * inv_denom * inv_denom) * u0_add;
  }
}

template <bool NeedGrad, typename RunSuffix>
inline double eval_tok_layers(double p0, double log_b, uint32_t Z0, uint32_t U0, uint32_t c0,
                              const Cfg& cfg, double* dp, RunSuffix&& run_suffix) {
  BinF bf(cfg, log_b);
  double p = std::max(p0, kProbFloor);
  if constexpr (NeedGrad) std::fill_n(dp, kNP, 0.0);
  apply_layer<NeedGrad>(p, dp, cfg, 0, bf.val[0], log_b, double(Z0), double(U0), double(c0), false, 1u, cfg.u0);
  const double p_uni = p;
  double dp_uni[kNP]{};
  if constexpr (NeedGrad) std::copy_n(dp, kNP, dp_uni);
  if (run_suffix(p, dp, bf)) apply_eps_floor<NeedGrad>(p, dp, p_uni, dp_uni, cfg.eps_floor);
  return p;
}

struct TapeStep {
  uint32_t Z, U, c;
  uint16_t m;
  uint8_t bin, hit_last;
};

struct TapeTok {
  float p0, log_b;
  uint32_t Z0, U0, c0, step_off;
  uint16_t n_steps, pad;
};

struct DocTape {
  double b0_bits = 0.0;
  std::vector<TapeTok> toks;
  std::vector<TapeStep> steps;
};

struct State {
  RootTable rt;
  PatriciaTrie pat;
  void init(uint32_t V) { rt.init(V); }
  void reset() { rt.clear(); pat.reset(); }
  inline void observe_first(uint32_t w) { rt.uni_get_and_inc(w); }
  template <typename RangeFn> inline void walk_and_update_trie(const uint32_t* doc, uint32_t i, uint32_t w, uint32_t max_d, RangeFn&& on_range) {
    const uint32_t lim = std::min<uint32_t>(i, std::min<uint32_t>(max_d, kMaxTrieDepth));
    uint32_t cur = 0, cur_d = 0;
    auto link_edge = [&](uint32_t parent, uint32_t tok, uint32_t child) {
      if (parent == 0) rt.d1_set(tok, child);
      else pat.edge.set_nz(PatriciaTrie::make_key(parent, tok), child);
    };
    while (cur_d < lim) {
      const uint32_t edge_tok = doc[i - 1u - cur_d];
      uint32_t nid = 0;
      if (cur == 0) { nid = rt.d1_get(edge_tok); if (!nid) { rt.d1_set(edge_tok, pat.add_leaf(i, w)); break; } }
      else {
        bool is_new = false;
        uint32_t& slot = pat.edge.upsert(PatriciaTrie::make_key(cur, edge_tok), is_new);
        if (is_new) { slot = pat.add_leaf(i, w); break; }
        nid = slot;
      }
      const auto nd_copy = pat.nodes[nid - 1u];
      const uint32_t p1 = nd_copy.ref_pos;
      const bool is_leaf = (nd_copy.depth == kLeafDepth);
      const uint32_t edge_end = std::min(lim, is_leaf ? p1 : nd_copy.depth);
      uint32_t match_d = cur_d + 1u;
      while (match_d < edge_end && doc[i - 1u - match_d] == doc[p1 - 1u - match_d]) ++match_d;
      const bool hit_last = (doc[p1] == w), split = !is_leaf && match_d < nd_copy.depth;
      const uint32_t old_c = split ? pat.foll_count(nd_copy, w) : pat.get_and_update_node(pat.nodes[nid - 1u], w, i);
      on_range(cur_d + 1u, match_d, nd_copy.Z, nd_copy.U, old_c, hit_last);
      if (is_leaf) {
        pat.nodes[nid - 1u].depth = match_d;
        if (match_d < lim && p1 > match_d) link_edge(nid, doc[p1 - 1u - match_d], pat.add_leaf(p1, nd_copy.tok0));
        if (match_d < lim) link_edge(nid, doc[i - 1u - match_d], pat.add_leaf(i, w));
        break;
      }
      if (split) {
        const uint32_t cloned_fh = (nd_copy.fhead != kNone32) ? pat.clone_foll(nd_copy.fhead) : kNone32;
        const uint32_t attach = static_cast<uint32_t>(pat.nodes.size()) + 1u;
        pat.nodes.push_back({nd_copy.Z, nd_copy.U, match_d, i, nd_copy.tok0, cloned_fh});
        (void)pat.get_and_update_node(pat.nodes[attach - 1u], w, i);
        link_edge(cur, edge_tok, attach);
        link_edge(attach, doc[p1 - 1u - match_d], nid);
        if (match_d < lim) link_edge(attach, doc[i - 1u - match_d], pat.add_leaf(i, w));
        break;
      }
      cur = nid;
      cur_d = match_d;
    }
  }

  template <bool NeedGrad> [[gnu::noinline]] double step_mix(const uint32_t* doc, uint32_t i, uint32_t w, double p_glob, double b_glob,
             uint32_t max_d, const Cfg& cfg, double* out_dp = nullptr) {
    const double log_b = std::log(std::max(b_glob, kBackoffFloor));
    double dp_local[kNP]{};
    const uint32_t U0 = rt.distinct(), c0 = rt.uni_get_and_inc(w);
    return eval_tok_layers<NeedGrad>(p_glob, log_b, i, U0, c0, cfg, NeedGrad ? out_dp : dp_local, [&](double& p, double* dp, BinF& bf) {
      bool had_suffix = false;
      if (max_d > 0u) walk_and_update_trie(doc, i, w, max_d, [&](uint32_t d_lo, uint32_t d_hi, uint32_t Z, uint32_t U, uint32_t cnt, bool hit_last) {
        had_suffix = true;
        for_depth_bins(d_lo, d_hi, [&](int bin, uint32_t m) {
          apply_layer<NeedGrad>(p, dp, cfg, bin, bf.get(bin), log_b, double(Z), double(U), double(cnt), hit_last, m);
        });
      });
      return had_suffix;
    });
  }

  [[gnu::noinline]] void step_record(const uint32_t* doc, uint32_t i, uint32_t w, double p_glob, double b_glob, DocTape& tape) {
    const uint32_t U0 = rt.distinct(), c0 = rt.uni_get_and_inc(w), soff = static_cast<uint32_t>(tape.steps.size());
    walk_and_update_trie(doc, i, w, kMaxTrieDepth, [&](uint32_t d_lo, uint32_t d_hi, uint32_t Z, uint32_t U, uint32_t cnt, bool hit_last) {
      const uint8_t hl = static_cast<uint8_t>(hit_last ? 1u : 0u);
      for_depth_bins(d_lo, d_hi, [&](int bin, uint32_t m) { tape.steps.push_back({Z, U, cnt, uint16_t(m), uint8_t(bin), hl}); });
    });
    tape.toks.push_back({float(std::max(p_glob, kProbSaveFloor)), float(std::log(std::max(b_glob, kBackoffFloor))),
                         i, U0, c0, soff, uint16_t(tape.steps.size() - soff), 0u});
  }

  inline QueryOut query_only(const uint32_t* doc, uint32_t i, uint32_t w, double p_glob, double b_glob,
                             uint32_t max_d, const Cfg& cfg, QueryPath& path) const {
    QueryOut q{};
    path.clear();
    const bool b_active = (b_glob > kBackoffFloor);
    const double log_b = std::log(std::max(b_glob, kBackoffFloor));
    BinF bf(cfg, log_b);
    const double p_clamped = std::max(p_glob, kProbFloor);
    const uint32_t U0 = rt.distinct(), c0 = rt.uni_get(w);
    q.U0 = U0;
    q.c0 = c0;
    q.f0 = bf.val[0];
    q.p_clamped = p_clamped;
    const double M0 = double(i) - cfg.delta[0] * double(U0);
    q.valid_uni = (i > 0u && M0 > 1e-15);
    q.B0 = (double(U0) + cfg.u0) + q.f0 * M0;
    double p = p_clamped, k_0 = 1.0, dp_uni = 0.0;
    apply_layer_adj(p, k_0, dp_uni, cfg, 0, q.f0, b_active, double(i), double(U0), double(c0), false, 1u, cfg.u0);
    const double p_uni = p;
    q.p_uni = p_uni;
    q.k_0 = k_0;
    double K_suf = 1.0, dp_suf = dp_uni;
    bool had_suffix = false;
    if (max_d > 0u) {
      const uint32_t lim = std::min<uint32_t>(i, std::min<uint32_t>(max_d, kMaxTrieDepth));
      uint32_t cur = 0u, cur_d = 0u;
      while (cur_d < lim) {
        const uint32_t edge_tok = doc[i - 1u - cur_d];
        const uint32_t nid = (cur == 0u) ? rt.d1_get(edge_tok) : pat.edge.get(PatriciaTrie::make_key(cur, edge_tok));
        if (!nid) break;
        const auto& nd = pat.nodes[nid - 1u];
        const uint32_t p1 = nd.ref_pos;
        const bool is_leaf = (nd.depth == kLeafDepth);
        const uint32_t edge_end = std::min(lim, is_leaf ? p1 : nd.depth);
        uint32_t match_d = cur_d + 1u;
        while (match_d < edge_end && doc[i - 1u - match_d] == doc[p1 - 1u - match_d]) ++match_d;
        const uint32_t old_c = pat.foll_count(nd, w);
        const bool hit_last = (doc[p1] == w);
        path.segs[path.n_segs++] = {nid, cur_d + 1u, match_d, nd.Z, nd.U, old_c, p1, uint8_t(hit_last)};
        path.max_d = match_d;
        had_suffix = true;
        for_depth_bins(cur_d + 1u, match_d, [&](int bin, uint32_t m) {
          apply_layer_adj(p, K_suf, dp_suf, cfg, bin, bf.get(bin), b_active, double(nd.Z), double(nd.U), double(old_c), hit_last, m);
        });
        if (is_leaf || match_d < nd.depth) break;
        cur = nid;
        cur_d = match_d;
      }
    }
    q.had_suffix = had_suffix;
    if (had_suffix) {
      q.P = cfg.eps_floor * p_uni + (1.0 - cfg.eps_floor) * p;
      q.K_eff = cfg.eps_floor + (1.0 - cfg.eps_floor) * K_suf;
      q.dP_dlnb = cfg.eps_floor * dp_uni + (1.0 - cfg.eps_floor) * dp_suf;
    } else {
      q.P = p_uni;
      q.K_eff = 1.0;
      q.dP_dlnb = dp_uni;
    }
    if (q.valid_uni && q.P > kProbFloor && q.P < 1.0) {
      const double coeff = (q.K_eff * kInvLn2) / (q.B0 * q.P);
      q.g_i = coeff * q.f0 * p_uni;
      q.u_i = coeff * (p_clamped - (1.0 - q.f0 * cfg.delta[0]) * p_uni);
    }
    return q;
  }

  inline void update_only(const uint32_t* doc, uint32_t i, uint32_t w, uint32_t max_d) {
    if (i == 0u) { observe_first(w); return; }
    (void)rt.uni_get_and_inc(w);
    if (max_d > 0u) walk_and_update_trie(doc, i, w, max_d, [](uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool) {});
  }

  inline void update_from_path(const uint32_t* doc, uint32_t i, uint32_t w, uint32_t max_d, const QueryPath& path) {
    (void)rt.uni_get_and_inc(w);
    if (max_d == 0u || i == 0u) return;
    const uint32_t lim = std::min<uint32_t>(i, std::min<uint32_t>(max_d, kMaxTrieDepth));
    auto link_edge = [&](uint32_t parent, uint32_t tok, uint32_t child) {
      if (parent == 0u) rt.d1_set(tok, child);
      else pat.edge.set_nz(PatriciaTrie::make_key(parent, tok), child);
    };
    if (path.n_segs == 0u) { rt.d1_set(doc[i - 1u], pat.add_leaf(i, w)); return; }
    for (uint32_t si = 0u; si + 1u < path.n_segs; ++si) (void)pat.get_and_update_node(pat.nodes[path.segs[si].nid - 1u], w, i);
    const auto& last = path.segs[path.n_segs - 1u];
    const uint32_t nid = last.nid;
    const auto nd_copy = pat.nodes[nid - 1u];
    const uint32_t p1 = nd_copy.ref_pos, match_d = last.d_hi;
    const bool is_leaf = (nd_copy.depth == kLeafDepth), split = !is_leaf && match_d < nd_copy.depth;
    if (!split) {
      (void)pat.get_and_update_node(pat.nodes[nid - 1u], w, i);
      if (is_leaf) {
        pat.nodes[nid - 1u].depth = match_d;
        if (match_d < lim && p1 > match_d) link_edge(nid, doc[p1 - 1u - match_d], pat.add_leaf(p1, nd_copy.tok0));
        if (match_d < lim) link_edge(nid, doc[i - 1u - match_d], pat.add_leaf(i, w));
      } else if (match_d < lim) {
        link_edge(nid, doc[i - 1u - match_d], pat.add_leaf(i, w));
      }
      return;
    }
    const uint32_t cloned_fh = (nd_copy.fhead != kNone32) ? pat.clone_foll(nd_copy.fhead) : kNone32;
    const uint32_t attach = static_cast<uint32_t>(pat.nodes.size()) + 1u;
    pat.nodes.push_back({nd_copy.Z, nd_copy.U, match_d, i, nd_copy.tok0, cloned_fh});
    (void)pat.get_and_update_node(pat.nodes[attach - 1u], w, i);
    const uint32_t parent = (path.n_segs >= 2u) ? path.segs[path.n_segs - 2u].nid : 0u;
    link_edge(parent, doc[i - last.d_lo], attach);
    link_edge(attach, doc[p1 - 1u - match_d], nid);
    if (match_d < lim) link_edge(attach, doc[i - 1u - match_d], pat.add_leaf(i, w));
  }

  inline double split_step(const uint32_t* doc, uint32_t i, uint32_t src_w, const uint32_t* seq, uint32_t j,
                           uint32_t h_src, uint32_t last_w_pos, uint32_t max_d, double p_glob, double b_glob,
                           uint64_t Z_uni, uint32_t U_uni, uint64_t c_uni, const Cfg& cfg, const QueryPath& orig_path) const {
    if (Z_uni == 0ULL) return std::max(p_glob, kProbFloor);
    const double log_b = std::log(std::max(b_glob, kBackoffFloor));
    BinF bf(cfg, log_b);
    double p = std::max(p_glob, kProbFloor);
    apply_layer<false>(p, nullptr, cfg, 0, bf.val[0], log_b, double(Z_uni), double(U_uni), double(c_uni), false, 1u, cfg.u0);
    const double p_uni = p;
    if (max_d == 0u) return p_uni;
    const uint32_t piece = seq[j];
    bool had_suffix = false;
    if (j == 0u) {
      for (uint32_t si = 0u; si < orig_path.n_segs; ++si) {
        const auto& sg = orig_path.segs[si];
        const auto& nd = pat.nodes[sg.nid - 1u];
        uint32_t cp = sg.old_c, Up = sg.U;
        bool hlp = (sg.hit_last != 0u);
        if (piece != src_w) {
          const uint32_t ca = pat.foll_count(nd, piece);
          cp = ca + sg.old_c;
          Up = sg.U - ((ca > 0u && sg.old_c > 0u) ? 1u : 0u);
          hlp = hlp || (doc[sg.ref_pos] == piece);
        }
        had_suffix = true;
        for_depth_bins(sg.d_lo, sg.d_hi, [&](int bin, uint32_t m) {
          apply_layer<false>(p, nullptr, cfg, bin, bf.get(bin), log_b, double(sg.Z), double(Up), double(cp), hlp, m);
        });
      }
      return had_suffix ? (cfg.eps_floor * p_uni + (1.0 - cfg.eps_floor) * p) : p_uni;
    }
    const uint32_t lim = std::min<uint32_t>(i + j, std::min<uint32_t>(max_d, kMaxTrieDepth));
    bool a_alive = true, a_at_node = true, a_is_leaf = false;
    uint32_t a_cur_nid = 0u, a_edge_end = 0u, a_edge_ref = 0u, oseg = 0u;
    for (uint32_t d = 1u; d <= lim; ++d) {
      const uint32_t ch = (d <= j) ? seq[j - d] : doc[i - (d - j)];
      uint32_t nid_A = 0u;
      if (a_alive) {
        if (a_at_node) {
          const uint32_t nxt = (a_cur_nid == 0u) ? rt.d1_get(ch) : pat.edge.get(PatriciaTrie::make_key(a_cur_nid, ch));
          if (!nxt) { a_alive = false; }
          else {
            nid_A = nxt;
            const auto& nda = pat.nodes[nxt - 1u];
            const bool is_leaf = (nda.depth == kLeafDepth);
            const uint32_t e_end = is_leaf ? nda.ref_pos : nda.depth;
            if (d < e_end) {
              a_at_node = false;
              a_cur_nid = nxt;
              a_edge_end = e_end;
              a_edge_ref = nda.ref_pos;
              a_is_leaf = is_leaf;
            }
            else if (!is_leaf) { a_at_node = true; a_cur_nid = nxt; }
            else { a_alive = false; }
          }
        } else {
          if (doc[a_edge_ref - d] == ch) {
            nid_A = a_cur_nid;
            if (d == a_edge_end) { if (!a_is_leaf) a_at_node = true; else a_alive = false; }
          } else { a_alive = false; }
        }
      }
      uint32_t add = 0u, inj_ref = 0u;
      bool inj_hl = false;
      if (d <= j) { add = h_src; inj_hl = (h_src > 0u); inj_ref = last_w_pos; }
      else {
        const uint32_t d_orig = d - j;
        while (oseg < orig_path.n_segs && orig_path.segs[oseg].d_hi < d_orig) ++oseg;
        if (oseg < orig_path.n_segs && orig_path.segs[oseg].d_lo <= d_orig) {
          const auto& sg = orig_path.segs[oseg];
          add = sg.old_c;
          inj_hl = (add > 0u && sg.hit_last != 0u);
          inj_ref = sg.ref_pos;
        }
      }
      if (!nid_A && !add) break;
      had_suffix = true;
      uint32_t Zp, Up, cp;
      bool hlp;
      if (!nid_A) { Zp = add; Up = 1u; cp = add; hlp = false; }
      else {
        const auto& nd = pat.nodes[nid_A - 1u];
        const uint32_t c_orig = pat.foll_count(nd, piece);
        Zp = nd.Z + add;
        cp = c_orig + add;
        Up = nd.U + ((add > 0u && c_orig == 0u) ? 1u : 0u);
        if (add == 0u) hlp = (doc[nd.ref_pos] == piece);
        else hlp = (inj_hl && inj_ref >= nd.ref_pos) ? true : (doc[nd.ref_pos] == piece);
      }
      const int bin = bin_of_depth(d);
      apply_layer<false>(p, nullptr, cfg, bin, bf.get(bin), log_b, double(Zp), double(Up), double(cp), hlp, 1u);
    }
    return had_suffix ? (cfg.eps_floor * p_uni + (1.0 - cfg.eps_floor) * p) : p_uni;
  }

  inline double bridge_full(const uint32_t* doc, uint32_t i, uint32_t z, uint32_t t, const uint32_t* seq, uint32_t k,
                            uint32_t max_d, double p_glob, double b_glob, uint32_t U0, uint32_t c0,
                            const Cfg& cfg, const QueryPath& orig_path, FlatMap<uint32_t, 64>& scratch) const {
    const double log_b = std::log(std::max(b_glob, kBackoffFloor));
    BinF bf(cfg, log_b);
    double p = std::max(p_glob, kProbFloor);
    apply_layer<false>(p, nullptr, cfg, 0, bf.val[0], log_b, double(i), double(U0), double(c0), false, 1u, cfg.u0);
    const double p_uni = p;
    const uint32_t d_lim = std::min<uint32_t>(max_d, kMaxTrieDepth);
    if (d_lim == 0u) return p_uni;
    bool had_suffix = false;
    for (uint32_t si = 0u; si < orig_path.n_segs; ++si) {
      const auto& sg = orig_path.segs[si];
      if (sg.d_lo > t) break;
      const uint32_t hi = std::min(sg.d_hi, t);
      had_suffix = true;
      for_depth_bins(sg.d_lo, hi, [&](int bin, uint32_t m) {
        apply_layer<false>(p, nullptr, cfg, bin, bf.get(bin), log_b, double(sg.Z), double(sg.U), double(sg.old_c), sg.hit_last != 0u, m);
      });
    }
    if (t > orig_path.max_d) return had_suffix ? (cfg.eps_floor * p_uni + (1.0 - cfg.eps_floor) * p) : p_uni;
    const uint32_t sh = k - 1u;
    uint32_t src_nid = 0u, src_c = 0u;
    bool src_hl = false;
    if (t + 1u <= orig_path.max_d) {
      for (uint32_t si = 0u; si < orig_path.n_segs; ++si) {
        if (orig_path.segs[si].d_lo <= t + 1u && t + 1u <= orig_path.segs[si].d_hi) {
          src_nid = orig_path.segs[si].nid;
          src_c = orig_path.segs[si].old_c;
          src_hl = (orig_path.segs[si].hit_last != 0u);
          break;
        }
      }
    }
    bool a_alive = false, a_at_node = false, a_is_leaf = false;
    uint32_t a_cur_nid = 0u, a_edge_end = 0u, a_edge_ref = 0u;
    if (t == 0u) { a_alive = true; a_at_node = true; a_cur_nid = 0u; }
    else {
      for (uint32_t si = 0u; si < orig_path.n_segs; ++si) {
        const auto& sg = orig_path.segs[si];
        if (sg.d_lo <= t && t <= sg.d_hi) {
          const auto& nd = pat.nodes[sg.nid - 1u];
          const bool is_leaf = (nd.depth == kLeafDepth);
          const uint32_t e_end = is_leaf ? nd.ref_pos : nd.depth;
          if (t < e_end) {
            a_alive = true;
            a_at_node = false;
            a_cur_nid = sg.nid;
            a_edge_end = e_end;
            a_edge_ref = nd.ref_pos;
            a_is_leaf = is_leaf;
          }
          else if (!is_leaf) { a_alive = true; a_at_node = true; a_cur_nid = sg.nid; }
          break;
        }
      }
    }
    const uint32_t j_max = (d_lim > t) ? std::min(sh, d_lim - t) : 0u;
    for (uint32_t j = 1u; j <= j_max; ++j) {
      const uint32_t d = t + j, ch = seq[k - j];
      uint32_t nid_A = 0u;
      if (a_alive) {
        if (a_at_node) {
          const uint32_t nxt = (a_cur_nid == 0u) ? rt.d1_get(ch) : pat.edge.get(PatriciaTrie::make_key(a_cur_nid, ch));
          if (!nxt) { a_alive = false; }
          else {
            nid_A = nxt;
            const auto& nda = pat.nodes[nxt - 1u];
            const bool is_leaf = (nda.depth == kLeafDepth);
            const uint32_t e_end = is_leaf ? nda.ref_pos : nda.depth;
            if (d < e_end) {
              a_at_node = false;
              a_cur_nid = nxt;
              a_edge_end = e_end;
              a_edge_ref = nda.ref_pos;
              a_is_leaf = is_leaf;
            }
            else if (!is_leaf) { a_at_node = true; a_cur_nid = nxt; }
            else { a_alive = false; }
          }
        } else {
          if (doc[a_edge_ref - d] == ch) {
            nid_A = a_cur_nid;
            if (d == a_edge_end) { if (!a_is_leaf) a_at_node = true; else a_alive = false; }
          } else { a_alive = false; }
        }
      }
      if (!nid_A && !src_nid) break;
      had_suffix = true;
      uint32_t Zp, Up, cp;
      bool hlp;
      if (!nid_A) {
        const auto& nb = pat.nodes[src_nid - 1u];
        Zp = nb.Z;
        Up = nb.U;
        cp = src_c;
        hlp = src_hl;
      } else if (!src_nid) {
        const auto& na = pat.nodes[nid_A - 1u];
        Zp = na.Z;
        Up = na.U;
        cp = pat.foll_count(na, z);
        hlp = (doc[na.ref_pos] == z);
      } else if (nid_A == src_nid) {
        const auto& na = pat.nodes[nid_A - 1u];
        Zp = 2u * na.Z;
        Up = na.U;
        cp = 2u * src_c;
        hlp = src_hl;
      } else {
        const auto& na = pat.nodes[nid_A - 1u];
        const auto& nb = pat.nodes[src_nid - 1u];
        Zp = na.Z + nb.Z;
        cp = pat.foll_count(na, z) + src_c;
        Up = pat.union_size(nid_A, src_nid, scratch);
        hlp = (doc[na.ref_pos >= nb.ref_pos ? na.ref_pos : nb.ref_pos] == z);
      }
      const int bin = bin_of_depth(d);
      apply_layer<false>(p, nullptr, cfg, bin, bf.get(bin), log_b, double(Zp), double(Up), double(cp), hlp, 1u);
    }
    if (t + sh < d_lim && orig_path.max_d > t) {
      const uint32_t d_cap = d_lim - sh;
      for (uint32_t si = 0u; si < orig_path.n_segs; ++si) {
        const auto& sg = orig_path.segs[si];
        if (sg.d_hi <= t) continue;
        if (sg.d_lo > d_cap) break;
        const uint32_t lo = std::max(sg.d_lo, t + 1u), hi = std::min(sg.d_hi, d_cap);
        if (lo <= hi) {
          had_suffix = true;
          for_depth_bins(lo + sh, hi + sh, [&](int bin, uint32_t m) {
            apply_layer<false>(p, nullptr, cfg, bin, bf.get(bin), log_b, double(sg.Z), double(sg.U), double(sg.old_c), sg.hit_last != 0u, m);
          });
        }
      }
    }
    return had_suffix ? (cfg.eps_floor * p_uni + (1.0 - cfg.eps_floor) * p) : p_uni;
  }

  struct SufStep {
    uint32_t nid, last_tok;
    double scale, inv_M, delta, eta_act;
  };

  struct MixPlan {
    bool active = false, had_suffix = false;
    double scale_glob = 1.0, uni_scale = 0.0, uni_delta = 0.0;
    std::vector<SufStep> steps;
  };

  void prepare_mix_plan(const uint32_t* doc, uint32_t i, double b_glob, uint32_t max_d, const Cfg& cfg, MixPlan& plan) const {
    plan.steps.clear();
    plan.active = false;
    plan.had_suffix = false;
    plan.scale_glob = 1.0;
    plan.uni_scale = 0.0;
    plan.uni_delta = 0.0;
    if (i == 0u) return;
    plan.active = true;
    const double log_b = std::log(std::max(b_glob, kBackoffFloor));
    BinF bf(cfg, log_b);
    double k0 = 1.0, inv_M0 = 0.0;
    const double Z0 = double(i), U0 = double(rt.distinct()), delta0 = cfg.delta[0], U_eff0 = U0 + cfg.u0;
    const double M0 = Z0 - delta0 * U0;
    if (M0 > 1e-15) {
      inv_M0 = 1.0 / M0;
      const double inv_denom0 = 1.0 / (U_eff0 + bf.val[0] * M0);
      k0 = U_eff0 * inv_denom0;
    }
    if (max_d > 0u) {
      const uint32_t lim = std::min<uint32_t>(i, std::min<uint32_t>(max_d, kMaxTrieDepth));
      uint32_t cur = 0, cur_d = 0;
      while (cur_d < lim) {
        const uint32_t edge_tok = doc[i - 1u - cur_d];
        const uint32_t nid = (cur == 0) ? rt.d1_get(edge_tok) : pat.edge.get(PatriciaTrie::make_key(cur, edge_tok));
        if (!nid) break;
        const auto& nd = pat.nodes[nid - 1u];
        const uint32_t p1 = nd.ref_pos;
        const bool is_leaf = (nd.depth == kLeafDepth);
        const uint32_t edge_end = std::min(lim, is_leaf ? p1 : nd.depth);
        uint32_t match_d = cur_d + 1u;
        while (match_d < edge_end && doc[i - 1u - match_d] == doc[p1 - 1u - match_d]) ++match_d;
        const uint32_t last_tok = doc[p1];
        plan.had_suffix = true;
        for_depth_bins(cur_d + 1u, match_d, [&](int bin, uint32_t m_u) {
          const double Z = double(nd.Z), U_raw = double(nd.U);
          if (Z <= 0.0) return;
          const double delta = cfg.delta[bin], eta_act = (U_raw >= 2.0) ? cfg.eta : 0.0;
          const double M = Z - delta * U_raw + eta_act;
          if (M <= 1e-15) return;
          const double f = bf.get(bin), inv_denom = 1.0 / (U_raw + f * M), k = U_raw * inv_denom;
          const double K = (m_u == 1u) ? k : (((m_u == 2u) ? k : fast_pow_u(k, m_u - 1u)) * k);
          plan.steps.push_back({nid, last_tok, K, 1.0 / M, delta, eta_act});
        });
        if (is_leaf || match_d < nd.depth) break;
        cur = nid;
        cur_d = match_d;
      }
    }
    double K_suf = 1.0;
    const double one_minus_ef = plan.had_suffix ? (1.0 - cfg.eps_floor) : 1.0;
    for (size_t idx = plan.steps.size(); idx-- > 0; ) {
      auto& s = plan.steps[idx];
      const double K_l = s.scale;
      s.scale = one_minus_ef * K_suf * (1.0 - K_l) * s.inv_M;
      K_suf *= K_l;
    }
    const double K_eff = plan.had_suffix ? (cfg.eps_floor + one_minus_ef * K_suf) : 1.0;
    plan.scale_glob = K_eff * k0;
    plan.uni_scale = (M0 > 1e-15) ? (K_eff * (1.0 - k0) * inv_M0) : 0.0;
    plan.uni_delta = delta0;
  }

  void apply_mix_sparse(const MixPlan& plan, double* out) const {
    if (!plan.active) return;
    if (plan.uni_scale > 0.0) {
      const double sc = plan.uni_scale, d0 = plan.uni_delta;
      rt.for_each_uni([&](uint32_t w, uint32_t c0) {
        if (c0 > 0u) out[w] += sc * std::max(0.0, double(c0) - d0);
      });
    }
    for (const auto& s : plan.steps) {
      const auto& nd = pat.nodes[s.nid - 1u];
      const double sc = s.scale, d = s.delta;
      if (nd.fhead == kNone32) {
        out[nd.tok0] += sc * std::max(0.0, double(nd.Z) - d);
      } else {
        for (uint32_t f = nd.fhead; f != kNone32; f = pat.foll[size_t(f)].next) {
          const auto& fe = pat.foll[size_t(f)];
          out[fe.tok] += sc * std::max(0.0, double(fe.cnt) - d);
        }
      }
      if (s.eta_act > 0.0) out[s.last_tok] += sc * s.eta_act;
    }
  }
};

inline double hit_gain_iso(const QueryOut& q, const Cfg& cfg, double bits_00, uint32_t delta_c) {
  if (!q.valid_uni || !delta_c) return 0.0;
  const double da0 = (q.c0 == 0u) ? std::max(0.0, double(delta_c) - cfg.delta[0]) : double(delta_c);
  const double p_hit = q.P + (q.K_eff * q.f0 * da0) / q.B0;
  return bits_00 - token_bits(p_hit);
}

inline double hit_gain_corr(const QueryOut& q, const Cfg& cfg, double bits_00, uint32_t Z0,
                            uint32_t delta_c, uint32_t delta_Z, int32_t delta_U) {
  if (!q.valid_uni || !delta_c) return 0.0;
  const double Zn = double(Z0) + double(delta_Z), Un = std::max(1.0, double(int64_t(q.U0) + int64_t(delta_U)));
  const double cn = double(q.c0) + double(delta_c), Mn = Zn - cfg.delta[0] * Un;
  if (Mn <= 1e-15) return hit_gain_iso(q, cfg, bits_00, delta_c);
  const double Ueff_n = Un + cfg.u0, Bn = Ueff_n + q.f0 * Mn, a0_n = std::max(0.0, cn - cfg.delta[0]);
  const double p_uni_n = (Ueff_n * q.p_clamped + q.f0 * a0_n) / Bn;
  const double P_pre_n = std::max(0.0, q.P + q.K_eff * (p_uni_n - q.p_uni));
  return (bits_00 - token_bits(P_pre_n)) - (-q.g_i * double(delta_Z) + q.u_i * double(delta_U));
}

inline void eval_doc_tape_fgh(const DocTape& tape, const Cfg& cfg, AccFGH& acc) {
  double dbits = tape.b0_bits, dg[kNP]{}, dh[kNP][kNP]{};
  for (const auto& tk : tape.toks) {
    const double log_b = double(tk.log_b);
    double dp[kNP]{};
    const double p = eval_tok_layers<true>(double(tk.p0), log_b, tk.Z0, tk.U0, tk.c0, cfg, dp, [&](double& p_, double* dp_, BinF& bf) {
      const TapeStep* st = tape.steps.data() + tk.step_off;
      for (uint16_t s = 0; s < tk.n_steps; ++s) {
        const auto& e = st[s];
        apply_layer<true>(p_, dp_, cfg, int(e.bin), bf.get(int(e.bin)), log_b, double(e.Z), double(e.U), double(e.c), e.hit_last != 0u, uint32_t(e.m));
      }
      return tk.n_steps > 0u;
    });
    accum_fgh(p, dp, dbits, dg, dh);
  }

  acc.add(dbits, dg, dh);
}
}

// ============================================================================
// [4b] Word-Class Modeling (24-Param 256->64 / 64 Hierarchical LOO-MLE)
// ============================================================================
namespace cls_mle {
static constexpr size_t kNP = 24;
static constexpr uint32_t kMode = 256u;
static constexpr double kReg = 1e-3;
static constexpr std::array<double, kNP> kInitTheta = {
  0.0, -3.0, -3.0, 0.0, 0.0,
  0.0, -3.0, -3.0, 0.0, 0.0, 0.0,
  0.0, -3.0, -3.0, 0.0, 0.0,
  0.0, -2.0, -1.0, 0.0,
  0.0, -2.0, 0.0, 0.0
};

inline uint32_t active_mask_for(bool has_fine, bool has_higher_c, bool has_higher_f) {
  uint32_t m = 0x1Fu;
  if (has_higher_c) m |= (0x7FFu << 5);
  if (has_fine) {
    m |= (0xFu << 16);
    if (has_higher_f) m |= (0xFu << 20);
  }

  return m;
}

struct Regime {
  double d, dd, rho, drho, alpha, dalpha, kappa, dkappa, beta, dbeta, tau, dtau;
  int i_d, i_rho, i_alpha, i_kappa, i_beta, i_tau;
};
// reg[0..4] mapping: 0=root_c (k=0 coarse), 1=k1_c, 2=k2+_c, 3=root_f (k=0 fine), 4=k1+_f.
struct Cfg {
  Regime reg[5];
  bool has_fine = false;
};

inline Cfg decode_cfg(const std::array<double, kNP>& th, bool has_fine) {
  Cfg c{};
  c.has_fine = has_fine;
  auto mk = [&](int id, int ir, int ia, int ik, int ib, int it) -> Regime {
    const double sd = sigmoid(th[size_t(id)]), sb = sigmoid(th[size_t(ib)]);
    const double d = 0.01 + 0.98 * sd, dd = 0.98 * sd * (1.0 - sd);
    const double rho = std::exp(th[size_t(ir)]), alpha = std::exp(th[size_t(ia)]), kappa = std::exp(th[size_t(ik)]);
    const double beta = 2.0 * sb, dbeta = 2.0 * sb * (1.0 - sb);
    double tau = 0.0, dtau = 0.0;
    if (it >= 0) { const double t = std::tanh(0.5 * th[size_t(it)]); tau = 2.0 * t; dtau = 1.0 - t * t; }
    return {d, dd, rho, rho, alpha, alpha, kappa, kappa, beta, dbeta, tau, dtau, id, ir, ia, ik, ib, it};
  };

  c.reg[0] = mk(0, 1, 2, 3, 4, -1);
  c.reg[1] = mk(5, 6, 7, 8, 9, 10);
  c.reg[2] = mk(11, 12, 13, 14, 9, 15);
  c.reg[3] = mk(16, 17, 18, 19, 4, -1);
  c.reg[4] = mk(20, 21, 7, 22, 9, 23);
  return c;
}

inline double row_lambda(const Regime& r, uint64_t Z, uint64_t U) {
  if (Z <= U) return 0.0;
  const double E = double(Z - U), Ub = std::pow(double(U), r.beta);
  return E / ((1.0 + r.rho) * E + r.alpha + r.kappa * Ub);
}

template <bool NeedGrad>
inline void apply_bottom(double& p, double* dp, const Regime& r, uint64_t Z, uint64_t U, uint32_t c) {
  if (Z <= U) return;
  const double E = double(Z - U), Ud = double(U), Ub = std::pow(Ud, r.beta);
  const double D = (1.0 + r.rho) * E + r.alpha + r.kappa * Ub;
  const double lam = E / D, M = double(Z) - r.d * Ud;
  const double Q = (c > 0u) ? (std::max(double(c) - r.d, 0.0) / M) : 0.0;
  const double p_old = p;
  p = (1.0 - lam) * p_old + lam * Q;
  if constexpr (NeedGrad) {
    const double keep = 1.0 - lam;
    for (size_t j = 0; j < kNP; ++j) dp[j] *= keep;
    const double diff = Q - p_old, coeff = diff * (-lam / D);
    dp[size_t(r.i_rho)] += coeff * (E * r.drho);
    dp[size_t(r.i_alpha)] += coeff * r.dalpha;
    dp[size_t(r.i_kappa)] += coeff * (Ub * r.dkappa);
    if (Ud > 1.0) dp[size_t(r.i_beta)] += coeff * (r.kappa * Ub * std::log(Ud) * r.dbeta);
    if (c > 0u) dp[size_t(r.i_d)] += lam * ((-1.0 + Q * Ud) / M) * r.dd;
  }
}

template <bool NeedGrad>
inline void apply_higher(double& p, double* dp, double R, double gam, const Regime& rc, uint64_t Zc, uint64_t Uc, uint32_t cc,
                         bool has_f, const Regime& rf, uint64_t Zf, uint64_t Uf, uint32_t cf) {
  const bool act_c = (Zc > Uc), act_f = (has_f && Zf > Uf);
  if ((!act_c && !act_f) || gam >= 1.0 - 1e-15) {
    p = R + gam * p;
    if constexpr (NeedGrad) for (size_t j = 0; j < kNP; ++j) dp[j] *= gam;
    return;
  }

  const double one_m_g = 1.0 - gam, R_norm = R / one_m_g;
  double lam_c = 0.0, Dc = 1.0, Ec = 0.0, Udc = 1.0, Ubc = 1.0, Mc = 1.0, Qc = 0.0;
  double lam_f = 0.0, Df = 1.0, Ef = 0.0, Udf = 1.0, Ubf = 1.0, Mf = 1.0, Qf = 0.0;
  double dmix = R_norm, u_tot = 0.0;
  if (act_c) {
    Ec = double(Zc - Uc);
    Udc = double(Uc);
    Ubc = std::pow(Udc, rc.beta);
    Dc = (1.0 + rc.rho) * Ec + rc.alpha + rc.kappa * Ubc;
    lam_c = Ec / Dc;
    Mc = double(Zc) - rc.d * Udc;
    Qc = (cc > 0u) ? (std::max(double(cc) - rc.d, 0.0) / Mc) : 0.0;
    dmix = (1.0 - lam_c) * R_norm + lam_c * Qc;
    u_tot += rc.tau * lam_c;
  }

  const double dmix_c = dmix;
  if (act_f) {
    Ef = double(Zf - Uf);
    Udf = double(Uf);
    Ubf = std::pow(Udf, rf.beta);
    Df = (1.0 + rf.rho) * Ef + rf.alpha + rf.kappa * Ubf;
    lam_f = Ef / Df;
    Mf = double(Zf) - rf.d * Udf;
    Qf = (cf > 0u) ? (std::max(double(cf) - rf.d, 0.0) / Mf) : 0.0;
    dmix = (1.0 - lam_f) * dmix_c + lam_f * Qf;
    u_tot += rf.tau * lam_f;
  }

  const double e_tg = (u_tot == 0.0) ? 1.0 : std::exp(u_tot);
  const double denom_g = gam + one_m_g * e_tg;
  const double gam_p = gam / denom_g, one_m_gp = (one_m_g * e_tg) / denom_g;
  const double p_low = p;
  p = one_m_gp * dmix + gam_p * p_low;
  if constexpr (NeedGrad) {
    for (size_t j = 0; j < kNP; ++j) dp[j] *= gam_p;
    const double dp_du = gam_p * one_m_gp * (dmix - p_low);
    if (act_c) {
      const double scale_c = one_m_gp * (1.0 - lam_f);
      const double dp_dlam_c = scale_c * (Qc - R_norm) + dp_du * rc.tau;
      const double coeff_c = dp_dlam_c * (-lam_c / Dc);
      dp[size_t(rc.i_rho)] += coeff_c * (Ec * rc.drho);
      dp[size_t(rc.i_alpha)] += coeff_c * rc.dalpha;
      dp[size_t(rc.i_kappa)] += coeff_c * (Ubc * rc.dkappa);
      if (Udc > 1.0) dp[size_t(rc.i_beta)] += coeff_c * (rc.kappa * Ubc * std::log(Udc) * rc.dbeta);
      if (cc > 0u) dp[size_t(rc.i_d)] += scale_c * lam_c * ((-1.0 + Qc * Udc) / Mc) * rc.dd;
      if (rc.i_tau >= 0) dp[size_t(rc.i_tau)] += dp_du * lam_c * rc.dtau;
    }
    if (act_f) {
      const double dp_dlam_f = one_m_gp * (Qf - dmix_c) + dp_du * rf.tau;
      const double coeff_f = dp_dlam_f * (-lam_f / Df);
      dp[size_t(rf.i_rho)] += coeff_f * (Ef * rf.drho);
      dp[size_t(rf.i_alpha)] += coeff_f * rf.dalpha;
      dp[size_t(rf.i_kappa)] += coeff_f * (Ubf * rf.dkappa);
      if (Udf > 1.0) dp[size_t(rf.i_beta)] += coeff_f * (rf.kappa * Ubf * std::log(Udf) * rf.dbeta);
      if (cf > 0u) dp[size_t(rf.i_d)] += one_m_gp * lam_f * ((-1.0 + Qf * Udf) / Mf) * rf.dd;
      if (rf.i_tau >= 0) dp[size_t(rf.i_tau)] += dp_du * lam_f * rf.dtau;
    }
  }
}

struct AccFGH {
  long double bits = 0.0L, g[kNP]{}, h[kNP][kNP]{};
  inline void add(double dbits, const double* dg, const double (&dh)[kNP][kNP]) {
    bits += static_cast<long double>(dbits);
    for (size_t j = 0; j < kNP; ++j) {
      g[j] += static_cast<long double>(dg[j]);
      for (size_t k = j; k < kNP; ++k) h[j][k] += static_cast<long double>(dh[j][k]);
    }
  }

  static inline void reduce(const std::vector<AccFGH>& accs, const std::array<double, kNP>& th, uint32_t act_mask,
                            double& out_f, double* out_g, double* out_h, bool need_gh) {
    long double tot_b = 0.0L, tot_g[kNP]{}, tot_h[kNP][kNP]{};
    for (const auto& a : accs) {
      tot_b += a.bits;
      if (need_gh) for (size_t j = 0; j < kNP; ++j) {
        tot_g[j] += a.g[j];
        for (size_t k = j; k < kNP; ++k) tot_h[j][k] += a.h[j][k];
      }
    }
    long double f_ld = tot_b;
    for (size_t j = 0; j < kNP; ++j) if (act_mask & (1u << j)) {
      const long double d = static_cast<long double>(th[j]) - static_cast<long double>(kInitTheta[j]);
      f_ld += 0.5L * static_cast<long double>(kReg) * d * d;
    }
    out_f = static_cast<double>(f_ld);
    if (need_gh) for (size_t j = 0; j < kNP; ++j) {
      const bool aj = (act_mask & (1u << j)) != 0u;
      out_g[j] = aj ? static_cast<double>(tot_g[j] + static_cast<long double>(kReg) * (static_cast<long double>(th[j]) - static_cast<long double>(kInitTheta[j]))) : 0.0;
      for (size_t k = j; k < kNP; ++k) {
        const bool ak = (act_mask & (1u << k)) != 0u;
        const double v = (aj && ak) ? static_cast<double>(tot_h[j][k] * static_cast<long double>(kInvLn2) + (j == k ? static_cast<long double>(kReg) : 0.0L)) : (j == k ? 1.0 : 0.0);
        out_h[j * kNP + k] = out_h[k * kNP + j] = v;
      }
    }
  }
};

struct TapeLayer {
  double a_above, b_above, R, gam;
  uint32_t Zc, Uc, cc, Zf, Uf, cf;
  uint8_t reg_c, has_f;
};

struct TapeTok {
  double a_bot, b_bot, q_base;
  uint32_t Z0c, U0c, c0c, Z0f, U0f, c0f, lay_off;
  uint16_t n_lay;
};

struct DocTape {
  double b0_bits = 0.0;
  std::vector<TapeTok> toks;
  std::vector<TapeLayer> lays;
};

template <bool NeedGrad>
inline double eval_tok_chain(double q_base, uint32_t Z0c, uint32_t U0c, uint32_t c0c, uint32_t Z0f, uint32_t U0f, uint32_t c0f,
                             double a_bot, double b_bot, const TapeLayer* lays, uint32_t n_lay, const Cfg& cfg, double* dp) {
  double p = std::max(q_base, kProbFloor);
  if constexpr (NeedGrad) std::fill_n(dp, kNP, 0.0);
  apply_bottom<NeedGrad>(p, dp, cfg.reg[0], Z0c, U0c, c0c);
  if (cfg.has_fine) apply_bottom<NeedGrad>(p, dp, cfg.reg[3], Z0f, U0f, c0f);
  p = a_bot + b_bot * p;
  if constexpr (NeedGrad) for (size_t j = 0; j < kNP; ++j) dp[j] *= b_bot;
  for (uint32_t s = 0; s < n_lay; ++s) {
    const auto& L = lays[s];
    apply_higher<NeedGrad>(p, dp, L.R, L.gam, cfg.reg[L.reg_c], L.Zc, L.Uc, L.cc, L.has_f != 0u, cfg.reg[4], L.Zf, L.Uf, L.cf);
    p = L.a_above + L.b_above * p;
    if constexpr (NeedGrad) for (size_t j = 0; j < kNP; ++j) dp[j] *= L.b_above;
  }

  return p;
}

inline void eval_doc_tape_fgh(const DocTape& tape, const Cfg& cfg, AccFGH& acc) {
  double dbits = tape.b0_bits, dg[kNP]{}, dh[kNP][kNP]{};
  for (const auto& tk : tape.toks) {
    double dp[kNP]{};
    const double p = eval_tok_chain<true>(tk.q_base, tk.Z0c, tk.U0c, tk.c0c, tk.Z0f, tk.U0f, tk.c0f,
                                          tk.a_bot, tk.b_bot, tape.lays.data() + tk.lay_off, tk.n_lay, cfg, dp);
    accum_fgh(p, dp, dbits, dg, dh);
  }

  acc.add(dbits, dg, dh);
}
}

// ============================================================================
// [5] ModelBase, CompactModel, Unified EdgeAccel, Scoring, fit_cache, fit_cls & build_model
// ============================================================================
struct ModelBase {
  uint32_t V = 0;
  int threads = 1;
  uint64_t total_tokens = 0;
  size_t n_docs = 0, max_doc_len = 0;
  Discounts discounts;
  std::optional<double> loo_inf_bits;
  std::array<double, doc_cache::kNP> cache_params = doc_cache::kInitTheta;
  bool cache_fitted = false;
  std::array<double, cls_mle::kNP> cls_params = cls_mle::kInitTheta;
  bool cls_fitted = false;

  virtual ~ModelBase() = default;
  virtual void fit_cache(const std::array<double, doc_cache::kNP>* warm_th = nullptr) = 0;
  virtual void fit_cls(const std::array<double, cls_mle::kNP>* warm = nullptr) = 0;
  virtual double eval_bits(const uint32_t* tokens, const uint32_t* lens, size_t n_docs, uint32_t order,
                           bool loo, bool use_cache, bool use_cls, double* out_bits) = 0;
  virtual double train_bits(uint32_t order, bool loo, bool use_cache, bool use_cls) = 0;
  virtual void fill_cls_params(double* out) = 0;
  virtual void fill_cls_labels(uint8_t* out) = 0;
  virtual void next_probs(const uint32_t* prefix, size_t prefix_len, uint32_t order,
                          bool use_cache, bool use_cls, double* out_probs) = 0;
  virtual size_t generate(const uint32_t* prefix, size_t prefix_len, size_t max_tokens, uint32_t order,
                          double temperature, int64_t eos_token, uint64_t seed,
                          bool use_cache, bool use_cls, uint32_t* out_tokens) = 0;
  virtual uint64_t match_count(const Word* a, size_t n) const = 0;
  virtual size_t stream_len() const = 0;
  virtual size_t rewrite_flat(const Rule& rule, bool materialize, BigVec<Word>& out_flat,
                              BigVec<Id>& out_lens, Word& out_vocab) const = 0;
  virtual bool save_model(const char* path, bool include_cache = true, bool include_cls = true) const = 0;

  uint64_t nonoverlapping_count(const Rule& rule, uint64_t occurrences) const {
    if (occurrences < 2 || !rule.can_overlap()) return occurrences;
    Word vocab = V;
    BigVec<Word> words;
    BigVec<Id> lens;
    return rewrite_flat(rule, false, words, lens, vocab);
  }
};

template <typename IdxT> struct CompactModel : ModelBase {
  using LinkT = std::make_signed_t<IdxT>;
  using EP = EdgePack<IdxT>;
  static constexpr bool kIsFlat24 = (sizeof(IdxT) == 4);
  static constexpr uint64_t kInlineSlotFlag = 1ULL << 62;
  MMapFile mmap_file;
  MappedVec<FlatNode<IdxT>> flat_nodes;
  MappedVec<ColdNode12> cold_nodes;
  EdgeStore<IdxT> edges;
  MappedVec<Pair2<IdxT>> pair2;
  MappedVec<IdxT> root_trans;
  OvTable<IdxT> ov;
  CompactSeq corpus;
  size_t n_states = 0, n_hot = 0, n_pair2 = 0, leaf_base = 0, corpus_len = 0, n_inline_states = 0;
  static constexpr uint32_t kOvLen = 0u, kOvCstar = 1u, kOvB1 = 2u, kOvB2 = 3u;
  static inline IdxT ov_key(size_t v, uint32_t field) {
    return (static_cast<IdxT>(v) << 2) | static_cast<IdxT>(field);
  }

  inline uint32_t ov_get(size_t v, uint32_t field) const { return ov.get(ov_key(v, field)); }
  inline bool is_p2(IdxT dst) const { return size_t(dst) >= n_states && size_t(dst) < leaf_base; }
  inline bool is_leaf(IdxT dst) const { return size_t(dst) >= leaf_base; }
  inline const Pair2<IdxT>& p2_of(IdxT dst) const { return pair2[size_t(dst) - n_states]; }
  inline size_t leaf_pos_of(IdxT dst) const { return size_t(dst) - leaf_base; }
  std::vector<double> p_emp, p1;
  MappedVec<uint32_t> root_cs;
  MappedVec<IdxT> root_occ;
  uint64_t tot_c1 = 0;
  MappedVec<IdxT> doc_starts;

  static constexpr size_t kWideRow = 16;
  std::once_flag top_init;
  mutable ZeroBuf<uint64_t> top_counts;
  mutable std::mutex cache_mu, loo_mu;
  mutable std::shared_mutex rep_mu, cls_mu;
  mutable PackedRep<IdxT> cached_rep;
  mutable P2BitSet cached_has_p2;
  inline bool has_cached_rep() const { return cached_rep.n == corpus_len && corpus_len > 0 && !flat_nodes.empty(); }
  void clear_cached_rep() const {
    std::unique_lock<std::shared_mutex> lk(rep_mu);
    cached_rep.clear();
    cached_has_p2.clear();
  }

  // ---- [5.1] ByteTable, ActiveStates & ClsIndex ----
  template <class T> struct ByteTable {
    MappedVec<uint8_t> small;
    MappedVec<T> large;
    RankBits escaped;
    inline T operator[](size_t i) const {
      const uint8_t s = small[i];
      return __builtin_expect(s != 255u, 1) ? T(s) : large[escaped.rank(i)];
    }
    void release() { small.release(); large.release(); escaped.release(); }
    void build_index(int nt) { escaped.build(small.size(), [&](size_t i) { return small[i] == 255u; }, nt); }
    void pack(const std::vector<T>& vals, int nt) {
      small.resize(vals.size());
      parallel_for(vals.size(), nt, [&](size_t lo, size_t hi, int) {
        for (size_t i = lo; i < hi; ++i) small.mut(i) = uint8_t(std::min<T>(T(255), vals[i]));
      });
      build_index(nt);
      large.resize(escaped.count());
      parallel_for(escaped.bits.size(), nt, [&](size_t lo, size_t hi, int) {
        for (size_t w = lo; w < hi; ++w) {
          size_t p = escaped.word_pos(w);
          for (uint64_t b = escaped.bits[w]; b; b &= b - 1) large.mut(p++) = vals[(w << 6) + ctz64(b)];
        }
      });
    }
    void append_sections(std::vector<Section>& secs, uint32_t tag_s, uint32_t tag_l) const {
      secs.push_back(as_sec(tag_s, small));
      secs.push_back(as_sec(tag_l, large));
    }
    bool map_sections(const char* base, const SectionEntry* s_s, const SectionEntry* s_l, int nt) {
      if (!s_s || !s_l || !small.map_sec(base, *s_s) || !large.map_sec(base, *s_l)) return false;
      build_index(nt);
      return large.size() == escaped.count();
    }
  };

  struct ClsTotals { IdxT total = 0, support = 0; };
  struct ClsRowCache { double lam = 0.0, lam_inv_m = 0.0, exp_tg_lam = 1.0, disc = 0.5; };
  struct ClsRootMix { double direct = 0.0, keep = 1.0; };
  struct ActiveStates {
    RankBits pages, states;
    void release() { pages.release(); states.release(); }
    inline size_t local(size_t v) const { return (pages.rank(v >> 8) << 8) + (v & 255u); }
    inline bool contains(size_t v) const {
      return !pages.bits.empty() && (v >> 8) < (pages.bits.size() << 6) && pages.test(v >> 8) && states.test(local(v));
    }
    inline size_t rank(size_t v) const { return states.rank(local(v)); }
    void build(const MappedVec<IdxT>& ids, size_t n_st) {
      release();
      if (ids.empty() || !n_st) return;
      pages.bits.assign((n_st + 16383u) >> 14, 0ULL);
      for (size_t i = 0; i < ids.size(); ++i) {
        const size_t v = size_t(ids[i]);
        pages.bits.mut(v >> 14) |= 1ULL << ((v >> 8) & 63u);
      }
      pages.index();
      states.bits.assign(pages.count() * 4u, 0ULL);
      for (size_t i = 0; i < ids.size(); ++i) {
        const size_t lv = local(size_t(ids[i]));
        states.bits.mut(lv >> 6) |= 1ULL << (lv & 63u);
      }
      states.index();
    }
  };

  struct ClsIndex {
    static constexpr unsigned kClsShift = 23u;
    static constexpr uint32_t kTokMask = (1u << kClsShift) - 1u;
    static constexpr IdxT kMulti = IdxT(1) << (sizeof(IdxT) * 8 - 1), kWide = kMulti >> 1;
    struct Range { IdxT begin, end; };
    struct State64 {
      uint64_t mask;
      IdxT first, bias;
    };
    struct State256 {
      uint64_t mask[4];
      IdxT first, bias;
    };
    struct Level64 {
      MappedVec<IdxT> ids;
      MappedVec<State64> states;
      MappedVec<ClsTotals> rows;
      ByteTable<IdxT> slots;
      MappedVec<uint32_t> pool;
      MappedVec<Range> ranges;
      ActiveStates active;
      std::vector<IdxT> root_id;
      std::vector<ClsRowCache> rcache;
      void release() {
        ids.release();
        states.release();
        rows.release();
        slots.release();
        pool.release();
        ranges.release();
        active.release();
        root_id.clear();
        rcache.clear();
      }
      static inline size_t bit_off(uint64_t mask, uint64_t bit) { return size_t(popcnt64(mask & (bit - 1))); }
      inline size_t row_idx(const State64& s, unsigned g) const {
        return size_t(s.first) + bit_off(s.mask, 1ULL << g);
      }
      inline uint32_t count(size_t id, unsigned g, uint64_t edge) const {
        const auto sp = ranges[id];
        if (edge < uint64_t(sp.begin) || edge >= uint64_t(sp.end)) return 0u;
        const IdxT code = slots[size_t(IdxT(states[id].bias + IdxT(edge)))];
        if (!code) return 0u;
        if (!(code & kMulti)) return ((code - 1) & 63u) == g ? uint32_t(1u + ((code - 1) >> 6)) : 0u;
        const uint32_t* blk = pool.data() + size_t(code & (kWide - 1));
        const uint64_t mask = uint64_t(blk[0]) | (uint64_t(blk[1]) << 32), bit = 1ULL << g;
        if (!(mask & bit)) return 0u;
        const size_t j = bit_off(mask, bit);
        return (code & kWide) ? blk[2 + j] : ((blk[2 + (j >> 2)] >> (8u * (j & 3u))) & 255u);
      }
    };
    struct Level256 {
      MappedVec<IdxT> ids;
      MappedVec<State256> states;
      MappedVec<ClsTotals> rows;
      ByteTable<IdxT> slots;
      MappedVec<uint32_t> pool;
      MappedVec<Range> ranges;
      ActiveStates active;
      std::vector<IdxT> root_id;
      std::vector<ClsRowCache> rcache;
      void release() {
        ids.release();
        states.release();
        rows.release();
        slots.release();
        pool.release();
        ranges.release();
        active.release();
        root_id.clear();
        rcache.clear();
      }
      static inline bool mask_has(const State256& s, unsigned g) {
        return ((s.mask[g >> 6] >> (g & 63u)) & 1ULL) != 0ULL;
      }
      static inline size_t mask_off(const State256& s, unsigned g) {
        const unsigned w = g >> 6;
        size_t off = 0;
        for (unsigned j = 0; j < w; ++j) off += size_t(popcnt64(s.mask[j]));
        return off + size_t(popcnt64(s.mask[w] & ((1ULL << (g & 63u)) - 1ULL)));
      }
      inline size_t row_idx(const State256& s, unsigned g) const { return size_t(s.first) + mask_off(s, g); }
      inline uint32_t count(size_t id, unsigned g, uint64_t edge) const {
        const auto sp = ranges[id];
        if (edge < uint64_t(sp.begin) || edge >= uint64_t(sp.end)) return 0u;
        const IdxT code = slots[size_t(IdxT(states[id].bias + IdxT(edge)))];
        if (!code) return 0u;
        if (!(code & kMulti)) return ((code - 1) & 255u) == g ? uint32_t(1u + ((code - 1) >> 8)) : 0u;
        const uint32_t* blk = pool.data() + size_t(code & (kWide - 1));
        const uint32_t n = blk[0];
        const uint8_t* gs = reinterpret_cast<const uint8_t*>(blk + 1);
        uint32_t lo = 0, hi = n;
        while (lo < hi) {
          const uint32_t mid = (lo + hi) >> 1;
          if (gs[mid] < g) lo = mid + 1u;
          else hi = mid;
        }
        if (lo >= n || gs[lo] != g) return 0u;
        const uint32_t* cbase = blk + 1u + ((n + 3u) >> 2);
        return (code & kWide) ? cbase[lo] : ((cbase[lo >> 2] >> (8u * (lo & 3u))) & 255u);
      }
    };
    uint32_t groups_c = 1, groups_f = 1;
    uint8_t coarse_shift = 0;
    bool enabled = false, has_fine = false;
    MappedVec<uint8_t> labels;
    std::array<uint8_t, 256> fine_map{};
    ByteTable<uint32_t> bottom_c, bottom_f;
    std::array<ClsTotals, 64> roots_c{};
    std::vector<ClsTotals> roots_f;
    std::vector<ClsRootMix> root_lut_c, root_lut_f;
    std::array<ClsRowCache, 64> root_rc_c{};
    std::vector<ClsRowCache> root_rc_f;
    Level64 lv64;
    Level256 lv256;
    void release() {
      groups_c = groups_f = 1;
      coarse_shift = 0;
      enabled = has_fine = false;
      labels.release();
      fine_map.fill(0);
      bottom_c.release();
      bottom_f.release();
      roots_c.fill({});
      roots_f.clear();
      root_lut_c.clear();
      root_lut_f.clear();
      root_rc_c.fill({});
      root_rc_f.clear();
      lv64.release();
      lv256.release();
    }
    bool summarize_bottom(uint32_t vocab, int nt) {
      if (has_fine) roots_f.resize(groups_f);
      const size_t rows = groups_c + (has_fine ? groups_f : 0u);
      std::atomic<bool> ok{true};
      parallel_for(rows, nt, [&](size_t lo, size_t hi, int) {
        for (size_t i = lo; i < hi; ++i) {
          const bool fine = i >= groups_c;
          const auto& table = fine ? bottom_f : bottom_c;
          const size_t g = fine ? i - groups_c : i, start = g * vocab;
          const uint8_t* row = table.small.data() + start;
          uint64_t total = 0, support = 0;
          for (uint32_t y = 0; y < vocab; ++y) {
            total += row[y];
            support += row[y] != 0;
          }
          const size_t end = start + vocab == table.small.size() ? table.large.size() : table.escaped.rank(start + vocab);
          for (size_t j = table.escaped.rank(start); j < end; ++j) {
            const uint32_t count = table.large[j];
            total = total - 255u + count;
            support -= count == 0;
          }
          if (total > std::numeric_limits<IdxT>::max()) ok.store(false, std::memory_order_relaxed);
          (fine ? roots_f[g] : roots_c[g]) = {IdxT(total), IdxT(support)};
        }
      });
      return ok.load(std::memory_order_relaxed);
    }

    void prepare_caches(const CompactModel& m, const cls_mle::Cfg& cfg, int nt) {
      if (!enabled) return;
      auto mk_rc = [](const cls_mle::Regime& r, uint64_t Z, uint64_t U) -> ClsRowCache {
        if (Z <= U) return {0.0, 0.0, 1.0, r.d};
        const double lam = cls_mle::row_lambda(r, Z, U);
        const double M = double(Z) - r.d * double(U);
        return {lam, lam / M, r.tau == 0.0 ? 1.0 : std::exp(r.tau * lam), r.d};
      };
      auto prepare_root = [&](auto& roots, auto& cache, auto& lut, uint32_t groups, uint32_t width, const cls_mle::Regime& reg) {
        lut.resize(size_t(groups) * width);
        for (uint32_t g = 0; g < groups; ++g) {
          const auto rc = mk_rc(reg, roots[g].total, roots[g].support);
          cache[g] = rc;
          for (uint32_t c = 0; c < width; ++c) {
            const double d = c && rc.lam > 0.0 ? std::max(double(c) - rc.disc, 0.0) * rc.lam_inv_m : 0.0;
            lut[size_t(g) * width + c] = {d, 1.0 - rc.lam};
          }
        }
      };
      auto prepare_rows = [&](auto& lv) {
        lv.rcache.resize(lv.rows.size());
        parallel_for(lv.ids.size(), nt, [&](size_t lo, size_t hi, int) {
          for (size_t j = lo; j < hi; ++j) {
            const auto& s = lv.states[j];
            size_t nr, reg;
            if constexpr (std::is_same_v<std::decay_t<decltype(lv)>, Level64>) {
              nr = popcnt64(s.mask);
              reg = m.flat_len(size_t(lv.ids[j])) == 1 ? 1 : 2;
            } else {
              nr = popcnt64(s.mask[0]) + popcnt64(s.mask[1]) + popcnt64(s.mask[2]) + popcnt64(s.mask[3]);
              reg = 4;
            }
            for (size_t t = s.first, end = t + nr; t < end; ++t) {
              const auto& rw = lv.rows[t];
              lv.rcache[t] = mk_rc(cfg.reg[reg], rw.total, rw.support);
            }
          }
        });
      };
      prepare_root(roots_c, root_rc_c, root_lut_c, groups_c, 256u, cfg.reg[0]);
      prepare_rows(lv64);
      if (has_fine) {
        root_rc_f.resize(groups_f);
        prepare_root(roots_f, root_rc_f, root_lut_f, groups_f, 64u, cfg.reg[3]);
        prepare_rows(lv256);
      }
    }
    void build_directory(const CompactModel& m) {
      auto build = [&](auto& lv) {
        lv.ranges.resize(lv.ids.size());
        for (size_t j = 0; j < lv.ids.size(); ++j) {
          uint64_t eb = 0, ee = 0;
          m.node_non_sep_range(size_t(lv.ids[j]), eb, ee);
          lv.ranges.mut(j) = {IdxT(eb), IdxT(ee)};
        }
        lv.active.build(lv.ids, m.n_states);
        lv.root_id.assign(m.V, IdxT(-1));
        for (uint32_t w = 0; w < m.V; ++w) {
          const IdxT v = m.root_trans[w];
          if (v && size_t(v) < m.n_states && lv.active.contains(size_t(v))) lv.root_id[w] = IdxT(lv.active.rank(size_t(v)));
        }
      };
      build(lv64);
      if (has_fine) build(lv256);
    }
  } classes;

  // ---- [5.2] Unified EdgeAccel (Hot1 Table, Bitset, Reverse Filter & Bucket Index) ----
  struct EdgeAccel {
    static constexpr uint32_t kTabRowsMax = 1024u, kTabMax = 2048u, kBitRows = 8192u, kBitCols = 4096u, kBktMinDeg = 24u;
    bool active = false, has_bkt = false, pack28 = false;
    uint32_t tab_cols = 0, tab_shift = 0, tab_rows = 0, bit_cols = 0, bit_words_shift = 0, map_mask = 0, map_rshift = 0, bkt_mask = 0, bkt_rshift = 0;
    struct MapSlot {
      IdxT v;
      uint32_t row_id, bkt_meta;
    };
    struct BktSlot {
      IdxT v;
      uint32_t meta;
    };
    struct Root1Meta {
      uint32_t eoff = UINT32_MAX;
      uint16_t len = 0;
    };
    std::vector<uint16_t> tok_rank, tok_cdf, root_row_id;
    std::vector<uint32_t> root_bkt_meta;
    std::vector<MapSlot> hot1_map;
    BigVec<uint64_t> hot1_tab, hot1_bits;
    BigVec<BktSlot> bkt_map;
    BigVec<uint16_t> bkt_off;
    std::vector<Root1Meta> r1_meta;
    std::vector<int16_t> rev_slot;
    BigVec<uint64_t> bs_rev;
    size_t r1_Kr = 0, r1_bs_words = 0;
    void release_hot1() {
      tab_rows = tab_cols = bit_cols = 0;
      BigVec<uint64_t>().swap(hot1_tab);
      BigVec<uint64_t>().swap(hot1_bits);
    }
    void clear() { *this = EdgeAccel{}; }
  };

  mutable EdgeAccel ea;
  void clear_edge_accel() const { ea.clear(); }

  template <typename SlotT> static inline SlotT* probe_v(SlotT* tab, uint32_t mask, uint32_t rshift, IdxT v) {
    size_t s = (uint32_t(v) * 2654435761u) >> rshift;
    while (tab[s].v && tab[s].v != v) s = (s + 1) & mask;
    return tab + s;
  }

  template <typename VecT> static inline void alloc_hash_tab(VecT& tab, size_t n, uint32_t& mask, uint32_t& rshift) {
    uint32_t mbits = 4;
    while ((1ULL << mbits) < n * 2ULL) ++mbits;
    const size_t mcap = size_t(1) << mbits;
    mask = uint32_t(mcap - 1);
    rshift = 32u - mbits;
    tab.assign(mcap, typename VecT::value_type{});
  }

  template <typename Fn> [[gnu::always_inline]] inline void for_flat_edges(uint64_t lo, uint64_t hi, Fn&& cb) const {
    if (__builtin_expect(edges.mode == EdgeMode::Pack20_28, 1)) {
      const uint8_t* ep = edges.e6.data() + 6 * lo;
      for (uint64_t e = lo; e < hi; ++e, ep += 6) {
        const uint64_t raw = load_u64_unaligned(ep);
        cb(e, uint32_t((raw << 16) >> 44), static_cast<IdxT>(raw & 0x0FFFFFFFULL));
      }
      return;
    }
    if (edges.mode == EdgeMode::Pack10_30) {
      const uint8_t* ep = edges.e6.data() + 5 * lo;
      for (uint64_t e = lo; e < hi; ++e, ep += 5) {
        const uint64_t raw = load_u64_unaligned(ep);
        cb(e, tok_of_u40(raw), dst_of_u40<IdxT>(raw));
      }
      return;
    }
    for (uint64_t e = lo; e < hi; ++e) cb(e, edges.tok_at(size_t(e)), edges.dst_at(size_t(e)));
  }

  [[gnu::noinline]] void build_edge_accel(int nt) const {
    ea.clear();
    if (n_states <= 2 || V == 0 || edges.size() == 0) return;
    const FlatNode<IdxT>* fn = flat_nodes.data();
    const bool p28 = (edges.mode == EdgeMode::Pack20_28);
    const uint8_t* p6 = (edges.mode != EdgeMode::Raw8) ? edges.e6.data() : nullptr;
    ea.tok_cdf.assign(size_t(V) + 1, 65535u);
    {
      const size_t n_samp = (edges.size() + 15) >> 4;
      const int snt = worker_count(n_samp / 4096 + 1, nt);
      std::vector<std::vector<uint32_t>> scnt(size_t(snt), std::vector<uint32_t>(size_t(V) + 1, 0));
      parallel_for(n_samp, snt, [&](size_t lo, size_t hi, int tid) {
        uint32_t* c = scnt[size_t(tid)].data();
        for (size_t i = lo; i < hi; ++i) {
          const uint32_t t = p28 ? uint32_t((load_u64_unaligned(p6 + 6 * (i << 4)) << 16) >> 44) : edges.tok_at(i << 4);
          if (t <= V) ++c[t];
        }
      });
      std::vector<uint64_t> tot_c(size_t(V) + 1, 1ULL);
      uint64_t sum_w = 0, acc = 0;
      for (uint32_t t = 0; t <= V; ++t) {
        for (int k = 0; k < snt; ++k) tot_c[t] += scnt[size_t(k)][t];
        sum_w += tot_c[t];
      }
      const uint64_t den = std::max<uint64_t>(1ULL, sum_w - tot_c[V]);
      for (uint32_t t = 0; t < V; ++t) {
        ea.tok_cdf[t] = static_cast<uint16_t>(std::min<uint64_t>(65535ULL, (acc * 65535ULL) / den));
        acc += tot_c[t];
      }
    }
    ea.root_row_id.assign(size_t(V) + 1, UINT16_MAX);
    ea.root_bkt_meta.assign(size_t(V) + 1, 0u);
    if (edges.size() < UINT32_MAX && leaf_base + corpus_len < UINT32_MAX) {
      std::vector<std::pair<uint64_t, uint32_t>> by_occ;
      by_occ.reserve(V);
      for (uint32_t t = 0; t < V; ++t) if (const IdxT rt = root_trans[t]) by_occ.emplace_back(uint64_t(occ_any(rt)), t);
      if (!by_occ.empty()) {
        const uint32_t max_r = std::min<uint32_t>(EdgeAccel::kBitRows, uint32_t(by_occ.size()));
        auto cmp_desc = [](const auto& a, const auto& b) { return a.first > b.first; };
        if (by_occ.size() > max_r) std::nth_element(by_occ.begin(), by_occ.begin() + max_r, by_occ.end(), cmp_desc);
        std::sort(by_occ.begin(), by_occ.begin() + max_r, cmp_desc);
        const uint32_t bcols = std::min<uint32_t>(EdgeAccel::kBitCols, max_r), tcols = std::min<uint32_t>(EdgeAccel::kTabMax, bcols);
        uint32_t tshift = 0, bwshift = 0;
        while ((1u << tshift) < tcols) ++tshift;
        while ((1u << bwshift) < ((bcols + 63u) >> 6)) ++bwshift;
        ea.tok_rank.assign(size_t(V) + 1, UINT16_MAX);
        for (uint32_t r = 0; r < bcols; ++r) ea.tok_rank[by_occ[r].second] = uint16_t(r);
        ea.tab_cols = tcols;
        ea.tab_shift = tshift;
        ea.bit_cols = bcols;
        ea.bit_words_shift = bwshift;
        std::vector<IdxT> rows;
        rows.reserve(max_r);
        uint32_t n_tab_rows = 0;
        for (uint32_t r = 0; r < max_r; ++r) {
          const uint32_t tok = by_occ[r].second;
          const IdxT v = root_trans[tok];
          if (v && size_t(v) < n_hot && flat_len(size_t(v)) == 1 && !flat_is_inl(fn[size_t(v)]) && deg_non_sep(v) >= 8u) {
            n_tab_rows += (r < EdgeAccel::kTabRowsMax);
            ea.root_row_id[tok] = uint16_t(rows.size());
            rows.push_back(v);
          }
        }
        if (!rows.empty()) {
          ea.tab_rows = n_tab_rows;
          alloc_hash_tab(ea.hot1_map, rows.size(), ea.map_mask, ea.map_rshift);
          for (size_t i = 0; i < rows.size(); ++i) *probe_v(ea.hot1_map.data(), ea.map_mask, ea.map_rshift, rows[i]) = {rows[i], uint32_t(i), 0u};
          ea.hot1_tab.assign(size_t(n_tab_rows) << tshift, 0ULL);
          ea.hot1_bits.assign(rows.size() << bwshift, 0ULL);
          const bool use_p28_tab = (edges.size() < (1ULL << 28)) && (leaf_base + corpus_len < (1ULL << 28));
          ea.pack28 = use_p28_tab;
          uint64_t* htab = ea.hot1_tab.data();
          uint64_t* hbits = ea.hot1_bits.data();
          const uint16_t* trk = ea.tok_rank.data();
          parallel_for(rows.size(), nt, [&](size_t lo, size_t hi, int) {
            for (size_t i = lo; i < hi; ++i) {
              const IdxT v = rows[i];
              uint64_t* brow = hbits + (i << bwshift);
              uint64_t* trow = (i < n_tab_rows) ? (htab + (i << tshift)) : nullptr;
              for_flat_edges(uint64_t(fn[size_t(v)].edge_begin), uint64_t(fn[size_t(v) + 1].edge_begin), [&](uint64_t e, uint32_t tok, IdxT dst_id) {
                const uint16_t rw = trk[tok];
                if (rw >= bcols) return;
                brow[rw >> 6] |= 1ULL << (rw & 63u);
                if (!trow || rw >= tcols) return;
                const uint64_t dst = uint64_t(dst_id);
                if (!use_p28_tab) { trow[rw] = (e << 32) | dst; return; }
                uint64_t cs8 = 255ULL;
                if (dst < n_states) {
                  const uint32_t cs = (flat_len(size_t(dst)) == 2) ? node_cstar(size_t(dst)) : 1u;
                  cs8 = std::min<uint64_t>(cs, 255ULL);
                }
                trow[rw] = (cs8 << 56) | (e << 28) | dst;
              });
            }
          });
          ea.active = true;
        }
      }
    }
    auto pick_bbits = [](uint32_t deg) -> uint32_t {
      const uint32_t lg = 31u - uint32_t(__builtin_clz(deg));
      return std::clamp(lg >= 2u ? lg - 2u : 2u, 2u, 12u);
    };
    const size_t n_scan = n_hot;
    if (n_scan <= 1) return;
    const int pnt = worker_count(n_scan, nt);
    const size_t E_tot = size_t(fn[n_scan].edge_begin);
    std::vector<size_t> b_split(size_t(pnt) + 1, n_scan);
    b_split[0] = 1;
    for (int t = 1; t < pnt; ++t) {
      const uint64_t tgt = (uint64_t(E_tot) * uint64_t(t)) / uint64_t(pnt);
      size_t lo = 1, hi = n_scan;
      while (lo < hi) {
        const size_t mid = lo + ((hi - lo) >> 1);
        if (uint64_t(fn[mid].edge_begin) < tgt) lo = mid + 1;
        else hi = mid;
      }
      b_split[size_t(t)] = std::max(b_split[size_t(t - 1)], lo);
    }
    std::vector<std::vector<IdxT>> t_nodes(static_cast<size_t>(pnt));
    std::vector<size_t> t_offs(static_cast<size_t>(pnt) + 1, 0);
    parallel_for(size_t(pnt), pnt, [&](size_t t0, size_t t1, int) {
      for (size_t tid = t0; tid < t1; ++tid) {
        auto& vec = t_nodes[tid];
        size_t oc = 0;
        for (size_t v = b_split[tid], hi = b_split[tid + 1]; v < hi; ++v) {
          if (flat_is_inl(fn[v])) continue;
          const uint64_t deg = uint64_t(fn[v + 1].edge_begin) - uint64_t(fn[v].edge_begin);
          if (deg >= EdgeAccel::kBktMinDeg && deg <= 65535ULL) {
            vec.push_back(static_cast<IdxT>(v));
            oc += (size_t(1) << pick_bbits(uint32_t(deg))) + 1u;
          }
        }
        t_offs[tid + 1] = oc;
      }
    });
    size_t n_high = 0;
    for (int t = 0; t < pnt; ++t) {
      n_high += t_nodes[size_t(t)].size();
      t_offs[size_t(t) + 1] += t_offs[size_t(t)];
    }
    if (n_high == 0 || t_offs[size_t(pnt)] >= (1ULL << 28)) return;
    ea.bkt_off.resize(t_offs[size_t(pnt)]);
    std::vector<std::vector<uint32_t>> t_meta(static_cast<size_t>(pnt));
    const uint16_t* cdf = ea.tok_cdf.data();
    uint16_t* bop = ea.bkt_off.data();
    parallel_for(size_t(pnt), pnt, [&](size_t t0, size_t t1, int) {
      for (size_t tid = t0; tid < t1; ++tid) {
        const auto& vec = t_nodes[tid];
        auto& mv = t_meta[tid];
        mv.resize(vec.size());
        size_t cur = t_offs[tid];
        for (size_t i = 0; i < vec.size(); ++i) {
          const IdxT v = vec[i];
          const uint64_t lo = uint64_t(fn[size_t(v)].edge_begin), hi = uint64_t(fn[size_t(v) + 1].edge_begin);
          const uint32_t deg = uint32_t(hi - lo), b_bits = pick_bbits(deg), B = 1u << b_bits, sh = 16u - b_bits;
          mv[i] = (uint32_t(cur) << 4) | b_bits;
          uint16_t* ob = bop + cur;
          uint32_t cur_b = 0;
          for_flat_edges(lo, hi, [&](uint64_t e, uint32_t tok, IdxT) {
            const uint32_t bj = uint32_t(cdf[tok]) >> sh, j = uint32_t(e - lo);
            while (cur_b <= bj) ob[cur_b++] = uint16_t(j);
          });
          while (cur_b <= B) ob[cur_b++] = uint16_t(deg);
          cur += size_t(B) + 1u;
        }
      }
    });
    size_t n_rem = ea.active ? 0 : n_high;
    if (ea.active) for (int tid = 0; tid < pnt; ++tid) for (size_t i = 0; i < t_nodes[size_t(tid)].size(); ++i) {
      const IdxT v = t_nodes[size_t(tid)][i];
      if (flat_len(size_t(v)) == 1) {
        if (auto* sl = probe_v(ea.hot1_map.data(), ea.map_mask, ea.map_rshift, v); sl->v == v) {
          sl->bkt_meta = t_meta[size_t(tid)][i];
          t_meta[size_t(tid)][i] = 0u;
          continue;
        }
      }
      ++n_rem;
    }
    if (n_rem > 0) {
      alloc_hash_tab(ea.bkt_map, n_rem, ea.bkt_mask, ea.bkt_rshift);
      for (int tid = 0; tid < pnt; ++tid)
        for (size_t i = 0; i < t_nodes[size_t(tid)].size(); ++i)
          if (const uint32_t m = t_meta[size_t(tid)][i]) *probe_v(ea.bkt_map.data(), ea.bkt_mask, ea.bkt_rshift, t_nodes[size_t(tid)][i]) = {t_nodes[size_t(tid)][i], m};
    }
    for (uint32_t u = 0; u < V; ++u) {
      const IdxT v = root_trans[u];
      if (!v || size_t(v) >= n_hot || flat_is_inl(fn[size_t(v)])) continue;
      const uint64_t deg = uint64_t(fn[size_t(v) + 1].edge_begin) - uint64_t(fn[size_t(v)].edge_begin);
      if (deg < EdgeAccel::kBktMinDeg || deg > 65535ULL) continue;
      if (ea.active && ea.root_row_id[u] != UINT16_MAX) {
        if (const auto* sl = probe_v(ea.hot1_map.data(), ea.map_mask, ea.map_rshift, v); sl->v == v) ea.root_bkt_meta[u] = sl->bkt_meta;
      } else if (!ea.bkt_map.empty()) {
        if (const auto* sl = probe_v(ea.bkt_map.data(), ea.bkt_mask, ea.bkt_rshift, v); sl->v == v) ea.root_bkt_meta[u] = sl->meta;
      }
    }
    ea.has_bkt = true;
  }

  [[gnu::noinline]] void build_edge_accel_root1(const uint32_t* const* pieces, const IdxT* cand_root, size_t n_cands, int nt,
                              size_t max_rev_bytes = 9u << 20, bool skip_rev = false) const {
    std::vector<typename EdgeAccel::Root1Meta>().swap(ea.r1_meta);
    std::vector<int16_t>().swap(ea.rev_slot);
    BigVec<uint64_t>().swap(ea.bs_rev);
    ea.r1_Kr = ea.r1_bs_words = 0;
    if (!V) return;
    const size_t bsw = ea.r1_bs_words = (size_t(V) + 63u) >> 6;
    ea.r1_meta.assign(V, {});
    ea.rev_slot.assign(V, int16_t(-1));
    std::vector<uint64_t> rev_w(skip_rev ? 0 : V, 0ULL);
    parallel_for(size_t(V), nt, [&](size_t u_lo, size_t u_hi, int) {
      for (size_t u = u_lo; u < u_hi; ++u) {
        const IdxT r = root_trans[u];
        if (!r || size_t(r) >= n_states) continue;
        if (!skip_rev) rev_w[u] = uint64_t(node_occ(size_t(r))) >> 2;
        if (!node_is_inline(size_t(r))) {
          uint64_t eb = 0, ee = 0;
          node_non_sep_range(size_t(r), eb, ee);
          if (eb < UINT32_MAX && ee > eb && ee - eb <= 65535u) ea.r1_meta[u] = {uint32_t(eb), uint16_t(ee - eb)};
        }
      }
    });
    if (skip_rev) return;
    for (size_t c = 0; c < n_cands; ++c)
      if (const IdxT rw = cand_root[c]) rev_w[pieces[c][0]] += uint64_t(occ_any(rw));
    std::vector<uint32_t> elig;
    elig.reserve(V);
    for (uint32_t y = 0; y < V; ++y) if (rev_w[y]) elig.push_back(y);
    ea.r1_Kr = std::min(elig.size(), std::min<size_t>(1024u, max_rev_bytes / std::max<size_t>(1u, bsw * 8u)));
    if (!ea.r1_Kr) return;
    std::partial_sort(elig.begin(), elig.begin() + ptrdiff_t(ea.r1_Kr), elig.end(), [&](uint32_t a, uint32_t b) { return rev_w[a] > rev_w[b]; });
    for (size_t s = 0; s < ea.r1_Kr; ++s) ea.rev_slot[elig[s]] = int16_t(s);
    ea.bs_rev.assign(ea.r1_Kr * bsw, 0ULL);
    const int16_t* rslot = ea.rev_slot.data();
    uint64_t* bsr = ea.bs_rev.data();
    parallel_dynamic(bsw, 8, nt, [&](size_t w_lo, size_t w_hi) {
      for (size_t uw = w_lo; uw < w_hi; ++uw)
        for (uint32_t u = uint32_t(uw << 6), u_end = std::min(V, u + 64u); u < u_end; ++u) {
          const IdxT r = root_trans[u];
          if (!r) continue;
          const uint64_t ubit = 1ULL << (u & 63u);
          auto mark = [&](size_t p) {
            if (p < corpus_len) if (const uint32_t t = corpus_at(p); t < V && rslot[t] >= 0) bsr[size_t(rslot[t]) * bsw + uw] |= ubit;
          };
          if (size_t(r) < n_states) for_non_sep_edges(r, [&](uint32_t tok, IdxT) { if (rslot[tok] >= 0) bsr[size_t(rslot[tok]) * bsw + uw] |= ubit; });
          else if (size_t(r) < leaf_base) {
            const auto& pr = p2_of(r);
            mark(size_t(pr.p0) + 1);
            mark(size_t(pr.p1) + 1);
          }
          else mark(leaf_pos_of(r) + 1);
        }
    });
  }

  inline const uint64_t* ea_rev_bits_for(uint32_t y) const {
    const int16_t rs = (y < V && !ea.rev_slot.empty()) ? ea.rev_slot[y] : int16_t(-1);
    return rs >= 0 ? (ea.bs_rev.data() + size_t(rs) * ea.r1_bs_words) : nullptr;
  }

  inline void ea_prefetch_r1(uint32_t u, uint32_t y) const {
    if (u >= V || y >= V) return;
    if (__builtin_expect(ea.active, 1)) { prefetch_tok1(u, y); return; }
    if (const int16_t rs = ea.rev_slot[y]; rs >= 0) __builtin_prefetch(ea.bs_rev.data() + size_t(rs) * ea.r1_bs_words + (u >> 6), 0, 1);
    if (const auto& mt = ea.r1_meta[u]; mt.len) {
      const uint64_t mid = uint64_t(mt.eoff) + (uint64_t(mt.len) >> 1);
      if (edges.mode == EdgeMode::Raw8) __builtin_prefetch(edges.e8.data() + mid, 0, 1);
      else __builtin_prefetch(edges.e6.data() + edge_byte_width(edges.mode) * mid, 0, 1);
    }
  }

  inline uint64_t ea_slot_r1(uint32_t u, IdxT v_u, uint32_t y, IdxT* out_dst = nullptr, uint32_t* out_cs1 = nullptr) const {
    if (out_cs1) *out_cs1 = 255u;
    if (u >= V || y >= V) return find_edge_packed(v_u, y, out_dst);
    if (__builtin_expect(ea.active, 1)) if (const uint16_t rid = ea.root_row_id[u]; rid != UINT16_MAX) if (const uint16_t rw = ea.tok_rank[y]; rw < ea.bit_cols) {
      if (rid < ea.tab_rows && rw < ea.tab_cols) {
        const uint64_t pk = ea.hot1_tab[(size_t(rid) << ea.tab_shift) + rw];
        if (!pk) return UINT64_MAX;
        if (out_dst) *out_dst = unpack_ht_dst(pk);
        if (out_cs1) *out_cs1 = unpack_ht_cs1(pk);
        return unpack_ht_slot(pk);
      }
      if (!((ea.hot1_bits[(size_t(rid) << ea.bit_words_shift) + (rw >> 6)] >> (rw & 63u)) & 1ULL)) return UINT64_MAX;
    }
    if (const int16_t rs = ea.rev_slot[y]; rs >= 0 && !((ea.bs_rev[size_t(rs) * ea.r1_bs_words + (u >> 6)] >> (u & 63)) & 1ULL)) return UINT64_MAX;
    if (__builtin_expect(ea.active, 1)) if (const uint32_t bm = ea.root_bkt_meta[u]) return edge_search_bkt(uint64_t(flat_nodes[size_t(v_u)].edge_begin), bm, y, out_dst);
    if (const auto& mt = ea.r1_meta[u]; mt.len) return find_flat_range(uint64_t(mt.eoff), uint64_t(mt.eoff) + mt.len, y, out_dst);
    return find_edge_packed(v_u, y, out_dst);
  }

  inline IdxT ea_trans_r1(uint32_t u, IdxT v_u, uint32_t y) const {
    IdxT dst = 0;
    return ea_slot_r1(u, v_u, y, &dst) == UINT64_MAX ? IdxT(0) : dst;
  }

  inline IdxT ea_trans_r1_cs1(uint32_t u, IdxT v_u, uint32_t y, uint32_t& out_cs1) const {
    IdxT dst = 0;
    return ea_slot_r1(u, v_u, y, &dst, &out_cs1) == UINT64_MAX ? IdxT(0) : dst;
  }

  inline uint64_t find_flat_range(uint64_t lo, uint64_t hi, uint32_t w, IdxT* out_dst = nullptr) const {
    if (__builtin_expect(edges.mode == EdgeMode::Pack20_28, 1)) return EdgeStore<IdxT>::template find_u48<28>(edges.e6.data(), lo, hi, w, out_dst);
    if (edges.mode == EdgeMode::Pack10_30) return EdgeStore<IdxT>::template find_impl<EdgeMode::Pack10_30, true>(edges.e6.data(), nullptr, lo, hi, w, out_dst);
    return edges.find_range(lo, hi, w, out_dst);
  }

  inline uint64_t edge_search_bkt(uint64_t orig_lo, uint32_t meta, uint32_t w, IdxT* out_dst = nullptr) const {
    const uint16_t* bp = ea.bkt_off.data() + (meta >> 4) + (uint32_t(ea.tok_cdf[w]) >> (16u - (meta & 15u)));
    const uint64_t lo = orig_lo + uint64_t(bp[0]), hi = orig_lo + uint64_t(bp[1]);
    return lo >= hi ? UINT64_MAX : find_flat_range(lo, hi, w, out_dst);
  }

  inline uint32_t lookup_bkt_meta(IdxT v) const {
    if (!ea.has_bkt || ea.bkt_map.empty()) return 0u;
    const auto* sl = probe_v(ea.bkt_map.data(), ea.bkt_mask, ea.bkt_rshift, v);
    return sl->v == v ? sl->meta : 0u;
  }

  inline int hot1_query(IdxT v, uint32_t w, uint64_t& packed, uint32_t& out_bkt_meta) const {
    out_bkt_meta = 0u;
    const auto* sl = probe_v(ea.hot1_map.data(), ea.map_mask, ea.map_rshift, v);
    if (sl->v != v) return 0;
    const uint32_t rid = sl->row_id;
    out_bkt_meta = sl->bkt_meta;
    const uint16_t rw = ea.tok_rank[w];
    if (rw < ea.bit_cols) {
      if (rid < ea.tab_rows && rw < ea.tab_cols) {
        packed = ea.hot1_tab[(size_t(rid) << ea.tab_shift) + rw];
        return packed ? 2 : 1;
      }
      if (!((ea.hot1_bits[(size_t(rid) << ea.bit_words_shift) + (rw >> 6)] >> (rw & 63u)) & 1ULL)) return 1;
    }
    return 0;
  }

  inline uint64_t unpack_ht_slot(uint64_t pk) const { return ea.pack28 ? ((pk >> 28) & 0x0FFFFFFFULL) : (pk >> 32); }
  inline IdxT unpack_ht_dst(uint64_t pk) const {
    return static_cast<IdxT>(ea.pack28 ? (pk & 0x0FFFFFFFULL) : (pk & 0xFFFFFFFFULL));
  }

  inline uint32_t unpack_ht_cs1(uint64_t pk) const { return ea.pack28 ? uint32_t(pk >> 56) : 255u; }
  inline void prefetch_tok1(uint32_t u, uint32_t w) const {
    if (!ea.active || u >= V || w > V) return;
    if (const uint16_t rid = ea.root_row_id[u]; rid != UINT16_MAX) {
      if (const uint16_t rw = ea.tok_rank[w]; rw < ea.bit_cols) {
        __builtin_prefetch((rid < ea.tab_rows && rw < ea.tab_cols) ? &ea.hot1_tab[(size_t(rid) << ea.tab_shift) + rw]
                                                                   : &ea.hot1_bits[(size_t(rid) << ea.bit_words_shift) + (rw >> 6)], 0, 1);
        return;
      }
    }
    if (const uint32_t bm = ea.root_bkt_meta[u]) __builtin_prefetch(ea.bkt_off.data() + (bm >> 4) + (uint32_t(ea.tok_cdf[w]) >> (16u - (bm & 15u))), 0, 1);
  }

  inline uint64_t edge_slot_out_flat(IdxT v, uint32_t w, IdxT* out_dst = nullptr) const {
    if constexpr (kIsFlat24) {
      if (size_t(v) >= n_hot) {
        const auto& cn = cold_nodes[size_t(v) - n_hot];
        const uint64_t lo = uint64_t(cn.w0), hi = lo + ((cn.w1 >> 11) & 0xFu);
        return lo >= hi ? UINT64_MAX : find_flat_range(lo, hi, w, out_dst);
      }
    }
    const auto* fn = flat_nodes.data();
    const uint64_t lo = uint64_t(fn[size_t(v)].edge_begin), hi = uint64_t(fn[size_t(v) + 1].edge_begin);
    if (lo >= hi) return UINT64_MAX;
    if (ea.active) {
      bool is_len1;
      if constexpr (kIsFlat24) is_len1 = (fn[size_t(v)].len16 == 1u);
      else is_len1 = (fn[size_t(v)].len == 1);
      if (is_len1) {
        uint64_t pk = 0;
        uint32_t bmeta = 0;
        if (const int st = hot1_query(v, w, pk, bmeta)) {
          if (st == 1) return UINT64_MAX;
          if (out_dst) *out_dst = unpack_ht_dst(pk);
          return unpack_ht_slot(pk);
        }
        if (bmeta) return edge_search_bkt(lo, bmeta, w, out_dst);
      }
    }
    if (ea.has_bkt && (hi - lo) >= EdgeAccel::kBktMinDeg)
      if (const uint32_t bmeta = lookup_bkt_meta(v)) return edge_search_bkt(lo, bmeta, w, out_dst);
    return find_flat_range(lo, hi, w, out_dst);
  }

  inline uint32_t corpus_at(size_t pos) const { return corpus.at(pos); }
  inline bool slice_equals(size_t beg, const uint32_t* doc, uint32_t L) const {
    return corpus.equals_u32(beg, doc, L);
  }

  inline const uint32_t* doc_view(size_t beg, size_t end, std::vector<uint32_t>& buf) const {
    const size_t L = end - beg;
    buf.resize(L);
    corpus.copy_to_u32(beg, L, buf.data());
    if (mmap_file.addr && std::any_of(buf.begin(), buf.end(), [&](uint32_t w) { return w >= V; }))
      throw std::invalid_argument("token exceeds vocabulary");
    return buf.data();
  }

  // ---- [5.3] Node/Edge Accessors (FlatNode24, ColdNode12, Pair2, Leaf) ----
  [[gnu::always_inline]] static inline uint32_t flat_has_sep(const FlatNode<IdxT>& fv) {
    if constexpr (kIsFlat24) return fv.occ_flags >> 31;
    else return fv.cstar >> 31;
  }

  [[gnu::always_inline]] static inline uint32_t flat_is_inl(const FlatNode<IdxT>& fv) {
    if constexpr (kIsFlat24) return (fv.occ_flags >> 30) & 1u;
    else return (fv.cstar >> 30) & 1u;
  }

  [[gnu::always_inline]] static inline uint32_t cold_is_inl(const ColdNode12& cn) { return cn.w1 >> 31; }
  [[gnu::always_inline]] static inline uint32_t cold_len(const ColdNode12& cn) {
    return ((cn.w1 >> 24) & 0x7Fu) + 1u;
  }

  [[gnu::always_inline]] static inline uint32_t cold_occ(const ColdNode12& cn) { return (cn.w1 >> 20) & 0xFu; }
  [[gnu::always_inline]] static inline uint32_t cold_cstar(const ColdNode12& cn) { return (cn.w1 >> 16) & 0xFu; }
  [[gnu::always_inline]] static inline uint32_t cold_has_sep(const ColdNode12& cn) { return (cn.w1 >> 15) & 1u; }
  [[gnu::always_inline]] static inline uint32_t cold_edge_cnt(const ColdNode12& cn) { return (cn.w1 >> 11) & 0xFu; }
  [[gnu::always_inline]] static inline uint32_t cold_tot_cs(const ColdNode12& cn) {
    return cold_is_inl(cn) ? cold_cstar(cn) : ((cn.w1 >> 7) & 0xFu);
  }

  inline uint32_t inline_tok(const FlatNode<IdxT>& fv) const {
    if constexpr (kIsFlat24) return tok_of_packed_raw(edges.mode, load_u64_unaligned(fv.inl.edge6));
    else return EP::tok_of(fv.inline_td);
  }

  inline IdxT inline_dst(const FlatNode<IdxT>& fv) const {
    if constexpr (kIsFlat24) return dst_of_packed_raw<IdxT>(edges.mode, load_u64_unaligned(fv.inl.edge6));
    else return EP::dst_of(fv.inline_td);
  }

  [[gnu::always_inline]] inline uint32_t cold_inline_tok(const ColdNode12& cn) const {
    return tok_of_packed_raw(edges.mode, uint64_t(cn.w0) | (uint64_t(cn.w1) << 32));
  }

  [[gnu::always_inline]] inline IdxT cold_inline_dst(const ColdNode12& cn) const {
    return dst_of_packed_raw<IdxT>(edges.mode, uint64_t(cn.w0) | (uint64_t(cn.w1) << 32));
  }

  template <EdgeSpec ES> [[gnu::always_inline]] inline IdxT cold_inline_trans(const ColdNode12& cn, uint32_t w) const {
    const uint64_t raw = uint64_t(cn.w0) | (uint64_t(cn.w1) << 32);
    if constexpr (ES == EdgeSpec::Pack20_28) return ((raw << 16) >> 44) == w ? static_cast<IdxT>(raw & 0x0FFFFFFFULL) : IdxT(0);
    else if constexpr (ES == EdgeSpec::Pack10_30) return tok_of_u40(raw) == w ? dst_of_u40<IdxT>(raw) : IdxT(0);
    else return tok_of_packed_raw(edges.mode, raw) == w ? dst_of_packed_raw<IdxT>(edges.mode, raw) : IdxT(0);
  }

  template <EdgeSpec ES> [[gnu::always_inline]] inline IdxT flat_inline_trans(const FlatNode<IdxT>& fv, uint32_t w) const {
    if constexpr (kIsFlat24) {
      const uint64_t raw = load_u64_unaligned(fv.inl.edge6);
      if constexpr (ES == EdgeSpec::Pack20_28) return ((raw << 16) >> 44) == w ? static_cast<IdxT>(raw & 0x0FFFFFFFULL) : IdxT(0);
      else if constexpr (ES == EdgeSpec::Pack10_30) return tok_of_u40(raw) == w ? dst_of_u40<IdxT>(raw) : IdxT(0);
      else return tok_of_packed_raw(edges.mode, raw) == w ? dst_of_packed_raw<IdxT>(edges.mode, raw) : IdxT(0);
    } else return EP::tok_of(fv.inline_td) == w ? EP::dst_of(fv.inline_td) : IdxT(0);
  }

  [[gnu::always_inline]] inline void prefetch_node(size_t v) const {
    if constexpr (kIsFlat24) __builtin_prefetch(v < n_hot ? static_cast<const void*>(flat_nodes.data() + v) : static_cast<const void*>(cold_nodes.data() + (v - n_hot)), 0, 1);
    else __builtin_prefetch(flat_nodes.data() + v, 0, 1);
  }

  [[gnu::always_inline]] inline void prefetch_node_range(size_t v) const {
    if constexpr (kIsFlat24) {
      const bool hot = v < n_hot;
      const char* p0 = hot ? reinterpret_cast<const char*>(flat_nodes.data() + v)
                           : reinterpret_cast<const char*>(cold_nodes.data() + (v - n_hot));
      __builtin_prefetch(p0, 0, 1);
      __builtin_prefetch(p0 + (hot ? sizeof(FlatNode<IdxT>) : 0u), 0, 1);
    } else {
      __builtin_prefetch(flat_nodes.data() + v, 0, 1);
      __builtin_prefetch(flat_nodes.data() + v + 1, 0, 1);
    }
  }

  [[gnu::always_inline]] inline LinkT node_link(size_t v) const {
    if constexpr (kIsFlat24) return v < n_hot ? flat_nodes[v].link : LinkT(cold_nodes[v - n_hot].link);
    else return flat_nodes[v].link;
  }

  [[gnu::always_inline]] inline LinkT flat_len(size_t v) const {
    if constexpr (kIsFlat24) {
      if (v >= n_hot) return LinkT(cold_len(cold_nodes[v - n_hot]));
      const uint16_t x = flat_nodes[v].len16;
      return __builtin_expect(x != 0xFFFFu, 1) ? LinkT(x) : LinkT(ov_get(v, kOvLen));
    } else return flat_nodes[v].len;
  }

  [[gnu::always_inline]] inline LinkT node_len(size_t v) const { return flat_len(v); }
  [[gnu::always_inline]] inline void node_link_and_len(size_t v, IdxT& out_link, uint32_t& out_len) const {
    if constexpr (kIsFlat24) {
      if (v >= n_hot) {
        const auto cn = cold_nodes[v - n_hot];
        out_link = static_cast<IdxT>(cn.link);
        out_len = cold_len(cn);
        return;
      }
      const auto& fv = flat_nodes[v];
      out_link = static_cast<IdxT>(fv.link);
      out_len = __builtin_expect(fv.len16 != 0xFFFFu, 1) ? uint32_t(fv.len16) : ov_get(v, kOvLen);
      return;
    } else {
      const auto& fv = flat_nodes[v];
      out_link = static_cast<IdxT>(fv.link);
      out_len = uint32_t(fv.len);
    }
  }

  [[gnu::always_inline]] inline IdxT node_occ(size_t v) const {
    if constexpr (kIsFlat24) return v < n_hot ? static_cast<IdxT>(flat_nodes[v].occ_flags & 0x3FFFFFFFu) : static_cast<IdxT>(cold_occ(cold_nodes[v - n_hot]));
    else return flat_nodes[v].occ;
  }

  [[gnu::always_inline]] inline uint32_t node_cstar(size_t v) const {
    if constexpr (kIsFlat24) {
      if (v >= n_hot) return cold_cstar(cold_nodes[v - n_hot]);
      const uint16_t x = flat_nodes[v].cstar16;
      return __builtin_expect(x != 0xFFFFu, 1) ? uint32_t(x) : ov_get(v, kOvCstar);
    } else return flat_nodes[v].cstar & 0x3FFFFFFFu;
  }

  [[gnu::always_inline]] inline IdxT node_tot_cs(size_t v) const {
    if constexpr (kIsFlat24) {
      if (v >= n_hot) return static_cast<IdxT>(cold_tot_cs(cold_nodes[v - n_hot]));
      const auto& fv = flat_nodes[v];
      return flat_is_inl(fv) ? static_cast<IdxT>(fv.inl.tot_cs16) : fv.full.tot_cs;
    } else return flat_nodes[v].tot_cs;
  }

  [[gnu::always_inline]] inline std::pair<uint32_t, uint32_t> node_b12(size_t v) const {
    if constexpr (kIsFlat24) {
      if (v >= n_hot) {
        const auto& cn = cold_nodes[v - n_hot];
        if (cold_is_inl(cn)) {
          const uint32_t tc = cold_cstar(cn);
          return {uint32_t(tc == 2u), uint32_t(tc >= 3u)};
        }
        return {(cn.w1 >> 4) & 7u, (cn.w1 >> 1) & 7u};
      }
      const auto& fv = flat_nodes[v];
      if (flat_is_inl(fv)) return {uint32_t(fv.inl.tot_cs16 == 2u), uint32_t(fv.inl.tot_cs16 >= 3u)};
      return {__builtin_expect(fv.full.b1_16 != 0xFFFFu, 1) ? uint32_t(fv.full.b1_16) : ov_get(v, kOvB1),
              __builtin_expect(fv.full.b2_16 != 0xFFFFu, 1) ? uint32_t(fv.full.b2_16) : ov_get(v, kOvB2)};
    } else {
      const auto& fv = flat_nodes[v];
      if (flat_is_inl(fv)) return {uint32_t(fv.tot_cs == 2), uint32_t(fv.tot_cs >= 3)};
      return {fv.bk.b1, fv.bk.b2};
    }
  }

  [[gnu::always_inline]] inline void node_edge_range(size_t v, uint64_t& lo, uint64_t& hi) const {
    if constexpr (kIsFlat24) {
      if (v >= n_hot) {
        const auto& cn = cold_nodes[v - n_hot];
        lo = uint64_t(cn.w0);
        hi = lo + cold_edge_cnt(cn);
        return;
      }
    }
    lo = uint64_t(flat_nodes[v].edge_begin);
    hi = uint64_t(flat_nodes[v + 1].edge_begin);
  }

  [[gnu::always_inline]] inline void node_non_sep_range(size_t v, uint64_t& lo, uint64_t& hi) const {
    if constexpr (kIsFlat24) {
      if (v >= n_hot) {
        const auto& cn = cold_nodes[v - n_hot];
        lo = uint64_t(cn.w0);
        hi = lo + cold_edge_cnt(cn) - cold_has_sep(cn);
        return;
      }
    }
    const auto& fv = flat_nodes[v];
    lo = uint64_t(fv.edge_begin);
    hi = uint64_t(flat_nodes[v + 1].edge_begin) - uint64_t(flat_has_sep(fv));
  }

  [[gnu::always_inline]] inline uint32_t deg_non_sep(IdxT v) const {
    if constexpr (kIsFlat24) {
      if (size_t(v) >= n_hot) {
        const auto& cn = cold_nodes[size_t(v) - n_hot];
        return cold_is_inl(cn) ? 1u : (cold_edge_cnt(cn) - cold_has_sep(cn));
      }
    }
    const auto& fv = flat_nodes[v];
    return flat_is_inl(fv) ? 1u : (static_cast<uint32_t>(flat_nodes[size_t(v) + 1].edge_begin - fv.edge_begin) - flat_has_sep(fv));
  }

  inline IdxT occ_any(IdxT dst) const {
    return size_t(dst) < n_states ? node_occ(size_t(dst)) : (size_t(dst) < leaf_base ? IdxT(2) : IdxT(1));
  }

  inline IdxT sep_dst(IdxT v) const {
    if constexpr (kIsFlat24) {
      if (size_t(v) >= n_hot) {
        const auto& cn = cold_nodes[size_t(v) - n_hot];
        return (!cold_is_inl(cn) && cold_has_sep(cn)) ? edges.dst_at(size_t(cn.w0) + size_t(cold_edge_cnt(cn)) - 1) : IdxT(0);
      }
    }
    return flat_has_sep(flat_nodes[v]) ? edges.dst_at(size_t(flat_nodes[size_t(v) + 1].edge_begin) - 1) : IdxT(0);
  }

  template <typename Fn> inline void for_non_sep_edges(IdxT v, Fn&& fn) const {
    if constexpr (kIsFlat24) {
      if (size_t(v) >= n_hot) {
        const auto& cn = cold_nodes[size_t(v) - n_hot];
        if (cold_is_inl(cn)) { fn(cold_inline_tok(cn), cold_inline_dst(cn)); return; }
        const uint64_t lo = uint64_t(cn.w0), hi = lo + cold_edge_cnt(cn) - cold_has_sep(cn);
        for_flat_edges(lo, hi, [&](uint64_t, uint32_t tok, IdxT dst) { fn(tok, dst); });
        return;
      }
    }
    const auto& fv = flat_nodes[v];
    if (flat_is_inl(fv)) { fn(inline_tok(fv), inline_dst(fv)); return; }
    for_flat_edges(uint64_t(fv.edge_begin), uint64_t(flat_nodes[size_t(v) + 1].edge_begin) - uint64_t(flat_has_sep(fv)), [&](uint64_t, uint32_t tok, IdxT dst) { fn(tok, dst); });
  }

  template <EdgeSpec ES> inline IdxT trans_spec(IdxT v, uint32_t w) const {
    if (v == 0) return root_trans[w];
    if constexpr (kIsFlat24) {
      if (size_t(v) >= n_hot) {
        const auto& cn = cold_nodes[size_t(v) - n_hot];
        if (cold_is_inl(cn)) return cold_inline_trans<ES>(cn, w);
        const uint64_t lo = uint64_t(cn.w0), hi = lo + cold_edge_cnt(cn);
        return edges.template find_dst_spec<ES>(lo, hi, w);
      }
    }
    const auto& fv = flat_nodes[v];
    if (flat_is_inl(fv)) return flat_inline_trans<ES>(fv, w);
    return edges.template find_dst_spec<ES>(uint64_t(fv.edge_begin), uint64_t(flat_nodes[size_t(v) + 1].edge_begin), w);
  }

  [[gnu::always_inline]] inline IdxT clamp_len_flat(IdxT nd, uint32_t len) const {
    if (nd == 0 || size_t(nd) >= n_states || flat_len(size_t(nd)) <= LinkT(len)) return nd;
    while (nd != 0) {
      const IdxT lk = static_cast<IdxT>(node_link(size_t(nd)));
      if (flat_len(size_t(lk)) < LinkT(len)) break;
      nd = lk;
    }
    return nd;
  }

  inline uint32_t cstar_at_noloo(LinkT k, IdxT dst) const {
    if (size_t(dst) < n_states) {
      if constexpr (kIsFlat24) if (size_t(dst) >= n_hot) {
        const auto cn = cold_nodes[size_t(dst) - n_hot];
        return LinkT(cold_len(cn)) == k + 1 ? cold_cstar(cn) : 1u;
      }
      return flat_len(size_t(dst)) == k + 1 ? node_cstar(size_t(dst)) : 1u;
    }
    if (size_t(dst) >= leaf_base) return leaf_pos_of(dst) <= size_t(k) ? 0u : 1u;
    const auto& pr = p2_of(dst);
    const size_t p0 = size_t(pr.p0), p1 = size_t(pr.p1), kk = size_t(k);
    return (p0 <= kk || p1 <= kk || corpus_at(p0 - kk - 1) == corpus_at(p1 - kk - 1)) ? 1u : 2u;
  }

  inline uint64_t eoff(size_t v) const {
    if constexpr (kIsFlat24) {
      if (v > n_hot) {
        for (size_t k = v; k < n_states; ++k) if (!cold_is_inl(cold_nodes[k - n_hot])) return uint64_t(cold_nodes[k - n_hot].w0);
        return uint64_t(edges.size());
      }
    }
    return uint64_t(flat_nodes[v].edge_begin);
  }

  inline uint32_t etok(size_t e) const { return edges.tok_at(e); }
  inline IdxT edst(size_t e) const { return edges.dst_at(e); }
  [[gnu::always_inline]] inline uint32_t node_is_inline(size_t v) const {
    if constexpr (kIsFlat24) return v < n_hot ? flat_is_inl(flat_nodes[v]) : cold_is_inl(cold_nodes[v - n_hot]);
    else return flat_is_inl(flat_nodes[v]);
  }

  inline uint32_t node_inline_tok(size_t v) const {
    if constexpr (kIsFlat24) return v < n_hot ? inline_tok(flat_nodes[v]) : cold_inline_tok(cold_nodes[v - n_hot]);
    else return inline_tok(flat_nodes[v]);
  }

  inline IdxT node_inline_dst(size_t v) const {
    if constexpr (kIsFlat24) return v < n_hot ? inline_dst(flat_nodes[v]) : cold_inline_dst(cold_nodes[v - n_hot]);
    else return inline_dst(flat_nodes[v]);
  }

  inline IdxT edst_slot(uint64_t es) const {
    return (es & kInlineSlotFlag) ? node_inline_dst(size_t(es & ~kInlineSlotFlag)) : edst(size_t(es));
  }

  inline uint64_t edge_slot_out(IdxT v, uint32_t w, IdxT* out_dst = nullptr) const {
    return edge_slot_out_flat(v, w, out_dst);
  }

  inline uint64_t find_edge_packed(IdxT v, uint32_t w, IdxT* out_dst = nullptr) const {
    if constexpr (kIsFlat24) {
      if (size_t(v) >= n_hot) {
        const auto& cn = cold_nodes[size_t(v) - n_hot];
        if (!cold_is_inl(cn)) {
          const uint64_t lo = uint64_t(cn.w0), hi = lo + cold_edge_cnt(cn);
          return lo >= hi ? UINT64_MAX : find_flat_range(lo, hi, w, out_dst);
        }
        if (cold_inline_tok(cn) != w) return UINT64_MAX;
        if (out_dst) *out_dst = cold_inline_dst(cn);
        return kInlineSlotFlag | uint64_t(v);
      }
    }
    const auto& fv = flat_nodes[v];
    if (!flat_is_inl(fv)) return edge_slot_out_flat(v, w, out_dst);
    if (inline_tok(fv) != w) return UINT64_MAX;
    if (out_dst) *out_dst = inline_dst(fv);
    return kInlineSlotFlag | uint64_t(v);
  }

  inline uint64_t edge_slot(IdxT v, uint32_t w) const { return find_edge_packed(v, w, nullptr); }
  inline IdxT trans(IdxT v, uint32_t w) const { return trans_flat(v, w); }
  inline IdxT trans_flat(IdxT v, uint32_t w) const {
    if (v == 0) return root_trans[w];
    if constexpr (kIsFlat24) {
      if (size_t(v) >= n_hot) {
        const auto& cn = cold_nodes[size_t(v) - n_hot];
        if (cold_is_inl(cn)) return cold_inline_tok(cn) == w ? cold_inline_dst(cn) : IdxT(0);
        const uint64_t lo = uint64_t(cn.w0), hi = lo + cold_edge_cnt(cn);
        IdxT d = 0;
        return (lo < hi && find_flat_range(lo, hi, w, &d) != UINT64_MAX) ? d : IdxT(0);
      }
    }
    const auto& fv = flat_nodes[v];
    if (flat_is_inl(fv)) return inline_tok(fv) == w ? inline_dst(fv) : IdxT(0);
    IdxT d = 0;
    return edge_slot_out_flat(v, w, &d) == UINT64_MAX ? IdxT(0) : d;
  }

  template <EdgeSpec ES> inline uint32_t doc_leaf_from_t(const uint32_t* doc, uint32_t len) const {
    IdxT v = root_trans[V];
    if (!v || size_t(v) >= n_states) return 0u;
    for (uint32_t i = 0; i < len; ++i) {
      v = trans_spec<ES>(v, doc[i]);
      if (size_t(v) >= leaf_base) return i;
      if (size_t(v) >= n_states) {
        const auto& pr = p2_of(v);
        size_t pa = size_t(pr.p0), pb = size_t(pr.p1);
        for (uint32_t j = i + 1; j < len; ++j) {
          const uint32_t w = doc[j];
          if (pa + 1 < corpus_len && corpus_at(pa + 1) == w && pb + 1 < corpus_len && corpus_at(pb + 1) == w) {
            ++pa;
            ++pb;
            continue;
          }
          return j;
        }
        return UINT32_MAX;
      }
    }
    return UINT32_MAX;
  }

  inline double empirical_base(double count, double total) const { return (count + kUnigramEps) / (total + kUnigramEps * double(V)); }
  inline double continuation_base(uint32_t count, uint64_t total) const {
    return total ? (1.0 - kUnigramEps) * (double(count) / double(total)) + kUnigramEps / double(V) : 1.0 / double(V);
  }

  // ---- [5.4] Document Exclusion Table (ExclNode, ExclTable), Statistics, Hit & Cursor ----
  static constexpr IdxT kNoPar = std::numeric_limits<IdxT>::max();
  struct ExclDeadEdge {
    uint32_t tok;
    int32_t next;
  };

  struct ExclCstarEdge {
    uint32_t tok;
    uint8_t bef_bk, aft_bk;
    int32_t next;
  };

  struct ExclNode {
    uint32_t occ_e, d_cstar, any_i;
    IdxT occ_full;
    uint32_t len, parent_vi, parent_len;
    int32_t deg_loo, tot_cs_loo, b0_loo, b1_loo, b2_loo;
    uint32_t cstar_full;
    int32_t dead_head, cstar_head;
    uint8_t dead, is_inl;
  };

  struct ExclTable {
    struct RawEdge {
      uint32_t tok, cnt;
      int32_t next;
    };
    struct RawNode {
      uint32_t eff_e = 0, tok0 = UINT32_MAX, cnt0 = 0;
      int32_t edge_head = -1;
      mutable double gamma_top_loo = 1.0;
      mutable bool top_cached = false;
    };
    GenFlatMap<IdxT> node_idx;
    std::vector<ExclNode> nodes;
    std::vector<IdxT> node_keys;
    std::vector<uint32_t> indeg, queue, rep_vi, p2_l2;
    std::vector<ExclDeadEdge> dead_edges;
    std::vector<ExclCstarEdge> cstar_edges;
    FlatMap<uint32_t, 128> uni_cs_loo, uni_cnt;
    std::vector<RawEdge> raw_edges;
    std::vector<RawNode> raw_nodes;
    std::vector<IdxT> p2_par, doc_u_raw;
    std::vector<Layer> tmp_vec;
    std::vector<uint32_t> tmp_dvec;
    uint64_t node_bloom[64]{};
    uint64_t uni_cs_bloom = 0, lost_c1 = 0, lost_vocab = 0;
    size_t e_beg = 0, e_end = 0;
    uint32_t excl_len = 0, doc0_cnt = 0, leaf_from = UINT32_MAX;
    ExclTable() {
      node_idx.init(4096);
      nodes.reserve(2048);
      node_keys.reserve(2048);
      indeg.reserve(2048);
      queue.reserve(2048);
    }
    void reset(uint32_t Le, size_t beg, size_t end, bool with_perturb = false, bool with_bloom = true) {
      node_idx.clear();
      nodes.clear();
      node_keys.clear();
      indeg.clear();
      queue.clear();
      if (with_bloom) std::memset(node_bloom, 0, sizeof(node_bloom));
      if (with_perturb) { dead_edges.clear(); cstar_edges.clear(); doc_u_raw.resize(Le); }
      if (uni_cs_bloom) { uni_cs_loo.clear(); uni_cs_bloom = 0; }
      if (uni_cnt.cnt) uni_cnt.clear();
      if (!raw_nodes.empty()) { raw_nodes.clear(); raw_edges.clear(); }
      rep_vi.resize(Le);
      p2_par.resize(Le);
      p2_l2.resize(Le);
      e_beg = beg;
      e_end = end;
      excl_len = Le;
      doc0_cnt = 0;
      leaf_from = UINT32_MAX;
      lost_c1 = 0;
      lost_vocab = 0;
    }
    void shrink_if_large() {
      auto sv = [](auto& v, size_t lim) { if (v.capacity() > lim) std::decay_t<decltype(v)>().swap(v); };
      if (node_idx.tab.size() > 32768) node_idx.init(4096);
      sv(nodes, 16384);
      sv(node_keys, 16384);
      sv(indeg, 16384);
      sv(queue, 16384);
      sv(dead_edges, 16384);
      sv(cstar_edges, 8192);
      sv(rep_vi, 16384);
      sv(doc_u_raw, 16384);
      sv(p2_par, 16384);
      sv(p2_l2, 16384);
    }
    inline bool is_excl_leaf(size_t pos) const { return e_beg < e_end && pos >= e_beg && pos < e_end; }
    template <bool UseBloom = true> inline uint32_t get_node(IdxT k) {
      bool ins = false;
      const uint32_t slot = node_idx.get_or_insert(k, static_cast<uint32_t>(nodes.size()) + 1u, ins);
      if (ins) {
        if constexpr (UseBloom) {
          const uint32_t bh = (uint32_t(k) * 2654435761u) >> 20;
          node_bloom[bh >> 6] |= (1ULL << (bh & 63u));
        }
        nodes.push_back(ExclNode{0, 0, UINT32_MAX, IdxT(0), 0, UINT32_MAX, 0, 0, 0, 0, 0, 0, 0, -1, -1, 0, 0});
        node_keys.push_back(k);
      }
      return slot - 1u;
    }
    [[gnu::always_inline]] inline uint32_t find_vi_direct(IdxT k) const {
      const uint32_t v = node_idx.get(k);
      return v ? (v - 1u) : UINT32_MAX;
    }
    [[gnu::always_inline]] inline uint32_t find_vi(IdxT k) const {
      const uint32_t bh = (uint32_t(k) * 2654435761u) >> 20;
      if (!((node_bloom[bh >> 6] >> (bh & 63u)) & 1ULL)) return UINT32_MAX;
      return find_vi_direct(k);
    }
    inline const ExclNode* find_node(IdxT k) const {
      const uint32_t vi = find_vi(k);
      return vi != UINT32_MAX ? &nodes[vi] : nullptr;
    }
    inline void push_dead_edge(uint32_t vi, uint32_t tok) {
      dead_edges.push_back({tok, nodes[vi].dead_head});
      nodes[vi].dead_head = int32_t(dead_edges.size()) - 1;
    }
    inline void push_cstar_edge(uint32_t vi, uint32_t tok, uint8_t bef_bk, uint8_t aft_bk) {
      cstar_edges.push_back({tok, bef_bk, aft_bk, nodes[vi].cstar_head});
      nodes[vi].cstar_head = int32_t(cstar_edges.size()) - 1;
    }
    template <typename Fn> inline void for_dead_edges(const ExclNode& nd, Fn&& fn) const {
      for (int32_t e = nd.dead_head; e >= 0; e = dead_edges[size_t(e)].next) fn(dead_edges[size_t(e)].tok);
    }
    template <typename Fn> inline void for_cstar_edges(const ExclNode& nd, Fn&& fn) const {
      for (int32_t e = nd.cstar_head; e >= 0; e = cstar_edges[size_t(e)].next) {
        const auto& ce = cstar_edges[size_t(e)];
        fn(ce.tok, ce.bef_bk, ce.aft_bk);
      }
    }
    inline void set_uni_cs_loo(uint32_t w, uint32_t cs1) {
      uni_cs_bloom |= (1ULL << ((w * 2654435761u) >> 26));
      uni_cs_loo.upsert(w) = cs1 + 1u;
    }
    inline uint32_t get_uni_cs_loo(uint32_t w) const {
      return (uni_cs_bloom & (1ULL << ((w * 2654435761u) >> 26))) ? uni_cs_loo.get(w) : 0u;
    }
    inline uint32_t sub_cnt_m(const CompactModel& m, IdxT dst, uint32_t cnt) const {
      if (size_t(dst) < m.n_states) return cnt;
      if (size_t(dst) < m.leaf_base) {
        const auto& pr = m.p2_of(dst);
        return uint32_t(is_excl_leaf(size_t(pr.p0))) + uint32_t(is_excl_leaf(size_t(pr.p1)));
      }
      return is_excl_leaf(m.leaf_pos_of(dst)) ? 1u : 0u;
    }
    inline void add_raw_next(uint32_t vi, uint32_t w, uint32_t cnt = 1) {
      if (vi >= raw_nodes.size()) raw_nodes.resize(vi + 1);
      auto& rn = raw_nodes[vi];
      if (rn.tok0 == UINT32_MAX || rn.tok0 == w) { rn.tok0 = w; rn.cnt0 += cnt; return; }
      for (int32_t e = rn.edge_head; e >= 0; e = raw_edges[size_t(e)].next) if (raw_edges[size_t(e)].tok == w) {
        raw_edges[size_t(e)].cnt += cnt;
        return;
      }
      raw_edges.push_back({w, cnt, rn.edge_head});
      rn.edge_head = int32_t(raw_edges.size()) - 1;
    }
    inline uint32_t raw_next_cnt(size_t vi, uint32_t w) const {
      if (vi >= raw_nodes.size()) return 0u;
      const auto& rn = raw_nodes[vi];
      if (rn.tok0 == w) return rn.cnt0;
      for (int32_t e = rn.edge_head; e >= 0; e = raw_edges[size_t(e)].next) if (raw_edges[size_t(e)].tok == w) return raw_edges[size_t(e)].cnt;
      return 0u;
    }
    template <typename Fn> inline void for_raw_edges(size_t vi, Fn&& fn) const {
      if (vi >= raw_nodes.size()) return;
      const auto& rn = raw_nodes[vi];
      if (rn.tok0 != UINT32_MAX) fn(rn.tok0, rn.cnt0);
      for (int32_t e = rn.edge_head; e >= 0; e = raw_edges[size_t(e)].next) fn(raw_edges[size_t(e)].tok, raw_edges[size_t(e)].cnt);
    }
  };

  static inline void apply_cstar_delta_inplace(ExclNode& vnd, uint64_t before, uint64_t after) {
    if (after == before) return;
    vnd.tot_cs_loo += int32_t(after) - int32_t(before);
    if (before == 1) vnd.b0_loo -= 1;
    else if (before == 2) vnd.b1_loo -= 1;
    else if (before >= 3) vnd.b2_loo -= 1;
    if (after == 1) vnd.b0_loo += 1;
    else if (after == 2) vnd.b1_loo += 1;
    else if (after >= 3) vnd.b2_loo += 1;
  }

  struct FoldTotals { uint64_t tokens, continuations; };
  template <bool LOO> struct Statistics {
    const CompactModel& m;
    const ExclTable* ex;
    FoldTotals totals() const {
      return !LOO ? FoldTotals{m.total_tokens, m.tot_c1} : FoldTotals{m.total_tokens > ex->excl_len ? m.total_tokens - ex->excl_len : 0, m.tot_c1 > ex->lost_c1 ? m.tot_c1 - ex->lost_c1 : 0};
    }
    double empirical(uint32_t w, FoldTotals fold) const {
      if constexpr (!LOO) return m.p_emp[w];
      const IdxT r = m.root_trans[w];
      const uint64_t c = r ? uint64_t(m.occ_any(r)) : 0;
      const uint32_t lost = ex->uni_cnt.get(w);
      return m.empirical_base(c > lost ? double(c - lost) : 0.0, double(fold.tokens));
    }
    double continuation(uint32_t w, FoldTotals fold) const {
      if constexpr (!LOO) return m.p1[w];
      const uint32_t v = ex->lost_c1 ? ex->get_uni_cs_loo(w) : 0;
      return m.continuation_base(v ? v - 1u : m.root_cs[w], fold.continuations);
    }
    const ExclNode* correction(IdxT v) const { return LOO ? ex->find_node(v) : nullptr; }
    bool live_leaf(size_t pos) const { return !LOO || !ex->is_excl_leaf(pos); }
    inline bool alive(IdxT dst, const ExclNode** out = nullptr) const {
      if (!dst) return false;
      if constexpr (!LOO) return true;
      if (size_t(dst) >= m.leaf_base) return live_leaf(m.leaf_pos_of(dst));
      if (size_t(dst) >= m.n_states) {
        const auto& pr = m.p2_of(dst);
        return live_leaf(size_t(pr.p0)) || live_leaf(size_t(pr.p1));
      }
      const ExclNode* nd = correction(dst);
      if (out) *out = nd;
      return !nd || !nd->dead;
    }
    inline IdxT cstar_at(LinkT k, IdxT dst, const ExclNode* nd) const {
      if (size_t(dst) < m.n_states) {
        if (m.flat_len(size_t(dst)) != k + 1) return IdxT(1);
        const uint32_t cs = m.node_cstar(size_t(dst)), lost = nd ? nd->d_cstar : 0;
        return cs > lost ? IdxT(cs - lost) : IdxT(0);
      }
      if (size_t(dst) >= m.leaf_base) return m.leaf_pos_of(dst) <= size_t(k) ? IdxT(0) : IdxT(1);
      const auto& pr = m.p2_of(dst);
      const size_t p0 = size_t(pr.p0), p1 = size_t(pr.p1), kk = size_t(k);
      const bool l0 = !LOO || live_leaf(p0), l1 = !LOO || live_leaf(p1);
      if (!l0 && !l1) return IdxT(0);
      if (l0 != l1) return (l0 ? p0 : p1) <= kk ? IdxT(0) : IdxT(1);
      return (p0 <= kk || p1 <= kk || m.corpus_at(p0 - kk - 1) == m.corpus_at(p1 - kk - 1)) ? IdxT(1) : IdxT(2);
    }
    inline uint64_t raw_at(IdxT dst, const ExclNode* parent, uint32_t tok) const {
      if (!dst) return 0;
      const uint64_t c = uint64_t(m.occ_any(dst));
      if constexpr (!LOO) return c;
      const uint32_t lost = parent ? ex->sub_cnt_m(m, dst, ex->raw_next_cnt(size_t(parent - ex->nodes.data()), tok)) : 0;
      return c > lost ? c - lost : 0;
    }
    template <EdgeSpec ES>
    inline double top_gamma_loo(IdxT v, const ExclNode& nd, uint64_t hi, uint32_t degree, uint64_t total, const D3& D, uint64_t kept) const {
      const size_t vi = size_t(&nd - ex->nodes.data());
      const auto& rn = ex->raw_nodes[vi];
      if (rn.top_cached) return rn.gamma_top_loo;
      auto buckets = m.raw_buckets(hi, degree, total);
      ex->for_raw_edges(vi, [&](uint32_t tok, uint32_t cnt) {
        const IdxT dst = m.template trans_spec<ES>(v, tok);
        if (!dst) return;
        const uint64_t before = uint64_t(m.occ_any(dst));
        const uint32_t sub = ex->sub_cnt_m(m, dst, cnt);
        buckets.move(before, before > sub ? before - sub : 0);
      });
      rn.gamma_top_loo = buckets.sum(D) / double(kept);
      rn.top_cached = true;
      return rn.gamma_top_loo;
    }
  };

  struct Hit {
    IdxT v3 = 0;
    uint32_t l3 = 0, l2 = 0, l = 0;
    bool in_p2 = false, in_leaf = false;
    size_t p2_a = 0, p2_b = 0, leaf_pos = 0;
    [[gnu::always_inline]] inline void record_v3(IdxT dst, uint32_t nl) {
      v3 = dst;
      l3 = nl;
      if (l2 <= nl) { in_p2 = false; l2 = nl; } if (l <= nl) { in_leaf = false; l = nl; }
    }
    [[gnu::always_inline]] inline void record_leaf_pos(size_t pos, uint32_t new_len) { if (new_len > l) { in_leaf = true; leaf_pos = pos; l = new_len; } }
    [[gnu::always_inline]] inline void record_p2_pos(size_t pa, size_t pb, uint32_t new_len) {
      if (new_len > l2 && new_len > l3) {
        in_p2 = true;
        p2_a = pa;
        p2_b = pb;
        l2 = new_len;
        if (new_len >= l) { l = new_len; in_leaf = false; }
      }
    }
    [[gnu::always_inline]] inline void record_dst_noloo(const CompactModel& m, IdxT dst, uint32_t nl) {
      if (size_t(dst) < m.n_states) record_v3(dst, nl);
      else if (size_t(dst) < m.leaf_base) {
        const auto& pr = m.p2_of(dst);
        record_p2_pos(size_t(pr.p0), size_t(pr.p1), nl);
      }
      else record_leaf_pos(m.leaf_pos_of(dst), nl);
    }
    template <bool LOO> inline void record_dst(const Statistics<LOO>& stats, IdxT dst, uint32_t depth) {
      if (v3 || !dst) return;
      const auto& m = stats.m;
      const uint32_t nl = depth + 1u;
      if constexpr (!LOO) { record_dst_noloo(m, dst, nl); return; }
      if (size_t(dst) < m.n_states) record_v3(dst, nl);
      else if (size_t(dst) < m.leaf_base) {
        const auto& pr = m.p2_of(dst);
        const size_t pa = size_t(pr.p0), pb = size_t(pr.p1);
        const bool la = stats.live_leaf(pa), lb = stats.live_leaf(pb);
        if (la && lb) record_p2_pos(pa, pb, nl);
        else if (la) record_leaf_pos(pa, nl);
        else if (lb) record_leaf_pos(pb, nl);
      } else {
        const size_t pos = m.leaf_pos_of(dst);
        if (stats.live_leaf(pos)) record_leaf_pos(pos, nl);
      }
    }
  };

  struct Cursor {
    IdxT v3 = 0;
    uint32_t l3 = 0, l2 = 0, l = 0;
    bool in_p2 = false, in_leaf = false;
    size_t p2_a = 0, p2_b = 0, leaf_pos = 0;
    inline uint32_t leaf_next(const CompactModel& m) const {
      return in_leaf && leaf_pos + 1 < m.corpus_len ? m.corpus_at(leaf_pos + 1) : m.V;
    }
    [[gnu::always_inline]] inline bool trim(const CompactModel& m, uint32_t order) {
      if (order < 2 || l < order - 1) return false;
      l = order - 1;
      if (l2 >= l) { l2 = l; in_leaf = false; if (l3 >= l) { v3 = m.clamp_len_flat(v3, l); l3 = l; in_p2 = false; } } return true;
    }
    [[gnu::always_inline]] inline void set_from_hit(const Hit& hit) {
      v3 = hit.v3;
      l3 = hit.l3;
      in_p2 = hit.in_p2 && hit.l2 > hit.l3;
      l2 = in_p2 ? hit.l2 : hit.l3;
      p2_a = hit.p2_a;
      p2_b = hit.p2_b;
      in_leaf = hit.in_leaf && hit.l > l2;
      l = in_leaf ? hit.l : l2;
      leaf_pos = hit.leaf_pos;
    }
    template <bool LOO> inline void apply_hits(const Statistics<LOO>& stats, uint32_t w, Hit hit) {
      const auto& m = stats.m;
      if (in_leaf && stats.live_leaf(leaf_pos) && leaf_pos + 1 < m.corpus_len && m.corpus_at(leaf_pos + 1) == w && stats.live_leaf(leaf_pos + 1))
        hit.record_leaf_pos(leaf_pos + 1, l + 1u);
      if (in_p2) {
        const bool ma = (p2_a + 1 < m.corpus_len && m.corpus_at(p2_a + 1) == w && stats.live_leaf(p2_a + 1));
        const bool mb = (p2_b + 1 < m.corpus_len && m.corpus_at(p2_b + 1) == w && stats.live_leaf(p2_b + 1));
        if (ma && mb) hit.record_p2_pos(p2_a + 1, p2_b + 1, l2 + 1u);
        else if (ma) hit.record_leaf_pos(p2_a + 1, l2 + 1u);
        else if (mb) hit.record_leaf_pos(p2_b + 1, l2 + 1u);
      }
      if (!hit.v3) {
        const IdxT r = m.root_trans[w];
        if (r && stats.alive(r)) hit.record_dst(stats, r, 0u);
      }
      set_from_hit(hit);
    }
    template <EdgeSpec ES, bool LOO> inline void advance_t(const Statistics<LOO>& stats, uint32_t w, uint32_t order = 0) {
      if (order == 1) return;
      const auto& m = stats.m;
      trim(m, order);
      Hit hit;
      IdxT v = v3;
      uint32_t k = l3;
      while (v && k && !hit.v3) {
        const IdxT link = static_cast<IdxT>(m.node_link(size_t(v)));
        if (link) m.prefetch_node(size_t(link));
        const IdxT dst = m.template trans_spec<ES>(v, w);
        if (dst && stats.alive(dst)) hit.record_dst(stats, dst, k);
        v = link;
        k = v ? uint32_t(m.flat_len(size_t(v))) : 0u;
      }
      apply_hits(stats, w, hit);
    }
    template <bool LOO> inline void advance(const Statistics<LOO>& stats, uint32_t w, uint32_t order = 0) {
      advance_t<EdgeSpec::Runtime>(stats, w, order);
    }
  };

  inline Cursor init_cursor(uint32_t w) const {
    const IdxT r = root_trans[w];
    if (!r) return Cursor{};
    if (size_t(r) < n_states) return Cursor{r, 1u, 1u, 1u, false, false, 0, 0, 0};
    if (size_t(r) < leaf_base) {
      const auto& pr = p2_of(r);
      return Cursor{0, 0u, 1u, 1u, true, false, size_t(pr.p0), size_t(pr.p1), 0};
    }
    return Cursor{0, 0u, 0u, 1u, false, true, 0, 0, leaf_pos_of(r)};
  }

  template <EdgeSpec ES>
  bool find_exact_doc_t(const uint32_t* doc, uint32_t L, size_t& out_beg, size_t& out_end, uint32_t* out_leaf_from = nullptr) const {
    if (!corpus_len || (n_states <= 1 && n_pair2 == 0)) return false;
    const IdxT rv = root_trans[V];
    if (!rv || is_leaf(rv)) return false;
    const Statistics<false> full{*this, nullptr};
    Cursor st = init_cursor(V);
    uint32_t leaf_from = UINT32_MAX;
    for (uint32_t i = 0; i < L; ++i) {
      st.template advance_t<ES>(full, doc[i]);
      if (st.l != i + 2) return false;
      if (st.in_leaf && leaf_from == UINT32_MAX) leaf_from = i;
    }
    if (st.in_leaf) {
      if (st.leaf_pos + 1 >= corpus_len || corpus_at(st.leaf_pos + 1) != V) return false;
      out_end = st.leaf_pos + 1;
      out_beg = out_end - L;
    } else if (st.in_p2) {
      const bool ma = (st.p2_a + 1 < corpus_len && corpus_at(st.p2_a + 1) == V), mb = (st.p2_b + 1 < corpus_len && corpus_at(st.p2_b + 1) == V);
      if (!ma && !mb) return false;
      out_end = (ma ? st.p2_a : st.p2_b) + 1;
      out_beg = out_end - L;
    } else {
      const IdxT sd = sep_dst(st.v3);
      if (!sd) return false;
      if (is_leaf(sd)) { out_end = leaf_pos_of(sd); out_beg = out_end - L; } else out_beg = out_end = 0;
    }
    if (out_leaf_from) *out_leaf_from = leaf_from;
    return true;
  }

  void detect_own_corpus(Documents& docs, int n_threads) const {
    if (docs.nonempty.empty() || docs.total() + docs.size() + 1 != corpus_len || corpus_at(0) != V) return;
    std::atomic<bool> ok{true};
    parallel_for(docs.size(), n_threads, [&](size_t lo, size_t hi, int) {
      for (size_t d = lo; d < hi && ok.load(std::memory_order_relaxed); ++d) {
        const size_t beg = docs.corpus_begin(d);
        if (corpus_at(beg + docs.lens[d]) != V || !slice_equals(beg, docs[d], docs.lens[d])) ok.store(false, std::memory_order_relaxed);
      }
    });
    if (!ok.load(std::memory_order_relaxed)) return;
    docs.leaf_from.assign(docs.size(), UINT32_MAX);
    std::vector<size_t> b_off(size_t(V) + 1, 0);
    for (size_t d : docs.nonempty) ++b_off[docs[d][0] + 1];
    for (size_t b = 1; b <= V; ++b) b_off[b] += b_off[b - 1];
    std::vector<size_t> b_cur = b_off, b_docs(docs.nonempty.size());
    for (size_t d : docs.nonempty) b_docs[b_cur[docs[d][0]]++] = d;
    std::vector<uint32_t> active_b;
    auto after_first = [&](size_t d) { return docs.corpus_begin(d) + 1; };
    for (uint32_t b = 0; b < V; ++b) {
      const size_t lo = b_off[b], hi = b_off[b + 1];
      if (hi == lo + 1) docs.leaf_from[b_docs[lo]] = 0;
      else if (hi > lo + 1) active_b.push_back(b);
    }
    std::sort(active_b.begin(), active_b.end(), [&](uint32_t a, uint32_t b) { return (b_off[a + 1] - b_off[a]) > (b_off[b + 1] - b_off[b]); });
    parallel_dynamic(active_b.size(), 4, n_threads, [&](size_t lo, size_t hi) {
      std::vector<uint32_t> lcp;
      for (size_t bi = lo; bi < hi; ++bi) {
        const uint32_t b = active_b[bi];
        const size_t a = b_off[b], e = b_off[b + 1], n = e - a;
        std::sort(b_docs.begin() + a, b_docs.begin() + e, [&](size_t x, size_t y) {
          const uint32_t lx = docs.lens[x], ly = docs.lens[y], m = std::min(lx, ly);
          if (m > 1) {
            const size_t pa = after_first(x), pb = after_first(y);
            const uint32_t i = corpus.lcp(pa, pb, m - 1);
            if (i < m - 1) return corpus_at(pa + i) < corpus_at(pb + i);
          }
          return lx < ly;
        });
        lcp.resize(n - 1);
        for (size_t j = 0; j + 1 < n; ++j) {
          const size_t dx = b_docs[a + j], dy = b_docs[a + j + 1];
          const uint32_t m = std::min(docs.lens[dx], docs.lens[dy]);
          lcp[j] = 1u + (m > 1 ? corpus.lcp(after_first(dx), after_first(dy), m - 1) : 0u);
        }
        for (size_t j = 0; j < n; ++j) {
          const uint32_t ml = std::max(j > 0 ? lcp[j - 1] : 0u, j + 1 < n ? lcp[j] : 0u);
          if (ml < docs.lens[b_docs[a + j]]) docs.leaf_from[b_docs[a + j]] = ml;
        }
      }
    });
  }

  [[gnu::always_inline]] inline uint32_t corpus_at_fit(const DocsCorpusView<IdxT>* cv, size_t pos) const {
    return cv ? cv->at(pos) : corpus_at(pos);
  }

  inline uint32_t corpus_rev_lcp(const DocsCorpusView<IdxT>* cv, size_t pos_a, size_t pos_b, uint32_t min_l) const {
    uint32_t k = min_l;
    while (pos_a >= k && pos_b >= k && corpus_at_fit(cv, pos_a - k) == corpus_at_fit(cv, pos_b - k)) ++k;
    return k;
  }

  template <bool TrackLists> static inline void apply_low_occ_edge_t(
      ExclTable& ex, uint32_t v_vi, uint32_t lv, uint32_t w, size_t pos, IdxT par, uint32_t l2_raw, bool par_in_doc) {
    auto& vnd = ex.nodes[v_vi];
    if (par == kNoPar || lv + 1u > l2_raw) {
      vnd.deg_loo -= 1;
      if constexpr (TrackLists) ex.push_dead_edge(v_vi, w);
      if (pos != size_t(lv)) {
        vnd.tot_cs_loo -= 1;
        vnd.b0_loo -= 1;
        if constexpr (TrackLists) ex.push_cstar_edge(v_vi, w, 1u, 0u);
      }
    } else if (!par_in_doc) {
      if (lv + 1u == l2_raw) {
        if (size_t(par) == size_t(lv)) {
          apply_cstar_delta_inplace(vnd, 1ULL, 0ULL);
          if constexpr (TrackLists) ex.push_cstar_edge(v_vi, w, 1u, 0u);
        }
        else if (pos != size_t(lv)) {
          apply_cstar_delta_inplace(vnd, 2ULL, 1ULL);
          if constexpr (TrackLists) ex.push_cstar_edge(v_vi, w, 2u, 1u);
        }
      }
    } else if (pos > size_t(par)) {
      vnd.deg_loo -= 1;
      const uint64_t before = (lv + 1u == l2_raw && size_t(par) != size_t(lv)) ? 2ULL : 1ULL;
      apply_cstar_delta_inplace(vnd, before, 0ULL);
      if constexpr (TrackLists) {
        ex.push_dead_edge(v_vi, w);
        ex.push_cstar_edge(v_vi, w, uint8_t(before), 0u);
      }
    }
  }

  template <bool TrackLists, bool UseBloom = TrackLists> inline void walk_low_occ_links(
      ExclTable& ex, IdxT rv_prev, uint32_t vi_prev, uint32_t u_len, uint32_t w, size_t pos, IdxT par, uint32_t l2_raw, bool par_in_doc) const {
    IdxT v = 0;
    uint32_t vlen = 0;
    node_link_and_len(size_t(rv_prev), v, vlen);
    if (vlen + 1u <= u_len) return;
    apply_low_occ_edge_t<TrackLists>(ex, vi_prev, vlen, w, pos, par, l2_raw, par_in_doc);
    while (v) {
      IdxT nxt = 0;
      uint32_t ln = 0;
      node_link_and_len(size_t(v), nxt, ln);
      if (ln + 1u <= u_len) break;
      apply_low_occ_edge_t<TrackLists>(ex, ex.template get_node<UseBloom>(v), ln, w, pos, par, l2_raw, par_in_doc);
      v = nxt;
    }
  }

  template <bool TrackLists> inline void apply_root_low_occ_t(ExclTable& ex, uint32_t w, size_t pos, IdxT par, bool par_in_doc) const {
    const uint32_t cs0 = root_cs[w];
    if (par == kNoPar || (par_in_doc && pos > size_t(par))) {
      if constexpr (TrackLists) ex.lost_vocab += 1;
      if (cs0) { ex.set_uni_cs_loo(w, 0u); ex.lost_c1 += cs0; }
    } else if (!par_in_doc && cs0 > 1u) { ex.set_uni_cs_loo(w, 1u); ex.lost_c1 += cs0 - 1u; }
  }

  template <bool TrackP2, typename GetDoc>
  void compute_batch_rep_t(size_t n_batch, GetDoc&& get_doc, std::vector<IdxT>& out_rep, std::vector<size_t>& out_off,
                           std::vector<IdxT>* out_par = nullptr, std::vector<uint32_t>* out_l2 = nullptr) const {
    out_off.resize(n_batch + 1);
    size_t tot = 0;
    for (size_t b = 0; b < n_batch; ++b) { out_off[b] = tot; tot += get_doc(b).len; }
    out_off[n_batch] = tot;
    out_rep.resize(tot);
    if constexpr (TrackP2) { out_par->resize(tot); out_l2->resize(tot); }
    if (!tot) return;
    const auto* fn = flat_nodes.data();
    const IdxT* rt = root_trans.data();
    const IdxT r_sep = rt[V], sep_v3 = (size_t(r_sep) < n_states) ? r_sep : IdxT(0);
    const EdgeMode em = edges.mode;
    const uint8_t* e6p = (em != EdgeMode::Raw8) ? edges.e6.data() : nullptr;
    const uint64_t* e8p = (em == EdgeMode::Raw8) ? edges.e8.data() : nullptr;
    const size_t ns = n_states, lb = leaf_base;
    IdxT* rp = out_rep.data();
    IdxT* pp = TrackP2 ? out_par->data() : nullptr;
    uint32_t* lp = TrackP2 ? out_l2->data() : nullptr;
    constexpr int K = 16;
    struct Lane {
      const uint32_t* doc = nullptr;
      IdxT* dst_rep = nullptr;
      IdxT* dst_par = nullptr;
      uint32_t* dst_l2 = nullptr;
      size_t beg = 0;
      uint32_t i = 0, Le = 0, w = 0, prev_l2 = 0, l2 = 0;
      IdxT v = 0, lk = 0, rw = 0, prev_par = kNoPar, par = kNoPar;
      uint64_t lo = 0, hi = 0;
      uint8_t st = 0;
    };
    Lane lanes[K];
    size_t next_b = 0;
    int alive = 0;
    auto prep_tok = [&](Lane& L) {
      L.w = L.doc[L.i];
      L.rw = rt[L.w];
      L.st = 0;
      if constexpr (TrackP2) {
        L.par = kNoPar;
        L.l2 = 0u;
        if (L.prev_par != kNoPar && size_t(L.prev_par) + 1 < corpus_len && corpus_at(size_t(L.prev_par) + 1) == L.w) {
          L.par = static_cast<IdxT>(size_t(L.prev_par) + 1);
          L.l2 = L.prev_l2 + 1u;
        }
      }
      if (L.v && L.rw && size_t(L.rw) < ns) prefetch_node(size_t(L.v));
    };
    auto refill = [&](int s) {
      while (next_b < n_batch) {
        const size_t b = next_b++;
        const auto di = get_doc(b);
        if (!di.len) continue;
        Lane& L = lanes[s];
        L = {};
        L.doc = di.ptr;
        L.dst_rep = rp + out_off[b];
        L.Le = di.len;
        L.v = sep_v3;
        if constexpr (TrackP2) {
          L.dst_par = pp + out_off[b];
          L.dst_l2 = lp + out_off[b];
          L.beg = di.beg;
          if (r_sep && size_t(r_sep) >= ns && size_t(r_sep) < lb) {
            const auto& pr = p2_of(r_sep);
            L.prev_par = (size_t(pr.p0) == di.beg - 1) ? pr.p1 : pr.p0;
            L.prev_l2 = 1u;
          }
        }
        prep_tok(L);
        ++alive;
        return;
      }
      lanes[s].doc = nullptr;
    };
    auto advance_tok = [&](Lane& L, int s, IdxT nxt) -> bool {
      if constexpr (TrackP2) {
        const size_t pos = L.beg + L.i;
        if (!nxt && L.rw && size_t(L.rw) < ns) nxt = L.rw;
        else if (!nxt && L.par == kNoPar && L.rw && size_t(L.rw) < lb) {
          const auto& pr = p2_of(L.rw);
          L.par = (size_t(pr.p0) == pos) ? pr.p1 : pr.p0;
          L.l2 = corpus_rev_lcp(nullptr, pos, size_t(L.par), 1u);
        }
        if (L.par != kNoPar && L.l2 <= (nxt ? uint32_t(flat_len(size_t(nxt))) : 0u)) {
          L.par = kNoPar;
          L.l2 = 0u;
        }
        L.dst_par[L.i] = L.par;
        L.dst_l2[L.i] = L.l2;
        L.prev_par = L.par;
        L.prev_l2 = L.l2;
      }
      L.dst_rep[L.i] = nxt;
      L.v = nxt;
      if (++L.i < L.Le) { prep_tok(L); return true; }
      --alive;
      refill(s);
      return false;
    };
    auto step_or_link = [&](Lane& L, int s, IdxT dst, IdxT lk, bool prefetch_lk) __attribute__((always_inline)) {
      if (dst && size_t(dst) < ns) { advance_tok(L, s, dst); return; }
      if constexpr (TrackP2) if (dst && L.par == kNoPar && size_t(dst) < lb) {
        const size_t pos = L.beg + L.i;
        const auto& pr = p2_of(dst);
        L.par = (size_t(pr.p0) == pos) ? pr.p1 : pr.p0;
        L.l2 = corpus_rev_lcp(nullptr, pos, size_t(L.par), uint32_t(flat_len(size_t(L.v))) + 1u);
      }
      if (!lk) advance_tok(L, s, L.rw);
      else { L.v = lk; L.st = 0; if (prefetch_lk) prefetch_node(size_t(lk)); }
    };
    const size_t ew = edge_byte_width(em);
    for (int s = 0; s < K; ++s) refill(s);
    while (alive > 0) for (int s = 0; s < K; ++s) {
      auto& L = lanes[s];
      if (!L.doc) continue;
      if (L.st != 0) {
        IdxT dst = 0;
        const uint64_t e = edges.find_range(L.lo, L.hi, L.w, &dst);
        step_or_link(L, s, e != UINT64_MAX ? dst : IdxT(0), L.lk, false);
        continue;
      }
      while (true) {
        if (!L.rw || size_t(L.rw) >= ns) { if (!advance_tok(L, s, IdxT(0))) break; continue; }
        if (!L.v) { if (!advance_tok(L, s, L.rw)) break; continue; }
        if constexpr (kIsFlat24) {
          if (size_t(L.v) >= n_hot) {
            const auto cn = cold_nodes[size_t(L.v) - n_hot];
            const IdxT lk = static_cast<IdxT>(cn.link);
            if (cold_is_inl(cn)) {
              step_or_link(L, s, em == EdgeMode::Pack20_28 ? cold_inline_trans<EdgeSpec::Pack20_28>(cn, L.w)
                               : (em == EdgeMode::Pack10_30 ? cold_inline_trans<EdgeSpec::Pack10_30>(cn, L.w) : cold_inline_trans<EdgeSpec::Runtime>(cn, L.w)), lk, true);
              break;
            }
            const uint64_t lo = uint64_t(cn.w0), deg = uint64_t(cold_edge_cnt(cn)), hi = lo + deg;
            if (!deg) { step_or_link(L, s, IdxT(0), lk, true); break; }
            L.lo = lo;
            L.hi = hi;
            L.lk = lk;
            L.st = 1;
            if (e6p) __builtin_prefetch(e6p + ew * (lo + (deg <= AG_LIN_THRESH ? 0 : (deg >> 1))), 0, 1);
            else __builtin_prefetch(e8p + lo + (deg <= AG_LIN_THRESH ? 0 : (deg >> 1)), 0, 1);
            if (lk) prefetch_node(size_t(lk));
            break;
          }
        }
        const auto& fv = fn[size_t(L.v)];
        const IdxT lk = static_cast<IdxT>(fv.link);
        if (flat_is_inl(fv)) {
          step_or_link(L, s, em == EdgeMode::Pack20_28 ? flat_inline_trans<EdgeSpec::Pack20_28>(fv, L.w)
                           : (em == EdgeMode::Pack10_30 ? flat_inline_trans<EdgeSpec::Pack10_30>(fv, L.w) : flat_inline_trans<EdgeSpec::Runtime>(fv, L.w)), lk, true);
          break;
        }
        const uint64_t lo = uint64_t(fv.edge_begin), hi = uint64_t(fn[size_t(L.v) + 1].edge_begin);
        if (lo >= hi) { step_or_link(L, s, IdxT(0), lk, true); break; }
        L.lo = lo;
        L.hi = hi;
        L.lk = lk;
        L.st = 1;
        const uint64_t deg = hi - lo;
        if (e6p) {
          if (deg <= AG_LIN_THRESH) __builtin_prefetch(e6p + ew * lo, 0, 1);
          else {
            __builtin_prefetch(e6p + ew * (lo + (deg >> 1)), 0, 1);
            if (deg >= 64) {
              __builtin_prefetch(e6p + ew * (lo + (deg >> 2)), 0, 1);
              __builtin_prefetch(e6p + ew * (lo + deg - (deg >> 2)), 0, 1);
            }
          }
        } else __builtin_prefetch(e8p + lo + (deg <= AG_LIN_THRESH ? 0 : (deg >> 1)), 0, 1);
        if (lk) prefetch_node(size_t(lk));
        break;
      }
    }
  }

  void compute_batch_rep(const Documents& docs, const size_t* doc_ids, size_t n_batch, std::vector<IdxT>& out_rep, std::vector<size_t>& out_off) const {
    struct DI {
      const uint32_t* ptr;
      uint32_t len;
      size_t beg;
    };
    compute_batch_rep_t<false>(n_batch, [&](size_t b) { const size_t d = doc_ids[b]; return DI{docs[d], docs.lens[d], 0}; }, out_rep, out_off);
  }

  template <bool TrackLists = false, typename R1TransFn>
  void build_fast_excl_t(const PackedRep<IdxT>& rep_at_pos, const P2BitSet& has_p2, const DocsCorpusView<IdxT>* cv, const uint32_t* doc,
            uint32_t Le, size_t e_beg, size_t e_end, ExclTable& ex, R1TransFn&& r1_trans, const IdxT* doc_rep = nullptr,
            const IdxT* pre_p2_par = nullptr, const uint32_t* pre_p2_l2 = nullptr) const {
    ex.reset(Le, e_beg, e_end, TrackLists, TrackLists);
    if (!Le) return;
    const uint32_t w0 = doc[0];
    IdxT rv_prev = 0;
    uint32_t vi_prev = UINT32_MAX;
    IdxT prev_par = kNoPar;
    uint32_t prev_l2 = 0u;
    for (uint32_t i = 0; i < Le; ++i) {
      const size_t pos = e_beg + i;
      if (i + 16 < Le) prefetch_node(size_t(doc_rep ? doc_rep[i + 16] : rep_at_pos.at(pos + 16)));
      const uint32_t w = doc[i];
      if (w == w0) ex.doc0_cnt += 1;
      const IdxT u = doc_rep ? doc_rep[i] : rep_at_pos.at(pos);
      if constexpr (TrackLists) ex.doc_u_raw[i] = u;
      const uint32_t u_len = u ? uint32_t(flat_len(size_t(u))) : 0u;
      const IdxT rv = (u && u_len > i + 1u) ? clamp_len_flat(u, i + 1u) : u;
      IdxT par = kNoPar;
      uint32_t l2_raw = 0u;
      bool pos_has_p2 = false;
      if (pre_p2_par) {
        par = pre_p2_par[i];
        l2_raw = pre_p2_l2[i];
        pos_has_p2 = (par != kNoPar);
      } else if ((pos_has_p2 = has_p2.test(pos))) {
        if (prev_par != kNoPar && prev_l2 >= u_len && size_t(prev_par) + 1 < corpus_len && corpus_at_fit(cv, size_t(prev_par) + 1) == w) {
          par = static_cast<IdxT>(size_t(prev_par) + 1);
          l2_raw = prev_l2 + 1u;
        } else if (u_len == 0u) {
          const IdxT r = root_trans[w];
          if (is_p2(r)) {
            const auto& pr = p2_of(r);
            par = (size_t(pr.p0) == pos) ? pr.p1 : pr.p0;
            l2_raw = corpus_rev_lcp(cv, pos, size_t(par), 1u);
          }
        } else if (u_len <= i && rv_prev && uint32_t(flat_len(size_t(rv_prev))) >= u_len) {
          const IdxT v_min = clamp_len_flat(rv_prev, u_len);
          const IdxT dst = r1_trans(u_len, i, doc, v_min, w);
          if (is_p2(dst)) {
            const auto& pr = p2_of(dst);
            par = (size_t(pr.p0) == pos) ? pr.p1 : pr.p0;
            l2_raw = corpus_rev_lcp(cv, pos, size_t(par), uint32_t(flat_len(size_t(v_min))) + 1u);
          }
        }
      }
      const bool par_in_doc = (par != kNoPar) && (size_t(par) >= e_beg && size_t(par) < e_end);
      ex.p2_par[i] = par;
      ex.p2_l2[i] = l2_raw;
      if (ex.leaf_from == UINT32_MAX && !(u && u_len > i + 1u) && !(par != kNoPar && l2_raw > i + 1u)) ex.leaf_from = i;
      if (i > 0 && rv_prev) walk_low_occ_links<TrackLists, TrackLists>(ex, rv_prev, vi_prev, u_len, w, pos, par, l2_raw, par_in_doc);
      prev_par = par;
      prev_l2 = l2_raw;
      if (!rv) {
        ex.rep_vi[i] = UINT32_MAX;
        rv_prev = 0;
        vi_prev = UINT32_MAX;
        apply_root_low_occ_t<TrackLists>(ex, w, pos, par, par_in_doc);
        continue;
      }
      const uint32_t vi = ex.template get_node<TrackLists>(rv);
      ex.rep_vi[i] = vi;
      rv_prev = rv;
      vi_prev = vi;
      auto& nd = ex.nodes[vi];
      if (nd.any_i == UINT32_MAX) nd.any_i = i;
      if (u == rv) {
        if (u_len == i + 1u) { if (!pos_has_p2) nd.d_cstar += 1; }
        else if (u_len <= i) { if (!pos_has_p2 || (par_in_doc && pos > size_t(par))) nd.d_cstar += 1; }
      }
      nd.occ_e += 1;
    }
    finish_levelb_excl_topo<TrackLists, TrackLists>(doc, ex);
  }

  void build_fast_excl(const PackedRep<IdxT>& rep_at_pos, const P2BitSet& has_p2, const DocsCorpusView<IdxT>* cv, const uint32_t* doc,
            uint32_t Le, size_t e_beg, size_t e_end, ExclTable& ex, const IdxT* doc_rep = nullptr) const {
    build_fast_excl_t<false>(rep_at_pos, has_p2, cv, doc, Le, e_beg, e_end, ex,
      [&](uint32_t, uint32_t, const uint32_t*, IdxT v_min, uint32_t w) { return trans_flat(v_min, w); }, doc_rep);
  }

  template <bool TrackLists, bool UseBloom = TrackLists> void finish_levelb_excl_topo(const uint32_t* doc, ExclTable& ex, bool with_raw = false, uint32_t last_vi = UINT32_MAX) const {
    ex.indeg.assign(ex.nodes.size(), 0);
    const FlatNode<IdxT>* fn = flat_nodes.data();
    for (size_t vi = 0; vi < ex.nodes.size(); ++vi) {
      if (vi + 24 < ex.nodes.size()) prefetch_node_range(size_t(ex.node_keys[vi + 24]));
      const size_t key = size_t(ex.node_keys[vi]);
      IdxT p = 0;
      auto& nd = ex.nodes[vi];
      if constexpr (kIsFlat24) {
        if (key >= n_hot) {
          const auto cn = cold_nodes[key - n_hot];
          p = static_cast<IdxT>(cn.link);
          const uint32_t inl = cold_is_inl(cn), cs = cold_cstar(cn);
          const int32_t deg_full = inl ? 1 : int32_t(cold_edge_cnt(cn) - cold_has_sep(cn));
          const int32_t tot_f = inl ? int32_t(cs) : int32_t((cn.w1 >> 7) & 0xFu);
          const int32_t b1_f = inl ? int32_t(cs == 2u) : int32_t((cn.w1 >> 4) & 7u);
          const int32_t b2_f = inl ? int32_t(cs >= 3u) : int32_t((cn.w1 >> 1) & 7u);
          nd.len = cold_len(cn);
          nd.occ_full = static_cast<IdxT>(cold_occ(cn));
          nd.deg_loo += deg_full;
          nd.tot_cs_loo += tot_f;
          nd.b1_loo += b1_f;
          nd.b2_loo += b2_f;
          nd.b0_loo += deg_full - b1_f - b2_f;
          nd.cstar_full = cs;
          nd.is_inl = uint8_t(inl);
          if (!p) { nd.parent_vi = UINT32_MAX; nd.parent_len = 0; continue; }
          const uint32_t pi = ex.template get_node<UseBloom>(p);
          if (pi >= ex.indeg.size()) ex.indeg.push_back(0);
          ex.nodes[vi].parent_vi = pi;
          ex.indeg[pi] += 1;
          continue;
        }
      }
      const auto& fv = fn[key];
      p = static_cast<IdxT>(fv.link);
      const uint32_t inl = flat_is_inl(fv);
      const int32_t deg_full = inl ? 1 : int32_t(uint32_t(fn[key + 1].edge_begin - fv.edge_begin) - flat_has_sep(fv));
      int32_t tot_f, b1_f, b2_f;
      if constexpr (kIsFlat24) {
        nd.len = __builtin_expect(fv.len16 != 0xFFFFu, 1) ? uint32_t(fv.len16) : ov_get(key, kOvLen);
        nd.occ_full = static_cast<IdxT>(fv.occ_flags & 0x3FFFFFFFu);
        nd.cstar_full = __builtin_expect(fv.cstar16 != 0xFFFFu, 1) ? uint32_t(fv.cstar16) : ov_get(key, kOvCstar);
        if (inl) {
          tot_f = int32_t(fv.inl.tot_cs16);
          b1_f = int32_t(tot_f == 2);
          b2_f = int32_t(tot_f >= 3);
        }
        else {
          tot_f = int32_t(fv.full.tot_cs);
          b1_f = int32_t(__builtin_expect(fv.full.b1_16 != 0xFFFFu, 1) ? uint32_t(fv.full.b1_16) : ov_get(key, kOvB1));
          b2_f = int32_t(__builtin_expect(fv.full.b2_16 != 0xFFFFu, 1) ? uint32_t(fv.full.b2_16) : ov_get(key, kOvB2));
        }
      } else {
        nd.len = uint32_t(fv.len);
        nd.occ_full = fv.occ;
        nd.cstar_full = fv.cstar & 0x3FFFFFFFu;
        tot_f = int32_t(fv.tot_cs);
        if (inl) { b1_f = int32_t(tot_f == 2); b2_f = int32_t(tot_f >= 3); }
        else { b1_f = int32_t(fv.bk.b1); b2_f = int32_t(fv.bk.b2); }
      }
      nd.deg_loo += deg_full;
      nd.tot_cs_loo += tot_f;
      nd.b1_loo += b1_f;
      nd.b2_loo += b2_f;
      nd.b0_loo += deg_full - b1_f - b2_f;
      nd.is_inl = uint8_t(inl);
      if (!p) { nd.parent_vi = UINT32_MAX; nd.parent_len = 0; continue; }
      const uint32_t pi = ex.template get_node<UseBloom>(p);
      if (pi >= ex.indeg.size()) ex.indeg.push_back(0);
      ex.nodes[vi].parent_vi = pi;
      ex.indeg[pi] += 1;
    }
    const size_t n_nodes = ex.nodes.size();
    ExclNode* nds = ex.nodes.data();
    if (with_raw) ex.raw_nodes.resize(n_nodes);
    for (uint32_t vi = 0; vi < n_nodes; ++vi) {
      const uint32_t pi = nds[vi].parent_vi;
      if (pi != UINT32_MAX) nds[vi].parent_len = nds[pi].len;
      if (!ex.indeg[vi]) ex.queue.push_back(vi);
    }
    for (size_t qi = 0; qi < ex.queue.size(); ++qi) {
      const uint32_t vi = ex.queue[qi], pi = nds[vi].parent_vi;
      if (pi == UINT32_MAX) continue;
      nds[pi].occ_e += nds[vi].occ_e;
      if (nds[pi].any_i == UINT32_MAX) nds[pi].any_i = nds[vi].any_i;
      if (with_raw) ex.for_raw_edges(vi, [&](uint32_t tok, uint32_t cnt) { ex.add_raw_next(pi, tok, cnt); });
      if (--ex.indeg[pi] == 0) ex.queue.push_back(pi);
    }
    if (with_raw) {
      for (size_t vi = 0; vi < n_nodes; ++vi) ex.raw_nodes[vi].eff_e = (ex.excl_len > 1u) ? nds[vi].occ_e : 0u;
      if (ex.excl_len > 1u) for (uint32_t vi = last_vi; vi != UINT32_MAX; vi = nds[vi].parent_vi) ex.raw_nodes[vi].eff_e -= 1u;
    }
    for (size_t vi = 0; vi < n_nodes; ++vi) {
      if (uint64_t(nds[vi].occ_e) >= uint64_t(nds[vi].occ_full)) {
        nds[vi].dead = 1;
        const uint32_t pi = nds[vi].parent_vi;
        if (pi != UINT32_MAX) nds[pi].d_cstar += 1;
      }
    }
    for (size_t vi = 0; vi < n_nodes; ++vi) {
      const auto& nd = nds[vi];
      if (!nd.dead && nd.d_cstar == 0) continue;
      if (nd.parent_vi == UINT32_MAX && nd.any_i != UINT32_MAX) {
        const uint32_t w = doc[nd.any_i];
        if (root_trans[w] == ex.node_keys[vi]) {
          if constexpr (TrackLists) { if (nd.dead) ex.lost_vocab += 1; }
          const uint32_t cs0 = root_cs[w];
          const uint32_t cs1 = nd.dead ? 0u : (nd.len != 1u ? 1u : (nd.cstar_full > nd.d_cstar ? nd.cstar_full - nd.d_cstar : 0u));
          if (cs1 != cs0) { ex.set_uni_cs_loo(w, cs1); ex.lost_c1 += cs0 - cs1; }
        }
      }
      const uint32_t L = nd.len;
      if (L < 2u || nd.any_i == 0 || nd.any_i == UINT32_MAX) continue;
      const uint32_t Lp = nd.parent_len;
      uint32_t vvi = ex.rep_vi[nd.any_i - 1];
      while (vvi != UINT32_MAX && nds[vvi].len > L - 1u) vvi = nds[vvi].parent_vi;
      if (!nd.dead) {
        if (vvi != UINT32_MAX && nds[vvi].len == L - 1u) {
          const uint64_t before = nd.cstar_full, after = before > nd.d_cstar ? before - nd.d_cstar : 0ULL;
          apply_cstar_delta_inplace(nds[vvi], before, after);
          if constexpr (TrackLists) {
            const uint8_t b0 = uint8_t(before < 3u ? before : 3u), a0 = uint8_t(after < 3u ? after : 3u);
            if (b0 != a0) ex.push_cstar_edge(vvi, doc[nd.any_i], b0, a0);
          }
        }
      } else {
        const uint32_t dst_cstar = nd.cstar_full;
        while (vvi != UINT32_MAX && nds[vvi].len >= Lp) {
          auto& vnd = nds[vvi];
          vnd.deg_loo -= 1;
          const uint64_t before = (vnd.len + 1u == L) ? uint64_t(dst_cstar) : 1ULL;
          apply_cstar_delta_inplace(vnd, before, 0ULL);
          if constexpr (TrackLists) {
            ex.push_dead_edge(vvi, doc[nd.any_i]);
            const uint8_t b0 = uint8_t(before < 3u ? before : 3u);
            if (b0) ex.push_cstar_edge(vvi, doc[nd.any_i], b0, 0u);
          }
          vvi = vnd.parent_vi;
        }
      }
    }
  }

  // ---- [5.5] LOO Batch Walk, Discount Fitting & Raw Counts ----
  struct LooDocCtx {
    const PackedRep<IdxT>* rep = nullptr;
    const DocsCorpusView<IdxT>* cv = nullptr;
    const uint32_t* doc = nullptr;
    uint32_t Le = 0;
    size_t beg = 0, end = 0;
    ExclTable* ex = nullptr;
    const IdxT* doc_rep = nullptr;
  };

  struct LooWalkState {
    uint32_t v_vi = UINT32_MAX, l_rep = 0, prev_l_leaf = 0;
    bool prev_leaf_live = false;
    size_t prev_par_pos = 0;
  };

  struct LooStepHit {
    uint32_t vi, k, lo, deg, tot, c, target_vi, l2_raw_i;
    IdxT v, dst_n3, par_i;
    bool live, via_p2, par_i_cross;
    const ExclNode& vnd;
  };

  [[gnu::always_inline]] inline void advance_loo_walk_state(const ExclTable& ex, LooWalkState& ws, uint32_t i) const {
    const ExclNode* nds = ex.nodes.data();
    const IdxT par_i = ex.p2_par[i];
    const bool pc = (par_i != kNoPar) && !ex.is_excl_leaf(size_t(par_i));
    uint32_t cvi = ex.rep_vi[i];
    while (cvi != UINT32_MAX && nds[cvi].dead) cvi = nds[cvi].parent_vi;
    ws = {cvi, (cvi != UINT32_MAX) ? std::min<uint32_t>(nds[cvi].len, i + 1u) : 0u, pc ? std::min<uint32_t>(ex.p2_l2[i], i + 1u) : 0u, pc, pc ? size_t(par_i) : 0};
  }

  template <bool NeedKeys, typename GetURaw, typename Visitor>
  [[gnu::always_inline]] inline void walk_loo_rep_step(
      const ExclTable& ex, const LooWalkState& ws, uint32_t i, uint32_t y,
      const DocsCorpusView<IdxT>* cv, GetURaw&& get_u_raw, Visitor&& vis) const {
    const ExclNode* nds = ex.nodes.data();
    const uint32_t cur_vi = ex.rep_vi[i], l2_raw_i = ex.p2_l2[i];
    const IdxT par_i = ex.p2_par[i];
    const bool par_i_cross = (par_i != kNoPar) && !ex.is_excl_leaf(size_t(par_i));
    if (ws.prev_leaf_live && ws.prev_l_leaf > ws.l_rep)
      if (const uint32_t nl = (ws.prev_par_pos + 1 < corpus_len) ? corpus_at_fit(cv, ws.prev_par_pos + 1) : V; nl < V)
        vis.on_leaf(ws.l_rep + 1u, ws.prev_l_leaf, y == nl, ws.prev_par_pos + 1);
    const uint32_t cur_rep_len = cur_vi != UINT32_MAX ? nds[cur_vi].len : 0u;
    uint32_t vi = ws.v_vi, k = ws.l_rep, dst_vi = cur_vi, u_raw_len = UINT32_MAX;
    IdxT u_raw = IdxT(0);
    while (vi != UINT32_MAX && k) {
      const auto& vnd = nds[vi];
      const IdxT v = NeedKeys ? ex.node_keys[vi] : IdxT(0);
      const uint32_t pvi = vnd.parent_vi, lo = vnd.parent_len + 1u, vlen = vnd.len, target_len = vlen + 1u;
      const bool is_cont = (vlen == k);
      const uint32_t hi = is_cont ? (k - 1u) : k;
      if constexpr (NeedKeys) vis.on_node(v, lo, k);
      uint32_t target_vi = UINT32_MAX;
      IdxT dst_n3 = IdxT(0);
      bool live = false, via_p2 = false;
      if (cur_vi != UINT32_MAX && target_len <= cur_rep_len) {
        while (dst_vi != UINT32_MAX && nds[dst_vi].parent_len >= target_len) dst_vi = nds[dst_vi].parent_vi;
        if ((target_vi = dst_vi) != UINT32_MAX) {
          if constexpr (NeedKeys) dst_n3 = ex.node_keys[target_vi];
          live = !nds[target_vi].dead;
        }
      } else {
        bool hit_raw = false;
        if (!is_cont && vlen > k) {
          if (u_raw_len == UINT32_MAX) {
            u_raw = get_u_raw();
            u_raw_len = u_raw ? uint32_t(flat_len(size_t(u_raw))) : 0u;
          }
          if (u_raw && target_len <= u_raw_len) {
            const IdxT cl = clamp_len_flat(u_raw, target_len);
            if constexpr (NeedKeys) dst_n3 = cl;
            target_vi = ex.find_vi_direct(cl);
            live = (target_vi == UINT32_MAX) || !nds[target_vi].dead;
            hit_raw = true;
          }
        }
        if (!hit_raw && par_i_cross && target_len <= l2_raw_i) { live = true; via_p2 = true; }
      }
      const uint32_t deg = vnd.deg_loo > 0 ? uint32_t(vnd.deg_loo) : 0u;
      const uint32_t tot = (is_cont && vnd.tot_cs_loo > 0) ? uint32_t(vnd.tot_cs_loo) : 0u;
      uint32_t c = 0u;
      if (tot && live) {
        if (via_p2) c = (size_t(par_i) == size_t(k)) ? 0u : 1u;
        else if (target_vi != UINT32_MAX) {
          const auto& tnd = nds[target_vi];
          c = (tnd.len != k + 1u) ? 1u : (tnd.cstar_full > tnd.d_cstar ? tnd.cstar_full - tnd.d_cstar : 0u);
        }
      }
      const LooStepHit h{vi, k, lo, deg, tot, c, target_vi, l2_raw_i, v, dst_n3, par_i, live, via_p2, par_i_cross, vnd};
      if (is_cont) vis.on_cont(h);
      else if constexpr (NeedKeys) vis.on_non_cont(h);
      if (lo <= hi && deg) vis.on_unif(lo, hi, h);
      vi = pvi;
      k = vnd.parent_len;
    }
  }

  template <typename KernT = int> struct LooOptSink {
    const Discounts* fp = nullptr;
    KernT* kern = nullptr;
    double* acc_nats = nullptr;
    double* __restrict__ acc_g = nullptr;
    double* __restrict__ acc_H = nullptr;
    double* __restrict__ acc_H_gn_diag = nullptr;
    uint64_t* __restrict__ peel_cnt = nullptr;
  };

  template <int Mode, bool NeedLog = false, typename KernT = int, typename EmitTok = int>
  [[gnu::noinline]] void walk_doc_loo_core(const LooDocCtx& ctx, const LooOptSink<KernT>& sink, EmitTok&& emit_tok) const {
    ExclTable& ex = *ctx.ex;
    const uint32_t* doc = ctx.doc;
    const uint32_t Le = ctx.Le;
    const size_t e_beg = ctx.beg;
    const uint64_t fold_tokens = total_tokens > Le ? total_tokens - Le : 0, fold_conts = tot_c1 > ex.lost_c1 ? tot_c1 - ex.lost_c1 : 0;
    const double inv_fold_conts = fold_conts ? (1.0 - kUnigramEps) / double(fold_conts) : 0.0, eps_over_V = kUnigramEps / double(V);
    const double* __restrict__ inv_p = inv2049_tbl();
    auto finv = [&](uint32_t x) __attribute__((always_inline)) -> double {
      return __builtin_expect(x <= 2048u, 1) ? inv_p[x] : (1.0 / double(x));
    };
    double* __restrict__ acc_g = sink.acc_g;
    double* __restrict__ acc_H = sink.acc_H;
    uint64_t* __restrict__ peel_cnt = sink.peel_cnt;
    struct LayBuf {
      Layer stk[64];
      uint32_t dstk[64];
      uint32_t cnt = 0;
      bool spilled = false;
      [[gnu::always_inline]] void push(ExclTable& e, bool save_d, const Layer& L, uint32_t dn) {
        if (!spilled && cnt < 64) { stk[cnt] = L; if (save_d) dstk[cnt] = dn; ++cnt; return; }
        if (!spilled) {
          e.tmp_vec.assign(stk, stk + cnt);
          if (save_d) e.tmp_dvec.assign(dstk, dstk + cnt);
          spilled = true;
        }
        e.tmp_vec.push_back(L);
        if (save_d) e.tmp_dvec.push_back(dn);
        ++cnt;
      }
      const Layer* lays(const ExclTable& e) const { return spilled ? e.tmp_vec.data() : stk; }
      const uint32_t* denoms(const ExclTable& e) const { return spilled ? e.tmp_dvec.data() : dstk; }
    };
    LooWalkState ws;
    for (uint32_t i = 0; i < Le; ++i) {
      const uint32_t y = doc[i];
      if (i == 0) {
        if constexpr (Mode == 0 || Mode == 3 || NeedLog) {
          const IdxT r = root_trans[y];
          const uint64_t cnt = r ? uint64_t(occ_any(r)) : 0;
          const double p0 = empirical_base(cnt > ex.doc0_cnt ? double(cnt - ex.doc0_cnt) : 0.0, double(fold_tokens));
          if constexpr (Mode == 0) emit_tok(p0, nullptr, nullptr, 0u);
          else if constexpr (Mode == 3) emit_tok(0u, p0, 1.0);
          else *sink.acc_nats += fast_neg_ln(p0);
        }
      } else {
        const uint32_t rcs_v = ex.lost_c1 ? ex.get_uni_cs_loo(y) : 0, rcs = rcs_v ? rcs_v - 1u : root_cs[y];
        const double q = fold_conts ? (inv_fold_conts * double(rcs) + eps_over_V) : (1.0 / double(V));
        auto get_u_raw = [&]() __attribute__((always_inline)) {
          return ctx.doc_rep ? ctx.doc_rep[i] : ctx.rep->at(e_beg + i);
        };
        auto peel_unif = [&](uint32_t lo_o, uint32_t hi_o, size_t bin) __attribute__((always_inline)) {
          const uint32_t hi_e = Discounts::cap_hi(lo_o, hi_o);
          if constexpr (NeedLog) *sink.acc_nats += fast_neg_ln(sink.fp->product(lo_o - 1, hi_e - 1, bin));
          auto add_p = [&](uint32_t ord, uint32_t tc) {
            const size_t pid = Discounts::pidx(ord, bin, 0);
            if constexpr (Mode == 1) acc_g[pid] -= double(tc) * sink.fp->inv_d0[bin][ord];
            else peel_cnt[pid] += uint64_t(tc);
          };
          for (uint32_t l = lo_o, hl = std::min<uint32_t>(hi_e, Discounts::k_ord - 1); l <= hl; ++l) add_p(l, 1u);
          if (hi_e >= Discounts::k_ord) add_p(Discounts::k_ord, hi_e - std::max<uint32_t>(lo_o, Discounts::k_ord) + 1u);
        };
        Affine chain;
        LayBuf buf;
        struct WalkVis {
          const CompactModel& m;
          ExclTable& ex;
          Affine& ch;
          LayBuf& buf;
          const LooOptSink<KernT>& sink;
          double* __restrict__ ag;
          double* __restrict__ aH;
          uint64_t* __restrict__ pc;
          decltype(finv)& inv;
          decltype(peel_unif)& pu;
          [[gnu::always_inline]] void on_leaf(uint32_t lo, uint32_t hi, bool live, size_t) const {
            if constexpr (Mode == 3) ch.append(eval_unif_interval(m.discounts, lo, hi, 1u, live));
            else if (Mode != 0 && buf.cnt == 0 && !live) pu(lo + 1u, hi + 1u, 0u);
            else buf.push(ex, Mode == 0, {lo + 1u, hi + 1u, live ? 1u : 0u, 0u, 0u, 0u, live ? 1.0 : 0.0}, live ? 1u : 0u);
          }
          [[gnu::always_inline]] void on_cont(const LooStepHit& h) const {
            if (!h.tot) return;
            const size_t bin = Discounts::rbin(h.tot);
            const uint32_t b0 = uint32_t(h.vnd.b0_loo), b1 = uint32_t(h.vnd.b1_loo), b2 = uint32_t(h.vnd.b2_loo);
            if constexpr (Mode == 3) {
              ch.append(eval_cont_layer(m.discounts.at(h.k + 1u, bin), h.c, b0, b1, b2, inv(h.tot)));
              return;
            }
            const uint32_t ko = std::min(h.k + 1u, Discounts::k_ord);
            if (Mode == 0 || buf.cnt != 0 || h.c != 0u) {
              buf.push(ex, Mode == 0, {0u, (uint32_t(bin) << 8) | ko, h.c, b0, b1, b2, inv(h.tot)}, h.tot);
              return;
            }
            const size_t bi = Discounts::pidx(ko, bin, 0);
            if constexpr (Mode == 2) if (uint32_t(b0 != 0) + uint32_t(b1 != 0) + uint32_t(b2 != 0) == 1u) {
              const size_t r = b0 ? 0u : (b1 ? 1u : 2u);
              if constexpr (NeedLog) *sink.acc_nats += fast_neg_ln(double(b0 ? b0 : (b1 ? b1 : b2)) * sink.fp->d[bin][ko][r] * inv(h.tot));
              pc[bi + r] += 1ULL;
              return;
            }
            const auto& dk = sink.fp->d[bin][ko];
            const double s_num = double(b0) * dk[0] + double(b1) * dk[1] + double(b2) * dk[2];
            if constexpr (NeedLog) *sink.acc_nats += fast_neg_ln(s_num * inv(h.tot));
            if (s_num > kProbFloor) {
              const double inv_s = 1.0 / s_num, u0 = b0 ? double(b0) * inv_s : 0.0, u1 = b1 ? double(b1) * inv_s : 0.0, u2 = b2 ? double(b2) * inv_s : 0.0;
              if (b0) ag[bi] -= u0;
              if (b1) ag[bi + 1] -= u1;
              if (b2) ag[bi + 2] -= u2;
              if constexpr (Mode == 2) {
                double* H0 = aH + bi * kNP;
                double* H1 = H0 + kNP;
                double* H2 = H1 + kNP;
                if (b0) {
                  H0[bi] += u0 * u0;
                  if (b1) H0[bi + 1] += u0 * u1;
                  if (b2) H0[bi + 2] += u0 * u2;
                }
                if (b1) { H1[bi + 1] += u1 * u1; if (b2) H1[bi + 2] += u1 * u2; }
                if (b2) H2[bi + 2] += u2 * u2;
              }
            }
          }
          [[gnu::always_inline]] void on_unif(uint32_t lo, uint32_t hi, const LooStepHit& h) const {
            if constexpr (Mode == 3) {
              ch.append(eval_unif_interval(m.discounts, lo, hi, h.deg, h.live));
              return;
            }
            const size_t bin = Discounts::rbin(h.deg);
            if (Mode != 0 && buf.cnt == 0 && !h.live) pu(lo + 1u, hi + 1u, bin);
            else buf.push(ex, Mode == 0, {lo + 1u, hi + 1u, h.live ? 1u : 0u, uint32_t(bin), 0u, 0u, h.live ? inv(h.deg) : 0.0}, h.live ? h.deg : 0u);
          }
        };
        walk_loo_rep_step<false>(ex, ws, i, y, ctx.cv, get_u_raw, WalkVis{*this, ex, chain, buf, sink, acc_g, acc_H, peel_cnt, finv, peel_unif});
        if constexpr (Mode == 3) emit_tok(i, chain.apply(q), chain.keep);
        else if constexpr (Mode == 0) emit_tok(q, buf.lays(ex), buf.denoms(ex), buf.cnt);
        else if (buf.cnt == 0) { if constexpr (NeedLog) *sink.acc_nats += fast_neg_ln(q); }
        else if constexpr (Mode == 1) sink.kern->eval_token(q, buf.lays(ex), buf.cnt, *sink.acc_nats, acc_g);
        else sink.kern->eval_token(q, buf.lays(ex), buf.cnt, *sink.acc_nats, acc_g, acc_H, sink.acc_H_gn_diag);
      }
      advance_loo_walk_state(ex, ws, i);
    }
  }

  struct SubsetRep {
    std::vector<IdxT> data;
    std::vector<size_t> off;
    void clear() { std::vector<IdxT>().swap(data); std::vector<size_t>().swap(off); }
    inline const IdxT* ptr_of(size_t d) const {
      return (!off.empty() && off[d] != SIZE_MAX) ? (data.data() + off[d]) : nullptr;
    }
  };

  void build_subset_rep(const Documents& docs, const std::vector<size_t>& sel, SubsetRep& out, int n_threads) const {
    out.clear();
    if (sel.empty()) return;
    out.off.assign(docs.size(), SIZE_MAX);
    size_t tot = 0;
    for (size_t d : sel) { out.off[d] = tot; tot += docs.lens[d]; }
    out.data.resize(tot);
    const size_t n_sel = sel.size(), chunk = (V <= 512) ? 16u : 32u;
    const int nt = worker_count((n_sel + chunk - 1) / chunk, n_threads);
    std::atomic<size_t> nxt{0};
    parallel_for(size_t(nt), nt, [&](size_t, size_t, int) {
      std::vector<IdxT> brep;
      std::vector<size_t> boff;
      for (;;) {
        const size_t i0 = nxt.fetch_add(chunk, std::memory_order_relaxed);
        if (i0 >= n_sel) break;
        const size_t i1 = std::min(n_sel, i0 + chunk), nb = i1 - i0;
        compute_batch_rep(docs, sel.data() + i0, nb, brep, boff);
        for (size_t k = 0; k < nb; ++k) {
          const size_t d = sel[i0 + k];
          const uint32_t Le = docs.lens[d];
          if (Le) std::memcpy(out.data.data() + out.off[d], brep.data() + boff[k], Le * sizeof(IdxT));
        }
      }
    });
  }

  template <bool CorpusDocs, typename InitFn, typename WorkerFn>
  void run_loo_batches_t(const Documents* docs, const PackedRep<IdxT>& rep_at_pos, const P2BitSet& has_p2,
                         const DocsCorpusView<IdxT>* cv, const std::vector<size_t>* doc_list, int n_threads,
                         const SubsetRep* sub_rep, InitFn&& on_init, WorkerFn&& on_worker) const {
    const size_t n_items = doc_list ? doc_list->size() : docs->size();
    if (!n_items) return;
    std::shared_lock<std::shared_mutex> rep_lk(rep_mu, std::defer_lock);
    if constexpr (CorpusDocs) rep_lk.lock();
    const bool online_rep = !flat_nodes.empty() && (CorpusDocs ? !has_cached_rep() : (rep_at_pos.n == 0 && sub_rep == nullptr));
    const size_t chunk = CorpusDocs
      ? std::max<size_t>(1u, std::min<size_t>(online_rep ? 16u : 4u, n_items / std::max<size_t>(1u, size_t(n_threads) * 8u)))
      : (online_rep ? 16u : ((V <= 512) ? 2u : 8u));
    const int nt = CorpusDocs ? n_threads : worker_count((n_items + chunk - 1) / chunk, n_threads);
    on_init(nt);
    std::atomic<size_t> next_it{0};
    parallel_for(size_t(nt), nt, [&](size_t, size_t, int tid) {
      ExclTable ex;
      std::vector<IdxT> brep, bpar;
      std::vector<uint32_t> bl2, doc_buf;
      std::vector<size_t> boff, bdocs_idx;
      struct BDoc {
        std::vector<uint32_t> doc;
        size_t beg = 0, end = 0, idx = 0;
      };
      struct DI {
        const uint32_t* ptr;
        uint32_t len;
        size_t beg;
      };
      std::vector<BDoc> bdocs(CorpusDocs && online_rep ? 16 : 0);
      auto dummy_r1 = [](uint32_t, uint32_t, const uint32_t*, IdxT, uint32_t) -> IdxT { return IdxT(0); };
      on_worker(tid, [&](auto&& on_doc, auto&& on_chunk) __attribute__((always_inline)) {
        for (size_t i0; (i0 = next_it.fetch_add(chunk, std::memory_order_relaxed)) < n_items; on_chunk()) {
          const size_t i1 = std::min(n_items, i0 + chunk), nb = i1 - i0;
          if constexpr (CorpusDocs) if (online_rep) {
            for (size_t k = i0; k < i1;) {
              size_t sub_nb = 0, btoks = 0;
              while (k < i1 && sub_nb < 16u && (sub_nb == 0 || btoks + size_t(doc_starts[(*doc_list)[k] + 1] - doc_starts[(*doc_list)[k]] - 1) <= 65536u)) {
                const size_t d = (*doc_list)[k], beg = doc_starts[d] + 1, end = doc_starts[d + 1];
                if (beg < end) {
                  auto& bd = bdocs[sub_nb++];
                  bd.beg = beg;
                  bd.end = end;
                  bd.idx = k;
                  doc_view(beg, end, bd.doc);
                  btoks += end - beg;
                }
                ++k;
              }
              if (!sub_nb) continue;
              compute_batch_rep_t<true>(sub_nb, [&](size_t b) { return DI{bdocs[b].doc.data(), uint32_t(bdocs[b].end - bdocs[b].beg), bdocs[b].beg}; }, brep, boff, &bpar, &bl2);
              for (size_t b = 0; b < sub_nb; ++b) {
                auto& bd = bdocs[b];
                const uint32_t Le = uint32_t(bd.end - bd.beg);
                const size_t o = boff[b];
                build_fast_excl_t<false>(rep_at_pos, has_p2, nullptr, bd.doc.data(), Le, bd.beg, bd.end, ex, dummy_r1, brep.data() + o, bpar.data() + o, bl2.data() + o);
                on_doc(bd.idx, LooDocCtx{&rep_at_pos, nullptr, bd.doc.data(), Le, bd.beg, bd.end, &ex, brep.data() + o});
                if (bd.doc.capacity() > 32768) std::vector<uint32_t>().swap(bd.doc);
              }
              if (brep.capacity() > 98304) {
                std::vector<IdxT>().swap(brep);
                std::vector<IdxT>().swap(bpar);
                std::vector<uint32_t>().swap(bl2);
              }
            }
            continue;
          }
          if constexpr (!CorpusDocs) if (online_rep) {
            bdocs_idx.resize(nb);
            for (size_t k = 0; k < nb; ++k) bdocs_idx[k] = doc_list ? (*doc_list)[i0 + k] : (i0 + k);
            compute_batch_rep(*docs, bdocs_idx.data(), nb, brep, boff);
          }
          for (size_t k = 0; k < nb; ++k) {
            const size_t ii = i0 + k, d = doc_list ? (*doc_list)[ii] : ii;
            const size_t beg = CorpusDocs ? (doc_starts[d] + 1) : docs->corpus_begin(d);
            const uint32_t Le = CorpusDocs ? uint32_t(doc_starts[d + 1] - beg) : docs->lens[d];
            if (!Le) continue;
            const size_t end = beg + Le;
            const uint32_t* doc = CorpusDocs ? doc_view(beg, end, doc_buf) : (*docs)[d];
            const IdxT* drep = (!CorpusDocs && sub_rep) ? sub_rep->ptr_of(d) : ((!CorpusDocs && online_rep) ? (brep.data() + boff[k]) : nullptr);
            build_fast_excl(rep_at_pos, has_p2, CorpusDocs ? nullptr : cv, doc, Le, beg, end, ex, drep);
            on_doc(ii, LooDocCtx{&rep_at_pos, CorpusDocs ? nullptr : cv, doc, Le, beg, end, &ex, drep});
          }
        }
      });
    });
  }

  PartTape extract_part_tape(const Documents& docs, const PackedRep<IdxT>& rep_at_pos, const P2BitSet& has_p2,
               const DocsCorpusView<IdxT>* cv, const std::vector<size_t>* doc_list, int n_threads, const SubsetRep* sub_rep = nullptr) const {
    PartTape out;
    if (!(doc_list ? doc_list->size() : docs.size()) || !total_tokens) return out;
    std::vector<size_t> tok_parts;
    run_loo_batches_t<false>(&docs, rep_at_pos, has_p2, cv, doc_list, n_threads, sub_rep,
      [&](int nt) { out.parts.resize(size_t(nt)); tok_parts.assign(size_t(nt), 0); },
      [&](int tid, auto&& run_loop) {
        auto& pt = out.parts[size_t(tid)];
        size_t ttok = 0;
        run_loop([&](size_t, const LooDocCtx& ctx) {
          ttok += ctx.Le;
          walk_doc_loo_core<0>(ctx, LooOptSink<>{}, [&](double q, const Layer* lays, const uint32_t* denoms, uint32_t m_lay) {
            if (!m_lay) pt.const_nats += static_cast<long double>(fast_neg_ln(q));
            else pt.push_tok(q, lays, denoms, m_lay, true);
          });
        }, []() {});
        tok_parts[size_t(tid)] = ttok;
      });
    for (size_t t : tok_parts) out.total_tokens += t;
    return out;
  }

  template <bool NeedHess, bool NeedLog = true> ExactEval stream_eval(const Documents& docs, const PackedRep<IdxT>& rep_at_pos, const P2BitSet& has_p2,
             const DocsCorpusView<IdxT>* cv, const std::array<double, kNP>& p, int n_threads, const std::vector<size_t>* doc_list = nullptr,
             double tau_H = 0.0, const SubsetRep* sub_rep = nullptr) const {
    const Discounts fp(p);
    constexpr size_t nsq = kNP * kNP;
    struct Acc {
      long double nats = 0.0L;
      double nats_buf = 0.0;
      std::array<double, kNP> g_buf{}, H_gn_diag{};
      std::array<long double, kNP> g{};
      std::vector<double> H_buf;
      std::vector<long double> H_ex;
      std::array<uint64_t, kNP> peel_cnt{};
      void init() { if constexpr (NeedHess) { H_buf.assign(nsq, 0.0); H_ex.assign(nsq, 0.0L); } }
      inline void flush_g() {
        nats += static_cast<long double>(nats_buf);
        nats_buf = 0.0;
        for (size_t a = 0; a < kNP; ++a) { g[a] += static_cast<long double>(g_buf[a]); g_buf[a] = 0.0; }
      }
      inline void flush_H() { for (size_t t = 0; t < nsq; ++t) { H_ex[t] += static_cast<long double>(H_buf[t]); H_buf[t] = 0.0; } }
    };
    std::vector<Acc> accs;
    run_loo_batches_t<false>(&docs, rep_at_pos, has_p2, cv, doc_list, n_threads, sub_rep,
      [&](int nt) { accs.resize(size_t(nt)); for (auto& a : accs) a.init(); },
      [&](int tid, auto&& run_loop) {
        auto& acc = accs[size_t(tid)];
        auto kern = [&]() { if constexpr (NeedHess) return ChainExactKernel<true, NeedLog, true, false>(fp, tau_H); else return ChainGradOnlyKernel<true, NeedLog>(fp); }();
        LooOptSink<decltype(kern)> sink{&fp, &kern, &acc.nats_buf, acc.g_buf.data(), NeedHess ? acc.H_buf.data() : nullptr, NeedHess ? acc.H_gn_diag.data() : nullptr,
                                        NeedHess ? acc.peel_cnt.data() : nullptr};
        uint32_t c_cnt = 0;
        run_loop([&](size_t, const LooDocCtx& ctx) {
          if constexpr (NeedHess) walk_doc_loo_core<2, NeedLog>(ctx, sink, 0);
          else walk_doc_loo_core<1, NeedLog>(ctx, sink, 0);
        }, [&]() { acc.flush_g(); if constexpr (NeedHess) if (++c_cnt >= 64u) { acc.flush_H(); c_cnt = 0; } });
        if constexpr (NeedHess) if (c_cnt) acc.flush_H();
      });
    ExactEval out;
    out.init(NeedHess);
    long double total_nats = 0.0L;
    std::array<long double, kNP> g_tot{};
    std::vector<long double> h_raw(NeedHess ? nsq : 0, 0.0L);
    std::array<uint64_t, kNP> peel_tot{};
    for (const auto& acc : accs) {
      total_nats += acc.nats;
      for (size_t a = 0; a < kNP; ++a) {
        g_tot[a] += acc.g[a];
        if constexpr (NeedHess) { out.H_gn_diag[a] += acc.H_gn_diag[a]; peel_tot[a] += acc.peel_cnt[a]; }
      }
      if constexpr (NeedHess) for (size_t t = 0; t < nsq; ++t) h_raw[t] += acc.H_ex[t];
    }
    out.pure_bits = total_nats * static_cast<long double>(kInvLn2);
    out.obj_nats = total_nats;
    for (size_t a = 0; a < kNP; ++a) {
      if constexpr (NeedHess) if (peel_tot[a]) {
        const long double cnt_ld = static_cast<long double>(peel_tot[a]), iv = static_cast<long double>(fp.inv_d[(a / 3) % Discounts::n_bins][(a / (Discounts::n_bins * 3)) + 2u][a % 3]);
        g_tot[a] -= cnt_ld * iv;
        h_raw[a * kNP + a] += cnt_ld * iv * iv;
      }
      out.g[a] = double(g_tot[a]);
      if constexpr (NeedHess) {
        out.H_ex[a * kNP + a] = double(h_raw[a * kNP + a]);
        for (size_t b = a + 1; b < kNP; ++b) out.H_ex[a * kNP + b] = out.H_ex[b * kNP + a] = double(h_raw[a * kNP + b] + h_raw[b * kNP + a]);
      }
    }
    add_regularization(p, out, NeedHess);
    return out;
  }

  DiscountBuckets count_raw_edges(uint64_t lo, uint64_t hi) const {
    uint32_t once = 0, three_plus = 0;
    for_flat_edges(lo, hi, [&](uint64_t, uint32_t, IdxT dst) {
      once += is_leaf(dst);
      three_plus += size_t(dst) < n_states;
    });
    return {once, uint32_t(hi - lo) - once - three_plus, three_plus};
  }

  inline DiscountBuckets raw_buckets(uint64_t hi, uint32_t degree, uint64_t total) const {
    if (total == degree) return {degree, 0, 0};
    if (degree == 1) return {0, uint32_t(total == 2), uint32_t(total >= 3)};
    const uint64_t lo = hi - degree;
    if (degree < kWideRow) return count_raw_edges(lo, hi);
    // Disjoint wide rows have distinct floor(lo / kWideRow). All writers publish the same pair.
    uint64_t* slot = &top_counts[size_t(lo) / kWideRow];
    const uint64_t packed = __atomic_load_n(slot, __ATOMIC_RELAXED);
    if (packed) {
      const uint32_t once = uint32_t(packed - 1), three_plus = uint32_t(packed >> 32);
      return {once, degree - once - three_plus, three_plus};
    }
    const auto b = count_raw_edges(lo, hi);
    __atomic_store_n(slot, (uint64_t(b.three_plus) << 32) | (b.once + 1u), __ATOMIC_RELAXED);
    return b;
  }

  template <EdgeSpec ES>
  void build_excl_table_t(const uint32_t* excl, uint32_t Le, ExclTable& ex, size_t known_beg, size_t known_end, uint32_t leaf_from, bool with_raw = false) const {
    ex.reset(Le, known_beg, known_end, false, true);
    ex.leaf_from = leaf_from;
    if (!Le) return;
    const Statistics<false> full{*this, nullptr};
    Cursor st;
    IdxT rv_prev = 0;
    uint32_t vi_prev = UINT32_MAX;
    const uint32_t w0 = excl[0];
    const bool has_pos = (known_beg < known_end);
    for (uint32_t i = 0; i < Le; ++i) {
      const uint32_t w = excl[i];
      ex.uni_cnt.upsert(w) += 1;
      if (w == w0) ex.doc0_cnt += 1;
      if (with_raw && vi_prev != UINT32_MAX) ex.add_raw_next(vi_prev, w, 1u);
      st.template advance_t<ES>(full, w);
      const size_t pos = known_beg + i;
      const IdxT rv = st.v3;
      const uint32_t rv_len = rv ? uint32_t(flat_len(size_t(rv))) : 0u;
      IdxT par = kNoPar;
      uint32_t l2_raw = 0u;
      if (has_pos && st.in_p2) {
        par = (st.p2_a == pos) ? static_cast<IdxT>(st.p2_b) : static_cast<IdxT>(st.p2_a);
        l2_raw = (st.l2 == i + 1u) ? corpus_rev_lcp(nullptr, pos, size_t(par), i + 1u) : st.l2;
      }
      ex.p2_par[i] = par;
      ex.p2_l2[i] = l2_raw;
      const bool par_in_doc = (par != kNoPar) && ex.is_excl_leaf(size_t(par));
      if (has_pos && i > 0 && rv_prev) walk_low_occ_links<false, true>(ex, rv_prev, vi_prev, rv_len, w, pos, par, l2_raw, par_in_doc);
      if (!rv) {
        ex.rep_vi[i] = UINT32_MAX;
        rv_prev = 0;
        vi_prev = UINT32_MAX;
        if (has_pos) apply_root_low_occ_t<false>(ex, w, pos, par, par_in_doc);
        continue;
      }
      const uint32_t vi = ex.template get_node<true>(rv);
      ex.rep_vi[i] = vi;
      rv_prev = rv;
      vi_prev = vi;
      auto& nd = ex.nodes[vi];
      if (nd.any_i == UINT32_MAX) nd.any_i = i;
      if (i >= leaf_from && st.l3 == i + 1 && rv_len == i + 1) nd.d_cstar += 1;
      if (st.l3 >= 1 && i >= st.l3 && rv_len == st.l3) {
        if (st.in_p2) {
          if (ex.is_excl_leaf(st.p2_a) && ex.is_excl_leaf(st.p2_b) && pos == std::max(st.p2_a, st.p2_b)) nd.d_cstar += 1;
        } else if (st.in_leaf && st.l > st.l3 && ex.is_excl_leaf(st.leaf_pos)) nd.d_cstar += 1;
      }
      nd.occ_e += 1;
    }
    finish_levelb_excl_topo<false, true>(excl, ex, with_raw, vi_prev);
  }

  // ---- [5.6] ClassFold & 4-Quadrant Scoring (eval_bits) ----
  struct ClassFold {
    struct Loss { uint32_t total = 0, vanished = 0; };
    FlatMap<uint64_t, 64> row_ids_c, cells_c, row_ids_f, cells_f;
    FlatMap<uint32_t, 128> dropped_c, dropped_f;
    std::vector<Loss> losses_c, losses_f;
    std::array<ClsTotals, 64> roots_c{};
    std::vector<ClsTotals> roots_f;

    void reset(const CompactModel& m, const ExclTable& ex, const uint32_t* doc, uint32_t Le, uint32_t max_depth) {
      const auto& idx = m.classes;
      roots_c = idx.roots_c;
      if (idx.has_fine) roots_f = idx.roots_f;
      if (dropped_c.cnt) dropped_c.clear();
      if (dropped_f.cnt) dropped_f.clear();
      if (row_ids_c.cnt) row_ids_c.clear();
      if (cells_c.cnt) cells_c.clear();
      losses_c.clear();
      if (idx.has_fine) {
        if (row_ids_f.cnt) row_ids_f.clear();
        if (cells_f.cnt) cells_f.clear();
        losses_f.clear();
      }
      if (Le < 2u || ex.leaf_from >= Le) return;
      const uint32_t leaf_from = ex.leaf_from;
      const ExclNode* nds = ex.nodes.data();
      for (uint32_t i = std::max<uint32_t>(1u, leaf_from); i < Le; ++i) {
        const uint32_t u_vi = ex.rep_vi[i];
        bool vanishes = false;
        if (u_vi != UINT32_MAX && nds[u_vi].len >= 2u) {
          uint32_t vi = u_vi;
          while (nds[vi].parent_len >= 2u) vi = nds[vi].parent_vi;
          vanishes = (nds[vi].dead != 0u && nds[vi].any_i == i);
        } else {
          const IdxT par = ex.p2_par[i];
          const uint32_t l2 = ex.p2_l2[i];
          if (par != kNoPar && l2 >= 2u) vanishes = ex.is_excl_leaf(size_t(par)) && (ex.e_beg + i) < size_t(par);
          else vanishes = true;
        }
        if (vanishes) {
          const uint8_t lab = idx.labels[doc[i - 1u]];
          const uint32_t y = doc[i], gc = uint32_t(lab >> idx.coarse_shift), kc = gc * m.V + y;
          --roots_c[gc].total;
          if (++dropped_c.upsert(kc) == idx.bottom_c[kc]) --roots_c[gc].support;
          if (idx.has_fine) {
            const uint32_t gf = uint32_t(idx.fine_map[lab]), kf = gf * m.V + y;
            --roots_f[gf].total;
            if (++dropped_f.upsert(kf) == idx.bottom_f[kf]) --roots_f[gf].support;
          }
        }
      }
      if (!max_depth || (idx.lv64.states.empty() && (!idx.has_fine || idx.lv256.states.empty()))) return;
      auto drop_triple = [&](IdxT u, uint32_t x, uint32_t y) {
        const uint8_t lab = idx.labels[x];
        uint64_t edge = UINT64_MAX;
        if (idx.lv64.active.contains(size_t(u))) {
          const size_t sid = idx.lv64.active.rank(size_t(u));
          const uint32_t gc = uint32_t(lab >> idx.coarse_shift);
          if (idx.lv64.states[sid].mask & (1ULL << gc)) {
            edge = m.edge_slot_out_flat(u, y);
            if (edge != UINT64_MAX) {
              uint32_t& id = row_ids_c.upsert(uint64_t(u) * 64ULL + gc);
              if (!id) { losses_c.emplace_back(); id = uint32_t(losses_c.size()); }
              auto& ls = losses_c[id - 1u];
              ++ls.total;
              if (++cells_c.upsert(edge * 64ULL + gc) == idx.lv64.count(sid, gc, edge)) ++ls.vanished;
            }
          }
        }
        if (idx.has_fine && idx.lv256.active.contains(size_t(u))) {
          const size_t sid = idx.lv256.active.rank(size_t(u));
          const uint32_t gf = uint32_t(idx.fine_map[lab]);
          if (idx.lv256.mask_has(idx.lv256.states[sid], gf)) {
            if (edge == UINT64_MAX) edge = m.edge_slot_out_flat(u, y);
            if (edge != UINT64_MAX) {
              uint32_t& id = row_ids_f.upsert(uint64_t(u) * 256ULL + gf);
              if (!id) { losses_f.emplace_back(); id = uint32_t(losses_f.size()); }
              auto& ls = losses_f[id - 1u];
              ++ls.total;
              if (++cells_f.upsert(edge * 256ULL + gf) == idx.lv256.count(sid, gf, edge)) ++ls.vanished;
            }
          }
        }
      };
      for (size_t vi = 0; vi < ex.nodes.size(); ++vi) {
        const auto& nd = nds[vi];
        if (!nd.dead || nd.len < 3u || nd.any_i == UINT32_MAX || nd.any_i < leaf_from || nd.any_i < 2u) continue;
        const uint32_t idx_i = nd.any_i;
        const uint32_t min_lu = nd.parent_len >= 2u ? (nd.parent_len - 1u) : 1u;
        const uint32_t max_lu = std::min<uint32_t>(nd.len - 2u, max_depth);
        for (uint32_t u_vi = ex.rep_vi[idx_i - 1u]; u_vi != UINT32_MAX; u_vi = nds[u_vi].parent_vi) {
          const uint32_t lu = nds[u_vi].len;
          if (lu < min_lu) break;
          if (lu <= max_lu && lu + 1u <= idx_i) drop_triple(ex.node_keys[u_vi], doc[idx_i - 1u - lu], doc[idx_i]);
        }
      }
      for (uint32_t i = std::max<uint32_t>(2u, leaf_from); i < Le; ++i) {
        const uint32_t u_rep = ex.rep_vi[i], len_rep = (u_rep != UINT32_MAX) ? nds[u_rep].len : 0u;
        const IdxT par = ex.p2_par[i];
        const uint32_t l2 = ex.p2_l2[i];
        const size_t pos = ex.e_beg + i;
        for (uint32_t u_vi = ex.rep_vi[i - 1u]; u_vi != UINT32_MAX; u_vi = nds[u_vi].parent_vi) {
          const uint32_t lu = nds[u_vi].len;
          if (lu + 2u <= len_rep) break;
          if (lu <= max_depth && lu + 1u <= i) {
            const bool vanishes = (par != kNoPar && l2 >= lu + 2u) ? (ex.is_excl_leaf(size_t(par)) && pos < size_t(par)) : true;
            if (vanishes) drop_triple(ex.node_keys[u_vi], doc[i - 1u - lu], doc[i]);
          }
        }
      }
    }
    inline void root_c(const CompactModel& m, uint32_t gc, uint32_t y, uint32_t& Z, uint32_t& U, uint32_t& c) const {
      Z = uint32_t(roots_c[gc].total);
      U = uint32_t(roots_c[gc].support);
      const uint32_t key = gc * m.V + y, c0 = m.classes.bottom_c[key], sub = dropped_c.cnt ? dropped_c.get(key) : 0u;
      c = c0 > sub ? c0 - sub : 0u;
    }
    inline void root_f(const CompactModel& m, uint32_t gf, uint32_t y, uint32_t& Z, uint32_t& U, uint32_t& c) const {
      Z = uint32_t(roots_f[gf].total);
      U = uint32_t(roots_f[gf].support);
      const uint32_t key = gf * m.V + y, c0 = m.classes.bottom_f[key], sub = dropped_f.cnt ? dropped_f.get(key) : 0u;
      c = c0 > sub ? c0 - sub : 0u;
    }
    inline void adjust_c(IdxT v, uint32_t gc, uint64_t edge, bool live, uint32_t& Z, uint32_t& U, uint32_t& c) const {
      if (!row_ids_c.cnt) return;
      if (const uint32_t id = row_ids_c.get(uint64_t(v) * 64ULL + gc)) {
        const auto& ls = losses_c[id - 1u];
        Z = Z > ls.total ? Z - ls.total : 0u;
        U = U > ls.vanished ? U - ls.vanished : 0u;
        if (live && c) {
          const uint32_t sub = cells_c.get(edge * 64ULL + gc);
          c = c > sub ? c - sub : 0u;
        }
      }
    }
    inline void adjust_f(IdxT v, uint32_t gf, uint64_t edge, bool live, uint32_t& Z, uint32_t& U, uint32_t& c) const {
      if (!row_ids_f.cnt) return;
      if (const uint32_t id = row_ids_f.get(uint64_t(v) * 256ULL + gf)) {
        const auto& ls = losses_f[id - 1u];
        Z = Z > ls.total ? Z - ls.total : 0u;
        U = U > ls.vanished ? U - ls.vanished : 0u;
        if (live && c) {
          const uint32_t sub = cells_f.get(edge * 256ULL + gf);
          c = c > sub ? c - sub : 0u;
        }
      }
    }
  };

  struct ClsStepArg {
    const ClassFold* fold = nullptr;
    const cls_mle::Cfg* cfg = nullptr;
    const uint32_t* doc = nullptr;
    uint32_t pos = 0;
  };

  template <bool LOO>
  inline void apply_cls_layer(IdxT v, uint32_t k, uint64_t edge, bool live, const ClsStepArg& ca, double& R, double& gam) const {
    if (gam >= 1.0 - 1e-15) return;
    const uint8_t lab = classes.labels[ca.doc[ca.pos - k - 1u]];
    const uint32_t gc = uint32_t(lab >> classes.coarse_shift);
    IdxT cid = IdxT(-1);
    if (k == 1u) cid = classes.lv64.root_id[ca.doc[ca.pos - 1u]];
    else if (classes.lv64.active.contains(size_t(v))) cid = IdxT(classes.lv64.active.rank(size_t(v)));
    const bool has_c = (cid != IdxT(-1)) && ((classes.lv64.states[size_t(cid)].mask & (1ULL << gc)) != 0ULL);
    IdxT fid = IdxT(-1);
    uint32_t gf = 0;
    bool has_f = false;
    if (classes.has_fine) {
      gf = uint32_t(classes.fine_map[lab]);
      if (k == 1u) fid = classes.lv256.root_id[ca.doc[ca.pos - 1u]];
      else if (classes.lv256.active.contains(size_t(v))) fid = IdxT(classes.lv256.active.rank(size_t(v)));
      has_f = (fid != IdxT(-1)) && classes.lv256.mask_has(classes.lv256.states[size_t(fid)], gf);
    }
    if (!has_c && !has_f) return;
    if constexpr (!LOO) {
      const double one_m_g = 1.0 - gam;
      double dmix = R / one_m_g, exp_tot = 1.0;
      if (has_c) {
        const size_t ridx = classes.lv64.row_idx(classes.lv64.states[size_t(cid)], gc);
        const auto& row_c = classes.lv64.rcache[ridx];
        if (row_c.lam > 0.0) {
          const uint32_t cc = live ? classes.lv64.count(size_t(cid), gc, edge) : 0u;
          dmix = (1.0 - row_c.lam) * dmix + (cc > 0u ? (std::max(double(cc) - row_c.disc, 0.0) * row_c.lam_inv_m) : 0.0);
          exp_tot *= row_c.exp_tg_lam;
        }
      }
      if (has_f) {
        const size_t ridx = classes.lv256.row_idx(classes.lv256.states[size_t(fid)], gf);
        const auto& row_f = classes.lv256.rcache[ridx];
        if (row_f.lam > 0.0) {
          const uint32_t cf = live ? classes.lv256.count(size_t(fid), gf, edge) : 0u;
          dmix = (1.0 - row_f.lam) * dmix + (cf > 0u ? (std::max(double(cf) - row_f.disc, 0.0) * row_f.lam_inv_m) : 0.0);
          exp_tot *= row_f.exp_tg_lam;
        }
      }
      if (exp_tot == 1.0) { R = one_m_g * dmix; }
      else {
        const double dg = gam + one_m_g * exp_tot;
        gam = gam / dg;
        R = ((one_m_g * exp_tot) / dg) * dmix;
      }
    } else {
      uint32_t Zc = 0, Uc = 0, cc = 0, Zf = 0, Uf = 0, cf = 0;
      if (has_c) {
        const size_t ridx = classes.lv64.row_idx(classes.lv64.states[size_t(cid)], gc);
        Zc = uint32_t(classes.lv64.rows[ridx].total);
        Uc = uint32_t(classes.lv64.rows[ridx].support);
        cc = live ? classes.lv64.count(size_t(cid), gc, edge) : 0u;
        ca.fold->adjust_c(v, gc, edge, live, Zc, Uc, cc);
      }
      if (has_f) {
        const size_t ridx = classes.lv256.row_idx(classes.lv256.states[size_t(fid)], gf);
        Zf = uint32_t(classes.lv256.rows[ridx].total);
        Uf = uint32_t(classes.lv256.rows[ridx].support);
        cf = live ? classes.lv256.count(size_t(fid), gf, edge) : 0u;
        ca.fold->adjust_f(v, gf, edge, live, Zf, Uf, cf);
      }
      const bool act_c = (Zc > Uc), act_f = (has_f && Zf > Uf);
      if (!act_c && !act_f) return;
      const double one_m_g = 1.0 - gam;
      double dmix = R / one_m_g, u_tot = 0.0;
      if (act_c) {
        const auto& reg_c = ca.cfg->reg[k == 1u ? 1 : 2];
        const double lam = cls_mle::row_lambda(reg_c, Zc, Uc);
        const double Qc = (cc > 0u) ? (std::max(double(cc) - reg_c.d, 0.0) / (double(Zc) - reg_c.d * double(Uc))) : 0.0;
        dmix = (1.0 - lam) * dmix + lam * Qc;
        u_tot += reg_c.tau * lam;
      }
      if (act_f) {
        const auto& reg_f = ca.cfg->reg[4];
        const double lam = cls_mle::row_lambda(reg_f, Zf, Uf);
        const double Qf = (cf > 0u) ? (std::max(double(cf) - reg_f.d, 0.0) / (double(Zf) - reg_f.d * double(Uf))) : 0.0;
        dmix = (1.0 - lam) * dmix + lam * Qf;
        u_tot += reg_f.tau * lam;
      }
      if (u_tot == 0.0) { R = one_m_g * dmix; }
      else {
        const double e_tg = std::exp(u_tot), dg = gam + one_m_g * e_tg;
        gam = gam / dg;
        R = ((one_m_g * e_tg) / dg) * dmix;
      }
    }
  }

  template <bool LOO>
  inline void apply_cls_bottom(uint32_t w, const ClsStepArg& ca, double& base) const {
    const uint8_t lab = classes.labels[ca.doc[ca.pos - 1u]];
    const uint32_t gc = uint32_t(lab >> classes.coarse_shift);
    if constexpr (!LOO) {
      const uint32_t c0c = classes.bottom_c[size_t(gc) * V + w];
      if (c0c < 256u) {
        const auto& rm = classes.root_lut_c[size_t(gc) * 256u + c0c];
        base = rm.keep * base + rm.direct;
      }
      else {
        const auto& rc = classes.root_rc_c[gc];
        base = (1.0 - rc.lam) * base + std::max(double(c0c) - rc.disc, 0.0) * rc.lam_inv_m;
      }
      if (classes.has_fine) {
        const uint32_t gf = uint32_t(classes.fine_map[lab]);
        const uint32_t c0f = classes.bottom_f[size_t(gf) * V + w];
        if (c0f < 64u) {
          const auto& rm = classes.root_lut_f[size_t(gf) * 64u + c0f];
          base = rm.keep * base + rm.direct;
        }
        else {
          const auto& rc = classes.root_rc_f[gf];
          base = (1.0 - rc.lam) * base + std::max(double(c0f) - rc.disc, 0.0) * rc.lam_inv_m;
        }
      }
    } else {
      uint32_t Z0c = 0, U0c = 0, c0c = 0;
      ca.fold->root_c(*this, gc, w, Z0c, U0c, c0c);
      cls_mle::apply_bottom<false>(base, nullptr, ca.cfg->reg[0], Z0c, U0c, c0c);
      if (classes.has_fine) {
        const uint32_t gf = uint32_t(classes.fine_map[lab]);
        uint32_t Z0f = 0, U0f = 0, c0f = 0;
        ca.fold->root_f(*this, gf, w, Z0f, U0f, c0f);
        cls_mle::apply_bottom<false>(base, nullptr, ca.cfg->reg[3], Z0f, U0f, c0f);
      }
    }
  }

  template <bool OrderInf> [[gnu::always_inline]]
  inline void score_upper_tiers(const Cursor& st, uint32_t w, uint32_t order, bool& raw, Affine& chain, uint32_t& next_leaf, uint32_t& p2_ya, uint32_t& p2_yb) const {
    if (st.in_leaf) {
      next_leaf = (st.leaf_pos + 1 < corpus_len) ? corpus_at(st.leaf_pos + 1) : V;
      const uint32_t k = st.l, lo = st.l2 + 1u, hi = (!OrderInf && raw) ? (k - 1u) : k;
      if (next_leaf < V) {
        const bool live = (w == next_leaf);
        if constexpr (!OrderInf) if (raw) {
          const D3& D = discounts.at(order, 0);
          chain.append(live ? (1.0 - D[0]) : 0.0, D[0]);
        }
        if (lo <= hi) chain.append(eval_unif_interval(discounts, lo, hi, 1u, live));
      }
      raw = false;
    }
    if (st.in_p2) {
      const size_t pa = st.p2_a, pb = st.p2_b;
      const uint32_t k = st.l2, lo = st.l3 + 1u;
      p2_ya = (pa + 1 < corpus_len) ? corpus_at(pa + 1) : V;
      p2_yb = (pb + 1 < corpus_len) ? corpus_at(pb + 1) : V;
      const bool va = p2_ya < V, vb = p2_yb < V, raw_p2 = !OrderInf && raw;
      const uint32_t deg = uint32_t(va) + uint32_t(vb) - uint32_t(va && p2_ya == p2_yb);
      const bool live = (va && w == p2_ya) || (vb && w == p2_yb);
      const bool is_exact = raw_p2 ? false : (pa < size_t(k) || pb < size_t(k) || corpus_at(pa - size_t(k)) != corpus_at(pb - size_t(k)));
      const uint32_t hi = (raw_p2 || is_exact) ? (k - 1u) : k;
      if (raw_p2 || is_exact) {
        const D3& D = discounts.at(raw_p2 ? order : (k + 1u), 0);
        if (p2_ya == p2_yb) {
          if (va) {
            const uint32_t cs = (raw_p2 || (pa >= size_t(k) && pb >= size_t(k))) ? 2u : 1u, c = (w == p2_ya) ? cs : 0u;
            chain.append(eval_cont_layer(D, c, disc_of(cs, D), 1.0 / double(cs)));
          }
        } else {
          const uint32_t ca = (va && (raw_p2 || pa >= size_t(k))) ? 1u : 0u, cb = (vb && (raw_p2 || pb >= size_t(k))) ? 1u : 0u, tot = ca + cb;
          if (tot) {
            const uint32_t c = (w == p2_ya ? ca : 0u) + (w == p2_yb ? cb : 0u);
            chain.append(eval_cont_layer(D, c, double(tot) * D[0], 1.0 / double(tot)));
          }
        }
      }
      if (lo <= hi && deg) chain.append(eval_unif_interval(discounts, lo, hi, deg, live));
      raw = false;
    }
  }

  struct LooStepArg {
    const Statistics<true>* stats;
    FoldTotals totals;
    bool doc_start;
  };

  template <bool IsCold, bool LOO, bool OrderInf, EdgeSpec ES, bool WithCls = false> [[gnu::always_inline]]
  inline bool score_step_node(IdxT& v, uint32_t& k, uint32_t w, uint32_t order, bool& raw, bool first_node,
                              Hit& hit, Affine& chain, const LooStepArg* loo, const ClsStepArg* cls_arg = nullptr) const {
    const bool is_raw = !OrderInf && raw;
    IdxT next_v = 0, dst = 0;
    bool is_cont = false, is_inl = false, has_sep = false;
    uint32_t d0 = 0;
    uint64_t hi_e = 0, tot_cs_node = 0, edge_slot = UINT64_MAX;
    uint32_t cn_w1 = 0;
    FlatNode<IdxT> fv{};
    if constexpr (IsCold && kIsFlat24) {
      const auto cn = cold_nodes[size_t(v) - n_hot];
      cn_w1 = cn.w1;
      next_v = static_cast<IdxT>(cn.link);
      if (next_v) prefetch_node(size_t(next_v));
      if (!is_raw) is_cont = first_node ? (cold_len(cn) == k) : true;
      is_inl = cold_is_inl(cn) != 0u;
      if (is_inl) {
        dst = cold_inline_trans<ES>(cn, w);
        d0 = 1u;
        tot_cs_node = is_cont ? uint64_t(cold_cstar(cn)) : 0ULL;
      } else {
        has_sep = cold_has_sep(cn) != 0u;
        const uint32_t ec = cold_edge_cnt(cn);
        const uint64_t lo_e = uint64_t(cn.w0);
        hi_e = lo_e + ec;
        if constexpr (WithCls) edge_slot = edges.template find_slot_spec<ES>(lo_e, hi_e, w, &dst);
        else dst = edges.template find_dst_spec<ES>(lo_e, hi_e, w);
        d0 = ec - uint32_t(has_sep);
        tot_cs_node = uint64_t((cn_w1 >> 7) & 0xFu);
      }
    } else {
      const auto* fn = flat_nodes.data();
      fv = fn[size_t(v)];
      next_v = static_cast<IdxT>(fv.link);
      if (next_v) prefetch_node(size_t(next_v));
      if (!is_raw) {
        if (first_node) {
          uint32_t v_len;
          if constexpr (kIsFlat24) v_len = __builtin_expect(fv.len16 != 0xFFFFu, 1) ? uint32_t(fv.len16) : ov_get(size_t(v), kOvLen);
          else v_len = uint32_t(fv.len);
          is_cont = (v_len == k);
        } else is_cont = true;
      }
      is_inl = flat_is_inl(fv) != 0u;
      has_sep = flat_has_sep(fv) != 0u;
      if (is_inl) {
        dst = flat_inline_trans<ES>(fv, w);
        d0 = 1u;
        if constexpr (kIsFlat24) tot_cs_node = uint64_t(fv.inl.tot_cs16);
        else tot_cs_node = uint64_t(fv.tot_cs);
      } else {
        const uint64_t lo_e = uint64_t(fv.edge_begin);
        hi_e = uint64_t(fn[size_t(v) + 1].edge_begin);
        if constexpr (WithCls) edge_slot = edges.template find_slot_spec<ES>(lo_e, hi_e, w, &dst);
        else dst = edges.template find_dst_spec<ES>(lo_e, hi_e, w);
        d0 = static_cast<uint32_t>(hi_e - lo_e) - uint32_t(has_sep);
        if constexpr (kIsFlat24) tot_cs_node = uint64_t(fv.full.tot_cs);
        else tot_cs_node = uint64_t(fv.tot_cs);
      }
    }
    const uint32_t hi = (is_raw || is_cont) ? (k - 1u) : k;
    const ExclNode *target = nullptr, *nd = LOO ? loo->stats->correction(v) : nullptr;
    const bool live = LOO ? loo->stats->alive(dst, &target) : (dst != 0);
    if (live) {
      if constexpr (!LOO) { if (!hit.v3) hit.record_dst_noloo(*this, dst, k + 1u); }
      else hit.record_dst(*loo->stats, dst, k);
    }
    if constexpr (!OrderInf) if (is_raw) {
      const IdxT sd = (!is_inl && has_sep) ? edges.dst_at(size_t(hi_e) - 1) : IdxT(0);
      const uint64_t v_occ = (IsCold && kIsFlat24) ? uint64_t((cn_w1 >> 20) & 0xFu) : uint64_t(node_occ(size_t(v)));
      const uint64_t tf = v_occ - (sd ? uint64_t(occ_any(sd)) : 0ULL);
      const uint64_t lost = (LOO && nd) ? loo->stats->ex->raw_nodes[size_t(nd - loo->stats->ex->nodes.data())].eff_e : 0ULL;
      if (tf > lost) {
        const uint64_t kept = tf - lost, c = live ? (LOO ? loo->stats->raw_at(dst, nd, w) : uint64_t(occ_any(dst))) : 0;
        const D3& D = discounts.at(order, Discounts::rbin(kept));
        const uint64_t end = hi_e - uint64_t(has_sep);
        const double gam = (!LOO || !nd) ? raw_buckets(end, d0, tf).sum(D) / double(kept)
                                         : loo->stats->template top_gamma_loo<ES>(v, *nd, end, d0, tf, D, kept);
        chain.append(c ? std::max(double(c) - disc_of(c, D), 0.0) / double(kept) : 0.0, gam);
      }
    }
    if (is_cont) {
      const uint64_t tot = (LOO && nd) ? (nd->tot_cs_loo > 0 ? uint64_t(nd->tot_cs_loo) : 0ULL) : tot_cs_node;
      if (tot) {
        const D3& D = discounts.at(k + 1u, Discounts::rbin(tot));
        Affine lay{};
        if (LOO && nd) {
          const uint64_t c = live ? uint64_t(loo->stats->cstar_at(LinkT(k), dst, target)) : 0ULL;
          lay = eval_cont_layer(D, c, uint64_t(nd->b0_loo), uint64_t(nd->b1_loo), uint64_t(nd->b2_loo), 1.0 / double(tot));
        } else if (is_inl) {
          lay = eval_cont_layer(D, live ? tot : 0ULL, D[tot < 3u ? tot - 1u : 2u], (tot == 1u) ? 1.0 : (1.0 / double(tot)));
        } else {
          const double inv_tot = 1.0 / double(tot);
          const uint64_t c = live ? (LOO ? uint64_t(loo->stats->cstar_at(LinkT(k), dst, target)) : uint64_t(cstar_at_noloo(LinkT(k), dst))) : 0ULL;
          if (tot == d0) lay = eval_cont_layer(D, c, double(tot) * D[0], inv_tot);
          else {
            uint32_t b1, b2;
            if constexpr (IsCold && kIsFlat24) { b1 = (cn_w1 >> 4) & 7u; b2 = (cn_w1 >> 1) & 7u; }
            else if constexpr (kIsFlat24) {
              b1 = __builtin_expect(fv.full.b1_16 != 0xFFFFu, 1) ? uint32_t(fv.full.b1_16) : ov_get(size_t(v), kOvB1);
              b2 = __builtin_expect(fv.full.b2_16 != 0xFFFFu, 1) ? uint32_t(fv.full.b2_16) : ov_get(size_t(v), kOvB2);
            } else { b1 = fv.bk.b1; b2 = fv.bk.b2; }
            lay = eval_cont_layer(D, c, d0 - b1 - b2, b1, b2, inv_tot);
          }
        }
        if constexpr (WithCls) {
          if (!is_inl && cls_arg->pos > k) apply_cls_layer<LOO>(v, k, edge_slot, live, *cls_arg, lay.direct, lay.keep);
        }
        chain.append(lay);
      }
    }
    uint32_t next_k = 0u;
    if (next_v) {
      if constexpr (!IsCold && kIsFlat24) {
        if (__builtin_expect(size_t(next_v) < n_hot, 1)) {
          const uint16_t x = flat_nodes[size_t(next_v)].len16;
          next_k = __builtin_expect(x != 0xFFFFu, 1) ? uint32_t(x) : ov_get(size_t(next_v), kOvLen);
        } else next_k = cold_len(cold_nodes[size_t(next_v) - n_hot]);
      } else next_k = uint32_t(flat_len(size_t(next_v)));
    }
    const uint32_t lo = next_k + 1u;
    const uint32_t deg = (LOO && nd) ? (nd->deg_loo > 0 ? uint32_t(nd->deg_loo) : 0u) : d0;
    if (lo <= hi && deg) chain.append(eval_unif_interval(discounts, lo, hi, deg, live));
    if (!next_v || !next_k) return false;
    v = next_v;
    k = next_k;
    raw = false;
    return true;
  }

  template <bool LOO, bool OrderInf, EdgeSpec ES, bool WithCls = false>
  inline double score_step_impl(Cursor& st, uint32_t w, uint32_t order, double* out_keep = nullptr, const LooStepArg* loo = nullptr,
                                const ClsStepArg* cls_arg = nullptr) const {
    if constexpr (LOO) if (order == 1 || loo->doc_start) {
      if (order != 1) st.apply_hits(*loo->stats, w, {});
      if (out_keep) *out_keep = 1.0;
      return loo->stats->empirical(w, loo->totals);
    }
    if constexpr (WithCls && !LOO) {
      const uint8_t plab = classes.labels[cls_arg->doc[cls_arg->pos - 1u]];
      const uint32_t pgc = uint32_t(plab >> classes.coarse_shift);
      __builtin_prefetch(classes.bottom_c.small.data() + size_t(pgc) * V + w, 0, 1);
      if (classes.has_fine) __builtin_prefetch(classes.bottom_f.small.data() + size_t(classes.fine_map[plab]) * V + w, 0, 1);
    }
    bool raw = false;
    if constexpr (!OrderInf) raw = st.trim(*this, order);
    Hit hit;
    Affine chain;
    const bool had_leaf = st.in_leaf, had_p2 = st.in_p2;
    uint32_t next_leaf = V, p2_ya = V, p2_yb = V;
    score_upper_tiers<OrderInf>(st, w, order, raw, chain, next_leaf, p2_ya, p2_yb);
    IdxT v = st.v3;
    uint32_t k = st.l3;
    if (v && k) {
      bool first_node = true, cont = true;
      if constexpr (kIsFlat24) {
        while (size_t(v) >= n_hot) {
          if (!(cont = score_step_node<true, LOO, OrderInf, ES, WithCls>(v, k, w, order, raw, first_node, hit, chain, loo, cls_arg))) break;
          first_node = false;
        }
      }
      while (cont) {
        if constexpr (kIsFlat24) {
          if (__builtin_expect(size_t(v) >= n_hot, 0)) {
            if (!score_step_node<true, LOO, OrderInf, ES, WithCls>(v, k, w, order, raw, first_node, hit, chain, loo, cls_arg)) break;
            first_node = false;
            continue;
          }
        }
        if (!score_step_node<false, LOO, OrderInf, ES, WithCls>(v, k, w, order, raw, first_node, hit, chain, loo, cls_arg)) break;
        first_node = false;
      }
    }
    if constexpr (!LOO) {
      if (had_leaf && next_leaf == w) hit.record_leaf_pos(st.leaf_pos + 1, st.l + 1u);
      if (had_p2) {
        const bool ma = (p2_ya == w), mb = (p2_yb == w);
        if (ma && mb) hit.record_p2_pos(st.p2_a + 1, st.p2_b + 1, st.l2 + 1u);
        else if (ma) hit.record_leaf_pos(st.p2_a + 1, st.l2 + 1u);
        else if (mb) hit.record_leaf_pos(st.p2_b + 1, st.l2 + 1u);
      }
      if (!hit.v3) if (const IdxT r = root_trans[w]) hit.record_dst_noloo(*this, r, 1u);
      st.set_from_hit(hit);
    } else st.apply_hits(*loo->stats, w, hit);
    double base = LOO ? loo->stats->continuation(w, loo->totals) : p1[w];
    if constexpr (WithCls) apply_cls_bottom<LOO>(w, *cls_arg, base);
    if (out_keep) *out_keep = chain.keep;
    return chain.apply(base);
  }

  template <bool LOO, bool OrderInf, EdgeSpec ES, bool WithCls = false>
  [[gnu::noinline]] double score_doc_impl(const Statistics<true>* stats_p, const uint32_t* doc, uint32_t length, uint32_t order, double* out,
                        bool use_cache, doc_cache::State* cs = nullptr, const doc_cache::Cfg* cfg = nullptr,
                        ClassFold* cls_fold = nullptr, const cls_mle::Cfg* cls_cfg = nullptr) const {
    if (!length) return 0.0;
    const uint32_t max_d = doc_cache::max_depth_for(order);
    if (use_cache) cs->reset();
    if constexpr (WithCls && LOO) {
      const uint32_t cls_md = (OrderInf || order == 0u) ? UINT32_MAX : (order >= 2u ? order - 2u : 0u);
      cls_fold->reset(*this, *stats_p->ex, doc, length, cls_md);
    }
    LooStepArg la{stats_p, LOO ? stats_p->totals() : FoldTotals{}, false};
    ClsStepArg ca{cls_fold, cls_cfg, doc, 0u};
    double sum = 0.0;
    Cursor st;
    if constexpr (!LOO) {
      const uint32_t w0 = doc[0];
      if (__builtin_expect(w0 >= V, 0)) return -1.0;
      const double b0 = token_bits(p_emp[w0]);
      sum = b0;
      if (out) out[0] = b0;
      if (length == 1u) return sum;
      if (use_cache) cs->observe_first(w0);
      if (OrderInf || order != 1u) st = init_cursor(w0);
    }
    for (uint32_t i = LOO ? 0u : 1u; i < length; ++i) {
      const uint32_t w = doc[i];
      if (__builtin_expect(w >= V, 0)) return -1.0;
      double bk = 1.0;
      if constexpr (LOO) la.doc_start = (i == 0u);
      if constexpr (WithCls) ca.pos = i;
      const double pg = (!LOO && !OrderInf && order == 1u) ? p_emp[w]
        : score_step_impl<LOO, OrderInf, ES, WithCls>(st, w, order, use_cache ? &bk : nullptr, LOO ? &la : nullptr, WithCls ? &ca : nullptr);
      double bits;
      if (use_cache) {
        if (LOO && i == 0u) { bits = token_bits(pg); if (length > 1u) cs->observe_first(doc[0]); }
        else bits = token_bits(cs->template step_mix<false>(doc, i, w, pg, bk, max_d, *cfg));
      } else bits = token_bits(pg);
      sum += bits;
      if (out) out[i] = bits;
    }
    return sum;
  }

  template <EdgeSpec ES>
  inline void prepare_doc_excl(const uint32_t* doc, uint32_t length, size_t beg, size_t end, uint32_t leaf_from, uint32_t order, ExclTable& excluded) const {
    if (order == 1) {
      excluded.reset(length, beg, end, false, false);
      for (uint32_t i = 0; i < length; ++i) ++excluded.uni_cnt.upsert(doc[i]);
    }
    else build_excl_table_t<ES>(doc, length, excluded, beg, end, leaf_from, order >= 2u);
  }

  static inline double sum_doc_bits(const std::vector<double>& bits, bool check_neg, bool compensated) {
    double sum = 0.0, comp = 0.0;
    for (double b : bits) {
      if (check_neg && b < 0.0) throw std::invalid_argument("token exceeds vocabulary");
      if (compensated) {
        const double t = sum + b;
        comp += (std::abs(sum) >= std::abs(b)) ? ((sum - t) + b) : ((b - t) + sum);
        sum = t;
      } else sum += b;
    }
    return sum + comp;
  }

  template <typename Fn> inline double dispatch_order_mode(uint32_t order, Fn&& fn) const {
    if constexpr (sizeof(IdxT) == 4) {
      if (order == 0) {
        if (edges.mode == EdgeMode::Pack20_28) return fn(std::true_type{}, std::integral_constant<EdgeSpec, EdgeSpec::Pack20_28>{});
        if (edges.mode == EdgeMode::Pack10_30) return fn(std::true_type{}, std::integral_constant<EdgeSpec, EdgeSpec::Pack10_30>{});
      }
    }
    return fn(std::false_type{}, std::integral_constant<EdgeSpec, EdgeSpec::Runtime>{});
  }

  template <bool OrderInf, EdgeSpec ES, bool WithCls>
  double score_tokens_impl(Documents& docs, uint32_t order, bool loo, bool use_cache, double* out_bits) const {
    const doc_cache::Cfg cfg = use_cache ? doc_cache::decode_cfg(cache_params) : doc_cache::Cfg{};
    const cls_mle::Cfg ccfg = WithCls ? cls_mle::decode_cfg(cls_params, classes.has_fine) : cls_mle::Cfg{};
    std::vector<double> doc_bits(docs.size(), 0.0);
    const size_t batch = (use_cache || WithCls) ? 2 : 4;
    const bool do_loo = loo && corpus_len;
    if (do_loo) detect_own_corpus(docs, threads);
    const int nt = worker_count((docs.nonempty.size() + batch - 1) / batch, threads);
    parallel_for(size_t(nt), nt, [&](size_t, size_t, int) {
      doc_cache::State cs;
      if (use_cache) cs.init(V);
      ExclTable excluded;
      const Statistics<true> fold{*this, &excluded};
      ClassFold cfold;
      docs.consume(batch, [&](size_t d) {
        const uint32_t* doc = docs[d];
        const uint32_t length = docs.lens[d];
        double* out = out_bits ? out_bits + docs.offsets[d] : nullptr;
        if (do_loo) {
          if (std::any_of(doc, doc + length, [&](uint32_t w) { return w >= V; })) {
            doc_bits[d] = -1.0;
            return;
          }
          size_t beg = docs.corpus_begin(d), end = beg + length;
          uint32_t leaf_from = docs.own_corpus() ? docs.leaf_from[d] : UINT32_MAX;
          if (docs.own_corpus() || find_exact_doc_t<ES>(doc, length, beg, end, &leaf_from)) {
            prepare_doc_excl<ES>(doc, length, beg, end, leaf_from, order, excluded);
            doc_bits[d] = score_doc_impl<true, OrderInf, ES, WithCls>(&fold, doc, length, order, out, use_cache, &cs, &cfg, WithCls ? &cfold : nullptr, WithCls ? &ccfg : nullptr);
            return;
          }
        }
        doc_bits[d] = score_doc_impl<false, OrderInf, ES, WithCls>(nullptr, doc, length, order, out, use_cache, &cs, &cfg, nullptr, WithCls ? &ccfg : nullptr);
      });
    });
    return sum_doc_bits(doc_bits, true, use_cache || WithCls);
  }

  struct Query {
    bool cache = false, cls = false;
    std::shared_lock<std::shared_mutex> cls_lock;
  };

  Query prepare_query(uint32_t order, size_t max_len, bool use_cache, bool use_cls) {
    Query q;
    if (max_len <= 1) return q;
    if (use_cache) fit_cache();
    q.cache = use_cache;
    if (use_cls && order != 1) {
      q.cls_lock = std::shared_lock<std::shared_mutex>(cls_mu);
      if (!cls_fitted) {
        q.cls_lock.unlock();
        fit_cls();
        q.cls_lock.lock();
      }
      q.cls = classes.enabled;
    }
    if (order >= 2 && order <= max_len) std::call_once(top_init, [&] {
      top_counts.alloc_zero(edges.size() / kWideRow);
    });
    return q;
  }

  double eval_bits(const uint32_t* tokens, const uint32_t* lens, size_t n_docs_q, uint32_t order,
                   bool loo, bool use_cache, bool use_cls, double* out_bits) override {
    Documents docs(tokens, lens, n_docs_q);
    docs.schedule();
    if (docs.nonempty.empty()) return 0.0;
    const auto q = prepare_query(order, lens[docs.nonempty.front()], use_cache, use_cls);
    return dispatch_order_mode(order, [&](auto oi, auto es) {
      if (q.cls) return score_tokens_impl<decltype(oi)::value, decltype(es)::value, true>(docs, order, loo, q.cache, out_bits);
      return score_tokens_impl<decltype(oi)::value, decltype(es)::value, false>(docs, order, loo, q.cache, out_bits);
    });
  }

  // ---- [5.7] Exact Next-Token Probabilities (ntp) & Autoregressive Generation (gen) ----
  struct SampleRng {
    uint64_t s[4];
    static inline uint64_t splitmix64(uint64_t& x) {
      uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
      return z ^ (z >> 31);
    }
    static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    explicit SampleRng(uint64_t seed) { for (int i = 0; i < 4; ++i) s[i] = splitmix64(seed); }
    inline uint64_t next_u64() {
      const uint64_t res = rotl(s[0] + s[3], 23) + s[0], t = s[1] << 17;
      s[2] ^= s[0];
      s[3] ^= s[1];
      s[1] ^= s[2];
      s[0] ^= s[3];
      s[2] ^= t;
      s[3] = rotl(s[3], 45);
      return res;
    }
    inline double next_u01() { return double(next_u64() >> 11) * (1.0 / 9007199254740992.0); }
  };

  struct BaseNodeStep {
    IdxT v, cls_cid, cls_fid;
    uint32_t k, d0, raw_rbin, cont_rbin;
    bool is_raw, is_cont, is_inl, has_sep;
    uint8_t cls_gc, cls_gf;
    uint64_t lo_e, hi_e, raw_tf, cont_tot;
    double keep_raw, keep_cont, share_int, cont_scale_r, cls_c_scale, cls_f_scale, cls_rc_disc, cls_rf_disc;
  };

  struct BasePlan {
    uint32_t leaf_tok = 0, p2_tok_a = 0, p2_tok_b = 0;
    double leaf_mass = 0.0, p2_mass_a = 0.0, p2_mass_b = 0.0, keep_total = 1.0;
    std::vector<BaseNodeStep> nodes;
  };

  void build_base_plan(Cursor st, uint32_t order, const uint32_t* hist, size_t cur_len, bool act_cls, BasePlan& plan) const {
    const bool order_inf = (order == 0u);
    bool raw = order_inf ? false : st.trim(*this, order);
    plan.leaf_tok = V;
    plan.p2_tok_a = V;
    plan.p2_tok_b = V;
    plan.leaf_mass = 0.0;
    plan.p2_mass_a = 0.0;
    plan.p2_mass_b = 0.0;
    plan.nodes.clear();
    double keep = 1.0;
    if (st.in_leaf) {
      const uint32_t next_leaf = (st.leaf_pos + 1 < corpus_len) ? corpus_at(st.leaf_pos + 1) : V;
      const uint32_t k = st.l, lo = st.l2 + 1u, hi = (!order_inf && raw) ? (k - 1u) : k;
      if (next_leaf < V) {
        plan.leaf_tok = next_leaf;
        if (!order_inf && raw) {
          const D3& D = discounts.at(order, 0);
          plan.leaf_mass += keep * (1.0 - D[0]);
          keep *= D[0];
        }
        if (lo <= hi) {
          const double prod = discounts.product(lo, hi, 0);
          plan.leaf_mass += keep * ((1.0 - prod) * fast_inv_u32(1u));
          keep *= prod;
        }
      }
      raw = false;
    }
    if (st.in_p2) {
      const size_t pa = st.p2_a, pb = st.p2_b;
      const uint32_t k = st.l2, lo = st.l3 + 1u;
      const uint32_t ya = (pa + 1 < corpus_len) ? corpus_at(pa + 1) : V;
      const uint32_t yb = (pb + 1 < corpus_len) ? corpus_at(pb + 1) : V;
      const bool va = ya < V, vb = yb < V, raw_p2 = !order_inf && raw;
      const uint32_t deg = uint32_t(va) + uint32_t(vb) - uint32_t(va && ya == yb);
      const bool is_exact = raw_p2 ? false : (pa < size_t(k) || pb < size_t(k) || corpus_at(pa - size_t(k)) != corpus_at(pb - size_t(k)));
      const uint32_t hi = (raw_p2 || is_exact) ? (k - 1u) : k;
      if (va) plan.p2_tok_a = ya;
      if (vb && (!va || yb != ya)) plan.p2_tok_b = yb;
      if (raw_p2 || is_exact) {
        const D3& D = discounts.at(raw_p2 ? order : (k + 1u), 0);
        if (ya == yb) {
          if (va) {
            const uint32_t cs = (raw_p2 || (pa >= size_t(k) && pb >= size_t(k))) ? 2u : 1u;
            const double dc = disc_of(cs, D);
            plan.p2_mass_a += keep * (std::max(double(cs) - dc, 0.0) / double(cs));
            keep *= dc / double(cs);
          }
        } else {
          const uint32_t ca = (va && (raw_p2 || pa >= size_t(k))) ? 1u : 0u;
          const uint32_t cb = (vb && (raw_p2 || pb >= size_t(k))) ? 1u : 0u;
          const uint32_t tot = ca + cb;
          if (tot) {
            const double add = keep * (std::max(1.0 - D[0], 0.0) / double(tot));
            if (ca) plan.p2_mass_a += add;
            if (cb) plan.p2_mass_b += add;
            keep *= D[0];
          }
        }
      }
      if (lo <= hi && deg) {
        const double prod = discounts.product(lo, hi, 0);
        const double share = keep * ((1.0 - prod) * fast_inv_u32(deg));
        if (plan.p2_tok_a < V) plan.p2_mass_a += share;
        if (plan.p2_tok_b < V) plan.p2_mass_b += share;
        keep *= prod;
      }
      raw = false;
    }
    IdxT v = st.v3;
    uint32_t k = st.l3;
    if (v && k) for (bool first_node = true;; first_node = false) {
      const bool is_raw = !order_inf && raw;
      IdxT next_v = 0;
      uint32_t v_len = 0;
      node_link_and_len(size_t(v), next_v, v_len);
      if (next_v) prefetch_node(size_t(next_v));
      const bool is_cont = is_raw ? false : (first_node ? (v_len == k) : true);
      const bool is_inl = node_is_inline(size_t(v)) != 0u;
      bool has_sep = false;
      uint64_t lo_e = 0, hi_e = 0;
      if (!is_inl) {
        node_edge_range(size_t(v), lo_e, hi_e);
        if constexpr (kIsFlat24) has_sep = (size_t(v) >= n_hot) ? (cold_has_sep(cold_nodes[size_t(v) - n_hot]) != 0u) : (flat_has_sep(flat_nodes[size_t(v)]) != 0u);
        else has_sep = flat_has_sep(flat_nodes[size_t(v)]) != 0u;
      }
      const uint32_t d0 = is_inl ? 1u : (static_cast<uint32_t>(hi_e - lo_e) - uint32_t(has_sep));
      const uint32_t hi = (is_raw || is_cont) ? (k - 1u) : k;
      BaseNodeStep step{};
      step.v = v;
      step.cls_cid = IdxT(-1);
      step.cls_fid = IdxT(-1);
      step.k = k;
      step.d0 = d0;
      step.is_inl = is_inl;
      step.has_sep = has_sep;
      step.lo_e = lo_e;
      step.hi_e = hi_e;
      step.cont_scale_r = 1.0;
      if (is_raw) {
        const IdxT sd = (!is_inl && has_sep) ? edges.dst_at(size_t(hi_e) - 1) : IdxT(0);
        const uint64_t tf = uint64_t(node_occ(size_t(v))) - (sd ? uint64_t(occ_any(sd)) : 0ULL);
        if (tf > 0) {
          step.is_raw = true;
          step.keep_raw = keep;
          step.raw_tf = tf;
          step.raw_rbin = Discounts::rbin(tf);
          keep *= raw_buckets(hi_e - uint64_t(has_sep), d0, tf).sum(discounts.at(order, step.raw_rbin)) / double(tf);
        }
      }
      if (is_cont) {
        const uint64_t tot = uint64_t(node_tot_cs(size_t(v)));
        if (tot) {
          step.is_cont = true;
          step.keep_cont = keep;
          step.cont_tot = tot;
          step.cont_rbin = Discounts::rbin(tot);
          const D3& D = discounts.at(k + 1u, step.cont_rbin);
          double gam = 1.0;
          if (is_inl) {
            const double dc = D[tot < 3u ? tot - 1u : 2u];
            const double inv_tot = (tot == 1u) ? 1.0 : (1.0 / double(tot));
            gam = dc * inv_tot;
          } else {
            const double inv_tot = 1.0 / double(tot);
            if (tot == d0) gam = D[0];
            else {
              const auto [b1, b2] = node_b12(size_t(v));
              gam = (double(d0 - b1 - b2) * D[0] + double(b1) * D[1] + double(b2) * D[2]) * inv_tot;
            }
          }
          if (act_cls && !is_inl && cur_len > k && gam < 1.0 - 1e-15) {
            const uint8_t lab = classes.labels[hist[cur_len - k - 1u]];
            const uint32_t gc = uint32_t(lab >> classes.coarse_shift);
            IdxT cid = IdxT(-1);
            if (k == 1u) cid = classes.lv64.root_id[hist[cur_len - 1u]];
            else if (classes.lv64.active.contains(size_t(v))) cid = IdxT(classes.lv64.active.rank(size_t(v)));
            const bool has_c = (cid != IdxT(-1)) && ((classes.lv64.states[size_t(cid)].mask & (1ULL << gc)) != 0ULL);
            IdxT fid = IdxT(-1);
            uint32_t gf = 0;
            bool has_f = false;
            if (classes.has_fine) {
              gf = uint32_t(classes.fine_map[lab]);
              if (k == 1u) fid = classes.lv256.root_id[hist[cur_len - 1u]];
              else if (classes.lv256.active.contains(size_t(v))) fid = IdxT(classes.lv256.active.rank(size_t(v)));
              has_f = (fid != IdxT(-1)) && classes.lv256.mask_has(classes.lv256.states[size_t(fid)], gf);
            }
            if (has_c || has_f) {
              double lam_c = 0.0, lam_f = 0.0, exp_tot = 1.0, lim_c = 0.0, lim_f = 0.0;
              if (has_c) {
                const auto& rc = classes.lv64.rcache[classes.lv64.row_idx(classes.lv64.states[size_t(cid)], gc)];
                if (rc.lam > 0.0) {
                  lam_c = rc.lam;
                  lim_c = rc.lam_inv_m;
                  exp_tot *= rc.exp_tg_lam;
                  step.cls_cid = cid;
                  step.cls_gc = uint8_t(gc);
                  step.cls_rc_disc = rc.disc;
                }
              }
              if (has_f) {
                const auto& rf = classes.lv256.rcache[classes.lv256.row_idx(classes.lv256.states[size_t(fid)], gf)];
                if (rf.lam > 0.0) {
                  lam_f = rf.lam;
                  lim_f = rf.lam_inv_m;
                  exp_tot *= rf.exp_tg_lam;
                  step.cls_fid = fid;
                  step.cls_gf = uint8_t(gf);
                  step.cls_rf_disc = rf.disc;
                }
              }
              if (lam_c > 0.0 || lam_f > 0.0) {
                const double one_m_g = 1.0 - gam;
                double s_dir = one_m_g;
                if (exp_tot != 1.0) {
                  const double dg = gam + one_m_g * exp_tot;
                  gam = gam / dg;
                  s_dir = (one_m_g * exp_tot) / dg;
                }
                step.cont_scale_r = (s_dir / one_m_g) * (1.0 - lam_f) * (1.0 - lam_c);
                step.cls_c_scale = s_dir * (1.0 - lam_f) * lim_c;
                step.cls_f_scale = s_dir * lim_f;
              }
            }
          }
          keep *= gam;
        }
      }
      const uint32_t next_k = next_v ? uint32_t(flat_len(size_t(next_v))) : 0u, lo = next_k + 1u;
      if (lo <= hi && d0) {
        const double prod = discounts.product(lo, hi, Discounts::rbin(d0));
        step.share_int = keep * ((1.0 - prod) * fast_inv_u32(d0));
        keep *= prod;
      }
      if (step.is_raw || step.is_cont || step.share_int > 0.0) plan.nodes.push_back(step);
      if (!next_v || !next_k) break;
      v = next_v;
      k = next_k;
      raw = false;
    }
    plan.keep_total = keep;
  }

  void apply_base_plan(const BasePlan& plan, uint32_t order, double mult, const uint32_t* hist, size_t cur_len, bool act_cls, double* out) const {
    const double base_s = mult * plan.keep_total;
    const double* __restrict__ p1_ptr = p1.data();
    if (!act_cls) {
      for (uint32_t w = 0; w < V; ++w) out[w] = base_s * p1_ptr[w];
    } else {
      const uint8_t lab0 = classes.labels[hist[cur_len - 1u]];
      const uint32_t gc0 = uint32_t(lab0 >> classes.coarse_shift);
      const size_t bc_off = size_t(gc0) * V;
      const auto* lut_c = classes.root_lut_c.data() + size_t(gc0) * 256u;
      const auto& rc_c = classes.root_rc_c[gc0];
      if (!classes.has_fine) {
        for (uint32_t w = 0; w < V; ++w) {
          double b = p1_ptr[w];
          const uint32_t c0c = classes.bottom_c[bc_off + w];
          if (c0c < 256u) { const auto& rm = lut_c[c0c]; b = rm.keep * b + rm.direct; }
          else b = (1.0 - rc_c.lam) * b + std::max(double(c0c) - rc_c.disc, 0.0) * rc_c.lam_inv_m;
          out[w] = base_s * b;
        }
      } else {
        const uint32_t gf0 = uint32_t(classes.fine_map[lab0]);
        const size_t bf_off = size_t(gf0) * V;
        const auto* lut_f = classes.root_lut_f.data() + size_t(gf0) * 64u;
        const auto& rc_f = classes.root_rc_f[gf0];
        for (uint32_t w = 0; w < V; ++w) {
          double b = p1_ptr[w];
          const uint32_t c0c = classes.bottom_c[bc_off + w];
          if (c0c < 256u) { const auto& rm = lut_c[c0c]; b = rm.keep * b + rm.direct; }
          else b = (1.0 - rc_c.lam) * b + std::max(double(c0c) - rc_c.disc, 0.0) * rc_c.lam_inv_m;
          const uint32_t c0f = classes.bottom_f[bf_off + w];
          if (c0f < 64u) { const auto& rm = lut_f[c0f]; b = rm.keep * b + rm.direct; }
          else b = (1.0 - rc_f.lam) * b + std::max(double(c0f) - rc_f.disc, 0.0) * rc_f.lam_inv_m;
          out[w] = base_s * b;
        }
      }
    }
    add_base_terms(plan, order, mult, out);
  }

  void add_base_terms(const BasePlan& plan, uint32_t order, double mult, double* out) const {
    if (plan.leaf_tok < V) out[plan.leaf_tok] += mult * plan.leaf_mass;
    if (plan.p2_tok_a < V) out[plan.p2_tok_a] += mult * plan.p2_mass_a;
    if (plan.p2_tok_b < V) out[plan.p2_tok_b] += mult * plan.p2_mass_b;
    for (const auto& s : plan.nodes) {
      if (s.is_inl) {
        const uint32_t tok = node_inline_tok(size_t(s.v));
        if (s.is_raw) {
          const uint64_t c = uint64_t(occ_any(node_inline_dst(size_t(s.v))));
          if (c) {
            const D3& D = discounts.at(order, s.raw_rbin);
            out[tok] += (mult * s.keep_raw) * (std::max(double(c) - disc_of(c, D), 0.0) / double(s.raw_tf));
          }
        }
        if (s.is_cont) {
          const D3& D = discounts.at(s.k + 1u, s.cont_rbin);
          const double dc = D[s.cont_tot < 3u ? s.cont_tot - 1u : 2u];
          const double inv_tot = (s.cont_tot == 1u) ? 1.0 : (1.0 / double(s.cont_tot));
          out[tok] += (mult * s.keep_cont) * (std::max(double(s.cont_tot) - dc, 0.0) * inv_tot);
        }
        if (s.share_int > 0.0) out[tok] += mult * s.share_int;
      } else {
        const uint64_t non_sep_end = s.hi_e - uint64_t(s.has_sep);
        const double share_m = mult * s.share_int;
        if (s.is_raw) {
          const D3& D = discounts.at(order, s.raw_rbin);
          const double kr = mult * s.keep_raw, inv_tf = 1.0 / double(s.raw_tf);
          for_flat_edges(s.lo_e, non_sep_end, [&](uint64_t, uint32_t tok, IdxT dst) {
            const uint64_t c = uint64_t(occ_any(dst));
            double add = share_m;
            if (c) add += kr * (std::max(double(c) - disc_of(c, D), 0.0) * inv_tf);
            out[tok] += add;
          });
        } else if (s.is_cont) {
          const D3& D = discounts.at(s.k + 1u, s.cont_rbin);
          const double kc = mult * s.keep_cont * s.cont_scale_r, inv_tot = 1.0 / double(s.cont_tot);
          const bool do_c = (s.cls_c_scale > 0.0), do_f = (s.cls_f_scale > 0.0);
          const double cs_m = mult * s.keep_cont * s.cls_c_scale, fs_m = mult * s.keep_cont * s.cls_f_scale;
          const LinkT kk = LinkT(s.k);
          for_flat_edges(s.lo_e, non_sep_end, [&](uint64_t e, uint32_t tok, IdxT dst) {
            const uint64_t c = uint64_t(cstar_at_noloo(kk, dst));
            double add = share_m;
            if (c) add += kc * (std::max(double(c) - disc_of(c, D), 0.0) * inv_tot);
            if (do_c) {
              const uint32_t cc = classes.lv64.count(size_t(s.cls_cid), s.cls_gc, e);
              if (cc) add += cs_m * std::max(double(cc) - s.cls_rc_disc, 0.0);
            }
            if (do_f) {
              const uint32_t cf = classes.lv256.count(size_t(s.cls_fid), s.cls_gf, e);
              if (cf) add += fs_m * std::max(double(cf) - s.cls_rf_disc, 0.0);
            }
            out[tok] += add;
          });
        } else if (share_m > 0.0) {
          for_flat_edges(s.lo_e, non_sep_end, [&](uint64_t, uint32_t tok, IdxT) { out[tok] += share_m; });
        }
      }
    }
  }

  void predict_next_probs(const Cursor& st, const uint32_t* hist, size_t cur_len, uint32_t order,
                          uint32_t cache_max_d, bool use_cache, bool act_cls, const doc_cache::State* cs,
                          const doc_cache::Cfg* cfg,
                          BasePlan& base_plan, doc_cache::State::MixPlan& mix_plan, double* out) const {
    if (cur_len == 0u) { std::copy_n(p_emp.data(), V, out); return; }
    if (order == 1u) {
      if (!use_cache) { std::copy_n(p_emp.data(), V, out); return; }
      cs->prepare_mix_plan(hist, uint32_t(cur_len), 1.0, 0u, *cfg, mix_plan);
      const double sg = mix_plan.scale_glob;
      const double* __restrict__ pe = p_emp.data();
      for (uint32_t w = 0; w < V; ++w) out[w] = sg * (pe[w] > kProbFloor ? pe[w] : kProbFloor);
      cs->apply_mix_sparse(mix_plan, out);
      return;
    }
    build_base_plan(st, order, hist, cur_len, act_cls, base_plan);
    if (!use_cache) { apply_base_plan(base_plan, order, 1.0, hist, cur_len, act_cls, out); return; }
    cs->prepare_mix_plan(hist, uint32_t(cur_len), base_plan.keep_total, cache_max_d, *cfg, mix_plan);
    double bot_keep = 1.0;
    if (act_cls) {
      const uint8_t lab0 = classes.labels[hist[cur_len - 1u]];
      bot_keep *= (1.0 - classes.root_rc_c[size_t(lab0 >> classes.coarse_shift)].lam);
      if (classes.has_fine) bot_keep *= (1.0 - classes.root_rc_f[size_t(classes.fine_map[lab0])].lam);
    }
    if (__builtin_expect(base_plan.keep_total * bot_keep * kUnigramEps > 1e-294 * double(V), 1)) {
      apply_base_plan(base_plan, order, mix_plan.scale_glob, hist, cur_len, act_cls, out);
      cs->apply_mix_sparse(mix_plan, out);
    } else {
      apply_base_plan(base_plan, order, 1.0, hist, cur_len, act_cls, out);
      const double sg = mix_plan.scale_glob;
      for (uint32_t w = 0; w < V; ++w) out[w] = sg * (out[w] > kProbFloor ? out[w] : kProbFloor);
      cs->apply_mix_sparse(mix_plan, out);
    }
  }

  static inline doc_cache::State& tls_cache_state(uint32_t vocab) {
    static thread_local doc_cache::State cs;
    cs.init(vocab);
    cs.reset();
    return cs;
  }

  static inline BasePlan& tls_base_plan() { static thread_local BasePlan bp; return bp; }
  static inline doc_cache::State::MixPlan& tls_mix_plan() {
    static thread_local doc_cache::State::MixPlan mp;
    return mp;
  }

  Cursor prefix_cursor(const uint32_t* prefix, size_t n, uint32_t order, doc_cache::State* cs) const {
    const Statistics<false> full{*this, nullptr};
    const size_t start = order && n >= order ? n - (order - 1u) : 0;
    const uint32_t depth = doc_cache::max_depth_for(order);
    Cursor st;
    for (size_t i = cs ? 0 : start; i < n; ++i) {
      if (i >= start) st.template advance_t<EdgeSpec::Runtime>(full, prefix[i], order);
      if (cs) cs->update_only(prefix, uint32_t(i), prefix[i], depth);
    }
    return st;
  }

  void next_probs(const uint32_t* prefix, size_t prefix_len, uint32_t order, bool use_cache, bool use_cls, double* out_probs) override {
    if (prefix_len >= size_t(UINT32_MAX)) throw std::overflow_error("prefix length exceeds uint32_t limit");
    for (size_t i = 0; i < prefix_len; ++i) if (prefix[i] >= V) throw std::invalid_argument("token exceeds vocabulary");
    const auto q = prepare_query(order, prefix_len + 1, use_cache, use_cls);
    const auto cfg = q.cache ? doc_cache::decode_cfg(cache_params) : doc_cache::Cfg{};
    auto* cs = q.cache ? &tls_cache_state(V) : nullptr;
    const Cursor st = prefix_cursor(prefix, prefix_len, order, cs);
    predict_next_probs(st, prefix, prefix_len, order, doc_cache::max_depth_for(order), q.cache, q.cls, cs, q.cache ? &cfg : nullptr,
                       tls_base_plan(), tls_mix_plan(), out_probs);
  }

  size_t generate(const uint32_t* prefix, size_t prefix_len, size_t max_tokens, uint32_t order,
                  double temperature, int64_t eos_token, uint64_t seed, bool use_cache, bool use_cls, uint32_t* out_tokens) override {
    if (!(std::isfinite(temperature) && temperature >= 0.0)) throw std::invalid_argument("temperature must be a non-negative finite number");
    if (eos_token >= int64_t(V)) throw std::invalid_argument("eos_token exceeds vocabulary");
    if (prefix_len + max_tokens >= size_t(UINT32_MAX)) throw std::overflow_error("sequence length exceeds uint32_t limit");
    for (size_t i = 0; i < prefix_len; ++i) if (prefix[i] >= V) throw std::invalid_argument("token exceeds vocabulary");
    if (max_tokens == 0u) return 0u;
    const auto q = prepare_query(order, prefix_len + max_tokens, use_cache, use_cls);
    const auto cfg = q.cache ? doc_cache::decode_cfg(cache_params) : doc_cache::Cfg{};
    const uint32_t cache_max_d = doc_cache::max_depth_for(order);
    auto* cs = q.cache ? &tls_cache_state(V) : nullptr;
    Cursor st = prefix_cursor(prefix, prefix_len, order, cs);
    const Statistics<false> full{*this, nullptr};
    const bool need_hist = q.cache || q.cls;
    const bool greedy = temperature == 0.0 && !need_hist && max_tokens > 1 && V >= 256;
    if (greedy && order == 1u) {
      const auto w = uint32_t(std::max_element(p_emp.begin(), p_emp.end()) - p_emp.begin());
      const size_t count = int64_t(w) == eos_token ? 1u : max_tokens;
      std::fill_n(out_tokens, count, w);
      return count;
    }
    uint32_t peak = V;
    double left_max = 0.0;
    std::vector<uint32_t> hist;
    if (need_hist) {
      hist.reserve(prefix_len + max_tokens);
      if (prefix_len) hist.assign(prefix, prefix + prefix_len);
    }
    std::vector<double> probs(V);
    BasePlan& base_plan = tls_base_plan();
    doc_cache::State::MixPlan& mix_plan = tls_mix_plan();
    SampleRng rng(seed);
    for (size_t gen = 0; gen < max_tokens; ++gen) {
      const size_t cur_len = prefix_len + gen;
      uint32_t next_w = 0;
      const uint32_t last = greedy && cur_len ? (gen ? out_tokens[gen - 1u] : prefix[prefix_len - 1u]) : V;
      const IdxT root = last < V ? root_trans[last] : 0;
      if (last < V && (!root || size_t(root) >= n_states || deg_non_sep(root) <= V / 8u)) {
        // Only successors of the last token can gain mass above the scaled unigram base.
        if (peak == V) {
          peak = 0;
          for (uint32_t w = 1; w < V; ++w) if (p1[w] > p1[peak]) { left_max = p1[peak]; peak = w; }
        }
        build_base_plan(st, order, nullptr, cur_len, false, base_plan);
        const double scale = base_plan.keep_total;
        next_w = peak;
        double best = scale * p1[peak];
        // Rounding may tie an earlier token with the scaled maximum.
        if (peak && scale * left_max == best) {
          for (uint32_t w = 0; w < peak; ++w) if (scale * p1[w] == best) { next_w = w; break; }
        }
        for_root_successors(last, [&](uint32_t w) { probs[w] = scale * p1[w]; });
        add_base_terms(base_plan, order, 1.0, probs.data());
        for_root_successors(last, [&](uint32_t w) {
          if (probs[w] > best || (probs[w] == best && w < next_w)) { best = probs[w]; next_w = w; }
        });
      } else {
        predict_next_probs(st, need_hist ? hist.data() : nullptr, cur_len, order, cache_max_d, q.cache, q.cls, cs,
                           q.cache ? &cfg : nullptr, base_plan, mix_plan, probs.data());
        if (temperature == 0.0) {
          double best = probs[0];
          for (uint32_t w = 1; w < V; ++w) if (probs[w] > best) { best = probs[w]; next_w = w; }
        }
      }
      if (temperature != 0.0) {
        double sum = 1.0;
        if (temperature != 1.0) {
          double pmax = 0.0;
          for (uint32_t w = 0; w < V; ++w) if (probs[w] > pmax) pmax = probs[w];
          const double inv_max = (pmax > 0.0) ? (1.0 / pmax) : 1.0, inv_t = 1.0 / temperature;
          sum = 0.0;
          for (uint32_t w = 0; w < V; ++w) {
            const double pw = probs[w];
            const double s = (pw > 0.0) ? ((pw >= pmax) ? 1.0 : std::pow(pw * inv_max, inv_t)) : 0.0;
            probs[w] = s;
            sum += s;
          }
        }
        double r = rng.next_u01() * sum;
        for (uint32_t w = 0; w < V; ++w) {
          const double pw = probs[w];
          if (pw > 0.0) next_w = w;
          if (r < pw) { next_w = w; break; }
          r -= pw;
        }
      }
      out_tokens[gen] = next_w;
      if (eos_token >= 0 && int64_t(next_w) == eos_token) return gen + 1u;
      if (gen + 1u < max_tokens) {
        if (order != 1u) st.template advance_t<EdgeSpec::Runtime>(full, next_w, order);
        if (need_hist) hist.push_back(next_w);
        if (cs) cs->update_only(hist.data(), uint32_t(cur_len), next_w, cache_max_d);
      }
    }
    return max_tokens;
  }

  // ---- [5.8] Training Evaluation (train_bits) & Document-Prefix Cache Fitting (fit_cache) ----
  template <bool LOO, bool WithCls> double training_pass(uint32_t order, bool use_cache) const {
    if (!n_docs || !total_tokens) return 0.0;
    const auto cfg = use_cache ? doc_cache::decode_cfg(cache_params) : doc_cache::Cfg{};
    const size_t count = n_docs, chunk = (use_cache || WithCls) ? 2 : 4;
    std::vector<double> losses(count, 0.0);
    std::vector<size_t> dorder;
    if (use_cache || WithCls || (LOO && order == 0)) {
      dorder.resize(count);
      std::iota(dorder.begin(), dorder.end(), 0);
      if (use_cache || WithCls) std::sort(dorder.begin(), dorder.end(), [&](size_t a, size_t b) {
        return doc_starts[a + 1] - doc_starts[a] > doc_starts[b + 1] - doc_starts[b];
      });
    }
    if constexpr (LOO && !WithCls) if (order == 0) {
      for_docs_loo_pb(dorder, worker_count(count, threads), [&](int) {
        doc_cache::State cs;
        if (use_cache) cs.init(V);
        return [&, cs = std::move(cs)](size_t k, const uint32_t* doc, uint32_t length, auto&& run_toks) mutable {
          if (use_cache) cs.reset();
          double sum = 0.0;
          run_toks([&](uint32_t i, double pg, double bk) {
            if (use_cache && i) pg = cs.template step_mix<false>(doc, i, doc[i], pg, bk, doc_cache::kMaxTrieDepth, cfg);
            else if (use_cache && length > 1) cs.observe_first(doc[0]);
            sum += token_bits(pg);
          });
          losses[dorder[k]] = sum;
        };
      });
      return sum_doc_bits(losses, false, use_cache);
    }
    return dispatch_order_mode(order, [&](auto oi_t, auto es_t) {
      constexpr bool OI = decltype(oi_t)::value;
      constexpr EdgeSpec ES = decltype(es_t)::value;
      const cls_mle::Cfg ccfg = WithCls ? cls_mle::decode_cfg(cls_params, classes.has_fine) : cls_mle::Cfg{};
      std::atomic<size_t> next{0};
      parallel_for(count, threads, [&](size_t, size_t, int) {
        std::vector<uint32_t> buffer;
        doc_cache::State cs;
        if (use_cache) cs.init(V);
        ExclTable excluded;
        const Statistics<true> stats{*this, &excluded};
        ClassFold cfold;
        for (;;) {
          const size_t start = next.fetch_add(chunk, std::memory_order_relaxed);
          if (start >= count) break;
          for (size_t k = start, stop = std::min(count, start + chunk); k < stop; ++k) {
            const size_t d = (use_cache || WithCls) ? dorder[k] : k, begin = doc_starts[d] + 1, end = doc_starts[d + 1];
            if (begin == end) continue;
            const uint32_t length = uint32_t(end - begin);
            const uint32_t* doc = doc_view(begin, end, buffer);
            if constexpr (LOO) prepare_doc_excl<ES>(doc, length, begin, end, order == 1 ? UINT32_MAX : doc_leaf_from_t<ES>(doc, length), order, excluded);
            losses[d] = score_doc_impl<LOO, OI, ES, WithCls>(LOO ? &stats : nullptr, doc, length, order, nullptr, use_cache, &cs, &cfg, WithCls ? &cfold : nullptr, WithCls ? &ccfg : nullptr);
          }
        }
      });
      return sum_doc_bits(losses, true, use_cache || WithCls);
    });
  }

  double train_bits(uint32_t order, bool loo, bool use_cache, bool use_cls) override {
    if (!use_cache && !use_cls && order == 0 && loo) {
      std::lock_guard<std::mutex> lk(loo_mu);
      if (loo_inf_bits) return *loo_inf_bits;
    }
    const auto q = prepare_query(order, max_doc_len, use_cache, use_cls);
    const double bits = q.cls
        ? (loo ? training_pass<true, true>(order, q.cache) : training_pass<false, true>(order, q.cache))
        : (loo ? training_pass<true, false>(order, q.cache) : training_pass<false, false>(order, q.cache));
    if (!use_cache && !use_cls && order == 0 && loo) {
      std::lock_guard<std::mutex> lk(loo_mu);
      loo_inf_bits = bits;
    }
    return bits;
  }

  template <typename MakeWorker>
  void for_docs_loo_pb(const std::vector<size_t>& dlist, int nt, MakeWorker&& make_worker) const {
    run_loo_batches_t<true>(nullptr, cached_rep, cached_has_p2, nullptr, &dlist, nt, nullptr, [](int) {},
      [&](int tid, auto&& run_loop) {
        auto on_doc = make_worker(tid);
        run_loop([&](size_t k, const LooDocCtx& ctx) {
          on_doc(k, ctx.doc, ctx.Le, [&](auto&& on_tok) { walk_doc_loo_core<3>(ctx, LooOptSink<>{}, on_tok); });
        }, []() {});
      });
  }

  struct ExtensionPlan {
    std::vector<size_t> dorder, warm_docs;
    uint64_t warm_toks = 0;
    bool is_full_tape = false;
  };

  ExtensionPlan extension_plan() const {
    constexpr uint64_t budget = 2'000'000;
    ExtensionPlan plan;
    auto length = [&](size_t d) { return uint32_t(doc_starts[d + 1] - doc_starts[d] - 1); };
    plan.is_full_tape = total_tokens <= budget;
    auto& docs = plan.is_full_tape ? plan.warm_docs : plan.dorder;
    docs.reserve(n_docs);
    for (size_t d = 0; d < n_docs; ++d) if (length(d)) docs.push_back(d);
    std::sort(docs.begin(), docs.end(), [&](size_t a, size_t b) { return length(a) > length(b); });
    if (plan.is_full_tape) plan.warm_toks = total_tokens;
    else {
      plan.warm_docs = select_hash_docs(n_docs, length, [&](size_t d) {
        const size_t beg = doc_starts[d] + 1;
        return hash_doc_content_fn(length(d), [&](uint32_t i) { return corpus_at(beg + i); });
      }, budget, threads, &plan.warm_toks);
      if (plan.warm_toks > 2 * budget) plan.warm_docs.clear();
    }
    return plan;
  }

  template <size_t NP> BoxLmOpts<NP> extension_options(bool did_warm, double warm_damp) const {
    const double Nd = double(total_tokens);
    BoxLmOpts<NP> fopt;
    fopt.max_iters = did_warm ? 2 : 8;
    fopt.max_tries = 6;
    fopt.damp_init = did_warm ? std::max(warm_damp, 0.05) : 1e-2;
    fopt.gnorm_tol = 1e-4;
    fopt.move_tol = 1e-5;
    fopt.act_tol = 5e-6 * Nd;
    fopt.qdec_tol = 2e-5 * Nd;
    fopt.cheap_retry_f_only = true;
    fopt.allow_shortcut = true;
    if (did_warm) {
      fopt.sc_cubic_tol = 5e-6 * Nd;
      fopt.sc_qdec_tol = 5e-5 * Nd;
      fopt.last_cubic_tol = fopt.last_qdec_tol = 1.5e-4 * Nd;
    }
    return fopt;
  }

  void fit_cache_impl(const std::array<double, doc_cache::kNP>* warm_th = nullptr) {
    constexpr size_t kP = doc_cache::kNP;
    std::array<double, kP> th = warm_th ? *warm_th : doc_cache::kInitTheta;
    if (max_doc_len <= 1) { cache_params = th; cache_fitted = true; return; }
    const auto plan = extension_plan();
    const auto& warm_docs = plan.warm_docs;
    double warm_damp = 1e-2;
    if (!warm_docs.empty()) {
      std::vector<doc_cache::DocTape> tapes(warm_docs.size());
      const int nt = worker_count(warm_docs.size(), threads);
      for_docs_loo_pb(warm_docs, nt, [&](int) {
        doc_cache::State cs;
        cs.init(V);
        return [&, cs = std::move(cs)](size_t idx, const uint32_t* doc, uint32_t length, auto&& run_toks) mutable {
          cs.reset();
          auto& tp = tapes[idx];
          tp.toks.reserve(length > 1u ? length - 1u : 0u);
          tp.steps.reserve(length * 2u);
          run_toks([&](uint32_t i, double pg, double bk) {
            if (i == 0u) { tp.b0_bits = token_bits(pg); if (length > 1u) cs.observe_first(doc[0]); }
            else cs.step_record(doc, i, doc[i], pg, bk, tp);
          });
        };
      });
      const size_t n_tp = tapes.size();
      BoxLmOpts<kP> wopt(-10.0, 10.0);
      wopt.max_iters = plan.is_full_tape ? 32 : 24;
      wopt.act_tol = wopt.qdec_tol = plan.is_full_tape ? (double(plan.warm_toks) * 1e-9) : (double(plan.warm_toks) * 1e-6);
      warm_damp = solve_box_lm<kP>(th, wopt, [&](const std::array<double, kP>& cur_th, double& out_f, double* out_g, double* out_h, bool) {
        const doc_cache::Cfg cfg = doc_cache::decode_cfg(cur_th);
        std::vector<doc_cache::AccFGH> accs(static_cast<size_t>(nt));
        std::atomic<size_t> nx{0};
        parallel_for(size_t(nt), nt, [&](size_t, size_t, int tid) {
          for (size_t s; (s = nx.fetch_add(4, std::memory_order_relaxed)) < n_tp;)
            for (size_t k = s, stop = std::min(n_tp, s + 4); k < stop; ++k) doc_cache::eval_doc_tape_fgh(tapes[k], cfg, accs[size_t(tid)]);
        });
        doc_cache::AccFGH::reduce(accs, cur_th, out_f, out_g, out_h, true);
      });
      std::vector<doc_cache::DocTape>().swap(tapes);
    }
    if (!plan.is_full_tape) {
      const int nt = worker_count(plan.dorder.size(), threads);
      auto eval_full = [&](const std::array<double, kP>& cur_th, double& out_f, double* out_g, double* out_h, bool need_gh) {
        const doc_cache::Cfg cfg = doc_cache::decode_cfg(cur_th);
        std::vector<doc_cache::AccFGH> accs(static_cast<size_t>(nt));
        auto run_pass = [&](auto gh_tag) {
          constexpr bool GH = decltype(gh_tag)::value;
          for_docs_loo_pb(plan.dorder, nt, [&](int tid) {
            doc_cache::State cs;
            cs.init(V);
            return [&, tid, cs = std::move(cs)](size_t, const uint32_t* doc, uint32_t length, auto&& run_toks) mutable {
              cs.reset();
              double dbits = 0.0, dg[kP]{}, dh[kP][kP]{};
              run_toks([&](uint32_t i, double pg, double bk) {
                if (i == 0u) { dbits = token_bits(pg); if (length > 1u) cs.observe_first(doc[0]); }
                else if constexpr (GH) {
                  double dp[kP];
                  ag::accum_fgh(cs.template step_mix<true>(doc, i, doc[i], pg, bk, doc_cache::kMaxTrieDepth, cfg, dp), dp, dbits, dg, dh);
                }
                else dbits += token_bits(cs.template step_mix<false>(doc, i, doc[i], pg, bk, doc_cache::kMaxTrieDepth, cfg));
              });
              if constexpr (GH) accs[size_t(tid)].add(dbits, dg, dh);
              else accs[size_t(tid)].bits.add(dbits);
            };
          });
        };
        if (need_gh) run_pass(std::true_type{});
        else run_pass(std::false_type{});
        doc_cache::AccFGH::reduce(accs, cur_th, out_f, out_g, out_h, need_gh);
      };
      const auto fopt = extension_options<kP>(!warm_docs.empty(), warm_damp);
      solve_box_lm<kP>(th, fopt, eval_full);
    }
    cache_params = th;
    cache_fitted = true;
    ag_trim_heap();
  }

  void fit_cache(const std::array<double, doc_cache::kNP>* warm_th = nullptr) override {
    std::lock_guard<std::mutex> lock(cache_mu);
    if (cache_fitted) return;
    fit_cache_impl(warm_th);
  }

  // ---- [5.9] Word-Class Partitioning, Row Collection & Fitting (fit_cls) ----
  template <typename Emit>
  inline void for_root_successors(uint32_t w, Emit&& emit) const {
    const IdxT v = root_trans[w];
    if (!v) return;
    if (is_leaf(v)) {
      const size_t pos = leaf_pos_of(v) + 1;
      if (pos < corpus_len) { const uint32_t y = corpus_at(pos); if (y < V) emit(y); }
      return;
    }
    if (is_p2(v)) {
      const auto& pr = p2_of(v);
      uint32_t y0 = (size_t(pr.p0) + 1 < corpus_len) ? corpus_at(size_t(pr.p0) + 1) : V;
      uint32_t y1 = (size_t(pr.p1) + 1 < corpus_len) ? corpus_at(size_t(pr.p1) + 1) : V;
      if (y0 > y1) std::swap(y0, y1);
      if (y0 < V) emit(y0);
      if (y1 < V && y1 != y0) emit(y1);
      return;
    }
    for_non_sep_edges(v, [&](uint32_t y, IdxT) { emit(y); });
  }

  void partition_cls(int nt) {
    classes.labels.assign(V, 0u);
    std::vector<uint32_t> words, degree(V, 0u);
    for (uint32_t w = 0; w < V; ++w) {
      const IdxT v = root_trans[w];
      if (v && size_t(v) < n_states) degree[w] = deg_non_sep(v);
      else for_root_successors(w, [&](uint32_t) { ++degree[w]; });
      if (degree[w]) words.push_back(w);
    }
    if (words.empty()) { classes.groups_c = classes.groups_f = 1; classes.enabled = false; return; }
    std::sort(words.begin(), words.end(), [&](uint32_t a, uint32_t b) {
      return degree[a] != degree[b] ? degree[a] > degree[b] : a < b;
    });
    constexpr unsigned K = 64u;
    const unsigned cap = std::min<unsigned>(K, unsigned(words.size()));
    auto phi = [](uint64_t n) { return n ? double(n) * std::log(double(n)) : 0.0; };
    std::vector<double> gain(words.size() + 1);
    for (size_t i = 0; i < gain.size(); ++i) gain[i] = phi(i + 1) - phi(i);
    struct alignas(64) Follower64 {
      double add[K];
      uint32_t count[K];
    };
    std::vector<uint32_t> dense;
    size_t dsize = V;
    if (V > corpus_len) {
      dense.resize(V);
      dsize = 0;
      for (uint32_t w = 0; w < V; ++w) if (root_trans[w]) dense[w] = uint32_t(dsize++);
    }
    std::vector<Follower64> rows(dsize);
    auto foll = [&](uint32_t y) -> Follower64& { return rows[dense.empty() ? y : dense[y]]; };
    std::array<uint64_t, K> totals{};
    for (unsigned pass = 0; pass < 2; ++pass) {
      for (unsigned i = 0; i < words.size(); ++i) {
        const uint32_t w = words[i], old = classes.labels[w];
        unsigned best = i;
        if (pass || i >= cap) {
          std::array<double, K> delta{};
          double stay = 0.0;
          for_root_successors(w, [&](uint32_t y) {
            const auto& row = foll(y);
            if (pass) stay += gain[row.count[old] - 1u];
            for (unsigned g = 0; g < cap; ++g) delta[g] += row.add[g];
          });
          if (pass) delta[old] = stay;
          for (unsigned g = 0; g < cap; ++g) {
            const uint64_t n = totals[g] - (pass && g == old ? degree[w] : 0u);
            delta[g] -= phi(n + degree[w]) - phi(n);
          }
          best = unsigned(std::max_element(delta.begin(), delta.begin() + cap) - delta.begin());
        }
        if (pass && best == old) continue;
        if (pass) totals[old] -= degree[w];
        totals[best] += degree[w];
        classes.labels.mut(w) = uint8_t(best);
        for_root_successors(w, [&](uint32_t y) {
          auto& row = foll(y);
          if (pass) row.add[old] = gain[--row.count[old]];
          row.add[best] = gain[++row.count[best]];
        });
      }
    }
    std::vector<Follower64>().swap(rows);
    std::array<uint8_t, K> used{};
    for (uint32_t w = 0; w < V; ++w) used[classes.labels[w]] = 1u;
    uint32_t gc_cnt = 0;
    for (auto& id : used) if (id) id = uint8_t(gc_cnt++);
    for (uint32_t w = 0; w < V; ++w) classes.labels.mut(w) = used[classes.labels[w]];
    classes.groups_c = gc_cnt;
    classes.enabled = (gc_cnt > 1u && gc_cnt < V);
    classes.coarse_shift = 0u;
    classes.has_fine = false;
    classes.groups_f = gc_cnt;
    if (!classes.enabled) return;

    std::array<std::vector<uint32_t>, 64> buckets;
    for (uint32_t w : words) buckets[classes.labels[w]].push_back(w);
    std::vector<uint8_t> sub_lab(V, 0u);
    parallel_for(gc_cnt, worker_count(gc_cnt, nt), [&](size_t lo, size_t hi, int) {
      std::vector<uint32_t> ys, y_id(V, UINT32_MAX);
      struct F4 {
        double add[4];
        uint32_t cnt[4];
      };
      std::vector<F4> frows;
      for (size_t c = lo; c < hi; ++c) {
        const auto& bw = buckets[c];
        if (bw.size() < 4u) continue;
        const unsigned ksub = std::min<unsigned>(4u, unsigned(bw.size() / 2u));
        ys.clear();
        for (uint32_t w : bw) for_root_successors(w, [&](uint32_t y) { if (y_id[y] == UINT32_MAX) { y_id[y] = uint32_t(ys.size()); ys.push_back(y); } });
        frows.assign(ys.size(), F4{{0, 0, 0, 0}, {0, 0, 0, 0}});
        std::array<uint64_t, 4> tot4{};
        for (unsigned pass = 0; pass < 2; ++pass) {
          for (unsigned i = 0; i < bw.size(); ++i) {
            const uint32_t w = bw[i], old = sub_lab[w];
            unsigned best = i;
            if (pass || i >= ksub) {
              double delta[4]{}, stay = 0.0;
              for_root_successors(w, [&](uint32_t y) {
                const auto& r = frows[y_id[y]];
                if (pass) stay += gain[r.cnt[old] - 1u];
                for (unsigned s = 0; s < ksub; ++s) delta[s] += r.add[s];
              });
              if (pass) delta[old] = stay;
              for (unsigned s = 0; s < ksub; ++s) {
                const uint64_t n = tot4[s] - (pass && s == old ? degree[w] : 0u);
                delta[s] -= phi(n + degree[w]) - phi(n);
              }
              best = unsigned(std::max_element(delta, delta + ksub) - delta);
            }
            if (pass && best == old) continue;
            if (pass) tot4[old] -= degree[w];
            tot4[best] += degree[w];
            sub_lab[w] = uint8_t(best);
            for_root_successors(w, [&](uint32_t y) {
              auto& r = frows[y_id[y]];
              if (pass) r.add[old] = gain[--r.cnt[old]];
              r.add[best] = gain[++r.cnt[best]];
            });
          }
        }
        std::array<uint8_t, 4> su{};
        for (uint32_t w : bw) su[sub_lab[w]] = 1u;
        uint8_t ns = 0;
        for (auto& x : su) if (x) x = ns++;
        for (uint32_t w : bw) sub_lab[w] = su[sub_lab[w]];
        for (uint32_t y : ys) y_id[y] = UINT32_MAX;
      }
    });
    classes.coarse_shift = 2u;
    std::array<uint8_t, 256> fseen{};
    for (uint32_t w = 0; w < V; ++w) {
      const uint8_t lab = uint8_t((classes.labels[w] << 2) | (degree[w] ? sub_lab[w] : 0u));
      classes.labels.mut(w) = lab;
      fseen[lab] = 1u;
    }
    uint32_t gf_cnt = 0;
    classes.fine_map.fill(0u);
    for (size_t i = 0; i < 256; ++i) if (fseen[i]) classes.fine_map[i] = uint8_t(gf_cnt++);
    classes.groups_f = gf_cnt;
    classes.has_fine = (gf_cnt > gc_cnt && gf_cnt < V);
    if (!classes.has_fine) {
      for (uint32_t w = 0; w < V; ++w) classes.labels.mut(w) = uint8_t(classes.labels[w] >> 2);
      classes.coarse_shift = 0u;
      classes.groups_f = gc_cnt;
    }
    build_cls_bottom(buckets, nt);
  }

  void build_cls_bottom(const std::array<std::vector<uint32_t>, 64>& buckets, int nt) {
    using Extras = std::vector<std::unordered_map<size_t, uint32_t>>;
    Extras coarse(classes.groups_c), fine(classes.has_fine ? classes.groups_f : 0);
    classes.bottom_c.small.assign(coarse.size() * V, 0u);
    classes.bottom_f.small.assign(fine.size() * V, 0u);
    auto increment = [](auto& table, auto& extra, size_t i) {
      auto& c = table.small.mut(i);
      if (c < 255u) ++c;
      else ++extra[i];
    };
    // Each fine class belongs to exactly one coarse class, so a worker owns both rows.
    steal_chunks(coarse.size(), 1, nt, [&](size_t g, int) {
      for (uint32_t w : buckets[g]) {
        const size_t f = classes.fine_map[classes.labels[w]];
        for_root_successors(w, [&](uint32_t y) {
          increment(classes.bottom_c, coarse[g], g * V + y);
          if (classes.has_fine) increment(classes.bottom_f, fine[f], f * V + y);
        });
      }
    });
    auto finish = [&](ByteTable<uint32_t>& table, const Extras& extras) {
      table.build_index(nt);
      table.large.assign(table.escaped.count(), 255u);
      for (const auto& row : extras) for (auto [i, n] : row) table.large.mut(table.escaped.rank(i)) += n;
    };
    finish(classes.bottom_c, coarse);
    if (classes.has_fine) finish(classes.bottom_f, fine);
    if (!classes.summarize_bottom(V, nt)) throw std::overflow_error("class count overflow");
  }

  void collect_cls_rows(int nt) {
    const double cost = std::log(32.0 * std::max<size_t>(1, corpus_len));
    const uint32_t floor = uint32_t(std::exp(1.0) * cost) + 1u;
    const bool with_fine = classes.has_fine;
    const uint8_t cshift = classes.coarse_shift;
    RankBits candidates;
    candidates.build(n_states, [&](size_t v) { return v > 0 && !node_is_inline(v) && uint64_t(node_tot_cs(v)) >= floor; }, nt);
    const size_t nr = candidates.count();
    if (!nr) { classes.build_directory(*this); return; }
    std::vector<IdxT> cids;
    cids.reserve(nr);
    std::vector<size_t> start;
    start.reserve(nr + 1);
    start.push_back(0);
    for (size_t w = 0; w < candidates.bits.size(); ++w) {
      for (uint64_t b = candidates.bits[w]; b; b &= b - 1) {
        const IdxT v = static_cast<IdxT>((w << 6) + ctz64(b));
        cids.push_back(v);
        start.push_back(start.back() + size_t(node_tot_cs(size_t(v))));
      }
    }
    BigVec<uint32_t> tickets(start.back(), UINT32_MAX);
    std::vector<std::atomic<size_t>> tail(nr);
    for (size_t r = 0; r < nr; ++r) tail[r].store(start[r], std::memory_order_relaxed);
    auto emit_ticket = [&](size_t r, uint32_t key_y) __attribute__((always_inline)) {
      const size_t pos = tail[r].fetch_add(1, std::memory_order_relaxed);
      if (pos < start[r + 1]) tickets[pos] = key_y;
    };
    RankBits need_x;
    need_x.build(n_states, [&](size_t v) {
      if (!v) return false;
      const LinkT lk = node_link(v);
      return lk > 0 && candidates.test(size_t(lk));
    }, nt);
    const size_t n_need = need_x.count();
    std::vector<std::atomic<uint32_t>> child_x(n_need);
    for (size_t i = 0; i < n_need; ++i) child_x[i].store(UINT32_MAX, std::memory_order_relaxed);
    std::vector<std::atomic<uint8_t>> seen(n_states);
    for (size_t i = 0; i < n_states; ++i) seen[i].store(0u, std::memory_order_relaxed);

    const size_t n_d = (doc_starts.size() > 1) ? (doc_starts.size() - 1) : 0;
    const int pnt = worker_count(n_d, nt);
    std::atomic<size_t> next_d{0};
    parallel_for(size_t(pnt), pnt, [&](size_t, size_t, int) {
      struct BDoc {
        std::vector<uint32_t> doc;
        size_t beg = 0, end = 0;
      };
      struct DI {
        const uint32_t* ptr;
        uint32_t len;
        size_t beg;
      };
      std::vector<BDoc> bdocs(16);
      std::vector<IdxT> brep, bpar;
      std::vector<uint32_t> bl2;
      std::vector<size_t> boff;
      for (;;) {
        const size_t d0 = next_d.fetch_add(16, std::memory_order_relaxed);
        if (d0 >= n_d) break;
        const size_t d1 = std::min(n_d, d0 + 16);
        for (size_t k = d0; k < d1;) {
          size_t nb = 0, btoks = 0;
          while (k < d1 && nb < 16u && (nb == 0 || btoks + size_t(doc_starts[k + 1] - doc_starts[k] - 1) <= 65536u)) {
            const size_t beg = size_t(doc_starts[k]) + 1, end = size_t(doc_starts[k + 1]);
            if (beg < end) {
              auto& bd = bdocs[nb++];
              bd.beg = beg;
              bd.end = end;
              doc_view(beg, end, bd.doc);
              btoks += end - beg;
            }
            ++k;
          }
          if (!nb) continue;
          compute_batch_rep_t<true>(nb, [&](size_t b) { return DI{bdocs[b].doc.data(), uint32_t(bdocs[b].end - bdocs[b].beg), bdocs[b].beg}; }, brep, boff, &bpar, &bl2);
          for (size_t b = 0; b < nb; ++b) {
            const auto& bd = bdocs[b];
            const uint32_t Le = uint32_t(bd.end - bd.beg);
            const size_t o = boff[b];
            const uint32_t* doc = bd.doc.data();
            for (uint32_t i = 0; i < Le; ++i) {
              const IdxT u_raw = brep[o + i];
              if (!u_raw) continue;
              const size_t pos = bd.beg + i;
              for (IdxT v = u_raw; v && !seen[size_t(v)].load(std::memory_order_relaxed); v = static_cast<IdxT>(node_link(size_t(v)))) {
                seen[size_t(v)].store(1u, std::memory_order_relaxed);
                if (need_x.test(size_t(v))) {
                  const IdxT u = static_cast<IdxT>(node_link(size_t(v)));
                  const size_t lu = size_t(flat_len(size_t(u)));
                  child_x[need_x.rank(size_t(v))].store(pos >= lu ? corpus_at(pos - lu) : V, std::memory_order_relaxed);
                }
              }
              if (candidates.test(size_t(u_raw))) {
                const uint32_t lu = uint32_t(flat_len(size_t(u_raw)));
                if (lu <= i) {
                  const uint32_t key = uint32_t(classes.labels[doc[i - lu]]) << ClsIndex::kClsShift;
                  const size_t r = candidates.rank(size_t(u_raw));
                  const IdxT par = bpar[o + i];
                  const uint32_t l2 = bl2[o + i];
                  if (par != kNoPar && l2 >= lu + 1u) {
                    if (pos < size_t(par)) {
                      const uint32_t y0 = (i + 1u < Le) ? doc[i + 1u] : V;
                      const uint32_t y1 = (size_t(par) + 1 < corpus_len) ? corpus_at(size_t(par) + 1) : V;
                      if (y0 < V) emit_ticket(r, key | y0);
                      if (y1 < V && y1 != y0) emit_ticket(r, key | y1);
                    }
                  } else if (i + 1u < Le) {
                    emit_ticket(r, key | doc[i + 1u]);
                  }
                }
              }
            }
          }
        }
      }
    });
    std::vector<std::atomic<uint8_t>>().swap(seen);

    if (n_need) {
      parallel_for(need_x.bits.size(), nt, [&](size_t lo, size_t hi, int) {
        for (size_t w = lo; w < hi; ++w) {
          uint64_t b = need_x.bits[w];
          if (!b) continue;
          for (size_t idx = need_x.word_pos(w), base = w << 6; b; b &= b - 1, ++idx) {
            const uint32_t x = child_x[idx].load(std::memory_order_relaxed);
            if (x >= V) continue;
            const IdxT v = static_cast<IdxT>(base + ctz64(b)), u = static_cast<IdxT>(node_link(size_t(v)));
            const size_t r = candidates.rank(size_t(u));
            const uint32_t key = uint32_t(classes.labels[x]) << ClsIndex::kClsShift;
            for_non_sep_edges(v, [&](uint32_t y, IdxT) { emit_ticket(r, key | y); });
          }
        }
      });
    }
    std::vector<std::atomic<uint32_t>>().swap(child_x);
    need_x.release();

    struct Cell { uint32_t y, g, count; };
    struct Batch64 {
      std::vector<IdxT> ids, codes;
      std::vector<typename ClsIndex::State64> states;
      std::vector<ClsTotals> rows;
      std::vector<uint32_t> pool;
    };
    struct Batch256 {
      std::vector<IdxT> ids, codes;
      std::vector<typename ClsIndex::State256> states;
      std::vector<ClsTotals> rows;
      std::vector<uint32_t> pool;
    };
    constexpr size_t kB = 64u;
    const size_t n_chunks = (nr + kB - 1u) / kB;
    std::vector<Batch64> ch64(n_chunks);
    std::vector<Batch256> ch256(with_fine ? n_chunks : 0);
    std::atomic<bool> ok{true};
    auto eval_gain = [](const Cell* cs, size_t nc, uint32_t z, uint32_t u, uint32_t n_base, const std::vector<uint32_t>& base_cnt) -> double {
      if (z <= u || n_base <= 1u) return 0.0;
      const double n = double(z - 1u), keep = double(u) / n;
      const double scale = (1.0 - keep) * double(n_base - 1u) / (n - 0.5 * double(u));
      double g = 0.0;
      for (size_t j = 0; j < nc; ++j) {
        const uint32_t c = cs[j].count, r = base_cnt[cs[j].y];
        if (c == 1u) { if (r > 1u) g += std::log(double(u - 1u) / n); }
        else if (n > double(u) && r > 1u) g += double(c) * std::log(keep + scale * (double(c) - 1.5) / double(r - 1u));
      }
      return g;
    };
    parallel_for(n_chunks, nt, [&](size_t lo, size_t hi, int) {
      std::vector<uint32_t> pooled(V, 0u), c_cnt(with_fine ? V : 0, 0u), ordinal(V, 0u), c_ys;
      std::vector<Cell> cells64, cells256, tmp_c, tmp_f;
      std::vector<ClsTotals> rows64, rows256;
      std::vector<uint64_t> masks64;
      std::vector<uint8_t> width;
      std::vector<std::vector<std::pair<uint8_t, uint32_t>>> f_edge_list;
      for (size_t j = lo; j < hi && ok.load(std::memory_order_relaxed); ++j) {
        auto& o64 = ch64[j];
        Batch256* o256 = with_fine ? &ch256[j] : nullptr;
        for (size_t i = j * kB, i_end = std::min(nr, (j + 1) * kB); i < i_end; ++i) {
          uint32_t* first = tickets.data() + start[i];
          uint32_t* end = tickets.data() + std::min(tail[i].load(std::memory_order_relaxed), start[i + 1]);
          std::sort(first, end);
          while (end != first && end[-1] == UINT32_MAX) --end;
          const uint32_t n_all = uint32_t(end - first);
          if (n_all < floor) continue;
          for (auto* p = first; p < end; ++p) ++pooled[*p & ClsIndex::kTokMask];
          cells64.clear();
          rows64.clear();
          cells256.clear();
          rows256.clear();
          uint64_t mask64 = 0ULL;
          std::array<uint64_t, 4> mask256{};
          for (auto* p = first; p < end;) {
            const uint32_t gc = (*p >> ClsIndex::kClsShift) >> cshift;
            auto* c_beg = p;
            if (!with_fine) {
              tmp_c.clear();
              do {
                const uint32_t key = *p;
                auto* from = p++;
                while (p < end && *p == key) ++p;
                tmp_c.push_back({key & ClsIndex::kTokMask, gc, uint32_t(p - from)});
              } while (p < end && ((*p >> ClsIndex::kClsShift) >> cshift) == gc);
              const uint32_t z = uint32_t(p - c_beg), u = uint32_t(tmp_c.size());
              if (eval_gain(tmp_c.data(), tmp_c.size(), z, u, n_all, pooled) > cost) {
                mask64 |= 1ULL << gc;
                rows64.push_back({IdxT(z), IdxT(u)});
                cells64.insert(cells64.end(), tmp_c.begin(), tmp_c.end());
              }
            } else {
              c_ys.clear();
              while (p < end && ((*p >> ClsIndex::kClsShift) >> cshift) == gc) {
                const uint32_t y = *p++ & ClsIndex::kTokMask;
                if (!c_cnt[y]) c_ys.push_back(y);
                ++c_cnt[y];
              }
              std::sort(c_ys.begin(), c_ys.end());
              tmp_c.clear();
              for (uint32_t y : c_ys) tmp_c.push_back({y, gc, c_cnt[y]});
              const uint32_t zc = uint32_t(p - c_beg), uc = uint32_t(tmp_c.size());
              const bool keep_c = eval_gain(tmp_c.data(), tmp_c.size(), zc, uc, n_all, pooled) > cost;
              if (keep_c) {
                mask64 |= 1ULL << gc;
                rows64.push_back({IdxT(zc), IdxT(uc)});
                cells64.insert(cells64.end(), tmp_c.begin(), tmp_c.end());
              }
              for (auto* fp = c_beg; fp < p;) {
                const uint32_t lab = *fp >> ClsIndex::kClsShift;
                const uint32_t gf = classes.fine_map[lab];
                auto* f_beg = fp;
                tmp_f.clear();
                do {
                  const uint32_t key = *fp;
                  auto* from = fp++;
                  while (fp < p && *fp == key) ++fp;
                  tmp_f.push_back({key & ClsIndex::kTokMask, gf, uint32_t(fp - from)});
                } while (fp < p && (*fp >> ClsIndex::kClsShift) == lab);
                const uint32_t zf = uint32_t(fp - f_beg), uf = uint32_t(tmp_f.size());
                if (zf > uf && (!keep_c || zf < zc)) {
                  const double gf_gain = keep_c ? eval_gain(tmp_f.data(), tmp_f.size(), zf, uf, zc, c_cnt)
                                                : eval_gain(tmp_f.data(), tmp_f.size(), zf, uf, n_all, pooled);
                  if (gf_gain > cost) {
                    mask256[gf >> 6] |= 1ULL << (gf & 63u);
                    rows256.push_back({IdxT(zf), IdxT(uf)});
                    cells256.insert(cells256.end(), tmp_f.begin(), tmp_f.end());
                  }
                }
              }
              for (uint32_t y : c_ys) c_cnt[y] = 0u;
            }
          }
          for (auto* p = first; p < end; ++p) pooled[*p & ClsIndex::kTokMask] = 0u;
          const bool any256 = (mask256[0] | mask256[1] | mask256[2] | mask256[3]) != 0ULL;
          if (!mask64 && !any256) continue;
          const IdxT v = cids[i];
          uint64_t eb = 0, ee = 0;
          node_non_sep_range(size_t(v), eb, ee);
          const size_t begin = size_t(eb), deg = size_t(ee - eb);
          for (uint32_t e = 0; e < deg; ++e) ordinal[etok(begin + e)] = e;
          if (mask64) {
            const size_t base = o64.codes.size();
            o64.ids.push_back(v);
            o64.states.push_back({mask64, IdxT(o64.rows.size()), IdxT(base - begin)});
            o64.rows.insert(o64.rows.end(), rows64.begin(), rows64.end());
            o64.codes.resize(base + deg, IdxT(0));
            masks64.assign(deg, 0ULL);
            width.assign(deg, 0u);
            for (const auto& cell : cells64) {
              const uint32_t e = ordinal[cell.y];
              masks64[e] |= 1ULL << cell.g;
              if (cell.count > 255u) width[e] = 1u;
            }
            for (size_t e = 0; e < deg; ++e) {
              const uint64_t bits = masks64[e];
              if (!(bits & (bits - 1))) continue;
              const size_t n = size_t(popcnt64(bits));
              if (o64.pool.size() >= size_t(ClsIndex::kWide)) {
                ok.store(false, std::memory_order_relaxed);
                return;
              }
              o64.codes[base + e] = ClsIndex::kMulti | (width[e] ? ClsIndex::kWide : IdxT(0)) | IdxT(o64.pool.size());
              o64.pool.push_back(uint32_t(bits));
              o64.pool.push_back(uint32_t(bits >> 32));
              o64.pool.resize(o64.pool.size() + (width[e] ? n : ((n + 3u) >> 2)), 0u);
            }
            for (const auto& cell : cells64) {
              const uint32_t e = ordinal[cell.y];
              IdxT& code = o64.codes[base + e];
              if (!(code & ClsIndex::kMulti)) code = IdxT(1u + (cell.count - 1u) * 64u + cell.g);
              else {
                const size_t p = size_t(code & (ClsIndex::kWide - 1)) + 2u;
                const size_t k = ClsIndex::Level64::bit_off(masks64[e], 1ULL << cell.g);
                if (width[e]) o64.pool[p + k] = cell.count;
                else o64.pool[p + (k >> 2)] |= cell.count << (8u * (k & 3u));
              }
            }
          }
          if (with_fine && any256) {
            const size_t base = o256->codes.size();
            o256->ids.push_back(v);
            o256->states.push_back({{mask256[0], mask256[1], mask256[2], mask256[3]}, IdxT(o256->rows.size()), IdxT(base - begin)});
            o256->rows.insert(o256->rows.end(), rows256.begin(), rows256.end());
            o256->codes.resize(base + deg, IdxT(0));
            if (f_edge_list.size() < deg) f_edge_list.resize(deg);
            for (size_t e = 0; e < deg; ++e) f_edge_list[e].clear();
            for (const auto& cell : cells256) f_edge_list[ordinal[cell.y]].push_back({uint8_t(cell.g), cell.count});
            for (size_t e = 0; e < deg; ++e) {
              auto& el = f_edge_list[e];
              if (el.empty()) continue;
              if (el.size() == 1u && el[0].second < (1u << 21)) {
                o256->codes[base + e] = IdxT(1u + (el[0].second - 1u) * 256u + el[0].first);
              } else {
                std::sort(el.begin(), el.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                bool is_wide = false;
                for (const auto& kv : el) if (kv.second > 255u) { is_wide = true; break; }
                const size_t n = el.size();
                if (o256->pool.size() >= size_t(ClsIndex::kWide)) {
                  ok.store(false, std::memory_order_relaxed);
                  return;
                }
                o256->codes[base + e] = ClsIndex::kMulti | (is_wide ? ClsIndex::kWide : IdxT(0)) | IdxT(o256->pool.size());
                const size_t p0 = o256->pool.size(), gw = (n + 3u) >> 2, cw = is_wide ? n : ((n + 3u) >> 2);
                o256->pool.resize(p0 + 1u + gw + cw, 0u);
                o256->pool[p0] = uint32_t(n);
                uint8_t* gp = reinterpret_cast<uint8_t*>(o256->pool.data() + p0 + 1u);
                for (size_t k = 0; k < n; ++k) {
                  gp[k] = el[k].first;
                  if (is_wide) o256->pool[p0 + 1u + gw + k] = el[k].second;
                  else o256->pool[p0 + 1u + gw + (k >> 2)] |= el[k].second << (8u * (k & 3u));
                }
              }
            }
          }
        }
      }
    });
    BigVec<uint32_t>().swap(tickets);
    if (!ok.load()) throw std::runtime_error("class pool overflow");
    auto merge_level = [&](auto& chunks, auto& lv) {
      size_t nc = 0, np = 0, nrw = 0, nid = 0;
      for (const auto& b : chunks) {
        nc += b.codes.size();
        np += b.pool.size();
        nrw += b.rows.size();
        nid += b.ids.size();
      }
      if (np > size_t(ClsIndex::kWide) || nrw > size_t(std::numeric_limits<IdxT>::max())) throw std::runtime_error("class index overflow");
      std::vector<IdxT> codes;
      codes.reserve(nc);
      lv.ids.storage.reserve(nid);
      lv.states.storage.reserve(nid);
      lv.rows.storage.reserve(nrw);
      lv.pool.storage.reserve(np);
      for (auto& b : chunks) {
        const IdxT r_off = IdxT(lv.rows.storage.size()), c_off = IdxT(codes.size()), p_off = IdxT(lv.pool.storage.size());
        for (auto& s : b.states) { s.first += r_off; s.bias += c_off; }
        for (auto& code : b.codes) if (code & ClsIndex::kMulti) code += p_off;
        lv.ids.storage.insert(lv.ids.storage.end(), b.ids.begin(), b.ids.end());
        lv.states.storage.insert(lv.states.storage.end(), b.states.begin(), b.states.end());
        lv.rows.storage.insert(lv.rows.storage.end(), b.rows.begin(), b.rows.end());
        codes.insert(codes.end(), b.codes.begin(), b.codes.end());
        lv.pool.storage.insert(lv.pool.storage.end(), b.pool.begin(), b.pool.end());
        b = {};
      }
      lv.ids.sync();
      lv.states.sync();
      lv.rows.sync();
      lv.pool.sync();
      lv.slots.pack(codes, nt);
    };
    merge_level(ch64, classes.lv64);
    if (with_fine) merge_level(ch256, classes.lv256);
    classes.build_directory(*this);
  }

  template <typename EmitTok>
  void walk_doc_loo_cls(const LooDocCtx& ctx, const ClassFold& cfold, EmitTok&& emit_tok) const {
    ExclTable& ex = *ctx.ex;
    const uint32_t* doc = ctx.doc;
    const uint32_t Le = ctx.Le;
    const size_t e_beg = ctx.beg;
    const uint64_t fold_tokens = total_tokens > Le ? total_tokens - Le : 0, fold_conts = tot_c1 > ex.lost_c1 ? tot_c1 - ex.lost_c1 : 0;
    const double inv_fold_conts = fold_conts ? (1.0 - kUnigramEps) / double(fold_conts) : 0.0, eps_over_V = kUnigramEps / double(V);
    const double* __restrict__ inv_p = inv2049_tbl();
    auto finv = [&](uint32_t x) __attribute__((always_inline)) -> double {
      return __builtin_expect(x <= 2048u, 1) ? inv_p[x] : (1.0 / double(x));
    };
    const bool has_f_lvl = classes.has_fine;
    const uint8_t cshift = classes.coarse_shift;
    std::vector<cls_mle::TapeLayer> lay_buf;
    lay_buf.reserve(16);
    LooWalkState ws;
    for (uint32_t i = 0; i < Le; ++i) {
      const uint32_t y = doc[i];
      if (i == 0u) {
        const IdxT r = root_trans[y];
        const uint64_t cnt = r ? uint64_t(occ_any(r)) : 0;
        const double p0 = empirical_base(cnt > ex.doc0_cnt ? double(cnt - ex.doc0_cnt) : 0.0, double(fold_tokens));
        emit_tok(0u, p0, 0u, 0u, 0u, 0u, 0u, 0u, 0.0, 1.0, nullptr, 0u);
      } else {
        const uint32_t rcs_v = ex.lost_c1 ? ex.get_uni_cs_loo(y) : 0, rcs = rcs_v ? rcs_v - 1u : root_cs[y];
        const double q = fold_conts ? (inv_fold_conts * double(rcs) + eps_over_V) : (1.0 / double(V));
        auto get_u_raw = [&]() __attribute__((always_inline)) {
          return ctx.doc_rep ? ctx.doc_rep[i] : ctx.rep->at(e_beg + i);
        };
        Affine seg;
        lay_buf.clear();
        struct ClsVis {
          const CompactModel& m;
          const ExclTable& ex;
          const ClassFold& cfold;
          const uint32_t* doc;
          uint32_t i, y;
          bool has_f_lvl;
          uint8_t cshift;
          Affine& seg;
          std::vector<cls_mle::TapeLayer>& lay_buf;
          decltype(finv)& inv;
          [[gnu::always_inline]] void on_leaf(uint32_t lo, uint32_t hi, bool live, size_t) const {
            seg.append(eval_unif_interval(m.discounts, lo, hi, 1u, live));
          }
          [[gnu::always_inline]] void on_cont(const LooStepHit& h) const {
            if (!h.tot) return;
            const Affine lay = eval_cont_layer(m.discounts.at(h.k + 1u, Discounts::rbin(h.tot)), h.c,
                                               uint64_t(h.vnd.b0_loo), uint64_t(h.vnd.b1_loo), uint64_t(h.vnd.b2_loo), inv(h.tot));
            bool emitted_cls = false;
            if (!h.vnd.is_inl && i > h.k && lay.keep < 1.0 - 1e-15) {
              const IdxT v = ex.node_keys[h.vi];
              const uint8_t lab = m.classes.labels[doc[i - h.k - 1u]];
              const uint32_t gc = uint32_t(lab >> cshift);
              const IdxT cid = (h.k == 1u) ? m.classes.lv64.root_id[doc[i - 1u]]
                                           : (m.classes.lv64.active.contains(size_t(v)) ? IdxT(m.classes.lv64.active.rank(size_t(v))) : IdxT(-1));
              const bool has_c = (cid != IdxT(-1)) && ((m.classes.lv64.states[size_t(cid)].mask & (1ULL << gc)) != 0ULL);
              IdxT fid = IdxT(-1);
              uint32_t gf = 0;
              bool has_f = false;
              if (has_f_lvl) {
                gf = uint32_t(m.classes.fine_map[lab]);
                fid = (h.k == 1u) ? m.classes.lv256.root_id[doc[i - 1u]]
                                  : (m.classes.lv256.active.contains(size_t(v)) ? IdxT(m.classes.lv256.active.rank(size_t(v))) : IdxT(-1));
                has_f = (fid != IdxT(-1)) && m.classes.lv256.mask_has(m.classes.lv256.states[size_t(fid)], gf);
              }
              if (has_c || has_f) {
                const uint64_t edge = h.live ? m.edge_slot_out_flat(v, y) : UINT64_MAX;
                const bool edge_live = h.live && edge != UINT64_MAX;
                uint32_t Zc = 0, Uc = 0, cc = 0, Zf = 0, Uf = 0, cf = 0;
                if (has_c) {
                  const size_t ridx = m.classes.lv64.row_idx(m.classes.lv64.states[size_t(cid)], gc);
                  Zc = uint32_t(m.classes.lv64.rows[ridx].total);
                  Uc = uint32_t(m.classes.lv64.rows[ridx].support);
                  cc = edge_live ? m.classes.lv64.count(size_t(cid), gc, edge) : 0u;
                  cfold.adjust_c(v, gc, edge, edge_live, Zc, Uc, cc);
                }
                if (has_f) {
                  const size_t ridx = m.classes.lv256.row_idx(m.classes.lv256.states[size_t(fid)], gf);
                  Zf = uint32_t(m.classes.lv256.rows[ridx].total);
                  Uf = uint32_t(m.classes.lv256.rows[ridx].support);
                  cf = edge_live ? m.classes.lv256.count(size_t(fid), gf, edge) : 0u;
                  cfold.adjust_f(v, gf, edge, edge_live, Zf, Uf, cf);
                }
                if (Zc > Uc || (has_f && Zf > Uf)) {
                  lay_buf.push_back({seg.direct, seg.keep, lay.direct, lay.keep, Zc, Uc, cc, Zf, Uf, cf, uint8_t(h.k == 1u ? 1 : 2), uint8_t(has_f && Zf > Uf ? 1 : 0)});
                  seg = Affine{};
                  emitted_cls = true;
                }
              }
            }
            if (!emitted_cls) seg.append(lay);
          }
          [[gnu::always_inline]] void on_unif(uint32_t lo, uint32_t hi, const LooStepHit& h) const {
            seg.append(eval_unif_interval(m.discounts, lo, hi, h.deg, h.live));
          }
        };
        walk_loo_rep_step<false>(ex, ws, i, y, ctx.cv, get_u_raw, ClsVis{*this, ex, cfold, doc, i, y, has_f_lvl, cshift, seg, lay_buf, finv});
        std::reverse(lay_buf.begin(), lay_buf.end());
        const uint8_t lab0 = classes.labels[doc[i - 1u]];
        const uint32_t gc0 = uint32_t(lab0 >> cshift);
        uint32_t Z0c = 0, U0c = 0, c0c = 0, Z0f = 0, U0f = 0, c0f = 0;
        cfold.root_c(*this, gc0, y, Z0c, U0c, c0c);
        if (has_f_lvl) cfold.root_f(*this, uint32_t(classes.fine_map[lab0]), y, Z0f, U0f, c0f);
        emit_tok(i, q, Z0c, U0c, c0c, Z0f, U0f, c0f, seg.direct, seg.keep, lay_buf.data(), uint32_t(lay_buf.size()));
      }
      advance_loo_walk_state(ex, ws, i);
    }
  }

  void fit_cls_impl(const std::array<double, cls_mle::kNP>* warm = nullptr) {
    classes.release();
    cls_params = cls_mle::kInitTheta;
    if (max_doc_len <= 1 || V <= 2u) { cls_fitted = true; return; }
    const int nt = threads;
    partition_cls(nt);
    if (!classes.enabled) { cls_fitted = true; return; }

    collect_cls_rows(nt);

    const auto plan = extension_plan();
    const auto& warm_docs = plan.warm_docs;
    const uint32_t act_mask = cls_mle::active_mask_for(classes.has_fine, !classes.lv64.rows.empty(), classes.has_fine && !classes.lv256.rows.empty());
    constexpr size_t kP = cls_mle::kNP;
    std::array<double, kP> th = cls_mle::kInitTheta;
    if (warm) {
      for (size_t j = 0; j < kP; ++j) if ((act_mask & (1u << j)) && std::isfinite((*warm)[j])) th[j] = std::clamp((*warm)[j], -10.0, 10.0);
    }
    auto freeze_inactive = [&](BoxLmOpts<kP>& opt) {
      for (size_t j = 0; j < kP; ++j) if (!(act_mask & (1u << j))) opt.lb[j] = opt.ub[j] = th[j];
    };
    double warm_damp = 1e-2;
    if (!warm_docs.empty()) {
      std::vector<cls_mle::DocTape> tapes(warm_docs.size());
      const int wnt = worker_count(warm_docs.size(), nt);
      run_loo_batches_t<true>(nullptr, cached_rep, cached_has_p2, nullptr, &warm_docs, wnt, nullptr, [](int) {},
        [&](int, auto&& run_loop) {
          ClassFold cfold;
          run_loop([&](size_t idx, const LooDocCtx& ctx) {
            cfold.reset(*this, *ctx.ex, ctx.doc, ctx.Le, UINT32_MAX);
            auto& tp = tapes[idx];
            tp.toks.reserve(ctx.Le > 1u ? ctx.Le - 1u : 0u);
            tp.lays.reserve(ctx.Le);
            walk_doc_loo_cls(ctx, cfold, [&](uint32_t i, double q, uint32_t Z0c, uint32_t U0c, uint32_t c0c,
                                             uint32_t Z0f, uint32_t U0f, uint32_t c0f, double a_bot, double b_bot,
                                             const cls_mle::TapeLayer* lays, uint32_t n_lay) {
              if (i == 0u) { tp.b0_bits = token_bits(q); return; }
              const uint32_t loff = uint32_t(tp.lays.size());
              if (n_lay) tp.lays.insert(tp.lays.end(), lays, lays + n_lay);
              tp.toks.push_back({a_bot, b_bot, q, Z0c, U0c, c0c, Z0f, U0f, c0f, loff, uint16_t(n_lay)});
            });
          }, []() {});
        });
      const size_t n_tp = tapes.size();
      BoxLmOpts<kP> wopt(-10.0, 10.0);
      freeze_inactive(wopt);
      wopt.max_iters = plan.is_full_tape ? 48 : 32;
      wopt.gnorm_tol = 1e-8;
      wopt.move_tol = 1e-10;
      wopt.act_tol = wopt.qdec_tol = plan.is_full_tape ? 0.0 : (double(plan.warm_toks) * 1e-9);
      warm_damp = solve_box_lm<kP>(th, wopt, [&](const std::array<double, kP>& cur_th, double& out_f, double* out_g, double* out_h, bool) {
        const cls_mle::Cfg cfg = cls_mle::decode_cfg(cur_th, classes.has_fine);
        std::vector<cls_mle::AccFGH> accs(static_cast<size_t>(wnt));
        std::atomic<size_t> nx{0};
        parallel_for(size_t(wnt), wnt, [&](size_t, size_t, int tid) {
          for (size_t s; (s = nx.fetch_add(4, std::memory_order_relaxed)) < n_tp;)
            for (size_t k = s, stop = std::min(n_tp, s + 4); k < stop; ++k) cls_mle::eval_doc_tape_fgh(tapes[k], cfg, accs[size_t(tid)]);
        });
        cls_mle::AccFGH::reduce(accs, cur_th, act_mask, out_f, out_g, out_h, true);
      });
      std::vector<cls_mle::DocTape>().swap(tapes);
    }
    if (!plan.is_full_tape) {
      const int fnt = worker_count(plan.dorder.size(), nt);
      auto eval_full = [&](const std::array<double, kP>& cur_th, double& out_f, double* out_g, double* out_h, bool need_gh) {
        const cls_mle::Cfg cfg = cls_mle::decode_cfg(cur_th, classes.has_fine);
        std::vector<cls_mle::AccFGH> accs(static_cast<size_t>(fnt));
        auto run_pass = [&](auto gh_tag) {
          constexpr bool GH = decltype(gh_tag)::value;
          run_loo_batches_t<true>(nullptr, cached_rep, cached_has_p2, nullptr, &plan.dorder, fnt, nullptr, [](int) {},
            [&](int tid, auto&& run_loop) {
              ClassFold cfold;
              run_loop([&](size_t, const LooDocCtx& ctx) {
                cfold.reset(*this, *ctx.ex, ctx.doc, ctx.Le, UINT32_MAX);
                double dbits = 0.0, dg[kP]{}, dh[kP][kP]{};
                walk_doc_loo_cls(ctx, cfold, [&](uint32_t i, double q, uint32_t Z0c, uint32_t U0c, uint32_t c0c,
                                                 uint32_t Z0f, uint32_t U0f, uint32_t c0f, double a_bot, double b_bot,
                                                 const cls_mle::TapeLayer* lays, uint32_t n_lay) {
                  if (i == 0u) { dbits += token_bits(q); return; }
                  if constexpr (GH) {
                    double dp[kP];
                    const double p = cls_mle::eval_tok_chain<true>(q, Z0c, U0c, c0c, Z0f, U0f, c0f, a_bot, b_bot, lays, n_lay, cfg, dp);
                    ag::accum_fgh(p, dp, dbits, dg, dh);
                  } else {
                    const double p = cls_mle::eval_tok_chain<false>(q, Z0c, U0c, c0c, Z0f, U0f, c0f, a_bot, b_bot, lays, n_lay, cfg, nullptr);
                    dbits += token_bits(p);
                  }
                });
                if constexpr (GH) accs[size_t(tid)].add(dbits, dg, dh);
                else accs[size_t(tid)].bits += static_cast<long double>(dbits);
              }, []() {});
            });
        };
        if (need_gh) run_pass(std::true_type{});
        else run_pass(std::false_type{});
        cls_mle::AccFGH::reduce(accs, cur_th, act_mask, out_f, out_g, out_h, need_gh);
      };
      auto fopt = extension_options<kP>(!warm_docs.empty(), warm_damp);
      freeze_inactive(fopt);
      solve_box_lm<kP>(th, fopt, eval_full);
    }
    cls_params = th;
    classes.prepare_caches(*this, cls_mle::decode_cfg(cls_params, classes.has_fine), nt);
    cls_fitted = true;
    ag_trim_heap();
  }

  void fit_cls(const std::array<double, cls_mle::kNP>* warm = nullptr) override {
    std::unique_lock<std::shared_mutex> lock(cls_mu);
    if (cls_fitted) return;
    fit_cls_impl(warm);
  }

  void fill_cls_params(double* out) override {
    std::unique_lock<std::shared_mutex> lock(cls_mu);
    if (!cls_fitted) fit_cls_impl();
    std::copy(cls_params.begin(), cls_params.end(), out);
  }

  void fill_cls_labels(uint8_t* out) override {
    std::unique_lock<std::shared_mutex> lock(cls_mu);
    if (!cls_fitted) fit_cls_impl();
    if (classes.labels.size() == V) std::copy_n(classes.labels.data(), V, out);
    else std::fill_n(out, V, uint8_t(0));
  }

  // ---- [5.10] Corpus Rewrite, AGMLE1 v4 Save/Load & Hot/Cold Repack ----
  uint64_t match_count(const Word* a, size_t n) const override {
    if (!n || !corpus_len) return 0;
    if (n == 1) return a[0] < V ? root_occ[a[0]] : 0;
    IdxT v = 0;
    bool p2 = false;
    size_t pa = 0, pb = 0;
    for (size_t i = 0; i < n; ++i) {
      const uint32_t w = a[i];
      if (w >= V) return 0;
      if (p2) {
        const bool ma = (pa + 1 < corpus_len && corpus_at(pa + 1) == w);
        const bool mb = (pb + 1 < corpus_len && corpus_at(pb + 1) == w);
        if (ma && mb) { ++pa; ++pb; continue; }
        if (ma) { p2 = false; v = static_cast<IdxT>(leaf_base + pa + 1); continue; } if (mb) { p2 = false; v = static_cast<IdxT>(leaf_base + pb + 1); continue; } return 0;
      }
      if (size_t(v) < n_states) { v = trans(v, w); if (!v) return 0; if (is_p2(v)) { const auto& pr = p2_of(v); p2 = true; pa = size_t(pr.p0); pb = size_t(pr.p1); } } else {
        const size_t pos = leaf_pos_of(v) + 1;
        if (pos < corpus_len && corpus_at(pos) == w) v = static_cast<IdxT>(v + 1);
        else return 0;
      }
    }
    return p2 ? 2ULL : uint64_t(occ_any(v));
  }

  size_t stream_len() const override { return corpus_len; }
  size_t rewrite_flat(const Rule& rule, bool materialize, BigVec<Word>& out_flat, BigVec<Id>& out_lens, Word& out_vocab) const override {
    for (Word w : rule.to) if (w >= kMaxVocab) throw std::invalid_argument("replacement token exceeds maximum vocabulary");
    out_vocab = V;
    if (!corpus_len || doc_starts.size() <= 1) {
      if (materialize) { out_flat.clear(); out_lens.assign(n_docs, 0); } return 0;
    }
    const size_t nd = doc_starts.size() - 1, m_from = rule.from.len, m_to = rule.to.len;
    const int64_t delta_len = int64_t(m_to) - int64_t(m_from);
    const Word f0 = rule.from[0];
    const Word* to_p = rule.to.ptr;
    const IdxT* ds = doc_starts.data();
    const int nt = worker_count(nd, threads);
    const uint8_t cmode = corpus.mode;
    const uint8_t* d8 = (cmode == 0 || cmode == 5) ? corpus.d8.data() : nullptr;
    const uint16_t* d16 = (cmode == 2) ? corpus.d16.data() : nullptr;
    if (materialize) out_lens.resize(nd);
    std::vector<uint8_t> has_hit(materialize ? nd : 0, 0);
    std::vector<size_t> t_hits(size_t(nt), 0);
    auto with_doc = [&](size_t beg, size_t len, std::vector<uint32_t>& tmp, auto&& fn) {
      if (d8) return fn(d8 + beg);
      if (d16) return fn(d16 + beg);
      tmp.resize(len);
      corpus.copy_to_u32(beg, len, tmp.data());
      return fn(tmp.data());
    };
    parallel_for(nd, nt, [&](size_t lo, size_t hi, int tid) {
      size_t lh = 0;
      std::vector<uint32_t> tmp;
      for (size_t d = lo; d < hi; ++d) {
        const size_t beg = size_t(ds[d]) + 1, len = size_t(ds[d + 1]) - beg;
        const size_t h = (len < m_from) ? 0 : with_doc(beg, len, tmp, [&](const auto* src) -> size_t {
          if (m_from != 1) return rule.scan_slice(src, len, [](size_t, size_t, bool) {});
          using T = std::decay_t<decltype(*src)>;
          if constexpr (sizeof(T) < 4) if (f0 > std::numeric_limits<T>::max()) return 0;
          const T t = static_cast<T>(f0);
          size_t c = 0;
          for (size_t i = 0; i < len; ++i) c += (src[i] == t);
          return c;
        });
        lh += h;
        if (materialize) {
          const int64_t new_len = int64_t(len) + int64_t(h) * delta_len;
          if (new_len < 0 || new_len > int64_t(UINT32_MAX)) throw std::overflow_error("rewritten document length exceeds uint32_t limit");
          out_lens[d] = static_cast<Id>(new_len);
          has_hit[d] = h ? 1u : 0u;
        }
      }
      t_hits[size_t(tid)] = lh;
    });
    size_t total_hits = 0;
    for (size_t h : t_hits) total_hits += h;
    if (!materialize) return total_hits;
    if (!total_hits) { out_flat.clear(); return 0; }
    std::vector<size_t> doc_offs(nd + 1, 0);
    for (size_t d = 0; d < nd; ++d) doc_offs[d + 1] = doc_offs[d] + size_t(out_lens[d]);
    out_flat.resize(doc_offs[nd]);
    Word* out_p = out_flat.data();
    parallel_for(nd, nt, [&](size_t lo, size_t hi, int) {
      std::vector<uint32_t> tmp;
      for (size_t d = lo; d < hi; ++d) {
        const size_t beg = size_t(ds[d]) + 1, len = size_t(ds[d + 1]) - beg;
        with_doc(beg, len, tmp, [&](const auto* src) {
          Word* wp = out_p + doc_offs[d];
          if (!has_hit[d]) {
            for (size_t i = 0; i < len; ++i) wp[i] = static_cast<Word>(src[i]);
            return;
          }
          if (m_from == 1) {
            if (m_to == 2) {
              const Word t0 = to_p[0], t1 = to_p[1];
              for (size_t i = 0; i < len; ++i) {
                const Word w = static_cast<Word>(src[i]);
                if (w == f0) { wp[0] = t0; wp[1] = t1; wp += 2; } else *wp++ = w;
              }
            }
            else for (size_t i = 0; i < len; ++i) {
              const Word w = static_cast<Word>(src[i]);
              if (w == f0) { std::memcpy(wp, to_p, m_to * sizeof(Word)); wp += m_to; } else *wp++ = w;
            }
            return;
          }
          rule.scan_slice(src, len, [&](size_t a, size_t b, bool put_to) {
            for (size_t i = a; i < b; ++i) *wp++ = static_cast<Word>(src[i]);
            if (put_to) { std::memcpy(wp, to_p, m_to * sizeof(Word)); wp += m_to; }
          });
        });
      }
    });
    out_vocab = std::max(V, 1u + *std::max_element(rule.to.begin(), rule.to.end()));
    return total_hits;
  }

  void recompute_base_probs() {
    p_emp.assign(V, 0.0);
    p1.assign(V, 0.0);
    const double denom_emp = double(total_tokens) + kUnigramEps * double(V);
    const double inv_v = 1.0 / double(V);
    for (uint32_t w = 0; w < V; ++w) {
      p_emp[w] = total_tokens ? (double(root_occ[w]) + kUnigramEps) / denom_emp : inv_v;
      p1[w] = (1.0 - kUnigramEps) * (tot_c1 > 0 ? double(root_cs[w]) / double(tot_c1) : inv_v) + kUnigramEps * inv_v;
    }
  }

  static inline void init_flat_ends(FlatNode<IdxT>* fn, size_t S, size_t E_out, IdxT occ0, uint32_t cs0) {
    FlatNode<IdxT> r0{}, r1{};
    r0.link = r1.link = LinkT(-1);
    r1.edge_begin = static_cast<IdxT>(E_out);
    if constexpr (kIsFlat24) {
      r0.occ_flags = static_cast<uint32_t>(occ0);
      r0.cstar16 = static_cast<uint16_t>(cs0);
    }
    else { r0.occ = occ0; r0.cstar = cs0; }
    fn[0] = r0;
    fn[S] = r1;
  }

  template <typename OvVec> [[gnu::always_inline]]
  static inline void pack_flat_node(FlatNode<IdxT>& node, [[maybe_unused]] size_t v, uint64_t L_v, uint32_t cs_v, IdxT occ_v, IdxT tot_v,
                                    uint32_t b1c, uint32_t b2c, bool hs, bool inl, [[maybe_unused]] uint64_t inl_v48,
                                    [[maybe_unused]] uint64_t inl_td, [[maybe_unused]] OvVec& ov_out) {
    if constexpr (kIsFlat24) {
      auto set16 = [&](uint16_t& dst, uint32_t val, uint32_t fid) {
        if (val < 0xFFFFu) dst = uint16_t(val);
        else { dst = 0xFFFFu; ov_out.emplace_back(ov_key(v, fid), val); }
      };
      set16(node.len16, uint32_t(L_v), kOvLen);
      set16(node.cstar16, cs_v, kOvCstar);
      if (inl) {
        node.occ_flags = uint32_t(occ_v) | 0x40000000u;
        store_u48_ptr(node.inl.edge6, inl_v48);
        node.inl.tot_cs16 = uint16_t(tot_v);
      }
      else {
        node.occ_flags = uint32_t(occ_v) | (hs ? 0x80000000u : 0u);
        node.full.tot_cs = static_cast<uint32_t>(tot_v);
        set16(node.full.b1_16, b1c, kOvB1);
        set16(node.full.b2_16, b2c, kOvB2);
      }
    } else {
      node.len = static_cast<LinkT>(L_v);
      node.occ = occ_v;
      node.tot_cs = tot_v;
      node.cstar = cs_v | (hs ? 0x80000000u : 0u) | (inl ? 0x40000000u : 0u);
      if (inl) node.inline_td = inl_td;
      else { node.bk.b1 = b1c; node.bk.b2 = b2c; }
    }
  }

  static void merge_ov_table(const std::vector<std::vector<std::pair<IdxT, uint32_t>>>& src, OvTable<IdxT>& dst, bool need_sort) {
    size_t tot = 0;
    for (const auto& vec : src) tot += vec.size();
    if (!tot) return;
    dst.idx.resize(tot);
    dst.val.resize(tot);
    IdxT* ip = dst.idx.mut_data();
    uint32_t* vp = dst.val.mut_data();
    if (need_sort) {
      std::vector<std::pair<IdxT, uint32_t>> all;
      all.reserve(tot);
      for (const auto& vec : src) all.insert(all.end(), vec.begin(), vec.end());
      std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
      for (size_t i = 0; i < tot; ++i) { ip[i] = all[i].first; vp[i] = all[i].second; }
    } else {
      size_t p = 0;
      for (const auto& vec : src) for (const auto& kv : vec) {
        ip[p] = kv.first;
        vp[p] = kv.second;
        ++p;
      }
    }
  }

  bool save_model(const char* path, bool include_cache = true, bool include_cls = true) const override {
    const bool has_cold = kIsFlat24 && !cold_nodes.empty();
    AgmleHeader hdr{};
    std::memcpy(hdr.magic, kAgmleMagic, 8);
    hdr.version = uint16_t(kAgmleVersion);
    hdr.format_mode = uint8_t(kFormatFlatMmap);
    hdr.idx_bytes = uint8_t(sizeof(IdxT));
    hdr.corpus_mode = corpus.mode;
    hdr.sep_code = corpus.sep_code;
    hdr.flat_bytes = uint8_t(sizeof(FlatNode<IdxT>));
    hdr.edge_mode = uint8_t(edges.mode);
    hdr.edge_w = edge_byte_width(edges.mode);
    hdr.V = V;
    hdr.eps = kUnigramEps;
    hdr.total_tokens = total_tokens;
    hdr.n_docs = n_docs;
    hdr.n_states = n_states;
    hdr.n_pair2 = n_pair2;
    hdr.corpus_len = corpus_len;
    hdr.tot_c1 = tot_c1;
    hdr.n_inline = n_inline_states;
    bool has_cache = false;
    std::array<double, doc_cache::kNP> tmp_cache{};
    if (include_cache) {
      std::lock_guard<std::mutex> lk(cache_mu);
      has_cache = cache_fitted;
      if (has_cache) tmp_cache = cache_params;
    }
    std::optional<double> snap_loo;
    { std::lock_guard<std::mutex> lk(loo_mu); snap_loo = loo_inf_bits; }
    std::shared_lock<std::shared_mutex> cls_lk(cls_mu);
    const bool has_cls = include_cls && cls_fitted;
    std::array<uint64_t, 8> cls_meta{};
    if (has_cls) {
      cls_meta = {cls_mle::kMode, classes.enabled ? 1ULL : 0ULL, classes.has_fine ? 1ULL : 0ULL, classes.coarse_shift,
                  classes.groups_c, classes.groups_f, 0ULL, 0ULL};
    }
    hdr.flags = kFlagHasDeg1Inline | kFlagHasCompactSeq | (kIsFlat24 ? kFlagHasFlat24 : 0u) | (snap_loo ? kFlagHasLooInf : 0u) |
                (has_cache ? kFlagHasDocCache : 0u) | (has_cold ? kFlagHasCold12 : 0u) | (has_cls ? kFlagHasCls : 0u);
    hdr.loo_inf_bits = snap_loo ? *snap_loo : 0.0;
    std::copy(discounts.params.begin(), discounts.params.end(), hdr.discounts);
    std::vector<Section> secs;
    secs.reserve(36);
    secs.push_back(as_sec(kSecFlatNodes, flat_nodes));
    edges.append_sections(secs);
    if (!ov.empty()) {
      secs.push_back(as_sec(kSecOvIdx, ov.idx));
      secs.push_back(as_sec(kSecOvVal, ov.val));
    }
    secs.push_back(as_sec(kSecPair2, pair2));
    corpus.append_sections(secs);
    secs.push_back(as_sec(kSecRootTrans, root_trans));
    secs.push_back(as_sec(kSecRootCs, root_cs));
    secs.push_back(as_sec(kSecRootOcc, root_occ));
    secs.push_back(as_sec(kSecDocStarts, doc_starts));
    if (has_cold) secs.push_back(as_sec(kSecColdNodes, cold_nodes));
    if (has_cache) secs.push_back({kSecDocCache, uint32_t(sizeof(double)), uint64_t(doc_cache::kNP), reinterpret_cast<const char*>(tmp_cache.data()), sizeof(tmp_cache)});
    if (has_cls) {
      secs.push_back({kSecClsMeta, uint32_t(sizeof(uint64_t)), uint64_t(cls_meta.size()), reinterpret_cast<const char*>(cls_meta.data()), sizeof(cls_meta)});
      secs.push_back({kSecClsParams, uint32_t(sizeof(double)), uint64_t(cls_mle::kNP), reinterpret_cast<const char*>(cls_params.data()), sizeof(cls_params)});
      if (classes.enabled) {
        secs.push_back(as_sec(kSecClsLabels, classes.labels));
        secs.push_back({kSecClsFineMap, 1u, 256ULL, reinterpret_cast<const char*>(classes.fine_map.data()), 256});
        classes.bottom_c.append_sections(secs, kSecClsBotCSmall, kSecClsBotCLarge);
        secs.push_back(as_sec(kSecClsLv64Ids, classes.lv64.ids));
        secs.push_back(as_sec(kSecClsLv64States, classes.lv64.states));
        secs.push_back(as_sec(kSecClsLv64Rows, classes.lv64.rows));
        classes.lv64.slots.append_sections(secs, kSecClsLv64SlotsSmall, kSecClsLv64SlotsLarge);
        secs.push_back(as_sec(kSecClsLv64Pool, classes.lv64.pool));
        if (classes.has_fine) {
          classes.bottom_f.append_sections(secs, kSecClsBotFSmall, kSecClsBotFLarge);
          secs.push_back(as_sec(kSecClsLv256Ids, classes.lv256.ids));
          secs.push_back(as_sec(kSecClsLv256States, classes.lv256.states));
          secs.push_back(as_sec(kSecClsLv256Rows, classes.lv256.rows));
          classes.lv256.slots.append_sections(secs, kSecClsLv256SlotsSmall, kSecClsLv256SlotsLarge);
          secs.push_back(as_sec(kSecClsLv256Pool, classes.lv256.pool));
        }
      }
    }
    static std::atomic<uint64_t> tmp_seq{0};
    const std::string tmp_path = std::string(path) + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(tmp_seq.fetch_add(1, std::memory_order_relaxed));
    const bool ok = write_sections_parallel(tmp_path.c_str(), hdr, std::move(secs), threads) && ::rename(tmp_path.c_str(), path) == 0;
    if (!ok) { ::unlink(tmp_path.c_str()); return false; }
    // Keep cached_rep intact across save_model so immediate delta_bits/fit_cache stay fast.
    return true;
  }

  static std::unique_ptr<CompactModel<IdxT>> load_from_mmap(MMapFile&& mf, const AgmleHeader& hdr, int n_threads, bool verify = false) {
    auto m = std::make_unique<CompactModel<IdxT>>();
    m->mmap_file.addr = mf.addr;
    m->mmap_file.size = mf.size;
    m->mmap_file.fd = mf.fd;
    mf.addr = nullptr;
    mf.size = 0;
    mf.fd = -1;
    m->V = hdr.V;
    m->threads = clamp_threads(n_threads);
    m->total_tokens = hdr.total_tokens;
    m->n_docs = static_cast<size_t>(hdr.n_docs);
    m->n_states = static_cast<size_t>(hdr.n_states);
    m->n_pair2 = static_cast<size_t>(hdr.n_pair2);
    m->leaf_base = m->n_states + m->n_pair2;
    m->corpus_len = static_cast<size_t>(hdr.corpus_len);
    m->tot_c1 = hdr.tot_c1;
    std::array<double, Discounts::n_param> dp{};
    std::copy_n(hdr.discounts, Discounts::n_param, dp.begin());
    m->discounts.set(dp);
    if (hdr.flags & kFlagHasLooInf) m->loo_inf_bits = hdr.loo_inf_bits;
    const char* base = m->mmap_file.addr;
    const size_t fsz = m->mmap_file.size;
    const uint64_t n_sec = hdr.n_sections;
    if (!n_sec || n_sec > kMaxSections) return nullptr;
    const size_t tab_bytes = size_t(n_sec) * sizeof(SectionEntry), tab_end = sizeof(AgmleHeader) + tab_bytes + blob_pad64(tab_bytes);
    if (tab_end > fsz) return nullptr;
    const auto* secs = reinterpret_cast<const SectionEntry*>(base + sizeof(AgmleHeader));
    size_t cur = tab_end;
    const SectionEntry* s_fn = nullptr;
    const SectionEntry* s_ed = nullptr;
    const SectionEntry* s_ovi = nullptr;
    const SectionEntry* s_ovv = nullptr;
    const SectionEntry* s_p2 = nullptr;
    const SectionEntry* s_cm = nullptr;
    const SectionEntry* s_ca = nullptr;
    const SectionEntry* s_rt = nullptr;
    const SectionEntry* s_rc = nullptr;
    const SectionEntry* s_ro = nullptr;
    const SectionEntry* s_ds = nullptr;
    const SectionEntry* s_cn = nullptr;
    const SectionEntry* s_dc = nullptr;
    const SectionEntry* s_cls[20]{};
    bool any_cls_sec = false;
    for (size_t i = 0; i < size_t(n_sec); ++i) {
      const auto& s = secs[i];
      if ((i && s.tag <= secs[i - 1].tag) || s.offset != cur || !s.elem_bytes || s.count > (fsz - cur) / s.elem_bytes) return nullptr;
      const size_t bytes = size_t(s.count) * size_t(s.elem_bytes), pad = blob_pad64(bytes);
      if (pad > fsz - cur - bytes) return nullptr;
      cur += bytes + pad;
      switch (s.tag) {
        case kSecFlatNodes: s_fn = &s;
        break;
        case kSecEdges: s_ed = &s;
        break;
        case kSecOvIdx: s_ovi = &s;
        break;
        case kSecOvVal: s_ovv = &s;
        break;
        case kSecPair2: s_p2 = &s;
        break;
        case kSecCorpusMain: s_cm = &s;
        break;
        case kSecCorpusAux: s_ca = &s;
        break;
        case kSecRootTrans: s_rt = &s;
        break;
        case kSecRootCs: s_rc = &s;
        break;
        case kSecRootOcc: s_ro = &s;
        break;
        case kSecDocStarts: s_ds = &s;
        break;
        case kSecColdNodes: s_cn = &s;
        break;
        case kSecDocCache: s_dc = &s;
        break;
        default:
          if (s.tag >= kSecClsMeta && s.tag <= kSecClsLv256Pool) {
            s_cls[s.tag - kSecClsMeta] = &s;
            any_cls_sec = true;
          }
          else if ((s.tag & 0x80000000u) == 0u) return nullptr;
          break;
      }
    }
    if (cur != fsz) return nullptr;
    if (!s_fn || !s_ed || !s_p2 || !s_cm || !s_rt || !s_rc || !s_ro || !s_ds || ((s_ovi != nullptr) != (s_ovv != nullptr))) return nullptr;
    if (hdr.flat_bytes != sizeof(FlatNode<IdxT>)) return nullptr;
    if (s_cn) {
      if constexpr (!kIsFlat24) return nullptr;
      if (!m->flat_nodes.map_sec(base, *s_fn) || !m->cold_nodes.map_sec(base, *s_cn)) return nullptr;
      if (m->flat_nodes.size() < 2 || m->cold_nodes.empty()) return nullptr;
      m->n_hot = m->flat_nodes.size() - 1;
      if (m->n_hot >= m->n_states || m->cold_nodes.size() != m->n_states - m->n_hot) return nullptr;
    } else {
      m->n_hot = m->n_states;
      if (!m->flat_nodes.map_sec(base, *s_fn) || m->flat_nodes.size() != m->n_states + 1) return nullptr;
    }
    if (!m->edges.map_section(base, *s_ed, static_cast<EdgeMode>(hdr.edge_mode))) return nullptr;
    const size_t E = m->edges.size(), E_hot = static_cast<size_t>(m->flat_nodes[m->n_hot].edge_begin);
    if (s_cn ? (E_hot > E || E > size_t(UINT32_MAX)) : (E_hot != E)) return nullptr;
    if (m->flat_nodes[0].edge_begin != IdxT(0) || m->flat_nodes[0].link != LinkT(-1) ||
        flat_is_inl(m->flat_nodes[0]) || flat_has_sep(m->flat_nodes[0]) ||
        size_t(m->flat_nodes[1].edge_begin) > E_hot) return nullptr;
    m->n_inline_states = static_cast<size_t>(hdr.n_inline);
    if (s_ovi) {
      if (!m->ov.idx.map_sec(base, *s_ovi) || !m->ov.val.map_sec(base, *s_ovv)) return nullptr;
      if constexpr (kIsFlat24) if (!m->ov.empty() && m->n_hot > (1ULL << 30)) return nullptr;
      if (!m->ov.validate(m->n_hot, 2u)) return nullptr;
    }
    if (m->flat_len(0) != LinkT(0)) return nullptr;
    auto map_eq = [&](auto& vec, const SectionEntry* s, size_t exp) {
      return s && vec.map_sec(base, *s) && vec.size() == exp;
    };
    if (!map_eq(m->pair2, s_p2, m->n_pair2) || !m->corpus.map_sections(base, s_cm, s_ca, m->corpus_len, hdr.corpus_mode, hdr.sep_code, m->V) ||
        !map_eq(m->root_trans, s_rt, size_t(m->V) + 1) || !map_eq(m->root_cs, s_rc, size_t(m->V)) ||
        !map_eq(m->root_occ, s_ro, size_t(m->V)) || !map_eq(m->doc_starts, s_ds, m->n_docs + 1)) return nullptr;
    if (s_dc) {
      MappedVec<double> cp_blob;
      if (!map_eq(cp_blob, s_dc, doc_cache::kNP)) return nullptr;
      for (size_t i = 0; i < doc_cache::kNP; ++i) {
        if (!std::isfinite(cp_blob[i])) return nullptr;
        m->cache_params[i] = cp_blob[i];
      }
      m->cache_fitted = true;
    }
    const size_t max_dst = m->leaf_base + m->corpus_len;
    for (size_t w = 0; w <= size_t(m->V); ++w)
      if (m->corpus_len == 0 ? (m->root_trans[w] != 0) : (size_t(m->root_trans[w]) >= max_dst)) return nullptr;
    if (m->corpus_len == 0) {
      for (size_t d = 0; d <= m->n_docs; ++d) if (m->doc_starts[d] != IdxT(0)) return nullptr;
    } else {
      if (m->doc_starts[0] != IdxT(0) || size_t(m->doc_starts[m->n_docs]) != m->corpus_len - 1) return nullptr;
      for (size_t d = 0; d < m->n_docs; ++d) {
        const size_t beg = size_t(m->doc_starts[d]) + 1, end = m->doc_starts[d + 1];
        if (end < beg || end - beg > UINT32_MAX) return nullptr;
        m->max_doc_len = std::max(m->max_doc_len, end - beg);
      }
    }
    std::atomic<bool> struct_ok{true};
    const bool raw8_flat24 = kIsFlat24 && (m->edges.mode == EdgeMode::Raw8);
    auto verify_edge_slice = [&](size_t eb0, size_t eb1, bool hs) -> bool {
      uint32_t prev_tok = 0;
      for (size_t e = eb0; e < eb1; ++e) {
        const uint32_t tk = m->edges.tok_at(e);
        const size_t dst = size_t(m->edges.dst_at(e));
        if (dst >= max_dst || tk > m->V || (e > eb0 && tk <= prev_tok)) return false;
        if (e + 1 < eb1 ? (tk >= m->V) : (hs ? (tk != m->V) : (tk >= m->V))) return false;
        prev_tok = tk;
      }
      return true;
    };
    if (m->n_hot > 1) {
      const FlatNode<IdxT>* fn = m->flat_nodes.data();
      parallel_for(m->n_hot - 1, m->threads, [&](size_t lo, size_t hi, int) {
        for (size_t idx = lo; idx < hi && struct_ok.load(std::memory_order_relaxed); ++idx) {
          const size_t v = idx + 1;
          const auto& fv = fn[v];
          const size_t eb0 = size_t(fv.edge_begin), eb1 = size_t(fn[v + 1].edge_begin);
          if (eb0 > eb1 || eb1 > E_hot) { struct_ok.store(false, std::memory_order_relaxed); return; }
          const bool hs = flat_has_sep(fv) != 0u, inl = flat_is_inl(fv) != 0u;
          const LinkT lk = fv.link;
          if (lk < 0 || size_t(lk) >= m->n_states || m->flat_len(v) <= m->flat_len(size_t(lk))) {
            struct_ok.store(false, std::memory_order_relaxed);
            return;
          }
          if (inl) {
            if (hs || eb0 != eb1 || raw8_flat24 || m->inline_tok(fv) >= m->V || size_t(m->inline_dst(fv)) >= max_dst) {
              struct_ok.store(false, std::memory_order_relaxed);
              return;
            }
          } else {
            if (hs && eb1 == eb0) { struct_ok.store(false, std::memory_order_relaxed); return; }
            const size_t deg = (eb1 - eb0) - size_t(hs);
            const auto [b1, b2] = m->node_b12(v);
            if (uint64_t(b1) + uint64_t(b2) > uint64_t(deg)) {
              struct_ok.store(false, std::memory_order_relaxed);
              return;
            }
            if (verify && eb1 > eb0 && !verify_edge_slice(eb0, eb1, hs)) {
              struct_ok.store(false, std::memory_order_relaxed);
              return;
            }
          }
        }
      });
      if (!struct_ok.load(std::memory_order_relaxed)) return nullptr;
    }
    if constexpr (kIsFlat24) if (!m->cold_nodes.empty()) {
      const ColdNode12* cn_p = m->cold_nodes.data();
      const size_t nc = m->cold_nodes.size();
      parallel_for(nc, m->threads, [&](size_t lo, size_t hi, int) {
        for (size_t ci = lo; ci < hi && struct_ok.load(std::memory_order_relaxed); ++ci) {
          const auto cn = cn_p[ci];
          const LinkT lk = static_cast<LinkT>(cn.link);
          const uint32_t occ = cold_occ(cn), cs = cold_cstar(cn);
          if (lk < 0 || size_t(lk) >= m->n_states || occ < 3u || cs < 1u || cs > occ ||
              LinkT(cold_len(cn)) <= m->flat_len(size_t(lk))) {
            struct_ok.store(false, std::memory_order_relaxed);
            return;
          }
          if (cold_is_inl(cn)) {
            if (raw8_flat24 || m->cold_inline_tok(cn) >= m->V || size_t(m->cold_inline_dst(cn)) >= max_dst) {
              struct_ok.store(false, std::memory_order_relaxed);
              return;
            }
          } else {
            const uint32_t ec = cold_edge_cnt(cn), hs = cold_has_sep(cn);
            const uint64_t eb0 = uint64_t(cn.w0), eb1 = eb0 + uint64_t(ec);
            if (eb1 > uint64_t(E) || (hs && ec == 0u)) {
              struct_ok.store(false, std::memory_order_relaxed);
              return;
            }
            const uint32_t deg = ec - hs, b1 = (cn.w1 >> 4) & 7u, b2 = (cn.w1 >> 1) & 7u;
            if (b1 + b2 > deg) { struct_ok.store(false, std::memory_order_relaxed); return; }
            if (verify && ec > 0u && !verify_edge_slice(size_t(eb0), size_t(eb1), hs != 0u)) {
              struct_ok.store(false, std::memory_order_relaxed);
              return;
            }
          }
        }
      });
      if (!struct_ok.load(std::memory_order_relaxed)) return nullptr;
    }
    if (m->n_pair2) {
      const Pair2<IdxT>* p2 = m->pair2.data();
      if (verify) {
        parallel_for(m->n_pair2, m->threads, [&](size_t lo, size_t hi, int) {
          for (size_t i = lo; i < hi && struct_ok.load(std::memory_order_relaxed); ++i) {
            if (size_t(p2[i].p0) >= m->corpus_len || size_t(p2[i].p1) >= m->corpus_len) {
              struct_ok.store(false, std::memory_order_relaxed);
              return;
            }
          }
        });
        if (!struct_ok.load(std::memory_order_relaxed)) return nullptr;
      } else {
        for (size_t idx : {size_t(0), m->n_pair2 - 1})
          if (size_t(p2[idx].p0) >= m->corpus_len || size_t(p2[idx].p1) >= m->corpus_len) return nullptr;
      }
    }
    if (verify && m->corpus_len) {
      m->corpus.with_reader([&](auto get) {
        parallel_for(m->corpus_len, m->threads, [&](size_t lo, size_t hi, int) {
          for (size_t i = lo; i < hi && struct_ok.load(std::memory_order_relaxed); ++i) {
            if (get(i) > m->V) { struct_ok.store(false, std::memory_order_relaxed); return; }
          }
        });
      });
      if (!struct_ok.load(std::memory_order_relaxed)) return nullptr;
    }
    const bool has_cls_flag = (hdr.flags & kFlagHasCls) != 0u;
    if (has_cls_flag != any_cls_sec) return nullptr;
    if (has_cls_flag) {
      MappedVec<uint64_t> cm_blob;
      MappedVec<double> cp_blob;
      if (!map_eq(cm_blob, s_cls[0], 8) || !map_eq(cp_blob, s_cls[1], cls_mle::kNP)) return nullptr;
      for (size_t i = 0; i < cls_mle::kNP; ++i) {
        if (!std::isfinite(cp_blob[i])) return nullptr;
        m->cls_params[i] = cp_blob[i];
      }
      if (cm_blob[0] != cls_mle::kMode || cm_blob[1] > 1ULL || cm_blob[2] > 1ULL || cm_blob[6] != 0ULL || cm_blob[7] != 0ULL) return nullptr;
      m->classes.enabled = (cm_blob[1] != 0ULL);
      m->classes.has_fine = (cm_blob[2] != 0ULL);
      if (m->classes.has_fine && !m->classes.enabled) return nullptr;
      if (cm_blob[3] != (m->classes.has_fine ? 2ULL : 0ULL)) return nullptr;
      m->classes.coarse_shift = uint8_t(cm_blob[3]);
      if (cm_blob[4] < 1ULL || cm_blob[4] > 64ULL || cm_blob[5] < 1ULL || cm_blob[5] > 256ULL) return nullptr;
      m->classes.groups_c = uint32_t(cm_blob[4]);
      m->classes.groups_f = uint32_t(cm_blob[5]);
      if (!m->classes.has_fine && m->classes.groups_f != m->classes.groups_c) return nullptr;
      if (!m->classes.enabled) {
        for (int si = 2; si < 20; ++si) if (s_cls[si] != nullptr) return nullptr;
      } else {
        if (m->classes.groups_c <= 1u || m->classes.groups_c >= m->V) return nullptr;
        if (m->classes.has_fine && (m->classes.groups_f <= m->classes.groups_c || m->classes.groups_f >= m->V)) return nullptr;
        if (!m->classes.has_fine) { for (int si = 12; si < 20; ++si) if (s_cls[si] != nullptr) return nullptr; }
        MappedVec<uint8_t> fm_blob;
        if (!map_eq(m->classes.labels, s_cls[2], m->V) || !map_eq(fm_blob, s_cls[3], 256)) return nullptr;
        std::copy_n(fm_blob.data(), 256, m->classes.fine_map.begin());
        if (m->classes.has_fine) {
          for (size_t i = 0; i < 256; ++i) if (m->classes.fine_map[i] >= m->classes.groups_f) return nullptr;
        }
        for (uint32_t w = 0; w < m->V; ++w) {
          const uint8_t lab = m->classes.labels[w];
          if (uint32_t(lab >> m->classes.coarse_shift) >= m->classes.groups_c) return nullptr;
          if (m->classes.has_fine && uint32_t(m->classes.fine_map[lab]) >= m->classes.groups_f) return nullptr;
        }
        auto load_level = [&](int tag, uint32_t groups, auto& bottom, auto& lv) {
          constexpr bool fine = std::is_same_v<std::decay_t<decltype(lv)>, typename ClsIndex::Level256>;
          const auto* sec = s_cls + tag;
          if (!sec[2] || !sec[4] || !sec[7] || !bottom.map_sections(base, sec[0], sec[1], m->threads) ||
              bottom.small.size() != size_t(groups) * m->V || !lv.ids.map_sec(base, *sec[2]) ||
              !map_eq(lv.states, sec[3], lv.ids.size()) || !lv.rows.map_sec(base, *sec[4]) ||
              !lv.slots.map_sections(base, sec[5], sec[6], m->threads) || !lv.pool.map_sec(base, *sec[7])) return false;
          const size_t n_slots = lv.slots.small.size(), n_pool = lv.pool.size(), n_rows = lv.rows.size();
          uint64_t valid[4]{};
          for (uint32_t g = 0; g < groups; ++g) valid[g >> 6] |= 1ULL << (g & 63u);
          auto valid_state = [&](size_t j) {
            const IdxT v = lv.ids[j];
            if (!v || size_t(v) >= m->n_states || (j && v <= lv.ids[j - 1]) || m->node_is_inline(size_t(v))) return false;
            const auto& state = lv.states[j];
            size_t nr = 0;
            if constexpr (fine) {
              for (size_t i = 0; i < 4; ++i) {
                if (state.mask[i] & ~valid[i]) return false;
                nr += popcnt64(state.mask[i]);
              }
            } else {
              if (state.mask & ~valid[0]) return false;
              nr = popcnt64(state.mask);
            }
            const size_t first = state.first;
            if (!nr || first > n_rows || nr > n_rows - first) return false;
            if (j + 1 < lv.ids.size() && first + nr > lv.states[j + 1].first) return false;
            for (size_t t = first; t < first + nr; ++t) if (lv.rows[t].support > lv.rows[t].total) return false;
            uint64_t eb, ee;
            m->node_non_sep_range(size_t(v), eb, ee);
            if (eb == ee) return true;
            const size_t start = IdxT(state.bias + IdxT(eb));
            if (start >= n_slots || ee - eb > n_slots - start) return false;
            size_t extra = lv.slots.escaped.rank(start);
            for (size_t i = start, end = start + (ee - eb); i < end; ++i) {
              const uint8_t b = lv.slots.small[i];
              const IdxT code = b == 255u ? lv.slots.large[extra++] : IdxT(b);
              if (!code) continue;
              if (!(code & ClsIndex::kMulti)) {
                if (((code - 1) & (fine ? 255u : 63u)) >= groups) return false;
                continue;
              }
              const size_t off = size_t(code & (ClsIndex::kWide - 1));
              if (off >= n_pool) return false;
              if constexpr (fine) {
                const uint32_t pn = lv.pool[off];
                if (!pn || pn > 256u) return false;
                const size_t gw = (size_t(pn) + 3u) >> 2, cw = (code & ClsIndex::kWide) ? size_t(pn) : gw;
                if (1u + gw + cw > n_pool - off) return false;
                const uint8_t* gs = reinterpret_cast<const uint8_t*>(lv.pool.data() + off + 1u);
                for (uint32_t k = 0; k < pn; ++k) if (gs[k] >= groups || (k && gs[k] <= gs[k - 1u])) return false;
              } else {
                if (n_pool - off < 2u) return false;
                const uint64_t mask = uint64_t(lv.pool[off]) | (uint64_t(lv.pool[off + 1u]) << 32);
                if (mask & ~valid[0]) return false;
                const size_t pn = popcnt64(mask);
                if (2u + ((code & ClsIndex::kWide) ? pn : ((pn + 3u) >> 2)) > n_pool - off) return false;
              }
            }
            return true;
          };
          parallel_dynamic(lv.ids.size(), 16, m->threads, [&](size_t lo, size_t hi) {
            for (size_t j = lo; j < hi; ++j) if (!valid_state(j)) {
              struct_ok.store(false, std::memory_order_relaxed);
              break;
            }
          });
          return struct_ok.load(std::memory_order_relaxed);
        };
        auto& cl = m->classes;
        if (!load_level(4, cl.groups_c, cl.bottom_c, cl.lv64)) return nullptr;
        if (cl.has_fine && !load_level(12, cl.groups_f, cl.bottom_f, cl.lv256)) return nullptr;
        if (!m->classes.summarize_bottom(m->V, m->threads)) return nullptr;
        m->classes.build_directory(*m);
        m->classes.prepare_caches(*m, cls_mle::decode_cfg(m->cls_params, m->classes.has_fine), m->threads);
      }
      m->cls_fitted = true;
    }
    m->recompute_base_probs();
    return m;
  }

  void repack_hot_nodes(PackedRep<IdxT>* rep_at_pos, int n_threads) {
    if (n_states <= 2) return;
    const size_t S = n_states, E = edges.size();
    const FlatNode<IdxT>* old_fn = flat_nodes.data();
    const int nt = worker_count(S - 1, n_threads);
    const size_t ntu = size_t(nt);
    BigVec<uint8_t> tier(S);
    tier[0] = 0;
    uint8_t* tp = tier.data();
    constexpr size_t kTiers = kIsFlat24 ? 4u : 3u;
    using TierArr = std::array<size_t, kTiers>;
    std::vector<TierArr> n_cnt(ntu, TierArr{}), e_cnt(ntu, TierArr{}), n_off(ntu), e_off(ntu);
    parallel_for(S - 1, nt, [&](size_t lo, size_t hi, int tid) {
      auto& nc = n_cnt[size_t(tid)];
      auto& ec = e_cnt[size_t(tid)];
      for (size_t idx = lo; idx < hi; ++idx) {
        const size_t v = idx + 1;
        const auto& fv = old_fn[v];
        const size_t deg = size_t(uint64_t(old_fn[v + 1].edge_begin) - uint64_t(fv.edge_begin));
        uint8_t k;
        if constexpr (kIsFlat24) {
          const uint32_t occ = fv.occ_flags & 0x3FFFFFFFu, len = fv.len16, cs = fv.cstar16;
          if (occ >= 32u || len <= 1u) k = 0u;
          else {
            bool cold_ok = (len >= 2u && len <= 128u && occ >= 3u && occ <= 15u && cs >= 1u && cs <= occ);
            if (cold_ok) {
              if (flat_is_inl(fv)) cold_ok = (!flat_has_sep(fv) && deg == 0u && uint32_t(fv.inl.tot_cs16) == cs);
              else cold_ok = (deg <= 15u && fv.full.tot_cs <= 15u && fv.full.b1_16 <= 7u && fv.full.b2_16 <= 7u);
            }
            k = cold_ok ? (occ >= 6u ? 2u : 3u) : 1u;
          }
        } else {
          const uint64_t occ = uint64_t(fv.occ), len = uint64_t(fv.len);
          k = (occ >= 32ULL || len <= 1ULL) ? 0u : (occ >= 6ULL ? 1u : 2u);
        }
        tp[v] = k;
        ++nc[k];
        ec[k] += deg;
      }
    });
    size_t n_acc = 1, e_acc = 0;
    int non_empty_tiers = 0;
    for (size_t k = 0; k < kTiers; ++k) {
      const size_t n0 = n_acc;
      for (size_t t = 0; t < size_t(nt); ++t) {
        n_off[t][k] = n_acc;
        n_acc += n_cnt[t][k];
        e_off[t][k] = e_acc;
        e_acc += e_cnt[t][k];
      }
      non_empty_tiers += (n_acc > n0);
    }
    const size_t n_hot_new = kIsFlat24 ? n_off[0][2] : S, n_cold_new = S - n_hot_new;
    const size_t e_hot_end = kIsFlat24 ? e_off[0][2] : E;
    if (non_empty_tiers <= 1 && n_cold_new == 0) return;
    BigVec<IdxT> perm(S);
    perm[0] = 0;
    IdxT* pp = perm.data();
    parallel_for(S - 1, nt, [&](size_t lo, size_t hi, int tid) {
      auto cur_n = n_off[size_t(tid)];
      for (size_t idx = lo; idx < hi; ++idx) pp[idx + 1] = static_cast<IdxT>(cur_n[tp[idx + 1]]++);
    });
    const EdgeMode em = edges.mode;
    if (E > 0) {
      EdgeStore<IdxT> new_edges;
      new_edges.allocate(E, em);
      auto run_repack = [&](auto em_tag) {
        constexpr EdgeMode M = decltype(em_tag)::value;
        constexpr size_t stride = (M == EdgeMode::Pack10_30) ? 5u : 6u;
        const uint8_t* src6 = (M != EdgeMode::Raw8) ? edges.e6.data() : nullptr;
        uint8_t* dst6 = (M != EdgeMode::Raw8) ? new_edges.e6.mut_data() : nullptr;
        const uint64_t* src8 = (M == EdgeMode::Raw8) ? edges.e8.data() : nullptr;
        uint64_t* dst8 = (M == EdgeMode::Raw8) ? new_edges.e8.mut_data() : nullptr;
        auto advise = [&](size_t a, size_t b) {
          if constexpr (M != EdgeMode::Raw8) madvise_dontneed_inner(edges.e6.storage, a * stride, b * stride);
          else madvise_dontneed_inner(edges.e8.storage, a, b);
        };
        parallel_for(S - 1, nt, [&](size_t lo, size_t hi, int tid) {
          auto cur_e = e_off[size_t(tid)];
          const size_t end_e = size_t(old_fn[hi + 1].edge_begin);
          size_t prev_e = size_t(old_fn[lo + 1].edge_begin);
          for (size_t idx = lo; idx < hi; ++idx) {
            const size_t v = idx + 1, e0 = size_t(old_fn[v].edge_begin), e1 = size_t(old_fn[v + 1].edge_begin);
            if (e0 == e1) continue;
            size_t out_p = cur_e[tp[v]];
            cur_e[tp[v]] = out_p + (e1 - e0);
            for (size_t e = e0; e < e1; ++e) {
              if constexpr (M != EdgeMode::Raw8) {
                constexpr uint64_t dmask = (M == EdgeMode::Pack10_30) ? 0x3FFFFFFFULL : ((M == EdgeMode::Pack20_28) ? 0x0FFFFFFFULL : 0xFFFFFFFFULL);
                constexpr uint64_t vmask = (M == EdgeMode::Pack10_30) ? 0xFFFFFFFFFFULL : 0xFFFFFFFFFFFFULL, hmask = vmask ^ dmask;
                if constexpr (M == EdgeMode::Pack20_28 || M == EdgeMode::Pack10_30) if (e + 16 < end_e) {
                  const uint64_t pd = load_u64_unaligned(src6 + stride * (e + 16)) & dmask;
                  if (pd < S) __builtin_prefetch(pp + size_t(pd), 0, 0);
                }
                const uint64_t raw = load_u64_unaligned(src6 + stride * e), d = raw & dmask;
                const uint64_t nv = d < S ? ((raw & hmask) | uint64_t(pp[size_t(d)])) : (raw & vmask);
                if constexpr (M == EdgeMode::Pack10_30) store_u40(dst6, out_p++, nv);
                else store_u48(dst6, out_p++, nv);
              } else {
                const uint64_t td = src8[e];
                const IdxT d = EP::dst_of(td);
                dst8[out_p++] = size_t(d) < S ? ((td & ~EP::DST_MASK) | uint64_t(pp[size_t(d)])) : td;
              }
            }
            if (e1 >= prev_e + 524288u) { advise(prev_e, e1); prev_e = e1; }
          }
          if (end_e > prev_e) advise(prev_e, end_e);
        });
      };
      if constexpr (kIsFlat24) dispatch_edge_mode(em, run_repack);
      else {
        parallel_for(S - 1, nt, [&](size_t lo, size_t hi, int tid) {
          auto cur_e = e_off[size_t(tid)];
          for (size_t idx = lo; idx < hi; ++idx) {
            const size_t v = idx + 1, e0 = size_t(old_fn[v].edge_begin), e1 = size_t(old_fn[v + 1].edge_begin);
            if (e0 == e1) continue;
            size_t out_p = cur_e[tp[v]];
            cur_e[tp[v]] = out_p + (e1 - e0);
            for (size_t e = e0; e < e1; ++e) {
              const IdxT d = edges.dst_at(e);
              new_edges.set_edge(out_p++, edges.tok_at(e), size_t(d) < S ? pp[size_t(d)] : d);
            }
          }
        });
      }
      edges.e6.swap(new_edges.e6);
      edges.e8.swap(new_edges.e8);
      new_edges.clear();
    }
    {
      MappedVec<FlatNode<IdxT>> new_fn;
      new_fn.resize(n_hot_new + 1);
      FlatNode<IdxT>* nfn = new_fn.mut_data();
      nfn[0] = old_fn[0];
      FlatNode<IdxT> sent{};
      sent.link = LinkT(-1);
      sent.edge_begin = static_cast<IdxT>(e_hot_end);
      nfn[n_hot_new] = sent;
      MappedVec<ColdNode12> new_cn;
      ColdNode12* ncn = nullptr;
      if constexpr (kIsFlat24) if (n_cold_new > 0) {
        new_cn.resize(n_cold_new);
        ncn = new_cn.mut_data();
      }
      const uint64_t inl_dmask = (em == EdgeMode::Pack10_30) ? 0x3FFFFFFFULL : ((em == EdgeMode::Pack20_28) ? 0x0FFFFFFFULL : 0xFFFFFFFFULL);
      const uint64_t inl_vmask = (em == EdgeMode::Pack10_30) ? 0xFFFFFFFFFFULL : 0xFFFFFFFFFFFFULL;
      parallel_for(S - 1, nt, [&](size_t lo, size_t hi, int tid) {
        auto cur_n = n_off[size_t(tid)], cur_e = e_off[size_t(tid)];
        size_t prev_v = lo + 2;
        for (size_t idx = lo; idx < hi; ++idx) {
          const size_t v = idx + 1;
          if (idx + 16 < hi) if (const LinkT plk = old_fn[v + 16].link; plk >= 0) __builtin_prefetch(pp + size_t(plk), 0, 0);
          FlatNode<IdxT> node = old_fn[v];
          const size_t k = tp[v], deg = size_t(uint64_t(old_fn[v + 1].edge_begin) - uint64_t(node.edge_begin));
          const size_t eb_new = cur_e[k];
          cur_e[k] += deg;
          const size_t dst_v = cur_n[k]++;
          if (node.link >= 0) node.link = static_cast<LinkT>(pp[size_t(node.link)]);
          if constexpr (kIsFlat24) {
            if (k >= 2u) {
              ColdNode12 cn{};
              cn.link = node.link;
              const uint32_t len = node.len16, occ = node.occ_flags & 0x3FFFFFFFu, cs = node.cstar16;
              const uint32_t hi15 = ((len - 1u) << 24) | (occ << 20) | (cs << 16);
              if (flat_is_inl(node)) {
                const uint64_t raw = load_u64_unaligned(node.inl.edge6), d = raw & inl_dmask;
                const uint64_t v48 = (d < S) ? ((raw & (inl_vmask ^ inl_dmask)) | uint64_t(pp[size_t(d)])) : (raw & inl_vmask);
                cn.w0 = static_cast<uint32_t>(v48);
                cn.w1 = 0x80000000u | hi15 | static_cast<uint32_t>((v48 >> 32) & 0xFFFFu);
              } else {
                cn.w0 = static_cast<uint32_t>(eb_new);
                cn.w1 = hi15 | (flat_has_sep(node) << 15) | (uint32_t(deg) << 11) | (node.full.tot_cs << 7) | (uint32_t(node.full.b1_16) << 4) | (uint32_t(node.full.b2_16) << 1);
              }
              ncn[dst_v - n_hot_new] = cn;
              if (v >= prev_v + 131072u) {
                madvise_dontneed_inner(flat_nodes.storage, prev_v, v);
                prev_v = v;
              }
              continue;
            }
          }
          node.edge_begin = static_cast<IdxT>(eb_new);
          if (flat_is_inl(node)) {
            if constexpr (kIsFlat24) {
              const uint64_t raw = load_u64_unaligned(node.inl.edge6), d = raw & inl_dmask;
              if (d < S) store_u48_ptr(node.inl.edge6, (raw & (inl_vmask ^ inl_dmask)) | uint64_t(pp[size_t(d)]));
            } else if (const IdxT d = EP::dst_of(node.inline_td); size_t(d) < S) node.inline_td = (node.inline_td & ~EP::DST_MASK) | uint64_t(pp[size_t(d)]);
          }
          nfn[dst_v] = node;
          if (v >= prev_v + 131072u) {
            madvise_dontneed_inner(flat_nodes.storage, prev_v, v);
            prev_v = v;
          }
        }
        if (hi > prev_v) madvise_dontneed_inner(flat_nodes.storage, prev_v, hi);
      });
      flat_nodes.swap(new_fn);
      new_fn.release();
      cold_nodes.swap(new_cn);
      new_cn.release();
      n_hot = n_hot_new;
    }
    BigVec<uint8_t>().swap(tier);
    for (size_t w = 0; w < root_trans.size(); ++w) if (const IdxT d = root_trans[w]; d > 0 && size_t(d) < S) root_trans.mut(w) = pp[size_t(d)];
    if (const size_t n = ov.size()) {
      std::vector<std::pair<IdxT, uint32_t>> tmp(n);
      for (size_t i = 0; i < n; ++i) {
        const IdxT k = ov.idx[i];
        tmp[i] = {ov_key(size_t(pp[size_t(k >> 2)]), uint32_t(k & 3u)), ov.val[i]};
      }
      std::sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
      IdxT* ip = ov.idx.mut_data();
      uint32_t* vp = ov.val.mut_data();
      for (size_t i = 0; i < n; ++i) { ip[i] = tmp[i].first; vp[i] = tmp[i].second; }
    }
    if (rep_at_pos && rep_at_pos->n > 0) {
      const size_t rn = rep_at_pos->n;
      const int rnt = worker_count(rn, n_threads);
      if (rep_at_pos->mode == 2) {
        IdxT* raw = rep_at_pos->raw.data();
        parallel_for(rn, rnt, [&](size_t lo, size_t hi, int) { for (size_t i = lo; i < hi; ++i) raw[i] = pp[size_t(raw[i])]; });
      } else {
        uint16_t* lo16 = rep_at_pos->lo16.data();
        uint8_t* hi8 = rep_at_pos->hi8.data();
        uint64_t* hi1 = (rep_at_pos->mode == 1) ? rep_at_pos->hi1.data() : nullptr;
        parallel_for((rn + 63) >> 6, rnt, [&](size_t wlo, size_t whi, int) {
          for (size_t w = wlo; w < whi; ++w) {
            const size_t i0 = w << 6, i1 = std::min(rn, i0 + 64);
            const uint64_t old_bits = hi1 ? hi1[w] : 0ULL;
            uint64_t new_bits = 0;
            for (size_t i = i0; i < i1; ++i) {
              const uint32_t old_v = uint32_t(lo16[i]) | (uint32_t(hi8[i]) << 16) | (hi1 ? (uint32_t((old_bits >> (i - i0)) & 1ULL) << 24) : 0u);
              const uint32_t nv = uint32_t(pp[old_v]);
              lo16[i] = uint16_t(nv & 0xFFFFu);
              hi8[i] = uint8_t((nv >> 16) & 0xFFu);
              if (hi1 && (nv >> 24)) new_bits |= 1ULL << (i - i0);
            }
            if (hi1) hi1[w] = new_bits;
          }
        });
      }
    }
  }
};

// ---- [5.11] Parallel Model Construction (build_model / load_model_dispatch) ----
template <typename IdxT> std::unique_ptr<CompactModel<IdxT>> build_model(const Documents& docs, uint32_t vocab_size, int n_threads,
    const std::array<double, Discounts::n_param>* warm_init = nullptr, bool* out_overflow = nullptr) {
  using LinkT = std::make_signed_t<IdxT>;
  auto m = std::make_unique<CompactModel<IdxT>>();
  m->V = vocab_size;
  m->threads = clamp_threads(n_threads);
  const size_t N = docs.total(), n_docs = docs.size();
  m->total_tokens = N;
  m->n_docs = n_docs;
  if (N == 0) {
    m->n_states = 1;
    m->n_hot = 1;
    m->n_pair2 = 0;
    m->leaf_base = 1;
    m->corpus_len = 0;
    m->root_trans.assign(size_t(vocab_size) + 1, 0);
    m->flat_nodes.resize(2);
    FlatNode<IdxT> z{};
    z.link = LinkT(-1);
    m->flat_nodes.mut(0) = m->flat_nodes.mut(1) = z;
    m->edges.allocate(0, select_edge_mode(vocab_size, 1));
    m->corpus.mode = CompactSeq::pick_mode(vocab_size);
    m->root_cs.assign(vocab_size, 0);
    m->root_occ.assign(vocab_size, 0);
    m->tot_c1 = 0;
    m->recompute_base_probs();
    m->doc_starts.assign(n_docs + 1, 0);
    m->loo_inf_bits = 0.0;
    return m;
  }

  if constexpr (sizeof(IdxT) == 4) { if (N + n_docs + 1 >= (size_t(1) << 30)) { if (out_overflow) *out_overflow = true; return nullptr; } }
  const uint32_t SEP = vocab_size;
  const size_t M = N + n_docs + 1;
  const bool use_t16 = (vocab_size < 65535);
  auto fill_rev = [&](auto& T, auto sep_s, auto&& map_tok) {
    using TokT = typename std::decay_t<decltype(T)>::value_type;
    T.resize(M + 16);
    TokT* tp = T.data();
    parallel_for(n_docs, m->threads, [&](size_t lo, size_t hi, int) {
      for (size_t d = lo; d < hi; ++d) {
        size_t pos = (N - docs.offsets[d + 1]) + (n_docs - 1 - d);
        tp[pos++] = sep_s;
        const uint32_t* p = docs[d] + docs.lens[d];
        const uint32_t* beg = docs[d];
        while (p != beg) tp[pos++] = map_tok(*--p);
      }
    });
    tp[M - 1] = sep_s;
    for (size_t k = M; k < M + 16; ++k) tp[k] = 0;
  };

  BigVec<IdxT> sa, b_off, lcp_lp;
  CompactSeq bwt;
  size_t rank_of_last = 0, idx_sa0 = M;
  auto run_sa_plain = [&](auto tok_tag, int32_t unused_bwt = -1) {
    using TokT = decltype(tok_tag);
    BigVec<TokT> T;
    fill_rev(T, static_cast<TokT>(SEP + 1), [](uint32_t w) { return static_cast<TokT>(w + 1); });
    parallel_sa_lcp_bwt<IdxT, TokT>(T, M, SEP + 1, m->threads, sa, b_off, rank_of_last, lcp_lp, bwt, idx_sa0, 0u, nullptr, unused_bwt);
  };

  auto run_sa = [&]() {
    if constexpr (sizeof(IdxT) == 8) { run_sa_plain(uint32_t(0)); return; }
    else {
      if (vocab_size <= 254u) { run_sa_plain(uint8_t(0)); return; }
      int32_t unused_byte = -1;
      if (vocab_size <= 256u) {
        const int snt = worker_count(N, m->threads);
        std::vector<std::array<uint8_t, 256>> u_loc(static_cast<size_t>(snt), std::array<uint8_t, 256>{});
        parallel_for(N, snt, [&](size_t lo, size_t hi, int tid) {
          uint8_t* u = u_loc[size_t(tid)].data();
          for (size_t i = lo; i < hi; ++i) u[docs.tokens[i]] = 1u;
        });
        uint8_t used[256]{};
        uint32_t n_used = 0;
        for (uint32_t w = 0; w < vocab_size; ++w) {
          for (int t = 0; t < snt; ++t) used[w] |= u_loc[size_t(t)][w];
          n_used += (used[w] != 0u);
        }
        if (vocab_size == 256u) for (uint32_t w = 0; w < 256u; ++w) if (!used[w]) {
          unused_byte = int32_t(w);
          break;
        }
        if (n_used <= 254u) {
          uint8_t enc[257]{};
          uint16_t dec[256]{};
          uint32_t nxt = 1u;
          for (uint32_t w = 0; w < vocab_size; ++w) if (used[w]) {
            enc[w] = uint8_t(nxt);
            dec[nxt++] = uint16_t(w);
          }
          enc[SEP] = uint8_t(nxt);
          dec[nxt] = uint16_t(SEP);
          BigVec<uint8_t> T8;
          fill_rev(T8, enc[SEP], [&](uint32_t w) { return enc[w]; });
          BigVec<IdxT> b_off_c;
          parallel_sa_lcp_bwt<IdxT, uint8_t>(T8, M, nxt, m->threads, sa, b_off_c, rank_of_last, lcp_lp, bwt, idx_sa0, SEP, dec, unused_byte);
          b_off.resize(size_t(SEP) + 3);
          b_off[0] = 0;
          uint32_t cur_c = 1u;
          for (uint32_t w = 0; w <= SEP; ++w) { b_off[w + 1] = b_off_c[cur_c]; if (enc[w]) ++cur_c; }
          b_off[size_t(SEP) + 2] = b_off_c[cur_c];
          return;
        }
      }
      if (use_t16) run_sa_plain(uint16_t(0), unused_byte);
      else run_sa_plain(uint32_t(0));
    }
  };

  run_sa();
  constexpr uint64_t kMaxStates = (sizeof(IdxT) == 4) ? (1ULL << 30) : (1ULL << 40);
  P2BitSet has_p2;
  PackedRep<IdxT> rep_at_pos;
  DocsCorpusView<IdxT> cv;
  const DocsCorpusView<IdxT>* cv_p = &cv;
  bool keep_rep = false;
  auto finish_tree = [&](auto cstar_tag) -> bool {
    using LenT = std::conditional_t<sizeof(IdxT) == 4, uint16_t, IdxT>;
    using OccT = std::conditional_t<sizeof(IdxT) == 4, uint16_t, IdxT>;
    using CstarT = decltype(cstar_tag);
    BigVec<IdxT> st_link;
    CompactArr<LenT, IdxT> st_len;
    CompactArr<OccT, IdxT> st_occ;
    CompactArr<CstarT, IdxT> st_cstar;
    std::vector<ChunkRange> st_chunks;
    std::vector<size_t> chunk_base;
    std::vector<GiantBucket> giant_buckets;
    const size_t max_depth = build_suffix_tree<IdxT, IdxT, LenT, OccT, CstarT, kMaxStates>(
      sa, b_off, lcp_lp, vocab_size, m->threads, st_link, st_len, st_occ, st_cstar, st_chunks, chunk_base, giant_buckets, has_p2);
    if (max_depth == SIZE_MAX) return false;
    const size_t S_rep = st_link.size();
    m->n_states = S_rep;
    keep_rep = keep_cached_rep_budget<IdxT>(M, S_rep);
    BigVec<IdxT> st_ehd;
    std::vector<size_t> giant_e_off, chunk_e_off, chunk_inl_off;
    BigVec<uint8_t> inl_e6;
    BigVec<uint64_t> inl_e8;
    size_t n_inl_wl = 0;
    if (!build_weiner_links<IdxT, IdxT, IdxT, LenT, OccT>(sa, b_off, rank_of_last, bwt, idx_sa0, st_chunks, chunk_base, giant_buckets, st_link, st_len, st_occ, lcp_lp, vocab_size, max_depth, m->threads,
        st_ehd, m->edges, m->pair2.storage, m->root_trans.storage, giant_e_off, chunk_e_off, chunk_inl_off, inl_e6, inl_e8, n_inl_wl, keep_rep ? &rep_at_pos : nullptr)) return false;
    m->pair2.sync();
    m->root_trans.sync();
    m->n_pair2 = m->pair2.size();
    m->leaf_base = S_rep + m->n_pair2;
    BigVec<IdxT>().swap(sa);
    BigVec<IdxT>().swap(lcp_lp);
    BigVec<IdxT>().swap(b_off);
    m->corpus_len = M;
    m->doc_starts.resize(n_docs + 1);
    m->doc_starts.mut(0) = 0;
    for (size_t d = 0; d < n_docs; ++d) {
      m->doc_starts.mut(d + 1) = static_cast<IdxT>(docs.offsets[d + 1] + d + 1);
      m->max_doc_len = std::max(m->max_doc_len, size_t(docs.lens[d]));
    }
    cv.init(docs.tokens, m->doc_starts.data(), n_docs, M, SEP);
    m->root_cs.assign(vocab_size, 0);
    m->root_occ.assign(vocab_size, 0);
    uint64_t tot_c1 = 0;
    const size_t leaf_base = m->leaf_base;
    const Pair2<IdxT>* p2p = m->pair2.data();
    auto edge_cs = [&](size_t dst, uint64_t L_v) -> uint64_t {
      if (dst < S_rep) return st_len.get(dst) == L_v + 1 ? st_cstar.get(dst) : 1ULL;
      if (dst < leaf_base) {
        const auto& pr = p2p[dst - S_rep];
        const size_t p0 = size_t(pr.p0), p1 = size_t(pr.p1);
        return (p0 <= size_t(L_v) || p1 <= size_t(L_v) || m->corpus_at_fit(cv_p, p0 - size_t(L_v) - 1) == m->corpus_at_fit(cv_p, p1 - size_t(L_v) - 1)) ? 1ULL : 2ULL;
      }
      return (dst - leaf_base <= L_v) ? 0ULL : 1ULL;
    };
    for (uint32_t w = 0; w < vocab_size; ++w) if (const IdxT vw = m->root_trans[w]) {
      const IdxT ro = size_t(vw) < S_rep ? static_cast<IdxT>(st_occ.get(vw)) : (size_t(vw) < leaf_base ? IdxT(2) : IdxT(1));
      const uint32_t cs = size_t(vw) < leaf_base ? uint32_t(edge_cs(size_t(vw), 0ULL)) : 1u;
      m->root_occ.mut(w) = ro;
      m->root_cs.mut(w) = cs;
      tot_c1 += cs;
    }
    m->tot_c1 = tot_c1;
    m->recompute_base_probs();
    constexpr bool kIsFlat24 = CompactModel<IdxT>::kIsFlat24;
    constexpr IdxT kInlFlag = IdxT(1) << (sizeof(IdxT) * 8 - 1), kInlMask = ~kInlFlag;
    m->n_inline_states = n_inl_wl;
    m->n_hot = S_rep;
    m->flat_nodes.resize(S_rep + 1);
    FlatNode<IdxT>* fn = m->flat_nodes.mut_data();
    CompactModel<IdxT>::init_flat_ends(fn, S_rep, m->edges.size(), static_cast<IdxT>(st_occ.get(0)), uint32_t(st_cstar.get(0)));
    const size_t n_chunks_ft = st_chunks.size();
    const int fnt = worker_count(std::max<size_t>(1, n_chunks_ft), m->threads);
    const size_t fntu = size_t(fnt);
    using OvVec = std::vector<std::pair<IdxT, uint32_t>>;
    std::vector<OvVec> t_ov(fntu);
    if (S_rep > 1) {
      const IdxT* oehd = st_ehd.data();
      const uint8_t* i6p = inl_e6.data();
      const uint64_t* i8p = inl_e8.data();
      auto fill_one = [&](size_t v, size_t os, size_t oe, bool is_inl, size_t inl_idx, size_t tid) __attribute__((always_inline)) {
        const uint64_t L_v = st_len.get(v);
        const IdxT occ_v = static_cast<IdxT>(st_occ.get(v));
        FlatNode<IdxT> node{};
        node.edge_begin = static_cast<IdxT>(os);
        node.link = LinkT(st_link[v]);
        uint64_t tot = 0, v48 = 0, itd = 0;
        uint32_t b1c = 0, b2c = 0;
        bool has_sep = false;
        if (is_inl) {
          IdxT dst;
          if (m->edges.mode != EdgeMode::Raw8) {
            v48 = load_packed_edge(m->edges.mode, i6p, inl_idx);
            dst = dst_of_packed_raw<IdxT>(m->edges.mode, v48);
            if constexpr (!kIsFlat24) itd = EdgePack<IdxT>::pack(tok_of_packed_raw(m->edges.mode, v48), dst);
          } else { itd = i8p[inl_idx]; dst = EdgePack<IdxT>::dst_of(itd); }
          tot = edge_cs(size_t(dst), L_v);
        } else {
          for (size_t e = os; e < oe; ++e) {
            if (m->edges.tok_at(e) == SEP) { has_sep = true; continue; }
            const uint64_t cs = edge_cs(size_t(m->edges.dst_at(e)), L_v);
            tot += cs;
            b1c += (cs == 2);
            b2c += (cs >= 3);
          }
        }
        CompactModel<IdxT>::pack_flat_node(node, v, L_v, uint32_t(st_cstar.get(v)), occ_v, static_cast<IdxT>(tot), b1c, b2c, has_sep, is_inl, v48, itd, t_ov[tid]);
        fn[v] = node;
      };
      for (size_t g = 0; g < giant_buckets.size(); ++g) fill_one(giant_buckets[g].node_id, giant_e_off[g], size_t(oehd[giant_buckets[g].node_id]), false, 0, 0);
      std::atomic<size_t> nxt_fc{0};
      parallel_for(size_t(fnt), fnt, [&](size_t, size_t, int tid) {
        for (;;) {
          const size_t c = nxt_fc.fetch_add(1, std::memory_order_relaxed);
          if (c >= n_chunks_ft) break;
          const size_t v_lo = chunk_base[c], v_hi = chunk_base[c + 1];
          size_t ec = chunk_e_off[c];
          for (size_t v = v_lo; v < v_hi; ++v) {
            const IdxT raw = oehd[v];
            if (raw & kInlFlag) fill_one(v, ec, ec, true, size_t(raw & kInlMask), size_t(tid));
            else { const size_t oe = size_t(raw); fill_one(v, ec, oe, false, 0, size_t(tid)); ec = oe; }
          }
          madvise_dontneed_inner(st_occ.lo, v_lo, v_hi);
          madvise_dontneed_inner(st_link, v_lo, v_hi);
          madvise_dontneed_inner(st_ehd, v_lo, v_hi);
          const size_t ilo = chunk_inl_off[c], ihi = chunk_inl_off[c + 1];
          if (m->edges.mode != EdgeMode::Raw8) {
            const size_t ew = edge_byte_width(m->edges.mode);
            if (ihi > ilo && ihi * ew > ilo * ew + 4) madvise_dontneed_inner(inl_e6, ilo * ew + 4, ihi * ew);
          } else madvise_dontneed_inner(inl_e8, ilo, ihi);
        }
      });
      CompactModel<IdxT>::merge_ov_table(t_ov, m->ov, true);
    }
    return true;
  };

  const bool tree_ok = [&]() { if constexpr (sizeof(IdxT) == 8) return finish_tree(uint32_t(0)); else return (vocab_size <= 512u) ? finish_tree(uint8_t(0)) : finish_tree(uint16_t(0)); }();
  if (!tree_ok) { if (out_overflow) *out_overflow = true; return nullptr; }
  ag_trim_heap();
  m->repack_hot_nodes(keep_rep ? &rep_at_pos : nullptr, m->threads);
  ag_trim_heap();
  std::array<double, kNP> params = warm_init ? Discounts::clamped(*warm_init) : Discounts::default_params();
  if (N <= 2500000) {
    PartTape full_tape = m->extract_part_tape(docs, rep_at_pos, has_p2, cv_p, nullptr, m->threads);
    ExactEval ev = solve_part_tape(full_tape, params, m->threads, 30, 1e-8, 0.0);
    full_tape.release();
    m->discounts.set(params);
    m->loo_inf_bits = double(ev.pure_bits);
  } else {
    const bool is_byte = (vocab_size <= 512u);
    const double tau_H = is_byte ? 0.65 : 0.20;
    constexpr double tau_H_tape = 1e-2;
    auto newton_step = [&](const double* H, const double* g, const std::array<double, kNP>& cur, std::array<double, kNP>& out) -> double {
      std::array<double, kNP> tmp{};
      solve_box_newton_fast(H, g, cur, tmp);
      double mv = 0.0;
      for (size_t i = 0; i < kNP; ++i) mv = std::max(mv, std::abs(tmp[i] - cur[i]));
      out = tmp;
      return mv;
    };
    std::vector<size_t> doc_order_desc(n_docs);
    std::iota(doc_order_desc.begin(), doc_order_desc.end(), 0);
    std::sort(doc_order_desc.begin(), doc_order_desc.end(), [&](size_t a, size_t b) { return docs.lens[a] > docs.lens[b]; });
    auto eval_full_hess = [&](const std::array<double, kNP>& p) {
      return m->template stream_eval<true, true>(docs, rep_at_pos, has_p2, cv_p, p, m->threads, &doc_order_desc, tau_H);
    };
    auto eval_full_grad = [&](const std::array<double, kNP>& p) {
      return m->template stream_eval<false, true>(docs, rep_at_pos, has_p2, cv_p, p, m->threads, &doc_order_desc);
    };
    if (!warm_init) {
      auto hash_thr = [](double frac) {
        return frac >= 0.999999 ? UINT64_MAX : static_cast<uint64_t>(frac * double(UINT64_MAX));
      };
      const uint64_t thr_a = hash_thr(std::min(1.0, (is_byte ? 800000.0 : 1024000.0) / double(N)));
      const uint64_t thr_b = hash_thr(std::min(0.14, (is_byte ? 5000000.0 : 14000000.0) / double(N)));
      auto len_d = [&](size_t d) { return docs.lens[d]; };
      auto hash_d = [&](size_t d) { return hash_doc_content(docs[d], docs.lens[d]); };
      std::vector<size_t> sel_a, sel_b;
      if (thr_b > thr_a) {
        sel_b = select_hash_docs(n_docs, len_d, hash_d, 0, m->threads, nullptr, thr_b);
        for (size_t i : select_hash_docs(sel_b.size(), [&](size_t i) { return len_d(sel_b[i]); }, [&](size_t i) { return hash_d(sel_b[i]); }, 0, m->threads, nullptr, thr_a)) sel_a.push_back(sel_b[i]);
      } else sel_a = select_hash_docs(n_docs, len_d, hash_d, 0, m->threads, nullptr, thr_a);
      typename CompactModel<IdxT>::SubsetRep sub_rep;
      const typename CompactModel<IdxT>::SubsetRep* sub_rep_p = nullptr;
      if (!keep_rep) {
        const auto& rep_sel = (sel_b.size() >= sel_a.size()) ? sel_b : sel_a;
        if (!rep_sel.empty()) {
          m->build_subset_rep(docs, rep_sel, sub_rep, m->threads);
          sub_rep_p = &sub_rep;
        }
      }
      if (!sel_a.empty()) {
        PartTape tape_a = m->extract_part_tape(docs, rep_at_pos, has_p2, cv_p, &sel_a, m->threads, sub_rep_p);
        ExactEval eva = solve_part_tape(tape_a, params, m->threads, 10, 5e-4, tau_H_tape);
        tape_a.release();
        for (size_t i = 0; i < kNP; ++i)
          params[i] = eva.H_gn_diag[i] < 10.0 ? Discounts::anchor(i) : std::clamp(params[i], 0.01, Discounts::ub(i) - 0.002);
      }
      if (sel_b.size() > sel_a.size() + 64) {
        long double prev_fb = 1e300L;
        auto prev_pb = params;
        for (int sb = 0, max_sb = is_byte ? 3 : 2; sb < max_sb; ++sb) {
          ExactEval evb = m->template stream_eval<true, true>(docs, rep_at_pos, has_p2, cv_p, params, m->threads, &sel_b, tau_H, sub_rep_p);
          if (sb > 0 && (!std::isfinite(double(evb.obj_nats)) || evb.obj_nats > prev_fb + 1e-7L)) {
            params = prev_pb;
            break;
          }
          prev_fb = evb.obj_nats;
          prev_pb = params;
          if (newton_step(evb.H_ex.data(), evb.g.data(), params, params) < 2e-2) break;
        }
      }
    }
    const auto p0 = params;
    ExactEval ev1 = eval_full_hess(p0);
    const long double f0 = ev1.obj_nats;
    std::array<double, kNP> p1{};
    const double mv1 = newton_step(ev1.H_ex.data(), ev1.g.data(), p0, p1);
    std::vector<double> H_work = std::move(ev1.H_ex);
    auto step_cubic_bpt = [&](const std::array<double, kNP>& a, const std::array<double, kNP>& b) {
      double cn = 0.0;
      for (size_t i = 0; i < kNP; ++i) {
        const double d = std::abs(b[i] - a[i]);
        cn += 0.5 * std::max(0.0, H_work[i * kNP + i]) * d * d * std::min(1.0, d);
      }
      return (cn * kInvLn2) / double(N);
    };
    const bool need_check = !warm_init ? (step_cubic_bpt(p0, p1) > 2e-5) : (mv1 > 0.02);
    if (!need_check) params = p1;
    else {
      auto accept_or_backtrack = [&](const std::array<double, kNP>& bp, long double bf, const std::array<double, kNP>& cp, ExactEval& ev_c) -> bool {
        if (std::isfinite(double(ev_c.obj_nats)) && ev_c.obj_nats <= bf + 1e-7L) {
          params = cp;
          return true;
        }
        for (double a = 0.5; a >= 0.03; a *= 0.5) {
          std::array<double, kNP> pt{};
          for (size_t i = 0; i < kNP; ++i) pt[i] = std::clamp(bp[i] + a * (cp[i] - bp[i]), Discounts::lb(i), Discounts::ub(i));
          ExactEval evt = eval_full_grad(pt);
          if (std::isfinite(double(evt.obj_nats)) && evt.obj_nats <= bf + 1e-7L) {
            params = pt;
            return false;
          }
        }
        params = bp;
        return false;
      };
      const bool do_hess2 = warm_init && (mv1 > 0.20);
      ExactEval ev2 = do_hess2 ? eval_full_hess(p1) : eval_full_grad(p1);
      if (accept_or_backtrack(p0, f0, p1, ev2)) {
        const long double f1 = ev2.obj_nats;
        if (do_hess2) H_work = std::move(ev2.H_ex);
        std::array<double, kNP> p2{};
        double mv2 = newton_step(H_work.data(), ev2.g.data(), p1, p2);
        if (warm_init && mv2 > 0.15 && !do_hess2) {
          ExactEval evh = eval_full_hess(p1);
          mv2 = newton_step(evh.H_ex.data(), evh.g.data(), p1, p2);
          H_work = std::move(evh.H_ex);
        }
        const bool need_chk2 = warm_init ? (mv2 > 0.10) : (step_cubic_bpt(p1, p2) > 2e-5);
        if (!need_chk2) params = p2;
        else {
          ExactEval ev3 = eval_full_grad(p2);
          if (accept_or_backtrack(p1, f1, p2, ev3) && warm_init && mv2 <= 0.15) {
            std::array<double, kNP> p3{};
            if (newton_step(H_work.data(), ev3.g.data(), p2, p3) <= 0.15) params = p3;
          }
        }
      }
    }
    m->discounts.set(params);
  }

  if (keep_rep) { m->cached_rep = std::move(rep_at_pos); m->cached_has_p2 = std::move(has_p2); } else { rep_at_pos.clear(); has_p2.clear(); }
  cv.clear();
  ag_trim_heap();
  int32_t unused_sep_code = -1;
  if (SEP == 256u) for (uint32_t w = 0; w < 256u; ++w) if (m->root_trans[w] == 0) {
    unused_sep_code = int32_t(w);
    break;
  }

  m->corpus.fill_docs(docs, M, SEP, m->threads, unused_sep_code);
  ag_trim_heap();
  return m;
}

inline std::unique_ptr<ModelBase> build_model_dispatch(const Documents& docs, uint32_t vocab_size, int n_threads,
    const std::array<double, Discounts::n_param>* warm_init = nullptr) {
  if (!vocab_size || vocab_size > kMaxVocab) throw std::invalid_argument("invalid vocabulary size");
  const int nt = clamp_threads(n_threads);
  if (!docs.valid(vocab_size, nt)) throw std::invalid_argument("token exceeds vocabulary");
  if (docs.total() + docs.size() + 1 < (size_t(1) << 30)) {
    bool overflow = false;
    if (auto m = build_model<uint32_t>(docs, vocab_size, nt, warm_init, &overflow)) return m;
    if (!overflow) throw std::runtime_error("failed to build model");
  }

  if (auto m = build_model<uint64_t>(docs, vocab_size, nt, warm_init)) return m;
  throw std::runtime_error("failed to build 64-bit model");
}

inline std::unique_ptr<ModelBase> load_model_dispatch(const char* path, int n_threads, bool verify = false) {
  auto req = [](bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); };
  MMapFile mf;
  req(mf.open(path), "failed to open model file");
  req(mf.size >= sizeof(AgmleHeader), "truncated AGMLE1 header");
  AgmleHeader hdr{};
  std::memcpy(&hdr, mf.addr, sizeof(hdr));
  req(std::memcmp(hdr.magic, kAgmleMagic, 8) == 0, "invalid AGMLE1 magic");
  req(hdr.version == kAgmleVersion, "unsupported AGMLE1 version");
  if (hdr.format_mode == kFormatCompactDisk) throw std::runtime_error("Format B (CompactDisk) was removed; please re-save in flat format");
  req(hdr.format_mode == kFormatFlatMmap, "invalid AGMLE1 format mode");
  req(hdr.idx_bytes == 4 || hdr.idx_bytes == 8, "invalid AGMLE1 index width");
  req(hdr.V && hdr.V <= kMaxVocab, "invalid AGMLE1 vocab size");
  req(hdr.eps == kUnigramEps, "incompatible AGMLE1 unigram smoothing; refit the model");
  req(CompactSeq::valid_mode(hdr.corpus_mode), "invalid AGMLE1 corpus mode");
  req(hdr.edge_mode <= static_cast<uint8_t>(EdgeMode::Pack10_30), "invalid AGMLE1 edge mode");
  req(hdr.edge_w == edge_byte_width(static_cast<EdgeMode>(hdr.edge_mode)), "invalid AGMLE1 edge width");
  if (hdr.flags & kFlagHasLooInf) req(std::isfinite(hdr.loo_inf_bits) && hdr.loo_inf_bits >= 0.0, "invalid AGMLE1 loo_inf_bits");
  for (double d : hdr.discounts) req(std::isfinite(d), "invalid AGMLE1 discount parameter");
  if (verify) {
    req((hdr.flags & kFlagHasChecksum) != 0, "missing AGMLE1 checksum");
    const size_t data_len = mf.size - sizeof(AgmleHeader);
    const HashSeg seg{0ULL, mf.addr + sizeof(AgmleHeader), data_len};
    req(hash_agmle_parallel(hdr, &seg, data_len ? 1u : 0u, data_len, clamp_threads(n_threads)) == hdr.checksum, "AGMLE1 checksum mismatch");
  }

  const uint64_t max_idx = (hdr.idx_bytes == 4) ? uint64_t(UINT32_MAX) : (1ULL << 40);
  req(hdr.n_states >= 1 && hdr.n_states <= max_idx && hdr.n_inline <= hdr.n_states, "invalid AGMLE1 state count");
  req(hdr.n_pair2 <= max_idx && hdr.corpus_len <= max_idx && hdr.n_docs <= max_idx, "invalid AGMLE1 table dimensions");
  req(hdr.n_states <= max_idx - hdr.n_pair2 && (hdr.n_states + hdr.n_pair2) <= max_idx - hdr.corpus_len, "AGMLE1 index overflow");
  if (hdr.corpus_len == 0) req(hdr.n_states == 1 && hdr.n_pair2 == 0 && hdr.total_tokens == 0 && hdr.tot_c1 == 0, "invalid empty AGMLE1 header");
  else req(hdr.n_docs >= 1 && hdr.total_tokens <= hdr.corpus_len && (hdr.corpus_len - hdr.total_tokens) == hdr.n_docs + 1, "inconsistent AGMLE1 corpus dimensions");
  std::unique_ptr<ModelBase> m = (hdr.idx_bytes == 4) ? std::unique_ptr<ModelBase>(CompactModel<uint32_t>::load_from_mmap(std::move(mf), hdr, n_threads, verify))
                                                      : std::unique_ptr<ModelBase>(CompactModel<uint64_t>::load_from_mmap(std::move(mf), hdr, n_threads, verify));
  req(bool(m), "corrupted or truncated AGMLE1 file");
  return m;
}

// ============================================================================
// [6] Perturbation Foundations & PerturbTurboEngine (Wavefront, 4 Emit -> 3 Settle)
// ============================================================================

// ---- [6.1] Perturbation Primitives (DualRankBits, Log2Lut128, Row, Unigram, RowGradF, EdgeSlot12, Caches) ----
inline uint16_t pack_bf16(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7FFFFFFFu) == 0u) return 0u;
  if ((u & 0x7F800000u) == 0x7F800000u) return uint16_t((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
  u += 0x7FFFu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}

inline float unpack_bf16(uint16_t h) {
  const uint32_t u = uint32_t(h) << 16;
  float x;
  std::memcpy(&x, &u, 4);
  return x;
}

template <uint32_t PF, typename IntT, typename PfFn, typename BodyFn>
[[gnu::always_inline]] inline void for_prefetched(IntT n, PfFn&& pf, BodyFn&& body) {
  const IntT lim = std::min(n, static_cast<IntT>(PF));
  for (IntT i = 0; i < lim; ++i) pf(i);
  for (IntT i = 0; i < n; ++i) {
    if (i + static_cast<IntT>(PF) < n) pf(i + static_cast<IntT>(PF));
    body(i);
  }
}

struct DualRankBits {
  struct Word { uint64_t n3, p2; };
  struct Block {
    uint64_t b3, b2;
    uint16_t s3[8], s2[8];
  };

  BigVec<Word> words;
  BigVec<Block> rb;
  size_t count_n3() const { return rb.empty() ? 0 : size_t(rb.back().b3); }
  size_t count_p2() const { return rb.empty() ? 0 : size_t(rb.back().b2); }
  inline size_t word_pos_n3(size_t w) const { return size_t(rb[w >> 3].b3) + rb[w >> 3].s3[w & 7]; }
  inline size_t rank_n3(size_t i) const {
    const size_t w = i >> 6;
    const auto& b = rb[w >> 3];
    return size_t(b.b3) + b.s3[w & 7] + size_t(popcnt64(words[w].n3 & ((1ULL << (i & 63)) - 1ULL)));
  }

  inline size_t rank_p2(size_t i) const {
    const size_t w = i >> 6;
    const auto& b = rb[w >> 3];
    return size_t(b.b2) + b.s2[w & 7] + size_t(popcnt64(words[w].p2 & ((1ULL << (i & 63)) - 1ULL)));
  }

  inline size_t rank_leaf(size_t i) const {
    const size_t w = i >> 6;
    const auto& b = rb[w >> 3];
    const auto& wd = words[w];
    return i - (size_t(b.b3 + b.b2) + b.s3[w & 7] + b.s2[w & 7] + size_t(popcnt64((wd.n3 | wd.p2) & ((1ULL << (i & 63)) - 1ULL))));
  }

  inline void prefetch(size_t i) const {
    __builtin_prefetch(words.data() + (i >> 6), 0, 1);
    __builtin_prefetch(rb.data() + (i >> 9), 0, 1);
  }
};

struct Log2Lut128 {
  double inv_c[128], log2_c[128];
  Log2Lut128() {
    for (int i = 0; i < 128; ++i) {
      const double c = 1.0 + (double(i) + 0.5) * (1.0 / 128.0);
      inv_c[i] = 1.0 / c;
      log2_c[i] = std::log2(c);
    }
  }
};

inline const Log2Lut128& log2_lut128() { static const Log2Lut128 tbl; return tbl; }
static inline double fast_log2_pos(double x) {
  uint64_t u;
  std::memcpy(&u, &x, 8);
  const int64_t e = int64_t((u >> 52) & 0x7FFu) - 1023;
  const uint32_t idx = uint32_t((u >> 45) & 127u);
  const uint64_t um = (uint64_t(1023) << 52) | (u & 0x000FFFFFFFFFFFFFULL);
  double m;
  std::memcpy(&m, &um, 8);
  const auto& tbl = log2_lut128();
  const double r = m * tbl.inv_c[idx] - 1.0, r2 = r * r;
  constexpr double k1 = 1.44269504088896340736, k2 = -0.72134752044448170368, k3 = 0.48089834696298780245,
                   k4 = -0.36067376022224085184, k5 = 0.28853900817779268147;
  return double(e) + tbl.log2_c[idx] + r * ((k1 + r * k2) + r2 * ((k3 + r * k4) + r2 * k5));
}

static inline double fast_token_bits(double p) {
  if (p >= 1.0) return 0.0;
  if (p <= kProbFloor) return -std::log2(kProbFloor);
  return std::max(0.0, -fast_log2_pos(p));
}

static inline double fast_log1p_inline(double x) {
  if (std::abs(x) < 0.02) return x * (1.0 - x * (0.5 - x * (1.0 / 3.0 - x * (0.25 - x * (0.2 - x * (1.0 / 6.0))))));
  return fast_log2_pos(1.0 + x) * kLn2;
}

inline double safe_log1p(double x) {
  constexpr double xc = 0.95, one_m = 1.0 - xc, ln_one_m = -2.99573227355399099343;
  return x >= -xc ? fast_log1p_inline(x) : ln_one_m - fast_log1p_inline((-xc - x) / one_m);
}

inline double hessian_log_loss(double M1, double M2) {
  if (!std::isfinite(M1) || !std::isfinite(M2) || M1 == 0.0) return 0.0;
  if (M2 <= 1e-30) return -M1 * kInvLn2;
  const double x = M2 / M1;
  return std::abs(x) < 1e-4 ? (-M1 + 0.5 * M2) * kInvLn2 : -((M1 * M1) / M2) * safe_log1p(x) * kInvLn2;
}

inline double split_channel_log_loss(double u1, double u2, double R1_1, double R2_1, double R1_2, double R2_2, double R12) {
  const double M1 = u1 * R1_1 + u2 * R1_2, M2 = std::max(0.0, u1 * u1 * R2_1 + 2.0 * u1 * u2 * R12 + u2 * u2 * R2_2);
  if (u1 * u2 >= 0.0) return hessian_log_loss(M1, M2);
  const double L1 = hessian_log_loss(u1 * R1_1, u1 * u1 * R2_1), L2 = hessian_log_loss(u2 * R1_2, u2 * u2 * R2_2);
  if (R12 <= 1e-15 || R1_1 <= 1e-15 || R1_2 <= 1e-15) return L1 + L2;
  const double r1_c = std::min(1.0, R12 / R1_2), r2_c = std::min(1.0, R12 / R1_1);
  const double d1 = std::max(-0.9, u1 * r1_c), d2 = std::max(-0.9, u2 * r2_c), t = -(d1 * d2) / ((1.0 + d1) * (1.0 + d2));
  return L1 + L2 - (R12 / std::max(1e-15, r1_c * r2_c)) * safe_log1p(t) * kInvLn2;
}

inline double effective_a(double c, const D3& d) {
  if (c <= 0.0) return 0.0;
  if (c <= 1.0) return c * (1.0 - d[0]);
  if (c <= 2.0) return (1.0 - d[0]) + (c - 1.0) * ((2.0 - d[1]) - (1.0 - d[0]));
  if (c <= 3.0) return (2.0 - d[1]) + (c - 2.0) * ((3.0 - d[2]) - (2.0 - d[1]));
  return c - d[2];
}

inline double inv_effective_a(double a, const D3& d) {
  const double a1 = 1.0 - d[0], a2 = 2.0 - d[1], a3 = 3.0 - d[2];
  if (a <= 0.0) return 0.0;
  if (a <= a1) return std::min(1.0, a / std::max(1e-12, a1));
  if (a <= a2) return 1.0 + std::min(1.0, (a - a1) / std::max(1e-12, a2 - a1));
  if (a <= a3) return 2.0 + std::min(1.0, (a - a2) / std::max(1e-12, a3 - a2));
  return a + d[2];
}

inline uint32_t est_cap(uint32_t c1, uint32_t c2, uint64_t parent_cs) {
  if (!c1 || !c2) return 0;
  const uint64_t pop = std::max<uint64_t>({parent_cs, uint64_t(c1), uint64_t(c2)});
  return static_cast<uint32_t>((uint64_t(c1) * uint64_t(c2) + pop / 2) / pop);
}

[[gnu::always_inline]] inline uint32_t scale_ov(uint32_t raw_ov, uint32_t src_cs, uint32_t rw_cs) {
  return (src_cs == rw_cs) ? raw_ov : uint32_t((uint64_t(raw_ov) * uint64_t(src_cs) + (rw_cs >> 1)) / rw_cs);
}

[[gnu::always_inline]] inline uint32_t pos_u32(int32_t x) { return x > 0 ? uint32_t(x) : 0u; }
struct BridgeDelta {
  int64_t m1 = 0, m2 = 0, m3 = 0;
  inline bool shared() const { return (m1 | m2 | m3) != 0; }
  inline void add(uint64_t x, int32_t sgn) {
    if (x == 1) m1 += sgn;
    else if (x == 2) m2 += sgn;
    else if (x >= 3) m3 += sgn;
  }
};

struct Prediction { double p = 0.0, backoff = 1.0; };
struct Row {
  uint32_t total = 0, b[3] = {0, 0, 0};
  inline uint32_t degree() const { return b[0] + b[1] + b[2]; }
  inline void add(uint32_t c) { if (c) { total += c; ++b[c < 3u ? c - 1u : 2u]; } }
  inline void remove(uint32_t c) {
    if (!c) return;
    total = total > c ? total - c : 0u;
    uint32_t& bk = b[c < 3u ? c - 1u : 2u];
    if (bk) --bk;
  }

  [[gnu::always_inline]] inline void merge_replace(uint32_t rem1, uint32_t rem2, uint32_t add_v) {
    if (rem1) remove(rem1);
    if (rem2) remove(rem2);
    if (add_v) add(add_v);
    if (total < add_v) total = add_v;
  }

  [[gnu::always_inline]] inline void apply_bridge(uint32_t wdeg, const BridgeDelta& bd) {
    total += wdeg;
    b[0] = uint32_t(std::max<int64_t>(0, int64_t(b[0]) + int64_t(wdeg) - 2 * bd.m1 - bd.m2 - bd.m3));
    b[1] = uint32_t(std::max<int64_t>(0, int64_t(b[1]) + bd.m1 - bd.m2));
    b[2] = uint32_t(std::max<int64_t>(0, int64_t(b[2]) + bd.m2));
  }

  inline double returned(const D3& d) const { return d[0] * b[0] + d[1] * b[1] + d[2] * b[2]; }
  inline Affine layer(uint32_t c, const D3& d) const {
    return total ? eval_cont_layer(d, c, b[0], b[1], b[2], fast_inv_u32(total)) : Affine{};
  }

  inline void append_to(Affine& ch, uint32_t c, const D3& d) const {
    if (!total) return;
    const Affine l = layer(c, d);
    ch.append(l.direct, l.keep);
  }
};

struct BaseWordGradD { double R1 = 0.0, R2 = 0.0; };

struct Unigram {
  struct Counts {
    using Map = std::unordered_map<uint32_t, uint32_t>;
    Map docs, hist;
    uint64_t total = 0;
    void finish() { for (auto [d, n] : docs) { total += n; if (n) ++hist[n]; } }
    long double delta(const Counts& hits, int64_t k, double before, double after) const {
      if (!k && before == after) return 0.0L;
      auto sum = [](uint64_t size, long double prior, const Map& h, int64_t scale = 1) {
        long double bits = 0.0L;
        for (auto [n, freq] : h) {
          if (!freq || !n || !scale) continue;
          const uint64_t cnt = static_cast<uint64_t>(int64_t(n) * scale);
          bits += static_cast<long double>(freq) * static_cast<long double>(cnt) * std::log2(static_cast<long double>(size - cnt) + prior);
        }
        return bits;
      };
      const long double old = sum(total, before, hist);
      const uint64_t next = static_cast<uint64_t>(int64_t(total) + k * int64_t(hits.total));
      if (!k) return sum(next, after, hist) - old;
      if (this == &hits || !total) return sum(next, after, hits.hist, k + (this == &hits ? 1 : 0)) - old;
      Map upd = hist;
      for (auto [d, n] : hits.docs) {
        const auto it = docs.find(d);
        const uint32_t c = it == docs.end() ? 0u : it->second;
        if (c) --upd[c];
        const int64_t nc = int64_t(c) + k * int64_t(n);
        if (nc > 0) ++upd[uint32_t(nc)];
      }
      return sum(next, after, upd) - old;
    }
  };

  Counts lengths;
  std::unordered_map<Word, Counts> words;
  bool loo;
  template <typename IdxT> Unigram(const CompactModel<IdxT>& m, bool exclude) : loo(exclude) {
    if (!loo) return;
    for (size_t d = 0; d < m.n_docs; ++d) {
      const size_t beg = m.doc_starts[d] + 1, end = m.doc_starts[d + 1];
      lengths.docs[uint32_t(d)] = uint32_t(end - beg);
      for (size_t p = beg; p < end; ++p) ++words[m.corpus_at(p)].docs[uint32_t(d)];
    }
    lengths.finish();
    for (auto& kv : words) kv.second.finish();
  }

  template <typename IdxT> double gain(const CompactModel<IdxT>& m, const Rule& r, uint64_t occurrences) const {
    const int64_t extra = int64_t(r.to.len) - int64_t(r.from.len);
    Word v = m.V;
    std::unordered_map<Word, int64_t> change;
    for (Word w : r.from) --change[w];
    for (Word w : r.to) { ++change[w]; v = std::max(v, w + 1u); }
    if (!loo) {
      const long double hits = m.nonoverlapping_count(r, occurrences);
      auto delta = [hits](long double n, int64_t k, double before, double after) {
        const long double next = n + k * hits;
        return next * std::log2(next + after) - n * std::log2(n + before);
      };
      long double g = -delta(m.total_tokens, extra, kUnigramEps * m.V, kUnigramEps * v);
      for (auto [w, k] : change) if (k) g += delta(w < m.V ? m.root_occ[w] : 0, k, kUnigramEps, kUnigramEps);
      return double(g);
    }

    Counts multi_hits;
    const Counts* hits_ptr = nullptr;
    if (r.from.len == 1) {
      const auto it = words.find(r.from[0]);
      if (it == words.end() || !it->second.total) return 0.0;
      hits_ptr = &it->second;
    } else {
      const Counts* rarest = nullptr;
      for (Word w : r.from) {
        const auto it = words.find(w);
        if (it == words.end()) return 0.0;
        if (!rarest || it->second.docs.size() < rarest->docs.size()) rarest = &it->second;
      }
      auto noop = [](size_t, size_t, bool) {};
      std::vector<uint32_t> buf;
      for (auto [d, _] : rarest->docs) {
        const size_t beg = m.doc_starts[d] + 1, end = m.doc_starts[d + 1];
        if (end - beg < r.from.len) continue;
        if (const size_t h = r.scan_slice(m.doc_view(beg, end, buf), end - beg, noop)) multi_hits.docs[d] = uint32_t(h);
      }
      multi_hits.finish();
      if (!multi_hits.total) return 0.0;
      hits_ptr = &multi_hits;
    }
    long double g = -lengths.delta(*hits_ptr, extra, kUnigramEps * m.V, kUnigramEps * v);
    const Counts empty;
    for (auto [w, k] : change) if (k) {
      const auto it = words.find(w);
      g += (it == words.end() ? empty : it->second).delta(*hits_ptr, k, kUnigramEps, kUnigramEps);
    }
    return double(g);
  }
};

struct BaseZeroAcc {
  uint32_t doc = kNone32, cnt = 0, lo_cnt = 0;
  double alpha_sum = 0.0, lo_alpha_sum = 0.0;
};

struct RowGradF {
  float R1_a = 0.0f, R1_g = 0.0f, R2_a = 0.0f, R2_g = 0.0f, R11_ag = 0.0f, G1_T = 0.0f, G1_g = 0.0f;
  inline void add(const RowGradF& o) {
    R1_a += o.R1_a;
    R1_g += o.R1_g;
    R2_a += o.R2_a;
    R2_g += o.R2_g;
    R11_ag += o.R11_ag;
    G1_T += o.G1_T;
    G1_g += o.G1_g;
  }
};
static_assert(sizeof(RowGradF) == 28);

struct EdgeSlot12 {
  uint32_t raw_a = 0;
  float val_b = 0.0f;
  uint32_t raw_r2 = 0;
  static constexpr uint32_t kZeroBit = 0x80000000u, kCntMask = 0x7FFFFFFFu;
  inline bool empty() const { return raw_a == 0u && val_b == 0.0f; }
  inline bool is_zero() const { return (raw_a & kZeroBit) != 0u; }
  inline float r1_a() const {
    if (is_zero()) return 0.0f;
    float f;
    std::memcpy(&f, &raw_a, 4);
    return f;
  }

  inline float r2_a() const {
    if (is_zero()) return 0.0f;
    float f;
    std::memcpy(&f, &raw_r2, 4);
    return f;
  }

  inline float r1_alpha() const { return is_zero() ? 0.0f : val_b; }
  inline uint32_t zero_cnt() const { return is_zero() ? (raw_a & kCntMask) : 0u; }
  inline uint32_t zero_doc() const { return is_zero() ? raw_r2 : kShared32; }
  inline float zero_alpha_sum() const { return is_zero() ? val_b : 0.0f; }
  static inline EdgeSlot12 make_shared(float ra, float r2a, float ralpha) {
    EdgeSlot12 s{};
    if (!(ra >= 0.0f)) ra = 0.0f;
    std::memcpy(&s.raw_a, &ra, 4);
    s.raw_a &= ~kZeroBit;
    s.val_b = ralpha;
    std::memcpy(&s.raw_r2, &r2a, 4);
    return s;
  }

  static inline EdgeSlot12 make_zero(uint32_t doc, uint32_t cnt, float alpha) {
    EdgeSlot12 s{};
    s.raw_a = kZeroBit | std::min(cnt, kCntMask);
    s.val_b = alpha;
    s.raw_r2 = doc;
    return s;
  }

  inline void add(const EdgeSlot12& o) {
    if (o.empty()) return;
    if (empty()) { *this = o; return; }
    const bool z1 = is_zero(), z2 = o.is_zero();
    if (!z1 && !z2) {
      float ra = r1_a() + o.r1_a();
      std::memcpy(&raw_a, &ra, 4);
      raw_a &= ~kZeroBit;
      val_b += o.val_b;
      float r2 = r2_a() + o.r2_a();
      std::memcpy(&raw_r2, &r2, 4);
    } else if (z1 && z2) {
      const uint32_t d1 = raw_r2, d2 = o.raw_r2;
      const uint64_t cs = uint64_t(raw_a & kCntMask) + uint64_t(o.raw_a & kCntMask);
      raw_a = kZeroBit | uint32_t(std::min<uint64_t>(kCntMask, cs));
      val_b += o.val_b;
      raw_r2 = (d1 == d2) ? d1 : kShared32;
    } else if (z1) { *this = o; }
  }
};
static_assert(sizeof(EdgeSlot12) == 12);

// Group updates even on one thread: a long run of float additions can lose small contributions.
template <typename ValT, bool UseDualRank = false, size_t Slots = 8192, size_t Batch = 256, typename KeyT = uint32_t> struct FastWriteCache {
  static constexpr KeyT kEmpty = std::numeric_limits<KeyT>::max();
  static constexpr uint32_t kShift = 32u - ((Slots == 4096) ? 12u : (Slots == 16384 ? 14u : 13u));
  struct Entry {
    KeyT key;
    ValT val;
  };

  std::vector<Entry> tab;
  Entry ev_buf[Batch];
  uint32_t ev_cnt = 0;
  explicit FastWriteCache(bool alloc_now = true) { if (alloc_now) tab.assign(Slots, Entry{kEmpty, ValT{}}); }
  template <typename RankFn> void drain_with(ZeroBuf<ValT>& global, std::vector<TTASLock>& locks, RankFn&& map_idx) {
    const uint32_t n = ev_cnt;
    if (!n) return;
    constexpr uint32_t PF = 12u;
    if constexpr (UseDualRank)
      for_prefetched<PF>(n, [&](uint32_t i) __attribute__((always_inline)) { map_idx.prefetch(ev_buf[i].key); },
                            [&](uint32_t i) __attribute__((always_inline)) { ev_buf[i].key = map_idx(ev_buf[i].key); });
    const size_t lmask = locks.size() - 1;
    ValT* gp = global.data();
    TTASLock* lp = locks.data();
    for_prefetched<PF>(n,
      [&](uint32_t i) __attribute__((always_inline)) { const size_t k = size_t(ev_buf[i].key); __builtin_prefetch(gp + k, 1, 0); __builtin_prefetch(lp + (k & lmask), 1, 0); },
      [&](uint32_t i) __attribute__((always_inline)) { const size_t k = size_t(ev_buf[i].key); auto& lk = lp[k & lmask]; lk.lock(); gp[k].add(ev_buf[i].val); lk.unlock(); });
    ev_cnt = 0;
  }

  template <typename RankFn> inline void add_with(KeyT key, const ValT& v, ZeroBuf<ValT>& g, std::vector<TTASLock>& l, RankFn&& map_idx) {
    auto& e = tab[flat_hash32(key) >> kShift];
    if (e.key == key) { e.val.add(v); return; }
    if (e.key != kEmpty) { ev_buf[ev_cnt++] = e; if (ev_cnt == Batch) drain_with(g, l, map_idx); }
    e = {key, v};
  }

  template <typename RankFn> void flush_with(ZeroBuf<ValT>& g, std::vector<TTASLock>& l, RankFn&& map_idx) {
    for (auto& e : tab) if (e.key != kEmpty) {
      ev_buf[ev_cnt++] = e;
      e.key = kEmpty;
      if (ev_cnt == Batch) drain_with(g, l, map_idx);
    }
    drain_with(g, l, map_idx);
  }

  struct IdMap {
    inline KeyT operator()(KeyT k) const { return k; } inline void prefetch(KeyT) const {}
  };

  struct DualMap {
    const DualRankBits& rb;
    inline KeyT operator()(KeyT k) const { return static_cast<KeyT>(rb.rank_n3(size_t(k))); }
    inline void prefetch(KeyT k) const { rb.prefetch(size_t(k)); }
  };

  inline void add(KeyT key, const ValT& v, ZeroBuf<ValT>& g, std::vector<TTASLock>& l) {
    add_with(key, v, g, l, IdMap{});
  }

  void flush(ZeroBuf<ValT>& g, std::vector<TTASLock>& l) { flush_with(g, l, IdMap{}); }
  inline void add(KeyT key, const ValT& v, const DualRankBits& rb, ZeroBuf<ValT>& g, std::vector<TTASLock>& l) {
    add_with(key, v, g, l, DualMap{rb});
  }

  void flush(const DualRankBits& rb, ZeroBuf<ValT>& g, std::vector<TTASLock>& l) { flush_with(g, l, DualMap{rb}); }
};

template <typename IdxT> [[gnu::always_inline]] inline uint32_t flat_cstar_of(const CompactModel<IdxT>& m, size_t v) {
  return m.node_cstar(v);
}

template <typename IdxT, size_t Slots = 32768> struct FastTransCache {
  static constexpr size_t kMask = Slots - 1;
  struct Entry {
    IdxT v = 0, dst = 0;
    uint32_t w = UINT32_MAX, lc = 0;
  };

  std::vector<Entry> tab;
  FastTransCache() : tab(Slots) {}
  [[gnu::always_inline]] static inline uint32_t pack_lc(const CompactModel<IdxT>& m, IdxT d) {
    if (!d || size_t(d) >= m.n_states) return 0u;
    if constexpr (CompactModel<IdxT>::kIsFlat24) {
      if (size_t(d) >= m.n_hot) {
        const auto cn = m.cold_nodes[size_t(d) - m.n_hot];
        return (CompactModel<IdxT>::cold_len(cn) << 16) | CompactModel<IdxT>::cold_cstar(cn);
      }
    }
    const uint32_t ln = uint32_t(m.flat_len(size_t(d))), cs = flat_cstar_of(m, size_t(d));
    return (ln < 65535u && cs < 65535u) ? ((ln << 16) | cs) : 0u;
  }

  inline IdxT lookup(const CompactModel<IdxT>& m, IdxT v, uint32_t w, uint32_t& out_lc, bool need_lc = false) {
    if (!v) { out_lc = 0u; return m.root_trans[w]; }
    auto& e = tab[((uint64_t(v) * 2654435761ULL) ^ (uint64_t(w) * 2246822519ULL)) & kMask];
    if (e.v == v && e.w == w) {
      if (need_lc && !e.lc) e.lc = pack_lc(m, e.dst);
      out_lc = e.lc;
      return e.dst;
    }
    const IdxT d_out = m.trans_flat(v, w);
    const uint32_t lc = need_lc ? pack_lc(m, d_out) : 0u;
    e = {v, d_out, w, lc};
    out_lc = lc;
    return d_out;
  }
};

template <typename IdxT, bool Ext = false> struct PerturbTurboEngine {
  using CM = CompactModel<IdxT>;
  using LinkT = std::make_signed_t<IdxT>;
  using Cursor = typename CM::Cursor;
  using Hit = typename CM::Hit;
  using FoldTotals = typename CM::FoldTotals;
  using ClassFold = typename CM::ClassFold;
  static constexpr uint32_t kDeleteHorizon = 6;
  static constexpr size_t kBlockShift = 8;
  static constexpr size_t kLocks = 8192;
  static constexpr uint32_t kMaxB = 32;
  static constexpr uint32_t kMaxRightDepth = 16;

  // ---- [6.2] Class-Aware Modulators & Bottom/Higher Perturbation Helpers ----
  struct EmptyField {};
  struct ClsCellSlot {
    float R1 = 0.0f, R2 = 0.0f;
    uint32_t hits = 0;
    inline void add(const ClsCellSlot& o) { R1 += o.R1; R2 += o.R2; hits += o.hits; }
  };

  struct ClsGrpGrad {
    double gZ = 0.0, gU = 0.0, hZZ = 0.0, hUU = 0.0, hZU = 0.0;
    inline void add_pt(double z, double u) {
      gZ += z;
      gU += u;
      hZZ += z * z;
      hUU += u * u;
      hZU += z * u;
    }
    inline void merge(const ClsGrpGrad& o) {
      gZ += o.gZ;
      gU += o.gU;
      hZZ += o.hZZ;
      hUU += o.hUU;
      hZU += o.hZU;
    }
  };

  struct ClsRootDeriv {
    double lam = 0.0, inv_M = 0.0, dlam_dZ = 0.0, dlam_dU = 0.0;
    uint32_t Z = 0, U = 0;
    bool act = false;
  };

  struct ClsLayerMod {
    double omega = 1.0, Q_cls = 0.0, E_tau = 1.0;
    bool active = false;
  };

  struct ClsBottomEval {
    double base_cls = 0.0, lam_c = 0.0, lam_f = 0.0;
    double dp_dZ_c = 0.0, dp_dU_c = 0.0, contrib_c = 0.0;
    double dp_dZ_f = 0.0, dp_dU_f = 0.0, contrib_f = 0.0;
    uint32_t gc = 0, gf = 0, c0c = 0, c0f = 0;
    bool act_c = false, act_f = false;
  };

  struct ClsTailRec {
    Affine word_lay{};
    IdxT v = 0;
    uint64_t edge = UINT64_MAX;
    uint32_t prev1_tok = UINT32_MAX;
    uint8_t live = 0, has_cont = 0;
  };

  struct ClsFrameRec {
    double omega = 1.0, Q_cls = 0.0, E_tau = 1.0;
    uint8_t active = 0;
  };

  struct CandClsHot { int32_t dZ_last_c = 0, dZ_last_f = 0; };
  struct CandClsAux { float loc_gZ_c = 0.0f, loc_gU_c = 0.0f, loc_hZZ_c = 0.0f, loc_hUU_c = 0.0f, loc_hZU_c = 0.0f;
                      float loc_gZ_f = 0.0f, loc_gU_f = 0.0f, loc_hZZ_f = 0.0f, loc_hUU_f = 0.0f, loc_hZU_f = 0.0f;
                      };

  const CM& m;
  const size_t n_states, n_hot, E_out;
  const bool fast_p28;
  const uint8_t edge_stride;
  const uint8_t* const e6_ptr;
  const FlatNode<IdxT>* const fn_ptr;
  const ColdNode12* const cn_ptr;
  uint64_t active_vocab_cnt = 0;
  const bool use_cls;
  struct ClsState {
    cls_mle::Cfg ccfg{};
    uint32_t cls_Gc = 0, cls_Gf = 0;
    bool cls_has_fine = false;
    std::array<uint32_t, 64> cls_size_c{};
    std::vector<uint32_t> cls_size_f;
    std::array<ClsRootDeriv, 64> base_rc_c{};
    std::vector<ClsRootDeriv> base_rc_f;
  };

  std::conditional_t<Ext, ClsState, EmptyField> cs_{};
  static inline ClsRootDeriv make_root_deriv(const cls_mle::Regime& r, uint32_t Z, uint32_t U) {
    if (Z <= U) return {0.0, 0.0, 0.0, 0.0, Z, U, false};
    const double E = double(Z - U), Ud = double(U), Ub = std::pow(Ud, r.beta);
    const double D = (1.0 + r.rho) * E + r.alpha + r.kappa * Ub;
    const double lam = E / D, inv_M = 1.0 / (double(Z) - r.d * Ud);
    const double dlam_dZ = (r.alpha + r.kappa * Ub) / (D * D);
    const double dlam_dU = -dlam_dZ - (lam * r.kappa * r.beta * (U > 0u ? (Ub / Ud) : 0.0)) / D;
    return {lam, inv_M, dlam_dZ, dlam_dU, Z, U, true};
  }

  explicit PerturbTurboEngine(const CM& model, bool enable_cls = false)
      : m(model), n_states(model.n_states), n_hot(model.n_hot), E_out(model.edges.size()), fast_p28(model.edges.mode == EdgeMode::Pack20_28),
        edge_stride(edge_byte_width(model.edges.mode)), e6_ptr(model.edges.mode != EdgeMode::Raw8 ? model.edges.e6.data() : nullptr),
        fn_ptr(model.flat_nodes.data()), cn_ptr(model.cold_nodes.data()), use_cls(Ext && enable_cls && model.classes.enabled) {
    uint64_t av = 0;
    for (uint32_t w = 0; w < m.V; ++w) av += (m.root_trans[w] != 0);
    active_vocab_cnt = av;
    if constexpr (Ext) {
      if (use_cls) {
        cs_.ccfg = cls_mle::decode_cfg(m.cls_params, m.classes.has_fine);
        cs_.cls_Gc = m.classes.groups_c;
        cs_.cls_Gf = m.classes.groups_f;
        cs_.cls_has_fine = m.classes.has_fine;
        cs_.cls_size_c.fill(0u);
        if (cs_.cls_has_fine) cs_.cls_size_f.assign(cs_.cls_Gf, 0u);
        for (uint32_t w = 0; w < m.V; ++w) if (m.root_trans[w]) {
          const uint8_t lab = m.classes.labels[w];
          ++cs_.cls_size_c[uint32_t(lab >> m.classes.coarse_shift)];
          if (cs_.cls_has_fine) ++cs_.cls_size_f[uint32_t(m.classes.fine_map[lab])];
        }
        for (uint32_t g = 0; g < cs_.cls_Gc; ++g)
          cs_.base_rc_c[g] = make_root_deriv(cs_.ccfg.reg[0], uint32_t(m.classes.roots_c[g].total), uint32_t(m.classes.roots_c[g].support));
        if (cs_.cls_has_fine) {
          cs_.base_rc_f.resize(cs_.cls_Gf);
          for (uint32_t g = 0; g < cs_.cls_Gf; ++g)
            cs_.base_rc_f[g] = make_root_deriv(cs_.ccfg.reg[3], uint32_t(m.classes.roots_f[g].total), uint32_t(m.classes.roots_f[g].support));
        }
      }
    }
  }

  struct DocClsCache {
    std::array<ClsRootDeriv, 64> rc_c{};
    std::array<uint32_t, 64> st_c{};
    std::array<ClsRootDeriv, 256> rc_f{};
    std::array<uint32_t, 256> st_f{};
    uint32_t cur = 0;
    inline void next_doc() { if (++cur == 0u) { st_c.fill(0u); st_f.fill(0u); cur = 1u; } }
    inline const ClsRootDeriv& get_c(const PerturbTurboEngine& eng, const ClassFold& cf, uint32_t g) {
      if (st_c[g] != cur) {
        const uint32_t Z = uint32_t(cf.roots_c[g].total), U = uint32_t(cf.roots_c[g].support);
        rc_c[g] = (Z == eng.cs_.base_rc_c[g].Z && U == eng.cs_.base_rc_c[g].U) ? eng.cs_.base_rc_c[g] : make_root_deriv(eng.cs_.ccfg.reg[0], Z, U);
        st_c[g] = cur;
      }
      return rc_c[g];
    }
    inline const ClsRootDeriv& get_f(const PerturbTurboEngine& eng, const ClassFold& cf, uint32_t g) {
      if (st_f[g] != cur) {
        const uint32_t Z = uint32_t(cf.roots_f[g].total), U = uint32_t(cf.roots_f[g].support);
        rc_f[g] = (Z == eng.cs_.base_rc_f[g].Z && U == eng.cs_.base_rc_f[g].U) ? eng.cs_.base_rc_f[g] : make_root_deriv(eng.cs_.ccfg.reg[3], Z, U);
        st_f[g] = cur;
      }
      return rc_f[g];
    }
  };

  [[gnu::always_inline]] inline uint32_t cls_gc(uint32_t tok) const {
    return uint32_t(m.classes.labels[tok] >> m.classes.coarse_shift);
  }

  [[gnu::always_inline]] inline uint32_t cls_gf(uint32_t tok) const {
    return uint32_t(m.classes.fine_map[m.classes.labels[tok]]);
  }

  [[gnu::always_inline]] static inline Affine apply_cls_mod(Affine lay, const ClsLayerMod& cm) {
    if (!cm.active || lay.keep >= 1.0 - 1e-15) return lay;
    const double gam = lay.keep, one_m_g = 1.0 - gam;
    const double dmix = cm.omega * (lay.direct / one_m_g) + cm.Q_cls;
    if (cm.E_tau == 1.0) return {one_m_g * dmix, gam};
    const double dg = gam + one_m_g * cm.E_tau;
    return {((one_m_g * cm.E_tau) / dg) * dmix, gam / dg};
  }

  static inline double apply_bottom_delta(double p_in, const cls_mle::Regime& r, uint32_t Z, uint32_t U, uint32_t c,
                                          int32_t dc, int32_t dZ_extra, int32_t dU_extra) {
    const int64_t cn = std::max<int64_t>(0, int64_t(c) + dc);
    const int64_t dZ_c = cn - int64_t(c), dU_c = (cn > 0 ? 1 : 0) - (c > 0 ? 1 : 0);
    int64_t Zn = std::max<int64_t>(0, int64_t(Z) + dZ_c + dZ_extra);
    int64_t Un = std::max<int64_t>(0, int64_t(U) + dU_c + dU_extra);
    if (Un > Zn) Un = Zn;
    const uint32_t cf = uint32_t(std::min<int64_t>(cn, Zn));
    double p = p_in;
    cls_mle::apply_bottom<false>(p, nullptr, r, uint64_t(Zn), uint64_t(Un), cf);
    return p;
  }

  template <bool LOO> inline void cls_root_c_get([[maybe_unused]] const ClassFold* cf, uint32_t gc, uint32_t tok, uint32_t& Z, uint32_t& U, uint32_t& c) const {
    if constexpr (LOO) cf->root_c(m, gc, tok, Z, U, c);
    else {
      Z = uint32_t(m.classes.roots_c[gc].total);
      U = uint32_t(m.classes.roots_c[gc].support);
      c = m.classes.bottom_c[size_t(gc) * m.V + tok];
    }
  }

  template <bool LOO> inline void cls_root_f_get([[maybe_unused]] const ClassFold* cf, uint32_t gf, uint32_t tok, uint32_t& Z, uint32_t& U, uint32_t& c) const {
    if constexpr (LOO) cf->root_f(m, gf, tok, Z, U, c);
    else {
      Z = uint32_t(m.classes.roots_f[gf].total);
      U = uint32_t(m.classes.roots_f[gf].support);
      c = m.classes.bottom_f[size_t(gf) * m.V + tok];
    }
  }

  template <bool LOO> inline ClsBottomEval eval_cls_bottom_t(double q0, [[maybe_unused]] uint32_t prev_w, [[maybe_unused]] uint32_t w,
                                                             [[maybe_unused]] const ClassFold* cf, [[maybe_unused]] DocClsCache* dcc) const {
    ClsBottomEval ev{};
    ev.base_cls = q0;
    if constexpr (!Ext) return ev;
    else {
      if (prev_w >= m.V || w >= m.V) return ev;
      const uint8_t lab = m.classes.labels[prev_w];
      const uint32_t gc = uint32_t(lab >> m.classes.coarse_shift);
      ev.gc = gc;
      double p = q0;
      const ClsRootDeriv& rc = LOO ? dcc->get_c(*this, *cf, gc) : cs_.base_rc_c[gc];
      if (rc.act) {
        const size_t key = size_t(gc) * m.V + w;
        const uint32_t c0 = m.classes.bottom_c[key], sub = (LOO && cf->dropped_c.cnt) ? cf->dropped_c.get(uint32_t(key)) : 0u;
        const uint32_t c = c0 > sub ? c0 - sub : 0u;
        ev.c0c = c;
        ev.act_c = true;
        ev.lam_c = rc.lam;
        const double Q = (c > 0u) ? (std::max(double(c) - cs_.ccfg.reg[0].d, 0.0) * rc.inv_M) : 0.0;
        const double lamQ = rc.lam * Q;
        ev.dp_dZ_c = (Q - p) * rc.dlam_dZ - lamQ * rc.inv_M;
        ev.dp_dU_c = (Q - p) * rc.dlam_dU + cs_.ccfg.reg[0].d * lamQ * rc.inv_M;
        ev.contrib_c = lamQ;
        p = (1.0 - rc.lam) * p + lamQ;
      }
      if (cs_.cls_has_fine) {
        const uint32_t gf = uint32_t(m.classes.fine_map[lab]);
        ev.gf = gf;
        const ClsRootDeriv& rf = LOO ? dcc->get_f(*this, *cf, gf) : cs_.base_rc_f[gf];
        if (rf.act) {
          const size_t key = size_t(gf) * m.V + w;
          const uint32_t c0 = m.classes.bottom_f[key], sub = (LOO && cf->dropped_f.cnt) ? cf->dropped_f.get(uint32_t(key)) : 0u;
          const uint32_t c = c0 > sub ? c0 - sub : 0u;
          ev.c0f = c;
          ev.act_f = true;
          ev.lam_f = rf.lam;
          const double Q = (c > 0u) ? (std::max(double(c) - cs_.ccfg.reg[3].d, 0.0) * rf.inv_M) : 0.0;
          const double lamQ = rf.lam * Q;
          ev.dp_dZ_f = (Q - p) * rf.dlam_dZ - lamQ * rf.inv_M;
          ev.dp_dU_f = (Q - p) * rf.dlam_dU + cs_.ccfg.reg[3].d * lamQ * rf.inv_M;
          ev.contrib_f = lamQ;
          p = (1.0 - rf.lam) * p + lamQ;
        }
      }
      ev.base_cls = p;
      return ev;
    }
  }

  template <bool LOO> inline double eval_cls_bottom_j0(double q0, [[maybe_unused]] uint32_t eff_prev, [[maybe_unused]] uint32_t w, [[maybe_unused]] uint32_t a0,
                                                       [[maybe_unused]] bool xw_alive, [[maybe_unused]] bool xa0_alive, [[maybe_unused]] uint32_t exact_ov_a0,
                                                       [[maybe_unused]] uint32_t rw_cs, [[maybe_unused]] bool w_in_b, [[maybe_unused]] const ClassFold* cf) const {
    if constexpr (!Ext) return q0;
    else {
      if (eff_prev >= m.V) return q0;
      const uint8_t lab = m.classes.labels[eff_prev];
      const uint32_t gc = uint32_t(lab >> m.classes.coarse_shift);
      uint32_t Zc = 0, Uc = 0, ca0c = 0, Ztmp = 0, Utmp = 0, cwc = 0;
      cls_root_c_get<LOO>(cf, gc, a0, Zc, Uc, ca0c);
      cls_root_c_get<LOO>(cf, gc, w, Ztmp, Utmp, cwc);
      auto redir_step = [&](double pin, const cls_mle::Regime& r, uint32_t Z, uint32_t U, uint32_t ca0, uint32_t cw, uint32_t csz) -> double {
        if (a0 == w || !cw) return apply_bottom_delta(pin, r, Z, U, ca0, 0, 0, 0);
        uint32_t ov = (!w_in_b && rw_cs > 0u) ? scale_ov(exact_ov_a0, cw, rw_cs) : est_cap(cw, ca0, std::max<uint32_t>(csz, 1u));
        if (xw_alive && xa0_alive && ov < 1u) ov = 1u;
        if (xw_alive && !xa0_alive && ov >= cw) ov = cw - 1u;
        ov = std::min({ov, cw, ca0});
        const uint32_t add = cw - ov;
        return apply_bottom_delta(pin, r, Z, U, ca0, int32_t(add), -int32_t(cw), -1);
      };
      double p = redir_step(q0, cs_.ccfg.reg[0], Zc, Uc, ca0c, cwc, cs_.cls_size_c[gc]);
      if (cs_.cls_has_fine) {
        const uint32_t gf = uint32_t(m.classes.fine_map[lab]);
        uint32_t Zf = 0, Uf = 0, ca0f = 0, cwf = 0;
        cls_root_f_get<LOO>(cf, gf, a0, Zf, Uf, ca0f);
        cls_root_f_get<LOO>(cf, gf, w, Ztmp, Utmp, cwf);
        p = redir_step(p, cs_.ccfg.reg[3], Zf, Uf, ca0f, cwf, cs_.cls_size_f[gf]);
      }
      return p;
    }
  }

  template <bool LOO> inline double eval_cls_bottom_jpos(double q0, [[maybe_unused]] uint32_t prev_tok, [[maybe_unused]] uint32_t target_tok,
                                                         [[maybe_unused]] bool add_vote, [[maybe_unused]] const ClassFold* cf) const {
    if constexpr (!Ext) return q0;
    else {
      if (prev_tok >= m.V) return q0;
      const uint8_t lab = m.classes.labels[prev_tok];
      const uint32_t gc = uint32_t(lab >> m.classes.coarse_shift);
      uint32_t Zc = 0, Uc = 0, cc = 0;
      cls_root_c_get<LOO>(cf, gc, target_tok, Zc, Uc, cc);
      double p = apply_bottom_delta(q0, cs_.ccfg.reg[0], Zc, Uc, cc, add_vote ? 1 : 0, 0, 0);
      if (cs_.cls_has_fine) {
        const uint32_t gf = uint32_t(m.classes.fine_map[lab]);
        uint32_t Zf = 0, Uf = 0, cfv = 0;
        cls_root_f_get<LOO>(cf, gf, target_tok, Zf, Uf, cfv);
        p = apply_bottom_delta(p, cs_.ccfg.reg[3], Zf, Uf, cfv, add_vote ? 1 : 0, 0, 0);
      }
      return p;
    }
  }

  template <bool LOO> inline double eval_cls_bottom_t0(double q0, [[maybe_unused]] uint32_t a_last, [[maybe_unused]] uint32_t w, [[maybe_unused]] uint32_t y,
                                                       [[maybe_unused]] bool alive, [[maybe_unused]] bool wy_alive, [[maybe_unused]] bool ay_alive,
                                                       [[maybe_unused]] const CandClsHot& cch, [[maybe_unused]] const ClassFold* cf) const {
    if constexpr (!Ext) return q0;
    else {
      if (a_last >= m.V || w >= m.V || y >= m.V) return q0;
      const uint8_t lab_a = m.classes.labels[a_last], lab_w = m.classes.labels[w];
      const uint32_t gca = uint32_t(lab_a >> m.classes.coarse_shift), gcw = uint32_t(lab_w >> m.classes.coarse_shift);
      uint32_t Zc = 0, Uc = 0, cc = 0;
      cls_root_c_get<LOO>(cf, gca, y, Zc, Uc, cc);
      const bool chg = alive && (a_last != w);
      const int32_t dc_c = !chg ? 0 : (gca == gcw ? ((wy_alive && ay_alive) ? -1 : 0) : ((wy_alive && !ay_alive) ? 1 : 0));
      const int32_t dZ_c_ex = chg ? (cch.dZ_last_c - dc_c) : 0;
      double p = apply_bottom_delta(q0, cs_.ccfg.reg[0], Zc, Uc, cc, dc_c, dZ_c_ex, 0);
      if (cs_.cls_has_fine) {
        const uint32_t gfa = uint32_t(m.classes.fine_map[lab_a]), gfw = uint32_t(m.classes.fine_map[lab_w]);
        uint32_t Zf = 0, Uf = 0, cfv = 0;
        cls_root_f_get<LOO>(cf, gfa, y, Zf, Uf, cfv);
        const int32_t dc_f = !chg ? 0 : (gfa == gfw ? ((wy_alive && ay_alive) ? -1 : 0) : ((wy_alive && !ay_alive) ? 1 : 0));
        const int32_t dZ_f_ex = chg ? (cch.dZ_last_f - dc_f) : 0;
        p = apply_bottom_delta(p, cs_.ccfg.reg[3], Zf, Uf, cfv, dc_f, dZ_f_ex, 0);
      }
      return p;
    }
  }

  template <bool LOO> inline ClsLayerMod query_cls_layer_fold([[maybe_unused]] IdxT v, [[maybe_unused]] uint32_t k, [[maybe_unused]] uint32_t x_pre,
                                                              [[maybe_unused]] uint32_t prev1_tok, [[maybe_unused]] uint32_t target_tok,
                                                              [[maybe_unused]] uint64_t edge, [[maybe_unused]] bool live,
                                                              [[maybe_unused]] const ClassFold* cf, [[maybe_unused]] uint64_t* out_edge = nullptr) const {
    if constexpr (!Ext) return {};
    else {
      if (x_pre >= m.V) return {};
      const auto& cl = m.classes;
      const uint8_t lab = cl.labels[x_pre];
      const uint32_t gc = uint32_t(lab >> cl.coarse_shift);
      IdxT cid = IdxT(-1);
      if (k == 1u && prev1_tok < m.V) cid = cl.lv64.root_id[prev1_tok];
      else if (cl.lv64.active.contains(size_t(v))) cid = IdxT(cl.lv64.active.rank(size_t(v)));
      const bool has_c = (cid != IdxT(-1)) && ((cl.lv64.states[size_t(cid)].mask & (1ULL << gc)) != 0ULL);
      IdxT fid = IdxT(-1);
      uint32_t gf = 0;
      bool has_f = false;
      if (cs_.cls_has_fine) {
        gf = uint32_t(cl.fine_map[lab]);
        if (k == 1u && prev1_tok < m.V) fid = cl.lv256.root_id[prev1_tok];
        else if (cl.lv256.active.contains(size_t(v))) fid = IdxT(cl.lv256.active.rank(size_t(v)));
        has_f = (fid != IdxT(-1)) && cl.lv256.mask_has(cl.lv256.states[size_t(fid)], gf);
      }
      if (!has_c && !has_f) return {};
      if (live && edge == UINT64_MAX && target_tok < m.V) {
        edge = (k == 1u && prev1_tok < m.V) ? m.ea_slot_r1(prev1_tok, v, target_tok) : m.edge_slot_out_flat(v, target_tok);
        if (out_edge) *out_edge = edge;
      }
      const bool e_ok = live && edge != UINT64_MAX && !(edge & CM::kInlineSlotFlag);
      double omega = 1.0, Q_cls = 0.0, E_tau = 1.0;
      bool any_act = false;
      if (has_c) {
        const size_t ridx = cl.lv64.row_idx(cl.lv64.states[size_t(cid)], gc);
        const uint32_t lid = (LOO && cf && cf->row_ids_c.cnt) ? cf->row_ids_c.get(uint64_t(v) * 64ULL + gc) : 0u;
        if (!lid) {
          const auto& rc = cl.lv64.rcache[ridx];
          if (rc.lam > 0.0) {
            const uint32_t cc = e_ok ? cl.lv64.count(size_t(cid), gc, edge) : 0u;
            const double lq = (cc > 0u) ? (std::max(double(cc) - rc.disc, 0.0) * rc.lam_inv_m) : 0.0;
            omega *= (1.0 - rc.lam);
            Q_cls = lq;
            E_tau *= rc.exp_tg_lam;
            any_act = true;
          }
        } else {
          uint32_t Zc = uint32_t(cl.lv64.rows[ridx].total), Uc = uint32_t(cl.lv64.rows[ridx].support);
          uint32_t cc = e_ok ? cl.lv64.count(size_t(cid), gc, edge) : 0u;
          const auto& ls = cf->losses_c[lid - 1u];
          Zc = Zc > ls.total ? Zc - ls.total : 0u;
          Uc = Uc > ls.vanished ? Uc - ls.vanished : 0u;
          if (e_ok && cc) {
            const uint32_t sub = cf->cells_c.get(edge * 64ULL + gc);
            cc = cc > sub ? cc - sub : 0u;
          }
          if (Zc > Uc) {
            const auto& reg = cs_.ccfg.reg[k == 1u ? 1 : 2];
            const double lam = cls_mle::row_lambda(reg, Zc, Uc);
            const double Qc = (cc > 0u) ? (std::max(double(cc) - reg.d, 0.0) / (double(Zc) - reg.d * double(Uc))) : 0.0;
            omega *= (1.0 - lam);
            Q_cls = lam * Qc;
            if (reg.tau != 0.0) E_tau *= std::exp(reg.tau * lam);
            any_act = true;
          }
        }
      }
      if (has_f) {
        const size_t ridx = cl.lv256.row_idx(cl.lv256.states[size_t(fid)], gf);
        const uint32_t lid = (LOO && cf && cf->row_ids_f.cnt) ? cf->row_ids_f.get(uint64_t(v) * 256ULL + gf) : 0u;
        if (!lid) {
          const auto& rf = cl.lv256.rcache[ridx];
          if (rf.lam > 0.0) {
            const uint32_t cfv = e_ok ? cl.lv256.count(size_t(fid), gf, edge) : 0u;
            const double lq = (cfv > 0u) ? (std::max(double(cfv) - rf.disc, 0.0) * rf.lam_inv_m) : 0.0;
            omega *= (1.0 - rf.lam);
            Q_cls = (1.0 - rf.lam) * Q_cls + lq;
            E_tau *= rf.exp_tg_lam;
            any_act = true;
          }
        } else {
          uint32_t Zf = uint32_t(cl.lv256.rows[ridx].total), Uf = uint32_t(cl.lv256.rows[ridx].support);
          uint32_t cfv = e_ok ? cl.lv256.count(size_t(fid), gf, edge) : 0u;
          const auto& ls = cf->losses_f[lid - 1u];
          Zf = Zf > ls.total ? Zf - ls.total : 0u;
          Uf = Uf > ls.vanished ? Uf - ls.vanished : 0u;
          if (e_ok && cfv) {
            const uint32_t sub = cf->cells_f.get(edge * 256ULL + gf);
            cfv = cfv > sub ? cfv - sub : 0u;
          }
          if (Zf > Uf) {
            const auto& reg = cs_.ccfg.reg[4];
            const double lam = cls_mle::row_lambda(reg, Zf, Uf);
            const double Qf = (cfv > 0u) ? (std::max(double(cfv) - reg.d, 0.0) / (double(Zf) - reg.d * double(Uf))) : 0.0;
            omega *= (1.0 - lam);
            Q_cls = (1.0 - lam) * Q_cls + lam * Qf;
            if (reg.tau != 0.0) E_tau *= std::exp(reg.tau * lam);
            any_act = true;
          }
        }
      }
      return {omega, Q_cls, E_tau, any_act};
    }
  }

  template <bool LOO> inline ClsLayerMod query_cls_layer_redirect([[maybe_unused]] IdxT v, [[maybe_unused]] uint32_t k, [[maybe_unused]] uint32_t x_pre,
                                                                  [[maybe_unused]] uint32_t prev1_tok, [[maybe_unused]] uint32_t w_tok, [[maybe_unused]] uint32_t a0_tok,
                                                                  [[maybe_unused]] bool live_w, [[maybe_unused]] bool live_a0, [[maybe_unused]] const ClassFold* cf) const {
    if constexpr (!Ext) return {};
    else {
      if (x_pre >= m.V) return {};
      const auto& cl = m.classes;
      const uint8_t lab = cl.labels[x_pre];
      const uint32_t gc = uint32_t(lab >> cl.coarse_shift);
      IdxT cid = IdxT(-1);
      if (k == 1u && prev1_tok < m.V) cid = cl.lv64.root_id[prev1_tok];
      else if (cl.lv64.active.contains(size_t(v))) cid = IdxT(cl.lv64.active.rank(size_t(v)));
      const bool has_c = (cid != IdxT(-1)) && ((cl.lv64.states[size_t(cid)].mask & (1ULL << gc)) != 0ULL);
      IdxT fid = IdxT(-1);
      uint32_t gf = 0;
      bool has_f = false;
      if (cs_.cls_has_fine) {
        gf = uint32_t(cl.fine_map[lab]);
        if (k == 1u && prev1_tok < m.V) fid = cl.lv256.root_id[prev1_tok];
        else if (cl.lv256.active.contains(size_t(v))) fid = IdxT(cl.lv256.active.rank(size_t(v)));
        has_f = (fid != IdxT(-1)) && cl.lv256.mask_has(cl.lv256.states[size_t(fid)], gf);
      }
      if (!has_c && !has_f) return {};
      auto find_es = [&](uint32_t tok, bool lv) -> uint64_t {
        if (!lv || tok >= m.V) return UINT64_MAX;
        const uint64_t e = (k == 1u && prev1_tok < m.V) ? m.ea_slot_r1(prev1_tok, v, tok) : m.edge_slot_out_flat(v, tok);
        return (e != UINT64_MAX && !(e & CM::kInlineSlotFlag)) ? e : UINT64_MAX;
      };
      const uint64_t es_w = find_es(w_tok, live_w), es_a0 = (a0_tok == w_tok) ? es_w : find_es(a0_tok, live_a0);
      double omega = 1.0, Q_cls = 0.0, E_tau = 1.0;
      bool any_act = false;
      auto do_level = [&](uint32_t Z, uint32_t U, uint32_t cw, uint32_t ca0, const cls_mle::Regime& reg, uint32_t csz) {
        if (a0_tok != w_tok && cw > 0u) {
          const uint32_t ov = std::min({cw, ca0, est_cap(cw, ca0, std::max<uint32_t>(csz, 1u))});
          const uint32_t add = cw - ov;
          if (ca0 == 0u && add > 0u) ++U;
          if (U > 0u) --U;
          Z = (Z > ov) ? (Z - ov) : 0u;
          ca0 += add;
        }
        if (Z > U) {
          const double lam = cls_mle::row_lambda(reg, Z, U);
          const double Q = (ca0 > 0u) ? (std::max(double(ca0) - reg.d, 0.0) / (double(Z) - reg.d * double(U))) : 0.0;
          omega *= (1.0 - lam);
          Q_cls = (1.0 - lam) * Q_cls + lam * Q;
          if (reg.tau != 0.0) E_tau *= std::exp(reg.tau * lam);
          any_act = true;
        }
      };
      if (has_c) {
        const size_t ridx = cl.lv64.row_idx(cl.lv64.states[size_t(cid)], gc);
        uint32_t Z = uint32_t(cl.lv64.rows[ridx].total), U = uint32_t(cl.lv64.rows[ridx].support);
        uint32_t cw = (es_w != UINT64_MAX) ? cl.lv64.count(size_t(cid), gc, es_w) : 0u;
        uint32_t ca0 = (es_a0 != UINT64_MAX) ? cl.lv64.count(size_t(cid), gc, es_a0) : 0u;
        if constexpr (LOO) if (cf && cf->row_ids_c.cnt) if (const uint32_t lid = cf->row_ids_c.get(uint64_t(v) * 64ULL + gc)) {
          const auto& ls = cf->losses_c[lid - 1u];
          Z = Z > ls.total ? Z - ls.total : 0u;
          U = U > ls.vanished ? U - ls.vanished : 0u;
          if (cw) { const uint32_t s = cf->cells_c.get(es_w * 64ULL + gc); cw = cw > s ? cw - s : 0u; }
          if (ca0) {
            const uint32_t s = cf->cells_c.get(es_a0 * 64ULL + gc);
            ca0 = ca0 > s ? ca0 - s : 0u;
          }
        }
        do_level(Z, U, cw, ca0, cs_.ccfg.reg[k == 1u ? 1 : 2], cs_.cls_size_c[gc]);
      }
      if (has_f) {
        const size_t ridx = cl.lv256.row_idx(cl.lv256.states[size_t(fid)], gf);
        uint32_t Z = uint32_t(cl.lv256.rows[ridx].total), U = uint32_t(cl.lv256.rows[ridx].support);
        uint32_t cw = (es_w != UINT64_MAX) ? cl.lv256.count(size_t(fid), gf, es_w) : 0u;
        uint32_t ca0 = (es_a0 != UINT64_MAX) ? cl.lv256.count(size_t(fid), gf, es_a0) : 0u;
        if constexpr (LOO) if (cf && cf->row_ids_f.cnt) if (const uint32_t lid = cf->row_ids_f.get(uint64_t(v) * 256ULL + gf)) {
          const auto& ls = cf->losses_f[lid - 1u];
          Z = Z > ls.total ? Z - ls.total : 0u;
          U = U > ls.vanished ? U - ls.vanished : 0u;
          if (cw) { const uint32_t s = cf->cells_f.get(es_w * 256ULL + gf); cw = cw > s ? cw - s : 0u; }
          if (ca0) {
            const uint32_t s = cf->cells_f.get(es_a0 * 256ULL + gf);
            ca0 = ca0 > s ? ca0 - s : 0u;
          }
        }
        do_level(Z, U, cw, ca0, cs_.ccfg.reg[4], cs_.cls_size_f[gf]);
      }
      return {omega, Q_cls, E_tau, any_act};
    }
  }

  template <bool LOO> inline ClsLayerMod query_cls_layer_add([[maybe_unused]] IdxT v, [[maybe_unused]] uint32_t k, [[maybe_unused]] uint32_t x_pre,
                                                             [[maybe_unused]] uint32_t prev1_tok, [[maybe_unused]] uint32_t target_tok,
                                                             [[maybe_unused]] bool live_y, [[maybe_unused]] uint32_t add_vote, [[maybe_unused]] const ClassFold* cf) const {
    if constexpr (!Ext) return {};
    else {
      if (!add_vote) return query_cls_layer_fold<LOO>(v, k, x_pre, prev1_tok, target_tok, UINT64_MAX, live_y, cf);
      if (x_pre >= m.V) return {};
      const auto& cl = m.classes;
      const uint8_t lab = cl.labels[x_pre];
      const uint32_t gc = uint32_t(lab >> cl.coarse_shift);
      IdxT cid = IdxT(-1);
      if (k == 1u && prev1_tok < m.V) cid = cl.lv64.root_id[prev1_tok];
      else if (cl.lv64.active.contains(size_t(v))) cid = IdxT(cl.lv64.active.rank(size_t(v)));
      const bool has_c = (cid != IdxT(-1)) && ((cl.lv64.states[size_t(cid)].mask & (1ULL << gc)) != 0ULL);
      IdxT fid = IdxT(-1);
      uint32_t gf = 0;
      bool has_f = false;
      if (cs_.cls_has_fine) {
        gf = uint32_t(cl.fine_map[lab]);
        if (k == 1u && prev1_tok < m.V) fid = cl.lv256.root_id[prev1_tok];
        else if (cl.lv256.active.contains(size_t(v))) fid = IdxT(cl.lv256.active.rank(size_t(v)));
        has_f = (fid != IdxT(-1)) && cl.lv256.mask_has(cl.lv256.states[size_t(fid)], gf);
      }
      if (!has_c && !has_f) return {};
      uint64_t edge = UINT64_MAX;
      if (live_y && target_tok < m.V) {
        edge = (k == 1u && prev1_tok < m.V) ? m.ea_slot_r1(prev1_tok, v, target_tok) : m.edge_slot_out_flat(v, target_tok);
        if (edge != UINT64_MAX && (edge & CM::kInlineSlotFlag)) edge = UINT64_MAX;
      }
      double omega = 1.0, Q_cls = 0.0, E_tau = 1.0;
      bool any_act = false;
      if (has_c) {
        const size_t ridx = cl.lv64.row_idx(cl.lv64.states[size_t(cid)], gc);
        uint32_t Z = uint32_t(cl.lv64.rows[ridx].total), U = uint32_t(cl.lv64.rows[ridx].support);
        uint32_t cc = (edge != UINT64_MAX) ? cl.lv64.count(size_t(cid), gc, edge) : 0u;
        if constexpr (LOO) if (cf) cf->adjust_c(v, gc, edge, edge != UINT64_MAX, Z, U, cc);
        if (cc == 0u) ++U;
        cc += add_vote;
        Z += add_vote;
        if (Z > U) {
          const auto& reg = cs_.ccfg.reg[k == 1u ? 1 : 2];
          const double lam = cls_mle::row_lambda(reg, Z, U);
          const double Q = std::max(double(cc) - reg.d, 0.0) / (double(Z) - reg.d * double(U));
          omega *= (1.0 - lam);
          Q_cls = lam * Q;
          if (reg.tau != 0.0) E_tau *= std::exp(reg.tau * lam);
          any_act = true;
        }
      }
      if (has_f) {
        const size_t ridx = cl.lv256.row_idx(cl.lv256.states[size_t(fid)], gf);
        uint32_t Z = uint32_t(cl.lv256.rows[ridx].total), U = uint32_t(cl.lv256.rows[ridx].support);
        uint32_t cfv = (edge != UINT64_MAX) ? cl.lv256.count(size_t(fid), gf, edge) : 0u;
        if constexpr (LOO) if (cf) cf->adjust_f(v, gf, edge, edge != UINT64_MAX, Z, U, cfv);
        if (cfv == 0u) ++U;
        cfv += add_vote;
        Z += add_vote;
        if (Z > U) {
          const auto& reg = cs_.ccfg.reg[4];
          const double lam = cls_mle::row_lambda(reg, Z, U);
          const double Q = std::max(double(cfv) - reg.d, 0.0) / (double(Z) - reg.d * double(U));
          omega *= (1.0 - lam);
          Q_cls = (1.0 - lam) * Q_cls + lam * Q;
          if (reg.tau != 0.0) E_tau *= std::exp(reg.tau * lam);
          any_act = true;
        }
      }
      return {omega, Q_cls, E_tau, any_act};
    }
  }

  // ---- [6.3] StateRef, Batched Prefetch Edge Search & FastStats ----
  struct StateRef {
    enum Kind : uint8_t { Empty = 0, Node3 = 1, Pair2 = 2, Leaf = 3 };
    IdxT a = 0, b = 0;
    Kind kind = Empty;
    inline bool valid() const { return kind != Empty; }
    explicit inline operator bool() const { return kind != Empty; }
    static inline StateRef make_node3(IdxT v) { return v ? StateRef{v, IdxT(0), Node3} : StateRef{}; }
    static inline StateRef make_p2(size_t p0, size_t p1) {
      return StateRef{static_cast<IdxT>(p0), static_cast<IdxT>(p1), Pair2};
    }
    static inline StateRef make_leaf(size_t pos) { return StateRef{static_cast<IdxT>(pos), IdxT(0), Leaf}; }
  };

  [[gnu::always_inline]] static inline uint32_t flat_cstar(const CM& m, size_t v) { return flat_cstar_of(m, v); }
  [[gnu::always_inline]] static inline uint32_t flat_is_inline(const FlatNode<IdxT>& fv) {
    return CM::flat_is_inl(fv);
  }

  [[gnu::always_inline]] static inline uint32_t flat_has_sep(const FlatNode<IdxT>& fv) {
    return CM::flat_has_sep(fv);
  }

  [[gnu::always_inline]] inline uint32_t flat_deg(size_t v) const { return m.deg_non_sep(static_cast<IdxT>(v)); }
  inline StateRef ref_of(IdxT dst) const {
    if (!dst) return {};
    if (size_t(dst) < n_states) return StateRef::make_node3(dst);
    if (size_t(dst) < m.leaf_base) {
      const auto& pr = m.p2_of(dst);
      return StateRef::make_p2(size_t(pr.p0), size_t(pr.p1));
    }
    return StateRef::make_leaf(m.leaf_pos_of(dst));
  }

  inline IdxT occ_ref(const StateRef& r) const {
    if (r.kind == StateRef::Empty) return IdxT(0);
    if (r.kind == StateRef::Node3) return m.node_occ(size_t(r.a));
    return r.kind == StateRef::Pair2 ? IdxT(2) : IdxT(1);
  }

  [[gnu::always_inline]] inline void prefetch_edge(size_t e) const {
    if (e6_ptr) __builtin_prefetch(e6_ptr + size_t(edge_stride) * e, 0, 1);
    else __builtin_prefetch(m.edges.e8.data() + e, 0, 1);
  }

  [[gnu::always_inline]] inline void prefetch_edge_mid(uint64_t eb, uint64_t ee, uint64_t lin_cut = 12u) const {
    if (eb < ee) {
      const uint64_t len = ee - eb;
      prefetch_edge(size_t(eb + (len <= lin_cut ? 0u : (len >> 1))));
    }
  }

  [[gnu::always_inline]] inline void prefetch_bkt(uint32_t bm, uint32_t tok) const {
    if (bm) __builtin_prefetch(m.ea.bkt_off.data() + (bm >> 4) + (uint32_t(m.ea.tok_cdf[tok]) >> (16u - (bm & 15u))), 0, 1);
  }

  [[gnu::always_inline]] inline void apply_bkt(uint64_t& eb, uint64_t& ee, uint32_t bm, uint32_t tok) const {
    const uint16_t* bp = m.ea.bkt_off.data() + (bm >> 4) + (uint32_t(m.ea.tok_cdf[tok]) >> (16u - (bm & 15u)));
    const uint64_t b0 = eb;
    eb = b0 + uint64_t(bp[0]);
    ee = b0 + uint64_t(bp[1]);
  }

  [[gnu::always_inline]] inline void prefetch_dst_id(IdxT d, bool need_n3 = true) const {
    if (!d) return;
    if (size_t(d) < n_states) { if (need_n3) m.prefetch_node(size_t(d)); }
    else if (size_t(d) < m.leaf_base) __builtin_prefetch(&m.pair2[size_t(d) - n_states], 0, 1);
  }

  inline void prefetch_corpus(size_t pos) const {
    const auto& cp = m.corpus;
    if (__builtin_expect(cp.mode == 3, 1)) {
      __builtin_prefetch(cp.d16.data() + pos, 0, 1);
      __builtin_prefetch(cp.hi1.data() + (pos >> 6), 0, 1);
    } else if (cp.mode == 2) __builtin_prefetch(cp.d16.data() + pos, 0, 1);
    else if (cp.mode == 0 || cp.mode == 5) __builtin_prefetch(cp.d8.data() + pos, 0, 1);
    else {
      __builtin_prefetch(cp.d16.data() + pos, 0, 1);
      __builtin_prefetch(cp.hi8.data() + pos, 0, 1);
    }
  }

  template <uint32_t PF, typename TokFn, typename SkipFn, typename OnHitFn>
  [[gnu::always_inline]] inline void batch_bkt_edge_search(
      uint32_t n, uint64_t* eb, uint64_t* ee, const uint32_t* bm, bool has_bkt,
      TokFn&& tok_fn, SkipFn&& skip_fn, OnHitFn&& on_hit) const {
    if (has_bkt) {
      for_prefetched<PF>(n,
        [&](uint32_t i) __attribute__((always_inline)) { if (!skip_fn(i)) prefetch_bkt(bm[i], tok_fn(i)); },
        [&](uint32_t i) __attribute__((always_inline)) { if (!skip_fn(i) && bm[i]) apply_bkt(eb[i], ee[i], bm[i], tok_fn(i)); });
    }
    for_prefetched<PF>(n,
      [&](uint32_t i) __attribute__((always_inline)) { if (!skip_fn(i)) prefetch_edge_mid(eb[i], ee[i]); },
      [&](uint32_t i) __attribute__((always_inline)) {
        if (skip_fn(i) || eb[i] >= ee[i]) return;
        IdxT d_out = IdxT(0);
        const uint64_t es = m.find_flat_range(eb[i], ee[i], tok_fn(i), &d_out);
        on_hit(i, es, d_out);
      });
  }

  inline void batch_trans_ftc(FastTransCache<IdxT>& ftc, const IdxT* req_v, const uint32_t* req_tok, const uint8_t* req_need_lc,
                              uint32_t n_req, IdxT* out_dst, uint32_t* out_lc) const {
    constexpr uint32_t kChunk = 256u, PF = 12u;
    for (uint32_t base = 0u; base < n_req; base += kChunk) {
      const uint32_t n = std::min<uint32_t>(kChunk, n_req - base);
      uint16_t miss_q[kChunk], lc_only_q[kChunk];
      uint32_t miss_h[kChunk], lc_only_h[kChunk];
      uint32_t n_miss = 0u, n_lc_only = 0u;
      for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t q = base + i;
        const IdxT v = req_v[q];
        const uint32_t tok = req_tok[q];
        if (!v) { out_dst[q] = m.root_trans[tok]; out_lc[q] = 0u; continue; }
        const uint32_t h = uint32_t(((uint64_t(v) * 2654435761ULL) ^ (uint64_t(tok) * 2246822519ULL)) & FastTransCache<IdxT>::kMask);
        const auto& e = ftc.tab[h];
        if (e.v == v && e.w == tok) {
          out_dst[q] = e.dst;
          if (req_need_lc[q] && !e.lc && e.dst && size_t(e.dst) < n_states) {
            lc_only_q[n_lc_only] = uint16_t(i);
            lc_only_h[n_lc_only++] = h;
          }
          else out_lc[q] = e.lc;
        } else { miss_q[n_miss] = uint16_t(i); miss_h[n_miss++] = h; }
      }
      if (n_miss) {
        uint64_t eb_arr[kChunk], ee_arr[kChunk];
        uint32_t bm_arr[kChunk];
        IdxT dst_tmp[kChunk];
        uint8_t resolved[kChunk];
        uint32_t n_bkt = 0u;
        for_prefetched<PF>(n_miss, [&](uint32_t mi) {
          const IdxT vv = req_v[base + miss_q[mi]];
          m.prefetch_node_range(size_t(vv));
          if (__builtin_expect(m.ea.has_bkt && !m.ea.bkt_map.empty(), 1))
            __builtin_prefetch(m.ea.bkt_map.data() + ((uint32_t(vv) * 2654435761u) >> m.ea.bkt_rshift), 0, 1);
        }, [&](uint32_t mi) {
          const uint32_t q = base + miss_q[mi];
          const IdxT v = req_v[q];
          const uint32_t tok = req_tok[q];
          bm_arr[mi] = 0u;
          eb_arr[mi] = 0u;
          ee_arr[mi] = 0u;
          dst_tmp[mi] = IdxT(0);
          if constexpr (CM::kIsFlat24) {
            if (size_t(v) >= n_hot) {
              const auto cn = cn_ptr[size_t(v) - n_hot];
              if (CM::cold_is_inl(cn)) {
                dst_tmp[mi] = m.cold_inline_tok(cn) == tok ? m.cold_inline_dst(cn) : IdxT(0);
                resolved[mi] = 1u;
                return;
              }
              const uint64_t eb = uint64_t(cn.w0), ee = eb + CM::cold_edge_cnt(cn);
              if (eb >= ee) { resolved[mi] = 1u; return; }
              resolved[mi] = 0u;
              eb_arr[mi] = eb;
              ee_arr[mi] = ee;
              return;
            }
          }
          const auto& fv = fn_ptr[size_t(v)];
          if (flat_is_inline(fv)) {
            dst_tmp[mi] = m.inline_tok(fv) == tok ? m.inline_dst(fv) : IdxT(0);
            resolved[mi] = 1u;
            return;
          }
          const uint64_t eb = uint64_t(fv.edge_begin), ee = uint64_t(fn_ptr[size_t(v) + 1].edge_begin);
          if (eb >= ee) { resolved[mi] = 1u; return; }
          uint32_t bmeta = 0u;
          if (__builtin_expect(m.ea.active, 1) && m.flat_len(size_t(v)) == LinkT(1)) {
            uint64_t pk = 0;
            const int st = m.hot1_query(v, tok, pk, bmeta);
            if (st) {
              dst_tmp[mi] = (st == 2) ? m.unpack_ht_dst(pk) : IdxT(0);
              resolved[mi] = 1u;
              return;
            }
          } else if (m.ea.has_bkt && (ee - eb) >= CM::EdgeAccel::kBktMinDeg) bmeta = m.lookup_bkt_meta(v);
          resolved[mi] = 0u;
          eb_arr[mi] = eb;
          ee_arr[mi] = ee;
          bm_arr[mi] = bmeta;
          n_bkt += (bmeta != 0u);
        });
        batch_bkt_edge_search<PF>(n_miss, eb_arr, ee_arr, bm_arr, n_bkt != 0u,
          [&](uint32_t mi) __attribute__((always_inline)) { return req_tok[base + miss_q[mi]]; },
          [&](uint32_t mi) __attribute__((always_inline)) { return resolved[mi] != 0u; },
          [&](uint32_t mi, uint64_t es, IdxT d_out) __attribute__((always_inline)) { if (es != UINT64_MAX) dst_tmp[mi] = d_out; });
        for_prefetched<PF>(n_miss, [&](uint32_t mi) {
          const IdxT d = dst_tmp[mi];
          if (req_need_lc[base + miss_q[mi]] && d && size_t(d) < n_states) m.prefetch_node(size_t(d));
        }, [&](uint32_t mi) {
          const uint32_t q = base + miss_q[mi];
          const IdxT d = dst_tmp[mi];
          const uint32_t lc = req_need_lc[q] ? FastTransCache<IdxT>::pack_lc(m, d) : 0u;
          ftc.tab[miss_h[mi]] = {req_v[q], d, req_tok[q], lc};
          out_dst[q] = d;
          out_lc[q] = lc;
        });
      }
      if (n_lc_only) {
        for_prefetched<PF>(n_lc_only, [&](uint32_t li) { m.prefetch_node(size_t(out_dst[base + lc_only_q[li]])); }, [&](uint32_t li) {
          const uint32_t q = base + lc_only_q[li];
          const uint32_t lc = FastTransCache<IdxT>::pack_lc(m, out_dst[q]);
          auto& e = ftc.tab[lc_only_h[li]];
          if (e.v == req_v[q] && e.w == req_tok[q]) e.lc = lc;
          out_lc[q] = lc;
        });
      }
    }
  }

  inline void batch_r1_fwd(const uint32_t* req_u, const IdxT* req_v, const uint32_t* req_y,
                           uint32_t n_req, IdxT* out_dst, uint32_t* out_cs1) const {
    if (!n_req) return;
    if (!__builtin_expect(m.ea.active, 1)) {
      for (uint32_t k = 0u; k < n_req; ++k) {
        out_cs1[k] = 255u;
        out_dst[k] = m.ea_trans_r1_cs1(req_u[k], req_v[k], req_y[k], out_cs1[k]);
      }
      return;
    }
    constexpr uint32_t kChunk = 256u, PF = 10u;
    const auto& ea = m.ea;
    const uint32_t r1V = m.V;
    for (uint32_t base = 0u; base < n_req; base += kChunk) {
      const uint32_t n = std::min<uint32_t>(kChunk, n_req - base);
      uint8_t r1_kind[kChunk];
      uint16_t r1_rid[kChunk], r1_rw[kChunk];
      int16_t r1_rs[kChunk];
      uint32_t srch_q[kChunk], srch_bm[kChunk], n_srch = 0u, n_srch_bkt = 0u;
      uint64_t srch_eb[kChunk], srch_ee[kChunk];
      for_prefetched<PF>(n, [&](uint32_t i) {
        const uint32_t q = base + i, u = req_u[q], y = req_y[q];
        if (u >= r1V || y >= r1V) { r1_kind[i] = 5u; return; }
        const uint16_t rid = ea.root_row_id[u];
        r1_rid[i] = rid;
        if (rid != UINT16_MAX) {
          const uint16_t rw = ea.tok_rank[y];
          r1_rw[i] = rw;
          if (rw < ea.bit_cols) {
            if (rid < ea.tab_rows && rw < ea.tab_cols) {
              r1_kind[i] = 1u;
              __builtin_prefetch(&ea.hot1_tab[(size_t(rid) << ea.tab_shift) + rw], 0, 1);
              return;
            }
            r1_kind[i] = 2u;
            __builtin_prefetch(&ea.hot1_bits[(size_t(rid) << ea.bit_words_shift) + (rw >> 6)], 0, 1);
            r1_rs[i] = ea.rev_slot[y];
            return;
          }
        }
        const int16_t rs = ea.rev_slot[y];
        r1_rs[i] = rs;
        if (rs >= 0) {
          r1_kind[i] = 3u;
          __builtin_prefetch(ea.bs_rev.data() + size_t(rs) * ea.r1_bs_words + (u >> 6), 0, 1);
        }
        else { r1_kind[i] = 4u; prefetch_bkt(ea.root_bkt_meta[u], y); }
      }, [&](uint32_t i) {
        const uint32_t q = base + i;
        out_dst[q] = IdxT(0);
        out_cs1[q] = 255u;
        const uint8_t kd = r1_kind[i];
        if (kd == 1u) {
          const uint64_t pk = ea.hot1_tab[(size_t(r1_rid[i]) << ea.tab_shift) + r1_rw[i]];
          if (pk) { out_dst[q] = m.unpack_ht_dst(pk); out_cs1[q] = m.unpack_ht_cs1(pk); }
          return;
        }
        const uint32_t u = req_u[q], y = req_y[q];
        if (kd == 2u && !((ea.hot1_bits[(size_t(r1_rid[i]) << ea.bit_words_shift) + (r1_rw[i] >> 6)] >> (r1_rw[i] & 63u)) & 1ULL)) return;
        if ((kd == 2u || kd == 3u) && r1_rs[i] >= 0 && !((ea.bs_rev[size_t(r1_rs[i]) * ea.r1_bs_words + (u >> 6)] >> (u & 63)) & 1ULL)) return;
        if (kd == 5u) { out_dst[q] = m.trans_flat(req_v[q], y); return; }
        const uint32_t bm = ea.root_bkt_meta[u];
        const auto& mt = ea.r1_meta[u];
        if (bm || mt.len > 0u) {
          srch_q[n_srch] = q;
          srch_eb[n_srch] = (mt.eoff != UINT32_MAX) ? uint64_t(mt.eoff) : uint64_t(fn_ptr[size_t(req_v[q])].edge_begin);
          srch_ee[n_srch] = bm ? 0u : (srch_eb[n_srch] + uint64_t(mt.len));
          srch_bm[n_srch++] = bm;
          n_srch_bkt += (bm != 0u);
        } else out_dst[q] = m.trans_flat(req_v[q], y);
      });
      if (n_srch) {
        batch_bkt_edge_search<PF>(n_srch, srch_eb, srch_ee, srch_bm, n_srch_bkt != 0u,
          [&](uint32_t si) __attribute__((always_inline)) { return req_y[srch_q[si]]; },
          [](uint32_t) __attribute__((always_inline)) { return false; },
          [&](uint32_t si, uint64_t es, IdxT dst) __attribute__((always_inline)) { if (es != UINT64_MAX) out_dst[srch_q[si]] = dst; });
      }
    }
  }

  struct ContInfo {
    Row row{};
    uint32_t degree = 0;
  };

  struct Edge {
    StateRef dst{};
    uint32_t count = 0;
  };

  using ExclNode = typename CM::ExclNode;
  using ExclTable = typename CM::ExclTable;
  [[gnu::always_inline]] static inline ContInfo flat_cont_n3_hot(
      const CM& m, size_t idx, uint32_t expect_len = 0u, uint32_t* out_len = nullptr, uint32_t* out_occ = nullptr) {
    const auto* fn = m.flat_nodes.data();
    const auto& fv = fn[idx];
    const uint32_t inl = CM::flat_is_inl(fv);
    const uint32_t deg = inl ? 1u : (uint32_t(fn[idx + 1].edge_begin - fv.edge_begin) - CM::flat_has_sep(fv));
    uint32_t vlen;
    if constexpr (CM::kIsFlat24) {
      if (out_occ) *out_occ = fv.occ_flags & 0x3FFFFFFFu;
      vlen = __builtin_expect(fv.len16 != 0xFFFFu, 1) ? uint32_t(fv.len16) : m.ov_get(idx, CM::kOvLen);
    } else {
      if (out_occ) *out_occ = uint32_t(fv.occ);
      vlen = uint32_t(fv.len);
    }
    if (out_len) *out_len = vlen;
    if (!deg) return {};
    if (expect_len && vlen != expect_len) return {Row{deg, {deg, 0u, 0u}}, deg};
    uint32_t tot, b1, b2;
    if constexpr (CM::kIsFlat24) {
      if (inl) { tot = uint32_t(fv.inl.tot_cs16); b1 = uint32_t(tot == 2u); b2 = uint32_t(tot >= 3u); }
      else {
        tot = fv.full.tot_cs;
        b1 = __builtin_expect(fv.full.b1_16 != 0xFFFFu, 1) ? uint32_t(fv.full.b1_16) : m.ov_get(idx, CM::kOvB1);
        b2 = __builtin_expect(fv.full.b2_16 != 0xFFFFu, 1) ? uint32_t(fv.full.b2_16) : m.ov_get(idx, CM::kOvB2);
      }
    } else {
      tot = uint32_t(fv.tot_cs);
      if (inl) { b1 = uint32_t(tot == 2u); b2 = uint32_t(tot >= 3u); } else { b1 = fv.bk.b1; b2 = fv.bk.b2; }
    }
    return {Row{tot, {tot && deg >= b1 + b2 ? deg - b1 - b2 : 0u, b1, b2}}, deg};
  }

  [[gnu::always_inline]] static inline ContInfo flat_cont_n3(
      const CM& m, IdxT v, uint32_t expect_len = 0u, uint32_t* out_len = nullptr, uint32_t* out_occ = nullptr) {
    const size_t idx = size_t(v);
    if constexpr (CM::kIsFlat24) {
      if (idx >= m.n_hot) {
        const auto cn = m.cold_nodes[idx - m.n_hot];
        if (out_occ) *out_occ = CM::cold_occ(cn);
        const uint32_t vlen = CM::cold_len(cn);
        if (out_len) *out_len = vlen;
        if (CM::cold_is_inl(cn)) {
          if (expect_len && vlen != expect_len) return {Row{1u, {1u, 0u, 0u}}, 1u};
          const uint32_t tot = CM::cold_cstar(cn);
          return {Row{tot, {uint32_t(tot == 1u), uint32_t(tot == 2u), uint32_t(tot >= 3u)}}, 1u};
        }
        const uint32_t deg = CM::cold_edge_cnt(cn) - CM::cold_has_sep(cn);
        if (!deg) return {};
        if (expect_len && vlen != expect_len) return {Row{deg, {deg, 0u, 0u}}, deg};
        const uint32_t tot = (cn.w1 >> 7) & 0xFu, b1 = (cn.w1 >> 4) & 7u, b2 = (cn.w1 >> 1) & 7u;
        return {Row{tot, {tot && deg >= b1 + b2 ? deg - b1 - b2 : 0u, b1, b2}}, deg};
      }
    }
    return flat_cont_n3_hot(m, idx, expect_len, out_len, out_occ);
  }

  struct DocWalkBuf {
    std::vector<uint32_t> doc, p2_l2;
    size_t beg = 0, end = 0;
    std::vector<IdxT> u_raw, p2_par;
    void shrink_if_large() {
      auto sv = [](auto& v) { if (v.capacity() > 16384) std::decay_t<decltype(v)>().swap(v); };
      sv(doc);
      sv(u_raw);
      sv(p2_par);
      sv(p2_l2);
    }
  };

  void walk_docs_batch(DocWalkBuf* bufs, int B) const {
    struct DI {
      const uint32_t* ptr;
      uint32_t len;
      size_t beg;
    };
    std::vector<IdxT> brep, bpar;
    std::vector<uint32_t> bl2;
    std::vector<size_t> boff;
    m.template compute_batch_rep_t<true>(size_t(B),
      [&](size_t b) { return DI{bufs[b].doc.data(), uint32_t(bufs[b].end - bufs[b].beg), bufs[b].beg}; },
      brep, boff, &bpar, &bl2);
    for (int s = 0; s < B; ++s) {
      auto& wb = bufs[s];
      const size_t o0 = boff[size_t(s)], o1 = boff[size_t(s + 1)];
      wb.u_raw.assign(brep.data() + o0, brep.data() + o1);
      wb.p2_par.assign(bpar.data() + o0, bpar.data() + o1);
      wb.p2_l2.assign(bl2.data() + o0, bl2.data() + o1);
    }
  }

  template <bool TrackLists = true> void finish_perturb_excl_from_walk(DocWalkBuf& wb, ExclTable& ex) const {
    auto noop_r1 = [&](uint32_t, uint32_t, const uint32_t*, IdxT v_min, uint32_t w) {
      return m.trans_flat(v_min, w);
    };
    m.template build_fast_excl_t<TrackLists>(m.cached_rep, m.cached_has_p2, nullptr, wb.doc.data(), uint32_t(wb.end - wb.beg),
      wb.beg, wb.end, ex, noop_r1, wb.u_raw.data(), wb.p2_par.data(), wb.p2_l2.data());
  }

  template <bool TrackLists = true> void build_perturb_excl_from_rep(const PackedRep<IdxT>& rep_at_pos, const P2BitSet& has_p2,
      const uint32_t* doc, uint32_t Le, size_t e_beg, size_t e_end, ExclTable& ex) const {
    m.template build_fast_excl_t<TrackLists>(rep_at_pos, has_p2, nullptr, doc, Le, e_beg, e_end, ex,
      [&](uint32_t u_len, uint32_t i, const uint32_t* d, IdxT v_min, uint32_t w) {
        return (u_len == 1u && i > 0 && d[i - 1] < m.V && v_min == m.root_trans[d[i - 1]]) ? m.ea_trans_r1(d[i - 1], v_min, w) : m.trans_flat(v_min, w);
      });
  }

  template <bool LOO> struct FastStats {
    const CM& m;
    const ExclTable* ex;
    const size_t n_states;
    const uint64_t active_vocab_full;
    [[gnu::always_inline]] inline const ExclNode* find_excl(IdxT v) const {
      if constexpr (!LOO) return nullptr;
      const uint32_t vi = ex->find_vi(v);
      return vi != UINT32_MAX ? &ex->nodes[vi] : nullptr;
    }
    inline FoldTotals totals() const {
      if constexpr (!LOO) return {m.total_tokens, m.tot_c1};
      return {m.total_tokens > ex->excl_len ? m.total_tokens - ex->excl_len : 0, m.tot_c1 > ex->lost_c1 ? m.tot_c1 - ex->lost_c1 : 0};
    }
    inline uint64_t active_vocab() const {
      return active_vocab_full > (LOO ? ex->lost_vocab : 0) ? active_vocab_full - (LOO ? ex->lost_vocab : 0) : 0;
    }
    inline uint32_t root_continuations(uint32_t w) const {
      if constexpr (!LOO) return m.root_cs[w];
      const uint32_t v = ex->lost_c1 ? ex->get_uni_cs_loo(w) : 0;
      return v ? v - 1u : m.root_cs[w];
    }
    inline bool live_leaf(size_t pos) const { return !LOO || !ex->is_excl_leaf(pos); }
    inline StateRef live_p2(size_t p0, size_t p1) const {
      if constexpr (!LOO) return StateRef::make_p2(p0, p1);
      const bool l0 = live_leaf(p0), l1 = live_leaf(p1);
      return (l0 && l1) ? StateRef::make_p2(p0, p1) : (l0 ? StateRef::make_leaf(p0) : (l1 ? StateRef::make_leaf(p1) : StateRef{}));
    }
    inline IdxT cstar_p2(LinkT k, size_t p0, size_t p1) const {
      const size_t kk = size_t(k);
      if constexpr (LOO) {
        const bool l0 = live_leaf(p0), l1 = live_leaf(p1);
        if (!l0 && !l1) return IdxT(0);
        if (l0 != l1) return (l0 ? p0 : p1) <= kk ? IdxT(0) : IdxT(1);
      }
      if (p0 <= kk || p1 <= kk) return IdxT(1);
      return m.corpus_at(p0 - kk - 1) != m.corpus_at(p1 - kk - 1) ? IdxT(2) : IdxT(1);
    }
    inline StateRef live_dst(IdxT dst, const ExclNode** out = nullptr) const {
      if (out) *out = nullptr;
      if (!dst) return {};
      if (size_t(dst) < n_states) {
        if constexpr (LOO) {
          const ExclNode* nd = find_excl(dst);
          if (out) *out = nd;
          if (nd && nd->dead) return {};
        }
        return StateRef::make_node3(dst);
      }
      if (size_t(dst) < m.leaf_base) {
        const auto& pr = m.p2_of(dst);
        return live_p2(size_t(pr.p0), size_t(pr.p1));
      }
      const size_t pos = m.leaf_pos_of(dst);
      return live_leaf(pos) ? StateRef::make_leaf(pos) : StateRef{};
    }
    inline bool alive(IdxT dst, const ExclNode** out = nullptr) const {
      if constexpr (!LOO) { if (out) *out = nullptr; return dst != 0; }
      return live_dst(dst, out).valid();
    }
    inline StateRef live_ref(const StateRef& r, const ExclNode** out = nullptr) const {
      if (out) *out = nullptr;
      if (!r) return {};
      if constexpr (!LOO) return r;
      if (r.kind == StateRef::Node3) return alive(r.a, out) ? r : StateRef{};
      return (r.kind == StateRef::Pair2) ? live_p2(size_t(r.a), size_t(r.b)) : (live_leaf(size_t(r.a)) ? r : StateRef{});
    }
    inline bool alive_ref(const StateRef& r, const ExclNode** out = nullptr) const {
      return live_ref(r, out).valid();
    }
    inline StateRef next_ref(const StateRef& r, uint32_t w, const ExclNode** nd = nullptr, FastTransCache<IdxT>* ftc = nullptr) const {
      if (nd) *nd = nullptr;
      if (r.kind == StateRef::Empty) return {};
      if (r.kind == StateRef::Node3) {
        uint32_t lc = 0u;
        return live_dst(ftc ? ftc->lookup(m, r.a, w, lc, false) : m.trans_flat(r.a, w), nd);
      }
      auto step = [&](size_t p) __attribute__((always_inline)) {
        return p < m.corpus_len && m.corpus_at(p) == w && live_leaf(p);
      };
      if (r.kind == StateRef::Pair2) {
        const size_t pa = size_t(r.a) + 1, pb = size_t(r.b) + 1;
        const bool ma = step(pa), mb = step(pb);
        return (ma && mb) ? StateRef::make_p2(pa, pb) : (ma ? StateRef::make_leaf(pa) : (mb ? StateRef::make_leaf(pb) : StateRef{}));
      }
      const size_t pos = size_t(r.a) + 1;
      return step(pos) ? StateRef::make_leaf(pos) : StateRef{};
    }
    [[gnu::always_inline]] inline Edge resolve_raw_edge(
        IdxT raw_dst, uint32_t depth, bool need_count, uint32_t lc_hint, const ExclNode** out_nd = nullptr) const {
      const ExclNode* nd = nullptr;
      const StateRef dref = live_dst(raw_dst, &nd);
      if (out_nd) *out_nd = nd;
      if (!dref || !need_count) return {dref, 0u};
      const uint32_t cnt = (!nd && lc_hint && dref.kind == StateRef::Node3)
                               ? (((lc_hint >> 16) == depth + 1u) ? (lc_hint & 0xFFFFu) : 1u)
                               : uint32_t(cstar_ref(LinkT(depth), dref, nd));
      return {dref, cnt};
    }
    inline Edge edge(const StateRef& v, uint32_t depth, uint32_t w, bool need_count = true, FastTransCache<IdxT>* ftc = nullptr) const {
      if (ftc && v.kind == StateRef::Node3) {
        uint32_t lc = 0u;
        const IdxT dst = ftc->lookup(m, v.a, w, lc, need_count);
        return resolve_raw_edge(dst, depth, need_count, lc);
      }
      const ExclNode* nd = nullptr;
      const StateRef dst = next_ref(v, w, &nd);
      return {dst, dst && need_count ? uint32_t(cstar_ref(LinkT(depth), dst, nd)) : 0u};
    }
    inline Edge edge_ftc(FastTransCache<IdxT>& ftc, const StateRef& v, uint32_t depth, uint32_t w, bool need_count = true) const {
      return edge(v, depth, w, need_count, &ftc);
    }
    inline StateRef walk_ref(StateRef r, const uint32_t* seq, uint32_t n, FastTransCache<IdxT>* ftc = nullptr) const {
      for (uint32_t i = 0; i < n && r; ++i) r = next_ref(r, seq[i], nullptr, ftc);
      return r;
    }
    inline IdxT cstar_ref(LinkT k, const StateRef& r, const ExclNode* nd = nullptr) const {
      if (r.kind == StateRef::Empty) return IdxT(0);
      if (r.kind == StateRef::Node3) {
        if constexpr (LOO) if (nd) return LinkT(nd->len) != k + 1 ? IdxT(1) : (nd->cstar_full > nd->d_cstar ? IdxT(nd->cstar_full - nd->d_cstar) : IdxT(0));
        const size_t idx = size_t(r.a);
        if constexpr (CM::kIsFlat24) {
          if (idx >= m.n_hot) {
            const auto cn = m.cold_nodes[idx - m.n_hot];
            return LinkT(CM::cold_len(cn)) != k + 1 ? IdxT(1) : IdxT(CM::cold_cstar(cn));
          }
          const auto& fv = m.flat_nodes[idx];
          const uint32_t ln = __builtin_expect(fv.len16 != 0xFFFFu, 1) ? uint32_t(fv.len16) : m.ov_get(idx, CM::kOvLen);
          if (LinkT(ln) != k + 1) return IdxT(1);
          return IdxT(__builtin_expect(fv.cstar16 != 0xFFFFu, 1) ? uint32_t(fv.cstar16) : m.ov_get(idx, CM::kOvCstar));
        }
        return m.flat_len(idx) != k + 1 ? IdxT(1) : IdxT(flat_cstar(m, idx));
      }
      if (r.kind == StateRef::Leaf) return (LOO && !live_leaf(size_t(r.a))) || size_t(r.a) == size_t(k) ? IdxT(0) : IdxT(1);
      return cstar_p2(k, size_t(r.a), size_t(r.b));
    }
    inline IdxT cstar(LinkT k, IdxT dst) const {
      const ExclNode* nd = nullptr;
      const StateRef r = live_dst(dst, &nd);
      return cstar_ref(k, r, nd);
    }
    inline uint64_t occ_root(IdxT dst) const {
      if (!dst) return 0;
      if (size_t(dst) < n_states) {
        const ExclNode* nd = find_excl(dst);
        const uint64_t o = uint64_t(m.node_occ(size_t(dst))), lost = nd ? uint64_t(nd->occ_e) : 0ULL;
        return o > lost ? o - lost : 0ULL;
      }
      if (size_t(dst) < m.leaf_base) {
        const auto& pr = m.p2_of(dst);
        return uint64_t(live_leaf(size_t(pr.p0))) + uint64_t(live_leaf(size_t(pr.p1)));
      }
      return uint64_t(live_leaf(m.leaf_pos_of(dst)));
    }
    [[gnu::always_inline]] inline ContInfo node_cont_n3(IdxT v, uint32_t len, const ExclNode* nd) const {
      if constexpr (LOO) if (nd) {
        if (nd->dead) return {};
        const uint32_t deg = pos_u32(nd->deg_loo);
        if (!deg) return {};
        if (nd->len != len) return {Row{deg, {deg, 0u, 0u}}, deg};
        return {Row{pos_u32(nd->tot_cs_loo), {pos_u32(nd->b0_loo), pos_u32(nd->b1_loo), pos_u32(nd->b2_loo)}}, deg};
      }
      return flat_cont_n3(m, v, len);
    }
    inline ContInfo node_cont(const StateRef& r, uint32_t len) const {
      if (!r || !len) return {};
      if (r.kind == StateRef::Node3) return node_cont_n3(r.a, len, find_excl(r.a));
      auto leaf_ci = [&](size_t pos) {
        return (pos + 1 < m.corpus_len && m.corpus_at(pos + 1) < m.V) ? ContInfo{Row{1u, {1u, 0u, 0u}}, 1u} : ContInfo{};
      };
      if (r.kind == StateRef::Leaf) return live_leaf(size_t(r.a)) ? leaf_ci(size_t(r.a)) : ContInfo{};
      const size_t pa = size_t(r.a), pb = size_t(r.b);
      const bool la = live_leaf(pa), lb = live_leaf(pb);
      if (!la || !lb) return (la || lb) ? leaf_ci(la ? pa : pb) : ContInfo{};
      const uint32_t ya = (pa + 1 < m.corpus_len) ? m.corpus_at(pa + 1) : m.V, yb = (pb + 1 < m.corpus_len) ? m.corpus_at(pb + 1) : m.V;
      const uint32_t deg = uint32_t(ya < m.V) + uint32_t(yb < m.V) - uint32_t(ya < m.V && ya == yb);
      if (!deg) return {};
      if (pa >= size_t(len) && pb >= size_t(len) && m.corpus_at(pa - size_t(len)) == m.corpus_at(pb - size_t(len))) return {Row{deg, {deg, 0u, 0u}}, deg};
      if (ya == yb) {
        const uint32_t cs = (pa < size_t(len) || pb < size_t(len)) ? 1u : 2u;
        return {Row{cs, {uint32_t(cs == 1u), uint32_t(cs == 2u), 0u}}, 1u};
      }
      const uint32_t tot = uint32_t(ya < m.V && pa >= size_t(len)) + uint32_t(yb < m.V && pb >= size_t(len));
      return {Row{tot, {tot, 0u, 0u}}, deg};
    }
  };

  inline StateRef root_ref_of(uint32_t w) const { return ref_of(m.root_trans[w]); }
  inline StateRef walk_full(StateRef r, const uint32_t* seq, uint32_t n) const {
    return FastStats<false>{m, nullptr, n_states, active_vocab_cnt}.walk_ref(r, seq, n);
  }

  inline Row full_row_meta(IdxT v, uint32_t* out_len = nullptr, uint32_t* out_occ = nullptr) const {
    return flat_cont_n3(m, v, 0u, out_len, out_occ).row;
  }

  inline Row full_row(IdxT v) const { return flat_cont_n3(m, v).row; }
  inline StateRef cursor_ref(const Cursor& c, uint32_t len) const {
    if (len > c.l || !len) return {};
    if (c.in_leaf && len > c.l2) return StateRef::make_leaf(c.leaf_pos);
    if (c.in_p2 && len > c.l3) return StateRef::make_p2(c.p2_a, c.p2_b);
    return StateRef::make_node3(m.clamp_len_flat(c.v3, len));
  }

  static inline Cursor exact_cursor(const StateRef& r, uint32_t depth) {
    if (r.kind == StateRef::Empty) return {};
    if (r.kind == StateRef::Node3) return {r.a, depth, depth, depth, false, false, 0, 0, 0};
    if (r.kind == StateRef::Pair2) return {IdxT(0), 0, depth, depth, true, false, size_t(r.a), size_t(r.b), 0};
    return {IdxT(0), 0, 0, depth, false, true, 0, 0, size_t(r.a)};
  }

  template <bool LOO> inline void extend_exact(const FastStats<LOO>& stats, Cursor& c, uint32_t w) const {
    if (!c.l) return;
    const StateRef nxt = stats.next_ref(cursor_ref(c, c.l), w);
    c = nxt ? exact_cursor(nxt, c.l + 1u) : Cursor{};
  }

  template <typename Fn> inline void for_followers_full_slot(const StateRef& r, Fn&& fn) const {
    if (r.kind == StateRef::Empty) return;
    if (r.kind == StateRef::Node3) {
      const size_t idx = size_t(r.a);
      uint64_t eb = 0, ee = 0;
      if constexpr (CM::kIsFlat24) {
        if (idx >= n_hot) {
          const auto cn = cn_ptr[idx - n_hot];
          if (CM::cold_is_inl(cn)) {
            const uint32_t tok = m.cold_inline_tok(cn);
            if (tok < m.V) fn(tok, CM::kInlineSlotFlag | uint64_t(r.a), ref_of(m.cold_inline_dst(cn)));
            return;
          }
          eb = uint64_t(cn.w0);
          ee = eb + CM::cold_edge_cnt(cn) - CM::cold_has_sep(cn);
        } else {
          const auto& fv = fn_ptr[idx];
          if (flat_is_inline(fv)) {
            const uint32_t tok = m.inline_tok(fv);
            if (tok < m.V) fn(tok, CM::kInlineSlotFlag | uint64_t(r.a), ref_of(m.inline_dst(fv)));
            return;
          }
          eb = uint64_t(fv.edge_begin);
          ee = uint64_t(fn_ptr[idx + 1].edge_begin) - uint64_t(flat_has_sep(fv));
        }
      } else {
        const auto& fv = fn_ptr[idx];
        if (flat_is_inline(fv)) {
          const uint32_t tok = m.inline_tok(fv);
          if (tok < m.V) fn(tok, CM::kInlineSlotFlag | uint64_t(r.a), ref_of(m.inline_dst(fv)));
          return;
        }
        eb = uint64_t(fv.edge_begin);
        ee = uint64_t(fn_ptr[idx + 1].edge_begin) - uint64_t(flat_has_sep(fv));
      }
      if (__builtin_expect(fast_p28, 1)) {
        const uint8_t* ep = e6_ptr + 6 * eb;
        for (uint64_t e = eb; e < ee; ++e, ep += 6) {
          const uint64_t raw = load_u64_unaligned(ep);
          const uint32_t tok = uint32_t((raw << 16) >> 44);
          if (tok < m.V) fn(tok, e, ref_of(static_cast<IdxT>(raw & 0x0FFFFFFFULL)));
        }
      } else {
        for (uint64_t e = eb; e < ee; ++e) {
          const uint32_t tok = m.edges.tok_at(size_t(e));
          if (tok < m.V) fn(tok, e, ref_of(m.edges.dst_at(size_t(e))));
        }
      }
      return;
    }
    if (r.kind == StateRef::Pair2) {
      const size_t pa = size_t(r.a) + 1, pb = size_t(r.b) + 1;
      const uint32_t ya = (pa < m.corpus_len) ? m.corpus_at(pa) : m.V, yb = (pb < m.corpus_len) ? m.corpus_at(pb) : m.V;
      if (ya < m.V && ya == yb) fn(ya, UINT64_MAX, StateRef::make_p2(pa, pb));
      else {
        if (ya < m.V) fn(ya, UINT64_MAX, StateRef::make_leaf(pa));
        if (yb < m.V) fn(yb, UINT64_MAX, StateRef::make_leaf(pb));
      }
      return;
    }
    const size_t p1 = size_t(r.a) + 1;
    if (p1 < m.corpus_len) {
      const uint32_t y = m.corpus_at(p1);
      if (y < m.V) fn(y, UINT64_MAX, StateRef::make_leaf(p1));
    }
  }

  struct SortedCursor {
    const PerturbTurboEngine* eng = nullptr;
    uint64_t cur = 0, hi = 0;
    StateRef node{};
    bool is_sorted_arr = false;
    SortedCursor() = default;
    SortedCursor(const PerturbTurboEngine& e, const StateRef& r, uint64_t max_len = UINT64_MAX) : eng(&e), node(r) {
      if (r.kind == StateRef::Node3 && !e.m.node_is_inline(size_t(r.a))) {
        uint64_t eb = 0, ee = 0;
        e.m.node_non_sep_range(size_t(r.a), eb, ee);
        if (ee > eb && (ee - eb) <= max_len) { cur = eb; hi = ee; is_sorted_arr = true; }
      }
    }
    template <bool P28> [[gnu::always_inline]] inline StateRef advance_t(uint32_t tok, uint64_t* out_es = nullptr) {
      auto tok_at = [&](uint64_t idx) __attribute__((always_inline)) -> uint32_t {
        if constexpr (P28) return uint32_t((load_u64_unaligned(eng->e6_ptr + 6 * idx) << 16) >> 44);
        else return eng->m.edges.tok_at(size_t(idx));
      };
      auto ret_hit = [&]() __attribute__((always_inline)) -> StateRef {
        if (out_es) *out_es = cur;
        const IdxT d = P28 ? static_cast<IdxT>(load_u64_unaligned(eng->e6_ptr + 6 * cur) & 0x0FFFFFFFULL) : eng->m.edges.dst_at(size_t(cur));
        ++cur;
        return eng->ref_of(d);
      };
      if (const uint32_t ctok = tok_at(cur); ctok >= tok) return ctok == tok ? ret_hit() : StateRef{};
      uint64_t step = 1;
      while (cur + step < hi && tok_at(cur + step) < tok) { cur += step; step <<= 1; }
      uint64_t lo = cur + 1, end = std::min(hi, cur + step + 1);
      while (lo < end) {
        const uint64_t mid = lo + ((end - lo) >> 1);
        if (tok_at(mid) < tok) lo = mid + 1;
        else end = mid;
      }
      cur = lo;
      return (cur < hi && tok_at(cur) == tok) ? ret_hit() : StateRef{};
    }
    [[gnu::always_inline]] inline StateRef advance_sorted(uint32_t tok, uint64_t* out_es = nullptr) {
      if (out_es) *out_es = UINT64_MAX;
      if (cur >= hi) return {};
      return __builtin_expect(eng->fast_p28, 1) ? advance_t<true>(tok, out_es) : advance_t<false>(tok, out_es);
    }
    [[gnu::always_inline]] inline StateRef advance(uint32_t tok, uint64_t* out_es = nullptr) {
      if (is_sorted_arr) return advance_sorted(tok, out_es);
      if (out_es) *out_es = UINT64_MAX;
      if (node.kind == StateRef::Node3) {
        if (eng->m.node_is_inline(size_t(node.a))) {
          if (eng->m.node_inline_tok(size_t(node.a)) == tok) {
            if (out_es) *out_es = CM::kInlineSlotFlag | uint64_t(node.a);
            return eng->ref_of(eng->m.node_inline_dst(size_t(node.a)));
          }
          return {};
        }
        IdxT d = 0;
        const uint64_t es = eng->m.edge_slot_out(node.a, tok, &d);
        if (es == UINT64_MAX) return {};
        if (out_es) *out_es = es;
        return eng->ref_of(d);
      }
      return FastStats<false>{eng->m, nullptr, eng->n_states, eng->active_vocab_cnt}.next_ref(node, tok);
    }
  };

  template <class Visit> void common_followers_full(const StateRef& a, const StateRef& b, Visit&& visit) const {
    if (!a || !b) return;
    const FastStats<false> full{m, nullptr, n_states, active_vocab_cnt};
    auto deg_of = [&](const StateRef& r) {
      return r.kind == StateRef::Node3 ? flat_deg(size_t(r.a)) : (r.kind == StateRef::Pair2 ? 2u : 1u);
    };
    const uint32_t da = deg_of(a), db = deg_of(b);
    if (!da || !db) return;
    const bool swap_ab = da > db;
    const StateRef small = swap_ab ? b : a, large = swap_ab ? a : b;
    auto emit = [&](uint32_t y, const StateRef& rs, const StateRef& rl) { if (rl) { if (swap_ab) visit(y, rl, rs); else visit(y, rs, rl); } };
    if (small.kind != StateRef::Node3 || m.node_is_inline(size_t(small.a)) || large.kind != StateRef::Node3 || m.node_is_inline(size_t(large.a))) {
      for_followers_full_slot(small, [&](uint32_t y, uint64_t, const StateRef& rs) { emit(y, rs, full.next_ref(large, y)); });
      return;
    }
    uint64_t sb = 0, se = 0, lb = 0, le = 0;
    m.node_non_sep_range(size_t(small.a), sb, se);
    m.node_non_sep_range(size_t(large.a), lb, le);
    auto run = [&](auto p28_tag) {
      constexpr bool P28 = decltype(p28_tag)::value;
      auto read_ed = [&](uint64_t idx, uint32_t& tok, IdxT& dst) {
        if constexpr (P28) {
          const uint64_t r = load_u64_unaligned(e6_ptr + 6 * idx);
          tok = uint32_t((r << 16) >> 44);
          dst = static_cast<IdxT>(r & 0x0FFFFFFFULL);
        }
        else { tok = m.edges.tok_at(size_t(idx)); dst = m.edges.dst_at(size_t(idx)); }
      };
      if (std::max(da, db) <= 8u * std::min(da, db)) {
        for (uint64_t i = sb, j = lb; i < se && j < le; ) {
          uint32_t ts, tl;
          IdxT ds_i, dl_j;
          read_ed(i, ts, ds_i);
          read_ed(j, tl, dl_j);
          if (ts == tl) { if (ts < m.V) emit(ts, ref_of(ds_i), ref_of(dl_j)); ++i; ++j; } else if (ts < tl) ++i;
          else ++j;
        }
      } else {
        SortedCursor sc(*this, large);
        for (uint64_t i = sb; i < se; ++i) {
          uint32_t y;
          IdxT ds_i;
          read_ed(i, y, ds_i);
          if (y >= m.V) break;
          emit(y, ref_of(ds_i), sc.advance(y));
        }
      }
    };
    if (__builtin_expect(fast_p28, 1)) run(std::true_type{});
    else run(std::false_type{});
  }

  // ---- [6.4] CandidateIndex, BridgeMemo & Candidate Preparation ----
  struct MergeRowDelta {
    int32_t db[3] = {0, 0, 0};
    uint8_t valid = 0;
  };

  struct alignas(64) CandHot {
    int64_t exact_dT_total = 0;
    uint32_t w = 0, a0 = 0, a1 = 0, a_last = 0, rw_cs = 0, exact_ov_a0 = 0, exact_ov_a0a1 = 0, rcs_a0 = 0;
    uint32_t rcs_a1 = 0, r_last_deg = 0, ext3_idx = UINT32_MAX;
    IdxT r_a0 = 0, r_last = 0, rw_node = 0;
    Affine int1_aff{};
    uint64_t ov_bloom = 0ULL;
    Row r_last_row{};
    int32_t f0_m1 = 0, f0_m2 = 0, f0_m3 = 0;
    IdxT pair01_a = 0, pair01_b = 0;
    uint16_t len_b = 0;
    uint8_t pair01_kind = 0, flags = 0;
    inline StateRef pair01_ref() const {
      return {pair01_a, pair01_b, static_cast<typename StateRef::Kind>(pair01_kind)};
    }
    inline BridgeDelta first0_bd() const { return {int64_t(f0_m1), int64_t(f0_m2), int64_t(f0_m3)}; }
    static constexpr uint8_t kWInB = 1u << 0, kInt1Valid = 1u << 1, kInt1NeedsAv0 = 1u << 2, kInt2Valid = 1u << 3,
                             kInt2NeedsAv0 = 1u << 4, kInt2M1Valid = 1u << 5, kT0MergeValid = 1u << 6, kHasOv = 1u << 7;
  };
  static_assert(sizeof(IdxT) != 4 || sizeof(CandHot) == 128, "CandHot must be 128B for uint32_t");

  struct CandExt3 {
    Affine int2_aff{}, int2_m1_aff{};
    StateRef pair01_c2{}, pair12{}, v_a0a1a2{};
    IdxT r_a1 = 0;
    uint32_t a2 = 0, rcs_a2 = 0, exact_ov_a0a1a2 = 0;
  };

  struct CandidateIndex {
    std::vector<uint32_t> words, offsets;
    std::vector<const uint32_t*> pieces;
    size_t size;
    std::vector<uint32_t> head, next;
    std::vector<IdxT> root;
    std::vector<StateRef> pair_dst, suffix_dst, full_B_dst, prefix_dst;
    std::vector<BridgeDelta> first;
    std::vector<MergeRowDelta> t0_merge;
    std::vector<uint8_t> w_in_B;
    std::vector<uint32_t> exact_ov_a0, exact_ov_a0a1, exact_ov_a0a1a2;
    std::vector<int64_t> exact_dT_total;
    std::vector<CandHot> hot;
    std::vector<CandExt3> ext3;
    std::vector<uint64_t> rw_bloom;
    std::conditional_t<Ext, std::vector<CandClsHot>, EmptyField> cls_hot{};
    struct OvEntry {
      IdxT u;
      uint32_t ov;
    };
    BigVec<uint64_t> ov_off;
    BigVec<OvEntry> ov_data;
    BigVec<uint64_t> ov_bloom;
    inline int lookup_ov(size_t cid, IdxT u) const {
      if (ov_off.empty()) return -1;
      if (!(ov_bloom[cid] & (1ULL << ((uint32_t(u) * 2654435761u) >> 26)))) return 0;
      size_t a = size_t(ov_off[cid]), b = size_t(ov_off[cid + 1]);
      while (a < b) {
        const size_t mid = a + ((b - a) >> 1);
        if (ov_data[mid].u < u) a = mid + 1;
        else b = mid;
      }
      return (a < size_t(ov_off[cid + 1]) && ov_data[a].u == u) ? int(ov_data[a].ov) : 0;
    }
    explicit CandidateIndex(const std::vector<const Rule*>& rules)
        : words(rules.size()), offsets(rules.size() + 1), pieces(rules.size()), size(rules.size()) {
      for (size_t i = 0; i < size; ++i) {
        words[i] = rules[i]->from[0];
        pieces[i] = rules[i]->to.ptr;
        offsets[i + 1] = offsets[i] + uint32_t(rules[i]->to.len);
      }
    }
    inline uint32_t length(size_t c) const { return offsets[c + 1] - offsets[c]; }
    inline uint32_t shift(size_t c) const { return length(c) - 1; }
    inline const uint32_t* sequence(size_t c) const { return pieces[c]; }
    bool index_sources(const CM& m) {
      head.assign(m.V, 0);
      next.assign(size + 1, 0);
      root.assign(size, 0);
      w_in_B.assign(size, 0);
      bool any = false;
      for (size_t c = 0; c < size; ++c) {
        const uint32_t w = words[c];
        if (w >= m.V || length(c) < 2) continue;
        root[c] = m.root_trans[w];
        if (!root[c]) continue;
        next[c + 1] = head[w];
        head[w] = uint32_t(c + 1);
        const uint32_t* seq = sequence(c);
        for (uint32_t j = 0; j < length(c); ++j) if (seq[j] == w) { w_in_B[c] = 1; break; }
        any = true;
      }
      return any;
    }
  };

  template <typename Fn> static inline void parallel_lpt2(size_t n, size_t heavy_cut, size_t light_blk, int n_threads, Fn&& fn) {
    const int nt = worker_count(n, n_threads);
    if (nt == 1) { fn(size_t(0), n); return; }
    const size_t hc = std::min(n, heavy_cut);
    std::atomic<size_t> next_h{0}, next_l{hc};
    parallel_for(size_t(nt), nt, [&](size_t, size_t, int) {
      for (size_t i; (i = next_h.fetch_add(1, std::memory_order_relaxed)) < hc; ) fn(i, i + 1);
      for (size_t lo; (lo = next_l.fetch_add(light_blk, std::memory_order_relaxed)) < n; ) fn(lo, std::min(n, lo + light_blk));
    });
  }

  template <bool LOO> BridgeDelta bridge_intersection(const FastStats<LOO>& stats, const StateRef& base, const StateRef& source, uint32_t m_dep) const {
    BridgeDelta bd{};
    common_followers_full(base, source, [&](uint32_t, const StateRef& a, const StateRef& b) {
      const ExclNode* nd_a = nullptr;
      if (!stats.alive_ref(a, &nd_a)) return;
      if (const uint64_t x = uint64_t(stats.cstar_ref(LinkT(m_dep), a, nd_a)); x && stats.alive_ref(b)) bd.add(x, +1);
    });
    return bd;
  }

  struct BridgeBank {
    struct Cell {
      std::atomic<IdxT> base{0};
      IdxT source = 0;
      uint32_t depth = 0;
      BridgeDelta value{};
    };
    std::vector<std::array<Cell, 4>> sets;
    explicit BridgeBank(size_t limit) {
      size_t n = 1;
      while (n <= limit / 2) n *= 2;
      if (limit) sets = std::vector<std::array<Cell, 4>>(n);
    }
    template <class Compute> inline BridgeDelta get(size_t hash, IdxT a, IdxT b, uint32_t m_dep, Compute&& compute) {
      constexpr IdxT writing = std::numeric_limits<IdxT>::max();
      for (auto& cell : sets[hash & (sets.size() - 1)]) {
        IdxT tag = cell.base.load(std::memory_order_acquire);
        if (tag == a && cell.source == b && cell.depth == m_dep) return cell.value;
        if (!tag && cell.base.compare_exchange_strong(tag, writing, std::memory_order_relaxed)) {
          BridgeDelta res = compute();
          cell.source = b;
          cell.depth = m_dep;
          cell.value = res;
          cell.base.store(a, std::memory_order_release);
          return res;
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
      BridgeDelta global{}, folded{};
    };
    struct Bucket { Entry recent, heavy; };
    struct T0Entry {
      IdxT base = 0, source = 0;
      uint32_t depth = 0, doc = UINT32_MAX;
      BridgeDelta folded{};
    };
    std::vector<Bucket> rows;
    T0Entry t0_cache[1024]{};
    const BridgeDelta* first = nullptr;
    size_t doc = 0;
  };

  inline BridgeDelta fold_bridge_loo(
      const FastStats<true>& stats, IdxT a, IdxT b, uint32_t m_dep, BridgeDelta global_val, const ExclNode* na, const ExclNode* nb,
      uint32_t tok_a = UINT32_MAX, uint32_t tok_b = UINT32_MAX, uint64_t b_bloom = UINT64_MAX) const {
    const bool b_has = (nb && nb->dead_head >= 0), a_exact = (na && na->len == m_dep);
    const bool a_has = na && (a_exact ? (na->cstar_head >= 0) : (na->dead_head >= 0));
    if (!b_has && !a_has) return global_val;
    const FastStats<false> full{m, nullptr, n_states, active_vocab_cnt};
    BridgeDelta val = global_val;
    if (b_has) {
      for (int32_t e = nb->dead_head; e >= 0; e = stats.ex->dead_edges[size_t(e)].next) {
        const uint32_t y = stats.ex->dead_edges[size_t(e)].tok;
        uint32_t cs1_fast = 255u;
        const IdxT ay = (tok_a < m.V) ? m.ea_trans_r1_cs1(tok_a, a, y, cs1_fast) : m.trans_flat(a, y);
        if (!ay) continue;
        val.add((m_dep == 1u && cs1_fast < 255u) ? uint64_t(cs1_fast) : uint64_t(full.cstar(LinkT(m_dep), ay)), -1);
        if (!val.shared()) return val;
      }
    }
    if (a_has) {
      auto by_alive = [&](uint32_t y) -> bool {
        if (b_bloom != UINT64_MAX && !(b_bloom & (1ULL << ((y * 2654435761u) >> 26)))) return false;
        return stats.alive((tok_b < m.V) ? m.ea_trans_r1(tok_b, b, y) : m.trans_flat(b, y));
      };
      if (a_exact) {
        stats.ex->for_cstar_edges(*na, [&](uint32_t y, uint8_t bef_bk, uint8_t aft_bk) {
          if (by_alive(y)) { val.add(bef_bk, -1); val.add(aft_bk, +1); }
        });
      } else {
        stats.ex->for_dead_edges(*na, [&](uint32_t y) { if (by_alive(y)) val.add(1u, -1); });
      }
    }
    return val;
  }

  template <bool LOO> BridgeDelta bridge_delta_slow(
      const FastStats<LOO>& stats, const StateRef& ar, const StateRef& br, uint32_t m_dep, uint32_t t, BridgeMemo& memo,
      [[maybe_unused]] const ExclNode* known_na, [[maybe_unused]] bool has_na, [[maybe_unused]] uint32_t known_vi_b, [[maybe_unused]] bool has_vi_b,
      [[maybe_unused]] uint32_t tok_a, [[maybe_unused]] uint32_t tok_b, [[maybe_unused]] uint64_t b_bloom) const {
    if (!ar || !br) return {};
    if (ar.kind != StateRef::Node3 || br.kind != StateRef::Node3) return bridge_intersection(stats, ar, br, m_dep);
    const IdxT a = ar.a, b = br.a;
    if constexpr (!LOO) {
      if (!t && memo.first) return memo.first[m_dep - 1];
      if (memo.rows.empty()) {
        size_t buckets = 1;
        const size_t limit = memo.bank ? (n_states > 12000000 ? 8192 : 4096) : 8192;
        while (buckets < n_states && buckets < limit) buckets *= 2;
        memo.rows.resize(buckets);
      }
      const size_t hash = size_t(mix64((uint64_t(a) << 32) ^ uint64_t(b) ^ (uint64_t(m_dep) * 0x9e3779b97f4a7c15ULL)));
      auto& bucket = memo.rows[hash & (memo.rows.size() - 1)];
      auto match = [&](const auto& e) { return e.base == a && e.source == b && e.depth == m_dep; };
      auto& slot = match(bucket.heavy) ? bucket.heavy : bucket.recent;
      if (!match(slot)) {
        if (slot.cost > bucket.heavy.cost) bucket.heavy = slot;
        slot.cost = std::min(flat_deg(size_t(a)), flat_deg(size_t(b)));
        slot.base = a;
        slot.source = b;
        slot.depth = m_dep;
        slot.doc = SIZE_MAX;
        auto compute = [&] {
          return bridge_intersection(FastStats<false>{m, nullptr, n_states, active_vocab_cnt}, ar, br, m_dep);
        };
        slot.global = (memo.bank && slot.cost >= 8) ? memo.bank->get(hash, a, b, m_dep, compute) : compute();
      }
      return slot.global;
    } else {
      auto resolve_nb = [&]() -> const ExclNode* {
        return has_vi_b ? (known_vi_b != UINT32_MAX ? &stats.ex->nodes[known_vi_b] : nullptr) : stats.find_excl(b);
      };
      auto resolve_na = [&]() -> const ExclNode* { return has_na ? known_na : stats.find_excl(a); };
      if (!t && memo.first) {
        auto& te = memo.t0_cache[uint32_t(((uint64_t(a) * 2654435761ULL) ^ (uint64_t(b) * 2246822519ULL) ^ m_dep) >> 16) & 1023u];
        const uint32_t d32 = uint32_t(memo.doc);
        if (te.doc == d32 && te.base == a && te.source == b && te.depth == m_dep) return te.folded;
        const BridgeDelta res = fold_bridge_loo(stats, a, b, m_dep, memo.first[m_dep - 1], resolve_na(), resolve_nb(), tok_a, tok_b, b_bloom);
        te = {a, b, m_dep, d32, res};
        return res;
      }
      if (memo.rows.empty()) {
        size_t buckets = 1;
        const size_t limit = memo.bank ? (n_states > 12000000 ? 8192 : 4096) : 8192;
        while (buckets < n_states && buckets < limit) buckets *= 2;
        memo.rows.resize(buckets);
      }
      const size_t hash = size_t(mix64((uint64_t(a) << 32) ^ uint64_t(b) ^ (uint64_t(m_dep) * 0x9e3779b97f4a7c15ULL)));
      auto& bucket = memo.rows[hash & (memo.rows.size() - 1)];
      auto match = [&](const auto& e) { return e.base == a && e.source == b && e.depth == m_dep; };
      auto& slot = match(bucket.heavy) ? bucket.heavy : bucket.recent;
      if (!match(slot)) {
        if (slot.cost > bucket.heavy.cost) bucket.heavy = slot;
        slot.cost = std::min(flat_deg(size_t(a)), flat_deg(size_t(b)));
        slot.base = a;
        slot.source = b;
        slot.depth = m_dep;
        slot.doc = SIZE_MAX;
        auto compute = [&] {
          return bridge_intersection(FastStats<false>{m, nullptr, n_states, active_vocab_cnt}, ar, br, m_dep);
        };
        slot.global = (memo.bank && slot.cost >= 8) ? memo.bank->get(hash, a, b, m_dep, compute) : compute();
      }
      if (!slot.global.shared()) return slot.global;
      if (slot.doc == memo.doc) return slot.folded;
      slot.doc = memo.doc;
      slot.folded = fold_bridge_loo(stats, a, b, m_dep, slot.global, resolve_na(), resolve_nb());
      return slot.folded;
    }
  }

  template <bool LOO> [[gnu::always_inline]] inline BridgeDelta bridge_delta(
      const FastStats<LOO>& stats, const StateRef& ar, const StateRef& br, uint32_t m_dep, uint32_t t, BridgeMemo& memo,
      const ExclNode* known_na = nullptr, bool has_na = false, uint32_t known_vi_b = UINT32_MAX, bool has_vi_b = false,
      uint32_t tok_a = UINT32_MAX, uint32_t tok_b = UINT32_MAX, uint64_t b_bloom = UINT64_MAX) const {
    if (!t && memo.first && ar.kind == StateRef::Node3 && br.kind == StateRef::Node3) {
      const BridgeDelta gv = memo.first[m_dep - 1];
      if constexpr (!LOO) return gv;
      else {
        if (!gv.shared()) return gv;
        const ExclNode* nb = has_vi_b ? (known_vi_b != UINT32_MAX ? &stats.ex->nodes[known_vi_b] : nullptr) : stats.find_excl(br.a);
        const ExclNode* na = has_na ? known_na : stats.find_excl(ar.a);
        if (!(nb && nb->dead_head >= 0) && !(na && ((na->len == m_dep) ? (na->cstar_head >= 0) : (na->dead_head >= 0)))) return gv;
      }
    }
    return bridge_delta_slow<LOO>(stats, ar, br, m_dep, t, memo, known_na, has_na, known_vi_b, has_vi_b, tok_a, tok_b, b_bloom);
  }

  void prepare_contexts(CandidateIndex& splits, int n_threads) const {
    const FastStats<false> full{m, nullptr, n_states, active_vocab_cnt};
    const size_t n = splits.offsets[splits.size];
    splits.pair_dst.assign(n, StateRef{});
    splits.suffix_dst.assign(n, StateRef{});
    splits.first.assign(n, BridgeDelta{});
    splits.full_B_dst.assign(splits.size, StateRef{});
    splits.prefix_dst.assign(n, StateRef{});
    splits.t0_merge.assign(splits.size, MergeRowDelta{});
    parallel_lpt2(splits.size, std::min(splits.size, size_t(n_threads) * 32), 64, n_threads, [&](size_t lo, size_t hi) {
      for (size_t c = lo; c < hi; ++c) {
        const IdxT src_id = splits.root[c];
        if (!src_id) continue;
        const StateRef source = ref_of(src_id);
        const uint32_t start = splits.offsets[c], k = splits.length(c);
        const uint32_t* seq = splits.sequence(c);
        StateRef pv = root_ref_of(seq[0]);
        splits.prefix_dst[start] = pv;
        for (uint32_t j = 1; j < k; ++j) {
          if (const StateRef prev = root_ref_of(seq[j - 1])) splits.pair_dst[start + j] = full.next_ref(prev, seq[j]);
          pv = pv ? full.next_ref(pv, seq[j]) : StateRef{};
          splits.prefix_dst[start + j] = pv;
        }
        for (uint32_t m_dep = 1; m_dep < k; ++m_dep) {
          const uint32_t slot = start + m_dep - 1;
          const StateRef suffix = full.walk_ref(StateRef{IdxT(0), IdxT(0), StateRef::Node3}, seq + (k - m_dep), m_dep);
          splits.suffix_dst[slot] = suffix;
          if (suffix.kind == StateRef::Node3 && source.kind == StateRef::Node3) splits.first[slot] = bridge_intersection(full, suffix, source, m_dep);
        }
        const StateRef fb = (k == 2u) ? splits.pair_dst[start + 1] : walk_full(StateRef{IdxT(0), IdxT(0), StateRef::Node3}, seq, k);
        splits.full_B_dst[c] = fb;
        if (fb.kind == StateRef::Node3 && uint32_t(m.flat_len(size_t(fb.a))) == k && source.kind == StateRef::Node3) {
          MergeRowDelta md{};
          md.valid = 1;
          common_followers_full(fb, source, [&](uint32_t, const StateRef& a_dst, const StateRef& w_dst) {
            const uint32_t c1 = uint32_t(full.cstar_ref(LinkT(k), a_dst, nullptr)), c2 = uint32_t(full.cstar_ref(1, w_dst, nullptr));
            if (!c1 || !c2) return;
            const uint32_t cm = c1 + c2;
            --md.db[c1 < 3u ? c1 - 1u : 2u];
            --md.db[c2 < 3u ? c2 - 1u : 2u];
            ++md.db[cm < 3u ? cm - 1u : 2u];
          });
          splits.t0_merge[c] = md;
        }
      }
    });
  }

  void build_cand_hot(CandidateIndex& splits, int n_threads) const {
    const FastStats<false> full{m, nullptr, n_states, active_vocab_cnt};
    const size_t n_cands = splits.size;
    splits.hot.resize(n_cands);
    splits.rw_bloom.assign(n_cands, UINT64_MAX);
    std::vector<uint32_t> ext3_map(n_cands, UINT32_MAX);
    uint32_t n_ext3 = 0;
    for (size_t c = 0; c < n_cands; ++c) if (splits.root[c] && splits.length(c) >= 3u) ext3_map[c] = n_ext3++;
    splits.ext3.resize(n_ext3);
    const uint64_t av_full = active_vocab_cnt;
    parallel_for(n_cands, n_threads, [&](size_t lo, size_t hi, int) {
      auto make_int_aff = [&](IdxT node, uint32_t dep, const StateRef& dst, uint32_t inc, uint32_t ex_ov, bool w_in_b, bool& needs_av) -> Affine {
        Row r = full.node_cont_n3(node, dep, nullptr).row;
        const uint32_t cnt = dst ? uint32_t(full.cstar_ref(LinkT(dep), dst, nullptr)) : 0u;
        const uint32_t ov = (!w_in_b && inc) ? std::min({cnt, inc, ex_ov}) : (needs_av = (cnt && inc), est_cap(cnt, inc, av_full));
        const uint32_t merged = uint32_t(int64_t(cnt) + int64_t(inc) - int64_t(ov));
        r.merge_replace(cnt, 0u, merged);
        return r.total ? r.layer(merged, m.discounts.at(dep + 1u, Discounts::rbin(r.total))) : Affine{};
      };
      for (size_t c = lo; c < hi; ++c) {
        CandHot ch{};
        const IdxT rw = splits.root[c];
        if (!rw) { splits.hot[c] = ch; continue; }
        const uint32_t w = splits.words[c], off = splits.offsets[c], len_b = splits.length(c);
        const uint32_t* seq = splits.sequence(c);
        ch.w = w;
        ch.a0 = seq[0];
        ch.a1 = seq[1];
        ch.a_last = seq[len_b - 1u];
        ch.len_b = uint16_t(len_b);
        ch.rw_cs = m.root_cs[w];
        ch.r_a0 = m.root_trans[ch.a0];
        ch.r_last = m.root_trans[ch.a_last];
        const StateRef pair01_v = splits.pair_dst[off + 1u];
        ch.pair01_a = pair01_v.a;
        ch.pair01_b = pair01_v.b;
        ch.pair01_kind = uint8_t(pair01_v.kind);
        ch.rcs_a0 = m.root_cs[ch.a0];
        ch.rcs_a1 = m.root_cs[ch.a1];
        const BridgeDelta f0 = splits.first[off];
        ch.f0_m1 = int32_t(f0.m1);
        ch.f0_m2 = int32_t(f0.m2);
        ch.f0_m3 = int32_t(f0.m3);
        ch.exact_ov_a0 = splits.exact_ov_a0[c];
        ch.exact_ov_a0a1 = splits.exact_ov_a0a1[c];
        ch.exact_dT_total = splits.exact_dT_total[c];
        uint8_t fl = (splits.w_in_B[c] ? CandHot::kWInB : 0) | (splits.t0_merge[c].valid ? CandHot::kT0MergeValid : 0) |
                     (!splits.ov_off.empty() && splits.ov_off[c] < splits.ov_off[c + 1] ? CandHot::kHasOv : 0);
        const bool w_in_b = (fl & CandHot::kWInB) != 0;
        if (ch.a_last != ch.a0 && ch.r_a0 && size_t(ch.r_a0) < n_states && (!pair01_v || pair01_v.kind == StateRef::Node3)) {
          bool nav = false;
          ch.int1_aff = make_int_aff(ch.r_a0, 1u, pair01_v, ch.rw_cs, ch.exact_ov_a0a1, w_in_b, nav);
          fl |= CandHot::kInt1Valid | (nav ? CandHot::kInt1NeedsAv0 : 0);
        }
        if (len_b >= 3u) {
          const uint32_t ei = ext3_map[c], a2 = seq[2], ov012 = splits.exact_ov_a0a1a2[c];
          ch.ext3_idx = ei;
          StateRef p01_c2 = pair01_v;
          if (p01_c2.kind == StateRef::Node3) p01_c2.a = m.clamp_len_flat(p01_c2.a, 2u);
          const StateRef v3 = p01_c2 ? full.next_ref(p01_c2, a2) : StateRef{}, suf2 = splits.suffix_dst[off + 1u];
          CandExt3 ext{{}, {}, p01_c2, splits.pair_dst[off + 2u], v3, m.root_trans[ch.a1], a2, m.root_cs[a2], ov012};
          if (!p01_c2) {
            if (ch.rw_cs) {
              Row r{};
              r.add(ch.rw_cs);
              ext.int2_aff = r.layer(ch.rw_cs, m.discounts.at(3u, Discounts::rbin(ch.rw_cs)));
            }
            fl |= CandHot::kInt2Valid;
          } else if (!(p01_c2.kind == StateRef::Node3 && suf2.kind == StateRef::Node3 && p01_c2.a == suf2.a) &&
                     p01_c2.kind == StateRef::Node3 && (!v3 || v3.kind == StateRef::Node3)) {
            bool nav = false;
            ext.int2_aff = make_int_aff(p01_c2.a, 2u, v3, ch.rw_cs, ov012, w_in_b, nav);
            fl |= CandHot::kInt2Valid | (nav ? CandHot::kInt2NeedsAv0 : 0);
          }
          if (ch.a1 != ch.a0 && ch.a1 != ch.a_last && ext.r_a1 && size_t(ext.r_a1) < n_states &&
              (!ext.pair12 || ext.pair12.kind == StateRef::Node3) && (!v3 || v3.kind == StateRef::Node3)) {
            Row r = full.node_cont_n3(ext.r_a1, 1u, nullptr).row;
            const uint32_t cnt = ext.pair12 ? uint32_t(full.cstar_ref(1, ext.pair12, nullptr)) : 0u, merged = cnt + 1u - uint32_t(v3.valid());
            r.merge_replace(cnt, 0u, merged);
            if (r.total) ext.int2_m1_aff = r.layer(merged, m.discounts.at(2u, Discounts::rbin(r.total)));
            fl |= CandHot::kInt2M1Valid;
          }
          splits.ext3[ei] = ext;
        }
        ch.flags = fl;
        ch.rw_node = rw;
        ch.ov_bloom = splits.ov_bloom.empty() ? 0ULL : splits.ov_bloom[c];
        if (ch.r_last && size_t(ch.r_last) < n_states) {
          const auto ci_rl = full.node_cont_n3(ch.r_last, 1u, nullptr);
          ch.r_last_row = ci_rl.row;
          ch.r_last_deg = ci_rl.degree;
        }
        if (size_t(rw) < n_states && !m.node_is_inline(size_t(rw)) && flat_deg(size_t(rw)) <= 24u) {
          uint64_t bm = 0ULL;
          m.for_non_sep_edges(rw, [&](uint32_t y, IdxT) { bm |= (1ULL << ((y * 2654435761u) >> 26)); });
          splits.rw_bloom[c] = bm;
        }
        splits.hot[c] = ch;
      }
    });
  }

  // ---- [6.5] StepOut/StepTrace & Forward LOO / Non-LOO Step Kernels ----
  struct Up1Slot {
    Affine upper{};
    uint32_t wdeg = 0, wz = 0;
  };

  template <uint32_t H> struct StepOutT {
    Prediction tail[H]{};
    Up1Slot up[H]{};
    Affine up2[H]{};
    IdxT anc_v[H + 1]{};
    Row f1_row{};
    uint32_t f1_c = 0, st_l = 0;
    std::conditional_t<Ext, std::array<ClsTailRec, H>, EmptyField> cls_tail{};
    std::conditional_t<Ext, double, EmptyField> cls_base0{};
    inline Up1Slot upper_at(uint32_t t) const { return t < st_l ? up[t] : Up1Slot{}; }
    inline Affine upper2_at(uint32_t t) const { return t < st_l ? up2[t] : Affine{}; }
  };

  template <uint32_t H> struct StepTraceT {
    StepOutT<H>& out;
    bool need_up2 = false;
    Affine tail_lay[H + 1], sh_lay[H + 1], sh2_lay[H + 1];
    uint32_t tail_mask = 0, sh_mask = 0, src_deg[H + 1];
    uint8_t src_hit[H + 1];
    Affine top_sh{}, top_sh2{};
    explicit StepTraceT(StepOutT<H>& o, bool nu2, uint32_t sl) : out(o), need_up2(nu2) {
      out.st_l = sl;
      out.f1_row = {};
      out.f1_c = 0;
      for (uint32_t d = 1, d_hi = std::min(sl, H); d <= d_hi; ++d) {
        out.anc_v[d] = 0;
        src_deg[d] = 0;
        src_hit[d] = 0;
      }
      if constexpr (Ext) { for (uint32_t d = 0; d < H; ++d) out.cls_tail[d] = {}; out.cls_base0 = 0.0; }
    }
    inline void record_layer(uint32_t d, Affine orig, Affine shifted, Affine shifted2) {
      if (d <= H) {
        tail_lay[d] = orig;
        tail_mask |= (1u << d);
        sh_lay[d] = shifted;
        if (need_up2) sh2_lay[d] = shifted2;
        sh_mask |= (1u << d);
      } else {
        top_sh.append(shifted.direct, shifted.keep);
        if (need_up2) top_sh2.append(shifted2.direct, shifted2.keep);
      }
    }
    inline void record_source(uint32_t d, uint32_t deg, bool hit) {
      if (d >= 1 && d <= H) { src_deg[d] = deg; src_hit[d] = hit ? 1u : 0u; }
    }
    inline void record_interval(const Discounts& disc, uint32_t lo, uint32_t hi, uint32_t deg, bool hit, bool sh_hit, bool src_h) {
      if (!deg || lo > hi) return;
      const size_t rb = Discounts::rbin(deg);
      const double inv_deg = fast_inv_u32(deg);
      if (hi > H) {
        const uint32_t top_lo = std::max(lo, H + 1u);
        const double ps = disc.product(top_lo + 1u, hi + 1u, rb);
        top_sh.append(sh_hit ? (1.0 - ps) * inv_deg : 0.0, ps);
        if (need_up2) {
          const double ps2 = disc.product(top_lo + 2u, hi + 2u, rb);
          top_sh2.append(sh_hit ? (1.0 - ps2) * inv_deg : 0.0, ps2);
        }
      }
      for (uint32_t d = std::min(hi, H); d >= lo; --d) {
        const double g = disc.at(d + 1u, rb)[0], gs = disc.up_step(d + 1u, hi + 1u, rb);
        Affine lay_s2{};
        if (need_up2) {
          const double gs2 = disc.up_step(d + 2u, hi + 2u, rb);
          lay_s2 = {sh_hit ? (1.0 - gs2) * inv_deg : 0.0, gs2};
        }
        record_layer(d, {hit ? (1.0 - g) * inv_deg : 0.0, g}, {sh_hit ? (1.0 - gs) * inv_deg : 0.0, gs}, lay_s2);
        record_source(d, deg, src_h);
        if (d == 1) break;
      }
    }
    inline void finish(uint32_t st_l, double base_q0, uint32_t max_t, [[maybe_unused]] double base_cls = 0.0, [[maybe_unused]] bool cls_on = false) const {
      const uint32_t lim_t = std::min(max_t + 1u, H), t_hi = std::min(st_l + 1u, lim_t);
      double p = (Ext && cls_on) ? base_cls : base_q0, bk = 1.0;
      out.tail[0] = {base_q0, bk};
      if constexpr (Ext) out.cls_base0 = base_cls;
      for (uint32_t d = 1; d < t_hi; ++d) {
        if (tail_mask & (1u << d)) {
          const auto& l = tail_lay[d];
          p = l.direct + l.keep * p;
          bk *= l.keep;
        }
        out.tail[d] = {p, bk};
      }
      for (uint32_t d = t_hi; d < lim_t; ++d) out.tail[d] = {p, bk};
      if (const uint32_t u_lim = std::min(st_l, H); u_lim > 0) {
        Affine cur_sh = top_sh, cur_sh2 = top_sh2;
        for (uint32_t t = u_lim; t-- > 0; ) {
          if (sh_mask & (1u << (t + 1u))) {
            cur_sh.append(sh_lay[t + 1u].direct, sh_lay[t + 1u].keep);
            if (need_up2) cur_sh2.append(sh2_lay[t + 1u].direct, sh2_lay[t + 1u].keep);
          }
          out.up[t] = {cur_sh, src_deg[t + 1u], src_hit[t + 1u]};
          if (need_up2) out.up2[t] = cur_sh2;
        }
      }
    }
  };

  static constexpr uint32_t kCacheHorizon = 8u;
  using StepOut = StepOutT<kDeleteHorizon>;
  using StepTrace = StepTraceT<kDeleteHorizon>;
  struct CurStep {
    IdxT v = 0;
    uint32_t k = 0, floor = 0, deg = 0, cw = 0, par_cs = 0;
    Row row{};
    StateRef src_dst{};
    bool hit_w = false, longest = false;
  };

  struct CurStepCache {
    CurStep s[16]{};
    uint32_t n = 0;
  };

  struct LayerRec { double a, g; };
  struct HotFrame {
    IdxT v, dst;
    uint64_t e_slot;
    uint32_t tot, c, layer_idx, k;
    uint8_t dst_kind, is_inl, same_doc_p2, has_slot;
    double keep_before, sd, a, g;
  };

  struct CaptureBuf {
    static constexpr uint32_t kMaxL = 128, kMaxF = 64;
    LayerRec layers[kMaxL];
    HotFrame frames[kMaxF];
    uint32_t nl = 0, nf = 0;
    std::conditional_t<Ext, ClsFrameRec[kMaxF], EmptyField> cls_frames{};
    inline void clear() { nl = 0; nf = 0; }
    inline void push_layer(double a, double g) { if (nl < kMaxL) layers[nl++] = {a, g}; }
  };

  template <bool RecordTrace, int EmitMode = 0, uint32_t H = kDeleteHorizon> Prediction score_step_fast_loo(
      const FastStats<true>& stats, const ExclTable& ex, typename CM::LooWalkState& ws,
      uint32_t i, uint32_t w, [[maybe_unused]] uint32_t prev_w, FoldTotals totals, StepOutT<H>* step_out,
      [[maybe_unused]] uint32_t max_t, [[maybe_unused]] bool need_up2,
      CurStepCache* cur_cache, CaptureBuf& cap, double& base_out, uint32_t& c_emp0_out,
      [[maybe_unused]] const uint8_t* node_act = nullptr, [[maybe_unused]] const IdxT* u_raw_ptr = nullptr,
      [[maybe_unused]] const uint32_t* doc = nullptr, [[maybe_unused]] const ClassFold* cfold = nullptr,
      [[maybe_unused]] DocClsCache* dcc = nullptr, [[maybe_unused]] ClsBottomEval* cls_bot_out = nullptr) const {
    if constexpr (EmitMode != 2) { cap.clear(); } if (cur_cache) cur_cache->n = 0;
    if (i == 0) {
      const IdxT r = m.root_trans[w];
      const uint64_t cnt = r ? uint64_t(m.occ_any(r)) : 0ULL;
      c_emp0_out = uint32_t(cnt > ex.doc0_cnt ? cnt - ex.doc0_cnt : 0ULL);
      const double p_emp = m.empirical_base(double(c_emp0_out), double(totals.tokens));
      base_out = p_emp;
      m.advance_loo_walk_state(ex, ws, 0u);
      return {p_emp, 1.0};
    }
    if constexpr (EmitMode == 0) { if (prev_w < m.V) m.ea_prefetch_r1(prev_w, w); }
    Affine chain;
    const uint32_t st_l = (ws.prev_leaf_live && ws.prev_l_leaf > ws.l_rep) ? ws.prev_l_leaf : ws.l_rep;
    using TraceT = std::conditional_t<RecordTrace, StepTraceT<H>, int>;
    TraceT trace = [&]() {
      if constexpr (RecordTrace) return StepTraceT<H>(*step_out, need_up2, st_l);
      else return 0;
    }();
    const ExclNode* nds = ex.nodes.data();
    struct FastLooVis {
      const PerturbTurboEngine& eng;
      const CM& m;
      const FastStats<true>& stats;
      const ExclNode* nds;
      Affine& chain;
      CaptureBuf& cap;
      CurStepCache* cur_cache;
      StepOutT<H>* step_out;
      TraceT& trace;
      const uint8_t* node_act;
      bool need_up2;
      uint32_t i, w, prev_w;
      const uint32_t* doc;
      const ClassFold* cfold;
      [[gnu::always_inline]] void push_cc(const typename CM::LooStepHit& h, uint32_t fl, uint32_t cw, uint32_t pcs, Row rw_v, bool lng) const {
        if (cur_cache && cur_cache->n < 16u)
          cur_cache->s[cur_cache->n++] = {h.v, h.k, fl, h.deg, cw, pcs, rw_v, h.live ? (h.via_p2 ? StateRef::make_leaf(size_t(h.par_i)) : StateRef::make_node3(h.dst_n3)) : StateRef{}, h.live, lng};
      }
      [[gnu::always_inline]] void on_leaf(uint32_t lo, uint32_t hi, bool live, size_t next_pos) const {
        const Affine ul = eval_unif_interval(m.discounts, lo, hi, 1u, live);
        if constexpr (EmitMode != 2) cap.push_layer(ul.direct, ul.keep);
        chain.append(ul);
        if constexpr (RecordTrace) trace.record_interval(m.discounts, lo, hi, 1u, live, live, live && stats.live_leaf(next_pos));
      }
      [[gnu::always_inline]] void on_node(IdxT v, uint32_t lo, uint32_t k) const {
        if constexpr (RecordTrace) for (uint32_t d = lo, d_hi = std::min(k, H); d <= d_hi; ++d) step_out->anc_v[d] = v;
      }
      [[gnu::always_inline]] void on_cont(const typename CM::LooStepHit& h) const {
        if (!h.tot) {
          if constexpr (RecordTrace) if (h.k <= H) trace.record_source(h.k, h.deg, h.live);
          return;
        }
        const size_t rb = Discounts::rbin(h.tot);
        const uint32_t b0 = pos_u32(h.vnd.b0_loo), b1 = pos_u32(h.vnd.b1_loo), b2 = pos_u32(h.vnd.b2_loo);
        const double invT = fast_inv_u32(h.tot);
        double sd = 0.0;
        const Affine lay = eval_cont_layer(m.discounts.at(h.k + 1u, rb), h.c, b0, b1, b2, invT, &sd);
        ClsLayerMod cmod{};
        uint64_t cls_es = UINT64_MAX;
        if constexpr (Ext) {
          if (eng.use_cls && !h.vnd.is_inl && i > h.k && lay.keep < 1.0 - 1e-15)
            cmod = eng.template query_cls_layer_fold<true>(h.v, h.k, doc[i - h.k - 1u], prev_w, w, UINT64_MAX, h.live, cfold, &cls_es);
        }
        const Affine lay_eff = (Ext && eng.use_cls) ? apply_cls_mod(lay, cmod) : lay;
        if constexpr (EmitMode != 2) if (cap.nl < CaptureBuf::kMaxL) {
          const uint32_t li = cap.nl++;
          cap.layers[li] = {lay_eff.direct, lay_eff.keep};
          const uint8_t af = (EmitMode == 1) ? node_act[h.vi] : 0u;
          if ((EmitMode == 0 || af) && cap.nf < CaptureBuf::kMaxF) {
            const uint8_t dk = (EmitMode == 0 || (af & 2u)) ? ((h.target_vi != UINT32_MAX) ? 0u : ((h.par_i != CM::kNoPar && h.l2_raw_i >= h.vnd.len + 1u) ? 1u : 2u)) : 2u;
            const uint8_t hslot = (Ext && EmitMode == 0 && eng.use_cls && dk != 1u && cls_es != UINT64_MAX && !(cls_es & CM::kInlineSlotFlag)) ? 1u : 0u;
            const uint32_t fi = cap.nf++;
            cap.frames[fi] = {h.v, h.dst_n3, hslot ? cls_es : UINT64_MAX, h.tot, h.c, li, h.k, dk, h.vnd.is_inl, uint8_t(dk == 1u && !h.par_i_cross), EmitMode == 1 ? af : hslot, chain.keep, sd, lay.direct, lay.keep};
            if constexpr (Ext) if (eng.use_cls) cap.cls_frames[fi] = {cmod.omega, cmod.Q_cls, cmod.E_tau, uint8_t(cmod.active)};
          }
        }
        push_cc(h, h.vnd.parent_len, h.c, h.vnd.cstar_full > h.vnd.d_cstar ? h.vnd.cstar_full - h.vnd.d_cstar : 0u, Row{h.tot, {b0, b1, b2}}, true);
        chain.append(lay_eff);
        if constexpr (RecordTrace) {
          if (h.k == 1u) { step_out->f1_row = Row{h.tot, {b0, b1, b2}}; step_out->f1_c = h.c; }
          if constexpr (Ext) {
            if (eng.use_cls && h.k < H && !h.vnd.is_inl) step_out->cls_tail[h.k] = {lay, h.v, cls_es, prev_w, uint8_t(h.live), 1u};
          }
          const Affine lay_sh_w = (h.k + 1u < Discounts::k_ord) ? eval_cont_layer(m.discounts.at(h.k + 2u, rb), h.c, b0, b1, b2, invT) : lay;
          const Affine lay_sh2_w = need_up2 ? ((h.k + 2u < Discounts::k_ord) ? eval_cont_layer(m.discounts.at(h.k + 3u, rb), h.c, b0, b1, b2, invT) : lay_sh_w) : lay;
          const Affine lay_sh = (Ext && eng.use_cls) ? apply_cls_mod(lay_sh_w, cmod) : lay_sh_w;
          const Affine lay_sh2 = (Ext && eng.use_cls && need_up2) ? apply_cls_mod(lay_sh2_w, cmod) : lay_sh2_w;
          trace.record_layer(h.k, lay_eff, lay_sh, lay_sh2);
          if (h.k <= H) trace.record_source(h.k, h.deg, h.live);
        }
      }
      [[gnu::always_inline]] void on_non_cont(const typename CM::LooStepHit& h) const {
        push_cc(h, h.lo - 1u, 0u, 1u, Row{}, false);
      }
      [[gnu::always_inline]] void on_unif(uint32_t lo, uint32_t hi, const typename CM::LooStepHit& h) const {
        const Affine ul = eval_unif_interval(m.discounts, lo, hi, h.deg, h.live);
        if constexpr (EmitMode != 2) cap.push_layer(ul.direct, ul.keep);
        chain.append(ul);
        if constexpr (RecordTrace) {
          bool sh_hit = false;
          if (h.live) sh_hit = h.via_p2 ? (size_t(h.par_i) != size_t(h.k))
            : (h.target_vi != UINT32_MAX ? ((nds[h.target_vi].len != h.k + 1u) || (nds[h.target_vi].cstar_full > nds[h.target_vi].d_cstar)) : true);
          trace.record_interval(m.discounts, lo, hi, h.deg, h.live, sh_hit, h.live);
        }
      }
    };
    auto get_u_raw = [&]() __attribute__((always_inline)) -> IdxT {
      if constexpr (EmitMode == 0) return ex.doc_u_raw[i];
      else return u_raw_ptr ? u_raw_ptr[i] : m.cached_rep.at(ex.e_beg + i);
    };
    m.template walk_loo_rep_step<true>(ex, ws, i, w, nullptr, get_u_raw,
        FastLooVis{*this, m, stats, nds, chain, cap, cur_cache, step_out, trace, node_act, need_up2, i, w, prev_w, doc, cfold});
    const uint32_t rcs_v = ex.lost_c1 ? ex.get_uni_cs_loo(w) : 0u;
    const double base = m.continuation_base(rcs_v ? rcs_v - 1u : m.root_cs[w], totals.continuations);
    if constexpr (Ext) {
      if (use_cls) {
        const ClsBottomEval bev = eval_cls_bottom_t<true>(base, prev_w, w, cfold, dcc);
        if (cls_bot_out) *cls_bot_out = bev;
        base_out = bev.base_cls;
        if constexpr (RecordTrace) trace.finish(st_l, base, max_t, bev.base_cls, true);
        m.advance_loo_walk_state(ex, ws, i);
        return {chain.apply(bev.base_cls), chain.keep};
      }
    }
    base_out = base;
    if constexpr (RecordTrace) trace.finish(st_l, base, max_t);
    m.advance_loo_walk_state(ex, ws, i);
    return {chain.apply(base), chain.keep};
  }

  template <bool RecordTrace, uint32_t H, bool Sparse = false> Prediction score_step_cache_nonloo(
      const FastStats<false>& stats, Cursor& st, uint32_t i, uint32_t w, FoldTotals totals,
      StepOutT<H>* step_out, [[maybe_unused]] uint32_t max_t, [[maybe_unused]] bool need_up2, CaptureBuf& cap,
      double& base_out, uint32_t& c_emp0_out, [[maybe_unused]] const uint64_t* act_v2_bp = nullptr,
      const uint32_t* doc = nullptr, [[maybe_unused]] ClsBottomEval* cls_bot_out = nullptr) const {
    cap.clear();
    const typename CM::template Statistics<false> cm_full{m, nullptr};
    if (i == 0u) {
      const IdxT r = m.root_trans[w];
      const uint64_t cnt = r ? uint64_t(m.occ_any(r)) : 0ULL;
      c_emp0_out = uint32_t(cnt);
      const double p_emp = m.empirical_base(double(cnt), double(totals.tokens));
      base_out = p_emp;
      st = m.init_cursor(w);
      return {p_emp, 1.0};
    }
    [[maybe_unused]] const uint32_t prev_w = doc ? doc[i - 1u] : m.V;
    Affine chain;
    const uint32_t st_l = st.l;
    std::conditional_t<RecordTrace, StepTraceT<H>, int> trace = [&]() {
      if constexpr (RecordTrace) return StepTraceT<H>(*step_out, need_up2, st_l);
      else return 0;
    }();
    uint32_t k = st.l;
    if (st.in_leaf && k > st.l2) {
      if (const uint32_t next_leaf = st.leaf_next(m); next_leaf < m.V) {
        const bool live = (w == next_leaf);
        const double prod = m.discounts.product(st.l2 + 1u, k, 0);
        cap.push_layer(live ? (1.0 - prod) : 0.0, prod);
        chain.append_interval(prod, 1u, live);
        if constexpr (RecordTrace) trace.record_interval(m.discounts, st.l2 + 1u, k, 1u, live, live, live);
      }
      k = st.l2;
    }
    if (st.in_p2 && k > st.l3) {
      const uint32_t fl = st.l3;
      const StateRef p2r = StateRef::make_p2(st.p2_a, st.p2_b);
      const bool longest = (st.p2_a < size_t(k) || st.p2_b < size_t(k) || m.corpus_at(st.p2_a - size_t(k)) != m.corpus_at(st.p2_b - size_t(k)));
      const uint32_t hi = k - uint32_t(longest);
      const auto ci = stats.node_cont(p2r, k);
      const auto ed = stats.edge(p2r, k, w, longest);
      if (longest && ci.row.total) {
        const size_t rb = Discounts::rbin(ci.row.total);
        const Affine lay = ci.row.layer(ed.count, m.discounts.at(k + 1u, rb));
        cap.push_layer(lay.direct, lay.keep);
        chain.append(lay.direct, lay.keep);
        if constexpr (RecordTrace) {
          if (k == 1u) { step_out->f1_row = ci.row; step_out->f1_c = ed.count; }
          const Affine lay_sh = (k + 1u < Discounts::k_ord) ? ci.row.layer(ed.count, m.discounts.at(k + 2u, rb)) : lay;
          const Affine lay_sh2 = need_up2 ? ((k + 2u < Discounts::k_ord) ? ci.row.layer(ed.count, m.discounts.at(k + 3u, rb)) : lay_sh) : lay;
          trace.record_layer(k, lay, lay_sh, lay_sh2);
          if (k <= H) trace.record_source(k, ci.degree, ed.dst.valid());
        }
      } else if constexpr (RecordTrace) { if (k <= H) trace.record_source(k, ci.degree, ed.dst.valid()); }
      if (hi > fl && ci.degree) {
        const double prod = m.discounts.product(fl + 1u, hi, Discounts::rbin(ci.degree));
        cap.push_layer(ed.dst ? (1.0 - prod) * fast_inv_u32(ci.degree) : 0.0, prod);
        chain.append_interval(prod, ci.degree, ed.dst.valid());
        if constexpr (RecordTrace) trace.record_interval(m.discounts, fl + 1u, hi, ci.degree, ed.dst.valid(), ed.dst.valid(), ed.dst.valid());
      }
      k = fl;
    }
    for (IdxT v = st.v3; k && v; ) {
      IdxT link = 0;
      uint32_t vlen = 0;
      m.node_link_and_len(size_t(v), link, vlen);
      const uint32_t fl = uint32_t(m.flat_len(size_t(link)));
      const bool is_cont = (vlen == k);
      const uint32_t hi = is_cont ? (k - 1u) : k;
      if constexpr (RecordTrace) for (uint32_t d = fl + 1u, d_hi = std::min(k, H); d <= d_hi; ++d) step_out->anc_v[d] = v;
      const auto ci = flat_cont_n3(m, v, k);
      const IdxT raw_dst = m.trans_flat(v, w);
      const StateRef dref = ref_of(raw_dst);
      const bool live = dref.valid();
      if (is_cont) {
        if (const uint32_t tot = ci.row.total) {
          const size_t rb = Discounts::rbin(tot);
          const uint32_t c = live ? uint32_t(stats.cstar_ref(LinkT(k), dref)) : 0u;
          const D3& D = m.discounts.at(k + 1u, rb);
          const double sd = ci.row.returned(D), invT = fast_inv_u32(tot);
          const Affine lay{c ? std::max(double(c) - disc_of(c, D), 0.0) * invT : 0.0, std::min(1.0, sd * invT)};
          const uint8_t is_inl = uint8_t(m.node_is_inline(size_t(v)));
          ClsLayerMod cmod{};
          uint64_t cls_es = UINT64_MAX;
          if constexpr (Ext) {
            if (use_cls && !is_inl && i > k && lay.keep < 1.0 - 1e-15 && doc)
              cmod = query_cls_layer_fold<false>(v, k, doc[i - k - 1u], prev_w, w, UINT64_MAX, live, nullptr, &cls_es);
          }
          const Affine lay_eff = (Ext && use_cls) ? apply_cls_mod(lay, cmod) : lay;
          if (cap.nl < CaptureBuf::kMaxL) {
            const uint32_t li = cap.nl++;
            cap.layers[li] = {lay_eff.direct, lay_eff.keep};
            const uint8_t af = Sparse ? uint8_t((act_v2_bp[size_t(v) >> 5] >> ((size_t(v) & 31) << 1)) & 3ULL) : 0u;
            if ((!Sparse || af) && cap.nf < CaptureBuf::kMaxF) {
              const uint8_t dkind = (!raw_dst) ? 2u : ((size_t(raw_dst) < n_states) ? 0u : ((size_t(raw_dst) < m.leaf_base) ? 1u : 2u));
              const uint8_t hslot = (Ext && !Sparse && use_cls && dkind != 1u && cls_es != UINT64_MAX && !(cls_es & CM::kInlineSlotFlag)) ? 1u : 0u;
              const uint32_t fi = cap.nf++;
              cap.frames[fi] = {v, (dkind == 0u) ? raw_dst : IdxT(0), hslot ? cls_es : UINT64_MAX, tot, c, li, k, dkind, is_inl, 0u, Sparse ? af : hslot, chain.keep, sd, lay.direct, lay.keep};
              if constexpr (Ext) if (use_cls) cap.cls_frames[fi] = {cmod.omega, cmod.Q_cls, cmod.E_tau, uint8_t(cmod.active)};
            }
          }
          chain.append(lay_eff.direct, lay_eff.keep);
          if constexpr (RecordTrace) {
            if (k == 1u) { step_out->f1_row = ci.row; step_out->f1_c = c; }
            if constexpr (Ext) {
              if (use_cls && k < H && !is_inl) step_out->cls_tail[k] = {lay, v, cls_es, prev_w, uint8_t(live), 1u};
            }
            const Affine lay_sh_w = (k + 1u < Discounts::k_ord) ? ci.row.layer(c, m.discounts.at(k + 2u, rb)) : lay;
            const Affine lay_sh2_w = need_up2 ? ((k + 2u < Discounts::k_ord) ? ci.row.layer(c, m.discounts.at(k + 3u, rb)) : lay_sh_w) : lay;
            const Affine lay_sh = (Ext && use_cls) ? apply_cls_mod(lay_sh_w, cmod) : lay_sh_w;
            const Affine lay_sh2 = (Ext && use_cls && need_up2) ? apply_cls_mod(lay_sh2_w, cmod) : lay_sh2_w;
            trace.record_layer(k, lay_eff, lay_sh, lay_sh2);
            if (k <= H) trace.record_source(k, ci.degree, live);
          }
        } else if constexpr (RecordTrace) { if (k <= H) trace.record_source(k, ci.degree, live); }
      }
      if (fl + 1u <= hi && ci.degree) {
        const double prod = m.discounts.product(fl + 1u, hi, Discounts::rbin(ci.degree));
        cap.push_layer(live ? (1.0 - prod) * fast_inv_u32(ci.degree) : 0.0, prod);
        chain.append_interval(prod, ci.degree, live);
        if constexpr (RecordTrace) {
          const bool sh_hit = live && (dref.kind != StateRef::Node3 || uint32_t(m.flat_len(size_t(dref.a))) != k + 1u || flat_cstar(m, size_t(dref.a)) > 0u);
          trace.record_interval(m.discounts, fl + 1u, hi, ci.degree, live, sh_hit, live);
        }
      }
      v = link;
      k = fl;
    }
    const double base = m.p1[w];
    if constexpr (Ext) {
      if (use_cls) {
        const ClsBottomEval bev = eval_cls_bottom_t<false>(base, prev_w, w, nullptr, nullptr);
        if (cls_bot_out) *cls_bot_out = bev;
        base_out = bev.base_cls;
        if constexpr (RecordTrace) trace.finish(st_l, base, max_t, bev.base_cls, true);
        st.advance(cm_full, w, 0u);
        return {chain.apply(bev.base_cls), chain.keep};
      }
    }
    base_out = base;
    if constexpr (RecordTrace) trace.finish(st_l, base, max_t);
    st.advance(cm_full, w, 0u);
    return {chain.apply(base), chain.keep};
  }

  // ---- [6.6] BatchStepKernel, Left-Split Wavefront & Right-Bridge Scoring ----
  struct AncCache {
    struct Hop {
      IdxT node = 0;
      StateRef first{};
      uint32_t count = 0, parent = 0;
      bool hit = false;
    };
    Hop path[32];
    uint32_t size = 0;
    inline const Hop* find(IdxT node, uint32_t& i) const {
      while (i < size && path[i].node != node) ++i;
      return i < size ? &path[i++] : nullptr;
    }
  };

  [[gnu::always_inline]] static inline void prefetch_cand_hot(const CandidateIndex& splits, uint32_t cid) {
    const auto* hp = reinterpret_cast<const char*>(splits.hot.data() + cid);
    __builtin_prefetch(hp, 0, 1);
    __builtin_prefetch(hp + 64, 0, 1);
  }

  [[gnu::always_inline]] static inline uint32_t cs1_to_lc(uint32_t depth, uint32_t cs1) {
    return (depth == 1u && cs1 < 255u) ? ((2u << 16) | cs1) : 0u;
  }

  [[gnu::always_inline]] inline void prefetch_lp2_ref(const StateRef& r, uint32_t depth) const {
    if (r.kind == StateRef::Leaf) {
      if (size_t(r.a) + 1 < m.corpus_len) prefetch_corpus(size_t(r.a) + 1);
      return;
    }
    const size_t pa = size_t(r.a), pb = size_t(r.b);
    if (pa + 1 < m.corpus_len) prefetch_corpus(pa + 1);
    if (pb + 1 < m.corpus_len) prefetch_corpus(pb + 1);
    if (pa >= size_t(depth)) prefetch_corpus(pa - size_t(depth));
    if (pb >= size_t(depth)) prefetch_corpus(pb - size_t(depth));
  }

  struct N3Query {
    IdxT v;
    uint32_t depth, tok;
    bool need;
    const ExclNode* known_na = nullptr;
  };

  template <uint32_t PF = 10u, uint32_t kChunk = 256u> struct BatchStepKernel {
    const PerturbTurboEngine& eng;
    const FastStats<true>& stats;
    FastTransCache<IdxT>& ftc;
    template <bool CompactNz = false, typename DepFn, typename NeedCntFn, typename ExtraPfFn, typename OnItemFn>
    [[gnu::always_inline]] inline void resolve_raw(
        uint32_t n, const IdxT* raw_d, const uint32_t* lc_h, DepFn&& dep_fn, NeedCntFn&& need_cnt_fn, ExtraPfFn&& extra_pf, OnItemFn&& on_item) const {
      if constexpr (CompactNz) {
        uint32_t nz[kChunk], n_nz = 0u;
        for (uint32_t i = 0u; i < n; ++i) if (raw_d[i]) nz[n_nz++] = i;
        for_prefetched<PF>(n_nz,
          [&](uint32_t ni) __attribute__((always_inline)) { const uint32_t i = nz[ni]; eng.prefetch_dst_id(raw_d[i], need_cnt_fn(i) && !lc_h[i]); },
          [&](uint32_t ni) __attribute__((always_inline)) {
            const uint32_t i = nz[ni];
            const ExclNode* nd = nullptr;
            const Edge ed = stats.resolve_raw_edge(raw_d[i], dep_fn(i), need_cnt_fn(i), lc_h[i], &nd);
            on_item(i, ed, nd);
          });
      } else {
        for_prefetched<PF>(n,
          [&](uint32_t i) __attribute__((always_inline)) { eng.prefetch_dst_id(raw_d[i], need_cnt_fn(i) && !lc_h[i]); extra_pf(i); },
          [&](uint32_t i) __attribute__((always_inline)) {
            const ExclNode* nd = nullptr;
            const Edge ed = raw_d[i] ? stats.resolve_raw_edge(raw_d[i], dep_fn(i), need_cnt_fn(i), lc_h[i], &nd) : Edge{};
            on_item(i, ed, nd);
          });
      }
    }
    template <bool UseR1, uint32_t BatchN, typename IsR1Fn, typename R1UFn, typename VFn, typename TokFn, typename DepFn, typename NeedCntFn, typename OnItemFn>
    [[gnu::always_inline]] inline void step_r1_or_ftc(
        uint32_t n, [[maybe_unused]] IsR1Fn&& is_r1, [[maybe_unused]] R1UFn&& r1_u_fn,
        VFn&& v_fn, TokFn&& tok_fn, DepFn&& dep_fn, NeedCntFn&& need_cnt_fn, OnItemFn&& on_item) const {
      IdxT raw[BatchN], nr_v[BatchN];
      uint32_t lc[BatchN], nr_tok[BatchN];
      uint8_t nr_nlc[BatchN];
      if constexpr (UseR1) {
        IdxT r1_v[BatchN], od[BatchN];
        uint32_t r1_k[BatchN], r1_u[BatchN], r1_y[BatchN], nr_k[BatchN], ocs[BatchN], n_r1 = 0u, n_nr = 0u;
        for (uint32_t k = 0u; k < n; ++k) {
          raw[k] = IdxT(0);
          lc[k] = 0u;
          if (is_r1(k)) {
            r1_k[n_r1] = k;
            r1_u[n_r1] = r1_u_fn(k);
            r1_v[n_r1] = v_fn(k);
            r1_y[n_r1++] = tok_fn(k);
          }
          else {
            nr_k[n_nr] = k;
            nr_v[n_nr] = v_fn(k);
            nr_tok[n_nr] = tok_fn(k);
            nr_nlc[n_nr++] = uint8_t(need_cnt_fn(k));
          }
        }
        if (n_r1) {
          eng.batch_r1_fwd(r1_u, r1_v, r1_y, n_r1, od, ocs);
          for (uint32_t i = 0u; i < n_r1; ++i) {
            const uint32_t k = r1_k[i];
            raw[k] = od[i];
            lc[k] = cs1_to_lc(dep_fn(k), ocs[i]);
          }
        }
        if (n_nr) {
          eng.batch_trans_ftc(ftc, nr_v, nr_tok, nr_nlc, n_nr, od, ocs);
          for (uint32_t i = 0u; i < n_nr; ++i) { raw[nr_k[i]] = od[i]; lc[nr_k[i]] = ocs[i]; }
        }
      } else {
        for (uint32_t k = 0u; k < n; ++k) {
          nr_v[k] = v_fn(k);
          nr_tok[k] = tok_fn(k);
          nr_nlc[k] = uint8_t(need_cnt_fn(k));
        }
        eng.batch_trans_ftc(ftc, nr_v, nr_tok, nr_nlc, n, raw, lc);
      }
      resolve_raw(n, raw, lc, dep_fn, need_cnt_fn, [](uint32_t) {}, on_item);
    }
    template <bool ClampN3, bool SkipInline, bool KnownExcl, bool CompactNz,
              typename VPFn, typename QFn, typename ExtraPfFn, typename OnContFn, typename OnItemFn>
    [[gnu::always_inline]] inline void step_n3(
        uint32_t n, VPFn&& v_pf, QFn&& q_fn, ExtraPfFn&& extra_pf, OnContFn&& on_cont, OnItemFn&& on_item) const {
      for (uint32_t base = 0u; base < n; base += kChunk) {
        const uint32_t m_n = std::min<uint32_t>(kChunk, n - base);
        IdxT v_a[kChunk], raw_d[kChunk], tr_v[kChunk];
        uint32_t lc_h[kChunk], dep_a[kChunk], dir_i[kChunk], dir_tok[kChunk], tr_i[kChunk], tr_tok[kChunk], n_dir = 0u, n_tr = 0u;
        uint64_t dir_eb[kChunk], dir_ee[kChunk];
        uint8_t tr_nlc[kChunk], flg[kChunk];
        ContInfo ci_a[kChunk];
        const ExclNode* na_a[kChunk];
        if constexpr (ClampN3) {
          for_prefetched<PF>(m_n,
            [&](uint32_t i) __attribute__((always_inline)) { eng.m.prefetch_node(size_t(v_pf(base + i))); },
            [&](uint32_t i) __attribute__((always_inline)) {
              const N3Query qr = q_fn(base + i);
              const IdxT cl = eng.m.clamp_len_flat(qr.v, qr.depth);
              v_a[i] = cl;
              flg[i] = uint8_t(cl != qr.v);
              na_a[i] = (cl != qr.v) ? stats.find_excl(cl) : qr.known_na;
            });
        }
        for_prefetched<PF>(m_n,
          [&](uint32_t i) __attribute__((always_inline)) { const size_t v = size_t(ClampN3 ? v_a[i] : v_pf(base + i)); eng.m.prefetch_node_range(v); },
          [&](uint32_t i) __attribute__((always_inline)) {
            const uint32_t q = base + i;
            const N3Query qr = q_fn(q);
            dep_a[i] = qr.depth;
            raw_d[i] = IdxT(0);
            lc_h[i] = 0u;
            const IdxT v = ClampN3 ? v_a[i] : qr.v;
            if constexpr (!ClampN3) flg[i] = 0u;
            const ExclNode* na = nullptr;
            if constexpr (ClampN3) na = na_a[i];
            else if constexpr (KnownExcl) { na = qr.known_na; na_a[i] = na; } else { na = stats.find_excl(v); na_a[i] = na; }
            if constexpr (CM::kIsFlat24) {
              if (size_t(v) >= eng.n_hot) {
                const auto cn = eng.cn_ptr[size_t(v) - eng.n_hot];
                const bool is_i = CM::cold_is_inl(cn) != 0u;
                ContInfo ci;
                if (na) ci = stats.node_cont_n3(v, qr.depth, na);
                else {
                  const uint32_t vlen = CM::cold_len(cn);
                  if (is_i) {
                    if (vlen != qr.depth) ci = {Row{1u, {1u, 0u, 0u}}, 1u};
                    else {
                      const uint32_t tot = CM::cold_cstar(cn);
                      ci = {Row{tot, {uint32_t(tot == 1u), uint32_t(tot == 2u), uint32_t(tot >= 3u)}}, 1u};
                    }
                  } else {
                    const uint32_t deg = CM::cold_edge_cnt(cn) - CM::cold_has_sep(cn);
                    if (!deg) ci = {};
                    else if (vlen != qr.depth) ci = {Row{deg, {deg, 0u, 0u}}, deg};
                    else {
                      const uint32_t tot = (cn.w1 >> 7) & 0xFu, b1 = (cn.w1 >> 4) & 7u, b2 = (cn.w1 >> 1) & 7u;
                      ci = {Row{tot, {tot && deg >= b1 + b2 ? deg - b1 - b2 : 0u, b1, b2}}, deg};
                    }
                  }
                }
                if constexpr (CompactNz) on_cont(q, ci, flg[i]);
                else ci_a[i] = ci;
                if constexpr (SkipInline) {
                  if (!ci.row.total) return;
                  if (ci.degree == 1u && is_i) { flg[i] = 2u; return; }
                }
                if (!qr.need) return;
                if (is_i) {
                  raw_d[i] = eng.m.cold_inline_tok(cn) == qr.tok ? eng.m.cold_inline_dst(cn) : IdxT(0);
                  return;
                }
                const uint64_t eb = uint64_t(cn.w0), ee = eb + CM::cold_edge_cnt(cn);
                if (eb >= ee) return;
                dir_i[n_dir] = i;
                dir_eb[n_dir] = eb;
                dir_ee[n_dir] = ee;
                dir_tok[n_dir++] = qr.tok;
                return;
              }
            }
            const ContInfo ci = na ? stats.node_cont_n3(v, qr.depth, na) : flat_cont_n3_hot(eng.m, size_t(v), qr.depth);
            if constexpr (CompactNz) on_cont(q, ci, flg[i]);
            else ci_a[i] = ci;
            const auto& fv = eng.fn_ptr[size_t(v)];
            if constexpr (SkipInline) {
              if (!ci.row.total) return;
              if (ci.degree == 1u && flat_is_inline(fv)) { flg[i] = 2u; return; }
            }
            if (!qr.need) return;
            if (flat_is_inline(fv)) {
              raw_d[i] = eng.m.inline_tok(fv) == qr.tok ? eng.m.inline_dst(fv) : IdxT(0);
              return;
            }
            const uint64_t eb = uint64_t(fv.edge_begin), ee = uint64_t(eng.fn_ptr[size_t(v) + 1].edge_begin);
            if (eb >= ee) return;
            if (ee - eb < CM::EdgeAccel::kBktMinDeg) {
              dir_i[n_dir] = i;
              dir_eb[n_dir] = eb;
              dir_ee[n_dir] = ee;
              dir_tok[n_dir++] = qr.tok;
            }
            else { tr_i[n_tr] = i; tr_v[n_tr] = v; tr_tok[n_tr] = qr.tok; tr_nlc[n_tr++] = 1u; }
          });
        if (n_dir) {
          for_prefetched<PF>(n_dir,
            [&](uint32_t di) __attribute__((always_inline)) { eng.prefetch_edge_mid(dir_eb[di], dir_ee[di]); },
            [&](uint32_t di) __attribute__((always_inline)) {
              IdxT d_out = IdxT(0);
              if (eng.m.find_flat_range(dir_eb[di], dir_ee[di], dir_tok[di], &d_out) != UINT64_MAX) raw_d[dir_i[di]] = d_out;
            });
        }
        if (n_tr) {
          IdxT tr_dst[kChunk];
          uint32_t tr_lc[kChunk];
          eng.batch_trans_ftc(ftc, tr_v, tr_tok, tr_nlc, n_tr, tr_dst, tr_lc);
          for (uint32_t ti = 0u; ti < n_tr; ++ti) {
            raw_d[tr_i[ti]] = tr_dst[ti];
            lc_h[tr_i[ti]] = tr_lc[ti];
          }
        }
        resolve_raw<CompactNz>(m_n, raw_d, lc_h,
          [&](uint32_t i) __attribute__((always_inline)) { return dep_a[i]; }, [&](uint32_t) __attribute__((always_inline)) { return true; },
          [&](uint32_t i) __attribute__((always_inline)) { extra_pf(base + i); },
          [&](uint32_t i, const Edge& ed, const ExclNode* nd) __attribute__((always_inline)) {
            on_item(base + i, CompactNz ? ContInfo{} : ci_a[i], ed, na_a[i], nd, flg[i]);
          });
      }
    }
    template <bool ClampN3, bool KnownExcl, uint32_t Cap,
              typename RefFn, typename DepFn, typename TokFn, typename NeedFn, typename KnownNaFn, typename OnContFn, typename OnEdgeFn>
    [[gnu::always_inline]] inline void step_mixed(
        uint32_t n, RefFn&& ref_fn, DepFn&& dep_fn, TokFn&& tok_fn, NeedFn&& need_fn, KnownNaFn&& known_na_fn, OnContFn&& on_cont, OnEdgeFn&& on_edge) const {
      uint16_t leaf_q[Cap], p2_q[Cap], n3_q[Cap];
      uint32_t n_leaf = 0u, n_p2 = 0u, n_n3 = 0u;
      for (uint32_t q = 0u; q < n; ++q) {
        const auto k = ref_fn(q).kind;
        if (k == StateRef::Leaf) leaf_q[n_leaf++] = uint16_t(q);
        else if (k == StateRef::Pair2) p2_q[n_p2++] = uint16_t(q);
        else n3_q[n_n3++] = uint16_t(q);
      }
      if (n_leaf) {
        for_prefetched<PF>(n_leaf,
          [&](uint32_t i) __attribute__((always_inline)) { const size_t p1 = size_t(ref_fn(leaf_q[i]).a) + 1; if (p1 < eng.m.corpus_len) eng.prefetch_corpus(p1); },
          [&](uint32_t i) __attribute__((always_inline)) {
            const uint32_t q = leaf_q[i];
            const size_t p1 = size_t(ref_fn(q).a) + 1;
            const uint32_t nxt = (p1 < eng.m.corpus_len) ? eng.m.corpus_at(p1) : eng.m.V;
            on_cont(q, (nxt < eng.m.V) ? ContInfo{Row{1u, {1u, 0u, 0u}}, 1u} : ContInfo{}, uint8_t(0));
            if (need_fn(q) && nxt == tok_fn(q) && stats.live_leaf(p1))
              on_edge(q, Edge{StateRef::make_leaf(p1), uint32_t(p1 != size_t(dep_fn(q)))}, nullptr, uint8_t(0));
          });
      }
      if (n_p2) {
        for_prefetched<PF>(n_p2,
          [&](uint32_t i) __attribute__((always_inline)) { const uint32_t q = p2_q[i]; eng.prefetch_lp2_ref(ref_fn(q), dep_fn(q)); },
          [&](uint32_t i) __attribute__((always_inline)) {
            const uint32_t q = p2_q[i];
            const StateRef r = ref_fn(q);
            const uint32_t d = dep_fn(q);
            on_cont(q, stats.node_cont(r, d), uint8_t(0));
            if (need_fn(q)) on_edge(q, stats.edge(r, d, tok_fn(q)), nullptr, uint8_t(0));
          });
      }
      if (n_n3) {
        step_n3<ClampN3, false, KnownExcl, true>(n_n3,
          [&](uint32_t i) __attribute__((always_inline)) { return ref_fn(n3_q[i]).a; },
          [&](uint32_t i) __attribute__((always_inline)) -> N3Query {
            const uint32_t q = n3_q[i];
            return {ref_fn(q).a, dep_fn(q), tok_fn(q), need_fn(q), known_na_fn(q)};
          },
          [](uint32_t) __attribute__((always_inline)) {},
          [&](uint32_t i, const ContInfo& ci, uint8_t flg) __attribute__((always_inline)) { on_cont(n3_q[i], ci, flg); },
          [&](uint32_t i, const ContInfo&, const Edge& ed, const ExclNode*, const ExclNode* nd, uint8_t flg) __attribute__((always_inline)) {
            on_edge(n3_q[i], ed, nd, flg);
          });
      }
    }
  };

  inline int exact_ov_at(
      const CandidateIndex& splits, const CandHot& ch, uint32_t cid, IdxT v_cur, uint32_t hk, uint32_t floor_v,
      uint32_t c_w_loo, uint32_t c_a_loo, const StateRef& dst_w_ref, const StateRef& dst_a_ref,
      uint32_t prev_w, uint32_t tok_a) const {
    if ((ch.flags & CandHot::kWInB) || !(ch.flags & CandHot::kHasOv)) return -1;
    const int ov_full = (ch.ov_bloom & (1ULL << ((uint32_t(v_cur) * 2654435761u) >> 26))) ? splits.lookup_ov(cid, v_cur) : 0;
    if (ov_full <= 0) return ov_full;
    const FastStats<false> fst{m, nullptr, n_states, active_vocab_cnt};
    auto full_cs = [&](const StateRef& dr, uint32_t tok, bool use_r1) __attribute__((always_inline)) -> uint32_t {
      if (dr.kind == StateRef::Node3) return (m.flat_len(size_t(dr.a)) == LinkT(hk + 1u)) ? flat_cstar(m, size_t(dr.a)) : 1u;
      const IdxT df = (use_r1 && prev_w < m.V && v_cur == m.root_trans[prev_w])
                          ? m.ea_trans_r1(prev_w, v_cur, tok) : m.trans_flat(v_cur, tok);
      return df ? uint32_t(fst.cstar(LinkT(hk), df)) : 0u;
    };
    const uint32_t cw_f = full_cs(dst_w_ref, ch.w, false), ca_f = full_cs(dst_a_ref, tok_a, floor_v == 0u || hk == 1u);
    if (cw_f == c_w_loo && ca_f == c_a_loo) return ov_full;
    if (cw_f > 0 && ca_f > 0) {
      const int est = int(std::round(double(ov_full) * (double(c_w_loo) / double(cw_f)) * (double(c_a_loo) / double(ca_f))));
      const int lo_b = std::max(0, ov_full - int(cw_f - c_w_loo) - int(ca_f - c_a_loo));
      return std::max(lo_b, std::min({int(c_w_loo), int(c_a_loo), ov_full, est}));
    }
    return 0;
  }

  [[gnu::always_inline]] inline void append_merged_row(Row& r, Affine& chain, uint32_t rem2, uint32_t cnt, uint32_t inc, uint32_t ov, uint32_t ord) const {
    const uint32_t merged = uint32_t(int64_t(cnt) + int64_t(inc) - int64_t(ov));
    r.merge_replace(cnt, rem2, merged);
    if (r.total) r.append_to(chain, merged, m.discounts.at(ord, Discounts::rbin(r.total)));
  }

  [[gnu::always_inline]] static inline uint64_t base_tot_for_cand(const CandHot& ch, bool alive, uint64_t tot_c) {
    if (!(ch.flags & CandHot::kWInB) && alive) if (const int64_t tn = int64_t(tot_c) + ch.exact_dT_total; tn > 0) return uint64_t(tn);
    return tot_c;
  }

  template <bool LOO> [[gnu::always_inline]] static inline bool try_get_int1_fast(
      const FastStats<LOO>& stats, const CandHot& ch, uint32_t source_cs, const ExclNode* pair_corr, const ExclNode* nd_ra0, Affine& out_lay) {
    if ((ch.flags & CandHot::kInt1Valid) && source_cs == ch.rw_cs &&
        (!(ch.flags & CandHot::kInt1NeedsAv0) || !LOO || stats.ex->lost_vocab == 0) && !nd_ra0 && !pair_corr) {
      out_lay = ch.int1_aff;
      return true;
    }
    return false;
  }

  template <bool LOO> inline void walk_j_interval(
      const FastStats<LOO>& stats, Affine& chain, const StateRef& dst, uint32_t hi, uint32_t floor_v, uint32_t j_idx,
      uint32_t piece, bool pair_alive, bool hop_hit, FastTransCache<IdxT>* ftc) const {
    const uint32_t stop = floor_v + j_idx;
    uint32_t end = hi + j_idx;
    StateRef v = (dst.kind == StateRef::Node3) ? StateRef::make_node3(m.clamp_len_flat(dst.a, end)) : dst;
    while (end > stop) {
      const IdxT below_id = (v.kind == StateRef::Node3) ? static_cast<IdxT>(m.node_link(size_t(v.a))) : IdxT(0);
      const uint32_t lo = below_id ? std::max(uint32_t(m.flat_len(size_t(below_id))), stop) : stop;
      const bool hit = pair_alive && v && stats.next_ref(v, piece, nullptr, ftc).valid();
      const uint32_t d_eff = (v ? stats.node_cont(v, end).degree : 0u) + uint32_t(hop_hit && !hit);
      if (d_eff) chain.append_interval(m.discounts.product(lo + 1u, end, Discounts::rbin(d_eff)), d_eff, hit || hop_hit);
      end = lo;
      v = StateRef::make_node3(below_id);
    }
  }

  template <bool LOO = true> Prediction del_score_step(
      const FastStats<LOO>& stats, const Cursor& st, uint32_t pos, const CandidateIndex& splits, uint32_t cid, uint32_t j, bool alive, uint32_t source_cs,
      AncCache& anc, FoldTotals totals, uint32_t prev_w = UINT32_MAX, FastTransCache<IdxT>* ftc = nullptr,
      [[maybe_unused]] const uint32_t* doc = nullptr, [[maybe_unused]] const ClassFold* cfold = nullptr) const {
    const CandHot& ch = splits.hot[cid];
    const uint32_t* seq = splits.sequence(cid);
    const uint32_t w = ch.w, piece = seq[j], len_b = ch.len_b, rw_cs = ch.rw_cs;
    const bool w_in_b = (ch.flags & CandHot::kWInB) != 0;
    if (!j && !pos) {
      const uint32_t mult = uint32_t(std::count(seq, seq + len_b, piece));
      const double added = double(alive ? stats.occ_root(splits.root[cid]) : 0ULL);
      const double base = (piece == w) ? 0.0 : double(stats.occ_root(m.root_trans[piece]));
      return {m.empirical_base(base + mult * added, double(totals.tokens) + double(len_b - 1u) * added), 1.0};
    }
    [[maybe_unused]] const uint32_t eff_prev = (prev_w == w) ? ch.a_last : prev_w;
    const bool redirect = (j == 0), same = (redirect && piece == w);
    Affine chain;
    uint32_t k = st.l;
    IdxT cur = st.v3;
    auto append_row = [&](StateRef node, uint32_t depth, uint32_t incoming, uint64_t population, int known = -1, int exact_ov = -1) -> uint32_t {
      if (!node) {
        if (incoming) {
          Row r{};
          r.add(incoming);
          r.append_to(chain, incoming, m.discounts.at(depth + 1u, Discounts::rbin(incoming)));
        }
        return 0;
      }
      if (known < 0 && node.kind == StateRef::Node3) node.a = m.clamp_len_flat(node.a, depth);
      const auto ci = stats.node_cont(node, depth);
      const uint32_t count = (known < 0) ? stats.edge(node, depth, piece, true, ftc).count : uint32_t(known);
      uint32_t overlap = 0;
      if (depth < j) overlap = uint32_t(incoming && stats.walk_ref(StateRef{IdxT(0), IdxT(0), StateRef::Node3}, seq + (j - depth - 1u), depth + 2u).valid());
      else if (exact_ov >= 0) overlap = std::min({count, incoming, uint32_t(exact_ov)});
      else overlap = est_cap(count, incoming, population);
      const uint32_t merged = uint32_t(int64_t(count) + int64_t(incoming) - int64_t(overlap));
      Row r = ci.row;
      r.merge_replace(count, redirect ? incoming : 0u, merged);
      if (alive && !w_in_b && depth >= 1u && depth < len_b && node.kind == StateRef::Node3 && node.a && uint32_t(m.flat_len(size_t(node.a))) == depth) {
        const uint32_t off_c = splits.offsets[cid];
        const StateRef& pref_d = splits.prefix_dst[off_c + depth - 1u];
        if (pref_d.kind == StateRef::Node3 && pref_d.a == node.a && seq[depth] != piece) {
          const uint32_t c_nxt = stats.edge(node, depth, seq[depth]).count;
          uint32_t ov_nxt = 0;
          if (depth == 1u && rw_cs > 0) ov_nxt = std::min({c_nxt, source_cs, scale_ov(ch.exact_ov_a0a1, source_cs, rw_cs)});
          else if (depth == 2u && rw_cs > 0) ov_nxt = std::min({c_nxt, source_cs, scale_ov(splits.exact_ov_a0a1a2[cid], source_cs, rw_cs)});
          else ov_nxt = est_cap(c_nxt, source_cs, stats.active_vocab());
          if (const uint32_t inc_nxt = source_cs > ov_nxt ? source_cs - ov_nxt : 0u) r.merge_replace(c_nxt, 0u, c_nxt + inc_nxt);
        }
        const StateRef& suf_d = splits.suffix_dst[off_c + depth - 1u];
        if (suf_d.kind == StateRef::Node3 && suf_d.a == node.a) {
          const StateRef rw_ref = ref_of(splits.root[cid]);
          if (uint32_t wdeg_eff = stats.node_cont(rw_ref, 1u).degree) {
            BridgeDelta bd = splits.first[off_c + depth - 1u];
            if (stats.next_ref(rw_ref, piece).valid()) { --wdeg_eff; if (count) bd.add(count, -1); }
            if (wdeg_eff) {
              int64_t m1 = std::min<int64_t>(bd.m1, r.b[0]), m2 = std::min<int64_t>(bd.m2, r.b[1]), m3 = std::min<int64_t>(bd.m3, r.b[2]);
              if (m1 + m2 + m3 > int64_t(wdeg_eff)) {
                int64_t rem = int64_t(wdeg_eff);
                m3 = std::min(m3, rem);
                rem -= m3;
                m2 = std::min(m2, rem);
                rem -= m2;
                m1 = std::min(m1, rem);
              }
              const int64_t nb0 = int64_t(r.b[0]) + int64_t(wdeg_eff) - 2 * m1 - m2 - m3, nb1 = int64_t(r.b[1]) + m1 - m2, nb2 = int64_t(r.b[2]) + m2;
              if (nb0 >= 0 && nb1 >= 0 && nb2 >= 0 && (nb0 + nb1 + nb2) > 0) r = {r.total + wdeg_eff, {uint32_t(nb0), uint32_t(nb1), uint32_t(nb2)}};
            }
          }
        }
      }
      if (r.total < merged) r.total = merged;
      if (r.total) {
        Affine lay = r.layer(merged, m.discounts.at(depth + 1u, Discounts::rbin(r.total)));
        if constexpr (Ext) {
          if (use_cls && node.kind == StateRef::Node3 && !m.node_is_inline(size_t(node.a)) && pos + j > depth && lay.keep < 1.0 - 1e-15 && doc) {
            uint32_t x_pre = (depth < j) ? seq[j - depth - 1u] : doc[pos - (depth - j) - 1u];
            if (depth >= j && x_pre == w) x_pre = ch.a_last;
            const uint32_t p1_tok = redirect ? eff_prev : seq[j - 1u];
            ClsLayerMod cmod{};
            if (redirect) cmod = query_cls_layer_redirect<LOO>(node.a, depth, x_pre, p1_tok, w, piece, incoming > 0u, count > 0u, cfold);
            else {
              const uint32_t add_v = (depth < j) ? uint32_t(alive && !overlap) : uint32_t(incoming > overlap ? 1u : 0u);
              cmod = query_cls_layer_add<LOO>(node.a, depth, x_pre, p1_tok, piece, count > 0u, add_v, cfold);
            }
            lay = apply_cls_mod(lay, cmod);
          }
        }
        chain.append(lay.direct, lay.keep);
      }
      return ci.degree;
    };
    auto interval = [&](uint32_t deg, bool hit, uint32_t lo, uint32_t hi) {
      if (deg && lo <= hi) chain.append_interval(m.discounts.product(lo, hi, Discounts::rbin(deg)), deg, hit);
    };
    auto compute_base = [&](bool pair_alive) -> double {
      uint32_t count = stats.root_continuations(piece);
      const uint64_t total = base_tot_for_cand(ch, alive, totals.continuations);
      if (!w_in_b && alive) {
        if (redirect && !same) {
          const uint32_t ov = rw_cs ? std::min({count, source_cs, scale_ov(ch.exact_ov_a0, source_cs, rw_cs)})
                                    : est_cap(count, source_cs, stats.active_vocab());
          count += source_cs - ov;
        } else if (j && !pair_alive) ++count;
      }
      const double q0 = m.continuation_base(count, total);
      if constexpr (Ext) {
        if (use_cls) {
          if (redirect) {
            const bool xw_al = (eff_prev < m.V) && stats.next_ref(stats.live_dst(m.root_trans[eff_prev]), w).valid();
            const bool xa0_al = (eff_prev < m.V) && stats.next_ref(stats.live_dst(m.root_trans[eff_prev]), piece).valid();
            return eval_cls_bottom_j0<LOO>(q0, eff_prev, w, piece, xw_al, xa0_al, ch.exact_ov_a0, rw_cs, w_in_b, cfold);
          }
          return eval_cls_bottom_jpos<LOO>(q0, seq[j - 1u], piece, alive && !pair_alive, cfold);
        }
      }
      return q0;
    };
    if (st.in_leaf && k > st.l2) {
      const size_t start = st.leaf_pos + 1;
      if (stats.live_leaf(st.leaf_pos) && start < m.corpus_len) {
        const bool source = (m.corpus_at(start) == w);
        const uint32_t next = (start + j < m.corpus_len && m.slice_equals(start, seq, j)) ? m.corpus_at(start + j) : m.V;
        if (source || next < m.V) interval(1u + uint32_t(j && source && next < m.V && next != piece), source || next == piece, st.l2 + 1u + j, k + j);
      }
      k = st.l2;
    }
    if (st.in_p2 && k > st.l3) {
      const uint32_t floor = st.l3;
      const size_t pa = st.p2_a, pb = st.p2_b;
      const bool longest = (pa < size_t(k) || pb < size_t(k) || m.corpus_at(pa - size_t(k)) != m.corpus_at(pb - size_t(k)));
      const uint32_t hi = k - uint32_t(longest);
      const StateRef p2r = StateRef::make_p2(pa, pb);
      const auto src_e = stats.edge(p2r, k, w, longest);
      const auto fst_e = (seq[0] == w) ? src_e : stats.edge(p2r, k, seq[0], longest && redirect);
      const uint32_t par = (src_e.count && fst_e.dst) ? uint32_t(stats.cstar_ref(LinkT(k - 1u), p2r)) : 0u;
      StateRef dst = redirect ? p2r : fst_e.dst;
      if (j > 1 && dst) dst = stats.walk_ref(dst, seq + 1, j - 1);
      if (dst || src_e.dst) {
        uint32_t deg = longest ? append_row(dst, k + j, same ? 0u : src_e.count, par, redirect ? int(fst_e.count) : -1) : 0u;
        if (hi > floor && redirect) {
          if (!longest) deg = stats.node_cont(p2r, hi).degree;
          if (!same && fst_e.dst && src_e.dst && deg > 1) --deg;
          interval(deg, fst_e.dst.valid() || src_e.dst.valid(), floor + 1u, hi);
        } else if (hi > floor) {
          const bool hit = dst && stats.next_ref(dst, piece).valid();
          interval(stats.node_cont(dst, hi + j).degree + uint32_t(src_e.dst.valid() && !hit), hit || src_e.dst.valid(), floor + j + 1u, hi + j);
        }
      }
      k = floor;
    }
    const StateRef pair = splits.pair_dst[splits.offsets[cid] + j];
    const ExclNode* pair_corr = nullptr;
    const bool pair_alive = j && stats.alive_ref(pair, &pair_corr);
    uint32_t index = 0;
    while (k && cur) {
      IdxT link = 0;
      uint32_t cur_len = 0;
      m.node_link_and_len(size_t(cur), link, cur_len);
      if (link) m.prefetch_node(size_t(link));
      const uint32_t floor = uint32_t(m.flat_len(size_t(link)));
      const bool longest = (cur_len == k);
      const uint32_t hi = k - uint32_t(longest);
      typename AncCache::Hop hop;
      int known = -1;
      StateRef src_dst_loc{};
      if (const auto* cached = j ? anc.find(cur, index) : nullptr) {
        hop = *cached;
      } else {
        const StateRef cr = StateRef::make_node3(cur);
        const Edge src_e = stats.edge(cr, k, w, longest, ftc);
        src_dst_loc = src_e.dst;
        const Edge fst_e = (seq[0] == w) ? src_e : stats.edge(cr, k, seq[0], longest && redirect, ftc);
        const uint32_t par = (src_e.count && fst_e.dst) ? uint32_t(stats.cstar(LinkT(k - 1u), cur)) : 0u;
        hop = {cur, fst_e.dst, src_e.count, par, src_e.dst.valid()};
        if (redirect) {
          known = int(fst_e.count);
          if (anc.size < std::size(anc.path)) anc.path[anc.size++] = hop;
        }
      }
      StateRef dst = redirect ? StateRef::make_node3(cur) : hop.first;
      if (j > 1 && dst) dst = stats.walk_ref(dst, seq + 1, j - 1, ftc);
      if (dst || hop.hit) {
        uint32_t deg = 0;
        if (longest) {
          const int ex_ov = (redirect && !same && hop.count && known > 0)
              ? exact_ov_at(splits, ch, cid, cur, k, floor, hop.count, uint32_t(known), src_dst_loc, hop.first, prev_w, piece) : -1;
          deg = append_row(dst, k + j, same ? 0u : hop.count, hop.parent, (j && !pair_alive) ? 0 : known, ex_ov);
        }
        if (hi > floor && redirect) {
          if (!longest) deg = stats.node_cont(StateRef::make_node3(cur), hi).degree;
          if (!same && hop.first && hop.hit && deg > 1) --deg;
          interval(deg, hop.first.valid() || hop.hit, floor + 1u, hi);
        } else if (hi > floor) walk_j_interval(stats, chain, dst, hi, floor, j, piece, pair_alive, hop.hit, ftc);
      }
      cur = link;
      k = floor;
    }
    const uint64_t av = stats.active_vocab();
    for (uint32_t m_dep = j; m_dep; --m_dep) {
      const uint32_t incoming = (m_dep == j) ? source_cs : uint32_t(alive);
      if (m_dep == 1u) {
        if (!use_cls && j == 1u) {
          Affine fast_lay{};
          if (try_get_int1_fast(stats, ch, source_cs, pair_corr, stats.find_excl(ch.r_a0), fast_lay)) {
            chain.append(fast_lay);
            continue;
          }
        }
        const int cnt = pair_alive ? int(stats.cstar_ref(1, pair, pair_corr)) : 0;
        const int ex_ov = (j == 1u && !w_in_b && rw_cs > 0) ? int(scale_ov(ch.exact_ov_a0a1, source_cs, rw_cs)) : -1;
        append_row(stats.live_dst(m.root_trans[seq[j - 1u]]), 1u, incoming, av, cnt, ex_ov);
      } else {
        const int ex_ov = (m_dep == 2u && j == 2u && !w_in_b && rw_cs > 0) ? int(scale_ov(splits.exact_ov_a0a1a2[cid], source_cs, rw_cs)) : -1;
        StateRef node = (m_dep == j) ? splits.prefix_dst[splits.offsets[cid] + j - 1u]
                                     : stats.walk_ref(StateRef{IdxT(0), IdxT(0), StateRef::Node3}, seq + (j - m_dep), m_dep, ftc);
        if (m_dep == j) {
          if (node.kind == StateRef::Node3) node.a = m.clamp_len_flat(node.a, m_dep);
          node = stats.live_ref(node);
        }
        append_row(node, m_dep, incoming, av, -1, ex_ov);
      }
    }
    return {chain.apply(compute_base(pair_alive)), chain.keep};
  }

  struct LeftSplitJob {
    uint32_t cid, dci, prev_w, w_rcs, a0, a1, a2, w, cs_off, ct_l, ct_l2, pos;
    size_t ct_leaf_pos;
    double pred_p, pred_backoff, orig_base, bits;
    uint16_t cn;
    uint8_t alive, ct_in_leaf;
  };

  template <uint32_t BatchN = 64u> struct LeftBatchScratch {
    static constexpr uint32_t kBatch = BatchN, kCsCap = kBatch * 16u;
    LeftSplitJob jobs[kBatch];
    CurStep cs_pool[kCsCap];
    uint32_t n_jobs = 0, n_cs = 0;
    double cost_out[kBatch];
    Edge fst_bot[kBatch];
    const ExclNode* bot_nd[kBatch];
    Edge fst_arr[kBatch][16];
    const ExclNode* fst_nd[kBatch][16];
    inline void clear() { n_jobs = 0; n_cs = 0; }
  };

  using Left2BatchScratch = LeftBatchScratch<64u>;
  using Left3BatchScratch = LeftBatchScratch<32u>;
  template <uint32_t LenB = 0u, uint32_t BatchN = 64u> void del_score_short_batch(
      const FastStats<true>& stats, const CandidateIndex& splits, FoldTotals totals,
      FastTransCache<IdxT>& ftc, LeftBatchScratch<BatchN>& sc, uint32_t runtime_len_b = LenB,
      [[maybe_unused]] const uint32_t* doc = nullptr, [[maybe_unused]] const ClassFold* cfold = nullptr) const {
    const uint32_t n = sc.n_jobs, len_b = LenB ? LenB : runtime_len_b;
    if (!n) return;
    constexpr uint32_t PF = (LenB == 2u) ? 12u : 10u, kCap = LeftBatchScratch<BatchN>::kCsCap;
    const double base_uniform = kUnigramEps / double(m.V), inv_V = 1.0 / double(m.V);
    auto loo_rcs = [&](uint32_t tok, uint32_t full_rcs) __attribute__((always_inline)) -> uint32_t {
      if (stats.ex->lost_c1) if (const uint32_t v = stats.ex->get_uni_cs_loo(tok)) return v - 1u;
      return full_rcs;
    };
    auto piece_of = [&](const LeftSplitJob& jb, uint32_t j) __attribute__((always_inline)) -> uint32_t {
      return j == 1u ? jb.a1 : (j == 2u ? jb.a2 : splits.sequence(jb.cid)[j]);
    };
    auto compute_base_scale = [&](const CandHot& ch, bool alive, uint64_t& tot_c_base) __attribute__((always_inline)) -> double {
      tot_c_base = base_tot_for_cand(ch, alive, totals.continuations);
      return tot_c_base ? ((1.0 - kUnigramEps) / double(tot_c_base)) : 0.0;
    };
    auto base_for_j0_of = [&](const CandHot& ch, bool alive, uint32_t source_cs, uint64_t tot_c_base, double base_scale,
                              [[maybe_unused]] uint32_t prev_w, [[maybe_unused]] bool xw_al, [[maybe_unused]] bool xa0_al) __attribute__((always_inline)) -> double {
      uint32_t count = loo_rcs(ch.a0, ch.rcs_a0);
      if (!(ch.flags & CandHot::kWInB) && alive) {
        const uint32_t ov = ch.rw_cs ? std::min({count, source_cs, scale_ov(ch.exact_ov_a0, source_cs, ch.rw_cs)})
                                     : est_cap(count, source_cs, stats.active_vocab());
        count += source_cs - ov;
      }
      const double q0 = tot_c_base ? (base_uniform + base_scale * double(count)) : inv_V;
      if constexpr (Ext) {
        if (use_cls) return eval_cls_bottom_j0<true>(q0, prev_w, ch.w, ch.a0, xw_al, xa0_al, ch.exact_ov_a0, ch.rw_cs, (ch.flags & CandHot::kWInB) != 0, cfold);
      }
      return q0;
    };
    auto append_merged_cls = [&](Row& r, Affine& chain, uint32_t rem2, uint32_t cnt, uint32_t inc, uint32_t ov, uint32_t ord,
                                 [[maybe_unused]] IdxT cls_v, [[maybe_unused]] uint32_t cls_k, [[maybe_unused]] uint32_t cls_xpre,
                                 [[maybe_unused]] uint32_t cls_p1, [[maybe_unused]] uint32_t cls_tok, [[maybe_unused]] bool cls_redir,
                                 [[maybe_unused]] uint32_t cls_w, [[maybe_unused]] uint32_t cls_addv) __attribute__((always_inline)) {
      const uint32_t merged = uint32_t(int64_t(cnt) + int64_t(inc) - int64_t(ov));
      r.merge_replace(cnt, rem2, merged);
      if (!r.total) return;
      Affine lay = r.layer(merged, m.discounts.at(ord, Discounts::rbin(r.total)));
      if constexpr (Ext) {
        if (use_cls && cls_v && size_t(cls_v) < n_states && !m.node_is_inline(size_t(cls_v)) && lay.keep < 1.0 - 1e-15) {
          const ClsLayerMod cmod = cls_redir
              ? query_cls_layer_redirect<true>(cls_v, cls_k, cls_xpre, cls_p1, cls_w, cls_tok, inc > 0u, cnt > 0u, cfold)
              : query_cls_layer_add<true>(cls_v, cls_k, cls_xpre, cls_p1, cls_tok, cnt > 0u, cls_addv, cfold);
          lay = apply_cls_mod(lay, cmod);
        }
      }
      chain.append(lay.direct, lay.keep);
    };
    auto finish_internal_row = [&](const LeftSplitJob& jb, const CandHot& ch, uint32_t cid, uint32_t j, uint32_t piece, bool alive, uint32_t source_cs,
                                   uint64_t tot_c_base, double base_scale, Affine& chain, bool pair_alive, const ExclNode* pair_corr) __attribute__((always_inline)) -> double {
      const bool w_in_b = (ch.flags & CandHot::kWInB) != 0;
      if (j == 1u) {
        const ExclNode* nd_ra0 = (ch.r_a0 && size_t(ch.r_a0) < n_states) ? stats.find_excl(ch.r_a0) : nullptr;
        Affine fast_lay{};
        if (try_get_int1_fast(stats, ch, source_cs, pair_corr, nd_ra0, fast_lay)) {
          if constexpr (Ext) {
            if (use_cls && ch.r_a0 && size_t(ch.r_a0) < n_states && !m.node_is_inline(size_t(ch.r_a0)) && fast_lay.keep < 1.0 - 1e-15) {
              const uint32_t add_v = (source_cs > ch.exact_ov_a0a1) ? 1u : 0u;
              fast_lay = apply_cls_mod(fast_lay, query_cls_layer_add<true>(ch.r_a0, 1u, jb.prev_w, ch.a0, piece, pair_alive, add_v, cfold));
            }
          }
          chain.append(fast_lay.direct, fast_lay.keep);
        } else {
          const uint32_t cnt = pair_alive ? uint32_t(stats.cstar_ref(1, ch.pair01_ref(), pair_corr)) : 0u;
          const uint32_t ov = (cnt && source_cs) ? ((!w_in_b && ch.rw_cs) ? std::min({cnt, source_cs, scale_ov(ch.exact_ov_a0a1, source_cs, ch.rw_cs)})
                                                                          : est_cap(cnt, source_cs, stats.active_vocab())) : 0u;
          Row r = ch.r_a0 ? (size_t(ch.r_a0) < n_states ? stats.node_cont_n3(ch.r_a0, 1u, nd_ra0).row : stats.node_cont(ref_of(ch.r_a0), 1u).row) : Row{};
          if constexpr (Ext) append_merged_cls(r, chain, 0u, cnt, source_cs, ov, 2u, ch.r_a0, 1u, jb.prev_w, ch.a0, piece, false, ch.w, source_cs > ov ? 1u : 0u);
          else append_merged_row(r, chain, 0u, cnt, source_cs, ov, 2u);
        }
        uint32_t count = loo_rcs(piece, ch.rcs_a1);
        if (!w_in_b && alive && !pair_alive) ++count;
        const double q0 = tot_c_base ? (base_uniform + base_scale * double(count)) : inv_V;
        return chain.apply((Ext && use_cls) ? eval_cls_bottom_jpos<true>(q0, ch.a0, piece, alive && !pair_alive, cfold) : q0);
      } else {
        const CandExt3* ext = (j == 2u && ch.ext3_idx != UINT32_MAX) ? &splits.ext3[ch.ext3_idx] : nullptr;
        const uint32_t off = ext ? 0u : splits.offsets[cid];
        const uint32_t* seq = ext ? nullptr : splits.sequence(cid);
        for (uint32_t m_dep = j; m_dep >= 1u; --m_dep) {
          const uint32_t inc = (m_dep == j) ? source_cs : uint32_t(alive);
          const uint32_t x_pre = (m_dep < j) ? (ext ? ch.a0 : seq[j - m_dep - 1u]) : jb.prev_w;
          const uint32_t p1_tok = ext ? ch.a1 : seq[j - 1u];
          if (ext && m_dep == 2u && (ch.flags & CandHot::kInt2Valid) && source_cs == ch.rw_cs &&
              (!(ch.flags & CandHot::kInt2NeedsAv0) || stats.ex->lost_vocab == 0) &&
              (!ext->pair01_c2 || !stats.find_excl(ext->pair01_c2.a)) && (!ext->v_a0a1a2 || !stats.find_excl(ext->v_a0a1a2.a))) {
            Affine lay = ext->int2_aff;
            if constexpr (Ext) {
              if (use_cls && ext->pair01_c2.kind == StateRef::Node3 && !m.node_is_inline(size_t(ext->pair01_c2.a)) && lay.keep < 1.0 - 1e-15) {
                const uint32_t add_v = (source_cs > ext->exact_ov_a0a1a2) ? 1u : 0u;
                lay = apply_cls_mod(lay, query_cls_layer_add<true>(ext->pair01_c2.a, 2u, x_pre, p1_tok, piece, ext->v_a0a1a2.valid(), add_v, cfold));
              }
            }
            chain.append(lay.direct, lay.keep);
            continue;
          }
          if (ext && m_dep == 1u && alive && (ch.flags & CandHot::kInt2M1Valid) && !pair_corr && !stats.find_excl(ext->r_a1) &&
              (!ext->v_a0a1a2 || !stats.find_excl(ext->v_a0a1a2.a))) {
            Affine lay = ext->int2_m1_aff;
            if constexpr (Ext) {
              if (use_cls && ext->r_a1 && size_t(ext->r_a1) < n_states && !m.node_is_inline(size_t(ext->r_a1)) && lay.keep < 1.0 - 1e-15) {
                lay = apply_cls_mod(lay, query_cls_layer_add<true>(ext->r_a1, 1u, x_pre, p1_tok, piece, pair_alive, !ext->v_a0a1a2.valid() ? 1u : 0u, cfold));
              }
            }
            chain.append(lay.direct, lay.keep);
            continue;
          }
          StateRef node = (m_dep == 1u) ? stats.live_dst(ext ? ext->r_a1 : m.root_trans[seq[j - 1u]])
              : (ext ? stats.live_ref(ext->pair01_c2)
                     : ((m_dep == j) ? splits.prefix_dst[off + j - 1u] : stats.walk_ref(StateRef{IdxT(0), IdxT(0), StateRef::Node3}, seq + (j - m_dep), m_dep, &ftc)));
          if (!ext && m_dep > 1u && node.kind == StateRef::Node3) node.a = m.clamp_len_flat(node.a, m_dep);
          if (!ext && m_dep == j) node = stats.live_ref(node);
          Row r = node ? stats.node_cont(node, m_dep).row : Row{};
          const uint32_t cnt = !node ? 0u : ((m_dep == 1u) ? (pair_alive ? uint32_t(stats.cstar_ref(1, ext ? ext->pair12 : splits.pair_dst[off + j], pair_corr)) : 0u)
                                                           : stats.edge(node, m_dep, piece, true, &ftc).count);
          uint32_t ov = 0u;
          if (m_dep < j) {
            const bool hit = ext ? (ext->v_a0a1a2 && stats.alive_ref(ext->v_a0a1a2))
                : ((m_dep + 1u == j) ? stats.alive_ref(splits.prefix_dst[off + j])
                                     : stats.walk_ref(StateRef{IdxT(0), IdxT(0), StateRef::Node3}, seq + (j - m_dep - 1u), m_dep + 2u, &ftc).valid());
            ov = uint32_t(node && inc && hit);
          } else if (cnt && inc) {
            ov = (m_dep == 2u && !w_in_b && ch.rw_cs) ? std::min({cnt, inc, scale_ov(ext ? ext->exact_ov_a0a1a2 : splits.exact_ov_a0a1a2[cid], inc, ch.rw_cs)})
                                                      : est_cap(cnt, inc, stats.active_vocab());
          }
          if constexpr (Ext) {
            const IdxT cls_v = (node.kind == StateRef::Node3) ? node.a : IdxT(0);
            const uint32_t add_v = (m_dep < j) ? uint32_t(alive && !ov) : uint32_t(inc > ov ? 1u : 0u);
            append_merged_cls(r, chain, 0u, cnt, inc, ov, m_dep + 1u, cls_v, m_dep, x_pre, p1_tok, piece, false, ch.w, add_v);
          } else append_merged_row(r, chain, 0u, cnt, inc, ov, m_dep + 1u);
        }
        uint32_t count = loo_rcs(piece, ext ? ext->rcs_a2 : m.root_cs[piece]);
        if (!w_in_b && alive && !pair_alive) ++count;
        const double q0 = tot_c_base ? (base_uniform + base_scale * double(count)) : inv_V;
        const uint32_t prev_p = ext ? ch.a1 : seq[j - 1u];
        return chain.apply((Ext && use_cls) ? eval_cls_bottom_jpos<true>(q0, prev_p, piece, alive && !pair_alive, cfold) : q0);
      }
    };
    auto append_src_only = [&](Affine& ch, const CurStep& cs, uint32_t j) __attribute__((always_inline)) {
      const uint32_t hi = cs.k - uint32_t(cs.longest);
      if (cs.longest && cs.cw) {
        Row r{};
        r.add(cs.cw);
        r.append_to(ch, cs.cw, m.discounts.at(cs.k + j + 1u, Discounts::rbin(cs.cw)));
      }
      if (hi > cs.floor) ch.append_interval(m.discounts.product(cs.floor + j + 1u, hi + j, 0), 1u, true);
    };
    auto acc_prob = [](double& prod, double& bits, uint8_t& ok, double p) __attribute__((always_inline)) {
      if (ok && p > 1e-100 && p < 1.0 && prod * p > 1e-300) prod *= p;
      else { ok = 0u; bits += fast_token_bits(p); }
    };
    auto finalize_bits = [](double prod, double bits, uint8_t ok) __attribute__((always_inline)) -> double {
      return ok ? fast_token_bits(prod) : (prod < 1.0 ? bits + fast_token_bits(prod) : bits);
    };
    BatchStepKernel<PF> ker{*this, stats, ftc};

    // ---- Stage 1: Batch bot_hop (prev_w -> a0) ----
    uint32_t pathA[BatchN], pathB[BatchN], nA = 0u, nB = 0u;
    auto bot_cs = [&](uint32_t k) __attribute__((always_inline)) -> const CurStep& {
      const LeftSplitJob& jb = sc.jobs[k];
      return sc.cs_pool[jb.cs_off + jb.cn - 1u];
    };
    ker.template step_r1_or_ftc<true, BatchN>(n,
      [&](uint32_t k) { const auto& b = bot_cs(k); return b.floor == 0u && sc.jobs[k].prev_w < m.V && (b.k == 1u || b.v == m.root_trans[sc.jobs[k].prev_w]); },
      [&](uint32_t k) { return sc.jobs[k].prev_w; }, [&](uint32_t k) { return bot_cs(k).v; }, [&](uint32_t k) { return sc.jobs[k].a0; },
      [&](uint32_t k) { return bot_cs(k).k; }, [&](uint32_t k) { return bot_cs(k).longest != 0u; },
      [&](uint32_t k, const Edge& eb, const ExclNode* bnd) { sc.fst_bot[k] = eb; sc.bot_nd[k] = bnd; (eb.dst ? pathB[nB++] : pathA[nA++]) = k; });
    auto pf_job_hot = [&](uint32_t k) __attribute__((always_inline)) {
      const LeftSplitJob& jb = sc.jobs[k];
      prefetch_cand_hot(splits, jb.cid);
      if (jb.ct_in_leaf && jb.ct_l > jb.ct_l2 && jb.ct_leaf_pos + 1 < m.corpus_len) prefetch_corpus(jb.ct_leaf_pos + 1);
    };

    // ---- Stage 2: Path A — Fast path when bot_hop misses (a0 absent after prev_w) ----
    if (nA) {
      for_prefetched<PF>(nA, [&](uint32_t ai) { pf_job_hot(pathA[ai]); }, [&](uint32_t ai) {
        const uint32_t k = pathA[ai];
        const LeftSplitJob& jb = sc.jobs[k];
        const CandHot& ch = splits.hot[jb.cid];
        const bool alive = (jb.alive != 0u);
        uint64_t tot_c_base = 0;
        const double base_scale = compute_base_scale(ch, alive, tot_c_base);
        double prod = 1.0, bits = 0.0;
        uint8_t ok = 1u;
        const bool xw_al = bot_cs(k).hit_w;
        acc_prob(prod, bits, ok, (jb.pred_p - jb.pred_backoff * jb.orig_base) + jb.pred_backoff * base_for_j0_of(ch, alive, jb.w_rcs, tot_c_base, base_scale, jb.prev_w, xw_al, false));
        const bool leaf_hit = jb.ct_in_leaf && jb.ct_l > jb.ct_l2 && stats.live_leaf(jb.ct_leaf_pos) &&
                              jb.ct_leaf_pos + 1 < m.corpus_len && m.corpus_at(jb.ct_leaf_pos + 1) == ch.w;
        const CurStep* cs_arr = sc.cs_pool + jb.cs_off;
        for (uint32_t j = 1u; j < len_b; ++j) {
          Affine chain_j;
          if (leaf_hit) chain_j.append_interval(m.discounts.product(jb.ct_l2 + 1u + j, jb.ct_l + j, 0), 1u, true);
          for (uint32_t ii = 0u; ii < jb.cn; ++ii) if (cs_arr[ii].hit_w) append_src_only(chain_j, cs_arr[ii], j);
          const StateRef pair = (j == 1u) ? ch.pair01_ref() : ((j == 2u && ch.ext3_idx != UINT32_MAX) ? splits.ext3[ch.ext3_idx].pair12 : splits.pair_dst[splits.offsets[jb.cid] + j]);
          const ExclNode* pc = nullptr;
          const bool pa = pair && stats.alive_ref(pair, &pc);
          acc_prob(prod, bits, ok, finish_internal_row(jb, ch, jb.cid, j, piece_of(jb, j), alive, jb.w_rcs, tot_c_base, base_scale, chain_j, pa, pc));
        }
        sc.cost_out[k] = finalize_bits(prod, bits, ok);
      });
    }
    if (!nB) return;

    // ---- Stage 3: Path B — Wavefront climb cur_cache for a0 ----
    uint32_t active_b[BatchN], n_act = 0u;
    for (uint32_t bi = 0u; bi < nB; ++bi) {
      const uint32_t k = pathB[bi], cn = sc.jobs[k].cn;
      sc.fst_arr[bi][cn - 1u] = sc.fst_bot[k];
      sc.fst_nd[bi][cn - 1u] = sc.bot_nd[k];
      for (uint32_t ii = 0u; ii + 1u < cn; ++ii) {
        sc.fst_arr[bi][ii] = {};
        sc.fst_nd[bi][ii] = nullptr;
      }
      if (cn >= 2u) active_b[n_act++] = bi;
    }
    for (uint32_t step = 1u; n_act > 0u; ++step) {
      uint32_t next_act = 0u;
      auto act_cs = [&](uint32_t ai) __attribute__((always_inline)) -> const CurStep& {
        const LeftSplitJob& jb = sc.jobs[pathB[active_b[ai]]];
        return sc.cs_pool[jb.cs_off + jb.cn - 1u - step];
      };
      ker.template step_r1_or_ftc<false, BatchN>(n_act, [](uint32_t) { return false; }, [](uint32_t) { return 0u; },
        [&](uint32_t ai) { return act_cs(ai).v; }, [&](uint32_t ai) { return sc.jobs[pathB[active_b[ai]]].a0; },
        [&](uint32_t ai) { return act_cs(ai).k; }, [&](uint32_t ai) { return act_cs(ai).longest != 0u; },
        [&](uint32_t ai, const Edge& ed, const ExclNode* nd) {
          const uint32_t bi = active_b[ai], ii = sc.jobs[pathB[bi]].cn - 1u - step;
          sc.fst_arr[bi][ii] = ed;
          sc.fst_nd[bi][ii] = nd;
          if (ed.dst && ii > 0u) active_b[next_act++] = bi;
        });
      n_act = next_act;
    }

    // ---- Stage 4a: Path B j == 0 -> p0 ----
    double p_prod[BatchN], bits_acc[BatchN], bscale_arr[BatchN];
    uint64_t tot_c_arr[BatchN];
    uint32_t leaf_tok_arr[BatchN];
    uint8_t prod_ok[BatchN], leaf_live_arr[BatchN], pa_arr[BatchN];
    const ExclNode* pc_arr[BatchN];
    for_prefetched<PF>(nB, [&](uint32_t bi) { pf_job_hot(pathB[bi]); }, [&](uint32_t bi) {
      const LeftSplitJob& jb = sc.jobs[pathB[bi]];
      const CandHot& ch = splits.hot[jb.cid];
      const bool alive = (jb.alive != 0u);
      bscale_arr[bi] = compute_base_scale(ch, alive, tot_c_arr[bi]);
      Affine chain0;
      uint32_t leaf_tok = m.V;
      bool leaf_live = false;
      if (jb.ct_in_leaf && jb.ct_l > jb.ct_l2 && stats.live_leaf(jb.ct_leaf_pos) && jb.ct_leaf_pos + 1 < m.corpus_len) {
        leaf_tok = m.corpus_at(jb.ct_leaf_pos + 1);
        leaf_live = true;
        if (leaf_tok < m.V) chain0.append_interval(m.discounts.product(jb.ct_l2 + 1u, jb.ct_l, 0), 1u, leaf_tok == ch.w || leaf_tok == ch.a0);
      }
      leaf_tok_arr[bi] = leaf_tok;
      leaf_live_arr[bi] = uint8_t(leaf_live);
      const CurStep* cs_arr = sc.cs_pool + jb.cs_off;
      for (uint32_t ii = 0u; ii < jb.cn; ++ii) {
        const auto& cs = cs_arr[ii];
        const auto& fst_e = sc.fst_arr[bi][ii];
        const uint32_t hi = cs.k - uint32_t(cs.longest);
        if (cs.longest) {
          const uint32_t incoming = cs.cw, count = fst_e.count;
          uint32_t ov = 0u;
          if (count && incoming) {
            const int ov_ex = (!(ch.flags & CandHot::kWInB) && (ch.flags & CandHot::kHasOv))
                ? exact_ov_at(splits, ch, jb.cid, cs.v, cs.k, cs.floor, incoming, count, cs.src_dst, fst_e.dst, jb.prev_w, ch.a0) : -1;
            ov = (ov_ex >= 0) ? std::min({count, incoming, uint32_t(ov_ex)}) : est_cap(count, incoming, fst_e.dst ? cs.par_cs : 0u);
          }
          Row r = cs.row;
          if constexpr (Ext) {
            const bool can_cls = use_cls && (jb.pos > cs.k) && doc;
            uint32_t xp = can_cls ? doc[jb.pos - cs.k - 1u] : 0u;
            if (can_cls && xp == ch.w) xp = ch.a_last;
            append_merged_cls(r, chain0, incoming, count, incoming, ov, cs.k + 1u, can_cls ? cs.v : IdxT(0), cs.k, xp, jb.prev_w, ch.a0, true, ch.w, 0u);
          } else append_merged_row(r, chain0, incoming, count, incoming, ov, cs.k + 1u);
        }
        if (hi > cs.floor) {
          uint32_t deg = cs.deg;
          if (fst_e.dst && cs.hit_w && deg > 1) --deg;
          if (deg) chain0.append_interval(m.discounts.product(cs.floor + 1u, hi, Discounts::rbin(deg)), deg, fst_e.dst.valid() || cs.hit_w);
        }
      }
      p_prod[bi] = 1.0;
      bits_acc[bi] = 0.0;
      prod_ok[bi] = 1u;
      const bool xw_al = cs_arr[jb.cn - 1u].hit_w;
      acc_prob(p_prod[bi], bits_acc[bi], prod_ok[bi], chain0.apply(base_for_j0_of(ch, alive, jb.w_rcs, tot_c_arr[bi], bscale_arr[bi], jb.prev_w, xw_al, true)));
      const ExclNode* pc1 = nullptr;
      const StateRef p01 = ch.pair01_ref();
      pa_arr[bi] = uint8_t(p01 && stats.alive_ref(p01, &pc1));
      pc_arr[bi] = pc1;
    });

    // ---- Stage 4b: Unified wavefront for j = 1 .. len_b - 1 ----
    constexpr uint32_t kPingN = (LenB == 2u || LenB == 3u) ? 1u : 2u, kPB = (LenB == 2u) ? 1u : BatchN, kPS = (LenB == 2u) ? 1u : 16u;
    [[maybe_unused]] StateRef dst_ping[kPingN][kPB][kPS];
    [[maybe_unused]] const ExclNode* nd_ping[kPingN][kPB][kPS];
    for (uint32_t j = 1u; j < len_b; ++j) {
      const bool has_next = (LenB != 2u) && (j + 1u < len_b);
      auto cur_dst_at = [&](uint32_t bi, uint32_t ii) __attribute__((always_inline)) {
        return (LenB == 2u || j == 1u) ? sc.fst_arr[bi][ii].dst : dst_ping[(j - 2u) % kPingN][bi][ii];
      };
      auto cur_nd_at = [&](uint32_t bi, uint32_t ii) __attribute__((always_inline)) {
        return (LenB == 2u || j == 1u) ? sc.fst_nd[bi][ii] : nd_ping[(j - 2u) % kPingN][bi][ii];
      };
      auto set_nxt = [&]([[maybe_unused]] uint32_t bi, [[maybe_unused]] uint32_t ii,
                         [[maybe_unused]] const StateRef& d, [[maybe_unused]] const ExclNode* nd) __attribute__((always_inline)) {
        if constexpr (LenB != 2u) {
          dst_ping[(j - 1u) % kPingN][bi][ii] = d;
          nd_ping[(j - 1u) % kPingN][bi][ii] = nd;
        }
      };
      struct QItem {
        uint8_t bi, ii;
        uint32_t depth;
        StateRef ref;
      };
      QItem qs[kCap];
      Row res_row[kCap];
      uint32_t res_cnt[kCap], n_q = 0u;
      uint16_t slot_of[BatchN][16];
      for (uint32_t bi = 0u; bi < nB; ++bi) {
        const LeftSplitJob& jb = sc.jobs[pathB[bi]];
        if (j > 1u) {
          const CandHot& ch = splits.hot[jb.cid];
          const StateRef pair = (j == 2u && ch.ext3_idx != UINT32_MAX) ? splits.ext3[ch.ext3_idx].pair12 : splits.pair_dst[splits.offsets[jb.cid] + j];
          const ExclNode* pc = nullptr;
          pa_arr[bi] = uint8_t(pair && stats.alive_ref(pair, &pc));
          pc_arr[bi] = pc;
        }
        const CurStep* cs_arr = sc.cs_pool + jb.cs_off;
        const uint32_t piece = piece_of(jb, j);
        for (uint32_t ii = 0u; ii < jb.cn; ++ii) {
          if (has_next) set_nxt(bi, ii, {}, nullptr);
          const StateRef rd = cur_dst_at(bi, ii);
          if (!rd) continue;
          if (!cs_arr[ii].longest) {
            if (has_next && pa_arr[bi]) {
              const ExclNode* nnd = nullptr;
              const StateRef nd_r = stats.next_ref(rd, piece, &nnd, &ftc);
              set_nxt(bi, ii, nd_r, nnd);
            }
            continue;
          }
          slot_of[bi][ii] = uint16_t(n_q);
          qs[n_q++] = {uint8_t(bi), uint8_t(ii), cs_arr[ii].k + j, rd};
        }
      }
      if (n_q) {
        ker.template step_mixed<true, true, kCap>(n_q,
          [&](uint32_t q) { return qs[q].ref; }, [&](uint32_t q) { return qs[q].depth; },
          [&](uint32_t q) { return piece_of(sc.jobs[pathB[qs[q].bi]], j); }, [&](uint32_t q) { return pa_arr[qs[q].bi] != 0u; },
          [&](uint32_t q) { return cur_nd_at(qs[q].bi, qs[q].ii); },
          [&](uint32_t q, const ContInfo& ci, uint8_t flg) {
            res_row[q] = ci.row;
            res_cnt[q] = 0u;
            if (has_next && flg && pa_arr[qs[q].bi]) {
              const uint8_t bi = qs[q].bi, ii = qs[q].ii;
              const ExclNode* nnd = nullptr;
              const StateRef nd_r = stats.next_ref(qs[q].ref, piece_of(sc.jobs[pathB[bi]], j), &nnd, &ftc);
              set_nxt(bi, ii, nd_r, nnd);
            }
          },
          [&](uint32_t q, const Edge& ed, const ExclNode* nd, uint8_t flg) { res_cnt[q] = ed.count; if (has_next && !flg) set_nxt(qs[q].bi, qs[q].ii, ed.dst, nd); });
      }
      for_prefetched<PF>(nB, [&](uint32_t bi) { prefetch_cand_hot(splits, sc.jobs[pathB[bi]].cid); }, [&](uint32_t bi) {
        const LeftSplitJob& jb = sc.jobs[pathB[bi]];
        const CandHot& ch = splits.hot[jb.cid];
        const uint32_t piece = piece_of(jb, j);
        const bool palive = (pa_arr[bi] != 0u);
        Affine chain;
        if (leaf_live_arr[bi]) {
          const uint32_t leaf_tok = leaf_tok_arr[bi];
          const bool src = (leaf_tok == ch.w);
          const size_t st_j = jb.ct_leaf_pos + 1u + size_t(j);
          const bool matched = (leaf_tok == ch.a0 && st_j < m.corpus_len) && (j == 1u || m.slice_equals(jb.ct_leaf_pos + 2u, splits.sequence(jb.cid) + 1u, j - 1u));
          const uint32_t nxt = matched ? m.corpus_at(st_j) : m.V;
          if (src || nxt < m.V) {
            const uint32_t d_l = 1u + uint32_t(src && nxt < m.V && nxt != piece);
            chain.append_interval(m.discounts.product(jb.ct_l2 + 1u + j, jb.ct_l + j, Discounts::rbin(d_l)), d_l, src || nxt == piece);
          }
        }
        const CurStep* cs_arr = sc.cs_pool + jb.cs_off;
        for (uint32_t ii = 0u; ii < jb.cn; ++ii) {
          const auto& cs = cs_arr[ii];
          const StateRef rd = cur_dst_at(bi, ii);
          if (!rd) { if (cs.hit_w) append_src_only(chain, cs, j); continue; }
          const uint32_t hk = cs.k, hi = hk - uint32_t(cs.longest);
          if (cs.longest) {
            const uint16_t sl = slot_of[bi][ii];
            Row r = res_row[sl];
            const uint32_t count = res_cnt[sl];
            const uint32_t ov = (count && cs.cw) ? est_cap(count, cs.cw, cs.par_cs) : 0u;
            if constexpr (Ext) {
              const bool can_cls = use_cls && (rd.kind == StateRef::Node3 && jb.pos > hk) && doc;
              const IdxT cv = can_cls ? m.clamp_len_flat(rd.a, hk + j) : IdxT(0);
              uint32_t xp = can_cls ? doc[jb.pos - hk - 1u] : 0u;
              if (can_cls && xp == ch.w) xp = ch.a_last;
              append_merged_cls(r, chain, 0u, count, cs.cw, ov, hk + j + 1u, cv, hk + j, xp, UINT32_MAX, piece, false, ch.w, cs.cw > ov ? 1u : 0u);
            } else append_merged_row(r, chain, 0u, count, cs.cw, ov, hk + j + 1u);
          }
          if (hi > cs.floor) walk_j_interval(stats, chain, rd, hi, cs.floor, j, piece, palive, cs.hit_w, &ftc);
        }
        const double pj = finish_internal_row(jb, ch, jb.cid, j, piece, jb.alive != 0u, jb.w_rcs, tot_c_arr[bi], bscale_arr[bi], chain, palive, pc_arr[bi]);
        acc_prob(p_prod[bi], bits_acc[bi], prod_ok[bi], pj);
        if (!has_next) sc.cost_out[pathB[bi]] = finalize_bits(p_prod[bi], bits_acc[bi], prod_ok[bi]);
      });
    }
  }

  struct BridgeArgs {
    const StateRef& wc_ref;
    uint32_t m_dep, t, z, wdeg;
    bool wz_alive;
    BridgeMemo& memo;
    uint32_t rw_vi = UINT32_MAX;
    bool has_rw_vi = false;
    uint32_t tok_a = UINT32_MAX, tok_b = UINT32_MAX;
    uint64_t b_bloom = UINT64_MAX;
    FastTransCache<IdxT>* ftc = nullptr;
  };

  template <bool LOO> [[gnu::always_inline]] inline Affine finish_bridge_n3_impl(
      const FastStats<LOO>& stats, const StateRef& bnd, const ContInfo& ci, const Edge& ed, const ExclNode* na, const BridgeArgs& ba) const {
    const uint32_t cs0 = ed.count;
    Row r = ci.row;
    if (ba.wdeg) {
      BridgeDelta bd{};
      if (ci.row.total) {
        auto add_single_wc = [&](uint32_t yw) __attribute__((always_inline)) {
          if (yw >= m.V) return;
          if (const uint32_t x = (yw == ba.z) ? cs0 : stats.edge(bnd, ba.m_dep, yw, true, ba.ftc).count) bd.add(x, +1);
        };
        auto call_bd = [&]() __attribute__((always_inline)) {
          return bridge_delta<LOO>(stats, bnd, ba.wc_ref, ba.m_dep, ba.t, ba.memo, na, bnd.kind == StateRef::Node3,
                                   ba.rw_vi, ba.has_rw_vi, ba.tok_a, ba.tok_b, ba.b_bloom);
        };
        if ((ba.wdeg == 1 && ba.wz_alive) || (ci.degree == 1 && cs0)) {
          if (ba.wz_alive && cs0) bd.add(cs0, +1);
        } else if (ba.t == 0u && ba.memo.first && bnd.kind == StateRef::Node3 && ba.wc_ref.kind == StateRef::Node3) {
          bd = call_bd();
        } else if (ba.wc_ref.kind == StateRef::Leaf) {
          const size_t pw = size_t(ba.wc_ref.a), p1w = pw + 1;
          if (stats.live_leaf(pw) && p1w < m.corpus_len && stats.live_leaf(p1w)) add_single_wc(m.corpus_at(p1w));
        } else if (ba.wc_ref.kind == StateRef::Node3 && m.node_is_inline(size_t(ba.wc_ref.a))) {
          if (stats.alive(m.node_inline_dst(size_t(ba.wc_ref.a)))) add_single_wc(m.node_inline_tok(size_t(ba.wc_ref.a)));
        } else if (ba.t && bnd.kind == StateRef::Node3 && ba.wc_ref.kind == StateRef::Node3) {
          const uint32_t da = flat_deg(size_t(bnd.a)), db = flat_deg(size_t(ba.wc_ref.a));
          if (std::min(da, db) <= 8u) {
            if (da <= db) {
              m.for_non_sep_edges(bnd.a, [&](uint32_t y, IdxT d_a) {
                if (y == ba.z) { if (cs0 && ba.wz_alive) bd.add(cs0, +1); }
                else if (const uint64_t x = uint64_t(stats.cstar(LinkT(ba.m_dep), d_a));
                         x && stats.next_ref(ba.wc_ref, y, nullptr, ba.ftc).valid()) bd.add(x, +1);
              });
            } else {
              m.for_non_sep_edges(ba.wc_ref.a, [&](uint32_t y, IdxT d_b) {
                if (y == ba.z) { if (cs0 && ba.wz_alive) bd.add(cs0, +1); }
                else if (stats.alive(d_b)) add_single_wc(y);
              });
            }
          } else bd = call_bd();
        } else bd = call_bd();
      }
      r.apply_bridge(ba.wdeg, bd);
    }
    return r.total ? r.layer(cs0 + uint32_t(ba.wz_alive), m.discounts.at(ba.m_dep + 1u, Discounts::rbin(r.total))) : Affine{};
  }

  template <bool LOO> [[gnu::always_inline]] inline Affine finish_bridge_n3_after_edge(
      const FastStats<LOO>& stats, const StateRef& bnd, const StateRef& wc_ref, uint32_t m_dep, uint32_t t, uint32_t z, uint32_t wdeg, bool wz_alive,
      BridgeMemo& memo, const ContInfo& ci, const Edge& ed, const ExclNode* na, uint32_t rw_vi, bool has_rw_vi,
      uint32_t tok_a, uint32_t tok_b, const uint64_t* rw_bloom_ptr, uint32_t bloom_cid, FastTransCache<IdxT>* ftc) const {
    return finish_bridge_n3_impl<LOO>(stats, bnd, ci, ed, na,
      {wc_ref, m_dep, t, z, wdeg, wz_alive, memo, rw_vi, has_rw_vi, tok_a, tok_b, rw_bloom_ptr ? rw_bloom_ptr[bloom_cid] : UINT64_MAX, ftc});
  }

  template <bool LOO> Affine del_bridge_layer(
      const FastStats<LOO>& stats, const Cursor& bc, const StateRef& wc_ref, uint32_t m_dep, uint32_t t, uint32_t z, uint32_t wdeg, bool wz_alive,
      BridgeMemo& memo, Cursor* advance_bc = nullptr, uint32_t rw_vi = UINT32_MAX, bool has_rw_vi = false, bool force_edge_zero = false,
      uint32_t tok_a = UINT32_MAX, uint32_t tok_b = UINT32_MAX, uint32_t known_vi_a = UINT32_MAX,
      bool has_vi_a = false, uint64_t b_bloom = UINT64_MAX, const ContInfo* known_ci_a = nullptr, FastTransCache<IdxT>* ftc = nullptr) const {
    auto empty_bridge = [&]() -> Affine {
      if (advance_bc) *advance_bc = Cursor{};
      if (!wdeg) return {};
      const double d0 = m.discounts.at(m_dep + 1u, Discounts::rbin(wdeg))[0];
      return {wz_alive ? (1.0 - d0) / double(wdeg) : 0.0, d0};
    };
    if (!bc.l) return empty_bridge();
    const StateRef bnd = cursor_ref(bc, m_dep);
    if (!bnd) return empty_bridge();
    auto wc_has = [&](uint32_t y) -> bool {
      return (y == z) ? wz_alive : (wc_ref && stats.next_ref(wc_ref, y).valid());
    };
    auto finish_single = [&](Row r, uint32_t y_only, uint32_t x_only, uint32_t cs0, const StateRef& adv_dst) -> Affine {
      if (advance_bc) *advance_bc = exact_cursor(adv_dst, m_dep + 1u);
      if (wdeg) {
        BridgeDelta bd{};
        if (x_only && y_only < m.V && wc_has(y_only)) bd.add(x_only, +1);
        r.apply_bridge(wdeg, bd);
      }
      return r.layer(cs0 + uint32_t(wz_alive), m.discounts.at(m_dep + 1u, Discounts::rbin(r.total)));
    };
    auto single_leaf_bridge = [&](size_t pos) -> Affine {
      const size_t p1 = pos + 1;
      const uint32_t nxt = (p1 < m.corpus_len) ? m.corpus_at(p1) : m.V;
      if (nxt >= m.V) return empty_bridge();
      const bool p1_live = stats.live_leaf(p1), hit_z = (!force_edge_zero && nxt == z && p1_live);
      const uint32_t x_only = (p1_live && p1 != size_t(m_dep)) ? 1u : 0u;
      return finish_single(Row{1u, {1u, 0u, 0u}}, nxt, x_only, hit_z ? x_only : 0u, hit_z ? StateRef::make_leaf(p1) : StateRef{});
    };
    if (bnd.kind == StateRef::Leaf) return stats.live_leaf(size_t(bnd.a)) ? single_leaf_bridge(size_t(bnd.a)) : empty_bridge();
    if (bnd.kind == StateRef::Pair2) {
      const size_t pa = size_t(bnd.a), pb = size_t(bnd.b);
      const bool la = stats.live_leaf(pa), lb = stats.live_leaf(pb);
      if (!la || !lb) return (la || lb) ? single_leaf_bridge(la ? pa : pb) : empty_bridge();
      const ContInfo ci = stats.node_cont(bnd, m_dep);
      if (!ci.degree) return empty_bridge();
      const Edge ed = force_edge_zero ? Edge{} : stats.edge(bnd, m_dep, z);
      if (advance_bc) *advance_bc = exact_cursor(ed.dst, m_dep + 1u);
      Row r = ci.row;
      if (wdeg) {
        const uint32_t ya = (pa + 1 < m.corpus_len) ? m.corpus_at(pa + 1) : m.V, yb = (pb + 1 < m.corpus_len) ? m.corpus_at(pb + 1) : m.V;
        const bool is_exact = (pa < size_t(m_dep) || pb < size_t(m_dep) || m.corpus_at(pa - size_t(m_dep)) != m.corpus_at(pb - size_t(m_dep)));
        const bool la1 = (ya < m.V) && stats.live_leaf(pa + 1), lb1 = (yb < m.V) && stats.live_leaf(pb + 1);
        BridgeDelta bd{};
        if (!is_exact) {
          if (la1 && wc_has(ya)) bd.add(1u, +1);
          if (lb1 && yb != ya && wc_has(yb)) bd.add(1u, +1);
        }
        else if (ya == yb) {
          if (la1 || lb1) {
            const uint32_t x = (la1 && lb1) ? r.total : ((la1 ? pa : pb) + 1 == size_t(m_dep) ? 0u : 1u);
            if (x && wc_has(ya)) bd.add(x, +1);
          }
        } else if (r.total) {
          if (la1 && pa + 1 != size_t(m_dep) && wc_has(ya)) bd.add(1u, +1);
          if (lb1 && pb + 1 != size_t(m_dep) && wc_has(yb)) bd.add(1u, +1);
        }
        r.apply_bridge(wdeg, bd);
      }
      return r.total ? r.layer(ed.count + uint32_t(wz_alive), m.discounts.at(m_dep + 1u, Discounts::rbin(r.total))) : Affine{};
    }
    const ExclNode* na = (!LOO) ? nullptr : (has_vi_a ? (known_vi_a != UINT32_MAX ? &stats.ex->nodes[known_vi_a] : nullptr) : stats.find_excl(bnd.a));
    const ContInfo ci = (!na && known_ci_a) ? *known_ci_a : stats.node_cont_n3(bnd.a, m_dep, na);
    if (ci.row.total && ci.degree == 1u) {
      const size_t ba_idx = size_t(bnd.a);
      bool is_i = false;
      uint32_t y_only = 0;
      IdxT dst_only = 0;
      if constexpr (CM::kIsFlat24) {
        if (ba_idx >= n_hot) {
          const auto cn = cn_ptr[ba_idx - n_hot];
          if ((is_i = (CM::cold_is_inl(cn) != 0u))) {
            y_only = m.cold_inline_tok(cn);
            dst_only = m.cold_inline_dst(cn);
          }
        } else {
          const auto& fv = fn_ptr[ba_idx];
          if ((is_i = (flat_is_inline(fv) != 0u))) {
            y_only = m.inline_tok(fv);
            dst_only = m.inline_dst(fv);
          }
        }
      } else {
        const auto& fv = fn_ptr[ba_idx];
        if ((is_i = (flat_is_inline(fv) != 0u))) {
          y_only = m.inline_tok(fv);
          dst_only = m.inline_dst(fv);
        }
      }
      if (is_i) {
        const uint32_t x_only = (size_t(dst_only) >= m.leaf_base && m.leaf_pos_of(dst_only) == size_t(m_dep)) ? 0u : ci.row.total;
        const StateRef adv_dst = (!force_edge_zero && y_only == z) ? stats.live_dst(dst_only) : StateRef{};
        return finish_single(ci.row, y_only, x_only, adv_dst ? x_only : 0u, adv_dst);
      }
    }
    Edge ed{};
    if (ci.row.total && !force_edge_zero) {
      if (tok_a < m.V) {
        uint32_t cs1_fast = 255u;
        const IdxT raw = m.ea_trans_r1_cs1(tok_a, bnd.a, z, cs1_fast);
        ed = stats.resolve_raw_edge(raw, m_dep, true, cs1_to_lc(m_dep, cs1_fast));
      } else ed = stats.edge(bnd, m_dep, z, true, ftc);
    }
    if (advance_bc) *advance_bc = exact_cursor(ed.dst, m_dep + 1u);
    return finish_bridge_n3_impl<LOO>(stats, bnd, ci, ed, na,
      {wc_ref, m_dep, t, z, wdeg, wz_alive, memo, rw_vi, has_rw_vi, tok_a, tok_b, b_bloom, ftc});
  }

  template <bool LOO> Affine del_score_restored(
      const FastStats<LOO>& stats, const Cursor& st, const Cursor* bcs, uint32_t shift, uint32_t z, uint32_t t,
      IdxT w_root, bool w_alive, BridgeMemo& memo, [[maybe_unused]] const uint32_t* doc = nullptr, [[maybe_unused]] uint32_t eval_pos = 0,
      [[maybe_unused]] const uint32_t* seq = nullptr, [[maybe_unused]] const ClassFold* cfold = nullptr, [[maybe_unused]] bool* out_t0_ay_alive = nullptr) const {
    Affine chain;
    uint32_t k = st.l;
    IdxT cur = st.v3;
    bool need_source = w_alive && k > t;
    uint32_t deg = 0;
    bool hit = false;
    if (st.in_leaf && k > std::max(st.l2, t)) {
      const uint32_t fl = std::max(st.l2, t), next = st.leaf_next(m);
      const bool live = next < m.V && stats.live_leaf(st.leaf_pos);
      if (live) chain.append_interval(m.discounts.product(fl + 1u + shift, k + shift, 0), 1u, next == z);
      if (need_source && fl == t) {
        deg = uint32_t(live);
        hit = live && next == z && stats.live_leaf(st.leaf_pos + 1);
        need_source = false;
      }
      k = fl;
    }
    auto step_node = [&](const StateRef& r, uint32_t fl, bool longest) {
      const uint32_t hi = k - uint32_t(longest);
      const auto ed = stats.edge(r, k, z, longest);
      const auto ci = stats.node_cont(r, k);
      if (longest && ci.row.total) {
        Affine lay = ci.row.layer(ed.count, m.discounts.at(k + shift + 1u, Discounts::rbin(ci.row.total)));
        if constexpr (Ext) {
          if (use_cls && r.kind == StateRef::Node3 && !m.node_is_inline(size_t(r.a)) && eval_pos > k && lay.keep < 1.0 - 1e-15 && doc) {
            const uint32_t p1 = (k == 1u && eval_pos >= 1u) ? doc[eval_pos - 1u] : UINT32_MAX;
            lay = apply_cls_mod(lay, query_cls_layer_fold<LOO>(r.a, k, doc[eval_pos - k - 1u], p1, z, UINT64_MAX, ed.dst.valid(), cfold));
          }
        }
        chain.append(lay.direct, lay.keep);
      }
      if (hi > fl && ci.degree) chain.append_interval(m.discounts.product(fl + 1u + shift, hi + shift, Discounts::rbin(ci.degree)), ci.degree, ed.dst.valid());
      if (need_source && fl == t) { deg = ci.degree; hit = ed.dst.valid(); need_source = false; }
    };
    if (st.in_p2 && k > std::max(st.l3, t)) {
      const uint32_t fl = std::max(st.l3, t);
      const bool longest = (st.p2_a < size_t(k) || st.p2_b < size_t(k) || m.corpus_at(st.p2_a - size_t(k)) != m.corpus_at(st.p2_b - size_t(k)));
      step_node(StateRef::make_p2(st.p2_a, st.p2_b), fl, longest);
      k = fl;
    }
    while (k > t && cur) {
      IdxT link = 0;
      uint32_t cur_len = 0;
      m.node_link_and_len(size_t(cur), link, cur_len);
      if (link) m.prefetch_node(size_t(link));
      const uint32_t floor = std::max(uint32_t(m.flat_len(size_t(link))), t);
      step_node(StateRef::make_node3(cur), floor, cur_len == k);
      cur = link;
      k = floor;
    }
    const StateRef wc_ref = t ? cursor_ref(st, t + 1u) : ref_of(w_root);
    for (uint32_t s = shift; s; --s) {
      Cursor next_bc{};
      Affine bl = del_bridge_layer<LOO>(stats, bcs[s - 1u], wc_ref, t + s, t, z, deg, hit, memo,
                                        (Ext && use_cls && !t && s == 1u && out_t0_ay_alive) ? &next_bc : nullptr);
      if constexpr (Ext) {
        if (use_cls) {
          if (!t && s == 1u && out_t0_ay_alive) *out_t0_ay_alive = (next_bc.l != 0u);
          if (bcs[s - 1u].l && bl.keep < 1.0 - 1e-15 && seq) {
            const StateRef bnd = cursor_ref(bcs[s - 1u], t + s);
            if (bnd.kind == StateRef::Node3 && !m.node_is_inline(size_t(bnd.a)) && uint32_t(m.flat_len(size_t(bnd.a))) == t + s) {
              const uint32_t x_pre = seq[shift - s];
              const uint32_t p1 = (t + s == 1u) ? seq[shift] : UINT32_MAX;
              const bool live_y = stats.next_ref(bnd, z).valid();
              bl = apply_cls_mod(bl, query_cls_layer_add<LOO>(bnd.a, t + s, x_pre, p1, z, live_y, (w_alive && hit && !live_y) ? 1u : 0u, cfold));
            }
          }
        }
      }
      chain.append(bl.direct, bl.keep);
    }
    return chain;
  }

  // ---- [6.7] LooCtx, Candidate Prep & Local/Right Microblock Corpus Scan ----
  static constexpr uint32_t kMultiSplit = UINT32_MAX, kNoCand = UINT32_MAX - 1u;
  struct SlotStore {
    bool c32 = false;
    BigVec<uint32_t> s32;
    BigVec<uint64_t> s64;
    void resize(size_t n, bool compact) { c32 = compact; if (c32) s32.resize(n); else s64.resize(n); }
    void clear() { BigVec<uint32_t>().swap(s32); BigVec<uint64_t>().swap(s64); }
    [[gnu::always_inline]] inline void set(size_t i, uint64_t es) {
      if (c32) s32[i] = (es == UINT64_MAX) ? UINT32_MAX : ((es & CM::kInlineSlotFlag) ? (0x80000000u | uint32_t(es & ~CM::kInlineSlotFlag)) : uint32_t(es));
      else s64[i] = es;
    }
    [[gnu::always_inline]] inline uint64_t get(size_t i) const {
      if (!c32) return s64[i];
      const uint32_t pe = s32[i];
      return (pe == UINT32_MAX) ? UINT64_MAX : ((pe & 0x80000000u) ? (CM::kInlineSlotFlag | uint64_t(pe & 0x7FFFFFFFu)) : uint64_t(pe));
    }
  };

  struct SparseEdgeMap {
    static constexpr size_t kShards = 16;
    struct Entry {
      IdxT v;
      uint32_t tok, val;
    };
    struct Shard {
      BigVec<Entry> tab;
      size_t mask = 0;
      void build(const std::vector<Entry>& it) {
        if (it.empty()) { mask = 0; tab.clear(); return; }
        size_t cap = 32;
        while (cap < it.size() * 5 / 2 + 8) cap <<= 1;
        mask = cap - 1;
        tab.assign(cap, Entry{IdxT(0), 0u, 0u});
        for (const auto& e : it) {
          size_t s = size_t(hash_vt(e.v, e.tok)) & mask;
          while (tab[s].v) s = (s + 1) & mask;
          tab[s] = e;
        }
      }
      [[gnu::always_inline]] inline uint32_t find(IdxT v, uint32_t tok) const {
        if (!mask) return UINT32_MAX;
        for (size_t s = size_t(hash_vt(v, tok)) & mask; ; s = (s + 1) & mask) {
          if (!tab[s].v) return UINT32_MAX;
          if (tab[s].v == v && tab[s].tok == tok) return tab[s].val;
        }
      }
    } shards[kShards];
    static inline uint64_t hash_vt(IdxT v, uint32_t tok) {
      return mix64((uint64_t(v) * 0x9e3779b97f4a7c15ULL) ^ (uint64_t(tok) * 0xbf58476d1ce4e5b9ULL));
    }
    [[gnu::always_inline]] inline uint32_t find(IdxT v, uint32_t tok) const {
      return shards[size_t(v) & (kShards - 1)].find(v, tok);
    }
  };

  struct SparseClsCellMap {
    static constexpr size_t kShards = 16;
    struct Entry { uint32_t key, slot; };
    struct Shard {
      BigVec<Entry> tab;
      size_t mask = 0;
      void build(const std::vector<Entry>& it) {
        if (it.empty()) { mask = 0; tab.clear(); return; }
        size_t cap = 32;
        while (cap < it.size() * 5 / 2 + 8) cap <<= 1;
        mask = cap - 1;
        tab.assign(cap, Entry{0u, 0u});
        for (const auto& e : it) {
          size_t s = size_t(mix64(e.key)) & mask;
          while (tab[s].slot) s = (s + 1) & mask;
          tab[s] = e;
        }
      }
      [[gnu::always_inline]] inline uint32_t find(uint32_t key) const {
        if (!mask) return UINT32_MAX;
        for (size_t s = size_t(mix64(key)) & mask; ; s = (s + 1) & mask) {
          if (!tab[s].slot) return UINT32_MAX;
          if (tab[s].key == key) return tab[s].slot - 1u;
        }
      }
    } shards[kShards];
    [[gnu::always_inline]] inline uint32_t find(uint32_t key) const { return shards[key & (kShards - 1u)].find(key); }
  };

  struct FloatAdd { float v = 0.0f; inline void add(const FloatAdd& o) { v += o.v; } };
  struct LHItem {
    uint32_t w;
    IdxT v;
    uint64_t esw;
    uint32_t esa0;
  };

  struct CandAuxF {
    float loc_R1_Z = 0, loc_R2_Z = 0, emp_den_loo_sub = 0, emp_den_doc0_w = 0, emp_num_loo_sub = 0, dlost_bits = 0;
  };

  struct ClsCtx {
    ZeroBuf<ClsCellSlot> cls_cell_c, cls_cell_f;
    std::vector<TTASLock> cls_locks_c, cls_locks_f;
    std::array<ClsGrpGrad, 64> cls_grp_c{};
    std::vector<ClsGrpGrad> cls_grp_f;
    std::vector<CandClsAux> cls_caux;
    SparseClsCellMap sparse_cls_c, sparse_cls_f;
  };

  struct LooCtx {
    CandidateIndex splits;
    size_t n_cands, nd, M, lbase;
    int nt;
    FastStats<false> full_st;
    BigVec<uint32_t> block_doc;
    DualRankBits dual_rb;
    size_t E_n3 = 0, E_p2 = 0, E_leaf = 0;
    ZeroBuf<RowGradF> row_grad;
    ZeroBuf<FloatAdd> row_grad_b;
    ZeroBuf<EdgeSlot12> n3_edge_slot;
    ZeroBuf<uint16_t> p2_slot0, p2_slot1, leaf_edge_alpha;
    std::vector<TTASLock> row_locks, edge_locks, caux_locks;
    std::conditional_t<Ext, ClsCtx, EmptyField> cl{};
    std::vector<uint32_t> cand_a0, doc_order, base_lost, cand_owner, cid_order;
    bool compact_es32 = false, sparse_mode = false, use_cache = false, use_loo = true;
    BigVec<uint64_t> left1_off, left_hot_off;
    BigVec<uint32_t> left1_x, left_hot_esa032;
    BigVec<IdxT> left_hot_v;
    SlotStore left1_es, left_hot_esw;
    BigVec<uint64_t> edge_n3_shared;
    std::vector<double> R1_Z, R2_Z, G_Nraw;
    std::vector<CandAuxF> caux;
    std::vector<BaseZeroAcc> base_zero, emp_zero;
    std::vector<uint64_t> tot_counts;
    std::vector<BaseWordGradD> g_base_num, g_emp_num;
    std::vector<uint64_t> cand_w_bits, act_base_bits, act_emp_bits;
    RankBits act_row_rb;
    BigVec<uint64_t> act_v2_bits;
    SparseEdgeMap sparse_edges;
    BigVec<IdxT> p2_dst_sparse;
    double sum_R1_Z = 0.0, sum_R2_Z = 0.0, sum_G_Nraw = 0.0, avg_invZ0 = 0.0;
    LooCtx(const PerturbTurboEngine& e, const std::vector<const Rule*>& rules, bool cache, bool loo)
        : splits(rules), n_cands(rules.size()), nd(e.m.doc_starts.size() - 1), M(e.m.corpus_len), lbase(e.m.leaf_base),
          nt(worker_count(nd, e.m.threads)), full_st{e.m, nullptr, e.n_states, e.active_vocab_cnt},
          compact_es32((e.E_out < (1ULL << 31)) && (e.n_states < (1ULL << 31))), sparse_mode((e.n_states >= 4096) && (n_cands * 24 < size_t(e.m.V))),
          use_cache(cache), use_loo(loo) {}
  };

  template <typename V> static inline void free_vec(V& v) { std::decay_t<V>().swap(v); }
  static inline size_t prefix_sum_1d(const BigVec<uint32_t>& cnt, BigVec<uint64_t>& off) {
    off.assign(cnt.size() + 1, 0);
    size_t tot = 0;
    for (size_t i = 0; i < cnt.size(); ++i) { off[i] = uint64_t(tot); tot += cnt[i]; }
    off[cnt.size()] = uint64_t(tot);
    return tot;
  }

  static inline size_t prefix_sum_tcnt(std::vector<std::vector<uint64_t>>& tcnt, BigVec<uint64_t>& off, size_t n_keys, int nt = 1) {
    off.assign(n_keys + 1, 0);
    const size_t ntb = tcnt.size();
    if (nt <= 1 || n_keys < 4096u) {
      size_t tot = 0;
      for (size_t k = 0; k < n_keys; ++k) {
        off[k] = uint64_t(tot);
        for (size_t t = 0; t < ntb; ++t) {
          const uint64_t c = tcnt[t][k];
          tcnt[t][k] = uint64_t(tot);
          tot += size_t(c);
        }
      }
      off[n_keys] = uint64_t(tot);
      return tot;
    }
    const int ntw = worker_count(n_keys, nt);
    std::vector<size_t> seg_sum(size_t(ntw), 0), seg_off(size_t(ntw) + 1, 0);
    parallel_for(n_keys, ntw, [&](size_t lo, size_t hi, int tid) {
      size_t loc = 0;
      for (size_t k = lo; k < hi; ++k) {
        off[k] = uint64_t(loc);
        for (size_t t = 0; t < ntb; ++t) {
          const uint64_t c = tcnt[t][k];
          tcnt[t][k] = uint64_t(loc);
          loc += size_t(c);
        }
      }
      seg_sum[size_t(tid)] = loc;
    });
    for (int t = 0; t < ntw; ++t) seg_off[size_t(t) + 1] = seg_off[size_t(t)] + seg_sum[size_t(t)];
    parallel_for(n_keys, ntw, [&](size_t lo, size_t hi, int tid) {
      const uint64_t base = uint64_t(seg_off[size_t(tid)]);
      if (!base) return;
      for (size_t k = lo; k < hi; ++k) off[k] += base;
      for (size_t t = 0; t < ntb; ++t) {
        uint64_t* p = tcnt[t].data();
        for (size_t k = lo; k < hi; ++k) p[k] += base;
      }
    });
    off[n_keys] = uint64_t(seg_off[size_t(ntw)]);
    return seg_off[size_t(ntw)];
  }

  template <typename KeyFn>
  static void parallel_bucket_sort_desc(size_t n, int nt, uint64_t min_key, KeyFn&& key_fn, std::vector<uint32_t>& out) {
    constexpr uint32_t kHist = 4096u;
    if (nt <= 1 || n < 16384u) {
      out.clear();
      out.reserve(n);
      for (size_t i = 0; i < n; ++i) if (key_fn(i) >= min_key) out.push_back(uint32_t(i));
      std::sort(out.begin(), out.end(), [&](uint32_t a, uint32_t b) { return key_fn(a) > key_fn(b); });
      return;
    }
    const int ntw = worker_count(n, nt);
    std::vector<std::vector<uint32_t>> hist(static_cast<size_t>(ntw));
    std::vector<std::vector<uint32_t>> big(static_cast<size_t>(ntw));
    parallel_for(n, ntw, [&](size_t lo, size_t hi, int tid) {
      auto& h = hist[size_t(tid)];
      h.assign(kHist, 0u);
      auto& bg = big[size_t(tid)];
      for (size_t i = lo; i < hi; ++i) {
        const uint64_t k = key_fn(i);
        if (k < min_key) continue;
        if (k < kHist) ++h[size_t(k)];
        else bg.push_back(uint32_t(i));
      }
    });
    std::vector<uint32_t> all_big;
    for (int t = 0; t < ntw; ++t) all_big.insert(all_big.end(), big[size_t(t)].begin(), big[size_t(t)].end());
    std::sort(all_big.begin(), all_big.end(), [&](uint32_t a, uint32_t b) {
      const uint64_t ka = key_fn(a), kb = key_fn(b);
      return ka != kb ? ka > kb : a < b;
    });
    size_t tot = all_big.size();
    for (int k = int(kHist) - 1; k >= int(min_key); --k)
      for (int t = 0; t < ntw; ++t) {
        const uint32_t c = hist[size_t(t)][size_t(k)];
        hist[size_t(t)][size_t(k)] = uint32_t(tot);
        tot += c;
      }
    out.resize(tot);
    if (!all_big.empty()) std::copy(all_big.begin(), all_big.end(), out.begin());
    parallel_for(n, ntw, [&](size_t lo, size_t hi, int tid) {
      uint32_t* h = hist[size_t(tid)].data();
      uint32_t* op = out.data();
      for (size_t i = lo; i < hi; ++i) {
        const uint64_t k = key_fn(i);
        if (k >= min_key && k < kHist) op[h[size_t(k)]++] = uint32_t(i);
      }
    });
  }

  [[gnu::always_inline]] inline uint32_t doc_of(const LooCtx& ctx, size_t p) const {
    if (!p || !ctx.nd) return kNone32;
    uint32_t d = ctx.block_doc[p >> kBlockShift];
    while (d + 1 < ctx.nd && p > m.doc_starts[d + 1]) ++d;
    return p >= m.doc_starts[d + 1] ? kNone32 : d;
  }

  std::vector<size_t> make_edge_splits(int nb) const {
    std::vector<size_t> sp(size_t(nb) + 1, n_states);
    sp[0] = 1;
    for (int t = 1; t < nb; ++t) {
      if (n_states > 1 && E_out > 0) {
        const uint64_t tgt = (uint64_t(E_out) * uint64_t(t)) / uint64_t(nb);
        size_t lo = 1, hi = n_states;
        while (lo < hi) {
          const size_t mid = lo + ((hi - lo) >> 1);
          if (m.eoff(mid) < tgt) lo = mid + 1;
          else hi = mid;
        }
        sp[size_t(t)] = std::max(sp[size_t(t - 1)], lo);
      } else sp[size_t(t)] = 1 + ((n_states > 1 ? n_states - 1 : 0) * size_t(t)) / size_t(nb);
    }
    return sp;
  }

  template <typename Fn> [[gnu::always_inline]] inline void for_deep_multi_edges(size_t v_lo, size_t v_hi, Fn&& on_edge) const {
    auto run = [&](auto p28_tag) {
      constexpr bool P28 = decltype(p28_tag)::value;
      const size_t lo_s = std::max<size_t>(1, v_lo), hot_hi = std::min(v_hi, n_hot);
      for (size_t v = lo_s; v < hot_hi; ++v) {
        const auto& fv = fn_ptr[v];
        if (flat_is_inline(fv) || m.flat_len(v) < 2) continue;
        const uint64_t eb = uint64_t(fv.edge_begin), ee = uint64_t(fn_ptr[v + 1].edge_begin) - uint64_t(flat_has_sep(fv));
        if (ee <= eb + 1u) continue;
        const IdxT u = static_cast<IdxT>(fv.link);
        const uint32_t bmeta = (m.ea.has_bkt && (ee - eb) >= CM::EdgeAccel::kBktMinDeg) ? m.lookup_bkt_meta(static_cast<IdxT>(v)) : 0u;
        auto find_tok = [&](uint32_t q) -> uint64_t {
          if (bmeta) return m.edge_search_bkt(eb, bmeta, q, nullptr);
          if constexpr (P28) return EdgeStore<IdxT>::template find_u48<28>(e6_ptr, eb, ee, q, nullptr);
          else return m.edges.find_range(eb, ee, q, nullptr);
        };
        if constexpr (P28) {
          const uint8_t* ep = e6_ptr + 6 * eb;
          for (uint64_t e = eb; e < ee; ++e, ep += 6) on_edge(static_cast<IdxT>(v), u, e, uint32_t((load_u64_unaligned(ep) << 16) >> 44), find_tok);
        } else {
          for (uint64_t e = eb; e < ee; ++e) on_edge(static_cast<IdxT>(v), u, e, m.etok(size_t(e)), find_tok);
        }
      }
      if constexpr (CM::kIsFlat24) {
        for (size_t v = std::max(lo_s, n_hot); v < v_hi; ++v) {
          const auto cn = cn_ptr[v - n_hot];
          if (CM::cold_is_inl(cn)) continue;
          const uint64_t eb = uint64_t(cn.w0), ee = eb + CM::cold_edge_cnt(cn) - CM::cold_has_sep(cn);
          if (ee <= eb + 1u) continue;
          const IdxT u = static_cast<IdxT>(cn.link);
          auto find_tok = [&](uint32_t q) -> uint64_t {
            if constexpr (P28) { return EdgeStore<IdxT>::template find_u48<28>(e6_ptr, eb, ee, q, nullptr); }
            return m.edges.find_range(eb, ee, q, nullptr);
          };
          if constexpr (P28) {
            const uint8_t* ep = e6_ptr + 6 * eb;
            for (uint64_t e = eb; e < ee; ++e, ep += 6) on_edge(static_cast<IdxT>(v), u, e, uint32_t((load_u64_unaligned(ep) << 16) >> 44), find_tok);
          } else {
            for (uint64_t e = eb; e < ee; ++e) on_edge(static_cast<IdxT>(v), u, e, m.etok(size_t(e)), find_tok);
          }
        }
      }
    };
    if (__builtin_expect(fast_p28, 1)) run(std::true_type{});
    else run(std::false_type{});
  }

  template <typename T, typename PutFn> void scatter_by_w(std::vector<BigVec<T>>& tb, BigVec<uint64_t>& off, PutFn&& put) const {
    BigVec<uint32_t> cnt(m.V, 0);
    for (const auto& v : tb) for (const auto& it : v) ++cnt[it.w];
    const size_t tot = prefix_sum_1d(cnt, off);
    BigVec<uint64_t> cur(off.begin(), off.begin() + m.V);
    put(tot, tb, cur);
    for (auto& v : tb) free_vec(v);
  }

  void pack_left_hot(LooCtx& ctx, std::vector<BigVec<LHItem>>& lbuf, std::vector<std::vector<uint64_t>>* lcnt = nullptr) const {
    if (!lcnt) {
      scatter_by_w(lbuf, ctx.left_hot_off, [&](size_t tot, const auto& tb, auto& cur) {
        ctx.left_hot_v.resize(tot);
        ctx.left_hot_esw.resize(tot, ctx.compact_es32);
        if (ctx.compact_es32) ctx.left_hot_esa032.resize(tot);
        for (const auto& v : tb) for (const auto& it : v) {
          const size_t p = size_t(cur[it.w]++);
          ctx.left_hot_v[p] = it.v;
          ctx.left_hot_esw.set(p, it.esw);
          if (ctx.compact_es32) ctx.left_hot_esa032[p] = it.esa0;
        }
      });
      return;
    }
    const size_t ntb = lbuf.size(), tot = prefix_sum_tcnt(*lcnt, ctx.left_hot_off, m.V, ctx.nt);
    ctx.left_hot_v.resize(tot);
    ctx.left_hot_esw.resize(tot, ctx.compact_es32);
    if (ctx.compact_es32) ctx.left_hot_esa032.resize(tot);
    parallel_for(ntb, int(ntb), [&](size_t t0, size_t t1, int) {
      IdxT* out = ctx.left_hot_v.data();
      uint32_t* oea = ctx.compact_es32 ? ctx.left_hot_esa032.data() : nullptr;
      for (size_t t = t0; t < t1; ++t) {
        uint64_t* cur = (*lcnt)[t].data();
        for (const auto& it : lbuf[t]) {
          const size_t p = size_t(cur[it.w]++);
          out[p] = it.v;
          ctx.left_hot_esw.set(p, it.esw);
          if (ctx.compact_es32) oea[p] = it.esa0;
        }
        free_vec(lbuf[t]);
      }
    });
  }

  void build_left1(LooCtx& ctx, bool with_es) const {
    const size_t Vp1 = size_t(m.V) + 1;
    const int ntb = worker_count(Vp1, ctx.nt);
    if (!ctx.cand_w_bits.empty()) {
      const uint64_t* cwb = ctx.cand_w_bits.data();
      struct L1I {
        uint32_t w, x;
        uint64_t es;
      };
      std::vector<BigVec<L1I>> tb(static_cast<size_t>(ntb));
      parallel_for(Vp1, ntb, [&](size_t lo, size_t hi, int tid) {
        for (size_t x = lo; x < hi; ++x) {
          for_followers_full_slot(ref_of(m.root_trans[x]), [&](uint32_t w, uint64_t es, const StateRef&) {
            if ((cwb[w >> 6] >> (w & 63)) & 1ULL) tb[size_t(tid)].push_back({w, uint32_t(x), es});
          });
        }
      });
      scatter_by_w(tb, ctx.left1_off, [&](size_t tot, const auto& b, auto& cur) {
        ctx.left1_x.resize(tot);
        if (with_es) ctx.left1_es.resize(tot, ctx.compact_es32);
        for (const auto& v : b) for (const auto& it : v) {
          const size_t p = size_t(cur[it.w]++);
          ctx.left1_x[p] = it.x;
          if (with_es) ctx.left1_es.set(p, it.es);
        }
      });
      return;
    }
    auto for_rx = [&](size_t x, auto&& fn) __attribute__((always_inline)) {
      for_followers_full_slot(ref_of(m.root_trans[x]), [&](uint32_t w, uint64_t es, const StateRef&) { if (ctx.splits.head[w]) fn(w, es); });
    };
    std::vector<size_t> x_sp(size_t(ntb) + 1, Vp1);
    x_sp[0] = 0;
    if (ntb > 1) {
      std::vector<uint64_t> cw(Vp1 + 1, 0ULL);
      for (size_t x = 0; x < Vp1; ++x) {
        const IdxT r = m.root_trans[x];
        uint64_t d = 0ULL;
        if (r) {
          if (size_t(r) < n_hot) d = flat_is_inline(fn_ptr[size_t(r)]) ? 1ULL : uint64_t(fn_ptr[size_t(r) + 1].edge_begin - fn_ptr[size_t(r)].edge_begin);
          else if (size_t(r) < n_states) {
            if constexpr (CM::kIsFlat24) {
              const auto cn = cn_ptr[size_t(r) - n_hot];
              d = CM::cold_is_inl(cn) ? 1ULL : uint64_t(CM::cold_edge_cnt(cn));
            }
          } else d = (size_t(r) < m.leaf_base) ? 2ULL : 1ULL;
        }
        cw[x + 1] = cw[x] + d + 1ULL;
      }
      const uint64_t tot_w = cw[Vp1];
      for (int t = 1; t < ntb; ++t) {
        const uint64_t tgt = (tot_w * uint64_t(t)) / uint64_t(ntb);
        x_sp[size_t(t)] = size_t(std::lower_bound(cw.begin() + ptrdiff_t(x_sp[size_t(t - 1)]), cw.end(), tgt) - cw.begin());
        if (x_sp[size_t(t)] > Vp1) x_sp[size_t(t)] = Vp1;
      }
    }
    std::vector<std::vector<uint64_t>> lcnt(static_cast<size_t>(ntb));
    parallel_for(size_t(ntb), ntb, [&](size_t t0, size_t t1, int) {
      for (size_t tid = t0; tid < t1; ++tid) {
        lcnt[tid].assign(m.V, 0ULL);
        uint64_t* cnt = lcnt[tid].data();
        for (size_t x = x_sp[tid], xe = x_sp[tid + 1]; x < xe; ++x) for_rx(x, [&](uint32_t w, uint64_t) { ++cnt[w]; });
      }
    });
    const size_t tot_l1 = prefix_sum_tcnt(lcnt, ctx.left1_off, m.V, ctx.nt);
    ctx.left1_x.resize(tot_l1);
    if (with_es) ctx.left1_es.resize(tot_l1, ctx.compact_es32);
    if (tot_l1 >= 65536u && ntb > 1) {
      parallel_for(tot_l1, ntb, [&](size_t lo, size_t hi, int) {
        uint32_t* ox = ctx.left1_x.data();
        for (size_t i = lo; i < hi; i += 1024u) ox[i] = 0u;
        if (with_es) {
          if (ctx.left1_es.c32) {
            uint32_t* e32 = ctx.left1_es.s32.data();
            for (size_t i = lo; i < hi; i += 1024u) e32[i] = 0u;
          }
          else {
            uint64_t* e64 = ctx.left1_es.s64.data();
            for (size_t i = lo; i < hi; i += 512u) e64[i] = 0ULL;
          }
        }
      });
    }
    parallel_for(size_t(ntb), ntb, [&](size_t t0, size_t t1, int) {
      struct SIt {
        size_t pos;
        uint32_t x;
        uint64_t es;
      };
      SIt buf[256];
      uint32_t* const out_x = ctx.left1_x.data();
      for (size_t tid = t0; tid < t1; ++tid) {
        uint64_t* cur = lcnt[tid].data();
        uint32_t bn = 0u;
        auto flush_b = [&]() {
          for_prefetched<16u>(bn,
            [&](uint32_t i) __attribute__((always_inline)) {
              const size_t p = buf[i].pos;
              __builtin_prefetch(out_x + p, 1, 0);
              if (with_es) {
                if (ctx.left1_es.c32) __builtin_prefetch(ctx.left1_es.s32.data() + p, 1, 0);
                else __builtin_prefetch(ctx.left1_es.s64.data() + p, 1, 0);
              }
            },
            [&](uint32_t i) __attribute__((always_inline)) {
              const size_t p = buf[i].pos;
              out_x[p] = buf[i].x;
              if (with_es) ctx.left1_es.set(p, buf[i].es);
            });
          bn = 0u;
        };
        for (size_t x = x_sp[tid], xe = x_sp[tid + 1]; x < xe; ++x)
          for_rx(x, [&](uint32_t w, uint64_t es) { buf[bn++] = {size_t(cur[w]++), uint32_t(x), es}; if (bn == 256u) flush_b(); });
        if (bn) flush_b();
      }
    });
  }

  template <typename InLeftFn, typename OnA0Fn, typename OnOtherFn>
  [[gnu::always_inline]] inline void for_novel_bigrams(
      const LooCtx& ctx, size_t cid, const uint32_t* seq, uint32_t len_b, const StateRef& rw, uint32_t a0, uint32_t a_last,
      bool rb_a_last_a0, InLeftFn&& in_left, OnA0Fn&& on_a0, OnOtherFn&& on_other) const {
    for (uint32_t j = 1; j < len_b; ++j) {
      if (ctx.splits.pair_dst[ctx.splits.offsets[cid] + j]) continue;
      const uint32_t u = seq[j - 1], vt = seq[j];
      bool dup = false;
      for (uint32_t q = 1; q < j && !dup; ++q) dup = (seq[q - 1] == u && seq[q] == vt);
      if (dup) continue;
      if (vt == a0) { if (!in_left(u) && !(u == a_last && rb_a_last_a0)) on_a0(u); }
      else if (!(u == a_last && ctx.full_st.next_ref(rw, vt))) on_other(u, vt);
    }
  }

  [[gnu::always_inline]] inline void fill_sub_b(const LooCtx& ctx, size_t cid, const StateRef& rl,
                                                const uint32_t* seq, uint32_t lb, uint32_t s_lim, StateRef* out) const {
    for (uint32_t s = 0, sl = 1; s < s_lim; ++s, ++sl) {
      out[s] = sl == 1u ? rl
             : (sl == 2u ? ctx.splits.pair_dst[ctx.splits.offsets[cid] + lb - 1u]
             : (sl == lb ? ctx.splits.full_B_dst[cid]
                         : walk_full(StateRef{IdxT(0), IdxT(0), StateRef::Node3}, seq + (lb - sl), sl)));
    }
  }

  template <typename OnStep> [[gnu::always_inline]] inline void for_internal_b(const LooCtx& ctx, size_t cid, const uint32_t* seq, uint32_t lb, OnStep&& fn) const {
    auto ws = [&](const uint32_t* s, uint32_t n) {
      return walk_full(StateRef{IdxT(0), IdxT(0), StateRef::Node3}, s, n);
    };
    for (uint32_t j = 1; j < lb; ++j) for (uint32_t md = 1; md <= j; ++md) {
      const StateRef vj = md == 1u ? root_ref_of(seq[j - 1u]) : (md == 2u ? ctx.splits.pair_dst[ctx.splits.offsets[cid] + j - 1u] : ws(seq + (j - md), md));
      if (!vj || !fn(j, md, seq[j], vj, (vj.kind == StateRef::Node3 && md >= 2u) ? (md == 2u ? root_ref_of(seq[j - 2u]) : ws(seq + (j - md), md - 1u)) : StateRef{})) break;
    }
  }

  template <typename OnStep> [[gnu::always_inline]] inline void walk_prefix_chain(const LooCtx& ctx, uint32_t ul, const StateRef& da, const uint32_t* seq, uint32_t lb, OnStep&& fn) const {
    StateRef cur = (da && da.kind != StateRef::Leaf) ? da : StateRef{}, nxt{};
    for (uint32_t j = 1; j < lb && cur; cur = nxt, ++j) {
      uint64_t ej = cur.kind == StateRef::Node3 ? m.edge_slot(cur.a, seq[j]) : UINT64_MAX;
      nxt = cur.kind == StateRef::Node3 ? (ej == UINT64_MAX ? StateRef{} : ref_of(m.edst_slot(ej))) : ctx.full_st.next_ref(cur, seq[j]);
      fn(j, ul + j, seq[j], cur, ej, nxt);
      if (j + 1u < lb && nxt.kind == StateRef::Leaf) break;
    }
  }

  template <typename OnEdge> [[gnu::always_inline]] inline void walk_cand_right(
      const LooCtx& ctx, const StateRef& rw, uint32_t w, uint32_t a0, uint32_t al,
      uint32_t s_lim, const StateRef* isb, uint32_t iow, OnEdge&& fn) const {
    auto dfs = [&](auto&& self, uint32_t t, const StateRef& dw, const StateRef& sy, const StateRef* sb, uint32_t ow) -> void {
      const uint32_t deg = (dw.kind == StateRef::Node3 && !m.node_is_inline(size_t(dw.a))) ? m.deg_non_sep(dw.a) : 0u;
      SortedCursor mc[kMaxB];
      for (uint32_t s = 0; s < s_lim; ++s) mc[s] = deg >= 4u ? SortedCursor(*this, sb[s], uint64_t(deg) * 16ULL) : SortedCursor{};
      for_followers_full_slot(dw, [&](uint32_t yr, uint64_t ew, const StateRef& dwn) {
        const uint32_t y = yr == w ? a0 : yr;
        StateRef nb[kMaxB]{};
        uint64_t esb[kMaxB];
        std::fill_n(esb, s_lim, UINT64_MAX);
        for (uint32_t s = 0; s < s_lim && sb[s]; ++s) {
          if (sb[s].kind == StateRef::Node3) {
            if (yr != w && mc[s].is_sorted_arr) nb[s] = mc[s].advance_sorted(y, &esb[s]);
            else {
              IdxT ds = 0;
              esb[s] = (!t && !s && al < m.V) ? m.ea_slot_r1(al, sb[s].a, y, &ds) : m.find_edge_packed(sb[s].a, y, &ds);
              nb[s] = esb[s] == UINT64_MAX ? StateRef{} : ref_of(ds);
            }
          } else nb[s] = ctx.full_st.next_ref(sb[s], y);
          if (!nb[s]) break;
        }
        const uint32_t own = fn(t, dw, sy, sb, ow, yr, y, ew, dwn, nb, esb);
        if (yr != w && nb[0] && nb[0].kind != StateRef::Leaf && t + 1u < kMaxRightDepth) {
          const StateRef nsy = !t ? root_ref_of(y) : (sy ? ctx.full_st.next_ref(sy, y) : StateRef{});
          if (nb[0].kind == StateRef::Node3 || nsy.kind == StateRef::Node3 || t < 3u) self(self, t + 1u, dwn, nsy, nb, own);
        }
      });
    };
    dfs(dfs, 0u, rw, StateRef{}, isb, iow);
  }

  template <typename Fn> [[gnu::always_inline]] inline void for_left_hot_cid(const LooCtx& ctx, uint32_t w, IdxT rw_id, uint32_t a0, Fn&& fn) const {
    const size_t lhb = size_t(ctx.left_hot_off[w]), lhe = size_t(ctx.left_hot_off[w + 1]);
    for_prefetched<8u>(lhe - lhb,
      [&](size_t oi) __attribute__((always_inline)) {
        const size_t p = lhb + oi;
        m.prefetch_node(size_t(ctx.left_hot_v[p]));
        if (ctx.compact_es32) {
          prefetch_edge(size_t(ctx.left_hot_esw.get(p)));
          if (const uint32_t pa0 = ctx.left_hot_esa032[p]; pa0 != UINT32_MAX) prefetch_edge(size_t(pa0));
        }
      },
      [&](size_t oi) __attribute__((always_inline)) {
        const size_t p = lhb + oi;
        const IdxT v = ctx.left_hot_v[p];
        IdxT da0 = 0;
        uint64_t ea;
        if (ctx.compact_es32 && ctx.left_hot_esa032[p] != UINT32_MAX) {
          ea = uint64_t(ctx.left_hot_esa032[p]);
          da0 = m.edst(size_t(ea));
        } else {
          ea = m.edge_slot_out(v, a0, &da0);
          if (ea == UINT64_MAX) return;
        }
        if (size_t(rw_id) < n_states) for (IdxT lv = static_cast<IdxT>(m.node_link(size_t(v))); lv; lv = static_cast<IdxT>(m.node_link(size_t(lv)))) if (lv == rw_id) return;
        const uint64_t ew = ctx.left_hot_esw.get(p);
        fn(v, ew, ref_of(m.edst(size_t(ew))), ea, ref_of(da0));
      });
  }

  void discover_sparse_demand(LooCtx& ctx) const {
    constexpr size_t kSh = SparseEdgeMap::kShards;
    const auto& splits = ctx.splits;
    struct RawE {
      IdxT v;
      uint32_t tok;
      uint64_t es;
    };
    const int ndt = worker_count(ctx.n_cands, ctx.nt), nsh = worker_count(kSh, ctx.nt);
    std::vector<std::vector<IdxT>> th_r(static_cast<size_t>(ndt));
    std::vector<std::array<std::vector<RawE>, kSh>> th_e(static_cast<size_t>(ndt));
    std::vector<std::vector<uint32_t>> th_b(static_cast<size_t>(ndt)), th_em(static_cast<size_t>(ndt));
    std::vector<std::array<std::vector<uint32_t>, kSh>> th_cc, th_cf;
    if constexpr (Ext) if (use_cls) {
      th_cc.resize(size_t(ndt));
      if (cs_.cls_has_fine) th_cf.resize(size_t(ndt));
    }
    parallel_for(ctx.n_cands, ndt, [&](size_t c_lo, size_t c_hi, int tid) {
      auto& rv = th_r[size_t(tid)];
      auto& bv = th_b[size_t(tid)];
      auto& ev_w = th_em[size_t(tid)];
      auto& esh = th_e[size_t(tid)];
      auto mr = [&](IdxT v) { if (v && size_t(v) < n_states) rv.push_back(v); };
      auto me = [&](IdxT v, uint32_t tk, uint64_t es) {
        if (v && size_t(v) < n_states && es != UINT64_MAX && !(es & CM::kInlineSlotFlag)) esh[size_t(v) & (kSh - 1)].push_back({v, tk, es});
      };
      auto mo = [&](IdxT v, uint32_t tk, uint64_t es, const StateRef& d) {
        if (d.kind == StateRef::Node3) me(v, tk, es);
      };
      auto mcls = [&]([[maybe_unused]] uint32_t u_tok, [[maybe_unused]] uint32_t y_tok) {
        if constexpr (Ext) {
          if (use_cls && u_tok < m.V && y_tok < m.V) {
            const uint8_t lab = m.classes.labels[u_tok];
            const uint32_t kc = uint32_t(lab >> m.classes.coarse_shift) * m.V + y_tok;
            if (m.classes.bottom_c[kc] > 0u) th_cc[size_t(tid)][kc & (kSh - 1u)].push_back(kc);
            if (cs_.cls_has_fine) {
              const uint32_t kf = uint32_t(m.classes.fine_map[lab]) * m.V + y_tok;
              if (m.classes.bottom_f[kf] > 0u) th_cf[size_t(tid)][kf & (kSh - 1u)].push_back(kf);
            }
          }
        }
      };
      for (size_t cid = c_lo; cid < c_hi; ++cid) {
        const IdxT rw_id = splits.root[cid];
        if (!rw_id || splits.w_in_B[cid]) continue;
        const uint32_t w = splits.words[cid], lb = splits.length(cid), *seq = splits.sequence(cid), a0 = seq[0], al = seq[lb - 1], s_lim = std::min(lb, kMaxB);
        const StateRef rw = ref_of(rw_id), rl = root_ref_of(al);
        for (uint32_t j = 0; j < lb; ++j) { ev_w.push_back(seq[j]); bv.push_back(seq[j]); }
        if constexpr (Ext) if (use_cls) {
          mcls(al, a0);
          for (uint32_t j = 1u; j < lb; ++j) mcls(seq[j - 1u], seq[j]);
        }
        auto dwalk = [&](IdxT u, uint32_t ul, uint64_t esa, const StateRef& da) {
          if (da.kind == StateRef::Node3) me(u, a0, esa);
          walk_prefix_chain(ctx, ul, da, seq, lb, [&](uint32_t, uint32_t cl, uint32_t aj, const StateRef& c, uint64_t ej, const StateRef& nx) {
            if (c.kind == StateRef::Node3 && uint32_t(m.node_len(size_t(c.a))) == cl) {
              mr(c.a);
              me(c.a, aj, ej);
            }
            if (c.kind == StateRef::Node3 && nx.kind == StateRef::Node3) me(c.a, aj, ej);
          });
        };
        const uint64_t* bsr = m.ea_rev_bits_for(a0);
        for (size_t p = size_t(ctx.left1_off[w]), pe = size_t(ctx.left1_off[w + 1]); p < pe; ++p) {
          const uint32_t x = ctx.left1_x[p];
          if constexpr (Ext) if (use_cls && x != w && x < m.V) mcls(x, a0);
          const StateRef rx = x != w ? ref_of(m.root_trans[x]) : StateRef{};
          if (rx.kind != StateRef::Node3) continue;
          const uint64_t ew = ctx.left1_es.get(p);
          const StateRef dw = ew != UINT64_MAX ? ref_of(m.edst_slot(ew)) : StateRef{};
          if (x < m.V) mo(rx.a, w, ew, dw);
          if (!dw || x >= m.V || (bsr && !((bsr[x >> 6] >> (x & 63)) & 1ULL))) continue;
          IdxT da0 = 0;
          const uint64_t ea = m.ea_slot_r1(x, rx.a, a0, &da0);
          if (ea == UINT64_MAX) continue;
          if (m.node_len(size_t(rx.a)) == 1) { mr(rx.a); me(rx.a, a0, ea); } dwalk(rx.a, 1u, ea, ref_of(da0));
        }
        StateRef isb[kMaxB]{};
        fill_sub_b(ctx, cid, rl, seq, lb, s_lim, isb);
        const StateRef v_fB = lb <= kMaxB ? isb[lb - 1u] : StateRef{};
        if (rl.kind == StateRef::Node3 && uint32_t(m.node_len(size_t(rl.a))) == 1u) mr(rl.a);
        walk_cand_right(ctx, rw, w, a0, al, s_lim, isb, 0u,
          [&](uint32_t t, const StateRef& dw, const StateRef& sy, const StateRef* sb, uint32_t,
              uint32_t yr, uint32_t y, uint64_t ew, const StateRef& dwn,
              const StateRef* nb, const uint64_t* esb) -> uint32_t {
          if (!t && yr != w) {
            if (nb[0]) bv.push_back(yr);
            if constexpr (Ext) if (use_cls) { mcls(w, yr); if (!nb[0]) mcls(al, yr); }
          }
          if (nb[0] && dw.kind == StateRef::Node3) mo(dw.a, yr, ew, dwn);
          if (t >= 1u && nb[0] && sy.kind == StateRef::Node3 && uint32_t(m.node_len(size_t(sy.a))) == t) {
            mr(sy.a);
            if (y < m.V) me(sy.a, y, m.edge_slot(sy.a, y));
          }
          for (uint32_t s = 0; s < s_lim && s + 1u < lb && sb[s]; ++s) if (sb[s].kind == StateRef::Node3 && uint32_t(m.node_len(size_t(sb[s].a))) == s + 1u + t && (s + 1u >= s_lim || !nb[s + 1u])) {
            mr(sb[s].a);
            me(sb[s].a, y, esb[s]);
          }
          if (lb <= kMaxB) if (const StateRef& vb = sb[lb - 1u]; vb.kind == StateRef::Node3 && uint32_t(m.node_len(size_t(vb.a))) == lb + t) {
            mr(vb.a);
            me(vb.a, y, esb[lb - 1u]);
          }
          if (yr != w) for (uint32_t s = 0; s < s_lim && nb[s]; ++s) if (sb[s].kind == StateRef::Node3 && nb[s].kind == StateRef::Node3) me(sb[s].a, y, esb[s]);
          return 0u;
        });
        for_internal_b(ctx, cid, seq, lb, [&](uint32_t j, uint32_t md, uint32_t aj, const StateRef& vj, const StateRef& pa) -> bool {
          if (vj.kind == StateRef::Node3 && uint32_t(m.node_len(size_t(vj.a))) == md) {
            mr(vj.a);
            if (aj < m.V) me(vj.a, aj, m.edge_slot(vj.a, aj));
          }
          if (pa.kind == StateRef::Node3) { me(pa.a, seq[j - 1u], m.edge_slot(pa.a, seq[j - 1u])); }
          return vj.kind != StateRef::Leaf;
        });
        if (v_fB.kind == StateRef::Node3 && lb >= 2u) {
          const StateRef pa = lb == 2u ? root_ref_of(a0)
                                       : walk_full(StateRef{IdxT(0), IdxT(0), StateRef::Node3}, seq, lb - 1u);
          if (pa.kind == StateRef::Node3) me(pa.a, al, m.edge_slot(pa.a, al));
        }
        for_left_hot_cid(ctx, w, rw_id, a0, [&](IdxT v, uint64_t ew, const StateRef& dw, uint64_t ea, const StateRef& da) {
          mo(v, w, ew, dw);
          mr(v);
          me(v, a0, ea);
          dwalk(v, uint32_t(m.node_len(size_t(v))), ea, da);
        });
      }
    });
    const size_t nw_v = (size_t(m.V) + 63) / 64;
    ctx.act_v2_bits.assign((n_states + 31) / 32, 0ULL);
    for (auto& v : th_r) {
      for (IdxT x : v) ctx.act_v2_bits[size_t(x) >> 5] |= 1ULL << ((size_t(x) & 31) << 1);
      free_vec(v);
    }
    ctx.act_row_rb.build(n_states, [&](size_t v) { return ((ctx.act_v2_bits[v >> 5] >> ((v & 31) << 1)) & 1ULL) != 0ULL; }, ctx.nt);
    struct ShOut { std::vector<typename SparseEdgeMap::Entry> ent; std::vector<IdxT> p2d; size_t c[3]{}, off[3]{}; } shs[kSh];
    parallel_for(kSh, nsh, [&](size_t s_lo, size_t s_hi, int) {
      for (size_t sh = s_lo; sh < s_hi; ++sh) {
        std::vector<RawE> buf;
        for (int t = 0; t < ndt; ++t) {
          auto& sv = th_e[size_t(t)][sh];
          buf.insert(buf.end(), sv.begin(), sv.end());
          free_vec(sv);
        }
        std::sort(buf.begin(), buf.end(), [](const RawE& a, const RawE& b) { return a.v != b.v ? a.v < b.v : a.tok < b.tok; });
        auto& so = shs[sh];
        so.ent.reserve(buf.size());
        for (size_t i = 0; i < buf.size(); ++i) if (!i || buf[i].v != buf[i - 1].v || buf[i].tok != buf[i - 1].tok) {
          const IdxT dst = m.edst(size_t(buf[i].es));
          const uint32_t ek = size_t(dst) < n_states ? 0u : (size_t(dst) < ctx.lbase ? (so.p2d.push_back(dst), 1u) : 2u);
          so.ent.push_back({buf[i].v, buf[i].tok, (ek << 30) | uint32_t(so.c[ek]++)});
        }
      }
    });
    size_t tot_e[3]{};
    for (auto& so : shs) {
      for (int k = 0; k < 3; ++k) { so.off[k] = tot_e[k]; tot_e[k] += so.c[k]; } for (const auto& e : so.ent) ctx.act_v2_bits[size_t(e.v) >> 5] |= 2ULL << ((size_t(e.v) & 31) << 1);
    }
    ctx.E_n3 = tot_e[0];
    ctx.E_p2 = tot_e[1];
    ctx.E_leaf = tot_e[2];
    ctx.p2_dst_sparse.resize(ctx.E_p2);
    parallel_for(kSh, nsh, [&](size_t s_lo, size_t s_hi, int) {
      for (size_t sh = s_lo; sh < s_hi; ++sh) {
        auto& so = shs[sh];
        if (!so.p2d.empty()) { std::copy(so.p2d.begin(), so.p2d.end(), ctx.p2_dst_sparse.data() + so.off[1]); }
        for (auto& e : so.ent) {
          const uint32_t ek = e.val >> 30;
          e.val = (ek << 30) | ((e.val & 0x3FFFFFFFu) + uint32_t(so.off[ek]));
        }
        ctx.sparse_edges.shards[sh].build(so.ent);
        free_vec(so.ent);
      }
    });
    ctx.act_base_bits.assign(nw_v, 0ULL);
    ctx.act_emp_bits.assign(nw_v, 0ULL);
    for (int t = 0; t < ndt; ++t) {
      for (uint32_t y : th_b[size_t(t)]) if (y < m.V) ctx.act_base_bits[y >> 6] |= 1ULL << (y & 63);
      for (uint32_t y : th_em[size_t(t)]) if (y < m.V) ctx.act_emp_bits[y >> 6] |= 1ULL << (y & 63);
    }
    ctx.row_grad.alloc_zero(ctx.act_row_rb.count());
    if (ctx.use_cache) ctx.row_grad_b.alloc_zero(ctx.act_row_rb.count());
    ctx.n3_edge_slot.alloc_zero(ctx.E_n3);
    ctx.p2_slot0.alloc_zero(ctx.E_p2);
    ctx.p2_slot1.alloc_zero(ctx.E_p2);
    ctx.leaf_edge_alpha.alloc_zero(ctx.E_leaf);
    if constexpr (Ext) {
      if (use_cls) {
        auto build_sparse_cls = [&](std::vector<std::array<std::vector<uint32_t>, kSh>>& th_k, SparseClsCellMap& smap, ZeroBuf<ClsCellSlot>& cbuf, std::vector<TTASLock>& locks) {
          std::vector<uint32_t> uniq[kSh];
          size_t off[kSh]{}, tot = 0;
          parallel_for(kSh, nsh, [&](size_t s_lo, size_t s_hi, int) {
            for (size_t sh = s_lo; sh < s_hi; ++sh) {
              auto& u = uniq[sh];
              for (int t = 0; t < ndt; ++t) {
                auto& sv = th_k[size_t(t)][sh];
                u.insert(u.end(), sv.begin(), sv.end());
                free_vec(sv);
              }
              std::sort(u.begin(), u.end());
              u.erase(std::unique(u.begin(), u.end()), u.end());
            }
          });
          for (size_t sh = 0; sh < kSh; ++sh) { off[sh] = tot; tot += uniq[sh].size(); }
          parallel_for(kSh, nsh, [&](size_t s_lo, size_t s_hi, int) {
            for (size_t sh = s_lo; sh < s_hi; ++sh) {
              std::vector<typename SparseClsCellMap::Entry> ent;
              ent.reserve(uniq[sh].size());
              for (size_t i = 0; i < uniq[sh].size(); ++i) ent.push_back({uniq[sh][i], uint32_t(off[sh] + i + 1u)});
              smap.shards[sh].build(ent);
              free_vec(uniq[sh]);
            }
          });
          cbuf.alloc_zero(tot);
          locks = std::vector<TTASLock>(kLocks);
        };
        build_sparse_cls(th_cc, ctx.cl.sparse_cls_c, ctx.cl.cls_cell_c, ctx.cl.cls_locks_c);
        if (cs_.cls_has_fine) build_sparse_cls(th_cf, ctx.cl.sparse_cls_f, ctx.cl.cls_cell_f, ctx.cl.cls_locks_f);
      }
    }
  }

  bool prepare_candidates(LooCtx& ctx) const {
    auto& splits = ctx.splits;
    if (!splits.index_sources(m)) return false;
    if (ctx.sparse_mode) {
      ctx.cand_w_bits.assign((size_t(m.V) + 63) / 64, 0ULL);
      for (uint32_t w = 0; w < m.V; ++w) if (splits.head[w]) ctx.cand_w_bits[w >> 6] |= 1ULL << (w & 63);
    }
    prepare_contexts(splits, ctx.nt);
    if (!ctx.sparse_mode) m.build_edge_accel(ctx.nt);
    else m.clear_edge_accel();
    m.build_edge_accel_root1(splits.pieces.data(), splits.root.data(), ctx.n_cands, ctx.nt, 9u << 20, ctx.sparse_mode && ctx.n_cands <= 1024);
    ctx.block_doc.resize((ctx.M >> kBlockShift) + 2);
    const size_t bd_last = ctx.block_doc.size() - 1;
    parallel_for(ctx.nd, ctx.nt, [&](size_t d_lo, size_t d_hi, int) {
      uint32_t* bdp = ctx.block_doc.data();
      for (size_t d = d_lo; d < d_hi; ++d) {
        const size_t sb = (d == 0) ? 0 : ((m.doc_starts[d] >> kBlockShift) + 1);
        const size_t eb = (d + 1 == ctx.nd) ? bd_last : (m.doc_starts[d + 1] >> kBlockShift);
        for (size_t b = sb; b <= eb; ++b) bdp[b] = uint32_t(d);
      }
    });
    ctx.row_locks = std::vector<TTASLock>(kLocks);
    ctx.edge_locks = std::vector<TTASLock>(kLocks);
    if (!ctx.sparse_mode) {
      const size_t nw_e = (E_out + 63) / 64, nsb = (nw_e + 7) / 8;
      const uint32_t SEP = m.V;
      ctx.dual_rb.words.assign(nw_e, DualRankBits::Word{0ULL, 0ULL});
      DualRankBits::Word* dwp = ctx.dual_rb.words.data();
      parallel_for(nw_e, ctx.nt, [&](size_t wlo, size_t whi, int) {
        for (size_t w = wlo; w < whi; ++w) {
          const size_t base = w << 6, lim = std::min<size_t>(64, E_out - base);
          uint64_t b3 = 0ULL, b2 = 0ULL;
          for (size_t j = 0; j < lim; ++j) {
            uint32_t tk;
            size_t dst;
            if (__builtin_expect(fast_p28, 1)) {
              const uint64_t raw = load_u64_unaligned(e6_ptr + 6 * (base + j));
              tk = uint32_t((raw << 16) >> 44);
              dst = size_t(raw & 0x0FFFFFFFULL);
            }
            else { tk = m.etok(base + j); dst = size_t(m.edst(base + j)); }
            if (tk != SEP) {
              if (dst < n_states) b3 |= 1ULL << j;
              else if (dst < ctx.lbase) b2 |= 1ULL << j;
            }
          }
          dwp[w] = {b3, b2};
        }
      });
      ctx.dual_rb.rb.resize(nsb + 1);
      const int ntsb = worker_count(nsb, ctx.nt);
      std::vector<uint64_t> sb_c3(size_t(ntsb), 0ULL), sb_c2(size_t(ntsb), 0ULL);
      parallel_for(nsb, ntsb, [&](size_t sb_lo, size_t sb_hi, int tid) {
        uint64_t a3 = 0, a2 = 0;
        for (size_t sb = sb_lo; sb < sb_hi; ++sb) {
          auto& bk = ctx.dual_rb.rb[sb];
          bk = DualRankBits::Block{};
          bk.b3 = a3;
          bk.b2 = a2;
          uint16_t s3 = 0, s2 = 0;
          for (size_t j = 0; j < 8 && ((sb << 3) + j) < nw_e; ++j) {
            bk.s3[j] = s3;
            bk.s2[j] = s2;
            const auto& wd = dwp[(sb << 3) + j];
            s3 += static_cast<uint16_t>(popcnt64(wd.n3));
            s2 += static_cast<uint16_t>(popcnt64(wd.p2));
          }
          a3 += s3;
          a2 += s2;
        }
        sb_c3[size_t(tid)] = a3;
        sb_c2[size_t(tid)] = a2;
      });
      std::vector<uint64_t> sb_o3(size_t(ntsb) + 1, 0ULL), sb_o2(size_t(ntsb) + 1, 0ULL);
      for (int t = 0; t < ntsb; ++t) {
        sb_o3[size_t(t) + 1] = sb_o3[size_t(t)] + sb_c3[size_t(t)];
        sb_o2[size_t(t) + 1] = sb_o2[size_t(t)] + sb_c2[size_t(t)];
      }
      if (ntsb > 1) {
        parallel_for(nsb, ntsb, [&](size_t sb_lo, size_t sb_hi, int tid) {
          const uint64_t o3 = sb_o3[size_t(tid)], o2 = sb_o2[size_t(tid)];
          if (!o3 && !o2) return;
          for (size_t sb = sb_lo; sb < sb_hi; ++sb) {
            ctx.dual_rb.rb[sb].b3 += o3;
            ctx.dual_rb.rb[sb].b2 += o2;
          }
        });
      }
      ctx.dual_rb.rb[nsb] = DualRankBits::Block{};
      ctx.dual_rb.rb[nsb].b3 = sb_o3[size_t(ntsb)];
      ctx.dual_rb.rb[nsb].b2 = sb_o2[size_t(ntsb)];
      ctx.E_n3 = ctx.dual_rb.count_n3();
      ctx.E_p2 = ctx.dual_rb.count_p2();
      ctx.E_leaf = E_out - ctx.E_n3 - ctx.E_p2;
      ctx.row_grad.alloc_zero(n_states);
      if (ctx.use_cache) ctx.row_grad_b.alloc_zero(n_states);
      ctx.n3_edge_slot.alloc_zero(ctx.E_n3);
      ctx.p2_slot0.alloc_zero(ctx.E_p2);
      ctx.p2_slot1.alloc_zero(ctx.E_p2);
      ctx.leaf_edge_alpha.alloc_zero(ctx.E_leaf);
      if constexpr (Ext) {
        if (use_cls) {
          ctx.cl.cls_cell_c.alloc_zero(size_t(cs_.cls_Gc) * m.V);
          ctx.cl.cls_locks_c = std::vector<TTASLock>(kLocks);
          if (cs_.cls_has_fine) {
            ctx.cl.cls_cell_f.alloc_zero(size_t(cs_.cls_Gf) * m.V);
            ctx.cl.cls_locks_f = std::vector<TTASLock>(kLocks);
          }
        }
      }
    }
    ctx.cand_a0.assign(m.V, kNoCand);
    for (uint32_t w = 0; w < m.V; ++w) {
      uint32_t f0 = kNoCand;
      for (uint32_t ch = splits.head[w]; ch; ch = splits.next[ch]) {
        const uint32_t cid = ch - 1u;
        if (splits.w_in_B[cid]) continue;
        const uint32_t a0 = splits.sequence(cid)[0];
        if (f0 == kNoCand) f0 = a0;
        else if (f0 != a0) { f0 = kMultiSplit; break; }
      }
      ctx.cand_a0[w] = f0;
    }
    build_left1(ctx, ctx.sparse_mode);
    {
      splits.exact_ov_a0.assign(ctx.n_cands, 0);
      splits.exact_ov_a0a1.assign(ctx.n_cands, 0);
      splits.exact_ov_a0a1a2.assign(ctx.n_cands, 0);
      splits.exact_dT_total.assign(ctx.n_cands, 0);
      if constexpr (Ext) if (use_cls) splits.cls_hot.assign(ctx.n_cands, CandClsHot{});
      parallel_lpt2(ctx.n_cands, std::min(ctx.n_cands, size_t(ctx.nt) * 32), 64, ctx.nt, [&](size_t lo, size_t hi) {
        for (size_t cid = lo; cid < hi; ++cid) {
          const IdxT rw_id = splits.root[cid];
          if (!rw_id || splits.w_in_B[cid]) continue;
          const StateRef rw = ref_of(rw_id);
          const uint32_t w = splits.words[cid], len_b = splits.length(cid);
          const uint32_t* seq = splits.sequence(cid);
          const uint32_t a0 = seq[0], a1 = seq[1], a_last = seq[len_b - 1];
          const uint32_t a2 = (len_b >= 3u) ? seq[2] : m.V;
          const size_t lb = size_t(ctx.left1_off[w]), le = size_t(ctx.left1_off[w + 1]);
          const StateRef r_last = root_ref_of(a_last);
          const uint64_t* bsr_a0 = m.ea_rev_bits_for(a0);
          uint32_t ov0 = 0, ov01 = 0, ov012 = 0, new_left = 0;
          bool has_a_last_in_new_left = false;
          for (size_t p = lb; p < le; ++p) {
            if (p + 8 < le) {
              const uint32_t xa = ctx.left1_x[p + 8];
              if (bsr_a0 && xa < m.V) __builtin_prefetch(bsr_a0 + (xa >> 6), 0, 1);
              else __builtin_prefetch(m.root_trans.data() + xa, 0, 1);
            }
            const uint32_t x = ctx.left1_x[p];
            if (x == w) continue;
            StateRef x_a0{};
            if (!bsr_a0 || x >= m.V || ((bsr_a0[x >> 6] >> (x & 63)) & 1ULL)) {
              if (const IdxT rx_id = m.root_trans[x])
                x_a0 = (size_t(rx_id) < n_states && x < m.V) ? ref_of(m.ea_trans_r1(x, rx_id, a0))
                                                             : ctx.full_st.next_ref(ref_of(rx_id), a0);
            }
            if (x_a0) {
              ++ov0;
              if (const StateRef x01 = ctx.full_st.next_ref(x_a0, a1)) {
                ++ov01;
                if (len_b >= 3u && ctx.full_st.next_ref(x01, a2)) ++ov012;
              }
            } else { ++new_left; has_a_last_in_new_left |= (x == a_last); }
          }
          splits.exact_ov_a0[cid] = ov0;
          splits.exact_ov_a0a1[cid] = ov01;
          splits.exact_ov_a0a1a2[cid] = ov012;
          int64_t dT = -int64_t(m.root_cs[w]) + int64_t(new_left);
          bool w_follows_w = false, rb_a_last_a0 = false;
          [[maybe_unused]] int32_t dz_add = 0, dz_rem = 0;
          for_followers_full_slot(rw, [&](uint32_t y, uint64_t, const StateRef&) {
            ++dz_rem;
            if (y == w) { w_follows_w = true; return; }
            if (r_last && ctx.full_st.next_ref(r_last, y)) --dT;
            else { ++dz_add; if (y == a0) rb_a_last_a0 = true; }
          });
          if (rb_a_last_a0 && has_a_last_in_new_left) { --dT; --dz_add; }
          if (w_follows_w && !(r_last && ctx.full_st.next_ref(r_last, a0)) && !rb_a_last_a0 && !has_a_last_in_new_left) {
            ++dT;
            ++dz_add;
            rb_a_last_a0 = true;
          }
          for_novel_bigrams(ctx, cid, seq, len_b, rw, a0, a_last, rb_a_last_a0,
            [&](uint32_t u) { return std::binary_search(ctx.left1_x.begin() + lb, ctx.left1_x.begin() + le, u); },
            [&](uint32_t) { ++dT; }, [&](uint32_t, uint32_t) { ++dT; });
          splits.exact_dT_total[cid] = dT;
          if constexpr (Ext) {
            if (use_cls) {
              const bool same_c = (cls_gc(a_last) == cls_gc(w));
              const bool same_f = cs_.cls_has_fine && (cls_gf(a_last) == cls_gf(w));
              splits.cls_hot[cid] = {dz_add - (same_c ? dz_rem : 0), cs_.cls_has_fine ? (dz_add - (same_f ? dz_rem : 0)) : 0};
            }
          }
        }
      });
    }
    if (!ctx.sparse_mode) { free_vec(ctx.left1_x); free_vec(ctx.left1_off); }
    {
      const int ntb = worker_count(n_states, ctx.nt);
      const auto v_sp = make_edge_splits(ntb);
      const uint32_t* ca0p = ctx.cand_a0.data();
      const uint64_t* cwb = ctx.cand_w_bits.empty() ? nullptr : ctx.cand_w_bits.data();
      std::vector<BigVec<std::pair<uint32_t, IdxT>>> tbuf(static_cast<size_t>(ntb));
      std::vector<std::vector<uint64_t>> tcnt(static_cast<size_t>(ntb));
      std::vector<BigVec<LHItem>> lbuf(ctx.sparse_mode ? size_t(ntb) : 0);
      parallel_for(size_t(ntb), ntb, [&](size_t t0, size_t t1, int) {
        for (size_t tid = t0; tid < t1; ++tid) {
          auto& out = tbuf[tid];
          tcnt[tid].assign(ctx.n_cands, 0ULL);
          uint64_t* cnt = tcnt[tid].data();
          auto* lho = ctx.sparse_mode ? &lbuf[tid] : nullptr;
          for_deep_multi_edges(v_sp[tid], v_sp[tid + 1], [&](IdxT v, IdxT u, uint64_t e, uint32_t w, auto&& find_tok) {
            if (!lho && !u) return;
            if (cwb && !((cwb[w >> 6] >> (w & 63)) & 1ULL)) return;
            const uint32_t a0_fast = ca0p[w];
            if (a0_fast == kNoCand) return;
            const bool single_ok = (a0_fast != kMultiSplit);
            uint64_t fa0 = UINT64_MAX;
            if (single_ok) { fa0 = find_tok(a0_fast); if (fa0 == UINT64_MAX) return; }
            if (lho) lho->push_back({w, v, e, (single_ok && ctx.compact_es32) ? uint32_t(fa0) : UINT32_MAX});
            if (!u) return;
            for (uint32_t ch = splits.head[w]; ch; ch = splits.next[ch]) {
              const uint32_t cid = ch - 1u;
              if (!splits.w_in_B[cid] && (single_ok || find_tok(splits.sequence(cid)[0]) != UINT64_MAX)) {
                ++cnt[cid];
                out.emplace_back(cid, u);
              }
            }
          });
        }
      });
      if (ctx.sparse_mode) pack_left_hot(ctx, lbuf);
      BigVec<uint64_t> raw_off;
      BigVec<uint32_t> uniq_cnt(ctx.n_cands, 0);
      BigVec<IdxT> raw_u(prefix_sum_tcnt(tcnt, raw_off, ctx.n_cands, ctx.nt));
      if (raw_u.size() >= 65536u && ntb > 1) {
        parallel_for(raw_u.size(), ntb, [&](size_t lo, size_t hi, int) { for (size_t i = lo; i < hi; i += 1024u) raw_u[i] = IdxT(0); });
      }
      parallel_for(size_t(ntb), ntb, [&](size_t t0, size_t t1, int) {
        IdxT* ru = raw_u.data();
        for (size_t t = t0; t < t1; ++t) {
          uint64_t* cur = tcnt[t].data();
          for (const auto& pr : tbuf[t]) ru[size_t(cur[pr.first]++)] = pr.second;
          free_vec(tbuf[t]);
          free_vec(tcnt[t]);
        }
      });
      free_vec(tbuf);
      free_vec(tcnt);
      parallel_dynamic(ctx.n_cands, 256, ctx.nt, [&](size_t lo, size_t hi) {
        for (size_t cid = lo; cid < hi; ++cid) {
          const size_t a = size_t(raw_off[cid]), b = size_t(raw_off[cid + 1]);
          if (a == b) continue;
          std::sort(raw_u.begin() + a, raw_u.begin() + b);
          uint32_t u_n = 1;
          for (size_t i = a + 1; i < b; ++i) u_n += (raw_u[i] != raw_u[i - 1]);
          uniq_cnt[cid] = u_n;
        }
      });
      splits.ov_data.resize(prefix_sum_1d(uniq_cnt, splits.ov_off));
      splits.ov_bloom.assign(ctx.n_cands, 0ULL);
      parallel_dynamic(ctx.n_cands, 256, ctx.nt, [&](size_t lo, size_t hi) {
        for (size_t cid = lo; cid < hi; ++cid) {
          const size_t a = size_t(raw_off[cid]), b = size_t(raw_off[cid + 1]);
          if (a == b) continue;
          size_t out_p = size_t(splits.ov_off[cid]);
          uint64_t bm = 0ULL;
          for (size_t i = a; i < b; ) {
            const IdxT u = raw_u[i];
            uint32_t c = 0;
            while (i < b && raw_u[i] == u) { ++c; ++i; }
            splits.ov_data[out_p++] = {u, c};
            bm |= (1ULL << ((uint32_t(u) * 2654435761u) >> 26));
          }
          splits.ov_bloom[cid] = bm;
        }
      });
    }
    ag_trim_heap();
    build_cand_hot(splits, ctx.nt);
    if (ctx.sparse_mode) discover_sparse_demand(ctx);
    if (ctx.use_cache || (Ext && use_cls) || ctx.nt == 1) {
      ctx.doc_order.reserve(ctx.nd);
      for (size_t d = 0; d < ctx.nd; ++d) if (m.doc_starts[d + 1] > m.doc_starts[d] + 1) ctx.doc_order.push_back(uint32_t(d));
      std::vector<uint64_t> dh(ctx.nd, 0ULL);
      for (uint32_t d : ctx.doc_order) {
        const size_t b = m.doc_starts[d] + 1, e = m.doc_starts[d + 1], l = e - b;
        uint64_t h = mix64(l);
        if (l > 0) {
          h ^= mix64(uint64_t(m.corpus_at(b)) | (uint64_t(m.corpus_at(e - 1)) << 32));
          if (l > 2) h ^= mix64(uint64_t(m.corpus_at(b + (l >> 1))) | (uint64_t(m.corpus_at(b + (l / 3))) << 32));
        }
        dh[d] = h;
      }
      std::sort(ctx.doc_order.begin(), ctx.doc_order.end(), [&](uint32_t a, uint32_t b) {
        const size_t la = m.doc_starts[a + 1] - m.doc_starts[a], lb = m.doc_starts[b + 1] - m.doc_starts[b];
        return la != lb ? la > lb : dh[a] < dh[b];
      });
    } else {
      parallel_bucket_sort_desc(ctx.nd, ctx.nt, 2ULL, [&](size_t d) { return uint64_t(m.doc_starts[d + 1] - m.doc_starts[d]); }, ctx.doc_order);
    }
    return !ctx.doc_order.empty();
  }

  static constexpr uint32_t kRgBlk = 256u;
  struct RgPosSnap {
    StepOut step;
    Cursor ct_before;
    uint32_t w, l_after;
    double pred_p, bits;
    uint8_t has_next;
  };

  struct RgItem {
    uint32_t pos, cid, w, rw_vi, rlast_vi, dci, multi_off;
    StateRef c0_ref;
    uint16_t sh;
    uint8_t c0_zero, alive, t;
  };

  struct ClsDocLoc {
    double lgZ_c = 0.0, lgU_c = 0.0, lhZZ_c = 0.0, lhUU_c = 0.0, lhZU_c = 0.0;
    double lgZ_f = 0.0, lgU_f = 0.0, lhZZ_f = 0.0, lhUU_f = 0.0, lhZU_f = 0.0;
  };

  struct DocCandStat {
    uint32_t cid, hits;
    double r1, r2, gain;
    bool doc0_hit;
    std::conditional_t<Ext, ClsDocLoc, EmptyField> cl{};
  };

  struct RgScratch {
    std::vector<uint32_t> b_n3_t0, b_n3_t1p, b_lp2, b_multi;
    std::vector<RgPosSnap> rg_snaps;
    std::vector<RgItem> rg_q, rg_nxt, rg_carry;
    std::vector<Cursor> rg_mc_cur, rg_mc_nxt, rg_mc_carry;
    std::vector<DocCandStat> doc_cands;
    RgScratch() : rg_snaps(kRgBlk) {
      b_n3_t0.reserve(160);
      b_n3_t1p.reserve(160);
      b_lp2.reserve(256);
      b_multi.reserve(64);
      rg_q.reserve(256);
      rg_nxt.reserve(256);
      rg_carry.reserve(64);
      rg_mc_cur.reserve(128);
      rg_mc_nxt.reserve(128);
      rg_mc_carry.reserve(64);
      doc_cands.reserve(256);
    }
  };

  [[gnu::noinline]] void run_rg_microblock(
      const CandidateIndex& splits, const ExclTable& ex, const FastStats<true>& stats,
      FastTransCache<IdxT>& ftc, BridgeMemo& memo, RgScratch& rg_sc, uint32_t blk_beg, uint32_t blk_end,
      [[maybe_unused]] const uint32_t* doc_cur = nullptr, [[maybe_unused]] const ClassFold* cfold = nullptr) const {
    constexpr uint32_t PF = 10u;
    auto& b_n3_t0 = rg_sc.b_n3_t0;
    auto& b_n3_t1p = rg_sc.b_n3_t1p;
    auto& b_lp2 = rg_sc.b_lp2;
    auto& b_multi = rg_sc.b_multi;
    auto &rg_snaps = rg_sc.rg_snaps;
    auto& rg_q = rg_sc.rg_q;
    auto& rg_nxt = rg_sc.rg_nxt;
    auto& rg_carry = rg_sc.rg_carry;
    auto& rg_mc_cur = rg_sc.rg_mc_cur;
    auto& rg_mc_nxt = rg_sc.rg_mc_nxt;
    auto& rg_mc_carry = rg_sc.rg_mc_carry;
    auto &doc_cands = rg_sc.doc_cands;
    auto ref_of_cursor = [](const Cursor& c) __attribute__((always_inline)) -> StateRef {
      return !c.l ? StateRef{} : (c.in_leaf ? StateRef::make_leaf(c.leaf_pos) : (c.in_p2 ? StateRef::make_p2(c.p2_a, c.p2_b) : StateRef::make_node3(c.v3)));
    };
    auto add_rg = [&](const RgItem& ev, const RgPosSnap& sn, const Affine& ch, uint32_t t, [[maybe_unused]] bool t0_ay_alive = false) __attribute__((always_inline)) {
      double p_tail;
      if constexpr (Ext) {
        if (use_cls) {
          if (!t) {
            const CandHot& ch_ev = splits.hot[ev.cid];
            p_tail = eval_cls_bottom_t0<true>(sn.step.tail[0].p, ch_ev.a_last, ev.w, sn.w, ev.alive != 0u, ev.alive && sn.step.upper_at(0).wz, t0_ay_alive, splits.cls_hot[ev.cid], cfold);
          } else {
            const auto& ct = sn.step.cls_tail[t];
            const uint32_t a_last = splits.hot[ev.cid].a_last;
            if (ct.has_cont && m.classes.labels[a_last] != m.classes.labels[ev.w]) {
              const ClsLayerMod cmod = query_cls_layer_fold<true>(ct.v, t, a_last, ct.prev1_tok, sn.w, ct.edge, ct.live != 0u, cfold);
              const Affine lay_new = apply_cls_mod(ct.word_lay, cmod);
              p_tail = lay_new.apply(t == 1u ? sn.step.cls_base0 : sn.step.tail[t - 1u].p);
            } else p_tail = sn.step.tail[t].p;
          }
        } else p_tail = sn.step.tail[t].p;
      } else { p_tail = sn.step.tail[t].p; }
      if (const double rp = ch.direct + ch.keep * p_tail; rp != sn.pred_p) doc_cands[ev.dci].gain += sn.bits - fast_token_bits(rp);
    };
    auto mod_bridge_cls = [&](Affine bl, [[maybe_unused]] const StateRef& bnd, [[maybe_unused]] uint32_t m_dep,
                              [[maybe_unused]] uint32_t x_pre, [[maybe_unused]] uint32_t p1_tok, [[maybe_unused]] uint32_t z,
                              [[maybe_unused]] bool live_y, [[maybe_unused]] bool add_vote) __attribute__((always_inline)) -> Affine {
      if constexpr (Ext) {
        if (use_cls && bnd.kind == StateRef::Node3 && !m.node_is_inline(size_t(bnd.a)) && uint32_t(m.flat_len(size_t(bnd.a))) == m_dep && bl.keep < 1.0 - 1e-15)
          return apply_cls_mod(bl, query_cls_layer_add<true>(bnd.a, m_dep, x_pre, p1_tok, z, live_y, add_vote ? 1u : 0u, cfold));
      }
      return bl;
    };
    auto append_wdeg = [&](Affine& ch, uint32_t ord, uint32_t wdeg, bool wz) __attribute__((always_inline)) {
      const double d0 = m.discounts.at(ord, Discounts::rbin(wdeg))[0];
      ch.append(wz ? (1.0 - d0) * fast_inv_u32(wdeg) : 0.0, d0);
    };
    auto wc_ref_of = [&](uint32_t t, uint32_t cid, const RgPosSnap& sn) __attribute__((always_inline)) -> StateRef {
      return !t ? ref_of(splits.hot[cid].rw_node) : (sn.step.anc_v[t + 1u] ? StateRef::make_node3(sn.step.anc_v[t + 1u]) : cursor_ref(sn.ct_before, t + 1u));
    };
    auto try_t0_merge = [&](Affine& ch, uint32_t cid, [[maybe_unused]] uint32_t ev_pos, const RgPosSnap& sn, uint32_t sh, bool has_nxt, uint32_t w) {
      const StateRef fb = splits.full_B_dst[cid];
      if (fb.kind != StateRef::Node3 || !fb.a) return;
      const ExclNode* nd_b = nullptr;
      if (!stats.alive(fb.a, &nd_b)) return;
      const uint32_t dep = sh + 1u;
      const auto ci_b = stats.node_cont_n3(fb.a, dep, nd_b);
      if (!ci_b.row.total) return;
      ch = (sh == 1u) ? sn.step.upper_at(1).upper : sn.step.upper2_at(1);
      const uint32_t c_bz = has_nxt ? stats.edge_ftc(ftc, fb, dep, w).count : 0u;
      Row rm = ci_b.row;
      rm.total += sn.step.f1_row.total;
      const auto& t0m = splits.t0_merge[cid];
      for (int b = 0; b < 3; ++b) rm.b[b] = uint32_t(std::max<int64_t>(0, int64_t(rm.b[b]) + int64_t(sn.step.f1_row.b[b]) + int64_t(t0m.db[b])));
      Affine lay = rm.layer(c_bz + sn.step.f1_c, m.discounts.at(dep + 1u, Discounts::rbin(rm.total)));
      if constexpr (Ext) {
        if (use_cls && ev_pos >= 1u && doc_cur && !m.node_is_inline(size_t(fb.a)) && lay.keep < 1.0 - 1e-15) {
          uint32_t xp = doc_cur[ev_pos - 1u];
          if (xp == splits.hot[cid].w) xp = splits.hot[cid].a_last;
          lay = apply_cls_mod(lay, query_cls_layer_add<true>(fb.a, dep, xp, UINT32_MAX, w, c_bz > 0u, (sn.step.f1_c > 0u && !c_bz) ? 1u : 0u, cfold));
        }
      }
      ch.append(lay.direct, lay.keep);
    };
    auto push_survivor = [&](const RgItem& ev_in, const StateRef& nxt_ref, uint8_t nxt_z, const Cursor* nxt_mc, uint32_t nxt_pos) __attribute__((always_inline)) {
      RgItem nev = ev_in;
      nev.t = uint8_t(ev_in.t + 1u);
      nev.c0_ref = nxt_ref;
      nev.c0_zero = nxt_z;
      auto& q_dst = (nxt_pos < blk_end) ? rg_nxt : rg_carry;
      auto& mc_dst = (nxt_pos < blk_end) ? rg_mc_nxt : rg_mc_carry;
      if (nev.sh > 1u) {
        nev.multi_off = uint32_t(mc_dst.size());
        mc_dst.insert(mc_dst.end(), nxt_mc, nxt_mc + nev.sh);
      }
      q_dst.push_back(nev);
    };
    auto bridge_call = [&](const RgItem& ev, const RgPosSnap& sn, const Cursor& cur, const StateRef& wc_ref, uint32_t k_dep,
                           uint32_t t, uint32_t wdeg, bool wz, Cursor* next_c, bool use_r1, bool no_next0,
                           uint32_t a_last, uint32_t rlast_vi, bool use_rl_vi, const ContInfo* ci_rl) __attribute__((always_inline)) -> Affine {
      return del_bridge_layer(stats, cur, wc_ref, k_dep, t, sn.w, wdeg, wz, memo, next_c, ev.rw_vi, !t, no_next0,
        use_r1 ? a_last : UINT32_MAX, use_r1 ? ev.w : UINT32_MAX, rlast_vi, use_rl_vi, use_r1 ? splits.rw_bloom[ev.cid] : UINT64_MAX, ci_rl, &ftc);
    };
    auto finish_rg_sh1 = [&](const RgItem& ev, const RgPosSnap& sn, uint32_t t, uint32_t eval_pos,
                             const Affine& up_upper, const StateRef& nxt_ref, Affine bl, uint8_t t0_flags = 0u) __attribute__((always_inline)) {
      const bool orig_surv = (Ext && use_cls) ? (sn.l_after >= t + 1u) : (sn.l_after > t + 1u);
      if (t + 1u < kDeleteHorizon && sn.has_next && (orig_surv || nxt_ref.valid()))
        push_survivor(ev, nxt_ref, uint8_t(!nxt_ref.valid()), nullptr, eval_pos + 1u);
      if constexpr (Ext) {
        if (use_cls) {
          const CandHot& ch_ev = splits.hot[ev.cid];
          bl = mod_bridge_cls(bl, ev.c0_ref, t + 1u, ch_ev.a0, !t ? ch_ev.a_last : UINT32_MAX, sn.w, nxt_ref.valid(), ev.alive && sn.step.upper_at(t).wz && !nxt_ref.valid());
        }
      }
      Affine ch = up_upper;
      if (!t && __builtin_expect((t0_flags & CandHot::kT0MergeValid) != 0 && sn.step.f1_row.total != 0u, 0))
        try_t0_merge(ch, ev.cid, ev.pos, sn, 1u, nxt_ref.valid(), sn.w);
      ch.append(bl.direct, bl.keep);
      add_rg(ev, sn, ch, t, nxt_ref.valid());
    };
    auto finish_zero_rg = [&](const RgItem& ev, const RgPosSnap& sn, uint32_t t, uint32_t sh, const Cursor* cursors, uint32_t eval_pos) __attribute__((always_inline)) {
      if (!(Ext && use_cls)) { if (sn.ct_before.l <= t) return; }
      else { if (t > 0u && sn.ct_before.l < t) return; }
      const auto up = sn.step.upper_at(t);
      Affine ch = (sh == 1u) ? up.upper : sn.step.upper2_at(t);
      if (ev.alive && up.wdeg) {
        if (sh == 2u) append_wdeg(ch, t + 3u, up.wdeg, up.wz);
        append_wdeg(ch, t + 2u, up.wdeg, up.wz);
      }
      const bool orig_surv = (Ext && use_cls) ? (sn.l_after >= t + 1u) : (sn.l_after > t + 1u);
      if (t + 1u < kDeleteHorizon && sn.has_next && orig_surv) push_survivor(ev, StateRef{}, uint8_t(sh == 1u), cursors, eval_pos + 1u);
      add_rg(ev, sn, ch, t, false);
    };
    auto run_sh1_bridge = [&](const RgItem& ev, const RgPosSnap& sn, uint32_t t, const StateRef& wc_ref, bool use_r1,
                              uint32_t a_last, bool use_rl_vi, const ContInfo* ci_rl, uint8_t t0_flags) __attribute__((always_inline)) {
      const uint32_t m_dep = t + 1u;
      const auto up = sn.step.upper_at(t);
      const uint32_t wdeg = ev.alive ? up.wdeg : 0u;
      Cursor next_c{};
      const Affine bl = bridge_call(ev, sn, exact_cursor(ev.c0_ref, m_dep), wc_ref, m_dep, t, wdeg, ev.alive && up.wz,
                                    &next_c, use_r1, false, a_last, use_rl_vi ? ev.rlast_vi : UINT32_MAX, use_rl_vi, ci_rl);
      finish_rg_sh1(ev, sn, t, ev.pos + m_dep, up.upper, ref_of_cursor(next_c), bl, t0_flags);
    };
    struct T0Rec {
      ContInfo ci;
      const ExclNode* na;
      IdxT rw_node;
      uint32_t a_last;
      BridgeDelta first0;
      uint8_t flags, fb;
    };
    auto finish_rg_n3 = [&](auto t0_tag, const RgItem& ev, const RgPosSnap& sn, const ContInfo& ci, const Edge& ed,
                            const ExclNode* na, bool is_fb, const T0Rec* r0) __attribute__((always_inline)) {
      constexpr bool kIsT0 = decltype(t0_tag)::value;
      const uint32_t t = kIsT0 ? 0u : uint32_t(ev.t), m_dep = t + 1u;
      const auto up = sn.step.upper_at(t);
      const uint32_t wdeg = ev.alive ? up.wdeg : 0u, a_last_t0 = kIsT0 ? r0->a_last : UINT32_MAX;
      const StateRef wc_ref = (is_fb || wdeg) ? (kIsT0 ? ref_of(r0->rw_node) : wc_ref_of(t, ev.cid, sn)) : StateRef{};
      if constexpr (kIsT0) memo.first = &r0->first0;
      if (is_fb) {
        ContInfo ci_rl{};
        const ContInfo* ci_ptr = nullptr;
        if constexpr (kIsT0) {
          const CandHot& ch_ev = splits.hot[ev.cid];
          ci_rl = {ch_ev.r_last_row, ch_ev.r_last_deg};
          if (ch_ev.r_last_deg > 0u) ci_ptr = &ci_rl;
        }
        run_sh1_bridge(ev, sn, t, wc_ref, kIsT0, a_last_t0, kIsT0, ci_ptr, kIsT0 ? r0->flags : 0u);
      } else {
        const Affine bl = finish_bridge_n3_after_edge(stats, ev.c0_ref, wc_ref, m_dep, t, sn.w, wdeg, ev.alive && up.wz, memo, ci, ed, na,
          ev.rw_vi, kIsT0, a_last_t0, kIsT0 ? ev.w : UINT32_MAX,
          kIsT0 ? splits.rw_bloom.data() : nullptr, kIsT0 ? ev.cid : 0u, &ftc);
        finish_rg_sh1(ev, sn, t, ev.pos + m_dep, up.upper, ed.dst, bl, kIsT0 ? r0->flags : 0u);
      }
    };
    BatchStepKernel<PF, 256u> rg_ker{*this, stats, ftc};
    while (!rg_q.empty()) {
      b_n3_t0.clear();
      b_n3_t1p.clear();
      b_lp2.clear();
      b_multi.clear();
      for (uint32_t qi = 0u, nq = uint32_t(rg_q.size()); qi < nq; ++qi) {
        const RgItem& ev = rg_q[qi];
        const uint32_t t = uint32_t(ev.t), sh = uint32_t(ev.sh), eval_pos = ev.pos + 1u + t;
        const RgPosSnap& sn = rg_snaps[eval_pos - blk_beg];
        if (ev.w == sn.w) continue;
        if (sh == 1u) {
          if (ev.c0_zero) { finish_zero_rg(ev, sn, t, 1u, nullptr, eval_pos); continue; }
          if (!(Ext && use_cls)) { if (sn.ct_before.l <= t && !ev.c0_ref) continue; }
          else { if (t > 0u && sn.ct_before.l < t && !ev.c0_ref) continue; }
          (ev.c0_ref.kind == StateRef::Node3 ? (!t ? b_n3_t0 : b_n3_t1p) : b_lp2).push_back(qi);
        } else {
          const Cursor* cs = rg_mc_cur.data() + ev.multi_off;
          if (sh == 2u && !cs[0].l && !cs[1].l) {
            finish_zero_rg(ev, sn, t, 2u, cs, eval_pos);
            continue;
          }
          b_multi.push_back(qi);
        }
      }
      if (!b_n3_t0.empty()) {
        const uint32_t nb = uint32_t(b_n3_t0.size());
        constexpr uint32_t kC = 256u;
        for (uint32_t off = 0u; off < nb; off += kC) {
          const uint32_t m_cnt = std::min<uint32_t>(kC, nb - off);
          T0Rec rec[kC];
          IdxT r1_v[kC], raw_dst[kC];
          uint32_t r1_map[kC], r1_u[kC], r1_y[kC], lc_arr[kC], n_r1 = 0u;
          for_prefetched<PF>(m_cnt, [&](uint32_t bi) { prefetch_cand_hot(splits, rg_q[b_n3_t0[off + bi]].cid); },
            [&](uint32_t bi) {
              const RgItem& ev = rg_q[b_n3_t0[off + bi]];
              const CandHot& ch_ev = splits.hot[ev.cid];
              raw_dst[bi] = IdxT(0);
              lc_arr[bi] = 0u;
              const ExclNode* na = (ev.rlast_vi != UINT32_MAX) ? &ex.nodes[ev.rlast_vi] : nullptr;
              const ContInfo ci = (!na && ch_ev.r_last_deg > 0u) ? ContInfo{ch_ev.r_last_row, ch_ev.r_last_deg} : stats.node_cont_n3(ev.c0_ref.a, 1u, na);
              const uint8_t fb = uint8_t(ci.row.total && ((ci.degree == 1u && m.node_is_inline(size_t(ev.c0_ref.a))) || ch_ev.a_last >= m.V));
              rec[bi] = {ci, na, ch_ev.rw_node, ch_ev.a_last, ch_ev.first0_bd(), ch_ev.flags, fb};
              if (ci.row.total && !fb) {
                r1_map[n_r1] = bi;
                r1_u[n_r1] = ch_ev.a_last;
                r1_v[n_r1] = ev.c0_ref.a;
                r1_y[n_r1++] = rg_snaps[ev.pos + 1u - blk_beg].w;
              }
            });
          if (n_r1) {
            IdxT r1_dst[kC];
            uint32_t r1_cs1[kC];
            batch_r1_fwd(r1_u, r1_v, r1_y, n_r1, r1_dst, r1_cs1);
            for (uint32_t ri = 0u; ri < n_r1; ++ri) {
              raw_dst[r1_map[ri]] = r1_dst[ri];
              lc_arr[r1_map[ri]] = cs1_to_lc(1u, r1_cs1[ri]);
            }
          }
          rg_ker.resolve_raw(m_cnt, raw_dst, lc_arr, [](uint32_t) { return 1u; }, [](uint32_t) { return true; }, [](uint32_t) {},
            [&](uint32_t bi, const Edge& ed, const ExclNode*) {
              const RgItem& ev = rg_q[b_n3_t0[off + bi]];
              finish_rg_n3(std::true_type{}, ev, rg_snaps[ev.pos + 1u - blk_beg], rec[bi].ci, ed, rec[bi].na, rec[bi].fb != 0u, &rec[bi]);
            });
          memo.first = nullptr;
        }
      }
      if (!b_n3_t1p.empty()) {
        rg_ker.template step_n3<false, true, false, false>(uint32_t(b_n3_t1p.size()),
          [&](uint32_t bi) __attribute__((always_inline)) { return rg_q[b_n3_t1p[bi]].c0_ref.a; },
          [&](uint32_t bi) __attribute__((always_inline)) -> N3Query {
            const RgItem& ev = rg_q[b_n3_t1p[bi]];
            const uint32_t dep = uint32_t(ev.t) + 1u;
            return {ev.c0_ref.a, dep, rg_snaps[ev.pos + dep - blk_beg].w, true, nullptr};
          },
          [&](uint32_t bi) __attribute__((always_inline)) {
            const RgItem& ev = rg_q[b_n3_t1p[bi]];
            const uint32_t t = uint32_t(ev.t);
            const RgPosSnap& sn = rg_snaps[ev.pos + 1u + t - blk_beg];
            if (ev.alive && sn.step.upper_at(t).wdeg > 0u) if (const IdxT av = sn.step.anc_v[t + 1u]) m.prefetch_node_range(size_t(av));
          },
          [](uint32_t, const ContInfo&, uint8_t) __attribute__((always_inline)) {},
          [&](uint32_t bi, const ContInfo& ci, const Edge& ed, const ExclNode* na, const ExclNode*, uint8_t flg) __attribute__((always_inline)) {
            const RgItem& ev = rg_q[b_n3_t1p[bi]];
            finish_rg_n3(std::false_type{}, ev, rg_snaps[ev.pos + 1u + uint32_t(ev.t) - blk_beg], ci, ed, na, flg == 2u, nullptr);
          });
      }
      if (!b_lp2.empty()) {
        for_prefetched<PF>(uint32_t(b_lp2.size()),
          [&](uint32_t bi) { const RgItem& ev = rg_q[b_lp2[bi]]; prefetch_lp2_ref(ev.c0_ref, uint32_t(ev.t) + 1u); },
          [&](uint32_t bi) {
            const RgItem& ev = rg_q[b_lp2[bi]];
            const uint32_t t = uint32_t(ev.t);
            const RgPosSnap& sn = rg_snaps[ev.pos + 1u + t - blk_beg];
            const StateRef wc_ref = (ev.alive && sn.step.upper_at(t).wdeg) ? wc_ref_of(t, ev.cid, sn) : StateRef{};
            run_sh1_bridge(ev, sn, t, wc_ref, false, UINT32_MAX, !t, nullptr, 0u);
          });
      }
      if (!b_multi.empty()) {
        for_prefetched<PF>(uint32_t(b_multi.size()),
          [&](uint32_t bi) __attribute__((always_inline)) {
            const RgItem& ev = rg_q[b_multi[bi]];
            prefetch_cand_hot(splits, ev.cid);
            const Cursor* cs = rg_mc_cur.data() + ev.multi_off;
            if (!ev.t) m.ea_prefetch_r1(splits.hot[ev.cid].a_last, rg_snaps[ev.pos + 1u - blk_beg].w);
            else for (uint32_t j = 0u; j < std::min<uint32_t>(ev.sh, 2u); ++j)
              if (cs[j].l && !cs[j].in_leaf && !cs[j].in_p2 && cs[j].v3) m.prefetch_node(size_t(cs[j].v3));
          },
          [&](uint32_t bi) __attribute__((always_inline)) {
            const RgItem& ev = rg_q[b_multi[bi]];
            const uint32_t t = uint32_t(ev.t), sh = uint32_t(ev.sh), eval_pos = ev.pos + 1u + t;
            const RgPosSnap& sn = rg_snaps[eval_pos - blk_beg];
            Cursor* cs = rg_mc_cur.data() + ev.multi_off;
            bool active = (Ext && use_cls) ? (!t || sn.ct_before.l >= t) : (sn.ct_before.l > t);
            for (uint32_t j = 0u; j < sh && !active; ++j) active = (cs[j].l != 0u);
            if (!active) return;
            const bool more = (t + 1u < kDeleteHorizon) && sn.has_next;
            const bool orig_surv = (Ext && use_cls) ? (sn.l_after >= t + 1u) : (sn.l_after > t + 1u);
            Affine ch;
            bool t0_ay_alive = false;
            if (!t) memo.first = splits.first.data() + splits.offsets[ev.cid];
            if (sh == 2u) {
              const auto up = sn.step.upper_at(t);
              const uint32_t wdeg = ev.alive ? up.wdeg : 0u;
              const bool wz = ev.alive && up.wz;
              const CandHot& ch_ev = splits.hot[ev.cid];
              const StateRef wc_ref = wc_ref_of(t, ev.cid, sn);
              const ContInfo ci_rl{ch_ev.r_last_row, ch_ev.r_last_deg};
              Cursor next_cs[2]{};
              Affine bl1 = bridge_call(ev, sn, cs[0], wc_ref, t + 1u, t, wdeg, wz, &next_cs[0], !t, false,
                !t ? ch_ev.a_last : UINT32_MAX, ev.rlast_vi, !t, (!t && ch_ev.r_last_deg) ? &ci_rl : nullptr);
              t0_ay_alive = (next_cs[0].l != 0u);
              if constexpr (Ext) if (use_cls && cs[0].l) bl1 = mod_bridge_cls(bl1, cursor_ref(cs[0], t + 1u), t + 1u, ch_ev.a1, !t ? ch_ev.a_last : UINT32_MAX, sn.w, next_cs[0].l != 0u, wz && !next_cs[0].l);
              Affine bl2{};
              if (!cs[1].l) { if (wdeg) append_wdeg(bl2, t + 3u, wdeg, wz); }
              else {
                bl2 = bridge_call(ev, sn, cs[1], wc_ref, t + 2u, t, wdeg, wz, &next_cs[1], !t, !next_cs[0].l, UINT32_MAX, UINT32_MAX, false, nullptr);
                if constexpr (Ext) if (use_cls) bl2 = mod_bridge_cls(bl2, cursor_ref(cs[1], t + 2u), t + 2u, ch_ev.a0, UINT32_MAX, sn.w, next_cs[1].l != 0u, wz && !next_cs[1].l);
              }
              if (more && (orig_surv || next_cs[0].l || next_cs[1].l)) push_survivor(ev, StateRef{}, 0u, next_cs, eval_pos + 1u);
              ch = sn.step.upper2_at(t);
              if (__builtin_expect(!t && (ch_ev.flags & CandHot::kT0MergeValid) != 0 && sn.step.f1_row.total != 0u, 0))
                try_t0_merge(ch, ev.cid, ev.pos, sn, 2u, next_cs[1].l != 0u, sn.w);
              ch.append(bl2.direct, bl2.keep);
              ch.append(bl1.direct, bl1.keep);
            } else {
              if constexpr (Ext) {
                if (use_cls) ch = del_score_restored(stats, sn.ct_before, cs, sh, sn.w, t, splits.root[ev.cid], ev.alive, memo, doc_cur, eval_pos, splits.sequence(ev.cid), cfold, &t0_ay_alive);
                else ch = del_score_restored(stats, sn.ct_before, cs, sh, sn.w, t, splits.root[ev.cid], ev.alive, memo);
              } else ch = del_score_restored(stats, sn.ct_before, cs, sh, sn.w, t, splits.root[ev.cid], ev.alive, memo);
              if (more) {
                bool any_c = false;
                for (uint32_t j = 0u; j < sh; ++j) if (cs[j].l) {
                  extend_exact(stats, cs[j], sn.w);
                  any_c |= (cs[j].l != 0u);
                }
                if (orig_surv || any_c) push_survivor(ev, StateRef{}, 0u, cs, eval_pos + 1u);
              }
            }
            add_rg(ev, sn, ch, t, t0_ay_alive);
          });
      }
      rg_q.swap(rg_nxt);
      rg_nxt.clear();
      rg_mc_cur.swap(rg_mc_nxt);
      rg_mc_nxt.clear();
    }
  }

  struct WorkerCls {
    std::array<ClsGrpGrad, 64> cls_grp_c{};
    std::vector<ClsGrpGrad> cls_grp_f;
  };
  struct WorkerOut {
    BigVec<double> local_gain;
    BigVec<uint32_t> counts;
    ZeroBuf<BaseWordGradD> g_base_num, g_emp_num;
    std::conditional_t<Ext, WorkerCls, EmptyField> cl{};
    void init(size_t nc, uint32_t V, [[maybe_unused]] uint32_t Gf) {
      local_gain.assign(nc, 0.0);
      counts.assign(nc, 0);
      g_base_num.alloc_zero(V);
      g_emp_num.alloc_zero(V);
      if constexpr (Ext) { if (Gf) cl.cls_grp_f.assign(Gf, ClsGrpGrad{}); }
    }
  };

  void scan_corpus(LooCtx& ctx, double* out_gains) const {
    auto& splits = ctx.splits;
    const size_t n_cands = ctx.n_cands, nd = ctx.nd;
    const int nt = ctx.nt;
    size_t bank_cap = size_t(std::min(nt, 32)) * 8192;
    if (ctx.sparse_mode) bank_cap = std::min(bank_cap, n_cands * 64);
    BridgeBank bank(nt > 1 && n_states > 8192 ? std::min<size_t>(bank_cap, m.total_tokens / 64) : 0);
    ctx.R1_Z.assign(nd, 0.0);
    ctx.R2_Z.assign(nd, 0.0);
    ctx.G_Nraw.assign(nd, 0.0);
    ctx.base_lost.assign(nd, 0);
    ctx.caux.assign(n_cands, CandAuxF{});
    ctx.cand_owner.assign(n_cands, kNone32);
    if constexpr (Ext) {
      if (use_cls) {
        ctx.cl.cls_caux.assign(n_cands, CandClsAux{});
        ctx.cl.cls_grp_c.fill({});
        if (cs_.cls_has_fine) ctx.cl.cls_grp_f.assign(cs_.cls_Gf, ClsGrpGrad{});
      }
    }
    ctx.base_zero.assign(m.V, BaseZeroAcc{});
    ctx.emp_zero.assign(m.V, BaseZeroAcc{});
    ctx.caux_locks = std::vector<TTASLock>(2048);
    std::vector<WorkerOut> workers(static_cast<size_t>(nt));
    std::shared_lock<std::shared_mutex> rep_lk(m.rep_mu);
    const bool use_cached_rep = ctx.use_loo && m.has_cached_rep();
    if (ctx.use_cache) {
      const auto cfg = doc_cache::decode_cfg(m.cache_params);
      if (ctx.use_loo) scan_corpus_cache<true>(ctx, workers, bank, use_cached_rep, cfg);
      else scan_corpus_cache<false>(ctx, workers, bank, use_cached_rep, cfg);
    } else if (ctx.sparse_mode) scan_corpus_local<true>(ctx, workers, bank, use_cached_rep);
    else scan_corpus_local<false>(ctx, workers, bank, use_cached_rep);
    rep_lk.unlock();
    if (use_cached_rep && !ctx.sparse_mode) m.clear_cached_rep();
    m.ea.release_hot1();
    ctx.tot_counts.assign(n_cands, 0);
    ctx.g_base_num.assign(m.V, BaseWordGradD{});
    ctx.g_emp_num.assign(m.V, BaseWordGradD{});
    parallel_for(n_cands, nt, [&](size_t lo, size_t hi, int) {
      for (const auto& wk : workers) for (size_t c = lo; c < hi; ++c) {
        out_gains[c] += wk.local_gain[c];
        ctx.tot_counts[c] += wk.counts[c];
      }
    });
    if constexpr (Ext) {
      if (use_cls) {
        for (const auto& wk : workers) {
          for (uint32_t g = 0; g < cs_.cls_Gc; ++g) ctx.cl.cls_grp_c[g].merge(wk.cl.cls_grp_c[g]);
          if (cs_.cls_has_fine) for (uint32_t g = 0; g < cs_.cls_Gf; ++g) ctx.cl.cls_grp_f[g].merge(wk.cl.cls_grp_f[g]);
        }
      }
    }
    if (ctx.sparse_mode) {
      for (const auto& wk : workers)
        for (size_t wi = 0; wi < ctx.act_base_bits.size(); ++wi) {
          for (uint64_t b = ctx.act_base_bits[wi]; b; b &= b - 1) {
            const uint32_t v = uint32_t((wi << 6) + ctz64(b));
            ctx.g_base_num[v].R1 += wk.g_base_num[v].R1;
            ctx.g_base_num[v].R2 += wk.g_base_num[v].R2;
          }
          for (uint64_t e = ctx.act_emp_bits[wi]; e; e &= e - 1) {
            const uint32_t v = uint32_t((wi << 6) + ctz64(e));
            ctx.g_emp_num[v].R1 += wk.g_emp_num[v].R1;
            ctx.g_emp_num[v].R2 += wk.g_emp_num[v].R2;
          }
        }
    } else {
      parallel_for(size_t(m.V), nt, [&](size_t lo, size_t hi, int) {
        for (const auto& wk : workers) for (size_t v = lo; v < hi; ++v) {
          ctx.g_base_num[v].R1 += wk.g_base_num[v].R1;
          ctx.g_base_num[v].R2 += wk.g_base_num[v].R2;
          ctx.g_emp_num[v].R1 += wk.g_emp_num[v].R1;
          ctx.g_emp_num[v].R2 += wk.g_emp_num[v].R2;
        }
      });
    }
    free_vec(splits.hot);
    free_vec(splits.ext3);
    free_vec(splits.rw_bloom);
    free_vec(splits.first);
    free_vec(splits.prefix_dst);
    free_vec(splits.suffix_dst);
    free_vec(splits.t0_merge);
    free_vec(workers);
    free_vec(ctx.row_locks);
    free_vec(ctx.edge_locks);
    if constexpr (Ext) {
      free_vec(splits.cls_hot);
      free_vec(ctx.cl.cls_locks_c);
      free_vec(ctx.cl.cls_locks_f);
    }
    free_vec(ctx.caux_locks);
    free_vec(ctx.doc_order);
    free_vec(bank.sets);
    ag_trim_heap();
  }

  template <bool Sparse>
  void scan_corpus_local(LooCtx& ctx, std::vector<WorkerOut>& workers, BridgeBank& bank, bool use_cached_rep) const {
    auto& splits = ctx.splits;
    [[maybe_unused]] auto& dual_rb = ctx.dual_rb;
    auto& row_grad = ctx.row_grad;
    auto& n3_edge_slot = ctx.n3_edge_slot;
    auto& row_locks = ctx.row_locks;
    auto& edge_locks = ctx.edge_locks;
    const int nt = ctx.nt;
    [[maybe_unused]] const uint64_t* cwb_ptr = Sparse ? ctx.cand_w_bits.data() : nullptr;
    [[maybe_unused]] const uint64_t* act_v2_bp = Sparse ? ctx.act_v2_bits.data() : nullptr;
    [[maybe_unused]] const uint64_t* act_base_bp = Sparse ? ctx.act_base_bits.data() : nullptr;
    [[maybe_unused]] const uint64_t* act_emp_bp = Sparse ? ctx.act_emp_bits.data() : nullptr;
    uint16_t* const leaf_alpha_ptr = ctx.leaf_edge_alpha.data(), *const p2_s0_ptr = ctx.p2_slot0.data(), *const p2_s1_ptr = ctx.p2_slot1.data();
    const size_t n_docs_active = ctx.doc_order.size(), doc_heavy_cut = std::min(n_docs_active, size_t(nt) * 8);
    std::atomic<size_t> next_dh{0}, next_dl{doc_heavy_cut};
    parallel_for(size_t(nt), nt, [&](size_t, size_t, int tid_i) {
      uint32_t wk_gf = 0u;
      if constexpr (Ext) if (use_cls && cs_.cls_has_fine) wk_gf = cs_.cls_Gf;
      auto& wk = workers[size_t(tid_i)];
      wk.init(ctx.n_cands, m.V, wk_gf);
      ExclTable ex;
      FastTransCache<IdxT> ftc;
      const FastStats<true> stats{m, &ex, n_states, active_vocab_cnt};
      BridgeMemo memo;
      memo.bank = bank.sets.empty() ? nullptr : &bank;
      CurStepCache cur_cache;
      CaptureBuf cap;
      std::conditional_t<Ext, ClassFold, EmptyField> cfold{};
      std::conditional_t<Ext, DocClsCache, EmptyField> dcc{};
      std::conditional_t<Ext, FastWriteCache<ClsCellSlot, false, 4096, 256, uint32_t>, EmptyField> cls_wc_c{}, cls_wc_f{};
      std::vector<uint8_t> node_act;
      if constexpr (Sparse) node_act.reserve(2048);
      std::vector<uint32_t> doc_buf;
      RgScratch rg_sc;
      auto &rg_snaps = rg_sc.rg_snaps;
      auto& rg_q = rg_sc.rg_q;
      auto& rg_nxt = rg_sc.rg_nxt;
      auto& rg_carry = rg_sc.rg_carry;
      auto& rg_mc_cur = rg_sc.rg_mc_cur;
      auto& rg_mc_nxt = rg_sc.rg_mc_nxt;
      auto& rg_mc_carry = rg_sc.rg_mc_carry;
      auto &doc_cands = rg_sc.doc_cands;
      FlatMap<uint32_t, 1024> doc_cid_map;
      Left2BatchScratch left2_sc;
      Left3BatchScratch left3_sc;
      auto drain_left = [&](auto& sc, auto len_tag, FoldTotals cur_totals, const uint32_t* doc_cur) {
        if (!sc.n_jobs) return;
        if constexpr (Ext) {
          if (use_cls) del_score_short_batch<decltype(len_tag)::value>(stats, splits, cur_totals, ftc, sc, decltype(len_tag)::value, doc_cur, &cfold);
          else del_score_short_batch<decltype(len_tag)::value>(stats, splits, cur_totals, ftc, sc);
        } else { del_score_short_batch<decltype(len_tag)::value>(stats, splits, cur_totals, ftc, sc); }
        for (uint32_t k = 0u; k < sc.n_jobs; ++k) doc_cands[sc.jobs[k].dci].gain += sc.jobs[k].bits - sc.cost_out[k];
        sc.clear();
      };
      FastWriteCache<RowGradF, false, 4096, 256, IdxT> row1_cache;
      FastWriteCache<RowGradF, false, 8192, 256, IdxT> row2_cache;
      [[maybe_unused]] const bool use_raw_n3_cache = !Sparse && (E_out < UINT32_MAX);
      std::conditional_t<!Sparse, FastWriteCache<EdgeSlot12, true, 8192, 256, uint32_t>, int> n3_raw_cache = [&]() {
        if constexpr (!Sparse) return FastWriteCache<EdgeSlot12, true, 8192, 256, uint32_t>(use_raw_n3_cache);
        else return 0;
      }();
      FastWriteCache<EdgeSlot12, false, 8192, 256, size_t> n3_edge_cache(Sparse || !use_raw_n3_cache);
      struct SlotCacheEnt {
        IdxT v = 0;
        uint32_t w = UINT32_MAX;
        uint64_t es = UINT64_MAX;
      };
      std::vector<SlotCacheEnt> es_cache(Sparse ? 0 : 4096);
      auto es_slot_ref = [&](IdxT v, uint32_t tok) __attribute__((always_inline)) -> SlotCacheEnt& {
        return es_cache[((uint64_t(v) * 2654435761ULL) ^ (uint64_t(tok) * 2246822519ULL)) & 4095u];
      };
      auto add_n3_slot = [&](uint64_t es, const EdgeSlot12& delta) __attribute__((always_inline)) {
        if constexpr (!Sparse) {
          if (__builtin_expect(use_raw_n3_cache, 1)) n3_raw_cache.add(uint32_t(es), delta, dual_rb, n3_edge_slot, edge_locks);
          else n3_edge_cache.add(dual_rb.rank_n3(size_t(es)), delta, n3_edge_slot, edge_locks);
        }
      };
      struct EmitPend {
        IdxT v;
        uint32_t tok, tok_u;
        size_t cur_pos;
        uint64_t es;
        IdxT dst;
        EdgeSlot12 delta;
        uint16_t h;
      };
      struct PendBuf {
        EmitPend d[256];
        uint32_t n = 0u;
      };
      [[maybe_unused]] PendBuf n3_buf, p2_buf, leaf_buf;
      auto drain_emit = [&]([[maybe_unused]] auto kind_tag, [[maybe_unused]] PendBuf& pb) {
        if constexpr (!Sparse) {
          if (!pb.n) return;
          constexpr int kKind = decltype(kind_tag)::value;
          constexpr uint32_t PF = 12u;
          EmitPend* buf = pb.d;
          uint32_t& cnt = pb.n;
          uint16_t need[256], h_a[256];
          uint64_t es_a[256], eb_arr[256], ee_arr[256];
          IdxT dst_a[256];
          size_t pos_a[256];
          uint32_t bm_arr[256], ids[256], n_need = 0u, valid = 0u;
          uint8_t sides[256];
          auto on_valid = [&](uint32_t bi, uint64_t es, IdxT dst, bool from_res) __attribute__((always_inline)) {
            if constexpr (kKind == 0) {
              es_slot_ref(buf[bi].v, buf[bi].tok) = {buf[bi].v, buf[bi].tok, es};
              add_n3_slot(es, buf[bi].delta);
            }
            else {
              es_a[valid] = es;
              h_a[valid] = buf[bi].h;
              if constexpr (kKind == 1) { dst_a[valid] = from_res ? dst : buf[bi].dst; pos_a[valid] = buf[bi].cur_pos; } ++valid;
            }
          };
          for (uint32_t i = 0u; i < cnt; ++i) {
            if (kKind == 0 || buf[i].es == UINT64_MAX) need[n_need++] = uint16_t(i);
            else if (!(buf[i].es & CM::kInlineSlotFlag)) on_valid(i, buf[i].es, IdxT(0), false);
          }
          if (n_need) {
            for_prefetched<PF>(n_need,
              [&](uint32_t j) __attribute__((always_inline)) {
                const auto& p = buf[need[j]];
                if (p.tok_u < m.V) {
                  __builtin_prefetch(m.ea.r1_meta.data() + p.tok_u, 0, 1);
                  if (m.ea.has_bkt) __builtin_prefetch(m.ea.root_bkt_meta.data() + p.tok_u, 0, 1);
                  return;
                }
                const size_t vi = size_t(p.v);
                m.prefetch_node_range(vi);
                if (m.ea.has_bkt && !m.ea.bkt_map.empty()) __builtin_prefetch(m.ea.bkt_map.data() + ((uint32_t(vi) * 2654435761u) >> m.ea.bkt_rshift), 0, 1);
              },
              [&](uint32_t j) __attribute__((always_inline)) {
                const auto& p = buf[need[j]];
                const bool use_r1 = (p.tok_u < m.V && m.ea.r1_meta[p.tok_u].len > 0u);
                uint64_t eb = 0, ee = 0;
                if (use_r1) {
                  eb = uint64_t(m.ea.r1_meta[p.tok_u].eoff);
                  ee = eb + uint64_t(m.ea.r1_meta[p.tok_u].len);
                }
                else m.node_edge_range(size_t(p.v), eb, ee);
                eb_arr[j] = eb;
                ee_arr[j] = ee;
                bm_arr[j] = (m.ea.has_bkt && (ee - eb) >= CM::EdgeAccel::kBktMinDeg) ? ((p.tok_u < m.V) ? m.ea.root_bkt_meta[p.tok_u] : m.lookup_bkt_meta(p.v)) : 0u;
              });
            batch_bkt_edge_search<PF>(n_need, eb_arr, ee_arr, bm_arr, m.ea.has_bkt,
              [&](uint32_t j) { return buf[need[j]].tok; }, [](uint32_t) { return false; },
              [&](uint32_t j, uint64_t es, IdxT dst) { if (es != UINT64_MAX && !(es & CM::kInlineSlotFlag)) on_valid(need[j], es, dst, true); });
          }
          if constexpr (kKind != 0) {
            for_prefetched<PF>(valid,
              [&](uint32_t i) __attribute__((always_inline)) { dual_rb.prefetch(size_t(es_a[i])); if constexpr (kKind == 1) __builtin_prefetch(&m.pair2[size_t(dst_a[i]) - n_states], 0, 1); },
              [&](uint32_t i) __attribute__((always_inline)) {
                if constexpr (kKind == 1) {
                  ids[i] = uint32_t(dual_rb.rank_p2(size_t(es_a[i])));
                  sides[i] = uint8_t(pos_a[i] != size_t(m.p2_of(dst_a[i]).p0));
                }
                else ids[i] = uint32_t(dual_rb.rank_leaf(size_t(es_a[i])));
              });
            auto sptr = [&](uint32_t i) __attribute__((always_inline)) -> uint16_t* {
              return (kKind == 1 ? (sides[i] ? p2_s1_ptr : p2_s0_ptr) : leaf_alpha_ptr) + ids[i];
            };
            for_prefetched<PF>(valid, [&](uint32_t i) __attribute__((always_inline)) { __builtin_prefetch(sptr(i), 1, 0); }, [&](uint32_t i) __attribute__((always_inline)) { *sptr(i) = h_a[i]; });
          }
          cnt = 0u;
        }
      };
      auto push_pend = [&](auto tag, PendBuf& pb, const EmitPend& it) __attribute__((always_inline)) {
        pb.d[pb.n++] = it;
        if (pb.n == 256u) drain_emit(tag, pb);
      };
      auto lookup_hot1 = [&](uint32_t prev_w_tok, uint32_t tok_w, uint64_t& es, IdxT* out_dst) __attribute__((always_inline)) -> bool {
        if (prev_w_tok >= m.V || !m.ea.active) return true;
        const uint16_t rid = m.ea.root_row_id[prev_w_tok], rw = m.ea.tok_rank[tok_w];
        if (rid >= m.ea.tab_rows || rw >= m.ea.tab_cols) return true;
        const uint64_t pk = m.ea.hot1_tab[(size_t(rid) << m.ea.tab_shift) + rw];
        if (!pk) return false;
        es = m.unpack_ht_slot(pk);
        if (out_dst) *out_dst = m.unpack_ht_dst(pk);
        return true;
      };
      auto emit_hot = [&](const HotFrame& f, [[maybe_unused]] uint32_t fi, double p_in, double invP, size_t cur_pos, uint32_t d, uint32_t tok_w, [[maybe_unused]] uint32_t prev_w_tok) {
        constexpr double kFMax = double(std::numeric_limits<float>::max());
        const double w_p = f.keep_before * invP, invT = fast_inv_u32(f.tot);
        double s_R = 1.0, s_g = p_in;
        if constexpr (Ext) {
          if (use_cls) {
            const auto& cf = cap.cls_frames[fi];
            if (cf.active && f.g < 1.0 - 1e-15) {
              const double dg = f.g + (1.0 - f.g) * cf.E_tau;
              s_R = (cf.E_tau * cf.omega) / dg;
              s_g = (cf.E_tau / (dg * dg)) * (p_in - cf.Q_cls - (1.0 - cf.E_tau) * cf.omega * f.a);
            }
          }
        }
        const double ra = w_p * s_R * f.a, alpha_d = w_p * s_R * invT;
        const float alpha_f = float(alpha_d < kFMax ? alpha_d : kFMax);
        if (!Sparse || (f.has_slot & 1u)) {
          const double row_g = w_p * s_g * f.g;
          RowGradF row_gd{float(ra), float(row_g), float(ra * ra), float(row_g * row_g), float(ra * row_g), float((ra + row_g) * invT),
                          f.sd > 0.0 ? float(__builtin_expect(f.g < 1.0, 1) ? (w_p * s_g * invT) : (row_g / f.sd)) : 0.0f};
          const IdxT rid = Sparse ? static_cast<IdxT>(ctx.act_row_rb.rank(size_t(f.v))) : f.v;
          if (f.k == 1u) row1_cache.add(rid, row_gd, row_grad, row_locks);
          else row2_cache.add(rid, row_gd, row_grad, row_locks);
        }
        if (f.is_inl || (Sparse && !(f.has_slot & 2u))) return;
        if constexpr (Sparse) {
          const uint32_t ev = ctx.sparse_edges.find(f.v, tok_w);
          if (ev == UINT32_MAX) return;
          const uint32_t ek = ev >> 30, sl = ev & 0x3FFFFFFFu;
          if (ek == 0u && f.dst_kind == 0u) {
            const EdgeSlot12 delta = f.c > 0u ? EdgeSlot12::make_shared(float(ra), float(ra * ra), alpha_f) : EdgeSlot12::make_zero(d, 1u, alpha_f);
            n3_edge_cache.add(size_t(sl), delta, n3_edge_slot, edge_locks);
          } else if (ek == 1u && f.dst_kind == 1u) {
            if (const uint16_t h = f.c > 0u ? pack_bf16(float(ra)) : (f.same_doc_p2 ? pack_bf16(alpha_f) : 0u)) (cur_pos != size_t(m.p2_of(ctx.p2_dst_sparse[sl]).p0) ? p2_s1_ptr : p2_s0_ptr)[sl] = h;
          }
          else if (ek == 2u && f.dst_kind == 2u && f.c == 0u) {
            if (const uint16_t h = pack_bf16(alpha_f)) leaf_alpha_ptr[sl] = h;
          }
          return;
        } else {
          const uint32_t tu = (f.k == 1u && prev_w_tok < m.V) ? prev_w_tok : UINT32_MAX;
          uint64_t es = f.has_slot ? f.e_slot : UINT64_MAX;
          IdxT dst = f.has_slot ? f.dst : IdxT(0);
          if (f.dst_kind == 0u) {
            const EdgeSlot12 delta = (f.c > 0u) ? EdgeSlot12::make_shared(float(ra), float(ra * ra), alpha_f)
                                                : EdgeSlot12::make_zero(d, 1u, alpha_f);
            if (!f.has_slot) {
              if (f.k == 1u && !lookup_hot1(prev_w_tok, tok_w, es, nullptr)) return;
              if (es == UINT64_MAX) {
                const auto& ce = es_slot_ref(f.v, tok_w);
                if (ce.v == f.v && ce.w == tok_w) es = ce.es;
                else {
                  push_pend(std::integral_constant<int, 0>{}, n3_buf, {f.v, tok_w, tu, 0, UINT64_MAX, IdxT(0), delta, 0u});
                  return;
                }
              }
            }
            if (es != UINT64_MAX && !(es & CM::kInlineSlotFlag)) add_n3_slot(es, delta);
          } else {
            const uint16_t h = (f.dst_kind == 1u) ? ((f.c > 0u) ? pack_bf16(float(ra)) : (f.same_doc_p2 ? pack_bf16(alpha_f) : 0u))
                                                  : ((f.c == 0u) ? pack_bf16(alpha_f) : 0u);
            if (!h || (es == UINT64_MAX && f.k == 1u && !lookup_hot1(prev_w_tok, tok_w, es, f.dst_kind == 1u ? &dst : nullptr))) return;
            if (f.dst_kind == 1u) push_pend(std::integral_constant<int, 1>{}, p2_buf, {f.v, tok_w, tu, cur_pos, es, dst, {}, h});
            else push_pend(std::integral_constant<int, 2>{}, leaf_buf, {f.v, tok_w, tu, 0, es, IdxT(0), {}, h});
          }
        }
      };
      auto record_zero = [&](std::vector<BaseZeroAcc>& vec, uint32_t w, uint32_t d, double alpha) {
        auto& lk = ctx.caux_locks[w & 2047u];
        lk.lock();
        auto& bz = vec[w];
        bz.doc = (bz.doc == kNone32 || bz.doc == d) ? d : kShared32;
        bz.cnt += 1;
        bz.alpha_sum += alpha;
        lk.unlock();
      };
      auto live_ref_vi = [&](const StateRef& dst, uint32_t* out_vi) __attribute__((always_inline)) -> StateRef {
        if (!dst || dst.kind != StateRef::Node3) return dst ? stats.live_ref(dst) : StateRef{};
        const uint32_t dvi = ex.find_vi(dst.a);
        if (out_vi) *out_vi = dvi;
        return (dvi == UINT32_MAX || !ex.nodes[dvi].dead) ? dst : StateRef{};
      };
      std::vector<DocWalkBuf> walk_bufs;
      if (!use_cached_rep) walk_bufs.resize(12);
      auto prep_walk = [&](DocWalkBuf& wb, uint32_t dd) {
        wb.beg = m.doc_starts[dd] + 1;
        wb.end = m.doc_starts[dd + 1];
        m.doc_view(wb.beg, wb.end, wb.doc);
      };
      auto process_doc = [&](uint32_t d, DocWalkBuf* pre_walk = nullptr) {
        const size_t beg = m.doc_starts[d] + 1, end = m.doc_starts[d + 1];
        const uint32_t L = uint32_t(end - beg);
        const uint32_t* doc = pre_walk ? pre_walk->doc.data() : m.doc_view(beg, end, doc_buf);
        bool doc_has_cand = true;
        uint8_t any_act = 0;
        if constexpr (Sparse) {
          doc_has_cand = false;
          for (uint32_t i = 0; i < L; ++i) if (const uint32_t w = doc[i]; w < m.V && ((cwb_ptr[w >> 6] >> (w & 63)) & 1ULL)) {
            doc_has_cand = true;
            break;
          }
        }
        auto build_ex = [&](auto tl) {
          if (use_cached_rep) build_perturb_excl_from_rep<decltype(tl)::value>(m.cached_rep, m.cached_has_p2, doc, L, beg, end, ex);
          else if (pre_walk) finish_perturb_excl_from_walk<decltype(tl)::value>(*pre_walk, ex);
          else {
            prep_walk(walk_bufs[0], d);
            walk_docs_batch(&walk_bufs[0], 1);
            finish_perturb_excl_from_walk<decltype(tl)::value>(walk_bufs[0], ex);
          }
        };
        if (Sparse && !doc_has_cand) build_ex(std::false_type{});
        else build_ex(std::true_type{});
        if constexpr (Ext) if (use_cls) { cfold.reset(m, ex, doc, L, UINT32_MAX); dcc.next_doc(); }
        if constexpr (Sparse) {
          node_act.resize(ex.nodes.size());
          for (size_t vi = 0; vi < ex.nodes.size(); ++vi) {
            const size_t k = size_t(ex.node_keys[vi]);
            const uint8_t af = uint8_t((act_v2_bp[k >> 5] >> ((k & 31) << 1)) & 3ULL);
            node_act[vi] = af;
            any_act |= af;
          }
        }
        const FoldTotals totals = stats.totals();
        const uint64_t Z0 = totals.continuations, Nraw = totals.tokens;
        const double invZ0 = Z0 > 0 ? 1.0 / double(Z0) : 0.0, invZ_emp = 1.0 / (double(Nraw) + kUnigramEps * double(m.V));
        double doc_r1 = 0.0, doc_r2 = 0.0, doc_G_Nraw = 0.0, doc0_gnum = 0.0;
        typename CM::LooWalkState ws;
        uint32_t prev_w = m.V, prev_head = 0u;
        auto acc_step = [&](auto has_cap, uint32_t i, uint32_t w, const Prediction& pred, double base_p, uint32_t c_emp0, double& pos_rho0, [[maybe_unused]] const ClsBottomEval* cls_bev_p = nullptr) __attribute__((always_inline)) {
          if (i == 0) {
            if (const double q = pred.p; q > 1e-300 && q < 1.0) {
              doc_G_Nraw = invZ_emp * kInvLn2;
              const double ae = invZ_emp / q;
              if (c_emp0 > 0) {
                doc0_gnum = -ae * kInvLn2;
                if (!Sparse || ((act_emp_bp[w >> 6] >> (w & 63)) & 1ULL)) {
                  const double rho = double(c_emp0) * ae;
                  wk.g_emp_num[w].R1 += rho;
                  wk.g_emp_num[w].R2 += rho * rho;
                }
              }
              else if (!Sparse || ((act_emp_bp[w >> 6] >> (w & 63)) & 1ULL)) record_zero(ctx.emp_zero, w, d, ae);
            }
          } else if (pred.p > 1e-300 && pred.p < 1.0) {
            const double invP = 1.0 / pred.p;
            if constexpr (Ext) {
              if (use_cls && cls_bev_p) {
                const auto& cls_bev = *cls_bev_p;
                const double W_f = pred.backoff * invP;
                const double W_c = W_f * (1.0 - cls_bev.lam_f);
                const double b_eff = pred.backoff * (1.0 - cls_bev.lam_c) * (1.0 - cls_bev.lam_f);
                if (Z0 > 0) {
                  const uint32_t cs = stats.root_continuations(w);
                  const double a0 = (b_eff * (1.0 - kUnigramEps) * invZ0) * invP;
                  if (cs > 0) {
                    pos_rho0 = double(cs) * a0;
                    doc_r1 += pos_rho0;
                    doc_r2 += pos_rho0 * pos_rho0;
                    if (!Sparse || ((act_base_bp[w >> 6] >> (w & 63)) & 1ULL)) {
                      wk.g_base_num[w].R1 += pos_rho0;
                      wk.g_base_num[w].R2 += pos_rho0 * pos_rho0;
                    }
                  }
                  else if (!Sparse || ((act_base_bp[w >> 6] >> (w & 63)) & 1ULL)) record_zero(ctx.base_zero, w, d, a0);
                }
                double pos_gZc = 0.0, pos_gUc = 0.0, pos_gZf = 0.0, pos_gUf = 0.0;
                if (cls_bev.act_c) {
                  pos_gZc = W_c * cls_bev.dp_dZ_c;
                  pos_gUc = W_c * cls_bev.dp_dU_c;
                  wk.cl.cls_grp_c[cls_bev.gc].add_pt(pos_gZc, pos_gUc);
                  if (cls_bev.c0c > 0u) {
                    const uint32_t kc = cls_bev.gc * m.V + w;
                    const uint32_t sl = Sparse ? ctx.cl.sparse_cls_c.find(kc) : kc;
                    if (sl != UINT32_MAX) {
                      const double r = W_c * cls_bev.contrib_c;
                      const ClsCellSlot dlt{float(r), float(r * r), 1u};
                      cls_wc_c.add(sl, dlt, ctx.cl.cls_cell_c, ctx.cl.cls_locks_c);
                    }
                  }
                }
                if (cs_.cls_has_fine && cls_bev.act_f) {
                  pos_gZf = W_f * cls_bev.dp_dZ_f;
                  pos_gUf = W_f * cls_bev.dp_dU_f;
                  wk.cl.cls_grp_f[cls_bev.gf].add_pt(pos_gZf, pos_gUf);
                  if (cls_bev.c0f > 0u) {
                    const uint32_t kf = cls_bev.gf * m.V + w;
                    const uint32_t sl = Sparse ? ctx.cl.sparse_cls_f.find(kf) : kf;
                    if (sl != UINT32_MAX) {
                      const double r = W_f * cls_bev.contrib_f;
                      const ClsCellSlot dlt{float(r), float(r * r), 1u};
                      cls_wc_f.add(sl, dlt, ctx.cl.cls_cell_f, ctx.cl.cls_locks_f);
                    }
                  }
                }
                if (prev_head) {
                  for (uint32_t ch_p = prev_head; ch_p; ch_p = splits.next[ch_p]) {
                    const uint32_t ps = doc_cid_map.get(ch_p - 1u);
                    if (ps) {
                      auto& lc = doc_cands[ps - 1u].cl;
                      lc.lgZ_c += pos_gZc;
                      lc.lgU_c += pos_gUc;
                      lc.lhZZ_c += pos_gZc * pos_gZc;
                      lc.lhUU_c += pos_gUc * pos_gUc;
                      lc.lhZU_c += pos_gZc * pos_gUc;
                      lc.lgZ_f += pos_gZf;
                      lc.lgU_f += pos_gUf;
                      lc.lhZZ_f += pos_gZf * pos_gZf;
                      lc.lhUU_f += pos_gUf * pos_gUf;
                      lc.lhZU_f += pos_gZf * pos_gUf;
                    }
                  }
                }
              } else if (Z0 > 0) {
                const uint32_t cs = stats.root_continuations(w);
                const double a0 = (pred.backoff * (1.0 - kUnigramEps) * invZ0) * invP;
                if (cs > 0) {
                  pos_rho0 = double(cs) * a0;
                  doc_r1 += pos_rho0;
                  doc_r2 += pos_rho0 * pos_rho0;
                  if (!Sparse || ((act_base_bp[w >> 6] >> (w & 63)) & 1ULL)) {
                    wk.g_base_num[w].R1 += pos_rho0;
                    wk.g_base_num[w].R2 += pos_rho0 * pos_rho0;
                  }
                }
                else if (!Sparse || ((act_base_bp[w >> 6] >> (w & 63)) & 1ULL)) record_zero(ctx.base_zero, w, d, a0);
              }
            } else {
              if (Z0 > 0) {
                const uint32_t cs = stats.root_continuations(w);
                const double a0 = (pred.backoff * (1.0 - kUnigramEps) * invZ0) * invP;
                if (cs > 0) {
                  pos_rho0 = double(cs) * a0;
                  doc_r1 += pos_rho0;
                  doc_r2 += pos_rho0 * pos_rho0;
                  if (!Sparse || ((act_base_bp[w >> 6] >> (w & 63)) & 1ULL)) {
                    wk.g_base_num[w].R1 += pos_rho0;
                    wk.g_base_num[w].R2 += pos_rho0 * pos_rho0;
                  }
                }
                else if (!Sparse || ((act_base_bp[w >> 6] >> (w & 63)) & 1ULL)) record_zero(ctx.base_zero, w, d, a0);
              }
            }
            if constexpr (decltype(has_cap)::value) if (cap.nf > 0) {
              double p_cur = base_p;
              uint32_t fidx = cap.nf;
              const size_t cur_pos = beg + i;
              for (int li = int(cap.nl) - 1; li >= 0; --li) {
                const double p_in = p_cur;
                p_cur = cap.layers[li].a + cap.layers[li].g * p_in;
                if (cap.frames[fidx - 1].layer_idx == uint32_t(li)) {
                  const uint32_t fi = --fidx;
                  emit_hot(cap.frames[fi], fi, p_in, invP, cur_pos, d, w, prev_w);
                  if (!fidx) break;
                }
              }
            }
          }
        };
        if constexpr (Sparse) if (!doc_has_cand) {
          auto scan_nc = [&](auto em) {
            const IdxT* urp = use_cached_rep ? nullptr : (pre_walk ? pre_walk->u_raw.data() : walk_bufs[0].u_raw.data());
            for (uint32_t i = 0; i < L; ++i) {
              const uint32_t w = doc[i];
              double bp = 0.0, pr0 = 0.0;
              uint32_t ce0 = 0;
              ClsBottomEval cls_bev{};
              Prediction p{};
              if constexpr (Ext) {
                if (use_cls) {
                  p = score_step_fast_loo<false, decltype(em)::value, kDeleteHorizon>(
                      stats, ex, ws, i, w, prev_w, totals, nullptr, 0u, false, nullptr, cap,
                      bp, ce0, node_act.data(), urp, doc, &cfold, &dcc, &cls_bev);
                } else {
                  p = score_step_fast_loo<false, decltype(em)::value, kDeleteHorizon>(
                      stats, ex, ws, i, w, prev_w, totals, nullptr, 0u, false, nullptr, cap,
                      bp, ce0, node_act.data(), urp);
                }
              } else {
                p = score_step_fast_loo<false, decltype(em)::value, kDeleteHorizon>(
                    stats, ex, ws, i, w, prev_w, totals, nullptr, 0u, false, nullptr, cap,
                    bp, ce0, node_act.data(), urp);
              }
              acc_step(std::bool_constant<decltype(em)::value == 1>{}, i, w, p, bp, ce0, pr0, (Ext && use_cls) ? &cls_bev : nullptr);
              prev_w = w;
            }
          };
          if (!any_act) scan_nc(std::integral_constant<int, 2>{});
          else scan_nc(std::integral_constant<int, 1>{});
          ctx.R1_Z[d] = doc_r1;
          ctx.R2_Z[d] = doc_r2;
          ctx.G_Nraw[d] = doc_G_Nraw;
          ctx.base_lost[d] = uint32_t(ex.lost_c1);
          return;
        }
        memo.doc = d;
        rg_q.clear();
        rg_nxt.clear();
        rg_carry.clear();
        rg_mc_cur.clear();
        rg_mc_nxt.clear();
        rg_mc_carry.clear();
        doc_cid_map.clear();
        doc_cands.clear();
        const uint32_t doc0_word = doc[0];
        uint64_t cand_mask = 0ULL, sh2_mask = 0ULL;
        uint32_t head_cur = (L > 0) ? splits.head[doc[0]] : 0u, head_nxt = (L > 1) ? splits.head[doc[1]] : 0u;
        if (head_cur) __builtin_prefetch(splits.hot.data() + (head_cur - 1u), 0, 1);
        if (head_nxt) __builtin_prefetch(splits.hot.data() + (head_nxt - 1u), 0, 1);
        for (uint32_t blk_beg = 0u; blk_beg < L; blk_beg += kRgBlk) {
          const uint32_t blk_end = std::min<uint32_t>(L, blk_beg + kRgBlk);
          rg_q.swap(rg_carry);
          rg_carry.clear();
          rg_mc_cur.swap(rg_mc_carry);
          rg_mc_carry.clear();
          for (uint32_t i = blk_beg; i < blk_end; ++i) {
            const uint32_t bi = i - blk_beg, w = doc[i], head_w = head_cur;
            head_cur = head_nxt;
            head_nxt = (i + 2u < L) ? splits.head[doc[i + 2u]] : 0u;
            if (head_nxt) __builtin_prefetch(splits.hot.data() + (head_nxt - 1u), 0, 1);
            if constexpr (!Sparse) if (i + 1u < L && w < m.V && doc[i + 1u] < m.V) m.ea_prefetch_r1(w, doc[i + 1u]);
            const bool has_lf = ws.prev_leaf_live && ws.prev_l_leaf > ws.l_rep;
            const Cursor ct_before{ws.v_vi != UINT32_MAX ? ex.node_keys[ws.v_vi] : IdxT(0), ws.l_rep, ws.l_rep, has_lf ? ws.prev_l_leaf : ws.l_rep, false, has_lf, 0, 0, has_lf ? ws.prev_par_pos : 0};
            const uint64_t cm6 = cand_mask & 0x3FULL;
            const bool need_trace = (cm6 != 0ULL);
            RgPosSnap& sn = rg_snaps[bi];
            double base_p = 0.0;
            uint32_t c_emp0 = 0;
            CurStepCache* ccp = head_w ? &cur_cache : nullptr;
            ClsBottomEval cls_bev{};
            auto run_score = [&](auto tr) __attribute__((always_inline)) {
              constexpr bool kTr = decltype(tr)::value;
              if constexpr (Ext) {
                if (use_cls)
                  return score_step_fast_loo<kTr, Sparse ? 1 : 0>(stats, ex, ws, i, w, prev_w, totals,
                    kTr ? &sn.step : nullptr, kTr ? uint32_t(63 - __builtin_clzll(cm6)) : 0u, kTr && ((sh2_mask & 0x3FULL) != 0ULL), ccp, cap, base_p, c_emp0,
                    Sparse ? node_act.data() : nullptr, Sparse ? ex.doc_u_raw.data() : nullptr, doc, &cfold, &dcc, &cls_bev);
              }
              return score_step_fast_loo<kTr, Sparse ? 1 : 0>(stats, ex, ws, i, w, prev_w, totals,
                kTr ? &sn.step : nullptr, kTr ? uint32_t(63 - __builtin_clzll(cm6)) : 0u, kTr && ((sh2_mask & 0x3FULL) != 0ULL), ccp, cap, base_p, c_emp0,
                Sparse ? node_act.data() : nullptr, Sparse ? ex.doc_u_raw.data() : nullptr);
            };
            const Prediction pred = need_trace ? run_score(std::true_type{}) : run_score(std::false_type{});
            const double bits = fast_token_bits(pred.p);
            const bool has_next = (i + 1u < L);
            const uint32_t l_after = (ws.prev_leaf_live && ws.prev_l_leaf > ws.l_rep) ? ws.prev_l_leaf : ws.l_rep;
            if (need_trace) {
              sn.ct_before = ct_before;
              sn.w = w;
              sn.l_after = l_after;
              sn.pred_p = pred.p;
              sn.bits = bits;
              sn.has_next = uint8_t(has_next);
            }
            double pos_rho0 = 0.0;
            acc_step(std::true_type{}, i, w, pred, base_p, c_emp0, pos_rho0, (Ext && use_cls) ? &cls_bev : nullptr);
            bool any_rg_i = false, any_sh2_i = false;
            if (const uint32_t head = head_w) {
              const uint32_t cid_first = head - 1u;
              uint32_t w_rcs = splits.hot[cid_first].rw_cs;
              if (ex.lost_c1) if (const uint32_t rv = ex.get_uni_cs_loo(w)) w_rcs = rv - 1u;
              uint32_t rw_vi = UINT32_MAX;
              const bool alive = live_ref_vi(ref_of(splits.hot[cid_first].rw_node), &rw_vi).valid();
              const bool left_base_ok = (i > 0 && !ct_before.in_p2 && cur_cache.n > 0 && cur_cache.n < 16u && cur_cache.s[0].v == ct_before.v3 && cur_cache.s[0].k == ct_before.l2);
              auto enqueue_left = [&](auto& sc, auto len_tag, uint32_t cid, uint32_t dci, const CandHot& ch_c, uint32_t a2_val) __attribute__((always_inline)) {
                using ScT = std::decay_t<decltype(sc)>;
                if (sc.n_jobs >= ScT::kBatch || sc.n_cs + cur_cache.n > ScT::kCsCap) drain_left(sc, len_tag, totals, doc);
                const uint32_t cs_off = sc.n_cs;
                std::memcpy(sc.cs_pool + cs_off, cur_cache.s, size_t(cur_cache.n) * sizeof(CurStep));
                sc.n_cs += cur_cache.n;
                sc.jobs[sc.n_jobs++] = { cid, dci, prev_w, w_rcs, ch_c.a0, ch_c.a1, a2_val, w, cs_off, ct_before.l, ct_before.l2, i,
                  ct_before.leaf_pos, pred.p, pred.backoff, base_p, bits, uint16_t(cur_cache.n), uint8_t(alive), uint8_t(ct_before.in_leaf) };
              };
              for (uint32_t ch_l = head; ch_l; ch_l = splits.next[ch_l]) {
                const uint32_t cid = ch_l - 1u;
                const CandHot& ch_c = splits.hot[cid];
                const uint32_t len_b = ch_c.len_b;
                uint32_t& dslot = doc_cid_map.upsert(cid);
                uint32_t dci;
                if (!dslot) {
                  dci = uint32_t(doc_cands.size());
                  dslot = dci + 1u;
                  doc_cands.push_back({cid, 1u, pos_rho0, pos_rho0 * pos_rho0, 0.0, i == 0, {}});
                }
                else {
                  dci = dslot - 1u;
                  auto& ds = doc_cands[dci];
                  ++ds.hits;
                  ds.r1 += pos_rho0;
                  ds.r2 += pos_rho0 * pos_rho0;
                  ds.doc0_hit |= (i == 0);
                }
                if (has_next) {
                  const uint32_t sh = len_b - 1u;
                  bool any_c = false;
                  uint32_t rlast_vi = UINT32_MAX, m_off = 0u;
                  const bool in_blk = (i + 1u < blk_end);
                  auto& q_dst = in_blk ? rg_q : rg_carry;
                  StateRef dref{};
                  if (sh == 1u) {
                    dref = live_ref_vi(ref_of(ch_c.r_last), &rlast_vi);
                    any_c = dref.valid();
                  }
                  else {
                    auto& mc_dst = in_blk ? rg_mc_cur : rg_mc_carry;
                    m_off = uint32_t(mc_dst.size());
                    for (uint32_t j = 0; j < sh; ++j) {
                      const StateRef sr = live_ref_vi(splits.suffix_dst[splits.offsets[cid] + j], !j ? &rlast_vi : nullptr);
                      any_c |= sr.valid();
                      mc_dst.push_back(exact_cursor(sr, j + 1u));
                    }
                    if (!((Ext && use_cls) || l_after > 0 || any_c)) mc_dst.resize(m_off);
                  }
                  if ((Ext && use_cls) || l_after > 0 || any_c) {
                    any_rg_i = true;
                    any_sh2_i |= (sh == 2u);
                    q_dst.push_back({i, cid, w, rw_vi, rlast_vi, dci, m_off, dref, uint16_t(sh), uint8_t(sh == 1u && !any_c), uint8_t(alive), 0u});
                  }
                }
                const bool left_batch_ok = left_base_ok && ch_c.a0 != w && prev_w != ch_c.a0 && prev_w != ch_c.a1 && ch_c.a0 != ch_c.a1 && (!(Ext && use_cls) || prev_w != w);
                const uint32_t a2_ok = (len_b == 3u && left_batch_ok && ch_c.ext3_idx != UINT32_MAX) ? splits.ext3[ch_c.ext3_idx].a2 : UINT32_MAX;
                if (len_b == 2u && left_batch_ok) enqueue_left(left2_sc, std::integral_constant<uint32_t, 2u>{}, cid, dci, ch_c, 0u);
                else if (a2_ok != UINT32_MAX && prev_w != a2_ok && ch_c.a0 != a2_ok && ch_c.a1 != a2_ok)
                  enqueue_left(left3_sc, std::integral_constant<uint32_t, 3u>{}, cid, dci, ch_c, a2_ok);
                else {
                  double cost = 0.0, p_prod = 1.0;
                  AncCache anc;
                  for (uint32_t j = 0; j < len_b; ++j) {
                    double pj;
                    if constexpr (Ext) {
                      if (use_cls) pj = del_score_step<true>(stats, ct_before, i, splits, cid, j, alive, w_rcs, anc, totals, prev_w, &ftc, doc, &cfold).p;
                      else pj = del_score_step<true>(stats, ct_before, i, splits, cid, j, alive, w_rcs, anc, totals, prev_w, &ftc).p;
                    } else pj = del_score_step<true>(stats, ct_before, i, splits, cid, j, alive, w_rcs, anc, totals, prev_w, &ftc).p;
                    if (pj > 1e-100 && pj < 1.0) {
                      p_prod *= pj;
                      if (p_prod < 1e-150) { cost += fast_token_bits(p_prod); p_prod = 1.0; }
                    } else cost += fast_token_bits(pj);
                  }
                  if (p_prod < 1.0) cost += fast_token_bits(p_prod);
                  doc_cands[dci].gain += bits - cost;
                }
              }
            }
            cand_mask = (cand_mask << 1) | uint64_t(any_rg_i);
            sh2_mask = (sh2_mask << 1) | uint64_t(any_sh2_i);
            prev_w = w;
            prev_head = head_w;
          }
          if (!rg_q.empty()) {
            if constexpr (Ext) run_rg_microblock(splits, ex, stats, ftc, memo, rg_sc, blk_beg, blk_end, doc, use_cls ? &cfold : nullptr);
            else run_rg_microblock(splits, ex, stats, ftc, memo, rg_sc, blk_beg, blk_end);
          }
        }
        drain_left(left2_sc, std::integral_constant<uint32_t, 2u>{}, totals, doc);
        drain_left(left3_sc, std::integral_constant<uint32_t, 3u>{}, totals, doc);
        ctx.R1_Z[d] = doc_r1;
        ctx.R2_Z[d] = doc_r2;
        ctx.G_Nraw[d] = doc_G_Nraw;
        ctx.base_lost[d] = uint32_t(ex.lost_c1);
        for (const auto& ds : doc_cands) {
          const uint32_t cid = ds.cid, w = splits.words[cid], sh = splits.shift(cid);
          wk.local_gain[cid] += ds.gain;
          wk.counts[cid] += ds.hits;
          float d_emp_num_loo = 0.0f, d_dlost = 0.0f;
          if (!ds.doc0_hit && doc0_gnum != 0.0) {
            const uint32_t* seq = splits.sequence(cid);
            if (const uint32_t mult = uint32_t(std::count(seq, seq + splits.length(cid), doc0_word)))
              d_emp_num_loo = float(doc0_gnum * double(uint64_t(mult) * ds.hits));
          }
          if (!splits.w_in_B[cid] && Z0 > 0)
            if (const uint32_t cs_full = m.root_cs[w], cs_loo = stats.root_continuations(w); cs_full > cs_loo)
              d_dlost = float((double(cs_full - cs_loo) * invZ0) * std::max(0.0, doc_r1 - ds.r1) * kInvLn2);
          auto& lk = ctx.caux_locks[cid & 2047u];
          lk.lock();
          auto& ca = ctx.caux[cid];
          ca.loc_R1_Z += float(ds.r1);
          ca.loc_R2_Z += float(ds.r2);
          ca.emp_den_doc0_w += ds.doc0_hit ? float(doc_G_Nraw) : 0.0f;
          ca.emp_den_loo_sub += ds.doc0_hit ? 0.0f : float(doc_G_Nraw * double(uint64_t(ds.hits) * sh));
          ca.emp_num_loo_sub += d_emp_num_loo;
          ca.dlost_bits += d_dlost;
          if constexpr (Ext) {
            if (use_cls) {
              auto& cc = ctx.cl.cls_caux[cid];
              const auto& lc = ds.cl;
              cc.loc_gZ_c += float(lc.lgZ_c);
              cc.loc_gU_c += float(lc.lgU_c);
              cc.loc_hZZ_c += float(lc.lhZZ_c);
              cc.loc_hUU_c += float(lc.lhUU_c);
              cc.loc_hZU_c += float(lc.lhZU_c);
              cc.loc_gZ_f += float(lc.lgZ_f);
              cc.loc_gU_f += float(lc.lgU_f);
              cc.loc_hZZ_f += float(lc.lhZZ_f);
              cc.loc_hUU_f += float(lc.lhUU_f);
              cc.loc_hZU_f += float(lc.lhZU_f);
            }
          }
          uint32_t& ow = ctx.cand_owner[cid];
          ow = (ow == kNone32 || ow == d) ? d : kShared32;
          lk.unlock();
        }
      };
      for (size_t di; (di = next_dh.fetch_add(1, std::memory_order_relaxed)) < doc_heavy_cut; ) {
        const uint32_t dd = ctx.doc_order[di];
        process_doc(dd, nullptr);
        if (m.doc_starts[dd + 1] - m.doc_starts[dd] > 4096) {
          ex.shrink_if_large();
          if (!walk_bufs.empty()) walk_bufs[0].shrink_if_large();
          if (doc_buf.capacity() > 16384) std::vector<uint32_t>().swap(doc_buf);
        }
      }
      const size_t bsz = use_cached_rep ? 8u : 12u;
      for (size_t lo; (lo = next_dl.fetch_add(bsz, std::memory_order_relaxed)) < n_docs_active; ) {
        const int B = int(std::min<size_t>(bsz, n_docs_active - lo));
        if (use_cached_rep) { for (int s = 0; s < B; ++s) process_doc(ctx.doc_order[lo + size_t(s)], nullptr); }
        else {
          for (int s = 0; s < B; ++s) prep_walk(walk_bufs[size_t(s)], ctx.doc_order[lo + size_t(s)]);
          walk_docs_batch(walk_bufs.data(), B);
          for (int s = 0; s < B; ++s) process_doc(ctx.doc_order[lo + size_t(s)], &walk_bufs[size_t(s)]);
        }
      }
      if constexpr (Sparse) {
        row1_cache.flush(row_grad, row_locks);
        row2_cache.flush(row_grad, row_locks);
        n3_edge_cache.flush(n3_edge_slot, edge_locks);
      }
      else {
        drain_emit(std::integral_constant<int, 0>{}, n3_buf);
        row1_cache.flush(row_grad, row_locks);
        row2_cache.flush(row_grad, row_locks);
        if (use_raw_n3_cache) n3_raw_cache.flush(dual_rb, n3_edge_slot, edge_locks);
        else n3_edge_cache.flush(n3_edge_slot, edge_locks);
        drain_emit(std::integral_constant<int, 1>{}, p2_buf);
        drain_emit(std::integral_constant<int, 2>{}, leaf_buf);
      }
      if constexpr (Ext) {
        if (use_cls) {
          cls_wc_c.flush(ctx.cl.cls_cell_c, ctx.cl.cls_locks_c);
          if (cs_.cls_has_fine) cls_wc_f.flush(ctx.cl.cls_cell_f, ctx.cl.cls_locks_f);
        }
      }
    });
  }

  // ---- [6.8] Global Adjoint Accumulation (4 Emit -> 3 Settle) & Gain Finalization ----
  void accumulate_global_adjoint(LooCtx& ctx) const {
    double w_invZ = 0.0;
    for (size_t d = 0; d < ctx.nd; ++d) {
      ctx.sum_R1_Z += ctx.R1_Z[d];
      ctx.sum_R2_Z += ctx.R2_Z[d];
      ctx.sum_G_Nraw += ctx.G_Nraw[d];
      if (m.tot_c1 > ctx.base_lost[d]) w_invZ += ctx.R1_Z[d] / double(m.tot_c1 - ctx.base_lost[d]);
    }
    ctx.avg_invZ0 = (ctx.sum_R1_Z > 0.0) ? (w_invZ / ctx.sum_R1_Z) : (m.tot_c1 ? 1.0 / double(m.tot_c1) : 0.0);
    if (!ctx.sparse_mode) {
      build_left1(ctx, true);
      const uint32_t* ca0p = ctx.cand_a0.data();
      const int ntb = worker_count(n_states, ctx.nt);
      const auto v_sp = make_edge_splits(ntb);
      std::vector<std::vector<uint64_t>> lcnt(static_cast<size_t>(ntb));
      std::vector<BigVec<LHItem>> lbuf(static_cast<size_t>(ntb));
      parallel_for(size_t(ntb), ntb, [&](size_t t0, size_t t1, int) {
        for (size_t tid = t0; tid < t1; ++tid) {
          lcnt[tid].assign(m.V, 0ULL);
          uint64_t* cnt = lcnt[tid].data();
          auto& tb = lbuf[tid];
          for_deep_multi_edges(v_sp[tid], v_sp[tid + 1], [&](IdxT v, IdxT, uint64_t e, uint32_t w, auto&& find_tok) {
            const uint32_t a0 = ca0p[w];
            if (a0 == kNoCand) return;
            uint32_t ea0 = UINT32_MAX;
            if (a0 != kMultiSplit) {
              const uint64_t f = find_tok(a0);
              if (f == UINT64_MAX) return;
              ea0 = ctx.compact_es32 ? uint32_t(f) : UINT32_MAX;
            }
            ++cnt[w];
            tb.push_back({w, v, e, ea0});
          });
        }
      });
      pack_left_hot(ctx, lbuf, &lcnt);
    }
    parallel_bucket_sort_desc(ctx.n_cands, ctx.nt, 0ULL, [&](size_t c) { return ctx.tot_counts[c]; }, ctx.cid_order);
    if (!ctx.sparse_mode) {
      ctx.edge_n3_shared.assign((E_out + 63) / 64, 0ULL);
      parallel_dynamic(ctx.edge_n3_shared.size(), 1024, ctx.nt, [&](size_t wlo, size_t whi) {
        const auto* dwp = ctx.dual_rb.words.data();
        const auto* n3sp = ctx.n3_edge_slot.data();
        uint64_t* shp = ctx.edge_n3_shared.data();
        for (size_t w = wlo; w < whi; ++w) {
          uint64_t bits = dwp[w].n3;
          if (!bits) continue;
          size_t r = ctx.dual_rb.word_pos_n3(w);
          uint64_t smask = 0ULL;
          for (; bits; bits &= bits - 1ULL) {
            const auto& s = n3sp[r++];
            if (!s.is_zero() && !s.empty()) smask |= (1ULL << unsigned(__builtin_ctzll(bits)));
          }
          shp[w] = smask;
        }
      });
    }
  }

  [[gnu::noinline]] void finalize_gains(LooCtx& ctx, double* out_gains, bool use_cache = false) const {
    const uint32_t kH = use_cache ? kCacheHorizon : kDeleteHorizon;
    const bool sparse = ctx.sparse_mode;
    const auto& splits = ctx.splits;
    const auto& dual_rb = ctx.dual_rb;
    const auto& full_st = ctx.full_st;
    const auto& row_grad = ctx.row_grad;
    const auto& n3_edge_slot = ctx.n3_edge_slot;
    const uint16_t* leaf_alpha_ptr = ctx.leaf_edge_alpha.data(), *p2_s0_ptr = ctx.p2_slot0.data(), *p2_s1_ptr = ctx.p2_slot1.data();
    const uint64_t* edge_n3_shared_ptr = ctx.edge_n3_shared.empty() ? nullptr : ctx.edge_n3_shared.data();
    const size_t n_cands = ctx.n_cands, M = ctx.M, lbase = ctx.lbase;
    const int nt = ctx.nt;
    const Discounts& fd = m.discounts;
    const typename CM::template Statistics<false> cm_full{m, nullptr};
    auto edge_owner_slot = [&](IdxT v, uint32_t tok, uint64_t es, const StateRef& dst, uint32_t parent_owner) __attribute__((always_inline)) -> uint32_t {
      if (!dst) return kNone32;
      if (dst.kind == StateRef::Leaf) return doc_of(ctx, size_t(dst.a));
      if (dst.kind == StateRef::Pair2) {
        const uint32_t d0 = doc_of(ctx, size_t(dst.a)), d1 = doc_of(ctx, size_t(dst.b));
        return (d0 == d1) ? d0 : kShared32;
      }
      if (v && size_t(v) < n_states && es != UINT64_MAX && !(es & CM::kInlineSlotFlag)) {
        if (__builtin_expect(sparse, 0)) {
          const uint32_t ev = ctx.sparse_edges.find(v, tok);
          if (ev != UINT32_MAX && (ev >> 30) == 0u) {
            const auto& s = n3_edge_slot[ev & 0x3FFFFFFFu];
            if (s.is_zero()) return s.zero_doc();
            if (!s.empty()) return kShared32;
          }
          return parent_owner;
        }
        const size_t ea = size_t(es);
        if (edge_n3_shared_ptr && ((edge_n3_shared_ptr[ea >> 6] >> (ea & 63)) & 1ULL)) return kShared32;
        const auto& s = n3_edge_slot[dual_rb.rank_n3(ea)];
        return s.is_zero() ? s.zero_doc() : (!s.empty() ? kShared32 : parent_owner);
      }
      return parent_owner;
    };
    auto merge_owner = [](uint32_t a, uint32_t b) __attribute__((always_inline)) -> uint32_t {
      return (a == kNone32) ? b : ((b == kNone32 || a == b) ? a : kShared32);
    };
    auto in_local_old = [&](size_t pos, uint32_t own, uint32_t w_cand) -> bool {
      if (m.corpus_at(pos) == w_cand) return true;
      const size_t dbeg = m.doc_starts[own] + 1;
      for (uint32_t dt = 1, lim = uint32_t(std::min<size_t>(kH, pos >= dbeg ? pos - dbeg : 0)); dt <= lim; ++dt) if (m.corpus_at(pos - dt) == w_cand) return true;
      return false;
    };
    auto est_p_old_deep = [&](size_t tgt, uint32_t own, uint32_t y_own, uint32_t max_gk) __attribute__((noinline)) -> double {
      const size_t dbeg = m.doc_starts[own] + 1;
      const uint32_t avail = uint32_t(std::min<size_t>(tgt > dbeg ? tgt - dbeg : 0, std::min<uint32_t>(max_gk > 1u ? max_gk - 1u : 1u, 8u)));
      if (!avail) return std::max(m.p1[y_own], 1e-12);
      Cursor st;
      for (uint32_t k = avail; k > 0; --k) st.advance(cm_full, m.corpus_at(tgt - k), 0);
      Affine ch;
      uint32_t cl = st.in_leaf && st.l > st.l2 ? st.l2 : st.l;
      if (st.in_p2 && cl > st.l3) {
        const uint32_t d0 = doc_of(ctx, st.p2_a), d1 = doc_of(ctx, st.p2_b);
        if (d0 != own || d1 != own) {
          const size_t oth = (d0 == own) ? st.p2_b : st.p2_a;
          if (oth + 1 < M && m.corpus_at(oth + 1) < m.V) ch.append_interval(fd.product(st.l3 + 1u, cl, 0), 1u, m.corpus_at(oth + 1) == y_own);
        }
        cl = st.l3;
      }
      for (IdxT cur = st.v3; cl && cur; ) {
        const IdxT link = static_cast<IdxT>(m.node_link(size_t(cur)));
        const uint32_t floor = uint32_t(m.node_len(size_t(link)));
        const bool longest = (m.node_len(size_t(cur)) == LinkT(cl));
        const IdxT dst = m.trans(cur, y_own);
        if (longest) if (const Row ro = full_row(cur); ro.total) {
          uint32_t cy = 0;
          if (dst) cy = (size_t(dst) >= lbase) ? uint32_t(m.leaf_pos_of(dst) != tgt)
            : (size_t(dst) >= n_states ? uint32_t(doc_of(ctx, size_t(m.p2_of(dst).p0)) != own || doc_of(ctx, size_t(m.p2_of(dst).p1)) != own)
                                       : uint32_t(full_st.cstar(LinkT(cl), dst)));
          ro.append_to(ch, cy, fd.at(cl + 1u, Discounts::rbin(ro.total)));
        }
        if (const uint32_t hi = cl - uint32_t(longest); hi > floor) if (const uint32_t deg = m.deg_non_sep(cur))
          ch.append_interval(fd.product(floor + 1u, hi, Discounts::rbin(deg)), deg, dst && (size_t(dst) < lbase || m.leaf_pos_of(dst) != tgt));
        cur = link;
        cl = floor;
      }
      return std::max(ch.apply(m.p1[y_own]), 1e-12);
    };
    auto est_p_old_link = [&](IdxT dst, uint32_t y_f, uint32_t om_sub) __attribute__((noinline)) -> double {
      Affine ch;
      const IdxT docc = m.node_occ(size_t(dst));
      for (IdxT lv = static_cast<IdxT>(m.node_link(size_t(dst))); lv; lv = static_cast<IdxT>(m.node_link(size_t(lv))))
        if (m.node_occ(size_t(lv)) > docc) if (const Row ro = full_row(lv); ro.total) {
          const IdxT dy = m.trans(lv, y_f);
          const uint32_t cy = (dy && m.occ_any(dy) > om_sub) ? uint32_t(full_st.cstar(m.node_len(size_t(lv)), dy)) : 0u;
          ro.append_to(ch, cy, fd.at(uint32_t(m.node_len(size_t(lv))) + 1u, Discounts::rbin(ro.total)));
        }
      return std::max(ch.apply(m.p1[y_f]), 1e-12);
    };
    auto sort_merge = [](auto& vec, auto&& less_fn, auto&& same_key, auto&& fold_fn, auto&& keep_fn) {
      if (vec.size() <= 1) return;
      std::sort(vec.begin(), vec.end(), less_fn);
      size_t out_n = 0;
      for (size_t i = 0; i < vec.size(); ) {
        auto acc = vec[i++];
        for (; i < vec.size() && same_key(acc, vec[i]); ++i) fold_fn(acc, vec[i]);
        if (keep_fn(acc)) vec[out_n++] = acc;
      }
      vec.resize(out_n);
    };
    parallel_lpt2(n_cands, std::min(n_cands, size_t(nt) * 64), 16, nt, [&](size_t idx_lo, size_t idx_hi) {
      struct L1OwnFix {
        uint32_t own_idx;
        uint64_t ea;
        };
        struct RowGrp { IdxT v; uint32_t eb, ee;
      };
      struct RowLocOcc {
        IdxT v;
        uint32_t occ;
        };
        struct EmInfo { IdxT dst; uint32_t slot; uint8_t kind;
      };
      struct EdgeMod {
        uint64_t e_slot;
        IdxT v;
        uint32_t y, c_old;
        int32_t dc;
        uint32_t src_owner, loc_occ;
      };
      struct LayerBirthHit {
        uint32_t tgt, len;
        Affine ch_old, ch_new;
      };
      struct LayerBirthSrc {
        StateRef sr{};
        uint32_t sl = 0u, yn = UINT32_MAX, cnt = 0u;
        static LayerBirthSrc one(uint32_t y, uint32_t c) { return {{}, 0u, y, c}; }
        static LayerBirthSrc row(const StateRef& r, uint32_t l) { return {r, l, UINT32_MAX, 0u}; }
      };
      struct EmitCarry {
        uint32_t inc_prefix[kMaxB]{}, ov_full_B = 0u, emitted_t0_a0_mask = 0u, self_ov_mask = 0u;
        bool w_follows_w = false, rb_a_last_a0 = false;
        StateRef v_full_B{};
        double dL_rep_layer_birth = 0.0;
      };
      struct EdgeAdjointView {
        double R1 = 0.0, rb = 0.0, cfo = 0.0, a_old = 0.0, za[2]{};
        uint32_t zc[2]{};
        uint8_t nz = 0u, scale_down = 0u;
        void set_cont(double r1, double r_b, double cf, double ao, uint8_t sd) {
          R1 = r1;
          rb = r_b;
          cfo = cf;
          a_old = ao;
          scale_down = sd;
        }
        void add_zero(uint32_t cnt, double mean_alpha) { zc[nz] = cnt; za[nz++] = mean_alpha; }
      };
      struct ClsCellMod {
        uint32_t g, y;
        int32_t dc;
        uint32_t loc_hits;
      };
      std::vector<std::pair<uint32_t, int32_t>> dc0_list;
      std::vector<uint32_t> new_left_x, new_left_own;
      std::vector<L1OwnFix> l1_own_fix;
      std::vector<EdgeMod> emods;
      std::vector<RowGrp> rgrps;
      std::vector<EmInfo> eminfo;
      std::vector<RowLocOcc> row_locs;
      std::vector<LayerBirthHit> layer_births;
      std::vector<ClsCellMod> cls_mods_c, cls_mods_f;
      l1_own_fix.reserve(512);
      emods.reserve(1024);
      rgrps.reserve(256);
      eminfo.reserve(1024);
      row_locs.reserve(256);
      layer_births.reserve(128);
      if constexpr (Ext) if (use_cls) {
        cls_mods_c.reserve(512);
        if (cs_.cls_has_fine) cls_mods_f.reserve(512);
      }
      for (size_t idx = idx_lo; idx < idx_hi; ++idx) {
        const size_t cid = ctx.cid_order[idx];
        const uint64_t H = ctx.tot_counts[cid];
        if (!H || splits.w_in_B[cid]) continue;
        const uint32_t w = splits.words[cid], len_b = splits.length(cid), sh = len_b - 1u, p_lim = std::min(len_b, kMaxB);
        const uint32_t* seq = splits.sequence(cid);
        const uint32_t a0 = seq[0], a_last = seq[len_b - 1];
        const IdxT rw_id = splits.root[cid];
        const StateRef rw = ref_of(rw_id), r_last = root_ref_of(a_last);
        const uint32_t w_owner = (use_cache && !ctx.use_loo) ? kShared32 : ctx.cand_owner[cid];
        const size_t l1_b = size_t(ctx.left1_off[w]), l1_e = size_t(ctx.left1_off[w + 1]);
        dc0_list.clear();
        new_left_x.clear();
        new_left_own.clear();
        emods.clear();
        row_locs.clear();
        layer_births.clear();
        if constexpr (Ext) if (use_cls) { cls_mods_c.clear(); if (cs_.cls_has_fine) cls_mods_f.clear(); }
        auto add_cls_bg = [&]([[maybe_unused]] uint32_t u_tok, [[maybe_unused]] uint32_t y_tok,
                              [[maybe_unused]] int32_t dc, [[maybe_unused]] uint32_t loc_h = 0u) __attribute__((always_inline)) {
          if constexpr (Ext) {
            if (use_cls && u_tok < m.V && y_tok < m.V) {
              const uint8_t lab = m.classes.labels[u_tok];
              cls_mods_c.push_back({uint32_t(lab >> m.classes.coarse_shift), y_tok, dc, loc_h});
              if (cs_.cls_has_fine) cls_mods_f.push_back({uint32_t(m.classes.fine_map[lab]), y_tok, dc, loc_h});
            }
          }
        };
        auto next_tok = [&](size_t p) __attribute__((always_inline)) -> uint32_t {
          return (p + 1 < M) ? m.corpus_at(p + 1) : m.V;
        };
        auto map_w_a0 = [&](uint32_t t) __attribute__((always_inline)) -> uint32_t { return (t == w) ? a0 : t; };
        auto walk_seq = [&](const uint32_t* s, uint32_t n) {
          return walk_full(StateRef{IdxT(0), IdxT(0), StateRef::Node3}, s, n);
        };
        auto push_emod = [&](IdxT v, uint32_t y, uint32_t co, int32_t dc, uint32_t ow, uint64_t es, uint32_t lo = 0u) __attribute__((always_inline)) {
          emods.push_back({es, v, y, co, dc, ow, lo});
        };
        auto emit_mod = [&](IdxT v, uint32_t y, int32_t dc, uint32_t src_ow, uint32_t loc_o = 0u) {
          if (!dc || !v || size_t(v) >= n_states) return;
          const uint64_t es = (y < m.V) ? m.edge_slot(v, y) : UINT64_MAX;
          const IdxT dst = (es == UINT64_MAX) ? IdxT(0) : m.edst_slot(es);
          push_emod(v, y, dst ? uint32_t(full_st.cstar(m.node_len(size_t(v)), dst)) : 0u, dc, src_ow, es, loc_o);
        };
        EmitCarry carry{};
        for (uint32_t s = 0; s + 1u < p_lim; ++s)
          if (seq[s + 1u] == a0 && std::equal(seq + (len_b - 1u - s), seq + len_b, seq)) carry.self_ov_mask |= (1u << s);
        auto check_layer_birth = [&](IdxT par, uint32_t tok_c, uint64_t es_c, const StateRef& dst, uint32_t gk, const LayerBirthSrc& src, uint32_t src_ow) __attribute__((noinline)) {
          if (!dst) return;
          const bool is_one = !src.sr, eq_len = !is_one;
          bool is_n3 = false, rep_use_take = false;
          uint32_t sy[2]{}, sc[2]{}, n_it = 0u;
          Row src_row{};
          if (is_one) {
            if (!src.cnt) return;
            sy[0] = src.yn;
            sc[0] = src.cnt;
            n_it = 1u;
            rep_use_take = true;
          }
          else if (src.sr.kind == StateRef::Leaf) {
            const uint32_t yr = next_tok(size_t(src.sr.a));
            if (yr >= m.V) return;
            sy[0] = map_w_a0(yr);
            sc[0] = 1u;
            n_it = 1u;
            rep_use_take = true;
          } else if (src.sr.kind == StateRef::Pair2) {
            const uint32_t ya = map_w_a0(next_tok(size_t(src.sr.a))), yb = map_w_a0(next_tok(size_t(src.sr.b)));
            const uint32_t cs = (size_t(src.sr.a) < size_t(src.sl) || size_t(src.sr.b) < size_t(src.sl)) ? 1u : 2u;
            if (ya < m.V && ya == yb) { sy[0] = ya; sc[0] = cs; n_it = 1u; rep_use_take = true; }
            else { if (ya < m.V) { sy[n_it] = ya; sc[n_it++] = 1u; } if (yb < m.V) { sy[n_it] = yb; sc[n_it++] = 1u; } }
          } else is_n3 = true;
          if (is_n3) { src_row = full_row(src.sr.a); if (!src_row.total) return; }
          else { for (uint32_t k = 0; k < n_it; ++k) src_row.add(sc[k]); }
          auto src_cnt_of = [&](uint32_t tok) -> uint32_t {
            if (!is_n3) {
              uint32_t c = 0u;
              for (uint32_t k = 0; k < n_it; ++k) if (sy[k] == tok) c += sc[k];
              return c;
            }
            const IdxT sd = m.trans(src.sr.a, tok);
            uint32_t c = sd ? uint32_t(full_st.cstar(LinkT(src.sl), sd)) : 0u;
            if (tok == a0) if (const IdxT sw = m.trans(src.sr.a, w)) c += uint32_t(full_st.cstar(LinkT(src.sl), sw));
            return c;
          };
          auto on_pos = [&](size_t pb, uint32_t y_oth) {
            const size_t tgt = pb + 1;
            if (tgt >= M) return;
            const uint32_t y_own = m.corpus_at(tgt);
            if (y_own >= m.V || y_own == w) return;
            const uint32_t own = doc_of(ctx, pb);
            if (own == kNone32 || own == src_ow || own == w_owner || pb < m.doc_starts[own] + gk || in_local_old(tgt, own, w)) return;
            const bool has_oth = (y_oth < m.V);
            Row rn = src_row;
            if (has_oth) {
              const uint32_t co = src_cnt_of(y_oth);
              if (co) rn.remove(co);
              rn.add(co + 1u);
            }
            if (!rn.total) return;
            const uint32_t cy = uint32_t(has_oth && y_own == y_oth) + src_cnt_of(y_own);
            const double d0 = fd.at(gk + 1u, 0)[0];
            layer_births.push_back({uint32_t(tgt), gk, has_oth ? Affine{y_own == y_oth ? (1.0 - d0) : 0.0, d0} : Affine{0.0, 1.0}, rn.layer(cy, fd.at(gk + 1u, Discounts::rbin(rn.total)))});
          };
          if (dst.kind == StateRef::Leaf) { on_pos(size_t(dst.a), m.V); return; }
          if (dst.kind == StateRef::Pair2) {
            const size_t pa = size_t(dst.a), pb = size_t(dst.b);
            const bool same = (doc_of(ctx, pa) == doc_of(ctx, pb));
            on_pos(pa, same ? m.V : next_tok(pb));
            on_pos(pb, same ? m.V : next_tok(pa));
            return;
          }
          const IdxT dv = dst.a;
          if (!src_row.total || !dv || size_t(dv) >= n_states || es_c == UINT64_MAX || (es_c & CM::kInlineSlotFlag) || !par || size_t(par) >= n_states) return;
          const uint32_t dl = uint32_t(m.node_len(size_t(dv)));
          if (eq_len ? (dl != gk) : (dl < gk)) return;
          const EdgeSlot12* sp = nullptr;
          if (__builtin_expect(sparse, 0)) {
            if (const uint32_t ev = ctx.sparse_edges.find(par, tok_c); ev != UINT32_MAX && (ev >> 30) == 0u) sp = &n3_edge_slot[ev & 0x3FFFFFFFu];
          }
          else sp = &n3_edge_slot[dual_rb.rank_n3(size_t(es_c))];
          if (!sp || !sp->is_zero()) return;
          const EdgeSlot12& s = *sp;
          const uint32_t own = s.zero_doc(), n_occ = s.zero_cnt();
          if (!n_occ || own == kNone32 || own == kShared32 || own == src_ow || own == w_owner) return;
          const D3& D = fd.at(gk + 1u, Discounts::rbin(src_row.total));
          uint32_t c_match_tot = 0;
          auto add_rep_match = [&](uint32_t yf, uint32_t om, uint32_t cy) {
            const uint32_t take = std::min(om, n_occ > c_match_tot ? n_occ - c_match_tot : 0u);
            if (!take) return;
            c_match_tot += take;
            const double p0 = est_p_old_link(dv, yf, rep_use_take ? take : om);
            carry.dL_rep_layer_birth += double(take) * (fast_token_bits(src_row.layer(cy, D).apply(p0)) - fast_token_bits(p0));
          };
          if (!is_n3) {
            for (uint32_t k = 0; k < n_it; ++k) if (const IdxT dm = m.trans(dv, sy[k])) add_rep_match(sy[k], uint32_t(m.occ_any(dm)), sc[k]);
          }
          else common_followers_full(dst, src.sr, [&](uint32_t yf, const StateRef& d_dst, const StateRef& d_src) {
            if (const uint32_t om = uint32_t(occ_ref(d_dst)), cy = uint32_t(full_st.cstar_ref(LinkT(src.sl), d_src, nullptr)); om && cy) add_rep_match(yf, om, cy);
          });
          if (n_occ > c_match_tot) carry.dL_rep_layer_birth += double(n_occ - c_match_tot) * (-fast_log2_pos(std::max(std::min(1.0, src_row.returned(D) / double(src_row.total)), 1e-30)));
        };
        auto emit_left_transfer = [&](IdxT u, uint32_t u_len, uint32_t u_cs, uint64_t es_w, const StateRef& dst_w,
                                      uint64_t es_a0, const StateRef& dst_a0, uint32_t ow_uw, bool check_ov_exact) __attribute__((noinline)) {
          const uint32_t cw = uint32_t(full_st.cstar_ref(LinkT(u_len), dst_w, nullptr));
          if (!cw) return;
          auto push_inc = [&](IdxT v_t, uint32_t tok_t, uint32_t dep_t, uint64_t es_t, const StateRef& d_t, int ov_ex) {
            const uint32_t co = d_t ? uint32_t(full_st.cstar_ref(LinkT(dep_t), d_t, nullptr)) : 0u;
            const uint32_t ov = !co ? 0u : (ov_ex >= 0 ? std::min({cw, co, uint32_t(ov_ex)}) : est_cap(cw, co, u_cs));
            if (cw > ov) push_emod(v_t, tok_t, co, int32_t(cw - ov), ow_uw, es_t);
          };
          if (uint32_t(m.node_len(size_t(u))) == u_len) {
            const uint32_t loc = uint32_t(occ_ref(dst_w));
            if (loc) row_locs.push_back({u, loc});
            push_emod(u, w, cw, -int32_t(cw), ow_uw, es_w, loc);
            push_inc(u, a0, u_len, es_a0, dst_a0, check_ov_exact ? splits.lookup_ov(cid, u) : -1);
          }
          check_layer_birth(u, a0, es_a0, dst_a0, u_len + 1u, LayerBirthSrc::one(seq[1], cw), ow_uw);
          walk_prefix_chain(ctx, u_len, dst_a0, seq, len_b, [&](uint32_t j, uint32_t cur_len, uint32_t aj, const StateRef& cur, uint64_t es_j, const StateRef& nxt) {
            if (cur.kind == StateRef::Node3 && uint32_t(m.node_len(size_t(cur.a))) == cur_len) push_inc(cur.a, aj, cur_len, es_j, nxt, -1);
            if (!nxt) return;
            const IdxT par_n3 = (cur.kind == StateRef::Node3) ? cur.a : IdxT(0);
            if (j + 1u < len_b) check_layer_birth(par_n3, aj, es_j, nxt, cur_len + 1u, LayerBirthSrc::one(seq[j + 1u], cw), ow_uw);
            else check_layer_birth(par_n3, aj, es_j, nxt, cur_len + 1u, LayerBirthSrc::row(dst_w, u_len + 1u), ow_uw);
          });
        };

        // ---- Emit 1/4: left 1-step contexts + batched owner fixup ----
        auto emit_left_1step = [&]() {
          const uint64_t* bsr_a0 = m.ea_rev_bits_for(a0);
          l1_own_fix.clear();
          for_prefetched<8u>(l1_e - l1_b,
            [&](size_t oi) __attribute__((always_inline)) {
              const size_t p = l1_b + oi;
              const uint32_t xa = ctx.left1_x[p];
              const uint64_t esa = ctx.left1_es.get(p);
              if (bsr_a0 && xa < m.V) __builtin_prefetch(bsr_a0 + (xa >> 6), 0, 1);
              if (!sparse && esa != UINT64_MAX && !(esa & CM::kInlineSlotFlag) && edge_n3_shared_ptr) __builtin_prefetch(edge_n3_shared_ptr + (size_t(esa) >> 6), 0, 1);
              if (!bsr_a0) {
                __builtin_prefetch(m.root_trans.data() + xa, 0, 1);
                if (xa < m.V) m.ea_prefetch_r1(xa, a0);
              }
            },
            [&](size_t oi) __attribute__((always_inline)) {
              const size_t p = l1_b + oi;
              const uint32_t x = ctx.left1_x[p];
              if (x == w) return;
              add_cls_bg(x, w, -1);
              const bool may_have_a0 = !bsr_a0 || x >= m.V || ((bsr_a0[x >> 6] >> (x & 63)) & 1ULL);
              const uint64_t es_w = ctx.left1_es.get(p);
              auto mark_left_dup = [&](uint32_t j_from) __attribute__((always_inline)) {
                if (__builtin_expect(carry.self_ov_mask != 0u, 0)) {
                  for (uint32_t mm = carry.self_ov_mask; mm; mm &= mm - 1u) {
                    const uint32_t s = ctz64(mm);
                    if (s + 1u >= j_from && x == seq[len_b - 2u - s]) carry.emitted_t0_a0_mask |= (1u << s);
                  }
                }
              };
              if (!sparse && !may_have_a0 && x < m.V && es_w != UINT64_MAX && !(es_w & CM::kInlineSlotFlag)) {
                const bool is_fast = edge_n3_shared_ptr && ((edge_n3_shared_ptr[size_t(es_w) >> 6] >> (size_t(es_w) & 63)) & 1ULL);
                new_left_x.push_back(x);
                for (uint32_t j = 1; j < p_lim; ++j) ++carry.inc_prefix[j];
                mark_left_dup(1u);
                if (is_fast) new_left_own.push_back(kShared32);
                else {
                  l1_own_fix.push_back({uint32_t(new_left_own.size()), es_w});
                  new_left_own.push_back(kNone32);
                }
                return;
              }
              const StateRef rx = ref_of(m.root_trans[x]);
              const bool rx_n3 = (rx.kind == StateRef::Node3);
              uint64_t es_a0 = UINT64_MAX;
              StateRef x_a0{}, dst_w{};
              if (rx_n3) {
                if (es_w != UINT64_MAX) dst_w = ref_of(m.edst_slot(es_w));
                if (may_have_a0) {
                  IdxT da0 = 0;
                  es_a0 = (x < m.V) ? m.ea_slot_r1(x, rx.a, a0, &da0) : m.find_edge_packed(rx.a, a0, &da0);
                  if (es_a0 != UINT64_MAX) x_a0 = ref_of(da0);
                }
              } else if (rx && may_have_a0) x_a0 = full_st.next_ref(rx, a0);
              const uint32_t ow_xw = rx_n3
                ? ((x < m.V) ? edge_owner_slot(rx.a, w, es_w, dst_w, w_owner) : ((dst_w.kind == StateRef::Leaf) ? doc_of(ctx, size_t(dst_w.a)) : w_owner))
                : edge_owner_slot(IdxT(0), 0u, UINT64_MAX, rx, kShared32);
              if (!x_a0) {
                new_left_x.push_back(x);
                new_left_own.push_back(ow_xw);
                for (uint32_t j = 1; j < p_lim; ++j) ++carry.inc_prefix[j];
                mark_left_dup(1u);
              }
              else {
                StateRef cp = x_a0;
                uint32_t j = 1;
                for (; j < p_lim && (cp = full_st.next_ref(cp, seq[j])); ++j) {} if (j == p_lim) ++carry.ov_full_B;
                else { mark_left_dup(j); for (; j < p_lim; ++j) ++carry.inc_prefix[j]; }
              }
              if (rx_n3 && x_a0 && dst_w && x < m.V) emit_left_transfer(rx.a, 1u, m.root_cs[x], es_w, dst_w, es_a0, x_a0, ow_xw, false);
            });
          if (!sparse) for (size_t off = 0, nf = l1_own_fix.size(); off < nf; off += 256) {
            const uint32_t n = uint32_t(std::min<size_t>(256, nf - off));
            IdxT dsts[256];
            for_prefetched<10u>(n, [&](uint32_t i) __attribute__((always_inline)) { prefetch_edge(size_t(l1_own_fix[off + i].ea)); },
              [&](uint32_t i) __attribute__((always_inline)) { dsts[i] = m.edst(size_t(l1_own_fix[off + i].ea)); });
            for_prefetched<10u>(n,
              [&](uint32_t i) __attribute__((always_inline)) {
                const IdxT d = dsts[i];
                if (size_t(d) >= lbase) __builtin_prefetch(ctx.block_doc.data() + (m.leaf_pos_of(d) >> kBlockShift), 0, 1);
                else if (size_t(d) >= n_states) __builtin_prefetch(&m.pair2[size_t(d) - n_states], 0, 1);
                else if (d) dual_rb.prefetch(size_t(l1_own_fix[off + i].ea));
              },
              [&](uint32_t i) __attribute__((always_inline)) { new_left_own[l1_own_fix[off + i].own_idx] = edge_owner_slot(IdxT(1), w, l1_own_fix[off + i].ea, ref_of(dsts[i]), w_owner); });
          }
        };

        // ---- Emit 2/4: right-side DFS ----
        auto emit_right_dfs = [&]() {
          StateRef init_sub_b[kMaxB]{};
          fill_sub_b(ctx, cid, r_last, seq, len_b, p_lim, init_sub_b);
          carry.v_full_B = (len_b <= kMaxB) ? init_sub_b[len_b - 1u] : StateRef{};
          const uint32_t cs_full_B = carry.v_full_B ? uint32_t(full_st.cstar_ref(LinkT(len_b - 1u), carry.v_full_B, nullptr)) : 0u;
          uint32_t r_last_new_b0 = 0;
          const bool r_last_is_n3_len1 = (r_last.kind == StateRef::Node3 && uint32_t(m.node_len(size_t(r_last.a))) == 1u);
          walk_cand_right(ctx, rw, w, a0, a_last, p_lim, init_sub_b, w_owner,
            [&](uint32_t t, const StateRef& dst_w, const StateRef& sub_y, const StateRef* sub_b, uint32_t ow_w, uint32_t y_raw, uint32_t y, uint64_t es_w, const StateRef& dst_wn, const StateRef* next_sub_b, const uint64_t* es_sub_b) -> uint32_t {
              if (!t) {
                add_cls_bg(w, y_raw, -1, uint32_t(occ_ref(dst_wn)));
                if (y_raw == w) carry.w_follows_w = true;
                else if (next_sub_b[0]) dc0_list.emplace_back(y_raw, -1);
                else { add_cls_bg(a_last, y_raw, +1); if (y_raw == a0) carry.rb_a_last_a0 = true; }
              }
              const uint32_t ow_wn = (next_sub_b[0] && dst_w.kind == StateRef::Node3) ? edge_owner_slot(dst_w.a, y_raw, es_w, dst_wn, ow_w) : ow_w;
              if (t >= 1u && next_sub_b[0] && sub_y.kind == StateRef::Node3 && uint32_t(m.node_len(size_t(sub_y.a))) == t) {
                const uint32_t loc_o = (t < kH) ? uint32_t(occ_ref(dst_wn)) : 0u;
                emit_mod(sub_y.a, y, -1, kShared32, loc_o);
                if (loc_o && y_raw != w) row_locs.push_back({sub_y.a, loc_o});
              }
              for (uint32_t s = 0; s < p_lim && s + 1u < len_b && sub_b[s]; ++s) {
                const StateRef& sb = sub_b[s];
                if (sb.kind == StateRef::Node3 && uint32_t(m.node_len(size_t(sb.a))) == s + 1u + t && (s + 1u >= p_lim || !next_sub_b[s + 1u])) {
                  if (!t && y == a0) {
                    if (carry.emitted_t0_a0_mask & (1u << s)) continue;
                    carry.emitted_t0_a0_mask |= (1u << s);
                  }
                  if (!t && !s && es_sub_b[0] == UINT64_MAX && r_last_is_n3_len1 && y_raw != w && y != a0 && std::find(seq + 1, seq + len_b, y) == seq + len_b) {
                    ++r_last_new_b0;
                    continue;
                  }
                  push_emod(sb.a, y, next_sub_b[s] ? uint32_t(full_st.cstar_ref(m.node_len(size_t(sb.a)), next_sub_b[s], nullptr)) : 0u, +1, ow_wn, es_sub_b[s]);
                }
              }
              if (len_b <= kMaxB) if (const StateRef& vb = sub_b[len_b - 1u]; vb.kind == StateRef::Node3 && uint32_t(m.node_len(size_t(vb.a))) == len_b + t)
                if (const uint32_t inc_r = uint32_t(full_st.cstar_ref(LinkT(t + 1u), dst_wn, nullptr))) {
                  const uint64_t es_ly = es_sub_b[len_b - 1u];
                  const StateRef& dst_ly = next_sub_b[len_b - 1u];
                  const uint32_t co = dst_ly ? uint32_t(full_st.cstar_ref(LinkT(len_b + t), dst_ly, nullptr)) : 0u;
                  uint32_t ov = 0;
                  if (co) ov = (!t && carry.ov_full_B && m.root_cs[w] && cs_full_B)
                    ? std::min({co, inc_r, uint32_t(std::round(double(inc_r) * (double(carry.ov_full_B) / double(m.root_cs[w])) * (double(co) / double(cs_full_B))))})
                    : est_cap(co, inc_r, m.node_cstar(size_t(vb.a)));
                  if (inc_r > ov) push_emod(vb.a, y, co, int32_t(inc_r - ov), ow_wn, es_ly);
                }
              if (y_raw != w) for (uint32_t s = 0; s < p_lim && next_sub_b[s]; ++s)
                check_layer_birth((sub_b[s].kind == StateRef::Node3) ? sub_b[s].a : IdxT(0), y, es_sub_b[s], next_sub_b[s], s + t + 2u, LayerBirthSrc::row(dst_wn, t + 2u), ow_wn);
              return ow_wn;
            });
          if (r_last_new_b0 > 0) push_emod(r_last.a, UINT32_MAX, 0u, int32_t(r_last_new_b0), kShared32, UINT64_MAX);
        };

        // ---- Emit 3/4: internal B transitions & full-B birth ----
        auto emit_internal_B = [&]() {
          for_internal_b(ctx, cid, seq, len_b, [&](uint32_t j, uint32_t m_dep, uint32_t aj, const StateRef& vj, const StateRef& par) -> bool {
            uint32_t dc_int = (m_dep == j) ? (j < kMaxB ? carry.inc_prefix[j] : 1u) : 0u;
            if (m_dep != j) {
              bool dup = (m_dep == 1u && seq[j - 2u] == seq[j - 1u] && seq[j - 1u] == aj && (carry.emitted_t0_a0_mask & 1u) != 0u);
              for (uint32_t q = m_dep + 1u; q < j && !dup; ++q) dup = std::equal(seq + (q - m_dep - 1u), seq + (q + 1u), seq + (j - m_dep - 1u));
              if (!dup && !walk_seq(seq + (j - m_dep - 1u), m_dep + 2u)) dc_int = 1u;
            }
            if (!dc_int) return true;
            if (vj.kind != StateRef::Node3) {
              check_layer_birth(IdxT(0), 0u, UINT64_MAX, vj, m_dep, LayerBirthSrc::one(aj, dc_int), w_owner);
              return vj.kind != StateRef::Leaf;
            }
            if (uint32_t(m.node_len(size_t(vj.a))) == m_dep) emit_mod(vj.a, aj, int32_t(dc_int), w_owner);
            if (par.kind == StateRef::Node3) check_layer_birth(par.a, seq[j - 1u], m.edge_slot(par.a, seq[j - 1u]), vj, m_dep, LayerBirthSrc::one(aj, dc_int), w_owner);
            return true;
          });
          if (carry.v_full_B) {
            const StateRef par = (carry.v_full_B.kind == StateRef::Node3 && len_b >= 2u) ? (len_b == 2u ? root_ref_of(a0) : walk_seq(seq, len_b - 1u)) : StateRef{};
            if (carry.v_full_B.kind != StateRef::Node3 || par.kind == StateRef::Node3)
              check_layer_birth(par.a, a_last, par.kind == StateRef::Node3 ? m.edge_slot(par.a, a_last) : UINT64_MAX, carry.v_full_B, len_b, LayerBirthSrc::row(rw, 1u), w_owner);
          }
        };

        // ---- Emit 4/4: deep left contexts (len >= 2) ----
        auto emit_left_deep = [&]() {
          for_left_hot_cid(ctx, w, rw_id, a0, [&](IdxT v, uint64_t es_w, const StateRef& dst_w, uint64_t es_a0, const StateRef& dst_a0) {
            emit_left_transfer(v, uint32_t(m.node_len(size_t(v))), m.node_cstar(size_t(v)), es_w, dst_w, es_a0, dst_a0, edge_owner_slot(v, w, es_w, dst_w, w_owner), true);
          });
        };

        // ---- Settle 1/3: unigram continuation & empirical base delta ----
        auto settle_base_delta = [&]() -> double {
          const int64_t dT_total = splits.exact_dT_total[cid];
          auto in_new_left = [&](uint32_t x) -> bool {
            return std::binary_search(new_left_x.begin(), new_left_x.end(), x);
          };
          if constexpr (Ext) if (use_cls) for (uint32_t x : new_left_x) add_cls_bg(x, a0, +1);
          int32_t dc0_a0 = int32_t(new_left_x.size());
          if (carry.rb_a_last_a0 && in_new_left(a_last)) { --dc0_a0; add_cls_bg(a_last, a0, -1); }
          if (carry.w_follows_w && !(r_last && full_st.next_ref(r_last, a0)) && !carry.rb_a_last_a0 && !in_new_left(a_last)) {
            ++dc0_a0;
            carry.rb_a_last_a0 = true;
            add_cls_bg(a_last, a0, +1);
          }
          for_novel_bigrams(ctx, cid, seq, len_b, rw, a0, a_last, carry.rb_a_last_a0, in_new_left,
            [&](uint32_t u) { ++dc0_a0; add_cls_bg(u, a0, +1); },
            [&](uint32_t u, uint32_t vt) { dc0_list.emplace_back(vt, +1); add_cls_bg(u, vt, +1); });
          if (dc0_a0) dc0_list.emplace_back(a0, dc0_a0);
          sort_merge(dc0_list, std::less<>{}, [](const auto& a, const auto& b) { return a.first == b.first; },
            [](auto& a, const auto& b) { a.second += b.second; }, [](const auto& a) { return a.second != 0; });
          const auto& ca = ctx.caux[cid];
          double dL_base_den = double(ca.dlost_bits), dL_base_num = 0.0;
          if (const double cR1 = std::max(0.0, ctx.sum_R1_Z - double(ca.loc_R1_Z)), cR2 = std::max(0.0, ctx.sum_R2_Z - double(ca.loc_R2_Z)); dT_total && cR1 > 0.0 && ctx.avg_invZ0 > 0.0) {
            const double u = -double(dT_total) / std::max(1.0, (1.0 / ctx.avg_invZ0) + double(dT_total));
            dL_base_den += hessian_log_loss(u * cR1, u * u * cR2);
          }
          if (!use_cache || ctx.use_loo) {
            for (uint32_t ow : new_left_own) if (ow != kShared32 && ow != kNone32)
              dL_base_den -= (1.0 / double(m.tot_c1 > ctx.base_lost[ow] ? m.tot_c1 - ctx.base_lost[ow] : 1ULL)) * ctx.R1_Z[ow] * kInvLn2;
          }
          dL_base_den += (ctx.sum_G_Nraw - double(ca.emp_den_doc0_w)) * double(int64_t(H) * int64_t(sh)) - double(ca.emp_den_loo_sub);
          const double Z_scale = m.tot_c1 > 0 ? double(m.tot_c1) / double(std::max<int64_t>(1, int64_t(m.tot_c1) + dT_total)) : 1.0;
          auto add_base_word = [&](const BaseWordGradD& g, const BaseZeroAcc& bz, uint32_t den, double d_num, double d_zero) {
            if (den > 0 && g.R1 > 0.0) {
              const double z = d_num / double(den);
              dL_base_num += hessian_log_loss(z * g.R1, z * z * g.R2);
            }
            if (d_zero > 0.0 && w_owner != bz.doc) {
              if (bz.cnt > 0) dL_base_num -= double(bz.cnt) * fast_log2_pos(1.0 + (bz.alpha_sum / double(bz.cnt)) * d_zero);
              if (use_cache && bz.lo_cnt > 0) dL_base_num -= double(bz.lo_cnt) * fast_log2_pos(1.0 + (bz.lo_alpha_sum / double(bz.lo_cnt)) * d_zero);
            }
          };
          for (const auto& [y, dt] : dc0_list) {
            int32_t dt_eff = dt;
            if (dt > 0 && y == a0 && ctx.base_zero[y].cnt > 0 && w_owner != ctx.base_zero[y].doc)
              dt_eff -= int32_t(std::count(new_left_own.begin(), new_left_own.end(), ctx.base_zero[y].doc));
            add_base_word(ctx.g_base_num[y], ctx.base_zero[y], m.root_cs[y], double(dt) * Z_scale, dt_eff > 0 ? Z_scale * double(dt_eff) : 0.0);
          }
          for (uint32_t j = 0; j < len_b; ++j) {
            const uint32_t pj = seq[j];
            if (std::find(seq, seq + j, pj) != seq + j) continue;
            const double d_emp = double(uint64_t(std::count(seq + j, seq + len_b, pj)) * H);
            add_base_word(ctx.g_emp_num[pj], ctx.emp_zero[pj], m.root_trans[pj] ? uint32_t(m.occ_any(m.root_trans[pj])) : 0u, d_emp, d_emp);
          }
          return dL_base_den + dL_base_num - double(ca.emp_num_loo_sub);
        };

        // ---- Settle 2/3: row mass, edge count delta, and zero-to-nonzero edge birth ----
        auto settle_row_edge_and_zero_birth = [&]() -> double {
          double dL_row = 0.0, dL_edge = 0.0, dL_zero_birth = 0.0;
          if (emods.empty()) return 0.0;
          sort_merge(emods, [](const EdgeMod& a, const EdgeMod& b) { return a.v != b.v ? a.v < b.v : a.y < b.y; },
            [](const EdgeMod& a, const EdgeMod& b) { return a.v == b.v && a.y == b.y; },
            [&](EdgeMod& a, const EdgeMod& b) {
              a.dc = int32_t(int64_t(a.dc) + b.dc);
              a.loc_occ = uint32_t(std::min<uint64_t>(uint64_t(a.loc_occ) + b.loc_occ, UINT32_MAX));
              a.src_owner = merge_owner(a.src_owner, b.src_owner);
            },
            [](const EdgeMod& a) { return a.dc != 0; });
          sort_merge(row_locs, [](const RowLocOcc& a, const RowLocOcc& b) { return a.v < b.v; }, [](const RowLocOcc& a, const RowLocOcc& b) { return a.v == b.v; },
            [](RowLocOcc& a, const RowLocOcc& b) { a.occ = uint32_t(std::min<uint64_t>(uint64_t(a.occ) + b.occ, UINT32_MAX)); }, [](const RowLocOcc&) { return true; });
          const size_t m_n = emods.size();
          rgrps.clear();
          for (size_t i = 0; i < m_n; ) {
            const IdxT v = emods[i].v;
            const uint32_t eb = uint32_t(i);
            while (i < m_n && emods[i].v == v) ++i;
            rgrps.push_back({v, eb, uint32_t(i)});
          }
          const uint32_t ng = uint32_t(rgrps.size());
          eminfo.resize(m_n);
          if (__builtin_expect(sparse, 0)) {
            for (uint32_t j = 0; j < uint32_t(m_n); ++j) {
              const auto& em = emods[j];
              const uint32_t ev = (em.y == w || em.e_slot == UINT64_MAX || (em.e_slot & CM::kInlineSlotFlag)) ? UINT32_MAX : ctx.sparse_edges.find(em.v, em.y);
              eminfo[j] = (em.y != w && em.e_slot != UINT64_MAX && (em.e_slot & CM::kInlineSlotFlag)) ? EmInfo{IdxT(0), 0u, 1u}
                        : (ev != UINT32_MAX && ((ev >> 30) <= 1u || em.dc > 0)) ? EmInfo{m.edst(size_t(em.e_slot)), ev & 0x3FFFFFFFu, uint8_t((ev >> 30) + 2u)} : EmInfo{IdxT(0), 0u, 0u};
            }
          } else {
            for_prefetched<8u>(uint32_t(m_n),
              [&](uint32_t j) __attribute__((always_inline)) {
                const auto& em = emods[j];
                if (em.y != w && em.e_slot != UINT64_MAX && !(em.e_slot & CM::kInlineSlotFlag)) {
                  dual_rb.prefetch(size_t(em.e_slot));
                  prefetch_edge(size_t(em.e_slot));
                }
              },
              [&](uint32_t j) __attribute__((always_inline)) {
                const auto& em = emods[j];
                if (em.y == w || em.e_slot == UINT64_MAX) { eminfo[j] = {IdxT(0), 0u, 0u}; return; }
                if (em.e_slot & CM::kInlineSlotFlag) { eminfo[j] = {IdxT(0), 0u, 1u}; return; }
                const size_t ea = size_t(em.e_slot);
                const auto& wd = dual_rb.words[ea >> 6];
                const uint64_t bit = 1ULL << (ea & 63);
                if (wd.n3 & bit) eminfo[j] = {m.edst(ea), uint32_t(dual_rb.rank_n3(ea)), 2u};
                else if (wd.p2 & bit) eminfo[j] = {m.edst(ea), uint32_t(dual_rb.rank_p2(ea)), 3u};
                else if (em.dc > 0) eminfo[j] = {m.edst(ea), uint32_t(dual_rb.rank_leaf(ea)), 4u};
                else eminfo[j] = {IdxT(0), 0u, 0u};
              });
          }
          auto keep_frac = [](uint32_t loc, uint32_t occ) __attribute__((always_inline)) -> double {
            return (loc < occ) ? (double(occ - loc) / double(occ)) : 0.0;
          };
          size_t rl_ptr = 0;
          for_prefetched<8u>(ng,
            [&](uint32_t gidx) __attribute__((always_inline)) {
              const auto& gp = rgrps[gidx];
              m.prefetch_node_range(size_t(gp.v));
              if (!sparse) __builtin_prefetch(row_grad.data() + size_t(gp.v), 0, 1);
              for (uint32_t j = gp.eb; j < gp.ee; ++j) {
                const auto& ei = eminfo[j];
                if (ei.kind <= 1u) continue;
                if (ei.kind == 2u) {
                  __builtin_prefetch(n3_edge_slot.data() + ei.slot, 0, 1);
                  m.prefetch_node(size_t(ei.dst));
                }
                else if (ei.kind == 3u) {
                  __builtin_prefetch(p2_s0_ptr + ei.slot, 0, 1);
                  __builtin_prefetch(p2_s1_ptr + ei.slot, 0, 1);
                  __builtin_prefetch(&m.pair2[size_t(ei.dst) - n_states], 0, 1);
                } else {
                  __builtin_prefetch(leaf_alpha_ptr + ei.slot, 0, 1);
                  if (size_t(ei.dst) >= lbase) {
                    const size_t lp = m.leaf_pos_of(ei.dst);
                    __builtin_prefetch(ctx.block_doc.data() + (lp >> kBlockShift), 0, 1);
                    prefetch_corpus(lp);
                  }
                }
              }
            },
            [&](uint32_t gi) __attribute__((always_inline)) {
              const auto& grp = rgrps[gi];
              const IdxT v = grp.v;
              const size_t eb = grp.eb, ee = grp.ee;
              int32_t dT = 0, db[3] = {0, 0, 0};
              for (size_t j = eb; j < ee; ++j) {
                if (emods[j].y == UINT32_MAX) { dT += emods[j].dc; db[0] += emods[j].dc; continue; }
                const uint32_t co = emods[j].c_old, cn = uint32_t(std::max<int64_t>(0, int64_t(co) + emods[j].dc));
                dT += int32_t(cn) - int32_t(co);
                if (co) --db[co < 3u ? co - 1u : 2u];
                if (cn) ++db[cn < 3u ? cn - 1u : 2u];
              }
              uint32_t vlen = 0u, v_occ_raw = 0u;
              const Row ro = full_row_meta(v, &vlen, &v_occ_raw);
              if (!ro.total) return;
              Row r = ro;
              r.total = uint32_t(std::max<int64_t>(0, int64_t(r.total) + dT));
              for (int b = 0; b < 3; ++b) r.b[b] = uint32_t(std::max<int64_t>(0, int64_t(r.b[b]) + db[b]));
              if (!r.total) return;
              while (rl_ptr < row_locs.size() && row_locs[rl_ptr].v < v) ++rl_ptr;
              const double rk = keep_frac((rl_ptr < row_locs.size() && row_locs[rl_ptr].v == v) ? row_locs[rl_ptr].occ : 0u, std::max<uint32_t>(1u, v_occ_raw));
              const RowGradF arg = sparse ? (ctx.act_row_rb.test(size_t(v)) ? row_grad[ctx.act_row_rb.rank(size_t(v))] : RowGradF{}) : row_grad[size_t(v)];
              const double r1a = double(arg.R1_a), r1g = double(arg.R1_g), r2a = double(arg.R2_a), r2g = double(arg.R2_g), r11 = double(arg.R11_ag);
              const double r1T = r1a + r1g, r2T = r2a + 2.0 * r11 + r2g, G1_T = double(arg.G1_T), G1_g = double(arg.G1_g);
              const double To = (G1_T > 1e-12 && r1T > 0.0) ? (r1T / G1_T) : double(ro.total);
              const double Tn = (dT < 0) ? std::max(1.0, To * (double(std::max<int64_t>(1, int64_t(ro.total) + dT)) / double(ro.total))) : std::max(1.0, To + double(dT));
              const size_t bR0 = Discounts::rbin(uint64_t(std::max(1.0, std::floor(To + 0.5001)))), bR1 = Discounts::rbin(uint64_t(std::max(1.0, std::floor(Tn + 0.5001))));
              const D3& dv0 = fd.at(vlen + 1u, bR0);
              const double scale = To / Tn, uT = -(Tn - To) / Tn;
              double ug = 0.0;
              if (r1T * rk > 1e-15 && (dT || db[0] || db[1] || db[2])) {
                const double SDo = (G1_g > 1e-12 && r1g > 0.0) ? (r1g / G1_g) : ro.returned(dv0);
                const double dSD = dv0[0] * db[0] + dv0[1] * db[1] + dv0[2] * db[2], dSD_e = (dSD < 0.0) ? dSD * (To / double(ro.total)) : dSD;
                ug = std::max(-0.99 * scale, SDo > 0.0 ? (dSD_e / SDo) * scale : 0.0);
                dL_row += split_channel_log_loss(uT, uT + ug, r1a * rk, r2a * rk, r1g * rk, r2g * rk, r11 * rk);
                if (bR1 != bR0 && r.total > 0) {
                  const double sd0_n = r.returned(dv0), sd1_n = r.returned(fd.at(vlen + 1u, bR1)), a0_n = double(r.total) - sd0_n;
                  if (sd0_n > 1e-9 && a0_n > 1e-9) dL_row += split_channel_log_loss((sd1_n - sd0_n) / sd0_n, -(sd1_n - sd0_n) / a0_n, r1g * rk, r2g * rk, r1a * rk, r2a * rk, r11 * rk);
                }
              }
              if (use_cache && (dT || db[0] || db[1] || db[2])) {
                const float r1b_raw = sparse ? (ctx.act_row_rb.test(size_t(v)) ? ctx.row_grad_b[ctx.act_row_rb.rank(size_t(v))].v : 0.0f)
                                             : ctx.row_grad_b[size_t(v)].v;
                const double r1b = double(r1b_raw) * rk;
                if (r1b != 0.0) {
                  const double SDo_b = (G1_g > 1e-12 && r1g > 0.0) ? (r1g / G1_g) : ro.returned(dv0);
                  const double dSD_b = dv0[0] * db[0] + dv0[1] * db[1] + dv0[2] * db[2], dSD_eb = (dSD_b < 0.0) ? dSD_b * (To / double(ro.total)) : dSD_b;
                  const double ug_b = std::max(-0.99 * scale, SDo_b > 0.0 ? (dSD_eb / SDo_b) * scale : 0.0);
                  double dln_g = safe_log1p(uT + ug_b);
                  if (bR1 != bR0 && r.total > 0) {
                    const double sd0_n = r.returned(dv0), sd1_n = r.returned(fd.at(vlen + 1u, bR1));
                    if (sd0_n > 1e-9 && sd1_n > 1e-9) dln_g += std::log(sd1_n / sd0_n);
                  }
                  dL_row += -r1b * dln_g * kInvLn2;
                }
              }
              const double row_rT = (r1T * rk > 1e-15) ? std::min(1.0, r2T / r1T) : 1.0;
              for (size_t j = eb; j < ee; ++j) {
                const auto& ei = eminfo[j];
                if (!ei.kind) continue;
                const auto& em = emods[j];
                EdgeAdjointView vw{};
                auto zero_ok = [&](uint32_t zd) __attribute__((always_inline)) {
                  return zd == kShared32 || (zd != kNone32 && zd != em.src_owner && zd != w_owner);
                };
                auto push_zpos = [&](size_t pos, uint32_t zd, float alpha) __attribute__((always_inline)) {
                  if (alpha > 0.0f && !in_local_old(pos, zd, w)) vw.add_zero(1u, double(alpha));
                };
                auto set_shared = [&](double r1_raw, double r2_raw, uint32_t e_occ, double cfo, double a_old) __attribute__((always_inline)) {
                  if (const double R1 = r1_raw * keep_frac(em.loc_occ, e_occ); R1 > 1e-15)
                    vw.set_cont(R1, std::min(1.0, std::max(r2_raw / r1_raw, r1_raw / double(e_occ))), cfo, a_old, 1u);
                };
                if (ei.kind == 1u) {
                  set_shared(r1a, r2a, std::max<uint32_t>(1u, uint32_t(m.occ_any(m.node_inline_dst(size_t(v))))), To, effective_a(To, dv0));
                } else if (ei.kind == 2u) {
                  const EdgeSlot12& es = n3_edge_slot[ei.slot];
                  if (es.empty()) continue;
                  if (!es.is_zero()) {
                    const double R1_raw = double(es.r1_a()), a1 = 1.0 - dv0[0], a2 = 2.0 - dv0[1], a3 = 3.0 - dv0[2];
                    double cfo = double(em.c_old), a_old = effective_a(cfo, dv0);
                    const double r_a = double(es.r1_alpha()), a_emp = (r_a > 1e-12 && R1_raw > 1e-15) ? (R1_raw / r_a) : a_old;
                    if (a1 > 1e-4 && (a2 - a1) > 1e-4 && (a3 - a2) > 1e-4) {
                      a_old = a_emp;
                      cfo = std::min(double(em.c_old), inv_effective_a(a_old, dv0));
                    }
                    else if (a_emp > a3 + 1e-3) {
                      a_old = a_emp;
                      cfo = std::min(double(em.c_old), a_emp + dv0[2]);
                    }
                    else {
                      cfo = std::min(3.0, double(em.c_old > 1u ? em.c_old - 1u : 1u));
                      a_old = effective_a(cfo, dv0);
                    }
                    set_shared(R1_raw, double(es.r2_a()), std::max<uint32_t>(1u, uint32_t(m.node_occ(size_t(ei.dst)))), cfo, a_old);
                  } else if (em.dc > 0 && es.zero_cnt() > 0 && zero_ok(es.zero_doc())) vw.add_zero(es.zero_cnt(), double(es.zero_alpha_sum()) / double(es.zero_cnt()));
                } else if (ei.kind == 3u) {
                  const uint16_t h0 = p2_s0_ptr[ei.slot], h1 = p2_s1_ptr[ei.slot];
                  if (!h0 && !h1) continue;
                  const auto& pr = m.p2_of(ei.dst);
                  const size_t p0 = size_t(pr.p0), p1 = size_t(pr.p1);
                  const uint32_t d0 = doc_of(ctx, p0), d1 = doc_of(ctx, p1);
                  const float v0 = h0 ? unpack_bf16(h0) : 0.0f, v1 = h1 ? unpack_bf16(h1) : 0.0f;
                  if (d0 == d1) { if (em.dc > 0 && zero_ok(d0)) { push_zpos(p0, d0, v0); push_zpos(p1, d1, v1); } }
                  else {
                    const double r0 = (v0 > 0.0f && (d0 == kNone32 || !in_local_old(p0, d0, w))) ? double(v0) : 0.0;
                    const double r1 = (v1 > 0.0f && (d1 == kNone32 || !in_local_old(p1, d1, w))) ? double(v1) : 0.0;
                    if (const double R1 = r0 + r1; R1 > 1e-15) vw.set_cont(R1, std::min(1.0, (r0 * r0 + r1 * r1) / R1), 1.0, effective_a(1.0, dv0), 0u);
                  }
                } else if (em.dc > 0 && size_t(ei.dst) >= lbase && leaf_alpha_ptr[ei.slot]) {
                  const size_t lpos = m.leaf_pos_of(ei.dst);
                  const uint32_t zdoc = doc_of(ctx, lpos);
                  if (zero_ok(zdoc)) push_zpos(lpos, zdoc, unpack_bf16(leaf_alpha_ptr[ei.slot]));
                }
                if (vw.R1 > 1e-15 && vw.a_old > 1e-12) {
                  const uint32_t cn = uint32_t(std::max<int64_t>(0, int64_t(em.c_old) + em.dc));
                  double cfn = (vw.scale_down && em.dc < 0 && em.c_old > 2u && double(em.c_old) > vw.cfo + 0.5)
                    ? (vw.cfo * (double(cn) / double(em.c_old))) : std::max(0.0, vw.cfo + double(em.dc));
                  if (em.dc < 0 && cn >= 1u && em.c_old >= 2u) cfn = std::max(std::min(1.0, vw.cfo), cfn);
                  if (const double dA = effective_a(cfn, dv0) - vw.a_old; dA != 0.0) {
                    const double rTe = std::max(vw.rb, row_rT), z = ((dA / vw.a_old) * scale) / std::max(0.05, 1.0 + uT * rTe + ug * std::max(0.0, rTe - vw.rb));
                    dL_edge += hessian_log_loss(z * vw.R1, z * z * (vw.R1 * vw.rb));
                  }
                }
                if (vw.nz) {
                  const double da = double(em.dc) - disc_of(uint64_t(em.dc), dv0);
                  for (uint8_t k = 0; k < vw.nz; ++k) dL_zero_birth -= double(vw.zc[k]) * fast_log2_pos(1.0 + vw.za[k] * scale * da);
                }
              }
            });
          return dL_row + dL_edge + dL_zero_birth;
        };

        // ---- Settle 3/3: higher-order layer birth ----
        auto settle_layer_birth = [&]() -> double {
          double dL_layer_birth = carry.dL_rep_layer_birth;
          if (layer_births.empty()) return dL_layer_birth;
          std::sort(layer_births.begin(), layer_births.end(), [](const LayerBirthHit& a, const LayerBirthHit& b) {
            return a.tgt != b.tgt ? a.tgt < b.tgt : (a.len != b.len ? a.len > b.len : (a.ch_new.direct != b.ch_new.direct ? a.ch_new.direct > b.ch_new.direct : a.ch_new.keep < b.ch_new.keep));
          });
          for (size_t i = 0; i < layer_births.size(); ) {
            const uint32_t tgt = layer_births[i].tgt;
            Affine comb_old, comb_new;
            uint32_t last_l = kNone32, min_l = kNone32;
            for (; i < layer_births.size() && layer_births[i].tgt == tgt; ++i) {
              if (layer_births[i].len == last_l) continue;
              comb_old.append(layer_births[i].ch_old);
              comb_new.append(layer_births[i].ch_new);
              last_l = min_l = layer_births[i].len;
            }
            if (comb_old.direct == 0.0 && comb_new.direct == 0.0) dL_layer_birth += -fast_log2_pos(std::max(comb_new.keep, 1e-30) / std::max(comb_old.keep, 1e-30));
            else {
              const uint32_t own = doc_of(ctx, size_t(tgt)), y_t = m.corpus_at(size_t(tgt));
              const double p0 = (own != kNone32) ? est_p_old_deep(size_t(tgt), own, y_t, min_l) : std::max(m.p1[y_t], 1e-12);
              dL_layer_birth += fast_token_bits(comb_new.apply(p0)) - fast_token_bits(comb_old.apply(p0));
            }
          }
          return dL_layer_birth;
        };
        emit_left_1step();
        emit_right_dfs();
        emit_internal_B();
        emit_left_deep();
        out_gains[cid] -= settle_base_delta();
        const double dL_tot = settle_row_edge_and_zero_birth() + settle_layer_birth();
        if (std::isfinite(dL_tot)) out_gains[cid] -= dL_tot;
        if constexpr (Ext) {
          if (use_cls) {
            auto settle_cls_level = [&](std::vector<ClsCellMod>& mods, const auto& bot_tbl, const ZeroBuf<ClsCellSlot>& cbuf,
                                        const SparseClsCellMap& smap, const ClsGrpGrad* ggrad, uint32_t G, uint32_t g_w, double disc_d,
                                        double loc_gZ, double loc_gU, double loc_hZZ, double loc_hUU, double loc_hZU) -> double {
              if (mods.empty()) return 0.0;
              sort_merge(mods, [](const ClsCellMod& a, const ClsCellMod& b) { return a.g != b.g ? a.g < b.g : a.y < b.y; },
                [](const ClsCellMod& a, const ClsCellMod& b) { return a.g == b.g && a.y == b.y; },
                [](ClsCellMod& a, ClsCellMod& b) { a.dc += b.dc; a.loc_hits += b.loc_hits; },
                [](const ClsCellMod& a) { return a.dc != 0; });
              int32_t dZ[256]{}, dU[256]{};
              uint8_t touched[256]{};
              uint32_t tlist[256], nt_g = 0u;
              double dL = 0.0;
              for (const auto& cm : mods) {
                const uint32_t g = cm.g, y = cm.y, key = g * m.V + y;
                const uint32_t c_old = bot_tbl[key], c_new = uint32_t(std::max<int64_t>(0, int64_t(c_old) + cm.dc));
                const int32_t dz = int32_t(c_new) - int32_t(c_old), du = int32_t(c_new > 0u) - int32_t(c_old > 0u);
                if (dz || du) {
                  if (!touched[g]) { touched[g] = 1u; tlist[nt_g++] = g; }
                  dZ[g] += dz;
                  dU[g] += du;
                }
                if (y == w || c_old == 0u) continue;
                const uint32_t sl_idx = sparse ? smap.find(key) : key;
                if (sl_idx == UINT32_MAX) continue;
                const auto& sl = cbuf[size_t(sl_idx)];
                if (sl.R1 > 0.0f) {
                  const double kf = (cm.loc_hits > 0u) ? (cm.loc_hits < sl.hits ? (double(sl.hits - cm.loc_hits) / double(sl.hits)) : 0.0) : 1.0;
                  if (kf > 0.0) {
                    const double ao = std::max(double(c_old) - disc_d, 0.0), an = std::max(double(c_new) - disc_d, 0.0);
                    if (ao > 1e-12) {
                      const double z = (an - ao) / ao;
                      dL += hessian_log_loss(z * double(sl.R1) * kf, z * z * double(sl.R2) * kf);
                    }
                  }
                }
              }
              for (uint32_t i = 0; i < nt_g; ++i) {
                const uint32_t g = tlist[i];
                if (g >= G || (!dZ[g] && !dU[g])) continue;
                double gz = ggrad[g].gZ, gu = ggrad[g].gU, hzz = ggrad[g].hZZ, huu = ggrad[g].hUU, hzu = ggrad[g].hZU;
                if (g == g_w) {
                  gz -= loc_gZ;
                  gu -= loc_gU;
                  hzz = std::max(0.0, hzz - loc_hZZ);
                  huu = std::max(0.0, huu - loc_hUU);
                  hzu -= loc_hZU;
                }
                const double dz = double(dZ[g]), du = double(dU[g]);
                const double M1 = dz * gz + du * gu, M2 = std::max(0.0, dz * dz * hzz + 2.0 * dz * du * hzu + du * du * huu);
                dL += hessian_log_loss(M1, M2);
              }
              return dL;
            };
            const auto& cca = ctx.cl.cls_caux[cid];
            double dL_cls = settle_cls_level(cls_mods_c, m.classes.bottom_c, ctx.cl.cls_cell_c, ctx.cl.sparse_cls_c, ctx.cl.cls_grp_c.data(), cs_.cls_Gc, cls_gc(w), cs_.ccfg.reg[0].d,
                                             double(cca.loc_gZ_c), double(cca.loc_gU_c), double(cca.loc_hZZ_c), double(cca.loc_hUU_c), double(cca.loc_hZU_c));
            if (cs_.cls_has_fine)
              dL_cls += settle_cls_level(cls_mods_f, m.classes.bottom_f, ctx.cl.cls_cell_f, ctx.cl.sparse_cls_f, ctx.cl.cls_grp_f.data(), cs_.cls_Gf, cls_gf(w), cs_.ccfg.reg[3].d,
                                         double(cca.loc_gZ_f), double(cca.loc_gU_f), double(cca.loc_hZZ_f), double(cca.loc_hUU_f), double(cca.loc_hZU_f));
            if (std::isfinite(dL_cls)) out_gains[cid] -= dL_cls;
          }
        }
        if (emods.capacity() > 32768) { free_vec(emods); emods.reserve(1024); }
      }
    });
  }

  // ---- [6.9] Cache/Joint Corpus Scan, Engine Entrypoints, Batch & Order-1 Cache Perturbation ----
  template <bool LOO>
  void scan_corpus_cache(LooCtx& ctx, std::vector<WorkerOut>& workers, BridgeBank& bank, bool use_cached_rep, const doc_cache::Cfg& cfg) const {
    if constexpr (!Ext) {
      return;
    } else {
      constexpr uint32_t kH = kCacheHorizon;
      const bool sparse = ctx.sparse_mode;
      auto& splits = ctx.splits;
      auto& dual_rb = ctx.dual_rb;
      auto& row_grad = ctx.row_grad;
      auto& row_grad_b = ctx.row_grad_b;
      auto& n3_edge_slot = ctx.n3_edge_slot;
      auto& row_locks = ctx.row_locks;
      auto& edge_locks = ctx.edge_locks;
      const int nt = ctx.nt;
      const uint64_t* act_v2_bp = sparse ? ctx.act_v2_bits.data() : nullptr;
      const uint64_t* act_base_bp = sparse ? ctx.act_base_bits.data() : nullptr;
      const uint64_t* act_emp_bp = sparse ? ctx.act_emp_bits.data() : nullptr;
      uint16_t* const leaf_alpha_ptr = ctx.leaf_edge_alpha.data(), *const p2_s0_ptr = ctx.p2_slot0.data(), *const p2_s1_ptr = ctx.p2_slot1.data();
      const size_t n_docs_active = ctx.doc_order.size(), doc_heavy_cut = std::min(n_docs_active, size_t(nt) * 8);
      std::atomic<size_t> next_dh{0}, next_dl{doc_heavy_cut};
      const double base_uniform = kUnigramEps / double(m.V), inv_V = 1.0 / double(m.V);
      const bool direct_v = (m.V <= doc_cache::kDirectVMax);
      parallel_for(size_t(nt), nt, [&](size_t, size_t, int tid_i) {
        auto& wk = workers[size_t(tid_i)];
        wk.init(ctx.n_cands, m.V, (use_cls && cs_.cls_has_fine) ? cs_.cls_Gf : 0u);
        ExclTable ex;
        FastTransCache<IdxT> ftc;
        const FastStats<LOO> stats{m, LOO ? &ex : nullptr, n_states, active_vocab_cnt};
        BridgeMemo memo;
        memo.bank = bank.sets.empty() ? nullptr : &bank;
        CurStepCache cur_cache;
        CaptureBuf cap;
        ClassFold cfold{};
        DocClsCache dcc{};
        FastWriteCache<ClsCellSlot, false, 4096, 256, uint32_t> cls_wc_c{}, cls_wc_f{};
        std::vector<uint8_t> node_act;
        if (sparse && LOO) node_act.reserve(2048);
        doc_cache::State cache;
        cache.init(m.V);
        doc_cache::QueryPath orig_path;
        FlatMap<uint32_t, 64> union_scratch;
        std::vector<uint32_t> doc_buf, act_head(direct_v ? m.V : 0u, 0u), act_used, uni_lpos(direct_v ? m.V : 0u, 0u);
        FlatMap<uint32_t, 1024> act_head_fb, uni_lpos_fb;
        struct ActiveEnt { uint32_t dci, mult, next; };
        std::vector<ActiveEnt> active_pool;
        active_pool.reserve(512);
        auto act_get = [&](uint32_t tok) __attribute__((always_inline)) -> uint32_t {
          return direct_v ? act_head[tok] : act_head_fb.get(tok);
        };
        auto act_push = [&](uint32_t tok, uint32_t dci, uint32_t mult) __attribute__((always_inline)) {
          if (direct_v) {
            uint32_t& hd = act_head[tok];
            if (!hd) act_used.push_back(tok);
            active_pool.push_back({dci, mult, hd});
            hd = uint32_t(active_pool.size());
          } else {
            uint32_t& hd = act_head_fb.upsert(tok);
            active_pool.push_back({dci, mult, hd});
            hd = uint32_t(active_pool.size());
          }
        };
        auto lpos_get = [&](uint32_t tok) __attribute__((always_inline)) -> uint32_t {
          if (direct_v) return uni_lpos[tok];
          const uint32_t v = uni_lpos_fb.get(tok);
          return v ? (v - 1u) : 0u;
        };
        auto lpos_set = [&](uint32_t tok, uint32_t pos) __attribute__((always_inline)) {
          if (direct_v) uni_lpos[tok] = pos;
          else uni_lpos_fb.upsert(tok) = pos + 1u;
        };
        struct CacheRgWin {
          uint32_t pos, cid, w, rw_vi, rlast_vi, dci, multi_off;
          StateRef c0_ref;
          uint16_t sh;
          uint8_t c0_zero, alive, t;
        };
        std::vector<CacheRgWin> active_wins, next_wins;
        std::vector<Cursor> rg_mc_cur, rg_mc_nxt;
        active_wins.reserve(64);
        next_wins.reserve(64);
        rg_mc_cur.reserve(64);
        rg_mc_nxt.reserve(64);
        struct CacheDocCand {
          uint32_t cid, hits;
          double r1, r2, gain, cut_g, cut_u;
          int32_t cut_delta;
          bool doc0_hit;
          ClsDocLoc cl{};
        };
        FlatMap<uint32_t, 1024> doc_cid_map;
        std::vector<CacheDocCand> doc_cands;
        doc_cands.reserve(256);
        StepOutT<kH> step_out;
        FastWriteCache<RowGradF, false, 4096, 256, IdxT> row1_cache;
        FastWriteCache<RowGradF, false, 8192, 256, IdxT> row2_cache;
        FastWriteCache<FloatAdd, false, 8192, 256, IdxT> row_b_cache;
        const bool use_raw_n3_cache = !sparse && (E_out < UINT32_MAX);
        FastWriteCache<EdgeSlot12, true, 8192, 256, uint32_t> n3_raw_cache(use_raw_n3_cache);
        FastWriteCache<EdgeSlot12, false, 8192, 256, size_t> n3_edge_cache(sparse || !use_raw_n3_cache);
        struct SlotCacheEnt {
          IdxT v = 0;
          uint32_t w = UINT32_MAX;
          uint64_t es = UINT64_MAX;
        };
        std::vector<SlotCacheEnt> es_cache(sparse ? 0 : 4096);
        auto es_slot_ref = [&](IdxT v, uint32_t tok) __attribute__((always_inline)) -> SlotCacheEnt& {
          return es_cache[((uint64_t(v) * 2654435761ULL) ^ (uint64_t(tok) * 2246822519ULL)) & 4095u];
        };
        auto add_n3_slot = [&](uint64_t es, const EdgeSlot12& delta) __attribute__((always_inline)) {
          if (__builtin_expect(use_raw_n3_cache, 1)) n3_raw_cache.add(uint32_t(es), delta, dual_rb, n3_edge_slot, edge_locks);
          else n3_edge_cache.add(dual_rb.rank_n3(size_t(es)), delta, n3_edge_slot, edge_locks);
        };
        struct EmitPend {
          IdxT v;
          uint32_t tok, tok_u;
          size_t cur_pos;
          uint64_t es;
          IdxT dst;
          EdgeSlot12 delta;
          uint16_t h;
        };
        struct PendBuf {
          EmitPend d[256];
          uint32_t n = 0u;
        };
        PendBuf n3_buf, p2_buf, leaf_buf;
        auto drain_emit = [&](auto kind_tag, PendBuf& pb) {
          if (!pb.n) return;
          constexpr int kKind = decltype(kind_tag)::value;
          constexpr uint32_t PF = 12u;
          EmitPend* buf = pb.d;
          uint32_t& cnt = pb.n;
          uint16_t need[256], h_a[256];
          uint64_t es_a[256], eb_arr[256], ee_arr[256];
          IdxT dst_a[256];
          size_t pos_a[256];
          uint32_t bm_arr[256], ids[256], n_need = 0u, valid = 0u;
          uint8_t sides[256];
          auto on_valid = [&](uint32_t bi, uint64_t es, IdxT dst, bool from_res) __attribute__((always_inline)) {
            if constexpr (kKind == 0) {
              es_slot_ref(buf[bi].v, buf[bi].tok) = {buf[bi].v, buf[bi].tok, es};
              add_n3_slot(es, buf[bi].delta);
            }
            else {
              es_a[valid] = es;
              h_a[valid] = buf[bi].h;
              if constexpr (kKind == 1) { dst_a[valid] = from_res ? dst : buf[bi].dst; pos_a[valid] = buf[bi].cur_pos; } ++valid;
            }
          };
          for (uint32_t i = 0u; i < cnt; ++i) {
            if (kKind == 0 || buf[i].es == UINT64_MAX) need[n_need++] = uint16_t(i);
            else if (!(buf[i].es & CM::kInlineSlotFlag)) on_valid(i, buf[i].es, IdxT(0), false);
          }
          if (n_need) {
            for_prefetched<PF>(n_need,
              [&](uint32_t j) __attribute__((always_inline)) {
                const auto& p = buf[need[j]];
                if (p.tok_u < m.V) {
                  __builtin_prefetch(m.ea.r1_meta.data() + p.tok_u, 0, 1);
                  if (m.ea.has_bkt) __builtin_prefetch(m.ea.root_bkt_meta.data() + p.tok_u, 0, 1);
                  return;
                }
                const size_t vi = size_t(p.v);
                m.prefetch_node_range(vi);
                if (m.ea.has_bkt && !m.ea.bkt_map.empty()) __builtin_prefetch(m.ea.bkt_map.data() + ((uint32_t(vi) * 2654435761u) >> m.ea.bkt_rshift), 0, 1);
              },
              [&](uint32_t j) __attribute__((always_inline)) {
                const auto& p = buf[need[j]];
                const bool use_r1 = (p.tok_u < m.V && m.ea.r1_meta[p.tok_u].len > 0u);
                uint64_t eb = 0, ee = 0;
                if (use_r1) {
                  eb = uint64_t(m.ea.r1_meta[p.tok_u].eoff);
                  ee = eb + uint64_t(m.ea.r1_meta[p.tok_u].len);
                }
                else m.node_edge_range(size_t(p.v), eb, ee);
                eb_arr[j] = eb;
                ee_arr[j] = ee;
                bm_arr[j] = (m.ea.has_bkt && (ee - eb) >= CM::EdgeAccel::kBktMinDeg) ? ((p.tok_u < m.V) ? m.ea.root_bkt_meta[p.tok_u] : m.lookup_bkt_meta(p.v)) : 0u;
              });
            batch_bkt_edge_search<PF>(n_need, eb_arr, ee_arr, bm_arr, m.ea.has_bkt,
              [&](uint32_t j) { return buf[need[j]].tok; }, [](uint32_t) { return false; },
              [&](uint32_t j, uint64_t es, IdxT dst) { if (es != UINT64_MAX && !(es & CM::kInlineSlotFlag)) on_valid(need[j], es, dst, true); });
          }
          if constexpr (kKind != 0) {
            for_prefetched<PF>(valid,
              [&](uint32_t i) __attribute__((always_inline)) {
                dual_rb.prefetch(size_t(es_a[i]));
                if constexpr (kKind == 1) __builtin_prefetch(&m.pair2[size_t(dst_a[i]) - n_states], 0, 1);
              },
              [&](uint32_t i) __attribute__((always_inline)) {
                if constexpr (kKind == 1) {
                  ids[i] = uint32_t(dual_rb.rank_p2(size_t(es_a[i])));
                  sides[i] = uint8_t(pos_a[i] != size_t(m.p2_of(dst_a[i]).p0));
                }
                else ids[i] = uint32_t(dual_rb.rank_leaf(size_t(es_a[i])));
              });
            auto sptr = [&](uint32_t i) __attribute__((always_inline)) -> uint16_t* {
              return (kKind == 1 ? (sides[i] ? p2_s1_ptr : p2_s0_ptr) : leaf_alpha_ptr) + ids[i];
            };
            for_prefetched<PF>(valid, [&](uint32_t i) __attribute__((always_inline)) { __builtin_prefetch(sptr(i), 1, 0); },
                                      [&](uint32_t i) __attribute__((always_inline)) { *sptr(i) = h_a[i]; });
          }
          cnt = 0u;
        };
        auto push_pend = [&](auto tag, PendBuf& pb, const EmitPend& it) __attribute__((always_inline)) {
          pb.d[pb.n++] = it;
          if (pb.n == 256u) drain_emit(tag, pb);
        };
        auto lookup_hot1 = [&](uint32_t prev_w_tok, uint32_t tok_w, uint64_t& es, IdxT* out_dst) __attribute__((always_inline)) -> bool {
          if (prev_w_tok >= m.V || !m.ea.active) return true;
          const uint16_t rid = m.ea.root_row_id[prev_w_tok], rw = m.ea.tok_rank[tok_w];
          if (rid >= m.ea.tab_rows || rw >= m.ea.tab_cols) return true;
          const uint64_t pk = m.ea.hot1_tab[(size_t(rid) << m.ea.tab_shift) + rw];
          if (!pk) return false;
          es = m.unpack_ht_slot(pk);
          if (out_dst) *out_dst = m.unpack_ht_dst(pk);
          return true;
        };
        auto emit_hot_cache = [&](const HotFrame& f, uint32_t fi, double p_in, double invP_eff, double s_b, size_t cur_pos, uint32_t d, uint32_t tok_w, uint32_t prev_w_tok) {
          double s_R = 1.0, s_g = p_in, s_b_eff = s_b;
          if (use_cls) {
            const auto& cf = cap.cls_frames[fi];
            if (cf.active && f.g < 1.0 - 1e-15) {
              const double dg = f.g + (1.0 - f.g) * cf.E_tau;
              s_R = (cf.E_tau * cf.omega) / dg;
              s_g = (cf.E_tau / (dg * dg)) * (p_in - cf.Q_cls - (1.0 - cf.E_tau) * cf.omega * f.a);
              s_b_eff = s_b * (cf.E_tau / dg);
            }
          }
          if (!sparse || (f.has_slot & 1u)) {
            const IdxT rid = sparse ? static_cast<IdxT>(ctx.act_row_rb.rank(size_t(f.v))) : f.v;
            if (s_b_eff != 0.0) row_b_cache.add(rid, FloatAdd{float(s_b_eff)}, row_grad_b, row_locks);
            if (invP_eff > 0.0) {
              const double w_p = f.keep_before * invP_eff, invT = fast_inv_u32(f.tot), ra = w_p * s_R * f.a, row_g = w_p * s_g * f.g;
              RowGradF row_gd{float(ra), float(row_g), float(ra * ra), float(row_g * row_g), float(ra * row_g), float((ra + row_g) * invT),
                              f.sd > 0.0 ? float(__builtin_expect(f.g < 1.0, 1) ? (w_p * s_g * invT) : (row_g / f.sd)) : 0.0f};
              if (f.k == 1u) row1_cache.add(rid, row_gd, row_grad, row_locks);
              else row2_cache.add(rid, row_gd, row_grad, row_locks);
            }
          }
          if (invP_eff <= 0.0 || f.is_inl || (sparse && !(f.has_slot & 2u))) return;
          constexpr double kFMax = double(std::numeric_limits<float>::max());
          const double w_p = f.keep_before * invP_eff, invT = fast_inv_u32(f.tot), ra = w_p * s_R * f.a, alpha_d = w_p * s_R * invT;
          const float alpha_f = float(alpha_d < kFMax ? alpha_d : kFMax);
          if (sparse) {
            const uint32_t ev = ctx.sparse_edges.find(f.v, tok_w);
            if (ev == UINT32_MAX) return;
            const uint32_t ek = ev >> 30, sl = ev & 0x3FFFFFFFu;
            if (ek == 0u && f.dst_kind == 0u) {
              if (f.c == 0u && alpha_f < 2.0f) return;
              const EdgeSlot12 delta = f.c > 0u ? EdgeSlot12::make_shared(float(ra), float(ra * ra), alpha_f) : EdgeSlot12::make_zero(d, 1u, alpha_f);
              n3_edge_cache.add(size_t(sl), delta, n3_edge_slot, edge_locks);
            } else if (ek == 1u && f.dst_kind == 1u) {
              if (const uint16_t h = f.c > 0u ? pack_bf16(float(ra)) : (f.same_doc_p2 ? pack_bf16(alpha_f) : 0u))
                (cur_pos != size_t(m.p2_of(ctx.p2_dst_sparse[sl]).p0) ? p2_s1_ptr : p2_s0_ptr)[sl] = h;
            } else if (ek == 2u && f.dst_kind == 2u && f.c == 0u) {
              if (const uint16_t h = pack_bf16(alpha_f)) leaf_alpha_ptr[sl] = h;
            }
            return;
          }
          const uint32_t tu = (f.k == 1u && prev_w_tok < m.V) ? prev_w_tok : UINT32_MAX;
          uint64_t es = f.has_slot ? f.e_slot : UINT64_MAX;
          IdxT dst = f.has_slot ? f.dst : IdxT(0);
          if (f.dst_kind == 0u) {
            if (f.c == 0u && alpha_f < 2.0f) return;
            const EdgeSlot12 delta = (f.c > 0u) ? EdgeSlot12::make_shared(float(ra), float(ra * ra), alpha_f)
                                                : EdgeSlot12::make_zero(d, 1u, alpha_f);
            if (!f.has_slot) {
              if (f.k == 1u && !lookup_hot1(prev_w_tok, tok_w, es, nullptr)) return;
              if (es == UINT64_MAX) {
                const auto& ce = es_slot_ref(f.v, tok_w);
                if (ce.v == f.v && ce.w == tok_w) es = ce.es;
                else {
                  push_pend(std::integral_constant<int, 0>{}, n3_buf, {f.v, tok_w, tu, 0, UINT64_MAX, IdxT(0), delta, 0u});
                  return;
                }
              }
            }
            if (es != UINT64_MAX && !(es & CM::kInlineSlotFlag)) add_n3_slot(es, delta);
          } else {
            const uint16_t h = (f.dst_kind == 1u) ? ((f.c > 0u) ? pack_bf16(float(ra)) : (f.same_doc_p2 ? pack_bf16(alpha_f) : 0u))
                                                  : ((f.c == 0u) ? pack_bf16(alpha_f) : 0u);
            if (!h || (es == UINT64_MAX && f.k == 1u && !lookup_hot1(prev_w_tok, tok_w, es, f.dst_kind == 1u ? &dst : nullptr))) return;
            if (f.dst_kind == 1u) push_pend(std::integral_constant<int, 1>{}, p2_buf, {f.v, tok_w, tu, cur_pos, es, dst, {}, h});
            else push_pend(std::integral_constant<int, 2>{}, leaf_buf, {f.v, tok_w, tu, 0, es, IdxT(0), {}, h});
          }
        };
        auto record_zero = [&](std::vector<BaseZeroAcc>& vec, uint32_t w, uint32_t d, double alpha) {
          auto& lk = ctx.caux_locks[w & 2047u];
          lk.lock();
          auto& bz = vec[w];
          bz.doc = (bz.doc == kNone32 || bz.doc == d) ? d : kShared32;
          if (alpha >= 1.0) { bz.cnt += 1; bz.alpha_sum += alpha; }
          else { bz.lo_cnt += 1; bz.lo_alpha_sum += alpha; }
          lk.unlock();
        };
        auto live_ref_vi = [&](const StateRef& dst, uint32_t* out_vi) __attribute__((always_inline)) -> StateRef {
          if constexpr (!LOO) { if (out_vi) *out_vi = UINT32_MAX; return dst; }
          else {
            if (!dst || dst.kind != StateRef::Node3) return dst ? stats.live_ref(dst) : StateRef{};
            const uint32_t dvi = ex.find_vi(dst.a);
            if (out_vi) *out_vi = dvi;
            return (dvi == UINT32_MAX || !ex.nodes[dvi].dead) ? dst : StateRef{};
          }
        };
        auto ref_of_cursor = [](const Cursor& c) __attribute__((always_inline)) -> StateRef {
          return !c.l ? StateRef{} : (c.in_leaf ? StateRef::make_leaf(c.leaf_pos) : (c.in_p2 ? StateRef::make_p2(c.p2_a, c.p2_b) : StateRef::make_node3(c.v3)));
        };
        auto append_wdeg = [&](Affine& ch, uint32_t ord, uint32_t wdeg, bool wz) __attribute__((always_inline)) {
          const double d0 = m.discounts.at(ord, Discounts::rbin(wdeg))[0];
          ch.append(wz ? (1.0 - d0) * fast_inv_u32(wdeg) : 0.0, d0);
        };
        auto try_t0_merge = [&](Affine& ch, uint32_t cid, uint32_t ev_pos, const uint32_t* doc_cur, const ClassFold* cfp, const StepOutT<kH>& so, uint32_t sh, bool has_nxt, uint32_t w) {
          const StateRef fb = splits.full_B_dst[cid];
          if (fb.kind != StateRef::Node3 || !fb.a) return;
          const ExclNode* nd_b = nullptr;
          if (!stats.alive(fb.a, &nd_b)) return;
          const uint32_t dep = sh + 1u;
          const auto ci_b = stats.node_cont_n3(fb.a, dep, nd_b);
          if (!ci_b.row.total) return;
          ch = (sh == 1u) ? so.upper_at(1).upper : so.upper2_at(1);
          const uint32_t c_bz = has_nxt ? stats.edge_ftc(ftc, fb, dep, w).count : 0u;
          Row rm = ci_b.row;
          rm.total += so.f1_row.total;
          const auto& t0m = splits.t0_merge[cid];
          for (int b = 0; b < 3; ++b) rm.b[b] = uint32_t(std::max<int64_t>(0, int64_t(rm.b[b]) + int64_t(so.f1_row.b[b]) + int64_t(t0m.db[b])));
          Affine lay = rm.layer(c_bz + so.f1_c, m.discounts.at(dep + 1u, Discounts::rbin(rm.total)));
          if (use_cls && ev_pos >= 1u && doc_cur && !m.node_is_inline(size_t(fb.a)) && lay.keep < 1.0 - 1e-15) {
            uint32_t xp = doc_cur[ev_pos - 1u];
            if (xp == splits.hot[cid].w) xp = splits.hot[cid].a_last;
            lay = apply_cls_mod(lay, query_cls_layer_add<LOO>(fb.a, dep, xp, UINT32_MAX, w, c_bz > 0u, (so.f1_c > 0u && !c_bz) ? 1u : 0u, cfp));
          }
          ch.append(lay.direct, lay.keep);
        };
        auto mod_bridge_cls = [&](Affine bl, const StateRef& bnd, uint32_t m_dep, uint32_t x_pre, uint32_t p1_tok, uint32_t z, bool live_y, bool add_vote, const ClassFold* cfp) __attribute__((always_inline)) -> Affine {
          if (use_cls && bnd.kind == StateRef::Node3 && !m.node_is_inline(size_t(bnd.a)) && uint32_t(m.flat_len(size_t(bnd.a))) == m_dep && bl.keep < 1.0 - 1e-15)
            return apply_cls_mod(bl, query_cls_layer_add<LOO>(bnd.a, m_dep, x_pre, p1_tok, z, live_y, add_vote ? 1u : 0u, cfp));
          return bl;
        };
        std::vector<DocWalkBuf> walk_bufs;
        if (LOO && !use_cached_rep) walk_bufs.resize(12);
        auto prep_walk = [&](DocWalkBuf& wb, uint32_t dd) {
          wb.beg = m.doc_starts[dd] + 1;
          wb.end = m.doc_starts[dd + 1];
          m.doc_view(wb.beg, wb.end, wb.doc);
        };
        auto process_doc = [&](uint32_t d, DocWalkBuf* pre_walk = nullptr) {
          const size_t beg = m.doc_starts[d] + 1, end = m.doc_starts[d + 1];
          const uint32_t L = uint32_t(end - beg);
          const uint32_t* doc = pre_walk ? pre_walk->doc.data() : m.doc_view(beg, end, doc_buf);
          if constexpr (LOO) {
            if (use_cached_rep) build_perturb_excl_from_rep<true>(m.cached_rep, m.cached_has_p2, doc, L, beg, end, ex);
            else if (pre_walk) finish_perturb_excl_from_walk<true>(*pre_walk, ex);
            else {
              prep_walk(walk_bufs[0], d);
              walk_docs_batch(&walk_bufs[0], 1);
              finish_perturb_excl_from_walk<true>(walk_bufs[0], ex);
            }
            if (use_cls) { cfold.reset(m, ex, doc, L, UINT32_MAX); dcc.next_doc(); }
            if (sparse) {
              node_act.resize(ex.nodes.size());
              for (size_t vi = 0; vi < ex.nodes.size(); ++vi) {
                const size_t k = size_t(ex.node_keys[vi]);
                node_act[vi] = uint8_t((act_v2_bp[k >> 5] >> ((k & 31) << 1)) & 3ULL);
              }
            }
          }
          const ClassFold* cfold_ptr = (LOO && use_cls) ? &cfold : nullptr;
          const FoldTotals totals = stats.totals();
          const uint64_t Z0 = totals.continuations, Nraw = totals.tokens;
          const double invZ0 = Z0 > 0 ? 1.0 / double(Z0) : 0.0, invZ_emp = 1.0 / (double(Nraw) + kUnigramEps * double(m.V));
          memo.doc = d;
          cache.reset();
          if (direct_v) { for (uint32_t tok : act_used) act_head[tok] = 0u; act_used.clear(); }
          else { act_head_fb.clear(); uni_lpos_fb.clear(); }
          active_pool.clear();
          active_wins.clear();
          next_wins.clear();
          rg_mc_cur.clear();
          rg_mc_nxt.clear();
          doc_cid_map.clear();
          doc_cands.clear();
          double doc_r1 = 0.0, doc_r2 = 0.0, doc_G_Nraw = 0.0, doc0_gnum = 0.0, before_g = 0.0, before_u = 0.0;
          const uint32_t doc0_word = doc[0];
          typename CM::LooWalkState ws;
          uint32_t prev_w = m.V, prev_head = 0u;
          Cursor st_nonloo{};
          uint32_t head_cur = (L > 0) ? splits.head[doc[0]] : 0u, head_nxt = (L > 1) ? splits.head[doc[1]] : 0u;
          if (head_cur) __builtin_prefetch(splits.hot.data() + (head_cur - 1u), 0, 1);
          if (head_nxt) __builtin_prefetch(splits.hot.data() + (head_nxt - 1u), 0, 1);
          auto close_interval = [&](CacheDocCand& ds, uint32_t h_cnt) __attribute__((always_inline)) {
            if (!h_cnt) return;
            ds.gain += double(ds.cut_delta) * (before_u - ds.cut_u)
                     - double(splits.shift(ds.cid)) * double(h_cnt) * (before_g - ds.cut_g);
          };
          for (uint32_t i = 0u; i < L; ++i) {
            const uint32_t w = doc[i], head_w = head_cur;
            head_cur = head_nxt;
            head_nxt = (i + 2u < L) ? splits.head[doc[i + 2u]] : 0u;
            if (head_nxt) __builtin_prefetch(splits.hot.data() + (head_nxt - 1u), 0, 1);
            if (!sparse && i + 1u < L && w < m.V && doc[i + 1u] < m.V) m.ea_prefetch_r1(w, doc[i + 1u]);
            Cursor ct_before{};
            if constexpr (LOO) {
              const bool has_lf = ws.prev_leaf_live && ws.prev_l_leaf > ws.l_rep;
              ct_before = {ws.v_vi != UINT32_MAX ? ex.node_keys[ws.v_vi] : IdxT(0), ws.l_rep, ws.l_rep, has_lf ? ws.prev_l_leaf : ws.l_rep, false, has_lf, 0, 0, has_lf ? ws.prev_par_pos : 0};
            } else {
              ct_before = st_nonloo;
            }
            const bool need_trace = !active_wins.empty();
            uint32_t max_t = 0u;
            bool need_up2 = false;
            if (need_trace) {
              for (const auto& ev : active_wins) {
                if (ev.t > max_t) max_t = ev.t;
                if (ev.sh == 2u) need_up2 = true;
              }
            }
            double base_p = 0.0;
            uint32_t c_emp0 = 0u;
            CurStepCache* ccp = (LOO && head_w) ? &cur_cache : nullptr;
            ClsBottomEval cls_bev{};
            Prediction pred{};
            if constexpr (LOO) {
              if (sparse) {
                pred = need_trace
                  ? score_step_fast_loo<true, 1, kH>(
                        stats, ex, ws, i, w, prev_w, totals, &step_out, max_t, need_up2, ccp, cap,
                        base_p, c_emp0, node_act.data(), ex.doc_u_raw.data(), doc, cfold_ptr,
                        use_cls ? &dcc : nullptr, use_cls ? &cls_bev : nullptr)
                  : score_step_fast_loo<false, 1, kH>(
                        stats, ex, ws, i, w, prev_w, totals, nullptr, 0u, false, ccp, cap,
                        base_p, c_emp0, node_act.data(), ex.doc_u_raw.data(), doc, cfold_ptr,
                        use_cls ? &dcc : nullptr, use_cls ? &cls_bev : nullptr);
              } else {
                pred = need_trace
                  ? score_step_fast_loo<true, 0, kH>(
                        stats, ex, ws, i, w, prev_w, totals, &step_out, max_t, need_up2, ccp, cap,
                        base_p, c_emp0, nullptr, nullptr, doc, cfold_ptr,
                        use_cls ? &dcc : nullptr, use_cls ? &cls_bev : nullptr)
                  : score_step_fast_loo<false, 0, kH>(
                        stats, ex, ws, i, w, prev_w, totals, nullptr, 0u, false, ccp, cap,
                        base_p, c_emp0, nullptr, nullptr, doc, cfold_ptr,
                        use_cls ? &dcc : nullptr, use_cls ? &cls_bev : nullptr);
              }
            } else {
              if (sparse) {
                pred = need_trace
                  ? score_step_cache_nonloo<true, kH, true>(stats, st_nonloo, i, w, totals, &step_out, max_t, need_up2, cap, base_p, c_emp0, act_v2_bp, doc, use_cls ? &cls_bev : nullptr)
                  : score_step_cache_nonloo<false, kH, true>(stats, st_nonloo, i, w, totals, nullptr, 0u, false, cap, base_p, c_emp0, act_v2_bp, doc, use_cls ? &cls_bev : nullptr);
              } else {
                pred = need_trace
                  ? score_step_cache_nonloo<true, kH, false>(stats, st_nonloo, i, w, totals, &step_out, max_t, need_up2, cap, base_p, c_emp0, nullptr, doc, use_cls ? &cls_bev : nullptr)
                  : score_step_cache_nonloo<false, kH, false>(stats, st_nonloo, i, w, totals, nullptr, 0u, false, cap, base_p, c_emp0, nullptr, doc, use_cls ? &cls_bev : nullptr);
              }
            }
            const bool has_next = (i + 1u < L);
            const uint32_t l_after = LOO ? ((ws.prev_leaf_live && ws.prev_l_leaf > ws.l_rep) ? ws.prev_l_leaf : ws.l_rep) : st_nonloo.l;
            doc_cache::QueryOut qout{};
            if (i == 0u) {
              orig_path.clear();
              qout.P = pred.p;
              qout.p_uni = pred.p;
              qout.K_eff = 1.0;
              qout.k_0 = 1.0;
              qout.p_clamped = std::max(pred.p, kProbFloor);
            } else {
              qout = cache.query_only(doc, i, w, pred.p, pred.backoff, doc_cache::kMaxTrieDepth, cfg, orig_path);
            }
            const double bits_00 = fast_token_bits(qout.P);
            const double through_g = before_g + qout.g_i, through_u = before_u + qout.u_i;
            double pos_rho0 = 0.0;
            if (i == 0u) {
              if (const double q = pred.p; q > 1e-300 && q < 1.0) {
                doc_G_Nraw = invZ_emp * kInvLn2;
                const double alpha_emp = invZ_emp / q;
                if (c_emp0 > 0u) {
                  if constexpr (LOO) doc0_gnum = -alpha_emp * kInvLn2;
                  if (!sparse || ((act_emp_bp[w >> 6] >> (w & 63)) & 1ULL)) {
                    const double rho = double(c_emp0) * alpha_emp;
                    wk.g_emp_num[w].R1 += rho;
                    wk.g_emp_num[w].R2 += rho * rho;
                  }
                } else if (!sparse || ((act_emp_bp[w >> 6] >> (w & 63)) & 1ULL)) record_zero(ctx.emp_zero, w, d, alpha_emp);
              }
            } else if (qout.P > 1e-300 && qout.P < 1.0) {
              const double invP_eff = (pred.p > kProbFloor) ? ((qout.K_eff * qout.k_0) / qout.P) : 0.0;
              const double s_b = qout.dP_dlnb / qout.P;
              if (invP_eff > 0.0) {
                if (use_cls) {
                  const double W_f = pred.backoff * invP_eff;
                  const double W_c = W_f * (1.0 - cls_bev.lam_f);
                  const double b_eff = pred.backoff * (1.0 - cls_bev.lam_c) * (1.0 - cls_bev.lam_f);
                  if (Z0 > 0) {
                    const uint32_t cs = stats.root_continuations(w);
                    const double alpha0 = (b_eff * (1.0 - kUnigramEps) * invZ0) * invP_eff;
                    if (cs > 0u) {
                      pos_rho0 = double(cs) * alpha0;
                      doc_r1 += pos_rho0;
                      doc_r2 += pos_rho0 * pos_rho0;
                      if (!sparse || ((act_base_bp[w >> 6] >> (w & 63)) & 1ULL)) {
                        wk.g_base_num[w].R1 += pos_rho0;
                        wk.g_base_num[w].R2 += pos_rho0 * pos_rho0;
                      }
                    } else if (!sparse || ((act_base_bp[w >> 6] >> (w & 63)) & 1ULL)) record_zero(ctx.base_zero, w, d, alpha0);
                  }
                  double pos_gZc = 0.0, pos_gUc = 0.0, pos_gZf = 0.0, pos_gUf = 0.0;
                  if (cls_bev.act_c) {
                    pos_gZc = W_c * cls_bev.dp_dZ_c;
                    pos_gUc = W_c * cls_bev.dp_dU_c;
                    wk.cl.cls_grp_c[cls_bev.gc].add_pt(pos_gZc, pos_gUc);
                    if (cls_bev.c0c > 0u) {
                      const uint32_t kc = cls_bev.gc * m.V + w;
                      const uint32_t sl = sparse ? ctx.cl.sparse_cls_c.find(kc) : kc;
                      if (sl != UINT32_MAX) {
                        const double r = W_c * cls_bev.contrib_c;
                        const ClsCellSlot dlt{float(r), float(r * r), 1u};
                        cls_wc_c.add(sl, dlt, ctx.cl.cls_cell_c, ctx.cl.cls_locks_c);
                      }
                    }
                  }
                  if (cs_.cls_has_fine && cls_bev.act_f) {
                    pos_gZf = W_f * cls_bev.dp_dZ_f;
                    pos_gUf = W_f * cls_bev.dp_dU_f;
                    wk.cl.cls_grp_f[cls_bev.gf].add_pt(pos_gZf, pos_gUf);
                    if (cls_bev.c0f > 0u) {
                      const uint32_t kf = cls_bev.gf * m.V + w;
                      const uint32_t sl = sparse ? ctx.cl.sparse_cls_f.find(kf) : kf;
                      if (sl != UINT32_MAX) {
                        const double r = W_f * cls_bev.contrib_f;
                        const ClsCellSlot dlt{float(r), float(r * r), 1u};
                        cls_wc_f.add(sl, dlt, ctx.cl.cls_cell_f, ctx.cl.cls_locks_f);
                      }
                    }
                  }
                  if (prev_head) {
                    for (uint32_t ch_p = prev_head; ch_p; ch_p = splits.next[ch_p]) {
                      const uint32_t ps = doc_cid_map.get(ch_p - 1u);
                      if (ps) {
                        auto& lc = doc_cands[ps - 1u].cl;
                        lc.lgZ_c += pos_gZc;
                        lc.lgU_c += pos_gUc;
                        lc.lhZZ_c += pos_gZc * pos_gZc;
                        lc.lhUU_c += pos_gUc * pos_gUc;
                        lc.lhZU_c += pos_gZc * pos_gUc;
                        lc.lgZ_f += pos_gZf;
                        lc.lgU_f += pos_gUf;
                        lc.lhZZ_f += pos_gZf * pos_gZf;
                        lc.lhUU_f += pos_gUf * pos_gUf;
                        lc.lhZU_f += pos_gZf * pos_gUf;
                      }
                    }
                  }
                } else if (Z0 > 0) {
                  const uint32_t cs = stats.root_continuations(w);
                  const double alpha0 = (pred.backoff * (1.0 - kUnigramEps) * invZ0) * invP_eff;
                  if (cs > 0u) {
                    pos_rho0 = double(cs) * alpha0;
                    doc_r1 += pos_rho0;
                    doc_r2 += pos_rho0 * pos_rho0;
                    if (!sparse || ((act_base_bp[w >> 6] >> (w & 63)) & 1ULL)) {
                      wk.g_base_num[w].R1 += pos_rho0;
                      wk.g_base_num[w].R2 += pos_rho0 * pos_rho0;
                    }
                  } else if (!sparse || ((act_base_bp[w >> 6] >> (w & 63)) & 1ULL)) record_zero(ctx.base_zero, w, d, alpha0);
                }
              }
              if (cap.nf > 0u) {
                double p_cur = base_p;
                uint32_t fidx = cap.nf;
                const size_t cur_pos = beg + i;
                for (int li = int(cap.nl) - 1; li >= 0; --li) {
                  const double p_in = p_cur;
                  p_cur = cap.layers[li].a + cap.layers[li].g * p_in;
                  if (fidx > 0u && cap.frames[fidx - 1u].layer_idx == uint32_t(li)) {
                    const uint32_t fi = --fidx;
                    emit_hot_cache(cap.frames[fi], fi, p_in, invP_eff, s_b, cur_pos, d, w, prev_w);
                  }
                }
              }
            }
            if (i >= 1u) {
              for (uint32_t e = act_get(w); e; e = active_pool[e - 1u].next) {
                const auto& ent = active_pool[e - 1u];
                auto& ds = doc_cands[ent.dci];
                const uint32_t src_w = splits.words[ds.cid], h_src = cache.rt.uni_get(src_w);
                const uint32_t delta_c = ent.mult * h_src;
                if (delta_c) ds.gain += doc_cache::hit_gain_corr(qout, cfg, bits_00, i, delta_c, splits.shift(ds.cid) * h_src, ds.cut_delta);
                if (qout.c0 == 0u) { ds.gain += (through_u - ds.cut_u); --ds.cut_delta; }
              }
            }
            if (need_trace) {
              auto push_surv = [&](const CacheRgWin& ev_in, const StateRef& nxt_ref, uint8_t nxt_z, const Cursor* nxt_mc) __attribute__((always_inline)) {
                CacheRgWin nev = ev_in;
                nev.t = uint8_t(ev_in.t + 1u);
                nev.c0_ref = nxt_ref;
                nev.c0_zero = nxt_z;
                if (nev.sh > 1u) {
                  nev.multi_off = uint32_t(rg_mc_nxt.size());
                  rg_mc_nxt.insert(rg_mc_nxt.end(), nxt_mc, nxt_mc + nev.sh);
                }
                next_wins.push_back(nev);
              };
              auto wc_ref_of = [&](uint32_t t, uint32_t cid) __attribute__((always_inline)) -> StateRef {
                return !t ? ref_of(splits.hot[cid].rw_node) : (step_out.anc_v[t + 1u] ? StateRef::make_node3(step_out.anc_v[t + 1u]) : cursor_ref(ct_before, t + 1u));
              };
              for (const auto& ev : active_wins) {
                if (ev.w == w) continue;
                const uint32_t t = uint32_t(ev.t), sh = uint32_t(ev.sh);
                const CandHot& ch_ev = splits.hot[ev.cid];
                const uint32_t* seq_ev = splits.sequence(ev.cid);
                const uint32_t len_ev = ch_ev.len_b;
                Affine ch_g{};
                bool any_g_alive = false, t0_ay_alive = false;
                StateRef nxt_ref{};
                uint8_t nxt_z = 0u;
                Cursor nxt_cs[2]{};
                const bool more = (t + 1u < kH) && has_next;
                const bool orig_surv = use_cls ? (l_after >= t + 1u) : (l_after > t + 1u);
                const bool doc_surv = (orig_path.max_d >= t) && (orig_path.max_d > t || cache.rt.uni_get(ch_ev.a_last) > 0u);
                if (sh == 1u) {
                  const auto up = step_out.upper_at(t);
                  if (ev.c0_zero) {
                    ch_g = up.upper;
                    if (ev.alive && up.wdeg) append_wdeg(ch_g, t + 2u, up.wdeg, up.wz);
                    nxt_z = 1u;
                  } else {
                    const uint32_t m_dep = t + 1u, wdeg = ev.alive ? up.wdeg : 0u;
                    const StateRef wc_ref = wdeg ? wc_ref_of(t, ev.cid) : StateRef{};
                    const BridgeDelta f0_bd = ch_ev.first0_bd();
                    if (!t) memo.first = &f0_bd;
                    const ContInfo ci_rl{ch_ev.r_last_row, ch_ev.r_last_deg};
                    Cursor next_c{};
                    Affine bl = del_bridge_layer<LOO>(stats, exact_cursor(ev.c0_ref, m_dep), wc_ref, m_dep, t, w, wdeg, ev.alive && up.wz,
                      memo, &next_c, ev.rw_vi, LOO && !t, false, !t ? ch_ev.a_last : UINT32_MAX,
                      !t ? ev.w : UINT32_MAX, !t ? ev.rlast_vi : UINT32_MAX, LOO && !t, !t ? splits.rw_bloom[ev.cid] : UINT64_MAX,
                      (!t && ch_ev.r_last_deg) ? &ci_rl : nullptr, &ftc);
                    if (!t) memo.first = nullptr;
                    nxt_ref = ref_of_cursor(next_c);
                    any_g_alive = nxt_ref.valid();
                    t0_ay_alive = any_g_alive;
                    nxt_z = uint8_t(!any_g_alive);
                    if (use_cls) bl = mod_bridge_cls(bl, ev.c0_ref, m_dep, ch_ev.a0, !t ? ch_ev.a_last : UINT32_MAX, w, any_g_alive, ev.alive && up.wz && !any_g_alive, cfold_ptr);
                    ch_g = up.upper;
                    if (!t && __builtin_expect((ch_ev.flags & CandHot::kT0MergeValid) != 0 && step_out.f1_row.total != 0u, 0))
                      try_t0_merge(ch_g, ev.cid, ev.pos, doc, cfold_ptr, step_out, 1u, any_g_alive, w);
                    ch_g.append(bl.direct, bl.keep);
                  }
                  if (more && (orig_surv || any_g_alive || doc_surv)) push_surv(ev, nxt_ref, nxt_z, nullptr);
                } else if (sh == 2u) {
                  const Cursor* cs = rg_mc_cur.data() + ev.multi_off;
                  const auto up = step_out.upper_at(t);
                  const uint32_t wdeg = ev.alive ? up.wdeg : 0u;
                  const bool wz = ev.alive && up.wz;
                  const StateRef wc_ref = wc_ref_of(t, ev.cid);
                  if (!t) memo.first = splits.first.data() + splits.offsets[ev.cid];
                  const ContInfo ci_rl{ch_ev.r_last_row, ch_ev.r_last_deg};
                  Affine bl1 = del_bridge_layer<LOO>(stats, cs[0], wc_ref, t + 1u, t, w, wdeg, wz, memo, &nxt_cs[0], ev.rw_vi, LOO && !t, false,
                    !t ? ch_ev.a_last : UINT32_MAX, !t ? ev.w : UINT32_MAX, !t ? ev.rlast_vi : UINT32_MAX, LOO && !t,
                    !t ? splits.rw_bloom[ev.cid] : UINT64_MAX, (!t && ch_ev.r_last_deg) ? &ci_rl : nullptr, &ftc);
                  t0_ay_alive = (nxt_cs[0].l != 0u);
                  if (use_cls && cs[0].l) bl1 = mod_bridge_cls(bl1, cursor_ref(cs[0], t + 1u), t + 1u, ch_ev.a1, !t ? ch_ev.a_last : UINT32_MAX, w, nxt_cs[0].l != 0u, wz && !nxt_cs[0].l, cfold_ptr);
                  Affine bl2{};
                  if (!cs[1].l) { if (wdeg) append_wdeg(bl2, t + 3u, wdeg, wz); }
                  else {
                    bl2 = del_bridge_layer<LOO>(stats, cs[1], wc_ref, t + 2u, t, w, wdeg, wz, memo, &nxt_cs[1], ev.rw_vi, LOO && !t, !nxt_cs[0].l,
                      UINT32_MAX, !t ? ev.w : UINT32_MAX, UINT32_MAX, false, !t ? splits.rw_bloom[ev.cid] : UINT64_MAX, nullptr, &ftc);
                    if (use_cls) bl2 = mod_bridge_cls(bl2, cursor_ref(cs[1], t + 2u), t + 2u, ch_ev.a0, UINT32_MAX, w, nxt_cs[1].l != 0u, wz && !nxt_cs[1].l, cfold_ptr);
                  }
                  if (!t) memo.first = nullptr;
                  any_g_alive = (nxt_cs[0].l != 0u || nxt_cs[1].l != 0u);
                  if (more && (orig_surv || any_g_alive || doc_surv)) push_surv(ev, StateRef{}, 0u, nxt_cs);
                  ch_g = step_out.upper2_at(t);
                  if (!t && __builtin_expect((ch_ev.flags & CandHot::kT0MergeValid) != 0 && step_out.f1_row.total != 0u, 0))
                    try_t0_merge(ch_g, ev.cid, ev.pos, doc, cfold_ptr, step_out, 2u, nxt_cs[1].l != 0u, w);
                  ch_g.append(bl2.direct, bl2.keep);
                  ch_g.append(bl1.direct, bl1.keep);
                } else {
                  Cursor* cs = rg_mc_cur.data() + ev.multi_off;
                  if (!t) memo.first = splits.first.data() + splits.offsets[ev.cid];
                  ch_g = use_cls
                    ? del_score_restored<LOO>(stats, ct_before, cs, sh, w, t, splits.root[ev.cid], ev.alive, memo, doc, i, seq_ev, cfold_ptr, &t0_ay_alive)
                    : del_score_restored<LOO>(stats, ct_before, cs, sh, w, t, splits.root[ev.cid], ev.alive, memo);
                  if (!t) memo.first = nullptr;
                  if (more) {
                    for (uint32_t j = 0u; j < sh; ++j) if (cs[j].l) {
                      extend_exact<LOO>(stats, cs[j], w);
                      any_g_alive |= (cs[j].l != 0u);
                    }
                    if (orig_surv || any_g_alive || doc_surv) push_surv(ev, StateRef{}, 0u, cs);
                  }
                }
                double p_tail, b_tail;
                if (use_cls) {
                  if (!t) {
                    p_tail = eval_cls_bottom_t0<LOO>(step_out.tail[0].p, ch_ev.a_last, ev.w, w, ev.alive != 0u, ev.alive && step_out.upper_at(0).wz, t0_ay_alive, splits.cls_hot[ev.cid], cfold_ptr);
                    b_tail = 1.0;
                  } else {
                    const auto& ct = step_out.cls_tail[t];
                    if (ct.has_cont && m.classes.labels[ch_ev.a_last] != m.classes.labels[ev.w]) {
                      const ClsLayerMod cmod = query_cls_layer_fold<LOO>(ct.v, t, ch_ev.a_last, ct.prev1_tok, w, ct.edge, ct.live != 0u, cfold_ptr);
                      const Affine lay_new = apply_cls_mod(ct.word_lay, cmod);
                      p_tail = lay_new.apply(t == 1u ? step_out.cls_base0 : step_out.tail[t - 1u].p);
                      b_tail = lay_new.keep * (t == 1u ? 1.0 : step_out.tail[t - 1u].backoff);
                    } else {
                      p_tail = step_out.tail[t].p;
                      b_tail = step_out.tail[t].backoff;
                    }
                  }
                } else {
                  p_tail = step_out.tail[t].p;
                  b_tail = step_out.tail[t].backoff;
                }
                const double rp = ch_g.direct + ch_g.keep * p_tail;
                const double rb = ch_g.keep * b_tail;
                const double P11 = cache.bridge_full(doc, i, w, t, seq_ev, len_ev, doc_cache::kMaxTrieDepth, rp, rb, qout.U0, qout.c0, cfg, orig_path, union_scratch);
                if (P11 != qout.P) doc_cands[ev.dci].gain += bits_00 - fast_token_bits(P11);
              }
            }
            if (const uint32_t head = head_w) {
              const uint32_t cid_first = head - 1u;
              uint32_t w_rcs = splits.hot[cid_first].rw_cs;
              if constexpr (LOO) if (ex.lost_c1) if (const uint32_t rv = ex.get_uni_cs_loo(w)) w_rcs = rv - 1u;
              uint32_t rw_vi = UINT32_MAX;
              const bool alive = live_ref_vi(ref_of(splits.hot[cid_first].rw_node), &rw_vi).valid();
              const bool left_base_ok = (LOO && i > 0u && !ct_before.in_p2 && cur_cache.n > 0u && cur_cache.n < 16u &&
                                    cur_cache.s[0].v == ct_before.v3 && cur_cache.s[0].k == ct_before.l2);
              const uint32_t h_src = qout.c0;
              const uint32_t last_w_p = h_src ? lpos_get(w) : 0u;
              for (uint32_t ch_l = head; ch_l; ch_l = splits.next[ch_l]) {
                const uint32_t cid = ch_l - 1u;
                const CandHot& ch_c = splits.hot[cid];
                const uint32_t len_b = ch_c.len_b, sh = len_b - 1u;
                const uint32_t* seq = splits.sequence(cid);
                uint32_t& dslot = doc_cid_map.upsert(cid);
                uint32_t dci;
                if (!dslot) {
                  dci = uint32_t(doc_cands.size());
                  dslot = dci + 1u;
                  doc_cands.push_back({cid, 1u, pos_rho0, pos_rho0 * pos_rho0, 0.0, through_g, through_u, 0, i == 0u, {}});
                }
                else {
                  dci = dslot - 1u;
                  auto& ds = doc_cands[dci];
                  ++ds.hits;
                  ds.r1 += pos_rho0;
                  ds.r2 += pos_rho0 * pos_rho0;
                  ds.doc0_hit |= (i == 0u);
                }
                auto& ds = doc_cands[dci];
                uint32_t U_cur = qout.U0;
                if (h_src > 0u) {
                  close_interval(ds, h_src);
                  U_cur = uint32_t(int64_t(qout.U0) + int64_t(ds.cut_delta));
                }
                ds.cut_g = through_g;
                ds.cut_u = through_u;
                uint64_t Z_cur = uint64_t(i) + uint64_t(sh) * uint64_t(h_src);
                Prediction g_preds[256];
                bool fast_done = false;
                if constexpr (LOO) {
                  if (len_b == 2u && left_base_ok && ch_c.a0 != w && prev_w != ch_c.a0 && prev_w != ch_c.a1 && ch_c.a0 != ch_c.a1 && (!use_cls || prev_w != w)) {
                    const auto& bcs = cur_cache.s[cur_cache.n - 1u];
                    Edge eb{};
                    if (bcs.floor == 0u && prev_w < m.V && (bcs.k == 1u || bcs.v == m.root_trans[prev_w])) {
                      uint32_t cs1_f = 255u;
                      const IdxT raw = m.ea_trans_r1_cs1(prev_w, bcs.v, ch_c.a0, cs1_f);
                      eb = stats.resolve_raw_edge(raw, bcs.k, bcs.longest, cs1_to_lc(bcs.k, cs1_f));
                    } else {
                      eb = stats.edge(StateRef::make_node3(bcs.v), bcs.k, ch_c.a0, bcs.longest, &ftc);
                    }
                    if (!eb.dst) {
                      const uint64_t tot_c_base = base_tot_for_cand(ch_c, alive, totals.continuations);
                      const double bscale = tot_c_base ? ((1.0 - kUnigramEps) / double(tot_c_base)) : 0.0;
                      auto loo_rcs = [&](uint32_t tok, uint32_t frcs) __attribute__((always_inline)) -> uint32_t {
                        if (ex.lost_c1) if (const uint32_t rv = ex.get_uni_cs_loo(tok)) return rv - 1u;
                        return frcs;
                      };
                      uint32_t cnt0 = loo_rcs(ch_c.a0, ch_c.rcs_a0);
                      if (!(ch_c.flags & CandHot::kWInB) && alive) {
                        const uint32_t ov = ch_c.rw_cs ? std::min({cnt0, w_rcs, scale_ov(ch_c.exact_ov_a0, w_rcs, ch_c.rw_cs)})
                                                       : est_cap(cnt0, w_rcs, stats.active_vocab());
                        cnt0 += w_rcs - ov;
                      }
                      const double q0 = tot_c_base ? (base_uniform + bscale * double(cnt0)) : inv_V;
                      const double b0 = use_cls ? eval_cls_bottom_j0<true>(q0, prev_w, ch_c.w, ch_c.a0, bcs.hit_w, false, ch_c.exact_ov_a0, ch_c.rw_cs, (ch_c.flags & CandHot::kWInB) != 0, cfold_ptr) : q0;
                      g_preds[0] = {(pred.p - pred.backoff * base_p) + pred.backoff * b0, pred.backoff};
                      Affine ch1;
                      if (ct_before.in_leaf && ct_before.l > ct_before.l2 && stats.live_leaf(ct_before.leaf_pos) &&
                          ct_before.leaf_pos + 1 < m.corpus_len && m.corpus_at(ct_before.leaf_pos + 1) == ch_c.w)
                        ch1.append_interval(m.discounts.product(ct_before.l2 + 2u, ct_before.l + 1u, 0), 1u, true);
                      for (uint32_t ii = 0u; ii < cur_cache.n; ++ii) {
                        const auto& cs = cur_cache.s[ii];
                        if (!cs.hit_w) continue;
                        const uint32_t hi = cs.k - uint32_t(cs.longest);
                        if (cs.longest && cs.cw) {
                          Row r{};
                          r.add(cs.cw);
                          r.append_to(ch1, cs.cw, m.discounts.at(cs.k + 2u, Discounts::rbin(cs.cw)));
                        }
                        if (hi > cs.floor) ch1.append_interval(m.discounts.product(cs.floor + 2u, hi + 1u, 0), 1u, true);
                      }
                      const StateRef pair = ch_c.pair01_ref();
                      const ExclNode* pc = nullptr;
                      const bool pa = pair && stats.alive_ref(pair, &pc);
                      const ExclNode* nd_ra0 = (ch_c.r_a0 && size_t(ch_c.r_a0) < n_states) ? stats.find_excl(ch_c.r_a0) : nullptr;
                      Affine fast_lay{};
                      if (try_get_int1_fast<LOO>(stats, ch_c, w_rcs, pc, nd_ra0, fast_lay)) {
                        if (use_cls && ch_c.r_a0 && size_t(ch_c.r_a0) < n_states && !m.node_is_inline(size_t(ch_c.r_a0)) && fast_lay.keep < 1.0 - 1e-15) {
                          const uint32_t add_v = (w_rcs > ch_c.exact_ov_a0a1) ? 1u : 0u;
                          fast_lay = apply_cls_mod(fast_lay, query_cls_layer_add<true>(ch_c.r_a0, 1u, prev_w, ch_c.a0, ch_c.a1, pa, add_v, cfold_ptr));
                        }
                        ch1.append(fast_lay.direct, fast_lay.keep);
                      } else {
                        const uint32_t cnt1 = pa ? uint32_t(stats.cstar_ref(1, pair, pc)) : 0u;
                        const uint32_t ov1 = (cnt1 && w_rcs) ? ((!(ch_c.flags & CandHot::kWInB) && ch_c.rw_cs) ? std::min({cnt1, w_rcs, scale_ov(ch_c.exact_ov_a0a1, w_rcs, ch_c.rw_cs)})
                                                                                                               : est_cap(cnt1, w_rcs, stats.active_vocab())) : 0u;
                        Row r = ch_c.r_a0 ? (size_t(ch_c.r_a0) < n_states ? stats.node_cont_n3(ch_c.r_a0, 1u, nd_ra0).row : stats.node_cont(ref_of(ch_c.r_a0), 1u).row) : Row{};
                        const uint32_t merged1 = uint32_t(int64_t(cnt1) + int64_t(w_rcs) - int64_t(ov1));
                        r.merge_replace(cnt1, 0u, merged1);
                        if (r.total) {
                          Affine lay1 = r.layer(merged1, m.discounts.at(2u, Discounts::rbin(r.total)));
                          if (use_cls && ch_c.r_a0 && size_t(ch_c.r_a0) < n_states && !m.node_is_inline(size_t(ch_c.r_a0)) && lay1.keep < 1.0 - 1e-15)
                            lay1 = apply_cls_mod(lay1, query_cls_layer_add<true>(ch_c.r_a0, 1u, prev_w, ch_c.a0, ch_c.a1, cnt1 > 0u, w_rcs > ov1 ? 1u : 0u, cfold_ptr));
                          ch1.append(lay1.direct, lay1.keep);
                        }
                      }
                      uint32_t cnt_b1 = loo_rcs(ch_c.a1, ch_c.rcs_a1);
                      if (!(ch_c.flags & CandHot::kWInB) && alive && !pa) ++cnt_b1;
                      const double q1 = tot_c_base ? (base_uniform + bscale * double(cnt_b1)) : inv_V;
                      const double b1 = use_cls ? eval_cls_bottom_jpos<true>(q1, ch_c.a0, ch_c.a1, alive && !pa, cfold_ptr) : q1;
                      g_preds[1] = {ch1.apply(b1), ch1.keep};
                      fast_done = true;
                    }
                  }
                }
                if (!fast_done) {
                  AncCache anc;
                  for (uint32_t j = 0u; j < len_b; ++j)
                    g_preds[j] = del_score_step<LOO>(stats, ct_before, i, splits, cid, j, alive, w_rcs, anc, totals, prev_w, &ftc, doc, cfold_ptr);
                }
                double cost = 0.0;
                for (uint32_t j = 0u; j < len_b; ++j) {
                  const uint32_t piece = seq[j];
                  uint32_t m_tot = 0u, m_prev = 0u;
                  for (uint32_t q = 0u; q < len_b; ++q) if (seq[q] == piece) {
                    ++m_tot;
                    if (q < j) ++m_prev;
                  }
                  const uint64_t c_j = uint64_t(piece == w ? 0u : cache.rt.uni_get(piece)) + uint64_t(m_tot) * uint64_t(h_src) + uint64_t(m_prev);
                  const double P_j = cache.split_step(doc, i, w, seq, j, h_src, last_w_p, doc_cache::kMaxTrieDepth, g_preds[j].p, g_preds[j].backoff, Z_cur, U_cur, c_j, cfg, orig_path);
                  cost += fast_token_bits(P_j);
                  ++Z_cur;
                  if (c_j == 0ULL) ++U_cur;
                }
                ds.gain += bits_00 - cost;
                if (h_src == 0u) {
                  ds.cut_delta = int32_t(U_cur) - int32_t(qout.U0) - 1;
                  for (uint32_t j = 0u; j < len_b; ++j) {
                    const uint32_t pc = seq[j];
                    if (pc == w) continue;
                    bool dup = false;
                    for (uint32_t q = 0u; q < j; ++q) if (seq[q] == pc) { dup = true; break; }
                    if (dup) continue;
                    uint32_t mult = 1u;
                    for (uint32_t q = j + 1u; q < len_b; ++q) if (seq[q] == pc) ++mult;
                    act_push(pc, dci, mult);
                  }
                }
                if (has_next) {
                  bool any_c = false;
                  uint32_t rlast_vi = UINT32_MAX, m_off = 0u;
                  StateRef dref{};
                  if (sh == 1u) {
                    dref = live_ref_vi(ref_of(ch_c.r_last), &rlast_vi);
                    any_c = dref.valid();
                  }
                  else {
                    m_off = uint32_t(rg_mc_nxt.size());
                    for (uint32_t j = 0u; j < sh; ++j) {
                      const StateRef sr = live_ref_vi(splits.suffix_dst[splits.offsets[cid] + j], !j ? &rlast_vi : nullptr);
                      any_c |= sr.valid();
                      rg_mc_nxt.push_back(exact_cursor(sr, j + 1u));
                    }
                  }
                  const bool need_win = (use_cls || l_after > 0u || any_c || (i > 0u && (cache.rt.uni_get(ch_c.a_last) > 0u || h_src > 0u)));
                  if (need_win) {
                    next_wins.push_back({i, cid, w, rw_vi, rlast_vi, dci, m_off, dref, uint16_t(sh), uint8_t(sh == 1u && !any_c), uint8_t(alive), 0u});
                  } else if (sh > 1u) {
                    rg_mc_nxt.resize(m_off);
                  }
                }
              }
            }
            before_g = through_g;
            before_u = through_u;
            if (i == 0u) { if (L > 1u) { cache.observe_first(w); lpos_set(w, 0u); } }
            else {
              cache.update_from_path(doc, i, w, doc_cache::kMaxTrieDepth, orig_path);
              lpos_set(w, i);
            }
            active_wins.swap(next_wins);
            next_wins.clear();
            rg_mc_cur.swap(rg_mc_nxt);
            rg_mc_nxt.clear();
            prev_w = w;
            prev_head = head_w;
          }
          ctx.R1_Z[d] = doc_r1;
          ctx.R2_Z[d] = doc_r2;
          ctx.G_Nraw[d] = doc_G_Nraw;
          ctx.base_lost[d] = LOO ? uint32_t(ex.lost_c1) : 0u;
          for (auto& ds : doc_cands) {
            const uint32_t cid = ds.cid, w = splits.words[cid], sh = splits.shift(cid);
            if (L > 1u) close_interval(ds, cache.rt.uni_get(w));
            wk.local_gain[cid] += ds.gain;
            wk.counts[cid] += ds.hits;
            float d_emp_num_loo = 0.0f, d_dlost = 0.0f;
            if constexpr (LOO) {
              if (!ds.doc0_hit && doc0_gnum != 0.0) {
                const uint32_t* seq = splits.sequence(cid);
                if (const uint32_t mult = uint32_t(std::count(seq, seq + splits.length(cid), doc0_word)))
                  d_emp_num_loo = float(doc0_gnum * double(uint64_t(mult) * ds.hits));
              }
              if (!splits.w_in_B[cid] && Z0 > 0)
                if (const uint32_t cs_full = m.root_cs[w], cs_loo = stats.root_continuations(w); cs_full > cs_loo)
                  d_dlost = float((double(cs_full - cs_loo) * invZ0) * std::max(0.0, doc_r1 - ds.r1) * kInvLn2);
            }
            auto& lk = ctx.caux_locks[cid & 2047u];
            lk.lock();
            auto& ca = ctx.caux[cid];
            ca.loc_R1_Z += float(ds.r1);
            ca.loc_R2_Z += float(ds.r2);
            ca.emp_den_doc0_w += ds.doc0_hit ? float(doc_G_Nraw) : 0.0f;
            if constexpr (LOO) {
              ca.emp_den_loo_sub += ds.doc0_hit ? 0.0f : float(doc_G_Nraw * double(uint64_t(ds.hits) * sh));
              ca.emp_num_loo_sub += d_emp_num_loo;
              ca.dlost_bits += d_dlost;
            }
            if (use_cls) {
              auto& cc = ctx.cl.cls_caux[cid];
              const auto& lc = ds.cl;
              cc.loc_gZ_c += float(lc.lgZ_c);
              cc.loc_gU_c += float(lc.lgU_c);
              cc.loc_hZZ_c += float(lc.lhZZ_c);
              cc.loc_hUU_c += float(lc.lhUU_c);
              cc.loc_hZU_c += float(lc.lhZU_c);
              cc.loc_gZ_f += float(lc.lgZ_f);
              cc.loc_gU_f += float(lc.lgU_f);
              cc.loc_hZZ_f += float(lc.lhZZ_f);
              cc.loc_hUU_f += float(lc.lhUU_f);
              cc.loc_hZU_f += float(lc.lhZU_f);
            }
            uint32_t& ow = ctx.cand_owner[cid];
            ow = (ow == kNone32 || ow == d) ? d : kShared32;
            lk.unlock();
          }
        };
        for (size_t di; (di = next_dh.fetch_add(1, std::memory_order_relaxed)) < doc_heavy_cut; ) {
          const uint32_t dd = ctx.doc_order[di];
          process_doc(dd, nullptr);
          if (m.doc_starts[dd + 1] - m.doc_starts[dd] > 4096) {
            ex.shrink_if_large();
            if (!walk_bufs.empty()) walk_bufs[0].shrink_if_large();
            if (doc_buf.capacity() > 16384) std::vector<uint32_t>().swap(doc_buf);
          }
        }
        const size_t bsz = (!LOO || use_cached_rep) ? 8u : 12u;
        for (size_t lo; (lo = next_dl.fetch_add(bsz, std::memory_order_relaxed)) < n_docs_active; ) {
          const int B = int(std::min<size_t>(bsz, n_docs_active - lo));
          if (!LOO || use_cached_rep) {
            for (int s = 0; s < B; ++s) process_doc(ctx.doc_order[lo + size_t(s)], nullptr);
          }
          else {
            for (int s = 0; s < B; ++s) prep_walk(walk_bufs[size_t(s)], ctx.doc_order[lo + size_t(s)]);
            walk_docs_batch(walk_bufs.data(), B);
            for (int s = 0; s < B; ++s) process_doc(ctx.doc_order[lo + size_t(s)], &walk_bufs[size_t(s)]);
          }
        }
        if (sparse) {
          row1_cache.flush(row_grad, row_locks);
          row2_cache.flush(row_grad, row_locks);
          row_b_cache.flush(row_grad_b, row_locks);
          n3_edge_cache.flush(n3_edge_slot, edge_locks);
        } else {
          drain_emit(std::integral_constant<int, 0>{}, n3_buf);
          row1_cache.flush(row_grad, row_locks);
          row2_cache.flush(row_grad, row_locks);
          row_b_cache.flush(row_grad_b, row_locks);
          if (use_raw_n3_cache) n3_raw_cache.flush(dual_rb, n3_edge_slot, edge_locks);
          else n3_edge_cache.flush(n3_edge_slot, edge_locks);
          drain_emit(std::integral_constant<int, 1>{}, p2_buf);
          drain_emit(std::integral_constant<int, 2>{}, leaf_buf);
        }
        if (use_cls) {
          cls_wc_c.flush(ctx.cl.cls_cell_c, ctx.cl.cls_locks_c);
          if (cs_.cls_has_fine) cls_wc_f.flush(ctx.cl.cls_cell_f, ctx.cl.cls_locks_f);
        }
      });
    }
  }

  void run(const std::vector<const Rule*>& rules, bool loo, bool use_cache, double* out_gains) const {
    LooCtx ctx(*this, rules, use_cache, loo);
    if (!prepare_candidates(ctx)) return;
    scan_corpus(ctx, out_gains);
    accumulate_global_adjoint(ctx);
    finalize_gains(ctx, out_gains, use_cache);
    m.clear_edge_accel();
  }
};

struct Batch {
  std::vector<const Rule*> unique;
  std::vector<size_t> slot;
  std::vector<uint64_t> occurrences;
  Batch(const std::vector<Rule>& rules, const ModelBase& model) {
    auto hash = [](const Rule* r) {
      uint64_t h = 14695981039346656037ULL;
      auto mix = [&](uint64_t x) { h = (h ^ x) * 1099511628211ULL; };
      mix(r->from.len);
      for (Word w : r->from) mix(w);
      mix(r->to.len);
      for (Word w : r->to) mix(w);
      return size_t(h);
    };
    auto eq = [](const Rule* a, const Rule* b) { return a->from == b->from && a->to == b->to; };
    std::unordered_map<const Rule*, size_t, decltype(hash), decltype(eq)> seen(0, hash, eq);
    seen.reserve(rules.size());
    slot.reserve(rules.size());
    for (const Rule& r : rules) {
      auto [it, ins] = seen.try_emplace(&r, 0);
      if (ins && !(r.from == r.to)) if (uint64_t cnt = model.match_count(r.from.ptr, r.from.len)) {
        unique.push_back(&r);
        occurrences.push_back(cnt);
        it->second = unique.size();
      }
      slot.push_back(it->second);
    }
  }

  std::vector<size_t> by_frequency() const {
    std::vector<size_t> order(unique.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return occurrences[a] > occurrences[b]; });
    return order;
  }
};

template <typename IdxT>
static void dispatch_unigram_cache_gains(const CompactModel<IdxT>& m, const std::vector<const Rule*>& unique, bool loo,
                                         std::vector<double>& out_uniq) {
  const size_t K = unique.size(), nd = (m.doc_starts.size() > 1) ? (m.doc_starts.size() - 1) : 0;
  if (!K || !nd || !m.total_tokens) return;
  const doc_cache::Cfg cfg = doc_cache::decode_cfg(m.cache_params);
  const double f0 = cfg.alpha[0], inv_V = 1.0 / double(m.V), epsV = kUnigramEps * double(m.V);
  std::vector<uint32_t> head(m.V, 0u), next(K + 1, 0u);
  std::vector<uint64_t> glob_cnt(m.V, 0ULL);
  for (uint32_t w = 0; w < m.V; ++w) if (const IdxT r = m.root_trans[w]) glob_cnt[w] = uint64_t(m.occ_any(r));
  for (size_t c = 0; c < K; ++c) {
    const uint32_t w = unique[c]->from[0];
    if (w < m.V && glob_cnt[w] > 0ULL && unique[c]->to.len >= 2u) {
      next[c + 1] = head[w];
      head[w] = uint32_t(c + 1);
    }
  }

  std::vector<uint32_t> doc_order;
  doc_order.reserve(nd);
  std::vector<uint64_t> dh(nd, 0ULL);
  for (size_t d = 0; d < nd; ++d) {
    const size_t b = m.doc_starts[d] + 1, e = m.doc_starts[d + 1], l = e - b;
    if (!l) continue;
    doc_order.push_back(uint32_t(d));
    uint64_t h = mix64(l) ^ mix64(uint64_t(m.corpus_at(b)) | (uint64_t(m.corpus_at(e - 1)) << 32));
    if (l > 2) h ^= mix64(uint64_t(m.corpus_at(b + (l >> 1))) | (uint64_t(m.corpus_at(b + (l / 3))) << 32));
    dh[d] = h;
  }

  if (doc_order.empty()) return;
  std::sort(doc_order.begin(), doc_order.end(), [&](uint32_t a, uint32_t b) {
    const size_t la = m.doc_starts[a + 1] - m.doc_starts[a], lb = m.doc_starts[b + 1] - m.doc_starts[b];
    return la != lb ? la > lb : dh[a] < dh[b];
  });
  const int nt = worker_count(doc_order.size(), m.threads);
  const bool direct_v = (m.V <= doc_cache::kDirectVMax);
  struct UniAux {
    double loc_r1 = 0.0, loc_r2 = 0.0, den_loo_adj = 0.0, num_loo_adj = 0.0;
    uint32_t owner = kNone32;
  };

  std::vector<UniAux> uaux(K);
  std::vector<BaseZeroAcc> uni_zero(m.V);
  std::vector<TTASLock> locks(2048);
  struct Wk {
    std::vector<double> gain;
    std::vector<BaseWordGradD> g_num;
    double sum_r1 = 0.0, sum_r2 = 0.0;
    Wk(size_t nc, uint32_t V) : gain(nc, 0.0), g_num(V, BaseWordGradD{}) {}
  };

  std::vector<Wk> workers;
  workers.reserve(size_t(nt));
  for (int i = 0; i < nt; ++i) workers.emplace_back(K, m.V);
  std::atomic<size_t> next_d{0};
  const double Z_glob_full = double(m.total_tokens) + epsV;
  parallel_for(size_t(nt), nt, [&](size_t, size_t, int tid) {
    auto& wk = workers[size_t(tid)];
    doc_cache::State cache;
    cache.init(m.V);
    doc_cache::QueryPath dummy_path;
    std::vector<uint32_t> doc_buf, act_head(direct_v ? m.V : 0u, 0u), act_used, dcnt(direct_v ? m.V : 0u, 0u), dcnt_used;
    FlatMap<uint32_t, 1024> act_head_fb, dcnt_fb;
    struct ActEnt { uint32_t dci, mult, next; };
    std::vector<ActEnt> act_pool;
    act_pool.reserve(512);
    struct DC {
      uint32_t cid, hits;
      double r1, r2, gain, cut_g, cut_u;
      int32_t cut_delta;
    };
    FlatMap<uint32_t, 1024> dc_map;
    std::vector<DC> dcands;
    dcands.reserve(256);
    std::vector<double> doc_w_alpha(direct_v ? m.V : 0u, 0.0);
    std::vector<uint32_t> doc_w_alpha_used;
    std::unordered_map<uint32_t, double> doc_w_alpha_fb;
    auto act_get = [&](uint32_t tok) { return direct_v ? act_head[tok] : act_head_fb.get(tok); };
    auto act_push = [&](uint32_t tok, uint32_t dci, uint32_t mult) {
      if (direct_v) {
        uint32_t& hd = act_head[tok];
        if (!hd) act_used.push_back(tok);
        act_pool.push_back({dci, mult, hd});
        hd = uint32_t(act_pool.size());
      }
      else {
        uint32_t& hd = act_head_fb.upsert(tok);
        act_pool.push_back({dci, mult, hd});
        hd = uint32_t(act_pool.size());
      }
    };
    for (size_t di; (di = next_d.fetch_add(1, std::memory_order_relaxed)) < doc_order.size(); ) {
      const uint32_t d = doc_order[di];
      const size_t beg = m.doc_starts[d] + 1, end = m.doc_starts[d + 1];
      const uint32_t L = uint32_t(end - beg);
      const uint32_t* doc = m.doc_view(beg, end, doc_buf);
      if (loo) {
        if (direct_v) {
          for (uint32_t t : dcnt_used) dcnt[t] = 0u;
          dcnt_used.clear();
          for (uint32_t i = 0u; i < L; ++i) {
            const uint32_t t = doc[i];
            if (!dcnt[t]) dcnt_used.push_back(t);
            ++dcnt[t];
          }
          for (uint32_t t : doc_w_alpha_used) doc_w_alpha[t] = 0.0;
          doc_w_alpha_used.clear();
        } else {
          dcnt_fb.clear();
          doc_w_alpha_fb.clear();
          for (uint32_t i = 0u; i < L; ++i) ++dcnt_fb.upsert(doc[i]);
        }
      }
      auto get_dcnt = [&](uint32_t tok) __attribute__((always_inline)) -> uint32_t {
        if (!loo) return 0u;
        return direct_v ? dcnt[tok] : dcnt_fb.get(tok);
      };
      const uint64_t N_fold = loo ? (m.total_tokens - L) : m.total_tokens;
      const double Z_fold = double(N_fold) + epsV, inv_Zf = (N_fold > 0ULL) ? (1.0 / Z_fold) : 0.0;
      cache.reset();
      if (direct_v) { for (uint32_t t : act_used) act_head[t] = 0u; act_used.clear(); } else act_head_fb.clear();
      act_pool.clear();
      dc_map.clear();
      dcands.clear();
      double doc_r1 = 0.0, doc_r2 = 0.0, before_g = 0.0, before_u = 0.0;
      auto close_iv = [&](DC& ds, uint32_t h_cnt) {
        if (!h_cnt) return;
        const uint32_t sh = uint32_t(unique[ds.cid]->to.len - 1u);
        ds.gain += double(ds.cut_delta) * (before_u - ds.cut_u) - double(sh) * double(h_cnt) * (before_g - ds.cut_g);
      };
      for (uint32_t i = 0u; i < L; ++i) {
        const uint32_t w = doc[i];
        const uint64_t c_f = glob_cnt[w] - uint64_t(get_dcnt(w));
        const double p_glob = (N_fold > 0ULL) ? ((double(c_f) + kUnigramEps) * inv_Zf) : inv_V;
        doc_cache::QueryOut qout{};
        if (i == 0u) {
          qout.P = p_glob;
          qout.p_uni = p_glob;
          qout.K_eff = 1.0;
          qout.k_0 = 1.0;
          qout.p_clamped = std::max(p_glob, kProbFloor);
        }
        else { qout = cache.query_only(doc, i, w, p_glob, 1.0, 0u, cfg, dummy_path); }
        const double bits_00 = fast_token_bits(qout.P);
        const double through_g = before_g + qout.g_i, through_u = before_u + qout.u_i;
        double pos_rho = 0.0;
        if (N_fold > 0ULL && qout.P > kProbFloor && qout.P < 1.0) {
          pos_rho = (qout.k_0 * p_glob) / qout.P;
          const double alpha_i = (qout.k_0 * inv_Zf) / qout.P;
          doc_r1 += pos_rho;
          doc_r2 += pos_rho * pos_rho;
          if (c_f > 0ULL) {
            wk.g_num[w].R1 += pos_rho;
            wk.g_num[w].R2 += pos_rho * pos_rho;
            if (loo) {
              if (direct_v) {
                if (doc_w_alpha[w] == 0.0) doc_w_alpha_used.push_back(w);
                doc_w_alpha[w] += alpha_i;
              }
              else doc_w_alpha_fb[w] += alpha_i;
            }
          } else {
            auto& lk = locks[w & 2047u];
            lk.lock();
            auto& bz = uni_zero[w];
            bz.doc = (bz.doc == kNone32 || bz.doc == d) ? d : kShared32;
            if (alpha_i >= 1.0) { bz.cnt += 1u; bz.alpha_sum += alpha_i; }
            else { bz.lo_cnt += 1u; bz.lo_alpha_sum += alpha_i; }
            lk.unlock();
          }
        }
        if (i >= 1u) {
          for (uint32_t e = act_get(w); e; e = act_pool[e - 1u].next) {
            const auto& ent = act_pool[e - 1u];
            auto& ds = dcands[ent.dci];
            const uint32_t src_w = unique[ds.cid]->from[0], h_src = cache.rt.uni_get(src_w);
            const uint32_t delta_c = ent.mult * h_src;
            if (delta_c) {
              const uint32_t sh = uint32_t(unique[ds.cid]->to.len - 1u);
              ds.gain += doc_cache::hit_gain_corr(qout, cfg, bits_00, i, delta_c, sh * h_src, ds.cut_delta);
            }
            if (qout.c0 == 0u) { ds.gain += (through_u - ds.cut_u); --ds.cut_delta; }
          }
        }
        if (const uint32_t hd = head[w]) {
          const uint32_t h_src = qout.c0;
          const uint64_t f_w = glob_cnt[w] - uint64_t(get_dcnt(w));
          for (uint32_t ch = hd; ch; ch = next[ch]) {
            const uint32_t cid = ch - 1u;
            const auto& to = unique[cid]->to;
            const uint32_t len_b = uint32_t(to.len), sh = len_b - 1u;
            uint32_t& dslot = dc_map.upsert(cid);
            uint32_t dci;
            if (!dslot) {
              dci = uint32_t(dcands.size());
              dslot = dci + 1u;
              dcands.push_back({cid, 1u, pos_rho, pos_rho * pos_rho, 0.0, through_g, through_u, 0});
            }
            else {
              dci = dslot - 1u;
              auto& ds = dcands[dci];
              ++ds.hits;
              ds.r1 += pos_rho;
              ds.r2 += pos_rho * pos_rho;
            }
            auto& ds = dcands[dci];
            uint32_t U_cur = qout.U0;
            if (h_src > 0u) {
              close_iv(ds, h_src);
              U_cur = uint32_t(int64_t(qout.U0) + int64_t(ds.cut_delta));
            }
            ds.cut_g = through_g;
            ds.cut_u = through_u;
            uint64_t Z_cur = uint64_t(i) + uint64_t(sh) * uint64_t(h_src);
            const uint64_t N_new = N_fold + uint64_t(sh) * f_w;
            const double Z_new = double(N_new) + epsV;
            double cost = 0.0;
            for (uint32_t j = 0u; j < len_b; ++j) {
              const uint32_t pc = to[j];
              uint32_t m_tot = 0u, m_prev = 0u;
              for (uint32_t q = 0u; q < len_b; ++q) if (to[q] == pc) { ++m_tot; if (q < j) ++m_prev; }
              const uint64_t cf_p = glob_cnt[pc] - uint64_t(get_dcnt(pc));
              const int64_t c_new = int64_t(cf_p) + (int64_t(m_tot) - (pc == w ? 1 : 0)) * int64_t(f_w);
              const double pj_g = (N_new > 0ULL) ? ((double(c_new) + kUnigramEps) / Z_new) : inv_V;
              const uint64_t c_uni = uint64_t(pc == w ? 0u : cache.rt.uni_get(pc)) + uint64_t(m_tot) * uint64_t(h_src) + uint64_t(m_prev);
              double P_j = std::max(pj_g, kProbFloor);
              if (Z_cur > 0ULL) doc_cache::apply_layer<false>(P_j, nullptr, cfg, 0, f0, 0.0, double(Z_cur), double(U_cur), double(c_uni), false, 1u, cfg.u0);
              cost += fast_token_bits(P_j);
              ++Z_cur;
              if (c_uni == 0ULL) ++U_cur;
            }
            ds.gain += bits_00 - cost;
            if (h_src == 0u) {
              ds.cut_delta = int32_t(U_cur) - int32_t(qout.U0) - 1;
              for (uint32_t j = 0u; j < len_b; ++j) {
                const uint32_t pc = to[j];
                if (pc == w) continue;
                bool dup = false;
                for (uint32_t q = 0u; q < j; ++q) if (to[q] == pc) { dup = true; break; }
                if (dup) continue;
                uint32_t mult = 1u;
                for (uint32_t q = j + 1u; q < len_b; ++q) if (to[q] == pc) ++mult;
                act_push(pc, dci, mult);
              }
            }
          }
        }
        before_g = through_g;
        before_u = through_u;
        if (i == 0u) { if (L > 1u) cache.observe_first(w); }
        else (void)cache.rt.uni_get_and_inc(w);
      }
      wk.sum_r1 += doc_r1;
      wk.sum_r2 += doc_r2;
      for (auto& ds : dcands) {
        const uint32_t cid = ds.cid, w = unique[cid]->from[0], sh = uint32_t(unique[cid]->to.len - 1u);
        if (L > 1u) close_iv(ds, cache.rt.uni_get(w));
        wk.gain[cid] += ds.gain;
        double d_den_adj = 0.0, d_num_adj = 0.0;
        if (loo && N_fold > 0ULL) {
          const uint64_t H = glob_cnt[w], f_w = H - uint64_t(ds.hits);
          const double r1_oth = std::max(0.0, doc_r1 - ds.r1), r2_oth = std::max(0.0, doc_r2 - ds.r2);
          const double u_full = -double(uint64_t(sh) * H) / (Z_glob_full + double(uint64_t(sh) * H));
          const double u_doc = -double(uint64_t(sh) * f_w) / (Z_fold + double(uint64_t(sh) * f_w));
          d_den_adj = hessian_log_loss(u_doc * r1_oth, u_doc * u_doc * r2_oth) - hessian_log_loss(u_full * r1_oth, u_full * u_full * r2_oth);
          const double Zs_doc = Z_fold / (Z_fold + double(uint64_t(sh) * f_w)), Zs_full = Z_glob_full / (Z_glob_full + double(uint64_t(sh) * H));
          const auto& to = unique[cid]->to;
          for (uint32_t j = 0u; j < to.len; ++j) {
            const uint32_t pc = to[j];
            if (pc == w || std::find(to.begin(), to.begin() + j, pc) != to.begin() + j) continue;
            const double al = direct_v ? doc_w_alpha[pc] : (doc_w_alpha_fb.count(pc) ? doc_w_alpha_fb[pc] : 0.0);
            if (al <= 0.0) continue;
            const uint32_t mult = uint32_t(std::count(to.begin() + j, to.end(), pc));
            const double d_sub = double(uint64_t(mult) * H) * Zs_full - double(uint64_t(mult) * f_w) * Zs_doc;
            d_num_adj += al * d_sub * kInvLn2;
          }
        }
        auto& lk = locks[cid & 2047u];
        lk.lock();
        auto& ua = uaux[cid];
        ua.loc_r1 += ds.r1;
        ua.loc_r2 += ds.r2;
        ua.den_loo_adj += d_den_adj;
        ua.num_loo_adj += d_num_adj;
        ua.owner = (ua.owner == kNone32 || ua.owner == d) ? d : kShared32;
        lk.unlock();
      }
    }
  });
  double sum_r1 = 0.0, sum_r2 = 0.0;
  std::vector<BaseWordGradD> g_num(m.V);
  for (const auto& wk : workers) {
    sum_r1 += wk.sum_r1;
    sum_r2 += wk.sum_r2;
    for (size_t c = 0; c < K; ++c) out_uniq[c + 1] += wk.gain[c];
    for (uint32_t v = 0; v < m.V; ++v) { g_num[v].R1 += wk.g_num[v].R1; g_num[v].R2 += wk.g_num[v].R2; }
  }

  for (size_t c = 0; c < K; ++c) {
    const uint32_t w = unique[c]->from[0];
    const uint64_t H = glob_cnt[w];
    if (!H) continue;
    const auto& to = unique[c]->to;
    const uint32_t sh = uint32_t(to.len - 1u);
    const auto& ua = uaux[c];
    const double cR1 = std::max(0.0, sum_r1 - ua.loc_r1), cR2 = std::max(0.0, sum_r2 - ua.loc_r2);
    const double u_den = -double(uint64_t(sh) * H) / (Z_glob_full + double(uint64_t(sh) * H));
    const double dL_den = hessian_log_loss(u_den * cR1, u_den * u_den * cR2) + ua.den_loo_adj;
    const double Z_scale = Z_glob_full / (Z_glob_full + double(uint64_t(sh) * H));
    double dL_num = 0.0;
    for (uint32_t j = 0u; j < to.len; ++j) {
      const uint32_t pc = to[j];
      if (pc == w || std::find(to.begin(), to.begin() + j, pc) != to.begin() + j) continue;
      const uint32_t mult = uint32_t(std::count(to.begin() + j, to.end(), pc));
      const double d_num = double(uint64_t(mult) * H) * Z_scale;
      if (glob_cnt[pc] > 0ULL && g_num[pc].R1 > 0.0) {
        const double z = d_num / (double(glob_cnt[pc]) + kUnigramEps);
        dL_num += hessian_log_loss(z * g_num[pc].R1, z * z * g_num[pc].R2);
      }
      const auto& bz = uni_zero[pc];
      if (d_num > 0.0 && (!loo || ua.owner != bz.doc)) {
        if (bz.cnt > 0u) dL_num -= double(bz.cnt) * fast_log2_pos(1.0 + (bz.alpha_sum / double(bz.cnt)) * d_num);
        if (bz.lo_cnt > 0u) dL_num -= double(bz.lo_cnt) * fast_log2_pos(1.0 + (bz.lo_alpha_sum / double(bz.lo_cnt)) * d_num);
      }
    }
    out_uniq[c + 1] -= (dL_den + dL_num + ua.num_loo_adj);
  }
}

// ============================================================================
// [7] Session (std::variant State Machine) & C ABI (extern "C" ag_*)
// ============================================================================
struct Session {
  struct FittedState { std::unique_ptr<ModelBase> model; };
  struct PendingWords {
    BigVec<Word> flat_words;
    BigVec<Id> doc_lens;
  };

  std::variant<FittedState, PendingWords> state;
  Word vocab = 0;
  int threads = 1;
  std::optional<std::array<double, Discounts::n_param>> warm_params;
  std::mutex scores_mu, gains_mu;
  std::unordered_map<uint64_t, double> scores;

  void sync_model(const ModelBase& m) {
    warm_params = m.discounts.params;
    if (m.loo_inf_bits) {
      std::lock_guard<std::mutex> lk(scores_mu);
      scores[1] = *m.loo_inf_bits;
    }
  }

  Session(const Word* x, const Id* lengths, size_t n, Word v, unsigned nt)
      : vocab(v), threads(clamp_threads(int(nt))) {
    Documents packed(x, lengths, n);
    auto m = build_model_dispatch(packed, vocab, threads);
    sync_model(*m);
    state = FittedState{std::move(m)};
  }

  Session(std::unique_ptr<ModelBase> loaded, unsigned nt)
      : vocab(loaded->V), threads(clamp_threads(int(nt))) {
    loaded->threads = threads;
    sync_model(*loaded);
    state = FittedState{std::move(loaded)};
  }

  void save(const char* path, int32_t save_cache = -1, int32_t save_cls = -1) {
    auto& m = fitted();
    if (save_cache > 0) m.fit_cache();
    if (save_cls > 0) m.fit_cls();
    if (!m.save_model(path, save_cache != 0, save_cls != 0)) {
      throw std::runtime_error("failed to save AGMLE1 model");
    }
  }

  ModelBase& fitted() {
    if (auto* pend = std::get_if<PendingWords>(&state)) {
      Documents packed(pend->flat_words.data(), pend->doc_lens.data(), pend->doc_lens.size());
      auto m = build_model_dispatch(packed, vocab, threads, warm_params ? &*warm_params : nullptr);
      sync_model(*m);
      state = FittedState{std::move(m)};
    }
    return *std::get<FittedState>(state).model;
  }

  double training(Id order, bool loo, bool use_cache = false, bool use_cls = false) {
    auto& model = fitted();
    if (order == 1) use_cls = false;
    if (model.max_doc_len <= 1) use_cache = use_cls = false;
    // Keep the fitted LOO total separate: its floating-point reduction differs from a finite-order pass.
    const uint64_t key_order = order > model.max_doc_len ? model.max_doc_len + 1 : order;
    const uint64_t key = 8 * key_order + (use_cls ? 4ULL : 0ULL) + (use_cache ? 2ULL : 0ULL) + uint64_t(loo);
    {
      std::lock_guard<std::mutex> lk(scores_mu);
      if (auto it = scores.find(key); it != scores.end()) return it->second;
    }
    const double val = model.train_bits(order, loo, use_cache, use_cls);
    std::lock_guard<std::mutex> lk(scores_mu);
    return scores.emplace(key, val).first->second;
  }

  size_t apply(const Rule& rule) {
    for (Word w : rule.to) if (w >= kMaxVocab) throw std::invalid_argument("replacement token exceeds maximum vocabulary");
    const bool change = !(rule.from == rule.to);
    if (auto* fit = std::get_if<FittedState>(&state)) {
      auto& m = *fit->model;
      const uint64_t occurrences = m.match_count(rule.from.ptr, rule.from.len);
      if (!occurrences) return 0;
      if (!change) return m.nonoverlapping_count(rule, occurrences);
      PendingWords pend;
      Word new_vocab = vocab;
      const size_t hits = m.rewrite_flat(rule, true, pend.flat_words, pend.doc_lens, new_vocab);
      if (!hits) return 0;
      warm_params = m.discounts.params;
      state = std::move(pend);
      { std::lock_guard<std::mutex> lk(scores_mu); scores.clear(); }
      vocab = new_vocab;
      return hits;
    }
    auto& pend = std::get<PendingWords>(state);
    size_t hits = 0, off = 0;
    if (!change) {
      for (Id len : pend.doc_lens) {
        if (len >= rule.from.len) hits += rule.scan_slice(pend.flat_words.data() + off, len, [](size_t, size_t, bool) {});
        off += len;
      }
      return hits;
    }
    BigVec<Word> next_flat;
    next_flat.reserve(pend.flat_words.size());
    BigVec<Id> next_lens(pend.doc_lens.size());
    for (size_t d = 0; d < pend.doc_lens.size(); ++d) {
      const Id len = pend.doc_lens[d];
      const Word* src = pend.flat_words.data() + off;
      const size_t bef = next_flat.size();
      size_t h = 0;
      if (len >= rule.from.len) h = rule.scan_slice(src, len, [&](size_t a, size_t b, bool put_to) {
        next_flat.insert(next_flat.end(), src + a, src + b);
        if (put_to) next_flat.insert(next_flat.end(), rule.to.begin(), rule.to.end());
      });
      if (!h) next_flat.insert(next_flat.end(), src, src + len);
      const size_t new_len = next_flat.size() - bef;
      if (new_len > size_t(UINT32_MAX)) throw std::overflow_error("rewritten document length exceeds uint32_t limit");
      next_lens[d] = Id(new_len);
      hits += h;
      off += len;
    }
    if (hits) {
      pend.flat_words.swap(next_flat);
      pend.doc_lens.swap(next_lens);
      vocab = std::max(vocab, 1u + *std::max_element(rule.to.begin(), rule.to.end()));
      std::lock_guard<std::mutex> lk(scores_mu);
      scores.clear();
    }
    return hits;
  }

  void delta_bits(const std::vector<Rule>& rules, Id order, bool loo, bool exact, double* out,
                  bool use_cache = false, bool use_cls = false) {
    if (rules.empty()) return;
    auto& base = fitted();
    const Batch batch(rules, base);
    if (batch.unique.empty()) { std::fill_n(out, rules.size(), 0.0); return; }
    std::vector<double> uniq_gains(batch.unique.size() + 1, 0.0);
    auto* m32 = dynamic_cast<CompactModel<uint32_t>*>(&base);
    auto all_single_splits = [&](bool ban_w_in_b) {
      return std::all_of(batch.unique.begin(), batch.unique.end(), [&](const Rule* r) {
        return r->from.len == 1 && r->to.len >= 2 && r->to.len <= 256 &&
               (!ban_w_in_b || std::find(r->to.begin(), r->to.end(), r->from[0]) == r->to.end()) &&
               std::all_of(r->to.begin(), r->to.end(), [&](Word w) { return w < base.V; });
      });
    };
    if (!use_cache && order == 1) {
      auto run_u = [&](auto* cm) {
        const Unigram uni(*cm, loo);
        const auto schedule = loo ? batch.by_frequency() : std::vector<size_t>{};
        steal_chunks(batch.unique.size(), loo ? 1 : 32, cm->threads, [&](size_t k, int) {
          const size_t i = loo ? schedule[k] : k;
          uniq_gains[i + 1] = uni.gain(*cm, *batch.unique[i], batch.occurrences[i]);
        });
      };
      if (m32) run_u(m32);
      else run_u(dynamic_cast<CompactModel<uint64_t>*>(&base));
    } else if (use_cache && !exact && order == 1 && base.total_tokens > 0 && all_single_splits(false)) {
      base.fit_cache();
      if (m32) dispatch_unigram_cache_gains(*m32, batch.unique, loo, uniq_gains);
      else dispatch_unigram_cache_gains(*dynamic_cast<CompactModel<uint64_t>*>(&base), batch.unique, loo, uniq_gains);
    } else if (m32 && !exact && order == 0 && (loo || use_cache) && base.total_tokens > 0 &&
               base.stream_len() >= 4 && all_single_splits(!use_cache)) {
      if (use_cache) base.fit_cache();
      if (use_cls) base.fit_cls();
      std::shared_lock<std::shared_mutex> cls_lk(m32->cls_mu, std::defer_lock);
      if (use_cls) cls_lk.lock();
      std::lock_guard<std::mutex> glk(gains_mu);
      const bool cls = use_cls && m32->classes.enabled;
      double* gains = uniq_gains.data() + 1;
      if (use_cache || cls) PerturbTurboEngine<uint32_t, true>(*m32, cls).run(batch.unique, loo, use_cache, gains);
      else PerturbTurboEngine<uint32_t, false>(*m32, false).run(batch.unique, true, false, gains);
    } else {
      const bool eff_cls = use_cls && (order != 1u);
      if (use_cache) base.fit_cache();
      std::array<double, cls_mle::kNP> warm_cls = cls_mle::kInitTheta;
      if (eff_cls) {
        base.fit_cls();
        base.fill_cls_params(warm_cls.data());
      }
      const double before = training(order, loo, use_cache, eff_cls);
      const auto& warm = base.discounts.params;
      const auto warm_cache = base.cache_params;
      const size_t mem_cap = std::max<size_t>(1, (size_t(2) << 30) / 64 / std::max<size_t>(1, base.stream_len()));
      const auto schedule = batch.by_frequency();
      const size_t lanes = std::min({schedule.size(), mem_cap, size_t(threads)});
      // Nested pool calls run serially. Give large refits the pool if rules alone would leave half of it idle.
      const size_t outer = lanes * 2 <= size_t(threads) && base.stream_len() >= size_t(threads) * 16384 ? 1 : lanes;
      const int inner = outer == 1 ? threads : 1;
      std::atomic<size_t> next{0};
      parallel_for(outer, int(outer), [&](size_t, size_t, int) {
        BigVec<Word> wf;
        BigVec<Id> wl;
        for (size_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < schedule.size(); ) {
          const size_t i = schedule[k];
          Word nv = vocab;
          if (!base.rewrite_flat(*batch.unique[i], true, wf, wl, nv)) continue;
          Documents docs(wf.data(), wl.data(), wl.size());
          auto refit = build_model_dispatch(docs, nv, inner, &warm);
          if (eff_cls) refit->fit_cls(&warm_cls);
          if (use_cache) refit->fit_cache(&warm_cache);
          const double after = refit->train_bits(order, loo, use_cache, eff_cls);
          uniq_gains[i + 1] = before - after;
        }
      });
    }
    // Emit delta_bits = after - before (negative means fewer bits / better); canonicalize -0.0 to +0.0.
    for (size_t i = 0; i < batch.slot.size(); ++i) {
      const double delta = -uniq_gains[batch.slot[i]];
      out[i] = (delta == 0.0) ? 0.0 : delta;
    }
  }
};

template <class F> const char* checked(F f) noexcept {
  static thread_local std::string error;
  try { f(); return nullptr; } catch (const std::exception& e) { error = e.what(); return error.c_str(); }
}

}  // namespace ag

extern "C" {

AG_API const char* ag_new(const uint32_t* x, const uint32_t* lengths, size_t n, uint32_t v,
                          unsigned threads, ag::Session** result) {
  return ag::checked([&] {
    if (!result || (n > 0 && !lengths)) throw std::invalid_argument("null pointer argument");
    if (n > 0 && !x && std::any_of(lengths, lengths + n, [](uint32_t l) { return l > 0; }))
      throw std::invalid_argument("null token buffer");
    *result = new ag::Session(x, lengths, n, v, threads);
  });
}

AG_API void ag_free(ag::Session* s) { delete s; }

AG_API const char* ag_bits(ag::Session* s, const uint32_t* x, const uint32_t* lengths, size_t n,
                           uint32_t order, bool loo, bool use_cache, bool use_cls,
                           double* output, double* total) {
  return ag::checked([&] {
    if (!s || !total) throw std::invalid_argument("null pointer argument");
    if (lengths && n > 0 && !x && std::any_of(lengths, lengths + n, [](uint32_t l) { return l > 0; }))
      throw std::invalid_argument("null token buffer");
    *total = lengths ? s->fitted().eval_bits(x, lengths, n, order, loo, use_cache, use_cls, output)
                     : s->training(order, loo, use_cache, use_cls);
  });
}

AG_API const char* ag_next_probs(ag::Session* s, const uint32_t* prefix, size_t prefix_len,
                                 uint32_t order, bool use_cache, bool use_cls, double* out_probs) {
  return ag::checked([&] {
    if (!s || !out_probs || (prefix_len > 0 && !prefix)) throw std::invalid_argument("null pointer argument");
    s->fitted().next_probs(prefix, prefix_len, order, use_cache, use_cls, out_probs);
  });
}

AG_API const char* ag_generate(ag::Session* s, const uint32_t* prefix, size_t prefix_len,
                               size_t max_tokens, uint32_t order, double temperature,
                               int64_t eos_token, uint64_t seed, bool use_cache, bool use_cls,
                               uint32_t* out_tokens, size_t* out_len) {
  return ag::checked([&] {
    if (!s || !out_len || (prefix_len > 0 && !prefix) || (max_tokens > 0 && !out_tokens))
      throw std::invalid_argument("null pointer argument");
    *out_len = s->fitted().generate(prefix, prefix_len, max_tokens, order, temperature, eos_token,
                                    seed, use_cache, use_cls, out_tokens);
  });
}

AG_API const char* ag_base_params(ag::Session* s, double* out) {
  return ag::checked([&] {
    if (!s || !out) throw std::invalid_argument("null pointer argument");
    const auto& p = s->fitted().discounts.params;
    std::copy(p.begin(), p.end(), out);
  });
}

AG_API size_t ag_num_base_params() { return ag::Discounts::n_param; }

AG_API const char* ag_cache_params(ag::Session* s, double* out) {
  return ag::checked([&] {
    if (!s || !out) throw std::invalid_argument("null pointer argument");
    auto& m = s->fitted();
    m.fit_cache();
    std::copy(m.cache_params.begin(), m.cache_params.end(), out);
  });
}

AG_API size_t ag_num_cache_params() { return ag::doc_cache::kNP; }

AG_API const char* ag_cls_params(ag::Session* s, double* out) {
  return ag::checked([&] {
    if (!s || !out) throw std::invalid_argument("null pointer argument");
    s->fitted().fill_cls_params(out);
  });
}

AG_API size_t ag_num_cls_params() { return ag::cls_mle::kNP; }

AG_API const char* ag_cls_labels(ag::Session* s, uint8_t* out) {
  return ag::checked([&] {
    if (!s || !out) throw std::invalid_argument("null pointer argument");
    s->fitted().fill_cls_labels(out);
  });
}

AG_API const char* ag_replace(ag::Session* s, const uint32_t* a, size_t n,
                              const uint32_t* b, size_t m, size_t* hits) {
  return ag::checked([&] {
    if (!s || !hits || (n > 0 && !a) || (m > 0 && !b)) throw std::invalid_argument("null pointer argument");
    *hits = s->apply(ag::Rule(a, n, b, m));
  });
}

AG_API const char* ag_delta_bits(ag::Session* s, const uint32_t* ids, const uint32_t* offsets,
                                 size_t nr, uint32_t order, bool loo, bool use_cache, bool use_cls,
                                 bool exact, double* out) {
  return ag::checked([&] {
    if (!s || (nr > 0 && (!ids || !offsets || !out))) throw std::invalid_argument("null pointer argument");
    if (nr > UINT32_MAX / 2) throw std::invalid_argument("too many replacement rules");
    std::vector<ag::Rule> rules;
    rules.reserve(nr);
    for (size_t i = 0; i < nr; ++i) {
      const auto* p = offsets + 2 * i;
      if (p[0] >= p[1] || p[1] >= p[2]) throw std::invalid_argument("invalid replacement offsets");
      rules.emplace_back(ids + p[0], p[1] - p[0], ids + p[1], p[2] - p[1]);
    }
    s->delta_bits(rules, order, loo, exact, out, use_cache, use_cls);
  });
}

AG_API const char* ag_save(ag::Session* s, const char* path, int32_t save_cache, int32_t save_cls) {
  return ag::checked([&] {
    if (!s || !path || !*path) throw std::invalid_argument("invalid save arguments");
    if (save_cache < -1 || save_cache > 1 || save_cls < -1 || save_cls > 1) {
      throw std::invalid_argument("save_cache and save_cls must be -1, 0, or 1");
    }
    s->save(path, save_cache, save_cls);
  });
}

AG_API const char* ag_load(const char* path, uint32_t n_threads, bool verify,
                           ag::Session** out_h, uint32_t* out_V, size_t* out_N) {
  return ag::checked([&] {
    if (!path || !*path || !out_h) throw std::invalid_argument("invalid load arguments");
    auto m = ag::load_model_dispatch(path, ag::clamp_threads(int(n_threads)), verify);
    if (out_V) *out_V = m->V;
    if (out_N) *out_N = static_cast<size_t>(m->total_tokens);
    *out_h = new ag::Session(std::move(m), n_threads);
  });
}

}  // extern "C"
