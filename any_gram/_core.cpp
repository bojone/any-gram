// _core.cpp — Single-File Production Engine for any-gram 0.2.0
//
// Section Map (exact line ranges):
//   [1]  L80-410      Foundations, Math, Parallel, Locks, BigAlloc, ZeroBuf
//   [1b] L411-1349    ANYGRAM2 SectionTable I/O, xxHash64, mmap, Containers, Maps & Documents
//   [2]  L1350-2997   Parallel Repeat-Only Suffix Index (EdgeStore, Hot/Cold Nodes, PackedRep)
//   [3]  L2998-3066   84-Param 4-Bin Discounts & Base Layer Helpers
//   [4]  L3067-3397   Online Document-Prefix Cache (PatriciaTrie, Split/Bridge for Turbo)
//   [4b] L3398-4318   408-Param Hierarchical Gated Model & One-Pass Stationary Calibration
//   [5]  L4319-8767   ModelBase, CompactModel, Unified EdgeAccel, Gated Scoring/ntp/gen & build_model
//   [6]  L8768-18446  Perturbation Foundations & PerturbTurboEngine (Wavefront, General p->q, 4 Emit -> 3 Settle)
//   [7]  L18447-18962 Session (std::variant State Machine) & C ABI (extern "C" ag_*)
//
// Training uses the full leave-one-document-out objective. Floating-point reductions may vary.
//
// Explicit states occupy [0, n_states), followed by pairs of end positions, then leaves.
// Both index widths split the explicit states into hot and cold segments; the hot sentinel
// marks the end of their edge array. Edge width is independent of position width.
//
// A batch of replacement rules shares the original training counts. The unbounded-order
// fast path freezes the fitted gates. Unsupported batches use per-rule refits.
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
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <pthread.h>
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
#if defined(__linux__) && defined(__GLIBC__) && (!defined(AG_PART) || AG_PART == 4)
static struct AgMallocTuner {
  AgMallocTuner() noexcept {
    ::mallopt(M_ARENA_MAX, 4);
    ::mallopt(M_MMAP_THRESHOLD, 131072);
    ::mallopt(M_TRIM_THRESHOLD, 65536);
  }
} g_ag_malloc_tuner;
#endif

// ============================================================================
// [1] Foundations, Math, Parallel, Locks, BigAlloc, ZeroBuf
// ============================================================================
using Id = uint32_t;
using Word = uint32_t;
using D3 = std::array<double, 3>;
constexpr double kUnigramEps = 1e-4;
// A narrow node dedicates two frequency bits to flags and uses a signed length in walks.
constexpr size_t kNarrowLengthMax = INT32_MAX, kNarrowOccLimit = size_t(1) << 30;
constexpr double kLn2 = 0.693147180559945309417232121458176568, kInvLn2 = 1.442695040888963407359924681001892137, kProbFloor = 1e-300;
constexpr uint32_t kMaxVocab = (1u << 23) - 1, kNone32 = UINT32_MAX, kShared32 = UINT32_MAX - 1;
static inline double token_bits(double p) {
  if (__builtin_expect(p >= 1.0, 0)) return 0.0;
  if (__builtin_expect(p <= kProbFloor, 0)) return 996.578428466208704361;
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
  const double neg = -(double(e) + (2.0 * kInvLn2 * f) * s);
  return neg > 0.0 ? neg : 0.0;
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
    ::pthread_atfork(nullptr, nullptr, &PoolHolder::on_child);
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
    if (__builtin_expect(!flag.exchange(1u, std::memory_order_acquire), 1)) return;
    lock_slow();
  }

  [[gnu::noinline]] void lock_slow() noexcept {
    for (;;) {
      for (uint32_t spins = 0; spins < 64u; ++spins) {
        if (!flag.load(std::memory_order_relaxed)) {
          if (!flag.exchange(1u, std::memory_order_acquire)) return;
        }
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#elif defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#endif
      }
      std::this_thread::yield();
    }
  }

  inline void unlock() noexcept { flag.store(0u, std::memory_order_release); }
};

constexpr size_t kBigMmapThresh = 1u << 20;
inline void* mmap_anon_hp(size_t bytes) {
  void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) throw std::bad_alloc();
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  ::madvise(p, bytes, MADV_HUGEPAGE);
#endif
  return p;
}

template <typename T> struct BigAlloc {
  using value_type = T;
  static constexpr size_t kThreshold = kBigMmapThresh;
  BigAlloc() = default;
  template <typename U> BigAlloc(const BigAlloc<U>&) noexcept {}
  T* allocate(size_t n) {
    if (n > SIZE_MAX / sizeof(T)) throw std::bad_alloc();
    const size_t bytes = n * sizeof(T);
    return bytes < kThreshold ? std::allocator<T>{}.allocate(n) : static_cast<T*>(mmap_anon_hp(bytes));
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

  T* ptr = nullptr;
  size_t len = 0;
  bool mapped = false;
  ZeroBuf() = default;
  ~ZeroBuf() { reset(); }
  ZeroBuf(const ZeroBuf&) = delete;
  ZeroBuf& operator=(const ZeroBuf&) = delete;
  ZeroBuf(ZeroBuf&& o) noexcept : ptr(std::exchange(o.ptr, nullptr)), len(std::exchange(o.len, 0)), mapped(std::exchange(o.mapped, false)) {}
  ZeroBuf& operator=(ZeroBuf&& o) noexcept {
    if (this != &o) { reset(); std::swap(ptr, o.ptr); std::swap(len, o.len); std::swap(mapped, o.mapped); }
    return *this;
  }
  inline bool empty() const { return len == 0; }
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
    if (bytes >= kBigMmapThresh) {
      ptr = static_cast<T*>(mmap_anon_hp(bytes));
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
inline void madvise_dontneed_bytes([[maybe_unused]] void* base, [[maybe_unused]] size_t byte_lo,
                                   [[maybe_unused]] size_t byte_hi) {
#if defined(__linux__) && defined(MADV_DONTNEED)
  if (!base || byte_hi <= byte_lo) return;
  static const uintptr_t kPage = [] {
    const long ps = ::sysconf(_SC_PAGESIZE);
    return (ps > 0 && (ps & (ps - 1)) == 0) ? static_cast<uintptr_t>(ps) : uintptr_t(4096);
  }();
  const uintptr_t p = reinterpret_cast<uintptr_t>(base);
  const uintptr_t a0 = (p + byte_lo + kPage - 1) & ~(kPage - 1);
  const uintptr_t a1 = (p + byte_hi) & ~(kPage - 1);
  if (a1 > a0) ::madvise(reinterpret_cast<void*>(a0), a1 - a0, MADV_DONTNEED);
#endif
}

template <typename T>
inline void madvise_dontneed_inner(BigVec<T>& v, size_t lo, size_t hi) {
  if (hi > lo && v.size() * sizeof(T) >= kBigMmapThresh) madvise_dontneed_bytes(v.data(), lo * sizeof(T), hi * sizeof(T));
}

template <typename T>
inline void madvise_dontneed_inner(ZeroBuf<T>& v, size_t lo, size_t hi) {
  if (hi > lo && v.mapped) madvise_dontneed_bytes(v.data(), lo * sizeof(T), hi * sizeof(T));
}

// ============================================================================
// [1b] ANYGRAM2 SectionTable I/O, xxHash64, mmap, Containers, Maps & Documents
// ============================================================================
constexpr char kAgmleMagic[8] = {'A', 'N', 'Y', 'G', 'R', 'A', 'M', '2'};
constexpr uint32_t kAgmleVersion = 1u, kFormatFlatMmap = 0u;
constexpr uint8_t kLayoutNarrow = 0u, kLayoutWide = 1u;
constexpr uint8_t kFlagHasLooInf = 1u << 0, kFlagHasDeg1Inline = 1u << 1, kFlagHasCompactSeq = 1u << 2,
                  kFlagHasFlat24 = 1u << 3, kFlagHasDocCache = 1u << 4, kFlagHasChecksum = 1u << 5,
                  kFlagHasColdNodes = 1u << 6;
constexpr size_t kBlobAlign = 64, kHashBlock = 1ULL << 20, kMaxSections = 256;
constexpr size_t blob_pad64(size_t bytes) { return (kBlobAlign - (bytes & (kBlobAlign - 1))) & (kBlobAlign - 1); }
constexpr uint32_t sec_tag(uint32_t grp, uint32_t id, bool opt = false) {
  return (uint32_t(opt) << 31) | (grp << 8) | id;
}

constexpr uint32_t kSecFlatNodes = sec_tag(0, 0), kSecEdges = sec_tag(0, 1), kSecOvIdx = sec_tag(0, 2), kSecOvVal = sec_tag(0, 3);
constexpr uint32_t kSecPair2 = sec_tag(0, 4), kSecCorpusMain = sec_tag(0, 5), kSecCorpusAux = sec_tag(0, 6);
constexpr uint32_t kSecRootTrans = sec_tag(0, 7), kSecRootCs = sec_tag(0, 8), kSecRootOcc = sec_tag(0, 9), kSecDocStarts = sec_tag(0, 10);
constexpr uint32_t kSecLinkHi = sec_tag(0, 11);
constexpr uint32_t kSecColdNodes = sec_tag(1, 0), kSecColdEdgeBase = sec_tag(1, 1), kSecDocCache = sec_tag(2, 0, true);
struct SectionEntry {
  uint32_t tag, elem_bytes;
  uint64_t count, offset;
};
static_assert(sizeof(SectionEntry) == 24);

enum class EdgeMode : uint8_t {
  Raw8 = 0, Pack20_28 = 1, Pack16_32 = 2, Pack10_30 = 3,
  Pack15_33 = 4, Pack16_40 = 5, Pack20_36 = 6, Pack10_38 = 7, Pack17_31 = 8
};
constexpr uint8_t kMaxEdgeMode = static_cast<uint8_t>(EdgeMode::Pack17_31);
enum class EdgeSpec : uint8_t { Runtime = 0, Pack20_28 = 1, Pack10_30 = 2 };

struct EdgeLayout {
  uint8_t width, dst_bits, lsh, s_key;
  uint64_t dmask, vmask;
  constexpr EdgeLayout(uint8_t bytes, uint8_t bits)
      : width(bytes), dst_bits(bits), lsh(64 - 8 * bytes), s_key(lsh + bits),
        dmask((1ULL << bits) - 1), vmask(UINT64_MAX >> lsh) {}
};

// Indexed by the on-disk EdgeMode. Raw8 uses the index-specific EdgePack instead.
constexpr EdgeLayout kEdgeLayout[] = {
  {8, 0}, {6, 28}, {6, 32}, {5, 30}, {6, 33}, {7, 40}, {7, 36}, {6, 38}, {6, 31}
};
static_assert(std::size(kEdgeLayout) == kMaxEdgeMode + 1);
constexpr const EdgeLayout& edge_layout(EdgeMode m) { return kEdgeLayout[uint8_t(m)]; }

template <typename Fn> inline decltype(auto) dispatch_edge_mode(EdgeMode m, Fn&& fn) {
  switch (m) {
    case EdgeMode::Pack20_28: return fn(std::integral_constant<EdgeMode, EdgeMode::Pack20_28>{});
    case EdgeMode::Pack10_30: return fn(std::integral_constant<EdgeMode, EdgeMode::Pack10_30>{});
    case EdgeMode::Pack16_32: return fn(std::integral_constant<EdgeMode, EdgeMode::Pack16_32>{});
    case EdgeMode::Pack17_31: return fn(std::integral_constant<EdgeMode, EdgeMode::Pack17_31>{});
    case EdgeMode::Pack15_33: return fn(std::integral_constant<EdgeMode, EdgeMode::Pack15_33>{});
    case EdgeMode::Pack16_40: return fn(std::integral_constant<EdgeMode, EdgeMode::Pack16_40>{});
    case EdgeMode::Pack20_36: return fn(std::integral_constant<EdgeMode, EdgeMode::Pack20_36>{});
    case EdgeMode::Pack10_38: return fn(std::integral_constant<EdgeMode, EdgeMode::Pack10_38>{});
    default:                  return fn(std::integral_constant<EdgeMode, EdgeMode::Raw8>{});
  }
}

inline bool edge_mode_fits(EdgeMode m, uint32_t V, uint64_t bound) {
  if (m == EdgeMode::Raw8) return true;
  if (uint8_t(m) > kMaxEdgeMode) return false;
  const auto& layout = edge_layout(m);
  return V < (1ULL << (64 - layout.s_key)) && bound <= layout.dmask + 1;
}

inline EdgeMode select_edge_mode(uint32_t V, size_t bound) {
  for (EdgeMode mode : {EdgeMode::Pack10_30, EdgeMode::Pack20_28, EdgeMode::Pack16_32,
                        EdgeMode::Pack17_31, EdgeMode::Pack15_33, EdgeMode::Pack10_38,
                        EdgeMode::Pack16_40, EdgeMode::Pack20_36}) {
    if (edge_mode_fits(mode, V, bound)) return mode;
  }
  return EdgeMode::Raw8;
}

constexpr uint8_t edge_byte_width(EdgeMode m) { return edge_layout(m).width; }
constexpr size_t edge_pad_bytes(EdgeMode m) { return 8u - edge_byte_width(m); }
inline uint64_t load_u64_unaligned(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
inline void store_u48_ptr(uint8_t* dst, uint64_t v) { std::memcpy(dst, &v, 6); }

inline uint64_t load_packed_edge(EdgeMode m, const uint8_t* p, size_t idx) {
  const uint8_t mi = uint8_t(m);
  return load_u64_unaligned(p + size_t(kEdgeLayout[mi].width) * idx) & kEdgeLayout[mi].vmask;
}

inline void store_packed_edge(EdgeMode m, uint8_t* p, size_t idx, uint64_t v) {
  const size_t width = edge_byte_width(m);
  uint8_t* dst = p + width * idx;
  if (width == 6) store_u48_ptr(dst, v);
  else if (width == 7) std::memcpy(dst, &v, 7);
  else std::memcpy(dst, &v, 5);
}

inline uint64_t pack_packed_edge(EdgeMode m, uint32_t tok, uint64_t dst) {
  const uint8_t mi = uint8_t(m);
  return (uint64_t(tok) << kEdgeLayout[mi].dst_bits) | (dst & kEdgeLayout[mi].dmask);
}

constexpr uint32_t tok_of_packed_raw(EdgeMode m, uint64_t raw64) {
  const auto& lay = edge_layout(m);
  return uint32_t((raw64 << lay.lsh) >> lay.s_key);
}

constexpr uint64_t dst_u64_of_packed_raw(EdgeMode m, uint64_t raw64) {
  return raw64 & edge_layout(m).dmask;
}

template <typename IdxT> constexpr IdxT dst_of_packed_raw(EdgeMode m, uint64_t raw64) {
  return static_cast<IdxT>(dst_u64_of_packed_raw(m, raw64));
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
  uint8_t flat_bytes, node_layout;
  uint32_t V;
  double eps;
  uint64_t total_tokens, n_docs, n_states, n_pair2, corpus_len, tot_c1, n_inline;
  double loo_inf_bits, discounts[84];
  uint64_t checksum;
  uint64_t n_sections;
  uint64_t reserved64[6];
};
static_assert(sizeof(AgmleHeader) == 832 && (sizeof(AgmleHeader) % kBlobAlign) == 0);

struct ByteSeg {
  uint64_t off;
  const char* data;
  size_t len;
};

inline uint64_t hash_agmle_parallel(const AgmleHeader& hdr, const ByteSeg* segs, size_t n_segs, uint64_t data_len, int n_threads) {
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
  MMapFile(MMapFile&& o) noexcept : addr(std::exchange(o.addr, nullptr)), size(std::exchange(o.size, 0)), fd(std::exchange(o.fd, -1)) {}
  MMapFile& operator=(MMapFile&& o) noexcept {
    if (this != &o) { close(); addr = std::exchange(o.addr, nullptr); size = std::exchange(o.size, 0); fd = std::exchange(o.fd, -1); }
    return *this;
  }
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
  void resize(size_t n) { storage.resize(n); reset_owned(); }
  void release() { BigVec<T>().swap(storage); ptr = nullptr; len = 0; mapped = false; }
  void borrow(const T* p, size_t n) { BigVec<T>().swap(storage); ptr = p; len = n; mapped = true; }
  void swap(MappedVec& o) noexcept {
    storage.swap(o.storage);
    std::swap(ptr, o.ptr);
    std::swap(len, o.len);
    std::swap(mapped, o.mapped);
  }

  inline size_t size() const { return len; } inline bool empty() const { return len == 0; }
  inline const T* data() const { return ptr; } inline T* mut_data() { return storage.data(); }
  inline const T& operator[](size_t i) const { return ptr[i]; } inline T& mut(size_t i) { return storage[i]; }
  inline const T& back() const { return ptr[len - 1]; }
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
  static std::atomic<uint64_t> tmp_seq{0};
  const std::string tmp_path = std::string(path) + ".tmp." + std::to_string(::getpid()) + "." +
                               std::to_string(tmp_seq.fetch_add(1, std::memory_order_relaxed));
  const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) return false;
  constexpr size_t hdr_bytes = sizeof(AgmleHeader), kChunkBytes = 32ULL << 20, kWindow = 128ULL << 20;
  static const char kZero64[64] = {};
  const size_t tab_bytes = secs.size() * sizeof(SectionEntry), tab_pad = blob_pad64(tab_bytes);
  std::vector<SectionEntry> entries(secs.size());
  uint64_t off = hdr_bytes + tab_bytes + tab_pad;
  for (size_t i = 0; i < secs.size(); ++i) {
    entries[i] = {secs[i].tag, secs[i].elem_bytes, secs[i].count, off};
    off += secs[i].bytes + blob_pad64(secs[i].bytes);
  }

  std::vector<ByteSeg> chunks{{0, reinterpret_cast<const char*>(&hdr), hdr_bytes}};
  chunks.reserve(secs.size() * 2 + 8);
  std::vector<ByteSeg> hsegs;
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
  if (io_ok.load() && closed && ::rename(tmp_path.c_str(), path) == 0) return true;
  ::unlink(tmp_path.c_str());
  return false;
}

template <typename PosT, typename ValT = uint32_t> struct OvTable {
  MappedVec<PosT> idx;
  MappedVec<ValT> val;
  bool empty() const { return idx.empty(); }
  size_t size() const { return idx.size(); }
  inline ValT get(PosT key) const {
    return __builtin_expect(!val.empty(), 1) ? val[bsearch_le(idx.data(), idx.size(), key)] : ValT(0);
  }

  bool validate(size_t n_lim, uint32_t shift, uint32_t last_field) const {
    const uint32_t mask = (1u << shift) - 1u;
    if (idx.size() != val.size()) return false;
    for (size_t i = 0; i < idx.size(); ++i) {
      if (size_t(idx[i] >> shift) >= n_lim || (idx[i] & mask) > last_field) return false;
      if (i && idx[i] <= idx[i - 1]) return false;
    }
    return true;
  }
};

template <typename SmallT, typename IdxT, typename ValT = uint32_t> struct CompactArr {
  static constexpr SmallT kOv = std::numeric_limits<SmallT>::max();
  BigVec<SmallT> lo;
  OvTable<IdxT, ValT> ov;
  void resize(size_t n) { lo.resize(n); }
  inline bool is_ov(size_t i) const { return lo[i] == kOv; }
  inline uint64_t get(size_t i) const {
    const SmallT x = lo[i];
    if constexpr (sizeof(SmallT) == sizeof(ValT)) return uint64_t(x);
    else return __builtin_expect(x != kOv, 1) ? uint64_t(x) : uint64_t(ov.get(static_cast<IdxT>(i)));
  }

  static inline SmallT pack(size_t i, uint64_t val, [[maybe_unused]] std::vector<std::pair<IdxT, ValT>>& ov_out) {
    if constexpr (sizeof(SmallT) == sizeof(ValT)) return static_cast<SmallT>(val);
    else if (val < uint64_t(kOv)) return static_cast<SmallT>(val);
    else { ov_out.emplace_back(static_cast<IdxT>(i), static_cast<ValT>(val)); return kOv; }
  }

  inline void set_direct(size_t i, uint64_t val, std::vector<std::pair<IdxT, ValT>>& ov_out) {
    lo[i] = pack(i, val, ov_out);
  }

  void build_ov(std::vector<std::pair<IdxT, ValT>>& all) {
    if (all.empty()) return;
    std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    ov.idx.resize(all.size());
    ov.val.resize(all.size());
    IdxT* ip = ov.idx.mut_data();
    ValT* vp = ov.val.mut_data();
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

  inline uint32_t at(size_t pos) const {
    switch (mode) {
      case 0: return uint32_t(d8[pos]);
      case 2: return uint32_t(d16[pos]);
      case 3: return uint32_t(d16[pos]) | (uint32_t((hi1[pos >> 6] >> (pos & 63)) & 1ULL) << 16);
      case 5: { const uint8_t x = d8[pos]; return x == sep_code ? sep_val : uint32_t(x); }
      default: return uint32_t(d16[pos]) | (uint32_t(hi8[pos]) << 16);
    }
  }
  inline void prefetch_at(size_t pos) const {
    if (is_byte_mode()) { __builtin_prefetch(d8.data() + pos, 0, 1); return; }
    __builtin_prefetch(d16.data() + pos, 0, 1);
    if (mode == 3) __builtin_prefetch(hi1.data() + (pos >> 6), 0, 1);
    else if (mode == 4) __builtin_prefetch(hi8.data() + pos, 0, 1);
  }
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

  std::vector<Entry> tab;
  std::vector<uint32_t> used;
  uint32_t mask = 0, shift = 32, cnt = 0, gen_base = 0, small_streak = 0;
  OpenHashTable() { if constexpr (PreAlloc) init(InitCap); }
  void init(uint32_t cap = InitCap) {
    tab.assign(cap, Entry{K(0), 0u});
    used.clear();
    if constexpr (!UseGen && PreAlloc) used.reserve(cap / 2u);
    mask = cap - 1u;
    shift = 32u - static_cast<uint32_t>(__builtin_ctz(cap));
    cnt = 0;
    gen_base = 0;
    small_streak = 0;
  }

  inline uint32_t probe(K k, bool& hit) const {
    const Entry* __restrict__ tp = tab.data();
    const uint32_t base = UseGen ? gen_base : 0u, m = mask;
    uint32_t i = UseGen ? (flat_hash32(k) >> shift) : (flat_hash32(k) & m);
    while (tp[i].val > base) {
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
      // Dense one-based IDs occupy (gen_base, gen_base + cnt]. A grow rebases them to zero.
      gen_base += cnt;
      if (gen_base > UINT32_MAX - mask) { std::memset(tab.data(), 0, tab.size() * sizeof(Entry)); gen_base = 0; }
    } else if (mask) {
      if (tab.size() > InitCap && used.size() * 8 < tab.size()) {
        if (++small_streak >= 2u) {
          uint32_t ncap = InitCap;
          while (ncap < tab.size() / 2u && uint64_t(used.size()) * 4ULL > ncap) ncap <<= 1;
          if (tab.capacity() >= size_t(ncap) * 4u && tab.capacity() * sizeof(Entry) > 65536u) {
            std::vector<Entry>().swap(tab);
            std::vector<uint32_t>().swap(used);
          }
          init(ncap);
          return;
        }
      } else {
        small_streak = 0;
      }
      if (used.size() * 8 < tab.size()) for (uint32_t i : used) tab[i].val = 0u;
      else std::memset(tab.data(), 0, tab.size() * sizeof(Entry));
      used.clear();
    }
    cnt = 0;
  }

  void grow() {
    if (tab.size() >= (1ULL << 31)) throw std::overflow_error("OpenHashTable capacity exceeded");
    const uint32_t ncap = tab.empty() ? InitCap : static_cast<uint32_t>(tab.size() * 2), base = UseGen ? gen_base : 0u;
    auto old = std::move(tab);
    init(ncap);
    for (const auto& e : old) if (e.val > base) {
      bool dummy;
      const uint32_t i = probe(e.key, dummy);
      if constexpr (UseGen) tab[i] = Entry{e.key, e.val - base};
      else { tab[i] = e; used.push_back(i); }
      ++cnt;
    }
  }

  inline uint32_t get(K k) const {
    if constexpr (!PreAlloc) if (!mask) return 0u;
    bool hit;
    const uint32_t i = probe(k, hit);
    return hit ? tab[i].val - (UseGen ? gen_base : 0u) : 0u;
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
  inline uint32_t get_or_insert(K k, bool& inserted) {
    static_assert(UseGen);
    if (__builtin_expect(!mask, 0)) init();
    bool hit;
    uint32_t i = probe(k, hit);
    if (hit) { inserted = false; return tab[i].val - gen_base; }
    if (__builtin_expect((uint64_t(cnt) + 1ULL) * 10ULL > (uint64_t(mask) + 1ULL) * 6ULL, 0)) {
      grow();
      i = probe(k, hit);
    }
    tab[i] = Entry{k, gen_base + ++cnt};
    inserted = true;
    return cnt;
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
  static constexpr auto t = [] { std::array<double, 2049> a{}; for (uint32_t i = 1; i <= 2048; ++i) a[i] = 1.0 / double(i); return a; }();
  return t.data();
}

template <typename T> static inline double fast_inv_count(T x) {
  return __builtin_expect(uint64_t(x) <= 2048ULL, 1) ? inv2049_tbl()[x] : (1.0 / double(x));
}

struct Affine {
  double direct = 0.0, keep = 1.0;
  inline void append(double a, double b) { direct += keep * a; keep *= b; }
  inline void append(const Affine& o) { direct += keep * o.direct; keep *= o.keep; }
  inline void append_interval(double prod, uint32_t deg, bool hit) {
    if (hit) direct += keep * ((1.0 - prod) * fast_inv_count(deg));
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

  bool length_overflows(size_t len, uint64_t hits) const {
    return to.len > from.len && hits > (UINT32_MAX - len) / (to.len - from.len);
  }

  bool may_overflow(size_t len, uint64_t occurrences = UINT64_MAX) const {
    return to.len > from.len && length_overflows(len, std::min<uint64_t>(occurrences, len / from.len));
  }

  Id rewritten_length(size_t len, size_t hits) const {
    if (length_overflows(len, hits)) throw std::overflow_error("rewritten document length exceeds uint32_t limit");
    return Id(len - hits * from.len + hits * to.len);
  }

  template <typename TokT> size_t count_slice(const TokT* src, size_t len) const {
    if (from.len != 1) return scan_slice(src, len, [](size_t, size_t, bool) {});
    if (from[0] > std::numeric_limits<TokT>::max()) return 0;
    return size_t(std::count(src, src + len, static_cast<TokT>(from[0])));
  }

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
// [2] Parallel Repeat-Only Suffix Index (EdgeStore, Hot/Cold Nodes, PackedRep)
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
  size_t size() const { return n_edges; }
  inline void set_edge(size_t idx, uint32_t w, IdxT dst) {
    if (mode != EdgeMode::Raw8) store_packed_edge(mode, e6.mut_data(), idx, pack_packed_edge(mode, w, uint64_t(dst)));
    else e8.mut(idx) = EdgePack<IdxT>::pack(w, dst);
  }

  inline uint32_t tok_at(size_t idx) const {
    return mode != EdgeMode::Raw8 ? tok_of_packed_raw(mode, load_u64_unaligned(e6.data() + size_t(edge_byte_width(mode)) * idx))
                                  : EdgePack<IdxT>::tok_of(e8[idx]);
  }
  inline uint64_t dst_u64_at(size_t idx) const {
    return mode != EdgeMode::Raw8 ? dst_u64_of_packed_raw(mode, load_u64_unaligned(e6.data() + size_t(edge_byte_width(mode)) * idx))
                                  : uint64_t(EdgePack<IdxT>::dst_of(e8[idx]));
  }
  inline IdxT dst_at(size_t idx) const { return static_cast<IdxT>(dst_u64_at(idx)); }
  template <EdgeMode EM, bool WantIdx>
  static inline std::conditional_t<WantIdx, uint64_t, IdxT> find_impl(
      const uint8_t* p6, const uint64_t* p8, uint64_t lo, uint64_t hi, uint32_t w, IdxT* out_dst = nullptr) {
    constexpr bool is_pk = (EM != EdgeMode::Raw8);
    constexpr size_t stride = is_pk ? size_t(edge_layout(EM).width) : 8u;
    constexpr int lsh = is_pk ? edge_layout(EM).lsh : 0;
    constexpr int sh = is_pk ? edge_layout(EM).dst_bits : EdgePack<IdxT>::TOK_SHIFT;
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

  template <bool WantIdx>
  inline std::conditional_t<WantIdx, uint64_t, IdxT> find_runtime(uint64_t lo, uint64_t hi, uint32_t w, IdxT* out_dst = nullptr) const {
    return dispatch_edge_mode(mode, [&](auto t) { return find_impl<decltype(t)::value, WantIdx>(e6.data(), e8.data(), lo, hi, w, out_dst); });
  }

  template <EdgeSpec ES, bool WantIdx>
  inline std::conditional_t<WantIdx, uint64_t, IdxT> find_spec(uint64_t lo, uint64_t hi, uint32_t w, IdxT* out_dst = nullptr) const {
    if constexpr (ES == EdgeSpec::Pack20_28) return find_impl<EdgeMode::Pack20_28, WantIdx>(e6.data(), nullptr, lo, hi, w, out_dst);
    else if constexpr (ES == EdgeSpec::Pack10_30) return find_impl<EdgeMode::Pack10_30, WantIdx>(e6.data(), nullptr, lo, hi, w, out_dst);
    else return find_runtime<WantIdx>(lo, hi, w, out_dst);
  }

  inline IdxT find_dst_runtime(uint64_t lo, uint64_t hi, uint32_t w) const { return find_runtime<false>(lo, hi, w); }
  template <EdgeSpec ES> inline IdxT find_dst_spec(uint64_t lo, uint64_t hi, uint32_t w) const { return find_spec<ES, false>(lo, hi, w); }
  inline uint64_t find_range(uint64_t lo, uint64_t hi, uint32_t w, IdxT* out_dst = nullptr) const { return find_runtime<true>(lo, hi, w, out_dst); }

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

struct alignas(8) ColdNode16W {
  uint32_t link_p1;
  uint32_t meta;  // [31:is_inl|30:has_sep|29..22:len-1|21..16:occ|15..10:cstar|9..4:deg|3..0:0]
  union {
    uint64_t inline_td;
    struct { uint32_t edge_off; uint16_t tot_cs; uint8_t b1, b2; } full;
  };
};
static_assert(sizeof(ColdNode16W) == 16 && alignof(ColdNode16W) == 8);

template <> struct alignas(8) FlatNode<uint64_t> {
  using LinkT = int64_t;
  uint64_t edge_begin;
  uint32_t link_p1;
  uint32_t occ_flags;  // [31:has_sep|30:is_inl|29..0:occ], 0x3FFFFFFF => OvTable
  uint16_t len16, cstar16;
  uint32_t tot_cs32;   // 0xFFFFFFFF => OvTable
  union {
    struct { uint16_t b1_16, b2_16; uint32_t _pad; } full;
    uint64_t inline_td;
  };
};
static_assert(sizeof(FlatNode<uint64_t>) == 32 && alignof(FlatNode<uint64_t>) == 8);

template <typename IdxT> struct Pair2 { IdxT p0, p1; };
static_assert(sizeof(Pair2<uint32_t>) == 8 && sizeof(Pair2<uint64_t>) == 16);

inline uint8_t select_pair2_width(size_t corpus_len) {
  if (corpus_len <= (1ULL << 32)) return 8u;
  if (corpus_len <= (1ULL << 36)) return 9u;
  return 10u;
}

inline bool valid_pair2_width(uint8_t idx_bytes, uint8_t w, uint64_t corpus_len) {
  if (idx_bytes == 4u) return w == 8u;
  return (w >= select_pair2_width(corpus_len) && w <= 10u) || w == 16u;
}

template <typename IdxT> struct Pair2Store {
  static constexpr bool kWide = (sizeof(IdxT) == 8);
  uint8_t width = 8u;
  size_t count = 0;
  MappedVec<uint8_t> raw;

  void clear() { count = 0; raw.release(); }
  size_t size() const { return count; }

  void allocate(size_t n, size_t corpus_len) {
    clear();
    width = kWide ? select_pair2_width(corpus_len) : 8u;
    count = n;
    if (n) raw.resize(n * size_t(width));
  }

  inline void set(size_t i, Pair2<IdxT> pr) {
    uint8_t* p = raw.mut_data();
    if constexpr (!kWide) {
      std::memcpy(p + 8 * i, &pr, 8);
    } else if (width == 8u) {
      const uint64_t v = uint64_t(uint32_t(pr.p0)) | (uint64_t(uint32_t(pr.p1)) << 32);
      std::memcpy(p + 8 * i, &v, 8);
    } else if (width == 9u) {
      uint8_t* d = p + 9 * i;
      const uint64_t lo = (uint64_t(pr.p0) & ((1ULL << 36) - 1)) | (uint64_t(pr.p1) << 36);
      std::memcpy(d, &lo, 8);
      d[8] = uint8_t(uint64_t(pr.p1) >> 28);
    } else {
      uint8_t* d = p + 10 * i;
      const uint64_t lo = (uint64_t(pr.p0) & ((1ULL << 40) - 1)) | (uint64_t(pr.p1) << 40);
      const uint16_t hi = uint16_t(uint64_t(pr.p1) >> 24);
      std::memcpy(d, &lo, 8);
      std::memcpy(d + 8, &hi, 2);
    }
  }

  [[gnu::always_inline]] inline Pair2<IdxT> get(size_t i) const {
    const uint8_t* p = raw.data();
    if constexpr (!kWide) {
      Pair2<uint32_t> pr;
      std::memcpy(&pr, p + 8 * i, 8);
      return pr;
    } else if (__builtin_expect(width == 9u, 1)) {
      const uint8_t* s = p + 9 * i;
      const uint64_t lo = load_u64_unaligned(s);
      return {lo & ((1ULL << 36) - 1), (lo >> 36) | (uint64_t(s[8]) << 28)};
    } else if (width == 8u) {
      const uint64_t v = load_u64_unaligned(p + 8 * i);
      return {uint64_t(uint32_t(v)), v >> 32};
    } else if (width == 10u) {
      const uint8_t* s = p + 10 * i;
      const uint64_t lo = load_u64_unaligned(s);
      uint16_t hi;
      std::memcpy(&hi, s + 8, 2);
      return {lo & ((1ULL << 40) - 1), (lo >> 40) | (uint64_t(hi) << 24)};
    } else {
      Pair2<uint64_t> pr;
      std::memcpy(&pr, p + 16 * i, 16);
      return pr;
    }
  }

  [[gnu::always_inline]] inline void prefetch(size_t i) const {
    if constexpr (!kWide) __builtin_prefetch(raw.data() + 8 * i, 0, 1);
    else __builtin_prefetch(raw.data() + size_t(width) * i, 0, 1);
  }

  void append_section(std::vector<Section>& secs) const {
    secs.push_back({kSecPair2, width, uint64_t(count), reinterpret_cast<const char*>(raw.data()), raw.size()});
  }

  bool map_section(const char* base, const SectionEntry& s, size_t expected_count, uint64_t corpus_len) {
    clear();
    if (s.count != uint64_t(expected_count)) return false;
    if (s.elem_bytes > 255u || !valid_pair2_width(uint8_t(sizeof(IdxT)), uint8_t(s.elem_bytes), corpus_len)) return false;
    width = uint8_t(s.elem_bytes);
    count = expected_count;
    if (count) raw.borrow(reinterpret_cast<const uint8_t*>(base + s.offset), count * size_t(width));
    return true;
  }
};

template <typename IdxT> struct PackedRep {
  uint8_t mode = 2;
  size_t n = 0;
  ZeroBuf<uint16_t> lo16;
  ZeroBuf<uint8_t> hi8;
  ZeroBuf<uint64_t> hi1;
  ZeroBuf<IdxT> raw;
  static inline size_t est_bytes(size_t M, size_t S_rep) {
    const size_t p2 = ((M + 63) >> 6) * sizeof(uint64_t);
    return (sizeof(IdxT) == 4 && S_rep <= (1ULL << 25)) ? (M * 3ULL + p2 * (S_rep <= (1ULL << 24) ? 1ULL : 2ULL)) : (M * sizeof(IdxT) + p2);
  }

  void clear() {
    n = 0;
    lo16.reset();
    hi8.reset();
    hi1.reset();
    raw.reset();
  }

  void allocate(size_t len, size_t S_rep) {
    clear();
    n = len;
    if (!len) return;
    if constexpr (sizeof(IdxT) == 4) if (S_rep <= (1ULL << 25)) {
      mode = (S_rep <= (1ULL << 24)) ? 0 : 1;
      lo16.alloc_zero(len);
      hi8.alloc_zero(len);
      if (mode == 1) hi1.alloc_zero((len + 63) >> 6);
      return;
    }
    mode = 2;
    raw.alloc_zero(len);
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
  ZeroBuf<uint64_t> bits;
  void allocate(size_t M) {
    bits.alloc_zero((M + 63) / 64);
  }

  void clear() { bits.reset(); }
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

template <size_t Bytes> struct PackedPos {
  static_assert(Bytes == 5 || Bytes == 6);
  uint8_t data[Bytes];
  static PackedPos from(uint64_t v) noexcept {
    PackedPos x;
    std::memcpy(x.data, &v, Bytes);
    return x;
  }
  uint64_t get() const noexcept {
    uint64_t v = 0;
    std::memcpy(&v, data, Bytes);
    return v;
  }
};
static_assert(sizeof(PackedPos<5>) == 5 && sizeof(PackedPos<6>) == 6);

template <typename T> using SaElemT = std::conditional_t<sizeof(T) == 4, uint32_t, PackedPos<5>>;
// A construction cursor needs the full destination range plus an inline flag.
template <typename T> using EdgeHeadT = std::conditional_t<sizeof(T) == 4, uint32_t, PackedPos<6>>;
template <typename T> constexpr uint64_t kInlineBit = 1ULL << (sizeof(T) == 4 ? 31 : 40);
inline size_t pos_get(uint32_t x) noexcept { return size_t(x); }
inline size_t pos_get(uint64_t x) noexcept { return size_t(x); }
template <size_t B> inline size_t pos_get(PackedPos<B> x) noexcept { return size_t(x.get()); }
template <typename T> inline T pos_make(size_t v) noexcept {
  if constexpr (std::is_integral_v<T>) return static_cast<T>(v);
  else return T::from(uint64_t(v));
}

template <typename IdxT, typename OutT, typename KeyFn, typename ValFn>
void parallel_bucket_sort_vals(size_t n, size_t n_buckets, int n_threads, KeyFn key_of, ValFn val_of, BigVec<IdxT>& off, BigVec<OutT>& out) {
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
  OutT* op = out.data();
  each_part([&](IdxT* c, size_t lo, size_t hi) {
    for (size_t i = lo; i < hi; ++i) {
      const int64_t k = key_of(i);
      if (k >= 0) op[size_t(c[size_t(k)]++)] = val_of(i);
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
void parallel_sa_lcp_bwt(BigVec<TokT>& T, size_t M, uint32_t alpha, int n_threads, BigVec<SaElemT<PosT>>& sa, BigVec<PosT>& b_off, size_t& rank_of_last,
                         BigVec<uint32_t>& lcp32, BigVec<uint64_t>& lcp64, CompactSeq& bwt, size_t& idx_sa0, uint32_t orig_max_bwt = 0, const uint16_t* dec_map = nullptr,
                         int32_t unused_sep_code = -1, size_t max_sym_occ = SIZE_MAX, bool* out_sym_ov = nullptr) {
  using ElemPos = SaElemT<PosT>;
  lcp32.clear();
  lcp64.clear();
  if (!M) {
    sa.clear();
    b_off.assign(size_t(alpha) + 2, PosT(0));
    rank_of_last = 0;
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
  parallel_bucket_sort_vals(M, NB, n_threads,
      [&](size_t i) -> int64_t { return tp[i]; },
      [](size_t i) -> ElemPos { return pos_make<ElemPos>(i); }, b_off, sa);
  if (max_sym_occ < SIZE_MAX) {
    for (size_t b = 1; b < NB; ++b) {
      if (size_t(b_off[b + 1]) - size_t(b_off[b]) >= max_sym_occ) {
        if (out_sym_ov) *out_sym_ov = true;
        sa.clear(); b_off.clear(); return;
      }
    }
  }
  ElemPos* sap = sa.data();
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
  const size_t split_thresh = std::min<size_t>(
      size_t(8ULL << 20),
      (NB <= 1024) ? std::max<size_t>(131072, M / std::max<size_t>(1, size_t(nt) * 10))
                   : std::max<size_t>(262144, M / std::max<size_t>(1, size_t(nt) * 6)));
  BigVec<PosT> sub_off;
  BigVec<ElemPos> tmp_s;
  for (size_t b = 0; b < NB; ++b) {
    const size_t lo = size_t(b_off[b]), hi = size_t(b_off[b + 1]), len = hi - lo;
    if (!len) continue;
    if (len <= split_thresh) {
      tasks.push_back({static_cast<PosT>(lo), static_cast<PosT>(hi)});
      continue;
    }
    parallel_bucket_sort_vals(len, NB, n_threads,
        [&](size_t i) -> int64_t { return tp[pos_get(sap[lo + i]) + 1]; },
        [&](size_t i) -> ElemPos { return sap[lo + i]; }, sub_off, tmp_s);
    parallel_for(len, nt, [&](size_t s0, size_t s1, int) { std::memcpy(sap + lo + s0, tmp_s.data() + s0, (s1 - s0) * sizeof(ElemPos)); });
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
  BigVec<ElemPos>().swap(tmp_s);
  BigVec<ElemPos> isa(M);
  ElemPos* isap = isa.data();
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
      for (size_t k = i; k < j; ++k) sap[lo + k] = pos_make<ElemPos>(pos_of(bp[k]));
      on_run(lo + i, lo + j, j == len);
      i = j;
    }
    if constexpr (sizeof(PosT) == 8) {
      if (buf.capacity() > (2ULL << 20)) {
        BigVec<E>().swap(buf);
        BigVec<E>().swap(tmp);
      }
    }
  };

  std::atomic<size_t> next_h{0}, next_l{heavy_end};
  parallel_for(size_t(nt), nt, [&](size_t, size_t, int tid) {
    using KV = std::pair<uint64_t, PosT>;
    BigVec<KV> buf, tmp;
    auto& uq = unres_t[size_t(tid)];
    auto& dq = def_t[size_t(tid)];
    auto kv_key = [](const KV& x) { return x.first; };
    auto kv_pos = [](const KV& x) { return size_t(x.second); };
    auto kv_sort = [&](KV* a, KV* b, size_t n) {
      return key_passes == 5 ? radix11_sort<55>(a, b, n, kv_key) : radix11_sort<64>(a, b, n, kv_key);
    };
    auto set_rank = [&](size_t a, size_t b) {
      const ElemPos rk = pos_make<ElemPos>(b - 1);
      for (size_t k = a; k < b; ++k) isap[pos_get(sap[k])] = rk;
    };
    auto cmpD = [&](size_t pa, size_t pb) -> int {
      for (uint32_t d = H0; d < CMP_D; ++d) {
        const TokT ta = tp[pa + d], tb = tp[pb + d];
        if (ta != tb) return ta < tb ? -1 : 1;
        if (!ta) return 0;
      }
      return 0;
    };
    auto run_task = [&](const Unres& tk) {
      const size_t lo = size_t(tk.lo), len = size_t(tk.hi) - lo;
      if (len == 1) { isap[pos_get(sap[lo])] = pos_make<ElemPos>(lo); return; }
      sort_runs(lo, len, buf, tmp,
          [&](KV* bp_in) {
            for (size_t i = 0; i < len; ++i) {
              if (i + 16 < len) __builtin_prefetch(tp + pos_get(sap[lo + i + 16]) + 1, 0, 0);
              const size_t p = pos_get(sap[lo + i]);
              bp_in[i] = {key_next(p), static_cast<PosT>(p)};
            }
          }, kv_sort, kv_key, kv_pos,
          [&](size_t a, size_t b, bool) {
            if (b - a == 1) { isap[pos_get(sap[a])] = pos_make<ElemPos>(a); return; }
            if (b - a > 64) {
              set_rank(a, b);
              uq.push_back({static_cast<PosT>(a), static_cast<PosT>(b)});
              return;
            }
            std::sort(sap + a, sap + b, [&](ElemPos x, ElemPos y) { return cmpD(pos_get(x), pos_get(y)) < 0; });
            for (size_t x = a; x < b; ) {
              size_t y = x + 1;
              while (y < b && cmpD(pos_get(sap[x]), pos_get(sap[y])) == 0) ++y;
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
  merge_vec(unres_t, large);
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
      auto e_pos = [](const Elem& e) -> size_t {
        if constexpr (is32) return size_t(uint32_t(e));
        else return size_t(e.second);
      };
      auto e_sort = [&](Elem* a, Elem* b, size_t n) { return radix11_sort<(is32 ? 32 : 40)>(a, b, n, e_key); };
      auto rank_at = [&](size_t p) -> uint64_t {
        return (p + h < M) ? (uint64_t(pos_get(isap[p + h])) + 1ULL) : 0ULL;
      };
      auto process_block = [&](const Unres& blk) {
        const size_t lo = size_t(blk.lo), len = size_t(blk.hi) - lo;
        if (len == 2) {
          const uint64_t r0 = rank_at(pos_get(sap[lo])), r1 = rank_at(pos_get(sap[lo + 1]));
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
                if (i + 16 < len) {
                  const size_t pn = pos_get(sap[lo + i + 16]) + h;
                  if (pn < M) __builtin_prefetch(isap + pn, 0, 0);
                }
                const size_t p = pos_get(sap[lo + i]);
                const uint64_t rk = rank_at(p);
                if constexpr (is32) bp_in[i] = (rk << 32) | uint64_t(p);
                else bp_in[i] = {rk, static_cast<PosT>(p)};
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
          if (idx + 8 < u.size()) __builtin_prefetch(isap + pos_get(sap[size_t(u[idx + 8].lo)]), 1, 0);
          const size_t a = size_t(u[idx].lo), b_ = size_t(u[idx].hi);
          const ElemPos rk = pos_make<ElemPos>(b_ - 1);
          for (size_t k = a; k < b_; ++k) {
            if (k + 16 < b_) __builtin_prefetch(isap + pos_get(sap[k + 16]), 1, 0);
            isap[pos_get(sap[k])] = rk;
          }
        }
      }
    });
    merge_vec(next_l, large);
    merge_vec(next_s, small);
  }

  rank_of_last = pos_get(isap[M - 1]);
  ElemPos* phip = isap;
  phip[pos_get(sap[0])] = pos_make<ElemPos>(M);
  parallel_for(M - 1, nt, [&](size_t lo, size_t hi, int) {
    for (size_t r = lo + 1; r <= hi; ++r) {
      if (r + 16 <= hi) __builtin_prefetch(phip + pos_get(sap[r + 16]), 1, 0);
      phip[pos_get(sap[r])] = sap[r - 1];
    }
  });
  std::atomic<size_t> max_plcp{0}, n_ov_plcp{0};
  parallel_for(M, nt, [&](size_t lo, size_t hi, int) {
    size_t loc_max = 0, loc_ov = 0;
    for (size_t i = lo, k = 0; i < hi; ++i) {
      const size_t j = pos_get(phip[i]);
      if (j == M) { phip[i] = pos_make<ElemPos>(0); k = 0; continue; }
      if (i + 16 < hi) {
        const size_t jn = pos_get(phip[i + 16]);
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
      phip[i] = pos_make<ElemPos>(k);
      if constexpr (sizeof(PosT) == 8) {
        if (k > loc_max) loc_max = k;
        if (k >= 65535u) ++loc_ov;
      }
      if (k) --k;
    }
    if constexpr (sizeof(PosT) == 8) {
      size_t cur = max_plcp.load(std::memory_order_relaxed);
      while (loc_max > cur && !max_plcp.compare_exchange_weak(cur, loc_max, std::memory_order_relaxed)) {}
      if (loc_ov) n_ov_plcp.fetch_add(loc_ov, std::memory_order_relaxed);
    }
  });

  // In-place chunked PLCP compaction in wide mode before allocating bwt/lcp; narrow mode keeps direct uint32_t scatter for peak throughput.
  constexpr size_t kPlcpShift = 20, kPlcpBlk = size_t(1) << kPlcpShift, kPlcpMask = kPlcpBlk - 1;
  constexpr size_t kElemB = sizeof(ElemPos), kBlkBytes = kPlcpBlk * kElemB;
  const size_t max_lcp_val = max_plcp.load(std::memory_order_relaxed);
  int plcp_mode = 0;  // 0: raw ElemPos, 1: chunked u16 + ov, 2: chunked u32
  BigVec<PosT> plcp_ov_pos, plcp_ov_val;
  uint8_t* raw_phi = reinterpret_cast<uint8_t*>(phip);
  if constexpr (sizeof(PosT) == 8) {
    if (M >= kPlcpBlk && M * kElemB >= BigAlloc<ElemPos>::kThreshold) {
      const size_t n_pblk = (M + kPlcpBlk - 1) >> kPlcpShift;
      auto compact_blocks = [&](size_t out_elem_b, auto&& pack_blk) {
        parallel_for(n_pblk, nt, [&](size_t blo, size_t bhi, int) {
          for (size_t b = blo; b < bhi; ++b) {
            const size_t lo = b << kPlcpShift, len = std::min(M, lo + kPlcpBlk) - lo;
            pack_blk(b, lo, len, phip + lo, raw_phi + b * kBlkBytes);
            madvise_dontneed_bytes(raw_phi, b * kBlkBytes + len * out_elem_b, b * kBlkBytes + len * kElemB);
          }
        });
      };
      if (n_ov_plcp.load(std::memory_order_relaxed) <= M / 32) {
        plcp_mode = 1;
        std::vector<std::vector<std::pair<PosT, PosT>>> blk_ov(n_pblk);
        compact_blocks(2, [&](size_t b, size_t lo, size_t len, const ElemPos* src, uint8_t* dst_raw) {
          uint16_t* dst = reinterpret_cast<uint16_t*>(dst_raw);
          auto& ovb = blk_ov[b];
          for (size_t j = 0; j < len; ++j) {
            const size_t v = pos_get(src[j]);
            if (v < 65535u) dst[j] = static_cast<uint16_t>(v);
            else { dst[j] = 65535u; ovb.emplace_back(static_cast<PosT>(lo + j), static_cast<PosT>(v)); }
          }
        });
        size_t tot_ov = 0;
        for (const auto& v : blk_ov) tot_ov += v.size();
        if (tot_ov) {
          plcp_ov_pos.resize(tot_ov);
          plcp_ov_val.resize(tot_ov);
          size_t pos = 0;
          for (auto& v : blk_ov) {
            for (const auto& kv : v) { plcp_ov_pos[pos] = kv.first; plcp_ov_val[pos] = kv.second; ++pos; }
            std::vector<std::pair<PosT, PosT>>().swap(v);
          }
        }
      } else if (max_lcp_val <= uint64_t(UINT32_MAX)) {
        plcp_mode = 2;
        compact_blocks(4, [&](size_t, size_t, size_t len, const ElemPos* src, uint8_t* dst_raw) {
          uint32_t* dst = reinterpret_cast<uint32_t*>(dst_raw);
          for (size_t j = 0; j < len; ++j) dst[j] = static_cast<uint32_t>(pos_get(src[j]));
        });
      }
    }
  }

  bwt.allocate(M, dec_map ? orig_max_bwt : (alpha - 1u), nt, unused_sep_code);
  std::atomic<size_t> sa0_pos{M};
  bwt.fill_by_word(nt, [&](size_t i) -> uint32_t {
    if (i + 16 < M) {
      const size_t sn = pos_get(sap[i + 16]);
      if (sn > 0) __builtin_prefetch(tp + sn - 1, 0, 0);
    }
    const size_t s = pos_get(sap[i]);
    if (s > 0) return dec_map ? uint32_t(dec_map[tp[s - 1]]) : (uint32_t(tp[s - 1]) - 1u);
    sa0_pos.store(i, std::memory_order_relaxed);
    return 0u;
  });
  idx_sa0 = sa0_pos.load(std::memory_order_relaxed);
  BigVec<TokT>().swap(T);

  const PosT* ov_pp = plcp_ov_pos.data();
  const PosT* ov_vp = plcp_ov_val.data();
  const size_t ov_pn = plcp_ov_pos.size();
  auto scatter_lcp = [&](auto& lcp_dst) {
    using LcpT = typename std::decay_t<decltype(lcp_dst)>::value_type;
    lcp_dst.resize(M);
    LcpT* lcpp = lcp_dst.data();
    auto run_scatter = [&](auto&& prefetch_fn, auto&& read_fn) {
      parallel_for(M, nt, [&](size_t lo, size_t hi, int) {
        for (size_t r = lo; r < hi; ++r) {
          if (r + 16 < hi) prefetch_fn(pos_get(sap[r + 16]));
          lcpp[r] = static_cast<LcpT>(read_fn(pos_get(sap[r])));
        }
      });
    };
    if constexpr (sizeof(PosT) == 8) {
      if (plcp_mode == 1) {
        auto ptr16 = [&](size_t p) { return reinterpret_cast<const uint16_t*>(raw_phi + (p >> kPlcpShift) * kBlkBytes) + (p & kPlcpMask); };
        run_scatter([&](size_t p) { __builtin_prefetch(ptr16(p), 0, 0); }, [&](size_t p) {
          const uint16_t x = *ptr16(p);
          return __builtin_expect(x != 65535u, 1) ? size_t(x) : size_t(ov_vp[bsearch_le(ov_pp, ov_pn, static_cast<PosT>(p))]);
        });
        return;
      }
      if (plcp_mode == 2) {
        auto ptr32 = [&](size_t p) { return reinterpret_cast<const uint32_t*>(raw_phi + (p >> kPlcpShift) * kBlkBytes) + (p & kPlcpMask); };
        run_scatter([&](size_t p) { __builtin_prefetch(ptr32(p), 0, 0); }, [&](size_t p) { return size_t(*ptr32(p)); });
        return;
      }
    }
    run_scatter([&](size_t p) { __builtin_prefetch(phip + p, 0, 0); }, [&](size_t p) { return pos_get(phip[p]); });
  };
  if (sizeof(PosT) == 4 || max_lcp_val <= uint64_t(UINT32_MAX)) scatter_lcp(lcp32);
  else scatter_lcp(lcp64);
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

template <typename PosT, typename LcpT>
void plan_suffix_chunks(size_t M, const BigVec<PosT>& b_off, const LcpT* lcpp, uint32_t vocab_size, int n_threads,
                        std::vector<ChunkRange>& st_chunks, std::vector<GiantBucket>& giant_buckets) {
  const int st_nt = worker_count(M, n_threads);
  st_chunks.clear();
  giant_buckets.clear();
  const size_t max_c_mem = std::max<size_t>(size_t(st_nt) * 2, (64ULL << 20) / std::max<size_t>(1, (size_t(vocab_size) + 1) * sizeof(PosT)));
  const size_t want_chunks = std::max<size_t>(size_t(st_nt) * 5, (M + (16ULL << 20) - 1) / (16ULL << 20));
  const size_t target = std::max<size_t>(65536, M / std::max<size_t>(1, std::min<size_t>(max_c_mem, want_chunks)));
  const size_t giant_thresh = std::max<size_t>(262144, target * 2);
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
}

struct SuffixFrame {
  size_t id, l, d;
  uint32_t deg;
  bool has_eos;
};

template <bool CountOnly, typename PosT, typename LcpT, uint64_t MaxStates,
          typename StateT = PosT, typename LenT = uint16_t, typename OccT = uint16_t, typename CstarT = uint16_t>
std::conditional_t<CountOnly, size_t, bool> scan_suffix_states(
    const LcpT* lcp_ro, const BigVec<SaElemT<PosT>>* sa_ptr, BigVec<StateT>* lcp_as_lp,
    const std::vector<ChunkRange>& st_chunks, std::vector<GiantBucket>& giant_buckets, int n_threads,
    std::vector<size_t>& chunk_base, BigVec<StateT>* st_link = nullptr,
    CompactArr<LenT, StateT, PosT>* st_len = nullptr, CompactArr<OccT, StateT, PosT>* st_occ = nullptr,
    CompactArr<CstarT, StateT, uint32_t>* st_cstar = nullptr, P2BitSet* has_p2 = nullptr) {
  const size_t n_chunks = st_chunks.size();
  const auto chunk_order = order_chunks_desc(st_chunks);
  std::atomic<int> state_ov{0};
  using StkElem = std::conditional_t<CountOnly, size_t, SuffixFrame>;
  auto elem_d = [](const StkElem& e) -> size_t {
    if constexpr (CountOnly) return e;
    else return e.d;
  };

  std::vector<size_t> chunk_cnt, chunk_md;
  std::vector<std::vector<std::pair<StateT, PosT>>> ov_len_c, ov_occ_c;
  std::vector<std::vector<std::pair<StateT, uint32_t>>> ov_cs_c;
  std::vector<uint32_t> root_deg_c;
  std::vector<uint8_t> root_eos_c;
  size_t M = 0;
  const SaElemT<PosT>* sap = nullptr;
  StateT *lpp = nullptr, *lkp = nullptr;
  LenT* lenp = nullptr;
  OccT* occp = nullptr;
  CstarT* csp = nullptr;
  if constexpr (CountOnly) {
    chunk_cnt.assign(n_chunks, 0);
    chunk_md.assign(n_chunks, 1);
  } else {
    M = sa_ptr->size();
    const size_t S_rep = chunk_base[n_chunks];
    st_link->resize(S_rep);
    st_len->resize(S_rep);
    st_occ->resize(S_rep);
    st_cstar->resize(S_rep);
    if (has_p2) has_p2->allocate(M);
    ov_len_c.resize(n_chunks);
    ov_occ_c.resize(n_chunks);
    ov_cs_c.resize(n_chunks);
    root_deg_c.assign(n_chunks, 0);
    root_eos_c.assign(n_chunks, 0);
    sap = sa_ptr->data();
    lpp = lcp_as_lp->data();
    lkp = st_link->data();
    lenp = st_len->lo.data();
    occp = st_occ->lo.data();
    csp = st_cstar->lo.data();
  }

  steal_chunks_tls(n_chunks, 1, n_threads,
      [](int) { std::vector<StkElem> stk; stk.reserve(4096); return stk; },
      [&](size_t ci, int, std::vector<StkElem>& stk) {
        if (state_ov.load(std::memory_order_relaxed)) return;
        const size_t c = chunk_order[ci], lo = st_chunks[c].lo, hi = st_chunks[c].hi;
        const size_t root_d = (st_chunks[c].giant_id >= 0) ? 1 : 0;
        stk.clear();
        [[maybe_unused]] StateT parent_root{};
        [[maybe_unused]] size_t cur_nid = 0, cnt = 0, md = 1 + root_d;
        if constexpr (CountOnly) {
          stk.push_back(root_d);
        } else {
          parent_root = (st_chunks[c].giant_id >= 0) ? static_cast<StateT>(giant_buckets[size_t(st_chunks[c].giant_id)].node_id) : StateT(0);
          cur_nid = chunk_base[c];
          stk.push_back({size_t(parent_root), lo, root_d, 0, false});
        }
        auto close_top = [&]([[maybe_unused]] size_t r_excl, size_t next_d, size_t& last_popped, [[maybe_unused]] size_t& lb) {
          if constexpr (CountOnly) {
            stk.pop_back();
            last_popped = (stk.back() < next_d) ? 1u : 0u;
          } else {
            const SuffixFrame top = stk.back();
            stk.pop_back();
            const size_t nid = top.id;
            const uint64_t occ_val = r_excl - top.l;
            if (sizeof(PosT) == 4 && occ_val >= kNarrowOccLimit) state_ov.store(1, std::memory_order_relaxed);
            occp[nid] = CompactArr<OccT, StateT, PosT>::pack(nid, occ_val, ov_occ_c[c]);
            csp[nid] = CompactArr<CstarT, StateT, uint32_t>::pack(nid, top.deg - (top.has_eos ? 1U : 0U), ov_cs_c[c]);
            if (stk.back().d >= next_d) {
              lkp[nid] = static_cast<StateT>(stk.back().id);
              ++stk.back().deg;
              last_popped = 0;
            } else {
              last_popped = nid;
              lb = top.l;
            }
          }
        };
        size_t lc = root_d;
        bool pending_p2 = false;
        for (size_t i = lo; i < hi; ++i) {
          size_t nxt_lc;
          if constexpr (CountOnly) nxt_lc = (i + 1 < hi) ? size_t(lcp_ro[i + 1]) : root_d;
          else { nxt_lc = (i + 1 < hi) ? size_t(lpp[i + 1]) : root_d; lpp[i] = parent_root; }
          size_t lb = (i == lo) ? lo : (i - 1), last_popped = 0;
          const bool use_pending = pending_p2;
          if (use_pending) { pending_p2 = false; lb = i - 2; }
          else while (elem_d(stk.back()) > lc) close_top(i, lc, last_popped, lb);
          if (i > lo && elem_d(stk.back()) < lc) {
            if (!last_popped && !use_pending && nxt_lc < lc) {
              if constexpr (CountOnly) {
                if (stk.back() < nxt_lc) pending_p2 = true;
                md = std::max(md, stk.size() + 1 + root_d);
              } else {
                if (has_p2) {
                  has_p2->set_mt(M - 1 - pos_get(sap[i - 1]));
                  has_p2->set_mt(M - 1 - pos_get(sap[i]));
                }
                if (stk.back().d >= nxt_lc) {
                  const StateT pid = static_cast<StateT>(stk.back().id);
                  lpp[i - 1] = lpp[i] = pid;
                  ++stk.back().deg;
                } else pending_p2 = true;
              }
              lc = nxt_lc;
              continue;
            }
            if constexpr (CountOnly) {
              if (cnt + 1 >= MaxStates || (sizeof(PosT) == 4 && uint64_t(lc) > kNarrowLengthMax)) {
                state_ov.store(1, std::memory_order_relaxed);
                break;
              }
              ++cnt;
              stk.push_back(lc);
              md = std::max(md, stk.size() + root_d);
            } else {
              const size_t nid = cur_nid++;
              lkp[nid] = StateT(0);
              lenp[nid] = CompactArr<LenT, StateT, PosT>::pack(nid, lc, ov_len_c[c]);
              occp[nid] = OccT(0);
              csp[nid] = CstarT(0);
              bool eos0 = false;
              if (last_popped) lkp[last_popped] = static_cast<StateT>(nid);
              else if (use_pending) lpp[i - 2] = lpp[i - 1] = static_cast<StateT>(nid);
              else { lpp[i - 1] = static_cast<StateT>(nid); eos0 = (M - pos_get(sap[i - 1]) == lc); }
              stk.push_back({nid, lb, lc, 1, eos0});
            }
          }
          if constexpr (!CountOnly) {
            if (nxt_lc <= stk.back().d) {
              lpp[i] = static_cast<StateT>(stk.back().id);
              ++stk.back().deg;
              if (M - pos_get(sap[i]) == stk.back().d) stk.back().has_eos = true;
            }
          }
          lc = nxt_lc;
        }
        if constexpr (CountOnly) {
          chunk_cnt[c] = cnt;
          chunk_md[c] = md;
        } else {
          size_t lp = 0, lb = 0;
          while (stk.size() > 1) close_top(hi, root_d, lp, lb);
          root_deg_c[c] = stk[0].deg;
          root_eos_c[c] = stk[0].has_eos ? 1u : 0u;
        }
      });

  if constexpr (CountOnly) {
    size_t next_id = 1;
    for (auto& gb : giant_buckets) gb.node_id = next_id++;
    chunk_base.assign(n_chunks + 1, next_id);
    size_t max_depth = 1;
    for (size_t c = 0; c < n_chunks; ++c) {
      chunk_base[c + 1] = chunk_base[c] + chunk_cnt[c];
      max_depth = std::max(max_depth, chunk_md[c]);
    }
    if (state_ov.load(std::memory_order_relaxed) || chunk_base[n_chunks] >= MaxStates) return SIZE_MAX;
    return max_depth;
  } else {
    if (state_ov.load(std::memory_order_relaxed)) return false;
    lkp[0] = 0;
    for (const auto& gb : giant_buckets) lkp[gb.node_id] = 0;
    auto finish_ov = [&](auto& dst_arr, auto& ov_chunks, auto init_roots) {
      using VT = typename std::decay_t<decltype(ov_chunks[0][0].second)>;
      std::vector<std::pair<StateT, VT>> all_ov;
      init_roots(all_ov);
      for (size_t c = 0; c < n_chunks; ++c) {
        all_ov.insert(all_ov.end(), ov_chunks[c].begin(), ov_chunks[c].end());
        std::vector<std::pair<StateT, VT>>().swap(ov_chunks[c]);
      }
      dst_arr.build_ov(all_ov);
    };
    finish_ov(*st_len, ov_len_c, [&](auto& ov) {
      st_len->set_direct(0, 0, ov);
      for (const auto& gb : giant_buckets) st_len->set_direct(gb.node_id, 1, ov);
    });
    finish_ov(*st_occ, ov_occ_c, [&](auto& ov) {
      st_occ->set_direct(0, M, ov);
      for (const auto& gb : giant_buckets) st_occ->set_direct(gb.node_id, gb.hi - gb.lo, ov);
    });
    finish_ov(*st_cstar, ov_cs_c, [&](auto& ov) {
      st_cstar->set_direct(0, 0, ov);
      for (const auto& gb : giant_buckets) {
        uint32_t deg = 0;
        bool eos = false;
        for (size_t c = gb.c_first; c <= gb.c_last; ++c) {
          deg += root_deg_c[c];
          eos = eos || (root_eos_c[c] != 0u);
        }
        st_cstar->set_direct(gb.node_id, deg - (eos ? 1u : 0u), ov);
      }
    });
    return true;
  }
}

template <typename PosT, typename LcpT, uint64_t MaxStates>
size_t count_suffix_states(const LcpT* lcpp, const std::vector<ChunkRange>& st_chunks, std::vector<GiantBucket>& giant_buckets,
                           int n_threads, std::vector<size_t>& chunk_base) {
  return scan_suffix_states<true, PosT, LcpT, MaxStates, PosT>(lcpp, nullptr, nullptr, st_chunks, giant_buckets, n_threads, chunk_base);
}

template <typename PosT, typename StateT, typename LenT, typename OccT, typename CstarT>
bool fill_suffix_tree(const BigVec<SaElemT<PosT>>& sa, BigVec<StateT>& lcp_as_lp, const std::vector<ChunkRange>& st_chunks,
                      std::vector<size_t>& chunk_base, std::vector<GiantBucket>& giant_buckets, int n_threads,
                      BigVec<StateT>& st_link, CompactArr<LenT, StateT, PosT>& st_len,
                      CompactArr<OccT, StateT, PosT>& st_occ, CompactArr<CstarT, StateT, uint32_t>& st_cstar,
                      P2BitSet* has_p2) {
  return scan_suffix_states<false, PosT, StateT, 0ULL, StateT, LenT, OccT, CstarT>(
      nullptr, &sa, &lcp_as_lp, st_chunks, giant_buckets, n_threads, chunk_base,
      &st_link, &st_len, &st_occ, &st_cstar, has_p2);
}

template <typename StateT> void build_hld(const BigVec<StateT>& st_link, BigVec<StateT>& hld_top) {
  const size_t S = st_link.size();
  hld_top.assign(S, 0);
  if (S <= 1) return;
  const StateT* lk = st_link.data();
  StateT* deg = hld_top.data();
  constexpr StateT kDone = std::numeric_limits<StateT>::max();
  for (size_t v = 1; v < S; ++v) ++deg[size_t(lk[v])];
  BigVec<StateT> sz(S, StateT(1)), heavy(S, StateT(0));
  StateT* szp = sz.data();
  StateT* hvp = heavy.data();
  for (size_t i = 1; i < S; ++i) {
    size_t v = i;
    while (v != 0 && deg[v] == 0) {
      deg[v] = kDone;
      const size_t p = size_t(lk[v]);
      const StateT sv = szp[v];
      szp[p] += sv;
      const size_t hp = size_t(hvp[p]);
      if (!hp || sv > szp[hp]) hvp[p] = static_cast<StateT>(v);
      --deg[p];
      v = p;
    }
  }
  BigVec<StateT>().swap(sz);
  for (size_t c = 0; ; ) {
    deg[c] = 0;
    const size_t nxt = size_t(hvp[c]);
    if (!nxt) break;
    c = nxt;
  }
  for (size_t v = 1; v < S; ++v) {
    if (size_t(hvp[size_t(lk[v])]) != v) {
      const StateT top = static_cast<StateT>(v);
      for (size_t c = v; c; c = size_t(hvp[c])) deg[c] = top;
    }
  }
}

template <typename T> struct BucketBuf {
  std::vector<T> off, tmp;
  BigVec<T> pos;
  void release() { std::vector<T>().swap(off); std::vector<T>().swap(tmp); BigVec<T>().swap(pos); }
};

template <typename IdxT, typename StateT, typename LenT, typename OccT>
bool build_weiner_links(BigVec<SaElemT<IdxT>>& sa, const BigVec<IdxT>& b_off, size_t rank_of_last, CompactSeq& bwt, size_t idx_sa0,
                        const std::vector<ChunkRange>& st_chunks, const std::vector<size_t>& chunk_base, const std::vector<GiantBucket>& giant_buckets,
                        const BigVec<StateT>& st_link, const CompactArr<LenT, StateT, IdxT>& st_len, const CompactArr<OccT, StateT, IdxT>& st_occ, const BigVec<StateT>& leaf_parent,
                        uint32_t vocab_size, size_t max_depth, int n_threads, BigVec<EdgeHeadT<IdxT>>& edge_head, EdgeStore<IdxT>& edges, Pair2Store<IdxT>& pair2,
                        BigVec<IdxT>& root_trans, std::vector<size_t>& out_giant_e_off, std::vector<size_t>& out_chunk_e_off, std::vector<size_t>& out_chunk_inl_off,
                        EdgeStore<IdxT>& out_inl, PackedRep<IdxT>* scatter_rep = nullptr) {
  const size_t M = sa.size(), S_rep = st_link.size(), n_chunks = st_chunks.size(), NV = size_t(vocab_size) + 1;
  const uint32_t SEP = vocab_size;
  const SaElemT<IdxT>* sap = sa.data();
  const StateT *lk_p = st_link.data(), *lp_p = leaf_parent.data();
  auto ln_of = [&](size_t u) __attribute__((always_inline)) -> uint64_t { return st_len.get(u); };
  auto ordered_pair = [](IdxT a, IdxT b) -> Pair2<IdxT> { return a <= b ? Pair2<IdxT>{a, b} : Pair2<IdxT>{b, a}; };
  auto rev_pos = [&](size_t sa_i) -> IdxT { return static_cast<IdxT>(M - 1 - pos_get(sap[sa_i])); };
  auto lf_step = [&](uint32_t w, size_t lf_base, size_t k) -> size_t {
    size_t b = lf_base + k;
    return (w == SEP && b >= rank_of_last) ? (b + 1) : b;
  };

  struct RootP2 { uint32_t w; Pair2<IdxT> pr; };
  struct RootLeaf { uint32_t w; IdxT pos; };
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

  BigVec<IdxT> base_lf;
  if (n_chunks > 1) {
    base_lf.resize((n_chunks + 1) * NV);
    std::memset(base_lf.data(), 0, NV * sizeof(IdxT));
    steal_chunks(n_chunks, 1, n_threads, [&](size_t c, int) {
      IdxT* cnt = base_lf.data() + (c + 1) * NV;
      std::memset(cnt, 0, NV * sizeof(IdxT));
      bwt.for_each_skip(st_chunks[c].lo, st_chunks[c].hi, idx_sa0, [&](size_t, uint32_t w) { ++cnt[w]; });
    });
    parallel_for(NV, worker_count((NV + 255) / 256, n_threads), [&](size_t wlo, size_t whi, int) {
      for (size_t c = 1; c <= n_chunks; ++c) {
        IdxT* cur = base_lf.data() + c * NV;
        const IdxT* prev = base_lf.data() + (c - 1) * NV;
        for (size_t w = wlo; w < whi; ++w) cur[w] = static_cast<IdxT>(size_t(cur[w]) + size_t(prev[w]));
      }
    });
  }

  struct GiantEdgeInfo { uint32_t w; uint8_t kind; IdxT a, b; };
  std::vector<std::vector<GiantEdgeInfo>> giant_edges(giant_buckets.size());
  std::vector<std::vector<uint32_t>> giant_p2_w(giant_buckets.size());
  for (size_t g = 0; g < giant_buckets.size(); ++g) {
    const auto& gb = giant_buckets[g];
    const IdxT* b0 = base_lf.data() + gb.c_first * NV;
    const IdxT* b1 = base_lf.data() + (gb.c_last + 1) * NV;
    auto& ge = giant_edges[g];
    auto& gp2w = giant_p2_w[g];
    for (uint32_t w = 0; w <= vocab_size; ++w) {
      const size_t cnt = size_t(b1[w]) - size_t(b0[w]);
      if (!cnt) continue;
      const size_t lf_base = size_t(b_off[w + 1]) + size_t(b0[w]);
      if (cnt == 1) ge.push_back({w, 1, rev_pos(lf_step(w, lf_base, 0)), IdxT(0)});
      else if (cnt == 2) {
        const auto pr = ordered_pair(rev_pos(lf_step(w, lf_base, 0)), rev_pos(lf_step(w, lf_base, 1)));
        ge.push_back({w, 2, pr.p0, pr.p1});
        gp2w.push_back(w);
      } else ge.push_back({w, 3, static_cast<IdxT>(lf_step(w, lf_base, 0)), static_cast<IdxT>(lf_step(w, lf_base, cnt - 1))});
    }
  }

  const auto chunk_order = order_chunks_desc(st_chunks);
  struct VFrame { size_t node, first_k; };
  struct WalkScratch {
    BucketBuf<uint32_t> b32;
    BucketBuf<IdxT> b64;
    std::vector<uint32_t> active_w;
    bool wide_chunk = false;
    std::vector<VFrame> vstk;
    WalkScratch() { vstk.reserve(4096); }
  };

  auto bucket_chunk = [&](size_t c, WalkScratch& ws) {
    const size_t lo = st_chunks[c].lo, hi = st_chunks[c].hi;
    ws.active_w.clear();
    const IdxT* b0 = (n_chunks > 1) ? (base_lf.data() + c * NV) : nullptr;
    const IdxT* b1 = b0 ? (b0 + NV) : nullptr;
    auto fill_buckets = [&](auto& bb, auto make_pos) {
      using OffT = typename std::decay_t<decltype(bb.off)>::value_type;
      bb.off.resize(NV + 1);
      size_t acc = 0;
      if (!b0) {
        bb.tmp.assign(NV, OffT(0));
        bwt.for_each_skip(lo, hi, idx_sa0, [&](size_t, uint32_t w) { ++bb.tmp[w]; });
      }
      for (size_t w = 0; w < NV; ++w) {
        bb.off[w] = static_cast<OffT>(acc);
        if (const size_t cnt = b0 ? (size_t(b1[w]) - size_t(b0[w])) : size_t(bb.tmp[w])) {
          ws.active_w.push_back(uint32_t(w));
          acc += cnt;
        }
      }
      bb.off[NV] = static_cast<OffT>(acc);
      bb.pos.resize(acc);
      if (lo == hi || !acc) return;
      bb.tmp.resize(NV);
      std::memcpy(bb.tmp.data(), bb.off.data(), NV * sizeof(OffT));
      OffT* cp = bb.tmp.data();
      auto* lp = bb.pos.data();
      bwt.for_each_skip(lo, hi, idx_sa0, [&](size_t i, uint32_t w) { lp[size_t(cp[w]++)] = make_pos(i); });
    };
    ws.wide_chunk = (sizeof(IdxT) == 8) && (hi - lo > size_t(UINT32_MAX));
    if (__builtin_expect(!ws.wide_chunk, 1)) {
      if constexpr (sizeof(IdxT) == 8) ws.b64.release();
      const size_t base = (sizeof(IdxT) == 4) ? 0 : lo;
      fill_buckets(ws.b32, [base](size_t i) { return static_cast<uint32_t>(i - base); });
    } else {
      ws.b32.release();
      fill_buckets(ws.b64, [](size_t i) { return static_cast<IdxT>(i); });
    }
  };

  BigVec<StateT> hld_top;
  if (max_depth > 512) build_hld<StateT>(st_link, hld_top);
  const StateT* top_p = hld_top.data();
  auto with_lca = [&](auto&& fn) {
    if (max_depth <= 512) {
      fn([&](size_t u, size_t v) -> size_t {
        while (u != v) { if (ln_of(u) > ln_of(v)) u = size_t(lk_p[u]); else v = size_t(lk_p[v]); }
        return u;
      });
    } else {
      fn([&](size_t u, size_t v) -> size_t {
        while (top_p[u] != top_p[v]) {
          if (ln_of(size_t(top_p[u])) < ln_of(size_t(top_p[v]))) std::swap(u, v);
          u = size_t(lk_p[size_t(top_p[u])]);
        }
        return ln_of(u) < ln_of(v) ? u : v;
      });
    }
  };

  std::vector<size_t> giant_p2_base(giant_buckets.size(), 0);
  auto walk_chunk = [&](auto&& lca, size_t c, bool need_dst, bool release_bwt_early, size_t S2_tot, size_t& cur_p2,
                        WalkScratch& ws, auto&& emit) {
    bucket_chunk(c, ws);
    const size_t lo = st_chunks[c].lo;
    if (release_bwt_early) bwt.release_range(lo, st_chunks[c].hi);
    const int32_t gid = st_chunks[c].giant_id;
    const size_t stop_root = (gid >= 0) ? giant_buckets[size_t(gid)].node_id : 0;
    const IdxT* base_c = (n_chunks > 1) ? (base_lf.data() + c * NV) : nullptr;
    const bool wide_c = (sizeof(IdxT) == 8) && ws.wide_chunk;
    const uint32_t* p32_base = ws.b32.pos.data();
    const IdxT* p64_base = ws.b64.pos.data();
    const uint32_t* gp2_ptr = (gid >= 0) ? giant_p2_w[size_t(gid)].data() : nullptr;
    const size_t gp2_sz = (gid >= 0) ? giant_p2_w[size_t(gid)].size() : 0;
    const size_t gp2_base = (gid >= 0 && need_dst) ? giant_p2_base[size_t(gid)] : 0;
    size_t gp2_cur = 0;
    for (uint32_t w : ws.active_w) {
      const size_t beg = wide_c ? size_t(ws.b64.off[w]) : size_t(ws.b32.off[w]);
      const size_t cnt = (wide_c ? size_t(ws.b64.off[w + 1]) : size_t(ws.b32.off[w + 1])) - beg;
      auto pos_at = [&](size_t k) __attribute__((always_inline)) -> size_t {
        if constexpr (sizeof(IdxT) == 4) return size_t(p32_base[beg + k]);
        else return __builtin_expect(!wide_c, 1) ? (lo + size_t(p32_base[beg + k])) : size_t(p64_base[beg + k]);
      };
      auto emit_chain = [&](size_t u, size_t stop, IdxT dst) {
        for (size_t x = u; x != stop; x = size_t(lk_p[x])) emit(x, w, dst);
      };
      auto leaf_dst = [&](size_t k) -> IdxT {
        return need_dst ? static_cast<IdxT>(S_rep + S2_tot + M - pos_get(sap[pos_at(k)])) : IdxT(0);
      };
      auto p2_dst = [&](size_t k0, size_t k1) -> IdxT {
        if (!need_dst) { ++cur_p2; return IdxT(0); }
        pair2.set(cur_p2, ordered_pair(static_cast<IdxT>(M - pos_get(sap[pos_at(k0)])), static_cast<IdxT>(M - pos_get(sap[pos_at(k1)]))));
        return static_cast<IdxT>(S_rep + cur_p2++);
      };
      if (cnt == 1) {
        const size_t u = size_t(lp_p[pos_at(0)]);
        if (u != stop_root) emit_chain(u, stop_root, leaf_dst(0));
        continue;
      }
      if (cnt == 2) {
        bool reuse_gp2 = false;
        if (gp2_sz) {
          while (gp2_cur < gp2_sz && gp2_ptr[gp2_cur] < w) ++gp2_cur;
          reuse_gp2 = (gp2_cur < gp2_sz && gp2_ptr[gp2_cur] == w);
        }
        auto cnt2_p2 = [&]() -> IdxT {
          if (reuse_gp2) return need_dst ? static_cast<IdxT>(S_rep + gp2_base + gp2_cur) : IdxT(0);
          return p2_dst(0, 1);
        };
        const size_t u0 = size_t(lp_p[pos_at(0)]), u1 = size_t(lp_p[pos_at(1)]);
        if (u0 == u1) { if (u0 != stop_root) emit_chain(u0, stop_root, cnt2_p2()); continue; }
        const size_t anc = (u0 != stop_root && u1 != stop_root) ? lca(u0, u1) : stop_root;
        if (u0 != anc) emit_chain(u0, anc, leaf_dst(0));
        if (u1 != anc) emit_chain(u1, anc, leaf_dst(1));
        if (anc != stop_root) emit_chain(anc, stop_root, cnt2_p2());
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
        if (k + 12 < cnt) __builtin_prefetch(lp_p + pos_at(k + 12), 0, 1);
        const size_t u = size_t(lp_p[pos_at(k)]);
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

  using EhdT = EdgeHeadT<IdxT>;
  constexpr bool kIsFlat24 = (sizeof(IdxT) == 4);
  constexpr uint64_t kFlagBit = kInlineBit<IdxT>, kValMask = kFlagBit - 1;
  edge_head.resize(S_rep + 1);
  EhdT* ehd = edge_head.data();
  ehd[0] = pos_make<EhdT>(0);
  std::vector<size_t> chunk_E(n_chunks, 0), chunk_inl(n_chunks, 0), chunk_p2(n_chunks + 1, 0);
  const int c_nt = worker_count(n_chunks, n_threads);
  with_lca([&](auto&& lca) {
    steal_chunks_tls(n_chunks, 1, c_nt, [](int) { return WalkScratch{}; }, [&](size_t ci, int, WalkScratch& ws) {
      const size_t c = chunk_order[ci], nlo = chunk_base[c], nhi = chunk_base[c + 1];
      if (nlo == nhi) return;
      std::memset(ehd + nlo, 0, (nhi - nlo) * sizeof(EhdT));
      size_t cnt_p2 = 0, cnt_e = 0;
      walk_chunk(lca, c, false, false, 0, cnt_p2, ws, [&](size_t x, uint32_t w, IdxT) {
        uint64_t r = pos_get(ehd[x]) + 1ULL;
        if (w == SEP) r |= kFlagBit;
        ehd[x] = pos_make<EhdT>(r);
        ++cnt_e;
      });
      chunk_E[c] = cnt_e;
      chunk_p2[c + 1] = cnt_p2;
    });
  });

  size_t p2_acc = 0;
  for (size_t g = 0; g < giant_buckets.size(); ++g) {
    giant_p2_base[g] = p2_acc;
    p2_acc += giant_p2_w[g].size();
  }
  for (size_t c = 0; c < n_chunks; ++c) {
    const size_t c_p2 = chunk_p2[c + 1];
    chunk_p2[c] = p2_acc;
    p2_acc += c_p2;
  }
  chunk_p2[n_chunks] = p2_acc;
  const size_t S2_walk = p2_acc, S2_tot = S2_walk + root_p2.size();
  const EdgeMode emode = select_edge_mode(vocab_size, S_rep + S2_tot + M);
  const bool can_inline = (S_rep > 1) && (!kIsFlat24 || edge_byte_width(emode) <= 6u), safe_cs16 = (vocab_size < 65534u);
  parallel_for(n_chunks, c_nt, [&](size_t clo, size_t chi, int) {
    for (size_t c = clo; c < chi; ++c) {
      if (can_inline) {
        size_t eo = 0, ni = 0;
        for (size_t v = chunk_base[c], ve = chunk_base[c + 1]; v < ve; ++v) {
          const uint64_t raw = pos_get(ehd[v]);
          const size_t d = size_t(raw & kValMask);
          if (d == 1 && !(raw & kFlagBit) && (!kIsFlat24 || safe_cs16 || !st_occ.is_ov(v))) {
            ++ni;
            ehd[v] = pos_make<EhdT>(kFlagBit);
          } else { eo += d; ehd[v] = pos_make<EhdT>(d); }
        }
        chunk_E[c] = eo;
        chunk_inl[c] = ni;
      } else for (size_t v = chunk_base[c], ve = chunk_base[c + 1]; v < ve; ++v) ehd[v] = pos_make<EhdT>(pos_get(ehd[v]) & kValMask);
    }
  });

  size_t e_acc = 0, inl_acc = 0;
  out_giant_e_off.resize(giant_buckets.size());
  for (size_t g = 0; g < giant_buckets.size(); ++g) {
    out_giant_e_off[g] = e_acc;
    ehd[giant_buckets[g].node_id] = pos_make<EhdT>(e_acc);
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
  constexpr uint64_t MAX_E = kValMask;
  const bool ok_edges = !(E_out > MAX_E || inl_acc > MAX_E || S_rep + S2_tot + M > (kIsFlat24 ? uint64_t(UINT32_MAX) : ((1ULL << 40) - 1)));
  if (ok_edges) {
    ehd[0] = pos_make<EhdT>(0);
    parallel_for(n_chunks, c_nt, [&](size_t clo, size_t chi, int) {
      for (size_t c = clo; c < chi; ++c) {
        size_t acc = out_chunk_e_off[c], iacc = out_chunk_inl_off[c];
        for (size_t v = chunk_base[c], ve = chunk_base[c + 1]; v < ve; ++v) {
          const uint64_t raw = pos_get(ehd[v]);
          if (raw == kFlagBit) ehd[v] = pos_make<EhdT>(kFlagBit | iacc++);
          else { ehd[v] = pos_make<EhdT>(acc); acc += size_t(raw); }
        }
      }
    });
    ehd[S_rep] = pos_make<EhdT>(E_out);
    pair2.allocate(S2_tot, M);
    edges.allocate(E_out, emode);
    out_inl.allocate(inl_acc, emode);
    if (scatter_rep) scatter_rep->allocate(M, S_rep);
    with_lca([&](auto&& lca) {
      for (size_t g = 0; g < giant_buckets.size(); ++g) {
        size_t pos = pos_get(ehd[giant_buckets[g].node_id]), gp2 = giant_p2_base[g];
        for (const auto& ge : giant_edges[g]) {
          IdxT dst = (ge.kind == 1) ? static_cast<IdxT>(S_rep + S2_tot + size_t(ge.a))
                   : (ge.kind == 2) ? (pair2.set(gp2, {ge.a, ge.b}), static_cast<IdxT>(S_rep + gp2++))
                   : static_cast<IdxT>(lca(size_t(lp_p[size_t(ge.a)]), size_t(lp_p[size_t(ge.b)])));
          edges.set_edge(pos++, ge.w, dst);
        }
        ehd[giant_buckets[g].node_id] = pos_make<EhdT>(pos);
      }
    });
    std::vector<size_t> p2_order;
    p2_order.reserve(n_chunks);
    const size_t avg_ch = M / std::max<size_t>(1, n_chunks);
    for (int big = 1; big >= 0; --big)
      for (size_t c = 0; c < n_chunks; ++c) if ((st_chunks[c].hi - st_chunks[c].lo > 2 * avg_ch) == bool(big)) p2_order.push_back(c);
    uint8_t* e6p = edges.e6.mut_data();
    uint8_t* i6p = out_inl.e6.mut_data();
    uint64_t* etd = edges.e8.mut_data();
    uint64_t* i8p = out_inl.e8.mut_data();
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
    with_lca([&](auto&& lca) {
      steal_chunks_tls(n_chunks, 1, c_nt, [](int) { return WalkScratch{}; }, [&](size_t ci, int, WalkScratch& ws) {
        const size_t c = p2_order[ci], nlo = chunk_base[c], nhi = chunk_base[c + 1];
        if (nlo < nhi) {
          size_t cur_p2 = chunk_p2[c];
          walk_chunk(lca, c, true, true, S2_tot, cur_p2, ws, [&](size_t x, uint32_t w, IdxT dst) {
            const uint64_t cur = pos_get(ehd[x]);
            if (cur & kFlagBit) put(i6p, i8p, size_t(cur & kValMask), w, dst);
            else { put(e6p, etd, size_t(cur), w, dst); ehd[x] = pos_make<EhdT>(cur + 1ULL); }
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
          if (r + 12 < chi_r) scatter_rep->prefetch_w(M - 1 - pos_get(sap[r + 12]));
          scatter_rep->set_mt(M - 1 - pos_get(sap[r]), static_cast<IdxT>(lp_p[r]));
        }
        madvise_dontneed_inner(sa, clo_r, chi_r);
      });
    });
    for (const auto& rl : root_leaf) root_trans[rl.w] = static_cast<IdxT>(S_rep + S2_tot + size_t(rl.pos));
    for (size_t i = 0; i < root_p2.size(); ++i) {
      pair2.set(S2_walk + i, root_p2[i].pr);
      root_trans[root_p2[i].w] = static_cast<IdxT>(S_rep + S2_walk + i);
    }
  }
  bwt.clear();
  BigVec<IdxT>().swap(base_lf);
  return ok_edges;
}

// ============================================================================
// [3] 84-Param 4-Bin Discounts & Base Layer Helpers
// ============================================================================
struct Discounts {
  static constexpr uint32_t k_ord = 8, k_tail_table = 64u;
  static constexpr size_t n_bins = 4, n_param = (k_ord - 1) * n_bins * 3;
  static constexpr double box_eps = 1e-4;
  static inline size_t rbin(uint64_t v) { return v <= 4u ? 0 : (v <= 32u ? 1 : (v <= 256u ? 2 : 3)); }
  static constexpr size_t pidx(size_t k, size_t b, size_t r) { return ((k - 2) * n_bins + b) * 3 + r; }
  D3 d[n_bins][k_ord + 1]{};
  double pref[n_bins][k_ord + 2]{}, tail_pow[n_bins][k_tail_table + 1]{}, prod_small[n_bins][17][17]{};

  Discounts() {
    std::array<double, n_param> g;
    g.fill(0.5);
    set_from_gates(g.data());
  }

  void set_from_gates(const double* gates) {
    for (size_t b = 0; b < n_bins; ++b) {
      for (size_t k = 2; k <= k_ord; ++k) {
        for (size_t r = 0; r < 3; ++r) {
          const double g = gates[pidx(k, b, r)];
          const double a = double(r + 1u);
          d[b][k][r] = std::clamp(std::isfinite(g) ? (g * a) : (0.5 * a), box_eps, a - box_eps);
        }
      }
      pref[b][2] = 1.0;
      for (size_t k = 2; k < k_ord; ++k) pref[b][k + 1] = pref[b][k] * d[b][k][0];
      tail_pow[b][0] = 1.0;
      for (uint32_t n = 1; n <= k_tail_table; ++n) tail_pow[b][n] = tail_pow[b][n - 1] * d[b][k_ord][0];
      for (uint32_t lo = 1; lo <= 16; ++lo) {
        double pr = 1.0;
        for (uint32_t hi = lo; hi <= 16; ++hi) prod_small[b][lo][hi] = (pr *= at(hi + 1, b)[0]);
      }
    }
  }

  inline const D3& at(uint32_t order, size_t b) const { return d[b][order < 2 ? k_ord : std::min(order, k_ord)]; }
  static inline double tail_power(const double* table, uint32_t n) {
    return __builtin_expect(n <= k_tail_table, 1) ? table[n] : std::pow(table[1], double(n));
  }

  inline double product(uint32_t lo, uint32_t hi, size_t b) const {
    if (lo > hi) return 1.0;
    lo = std::max(lo, 1u);
    if (hi <= 16u) return prod_small[b][lo][hi];
    const double head = lo < k_ord - 1u ? pref[b][k_ord] / pref[b][lo + 1u] : 1.0;
    return head * tail_power(tail_pow[b], hi - std::max(lo, k_ord - 1u) + 1u);
  }
};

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
  return {live ? (1.0 - prod) * fast_inv_count(deg) : 0.0, prod};
}

// ============================================================================
// [4] Online Document-Prefix Cache (PatriciaTrie, Split/Bridge for Turbo)
// ============================================================================
namespace doc_cache {
constexpr uint32_t kLeafDepth = UINT32_MAX, kMaxTrieDepth = 64u, kDirectVMax = 262144u;
inline uint32_t max_depth_for(uint32_t order) { return order ? std::min(order - 1u, kMaxTrieDepth) : kMaxTrieDepth; }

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
  static constexpr uint32_t kIndexAt = 16;
  struct Node { uint32_t Z, U, depth, ref_pos, token_or_row, fhead; };
  EdgeMap edge;
  std::vector<Node> nodes;
  std::vector<Foll> foll;
  void reset() { edge.clear(); nodes.clear(); foll.clear(); }
  static inline uint64_t make_key(uint32_t parent, uint32_t tok) { return (uint64_t(parent) << 24) | uint64_t(tok); }
  // Inline followers use token_or_row for the token; indexed lists use a stable row key.
  static inline uint64_t follower_key(const Node& nd, uint32_t w) {
    return (1ULL << 63) | make_key(nd.token_or_row, w);
  }
  void index_followers(Node& nd) {
    nd.token_or_row = nd.fhead;
    for (uint32_t f = nd.fhead; f != kNone32; f = foll[f].next) edge.set_nz(follower_key(nd, foll[f].tok), f + 1u);
  }
  inline uint32_t follower(const Node& nd, uint32_t w) const {
    if (nd.U >= kIndexAt) return edge.get(follower_key(nd, w)) - 1u;
    for (uint32_t f = nd.fhead; f != kNone32; f = foll[f].next) if (foll[f].tok == w) return f;
    return kNone32;
  }
  inline uint32_t foll_count(const Node& nd, uint32_t w) const {
    if (nd.fhead == kNone32) return (w == nd.token_or_row) ? nd.Z : 0u;
    const uint32_t f = follower(nd, w);
    return f != kNone32 ? foll[f].cnt : 0u;
  }

  inline uint32_t get_and_update_node(Node& nd, uint32_t w, uint32_t pos) {
    nd.ref_pos = pos;
    if (nd.fhead == kNone32) {
      if (w == nd.token_or_row) return nd.Z++;
      const uint32_t f0 = static_cast<uint32_t>(foll.size());
      foll.push_back({nd.token_or_row, nd.Z, kNone32});
      nd.fhead = f0 + 1u;
      foll.push_back({w, 1u, f0});
      ++nd.Z;
      ++nd.U;
      return 0u;
    }
    ++nd.Z;
    if (const uint32_t f = follower(nd, w); f != kNone32) return foll[f].cnt++;
    const uint32_t fid = static_cast<uint32_t>(foll.size());
    foll.push_back({w, 1u, nd.fhead});
    nd.fhead = fid;
    if (++nd.U == kIndexAt) index_followers(nd);
    else if (nd.U > kIndexAt) edge.set_nz(follower_key(nd, w), fid + 1u);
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

  inline uint32_t union_size(uint32_t a, uint32_t b) const {
    if (!a) return b ? nodes[b - 1u].U : 0u;
    if (!b || a == b) return nodes[a - 1u].U;
    const auto& na = nodes[a - 1u];
    const auto& nb = nodes[b - 1u];
    if (na.fhead == kNone32) return nb.U + (foll_count(nb, na.token_or_row) == 0u ? 1u : 0u);
    if (nb.fhead == kNone32) return na.U + (foll_count(na, nb.token_or_row) == 0u ? 1u : 0u);
    const Node& sm = (na.U <= nb.U) ? na : nb;
    const Node& lg = (na.U <= nb.U) ? nb : na;
    uint32_t u = lg.U;
    for (uint32_t f = sm.fhead; f != kNone32; f = foll[f].next) u += (foll_count(lg, foll[f].tok) == 0u);
    return u;
  }
};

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
  double P = 0.0, p_uni = 0.0, K_eff = 1.0, k_0 = 1.0;
  double p_glob = 0.0, g_i = 0.0, u_i = 0.0;
  uint32_t U0 = 0, c0 = 0;
  uint8_t b_bin = 0;
  bool valid_uni = false;
};

struct State {
  RootTable rt;
  PatriciaTrie pat;
  void init(uint32_t V) { rt.init(V); }
  void reset() { rt.clear(); pat.reset(); }
  inline void observe_first(uint32_t w) { rt.uni_get_and_inc(w); }
  inline uint32_t get_child(uint32_t parent, uint32_t tok) const {
    return (parent == 0u) ? rt.d1_get(tok) : pat.edge.get(PatriciaTrie::make_key(parent, tok));
  }
  inline void link_edge(uint32_t parent, uint32_t tok, uint32_t child) {
    if (parent == 0u) rt.d1_set(tok, child);
    else pat.edge.set_nz(PatriciaTrie::make_key(parent, tok), child);
  }
  inline void split_edge(const uint32_t* doc, uint32_t i, uint32_t w, uint32_t lim, uint32_t parent,
                         uint32_t edge_tok, uint32_t nid, const PatriciaTrie::Node& nd_copy, uint32_t match_d) {
    const uint32_t cloned_fh = (nd_copy.fhead != kNone32) ? pat.clone_foll(nd_copy.fhead) : kNone32;
    const uint32_t attach = static_cast<uint32_t>(pat.nodes.size()) + 1u;
    pat.nodes.push_back({nd_copy.Z, nd_copy.U, match_d, i, nd_copy.token_or_row, cloned_fh});
    if (nd_copy.U >= PatriciaTrie::kIndexAt) pat.index_followers(pat.nodes.back());
    (void)pat.get_and_update_node(pat.nodes[attach - 1u], w, i);
    link_edge(parent, edge_tok, attach);
    link_edge(attach, doc[nd_copy.ref_pos - 1u - match_d], nid);
    if (match_d < lim) link_edge(attach, doc[i - 1u - match_d], pat.add_leaf(i, w));
  }
  inline void finish_leaf(const uint32_t* doc, uint32_t i, uint32_t w, uint32_t lim,
                          uint32_t nid, const PatriciaTrie::Node& nd_copy, uint32_t match_d) {
    pat.nodes[nid - 1u].depth = match_d;
    if (match_d < lim && nd_copy.ref_pos > match_d) link_edge(nid, doc[nd_copy.ref_pos - 1u - match_d], pat.add_leaf(nd_copy.ref_pos, nd_copy.token_or_row));
    if (match_d < lim) link_edge(nid, doc[i - 1u - match_d], pat.add_leaf(i, w));
  }

  template <typename Fn>
  inline void walk_readonly(const uint32_t* doc, uint32_t i, uint32_t max_d, Fn&& on_seg) const {
    const uint32_t lim = std::min<uint32_t>(i, std::min<uint32_t>(max_d, kMaxTrieDepth));
    uint32_t cur = 0u, cur_d = 0u;
    while (cur_d < lim) {
      const uint32_t nid = get_child(cur, doc[i - 1u - cur_d]);
      if (!nid) break;
      const auto& nd = pat.nodes[nid - 1u];
      const uint32_t p1 = nd.ref_pos;
      const bool is_leaf = (nd.depth == kLeafDepth);
      const uint32_t edge_end = std::min(lim, is_leaf ? p1 : nd.depth);
      uint32_t match_d = cur_d + 1u;
      while (match_d < edge_end && doc[i - 1u - match_d] == doc[p1 - 1u - match_d]) ++match_d;
      on_seg(nid, nd, cur_d + 1u, match_d);
      if (is_leaf || match_d < nd.depth) break;
      cur = nid;
      cur_d = match_d;
    }
  }

  struct RangeHit { uint32_t d_lo, d_hi, Z, U, cnt; uint8_t hit_last; };
  inline uint32_t walk_and_update_trie(const uint32_t* doc, uint32_t i, uint32_t w, uint32_t max_d, RangeHit* out = nullptr) {
    const uint32_t lim = std::min<uint32_t>(i, std::min<uint32_t>(max_d, kMaxTrieDepth));
    uint32_t cur = 0, cur_d = 0, n_hits = 0;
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
      if (out) out[n_hits++] = {cur_d + 1u, match_d, nd_copy.Z, nd_copy.U, old_c, uint8_t(hit_last ? 1u : 0u)};
      if (is_leaf) { finish_leaf(doc, i, w, lim, nid, nd_copy, match_d); break; }
      if (split) { split_edge(doc, i, w, lim, cur, edge_tok, nid, nd_copy, match_d); break; }
      cur = nid;
      cur_d = match_d;
    }
    return n_hits;
  }

  inline void update_only(const uint32_t* doc, uint32_t i, uint32_t w, uint32_t max_d) {
    if (i == 0u) { observe_first(w); return; }
    (void)rt.uni_get_and_inc(w);
    if (max_d > 0u) (void)walk_and_update_trie(doc, i, w, max_d, nullptr);
  }

  inline void update_from_path(const uint32_t* doc, uint32_t i, uint32_t w, uint32_t max_d, const QueryPath& path) {
    (void)rt.uni_get_and_inc(w);
    if (max_d == 0u || i == 0u) return;
    const uint32_t lim = std::min<uint32_t>(i, std::min<uint32_t>(max_d, kMaxTrieDepth));
    if (path.n_segs == 0u) { rt.d1_set(doc[i - 1u], pat.add_leaf(i, w)); return; }
    for (uint32_t si = 0u; si + 1u < path.n_segs; ++si) (void)pat.get_and_update_node(pat.nodes[path.segs[si].nid - 1u], w, i);
    const auto& last = path.segs[path.n_segs - 1u];
    const uint32_t nid = last.nid;
    const auto nd_copy = pat.nodes[nid - 1u];
    const uint32_t match_d = last.d_hi;
    const bool is_leaf = (nd_copy.depth == kLeafDepth), split = !is_leaf && match_d < nd_copy.depth;
    if (!split) {
      (void)pat.get_and_update_node(pat.nodes[nid - 1u], w, i);
      if (is_leaf) finish_leaf(doc, i, w, lim, nid, nd_copy, match_d);
      else if (match_d < lim) link_edge(nid, doc[i - 1u - match_d], pat.add_leaf(i, w));
      return;
    }
    const uint32_t parent = (path.n_segs >= 2u) ? path.segs[path.n_segs - 2u].nid : 0u;
    split_edge(doc, i, w, lim, parent, doc[i - last.d_lo], nid, nd_copy, match_d);
  }
};

struct TrieCursor {
  bool alive = true, at_node = true, is_leaf = false;
  uint32_t cur_nid = 0u, edge_end = 0u, edge_ref = 0u;

  inline void seek(const State& cache, const QueryPath& path, uint32_t t) {
    alive = at_node = is_leaf = false;
    cur_nid = edge_end = edge_ref = 0u;
    if (t == 0u) { alive = at_node = true; return; }
    for (uint32_t si = 0u; si < path.n_segs; ++si) {
      const auto& sg = path.segs[si];
      if (sg.d_lo <= t && t <= sg.d_hi) {
        const auto& nd = cache.pat.nodes[sg.nid - 1u];
        const bool leaf = (nd.depth == kLeafDepth);
        const uint32_t e_end = leaf ? nd.ref_pos : nd.depth;
        if (t < e_end) { alive = true; cur_nid = sg.nid; edge_end = e_end; edge_ref = nd.ref_pos; is_leaf = leaf; }
        else if (!leaf) { alive = at_node = true; cur_nid = sg.nid; }
        break;
      }
    }
  }

  inline uint32_t step(const State& cache, const uint32_t* doc, uint32_t d, uint32_t ch) {
    if (!alive) return 0u;
    if (at_node) {
      const uint32_t nxt = cache.get_child(cur_nid, ch);
      if (!nxt) { alive = false; return 0u; }
      const auto& nd = cache.pat.nodes[nxt - 1u];
      const bool leaf = (nd.depth == kLeafDepth);
      const uint32_t e_end = leaf ? nd.ref_pos : nd.depth;
      if (d < e_end) { at_node = false; cur_nid = nxt; edge_end = e_end; edge_ref = nd.ref_pos; is_leaf = leaf; }
      else if (!leaf) { at_node = true; cur_nid = nxt; }
      else { alive = false; }
      return nxt;
    }
    if (doc[edge_ref - d] != ch) { alive = false; return 0u; }
    if (d == edge_end) { if (!is_leaf) at_node = true; else alive = false; }
    return cur_nid;
  }
};

struct SegRun {
  bool active = false, hl = false;
  uint32_t lo = 0u, hi = 0u, Z = 0u, U = 0u, c = 0u;
  uint64_t key = UINT64_MAX;
  template <typename FlushFn> inline void flush(FlushFn&& fn) {
    if (active) { fn(lo, hi, Z, U, c, hl); active = false; }
  }
  template <typename FlushFn, typename MakeFn>
  inline void push(uint32_t d, uint64_t k, FlushFn&& on_flush, MakeFn&& make_vals) {
    if (active && key == k) { hi = d; return; }
    flush(on_flush);
    make_vals(Z, U, c, hl);
    active = true;
    lo = hi = d;
    key = k;
  }
};
}  // namespace doc_cache

// ============================================================================
// [4b] 408-Param Hierarchical Gated Model & One-Pass Stationary Calibration
// ============================================================================
namespace gated {
static constexpr size_t kBaseNP = Discounts::n_param;  // 84
static constexpr size_t kSufOBins = 5;       // octave bands: 1, 2, 3..4, 5..8, 9+
static constexpr size_t kSufBBins = 7;       // b_ref: >=0.15, >=0.03, >=5e-3, >=5e-4, >=3e-5, >=1e-6, <1e-6
static constexpr size_t kZUBins = 8;
static constexpr size_t kCoarseDepthBins = 4;  // 1, 2, 3..4, 5+
static constexpr size_t kPi0BBins = 4;       // >=0.15, >=0.03, >=5e-3, <5e-3
static constexpr size_t kU0Bins = 6;         // u0_bin 0..5

static constexpr size_t kCacheOff = kBaseNP;                                                // 84
static constexpr size_t kCachePi0Off = kCacheOff;                                           // 24
static constexpr size_t kCachePhi0Off = kCachePi0Off + kPi0BBins * kU0Bins;                 // 5  (u0_bin 1..5)
static constexpr size_t kCachePiSufOff = kCachePhi0Off + (kU0Bins - 1);                     // 280
static constexpr size_t kCachePsiRecOff = kCachePiSufOff + kSufOBins * kSufBBins * kZUBins; // 4
static constexpr size_t kCacheOrd1Pi0Off = kCachePsiRecOff + kCoarseDepthBins;              // 6  (order=1 u0_bin 0..5)
static constexpr size_t kCacheOrd1Phi0Off = kCacheOrd1Pi0Off + kU0Bins;                     // 5  (order=1 u0_bin 1..5)
static constexpr size_t kCacheNP = (kCacheOrd1Phi0Off + (kU0Bins - 1)) - kCacheOff;         // 324

static constexpr size_t kTotalNP = kCacheOff + kCacheNP;
static constexpr uint64_t kSchemaTag = 0x4634303880000000ULL | (uint64_t(kBaseNP) << 20) | (uint64_t(kCacheNP) << 8);
static constexpr double kProbEps = 1e-6;

static inline uint32_t b7_of(double b_ref) {
  if (b_ref >= 0.15) return 0u;
  if (b_ref >= 0.03) return 1u;
  if (b_ref >= 0.005) return 2u;
  if (b_ref >= 5e-4) return 3u;
  if (b_ref >= 3e-5) return 4u;
  if (b_ref >= 1e-6) return 5u;
  return 6u;
}

static inline uint32_t pi0_b_of_b7(uint32_t b7) { return (b7 < 3u) ? b7 : 3u; }

static inline uint32_t u0_bin_of(uint64_t Z0, uint64_t U0) {
  if (Z0 <= U0) return 0u;
  const double exc = double(Z0 - U0), denom = double(U0) + 4.0;
  if (exc < 0.25 * denom) return 1u;
  if (exc < 1.0 * denom) return 2u;
  if (exc < 4.0 * denom) return 3u;
  if (exc < 16.0 * denom) return 4u;
  return 5u;
}

static inline uint32_t zu_bin_of(uint64_t Z, uint64_t U) {
  if (U == 1ULL) return (Z == 1ULL) ? 0u : ((Z == 2ULL) ? 1u : ((Z <= 5ULL) ? 2u : 3u));
  if (2ULL * Z < 3ULL * U) return 4u;
  if (Z < 3ULL * U) return 5u;
  if (Z < 8ULL * U) return 6u;
  return 7u;
}

template <typename Fn>
static inline void for_octave_bands(uint32_t d_lo, uint32_t d_hi, Fn&& fn) {
  static constexpr uint32_t kLo[7] = {1u, 2u, 3u, 5u, 9u, 17u, 33u};
  static constexpr uint32_t kHi[7] = {1u, 2u, 4u, 8u, 16u, 32u, 64u};
  for (uint32_t b = 0u; b < 7u; ++b) {
    if (d_lo <= kHi[b] && d_hi >= kLo[b]) fn(std::min<uint32_t>(b, uint32_t(kSufOBins - 1u)));
  }
}

static inline size_t idx_cache_pi0(uint32_t b4, uint32_t u0_bin) { return kCachePi0Off + size_t(b4) * kU0Bins + size_t(u0_bin); }
static inline size_t idx_cache_phi0(uint32_t u0_bin) { return kCachePhi0Off + size_t(u0_bin - 1u); }
static inline size_t idx_cache_pi_suf(uint32_t ob, uint32_t b7, uint32_t zu) {
  return kCachePiSufOff + (size_t(ob) * kSufBBins + size_t(b7)) * kZUBins + size_t(zu);
}
static inline size_t idx_cache_psi_rec(uint32_t ob) {
  return kCachePsiRecOff + size_t(std::min<uint32_t>(ob, uint32_t(kCoarseDepthBins - 1u)));
}
static inline size_t idx_cache_ord1_pi0(uint32_t u0_bin) { return kCacheOrd1Pi0Off + size_t(u0_bin); }
static inline size_t idx_cache_ord1_phi0(uint32_t u0_bin) { return kCacheOrd1Phi0Off + size_t(u0_bin - 1u); }

static inline double coord_eps(size_t j) {
  return j < kBaseNP ? Discounts::box_eps / double(1u + (j % 3u)) : kProbEps;
}

static inline double clip_coord(size_t j, double v) {
  const double eps = coord_eps(j);
  return std::clamp(v, eps, 1.0 - eps);
}

static constexpr uint16_t kInitU16[] = {
  60492, 55836, 52029, 55765, 42991, 37947, 54329, 40494, 32434, 52086, 40266, 34782, 59504, 38461, 24004, 57943,
  38745, 27579, 54569, 38056, 30629, 43584, 31778, 26582, 57964, 35523, 23117, 58693, 44852, 33603, 58597, 46053,
  36783, 58978, 51484, 45334, 56617, 39768, 25086, 60030, 48066, 35635, 60073, 48788, 42400, 48847, 47616, 50000,
  59532, 36145, 21668, 61973, 49989, 32656, 62204, 51286, 43784, 45679, 54707, 52691, 58742, 39945, 25813, 61496,
  48864, 38632, 62347, 49091, 45131, 52676, 54873, 52896, 62772, 40914, 26377, 64657, 53616, 40091, 62608, 51300,
  48216, 56761, 49814, 54998, 64270, 60527, 55321, 47083, 38515, 44142, 64699, 61674, 57603, 52291, 55133, 62534,
  65358, 64566, 62775, 63499, 64758, 64915, 65414, 65216, 65398, 65497, 65497, 65490, 16568, 35552, 43906, 44349,
  28504, 50398, 26312, 13219,  3207, 54463, 36310, 19453,  6393, 55875, 39709, 24891, 10967, 57801, 46425, 36194,
  28690, 61663, 52178, 43875, 23580, 61398, 58365, 54357, 49682, 63842, 60209, 52362, 31839, 64182, 63061, 62233,
  61897, 63435, 61430, 55954, 37235, 64729, 63940, 63856, 63971, 64871, 60817, 60262, 47640, 65271, 64946, 65046,
  64952, 65437, 65009, 64659, 58182, 65509, 65507, 65487, 65393, 48682, 29903, 18378,  7579, 59483, 44670, 30019,
  10592, 47790, 27381, 15310,  5450, 57782, 40973, 24861,  9241, 49752, 35535, 23896, 10509, 55368, 42819, 30136,
  17992, 55448, 46431, 36910, 22774, 57370, 50760, 42530, 34023, 61791, 57274, 50535, 38650, 62243, 59909, 56957,
  51400, 64121, 62331, 57833, 46485, 64343, 63475, 63052, 61048, 65029, 64918, 62994, 55944, 65335, 65103, 64810,
  63840, 50340, 36652, 26043, 15648, 61867, 50560, 39479, 29638, 51619, 35610, 23545, 12635, 62057, 50766, 39549,
  34025, 43128, 29648, 18457,  8723, 58536, 47901, 37197, 22397, 47404, 34711, 23825, 10931, 57936, 51680, 41388,
  27363, 53030, 40934, 29998, 16596, 58862, 52389, 42747, 31067, 59672, 51431, 41787, 26047, 61093, 56733, 50472,
  44214, 63783, 59448, 51236, 39159, 63980, 61354, 59046, 59816, 48103, 39433, 31427, 22941, 63007, 54572, 44412,
  44766, 47857, 38554, 32284, 18139, 63109, 54344, 48636, 30284, 41902, 33332, 26112, 17116, 61809, 52579, 47379,
  24984, 38399, 29066, 21603, 15577, 58789, 51557, 44919, 34771, 46150, 34887, 26819, 17468, 59029, 52520, 44718,
  35198, 54917, 42677, 33635, 21297, 61170, 55755, 45998, 29709, 60745, 51999, 42221, 25969, 62528, 58054, 51938,
  58085, 39159, 34607, 28967, 23919, 62794, 59081, 54057, 47438, 47676, 40602, 33988, 21782, 64406, 62180, 61384,
  51128, 51581, 42645, 34376, 22855, 64748, 61351, 58546, 52453, 47277, 39861, 32099, 23682, 62470, 57751, 50557,
  41108, 44033, 37341, 31877, 25708, 61239, 56191, 48518, 42060, 44711, 38961, 34360, 29912, 60033, 54424, 47908,
  41426, 50690, 44190, 39303, 28527, 61338, 56748, 53379, 59286, 13026, 20357, 14531, 21158, 63364, 53512, 43048,
  32065, 23860,  7532, 13673, 34755, 45050, 57400, 64309
};
static_assert(sizeof(kInitU16) / sizeof(kInitU16[0]) == kTotalNP, "kInitU16 size mismatch");

static inline double default_param(size_t j) {
  return clip_coord(j, (double(kInitU16[j]) + 0.5) * (1.0 / 65536.0));
}

static inline std::array<double, kTotalNP> default_params() {
  std::array<double, kTotalNP> p{};
  for (size_t j = 0; j < kTotalNP; ++j) p[j] = default_param(j);
  return p;
}

static inline double pow2_neg(uint32_t n) {
  static constexpr auto t = [] {
    std::array<double, Discounts::k_tail_table + 1> a{};
    double v = 1.0;
    for (size_t i = 0; i < a.size(); ++i) { a[i] = v; v *= 0.5; }
    return a;
  }();
  return __builtin_expect(n < t.size(), 1) ? t[n] : (n <= 1074u ? std::ldexp(1.0, -int(n)) : 0.0);
}

struct Cfg {
  std::array<double, kTotalNP> p{};
  double prod_ord[Discounts::n_bins][Discounts::k_ord][Discounts::k_ord]{};
  double q_over_p[Discounts::n_bins][Discounts::k_ord]{};
  double tail_pow[Discounts::n_bins][Discounts::k_tail_table + 1]{};
  double geom_minus_nxn[Discounts::n_bins][Discounts::k_tail_table + 1]{};

  void set_slice(size_t off, size_t len, const double* raw) {
    for (size_t j = off; j < off + len; ++j) {
      const double v = (raw && std::isfinite(raw[j])) ? raw[j] : default_param(j);
      p[j] = clip_coord(j, v);
    }
  }

  void set(const double* raw) {
    set_slice(0, kTotalNP, raw);
    for (size_t b = 0; b < Discounts::n_bins; ++b) {
      for (uint32_t lo = 2u; lo < Discounts::k_ord; ++lo) {
        const double x_lo = p[Discounts::pidx(lo, b, 0)];
        q_over_p[b][lo] = (1.0 - x_lo) / x_lo;
        double pr = 1.0;
        for (uint32_t hi = lo; hi < Discounts::k_ord; ++hi) {
          pr *= p[Discounts::pidx(hi, b, 0)];
          prod_ord[b][lo][hi] = pr;
        }
      }
      const double x8 = p[Discounts::pidx(Discounts::k_ord, b, 0)];
      const double one_minus_x8 = 1.0 - x8;
      tail_pow[b][0] = 1.0;
      geom_minus_nxn[b][0] = 0.0;
      double sk = 0.0;
      for (uint32_t n = 1; n <= Discounts::k_tail_table; ++n) {
        tail_pow[b][n] = tail_pow[b][n - 1] * x8;
        geom_minus_nxn[b][n] = one_minus_x8 * sk;
        sk += double(n) * tail_pow[b][n];
      }
    }
  }

  [[gnu::always_inline]] inline double product_ord(uint32_t lo_ord, uint32_t hi_e, size_t b) const {
    if (lo_ord > hi_e) return 1.0;
    if (__builtin_expect(hi_e < Discounts::k_ord, 1)) return prod_ord[b][lo_ord][hi_e];
    const double head = (lo_ord < Discounts::k_ord) ? prod_ord[b][lo_ord][Discounts::k_ord - 1] : 1.0;
    const uint32_t n_tail = hi_e - std::max<uint32_t>(lo_ord, Discounts::k_ord) + 1u;
    return head * Discounts::tail_power(tail_pow[b], n_tail);
  }

  inline void accum_tail(size_t b, uint32_t n, double scale, double& A, double& B) const {
    if (__builtin_expect(n <= Discounts::k_tail_table, 1)) {
      A += scale * (1.0 - tail_pow[b][n]);
      B += scale * geom_minus_nxn[b][n];
    } else {
      const double x = tail_pow[b][1], log_xn = double(n) * std::log(x);
      const double q = (1.0 - x) / x;
      A += scale * -std::expm1(log_xn);
      B += scale * (-std::expm1(log_xn + std::log1p(double(n) * q)) / q);
    }
  }
};

[[gnu::always_inline]] static inline void accum_gate(
    double* acc_A, double* acc_B, size_t idx, double W, double g, double p_true, double p_false) {
  const double diff = p_true - p_false;
  if (diff >= 0.0) acc_B[idx] += W * g * diff;
  else acc_A[idx] += W * (1.0 - g) * (-diff);
}

[[gnu::always_inline]] static inline double base_cont_r(const Cfg& cfg, size_t bi, uint64_t c, double inv_val) {
  if (!c) return 0.0;
  const uint32_t r = (c < 3ULL) ? uint32_t(c - 1ULL) : 2u;
  return (double(c - uint64_t(r + 1u)) + double(r + 1u) * (1.0 - cfg.p[bi + r])) * inv_val;
}

[[gnu::always_inline]] static inline double base_gam(const Cfg& cfg, size_t bi, uint64_t b0, uint64_t b1, uint64_t b2, double inv_val) {
  const double S = double(b0) * cfg.p[bi + 0] + double(b1) * (2.0 * cfg.p[bi + 1]) + double(b2) * (3.0 * cfg.p[bi + 2]);
  return std::min(1.0, S * inv_val);
}

[[gnu::always_inline]] static inline double base_bfac(uint64_t b0, uint64_t b1, uint64_t b2, double inv_val) {
  return std::min(1.0, 0.5 * (double(b0) + 2.0 * double(b1) + 3.0 * double(b2)) * inv_val);
}

struct CacheBack {
  uint8_t has_rec;
  uint16_t idx_pi, idx_rec;
  double p_in, q_loc, q_last, q_cnt;
};

template <bool AccumStats, bool TrackK = false>
[[gnu::always_inline]] static inline void cache_suffix_step(
    double& p, double* K_suf, const Cfg& cfg, uint32_t b7, uint32_t oband,
    uint64_t Z, uint32_t U, uint32_t c, bool hit_last, CacheBack* bk = nullptr) {
  const uint32_t zu_bin = zu_bin_of(Z, uint64_t(U));
  const uint16_t idx_pi = uint16_t(idx_cache_pi_suf(oband, b7, zu_bin));
  const double pi = cfg.p[idx_pi];
  double q_loc;
  if (U <= 1u) {
    q_loc = (c > 0u) ? 1.0 : 0.0;
    if constexpr (AccumStats) *bk = {0u, idx_pi, 0u, p, q_loc, 0.0, 0.0};
  } else {
    const uint16_t idx_rec = uint16_t(idx_cache_psi_rec(oband));
    const double psi = cfg.p[idx_rec];
    const double q_last = hit_last ? 1.0 : 0.0;
    const double q_cnt = (c > 0u) ? (double(c) * fast_inv_count(Z)) : 0.0;
    q_loc = psi * q_last + (1.0 - psi) * q_cnt;
    if constexpr (AccumStats) *bk = {1u, idx_pi, idx_rec, p, q_loc, q_last, q_cnt};
  }
  p = pi * p + (1.0 - pi) * q_loc;
  if constexpr (TrackK) *K_suf *= pi;
}

template <bool TrackK = false>
[[gnu::always_inline]] static inline void apply_cache_range(
    double& p, double* K_suf, const Cfg& cfg, uint32_t b7, uint32_t d_lo, uint32_t d_hi,
    uint64_t Z, uint32_t U, uint32_t c, bool hit_last) {
  for_octave_bands(d_lo, d_hi, [&](uint32_t oband) {
    cache_suffix_step<false, TrackK>(p, K_suf, cfg, b7, oband, Z, U, c, hit_last);
  });
}

static inline double cache_uni_step(double p_glob, const Cfg& cfg, uint32_t b7, uint64_t Z0, uint32_t U0, uint64_t c0,
                                    double* out_pi0 = nullptr, double* out_dp_dZ = nullptr, double* out_dp_dU = nullptr) {
  if (Z0 == 0ULL || U0 == 0u) {
    if (out_pi0) *out_pi0 = 1.0;
    if (out_dp_dZ) *out_dp_dZ = 0.0;
    if (out_dp_dU) *out_dp_dU = 0.0;
    return p_glob;
  }
  const uint32_t u0_bin = u0_bin_of(Z0, U0);
  const double pi0 = cfg.p[idx_cache_pi0(pi0_b_of_b7(b7), u0_bin)];
  const bool has_phi0 = (Z0 > U0);
  const double inv_U0 = fast_inv_count(U0);
  const double q0_unif = (c0 > 0ULL) ? inv_U0 : 0.0;
  double q0_loc = q0_unif;
  double dp_dZ = 0.0, dp_dU = 0.0;
  if (has_phi0) {
    const double phi0 = cfg.p[idx_cache_phi0(u0_bin)];
    const double inv_E0 = fast_inv_count(Z0 - U0);
    const double q0_exc = (c0 > 1ULL) ? (double(c0 - 1ULL) * inv_E0) : 0.0;
    q0_loc = phi0 * q0_exc + (1.0 - phi0) * q0_unif;
    if (out_dp_dZ) dp_dZ = -(1.0 - pi0) * phi0 * q0_exc * inv_E0;
    if (out_dp_dU) dp_dU = (1.0 - pi0) * (phi0 * q0_exc * inv_E0 - (1.0 - phi0) * q0_unif * inv_U0);
  } else {
    if (out_dp_dU) dp_dU = -(1.0 - pi0) * q0_unif * inv_U0;
  }
  if (out_pi0) *out_pi0 = pi0;
  if (out_dp_dZ) *out_dp_dZ = dp_dZ;
  if (out_dp_dU) *out_dp_dU = dp_dU;
  return pi0 * p_glob + (1.0 - pi0) * q0_loc;
}

static inline doc_cache::QueryOut cache_query_only(
    const doc_cache::State& cache, const uint32_t* doc, uint32_t i, uint32_t w,
    double p_glob, double b_ref, uint32_t max_d, const Cfg& cfg, doc_cache::QueryPath& path) {
  doc_cache::QueryOut q{};
  path.clear();
  const uint32_t U0 = cache.rt.distinct(), c0 = cache.rt.uni_get(w);
  const uint32_t b_bin = b7_of(b_ref);
  q.U0 = U0;
  q.c0 = c0;
  q.b_bin = uint8_t(b_bin);
  q.p_glob = p_glob;
  q.valid_uni = (i > 0u && U0 > 0u);
  double pi0 = 1.0, dp_dZ = 0.0, dp_dU = 0.0;
  double p = cache_uni_step(p_glob, cfg, b_bin, uint64_t(i), U0, uint64_t(c0), &pi0, &dp_dZ, &dp_dU);
  q.p_uni = p;
  q.k_0 = pi0;
  double K_suf = 1.0;
  if (max_d > 0u) {
    cache.walk_readonly(doc, i, max_d, [&](uint32_t nid, const doc_cache::PatriciaTrie::Node& nd, uint32_t d_lo, uint32_t d_hi) {
      const uint32_t old_c = cache.pat.foll_count(nd, w);
      const bool hit_last = (doc[nd.ref_pos] == w);
      path.segs[path.n_segs++] = {nid, d_lo, d_hi, nd.Z, nd.U, old_c, nd.ref_pos, uint8_t(hit_last)};
      path.max_d = d_hi;
      apply_cache_range<true>(p, &K_suf, cfg, b_bin, d_lo, d_hi, uint64_t(nd.Z), nd.U, old_c, hit_last);
    });
  }
  q.P = p;
  q.K_eff = K_suf;
  if (q.valid_uni && q.P > kProbFloor && q.P < 1.0) {
    const double sc = (q.K_eff * kInvLn2) / q.P;
    q.g_i = -sc * dp_dZ;
    q.u_i = sc * dp_dU;
  }
  return q;
}

static inline double cache_hit_gain_corr(const doc_cache::QueryOut& q, const Cfg& cfg, double bits_00, uint32_t Z0,
                                         uint32_t delta_c, uint32_t delta_Z, int32_t delta_U) {
  if (!q.valid_uni || !delta_c) return 0.0;
  const uint64_t Zn = uint64_t(Z0) + uint64_t(delta_Z);
  const uint32_t Un = uint32_t(std::max<int64_t>(1, int64_t(q.U0) + int64_t(delta_U)));
  const uint64_t cn = uint64_t(q.c0) + uint64_t(delta_c);
  const double p_uni_n = cache_uni_step(q.p_glob, cfg, uint32_t(q.b_bin), Zn, Un, cn);
  const double P_pre_n = std::max(0.0, q.P + q.K_eff * (p_uni_n - q.p_uni));
  return (bits_00 - token_bits(P_pre_n)) - (-q.g_i * double(delta_Z) + q.u_i * double(delta_U));
}

static inline double cache_split_step(
    const doc_cache::State& cache, const uint32_t* doc, uint32_t i, uint32_t src_w, const uint32_t* seq, uint32_t j,
    uint32_t h_src, uint32_t last_w_pos, uint32_t max_d, double p_glob, double b_ref,
    uint64_t Z_uni, uint32_t U_uni, uint64_t c_uni, const Cfg& cfg, const doc_cache::QueryPath& orig_path) {
  if (Z_uni == 0ULL) return p_glob;
  const uint32_t b_bin = b7_of(b_ref);
  double p = cache_uni_step(p_glob, cfg, b_bin, Z_uni, U_uni, c_uni);
  if (max_d == 0u) return p;
  const uint32_t piece = seq[j];
  if (j == 0u) {
    for (uint32_t si = 0u; si < orig_path.n_segs; ++si) {
      const auto& sg = orig_path.segs[si];
      uint32_t cp = sg.old_c, Up = sg.U;
      bool hlp = (sg.hit_last != 0u);
      if (piece != src_w) {
        const uint32_t ca = cache.pat.foll_count(cache.pat.nodes[sg.nid - 1u], piece);
        cp = ca + sg.old_c;
        Up = sg.U - ((ca > 0u && sg.old_c > 0u) ? 1u : 0u);
        hlp = hlp || (doc[sg.ref_pos] == piece);
      }
      apply_cache_range(p, nullptr, cfg, b_bin, sg.d_lo, sg.d_hi, uint64_t(sg.Z), Up, cp, hlp);
    }
    return p;
  }
  const uint32_t lim = std::min<uint32_t>(i + j, std::min<uint32_t>(max_d, doc_cache::kMaxTrieDepth));
  doc_cache::TrieCursor cur;
  doc_cache::SegRun run;
  uint32_t oseg = 0u;
  auto emit_run = [&](uint32_t lo, uint32_t hi, uint32_t Z, uint32_t U, uint32_t c, bool hl) {
    apply_cache_range(p, nullptr, cfg, b_bin, lo, hi, uint64_t(Z), U, c, hl);
  };
  for (uint32_t d = 1u; d <= lim; ++d) {
    const uint32_t ch = (d <= j) ? seq[j - d] : doc[i - (d - j)];
    const uint32_t nid_A = cur.step(cache, doc, d, ch);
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
    // Injected supports are nested, so equal counts imply identical matches across the split boundary.
    const uint64_t key = (uint64_t(nid_A) << 32) | add;
    run.push(d, key, emit_run, [&](uint32_t& Zp, uint32_t& Up, uint32_t& cp, bool& hlp) {
      if (!nid_A) { Zp = add; Up = 1u; cp = add; hlp = false; }
      else {
        const auto& nd = cache.pat.nodes[nid_A - 1u];
        const uint32_t c_orig = cache.pat.foll_count(nd, piece);
        Zp = nd.Z + add;
        cp = c_orig + add;
        Up = nd.U + ((add > 0u && c_orig == 0u) ? 1u : 0u);
        hlp = (add > 0u && inj_hl && inj_ref >= nd.ref_pos) ? true : (doc[nd.ref_pos] == piece);
      }
    });
  }
  run.flush(emit_run);
  return p;
}

static inline double cache_hit_gain_corr_signed(const doc_cache::QueryOut& q, const Cfg& cfg, double bits_00, uint32_t Z0,
                                                int64_t delta_c, int64_t delta_Z, int32_t delta_U) {
  if (!q.valid_uni || (!delta_c && !delta_Z && !delta_U)) return 0.0;
  const uint64_t Zn = uint64_t(std::max<int64_t>(1, int64_t(Z0) + delta_Z));
  const uint32_t Un = uint32_t(std::max<int64_t>(1, int64_t(q.U0) + int64_t(delta_U)));
  const uint64_t cn = uint64_t(std::max<int64_t>(0, int64_t(q.c0) + delta_c));
  const double p_uni_n = cache_uni_step(q.p_glob, cfg, uint32_t(q.b_bin), Zn, Un, cn);
  const double P_pre_n = std::max(0.0, q.P + q.K_eff * (p_uni_n - q.p_uni));
  return (bits_00 - token_bits(P_pre_n)) - (-q.g_i * double(delta_Z) + q.u_i * double(delta_U));
}

struct GenMatchPath {
  struct Hit { uint32_t count, last; };
  Hit hits[doc_cache::kMaxTrieDepth + 1u];
  uint32_t max_d;
  inline Hit get(uint32_t d) const { return d <= max_d ? hits[d] : Hit{}; }
};

struct GenMatchHistory {
  struct Node { uint32_t depth; GenMatchPath::Hit hit; };
  std::vector<Node> nodes;
  FlatMap<uint64_t, 256> edges;
  void clear() { nodes.clear(); edges.clear(); }
  static inline uint64_t key(uint32_t parent, uint32_t tok) { return (uint64_t(parent) << 32) | tok; }
  inline uint32_t append(uint32_t depth, uint32_t count, uint32_t pos) {
    nodes.push_back({depth, {count, pos}});
    return uint32_t(nodes.size());
  }

  // Each rule has a compressed reverse trie over the original document. Snapshot each edge before insertion.
  inline void observe(const uint32_t* doc, uint32_t i, uint32_t& root, GenMatchPath& prev) {
    const uint32_t lim = std::min(i, doc_cache::kMaxTrieDepth);
    if (!root) {
      prev.max_d = 0u;
      prev.hits[0] = {};
      root = append(lim, 1u, i);
      return;
    }
    uint32_t* link = &root;
    uint32_t d = 0u;
    for (;;) {
      const uint32_t nid = *link;
      const auto nd = nodes[nid - 1u];
      const uint32_t lo = d;
      while (d < nd.depth && doc[i - 1u - d] == doc[nd.hit.last - 1u - d]) ++d;
      std::fill(prev.hits + lo, prev.hits + d + 1u, nd.hit);
      prev.max_d = d;
      if (d < nd.depth) {
        const uint32_t mid = append(d, nd.hit.count + 1u, i);
        *link = mid;
        edges.set_nz(key(mid, doc[nd.hit.last - 1u - d]), nid);
        edges.set_nz(key(mid, doc[i - 1u - d]), append(lim, 1u, i));
        return;
      }
      nodes[nid - 1u].hit = {nd.hit.count + 1u, i};
      if (d == lim) return;
      link = &edges.upsert(key(nid, doc[i - 1u - d]));
      if (!*link) {
        *link = append(lim, 1u, i);
        return;
      }
      ++d;
    }
  }
};

static inline double cache_gen_match_step(
    const doc_cache::State& cache, const uint32_t* doc, uint32_t i, uint32_t V,
    const uint32_t* src, uint32_t p_len, const uint32_t* dst, uint32_t j,
    const GenMatchPath& prev, bool all_s0_matched, uint32_t max_d,
    double p_glob, double b_ref, uint64_t Z_uni, uint32_t U_uni, uint64_t c_uni,
    const Cfg& cfg, const doc_cache::QueryPath& orig_path) {
  if (Z_uni == 0ULL) return p_glob;
  const uint32_t b_bin = b7_of(b_ref);
  double p = cache_uni_step(p_glob, cfg, b_bin, Z_uni, U_uni, c_uni);
  const uint32_t d_lim = std::min<uint32_t>(max_d, doc_cache::kMaxTrieDepth);
  if (d_lim == 0u) return p;
  const uint32_t piece = dst[j];
  if (j == 0u && all_s0_matched) {
    // O(1) exact fast path: every prior s0 in this doc was replaced by dst[0]
    for (uint32_t si = 0u; si < orig_path.n_segs; ++si) {
      const auto& sg = orig_path.segs[si];
      if (sg.d_lo > d_lim) break;
      const uint32_t seg_hi = std::min(sg.d_hi, d_lim);
      uint32_t cp = sg.old_c, Up = sg.U;
      bool hlp = (sg.hit_last != 0u);
      if (piece != src[0] && piece < V) {
        const uint32_t ca = cache.pat.foll_count(cache.pat.nodes[sg.nid - 1u], piece);
        cp = ca + sg.old_c;
        Up = sg.U - ((ca > 0u && sg.old_c > 0u) ? 1u : 0u);
        hlp = hlp || (doc[sg.ref_pos] == piece);
      }
      apply_cache_range(p, nullptr, cfg, b_bin, sg.d_lo, seg_hi, uint64_t(sg.Z), Up, cp, hlp);
    }
    return p;
  }
  if (j == 0u) {
    for (uint32_t si = 0u; si < orig_path.n_segs; ++si) {
      const auto& sg = orig_path.segs[si];
      if (sg.d_lo > d_lim) break;
      const uint32_t seg_hi = std::min(sg.d_hi, d_lim);
      uint32_t cp = sg.old_c, Up = sg.U;
      bool hlp = (sg.hit_last != 0u);
      if (piece != src[0]) {
        // The original positions, hence also their matched subset, are constant along this edge.
        const auto hit = prev.get(sg.d_lo);
        const uint32_t ca = (piece < V) ? cache.pat.foll_count(cache.pat.nodes[sg.nid - 1u], piece) : 0u;
        const uint32_t cb = std::min(hit.count, sg.old_c);
        cp = ca + cb;
        const int32_t du = (cb > 0u && ca == 0u ? 1 : 0) - (cb == sg.old_c && sg.old_c > 0u ? 1 : 0);
        Up = uint32_t(std::max<int32_t>(1, int32_t(sg.U) + du));
        hlp = (piece < V && doc[sg.ref_pos] == piece) || (cb > 0u && sg.ref_pos == hit.last && hit.last + p_len <= i);
      }
      apply_cache_range(p, nullptr, cfg, b_bin, sg.d_lo, seg_hi, uint64_t(sg.Z), Up, cp, hlp);
    }
    return p;
  }
  const uint32_t lim = std::min<uint32_t>(i + j, d_lim);
  doc_cache::TrieCursor cur;
  bool trie_alive = true;
  doc_cache::SegRun run;
  auto emit_run = [&](uint32_t lo, uint32_t hi, uint32_t Z, uint32_t U, uint32_t c, bool hl) {
    apply_cache_range(p, nullptr, cfg, b_bin, lo, hi, uint64_t(Z), U, c, hl);
  };
  for (uint32_t d = 1u; d <= lim; ++d) {
    const uint32_t ch = (d <= j) ? dst[j - d] : doc[i - (d - j)];
    uint32_t nid_A = 0u;
    if (trie_alive) {
      if (ch < V) nid_A = cur.step(cache, doc, d, ch);
      else trie_alive = false;
      if (!nid_A) trie_alive = false;
    }
    const auto hit = prev.get(d <= j ? 0u : d - j);
    const uint32_t add = hit.count, last_mp = hit.last;
    if (!nid_A && !add) break;
    const uint64_t key = (uint64_t(nid_A) << 32) | add;
    run.push(d, key, emit_run, [&](uint32_t& Zp, uint32_t& Up, uint32_t& cp, bool& hlp) {
      if (!nid_A) { Zp = add; Up = 1u; cp = add; hlp = false; }
      else {
        const auto& nd = cache.pat.nodes[nid_A - 1u];
        const uint32_t c_orig = (piece < V) ? cache.pat.foll_count(nd, piece) : 0u;
        Zp = nd.Z + add;
        cp = c_orig + add;
        Up = nd.U + ((add > 0u && c_orig == 0u) ? 1u : 0u);
        hlp = (add > 0u && last_mp >= nd.ref_pos) ? true : ((piece < V) && (doc[nd.ref_pos] == piece));
      }
    });
  }
  run.flush(emit_run);
  return p;
}

template <bool Split>
static inline double cache_right_step(
    const doc_cache::State& cache, const uint32_t* doc, uint32_t i, uint32_t V, uint32_t z, uint32_t t,
    uint32_t p_len, const uint32_t* dst, uint32_t q_len, uint32_t shared_tail,
    double p_glob, double b_ref, const doc_cache::QueryOut& q, const Cfg& cfg,
    const doc_cache::QueryPath& orig_path, bool* dst_survives) {
  if (!i) return p_glob;
  constexpr uint32_t d_lim = doc_cache::kMaxTrieDepth;
  const uint32_t b_bin = b7_of(b_ref);
  double p = cache_uni_step(p_glob, cfg, b_bin, i, q.U0, q.c0);
  doc_cache::State::RangeHit pending{};
  auto flush_seg = [&]() {
    if (pending.d_lo) apply_cache_range(p, nullptr, cfg, b_bin, pending.d_lo, pending.d_hi,
                                       pending.Z, pending.U, pending.cnt, pending.hit_last);
  };
  auto emit_seg = [&](uint32_t lo, uint32_t hi, uint32_t Z, uint32_t U, uint32_t c, bool hl) {
    if (pending.d_lo && lo == pending.d_hi + 1u && Z == pending.Z && U == pending.U && c == pending.cnt && hl == pending.hit_last) {
      pending.d_hi = hi;
      return;
    }
    flush_seg();
    pending = {lo, hi, Z, U, c, uint8_t(hl)};
  };
  uint32_t si = 0u;
  for (; si < orig_path.n_segs; ++si) {
    const auto& sg = orig_path.segs[si];
    if (sg.d_lo > t) break;
    emit_seg(sg.d_lo, std::min(sg.d_hi, t), sg.Z, sg.U, sg.old_c, sg.hit_last);
    if (sg.d_hi > t) break;
  }
  if (t > orig_path.max_d || t >= d_lim) { flush_seg(); return p; }
  const uint32_t src_dep = t + p_len, dst_dep = t + q_len;
  while (si < orig_path.n_segs && orig_path.segs[si].d_hi < src_dep) ++si;
  const auto* src = si < orig_path.n_segs ? &orig_path.segs[si] : nullptr;

  // Splits shift the source row onto the full target; general rules merge it there first.
  const uint32_t j_max = std::min(Split ? q_len - 1u : q_len, d_lim - t);
  doc_cache::TrieCursor cur;
  cur.seek(cache, orig_path, t);
  doc_cache::SegRun run;
  for (uint32_t j = 1u; j <= j_max; ++j) {
    const uint32_t d = t + j, ch = dst[q_len - j];
    if constexpr (!Split) {
      if (ch >= V || (shared_tail == p_len && j > p_len)) cur.alive = false;
    }
    const uint32_t nid = cur.step(cache, doc, d, ch);
    if (!nid && !src) break;
    run.push(d, nid, emit_seg, [&](uint32_t& Z, uint32_t& U, uint32_t& c, bool& hl) {
      if (!nid || (src && nid == src->nid)) {
        Z = src->Z; U = src->U; c = src->old_c; hl = src->hit_last;
        return;
      }
      const auto& nd = cache.pat.nodes[nid - 1u];
      Z = nd.Z; U = nd.U; c = cache.pat.foll_count(nd, z); hl = (doc[nd.ref_pos] == z);
      if constexpr (!Split) {
        if (q_len == 1u && c) *dst_survives = true;
        if (j <= shared_tail) return;
      }
      if (src) {
        Z += src->Z;
        c += src->old_c;
        U = cache.pat.union_size(nid, src->nid);
        if (src->ref_pos > nd.ref_pos) hl = src->hit_last;
      }
    });
  }
  run.flush(emit_seg);
  const uint32_t first = Split ? src_dep : src_dep + 1u;
  for (; si < orig_path.n_segs; ++si) {
    const auto& sg = orig_path.segs[si];
    if (sg.d_hi < first) continue;
    const uint32_t lo = dst_dep + (std::max(sg.d_lo, first) - src_dep);
    if (lo > d_lim) break;
    const uint32_t hi = std::min(dst_dep + (sg.d_hi - src_dep), d_lim);
    emit_seg(lo, hi, sg.Z, sg.U, sg.old_c, sg.hit_last);
  }
  flush_seg();
  return p;
}

struct BaseLayer {
  uint8_t is_unif, bin, ko;
  union {
    struct { uint32_t lo_ord, hi_ord; };
    struct { uint32_t b0, b1, b2; };
  };
  uint64_t c;
  double inv_val;
};
static_assert(sizeof(BaseLayer) == 32);

struct LayerBack {
  double p_in, b_eff;
};

struct CacheStep {
  uint64_t Z;
  uint32_t U, c;
  uint8_t dbin, hit_last;
};
static_assert(sizeof(CacheStep) == 24);

template <size_t kCap = 64>
struct LayerBuf {
  BaseLayer stk[kCap];
  std::vector<BaseLayer> heap;
  size_t n = 0;
  bool spilled = false;
  [[gnu::always_inline]] inline void clear() { n = 0; spilled = false; }
  [[gnu::always_inline]] inline size_t size() const { return n; }
  [[gnu::always_inline]] inline BaseLayer* data() { return spilled ? heap.data() : stk; }
  [[gnu::always_inline]] inline const BaseLayer* data() const { return spilled ? heap.data() : stk; }
  [[gnu::always_inline]] inline BaseLayer& push_slot() {
    if (__builtin_expect(!spilled && n < kCap, 1)) return stk[n++];
    if (!spilled) { heap.assign(stk, stk + n); spilled = true; }
    heap.emplace_back();
    ++n;
    return heap.back();
  }
  [[gnu::always_inline]] inline void push_unif(uint8_t bin, uint32_t lo_ord, uint32_t hi_ord, double inv_val) {
    BaseLayer& L = push_slot();
    L.is_unif = 1u; L.bin = bin; L.lo_ord = lo_ord; L.hi_ord = hi_ord; L.inv_val = inv_val;
  }
  [[gnu::always_inline]] inline void push_cont(uint8_t bin, uint8_t ko, uint64_t c, uint32_t b0, uint32_t b1, uint32_t b2, double inv_val) {
    BaseLayer& L = push_slot();
    L.is_unif = 0u; L.bin = bin; L.ko = ko;
    L.b0 = b0; L.b1 = b1; L.b2 = b2; L.c = c; L.inv_val = inv_val;
  }
};

template <size_t kCap = 64>
struct BackBuf {
  LayerBack stk[kCap];
  std::vector<LayerBack> heap;
  [[gnu::always_inline]] inline LayerBack* ensure(size_t n) {
    if (__builtin_expect(n <= kCap, 1)) return stk;
    if (heap.size() < n) heap.resize(n);
    return heap.data();
  }
};

struct alignas(64) Acc {
  std::array<double, kTotalNP> A{}, B{};
};

struct UniCacheBack {
  size_t idx_pi0 = 0, idx_phi0 = 0;
  double p_in = 0.0, q0_loc = 0.0, q0_exc = 0.0, q0_unif = 0.0;
  bool has_phi0 = false;
};

template <bool AccumStats, bool IsOrd1>
[[gnu::always_inline]] static inline double uni_cache_step(
    double p_in, const Cfg& cfg, uint32_t b7, uint64_t Z0, uint32_t U0, uint32_t c0, UniCacheBack* bk = nullptr) {
  if (Z0 == 0ULL || U0 == 0u) {
    if constexpr (AccumStats) *bk = {};
    return p_in;
  }
  const uint32_t u0_bin = u0_bin_of(Z0, uint64_t(U0));
  const size_t idx_pi0 = IsOrd1 ? idx_cache_ord1_pi0(u0_bin) : idx_cache_pi0(pi0_b_of_b7(b7), u0_bin);
  const double pi0 = cfg.p[idx_pi0];
  const bool has_phi0 = (Z0 > uint64_t(U0));
  const double q0_unif = (c0 > 0u) ? fast_inv_count(U0) : 0.0;
  double q0_exc = 0.0, q0_loc = q0_unif;
  size_t idx_phi0 = 0;
  if (has_phi0) {
    idx_phi0 = IsOrd1 ? idx_cache_ord1_phi0(u0_bin) : idx_cache_phi0(u0_bin);
    const double phi0 = cfg.p[idx_phi0];
    q0_exc = (c0 > 1u) ? (double(c0 - 1u) * fast_inv_count(Z0 - uint64_t(U0))) : 0.0;
    q0_loc = phi0 * q0_exc + (1.0 - phi0) * q0_unif;
  }
  if constexpr (AccumStats) *bk = {idx_pi0, idx_phi0, p_in, q0_loc, q0_exc, q0_unif, has_phi0};
  return pi0 * p_in + (1.0 - pi0) * q0_loc;
}

[[gnu::always_inline]] static inline void uni_cache_bwd(
    double& W, const Cfg& cfg, const UniCacheBack& bk, double* acc_A, double* acc_B) {
  const double pi0 = cfg.p[bk.idx_pi0];
  accum_gate(acc_A, acc_B, bk.idx_pi0, W, pi0, bk.p_in, bk.q0_loc);
  if (bk.has_phi0) {
    const double phi0 = cfg.p[bk.idx_phi0];
    accum_gate(acc_A, acc_B, bk.idx_phi0, W * (1.0 - pi0), phi0, bk.q0_exc, bk.q0_unif);
  }
  W *= pi0;
}

static inline void accum_unif_B(const BaseLayer& L, double step_b, double* acc_B) {
  if (L.hi_ord >= Discounts::k_ord) {
    const uint32_t n_tail = L.hi_ord - std::max(L.lo_ord, Discounts::k_ord) + 1u;
    acc_B[Discounts::pidx(Discounts::k_ord, L.bin, 0)] += double(n_tail) * step_b;
  }
  for (uint32_t l = L.lo_ord; l < Discounts::k_ord && l <= L.hi_ord; ++l)
    acc_B[Discounts::pidx(l, L.bin, 0)] += step_b;
}

template <bool AccumStats>
inline double eval_token(
    const Cfg& cfg, double q_0,
    const BaseLayer* lays, size_t m_lay,
    bool use_cache_eff,
    uint64_t Z0_cache, uint32_t U0_cache, uint32_t c0_cache,
    const CacheStep* csteps, uint32_t n_csteps,
    double* acc_A, double* acc_B,
    LayerBack* lback = nullptr, CacheBack* cback = nullptr) {
  double p = q_0;

  double b_ref = 1.0;
  for (size_t s = m_lay; s-- > 0;) {
    const auto& L = lays[s];
    if constexpr (AccumStats) lback[s].p_in = p;
    if (L.is_unif) {
      const uint32_t hi_e = L.hi_ord;
      const double k_s = cfg.product_ord(L.lo_ord, hi_e, L.bin);
      if constexpr (AccumStats) lback[s].b_eff = k_s;
      p = (1.0 - k_s) * L.inv_val + k_s * p;
      if (use_cache_eff) b_ref *= pow2_neg(hi_e - L.lo_ord + 1u);
    } else {
      const size_t bi = Discounts::pidx(L.ko, L.bin, 0);
      const double gam_s = base_gam(cfg, bi, L.b0, L.b1, L.b2, L.inv_val);
      const double R_s = base_cont_r(cfg, bi, L.c, L.inv_val);
      if constexpr (AccumStats) lback[s].b_eff = gam_s;
      p = R_s + gam_s * p;
      if (use_cache_eff) b_ref *= base_bfac(L.b0, L.b1, L.b2, L.inv_val);
    }
  }

  UniCacheBack ubk;
  if (use_cache_eff) {
    const uint32_t b7 = b7_of(b_ref);
    p = uni_cache_step<AccumStats, false>(p, cfg, b7, Z0_cache, U0_cache, c0_cache, AccumStats ? &ubk : nullptr);
    for (uint32_t t = 0; t < n_csteps; ++t) {
      const auto& S = csteps[t];
      cache_suffix_step<AccumStats, false>(p, nullptr, cfg, b7, S.dbin, S.Z, S.U, S.c, S.hit_last != 0u, AccumStats ? &cback[t] : nullptr);
    }
  }

  const double P_final = p;
  if constexpr (AccumStats) {
    constexpr double kRescale = 0x1p-900;
    size_t first = 0;
    if (__builtin_expect(p < kRescale, 0)) {
      // A hit is bounded away from this range by the gate boxes and integer counts.
      // Peel pure misses via log(g * p_in) = log(g) + log(p_in), even if g * p_in rounded to zero.
      if (use_cache_eff) {
        while (n_csteps && p < kRescale) {
          const auto& B = cback[--n_csteps];
          acc_B[B.idx_pi] += 1.0;
          p = B.p_in;
        }
        if (p < kRescale) {
          if (Z0_cache && U0_cache) {
            acc_B[ubk.idx_pi0] += 1.0;
            p = ubk.p_in;
          }
          use_cache_eff = false;
        }
      }
      while (first < m_lay && p < kRescale) {
        const auto& L = lays[first];
        const auto& B = lback[first++];
        if (L.is_unif) {
          accum_unif_B(L, 1.0, acc_B);
        } else {
          const size_t bi = Discounts::pidx(L.ko, L.bin, 0);
          const double inv_S = L.inv_val / B.b_eff;
          acc_B[bi] += inv_S * double(L.b0) * cfg.p[bi];
          acc_B[bi + 1] += inv_S * double(L.b1) * (2.0 * cfg.p[bi + 1]);
          acc_B[bi + 2] += inv_S * double(L.b2) * (3.0 * cfg.p[bi + 2]);
        }
        p = B.p_in;
      }
    }
    if (p > 0.0 && std::isfinite(p)) {
      double W = 1.0 / p;
      if (use_cache_eff) {
        for (uint32_t t = n_csteps; t-- > 0;) {
          const auto& B = cback[t];
          const double pi = cfg.p[B.idx_pi];
          accum_gate(acc_A, acc_B, B.idx_pi, W, pi, B.p_in, B.q_loc);
          if (B.has_rec) {
            const double psi = cfg.p[B.idx_rec];
            accum_gate(acc_A, acc_B, B.idx_rec, W * (1.0 - pi), psi, B.q_last, B.q_cnt);
          }
          W *= pi;
        }
        uni_cache_bwd(W, cfg, ubk, acc_A, acc_B);
      }

      for (size_t s = first; s < m_lay; ++s) {
        const auto& L = lays[s];
        const auto& B = lback[s];
        if (L.is_unif) {
          const uint32_t hi_e = L.hi_ord;
          const double u = L.inv_val;
          const double diff0 = B.p_in - u;
          const double W_next = W * B.b_eff;
          const bool has_head = (L.lo_ord < Discounts::k_ord);
          const uint32_t head_hi = std::min<uint32_t>(hi_e, Discounts::k_ord - 1u);
          if (diff0 >= 0.0) {
            accum_unif_B(L, W_next * diff0, acc_B);
          } else {
            const double ndiff0 = -diff0;
            if (hi_e >= Discounts::k_ord) {
              const uint32_t n_tail = hi_e - std::max<uint32_t>(L.lo_ord, Discounts::k_ord) + 1u;
              const size_t idx8 = Discounts::pidx(Discounts::k_ord, L.bin, 0);
              const double c_tail = W * (has_head ? cfg.prod_ord[L.bin][L.lo_ord][Discounts::k_ord - 1] : 1.0) * ndiff0;
              cfg.accum_tail(L.bin, n_tail, c_tail, acc_A[idx8], acc_B[idx8]);
            }
            if (has_head) {
              const double step_a = W_next * ndiff0;
              for (uint32_t l = L.lo_ord; l <= head_hi; ++l)
                acc_A[Discounts::pidx(l, L.bin, 0)] += step_a * cfg.q_over_p[L.bin][l];
            }
          }
          W = W_next;
        } else {
          const size_t bi = Discounts::pidx(L.ko, L.bin, 0);
          const uint32_t r_hit = (L.c > 0ULL) ? ((L.c < 3ULL) ? uint32_t(L.c - 1ULL) : 2u) : 3u;
          const double W_inv = W * L.inv_val;
          const double W_pin_inv = W_inv * B.p_in;
          const uint32_t b_cnt[3] = {L.b0, L.b1, L.b2};
          for (uint32_t r = 0; r < 3u; ++r) {
            const double a_r = double(r + 1u);
            const double x_r = cfg.p[bi + r];
            if (r == r_hit) {
              const double delta = double(b_cnt[r]) * B.p_in - 1.0;
              if (delta >= 0.0) acc_B[bi + r] += W_inv * (a_r * x_r * delta);
              else acc_A[bi + r] += W_inv * (a_r * (1.0 - x_r) * (-delta));
            } else if (b_cnt[r]) {
              acc_B[bi + r] += W_pin_inv * (double(b_cnt[r]) * a_r * x_r);
            }
          }
          W *= B.b_eff;
        }
      }
    }
  }
  return P_final;
}

template <bool AccumStats>
static inline double eval_ord1_cache(const Cfg& cfg, double q_0, uint64_t Z0, uint32_t U0, uint32_t c0,
                                     double* acc_A = nullptr, double* acc_B = nullptr) {
  if (Z0 == 0ULL || U0 == 0u) return q_0;
  UniCacheBack bk;
  const double p_out = uni_cache_step<AccumStats, true>(q_0, cfg, 0u, Z0, U0, c0, AccumStats ? &bk : nullptr);
  if constexpr (AccumStats) {
    if (p_out > 0.0 && std::isfinite(p_out)) {
      double W = 1.0 / p_out;
      uni_cache_bwd(W, cfg, bk, acc_A, acc_B);
    }
  }
  return p_out;
}

using Params = std::array<double, kTotalNP>;
static constexpr double kPriorKappa = 2.0;

inline void update(Params& p, const Params& At, const Params& Bt, const Params& center) {
  for (size_t j = 0; j < kTotalNP; ++j) {
    const double a = At[j] > 0.0 ? At[j] : 0.0;
    const double b = Bt[j] > 0.0 ? Bt[j] : 0.0;
    const double ab = a + b;
    const double v = ab > 0.0 ? (b + kPriorKappa * center[j]) / (ab + kPriorKappa) : center[j];
    if (!std::isfinite(v)) throw std::domain_error("nonfinite calibration update");
    p[j] = clip_coord(j, v);
  }
}

}  // namespace gated

// ============================================================================
// [5] ModelBase, CompactModel, Unified EdgeAccel, Gated Scoring/ntp/gen & build_model
// ============================================================================
struct ModelBase {
  uint32_t V = 0;
  int threads = 1;
  uint64_t total_tokens = 0;
  size_t n_docs = 0, max_doc_len = 0;
  Discounts discounts;
  gated::Cfg cfg_{};
  mutable std::mutex fit_mu;
  gated::Params gates{};
  bool saved_cache = false;

  gated::Params solve_joint() {
    static constexpr int kCalibSteps = 1;
    const auto init = gated::default_params();
    auto p = init;
    for (int step = 0; step < kCalibSteps; ++step) {
      gated::Params At{}, Bt{};
      em_tree_loo_estep(p.data(), At.data(), Bt.data());
      gated::update(p, At, Bt, init);
    }
    return p;
  }

  void install_base() {
    discounts.set_from_gates(gates.data());
    cfg_.set(gates.data());
  }

  const gated::Params& cache_gates() {
    std::lock_guard<std::mutex> lock(fit_mu);
    if (!saved_cache) {
      const auto p = solve_joint();
      std::copy_n(p.begin() + gated::kCacheOff, gated::kCacheNP, gates.begin() + gated::kCacheOff);
      cfg_.set_slice(gated::kCacheOff, gated::kCacheNP, gates.data());
      saved_cache = true;
    }
    return gates;
  }

  virtual ~ModelBase() = default;
  virtual void release_transient_rep() {}
  virtual void em_tree_loo_estep(const double* params,
                                 double* out_A, double* out_B) = 0;
  virtual double em_tree_eval_bits(const uint32_t* tokens, const uint32_t* lens, size_t n_docs,
                                   uint32_t order, double loo, bool use_cache, double* out_bits) = 0;
  virtual double em_tree_train_bits(uint32_t order, bool loo, bool use_cache,
                                    const gated::Cfg* custom_cfg = nullptr) = 0;
  virtual void em_tree_next_probs(const uint32_t* prefix, size_t prefix_len, uint32_t order,
                                  bool use_cache, double* out_probs) = 0;
  virtual size_t em_tree_generate(const uint32_t* prefix, size_t prefix_len, size_t max_tokens, uint32_t order,
                                  double temperature, int64_t eos_token, uint64_t seed,
                                  bool use_cache, uint32_t* out_tokens) = 0;
  virtual uint64_t match_count(const Word* a, size_t n) const = 0;
  virtual size_t stream_len() const = 0;
  virtual void check_rewrite_lengths(const Rule& rule, uint64_t occurrences) const = 0;
  virtual size_t rewrite_flat(const Rule& rule, bool materialize, BigVec<Word>& out_flat,
                              BigVec<Id>& out_lens, Word& out_vocab) const = 0;
  virtual bool save_model(const char* path, bool include_cache = true) const = 0;

  uint64_t nonoverlapping_count(const Rule& rule, uint64_t occurrences) const {
    if (occurrences < 2 || !rule.can_overlap()) return occurrences;
    Word vocab = V;
    BigVec<Word> words;
    BigVec<Id> lens;
    return rewrite_flat(rule, false, words, lens, vocab);
  }
};

// ---- [5.1] Compact Model Layout ----
template <typename IdxT> struct CompactModel : ModelBase {
  using Index = IdxT;
  using LinkT = std::make_signed_t<IdxT>;
  using EP = EdgePack<IdxT>;
  static constexpr bool kIsFlat24 = (sizeof(IdxT) == 4);
  static constexpr bool kIsWide = !kIsFlat24;
  static constexpr unsigned kColdBlkShift = 16u;
  static constexpr uint32_t kOvShift = kIsWide ? 3u : 2u;
  using ColdT = std::conditional_t<kIsWide, ColdNode16W, ColdNode12>;
  using OvValT = std::conditional_t<kIsWide, uint64_t, uint32_t>;
  static constexpr uint64_t kInlineSlotFlag = 1ULL << 62;
  MMapFile mmap_file;
  MappedVec<FlatNode<IdxT>> flat_nodes;
  MappedVec<ColdT> cold_nodes;
  MappedVec<uint64_t> cold_edge_base;
  MappedVec<uint8_t> link_hi;  // High byte of link_p1 when n_states > UINT32_MAX.
  EdgeStore<IdxT> edges;
  Pair2Store<IdxT> pair2;
  MappedVec<IdxT> root_trans;
  OvTable<IdxT, OvValT> ov;
  CompactSeq corpus;
  size_t n_states = 0, n_hot = 0, n_pair2 = 0, leaf_base = 0, corpus_len = 0, n_inline_states = 0;
  static constexpr uint32_t kOvLen = 0u, kOvCstar = 1u, kOvB1 = 2u, kOvB2 = 3u, kOvOcc = 4u, kOvTotCs = 5u;
  static inline IdxT ov_key(size_t v, uint32_t field) {
    return (static_cast<IdxT>(v) << kOvShift) | static_cast<IdxT>(field);
  }

  inline OvValT ov_get(size_t v, uint32_t field) const { return ov.get(ov_key(v, field)); }
  inline bool ov_has(size_t v, uint32_t field) const {
    if (ov.empty()) return false;
    const IdxT k = ov_key(v, field);
    return ov.idx[bsearch_le(ov.idx.data(), ov.size(), k)] == k;
  }
  inline bool is_p2(IdxT dst) const { return size_t(dst) >= n_states && size_t(dst) < leaf_base; }
  inline bool is_leaf(IdxT dst) const { return size_t(dst) >= leaf_base; }
  [[gnu::always_inline]] inline Pair2<IdxT> p2_of(IdxT dst) const { return pair2.get(size_t(dst) - n_states); }
  [[gnu::always_inline]] inline void prefetch_p2(IdxT dst) const { pair2.prefetch(size_t(dst) - n_states); }
  inline size_t leaf_pos_of(IdxT dst) const { return size_t(dst) - leaf_base; }
  std::vector<double> p_emp, p1;
  MappedVec<uint32_t> root_cs;
  MappedVec<IdxT> root_occ;
  uint64_t tot_c1 = 0;
  MappedVec<IdxT> doc_starts;

  static constexpr size_t kWideRow = 16;
  std::once_flag top_init;
  mutable ZeroBuf<uint64_t> top_counts;
  mutable std::shared_mutex rep_mu;
  mutable PackedRep<IdxT> cached_rep;
  mutable P2BitSet cached_has_p2;
  bool transient_rep = false;
  void release_transient_rep() override {
    if (!transient_rep) return;
    clear_cached_rep();
    transient_rep = false;
    ag_trim_heap();
  }
  inline bool has_cached_rep() const { return cached_rep.n == corpus_len && corpus_len > 0 && !flat_nodes.empty(); }
  void clear_cached_rep() const {
    std::unique_lock<std::shared_mutex> lk(rep_mu);
    cached_rep.clear();
    cached_has_p2.clear();
  }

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
    if (edges.mode != EdgeMode::Raw8) {
      const uint8_t mi = uint8_t(edges.mode);
      const size_t stride = kEdgeLayout[mi].width;
      const int lsh = kEdgeLayout[mi].lsh, s_key = kEdgeLayout[mi].s_key;
      const uint64_t dmask = kEdgeLayout[mi].dmask;
      const uint8_t* ep = edges.e6.data() + stride * lo;
      for (uint64_t e = lo; e < hi; ++e, ep += stride) {
        const uint64_t raw = load_u64_unaligned(ep);
        cb(e, uint32_t((raw << lsh) >> s_key), static_cast<IdxT>(raw & dmask));
      }
      return;
    }
    const uint64_t* ep = edges.e8.data() + lo;
    for (uint64_t e = lo; e < hi; ++e, ++ep) {
      const uint64_t td = *ep;
      cb(e, EP::tok_of(td), EP::dst_of(td));
    }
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

  inline int hot1_probe_row(uint32_t rid, uint32_t w, uint64_t& packed) const {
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

  inline void ea_prefetch_r1(uint32_t u, uint32_t y) const {
    if (u >= V || y >= V) return;
    if (__builtin_expect(ea.active, 1)) {
      if (const uint16_t rid = ea.root_row_id[u]; rid != UINT16_MAX) {
        if (const uint16_t rw = ea.tok_rank[y]; rw < ea.bit_cols) {
          __builtin_prefetch((rid < ea.tab_rows && rw < ea.tab_cols) ? &ea.hot1_tab[(size_t(rid) << ea.tab_shift) + rw]
                                                                     : &ea.hot1_bits[(size_t(rid) << ea.bit_words_shift) + (rw >> 6)], 0, 1);
          return;
        }
      }
      if (const uint32_t bm = ea.root_bkt_meta[u])
        __builtin_prefetch(ea.bkt_off.data() + (bm >> 4) + (uint32_t(ea.tok_cdf[y]) >> (16u - (bm & 15u))), 0, 1);
      return;
    }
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
    if (__builtin_expect(ea.active, 1)) if (const uint16_t rid = ea.root_row_id[u]; rid != UINT16_MAX) {
      uint64_t pk = 0;
      if (const int st = hot1_probe_row(rid, y, pk)) {
        if (st == 1) return UINT64_MAX;
        if (out_dst) *out_dst = unpack_ht_dst(pk);
        if (out_cs1) *out_cs1 = unpack_ht_cs1(pk);
        return unpack_ht_slot(pk);
      }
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
    if (__builtin_expect(edges.mode == EdgeMode::Pack20_28, 1)) return EdgeStore<IdxT>::template find_impl<EdgeMode::Pack20_28, true>(edges.e6.data(), nullptr, lo, hi, w, out_dst);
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
    out_bkt_meta = sl->bkt_meta;
    return hot1_probe_row(sl->row_id, w, packed);
  }

  inline uint64_t unpack_ht_slot(uint64_t pk) const { return ea.pack28 ? ((pk >> 28) & 0x0FFFFFFFULL) : (pk >> 32); }
  inline IdxT unpack_ht_dst(uint64_t pk) const {
    return static_cast<IdxT>(ea.pack28 ? (pk & 0x0FFFFFFFULL) : (pk & 0xFFFFFFFFULL));
  }

  inline uint32_t unpack_ht_cs1(uint64_t pk) const { return ea.pack28 ? uint32_t(pk >> 56) : 255u; }

  inline uint64_t edge_slot_out_flat(IdxT v, uint32_t w, IdxT* out_dst = nullptr) const {
    if (size_t(v) >= n_hot) {
      const size_t ci = size_t(v) - n_hot;
      const auto& cn = cold_nodes[ci];
      const uint64_t lo = cold_edge_lo(ci, cn), hi = lo + cold_edge_cnt(cn);
      return lo >= hi ? UINT64_MAX : find_flat_range(lo, hi, w, out_dst);
    }
    const auto* fn = flat_nodes.data();
    const uint64_t lo = uint64_t(fn[size_t(v)].edge_begin), hi = uint64_t(fn[size_t(v) + 1].edge_begin);
    if (lo >= hi) return UINT64_MAX;
    if (ea.active) {
      const bool is_len1 = (fn[size_t(v)].len16 == 1u);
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

  std::vector<uint32_t> sorted_doc_order() const {
    const size_t nd = (doc_starts.size() > 1) ? (doc_starts.size() - 1) : 0;
    std::vector<uint32_t> order;
    order.reserve(nd);
    std::vector<uint64_t> dh(nd, 0ULL);
    for (size_t d = 0; d < nd; ++d) {
      const size_t b = doc_starts[d] + 1, e = doc_starts[d + 1], l = e - b;
      if (!l) continue;
      order.push_back(uint32_t(d));
      uint64_t h = mix64(l) ^ mix64(uint64_t(corpus_at(b)) | (uint64_t(corpus_at(e - 1)) << 32));
      if (l > 2) h ^= mix64(uint64_t(corpus_at(b + (l >> 1))) | (uint64_t(corpus_at(b + (l / 3))) << 32));
      dh[d] = h;
    }
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
      const size_t la = doc_starts[a + 1] - doc_starts[a], lb = doc_starts[b + 1] - doc_starts[b];
      return la != lb ? la > lb : dh[a] < dh[b];
    });
    return order;
  }

  // ---- [5.3] Node/Edge Accessors (Flat24/32W, Cold12/16W, Pair2, Leaf) ----
  static constexpr unsigned kLinkLoBits = 32;
  static constexpr uint64_t kLinkLoMask = (1ULL << kLinkLoBits) - 1;
  template <typename Node>
  [[gnu::always_inline]] inline LinkT link_at(size_t v, const Node& node) const {
    if constexpr (kIsWide) {
      const uint64_t hi = link_hi.empty() ? 0 : link_hi[v];
      return LinkT((hi << kLinkLoBits) | node.link_p1) - 1;
    } else return node.link;
  }
  [[gnu::always_inline]] static inline void set_flat_link(FlatNode<IdxT>& fv, LinkT lk) {
    if constexpr (kIsWide) fv.link_p1 = uint32_t(uint64_t(lk + 1) & kLinkLoMask); else fv.link = lk;
  }
  [[gnu::always_inline]] static inline uint32_t flat_has_sep(const FlatNode<IdxT>& fv) { return fv.occ_flags >> 31; }
  [[gnu::always_inline]] static inline uint32_t flat_is_inl(const FlatNode<IdxT>& fv) { return (fv.occ_flags >> 30) & 1u; }
  [[gnu::always_inline]] static inline uint32_t cold_is_inl(const ColdT& cn) { if constexpr (kIsWide) return cn.meta >> 31; else return cn.w1 >> 31; }
  [[gnu::always_inline]] static inline uint32_t cold_len(const ColdT& cn) { if constexpr (kIsWide) return ((cn.meta >> 22) & 0xFFu) + 1u; else return ((cn.w1 >> 24) & 0x7Fu) + 1u; }
  [[gnu::always_inline]] static inline uint32_t cold_occ(const ColdT& cn) { if constexpr (kIsWide) return (cn.meta >> 16) & 0x3Fu; else return (cn.w1 >> 20) & 0xFu; }
  [[gnu::always_inline]] static inline uint32_t cold_cstar(const ColdT& cn) { if constexpr (kIsWide) return (cn.meta >> 10) & 0x3Fu; else return (cn.w1 >> 16) & 0xFu; }
  [[gnu::always_inline]] static inline uint32_t cold_has_sep(const ColdT& cn) { if constexpr (kIsWide) return (cn.meta >> 30) & 1u; else return (cn.w1 >> 15) & 1u; }
  [[gnu::always_inline]] static inline uint32_t cold_edge_cnt(const ColdT& cn) { if constexpr (kIsWide) return (cn.meta >> 4) & 0x3Fu; else return (cn.w1 >> 11) & 0xFu; }
  [[gnu::always_inline]] static inline uint32_t cold_tot_cs(const ColdT& cn) {
    if constexpr (kIsWide) return cold_is_inl(cn) ? cold_cstar(cn) : uint32_t(cn.full.tot_cs);
    else return cold_is_inl(cn) ? cold_cstar(cn) : ((cn.w1 >> 7) & 0xFu);
  }
  [[gnu::always_inline]] static inline uint32_t cold_b1(const ColdT& cn) { if constexpr (kIsWide) return uint32_t(cn.full.b1); else return (cn.w1 >> 4) & 7u; }
  [[gnu::always_inline]] static inline uint32_t cold_b2(const ColdT& cn) { if constexpr (kIsWide) return uint32_t(cn.full.b2); else return (cn.w1 >> 1) & 7u; }
  [[gnu::always_inline]] inline uint64_t cold_edge_lo(size_t ci, const ColdT& cn) const {
    if constexpr (kIsWide) return cold_edge_base[ci >> kColdBlkShift] + uint64_t(cn.full.edge_off);
    else { (void)ci; return uint64_t(cn.w0); }
  }
  [[gnu::always_inline]] inline IdxT hot_occ(size_t v) const {
    const uint32_t x = flat_nodes[v].occ_flags & 0x3FFFFFFFu;
    if constexpr (kIsWide) return __builtin_expect(x != 0x3FFFFFFFu, 1) ? static_cast<IdxT>(x) : static_cast<IdxT>(ov_get(v, kOvOcc));
    else return v ? x : static_cast<IdxT>(corpus_len);
  }
  [[gnu::always_inline]] inline IdxT hot_tot_cs(size_t v) const {
    const auto& fv = flat_nodes[v];
    if constexpr (kIsWide) return __builtin_expect(fv.tot_cs32 != 0xFFFFFFFFu, 1) ? static_cast<IdxT>(fv.tot_cs32) : static_cast<IdxT>(ov_get(v, kOvTotCs));
    else return flat_is_inl(fv) ? static_cast<IdxT>(fv.inl.tot_cs16) : fv.full.tot_cs;
  }
  inline uint32_t inline_tok(const FlatNode<IdxT>& fv) const {
    if constexpr (kIsFlat24) return tok_of_packed_raw(edges.mode, load_u64_unaligned(fv.inl.edge6));
    else return EP::tok_of(fv.inline_td);
  }
  inline IdxT inline_dst(const FlatNode<IdxT>& fv) const {
    if constexpr (kIsFlat24) return dst_of_packed_raw<IdxT>(edges.mode, load_u64_unaligned(fv.inl.edge6));
    else return EP::dst_of(fv.inline_td);
  }
  [[gnu::always_inline]] inline uint32_t cold_inline_tok(const ColdT& cn) const {
    if constexpr (kIsWide) return EP::tok_of(cn.inline_td);
    else return tok_of_packed_raw(edges.mode, uint64_t(cn.w0) | (uint64_t(cn.w1) << 32));
  }
  [[gnu::always_inline]] inline IdxT cold_inline_dst(const ColdT& cn) const {
    if constexpr (kIsWide) return EP::dst_of(cn.inline_td);
    else return dst_of_packed_raw<IdxT>(edges.mode, uint64_t(cn.w0) | (uint64_t(cn.w1) << 32));
  }
  template <EdgeSpec ES> [[gnu::always_inline]] inline IdxT inline_match_raw(uint64_t raw, uint32_t w) const {
    if constexpr (ES == EdgeSpec::Pack20_28) return tok_of_packed_raw(EdgeMode::Pack20_28, raw) == w ? dst_of_packed_raw<IdxT>(EdgeMode::Pack20_28, raw) : IdxT(0);
    else if constexpr (ES == EdgeSpec::Pack10_30) return tok_of_packed_raw(EdgeMode::Pack10_30, raw) == w ? dst_of_packed_raw<IdxT>(EdgeMode::Pack10_30, raw) : IdxT(0);
    else return tok_of_packed_raw(edges.mode, raw) == w ? dst_of_packed_raw<IdxT>(edges.mode, raw) : IdxT(0);
  }
  template <EdgeSpec ES> [[gnu::always_inline]] inline IdxT cold_inline_trans(const ColdT& cn, uint32_t w) const {
    if constexpr (kIsWide) return EP::tok_of(cn.inline_td) == w ? EP::dst_of(cn.inline_td) : IdxT(0);
    else return inline_match_raw<ES>(uint64_t(cn.w0) | (uint64_t(cn.w1) << 32), w);
  }
  template <EdgeSpec ES> [[gnu::always_inline]] inline IdxT flat_inline_trans(const FlatNode<IdxT>& fv, uint32_t w) const {
    if constexpr (kIsFlat24) return inline_match_raw<ES>(load_u64_unaligned(fv.inl.edge6), w);
    else return EP::tok_of(fv.inline_td) == w ? EP::dst_of(fv.inline_td) : IdxT(0);
  }
  [[gnu::always_inline]] inline void prefetch_node(size_t v) const {
    __builtin_prefetch(v < n_hot ? static_cast<const void*>(flat_nodes.data() + v) : static_cast<const void*>(cold_nodes.data() + (v - n_hot)), 0, 1);
  }
  [[gnu::always_inline]] inline void prefetch_node_range(size_t v) const {
    const bool hot = v < n_hot;
    const char* p0 = hot ? reinterpret_cast<const char*>(flat_nodes.data() + v) : reinterpret_cast<const char*>(cold_nodes.data() + (v - n_hot));
    __builtin_prefetch(p0, 0, 1);
    __builtin_prefetch(p0 + (hot ? sizeof(FlatNode<IdxT>) : 0u), 0, 1);
  }
  [[gnu::always_inline]] inline LinkT node_link(size_t v) const { return v < n_hot ? link_at(v, flat_nodes[v]) : link_at(v, cold_nodes[v - n_hot]); }
  [[gnu::always_inline]] static inline uint32_t sat_u32(uint64_t x) {
    if constexpr (kIsWide) return x > UINT32_MAX ? UINT32_MAX : uint32_t(x);
    else return uint32_t(x);
  }
  [[gnu::always_inline]] inline LinkT flat_len(size_t v) const {
    if (v >= n_hot) return LinkT(cold_len(cold_nodes[v - n_hot]));
    const uint16_t x = flat_nodes[v].len16;
    return __builtin_expect(x != 0xFFFFu, 1) ? LinkT(x) : LinkT(ov_get(v, kOvLen));
  }
  [[gnu::always_inline]] inline LinkT node_len(size_t v) const { return flat_len(v); }
  [[gnu::always_inline]] inline uint32_t context_len(size_t v) const { return sat_u32(uint64_t(flat_len(v))); }
  [[gnu::always_inline]] inline void node_link_and_len(size_t v, IdxT& out_link, uint32_t& out_len) const {
    if (v >= n_hot) {
      const auto cn = cold_nodes[v - n_hot];
      out_link = static_cast<IdxT>(link_at(v, cn));
      out_len = cold_len(cn);
      return;
    }
    const auto& fv = flat_nodes[v];
    out_link = static_cast<IdxT>(link_at(v, fv));
    out_len = __builtin_expect(fv.len16 != 0xFFFFu, 1) ? uint32_t(fv.len16) : sat_u32(uint64_t(ov_get(v, kOvLen)));
  }
  [[gnu::always_inline]] inline IdxT node_occ(size_t v) const {
    return v < n_hot ? hot_occ(v) : static_cast<IdxT>(cold_occ(cold_nodes[v - n_hot]));
  }
  [[gnu::always_inline]] inline uint32_t node_cstar(size_t v) const {
    if (v >= n_hot) return cold_cstar(cold_nodes[v - n_hot]);
    const uint16_t x = flat_nodes[v].cstar16;
    return __builtin_expect(x != 0xFFFFu, 1) ? uint32_t(x) : uint32_t(ov_get(v, kOvCstar));
  }
  [[gnu::always_inline]] inline IdxT node_tot_cs(size_t v) const {
    return v < n_hot ? hot_tot_cs(v) : static_cast<IdxT>(cold_tot_cs(cold_nodes[v - n_hot]));
  }
  [[gnu::always_inline]] inline std::pair<uint32_t, uint32_t> node_b12(size_t v) const {
    if (v >= n_hot) {
      const auto& cn = cold_nodes[v - n_hot];
      if (cold_is_inl(cn)) { const uint32_t tc = cold_cstar(cn); return {uint32_t(tc == 2u), uint32_t(tc >= 3u)}; }
      return {cold_b1(cn), cold_b2(cn)};
    }
    const auto& fv = flat_nodes[v];
    if (flat_is_inl(fv)) { const uint64_t tc = uint64_t(hot_tot_cs(v)); return {uint32_t(tc == 2ULL), uint32_t(tc >= 3ULL)}; }
    return {__builtin_expect(fv.full.b1_16 != 0xFFFFu, 1) ? uint32_t(fv.full.b1_16) : uint32_t(ov_get(v, kOvB1)),
            __builtin_expect(fv.full.b2_16 != 0xFFFFu, 1) ? uint32_t(fv.full.b2_16) : uint32_t(ov_get(v, kOvB2))};
  }
  [[gnu::always_inline]] inline void node_edge_range(size_t v, uint64_t& lo, uint64_t& hi) const {
    if (v >= n_hot) { const size_t ci = v - n_hot; const auto& cn = cold_nodes[ci]; lo = cold_edge_lo(ci, cn); hi = lo + cold_edge_cnt(cn); return; }
    lo = uint64_t(flat_nodes[v].edge_begin);
    hi = uint64_t(flat_nodes[v + 1].edge_begin);
  }
  [[gnu::always_inline]] inline void node_non_sep_range(size_t v, uint64_t& lo, uint64_t& hi) const {
    if (v >= n_hot) { const size_t ci = v - n_hot; const auto& cn = cold_nodes[ci]; lo = cold_edge_lo(ci, cn); hi = lo + cold_edge_cnt(cn) - cold_has_sep(cn); return; }
    const auto& fv = flat_nodes[v];
    lo = uint64_t(fv.edge_begin);
    hi = uint64_t(flat_nodes[v + 1].edge_begin) - uint64_t(flat_has_sep(fv));
  }
  [[gnu::always_inline]] inline uint32_t deg_non_sep(IdxT v) const {
    if (size_t(v) >= n_hot) { const auto& cn = cold_nodes[size_t(v) - n_hot]; return cold_is_inl(cn) ? 1u : (cold_edge_cnt(cn) - cold_has_sep(cn)); }
    const auto& fv = flat_nodes[v];
    return flat_is_inl(fv) ? 1u : (static_cast<uint32_t>(flat_nodes[size_t(v) + 1].edge_begin - fv.edge_begin) - flat_has_sep(fv));
  }
  inline IdxT occ_any(IdxT dst) const { return size_t(dst) < n_states ? node_occ(size_t(dst)) : (size_t(dst) < leaf_base ? IdxT(2) : IdxT(1)); }
  inline IdxT sep_dst(IdxT v) const {
    if (size_t(v) >= n_hot) {
      const size_t ci = size_t(v) - n_hot; const auto& cn = cold_nodes[ci];
      return (!cold_is_inl(cn) && cold_has_sep(cn)) ? edges.dst_at(size_t(cold_edge_lo(ci, cn)) + size_t(cold_edge_cnt(cn)) - 1) : IdxT(0);
    }
    return flat_has_sep(flat_nodes[v]) ? edges.dst_at(size_t(flat_nodes[size_t(v) + 1].edge_begin) - 1) : IdxT(0);
  }
  template <typename Fn> inline void for_non_sep_edges(IdxT v, Fn&& fn) const {
    if (size_t(v) >= n_hot) {
      const size_t ci = size_t(v) - n_hot; const auto& cn = cold_nodes[ci];
      if (cold_is_inl(cn)) { fn(cold_inline_tok(cn), cold_inline_dst(cn)); return; }
      const uint64_t lo = cold_edge_lo(ci, cn), hi = lo + cold_edge_cnt(cn) - cold_has_sep(cn);
      for_flat_edges(lo, hi, [&](uint64_t, uint32_t tok, IdxT dst) { fn(tok, dst); });
      return;
    }
    const auto& fv = flat_nodes[v];
    if (flat_is_inl(fv)) { fn(inline_tok(fv), inline_dst(fv)); return; }
    for_flat_edges(uint64_t(fv.edge_begin), uint64_t(flat_nodes[size_t(v) + 1].edge_begin) - uint64_t(flat_has_sep(fv)), [&](uint64_t, uint32_t tok, IdxT dst) { fn(tok, dst); });
  }
  template <EdgeSpec ES> inline IdxT trans_spec(IdxT v, uint32_t w) const {
    if (v == 0) return root_trans[w];
    if (size_t(v) >= n_hot) {
      const size_t ci = size_t(v) - n_hot; const auto& cn = cold_nodes[ci];
      if (cold_is_inl(cn)) return cold_inline_trans<ES>(cn, w);
      const uint64_t lo = cold_edge_lo(ci, cn);
      return edges.template find_dst_spec<ES>(lo, lo + cold_edge_cnt(cn), w);
    }
    const auto& fv = flat_nodes[v];
    if (flat_is_inl(fv)) return flat_inline_trans<ES>(fv, w);
    return edges.template find_dst_spec<ES>(uint64_t(fv.edge_begin), uint64_t(flat_nodes[size_t(v) + 1].edge_begin), w);
  }
  [[gnu::always_inline]] inline IdxT clamp_len_flat(IdxT nd, uint32_t len) const {
    if (nd == 0 || size_t(nd) >= n_states || flat_len(size_t(nd)) <= LinkT(len)) return nd;
    while (nd != 0) { const IdxT lk = static_cast<IdxT>(node_link(size_t(nd))); if (flat_len(size_t(lk)) < LinkT(len)) break; nd = lk; }
    return nd;
  }
  inline uint32_t cstar_at_noloo(LinkT k, IdxT dst) const {
    if (size_t(dst) < n_states) {
      if (size_t(dst) >= n_hot) { const auto cn = cold_nodes[size_t(dst) - n_hot]; return LinkT(cold_len(cn)) == k + 1 ? cold_cstar(cn) : 1u; }
      return flat_len(size_t(dst)) == k + 1 ? node_cstar(size_t(dst)) : 1u;
    }
    if (size_t(dst) >= leaf_base) return leaf_pos_of(dst) <= size_t(k) ? 0u : 1u;
    const auto& pr = p2_of(dst);
    const size_t p0 = size_t(pr.p0), p1 = size_t(pr.p1), kk = size_t(k);
    return (p0 <= kk || p1 <= kk || corpus_at(p0 - kk - 1) == corpus_at(p1 - kk - 1)) ? 1u : 2u;
  }
  inline uint64_t eoff(size_t v) const {
    if (v > n_hot) {
      for (size_t k = v; k < n_states; ++k) if (!cold_is_inl(cold_nodes[k - n_hot])) return cold_edge_lo(k - n_hot, cold_nodes[k - n_hot]);
      return uint64_t(edges.size());
    }
    return uint64_t(flat_nodes[v].edge_begin);
  }
  inline uint32_t etok(size_t e) const { return edges.tok_at(e); }
  inline IdxT edst(size_t e) const { return edges.dst_at(e); }
  [[gnu::always_inline]] inline uint32_t node_is_inline(size_t v) const { return v < n_hot ? flat_is_inl(flat_nodes[v]) : cold_is_inl(cold_nodes[v - n_hot]); }
  inline uint32_t node_inline_tok(size_t v) const { return v < n_hot ? inline_tok(flat_nodes[v]) : cold_inline_tok(cold_nodes[v - n_hot]); }
  inline IdxT node_inline_dst(size_t v) const { return v < n_hot ? inline_dst(flat_nodes[v]) : cold_inline_dst(cold_nodes[v - n_hot]); }
  inline IdxT edst_slot(uint64_t es) const { return (es & kInlineSlotFlag) ? node_inline_dst(size_t(es & ~kInlineSlotFlag)) : edst(size_t(es)); }
  inline uint64_t edge_slot_out(IdxT v, uint32_t w, IdxT* out_dst = nullptr) const { return edge_slot_out_flat(v, w, out_dst); }
  inline uint64_t find_edge_packed(IdxT v, uint32_t w, IdxT* out_dst = nullptr) const {
    if (size_t(v) >= n_hot) {
      const size_t ci = size_t(v) - n_hot; const auto& cn = cold_nodes[ci];
      if (!cold_is_inl(cn)) { const uint64_t lo = cold_edge_lo(ci, cn), hi = lo + cold_edge_cnt(cn); return lo >= hi ? UINT64_MAX : find_flat_range(lo, hi, w, out_dst); }
      if (cold_inline_tok(cn) != w) return UINT64_MAX;
      if (out_dst) *out_dst = cold_inline_dst(cn);
      return kInlineSlotFlag | uint64_t(v);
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
    IdxT d = 0;
    return find_edge_packed(v, w, &d) == UINT64_MAX ? IdxT(0) : d;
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
    uint32_t occ_e, d_cstar, any_i, cstar_full;
    IdxT occ_full;
    LinkT tot_cs_loo;
    uint32_t len, parent_vi, parent_len;
    int32_t deg_loo, b0_loo, b1_loo, b2_loo;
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
      mutable DiscountBuckets top_buckets{};
      mutable bool buckets_cached = false;
    };
    GenFlatMap<IdxT> node_idx;
    std::vector<ExclNode> nodes;
    std::vector<IdxT> node_keys;
    std::vector<uint32_t> live_vi, queue, rep_vi, p2_l2;
    std::vector<ExclDeadEdge> dead_edges;
    std::vector<ExclCstarEdge> cstar_edges;
    FlatMap<uint32_t, 128> uni_cs_loo, uni_cnt;
    std::vector<RawEdge> raw_edges;
    std::vector<RawNode> raw_nodes;
    std::vector<IdxT> p2_par;
    uint64_t node_bloom[64]{};
    uint64_t uni_cs_bloom = 0, lost_c1 = 0, lost_vocab = 0;
    size_t e_beg = 0, e_end = 0;
    uint32_t excl_len = 0, doc0_cnt = 0;
    ExclTable() {
      node_idx.init(4096);
      nodes.reserve(2048);
      node_keys.reserve(2048);
      live_vi.reserve(2048);
      queue.reserve(2048);
    }
    void reset(uint32_t Le, size_t beg, size_t end, bool with_perturb = false, bool with_bloom = true) {
      node_idx.clear();
      nodes.clear();
      node_keys.clear();
      live_vi.clear();
      queue.clear();
      if (with_bloom) std::memset(node_bloom, 0, sizeof(node_bloom));
      if (with_perturb) { dead_edges.clear(); cstar_edges.clear(); }
      if (uni_cs_bloom) { uni_cs_loo.clear(); uni_cs_bloom = 0; }
      if (uni_cnt.cnt) uni_cnt.clear();
      if (!raw_nodes.empty()) { raw_nodes.clear(); raw_edges.clear(); }
      rep_vi.resize(Le);
      e_beg = beg;
      e_end = end;
      excl_len = Le;
      lost_c1 = 0;
      lost_vocab = 0;
    }
    void shrink_if_large() {
      auto sv = [](auto& v, size_t lim) { if (v.capacity() > lim) std::decay_t<decltype(v)>().swap(v); };
      if (node_idx.tab.size() > 32768) node_idx.init(4096);
      sv(nodes, 16384);
      sv(node_keys, 16384);
      sv(live_vi, 16384);
      sv(queue, 16384);
      sv(dead_edges, 16384);
      sv(cstar_edges, 8192);
      sv(rep_vi, 16384);
      sv(p2_par, 16384);
      sv(p2_l2, 16384);
    }
    inline bool is_excl_leaf(size_t pos) const { return e_beg < e_end && pos >= e_beg && pos < e_end; }
    template <bool UseBloom = true> inline uint32_t get_node(IdxT k) {
      bool ins = false;
      const uint32_t slot = node_idx.get_or_insert(k, ins);
      if (ins) {
        if constexpr (UseBloom) {
          const uint32_t bh = (uint32_t(k) * 2654435761u) >> 20;
          node_bloom[bh >> 6] |= (1ULL << (bh & 63u));
        }
        nodes.push_back(ExclNode{0, 0, UINT32_MAX, 0, IdxT(0), LinkT(0), 0, UINT32_MAX, 0, 0, 0, 0, 0, -1, -1, 0, 0});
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
    vnd.tot_cs_loo += static_cast<LinkT>(after) - static_cast<LinkT>(before);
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
      const uint64_t c = uint64_t(m.root_occ[w]);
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
    inline DiscountBuckets raw_buckets_loo(IdxT v, const ExclNode& nd, uint64_t hi, uint32_t degree, uint64_t total) const {
      const size_t vi = size_t(&nd - ex->nodes.data());
      const auto& rn = ex->raw_nodes[vi];
      if (rn.buckets_cached) return rn.top_buckets;
      auto buckets = m.raw_buckets(hi, degree, total);
      ex->for_raw_edges(vi, [&](uint32_t tok, uint32_t cnt) {
        const IdxT dst = m.template trans_spec<ES>(v, tok);
        if (!dst) return;
        const uint64_t before = uint64_t(m.occ_any(dst));
        const uint32_t sub = ex->sub_cnt_m(m, dst, cnt);
        buckets.move(before, before > sub ? before - sub : 0);
      });
      rn.top_buckets = buckets;
      rn.buckets_cached = true;
      return buckets;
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
        k = v ? m.context_len(size_t(v)) : 0u;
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

  struct Overlap {
    struct Span { size_t pos; uint32_t end, length; };
    struct Coverage { uint32_t count = 0, end = 0; };
    std::vector<Span> spans;
    FlatMap<IdxT, 128> slots;
    std::vector<Coverage> coverage;
    uint32_t upper = 0;

    void reset() {
      spans.clear();
      upper = 0;
    }

    void observe(const Cursor& st, uint32_t end) {
      if (!st.in_leaf) return;
      const uint32_t prev = spans.empty() ? 0 : spans.back().end;
      upper += std::min(st.l, end - prev);
      // An extension of the same unique occurrence subsumes its previous interval.
      if (prev && end == prev + 1 && st.l == spans.back().length + 1) spans.pop_back();
      spans.push_back({st.leaf_pos, end, st.l});
    }

    bool match(const CompactModel& m, uint32_t length, double threshold, size_t& beg, size_t& end) {
      if (!upper || double(upper) / length < threshold) return false;
      slots.clear();
      coverage.clear();
      const IdxT* starts = m.doc_starts.data();
      size_t lo = 0, hi = 0;
      uint32_t best = 0;
      for (const auto& span : spans) {
        if (span.pos < lo || span.pos >= hi) {
          const auto* it = std::upper_bound(starts, starts + m.doc_starts.size(), span.pos);
          if (it == starts || it == starts + m.doc_starts.size() || span.pos == it[-1])
            throw std::runtime_error("invalid leaf position in training corpus");
          lo = size_t(it[-1]) + 1;
          hi = *it;
        }
        uint32_t& slot = slots.upsert(IdxT(lo));
        if (!slot) {
          coverage.emplace_back();
          slot = uint32_t(coverage.size());
        }
        auto& hit = coverage[slot - 1];
        hit.count += std::min(span.length, span.end - hit.end);
        hit.end = span.end;
        if (hit.count > best || (hit.count == best && lo < beg)) {
          best = hit.count;
          beg = lo;
          end = hi;
        }
      }
      return double(best) / length >= threshold;
    }
  };

  bool is_own_corpus_exact(const Documents& docs, int n_threads) const {
    if (docs.total() == 0 || docs.size() != n_docs || docs.total() + docs.size() + 1 != corpus_len || corpus_at(0) != V) return false;
    std::atomic<bool> ok{true};
    parallel_for(docs.size(), n_threads, [&](size_t lo, size_t hi, int) {
      for (size_t d = lo; d < hi && ok.load(std::memory_order_relaxed); ++d) {
        const size_t beg = docs.corpus_begin(d);
        const uint32_t* p = docs[d];
        const uint32_t len = docs.lens[d];
        if (corpus_at(beg + len) != V || !slice_equals(beg, p, len)) {
          ok.store(false, std::memory_order_relaxed);
          break;
        }
        for (uint32_t k = 0; k < len; ++k) {
          if (p[k] >= V) { ok.store(false, std::memory_order_relaxed); break; }
        }
      }
    });
    return ok.load(std::memory_order_relaxed);
  }

  void detect_own_corpus(Documents& docs, int n_threads) const {
    if (!is_own_corpus_exact(docs, n_threads)) return;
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

  inline uint32_t doc_rev_lcp(size_t pos_a, size_t pos_b, uint32_t min_l, uint32_t i) const {
    size_t k = min_l;
    while (k <= i && pos_b >= k && corpus_at(pos_a - k) == corpus_at(pos_b - k)) ++k;
    return uint32_t(k);
  }

  template <bool TrackLists> inline void apply_low_occ_edge_t(
      ExclTable& ex, uint32_t v_vi, uint32_t lv, uint32_t w, size_t pos, IdxT par, uint32_t l2, bool par_in_doc) const {
    auto& vnd = ex.nodes[v_vi];
    const size_t i = pos - ex.e_beg;
    size_t depth = lv;
    if constexpr (kIsWide) if (__builtin_expect(lv == UINT32_MAX, 0)) depth = size_t(flat_len(ex.node_keys[v_vi]));
    if (par == kNoPar || std::min(i, depth) >= l2) {
      vnd.deg_loo -= 1;
      if constexpr (TrackLists) ex.push_dead_edge(v_vi, w);
      if (pos != depth) {
        vnd.tot_cs_loo -= 1;
        vnd.b0_loo -= 1;
        if constexpr (TrackLists) ex.push_cstar_edge(v_vi, w, 1u, 0u);
      }
      return;
    }
    // A full-prefix pair shares the entire source state. Only its two left neighbors matter beyond SEP.
    const bool split = depth < i ? depth + 1 == l2 :
        pos <= depth || size_t(par) <= depth || corpus_at(pos - depth - 1) != corpus_at(size_t(par) - depth - 1);
    if (!par_in_doc) {
      if (split) {
        if (size_t(par) == depth) {
          apply_cstar_delta_inplace(vnd, 1ULL, 0ULL);
          if constexpr (TrackLists) ex.push_cstar_edge(v_vi, w, 1u, 0u);
        }
        else if (pos != depth) {
          apply_cstar_delta_inplace(vnd, 2ULL, 1ULL);
          if constexpr (TrackLists) ex.push_cstar_edge(v_vi, w, 2u, 1u);
        }
      }
    } else if (pos > size_t(par)) {
      vnd.deg_loo -= 1;
      const uint64_t before = (split && size_t(par) != depth) ? 2ULL : 1ULL;
      apply_cstar_delta_inplace(vnd, before, 0ULL);
      if constexpr (TrackLists) {
        ex.push_dead_edge(v_vi, w);
        ex.push_cstar_edge(v_vi, w, uint8_t(before), 0u);
      }
    }
  }

  template <bool TrackLists, bool UseBloom = TrackLists> inline void walk_low_occ_links(
      ExclTable& ex, IdxT rv_prev, uint32_t vi_prev, uint32_t u_len, uint32_t w, size_t pos, IdxT par, uint32_t l2, bool par_in_doc) const {
    IdxT v = 0;
    uint32_t vlen = 0;
    node_link_and_len(size_t(rv_prev), v, vlen);
    if (vlen < u_len || pos - ex.e_beg < u_len) return;
    apply_low_occ_edge_t<TrackLists>(ex, vi_prev, vlen, w, pos, par, l2, par_in_doc);
    while (v) {
      IdxT nxt = 0;
      uint32_t ln = 0;
      node_link_and_len(size_t(v), nxt, ln);
      if (ln < u_len) break;
      apply_low_occ_edge_t<TrackLists>(ex, ex.template get_node<UseBloom>(v), ln, w, pos, par, l2, par_in_doc);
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

  struct BatchDocSpan {
    const uint32_t* ptr;
    uint32_t len;
    size_t beg;
  };

  template <bool ExactP2Len = true>
  void compute_batch_rep_t(const BatchDocSpan* docs, size_t n_batch, std::vector<IdxT>& out_rep, std::vector<size_t>& out_off,
                           std::vector<IdxT>* out_par, std::vector<uint32_t>* out_l2) const {
    out_off.resize(n_batch + 1);
    size_t tot = 0;
    for (size_t b = 0; b < n_batch; ++b) { out_off[b] = tot; tot += docs[b].len; }
    out_off[n_batch] = tot;
    out_rep.resize(tot);
    out_par->resize(tot);
    out_l2->resize(tot);
    if (!tot) return;
    const auto* fn = flat_nodes.data();
    const IdxT* rt = root_trans.data();
    const IdxT r_sep = rt[V], sep_v3 = (size_t(r_sep) < n_states) ? r_sep : IdxT(0);
    const EdgeMode em = edges.mode;
    const uint8_t* e6p = (em != EdgeMode::Raw8) ? edges.e6.data() : nullptr;
    const uint64_t* e8p = (em == EdgeMode::Raw8) ? edges.e8.data() : nullptr;
    const size_t ns = n_states, lb = leaf_base;
    IdxT* rp = out_rep.data();
    IdxT* pp = out_par->data();
    uint32_t* lp = out_l2->data();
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
      L.par = kNoPar;
      L.l2 = 0u;
      if (L.prev_par != kNoPar && size_t(L.prev_par) + 1 < corpus_len && corpus_at(size_t(L.prev_par) + 1) == L.w) {
        L.par = static_cast<IdxT>(size_t(L.prev_par) + 1);
        L.l2 = L.prev_l2 + 1u;
      }
      if (L.v && L.rw && size_t(L.rw) < ns) prefetch_node(size_t(L.v));
    };
    auto refill = [&](int s) {
      while (next_b < n_batch) {
        const size_t b = next_b++;
        const auto& di = docs[b];
        if (!di.len) continue;
        Lane& L = lanes[s];
        L = {};
        L.doc = di.ptr;
        L.dst_rep = rp + out_off[b];
        L.Le = di.len;
        L.v = sep_v3;
        L.dst_par = pp + out_off[b];
        L.dst_l2 = lp + out_off[b];
        L.beg = di.beg;
        if (r_sep && size_t(r_sep) >= ns && size_t(r_sep) < lb) {
          const auto& pr = p2_of(r_sep);
          L.prev_par = (size_t(pr.p0) == di.beg - 1) ? pr.p1 : pr.p0;
          L.prev_l2 = 0u;
        }
        prep_tok(L);
        ++alive;
        return;
      }
      lanes[s].doc = nullptr;
    };
    auto advance_tok = [&](Lane& L, int s, IdxT nxt) -> bool {
      const size_t pos = L.beg + L.i;
      if (!nxt && L.rw && size_t(L.rw) < ns) nxt = L.rw;
      else if (!nxt && L.par == kNoPar && L.rw && size_t(L.rw) < lb) {
        const auto& pr = p2_of(L.rw);
        L.par = (size_t(pr.p0) == pos) ? pr.p1 : pr.p0;
        L.l2 = ExactP2Len ? doc_rev_lcp(pos, size_t(L.par), 1u, L.i) : 1u;
      }
      if (L.par != kNoPar && L.l2 <= L.i && L.l2 <= (nxt ? context_len(size_t(nxt)) : 0u)) {
        L.par = kNoPar;
        L.l2 = 0u;
      }
      L.dst_par[L.i] = L.par;
      L.dst_l2[L.i] = L.l2;
      L.prev_par = L.par;
      L.prev_l2 = L.l2;
      L.dst_rep[L.i] = nxt;
      L.v = nxt;
      if (++L.i < L.Le) { prep_tok(L); return true; }
      --alive;
      refill(s);
      return false;
    };
    auto step_or_link = [&](Lane& L, int s, IdxT dst, IdxT lk, bool prefetch_lk) __attribute__((always_inline)) {
      if (dst && size_t(dst) < ns) { advance_tok(L, s, dst); return; }
      if (dst && L.par == kNoPar && size_t(dst) < lb) {
        const size_t pos = L.beg + L.i;
        const auto& pr = p2_of(dst);
        L.par = (size_t(pr.p0) == pos) ? pr.p1 : pr.p0;
        const uint32_t min_l = std::min(context_len(size_t(L.v)), L.i) + 1u;
        L.l2 = ExactP2Len ? doc_rev_lcp(pos, size_t(L.par), min_l, L.i) : min_l;
      }
      if (!lk) advance_tok(L, s, L.rw);
      else { L.v = lk; L.st = 0; if (prefetch_lk) prefetch_node(size_t(lk)); }
    };
    auto inl_rt = [&](const auto& node, uint32_t w) __attribute__((always_inline)) -> IdxT {
      if constexpr (std::is_same_v<std::decay_t<decltype(node)>, ColdT>) {
        return em == EdgeMode::Pack20_28 ? cold_inline_trans<EdgeSpec::Pack20_28>(node, w)
             : (em == EdgeMode::Pack10_30 ? cold_inline_trans<EdgeSpec::Pack10_30>(node, w) : cold_inline_trans<EdgeSpec::Runtime>(node, w));
      } else {
        return em == EdgeMode::Pack20_28 ? flat_inline_trans<EdgeSpec::Pack20_28>(node, w)
             : (em == EdgeMode::Pack10_30 ? flat_inline_trans<EdgeSpec::Pack10_30>(node, w) : flat_inline_trans<EdgeSpec::Runtime>(node, w));
      }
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
        if (size_t(L.v) >= n_hot) {
          const size_t ci = size_t(L.v) - n_hot;
          const auto cn = cold_nodes[ci];
          const IdxT lk = static_cast<IdxT>(link_at(size_t(L.v), cn));
          if (cold_is_inl(cn)) { step_or_link(L, s, inl_rt(cn, L.w), lk, true); break; }
          const uint64_t lo = cold_edge_lo(ci, cn), deg = uint64_t(cold_edge_cnt(cn)), hi = lo + deg;
          if (!deg) { step_or_link(L, s, IdxT(0), lk, true); break; }
          L.lo = lo; L.hi = hi; L.lk = lk; L.st = 1;
          if (e6p) __builtin_prefetch(e6p + ew * (lo + (deg <= AG_LIN_THRESH ? 0 : (deg >> 1))), 0, 1);
          else __builtin_prefetch(e8p + lo + (deg <= AG_LIN_THRESH ? 0 : (deg >> 1)), 0, 1);
          if (lk) prefetch_node(size_t(lk));
          break;
        }
        const auto& fv = fn[size_t(L.v)];
        const IdxT lk = static_cast<IdxT>(link_at(size_t(L.v), fv));
        if (flat_is_inl(fv)) { step_or_link(L, s, inl_rt(fv, L.w), lk, true); break; }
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

  template <typename R1TransFn>
  [[gnu::always_inline]] inline void reconstruct_p2_at(
      const uint32_t* doc, uint32_t i, size_t pos, uint32_t w,
      uint32_t u_len, IdxT rv_prev, IdxT prev_par, uint32_t prev_l2, R1TransFn&& r1_trans,
      IdxT& par, uint32_t& l2) const {
    if (prev_par != kNoPar && prev_l2 >= u_len && size_t(prev_par) + 1 < corpus_len && corpus_at(size_t(prev_par) + 1) == w) {
      par = static_cast<IdxT>(size_t(prev_par) + 1);
      l2 = prev_l2 + 1u;
    } else if (u_len == 0u) {
      const IdxT r = root_trans[w];
      if (is_p2(r)) {
        const auto& pr = p2_of(r);
        par = (size_t(pr.p0) == pos) ? pr.p1 : pr.p0;
        l2 = doc_rev_lcp(pos, size_t(par), 1u, i);
      }
    } else if (u_len <= i && rv_prev && context_len(size_t(rv_prev)) >= u_len) {
      const IdxT v_min = clamp_len_flat(rv_prev, u_len);
      const IdxT dst = r1_trans(u_len, i, doc, v_min, w);
      if (is_p2(dst)) {
        const auto& pr = p2_of(dst);
        par = (size_t(pr.p0) == pos) ? pr.p1 : pr.p0;
        l2 = doc_rev_lcp(pos, size_t(par), std::min(context_len(size_t(v_min)), i) + 1u, i);
      }
    }
  }

  template <bool TrackLists = false, typename R1TransFn>
  void build_fast_excl_t(const PackedRep<IdxT>& rep_at_pos, const P2BitSet& has_p2, const uint32_t* doc,
            uint32_t Le, size_t e_beg, size_t e_end, ExclTable& ex, R1TransFn&& r1_trans, const IdxT* doc_rep = nullptr,
            const IdxT* pre_p2_par = nullptr, const uint32_t* pre_p2_l2 = nullptr) const {
    ex.reset(Le, e_beg, e_end, TrackLists, TrackLists);
    ex.doc0_cnt = 0;
    ex.p2_par.resize(Le);
    ex.p2_l2.resize(Le);
    if (!Le) return;
    const uint32_t w0 = doc[0];
    IdxT rv_prev = 0;
    uint32_t vi_prev = UINT32_MAX;
    IdxT prev_par = kNoPar;
    uint32_t prev_l2 = 0u;
    for (uint32_t i = 0; i < Le; ++i) {
      const size_t pos = e_beg + i;
      if (Le - i > 16u) prefetch_node(size_t(doc_rep ? doc_rep[i + 16] : rep_at_pos.at(pos + 16)));
      const uint32_t w = doc[i];
      if (w == w0) ex.doc0_cnt += 1;
      const IdxT u = doc_rep ? doc_rep[i] : rep_at_pos.at(pos);
      const uint32_t u_len = u ? context_len(size_t(u)) : 0u;
      const IdxT rv = (u && u_len > i + 1u) ? clamp_len_flat(u, i + 1u) : u;
      IdxT par = kNoPar;
      uint32_t l2 = 0u;
      bool pos_has_p2 = false;
      if (pre_p2_par) {
        par = pre_p2_par[i];
        l2 = pre_p2_l2[i];
        pos_has_p2 = (par != kNoPar);
      } else if ((pos_has_p2 = has_p2.test(pos))) {
        reconstruct_p2_at(doc, i, pos, w, u_len, rv_prev, prev_par, prev_l2, r1_trans, par, l2);
      }
      const bool par_in_doc = (par != kNoPar) && (size_t(par) >= e_beg && size_t(par) < e_end);
      ex.p2_par[i] = par;
      ex.p2_l2[i] = l2;
      if (i > 0 && rv_prev) walk_low_occ_links<TrackLists, TrackLists>(ex, rv_prev, vi_prev, u_len, w, pos, par, l2, par_in_doc);
      prev_par = par;
      prev_l2 = l2;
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

  template <bool TrackLists, bool UseBloom = TrackLists> void finish_levelb_excl_topo(const uint32_t* doc, ExclTable& ex, bool with_raw = false, uint32_t last_vi = UINT32_MAX) const {
    auto& indeg = ex.live_vi;
    indeg.assign(ex.nodes.size(), 0);
    const FlatNode<IdxT>* fn = flat_nodes.data();
    for (size_t vi = 0; vi < ex.nodes.size(); ++vi) {
      if (vi + 24 < ex.nodes.size()) prefetch_node_range(size_t(ex.node_keys[vi + 24]));
      const size_t key = size_t(ex.node_keys[vi]);
      IdxT p = 0;
      uint32_t inl = 0;
      int32_t deg_full = 0, b1_f = 0, b2_f = 0;
      LinkT tot_f = 0;
      auto& nd = ex.nodes[vi];
      if (key >= n_hot) {
        const auto cn = cold_nodes[key - n_hot];
        p = static_cast<IdxT>(link_at(key, cn));
        inl = cold_is_inl(cn);
        const uint32_t cs = cold_cstar(cn);
        deg_full = inl ? 1 : int32_t(cold_edge_cnt(cn) - cold_has_sep(cn));
        tot_f = static_cast<LinkT>(cold_tot_cs(cn));
        b1_f = inl ? int32_t(cs == 2u) : int32_t(cold_b1(cn));
        b2_f = inl ? int32_t(cs >= 3u) : int32_t(cold_b2(cn));
        nd.len = cold_len(cn);
        nd.occ_full = static_cast<IdxT>(cold_occ(cn));
        nd.cstar_full = cs;
      } else {
        const auto& fv = fn[key];
        p = static_cast<IdxT>(link_at(key, fv));
        inl = flat_is_inl(fv);
        deg_full = inl ? 1 : int32_t(uint32_t(fn[key + 1].edge_begin - fv.edge_begin) - flat_has_sep(fv));
        nd.len = __builtin_expect(fv.len16 != 0xFFFFu, 1) ? uint32_t(fv.len16) : sat_u32(uint64_t(ov_get(key, kOvLen)));
        nd.occ_full = hot_occ(key);
        nd.cstar_full = __builtin_expect(fv.cstar16 != 0xFFFFu, 1) ? uint32_t(fv.cstar16) : uint32_t(ov_get(key, kOvCstar));
        tot_f = static_cast<LinkT>(hot_tot_cs(key));
        if (inl) { b1_f = int32_t(tot_f == 2); b2_f = int32_t(tot_f >= 3); }
        else {
          b1_f = int32_t(__builtin_expect(fv.full.b1_16 != 0xFFFFu, 1) ? uint32_t(fv.full.b1_16) : uint32_t(ov_get(key, kOvB1)));
          b2_f = int32_t(__builtin_expect(fv.full.b2_16 != 0xFFFFu, 1) ? uint32_t(fv.full.b2_16) : uint32_t(ov_get(key, kOvB2)));
        }
      }
      nd.deg_loo += deg_full;
      nd.tot_cs_loo += tot_f;
      nd.b1_loo += b1_f;
      nd.b2_loo += b2_f;
      nd.b0_loo += deg_full - b1_f - b2_f;
      nd.is_inl = uint8_t(inl);
      if (!p) { nd.parent_vi = UINT32_MAX; nd.parent_len = 0; continue; }
      const uint32_t pi = ex.template get_node<UseBloom>(p);
      if (pi >= indeg.size()) indeg.push_back(0);
      ex.nodes[vi].parent_vi = pi;
      indeg[pi] += 1;
    }
    const size_t n_nodes = ex.nodes.size();
    ExclNode* nds = ex.nodes.data();
    if (with_raw) ex.raw_nodes.resize(n_nodes);
    for (uint32_t vi = 0; vi < n_nodes; ++vi) {
      const uint32_t pi = nds[vi].parent_vi;
      if (pi != UINT32_MAX) nds[vi].parent_len = nds[pi].len;
      if (!indeg[vi]) ex.queue.push_back(vi);
    }
    for (size_t qi = 0; qi < ex.queue.size(); ++qi) {
      const uint32_t vi = ex.queue[qi], pi = nds[vi].parent_vi;
      if (pi == UINT32_MAX) continue;
      nds[pi].occ_e += nds[vi].occ_e;
      if (nds[pi].any_i == UINT32_MAX) nds[pi].any_i = nds[vi].any_i;
      if (with_raw) ex.for_raw_edges(vi, [&](uint32_t tok, uint32_t cnt) { ex.add_raw_next(pi, tok, cnt); });
      if (--indeg[pi] == 0) ex.queue.push_back(pi);
    }
    if (with_raw) {
      for (size_t vi = 0; vi < n_nodes; ++vi) ex.raw_nodes[vi].eff_e = (ex.excl_len > 1u) ? nds[vi].occ_e : 0u;
      if (ex.excl_len > 1u) for (uint32_t vi = last_vi; vi != UINT32_MAX; vi = nds[vi].parent_vi) ex.raw_nodes[vi].eff_e -= 1u;
    }
    for (size_t qi = ex.queue.size(); qi > 0; --qi) {
      const uint32_t vi = ex.queue[qi - 1];
      if (uint64_t(nds[vi].occ_e) >= uint64_t(nds[vi].occ_full)) {
        nds[vi].dead = 1;
        const uint32_t pi = nds[vi].parent_vi;
        if (pi != UINT32_MAX) nds[pi].d_cstar += 1;
        ex.live_vi[vi] = pi != UINT32_MAX ? ex.live_vi[pi] : UINT32_MAX;
      } else ex.live_vi[vi] = vi;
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
    const uint32_t* doc = nullptr;
    uint32_t Le = 0;
    ExclTable* ex = nullptr;
  };

  struct LooWalkState {
    uint32_t v_vi = UINT32_MAX, l_rep = 0, prev_l_leaf = 0;
    bool prev_leaf_live = false;
    size_t prev_par_pos = 0;
  };

  struct LooStepHit {
    uint32_t vi, k, lo, deg, c, target_vi, l2_i;
    IdxT tot, v, dst_n3, par_i;
    bool live, via_p2, par_i_cross, has_rep;
    const ExclNode& vnd;
  };

  [[gnu::always_inline]] inline void advance_loo_walk_state(const ExclTable& ex, LooWalkState& ws, uint32_t i) const {
    const ExclNode* nds = ex.nodes.data();
    const IdxT par_i = ex.p2_par[i];
    const bool pc = (par_i != kNoPar) && !ex.is_excl_leaf(size_t(par_i));
    const uint32_t vi = ex.rep_vi[i], cvi = vi != UINT32_MAX ? ex.live_vi[vi] : UINT32_MAX;
    ws = {cvi, (cvi != UINT32_MAX) ? std::min<uint32_t>(nds[cvi].len, i + 1u) : 0u, pc ? std::min<uint32_t>(ex.p2_l2[i], i + 1u) : 0u, pc, pc ? size_t(par_i) : 0};
  }

  template <bool NeedKeys, typename Visitor>
  [[gnu::always_inline]] inline void walk_loo_rep_step(
      const ExclTable& ex, const LooWalkState& ws, uint32_t i, uint32_t y, Visitor&& vis) const {
    const ExclNode* nds = ex.nodes.data();
    const uint32_t cur_vi = ex.rep_vi[i], l2_i = ex.p2_l2[i];
    const IdxT par_i = ex.p2_par[i];
    const bool par_i_cross = (par_i != kNoPar) && !ex.is_excl_leaf(size_t(par_i));
    if (ws.prev_leaf_live && ws.prev_l_leaf > ws.l_rep)
      if (const uint32_t nl = (ws.prev_par_pos + 1 < corpus_len) ? corpus_at(ws.prev_par_pos + 1) : V; nl < V)
        vis.on_leaf(ws.l_rep + 1u, ws.prev_l_leaf, y == nl, ws.prev_par_pos + 1);
    const uint32_t cur_rep_len = cur_vi != UINT32_MAX ? nds[cur_vi].len : 0u;
    uint32_t vi = ws.v_vi, k = ws.l_rep, dst_vi = cur_vi != UINT32_MAX ? ex.live_vi[cur_vi] : UINT32_MAX;
    const uint32_t live_len = dst_vi != UINT32_MAX ? nds[dst_vi].len : 0u;
    while (vi != UINT32_MAX && k) {
      const auto& vnd = nds[vi];
      const IdxT v = NeedKeys ? ex.node_keys[vi] : IdxT(0);
      // All lengths in this state share end positions, even if its longest history crosses SEP.
      const uint32_t pvi = vnd.parent_vi, lo = vnd.parent_len + 1u, target_len = k + 1u;
      const bool is_cont = (vnd.len == k);
      const uint32_t hi = is_cont ? (k - 1u) : k;
      if constexpr (NeedKeys) vis.on_node(v, lo, k);
      uint32_t target_vi = UINT32_MAX;
      IdxT dst_n3 = IdxT(0);
      bool live = false, via_p2 = false;
      const bool has_rep = target_len <= cur_rep_len;
      if (target_len <= live_len) {
        while (nds[dst_vi].parent_len >= target_len) dst_vi = nds[dst_vi].parent_vi;
        target_vi = dst_vi;
        if constexpr (NeedKeys) dst_n3 = ex.node_keys[target_vi];
        live = true;
      } else if (!has_rep && par_i_cross && target_len <= l2_i) { live = true; via_p2 = true; }
      const uint32_t deg = vnd.deg_loo > 0 ? uint32_t(vnd.deg_loo) : 0u;
      const IdxT tot = (is_cont && vnd.tot_cs_loo > 0) ? static_cast<IdxT>(vnd.tot_cs_loo) : IdxT(0);
      uint32_t c = 0u;
      if (tot && live) {
        if (via_p2) c = (size_t(par_i) == size_t(k)) ? 0u : 1u;
        else if (target_vi != UINT32_MAX) {
          const auto& tnd = nds[target_vi];
          c = (tnd.len != k + 1u) ? 1u : (tnd.cstar_full > tnd.d_cstar ? tnd.cstar_full - tnd.d_cstar : 0u);
        }
      }
      const LooStepHit h{vi, k, lo, deg, c, target_vi, l2_i, tot, v, dst_n3, par_i, live, via_p2, par_i_cross, has_rep, vnd};
      if (is_cont) vis.on_cont(h);
      else if constexpr (NeedKeys) vis.on_non_cont(h);
      if (lo <= hi && deg) vis.on_unif(lo, hi, h);
      vi = pvi;
      k = vnd.parent_len;
    }
  }

  struct SubBatchDoc {
    std::vector<uint32_t> doc;
    size_t beg = 0, end = 0, idx = 0;
  };

  template <bool ExactP2Len, typename GetDocId, typename OnSubDoc>
  void run_online_subbatches(size_t i0, size_t i1, size_t min_len, GetDocId&& doc_id_at,
                             std::vector<SubBatchDoc>& bdocs, std::vector<IdxT>& brep, std::vector<size_t>& boff,
                             std::vector<IdxT>& bpar, std::vector<uint32_t>& bl2, OnSubDoc&& on_subdoc) const {
    for (size_t k = i0; k < i1;) {
      size_t sub_nb = 0, btoks = 0;
      while (k < i1 && sub_nb < 16u) {
        const size_t d = doc_id_at(k), beg = doc_starts[d] + 1, end = doc_starts[d + 1];
        const size_t len = end - beg;
        if (sub_nb > 0 && btoks + len > 65536u) break;
        if (len >= min_len) {
          auto& bd = bdocs[sub_nb++];
          bd.beg = beg; bd.end = end; bd.idx = k;
          doc_view(beg, end, bd.doc);
          btoks += len;
        }
        ++k;
      }
      if (!sub_nb) continue;
      BatchDocSpan spans[16];
      for (size_t b = 0; b < sub_nb; ++b) spans[b] = {bdocs[b].doc.data(), uint32_t(bdocs[b].end - bdocs[b].beg), bdocs[b].beg};
      compute_batch_rep_t<ExactP2Len>(spans, sub_nb, brep, boff, &bpar, &bl2);
      for (size_t b = 0; b < sub_nb; ++b) {
        auto& bd = bdocs[b];
        const size_t o = boff[b];
        on_subdoc(bd, uint32_t(bd.end - bd.beg), brep.data() + o, bpar.data() + o, bl2.data() + o);
        if (bd.doc.capacity() > 32768) std::vector<uint32_t>().swap(bd.doc);
      }
      if (brep.capacity() > 98304) {
        std::vector<IdxT>().swap(brep);
        std::vector<IdxT>().swap(bpar);
        std::vector<uint32_t>().swap(bl2);
      }
    }
  }

  template <typename InitFn, typename WorkerFn>
  void run_corpus_loo_batches(const std::vector<size_t>& doc_list, int n_threads,
                              InitFn&& on_init, WorkerFn&& on_worker) const {
    const size_t n_items = doc_list.size();
    if (!n_items) return;
    std::shared_lock<std::shared_mutex> rep_lk(rep_mu);
    const bool online_rep = !flat_nodes.empty() && !has_cached_rep();
    const size_t chunk = std::max<size_t>(1u, std::min<size_t>(online_rep ? 16u : 4u, n_items / std::max<size_t>(1u, size_t(n_threads) * 8u)));
    on_init(n_threads);
    std::atomic<size_t> next_it{0};
    parallel_for(size_t(n_threads), n_threads, [&](size_t, size_t, int tid) {
      ExclTable ex;
      std::vector<IdxT> brep, bpar;
      std::vector<uint32_t> bl2, doc_buf;
      std::vector<size_t> boff;
      std::vector<SubBatchDoc> bdocs(online_rep ? 16 : 0);
      auto dummy_r1 = [](uint32_t, uint32_t, const uint32_t*, IdxT, uint32_t) -> IdxT { return IdxT(0); };
      auto flat_r1 = [&](uint32_t, uint32_t, const uint32_t*, IdxT v_min, uint32_t w) { return trans_flat(v_min, w); };
      on_worker(tid, [&](auto&& on_doc, auto&& on_chunk) __attribute__((always_inline)) {
        for (size_t i0; (i0 = next_it.fetch_add(chunk, std::memory_order_relaxed)) < n_items; on_chunk()) {
          const size_t i1 = std::min(n_items, i0 + chunk);
          if (online_rep) {
            run_online_subbatches<true>(i0, i1, 1u, [&](size_t k) { return doc_list[k]; },
                bdocs, brep, boff, bpar, bl2,
                [&](const SubBatchDoc& bd, uint32_t Le, const IdxT* rp, const IdxT* pp, const uint32_t* lp) {
                  build_fast_excl_t<false>(cached_rep, cached_has_p2, bd.doc.data(), Le, bd.beg, bd.end, ex, dummy_r1, rp, pp, lp);
                  on_doc(bd.idx, LooDocCtx{bd.doc.data(), Le, &ex});
                });
            continue;
          }
          for (size_t ii = i0; ii < i1; ++ii) {
            const size_t d = doc_list[ii], beg = doc_starts[d] + 1;
            const uint32_t Le = uint32_t(doc_starts[d + 1] - beg);
            if (!Le) continue;
            const size_t end = beg + Le;
            const uint32_t* doc = doc_view(beg, end, doc_buf);
            build_fast_excl_t<false>(cached_rep, cached_has_p2, doc, Le, beg, end, ex, flat_r1, nullptr);
            on_doc(ii, LooDocCtx{doc, Le, &ex});
          }
        }
      });
    });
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
    if (!Le) return;
    const Statistics<false> full{*this, nullptr};
    Cursor st;
    IdxT rv_prev = 0;
    uint32_t vi_prev = UINT32_MAX;
    const bool has_pos = (known_beg < known_end);
    for (uint32_t i = 0; i < Le; ++i) {
      const uint32_t w = excl[i];
      ex.uni_cnt.upsert(w) += 1;
      if (with_raw && vi_prev != UINT32_MAX) ex.add_raw_next(vi_prev, w, 1u);
      st.template advance_t<ES>(full, w);
      const size_t pos = known_beg + i;
      const IdxT rv = st.v3;
      const uint32_t rv_len = rv ? context_len(size_t(rv)) : 0u;
      IdxT par = kNoPar;
      uint32_t l2 = 0u;
      if (has_pos && st.in_p2) {
        par = (st.p2_a == pos) ? static_cast<IdxT>(st.p2_b) : static_cast<IdxT>(st.p2_a);
        l2 = st.l2;
      }
      const bool par_in_doc = (par != kNoPar) && ex.is_excl_leaf(size_t(par));
      if (has_pos && i > 0 && rv_prev) walk_low_occ_links<false, true>(ex, rv_prev, vi_prev, rv_len, w, pos, par, l2, par_in_doc);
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

  // ---- [5.6] Scoring Helpers ----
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
    auto run_es = [&](auto oi_tag) {
      if constexpr (sizeof(IdxT) == 4) {
        if (order != 1u) {
          if (edges.mode == EdgeMode::Pack20_28) return fn(oi_tag, std::integral_constant<EdgeSpec, EdgeSpec::Pack20_28>{});
          if (edges.mode == EdgeMode::Pack10_30) return fn(oi_tag, std::integral_constant<EdgeSpec, EdgeSpec::Pack10_30>{});
        }
      }
      return fn(oi_tag, std::integral_constant<EdgeSpec, EdgeSpec::Runtime>{});
    };
    return (order == 0u) ? run_es(std::true_type{}) : run_es(std::false_type{});
  }

  // ---- [5.7] Sampling & Prefix Cursor Primitives ----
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

  static inline doc_cache::State& tls_cache_state(uint32_t vocab) {
    static thread_local doc_cache::State cs;
    cs.init(vocab);
    cs.reset();
    return cs;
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

  static inline uint32_t sample_from_probs(double* probs, uint32_t vocab, double temperature, SampleRng& rng, bool log_space) {
    uint32_t next_w = 0u;
    if (temperature == 0.0) {
      double best = probs[0];
      for (uint32_t w = 1; w < vocab; ++w) if (probs[w] > best) { best = probs[w]; next_w = w; }
      return next_w;
    }
    double sum = 1.0;
    if (log_space) {
      const double peak = *std::max_element(probs, probs + vocab);
      sum = 0.0;
      for (uint32_t w = 0; w < vocab; ++w) {
        probs[w] = std::exp((probs[w] - peak) / temperature);
        sum += probs[w];
      }
    } else if (temperature != 1.0) {
      double pmax = 0.0;
      for (uint32_t w = 0; w < vocab; ++w) if (probs[w] > pmax) pmax = probs[w];
      const double inv_max = (pmax > 0.0) ? (1.0 / pmax) : 1.0, inv_t = 1.0 / temperature;
      sum = 0.0;
      for (uint32_t w = 0; w < vocab; ++w) {
        const double pw = probs[w];
        const double s = (pw > 0.0) ? ((pw >= pmax) ? 1.0 : std::pow(pw * inv_max, inv_t)) : 0.0;
        probs[w] = s;
        sum += s;
      }
    }
    double r = rng.next_u01() * sum;
    for (uint32_t w = 0; w < vocab; ++w) {
      const double pw = probs[w];
      if (pw > 0.0) next_w = w;
      if (r < pw) { next_w = w; break; }
      r -= pw;
    }
    return next_w;
  }

  // ---- [5.8] Gated Calibration/Scoring Engine ----
  struct EmVis {
    gated::LayerBuf<64>& lays;
    [[gnu::always_inline]] void on_leaf(uint32_t lo, uint32_t hi, bool live, size_t) const {
      lays.push_unif(0u, lo + 1u, hi + 1u, live ? 1.0 : 0.0);
    }
    [[gnu::always_inline]] void on_cont(const LooStepHit& h) const {
      if (!h.tot) return;
      lays.push_cont(uint8_t(Discounts::rbin(uint64_t(h.tot))), uint8_t(std::min(h.k + 1u, Discounts::k_ord)),
                     uint64_t(h.c), uint32_t(h.vnd.b0_loo), uint32_t(h.vnd.b1_loo), uint32_t(h.vnd.b2_loo),
                     fast_inv_count(uint64_t(h.tot)));
    }
    [[gnu::always_inline]] void on_unif(uint32_t lo, uint32_t hi, const LooStepHit& h) const {
      lays.push_unif(uint8_t(Discounts::rbin(uint64_t(h.deg))), lo + 1u, hi + 1u, h.live ? fast_inv_count(h.deg) : 0.0);
    }
  };

  [[gnu::always_inline]] static inline void em_run_cache_step(
      doc_cache::State& cs, const uint32_t* doc, uint32_t i, uint32_t w, uint32_t max_d,
      uint32_t& U0_cache, uint32_t& c0_cache,
      gated::CacheStep* csteps, uint32_t& n_csteps) {
    U0_cache = cs.rt.distinct();
    c0_cache = cs.rt.uni_get_and_inc(w);
    n_csteps = 0u;
    if (max_d > 0u) {
      doc_cache::State::RangeHit hits[doc_cache::kMaxTrieDepth];
      const uint32_t nh = cs.walk_and_update_trie(doc, i, w, max_d, hits);
      for (uint32_t k = 0u; k < nh; ++k) {
        const auto& h = hits[k];
        gated::for_octave_bands(h.d_lo, h.d_hi, [&](uint32_t oband) {
          csteps[n_csteps++] = {uint64_t(h.Z), h.U, h.cnt, uint8_t(oband), h.hit_last};
        });
      }
    }
  }

  template <bool OrderInf, typename OnLeaf, typename OnP2>
  [[gnu::always_inline]] inline void visit_upper_tiers(
      const Cursor& st, uint32_t order, bool& raw, uint32_t& next_leaf, uint32_t& p2_ya, uint32_t& p2_yb,
      OnLeaf&& on_leaf, OnP2&& on_p2) const {
    if (st.in_leaf) {
      next_leaf = (st.leaf_pos + 1 < corpus_len) ? corpus_at(st.leaf_pos + 1) : V;
      const uint32_t k = st.l, lo = st.l2 + 1u, hi = (!OrderInf && raw) ? (k - 1u) : k;
      if (next_leaf < V) on_leaf(next_leaf, !OrderInf && raw, lo, hi);
      raw = false;
    }
    if (st.in_p2) {
      const size_t pa = st.p2_a, pb = st.p2_b;
      const uint32_t k = st.l2, lo = st.l3 + 1u;
      p2_ya = (pa + 1 < corpus_len) ? corpus_at(pa + 1) : V;
      p2_yb = (pb + 1 < corpus_len) ? corpus_at(pb + 1) : V;
      const bool va = p2_ya < V, vb = p2_yb < V, raw_p2 = !OrderInf && raw;
      const uint32_t deg = uint32_t(va) + uint32_t(vb) - uint32_t(va && p2_ya == p2_yb);
      const bool is_exact = raw_p2 ? false : (pa < size_t(k) || pb < size_t(k) || corpus_at(pa - size_t(k)) != corpus_at(pb - size_t(k)));
      const uint32_t hi = (raw_p2 || is_exact) ? (k - 1u) : k;
      const uint32_t ko = std::min(raw_p2 ? order : (k + 1u), Discounts::k_ord);
      on_p2(p2_ya, p2_yb, va, vb, raw_p2, is_exact, ko, deg, lo, hi, k, pa, pb);
      raw = false;
    }
  }

  template <bool OrderInf, size_t kCap>
  [[gnu::always_inline]] inline void em_collect_upper_tiers(
      const Cursor& st, uint32_t w, uint32_t order, bool& raw,
      uint32_t& next_leaf, uint32_t& p2_ya, uint32_t& p2_yb,
      gated::LayerBuf<kCap>& lays) const {
    visit_upper_tiers<OrderInf>(st, order, raw, next_leaf, p2_ya, p2_yb,
      [&](uint32_t nl, bool is_raw, uint32_t lo, uint32_t hi) {
        const bool live = (w == nl);
        if constexpr (!OrderInf) if (is_raw) lays.push_cont(0u, uint8_t(std::min(order, Discounts::k_ord)), live ? 1ULL : 0ULL, 1u, 0u, 0u, 1.0);
        if (lo <= hi) lays.push_unif(0u, lo + 1u, hi + 1u, live ? 1.0 : 0.0);
      },
      [&](uint32_t ya, uint32_t yb, bool va, bool vb, bool raw_p2, bool is_exact, uint32_t ko, uint32_t deg, uint32_t lo, uint32_t hi, uint32_t k, size_t pa, size_t pb) {
        const bool live = (va && w == ya) || (vb && w == yb);
        if (raw_p2 || is_exact) {
          if (ya == yb) {
            if (va) {
              const uint32_t cs = (raw_p2 || (pa >= size_t(k) && pb >= size_t(k))) ? 2u : 1u;
              lays.push_cont(0u, uint8_t(ko), (w == ya) ? uint64_t(cs) : 0ULL, (cs == 1u) ? 1u : 0u, (cs == 2u) ? 1u : 0u, 0u, (cs == 1u) ? 1.0 : 0.5);
            }
          } else {
            const uint32_t ca = (va && (raw_p2 || pa >= size_t(k))) ? 1u : 0u;
            const uint32_t cb = (vb && (raw_p2 || pb >= size_t(k))) ? 1u : 0u;
            if (const uint32_t tot = ca + cb) {
              lays.push_cont(0u, uint8_t(ko), uint64_t((w == ya ? ca : 0u) + (w == yb ? cb : 0u)), tot, 0u, 0u, (tot == 1u) ? 1.0 : 0.5);
            }
          }
        }
        if (lo <= hi && deg) lays.push_unif(uint8_t(Discounts::rbin(uint64_t(deg))), lo + 1u, hi + 1u, live ? fast_inv_count(deg) : 0.0);
      });
  }

  void run_em_tree_loo_pass(const gated::Cfg& cfg,
                            const std::vector<size_t>& dorder, std::vector<gated::Acc>& accs) const {
    const int nt = worker_count(dorder.size(), threads);
    accs.assign(size_t(nt), gated::Acc{});
    run_corpus_loo_batches(dorder, nt, [](int) {},
      [&](int tid, auto&& run_loop) {
        doc_cache::State cs;
        cs.init(V);
        const bool direct_v = (V <= doc_cache::kDirectVMax);
        std::vector<uint32_t> doc_cnt(direct_v ? V : 0u, 0u), doc_used;
        FlatMap<uint32_t, 128> doc_cnt_fb;
        if (direct_v) doc_used.reserve(std::min<uint32_t>(V, 4096u));
        gated::LayerBuf<64> lays;
        gated::BackBuf<64> lback_buf;
        gated::CacheStep csteps[doc_cache::kMaxTrieDepth * 2u];
        gated::CacheBack cback[doc_cache::kMaxTrieDepth * 2u];
        run_loop([&](size_t, const LooDocCtx& ctx) {
          ExclTable& ex = *ctx.ex;
          const uint32_t* doc = ctx.doc;
          const uint32_t Le = ctx.Le;
          if (Le <= 1u) return;
          cs.reset();
          if (direct_v) {
            for (uint32_t w : doc_used) doc_cnt[w] = 0u;
            doc_used.clear();
            for (uint32_t j = 0; j < Le; ++j) {
              const uint32_t w = doc[j];
              if (!doc_cnt[w]) doc_used.push_back(w);
              ++doc_cnt[w];
            }
          } else {
            doc_cnt_fb.clear();
            for (uint32_t j = 0; j < Le; ++j) ++doc_cnt_fb.upsert(doc[j]);
          }
          const uint64_t fold_tokens = total_tokens > Le ? total_tokens - Le : 0;
          const double inv_fold_emp = 1.0 / (double(fold_tokens) + kUnigramEps * double(V));
          const uint64_t fold_conts = tot_c1 > ex.lost_c1 ? tot_c1 - ex.lost_c1 : 0;
          const double inv_fold_conts = fold_conts ? (1.0 - kUnigramEps) / double(fold_conts) : 0.0;
          const double eps_over_V = kUnigramEps / double(V);
          auto& acc = accs[size_t(tid)];
          LooWalkState ws;
          cs.observe_first(doc[0]);
          advance_loo_walk_state(ex, ws, 0u);
          for (uint32_t i = 1u; i < Le; ++i) {
            const uint32_t y = doc[i];
            const uint32_t rcs_v = ex.lost_c1 ? ex.get_uni_cs_loo(y) : 0, rcs = rcs_v ? rcs_v - 1u : root_cs[y];
            const double q_0 = fold_conts ? (inv_fold_conts * double(rcs) + eps_over_V) : (1.0 / double(V));
            lays.clear();
            walk_loo_rep_step<false>(ex, ws, i, y, EmVis{lays});
            uint32_t U0_cache = 0, c0_cache = 0, n_csteps = 0;
            em_run_cache_step(cs, doc, i, y, doc_cache::kMaxTrieDepth, U0_cache, c0_cache, csteps, n_csteps);
            const uint64_t r_occ = uint64_t(root_occ[y]);
            const uint64_t d_cnt = uint64_t(direct_v ? doc_cnt[y] : doc_cnt_fb.get(y));
            const double q_0_emp = (double(r_occ > d_cnt ? r_occ - d_cnt : 0ULL) + kUnigramEps) * inv_fold_emp;
            (void)gated::eval_ord1_cache<true>(cfg, q_0_emp, uint64_t(i), U0_cache, c0_cache, acc.A.data(), acc.B.data());

            gated::LayerBack* lb = lback_buf.ensure(lays.size());
            (void)gated::eval_token<true>(
                cfg, q_0, lays.data(), lays.size(), true, uint64_t(i), U0_cache, c0_cache,
                csteps, n_csteps, acc.A.data(), acc.B.data(), lb, cback);
            advance_loo_walk_state(ex, ws, i);
          }
        }, []() {});
      });
  }

  void em_tree_loo_estep(const double* params,
                         double* out_A, double* out_B) override {
    if (!out_A || !out_B) throw std::invalid_argument("null calibration output buffer");

    gated::Cfg cfg;
    cfg.set(params);

    std::vector<size_t> dorder;
    dorder.reserve(n_docs);
    for (size_t d = 0; d < n_docs; ++d) {
      if (doc_starts[d + 1] > doc_starts[d] + 1) dorder.push_back(d);
    }
    std::sort(dorder.begin(), dorder.end(), [&](size_t a, size_t b) {
      const size_t la = size_t(doc_starts[a + 1] - doc_starts[a]);
      const size_t lb = size_t(doc_starts[b + 1] - doc_starts[b]);
      return la != lb ? la > lb : a < b;
    });

    std::vector<gated::Acc> accs;
    if (!dorder.empty()) run_em_tree_loo_pass(cfg, dorder, accs);

    std::array<long double, gated::kTotalNP> tot_A{}, tot_B{};
    for (const auto& a : accs) {
      for (size_t j = 0; j < gated::kTotalNP; ++j) {
        tot_A[j] += a.A[j];
        tot_B[j] += a.B[j];
      }
    }
    for (size_t j = 0; j < gated::kTotalNP; ++j) {
      out_A[j] = static_cast<double>(tot_A[j]);
      out_B[j] = static_cast<double>(tot_B[j]);
    }
  }

  bool prepare_em_tree_query(uint32_t order, size_t max_len, bool use_cache) {
    if (max_len <= 1) return false;
    if (order >= 2u && order <= max_len) std::call_once(top_init, [&] {
      top_counts.alloc_zero(edges.size() / kWideRow);
    });
    return use_cache;
  }

  template <bool LOO, bool OrderInf, EdgeSpec ES, size_t kCap>
  inline void em_tree_collect_layers(Cursor& st, uint32_t w, uint32_t order, const Statistics<true>* loo_stats,
                                     gated::LayerBuf<kCap>& lays) const {
    lays.clear();
    bool raw = false;
    if constexpr (!OrderInf) raw = st.trim(*this, order);
    Hit hit;
    const bool had_leaf = st.in_leaf, had_p2 = st.in_p2;
    uint32_t next_leaf = V, p2_ya = V, p2_yb = V;
    em_collect_upper_tiers<OrderInf>(st, w, order, raw, next_leaf, p2_ya, p2_yb, lays);

    IdxT v = st.v3;
    uint32_t k = st.l3;
    bool first_node = true;
    while (v && k) {
      const bool is_raw = !OrderInf && raw;
      const bool is_cold = (size_t(v) >= n_hot);
      IdxT next_v = 0, dst = 0;
      bool is_cont = false, is_inl = false, has_sep = false;
      uint32_t d0 = 0;
      uint64_t hi_e = 0, tot_cs_node = 0;
      ColdT cn_copy{};
      FlatNode<IdxT> fv{};
      if (is_cold) {
        const size_t ci = size_t(v) - n_hot;
        cn_copy = cold_nodes[ci];
        next_v = static_cast<IdxT>(link_at(size_t(v), cn_copy));
        if (next_v) prefetch_node_range(size_t(next_v));
        if (!is_raw) is_cont = first_node ? (cold_len(cn_copy) == k) : true;
        is_inl = cold_is_inl(cn_copy) != 0u;
        if (is_inl) {
          dst = cold_inline_trans<ES>(cn_copy, w);
          d0 = 1u;
          tot_cs_node = is_cont ? uint64_t(cold_cstar(cn_copy)) : 0ULL;
        } else {
          has_sep = cold_has_sep(cn_copy) != 0u;
          const uint32_t ec = cold_edge_cnt(cn_copy);
          const uint64_t lo_e = cold_edge_lo(ci, cn_copy);
          hi_e = lo_e + ec;
          dst = edges.template find_dst_spec<ES>(lo_e, hi_e, w);
          d0 = ec - uint32_t(has_sep);
          tot_cs_node = uint64_t(cold_tot_cs(cn_copy));
        }
      } else {
        const auto* fn = flat_nodes.data();
        fv = fn[size_t(v)];
        next_v = static_cast<IdxT>(link_at(size_t(v), fv));
        if (next_v) prefetch_node_range(size_t(next_v));
        if (!is_raw) {
          if (first_node) {
            const uint32_t v_len = __builtin_expect(fv.len16 != 0xFFFFu, 1) ? uint32_t(fv.len16) : sat_u32(uint64_t(ov_get(size_t(v), kOvLen)));
            is_cont = (v_len == k);
          } else is_cont = true;
        }
        is_inl = flat_is_inl(fv) != 0u;
        has_sep = flat_has_sep(fv) != 0u;
        if (is_inl) {
          dst = flat_inline_trans<ES>(fv, w);
          d0 = 1u;
        } else {
          const uint64_t lo_e = uint64_t(fv.edge_begin);
          hi_e = uint64_t(fn[size_t(v) + 1].edge_begin);
          dst = edges.template find_dst_spec<ES>(lo_e, hi_e, w);
          d0 = static_cast<uint32_t>(hi_e - lo_e) - uint32_t(has_sep);
        }
        tot_cs_node = uint64_t(hot_tot_cs(size_t(v)));
      }
      const uint32_t hi = (is_raw || is_cont) ? (k - 1u) : k;
      const ExclNode *target = nullptr, *nd = LOO ? loo_stats->correction(v) : nullptr;
      const bool live = LOO ? loo_stats->alive(dst, &target) : (dst != 0);
      if (live) {
        if constexpr (!LOO) { if (!hit.v3) hit.record_dst_noloo(*this, dst, k + 1u); }
        else hit.record_dst(*loo_stats, dst, k);
      }
      if constexpr (!OrderInf) if (is_raw) {
        const IdxT sd = (!is_inl && has_sep) ? edges.dst_at(size_t(hi_e) - 1) : IdxT(0);
        const uint64_t v_occ = is_cold ? uint64_t(cold_occ(cn_copy)) : uint64_t(hot_occ(size_t(v)));
        const uint64_t tf = v_occ - (sd ? uint64_t(occ_any(sd)) : 0ULL);
        const uint64_t lost = (LOO && nd) ? loo_stats->ex->raw_nodes[size_t(nd - loo_stats->ex->nodes.data())].eff_e : 0ULL;
        if (tf > lost) {
          const uint64_t kept = tf - lost;
          const uint64_t c = live ? (LOO ? loo_stats->raw_at(dst, nd, w) : uint64_t(occ_any(dst))) : 0ULL;
          const uint64_t end = hi_e - uint64_t(has_sep);
          const DiscountBuckets bk = (!LOO || !nd)
              ? raw_buckets(end, d0, tf)
              : loo_stats->template raw_buckets_loo<ES>(v, *nd, end, d0, tf);
          lays.push_cont(uint8_t(Discounts::rbin(kept)), uint8_t(std::min(order, Discounts::k_ord)),
                         c, bk.once, bk.twice, bk.three_plus, fast_inv_count(kept));
        }
      }
      if (is_cont) {
        const uint64_t tot = (LOO && nd) ? (nd->tot_cs_loo > 0 ? uint64_t(nd->tot_cs_loo) : 0ULL) : tot_cs_node;
        if (tot) {
          uint64_t c = 0ULL;
          uint32_t b0 = 0u, b1 = 0u, b2 = 0u;
          if (LOO && nd) {
            c = live ? uint64_t(loo_stats->cstar_at(LinkT(k), dst, target)) : 0ULL;
            b0 = uint32_t(nd->b0_loo); b1 = uint32_t(nd->b1_loo); b2 = uint32_t(nd->b2_loo);
          } else if (is_inl) {
            c = live ? tot : 0ULL;
            b0 = (tot == 1ULL) ? 1u : 0u; b1 = (tot == 2ULL) ? 1u : 0u; b2 = (tot >= 3ULL) ? 1u : 0u;
          } else {
            c = live ? (LOO ? uint64_t(loo_stats->cstar_at(LinkT(k), dst, target)) : uint64_t(cstar_at_noloo(LinkT(k), dst))) : 0ULL;
            if (tot == uint64_t(d0)) {
              b0 = d0;
            } else {
              if (is_cold) { b1 = cold_b1(cn_copy); b2 = cold_b2(cn_copy); }
              else {
                b1 = __builtin_expect(fv.full.b1_16 != 0xFFFFu, 1) ? uint32_t(fv.full.b1_16) : uint32_t(ov_get(size_t(v), kOvB1));
                b2 = __builtin_expect(fv.full.b2_16 != 0xFFFFu, 1) ? uint32_t(fv.full.b2_16) : uint32_t(ov_get(size_t(v), kOvB2));
              }
              b0 = d0 - b1 - b2;
            }
          }
          lays.push_cont(uint8_t(Discounts::rbin(tot)), uint8_t(std::min(k + 1u, Discounts::k_ord)),
                                   c, b0, b1, b2, fast_inv_count(tot));
        }
      }

      const uint32_t next_k = next_v ? context_len(size_t(next_v)) : 0u;
      const uint32_t lo = next_k + 1u;
      const uint32_t deg = (LOO && nd) ? (nd->deg_loo > 0 ? uint32_t(nd->deg_loo) : 0u) : d0;
      if (lo <= hi && deg) lays.push_unif(uint8_t(Discounts::rbin(uint64_t(deg))), lo + 1u, hi + 1u, live ? fast_inv_count(deg) : 0.0);
      if (!next_v || !next_k) break;
      v = next_v;
      k = next_k;
      raw = false;
      first_node = false;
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
    } else {
      st.apply_hits(*loo_stats, w, hit);
    }
  }

  template <bool LOO, bool OrderInf, EdgeSpec ES>
  [[gnu::noinline]] double em_tree_score_doc_impl(
      const Statistics<true>* stats_p, const uint32_t* doc, uint32_t length, uint32_t order,
      const gated::Cfg& cfg, double* out, doc_cache::State* cs,
      gated::LayerBuf<64>& lays, gated::CacheStep* csteps, Overlap* overlap = nullptr) const {
    if (!length) return 0.0;
    const uint32_t w0 = doc[0];
    if (__builtin_expect(w0 >= V, 0)) return -1.0;
    const uint32_t max_d = doc_cache::max_depth_for(order);
    const FoldTotals totals = LOO ? stats_p->totals() : FoldTotals{};
    const double p0 = LOO ? stats_p->empirical(w0, totals) : p_emp[w0];
    const double b0 = token_bits(p0);
    double sum = b0;
    if (out) out[0] = b0;
    Cursor st;
    if (OrderInf || order != 1u) {
      if constexpr (!LOO) st = init_cursor(w0);
      else st.apply_hits(*stats_p, w0, {});
    }
    if constexpr (OrderInf && !LOO) if (overlap) overlap->observe(st, 1u);
    if (length == 1u) return sum;
    if (cs) { cs->reset(); cs->observe_first(w0); }
    for (uint32_t i = 1u; i < length; ++i) {
      const uint32_t w = doc[i];
      if (__builtin_expect(w >= V, 0)) return -1.0;
      double P_final;
      if (!OrderInf && order == 1u) {
        const double q_0 = LOO ? stats_p->empirical(w, totals) : p_emp[w];
        if (cs) {
          const uint32_t U0_cache = cs->rt.distinct();
          const uint32_t c0_cache = cs->rt.uni_get_and_inc(w);
          P_final = gated::eval_ord1_cache<false>(cfg, q_0, uint64_t(i), U0_cache, c0_cache);
        } else {
          P_final = q_0;
        }
      } else {
        if constexpr (!LOO) {
          __builtin_prefetch(p1.data() + w, 0, 1);
          __builtin_prefetch(root_trans.data() + w, 0, 1);
          if (st.in_leaf && st.leaf_pos + 1 < corpus_len) corpus.prefetch_at(st.leaf_pos + 1);
          if (st.in_p2) {
            if (st.p2_a + 1 < corpus_len) corpus.prefetch_at(st.p2_a + 1);
            if (st.p2_b + 1 < corpus_len) corpus.prefetch_at(st.p2_b + 1);
          }
        }
        em_tree_collect_layers<LOO, OrderInf, ES>(st, w, order, stats_p, lays);
        if constexpr (OrderInf && !LOO) if (overlap) overlap->observe(st, i + 1u);
        const double q_0 = LOO ? stats_p->continuation(w, totals) : p1[w];
        uint32_t U0_cache = 0, c0_cache = 0, n_csteps = 0;
        if (cs) em_run_cache_step(*cs, doc, i, w, max_d, U0_cache, c0_cache, csteps, n_csteps);
        P_final = gated::eval_token<false>(
            cfg, q_0, lays.data(), lays.size(), cs != nullptr, uint64_t(i), U0_cache, c0_cache,
            csteps, n_csteps, nullptr, nullptr);
      }
      const double bits = token_bits(P_final);
      sum += bits;
      if (out) out[i] = bits;
    }
    return sum;
  }

  template <typename BodyFn>
  void run_score_workers(size_t n_tasks, bool use_cache_eff, BodyFn&& body) const {
    const int nt = worker_count(n_tasks, threads);
    parallel_for(size_t(nt), nt, [&](size_t, size_t, int) {
      doc_cache::State cs;
      if (use_cache_eff) cs.init(V);
      ExclTable excluded;
      const Statistics<true> fold{*this, &excluded};
      gated::LayerBuf<64> lays;
      gated::CacheStep csteps[doc_cache::kMaxTrieDepth * 2u];
      body(use_cache_eff ? &cs : nullptr, excluded, fold, lays, csteps);
    });
  }

  template <bool OrderInf, EdgeSpec ES>
  double em_tree_eval_docs_impl(Documents& docs, uint32_t order, double loo, const gated::Cfg& cfg,
                                bool use_cache_eff, double* out_bits) const {
    std::vector<double> doc_bits(docs.size(), 0.0);
    const size_t batch = use_cache_eff ? 2 : 4;
    const bool do_loo = loo >= 0 && total_tokens;
    bool is_own = false;
    if (do_loo) {
      if (order == 1u) is_own = is_own_corpus_exact(docs, threads);
      else { detect_own_corpus(docs, threads); is_own = docs.own_corpus(); }
    }
    run_score_workers((docs.nonempty.size() + batch - 1) / batch, use_cache_eff,
      [&](doc_cache::State* cs, ExclTable& excluded, const Statistics<true>& fold,
          gated::LayerBuf<64>& lays, gated::CacheStep* csteps) {
        Overlap overlap;
        std::vector<uint32_t> buffer;
        docs.consume(batch, [&](size_t d) {
          const uint32_t* doc = docs[d];
          const uint32_t length = docs.lens[d];
          double* out = out_bits ? out_bits + docs.offsets[d] : nullptr;
          auto score_full = [&](Overlap* capture = nullptr) {
            return em_tree_score_doc_impl<false, OrderInf, ES>(
                nullptr, doc, length, order, cfg, out, cs, lays, csteps, capture);
          };
          if (!do_loo) {
            doc_bits[d] = score_full();
            return;
          }
          if (!is_own && std::any_of(doc, doc + length, [&](uint32_t w) { return w >= V; })) {
            doc_bits[d] = -1.0;
            return;
          }
          size_t beg = docs.corpus_begin(d), end = beg + length;
          uint32_t leaf_from = (is_own && order != 1u) ? docs.leaf_from[d] : UINT32_MAX;
          const uint32_t* source = doc;
          uint32_t source_len = length;
          if (!is_own && !find_exact_doc_t<ES>(doc, length, beg, end, &leaf_from)) {
            overlap.reset();
            const bool fused = OrderInf && loo > 0;
            if (fused) {
              doc_bits[d] = score_full(&overlap);
            } else {
              const Statistics<false> full{*this, nullptr};
              Cursor st;
              for (uint32_t i = 0; i < length; ++i) {
                st.template advance_t<ES>(full, doc[i]);
                overlap.observe(st, i + 1u);
              }
            }
            if (!overlap.match(*this, length, loo, beg, end)) {
              if (!fused) doc_bits[d] = score_full();
              return;
            }
            source = doc_view(beg, end, buffer);
            source_len = uint32_t(end - beg);
            if (order != 1u) leaf_from = doc_leaf_from_t<ES>(source, source_len);
          }
          prepare_doc_excl<ES>(source, source_len, beg, end, leaf_from, order, excluded);
          doc_bits[d] = em_tree_score_doc_impl<true, OrderInf, ES>(
              &fold, doc, length, order, cfg, out, cs, lays, csteps);
        });
      });
    return sum_doc_bits(doc_bits, true, true);
  }

  double em_tree_train_bits_ord1_loo_nocache(const Documents* known_docs = nullptr) const {
    const size_t count = n_docs;
    if (!count || !total_tokens) return 0.0;
    std::vector<double> losses(count, 0.0);
    const size_t chunk = std::max<size_t>(4u, std::min<size_t>(64u, count / std::max<size_t>(1u, size_t(threads) * 16u)));
    const int nt = worker_count((count + chunk - 1) / chunk, threads);
    const bool use_direct = (V <= 262144u && total_tokens >= size_t(V));
    const double eps_v = kUnigramEps * double(V);
    const IdxT* __restrict__ ro = root_occ.data();
    std::atomic<size_t> next{0};
    parallel_for(size_t(nt), nt, [&](size_t, size_t, int) {
      std::vector<uint32_t> buffer, cnt, used;
      FlatMap<uint32_t, 128> fcnt;
      if (use_direct) {
        cnt.assign(V, 0u);
        used.reserve(std::min<size_t>(V, 4096u));
      }
      steal_range(next, count, chunk, [&](size_t d) {
        const size_t begin = size_t(doc_starts[d]) + 1, end = size_t(doc_starts[d + 1]);
        if (begin == end) return;
        const uint32_t length = uint32_t(end - begin);
        const uint32_t* doc = known_docs ? (*known_docs)[d] : doc_view(begin, end, buffer);
        const uint64_t fold_tokens = total_tokens > length ? total_tokens - length : 0;
        const double denom = double(fold_tokens) + eps_v;
        double sum = 0.0;
        if (use_direct) {
          uint32_t* __restrict__ cp = cnt.data();
          for (uint32_t i = 0; i < length; ++i) {
            const uint32_t w = doc[i];
            if (!cp[w]) used.push_back(w);
            ++cp[w];
          }
          for (uint32_t w : used) {
            const uint32_t lost = cp[w];
            cp[w] = 0u;
            const uint64_t c = uint64_t(ro[w]);
            const double p = (double(c > lost ? (c - lost) : 0ULL) + kUnigramEps) / denom;
            sum += double(lost) * token_bits(p);
          }
          used.clear();
        } else {
          for (uint32_t i = 0; i < length; ++i) ++fcnt.upsert(doc[i]);
          for (uint32_t slot : fcnt.used) {
            const auto& e = fcnt.tab[slot];
            const uint32_t lost = e.val;
            const uint64_t c = uint64_t(ro[e.key]);
            const double p = (double(c > lost ? (c - lost) : 0ULL) + kUnigramEps) / denom;
            sum += double(lost) * token_bits(p);
          }
          fcnt.clear();
        }
        losses[d] = sum;
      });
    });
    return sum_doc_bits(losses, true, true);
  }

  double em_tree_train_bits_inf_loo_fast(bool use_cache_eff, const gated::Cfg& cfg,
                                         double* out_bits = nullptr) const {
    std::vector<double> losses(n_docs, 0.0);
    std::vector<size_t> dorder;
    dorder.reserve(n_docs);
    for (size_t d = 0; d < n_docs; ++d) {
      if (doc_starts[d + 1] > doc_starts[d] + 1) dorder.push_back(d);
    }
    if (dorder.empty()) return 0.0;
    if (threads > 1) {
      std::sort(dorder.begin(), dorder.end(), [&](size_t a, size_t b) {
        const size_t la = size_t(doc_starts[a + 1] - doc_starts[a]);
        const size_t lb = size_t(doc_starts[b + 1] - doc_starts[b]);
        return la != lb ? la > lb : a < b;
      });
    }
    const int nt = worker_count(dorder.size(), threads);
    run_corpus_loo_batches(dorder, nt, [](int) {},
      [&](int, auto&& run_loop) {
        doc_cache::State cs;
        if (use_cache_eff) cs.init(V);
        gated::LayerBuf<64> lays;
        gated::CacheStep csteps[doc_cache::kMaxTrieDepth * 2u];
        run_loop([&](size_t idx, const LooDocCtx& ctx) {
          const size_t d = dorder[idx];
          ExclTable& ex = *ctx.ex;
          const uint32_t* doc = ctx.doc;
          const uint32_t Le = ctx.Le;
          if (!Le) return;
          double* out = out_bits ? out_bits + (size_t(doc_starts[d]) - d) : nullptr;
          const uint64_t fold_tokens = total_tokens > Le ? total_tokens - Le : 0;
          const uint32_t w0 = doc[0];
          const uint64_t r0 = uint64_t(root_occ[w0]);
          const double p0 = empirical_base(r0 > ex.doc0_cnt ? double(r0 - ex.doc0_cnt) : 0.0, double(fold_tokens));
          const double b0 = token_bits(p0);
          double sum = b0;
          if (out) out[0] = b0;
          if (Le == 1u) { losses[d] = sum; return; }
          if (use_cache_eff) { cs.reset(); cs.observe_first(w0); }
          const uint64_t fold_conts = tot_c1 > ex.lost_c1 ? tot_c1 - ex.lost_c1 : 0;
          LooWalkState ws;
          advance_loo_walk_state(ex, ws, 0u);
          for (uint32_t i = 1u; i < Le; ++i) {
            const uint32_t y = doc[i];
            const uint32_t rcs_v = ex.lost_c1 ? ex.get_uni_cs_loo(y) : 0, rcs = rcs_v ? rcs_v - 1u : root_cs[y];
            const double q_0 = continuation_base(rcs, fold_conts);
            lays.clear();
            walk_loo_rep_step<false>(ex, ws, i, y, EmVis{lays});
            uint32_t U0_cache = 0, c0_cache = 0, n_csteps = 0;
            if (use_cache_eff) em_run_cache_step(cs, doc, i, y, doc_cache::kMaxTrieDepth, U0_cache, c0_cache, csteps, n_csteps);
            const double P_final = gated::eval_token<false>(
                cfg, q_0, lays.data(), lays.size(), use_cache_eff, uint64_t(i), U0_cache, c0_cache,
                csteps, n_csteps, nullptr, nullptr);
            const double bits = token_bits(P_final);
            sum += bits;
            if (out) out[i] = bits;
            advance_loo_walk_state(ex, ws, i);
          }
          losses[d] = sum;
        }, []() {});
      });
    return sum_doc_bits(losses, true, true);
  }

  double em_tree_eval_bits(const uint32_t* tokens, const uint32_t* lens, size_t n_docs_q,
                           uint32_t order, double loo, bool use_cache, double* out_bits) override {
    Documents docs(tokens, lens, n_docs_q);
    if (docs.total() == 0) return 0.0;
    if (order == 0u && loo >= 0 && is_own_corpus_exact(docs, threads)) {
      const bool use_cache_eff = prepare_em_tree_query(0u, max_doc_len, use_cache);
      return em_tree_train_bits_inf_loo_fast(use_cache_eff, cfg_, out_bits);
    }
    if (order == 1u && !out_bits && (!use_cache || max_doc_len <= 1u) && is_own_corpus_exact(docs, threads)) {
      return loo >= 0 ? em_tree_train_bits_ord1_loo_nocache(&docs) : em_tree_train_bits(1u, false, false);
    }
    docs.schedule();
    const bool use_cache_eff = prepare_em_tree_query(order, lens[docs.nonempty.front()], use_cache);
    return dispatch_order_mode(order, [&](auto oi, auto es) {
      return em_tree_eval_docs_impl<decltype(oi)::value, decltype(es)::value>(
          docs, order, loo, cfg_, use_cache_eff, out_bits);
    });
  }

  double em_tree_train_bits(uint32_t order, bool loo, bool use_cache,
                            const gated::Cfg* custom_cfg = nullptr) override {
    if (!n_docs || !total_tokens) return 0.0;
    const bool use_cache_eff = prepare_em_tree_query(order, max_doc_len, use_cache);
    const gated::Cfg& cfg = custom_cfg ? *custom_cfg : cfg_;
    if (order == 0u && loo && !custom_cfg) {
      return em_tree_train_bits_inf_loo_fast(use_cache_eff, cfg);
    }
    if (order == 1u && !use_cache_eff) {
      if (!loo) {
        double sum = 0.0, comp = 0.0;
        for (uint32_t w = 0; w < V; ++w) {
          const uint64_t occ = uint64_t(root_occ[w]);
          if (!occ) continue;
          const double b = double(occ) * token_bits(p_emp[w]);
          const double t = sum + b;
          comp += (std::abs(sum) >= std::abs(b)) ? ((sum - t) + b) : ((b - t) + sum);
          sum = t;
        }
        return sum + comp;
      }
      return em_tree_train_bits_ord1_loo_nocache();
    }
    const size_t count = n_docs, chunk = use_cache_eff ? 2 : 4;
    std::vector<double> losses(count, 0.0);
    const bool use_dorder = use_cache_eff && threads > 1;
    std::vector<size_t> dorder;
    if (use_dorder) {
      dorder.resize(count);
      std::iota(dorder.begin(), dorder.end(), 0);
      std::sort(dorder.begin(), dorder.end(), [&](size_t a, size_t b) {
        return doc_starts[a + 1] - doc_starts[a] > doc_starts[b + 1] - doc_starts[b];
      });
    }
    return dispatch_order_mode(order, [&](auto oi_t, auto es_t) {
      constexpr bool OI = decltype(oi_t)::value;
      constexpr EdgeSpec ES = decltype(es_t)::value;
      auto run_mode = [&](auto loo_tag) {
        constexpr bool LOO = decltype(loo_tag)::value;
        std::atomic<size_t> next{0};
        run_score_workers(count, use_cache_eff,
          [&](doc_cache::State* cs, ExclTable& excluded, const Statistics<true>& stats,
              gated::LayerBuf<64>& lays, gated::CacheStep* csteps) {
            std::vector<uint32_t> buffer;
            steal_range(next, count, chunk, [&](size_t k) {
              const size_t d = use_dorder ? dorder[k] : k;
              const size_t begin = size_t(doc_starts[d]) + 1, end = size_t(doc_starts[d + 1]);
              if (begin == end) return;
              const uint32_t length = uint32_t(end - begin);
              const uint32_t* doc = doc_view(begin, end, buffer);
              if constexpr (LOO) {
                prepare_doc_excl<ES>(doc, length, begin, end, order == 1u ? UINT32_MAX : doc_leaf_from_t<ES>(doc, length), order, excluded);
              }
              losses[d] = em_tree_score_doc_impl<LOO, OI, ES>(
                  LOO ? &stats : nullptr, doc, length, order, cfg, nullptr, cs, lays, csteps);
            });
          });
      };
      if (loo) run_mode(std::true_type{});
      else run_mode(std::false_type{});
      return sum_doc_bits(losses, true, true);
    });
  }

  // ---- [5.9] Next-Token Distribution & Generation ----
  struct LogMass {
    double ln;
    LogMass(double p = 0.0) : ln(p > 0.0 ? std::log(p) : -std::numeric_limits<double>::infinity()) {}
    LogMass& operator*=(LogMass rhs) { ln += rhs.ln; return *this; }
    LogMass& operator+=(LogMass rhs) {
      if (ln < rhs.ln) std::swap(ln, rhs.ln);
      if (std::isfinite(rhs.ln)) ln += std::log1p(std::exp(rhs.ln - ln));
      return *this;
    }
    friend LogMass operator*(LogMass a, LogMass b) { return a *= b; }
    friend LogMass operator+(LogMass a, LogMass b) { return a += b; }
    friend LogMass operator/(LogMass a, double d) { a.ln -= std::log(d); return a; }
    friend bool operator>(LogMass a, LogMass b) { return a.ln > b.ln; }
  };

  template <typename Mass>
  struct EmNodeStep {
    IdxT v = 0;
    uint32_t k = 0, d0 = 0;
    uint8_t raw_ko = 0, raw_bin = 0, cont_ko = 0, cont_bin = 0;
    bool is_raw = false, is_cont = false, is_inl = false, has_sep = false;
    uint64_t lo_e = 0, hi_e = 0, raw_tf = 0, cont_tot = 0;
    Mass keep_raw = 0.0, keep_cont = 0.0, share_int = 0.0;
  };

  template <typename Mass>
  struct EmBasePlan {
    uint32_t leaf_tok = 0, p2_tok_a = 0, p2_tok_b = 0;
    Mass leaf_mass = 0.0, p2_mass_a = 0.0, p2_mass_b = 0.0, keep_total = 1.0;
    double b_ref = 1.0;
    std::vector<EmNodeStep<Mass>> nodes;
    std::vector<double> b_facs;
  };

  template <typename Mass>
  struct EmCacheStepPlan {
    uint32_t nid = 0, last_tok = 0;
    Mass w_last = 0.0, w_cnt = 0.0;
  };

  template <typename Mass>
  struct EmCachePlan {
    Mass scale_glob = 1.0, w0_unif = 0.0, w0_exc = 0.0;
    std::vector<EmCacheStepPlan<Mass>> steps;
  };

  static inline EmBasePlan<double>& tls_em_base_plan() { static thread_local EmBasePlan<double> p; return p; }
  static inline EmCachePlan<double>& tls_em_cache_plan() { static thread_local EmCachePlan<double> p; return p; }

  template <typename Mass>
  void build_em_base_plan(Cursor st, uint32_t order, const gated::Cfg& cfg, EmBasePlan<Mass>& plan) const {
    const bool order_inf = (order == 0u);
    bool raw = order_inf ? false : st.trim(*this, order);
    plan.leaf_tok = plan.p2_tok_a = plan.p2_tok_b = V;
    plan.leaf_mass = plan.p2_mass_a = plan.p2_mass_b = 0.0;
    plan.nodes.clear();
    plan.b_facs.clear();
    Mass keep = 1.0;

    auto push_unif = [&](uint32_t lo, uint32_t hi, uint32_t deg, Mass& out_share) {
      const uint32_t lo_ord = lo + 1u, hi_ord = hi + 1u;
      const uint32_t hi_e = hi_ord;
      const size_t bin = Discounts::rbin(uint64_t(deg));
      const double k_s = cfg.product_ord(lo_ord, hi_e, bin);
      out_share = keep * ((1.0 - k_s) * fast_inv_count(deg));
      if constexpr (std::is_same_v<Mass, LogMass>) {
        const uint32_t head_end = std::min(hi_e, Discounts::k_ord - 1u);
        keep *= cfg.product_ord(lo_ord, head_end, bin);
        if (hi_e >= Discounts::k_ord) {
          const uint32_t n_tail = hi_e - std::max(lo_ord, Discounts::k_ord) + 1u;
          keep.ln += double(n_tail) * std::log(cfg.p[Discounts::pidx(Discounts::k_ord, bin, 0u)]);
        }
      } else keep *= k_s;
      plan.b_facs.push_back(gated::pow2_neg(hi_e - lo_ord + 1u));
    };

    uint32_t tmp_nl = V, tmp_ya = V, tmp_yb = V;
    auto run_upper = [&](auto oi_tag) {
      visit_upper_tiers<decltype(oi_tag)::value>(st, order, raw, tmp_nl, tmp_ya, tmp_yb,
        [&](uint32_t nl, bool is_raw, uint32_t lo, uint32_t hi) {
          plan.leaf_tok = nl;
          if (is_raw) {
            const double x0 = cfg.p[Discounts::pidx(std::min(order, Discounts::k_ord), 0u, 0u)];
            plan.leaf_mass += keep * (1.0 - x0);
            keep *= x0;
            plan.b_facs.push_back(0.5);
          }
          if (lo <= hi) { Mass sh; push_unif(lo, hi, 1u, sh); plan.leaf_mass += sh; }
        },
        [&](uint32_t ya, uint32_t yb, bool va, bool vb, bool raw_p2, bool is_exact, uint32_t ko, uint32_t deg, uint32_t lo, uint32_t hi, uint32_t k, size_t pa, size_t pb) {
          if (va) plan.p2_tok_a = ya;
          if (vb && (!va || yb != ya)) plan.p2_tok_b = yb;
          if (raw_p2 || is_exact) {
            const size_t bi = Discounts::pidx(ko, 0u, 0u);
            if (ya == yb) {
              if (va) {
                const uint32_t cs = (raw_p2 || (pa >= size_t(k) && pb >= size_t(k))) ? 2u : 1u;
                const double x = cfg.p[bi + (cs - 1u)];
                plan.p2_mass_a += keep * (1.0 - x);
                keep *= x;
                plan.b_facs.push_back(0.5);
              }
            } else {
              const uint32_t ca = (va && (raw_p2 || pa >= size_t(k))) ? 1u : 0u;
              const uint32_t cb = (vb && (raw_p2 || pb >= size_t(k))) ? 1u : 0u;
              if (const uint32_t tot = ca + cb) {
                const double x0 = cfg.p[bi + 0u], inv_val = fast_inv_count(tot);
                const Mass add = keep * ((1.0 - x0) * inv_val);
                if (ca) plan.p2_mass_a += add;
                if (cb) plan.p2_mass_b += add;
                keep *= std::min(1.0, double(tot) * x0 * inv_val);
                plan.b_facs.push_back(std::min(1.0, 0.5 * double(tot) * inv_val));
              }
            }
          }
          if (lo <= hi && deg) {
            Mass share;
            push_unif(lo, hi, deg, share);
            if (plan.p2_tok_a < V) plan.p2_mass_a += share;
            if (plan.p2_tok_b < V) plan.p2_mass_b += share;
          }
        });
    };
    if (order_inf) run_upper(std::true_type{});
    else run_upper(std::false_type{});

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
        has_sep = (size_t(v) >= n_hot) ? (cold_has_sep(cold_nodes[size_t(v) - n_hot]) != 0u) : (flat_has_sep(flat_nodes[size_t(v)]) != 0u);
      }
      const uint32_t d0 = is_inl ? 1u : (static_cast<uint32_t>(hi_e - lo_e) - uint32_t(has_sep));
      const uint32_t hi = (is_raw || is_cont) ? (k - 1u) : k;
      EmNodeStep<Mass> step{};
      step.v = v; step.k = k; step.d0 = d0;
      step.is_inl = is_inl; step.has_sep = has_sep;
      step.lo_e = lo_e; step.hi_e = hi_e;

      if (is_raw) {
        const IdxT sd = (!is_inl && has_sep) ? edges.dst_at(size_t(hi_e) - 1) : IdxT(0);
        const uint64_t tf = uint64_t(node_occ(size_t(v))) - (sd ? uint64_t(occ_any(sd)) : 0ULL);
        if (tf > 0ULL) {
          const uint32_t ko = std::min(order, Discounts::k_ord);
          const uint32_t bin = uint32_t(Discounts::rbin(tf));
          const DiscountBuckets bk = raw_buckets(hi_e - uint64_t(has_sep), d0, tf);
          const size_t bi = Discounts::pidx(ko, bin, 0u);
          const double inv_val = fast_inv_count(tf);
          step.is_raw = true; step.keep_raw = keep; step.raw_tf = tf;
          step.raw_ko = uint8_t(ko); step.raw_bin = uint8_t(bin);
          keep *= gated::base_gam(cfg, bi, bk.once, bk.twice, bk.three_plus, inv_val);
          plan.b_facs.push_back(gated::base_bfac(bk.once, bk.twice, bk.three_plus, inv_val));
        }
      }

      if (is_cont) {
        const uint64_t tot = uint64_t(node_tot_cs(size_t(v)));
        if (tot > 0ULL) {
          const uint32_t ko = std::min(k + 1u, Discounts::k_ord);
          const uint32_t bin = uint32_t(Discounts::rbin(tot));
          const size_t bi = Discounts::pidx(ko, bin, 0u);
          const double inv_val = fast_inv_count(tot);
          uint32_t b0 = 0, b1 = 0, b2 = 0;
          if (is_inl) {
            b0 = (tot == 1ULL) ? 1u : 0u; b1 = (tot == 2ULL) ? 1u : 0u; b2 = (tot >= 3ULL) ? 1u : 0u;
          } else if (tot == uint64_t(d0)) {
            b0 = d0;
          } else {
            const auto [rb1, rb2] = node_b12(size_t(v));
            b0 = d0 - rb1 - rb2; b1 = rb1; b2 = rb2;
          }
          const double gam_s = gated::base_gam(cfg, bi, b0, b1, b2, inv_val);
          const double b_fac = gated::base_bfac(b0, b1, b2, inv_val);
          step.is_cont = true; step.keep_cont = keep; step.cont_tot = tot;
          step.cont_ko = uint8_t(ko); step.cont_bin = uint8_t(bin);
          keep *= gam_s;
          plan.b_facs.push_back(b_fac);
        }
      }

      const uint32_t next_k = next_v ? context_len(size_t(next_v)) : 0u, lo = next_k + 1u;
      if (lo <= hi && d0) push_unif(lo, hi, d0, step.share_int);
      if (step.is_raw || step.is_cont || step.share_int > 0.0) plan.nodes.push_back(step);
      if (!next_v || !next_k) break;
      v = next_v;
      k = next_k;
      raw = false;
    }

    plan.keep_total = keep;
    double b_ref = 1.0;
    for (size_t i = plan.b_facs.size(); i-- > 0;) b_ref *= plan.b_facs[i];
    plan.b_ref = b_ref;
  }

  template <typename Mass>
  void prepare_em_cache_plan(const doc_cache::State* cs, const uint32_t* hist, uint32_t pos,
                             double b_ref, uint32_t max_d, const gated::Cfg& cfg, EmCachePlan<Mass>& cplan,
                             bool ord1 = false) const {
    cplan.steps.clear();
    cplan.scale_glob = 1.0;
    cplan.w0_unif = cplan.w0_exc = 0.0;
    if (!cs || pos == 0u) return;

    const uint32_t b7 = gated::b7_of(b_ref);
    const uint32_t U0 = cs->rt.distinct();
    const uint32_t u0_bin = gated::u0_bin_of(uint64_t(pos), uint64_t(U0));
    const double pi0 = cfg.p[ord1 ? gated::idx_cache_ord1_pi0(u0_bin)
                                  : gated::idx_cache_pi0(gated::pi0_b_of_b7(b7), u0_bin)];
    const bool has_phi0 = (uint64_t(pos) > uint64_t(U0));
    const double phi0 = has_phi0 ? cfg.p[ord1 ? gated::idx_cache_ord1_phi0(u0_bin)
                                              : gated::idx_cache_phi0(u0_bin)] : 0.0;

    struct RawStep { uint32_t nid, last_tok, U, oband; uint64_t Z; double pi; };
    RawStep raw_steps[doc_cache::kMaxTrieDepth * 2u];
    uint32_t n_steps = 0u;
    if (max_d > 0u) {
      cs->walk_readonly(hist, pos, max_d, [&](uint32_t nid, const doc_cache::PatriciaTrie::Node& nd, uint32_t d_lo, uint32_t d_hi) {
        const uint32_t last_tok = hist[nd.ref_pos];
        const uint32_t zu_bin = gated::zu_bin_of(uint64_t(nd.Z), uint64_t(nd.U));
        gated::for_octave_bands(d_lo, d_hi, [&](uint32_t oband) {
          raw_steps[n_steps++] = {nid, last_tok, nd.U, oband, uint64_t(nd.Z), cfg.p[gated::idx_cache_pi_suf(oband, b7, zu_bin)]};
        });
      });
    }

    Mass w_cur = 1.0;
    for (uint32_t t = n_steps; t-- > 0;) {
      const auto& rs = raw_steps[t];
      const Mass w_loc = w_cur * (1.0 - rs.pi);
      Mass w_last = 0.0, w_cnt = 0.0;
      if (rs.U == 1u) {
        w_last = w_loc;
        w_cnt = 0.0;
      } else {
        const double psi = cfg.p[gated::idx_cache_psi_rec(rs.oband)];
        w_last = w_loc * psi;
        w_cnt = w_loc * (1.0 - psi) * fast_inv_count(rs.Z);
      }
      if (!cplan.steps.empty() && cplan.steps.back().nid == rs.nid) {
        cplan.steps.back().w_last += w_last;
        cplan.steps.back().w_cnt += w_cnt;
      } else {
        cplan.steps.push_back({rs.nid, rs.last_tok, w_last, w_cnt});
      }
      w_cur *= rs.pi;
    }

    cplan.scale_glob = w_cur * pi0;
    const Mass w_q0 = w_cur * (1.0 - pi0);
    if (U0 > 0u) {
      if (has_phi0) {
        cplan.w0_exc = w_q0 * phi0 / double(uint64_t(pos) - uint64_t(U0));
        cplan.w0_unif = w_q0 * (1.0 - phi0) / double(U0);
      } else {
        cplan.w0_unif = w_q0 / double(U0);
      }
    }
  }

  template <typename Mass>
  static inline void apply_em_cache_sparse(const doc_cache::State* cs, const EmCachePlan<Mass>& cplan, Mass* out) {
    if (!cs) return;
    if (cplan.w0_unif > 0.0 || cplan.w0_exc > 0.0) {
      const Mass wu = cplan.w0_unif, we = cplan.w0_exc;
      cs->rt.for_each_uni([&](uint32_t w, uint32_t c0) {
        if (c0 > 0u) out[w] += wu + (c0 > 1u ? double(c0 - 1u) * we : 0.0);
      });
    }
    for (const auto& s : cplan.steps) {
      const auto& nd = cs->pat.nodes[s.nid - 1u];
      const Mass wc = s.w_cnt;
      if (nd.fhead == kNone32) {
        out[nd.token_or_row] += wc * double(nd.Z);
      } else {
        for (uint32_t f = nd.fhead; f != kNone32; f = cs->pat.foll[size_t(f)].next) {
          const auto& fe = cs->pat.foll[size_t(f)];
          out[fe.tok] += wc * double(fe.cnt);
        }
      }
      if (s.w_last > 0.0) out[s.last_tok] += s.w_last;
    }
  }

  template <typename Mass>
  void apply_em_base_plan(const EmBasePlan<Mass>& plan, const gated::Cfg& cfg, Mass mult, Mass* out) const {
    const Mass base_s = mult * plan.keep_total;
    const double* __restrict__ p1_ptr = p1.data();
    for (uint32_t w = 0u; w < V; ++w) out[w] = base_s * p1_ptr[w];

    if (plan.leaf_tok < V) out[plan.leaf_tok] += mult * plan.leaf_mass;
    if (plan.p2_tok_a < V) out[plan.p2_tok_a] += mult * plan.p2_mass_a;
    if (plan.p2_tok_b < V) out[plan.p2_tok_b] += mult * plan.p2_mass_b;

    for (const auto& s : plan.nodes) {
      if (s.is_inl) {
        const uint32_t tok = node_inline_tok(size_t(s.v));
        Mass add = mult * s.share_int;
        if (s.is_raw) {
          const uint64_t c = uint64_t(occ_any(node_inline_dst(size_t(s.v))));
          add += (mult * s.keep_raw) * gated::base_cont_r(cfg, Discounts::pidx(s.raw_ko, s.raw_bin, 0u), c, fast_inv_count(s.raw_tf));
        }
        if (s.is_cont) {
          add += (mult * s.keep_cont) * gated::base_cont_r(cfg, Discounts::pidx(s.cont_ko, s.cont_bin, 0u), s.cont_tot, fast_inv_count(s.cont_tot));
        }
        out[tok] += add;
      } else {
        const uint64_t non_sep_end = s.hi_e - uint64_t(s.has_sep);
        const Mass share_m = mult * s.share_int;
        if (s.is_raw) {
          const size_t bi = Discounts::pidx(s.raw_ko, s.raw_bin, 0u);
          const Mass kr = mult * s.keep_raw;
          const double inv_tf = fast_inv_count(s.raw_tf);
          for_flat_edges(s.lo_e, non_sep_end, [&](uint64_t, uint32_t tok, IdxT dst) {
            const uint64_t c = uint64_t(occ_any(dst));
            out[tok] += share_m + (c ? kr * gated::base_cont_r(cfg, bi, c, inv_tf) : 0.0);
          });
        } else if (s.is_cont) {
          const size_t bi = Discounts::pidx(s.cont_ko, s.cont_bin, 0u);
          const Mass kc = mult * s.keep_cont;
          const double inv_tot = fast_inv_count(s.cont_tot);
          const LinkT kk = LinkT(s.k);
          for_flat_edges(s.lo_e, non_sep_end, [&](uint64_t, uint32_t tok, IdxT dst) {
            const uint64_t c = uint64_t(cstar_at_noloo(kk, dst));
            out[tok] += share_m + (c ? kc * gated::base_cont_r(cfg, bi, c, inv_tot) : 0.0);
          });
        } else if (share_m > 0.0) {
          for_flat_edges(s.lo_e, non_sep_end, [&](uint64_t, uint32_t tok, IdxT) { out[tok] += share_m; });
        }
      }
    }
  }

  template <typename Mass>
  bool expand_em_plans(const Cursor& st, const uint32_t* hist, uint32_t pos, uint32_t order,
                       const gated::Cfg& cfg, const doc_cache::State* cs,
                       EmBasePlan<Mass>& base, EmCachePlan<Mass>& cache, Mass* out) const {
    build_em_base_plan(st, order, cfg, base);
    if (cs) prepare_em_cache_plan(cs, hist, pos, base.b_ref, doc_cache::max_depth_for(order), cfg, cache);
    const Mass scale = cs ? cache.scale_glob : Mass(1.0);
    if constexpr (std::is_same_v<Mass, double>) {
      // Every word receives at least keep_total * scale * kUnigramEps / V.
      constexpr double limit = std::numeric_limits<double>::min() / kUnigramEps;
      if (base.keep_total * scale < limit * double(V)) return false;
    }
    apply_em_base_plan(base, cfg, scale, out);
    if (cs) apply_em_cache_sparse(cs, cache, out);
    return true;
  }

  bool em_tree_predict_next_probs(const Cursor& st, const uint32_t* hist, size_t cur_len, uint32_t order,
                                  const gated::Cfg& cfg, const doc_cache::State* cs,
                                  EmBasePlan<double>& base_plan, EmCachePlan<double>& cache_plan,
                                  double* out_probs) const {
    if (!cur_len || (order == 1u && !cs)) {
      std::copy_n(p_emp.data(), V, out_probs);
      return false;
    }
    const uint32_t pos = uint32_t(cur_len);
    if (order == 1u) {
      prepare_em_cache_plan(cs, hist, pos, 1.0, 0u, cfg, cache_plan, true);
      const double sg = cache_plan.scale_glob;
      const double* __restrict__ pe = p_emp.data();
      for (uint32_t w = 0u; w < V; ++w) out_probs[w] = sg * pe[w];
      apply_em_cache_sparse(cs, cache_plan, out_probs);
      return false;
    }
    if (expand_em_plans(st, hist, pos, order, cfg, cs, base_plan, cache_plan, out_probs)) return false;
    EmBasePlan<LogMass> base;
    EmCachePlan<LogMass> cache;
    std::vector<LogMass> logs(V);
    expand_em_plans(st, hist, pos, order, cfg, cs, base, cache, logs.data());
    for (uint32_t w = 0; w < V; ++w) out_probs[w] = logs[w].ln;
    return true;
  }

  void em_tree_next_probs(const uint32_t* prefix, size_t prefix_len, uint32_t order,
                          bool use_cache, double* out_probs) override {
    if (prefix_len >= size_t(UINT32_MAX)) throw std::overflow_error("prefix length exceeds uint32_t limit");
    for (size_t i = 0; i < prefix_len; ++i) if (prefix[i] >= V) throw std::invalid_argument("token exceeds vocabulary");
    if (prefix_len == 0u) {
      std::copy_n(p_emp.data(), V, out_probs);
      return;
    }
    const bool use_cache_eff = prepare_em_tree_query(order, prefix_len + 1, use_cache);
    auto* cs = use_cache_eff ? &tls_cache_state(V) : nullptr;
    const Cursor st = prefix_cursor(prefix, prefix_len, order, cs);
    const bool log_space = em_tree_predict_next_probs(st, prefix, prefix_len, order, cfg_, cs,
                                                       tls_em_base_plan(), tls_em_cache_plan(), out_probs);
    if (log_space) {
      for (uint32_t w = 0; w < V; ++w)
        out_probs[w] = std::max(std::exp(out_probs[w]), std::numeric_limits<double>::denorm_min());
    }
  }

  size_t em_tree_generate(const uint32_t* prefix, size_t prefix_len, size_t max_tokens, uint32_t order,
                          double temperature, int64_t eos_token, uint64_t seed,
                          bool use_cache, uint32_t* out_tokens) override {
    if (!(std::isfinite(temperature) && temperature >= 0.0)) throw std::invalid_argument("temperature must be a non-negative finite number");
    if (eos_token >= int64_t(V)) throw std::invalid_argument("eos_token exceeds vocabulary");
    if (prefix_len + max_tokens >= size_t(UINT32_MAX)) throw std::overflow_error("sequence length exceeds uint32_t limit");
    for (size_t i = 0; i < prefix_len; ++i) if (prefix[i] >= V) throw std::invalid_argument("token exceeds vocabulary");
    if (max_tokens == 0u) return 0u;
    const bool use_cache_eff = prepare_em_tree_query(order, prefix_len + max_tokens, use_cache);
    const uint32_t cache_max_d = doc_cache::max_depth_for(order);
    auto* cs = use_cache_eff ? &tls_cache_state(V) : nullptr;
    Cursor st = prefix_cursor(prefix, prefix_len, order, cs);
    const Statistics<false> full{*this, nullptr};
    std::vector<uint32_t> hist;
    if (cs) {
      hist.reserve(prefix_len + max_tokens);
      if (prefix_len) hist.assign(prefix, prefix + prefix_len);
    }
    std::vector<double> probs(V);
    auto& base_plan = tls_em_base_plan();
    auto& cache_plan = tls_em_cache_plan();
    SampleRng rng(seed);
    for (size_t gen = 0; gen < max_tokens; ++gen) {
      const size_t cur_len = prefix_len + gen;
      const bool log_space = em_tree_predict_next_probs(st, hist.data(), cur_len, order,
                                                       cfg_, cs, base_plan, cache_plan, probs.data());
      const uint32_t next_w = sample_from_probs(probs.data(), V, temperature, rng, log_space);
      out_tokens[gen] = next_w;
      if (eos_token >= 0 && int64_t(next_w) == eos_token) return gen + 1u;
      if (gen + 1u < max_tokens) {
        if (order != 1u) st.template advance_t<EdgeSpec::Runtime>(full, next_w, order);
        if (cs) {
          hist.push_back(next_w);
          cs->update_only(hist.data(), uint32_t(cur_len), next_w, cache_max_d);
        }
      }
    }
    return max_tokens;
  }

  // ---- [5.10] Corpus Rewrite, ANYGRAM2 Save/Load & Hot/Cold Repack ----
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

  void check_rewrite_lengths(const Rule& rule, uint64_t occurrences) const override {
    std::vector<Word> buf;
    for (size_t d = 0; d < n_docs; ++d) {
      const size_t beg = size_t(doc_starts[d]) + 1, end = doc_starts[d + 1], len = end - beg;
      if (rule.may_overflow(len, occurrences))
        rule.rewritten_length(len, rule.count_slice(doc_view(beg, end, buf), len));
    }
  }

  size_t rewrite_flat(const Rule& rule, bool materialize, BigVec<Word>& out_flat, BigVec<Id>& out_lens, Word& out_vocab) const override {
    for (Word w : rule.to) if (w >= kMaxVocab) throw std::invalid_argument("replacement token exceeds maximum vocabulary");
    out_vocab = V;
    if (!corpus_len || doc_starts.size() <= 1) {
      if (materialize) { out_flat.clear(); out_lens.assign(n_docs, 0); } return 0;
    }
    const size_t nd = doc_starts.size() - 1, m_from = rule.from.len, m_to = rule.to.len;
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
        const size_t h = (len < m_from) ? 0 : with_doc(beg, len, tmp, [&](const auto* src) { return rule.count_slice(src, len); });
        lh += h;
        if (materialize) {
          out_lens[d] = rule.rewritten_length(len, h);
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

  template <typename OvVec>
  static inline void init_flat_ends(FlatNode<IdxT>* fn, size_t S, size_t E_out, IdxT occ0, uint32_t cs0, [[maybe_unused]] OvVec& ov0) {
    FlatNode<IdxT> r0{}, r1{};
    set_flat_link(r0, LinkT(-1));
    set_flat_link(r1, LinkT(-1));
    r1.edge_begin = static_cast<IdxT>(E_out);
    if constexpr (kIsWide) {
      if (uint64_t(occ0) < 0x3FFFFFFFULL) r0.occ_flags = static_cast<uint32_t>(occ0);
      else { r0.occ_flags = 0x3FFFFFFFu; ov0.emplace_back(ov_key(0, kOvOcc), uint64_t(occ0)); }
      if (cs0 < 0xFFFFu) r0.cstar16 = uint16_t(cs0);
      else { r0.cstar16 = 0xFFFFu; ov0.emplace_back(ov_key(0, kOvCstar), uint64_t(cs0)); }
    } else {
      // The root count is implicit in corpus_len when it exceeds the 30-bit field.
      r0.occ_flags = (occ0 < kNarrowOccLimit) ? static_cast<uint32_t>(occ0) : 0u;
      r0.cstar16 = static_cast<uint16_t>(cs0);
    }
    fn[0] = r0;
    fn[S] = r1;
  }

  template <typename OvVec> [[gnu::always_inline]]
  static inline void pack_flat_node(FlatNode<IdxT>& node, [[maybe_unused]] size_t v, uint64_t L_v, uint32_t cs_v, IdxT occ_v, IdxT tot_v,
                                    uint32_t b1c, uint32_t b2c, bool hs, bool inl, [[maybe_unused]] uint64_t inl_v48,
                                    [[maybe_unused]] uint64_t inl_td, [[maybe_unused]] OvVec& ov_out) {
    auto set16 = [&](uint16_t& dst, OvValT val, uint32_t fid) {
      if (val < OvValT(0xFFFFu)) dst = uint16_t(val);
      else { dst = 0xFFFFu; ov_out.emplace_back(ov_key(v, fid), val); }
    };
    set16(node.len16, static_cast<OvValT>(L_v), kOvLen);
    set16(node.cstar16, static_cast<OvValT>(cs_v), kOvCstar);
    if constexpr (kIsWide) {
      uint32_t occ_lo = uint64_t(occ_v) < 0x3FFFFFFFULL ? uint32_t(occ_v) : (ov_out.emplace_back(ov_key(v, kOvOcc), uint64_t(occ_v)), 0x3FFFFFFFu);
      node.occ_flags = occ_lo | (hs ? 0x80000000u : 0u) | (inl ? 0x40000000u : 0u);
      node.tot_cs32 = uint64_t(tot_v) < 0xFFFFFFFFULL ? uint32_t(tot_v) : (ov_out.emplace_back(ov_key(v, kOvTotCs), uint64_t(tot_v)), 0xFFFFFFFFu);
      if (inl) node.inline_td = inl_td;
      else { set16(node.full.b1_16, uint64_t(b1c), kOvB1); set16(node.full.b2_16, uint64_t(b2c), kOvB2); node.full._pad = 0u; }
    } else {
      if (inl) {
        node.occ_flags = uint32_t(occ_v) | 0x40000000u;
        store_u48_ptr(node.inl.edge6, inl_v48);
        node.inl.tot_cs16 = uint16_t(tot_v);
      } else {
        node.occ_flags = uint32_t(occ_v) | (hs ? 0x80000000u : 0u);
        node.full.tot_cs = static_cast<uint32_t>(tot_v);
        set16(node.full.b1_16, b1c, kOvB1);
        set16(node.full.b2_16, b2c, kOvB2);
      }
    }
  }

  static void merge_ov_table(const std::vector<std::vector<std::pair<IdxT, OvValT>>>& src, OvTable<IdxT, OvValT>& dst) {
    size_t tot = 0;
    for (const auto& vec : src) tot += vec.size();
    if (!tot) return;
    std::vector<std::pair<IdxT, OvValT>> all;
    all.reserve(tot);
    for (const auto& vec : src) all.insert(all.end(), vec.begin(), vec.end());
    std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    dst.idx.resize(tot);
    dst.val.resize(tot);
    IdxT* ip = dst.idx.mut_data();
    OvValT* vp = dst.val.mut_data();
    for (size_t i = 0; i < tot; ++i) { ip[i] = all[i].first; vp[i] = all[i].second; }
  }

  bool save_model(const char* path, bool include_cache = true) const override {
    const bool has_cold = !cold_nodes.empty();
    AgmleHeader hdr{};
    std::memcpy(hdr.magic, kAgmleMagic, 8);
    hdr.version = uint16_t(kAgmleVersion);
    hdr.format_mode = uint8_t(kFormatFlatMmap);
    hdr.idx_bytes = uint8_t(sizeof(IdxT));
    hdr.corpus_mode = corpus.mode;
    hdr.sep_code = corpus.sep_code;
    hdr.flat_bytes = uint8_t(sizeof(FlatNode<IdxT>));
    hdr.node_layout = kIsWide ? kLayoutWide : kLayoutNarrow;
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
    std::lock_guard<std::mutex> fit_lock(fit_mu);
    const bool has_cache = include_cache && saved_cache;
    hdr.flags = kFlagHasDeg1Inline | kFlagHasCompactSeq | (kIsFlat24 ? kFlagHasFlat24 : 0u) |
                (has_cache ? kFlagHasDocCache : 0u) | (has_cold ? kFlagHasColdNodes : 0u);
    hdr.reserved64[0] = gated::kSchemaTag;
    std::copy_n(gates.data(), gated::kBaseNP, hdr.discounts);
    std::vector<Section> secs;
    secs.reserve(15);
    secs.push_back(as_sec(kSecFlatNodes, flat_nodes));
    edges.append_sections(secs);
    if (!ov.empty()) {
      secs.push_back(as_sec(kSecOvIdx, ov.idx));
      secs.push_back(as_sec(kSecOvVal, ov.val));
    }
    pair2.append_section(secs);
    corpus.append_sections(secs);
    secs.push_back(as_sec(kSecRootTrans, root_trans));
    secs.push_back(as_sec(kSecRootCs, root_cs));
    secs.push_back(as_sec(kSecRootOcc, root_occ));
    secs.push_back(as_sec(kSecDocStarts, doc_starts));
    if (!link_hi.empty()) secs.push_back(as_sec(kSecLinkHi, link_hi));
    if (has_cold) { secs.push_back(as_sec(kSecColdNodes, cold_nodes)); if constexpr (kIsWide) secs.push_back(as_sec(kSecColdEdgeBase, cold_edge_base)); }
    if (has_cache) secs.push_back({kSecDocCache, uint32_t(sizeof(double)), gated::kCacheNP, reinterpret_cast<const char*>(gates.data() + gated::kCacheOff), sizeof(double) * gated::kCacheNP});
    return write_sections_parallel(path, hdr, std::move(secs), threads);
  }

  static std::unique_ptr<CompactModel<IdxT>> load_from_mmap(MMapFile&& mf, const AgmleHeader& hdr, int n_threads, bool verify = false) {
    auto m = std::make_unique<CompactModel<IdxT>>();
    m->mmap_file = std::move(mf);
    m->V = hdr.V;
    m->threads = clamp_threads(n_threads);
    m->total_tokens = hdr.total_tokens;
    m->n_docs = static_cast<size_t>(hdr.n_docs);
    m->n_states = static_cast<size_t>(hdr.n_states);
    m->n_pair2 = static_cast<size_t>(hdr.n_pair2);
    m->leaf_base = m->n_states + m->n_pair2;
    m->corpus_len = static_cast<size_t>(hdr.corpus_len);
    m->tot_c1 = hdr.tot_c1;
    m->gates = gated::default_params();
    for (size_t j = 0; j < gated::kBaseNP; ++j) {
      const double eps = Discounts::box_eps / double(1 + j % 3);
      if (!(hdr.discounts[j] >= eps && hdr.discounts[j] <= 1 - eps)) return nullptr;
      m->gates[j] = hdr.discounts[j];
    }
    const char* base = m->mmap_file.addr;
    const size_t fsz = m->mmap_file.size;
    const uint64_t n_sec = hdr.n_sections;
    if (!n_sec || n_sec > kMaxSections) return nullptr;
    const size_t tab_bytes = size_t(n_sec) * sizeof(SectionEntry), tab_end = sizeof(AgmleHeader) + tab_bytes + blob_pad64(tab_bytes);
    if (tab_end > fsz) return nullptr;
    const auto* secs = reinterpret_cast<const SectionEntry*>(base + sizeof(AgmleHeader));
    size_t cur = tab_end;
    for (size_t i = 0; i < size_t(n_sec); ++i) {
      const auto& s = secs[i];
      if ((i && s.tag <= secs[i - 1].tag) || s.offset != cur || !s.elem_bytes || s.count > (fsz - cur) / s.elem_bytes) return nullptr;
      const size_t bytes = size_t(s.count) * size_t(s.elem_bytes), pad = blob_pad64(bytes);
      if (pad > fsz - cur - bytes) return nullptr;
      cur += bytes + pad;
      const bool known_mand = (s.tag <= kSecLinkHi) || (s.tag == kSecColdNodes) || (s.tag == kSecColdEdgeBase);
      if (!known_mand && (s.tag & 0x80000000u) == 0u) return nullptr;
    }
    if (cur != fsz) return nullptr;
    auto find_sec = [&](uint32_t tag) -> const SectionEntry* {
      for (size_t i = 0; i < size_t(n_sec); ++i) if (secs[i].tag == tag) return &secs[i];
      return nullptr;
    };
    const SectionEntry *s_fn = find_sec(kSecFlatNodes), *s_ed = find_sec(kSecEdges),
                       *s_ovi = find_sec(kSecOvIdx), *s_ovv = find_sec(kSecOvVal),
                       *s_p2 = find_sec(kSecPair2), *s_cm = find_sec(kSecCorpusMain), *s_ca = find_sec(kSecCorpusAux),
                       *s_rt = find_sec(kSecRootTrans), *s_rc = find_sec(kSecRootCs), *s_ro = find_sec(kSecRootOcc),
                       *s_ds = find_sec(kSecDocStarts), *s_lhi = find_sec(kSecLinkHi),
                       *s_cn = find_sec(kSecColdNodes), *s_ceb = find_sec(kSecColdEdgeBase), *s_dc = find_sec(kSecDocCache);
    if (!s_fn || !s_ed || !s_p2 || !s_cm || !s_rt || !s_rc || !s_ro || !s_ds || ((s_ovi != nullptr) != (s_ovv != nullptr))) return nullptr;
    if (hdr.flat_bytes != sizeof(FlatNode<IdxT>)) return nullptr;
    if (kIsWide && m->n_states > kLinkLoMask) {
      if (!s_lhi || !m->link_hi.map_sec(base, *s_lhi) || m->link_hi.size() != m->n_states || m->link_hi[0]) return nullptr;
    } else if (s_lhi) return nullptr;
    if (((hdr.flags & kFlagHasColdNodes) != 0u) != (s_cn != nullptr)) return nullptr;
    if (((hdr.flags & kFlagHasDocCache) != 0u) != (s_dc != nullptr)) return nullptr;
    if (s_cn) {
      if (!m->flat_nodes.map_sec(base, *s_fn) || !m->cold_nodes.map_sec(base, *s_cn)) return nullptr;
      if (m->flat_nodes.size() < 2 || m->cold_nodes.empty()) return nullptr;
      m->n_hot = m->flat_nodes.size() - 1;
      if (m->n_hot >= m->n_states || m->cold_nodes.size() != m->n_states - m->n_hot) return nullptr;
      if constexpr (kIsWide) {
        if (!s_ceb || !m->cold_edge_base.map_sec(base, *s_ceb) || m->cold_edge_base.size() != ((m->cold_nodes.size() - 1) >> kColdBlkShift) + 1) return nullptr;
      } else if (s_ceb) return nullptr;
    } else {
      if (s_ceb) return nullptr;
      m->n_hot = m->n_states;
      if (!m->flat_nodes.map_sec(base, *s_fn) || m->flat_nodes.size() != m->n_states + 1) return nullptr;
    }
    if (!m->edges.map_section(base, *s_ed, static_cast<EdgeMode>(hdr.edge_mode))) return nullptr;
    const size_t E = m->edges.size(), E_hot = static_cast<size_t>(m->flat_nodes[m->n_hot].edge_begin);
    if constexpr (kIsWide) {
      if (s_cn ? (E_hot > E) : (E_hot != E)) return nullptr;
      if (s_cn) for (size_t b = 0; b < m->cold_edge_base.size(); ++b) {
        const uint64_t cb = m->cold_edge_base[b];
        if (cb < E_hot || cb > E || (b && cb < m->cold_edge_base[b - 1])) return nullptr;
      }
    } else if (s_cn ? (E_hot > E || E > size_t(UINT32_MAX)) : (E_hot != E)) return nullptr;
    if (m->flat_nodes[0].edge_begin != IdxT(0) || m->link_at(0, m->flat_nodes[0]) != LinkT(-1) ||
        m->link_at(0, m->flat_nodes[m->n_hot]) != LinkT(-1) ||
        flat_is_inl(m->flat_nodes[0]) || flat_has_sep(m->flat_nodes[0]) ||
        size_t(m->flat_nodes[1].edge_begin) > E_hot) return nullptr;
    if constexpr (kIsFlat24) if (m->corpus_len >= (1ULL << 30) && m->flat_nodes[0].occ_flags != 0u) return nullptr;
    m->n_inline_states = static_cast<size_t>(hdr.n_inline);
    if (s_ovi) {
      if (!m->ov.idx.map_sec(base, *s_ovi) || !m->ov.val.map_sec(base, *s_ovv)) return nullptr;
      if constexpr (kIsFlat24) if (!m->ov.empty() && m->n_hot > (1ULL << 30)) return nullptr;
      if (!m->ov.validate(m->n_hot, kOvShift, kIsWide ? kOvTotCs : kOvB2)) return nullptr;
    }
    auto wide_ov_ok = [&](size_t v, const FlatNode<IdxT>& fv, bool check_b12) -> bool {
      if constexpr (!kIsWide) { (void)v; (void)fv; (void)check_b12; return true; }
      else {
        return !(((fv.occ_flags & 0x3FFFFFFFu) == 0x3FFFFFFFu && !m->ov_has(v, kOvOcc)) ||
                 (fv.len16 == 0xFFFFu && !m->ov_has(v, kOvLen)) ||
                 (fv.cstar16 == 0xFFFFu && !m->ov_has(v, kOvCstar)) ||
                 (fv.tot_cs32 == 0xFFFFFFFFu && !m->ov_has(v, kOvTotCs)) ||
                 (check_b12 && ((fv.full.b1_16 == 0xFFFFu && !m->ov_has(v, kOvB1)) ||
                                (fv.full.b2_16 == 0xFFFFu && !m->ov_has(v, kOvB2)))));
      }
    };
    if (!wide_ov_ok(0, m->flat_nodes[0], false) || m->flat_len(0) != LinkT(0)) return nullptr;
    auto map_eq = [&](auto& vec, const SectionEntry* s, size_t exp) {
      return s && vec.map_sec(base, *s) && vec.size() == exp;
    };
    if (!m->pair2.map_section(base, *s_p2, m->n_pair2, m->corpus_len) || !m->corpus.map_sections(base, s_cm, s_ca, m->corpus_len, hdr.corpus_mode, hdr.sep_code, m->V) ||
        !map_eq(m->root_trans, s_rt, size_t(m->V) + 1) || !map_eq(m->root_cs, s_rc, size_t(m->V)) ||
        !map_eq(m->root_occ, s_ro, size_t(m->V)) || !map_eq(m->doc_starts, s_ds, m->n_docs + 1)) return nullptr;
    if (s_dc) {
      MappedVec<double> data;
      if (!map_eq(data, s_dc, gated::kCacheNP)) return nullptr;
      for (size_t j = 0; j < gated::kCacheNP; ++j) {
        if (!(data[j] >= gated::kProbEps && data[j] <= 1.0 - gated::kProbEps)) return nullptr;
        m->gates[gated::kCacheOff + j] = data[j];
      }
      m->saved_cache = true;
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
    auto parallel_check = [&](size_t n, auto&& fn) -> bool {
      std::atomic<bool> ok{true};
      parallel_for(n, m->threads, [&](size_t lo, size_t hi, int) {
        for (size_t i = lo; i < hi && ok.load(std::memory_order_relaxed); ++i)
          if (!fn(i)) { ok.store(false, std::memory_order_relaxed); return; }
      });
      return ok.load(std::memory_order_relaxed);
    };
    auto parallel_dynamic_check = [&](size_t n, size_t block, auto&& fn) -> bool {
      std::atomic<bool> ok{true};
      parallel_dynamic(n, block, m->threads, [&](size_t lo, size_t hi) {
        for (size_t i = lo; i < hi && ok.load(std::memory_order_relaxed); ++i)
          if (!fn(i)) { ok.store(false, std::memory_order_relaxed); return; }
      });
      return ok.load(std::memory_order_relaxed);
    };
    const bool no_inline_flat24 = kIsFlat24 && (edge_byte_width(m->edges.mode) > 6u);
    auto verify_edge_slice_em = [&](auto em_tag, size_t eb0, size_t eb1, bool hs) -> bool {
      constexpr EdgeMode EM = decltype(em_tag)::value;
      const uint32_t V = m->V;
      const size_t last = eb1 - 1;
      int64_t prev = -1;
      if constexpr (EM != EdgeMode::Raw8) {
        constexpr auto lay = edge_layout(EM);
        constexpr size_t stride = size_t(lay.width);
        const uint8_t* ptr = m->edges.e6.data() + stride * eb0;
        for (size_t e = eb0; e < last; ++e, ptr += stride) {
          const uint64_t raw = load_u64_unaligned(ptr);
          const uint32_t tk = uint32_t((raw << lay.lsh) >> lay.s_key);
          const uint64_t dst = raw & lay.dmask;
          if (__builtin_expect(dst >= max_dst || tk >= V || int64_t(tk) <= prev, 0)) return false;
          prev = int64_t(tk);
        }
        const uint64_t raw = load_u64_unaligned(ptr);
        const uint32_t tk = uint32_t((raw << lay.lsh) >> lay.s_key);
        const uint64_t dst = raw & lay.dmask;
        return !(dst >= max_dst || (hs ? (tk != V) : (tk >= V)) || int64_t(tk) <= prev);
      } else {
        const uint64_t* p8 = m->edges.e8.data();
        for (size_t e = eb0; e < last; ++e) {
          const uint64_t raw = p8[e];
          const uint32_t tk = EdgePack<IdxT>::tok_of(raw);
          const uint64_t dst = uint64_t(EdgePack<IdxT>::dst_of(raw));
          if (__builtin_expect(dst >= max_dst || tk >= V || int64_t(tk) <= prev, 0)) return false;
          prev = int64_t(tk);
        }
        const uint64_t raw = p8[last];
        const uint32_t tk = EdgePack<IdxT>::tok_of(raw);
        const uint64_t dst = uint64_t(EdgePack<IdxT>::dst_of(raw));
        return !(dst >= max_dst || (hs ? (tk != V) : (tk >= V)) || int64_t(tk) <= prev);
      }
    };
    if (m->n_hot > 1) {
      const FlatNode<IdxT>* fn = m->flat_nodes.data();
      auto run_hot = [&](auto verify_slice) -> bool {
        auto body = [&](size_t idx) -> bool {
          const size_t v = idx + 1;
          const auto& fv = fn[v];
          const size_t eb0 = size_t(fv.edge_begin), eb1 = size_t(fn[v + 1].edge_begin);
          if (eb0 > eb1 || eb1 > E_hot) return false;
          const bool hs = flat_has_sep(fv) != 0u, inl = flat_is_inl(fv) != 0u;
          const LinkT lk = m->link_at(v, fv);
          if (lk < 0 || size_t(lk) >= m->n_states || m->flat_len(v) <= m->flat_len(size_t(lk))) return false;
          if (!wide_ov_ok(v, fv, !inl)) return false;
          if (inl) return !(hs || eb0 != eb1 || no_inline_flat24 || m->inline_tok(fv) >= m->V || size_t(m->inline_dst(fv)) >= max_dst);
          if (hs && eb1 == eb0) return false;
          const auto [b1, b2] = m->node_b12(v);
          if (uint64_t(b1) + uint64_t(b2) > uint64_t((eb1 - eb0) - size_t(hs))) return false;
          return eb1 == eb0 || verify_slice(eb0, eb1, hs);
        };
        return verify ? parallel_dynamic_check(m->n_hot - 1, 256, body) : parallel_check(m->n_hot - 1, body);
      };
      const bool hot_ok = verify
          ? dispatch_edge_mode(m->edges.mode, [&](auto em_tag) {
              return run_hot([&](size_t eb0, size_t eb1, bool hs) { return verify_edge_slice_em(em_tag, eb0, eb1, hs); });
            })
          : run_hot([](size_t, size_t, bool) { return true; });
      if (!hot_ok) return nullptr;
    }
    if (!m->cold_nodes.empty()) {
      const ColdT* cn_p = m->cold_nodes.data();
      auto run_cold = [&](auto verify_slice) -> bool {
        return parallel_check(m->cold_nodes.size(), [&](size_t ci) -> bool {
          const auto cn = cn_p[ci];
          const LinkT lk = m->link_at(m->n_hot + ci, cn);
          const uint32_t occ = cold_occ(cn), cs = cold_cstar(cn);
          if (lk < 0 || size_t(lk) >= m->n_states || occ < 3u || cs < 1u || cs > occ ||
              LinkT(cold_len(cn)) <= m->flat_len(size_t(lk))) return false;
          if (cold_is_inl(cn)) {
            return !(no_inline_flat24 || (kIsWide && (cold_has_sep(cn) || cold_edge_cnt(cn))) ||
                     m->cold_inline_tok(cn) >= m->V || size_t(m->cold_inline_dst(cn)) >= max_dst);
          }
          const uint32_t ec = cold_edge_cnt(cn), hs = cold_has_sep(cn);
          const uint64_t eb0 = m->cold_edge_lo(ci, cn), eb1 = eb0 + uint64_t(ec);
          if (eb0 < E_hot || eb1 > uint64_t(E) || (hs && ec == 0u)) return false;
          if (cold_b1(cn) + cold_b2(cn) > ec - hs) return false;
          return ec == 0u || verify_slice(size_t(eb0), size_t(eb1), hs != 0u);
        });
      };
      const bool cold_ok = verify
          ? dispatch_edge_mode(m->edges.mode, [&](auto em_tag) {
              return run_cold([&](size_t eb0, size_t eb1, bool hs) { return verify_edge_slice_em(em_tag, eb0, eb1, hs); });
            })
          : run_cold([](size_t, size_t, bool) { return true; });
      if (!cold_ok) return nullptr;
    }
    if (m->n_pair2) {
      auto p2_ok = [&](size_t i) { const auto pr = m->pair2.get(i); return size_t(pr.p0) < m->corpus_len && size_t(pr.p1) < m->corpus_len; };
      if (verify ? !parallel_check(m->n_pair2, p2_ok) : (!p2_ok(0) || !p2_ok(m->n_pair2 - 1))) return nullptr;
    }
    if (verify && m->corpus_len) {
      if (!m->corpus.with_reader([&](auto get) { return parallel_check(m->corpus_len, [&](size_t i) { return get(i) <= m->V; }); })) return nullptr;
    }
    m->install_base();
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
    constexpr size_t kTiers = 4u;
    using TierArr = std::array<size_t, kTiers>;
    std::vector<TierArr> n_cnt(ntu, TierArr{}), e_cnt(ntu, TierArr{}), n_off(ntu), e_off(ntu);
    parallel_for(S - 1, nt, [&](size_t lo, size_t hi, int tid) {
      constexpr uint32_t kHotOcc = kIsWide ? 64u : 32u, kMidOcc = kIsWide ? 16u : 6u;
      constexpr uint32_t kCLen = kIsWide ? 256u : 128u, kCOcc = kIsWide ? 63u : 15u;
      constexpr uint32_t kCDeg = kIsWide ? 63u : 15u, kCTot = kIsWide ? 65535u : 15u, kCB = kIsWide ? 255u : 7u;
      auto& nc = n_cnt[size_t(tid)];
      auto& ec = e_cnt[size_t(tid)];
      for (size_t idx = lo; idx < hi; ++idx) {
        const size_t v = idx + 1;
        const auto& fv = old_fn[v];
        const size_t deg = size_t(uint64_t(old_fn[v + 1].edge_begin) - uint64_t(fv.edge_begin));
        const uint32_t occ = fv.occ_flags & 0x3FFFFFFFu, len = fv.len16, cs = fv.cstar16;
        uint8_t k;
        if (occ >= kHotOcc || len <= 1u) {
          k = 0u;
        } else {
          bool cold_ok = (len >= 2u && len <= kCLen && occ >= 3u && occ <= kCOcc && cs >= 1u && cs <= occ);
          if (cold_ok) {
            const bool inl = flat_is_inl(fv) != 0u;
            const uint32_t ftot = [&] {
              if constexpr (kIsWide) return fv.tot_cs32;
              else return inl ? uint32_t(fv.inl.tot_cs16) : fv.full.tot_cs;
            }();
            cold_ok = inl ? (!flat_has_sep(fv) && deg == 0u && ftot == cs)
                          : (deg <= kCDeg && ftot <= kCTot && fv.full.b1_16 <= kCB && fv.full.b2_16 <= kCB);
          }
          k = cold_ok ? (occ >= kMidOcc ? 2u : 3u) : 1u;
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
        n_off[t][k] = n_acc; n_acc += n_cnt[t][k];
        e_off[t][k] = e_acc; e_acc += e_cnt[t][k];
      }
      non_empty_tiers += (n_acc > n0);
    }
    const size_t n_hot_new = n_off[0][2], n_cold_new = S - n_hot_new, e_hot_end = e_off[0][2];
    if (non_empty_tiers <= 1 && n_cold_new == 0) return;
    const bool perm32 = !kIsWide || (S <= size_t(UINT32_MAX));
    BigVec<uint32_t> perm_s;
    BigVec<IdxT> perm_w;
    if (perm32) { perm_s.resize(S); perm_s[0] = 0; }
    else { perm_w.resize(S); perm_w[0] = 0; }
    uint32_t* pp32 = perm_s.data();
    IdxT* pp64 = perm_w.data();
    auto pp_get = [&](size_t i) __attribute__((always_inline)) -> size_t {
      if constexpr (!kIsWide) return size_t(pp32[i]);
      else return __builtin_expect(perm32, 1) ? size_t(pp32[i]) : size_t(pp64[i]);
    };
    auto pp_pf = [&](size_t i) __attribute__((always_inline)) {
      if constexpr (!kIsWide) __builtin_prefetch(pp32 + i, 0, 0);
      else __builtin_prefetch(perm32 ? static_cast<const void*>(pp32 + i) : static_cast<const void*>(pp64 + i), 0, 0);
    };
    parallel_for(S - 1, nt, [&](size_t lo, size_t hi, int tid) {
      auto cur_n = n_off[size_t(tid)];
      if (perm32) for (size_t idx = lo; idx < hi; ++idx) pp32[idx + 1] = static_cast<uint32_t>(cur_n[tp[idx + 1]]++);
      else for (size_t idx = lo; idx < hi; ++idx) pp64[idx + 1] = static_cast<IdxT>(cur_n[tp[idx + 1]]++);
    });
    const EdgeMode em = edges.mode;
    if (E > 0) {
      EdgeStore<IdxT> new_edges;
      new_edges.allocate(E, em);
      const bool is_pk = (em != EdgeMode::Raw8);
      const EdgeLayout& el = edge_layout(em);
      const size_t stride = is_pk ? size_t(el.width) : 8u;
      const uint64_t dmask = el.dmask, vmask = el.vmask, hmask = vmask ^ dmask;
      const uint8_t* src6 = is_pk ? edges.e6.data() : nullptr;
      uint8_t* dst6 = is_pk ? new_edges.e6.mut_data() : nullptr;
      const uint64_t* src8 = is_pk ? nullptr : edges.e8.data();
      uint64_t* dst8 = is_pk ? nullptr : new_edges.e8.mut_data();
      auto advise = [&](size_t a, size_t b) {
        if (is_pk) {
          if (b * stride > a * stride + 4) madvise_dontneed_inner(edges.e6.storage, a * stride + 4, b * stride);
        } else madvise_dontneed_inner(edges.e8.storage, a, b);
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
          if (is_pk) {
            for (size_t e = e0; e < e1; ++e) {
              if (e + 16 < end_e) {
                const uint64_t pd = load_u64_unaligned(src6 + stride * (e + 16)) & dmask;
                if (pd < S) pp_pf(size_t(pd));
              }
              const uint64_t raw = load_u64_unaligned(src6 + stride * e), d = raw & dmask;
              const uint64_t nv = d < S ? ((raw & hmask) | uint64_t(pp_get(size_t(d)))) : (raw & vmask);
              std::memcpy(dst6 + stride * out_p++, &nv, stride);
            }
          } else {
            for (size_t e = e0; e < e1; ++e) {
              if (e + 16 < end_e) {
                const IdxT pd = EP::dst_of(src8[e + 16]);
                if (size_t(pd) < S) pp_pf(size_t(pd));
              }
              const uint64_t td = src8[e];
              const IdxT d = EP::dst_of(td);
              dst8[out_p++] = size_t(d) < S ? ((td & ~EP::DST_MASK) | uint64_t(pp_get(size_t(d)))) : td;
            }
          }
          if (e1 >= prev_e + 524288u) { advise(prev_e, e1); prev_e = e1; }
        }
        if (end_e > prev_e) advise(prev_e, end_e);
      });
      edges.e6.swap(new_edges.e6);
      edges.e8.swap(new_edges.e8);
      new_edges.clear();
    }
    {
      MappedVec<uint8_t> new_hi;
      if (!link_hi.empty()) { new_hi.resize(S); new_hi.mut(0) = 0; }
      MappedVec<FlatNode<IdxT>> new_fn;
      new_fn.resize(n_hot_new + 1);
      FlatNode<IdxT>* nfn = new_fn.mut_data();
      nfn[0] = old_fn[0];
      FlatNode<IdxT> sent{};
      set_flat_link(sent, LinkT(-1));
      sent.edge_begin = static_cast<IdxT>(e_hot_end);
      nfn[n_hot_new] = sent;
      MappedVec<ColdT> new_cn;
      ColdT* ncn = nullptr;
      MappedVec<uint64_t> new_ceb;
      uint64_t* nceb = nullptr;
      if (n_cold_new > 0) {
        new_cn.resize(n_cold_new);
        ncn = new_cn.mut_data();
        if constexpr (kIsWide) {
          new_ceb.resize(((n_cold_new - 1) >> kColdBlkShift) + 1);
          nceb = new_ceb.mut_data();
          parallel_for(S - 1, nt, [&](size_t lo, size_t hi, int tid) {
            auto cur_n = n_off[size_t(tid)], cur_e = e_off[size_t(tid)];
            for (size_t idx = lo; idx < hi; ++idx) {
              const size_t v = idx + 1, k = tp[v], deg = size_t(uint64_t(old_fn[v + 1].edge_begin) - uint64_t(old_fn[v].edge_begin));
              const size_t eb_new = cur_e[k], dst_v = cur_n[k]++;
              cur_e[k] += deg;
              if (k >= 2u && ((dst_v - n_hot_new) & ((1u << kColdBlkShift) - 1u)) == 0u) nceb[(dst_v - n_hot_new) >> kColdBlkShift] = eb_new;
            }
          });
        }
      }
      const uint64_t inl_dmask = edge_layout(em).dmask;
      const uint64_t inl_vmask = edge_layout(em).vmask;
      parallel_for(S - 1, nt, [&](size_t lo, size_t hi, int tid) {
        auto cur_n = n_off[size_t(tid)], cur_e = e_off[size_t(tid)];
        size_t prev_v = lo + 2;
        for (size_t idx = lo; idx < hi; ++idx) {
          const size_t v = idx + 1;
          if (idx + 16 < hi) if (const LinkT plk = link_at(v + 16, old_fn[v + 16]); plk >= 0) pp_pf(size_t(plk));
          FlatNode<IdxT> node = old_fn[v];
          const size_t k = tp[v], deg = size_t(uint64_t(old_fn[v + 1].edge_begin) - uint64_t(node.edge_begin));
          const size_t eb_new = cur_e[k], dst_v = cur_n[k]++;
          cur_e[k] += deg;
          LinkT lk = link_at(v, node);
          if (lk >= 0) lk = static_cast<LinkT>(pp_get(size_t(lk)));
          set_flat_link(node, lk);
          if constexpr (kIsWide) if (!new_hi.empty()) new_hi.mut(dst_v) = uint8_t(uint64_t(lk + 1) >> kLinkLoBits);
          if (k >= 2u) {
            const size_t ci = dst_v - n_hot_new;
            const uint32_t len = node.len16, occ = node.occ_flags & 0x3FFFFFFFu, cs = node.cstar16;
            if constexpr (kIsWide) {
              ColdNode16W cn{};
              cn.link_p1 = node.link_p1;
              const bool inl = flat_is_inl(node) != 0u, hs = flat_has_sep(node) != 0u;
              cn.meta = (inl ? 0x80000000u : 0u) | (hs ? 0x40000000u : 0u) | ((len - 1u) << 22) | (occ << 16) | (cs << 10) | (uint32_t(deg) << 4);
              if (inl) {
                const IdxT d = EP::dst_of(node.inline_td);
                cn.inline_td = size_t(d) < S ? ((node.inline_td & ~EP::DST_MASK) | uint64_t(pp_get(size_t(d)))) : node.inline_td;
              } else {
                const uint64_t cb_lo = nceb[ci >> kColdBlkShift];
                if (eb_new < cb_lo || (eb_new - cb_lo) > UINT32_MAX) throw std::overflow_error("cold_edge_off overflow");
                cn.full.edge_off = static_cast<uint32_t>(eb_new - cb_lo);
                cn.full.tot_cs = static_cast<uint16_t>(node.tot_cs32);
                cn.full.b1 = static_cast<uint8_t>(node.full.b1_16);
                cn.full.b2 = static_cast<uint8_t>(node.full.b2_16);
              }
              ncn[ci] = cn;
            } else {
              ColdNode12 cn{};
              cn.link = node.link;
              const uint32_t hi15 = ((len - 1u) << 24) | (occ << 20) | (cs << 16);
              if (flat_is_inl(node)) {
                const uint64_t raw = load_u64_unaligned(node.inl.edge6), d = raw & inl_dmask;
                const uint64_t v48 = (d < S) ? ((raw & (inl_vmask ^ inl_dmask)) | uint64_t(pp_get(size_t(d)))) : (raw & inl_vmask);
                cn.w0 = static_cast<uint32_t>(v48);
                cn.w1 = 0x80000000u | hi15 | static_cast<uint32_t>((v48 >> 32) & 0xFFFFu);
              } else {
                cn.w0 = static_cast<uint32_t>(eb_new);
                cn.w1 = hi15 | (flat_has_sep(node) << 15) | (uint32_t(deg) << 11) | (node.full.tot_cs << 7) | (uint32_t(node.full.b1_16) << 4) | (uint32_t(node.full.b2_16) << 1);
              }
              ncn[ci] = cn;
            }
          } else {
            node.edge_begin = static_cast<IdxT>(eb_new);
            if (flat_is_inl(node)) {
              if constexpr (kIsFlat24) {
                const uint64_t raw = load_u64_unaligned(node.inl.edge6), d = raw & inl_dmask;
                if (d < S) store_u48_ptr(node.inl.edge6, (raw & (inl_vmask ^ inl_dmask)) | uint64_t(pp_get(size_t(d))));
              } else if (const IdxT d = EP::dst_of(node.inline_td); size_t(d) < S) node.inline_td = (node.inline_td & ~EP::DST_MASK) | uint64_t(pp_get(size_t(d)));
            }
            nfn[dst_v] = node;
          }
          if (v >= prev_v + 131072u) { madvise_dontneed_inner(flat_nodes.storage, prev_v, v); madvise_dontneed_inner(tier, prev_v, v); prev_v = v; }
        }
        if (hi > prev_v) { madvise_dontneed_inner(flat_nodes.storage, prev_v, hi); madvise_dontneed_inner(tier, prev_v, hi); }
      });
      flat_nodes.swap(new_fn); new_fn.release();
      cold_nodes.swap(new_cn); new_cn.release();
      cold_edge_base.swap(new_ceb); new_ceb.release();
      link_hi.swap(new_hi);
      n_hot = n_hot_new;
    }
    BigVec<uint8_t>().swap(tier);
    for (size_t w = 0; w < root_trans.size(); ++w) if (const IdxT d = root_trans[w]; d > 0 && size_t(d) < S) root_trans.mut(w) = static_cast<IdxT>(pp_get(size_t(d)));
    if (const size_t n = ov.size()) {
      constexpr uint32_t fmask = (1u << kOvShift) - 1u;
      std::vector<std::pair<IdxT, OvValT>> tmp(n);
      for (size_t i = 0; i < n; ++i) {
        const IdxT k = ov.idx[i];
        const size_t nv = pp_get(size_t(k >> kOvShift));
        if (nv >= n_hot_new) throw std::runtime_error("ov node mapped into cold segment");
        tmp[i] = {ov_key(nv, uint32_t(k & fmask)), ov.val[i]};
      }
      std::sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
      IdxT* ip = ov.idx.mut_data();
      OvValT* vp = ov.val.mut_data();
      for (size_t i = 0; i < n; ++i) { ip[i] = tmp[i].first; vp[i] = tmp[i].second; }
    }
    if (rep_at_pos && rep_at_pos->n > 0) {
      const size_t rn = rep_at_pos->n;
      const int rnt = worker_count(rn, n_threads);
      if (rep_at_pos->mode == 2) {
        IdxT* raw = rep_at_pos->raw.data();
        parallel_for(rn, rnt, [&](size_t lo, size_t hi, int) { for (size_t i = lo; i < hi; ++i) raw[i] = static_cast<IdxT>(pp_get(size_t(raw[i]))); });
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
              const uint32_t nv = uint32_t(pp_get(old_v));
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

// ---- [5.11] Parallel Model Construction (build_model) ----
template <typename IdxT> std::unique_ptr<CompactModel<IdxT>> build_model(const Documents& docs, uint32_t vocab_size, int n_threads,
    bool* out_overflow = nullptr, bool lightweight = false, bool need_rep = true) {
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
    CompactModel<IdxT>::set_flat_link(z, LinkT(-1));
    m->flat_nodes.mut(0) = m->flat_nodes.mut(1) = z;
    m->edges.allocate(0, select_edge_mode(vocab_size, 1));
    m->pair2.allocate(0, 8u);
    m->corpus.mode = CompactSeq::pick_mode(vocab_size);
    m->root_cs.assign(vocab_size, 0);
    m->root_occ.assign(vocab_size, 0);
    m->tot_c1 = 0;
    m->recompute_base_probs();
    m->doc_starts.assign(n_docs + 1, 0);
    return m;
  }

  if constexpr (sizeof(IdxT) == 4) {
    if (N > SIZE_MAX - n_docs - 1 || N + n_docs + 1 > kNarrowLengthMax || n_docs + 1 >= kNarrowOccLimit) {
      if (out_overflow) *out_overflow = true;
      return nullptr;
    }
  } else {
    if (N > SIZE_MAX - n_docs - 1 || N + n_docs + 1 >= (1ULL << 40)) {
      if (out_overflow) *out_overflow = true;
      return nullptr;
    }
  }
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

  BigVec<SaElemT<IdxT>> sa;
  BigVec<IdxT> b_off;
  BigVec<uint32_t> lcp32;
  BigVec<uint64_t> lcp64;
  CompactSeq bwt;
  size_t rank_of_last = 0, idx_sa0 = M;
  bool sym_ov = false;
  const size_t sym_occ_lim = (sizeof(IdxT) == 4) ? kNarrowOccLimit : SIZE_MAX;
  auto run_sa_plain = [&](auto tok_tag, int32_t unused_bwt = -1) {
    using TokT = decltype(tok_tag);
    BigVec<TokT> T;
    fill_rev(T, static_cast<TokT>(SEP + 1), [](uint32_t w) { return static_cast<TokT>(w + 1); });
    parallel_sa_lcp_bwt<IdxT, TokT>(T, M, SEP + 1, m->threads, sa, b_off, rank_of_last, lcp32, lcp64, bwt, idx_sa0, 0u, nullptr, unused_bwt, sym_occ_lim, &sym_ov);
  };

  int32_t unused_byte = -1;
  auto run_sa = [&]() {
    if (vocab_size <= 254u) { run_sa_plain(uint8_t(0)); return; }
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
        parallel_sa_lcp_bwt<IdxT, uint8_t>(T8, M, nxt, m->threads, sa, b_off_c, rank_of_last, lcp32, lcp64, bwt, idx_sa0, SEP, dec, unused_byte, sym_occ_lim, &sym_ov);
        if (sym_ov) return;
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
  };

  run_sa();
  if (sym_ov) { if (out_overflow) *out_overflow = true; return nullptr; }
  constexpr uint64_t kMaxStates = (sizeof(IdxT) == 4) ? (1ULL << 30) : (1ULL << 40);
  DocsCorpusView<IdxT> cv;
  const DocsCorpusView<IdxT>* cv_p = &cv;

  std::vector<ChunkRange> st_chunks;
  std::vector<size_t> chunk_base;
  std::vector<GiantBucket> giant_buckets;
  size_t max_depth = SIZE_MAX;
  if (!lcp32.empty()) {
    plan_suffix_chunks<IdxT, uint32_t>(M, b_off, lcp32.data(), vocab_size, m->threads, st_chunks, giant_buckets);
    max_depth = count_suffix_states<IdxT, uint32_t, kMaxStates>(lcp32.data(), st_chunks, giant_buckets, m->threads, chunk_base);
  } else {
    plan_suffix_chunks<IdxT, uint64_t>(M, b_off, lcp64.data(), vocab_size, m->threads, st_chunks, giant_buckets);
    max_depth = count_suffix_states<IdxT, uint64_t, kMaxStates>(lcp64.data(), st_chunks, giant_buckets, m->threads, chunk_base);
  }
  if (max_depth == SIZE_MAX) { if (out_overflow) *out_overflow = true; return nullptr; }
  const size_t S_rep = chunk_base.back();
  const bool perm_rep = need_rep && keep_cached_rep_budget<IdxT>(M, S_rep);
  m->transient_rep = need_rep && !perm_rep && !lightweight && PackedRep<IdxT>::est_bytes(M, S_rep) <= (2048ULL << 20);
  auto* rep_at_pos = (perm_rep || m->transient_rep) ? &m->cached_rep : nullptr;

  auto finish_tree_typed = [&](auto& lcp_lp, auto cstar_tag) -> bool {
    using StateT = typename std::decay_t<decltype(lcp_lp)>::value_type;
    using LenT = uint16_t;
    using OccT = uint16_t;
    using CstarT = decltype(cstar_tag);
    BigVec<StateT> st_link;
    CompactArr<LenT, StateT, IdxT> st_len;
    CompactArr<OccT, StateT, IdxT> st_occ;
    CompactArr<CstarT, StateT, uint32_t> st_cstar;
    if (!fill_suffix_tree<IdxT, StateT, LenT, OccT, CstarT>(
        sa, lcp_lp, st_chunks, chunk_base, giant_buckets, m->threads, st_link, st_len, st_occ, st_cstar,
        rep_at_pos ? &m->cached_has_p2 : nullptr)) return false;
    m->n_states = S_rep;
    BigVec<EdgeHeadT<IdxT>> st_ehd;
    std::vector<size_t> giant_e_off, chunk_e_off, chunk_inl_off;
    EdgeStore<IdxT> inl_edges;
    if (!build_weiner_links<IdxT, StateT, LenT, OccT>(sa, b_off, rank_of_last, bwt, idx_sa0, st_chunks, chunk_base, giant_buckets, st_link, st_len, st_occ, lcp_lp, vocab_size, max_depth, m->threads,
        st_ehd, m->edges, m->pair2, m->root_trans.storage, giant_e_off, chunk_e_off, chunk_inl_off, inl_edges, rep_at_pos)) return false;
    m->root_trans.sync();
    m->n_pair2 = m->pair2.size();
    m->leaf_base = S_rep + m->n_pair2;
    BigVec<SaElemT<IdxT>>().swap(sa);
    BigVec<StateT>().swap(lcp_lp);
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
    auto edge_cs = [&](size_t dst, uint64_t L_v) -> uint64_t {
      if (dst < S_rep) return st_len.get(dst) == L_v + 1 ? st_cstar.get(dst) : 1ULL;
      if (dst < leaf_base) {
        const auto pr = m->pair2.get(dst - S_rep);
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
    constexpr uint64_t kInlFlag = kInlineBit<IdxT>, kInlMask = kInlFlag - 1;
    m->n_inline_states = inl_edges.size();
    m->n_hot = S_rep;
    m->flat_nodes.resize(S_rep + 1);
    if (S_rep > CompactModel<IdxT>::kLinkLoMask) { m->link_hi.resize(S_rep); m->link_hi.mut(0) = 0; }
    FlatNode<IdxT>* fn = m->flat_nodes.mut_data();
    const size_t n_chunks_ft = st_chunks.size();
    const int fnt = worker_count(std::max<size_t>(1, n_chunks_ft), m->threads);
    const size_t fntu = size_t(fnt);
    using OvValT = typename CompactModel<IdxT>::OvValT;
    using OvVec = std::vector<std::pair<IdxT, OvValT>>;
    std::vector<OvVec> t_ov(fntu);
    CompactModel<IdxT>::init_flat_ends(fn, S_rep, m->edges.size(), static_cast<IdxT>(st_occ.get(0)), uint32_t(st_cstar.get(0)), t_ov[0]);
    std::atomic<bool> pack_ov{false};
    if (S_rep > 1) {
      const EdgeHeadT<IdxT>* oehd = st_ehd.data();
      const uint8_t* i6p = inl_edges.e6.data();
      const uint64_t* i8p = inl_edges.e8.data();
      auto fill_one = [&](size_t v, size_t os, size_t oe, bool is_inl, size_t inl_idx, size_t tid) __attribute__((always_inline)) {
        const uint64_t L_v = st_len.get(v);
        const IdxT occ_v = static_cast<IdxT>(st_occ.get(v));
        if constexpr (kIsFlat24) {
          if (occ_v >= kNarrowOccLimit || L_v > kNarrowLengthMax) {
            pack_ov.store(true, std::memory_order_relaxed);
            return;
          }
        }
        FlatNode<IdxT> node{};
        node.edge_begin = static_cast<IdxT>(os);
        CompactModel<IdxT>::set_flat_link(node, LinkT(st_link[v]));
        if constexpr (sizeof(IdxT) == 8) if (!m->link_hi.empty()) m->link_hi.mut(v) = uint8_t((uint64_t(st_link[v]) + 1ULL) >> CompactModel<IdxT>::kLinkLoBits);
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
      for (size_t g = 0; g < giant_buckets.size(); ++g) fill_one(giant_buckets[g].node_id, giant_e_off[g], pos_get(oehd[giant_buckets[g].node_id]), false, 0, 0);
      std::atomic<size_t> nxt_fc{0};
      parallel_for(size_t(fnt), fnt, [&](size_t, size_t, int tid) {
        for (;;) {
          const size_t c = nxt_fc.fetch_add(1, std::memory_order_relaxed);
          if (c >= n_chunks_ft) break;
          const size_t v_lo = chunk_base[c], v_hi = chunk_base[c + 1];
          size_t ec = chunk_e_off[c];
          for (size_t v = v_lo; v < v_hi; ++v) {
            const uint64_t raw = pos_get(oehd[v]);
            if (raw & kInlFlag) fill_one(v, ec, ec, true, size_t(raw & kInlMask), size_t(tid));
            else { const size_t oe = size_t(raw); fill_one(v, ec, oe, false, 0, size_t(tid)); ec = oe; }
          }
          madvise_dontneed_inner(st_occ.lo, v_lo, v_hi);
          madvise_dontneed_inner(st_link, v_lo, v_hi);
          madvise_dontneed_inner(st_ehd, v_lo, v_hi);
          const size_t ilo = chunk_inl_off[c], ihi = chunk_inl_off[c + 1];
          if (m->edges.mode != EdgeMode::Raw8) {
            const size_t ew = edge_byte_width(m->edges.mode);
            if (ihi > ilo && ihi * ew > ilo * ew + 4) madvise_dontneed_inner(inl_edges.e6.storage, ilo * ew + 4, ihi * ew);
          } else madvise_dontneed_inner(inl_edges.e8.storage, ilo, ihi);
        }
      });
      if (pack_ov.load(std::memory_order_relaxed)) return false;
    }
    CompactModel<IdxT>::merge_ov_table(t_ov, m->ov);
    return true;
  };

  auto run_finish = [&](auto cstar_tag) -> bool {
    if constexpr (sizeof(IdxT) == 8) {
      if (!lcp32.empty() && S_rep < size_t(UINT32_MAX)) return finish_tree_typed(lcp32, cstar_tag);
      if (lcp64.empty()) {
        lcp64.resize(M);
        parallel_for(M, m->threads, [&](size_t lo, size_t hi, int) {
          for (size_t i = lo; i < hi; ++i) lcp64[i] = lcp32[i];
        });
        BigVec<uint32_t>().swap(lcp32);
      }
      return finish_tree_typed(lcp64, cstar_tag);
    } else {
      return finish_tree_typed(lcp32, cstar_tag);
    }
  };
  const bool tree_ok = (vocab_size <= 512u) ? run_finish(uint8_t(0)) : run_finish(uint16_t(0));
  if (!tree_ok) { if (out_overflow) *out_overflow = true; return nullptr; }
  if (!lightweight) {
    ag_trim_heap();
    m->repack_hot_nodes(rep_at_pos, m->threads);
    ag_trim_heap();
  }
  cv.clear();
  if (!lightweight) ag_trim_heap();
  m->corpus.fill_docs(docs, M, SEP, m->threads, unused_byte);
  if (!lightweight) ag_trim_heap();
  return m;
}

static inline bool force_64bit_env() {
  const char* s = std::getenv("ANY_GRAM_FORCE_64");
  return s && s[0] != '\0' && std::strcmp(s, "0") != 0;
}

// ============================================================================
// [6] Perturbation Foundations & PerturbTurboEngine (Wavefront, General p->q, 4 Emit -> 3 Settle)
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
  double inv_c[129], log2_c[129];
  Log2Lut128() {
    for (int i = 0; i <= 128; ++i) {
      const double c = 1.0 + double(i) * (1.0 / 128.0);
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
  const uint64_t mant = u & 0x000FFFFFFFFFFFFFULL;
  const uint32_t idx = uint32_t((mant + (1ULL << 44)) >> 45);
  const uint64_t um = (uint64_t(1023) << 52) | mant;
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
  if (std::abs(x) < 0.02) {
    const double t = x / (2.0 + x), t2 = t * t;
    return 2.0 * t * (1.0 + t2 * ((1.0 / 3.0) + t2 * (0.2 + t2 * (1.0 / 7.0))));
  }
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
  double r1_c, r2_c;
  if (R1_1 * R1_1 * R2_2 <= R1_2 * R1_2 * R2_1) {
    r1_c = std::min(1.0, std::max(R12 / R1_2, R2_1 / R1_1));
    r2_c = std::min(1.0, R12 / R1_1);
  } else {
    r1_c = std::min(1.0, R12 / R1_2);
    r2_c = std::min(1.0, std::max(R12 / R1_1, R2_2 / R1_2));
  }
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

template <typename T> [[gnu::always_inline]] inline uint32_t pos_u32(T x) { return x > 0 ? uint32_t(x) : 0u; }
struct BridgeDelta {
  int64_t m1 = 0, m2 = 0, m3 = 0;
  inline bool shared() const { return (m1 | m2 | m3) != 0; }
  inline void add(uint64_t x, int32_t sgn) {
    if (x == 1) m1 += sgn;
    else if (x == 2) m2 += sgn;
    else if (x >= 3) m3 += sgn;
  }
};

struct Prediction { double p = 0.0, backoff = 1.0, b_ref = 1.0; };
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
    return total ? eval_cont_layer(d, c, b[0], b[1], b[2], fast_inv_count(total)) : Affine{};
  }

  inline void append_to(Affine& ch, uint32_t c, const D3& d) const {
    if (!total) return;
    const Affine l = layer(c, d);
    ch.append(l.direct, l.keep);
  }
};

struct BaseWordGradD { double R1 = 0.0, R2 = 0.0; };

struct ContinuationPrior {
  BaseWordGradD mixed{};
  uint64_t pure = 0;

  inline void add(double rho) {
    if (rho >= 1.0 - 1e-12) ++pure;
    else { mixed.R1 += rho; mixed.R2 += rho * rho; }
  }
  inline void merge(const ContinuationPrior& o) {
    pure += o.pure;
    mixed.R1 += o.mixed.R1; mixed.R2 += o.mixed.R2;
  }
  inline double loss_outside(const ContinuationPrior& local, uint32_t V, uint32_t V_eff) const {
    const double u = double(V) / double(V_eff) - 1.0;
    const double r1 = std::max(0.0, mixed.R1 - local.mixed.R1);
    const double r2 = std::max(0.0, mixed.R2 - local.mixed.R2);
    return double(pure - local.pure) * std::log2(double(V_eff) / double(V)) + hessian_log_loss(u * r1, u * u * r2);
  }
};

// For a vector of document counts x, Phi(x) = sum_d x_d ln(sum(x) - x_d + prior).
// Unigram LOO loss in nats is Phi(lengths) minus the sum of Phi over words.
// Histograms supply global shifts; only documents with matches need local corrections.
struct Unigram {
  static constexpr long double kEpsLD = static_cast<long double>(kUnigramEps);
  static constexpr long double kInvLn2LD = 1.442695040888963407359924681001892137L;

  template <typename Real>
  static inline Real ln1p_small(Real x) noexcept {
    return x * (Real(1) + x * (Real(-0.5) + x * (Real(1.0L / 3.0L) +
           x * (Real(-0.25) + x * (Real(0.2) + x * Real(-1.0L / 6.0L))))));
  }

  template <typename Real>
  static inline Real ln_diff(Real a, Real b, Real delta) noexcept {
    if (delta == Real(0)) return Real(0);
    const Real ad = std::abs(delta);
    if (ad <= Real(0.5) * a) {
      const Real x = delta / a;
      return (ad <= Real(1e-3) * a) ? ln1p_small(x) : std::log1p(x);
    }
    return std::log(b) - std::log(a);
  }

  struct HistEntry { uint32_t val, freq; };

  template <typename EvalReal>
  static long double phi_hist_ln(const HistEntry* h, size_t n, uint64_t X_tot, EvalReal alpha, uint64_t scale = 1) {
    long double s = 0.0L;
    for (size_t i = 0; i < n; ++i) {
      const uint64_t sc = scale * uint64_t(h[i].val);
      s += static_cast<long double>(h[i].freq) * static_cast<long double>(sc) *
           static_cast<long double>(std::log(EvalReal(X_tot - sc) + alpha));
    }
    return s;
  }

  template <typename EvalReal>
  static long double shift_hist_ln(const HistEntry* h, size_t n, uint64_t X, EvalReal a0, uint64_t X1, EvalReal a1) {
    const EvalReal dtot = EvalReal(int64_t(X1) - int64_t(X)) + (a1 - a0);
    long double s = 0.0L;
    for (size_t i = 0; i < n; ++i) {
      const uint32_t c = h[i].val;
      s += static_cast<long double>(h[i].freq) * static_cast<long double>(c) *
           static_cast<long double>(ln_diff<EvalReal>(EvalReal(X - c) + a0, EvalReal(X1 - c) + a1, dtot));
    }
    return s;
  }

  struct WordMap {
    bool direct = true;
    std::vector<uint32_t> arr;
    FlatMap<uint32_t, 1024> fb;
    void init(uint32_t V, bool direct_v) { direct = direct_v; if (direct) arr.assign(V, 0u); }
    inline uint32_t get(uint32_t w) const { return direct ? arr[w] : fb.get(w); }
    inline void set(uint32_t w, uint32_t v) { if (direct) arr[w] = v; else fb.set_nz(w, v); }
  };

  struct DocCounter {
    bool direct;
    std::vector<uint32_t> cnt, uniq;
    FlatMap<uint32_t, 1024> fb;
    DocCounter(uint32_t V, bool d) : direct(d), cnt(d ? V : 0u, 0u) { if (d) uniq.reserve(1024); }
    inline void load(const uint32_t* doc, uint32_t L) {
      if (direct) {
        for (uint32_t p = 0; p < L; ++p) { const uint32_t w = doc[p]; if (!cnt[w]) uniq.push_back(w); ++cnt[w]; }
      } else {
        fb.clear();
        for (uint32_t p = 0; p < L; ++p) ++fb.upsert(doc[p]);
      }
    }
    inline uint32_t get(uint32_t w) const { return direct ? cnt[w] : fb.get(w); }
    template <typename Fn> inline void visit_and_clear(Fn&& fn) {
      if (direct) {
        for (uint32_t u : uniq) fn(u, cnt[u]);
        for (uint32_t u : uniq) cnt[u] = 0u;
        uniq.clear();
      } else {
        for (uint32_t slot : fb.used) fn(fb.tab[slot].key, fb.tab[slot].val);
      }
    }
  };

  template <typename IdxT>
  static double gain_no_loo(const CompactModel<IdxT>& m, const Rule& r, uint64_t occurrences) {
    const int64_t extra = int64_t(r.to.len) - int64_t(r.from.len);
    Word v = m.V;
    std::unordered_map<Word, int64_t> change;
    for (Word w : r.from) --change[w];
    for (Word w : r.to) { ++change[w]; v = std::max(v, w + 1u); }
    const long double hits = m.nonoverlapping_count(r, occurrences);
    auto delta = [hits](long double n, int64_t k, double before, double after) {
      const long double next = n + k * hits;
      return next * std::log2(next + after) - n * std::log2(n + before);
    };
    long double g = -delta(m.total_tokens, extra, kUnigramEps * m.V, kUnigramEps * v);
    for (auto [w, k] : change) if (k) g += delta(w < m.V ? uint64_t(m.root_occ[w]) : 0ULL, k, kUnigramEps, kUnigramEps);
    return double(g);
  }

  static long double delta_phi_general_ln(const HistEntry* h, size_t n, uint64_t X,
                                          long double a0, long double a1, int64_t k, uint64_t H,
                                          const std::vector<std::pair<uint32_t, uint32_t>>& hit_x_h,
                                          std::vector<uint32_t>& hit_x) {
    if (!k && a0 == a1) return 0.0L;
    const uint64_t X1 = static_cast<uint64_t>(int64_t(X) + k * int64_t(H));
    if (!k) return shift_hist_ln<long double>(h, n, X, a0, X1, a1);
    if (!X1) return -phi_hist_ln<long double>(h, n, X, a0);
    hit_x.clear();
    hit_x.reserve(hit_x_h.size());
    long double hit_sum = 0.0L;
    for (auto [xd, hd] : hit_x_h) {
      if (xd) hit_x.push_back(xd);
      const uint64_t nxd = static_cast<uint64_t>(int64_t(xd) + k * int64_t(hd));
      if (!xd) {
        if (nxd) hit_sum += static_cast<long double>(nxd) * std::log(static_cast<long double>(X1 - nxd) + a1);
      } else if (!nxd) {
        hit_sum -= static_cast<long double>(xd) * std::log(static_cast<long double>(X - xd) + a0);
      } else {
        const long double a = static_cast<long double>(X - xd) + a0;
        const long double b = static_cast<long double>(X1 - nxd) + a1;
        hit_sum += static_cast<long double>(k * int64_t(hd)) * std::log(b) +
                   static_cast<long double>(xd) * ln_diff<long double>(a, b, static_cast<long double>(k * int64_t(H - hd)) + (a1 - a0));
      }
    }
    std::sort(hit_x.begin(), hit_x.end());
    const long double dtot = static_cast<long double>(k * int64_t(H)) + (a1 - a0);
    long double unhit_sum = 0.0L;
    for (size_t i = 0, p = 0; i < n; ++i) {
      const uint32_t c = h[i].val;
      uint32_t hf = 0;
      while (p < hit_x.size() && hit_x[p] < c) ++p;
      while (p < hit_x.size() && hit_x[p] == c) { ++hf; ++p; }
      if (const uint32_t uf = h[i].freq - hf)
        unhit_sum += static_cast<long double>(uf) * static_cast<long double>(c) *
                     ln_diff<long double>(static_cast<long double>(X - c) + a0, static_cast<long double>(X1 - c) + a1, dtot);
    }
    return unhit_sum + hit_sum;
  }

  template <typename IdxT>
  static void dispatch_loo(const CompactModel<IdxT>& m, const std::vector<const Rule*>& unique,
                           std::vector<double>& out_uniq) {
    const size_t K = unique.size(), nd = (m.doc_starts.size() > 1) ? (m.doc_starts.size() - 1) : 0;
    if (!K || !nd || !m.total_tokens || !m.corpus_len) return;
    const uint32_t V = m.V;
    const uint64_t N = uint64_t(m.total_tokens);
    const bool direct_v = (V <= doc_cache::kDirectVMax);
    const int nt = worker_count(nd, m.threads);

    std::vector<HistEntry> len_hist;
    {
      std::vector<uint32_t> nz;
      nz.reserve(nd);
      for (size_t d = 0; d < nd; ++d) {
        const size_t ds0 = size_t(m.doc_starts[d]), ds1 = size_t(m.doc_starts[d + 1]);
        if (ds1 > ds0 + 1) nz.push_back(uint32_t(ds1 - ds0 - 1));
      }
      std::sort(nz.begin(), nz.end());
      for (size_t i = 0, j = 0; i < nz.size(); i = j) {
        while (j < nz.size() && nz[j] == nz[i]) ++j;
        len_hist.push_back({nz[i], uint32_t(j - i)});
      }
    }

    struct Change { uint32_t w; int64_t k; };
    std::vector<Change> all_ch;
    all_ch.reserve(K * 3);
    std::vector<uint32_t> ch_off(K + 1, 0u), v_after(K, V), single_rules, multi_rules, active_words;
    std::vector<int64_t> extra(K, 0);
    single_rules.reserve(K);
    WordMap wid_map;
    wid_map.init(V, direct_v);
    auto intern_word = [&](uint32_t w) -> uint32_t {
      uint32_t id = wid_map.get(w);
      if (!id) { active_words.push_back(w); id = uint32_t(active_words.size()); wid_map.set(w, id); }
      return id - 1u;
    };

    std::vector<std::pair<uint32_t, int64_t>> tmp_ch;
    for (size_t i = 0; i < K; ++i) {
      ch_off[i] = uint32_t(all_ch.size());
      const Rule& r = *unique[i];
      bool ok = true;
      for (Word w : r.from) if (w >= V || !m.root_occ[w]) { ok = false; break; }
      if (!ok) continue;
      extra[i] = int64_t(r.to.len) - int64_t(r.from.len);
      uint32_t va = V;
      tmp_ch.clear();
      for (Word w : r.from) tmp_ch.push_back({w, -1});
      for (Word w : r.to) { tmp_ch.push_back({w, +1}); va = std::max(va, w + 1u); }
      std::sort(tmp_ch.begin(), tmp_ch.end());
      for (size_t a = 0, b = 0; a < tmp_ch.size(); a = b) {
        int64_t dk = 0;
        while (b < tmp_ch.size() && tmp_ch[b].first == tmp_ch[a].first) dk += tmp_ch[b++].second;
        if (dk) {
          all_ch.push_back({tmp_ch[a].first, dk});
          if (tmp_ch[a].first < V && m.root_occ[tmp_ch[a].first]) intern_word(tmp_ch[a].first);
        }
      }
      v_after[i] = va;
      if (r.from.len == 1) { single_rules.push_back(uint32_t(i)); intern_word(r.from[0]); }
      else multi_rules.push_back(uint32_t(i));
    }
    ch_off[K] = uint32_t(all_ch.size());
    const size_t KS = single_rules.size(), KM = multi_rules.size(), NW = active_words.size();
    if (!KS && !KM) return;

    auto build_csr = [](size_t n_bkt, size_t beg, size_t end, auto&& bkt_of,
                        std::vector<uint32_t>& head, std::vector<uint32_t>& ord) {
      head.assign(n_bkt + 1, 0u);
      ord.resize(end - beg);
      for (size_t i = beg; i < end; ++i) ++head[bkt_of(i) + 1];
      for (size_t b = 0; b < n_bkt; ++b) head[b + 1] += head[b];
      std::vector<uint32_t> fill = head;
      for (size_t i = beg; i < end; ++i) ord[fill[bkt_of(i)]++] = uint32_t(i);
    };

    std::vector<uint32_t> s_head, s_ord;
    build_csr(NW, 0, KS, [&](size_t i) { return wid_map.get(unique[single_rules[i]]->from[0]) - 1u; }, s_head, s_ord);
    for (uint32_t& x : s_ord) x = single_rules[x];
    struct SingleTgt { uint32_t w, k; uint64_t Cw1; };
    struct SingleMeta { uint32_t ex, va, tb, te; uint64_t dN; };
    std::vector<SingleMeta> smeta(KS);
    std::vector<SingleTgt> stgt;
    stgt.reserve(KS * 2);
    for (size_t si = 0; si < KS; ++si) {
      const uint32_t orig = s_ord[si], u = unique[orig]->from[0], tb = uint32_t(stgt.size());
      const uint64_t Cu = uint64_t(m.root_occ[u]);
      for (uint32_t ci = ch_off[orig], ce = ch_off[orig + 1]; ci < ce; ++ci) {
        const auto& ch = all_ch[ci];
        if (ch.w != u && ch.w < V && m.root_occ[ch.w])
          stgt.push_back({ch.w, uint32_t(ch.k), uint64_t(m.root_occ[ch.w]) + uint64_t(ch.k) * Cu});
      }
      smeta[si] = {uint32_t(extra[orig]), v_after[orig], tb, uint32_t(stgt.size()), uint64_t(extra[orig]) * Cu};
    }

    struct MultiDesc { uint32_t orig, trigger_wid; std::vector<std::pair<uint32_t, uint32_t>> req_cnt; };
    std::vector<MultiDesc> mdesc(KM);
    for (size_t mi = 0; mi < KM; ++mi) {
      const uint32_t orig = multi_rules[mi];
      auto& md = mdesc[mi];
      md.orig = orig;
      std::vector<uint32_t> fw(unique[orig]->from.begin(), unique[orig]->from.end());
      std::sort(fw.begin(), fw.end());
      uint32_t best_w = fw[0];
      for (size_t j = 0, e = 0; j < fw.size(); j = e) {
        while (e < fw.size() && fw[e] == fw[j]) ++e;
        md.req_cnt.push_back({fw[j], uint32_t(e - j)});
        if (uint64_t(m.root_occ[fw[j]]) < uint64_t(m.root_occ[best_w])) best_w = fw[j];
      }
      md.trigger_wid = intern_word(best_w);
    }
    const size_t NW_all = active_words.size();
    s_head.resize(NW_all + 1, uint32_t(KS));

    std::vector<size_t> doc_splits(size_t(nt) + 1, nd);
    doc_splits[0] = 0;
    for (int t = 1; t < nt; ++t) {
      const uint64_t target = (uint64_t(m.doc_starts[nd]) * uint64_t(t)) / uint64_t(nt);
      doc_splits[size_t(t)] = size_t(std::lower_bound(m.doc_starts.data(), m.doc_starts.data() + ptrdiff_t(nd), target) - m.doc_starts.data());
    }

    constexpr size_t kMultiBatch = 1024;
    constexpr uint64_t hist_slots = (16ULL << 20) / sizeof(uint32_t);
    const uint64_t worker_words = std::max<uint64_t>(1, uint64_t(NW) * nt);
    const uint32_t small_max = uint32_t(std::clamp<uint64_t>(hist_slots / worker_words, 4, 16));
    struct MultiHitRec { uint32_t doc_len, hits; size_t cw_off; };
    struct ThreadData {
      std::vector<long double> rule_acc;
      std::vector<uint32_t> small_hist, multi_cw_buf;
      std::unordered_map<uint64_t, uint32_t> overflow_map;
      std::vector<std::vector<MultiHitRec>> multi_hits;
    };
    std::vector<ThreadData> tdata(static_cast<size_t>(nt));
    const size_t first_m_end = std::min(KM, kMultiBatch);
    std::vector<uint32_t> m_head, m_ord;
    if (first_m_end > 0) build_csr(NW_all, 0, first_m_end, [&](size_t i) { return mdesc[i].trigger_wid; }, m_head, m_ord);
    for (int t = 0; t < nt; ++t) {
      tdata[size_t(t)].rule_acc.assign(KS, 0.0L);
      tdata[size_t(t)].small_hist.assign(NW * small_max, 0u);
      if (first_m_end > 0) tdata[size_t(t)].multi_hits.resize(first_m_end);
    }

    auto scan_docs = [&](bool primary, size_t mbeg, size_t mend) {
      const bool has_multi = (mend > mbeg);
      parallel_for(size_t(nt), nt, [&](size_t, size_t, int tid) {
        auto& td = tdata[size_t(tid)];
        long double* acc = td.rule_acc.data();
        uint32_t* sh = td.small_hist.data();
        std::vector<uint32_t> doc_buf;
        DocCounter dcnt(V, direct_v);
        auto noop = [](size_t, size_t, bool) {};
        const double epsV = kUnigramEps * double(V);
        for (size_t d = doc_splits[size_t(tid)], d_hi = doc_splits[size_t(tid + 1)]; d < d_hi; ++d) {
          const size_t ds0 = size_t(m.doc_starts[d]), ds1 = size_t(m.doc_starts[d + 1]);
          if (ds1 <= ds0 + 1) continue;
          const uint32_t L = uint32_t(ds1 - ds0 - 1);
          const uint32_t* doc = m.doc_view(ds0 + 1, ds1, doc_buf);
          dcnt.load(doc, L);
          const double A0 = double(N - L) + epsV, ln_A0 = (primary && KS) ? std::log(A0) : 0.0, inv_A0 = 1.0 / A0;
          dcnt.visit_and_clear([&](uint32_t u, uint32_t h) {
            const uint32_t wid1 = wid_map.get(u);
            if (!wid1) return;
            const uint32_t wid = wid1 - 1u;
            if (primary && wid < NW) {
              if (h <= small_max) ++sh[size_t(wid) * small_max + (h - 1u)];
              else ++td.overflow_map[(uint64_t(wid) << 32) | uint64_t(h)];
              for (uint32_t si = s_head[wid], se = s_head[wid + 1]; si < se; ++si) {
                const auto& sm = smeta[si];
                long double delta_i = 0.0L;
                if (sm.ex) {
                  const uint64_t dh = uint64_t(sm.ex) * uint64_t(h), N1 = N + sm.dN;
                  const double epsVa = (sm.va == V) ? epsV : (kUnigramEps * double(sm.va));
                  const double A = double(N1 - L) + epsVa, B = double(N1 - (uint64_t(L) + dh)) + epsVa;
                  const double dB = double(sm.dN - dh) + (epsVa - epsV);
                  const double ln_B = (dB <= 1e-3 * A0) ? (ln_A0 + ln1p_small(dB * inv_A0)) : std::log(B);
                  delta_i += static_cast<long double>(dh) * static_cast<long double>(ln_B) +
                             static_cast<long double>(L) * static_cast<long double>(ln_diff<double>(A, B, -double(dh)));
                }
                for (uint32_t ti = sm.tb; ti < sm.te; ++ti) {
                  const auto& tg = stgt[ti];
                  const uint32_t cw = dcnt.get(tg.w);
                  if (!cw) continue;
                  const uint64_t kh = uint64_t(tg.k) * uint64_t(h);
                  const double rem_new = double(tg.Cw1 - (uint64_t(cw) + kh)) + kUnigramEps;
                  const double rem_cw = double(tg.Cw1 - cw) + kUnigramEps;
                  delta_i -= (cw == kh)
                    ? 2.0L * cw * static_cast<long double>(ln_diff<double>(rem_cw, rem_new, -double(cw)))
                    : (static_cast<long double>(cw) * static_cast<long double>(ln_diff<double>(rem_cw, rem_new, -double(kh))) +
                       static_cast<long double>(kh) * static_cast<long double>(ln_diff<double>(double(tg.Cw1 - kh) + kUnigramEps, rem_new, -double(cw))));
                }
                acc[si] += delta_i;
              }
            }
            if (has_multi) for (uint32_t mp = m_head[wid], me = m_head[wid + 1]; mp < me; ++mp) {
              const uint32_t mi = m_ord[mp], bi = uint32_t(mi - mbeg);
              const auto& md = mdesc[mi];
              const Rule& r = *unique[md.orig];
              if (L < r.from.len) continue;
              bool ok = true;
              for (auto [rw, rc] : md.req_cnt) if (dcnt.get(rw) < rc) { ok = false; break; }
              if (!ok) continue;
              if (const size_t mh = r.scan_slice(doc, L, noop)) {
                const size_t cw_off = td.multi_cw_buf.size();
                for (uint32_t ci = ch_off[md.orig], ce = ch_off[md.orig + 1]; ci < ce; ++ci)
                  if (all_ch[ci].w < V && m.root_occ[all_ch[ci].w]) td.multi_cw_buf.push_back(dcnt.get(all_ch[ci].w));
                td.multi_hits[bi].push_back({L, uint32_t(mh), cw_off});
              }
            }
          });
        }
      });
    };
    scan_docs(true, 0, first_m_end);

    std::vector<std::pair<uint64_t, uint32_t>> all_ov;
    for (int t = 0; t < nt; ++t) {
      all_ov.insert(all_ov.end(), tdata[size_t(t)].overflow_map.begin(), tdata[size_t(t)].overflow_map.end());
      tdata[size_t(t)].overflow_map.clear();
    }
    std::sort(all_ov.begin(), all_ov.end());

    std::vector<std::vector<HistEntry>> word_hist(NW);
    for (size_t p = 0, q = 0; p < all_ov.size(); p = q) {
      uint32_t f = 0;
      while (q < all_ov.size() && all_ov[q].first == all_ov[p].first) f += all_ov[q++].second;
      word_hist[size_t(all_ov[p].first >> 32)].push_back({uint32_t(all_ov[p].first), f});
    }
    std::vector<long double> base_phi_ln(NW, 0.0L);
    parallel_for(NW, nt, [&](size_t lo, size_t hi, int) {
      std::vector<HistEntry> tmp;
      for (size_t w = lo; w < hi; ++w) {
        tmp.clear();
        for (uint32_t c = 1; c <= small_max; ++c) {
          uint32_t f = 0;
          for (int t = 0; t < nt; ++t) f += tdata[size_t(t)].small_hist[w * small_max + (c - 1u)];
          if (f) tmp.push_back({c, f});
        }
        auto& wh = word_hist[w];
        tmp.insert(tmp.end(), wh.begin(), wh.end());
        wh.swap(tmp);
        base_phi_ln[w] = phi_hist_ln<double>(wh.data(), wh.size(), uint64_t(m.root_occ[active_words[w]]), kUnigramEps);
      }
    });

    if (KS > 0) {
      std::vector<long double> rule_acc(KS, 0.0L);
      for (int t = 0; t < nt; ++t) for (size_t si = 0; si < KS; ++si) rule_acc[si] += tdata[size_t(t)].rule_acc[si];

      std::vector<std::pair<int64_t, uint32_t>> uniq_den;
      uniq_den.reserve(KS);
      for (uint32_t si = 0; si < KS; ++si) {
        const uint32_t orig = s_ord[si];
        const int64_t dN = extra[orig] * int64_t(m.root_occ[unique[orig]->from[0]]);
        if (dN || v_after[orig] != V) uniq_den.push_back({dN, v_after[orig]});
      }
      std::sort(uniq_den.begin(), uniq_den.end());
      uniq_den.erase(std::unique(uniq_den.begin(), uniq_den.end()), uniq_den.end());
      std::vector<long double> den_t1_ln(uniq_den.size(), 0.0L);
      parallel_for(uniq_den.size(), nt, [&](size_t lo, size_t hi, int) {
        for (size_t i = lo; i < hi; ++i)
          den_t1_ln[i] = shift_hist_ln<double>(len_hist.data(), len_hist.size(), N, kUnigramEps * double(V),
                                               static_cast<uint64_t>(int64_t(N) + uniq_den[i].first),
                                               kUnigramEps * double(uniq_den[i].second));
      });

      parallel_for(KS, nt, [&](size_t lo, size_t hi, int) {
        for (size_t si = lo; si < hi; ++si) {
          const uint32_t orig = s_ord[si], u = unique[orig]->from[0], wu = wid_map.get(u) - 1u;
          const uint64_t Cu = uint64_t(m.root_occ[u]);
          const int64_t dN = extra[orig] * int64_t(Cu);
          const auto& hu = word_hist[wu];
          long double delta_ln = rule_acc[si];
          if (dN || v_after[orig] != V) {
            const auto it = std::lower_bound(uniq_den.begin(), uniq_den.end(), std::make_pair(dN, v_after[orig]));
            delta_ln += den_t1_ln[size_t(it - uniq_den.begin())];
          }
          for (uint32_t ci = ch_off[orig], ce = ch_off[orig + 1]; ci < ce; ++ci) {
            const auto& ch = all_ch[ci];
            if (ch.w == u) {
              delta_ln += base_phi_ln[wu];
              if (ch.k > 0) delta_ln -= phi_hist_ln<double>(hu.data(), hu.size(), uint64_t(1 + ch.k) * Cu, kUnigramEps, uint64_t(1 + ch.k));
            } else if (ch.w >= V || !m.root_occ[ch.w]) {
              delta_ln -= phi_hist_ln<double>(hu.data(), hu.size(), uint64_t(ch.k) * Cu, kUnigramEps, uint64_t(ch.k));
            } else {
              const uint32_t ww = wid_map.get(ch.w) - 1u;
              const uint64_t Cw = uint64_t(m.root_occ[ch.w]), Cw1 = Cw + uint64_t(ch.k) * Cu;
              delta_ln -= shift_hist_ln<double>(word_hist[ww].data(), word_hist[ww].size(), Cw, kUnigramEps, Cw1, kUnigramEps) +
                          phi_hist_ln<double>(hu.data(), hu.size(), Cw1, kUnigramEps, uint64_t(ch.k));
            }
          }
          out_uniq[orig + 1] = double(-delta_ln * kInvLn2LD);
        }
      });
    }

    auto finalize_multi_batch = [&](size_t mbeg, size_t mend) {
      parallel_for(mend - mbeg, nt, [&](size_t lo, size_t hi, int) {
        std::vector<std::pair<uint32_t, uint32_t>> hit_x_h;
        std::vector<uint32_t> hit_x;
        const long double epsV = kEpsLD * static_cast<long double>(V);
        for (size_t bi = lo; bi < hi; ++bi) {
          const uint32_t orig = mdesc[mbeg + bi].orig;
          uint64_t H = 0;
          hit_x_h.clear();
          for (int t = 0; t < nt; ++t)
            for (const auto& rec : tdata[size_t(t)].multi_hits[bi]) { H += rec.hits; hit_x_h.push_back({rec.doc_len, rec.hits}); }
          if (!H) continue;
          const long double d_den = delta_phi_general_ln(len_hist.data(), len_hist.size(), N, epsV,
                                                         kEpsLD * static_cast<long double>(v_after[orig]),
                                                         extra[orig], H, hit_x_h, hit_x);
          long double d_num = 0.0L;
          size_t tp = 0;
          for (uint32_t ci = ch_off[orig], ce = ch_off[orig + 1]; ci < ce; ++ci) {
            const auto& ch = all_ch[ci];
            if (ch.w >= V || !m.root_occ[ch.w]) {
              for (auto& pr : hit_x_h) pr.first = 0u;
              d_num += delta_phi_general_ln(nullptr, 0, 0, kEpsLD, kEpsLD, ch.k, H, hit_x_h, hit_x);
            } else {
              const size_t pos = tp++;
              const uint32_t ww = wid_map.get(ch.w) - 1u;
              const uint64_t Cw = uint64_t(m.root_occ[ch.w]);
              if (int64_t(Cw) + ch.k * int64_t(H) == 0) { d_num -= base_phi_ln[ww]; continue; }
              size_t k_i = 0;
              for (int t = 0; t < nt; ++t) {
                const auto& cw = tdata[size_t(t)].multi_cw_buf;
                for (const auto& rec : tdata[size_t(t)].multi_hits[bi]) hit_x_h[k_i++].first = cw[rec.cw_off + pos];
              }
              d_num += delta_phi_general_ln(word_hist[ww].data(), word_hist[ww].size(), Cw, kEpsLD, kEpsLD,
                                            ch.k, H, hit_x_h, hit_x);
            }
          }
          out_uniq[orig + 1] = double((d_num - d_den) * kInvLn2LD);
        }
      });
    };

    if (first_m_end > 0) finalize_multi_batch(0, first_m_end);
    for (size_t mbeg = first_m_end; mbeg < KM; mbeg += kMultiBatch) {
      const size_t mend = std::min(KM, mbeg + kMultiBatch);
      build_csr(NW_all, mbeg, mend, [&](size_t i) { return mdesc[i].trigger_wid; }, m_head, m_ord);
      for (int t = 0; t < nt; ++t) {
        tdata[size_t(t)].multi_hits.assign(mend - mbeg, {});
        tdata[size_t(t)].multi_cw_buf.clear();
      }
      scan_docs(false, mbeg, mend);
      finalize_multi_batch(mbeg, mend);
    }
  }
};

struct BaseZeroAcc {
  uint32_t doc = kNone32, cnt = 0, lo_cnt = 0;
  double alpha_sum = 0.0, lo_alpha_sum = 0.0;
  template <bool SplitLo>
  static inline void record(std::vector<BaseZeroAcc>& vec, std::vector<TTASLock>& locks, uint32_t w, uint32_t d, double alpha) {
    auto& lk = locks[w & 2047u];
    lk.lock();
    auto& bz = vec[w];
    bz.doc = (bz.doc == kNone32 || bz.doc == d) ? d : kShared32;
    if constexpr (SplitLo) {
      if (alpha >= 1.0) { bz.cnt += 1u; bz.alpha_sum += alpha; }
      else { bz.lo_cnt += 1u; bz.lo_alpha_sum += alpha; }
    } else {
      bz.cnt += 1u;
      bz.alpha_sum += alpha;
    }
    lk.unlock();
  }
};

struct RowGradF {
  float R1_a = 0.0f, R1_g = 0.0f, R2_a = 0.0f, R2_g = 0.0f, R11_ag = 0.0f, G1_T = 0.0f, G1_g = 0.0f;
  // Gradients are finite; this NaN bit pattern redirects hot slots to a double table.
  static constexpr uint32_t kHiTag = 0x7FC00001u;
  inline bool is_hi() const { uint32_t u; std::memcpy(&u, &R1_a, 4); return u == kHiTag; }
  inline uint32_t hi_idx() const { uint32_t u; std::memcpy(&u, &R1_g, 4); return u; }
  inline void set_hi(uint32_t idx) { std::memcpy(&R1_a, &kHiTag, 4); std::memcpy(&R1_g, &idx, 4); }
  inline void add(const RowGradF& o) {
    R1_a += o.R1_a; R1_g += o.R1_g; R2_a += o.R2_a; R2_g += o.R2_g;
    R11_ag += o.R11_ag; G1_T += o.G1_T; G1_g += o.G1_g;
  }
};
static_assert(sizeof(RowGradF) == 28);

struct RowGradD {
  double R1_a = 0.0, R1_g = 0.0, R2_a = 0.0, R2_g = 0.0, R11_ag = 0.0, G1_T = 0.0, G1_g = 0.0;
  inline void add(const RowGradD& o) {
    R1_a += o.R1_a; R1_g += o.R1_g; R2_a += o.R2_a; R2_g += o.R2_g;
    R11_ag += o.R11_ag; G1_T += o.G1_T; G1_g += o.G1_g;
  }
  inline RowGradF to_lo() const {
    return {float(R1_a >= 0.0 ? R1_a : 0.0), float(R1_g), float(R2_a), float(R2_g), float(R11_ag), float(G1_T), float(G1_g)};
  }
  static inline RowGradD from_lo(const RowGradF& f) {
    return {double(f.R1_a), double(f.R1_g), double(f.R2_a), double(f.R2_g), double(f.R11_ag), double(f.G1_T), double(f.G1_g)};
  }
};

struct EdgeSlot12 {
  uint32_t raw_a = 0;
  float val_b = 0.0f;
  uint32_t raw_r2 = 0;
  static constexpr uint32_t kZeroBit = 0x80000000u, kCntMask = 0x7FFFFFFFu, kHiTag = 0x7FC00001u;
  inline bool is_hi() const { return raw_a == kHiTag; }
  inline uint32_t hi_idx() const { return raw_r2; }
  inline void set_hi(uint32_t idx) { raw_a = kHiTag; val_b = 0.0f; raw_r2 = idx; }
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

struct EdgeSlotD {
  double r1_a_v = 0.0, val_b_v = 0.0, r2_a_v = 0.0;
  uint32_t z_cnt = 0, z_doc = 0;
  uint8_t state = 0;
  inline bool empty() const { return state == 0u; }
  inline bool is_zero() const { return state == 2u; }
  inline double r1_a() const { return state == 1u ? r1_a_v : 0.0; }
  inline double r2_a() const { return state == 1u ? r2_a_v : 0.0; }
  inline double r1_alpha() const { return state == 1u ? val_b_v : 0.0; }
  inline uint32_t zero_cnt() const { return state == 2u ? z_cnt : 0u; }
  inline uint32_t zero_doc() const { return state == 2u ? z_doc : kShared32; }
  inline double zero_alpha_sum() const { return state == 2u ? val_b_v : 0.0; }
  static inline EdgeSlotD make_shared(double ra, double r2a, double ralpha) {
    EdgeSlotD s{};
    if (!(ra >= 0.0)) ra = 0.0;
    s.r1_a_v = ra; s.val_b_v = ralpha; s.r2_a_v = r2a;
    s.state = (ra == 0.0 && ralpha == 0.0) ? 0u : 1u;
    return s;
  }
  static inline EdgeSlotD make_zero(uint32_t doc, uint32_t cnt, double alpha) {
    EdgeSlotD s{};
    s.val_b_v = alpha; s.z_cnt = std::min(cnt, EdgeSlot12::kCntMask); s.z_doc = doc; s.state = 2u;
    return s;
  }
  inline void add(const EdgeSlotD& o) {
    if (o.state == 0u) return;
    if (state == 0u) { *this = o; return; }
    if (state == 1u && o.state == 1u) { r1_a_v += o.r1_a_v; val_b_v += o.val_b_v; r2_a_v += o.r2_a_v; }
    else if (state == 2u && o.state == 2u) {
      z_cnt = uint32_t(std::min<uint64_t>(EdgeSlot12::kCntMask, uint64_t(z_cnt) + uint64_t(o.z_cnt)));
      val_b_v += o.val_b_v;
      z_doc = (z_doc == o.z_doc) ? z_doc : kShared32;
    } else if (state == 2u) { *this = o; }
  }
  inline EdgeSlot12 to_lo() const {
    if (state == 0u) return EdgeSlot12{};
    constexpr double kFMax = double(std::numeric_limits<float>::max());
    const float vb = float(val_b_v < kFMax ? val_b_v : kFMax);
    if (state == 2u) return EdgeSlot12::make_zero(z_doc, z_cnt, vb);
    return EdgeSlot12::make_shared(float(r1_a_v < kFMax ? r1_a_v : kFMax), float(r2_a_v < kFMax ? r2_a_v : kFMax), vb);
  }
  static inline EdgeSlotD from_lo(const EdgeSlot12& s) {
    if (s.empty()) return EdgeSlotD{};
    if (s.is_zero()) return make_zero(s.zero_doc(), s.zero_cnt(), double(s.zero_alpha_sum()));
    return make_shared(double(s.r1_a()), double(s.r2_a()), double(s.r1_alpha()));
  }
};

template <typename LoT, typename HiT> struct TaggedSink {
  LoT* lo;
  HiT* hi;
  inline void prefetch(size_t k) const { __builtin_prefetch(lo + k, 1, 0); }
  inline void add(size_t k, const HiT& v) const {
    if (__builtin_expect(lo[k].is_hi(), 0)) hi[lo[k].hi_idx()].add(v);
    else lo[k].add(v.to_lo());
  }
};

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
  template <typename SinkT, typename RankFn> void drain_sink(SinkT& sink, std::vector<TTASLock>& locks, RankFn&& map_idx) {
    const uint32_t n = ev_cnt;
    if (!n) return;
    constexpr uint32_t PF = 12u;
    if constexpr (UseDualRank)
      for_prefetched<PF>(n, [&](uint32_t i) __attribute__((always_inline)) { map_idx.prefetch(ev_buf[i].key); },
                            [&](uint32_t i) __attribute__((always_inline)) { ev_buf[i].key = map_idx(ev_buf[i].key); });
    const size_t lmask = locks.size() - 1;
    TTASLock* lp = locks.data();
    for_prefetched<PF>(n,
      [&](uint32_t i) __attribute__((always_inline)) { const size_t k = size_t(ev_buf[i].key); sink.prefetch(k); __builtin_prefetch(lp + (k & lmask), 1, 0); },
      [&](uint32_t i) __attribute__((always_inline)) { const size_t k = size_t(ev_buf[i].key); auto& lk = lp[k & lmask]; lk.lock(); sink.add(k, ev_buf[i].val); lk.unlock(); });
    ev_cnt = 0;
  }

  template <typename SinkT, typename RankFn> inline void add_sink(KeyT key, const ValT& v, SinkT& s, std::vector<TTASLock>& l, RankFn&& map_idx) {
    auto& e = tab[flat_hash32(key) >> kShift];
    if (e.key == key) { e.val.add(v); return; }
    if (e.key != kEmpty) { ev_buf[ev_cnt++] = e; if (ev_cnt == Batch) drain_sink(s, l, map_idx); }
    e = {key, v};
  }

  template <typename SinkT, typename RankFn> void flush_sink(SinkT& s, std::vector<TTASLock>& l, RankFn&& map_idx) {
    for (auto& e : tab) if (e.key != kEmpty) {
      ev_buf[ev_cnt++] = e;
      e.key = kEmpty;
      if (ev_cnt == Batch) drain_sink(s, l, map_idx);
    }
    drain_sink(s, l, map_idx);
  }

  struct BufSink {
    ValT* gp;
    inline void prefetch(size_t k) const { __builtin_prefetch(gp + k, 1, 0); }
    inline void add(size_t k, const ValT& v) const { gp[k].add(v); }
  };

  struct IdMap {
    inline KeyT operator()(KeyT k) const { return k; } inline void prefetch(KeyT) const {}
  };

  struct DualMap {
    const DualRankBits& rb;
    inline KeyT operator()(KeyT k) const { return static_cast<KeyT>(rb.rank_n3(size_t(k))); }
    inline void prefetch(KeyT k) const { rb.prefetch(size_t(k)); }
  };

  inline void add(KeyT key, const ValT& v, ZeroBuf<ValT>& g, std::vector<TTASLock>& l) { BufSink s{g.data()}; add_sink(key, v, s, l, IdMap{}); }
  void flush(ZeroBuf<ValT>& g, std::vector<TTASLock>& l) { BufSink s{g.data()}; flush_sink(s, l, IdMap{}); }
  template <typename SinkT> inline void add(KeyT key, const ValT& v, SinkT& s, std::vector<TTASLock>& l) { add_sink(key, v, s, l, IdMap{}); }
  template <typename SinkT> void flush(SinkT& s, std::vector<TTASLock>& l) { flush_sink(s, l, IdMap{}); }
  template <typename SinkT> inline void add(KeyT key, const ValT& v, const DualRankBits& rb, SinkT& s, std::vector<TTASLock>& l) { add_sink(key, v, s, l, DualMap{rb}); }
  template <typename SinkT> void flush(const DualRankBits& rb, SinkT& s, std::vector<TTASLock>& l) { flush_sink(s, l, DualMap{rb}); }
};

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
    if (size_t(d) >= m.n_hot) {
      const auto cn = m.cold_nodes[size_t(d) - m.n_hot];
      return (CompactModel<IdxT>::cold_len(cn) << 16) | CompactModel<IdxT>::cold_cstar(cn);
    }
    const uint32_t ln = m.context_len(size_t(d)), cs = m.node_cstar(size_t(d));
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

// ---- [6.2] Shared Perturbation State ----
template <typename IdxT> struct PerturbTurboBase {
  using CM = CompactModel<IdxT>;

  using LinkT = std::make_signed_t<IdxT>;

  using Cursor = typename CM::Cursor;

  using Hit = typename CM::Hit;

  using FoldTotals = typename CM::FoldTotals;

  static constexpr uint32_t kDeleteHorizon = 6;

  static constexpr size_t kBlockShift = 8;

  static constexpr size_t kLocks = 8192;

  static constexpr uint32_t kMaxB = 32;

  static constexpr uint32_t kMaxRightDepth = 16;

  static inline double bref_unif(uint32_t lo, uint32_t hi) {
    return gated::pow2_neg(hi - lo + 1u);
  }

  static inline double bref_cont(uint32_t b0, uint32_t b1, uint32_t b2, double invT) {
    return std::min(1.0, 0.5 * (double(b0) + 2.0 * double(b1) + 3.0 * double(b2)) * invT);
  }

  const CM& m;

  const gated::Cfg& em_cfg_;

  const size_t n_states, n_hot, E_out;

  const uint8_t edge_stride;

  const uint8_t* const e6_ptr;

  const uint64_t* const e8_ptr;

  const FlatNode<IdxT>* const fn_ptr;

  const typename CM::ColdT* const cn_ptr;

  uint64_t active_vocab_cnt = 0;

  explicit PerturbTurboBase(const CM& model)
      : m(model), em_cfg_(model.cfg_), n_states(model.n_states), n_hot(model.n_hot), E_out(model.edges.size()),
        edge_stride(edge_byte_width(model.edges.mode)), e6_ptr(model.edges.mode != EdgeMode::Raw8 ? model.edges.e6.data() : nullptr),
        e8_ptr(model.edges.mode == EdgeMode::Raw8 ? model.edges.e8.data() : nullptr),
        fn_ptr(model.flat_nodes.data()), cn_ptr(model.cold_nodes.data()) {
    uint64_t av = 0;
    for (uint32_t w = 0; w < m.V; ++w) av += (m.root_trans[w] != 0);
    active_vocab_cnt = av;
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
    else if (size_t(d) < m.leaf_base) m.prefetch_p2(d);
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
          if (size_t(v) >= n_hot) {
            const size_t ci = size_t(v) - n_hot;
            const auto cn = cn_ptr[ci];
            if (CM::cold_is_inl(cn)) {
              dst_tmp[mi] = m.cold_inline_tok(cn) == tok ? m.cold_inline_dst(cn) : IdxT(0);
              resolved[mi] = 1u;
              return;
            }
            const uint64_t eb = m.cold_edge_lo(ci, cn), ee = eb + CM::cold_edge_cnt(cn);
            if (eb >= ee) { resolved[mi] = 1u; return; }
            resolved[mi] = 0u; eb_arr[mi] = eb; ee_arr[mi] = ee;
            return;
          }
          const auto& fv = fn_ptr[size_t(v)];
          if (CM::flat_is_inl(fv)) {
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
      const CM& m, size_t idx, uint32_t expect_len = 0u, uint32_t* out_len = nullptr, IdxT* out_occ = nullptr) {
    const auto* fn = m.flat_nodes.data();
    const auto& fv = fn[idx];
    const uint32_t inl = CM::flat_is_inl(fv);
    const uint32_t deg = inl ? 1u : (uint32_t(fn[idx + 1].edge_begin - fv.edge_begin) - CM::flat_has_sep(fv));
    if (out_occ) *out_occ = m.hot_occ(idx);
    const uint32_t vlen = __builtin_expect(fv.len16 != 0xFFFFu, 1) ? uint32_t(fv.len16) : CM::sat_u32(uint64_t(m.ov_get(idx, CM::kOvLen)));
    if (out_len) *out_len = vlen;
    if (!deg) return {};
    if (expect_len && vlen != expect_len) return {Row{deg, {deg, 0u, 0u}}, deg};
    const uint32_t tot = uint32_t(m.hot_tot_cs(idx));
    uint32_t b1, b2;
    if (inl) { b1 = uint32_t(tot == 2u); b2 = uint32_t(tot >= 3u); }
    else {
      b1 = __builtin_expect(fv.full.b1_16 != 0xFFFFu, 1) ? uint32_t(fv.full.b1_16) : uint32_t(m.ov_get(idx, CM::kOvB1));
      b2 = __builtin_expect(fv.full.b2_16 != 0xFFFFu, 1) ? uint32_t(fv.full.b2_16) : uint32_t(m.ov_get(idx, CM::kOvB2));
    }
    return {Row{tot, {tot && deg >= b1 + b2 ? deg - b1 - b2 : 0u, b1, b2}}, deg};
  }

  [[gnu::always_inline]] static inline ContInfo flat_cont_n3(
      const CM& m, IdxT v, uint32_t expect_len = 0u, uint32_t* out_len = nullptr, IdxT* out_occ = nullptr) {
    const size_t idx = size_t(v);
    if (idx >= m.n_hot) {
      const auto cn = m.cold_nodes[idx - m.n_hot];
      if (out_occ) *out_occ = static_cast<IdxT>(CM::cold_occ(cn));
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
      const uint32_t tot = CM::cold_tot_cs(cn), b1 = CM::cold_b1(cn), b2 = CM::cold_b2(cn);
      return {Row{tot, {tot && deg >= b1 + b2 ? deg - b1 - b2 : 0u, b1, b2}}, deg};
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
    std::vector<typename CM::BatchDocSpan> spans(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) spans[size_t(b)] = {bufs[b].doc.data(), uint32_t(bufs[b].end - bufs[b].beg), bufs[b].beg};
    std::vector<IdxT> brep, bpar;
    std::vector<uint32_t> bl2;
    std::vector<size_t> boff;
    m.template compute_batch_rep_t<true>(spans.data(), size_t(B), brep, boff, &bpar, &bl2);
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
    m.template build_fast_excl_t<TrackLists>(m.cached_rep, m.cached_has_p2, wb.doc.data(), uint32_t(wb.end - wb.beg),
      wb.beg, wb.end, ex, noop_r1, wb.u_raw.data(), wb.p2_par.data(), wb.p2_l2.data());
  }

  template <bool TrackLists = true> void build_perturb_excl_from_rep(const PackedRep<IdxT>& rep_at_pos, const P2BitSet& has_p2,
      const uint32_t* doc, uint32_t Le, size_t e_beg, size_t e_end, ExclTable& ex) const {
    m.template build_fast_excl_t<TrackLists>(rep_at_pos, has_p2, doc, Le, e_beg, e_end, ex,
      [&](uint32_t u_len, uint32_t i, const uint32_t* d, IdxT v_min, uint32_t w) {
        return (u_len == 1u && i > 0 && d[i - 1] < m.V && v_min == m.root_trans[d[i - 1]]) ? m.ea_trans_r1(d[i - 1], v_min, w) : m.trans_flat(v_min, w);
      });
  }

  template <bool LOO> struct FastStats : CM::template Statistics<LOO> {
    using BaseSt = typename CM::template Statistics<LOO>;
    using BaseSt::m;
    using BaseSt::ex;
    using BaseSt::totals;
    using BaseSt::live_leaf;
    const size_t n_states;
    const uint64_t active_vocab_full;
    FastStats(const CM& m_, const ExclTable* ex_, size_t ns, uint64_t av)
        : BaseSt{m_, ex_}, n_states(ns), active_vocab_full(av) {}
    [[gnu::always_inline]] inline const ExclNode* find_excl(IdxT v) const { return BaseSt::correction(v); }
    inline uint64_t active_vocab() const {
      return active_vocab_full > (LOO ? ex->lost_vocab : 0) ? active_vocab_full - (LOO ? ex->lost_vocab : 0) : 0;
    }
    inline uint32_t root_continuations(uint32_t w) const {
      if constexpr (!LOO) return m.root_cs[w];
      const uint32_t v = ex->lost_c1 ? ex->get_uni_cs_loo(w) : 0;
      return v ? v - 1u : m.root_cs[w];
    }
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
      return (p0 <= kk || p1 <= kk || m.corpus_at(p0 - kk - 1) == m.corpus_at(p1 - kk - 1)) ? IdxT(1) : IdxT(2);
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
    inline bool alive_ref(const StateRef& r, const ExclNode** out = nullptr) const { return live_ref(r, out).valid(); }
    inline StateRef next_ref(const StateRef& r, uint32_t w, const ExclNode** nd = nullptr, FastTransCache<IdxT>* ftc = nullptr) const {
      if (nd) *nd = nullptr;
      if (r.kind == StateRef::Empty) return {};
      if (r.kind == StateRef::Node3) {
        uint32_t lc = 0u;
        return live_dst(ftc ? ftc->lookup(m, r.a, w, lc, false) : m.trans_flat(r.a, w), nd);
      }
      auto step = [&](size_t p) __attribute__((always_inline)) { return p < m.corpus_len && m.corpus_at(p) == w && live_leaf(p); };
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
        return resolve_raw_edge(ftc->lookup(m, v.a, w, lc, need_count), depth, need_count, lc);
      }
      const ExclNode* nd = nullptr;
      const StateRef dst = next_ref(v, w, &nd);
      return {dst, dst && need_count ? uint32_t(cstar_ref(LinkT(depth), dst, nd)) : 0u};
    }
    inline StateRef walk_ref(StateRef r, const uint32_t* seq, uint32_t n, FastTransCache<IdxT>* ftc = nullptr) const {
      for (uint32_t i = 0; i < n && r; ++i) r = next_ref(r, seq[i], nullptr, ftc);
      return r;
    }
    inline IdxT cstar_ref(LinkT k, const StateRef& r, const ExclNode* nd = nullptr) const {
      if (r.kind == StateRef::Empty) return IdxT(0);
      if (r.kind == StateRef::Node3) {
        if constexpr (LOO) if (nd) return LinkT(nd->len) != k + 1 ? IdxT(1) : (nd->cstar_full > nd->d_cstar ? IdxT(nd->cstar_full - nd->d_cstar) : IdxT(0));
        return m.flat_len(size_t(r.a)) != k + 1 ? IdxT(1) : IdxT(m.node_cstar(size_t(r.a)));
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

  inline Row full_row_meta(IdxT v, uint32_t* out_len = nullptr, IdxT* out_occ = nullptr) const {
    return flat_cont_n3(m, v, 0u, out_len, out_occ).row;
  }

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
      if (m.node_is_inline(idx)) {
        const uint32_t tok = m.node_inline_tok(idx);
        if (tok < m.V) fn(tok, CM::kInlineSlotFlag | uint64_t(r.a), ref_of(m.node_inline_dst(idx)));
        return;
      }
      uint64_t eb = 0, ee = 0;
      m.node_non_sep_range(idx, eb, ee);
      m.for_flat_edges(eb, ee, [&](uint64_t e, uint32_t tok, IdxT dst) {
        if (tok < m.V) fn(tok, e, ref_of(dst));
      });
      return;
    }
    if (r.kind == StateRef::Pair2) {
      size_t pa = size_t(r.a) + 1, pb = size_t(r.b) + 1;
      uint32_t ya = pa < m.corpus_len ? m.corpus_at(pa) : m.V;
      uint32_t yb = pb < m.corpus_len ? m.corpus_at(pb) : m.V;
      if (ya > yb) { std::swap(ya, yb); std::swap(pa, pb); }
      if (ya >= m.V) return;
      if (ya == yb) fn(ya, UINT64_MAX, StateRef::make_p2(pa, pb));
      else {
        fn(ya, UINT64_MAX, StateRef::make_leaf(pa));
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
    const PerturbTurboBase* eng = nullptr;
    uint64_t cur = 0, hi = 0;
    StateRef node{};
    bool is_sorted_arr = false;
    SortedCursor() = default;
    SortedCursor(const PerturbTurboBase& e, const StateRef& r, uint64_t max_len = UINT64_MAX) : eng(&e), node(r) {
      if (r.kind == StateRef::Node3 && !e.m.node_is_inline(size_t(r.a))) {
        uint64_t eb = 0, ee = 0;
        e.m.node_non_sep_range(size_t(r.a), eb, ee);
        if (ee > eb && (ee - eb) <= max_len) { cur = eb; hi = ee; is_sorted_arr = true; }
      }
    }
    template <bool IsPk> [[gnu::always_inline]] inline StateRef advance_t(uint32_t tok, uint64_t* out_es = nullptr) {
      const uint8_t mi = uint8_t(eng->m.edges.mode);
      const size_t stride = kEdgeLayout[mi].width;
      const int lsh = kEdgeLayout[mi].lsh, s_key = kEdgeLayout[mi].s_key;
      const uint64_t dmask = kEdgeLayout[mi].dmask;
      auto tok_at = [&](uint64_t idx) __attribute__((always_inline)) -> uint32_t {
        if constexpr (IsPk) return uint32_t((load_u64_unaligned(eng->e6_ptr + stride * idx) << lsh) >> s_key);
        else return EdgePack<IdxT>::tok_of(eng->e8_ptr[idx]);
      };
      auto ret_hit = [&]() __attribute__((always_inline)) -> StateRef {
        if (out_es) *out_es = cur;
        const IdxT d = IsPk ? static_cast<IdxT>(load_u64_unaligned(eng->e6_ptr + stride * cur) & dmask)
                            : EdgePack<IdxT>::dst_of(eng->e8_ptr[cur]);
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
      return __builtin_expect(eng->e6_ptr != nullptr, 1) ? advance_t<true>(tok, out_es) : advance_t<false>(tok, out_es);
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
      return r.kind == StateRef::Node3 ? m.deg_non_sep(r.a) : (r.kind == StateRef::Pair2 ? 2u : 1u);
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
    auto run = [&](auto pk_tag) {
      constexpr bool is_pk = decltype(pk_tag)::value;
      const uint8_t mi = uint8_t(m.edges.mode);
      const size_t stride = kEdgeLayout[mi].width;
      const int lsh = kEdgeLayout[mi].lsh, s_key = kEdgeLayout[mi].s_key;
      const uint64_t dmask = kEdgeLayout[mi].dmask;
      auto read_ed = [&](uint64_t idx, uint32_t& tok, IdxT& dst) {
        if constexpr (is_pk) {
          const uint64_t r = load_u64_unaligned(e6_ptr + stride * idx);
          tok = uint32_t((r << lsh) >> s_key);
          dst = static_cast<IdxT>(r & dmask);
        } else {
          const uint64_t r = e8_ptr[idx];
          tok = EdgePack<IdxT>::tok_of(r);
          dst = EdgePack<IdxT>::dst_of(r);
        }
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
    if (__builtin_expect(e6_ptr != nullptr, 1)) run(std::true_type{});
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
    std::vector<double> em_int1_bref;
    std::vector<uint64_t> rw_bloom;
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
    bool index_sources(const CM& m, const std::vector<const Rule*>& rules) {
      head.assign(m.V, 0);
      next.assign(size + 1, 0);
      root.assign(size, 0);
      w_in_B.assign(size, 0);
      bool any = false;
      for (size_t c = 0; c < size; ++c) {
        const Rule& r = *rules[c];
        if (r.from.len != 1 || r.to.len < 2 || r.to.len > 256) continue;
        const uint32_t w = words[c];
        if (w >= m.V) continue;
        bool all_in_v = true;
        const uint32_t* seq = sequence(c);
        for (uint32_t j = 0; j < length(c); ++j) if (seq[j] >= m.V) { all_in_v = false; break; }
        if (!all_in_v) continue;
        root[c] = m.root_trans[w];
        if (!root[c]) continue;
        next[c + 1] = head[w];
        head[w] = uint32_t(c + 1);
        for (uint32_t j = 0; j < length(c); ++j) if (seq[j] == w) { w_in_B[c] = 1; break; }
        any = true;
      }
      return any;
    }
  };

  static inline uint32_t rem_cstar(uint32_t c_old, uint64_t o_old, uint64_t o_lost, uint32_t c_lost_max) {
    if (!c_old || !o_lost) return c_old;
    if (o_lost >= o_old) return 0u;
    if (c_old == 1u) return 1u;
    const uint64_t o_rem = o_old - o_lost;
    const uint32_t lo = (c_old > c_lost_max) ? (c_old - c_lost_max) : 1u;
    const uint32_t hi = uint32_t(std::min<uint64_t>(uint64_t(c_old), o_rem));
    if (lo >= hi) return hi;
    const double p_lost = double(o_lost) / double(o_old);
    const double m_avg = double(o_old) / double(c_old);
    const double surv = 1.0 - std::pow(p_lost, m_avg);
    const uint32_t est = uint32_t(std::llround(double(c_old) * surv));
    return std::clamp(est, lo, hi);
  }

  static inline double continuation_base_v(uint32_t count, uint64_t total, uint32_t V_eff) {
    return total ? (1.0 - kUnigramEps) * (double(count) / double(total)) + kUnigramEps / double(V_eff) : 1.0 / double(V_eff);
  }

  static inline double empirical_base_v(double count, double total, uint32_t V_eff) {
    return (count + kUnigramEps) / (total + kUnigramEps * double(V_eff));
  }

  static constexpr uint32_t kGenAdjacent = UINT32_MAX, kGenBoundary = UINT32_MAX - 1u;
  struct GenLeftHit {
    uint32_t gid;
    std::array<uint32_t, 4> context;
    uint64_t occ;
  };

  struct GenWordFreq { uint32_t word; int16_t net; uint16_t n_src; };
  struct GenDstFreq { int16_t net; uint16_t prev; };
  struct GenRuleMeta {
    const uint32_t *src = nullptr, *dst = nullptr;
    GenWordFreq* freq = nullptr;
    GenDstFreq* dst_freq = nullptr;
    uint32_t cid = 0, V_eff = 0, cstar_src = 0;
    uint16_t p = 0, q = 0, shared_tail = 0, n_freq = 0;
    uint8_t can_ov = 0, has_new_id = 0, s0_eq_b0 = 0, sp_eq_bq = 0, s0_once = 0;
    StateRef S_src{}, dst_full{};
    StateRef dst_suf[kMaxB]{};
    uint64_t occ_raw = 0, H_nonov = 0;
    double ov_ratio = 1.0;
    int64_t dT_est = 0;

    void build_freq(uint32_t V) {
      std::pair<uint32_t, int> order[512];
      for (int i = 0; i < p; ++i) order[i] = {src[i], -1};
      for (int j = 0; j < q; ++j) order[p + j] = {dst[j], j};
      std::sort(order, order + p + q);
      for (int i = 0; i < p + q;) {
        const uint32_t w = order[i].first;
        const int start = i;
        while (i < p + q && order[i].first == w && order[i].second < 0) ++i;
        const int n_src = i - start, first_dst = i;
        while (i < p + q && order[i].first == w) ++i;
        const int16_t net = int16_t(i - first_dst - n_src);
        if (w == src[0]) s0_once = (n_src == 1);
        if (w < V) freq[n_freq++] = {w, net, uint16_t(n_src)};
        for (int k = first_dst; k < i; ++k) dst_freq[order[k].second] = {net, uint16_t(k - first_dst)};
      }
    }

    GenWordFreq freq_of(uint32_t w) const {
      const auto* it = std::lower_bound(freq, freq + n_freq, w, [](GenWordFreq f, uint32_t x) { return f.word < x; });
      return it != freq + n_freq && it->word == w ? *it : GenWordFreq{};
    }
  };

  struct GenIndex {
    struct PairSlot {
      uint64_t key = UINT64_MAX;
      uint32_t head = 0u;
    };
    std::vector<uint8_t> is_gen;
    std::vector<uint32_t> cid_to_gid, gid_to_cid;
    std::vector<GenRuleMeta> meta;
    std::vector<GenWordFreq> freq;
    std::vector<GenDstFreq> dst_freq;
    uint32_t n_gen = 0, n_gen1 = 0, n_gen2 = 0;
    bool expands_vocab = false;
    std::vector<uint32_t> head1, next1;
    std::vector<uint64_t> s0_bits;
    std::vector<PairSlot> pair_tab;
    uint64_t pair_mask = 0ULL;
    std::vector<uint32_t> next2;

    static inline uint64_t pair_key(uint32_t s0, uint32_t s1) { return (uint64_t(s0) << 32) | uint64_t(s1); }
    static inline uint64_t pair_hash(uint64_t k) {
      k ^= k >> 30;
      k *= 0xbf58476d1ce4e5b9ULL;
      k ^= k >> 27;
      k *= 0x94d049bb133111ebULL;
      return k ^ (k >> 31);
    }
    inline uint32_t find_pair(uint32_t s0, uint32_t s1) const {
      if (!pair_mask) return 0u;
      const uint64_t k = pair_key(s0, s1);
      size_t idx = size_t(pair_hash(k) & pair_mask);
      while (pair_tab[idx].key != UINT64_MAX) {
        if (pair_tab[idx].key == k) return pair_tab[idx].head;
        idx = (idx + 1u) & size_t(pair_mask);
      }
      return 0u;
    }

    bool index_rules(const PerturbTurboBase& eng, const std::vector<const Rule*>& rules, const CandidateIndex& splits, int nt) {
      const CM& m = eng.m;
      const size_t nc = rules.size();
      is_gen.assign(nc, 0u);
      cid_to_gid.assign(nc, UINT32_MAX);
      gid_to_cid.clear();
      meta.clear();
      n_gen = n_gen1 = n_gen2 = 0u;
      expands_vocab = false;
      size_t n_freq = 0, n_dst = 0;
      for (size_t c = 0; c < nc; ++c) {
        if (splits.root[c]) continue;
        const Rule& r = *rules[c];
        if (!r.from.len || !r.to.len || r.from.len > 256 || r.to.len > 256) continue;
        bool src_ok = true;
        for (size_t j = 0; j < r.from.len; ++j) if (r.from[j] >= m.V) { src_ok = false; break; }
        if (!src_ok) continue;
        const uint32_t gid = n_gen++;
        is_gen[c] = 1u;
        cid_to_gid[c] = gid;
        gid_to_cid.push_back(uint32_t(c));
        GenRuleMeta gm{};
        gm.src = r.from.ptr;
        gm.dst = r.to.ptr;
        gm.cid = uint32_t(c);
        gm.p = uint16_t(r.from.len);
        gm.q = uint16_t(r.to.len);
        gm.can_ov = uint8_t(r.can_overlap());
        uint32_t max_dst = 0u;
        for (uint32_t j = 0; j < gm.q; ++j) {
          if (gm.dst[j] >= m.V) gm.has_new_id = 1u;
          if (gm.dst[j] > max_dst) max_dst = gm.dst[j];
        }
        gm.V_eff = std::max(m.V, max_dst + 1u);
        expands_vocab |= gm.has_new_id != 0u;
        gm.s0_eq_b0 = uint8_t(gm.src[0] == gm.dst[0]);
        gm.sp_eq_bq = uint8_t(gm.src[gm.p - 1u] == gm.dst[gm.q - 1u]);
        n_freq += gm.p + gm.q;
        n_dst += gm.q;
        meta.push_back(gm);
      }
      if (!n_gen) return false;
      freq.resize(n_freq);
      dst_freq.resize(n_dst);
      size_t off = 0, dst_off = 0;
      for (auto& gm : meta) {
        gm.freq = freq.data() + off;
        gm.dst_freq = dst_freq.data() + dst_off;
        off += gm.p + gm.q;
        dst_off += gm.q;
      }
      const FastStats<false> full{m, nullptr, eng.n_states, eng.active_vocab_cnt};
      parallel_for(size_t(n_gen), worker_count(size_t(n_gen), nt), [&](size_t lo, size_t hi, int) {
        for (size_t g = lo; g < hi; ++g) {
          auto& gm = meta[g];
          gm.S_src = eng.walk_full(StateRef{IdxT(0), IdxT(0), StateRef::Node3}, gm.src, gm.p);
          if (!gm.S_src) continue;
          gm.build_freq(m.V);
          gm.occ_raw = uint64_t(eng.occ_ref(gm.S_src));
          gm.cstar_src = uint32_t(full.cstar_ref(LinkT(gm.p - 1u), gm.S_src, nullptr));
          if (gm.can_ov && gm.occ_raw > 1ULL) {
            gm.H_nonov = m.nonoverlapping_count(*rules[gm.cid], gm.occ_raw);
            gm.ov_ratio = double(gm.H_nonov) / double(gm.occ_raw);
          } else {
            gm.H_nonov = gm.occ_raw;
            gm.ov_ratio = 1.0;
          }
          while (gm.shared_tail < std::min(gm.p, gm.q) &&
                 gm.src[gm.p - 1u - gm.shared_tail] == gm.dst[gm.q - 1u - gm.shared_tail]) ++gm.shared_tail;
          const StateRef root{IdxT(0), IdxT(0), StateRef::Node3};
          const uint32_t slim = std::min<uint32_t>(gm.q - 1u, kMaxB);
          for (uint32_t s = 1; s <= slim && gm.dst[gm.q - s] < m.V; ++s) {
            gm.dst_suf[s - 1u] = eng.walk_full(root, gm.dst + (gm.q - s), s);
            if (!gm.dst_suf[s - 1u]) break;
          }
          if (!gm.has_new_id) gm.dst_full = eng.walk_full(root, gm.dst, gm.q);
          // Initial dT estimate for local base denominator (refined exactly in finalize_gains)
          int64_t dT = 0;
          if (!gm.s0_eq_b0) {
            const uint64_t o_s0 = uint64_t(eng.occ_ref(eng.root_ref_of(gm.src[0])));
            const uint32_t cs_s0 = m.root_cs[gm.src[0]];
            const uint32_t cs_rem = rem_cstar(cs_s0, o_s0, gm.H_nonov, gm.cstar_src);
            dT -= int64_t(cs_s0 - cs_rem);
            if (gm.dst[0] >= m.V) dT += int64_t(gm.cstar_src);
            else dT += int64_t(gm.cstar_src) - int64_t(est_cap(gm.cstar_src, m.root_cs[gm.dst[0]], eng.active_vocab_cnt));
          }
          for (uint32_t j = 0; j + 1u < gm.p; ++j) {
            const StateRef uv = full.next_ref(eng.root_ref_of(gm.src[j]), gm.src[j + 1u]);
            if (uv && uint64_t(eng.occ_ref(uv)) <= gm.H_nonov) --dT;
          }
          for (uint32_t j = 0; j + 1u < gm.q; ++j) {
            if (gm.dst[j] >= m.V || gm.dst[j + 1u] >= m.V || !full.next_ref(eng.root_ref_of(gm.dst[j]), gm.dst[j + 1u])) ++dT;
          }
          if (!gm.sp_eq_bq) {
            const uint32_t sp = gm.src[gm.p - 1u], bq = gm.dst[gm.q - 1u];
            const StateRef r_sp = eng.root_ref_of(sp);
            const StateRef r_bq = (bq < m.V) ? eng.root_ref_of(bq) : StateRef{};
            eng.for_followers_full_slot(gm.S_src, [&](uint32_t y, uint64_t, const StateRef& dst_sy) {
              const uint64_t osy = uint64_t(eng.occ_ref(dst_sy));
              const StateRef dvy = full.next_ref(r_sp, y);
              if (dvy && uint64_t(eng.occ_ref(dvy)) <= osy) --dT;
              if (bq >= m.V || !(r_bq && full.next_ref(r_bq, y))) ++dT;
            });
          }
          gm.dT_est = dT;
        }
      });
      head1.clear();
      next1.assign(size_t(n_gen) + 1u, 0u);
      next2.assign(size_t(n_gen) + 1u, 0u);
      for (uint32_t g = 0; g < n_gen; ++g) {
        if (!meta[g].S_src) continue;
        if (meta[g].p == 1u) ++n_gen1;
        else ++n_gen2;
      }
      if (n_gen1) {
        head1.assign(m.V, 0u);
        for (uint32_t g = 0; g < n_gen; ++g) {
          if (!meta[g].S_src || meta[g].p != 1u) continue;
          const uint32_t w = meta[g].src[0];
          next1[g + 1u] = head1[w];
          head1[w] = g + 1u;
        }
      }
      if (n_gen2) {
        s0_bits.assign((size_t(m.V) + 63u) >> 6, 0ULL);
        size_t cap = 64;
        while (cap < size_t(n_gen2) * 2u + 16u) cap <<= 1;
        pair_tab.assign(cap, PairSlot{});
        pair_mask = uint64_t(cap - 1u);
        for (uint32_t g = 0; g < n_gen; ++g) {
          if (!meta[g].S_src || meta[g].p < 2u) continue;
          const uint32_t s0 = meta[g].src[0], s1 = meta[g].src[1];
          s0_bits[s0 >> 6] |= 1ULL << (s0 & 63u);
          const uint64_t k = pair_key(s0, s1);
          size_t idx = size_t(pair_hash(k) & pair_mask);
          while (pair_tab[idx].key != UINT64_MAX && pair_tab[idx].key != k) idx = (idx + 1u) & size_t(pair_mask);
          if (pair_tab[idx].key == UINT64_MAX) pair_tab[idx].key = k;
          next2[g + 1u] = pair_tab[idx].head;
          pair_tab[idx].head = g + 1u;
        }
      }
      return (n_gen1 + n_gen2) > 0u;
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
    BridgeBank() = default;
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
    auto resolve_nb = [&]() -> const ExclNode* {
      return has_vi_b ? (known_vi_b != UINT32_MAX ? &stats.ex->nodes[known_vi_b] : nullptr) : stats.find_excl(b);
    };
    auto resolve_na = [&]() -> const ExclNode* { return has_na ? known_na : stats.find_excl(a); };
    if (!t && memo.first) {
      if constexpr (!LOO) {
        return memo.first[m_dep - 1];
      } else {
        auto& te = memo.t0_cache[uint32_t(((uint64_t(a) * 2654435761ULL) ^ (uint64_t(b) * 2246822519ULL) ^ m_dep) >> 16) & 1023u];
        const uint32_t d32 = uint32_t(memo.doc);
        if (te.doc == d32 && te.base == a && te.source == b && te.depth == m_dep) return te.folded;
        const BridgeDelta res = fold_bridge_loo(stats, a, b, m_dep, memo.first[m_dep - 1], resolve_na(), resolve_nb(), tok_a, tok_b, b_bloom);
        te = {a, b, m_dep, d32, res};
        return res;
      }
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
      slot.cost = std::min(m.deg_non_sep(a), m.deg_non_sep(b));
      slot.base = a; slot.source = b; slot.depth = m_dep; slot.doc = SIZE_MAX;
      auto compute = [&] { return bridge_intersection(FastStats<false>{m, nullptr, n_states, active_vocab_cnt}, ar, br, m_dep); };
      slot.global = (memo.bank && slot.cost >= 8) ? memo.bank->get(hash, a, b, m_dep, compute) : compute();
    }
    if constexpr (!LOO) {
      return slot.global;
    } else {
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
        if (fb.kind == StateRef::Node3 && m.context_len(size_t(fb.a)) == k && source.kind == StateRef::Node3) {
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
    splits.em_int1_bref.assign(n_cands, 1.0);
    const uint64_t av_full = active_vocab_cnt;
    parallel_for(n_cands, n_threads, [&](size_t lo, size_t hi, int) {
      auto make_int_aff = [&](IdxT node, uint32_t dep, const StateRef& dst, uint32_t inc, uint32_t ex_ov, bool w_in_b, bool& needs_av,
                              double* out_bref = nullptr) -> Affine {
        Row r = full.node_cont_n3(node, dep, nullptr).row;
        const uint32_t cnt = dst ? uint32_t(full.cstar_ref(LinkT(dep), dst, nullptr)) : 0u;
        const uint32_t ov = (!w_in_b && inc) ? std::min({cnt, inc, ex_ov}) : (needs_av = (cnt && inc), est_cap(cnt, inc, av_full));
        const uint32_t merged = uint32_t(int64_t(cnt) + int64_t(inc) - int64_t(ov));
        r.merge_replace(cnt, 0u, merged);
        if (out_bref) *out_bref = r.total ? bref_cont(r.b[0], r.b[1], r.b[2], fast_inv_count(r.total)) : 1.0;
        return r.total ? r.layer(merged, m.discounts.at(dep + 1u, Discounts::rbin(r.total))) : Affine{};
      };
      for (size_t c = lo; c < hi; ++c) {
        CandHot ch{};
        const IdxT rw = splits.root[c];
        if (!rw) { splits.hot[c] = ch; continue; }
        const uint32_t w = splits.words[c], off = splits.offsets[c], len_b = splits.length(c);
        const uint32_t* seq = splits.sequence(c);
        ch.w = w; ch.a0 = seq[0]; ch.a1 = seq[1]; ch.a_last = seq[len_b - 1u];
        ch.len_b = uint16_t(len_b); ch.rw_cs = m.root_cs[w];
        ch.r_a0 = m.root_trans[ch.a0]; ch.r_last = m.root_trans[ch.a_last];
        const StateRef pair01_v = splits.pair_dst[off + 1u];
        ch.pair01_a = pair01_v.a; ch.pair01_b = pair01_v.b; ch.pair01_kind = uint8_t(pair01_v.kind);
        ch.rcs_a0 = m.root_cs[ch.a0]; ch.rcs_a1 = m.root_cs[ch.a1];
        const BridgeDelta f0 = splits.first[off];
        ch.f0_m1 = int32_t(f0.m1); ch.f0_m2 = int32_t(f0.m2); ch.f0_m3 = int32_t(f0.m3);
        ch.exact_ov_a0 = splits.exact_ov_a0[c]; ch.exact_ov_a0a1 = splits.exact_ov_a0a1[c]; ch.exact_dT_total = splits.exact_dT_total[c];
        uint8_t fl = (splits.w_in_B[c] ? CandHot::kWInB : 0) | (splits.t0_merge[c].valid ? CandHot::kT0MergeValid : 0) |
                     (!splits.ov_off.empty() && splits.ov_off[c] < splits.ov_off[c + 1] ? CandHot::kHasOv : 0);
        const bool w_in_b = (fl & CandHot::kWInB) != 0;
        if (ch.a_last != ch.a0 && ch.r_a0 && size_t(ch.r_a0) < n_states && (!pair01_v || pair01_v.kind == StateRef::Node3)) {
          bool nav = false;
          ch.int1_aff = make_int_aff(ch.r_a0, 1u, pair01_v, ch.rw_cs, ch.exact_ov_a0a1, w_in_b, nav, &splits.em_int1_bref[c]);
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
              Row r{}; r.add(ch.rw_cs);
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
        if (size_t(rw) < n_states && !m.node_is_inline(size_t(rw)) && m.deg_non_sep(rw) <= 24u) {
          uint64_t bm = 0ULL;
          m.for_non_sep_edges(rw, [&](uint32_t y, IdxT) { bm |= (1ULL << ((y * 2654435761u) >> 26)); });
          splits.rw_bloom[c] = bm;
        }
        splits.hot[c] = ch;
      }
    });
  }

  static constexpr uint32_t kCacheHorizon = 8u;

  // ---- [6.5] BatchStepKernel, Left-Split Wavefront & Right-Bridge Scoring ----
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
    const PerturbTurboBase& eng;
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
            const bool is_cold = size_t(v) >= eng.n_hot;
            const ContInfo ci = na ? stats.node_cont_n3(v, qr.depth, na)
                                   : (is_cold ? flat_cont_n3(eng.m, v, qr.depth) : flat_cont_n3_hot(eng.m, size_t(v), qr.depth));
            if constexpr (CompactNz) on_cont(q, ci, flg[i]);
            else ci_a[i] = ci;
            const bool is_i = is_cold ? (CM::cold_is_inl(eng.cn_ptr[size_t(v) - eng.n_hot]) != 0u)
                                      : (CM::flat_is_inl(eng.fn_ptr[size_t(v)]) != 0u);
            if constexpr (SkipInline) {
              if (!ci.row.total) return;
              if (ci.degree == 1u && is_i) { flg[i] = 2u; return; }
            }
            if (!qr.need) return;
            if (is_i) {
              raw_d[i] = eng.m.node_inline_tok(size_t(v)) == qr.tok ? eng.m.node_inline_dst(size_t(v)) : IdxT(0);
              return;
            }
            uint64_t eb, ee;
            if (is_cold) {
              const size_t cidx = size_t(v) - eng.n_hot;
              const auto cn = eng.cn_ptr[cidx];
              eb = eng.m.cold_edge_lo(cidx, cn);
              ee = eb + CM::cold_edge_cnt(cn);
            } else {
              eb = uint64_t(eng.fn_ptr[size_t(v)].edge_begin);
              ee = uint64_t(eng.fn_ptr[size_t(v) + 1].edge_begin);
            }
            if (eb >= ee) return;
            if (is_cold || ee - eb < CM::EdgeAccel::kBktMinDeg) {
              dir_i[n_dir] = i; dir_eb[n_dir] = eb; dir_ee[n_dir] = ee; dir_tok[n_dir++] = qr.tok;
            } else {
              tr_i[n_tr] = i; tr_v[n_tr] = v; tr_tok[n_tr] = qr.tok; tr_nlc[n_tr++] = 1u;
            }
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
      if (dr.kind == StateRef::Node3) return (m.flat_len(size_t(dr.a)) == LinkT(hk + 1u)) ? m.node_cstar(size_t(dr.a)) : 1u;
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
      uint32_t piece, bool pair_alive, bool hop_hit, FastTransCache<IdxT>* ftc, double* out_bref = nullptr) const {
    const uint32_t stop = floor_v + j_idx;
    uint32_t end = hi + j_idx;
    StateRef v = (dst.kind == StateRef::Node3) ? StateRef::make_node3(m.clamp_len_flat(dst.a, end)) : dst;
    while (end > stop) {
      const IdxT below_id = (v.kind == StateRef::Node3) ? static_cast<IdxT>(m.node_link(size_t(v.a))) : IdxT(0);
      const uint32_t lo = below_id ? std::max(m.context_len(size_t(below_id)), stop) : stop;
      const bool hit = pair_alive && v && stats.next_ref(v, piece, nullptr, ftc).valid();
      const uint32_t d_eff = (v ? stats.node_cont(v, end).degree : 0u) + uint32_t(hop_hit && !hit);
      if (d_eff) {
        chain.append_interval(m.discounts.product(lo + 1u, end, Discounts::rbin(d_eff)), d_eff, hit || hop_hit);
        if (out_bref) *out_bref *= bref_unif(lo + 1u, end);
      }
      end = lo;
      v = StateRef::make_node3(below_id);
    }
  }

  struct LeftSplitJob {
    uint32_t cid, dci, prev_w, w_rcs, a0, a1, a2, w, cs_off, ct_l, ct_l2, pos;
    size_t ct_leaf_pos;
    double pred_p, pred_backoff, orig_base, bits;
    uint16_t cn;
    uint8_t alive, ct_in_leaf;
  };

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
    double* out_bref = nullptr;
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
          const uint32_t da = m.deg_non_sep(bnd.a), db = m.deg_non_sep(ba.wc_ref.a);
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
    if (ba.out_bref) *ba.out_bref = r.total ? bref_cont(r.b[0], r.b[1], r.b[2], fast_inv_count(r.total)) : 1.0;
    return r.total ? r.layer(cs0 + uint32_t(ba.wz_alive), m.discounts.at(ba.m_dep + 1u, Discounts::rbin(r.total))) : Affine{};
  }

  template <bool LOO> Affine del_bridge_layer(
      const FastStats<LOO>& stats, const Cursor& bc, const StateRef& wc_ref, uint32_t m_dep, uint32_t t, uint32_t z, uint32_t wdeg, bool wz_alive,
      BridgeMemo& memo, Cursor* advance_bc = nullptr, uint32_t rw_vi = UINT32_MAX, bool has_rw_vi = false, bool force_edge_zero = false,
      uint32_t tok_a = UINT32_MAX, uint32_t tok_b = UINT32_MAX, uint32_t known_vi_a = UINT32_MAX,
      bool has_vi_a = false, uint64_t b_bloom = UINT64_MAX, const ContInfo* known_ci_a = nullptr, FastTransCache<IdxT>* ftc = nullptr,
      double* out_bref = nullptr) const {
    auto empty_bridge = [&]() -> Affine {
      if (advance_bc) *advance_bc = Cursor{};
      if (out_bref) *out_bref = wdeg ? 0.5 : 1.0;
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
      if (out_bref) *out_bref = r.total ? bref_cont(r.b[0], r.b[1], r.b[2], fast_inv_count(r.total)) : 1.0;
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
        } else if (ya == yb) {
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
      if (out_bref) *out_bref = r.total ? bref_cont(r.b[0], r.b[1], r.b[2], fast_inv_count(r.total)) : 1.0;
      return r.total ? r.layer(ed.count + uint32_t(wz_alive), m.discounts.at(m_dep + 1u, Discounts::rbin(r.total))) : Affine{};
    }
    const ExclNode* na = (!LOO) ? nullptr : (has_vi_a ? (known_vi_a != UINT32_MAX ? &stats.ex->nodes[known_vi_a] : nullptr) : stats.find_excl(bnd.a));
    const ContInfo ci = (!na && known_ci_a) ? *known_ci_a : stats.node_cont_n3(bnd.a, m_dep, na);
    if (ci.row.total && ci.degree == 1u && m.node_is_inline(size_t(bnd.a))) {
      const uint32_t y_only = m.node_inline_tok(size_t(bnd.a));
      const IdxT dst_only = m.node_inline_dst(size_t(bnd.a));
      const uint32_t x_only = (size_t(dst_only) >= m.leaf_base && m.leaf_pos_of(dst_only) == size_t(m_dep)) ? 0u : ci.row.total;
      const StateRef adv_dst = (!force_edge_zero && y_only == z) ? stats.live_dst(dst_only) : StateRef{};
      return finish_single(ci.row, y_only, x_only, adv_dst ? x_only : 0u, adv_dst);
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
      {wc_ref, m_dep, t, z, wdeg, wz_alive, memo, rw_vi, has_rw_vi, tok_a, tok_b, b_bloom, ftc, out_bref});
  }

  // ---- [6.6] LooCtx, Candidate Preparation & Worker Reduction ----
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

  template <typename EntryT, typename HashFn, typename EmptyFn, typename MatchFn, typename ValFn, typename RetT, RetT kMissVal>
  struct ShardedStaticMap {
    static constexpr size_t kShards = 16;
    using Entry = EntryT;
    struct Shard {
      BigVec<Entry> tab;
      size_t mask = 0;
      void build(const std::vector<Entry>& it) {
        if (it.empty()) { mask = 0; tab.clear(); return; }
        size_t cap = 32;
        while (cap < it.size() * 5 / 2 + 8) cap <<= 1;
        mask = cap - 1;
        tab.assign(cap, Entry{});
        for (const auto& e : it) {
          size_t s = size_t(HashFn{}(e)) & mask;
          while (!EmptyFn{}(tab[s])) s = (s + 1) & mask;
          tab[s] = e;
        }
      }
      template <typename... Args> [[gnu::always_inline]] inline RetT find_h(uint64_t h, Args&&... args) const {
        if (!mask) return kMissVal;
        for (size_t s = size_t(h) & mask; ; s = (s + 1) & mask) {
          if (EmptyFn{}(tab[s])) return kMissVal;
          if (MatchFn{}(tab[s], args...)) return ValFn{}(tab[s]);
        }
      }
    } shards[kShards];
  };

  struct SparseEdgeEntry { IdxT v; uint32_t tok; uint64_t val; };
  struct SparseEdgeMap {
    static constexpr size_t kShards = 16;
    static constexpr unsigned kKindShift = 62u;
    static constexpr uint64_t kSlotMask = (1ULL << kKindShift) - 1ULL;
    static constexpr uint64_t kMiss = UINT64_MAX;
    using Entry = SparseEdgeEntry;
    static inline uint64_t hash_vt(IdxT v, uint32_t tok) {
      return mix64((uint64_t(v) * 0x9e3779b97f4a7c15ULL) ^ (uint64_t(tok) * 0xbf58476d1ce4e5b9ULL));
    }
    struct H { inline uint64_t operator()(const Entry& e) const { return hash_vt(e.v, e.tok); } };
    struct E { inline bool operator()(const Entry& e) const { return !e.v; } };
    struct M { inline bool operator()(const Entry& e, IdxT v, uint32_t t) const { return e.v == v && e.tok == t; } };
    struct V { inline uint64_t operator()(const Entry& e) const { return e.val; } };
    ShardedStaticMap<Entry, H, E, M, V, uint64_t, kMiss> map;
    auto& shard(size_t sh) { return map.shards[sh]; }
    [[gnu::always_inline]] inline uint64_t find(IdxT v, uint32_t tok) const {
      return map.shards[size_t(v) & (kShards - 1)].find_h(hash_vt(v, tok), v, tok);
    }
  };

  struct LHItem {
    uint32_t w;
    IdxT v;
    uint64_t esw;
    uint32_t esa0;
  };

  struct CandAuxF {
    double loc_R1_Z = 0.0, loc_R2_Z = 0.0, emp_den_loo_sub = 0.0, emp_den_doc0_w = 0.0, emp_num_loo_sub = 0.0, dlost_bits = 0.0;
  };

  struct GenMoments {
    BaseWordGradD local[2], excluded[2], excluded_doc;
    uint64_t occ[2]{};

    void merge(const GenMoments& other) {
      for (unsigned j = 0; j < 2; ++j) {
        local[j].R1 += other.local[j].R1;
        local[j].R2 += other.local[j].R2;
        excluded[j].R1 += other.excluded[j].R1;
        excluded[j].R2 += other.excluded[j].R2;
        occ[j] += other.occ[j];
      }
      excluded_doc.R1 += other.excluded_doc.R1;
      excluded_doc.R2 += other.excluded_doc.R2;
    }
  };

  struct LooCtx {
    CandidateIndex splits;
    GenIndex gen;
    const std::vector<const Rule*>* rules_ptr = nullptr;
    bool has_splits = false;
    size_t n_cands, nd, M, lbase;
    int nt;
    FastStats<false> full_st;
    BigVec<uint32_t> block_doc;
    DualRankBits dual_rb;
    size_t E_n3 = 0, E_p2 = 0, E_leaf = 0;
    ZeroBuf<RowGradF> row_grad;
    ZeroBuf<RowGradD> hi_row_grad;
    ZeroBuf<EdgeSlot12> n3_edge_slot;
    ZeroBuf<EdgeSlotD> hi_n3_slot;
    ZeroBuf<uint16_t> p2_slot0, p2_slot1, leaf_edge_alpha;
    std::vector<TTASLock> row_locks, edge_locks, caux_locks;
    std::vector<uint32_t> cand_a0, doc_order, base_lost, cand_owner, cid_order;
    bool compact_es32 = false, sparse_mode = false, use_cache = false, use_loo = true;
    BigVec<uint64_t> left1_off, left_hot_off;
    BigVec<uint32_t> left1_x, left_hot_esa032;
    BigVec<IdxT> left_hot_v;
    SlotStore left1_es, left_hot_esw;
    BigVec<uint64_t> edge_n3_shared;
    BigVec<uint64_t> gen_left_off;
    BigVec<GenLeftHit> gen_boundaries;
    std::vector<GenMoments> gen_moments;
    std::vector<double> R1_Z, R2_Z, G_Nraw;
    ContinuationPrior prior{};
    std::vector<ContinuationPrior> gen_loc_prior;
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
    LooCtx(const PerturbTurboBase& e, const std::vector<const Rule*>& rules, bool cache, bool loo)
        : splits(rules), rules_ptr(&rules), n_cands(rules.size()), nd(e.m.doc_starts.size() - 1), M(e.m.corpus_len), lbase(e.m.leaf_base),
          nt(worker_count(nd, e.m.threads)), full_st{e.m, nullptr, e.n_states, e.active_vocab_cnt},
          compact_es32((e.E_out < (1ULL << 31)) && (e.n_states < (1ULL << 31))),
          sparse_mode((e.n_states >= 4096) && (n_cands * 24 < size_t(e.m.V))),
          use_cache(cache), use_loo(loo) {}
  };

  template <typename LoT, typename HiT>
  static inline HiT read_tagged(bool sparse, size_t k, const ZeroBuf<LoT>& lo, const ZeroBuf<HiT>& hi) {
    if (sparse) return hi[k];
    const LoT& s = lo[k];
    return __builtin_expect(s.is_hi(), 0) ? hi[s.hi_idx()] : HiT::from_lo(s);
  }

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
    auto scan_range = [&](size_t lo, size_t hi) {
      size_t loc = 0;
      for (size_t k = lo; k < hi; ++k) {
        off[k] = uint64_t(loc);
        for (size_t t = 0; t < ntb; ++t) { const uint64_t c = tcnt[t][k]; tcnt[t][k] = uint64_t(loc); loc += size_t(c); }
      }
      return loc;
    };
    if (nt <= 1 || n_keys < 4096u) { const size_t tot = scan_range(0, n_keys); off[n_keys] = uint64_t(tot); return tot; }
    const int ntw = worker_count(n_keys, nt);
    std::vector<size_t> seg_sum(size_t(ntw), 0), seg_off(size_t(ntw) + 1, 0);
    parallel_for(n_keys, ntw, [&](size_t lo, size_t hi, int tid) { seg_sum[size_t(tid)] = scan_range(lo, hi); });
    for (int t = 0; t < ntw; ++t) seg_off[size_t(t) + 1] = seg_off[size_t(t)] + seg_sum[size_t(t)];
    parallel_for(n_keys, ntw, [&](size_t lo, size_t hi, int tid) {
      const uint64_t base = uint64_t(seg_off[size_t(tid)]);
      if (!base) return;
      for (size_t k = lo; k < hi; ++k) off[k] += base;
      for (size_t t = 0; t < ntb; ++t) { uint64_t* p = tcnt[t].data(); for (size_t k = lo; k < hi; ++k) p[k] += base; }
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
    auto run = [&](auto pk_tag) {
      constexpr bool is_pk = decltype(pk_tag)::value;
      const uint8_t mi = uint8_t(m.edges.mode);
      const size_t stride = kEdgeLayout[mi].width;
      const int lsh = kEdgeLayout[mi].lsh, s_key = kEdgeLayout[mi].s_key;
      auto emit_edges = [&](IdxT v, IdxT u, uint64_t eb, uint64_t ee, auto&& find_tok) __attribute__((always_inline)) {
        if constexpr (is_pk) {
          const uint8_t* ep = e6_ptr + stride * eb;
          for (uint64_t e = eb; e < ee; ++e, ep += stride) on_edge(v, u, e, uint32_t((load_u64_unaligned(ep) << lsh) >> s_key), find_tok);
        } else {
          const uint64_t* ep = e8_ptr + eb;
          for (uint64_t e = eb; e < ee; ++e, ++ep) on_edge(v, u, e, EdgePack<IdxT>::tok_of(*ep), find_tok);
        }
      };
      const size_t lo_s = std::max<size_t>(1, v_lo), hot_hi = std::min(v_hi, n_hot);
      for (size_t v = lo_s; v < hot_hi; ++v) {
        const auto& fv = fn_ptr[v];
        if (CM::flat_is_inl(fv) || m.flat_len(v) < 2) continue;
        const uint64_t eb = uint64_t(fv.edge_begin), ee = uint64_t(fn_ptr[v + 1].edge_begin) - uint64_t(CM::flat_has_sep(fv));
        if (ee <= eb + 1u) continue;
        const uint32_t bmeta = (m.ea.has_bkt && (ee - eb) >= CM::EdgeAccel::kBktMinDeg) ? m.lookup_bkt_meta(static_cast<IdxT>(v)) : 0u;
        emit_edges(static_cast<IdxT>(v), static_cast<IdxT>(m.link_at(v, fv)), eb, ee,
                   [&](uint32_t q) { return bmeta ? m.edge_search_bkt(eb, bmeta, q, nullptr) : m.edges.find_range(eb, ee, q, nullptr); });
      }
      for (size_t v = std::max(lo_s, n_hot); v < v_hi; ++v) {
        const size_t ci = v - n_hot;
        const auto cn = cn_ptr[ci];
        if (CM::cold_is_inl(cn)) continue;
        const uint64_t eb = m.cold_edge_lo(ci, cn), ee = eb + CM::cold_edge_cnt(cn) - CM::cold_has_sep(cn);
        if (ee <= eb + 1u) continue;
        emit_edges(static_cast<IdxT>(v), static_cast<IdxT>(m.link_at(v, cn)), eb, ee,
                   [&](uint32_t q) { return m.edges.find_range(eb, ee, q, nullptr); });
      }
    };
    if (__builtin_expect(e6_ptr != nullptr, 1)) run(std::true_type{});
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
    auto alloc_lh = [&](size_t tot) {
      ctx.left_hot_v.resize(tot);
      ctx.left_hot_esw.resize(tot, ctx.compact_es32);
      if (ctx.compact_es32) ctx.left_hot_esa032.resize(tot);
    };
    auto scatter_vec = [&](const BigVec<LHItem>& v, uint64_t* cur) {
      IdxT* out = ctx.left_hot_v.data();
      uint32_t* oea = ctx.compact_es32 ? ctx.left_hot_esa032.data() : nullptr;
      for (const auto& it : v) {
        const size_t p = size_t(cur[it.w]++);
        out[p] = it.v; ctx.left_hot_esw.set(p, it.esw);
        if (oea) oea[p] = it.esa0;
      }
    };
    if (!lcnt) {
      scatter_by_w(lbuf, ctx.left_hot_off, [&](size_t tot, const auto& tb, auto& cur) {
        alloc_lh(tot);
        for (const auto& v : tb) scatter_vec(v, cur.data());
      });
      return;
    }
    const size_t ntb = lbuf.size();
    alloc_lh(prefix_sum_tcnt(*lcnt, ctx.left_hot_off, m.V, ctx.nt));
    parallel_for(ntb, int(ntb), [&](size_t t0, size_t t1, int) {
      for (size_t t = t0; t < t1; ++t) { scatter_vec(lbuf[t], (*lcnt)[t].data()); free_vec(lbuf[t]); }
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
        const uint64_t d = !r ? 0ULL : (size_t(r) < n_states ? uint64_t(m.deg_non_sep(r)) : (size_t(r) < m.leaf_base ? 2ULL : 1ULL));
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
      for (size_t cid = c_lo; cid < c_hi; ++cid) {
        if (!ctx.gen.is_gen.empty() && ctx.gen.is_gen[cid]) {
          const uint32_t gid = ctx.gen.cid_to_gid[cid];
          const auto& gm = ctx.gen.meta[gid];
          if (!gm.S_src) continue;
          for (uint32_t j = 0; j < gm.p; ++j) { ev_w.push_back(gm.src[j]); bv.push_back(gm.src[j]); }
          for (uint32_t j = 0; j < gm.q; ++j) if (gm.dst[j] < m.V) { ev_w.push_back(gm.dst[j]); bv.push_back(gm.dst[j]); }
          const uint32_t s0 = gm.src[0], b0 = gm.dst[0];
          if (!gm.s0_eq_b0 && s0 < m.V) {
            for (size_t lp = size_t(ctx.left1_off[s0]), le = size_t(ctx.left1_off[s0 + 1u]); lp < le; ++lp) {
              const uint32_t x = ctx.left1_x[lp];
              if (x >= m.V) continue;
              const StateRef rx = ref_of(m.root_trans[x]);
              if (rx.kind != StateRef::Node3) continue;
              const uint64_t es0 = ctx.left1_es.get(lp);
              if (es0 == UINT64_MAX) continue;
              const StateRef d0 = ref_of(m.edst_slot(es0));
              const StateRef d_src = (gm.p == 1u) ? d0 : walk_full(d0, gm.src + 1u, gm.p - 1u);
              if (!d_src) continue;
              if (m.node_len(size_t(rx.a)) == 1u) {
                mr(rx.a);
                me(rx.a, s0, es0);
                if (b0 < m.V) {
                  const uint64_t eb0 = m.edge_slot(rx.a, b0);
                  me(rx.a, b0, eb0);
                  if (gm.q >= 2u && eb0 != UINT64_MAX) {
                    const StateRef db0 = ref_of(m.edst_slot(eb0));
                    if (db0.kind == StateRef::Node3 && m.node_len(size_t(db0.a)) == 2u) {
                      mr(db0.a);
                      if (gm.dst[1] < m.V) me(db0.a, gm.dst[1], m.edge_slot(db0.a, gm.dst[1]));
                    }
                  }
                }
              }
              if (gm.p >= 2u && d0.kind == StateRef::Node3 && m.node_len(size_t(d0.a)) == 2u) {
                mr(d0.a);
                me(d0.a, gm.src[1], m.edge_slot(d0.a, gm.src[1]));
              }
            }
          }
          auto mark_row = [&](uint32_t u) -> IdxT {
            const StateRef r = u < m.V ? root_ref_of(u) : StateRef{};
            if (r.kind != StateRef::Node3 || m.node_len(size_t(r.a)) != 1u) return 0;
            mr(r.a);
            return r.a;
          };
          auto mark_edge = [&](IdxT row, uint32_t v) {
            if (row && v < m.V) me(row, v, m.edge_slot(row, v));
          };
          auto mark_internal = [&](const uint32_t* seq, uint32_t n) {
            for (uint32_t j = 1; j < n; ++j) mark_edge(mark_row(seq[j - 1u]), seq[j]);
          };
          mark_internal(gm.src, gm.p);
          mark_internal(gm.dst, gm.q);
          const uint32_t sp = gm.src[gm.p - 1u], bq = gm.dst[gm.q - 1u];
          const IdxT rs = mark_row(sp), rb = gm.sp_eq_bq ? rs : mark_row(bq);
          // Touching matches can introduce bq->b0 even when S_src never precedes b0.
          if (!gm.s0_eq_b0 && ctx.full_st.next_ref(gm.S_src, s0)) {
            mark_edge(rs, s0);
            mark_edge(rb, b0);
          }
          // Even with sp == bq, a changed penultimate token can change c*(sp,y).
          if (gm.shared_tail >= 2u) continue;
          for_followers_full_slot(gm.S_src, [&](uint32_t y, uint64_t, const StateRef& dst_sy) {
            mark_edge(rs, y);
            if (gm.sp_eq_bq) return;
            mark_edge(rb, y);
            bv.push_back(y);
            // Includes x->s0 across a one-token gap when s0 == b0.
            if (const IdxT ry = mark_row(y)) {
              for_followers_full_slot(dst_sy, [&](uint32_t y1, uint64_t, const StateRef&) {
                mark_edge(ry, y1);
              });
            }
          });
          continue;
        }
        const IdxT rw_id = splits.root[cid];
        if (!rw_id || splits.w_in_B[cid]) continue;
        const uint32_t w = splits.words[cid], lb = splits.length(cid), *seq = splits.sequence(cid), a0 = seq[0], al = seq[lb - 1], s_lim = std::min(lb, kMaxB);
        const StateRef rw = ref_of(rw_id), rl = root_ref_of(al);
        for (uint32_t j = 0; j < lb; ++j) { ev_w.push_back(seq[j]); bv.push_back(seq[j]); }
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
          if (!t && yr != w && nb[0]) bv.push_back(yr);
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
          so.ent.push_back({buf[i].v, buf[i].tok, (uint64_t(ek) << SparseEdgeMap::kKindShift) | uint64_t(so.c[ek]++)});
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
          const uint64_t ek = e.val >> SparseEdgeMap::kKindShift;
          e.val = (ek << SparseEdgeMap::kKindShift) | ((e.val & SparseEdgeMap::kSlotMask) + uint64_t(so.off[ek]));
        }
        ctx.sparse_edges.shard(sh).build(so.ent);
        free_vec(so.ent);
      }
    });
    ctx.act_base_bits.assign(nw_v, 0ULL);
    ctx.act_emp_bits.assign(nw_v, 0ULL);
    for (int t = 0; t < ndt; ++t) {
      for (uint32_t y : th_b[size_t(t)]) if (y < m.V) ctx.act_base_bits[y >> 6] |= 1ULL << (y & 63);
      for (uint32_t y : th_em[size_t(t)]) if (y < m.V) ctx.act_emp_bits[y >> 6] |= 1ULL << (y & 63);
    }
    ctx.hi_row_grad.alloc_zero(ctx.act_row_rb.count());
    ctx.hi_n3_slot.alloc_zero(ctx.E_n3);
    ctx.p2_slot0.alloc_zero(ctx.E_p2);
    ctx.p2_slot1.alloc_zero(ctx.E_p2);
    ctx.leaf_edge_alpha.alloc_zero(ctx.E_leaf);
  }

  bool prepare_candidates(LooCtx& ctx) const {
    auto& splits = ctx.splits;
    const bool any_split = splits.index_sources(m, *ctx.rules_ptr);
    const bool any_gen = ctx.gen.index_rules(*this, *ctx.rules_ptr, splits, ctx.nt);
    ctx.has_splits = any_split;
    if (!any_split && !any_gen) return false;
    if (ctx.sparse_mode) {
      ctx.cand_w_bits.assign((size_t(m.V) + 63) / 64, 0ULL);
      for (uint32_t w = 0; w < m.V; ++w) if (splits.head[w]) ctx.cand_w_bits[w >> 6] |= 1ULL << (w & 63);
      for (uint32_t g = 0; g < ctx.gen.n_gen; ++g) {
        if (!ctx.gen.meta[g].S_src) continue;
        const uint32_t s0 = ctx.gen.meta[g].src[0];
        if (s0 < m.V) ctx.cand_w_bits[s0 >> 6] |= 1ULL << (s0 & 63);
      }
    }
    if (any_split) prepare_contexts(splits, ctx.nt);
    if (!ctx.sparse_mode) m.build_edge_accel(ctx.nt);
    else m.clear_edge_accel();
    m.build_edge_accel_root1(splits.pieces.data(), splits.root.data(), any_split ? ctx.n_cands : 0, ctx.nt, 9u << 20, ctx.sparse_mode && ctx.n_cands <= 1024);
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
      constexpr uint64_t kHiThrs[5] = {256ULL, 1024ULL, 4096ULL, 16384ULL, 65536ULL};
      const int ed_nt = worker_count(nw_e, ctx.nt);
      std::vector<std::array<uint64_t, 5>> th_eh(static_cast<size_t>(ed_nt));
      const bool is_pk = (m.edges.mode != EdgeMode::Raw8);
      const EdgeLayout& el = edge_layout(m.edges.mode);
      const size_t stride = is_pk ? size_t(el.width) : 8u;
      const int lsh = el.lsh, s_key = el.s_key;
      const uint64_t dmask = el.dmask;
      parallel_for(nw_e, ed_nt, [&](size_t wlo, size_t whi, int tid) {
        auto& eh = th_eh[size_t(tid)];
        for (size_t w = wlo; w < whi; ++w) {
          const size_t base = w << 6, lim = std::min<size_t>(64, E_out - base);
          uint64_t b3 = 0ULL, b2 = 0ULL;
          for (size_t j = 0; j < lim; ++j) {
            uint32_t tk;
            size_t dst;
            if (is_pk) {
              const uint64_t raw = load_u64_unaligned(e6_ptr + stride * (base + j));
              tk = uint32_t((raw << lsh) >> s_key);
              dst = size_t(raw & dmask);
            } else {
              const uint64_t raw = e8_ptr[base + j];
              tk = EdgePack<IdxT>::tok_of(raw);
              dst = size_t(EdgePack<IdxT>::dst_of(raw));
            }
            if (tk != SEP) {
              if (dst < n_states) {
                b3 |= 1ULL << j;
                if (dst < n_hot) {
                  const uint64_t docc = uint64_t(m.hot_occ(dst));
                  if (docc >= kHiThrs[0]) for (int b = 0; b < 5 && docc >= kHiThrs[b]; ++b) ++eh[size_t(b)];
                }
              }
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
      ctx.n3_edge_slot.alloc_zero(ctx.E_n3);
      ctx.p2_slot0.alloc_zero(ctx.E_p2);
      ctx.p2_slot1.alloc_zero(ctx.E_p2);
      ctx.leaf_edge_alpha.alloc_zero(ctx.E_leaf);
      auto pick_hi = [&](const auto& th, size_t cap_in, int fb, std::vector<uint32_t>& off) -> uint64_t {
        const size_t cap = std::min<size_t>(size_t(UINT32_MAX) - 1u, cap_in), nt_h = th.size();
        int cb = fb;
        for (int b = 0; b < 5; ++b) {
          uint64_t tot = 0;
          for (size_t t = 0; t < nt_h; ++t) tot += th[t][size_t(b)];
          if (tot <= cap) { cb = b; break; }
        }
        if (cb < 0) return 0ULL;
        off.assign(nt_h + 1, 0u);
        for (size_t t = 0; t < nt_h; ++t) off[t + 1] = off[t] + uint32_t(th[t][size_t(cb)]);
        return off[nt_h] ? (cb < 5 ? kHiThrs[cb] : UINT64_MAX) : 0ULL;
      };
      if (n_hot > 1) {
        const int ntw = worker_count(n_hot, ctx.nt);
        std::vector<std::array<uint64_t, 6>> th(static_cast<size_t>(ntw));
        parallel_for(n_hot, ntw, [&](size_t l, size_t h, int tid) {
          auto& hs = th[size_t(tid)];
          for (size_t v = std::max<size_t>(1, l); v < h; ++v) {
            const bool extra = m.flat_len(v) == 1;
            const uint64_t occ = m.hot_occ(v);
            if (extra) ++hs[5];
            for (int b = 0; b < 5 && (extra || occ >= kHiThrs[b]); ++b) ++hs[size_t(b)];
          }
        });
        std::vector<uint32_t> off;
        if (const uint64_t thr = pick_hi(th, std::max<size_t>(65536u, n_states / 32u), 5, off)) {
          ctx.hi_row_grad.alloc_zero(off.back());
          parallel_for(n_hot, ntw, [&](size_t l, size_t h, int tid) {
            uint32_t cur = off[size_t(tid)];
            for (size_t v = std::max<size_t>(1, l); v < h; ++v)
              if (m.flat_len(v) == 1 || m.hot_occ(v) >= thr) ctx.row_grad[v].set_hi(cur++);
          });
        }
      }
      if (ctx.E_n3 > 0) {
        std::vector<uint32_t> off;
        if (const uint64_t thr = pick_hi(th_eh, std::max<size_t>(65536u, ctx.E_n3 / 32u), -1, off)) {
          ctx.hi_n3_slot.alloc_zero(off.back());
          parallel_for(nw_e, ed_nt, [&](size_t wlo, size_t whi, int tid) {
            uint32_t cur = off[size_t(tid)];
            for (size_t w = wlo; w < whi; ++w) {
              uint64_t bits = dwp[w].n3;
              if (!bits) continue;
              size_t r = ctx.dual_rb.word_pos_n3(w);
              const size_t base = w << 6;
              for (; bits; bits &= bits - 1ULL, ++r) {
                const size_t idx = base + size_t(__builtin_ctzll(bits));
                const size_t dst = is_pk ? size_t(load_u64_unaligned(e6_ptr + stride * idx) & dmask)
                                         : size_t(EdgePack<IdxT>::dst_of(e8_ptr[idx]));
                if (dst < n_hot && uint64_t(m.hot_occ(dst)) >= thr) ctx.n3_edge_slot[r].set_hi(cur++);
              }
            }
          });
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
    if (any_split || ctx.sparse_mode) build_left1(ctx, ctx.sparse_mode);
    if (any_split) {
      splits.exact_ov_a0.assign(ctx.n_cands, 0);
      splits.exact_ov_a0a1.assign(ctx.n_cands, 0);
      splits.exact_ov_a0a1a2.assign(ctx.n_cands, 0);
      splits.exact_dT_total.assign(ctx.n_cands, 0);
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
          for_followers_full_slot(rw, [&](uint32_t y, uint64_t, const StateRef&) {
            if (y == w) w_follows_w = true;
            else if (r_last && ctx.full_st.next_ref(r_last, y)) --dT;
            else if (y == a0) rb_a_last_a0 = true;
          });
          if (rb_a_last_a0 && has_a_last_in_new_left) --dT;
          if (w_follows_w && !(r_last && ctx.full_st.next_ref(r_last, a0)) && !rb_a_last_a0 && !has_a_last_in_new_left) {
            ++dT; rb_a_last_a0 = true;
          }
          for_novel_bigrams(ctx, cid, seq, len_b, rw, a0, a_last, rb_a_last_a0,
            [&](uint32_t u) { return std::binary_search(ctx.left1_x.begin() + lb, ctx.left1_x.begin() + le, u); },
            [&](uint32_t) { ++dT; }, [&](uint32_t, uint32_t) { ++dT; });
          splits.exact_dT_total[cid] = dT;
        }
      });
    }
    if (!ctx.sparse_mode) { free_vec(ctx.left1_x); free_vec(ctx.left1_off); }
    if (any_split) {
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
    if (any_split) build_cand_hot(splits, ctx.nt);
    if (ctx.sparse_mode) discover_sparse_demand(ctx);
    if (ctx.use_cache || ctx.nt == 1) ctx.doc_order = m.sorted_doc_order();
    else parallel_bucket_sort_desc(ctx.nd, ctx.nt, 2ULL, [&](size_t d) { return uint64_t(m.doc_starts[d + 1] - m.doc_starts[d]); }, ctx.doc_order);
    return !ctx.doc_order.empty();
  }

  struct WorkerOut {
    BigVec<double> local_gain;
    BigVec<uint64_t> counts;
    ZeroBuf<BaseWordGradD> g_base_num, g_emp_num;
    ContinuationPrior prior{};
    BigVec<GenLeftHit> gen_left;
    size_t gen_compact_at = 524288u;
    BigVec<GenMoments> gen_moments;
    void init(size_t nc, uint32_t V, size_t n_gen = 0) {
      local_gain.assign(nc, 0.0);
      counts.assign(nc, 0);
      g_base_num.alloc_zero(V);
      g_emp_num.alloc_zero(V);
      gen_moments.assign(n_gen, GenMoments{});
    }
    void compact_gen_left() {
      if (gen_left.size() <= 1u) return;
      std::sort(gen_left.begin(), gen_left.end(), [](const GenLeftHit& a, const GenLeftHit& b) {
        return a.gid != b.gid ? a.gid < b.gid : a.context < b.context;
      });
      size_t out = 0;
      for (size_t i = 0; i < gen_left.size(); ) {
        GenLeftHit acc = gen_left[i++];
        while (i < gen_left.size() && gen_left[i].gid == acc.gid && gen_left[i].context == acc.context) {
          acc.occ += gen_left[i++].occ;
        }
        gen_left[out++] = acc;
      }
      gen_left.resize(out);
    }
    // Close the previous hit only when its right gap is known. A one-token
    // gap's spanning trigram belongs to the next hit's left boundary.
    template <typename Cand> inline bool track_gen_match(Cand& gs, const uint32_t* doc, uint32_t i, bool finish = false) {
      const uint32_t gap = i - gs.last_end;
      const bool adjacent = gs.hits && !gap;
      if (gs.hits) {
        const uint32_t y = gap ? doc[gs.last_end] : (finish ? kGenBoundary : kGenAdjacent);
        const uint32_t yy = gap > 1u ? doc[gs.last_end + 1u] : kGenBoundary;
        gen_left.push_back({gs.gid, {gs.left, gs.left2, y, yy}, 1ULL});
        if (gen_left.size() >= gen_compact_at) {
          compact_gen_left();
          gen_compact_at = std::max<size_t>(524288u, 2u * gen_left.size());
        }
      }
      if (!finish) {
        gs.left = adjacent ? kGenAdjacent : (i ? doc[i - 1u] : kGenBoundary);
        gs.left2 = gap > 1u ? doc[i - 2u] : (gs.hits && gap ? kGenAdjacent : kGenBoundary);
      }
      return adjacent;
    }
  };

  void scan_corpus_pre(LooCtx& ctx, std::vector<WorkerOut>& workers, BridgeBank& bank) const {

    const size_t n_cands = ctx.n_cands, nd = ctx.nd;
    const int nt = ctx.nt;
    size_t bank_cap = size_t(std::min(nt, 32)) * 8192;
    if (ctx.sparse_mode) bank_cap = std::min(bank_cap, n_cands * 64);
    bank = BridgeBank(nt > 1 && n_states > 8192 ? std::min<size_t>(bank_cap, m.total_tokens / 64) : 0);
    ctx.R1_Z.assign(nd, 0.0);
    ctx.R2_Z.assign(nd, 0.0);
    ctx.G_Nraw.assign(nd, 0.0);
    ctx.base_lost.assign(nd, 0);
    ctx.caux.assign(n_cands, CandAuxF{});
    if (ctx.gen.expands_vocab) ctx.gen_loc_prior.resize(ctx.gen.n_gen);
    ctx.cand_owner.assign(n_cands, kNone32);
    ctx.base_zero.assign(m.V, BaseZeroAcc{});
    ctx.emp_zero.assign(m.V, BaseZeroAcc{});
    ctx.caux_locks = std::vector<TTASLock>(2048);
    workers.resize(static_cast<size_t>(nt));
  }

  void scan_corpus_post(LooCtx& ctx, std::vector<WorkerOut>& workers, BridgeBank& bank, bool use_cached_rep, double* out_gains) const {
    auto& splits = ctx.splits;
    const size_t n_cands = ctx.n_cands;
    const int nt = ctx.nt;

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
    if (ctx.gen.n_gen > 0u) {
      const size_t ng = ctx.gen.n_gen;
      ctx.gen_moments.assign(ng, GenMoments{});
      for (const auto& wk : workers) {
        if (ctx.gen.expands_vocab) ctx.prior.merge(wk.prior);
        for (size_t g = 0; g < ng; ++g) ctx.gen_moments[g].merge(wk.gen_moments[g]);
      }
      // Reduce worker-local boundary counts into flat CSR.
      const size_t nwk = workers.size();
      std::vector<std::vector<uint64_t>> gcnt(nwk);
      parallel_for(nwk, int(nwk), [&](size_t t0, size_t t1, int) {
        for (size_t t = t0; t < t1; ++t) {
          workers[t].compact_gen_left();
          gcnt[t].assign(ng, 0ULL);
          for (const auto& lh : workers[t].gen_left) ++gcnt[t][lh.gid];
        }
      });
      BigVec<uint64_t> raw_off;
      const size_t tot_lh = prefix_sum_tcnt(gcnt, raw_off, ng, nt);
      BigVec<GenLeftHit> raw_lh(tot_lh);
      parallel_for(nwk, int(nwk), [&](size_t t0, size_t t1, int) {
        for (size_t t = t0; t < t1; ++t) {
          uint64_t* cur = gcnt[t].data();
          for (const auto& lh : workers[t].gen_left) raw_lh[size_t(cur[lh.gid]++)] = lh;
          free_vec(workers[t].gen_left);
          free_vec(gcnt[t]);
        }
      });
      BigVec<uint32_t> ucnt(ng, 0u);
      parallel_dynamic(ng, 256, nt, [&](size_t lo, size_t hi) {
        for (size_t g = lo; g < hi; ++g) {
          const size_t a = size_t(raw_off[g]), b = size_t(raw_off[g + 1]);
          if (a == b) continue;
          std::sort(raw_lh.begin() + a, raw_lh.begin() + b, [](const auto& p1, const auto& p2) { return p1.context < p2.context; });
          size_t out = a;
          for (size_t i = a; i < b; ) {
            auto acc = raw_lh[i++];
            while (i < b && raw_lh[i].context == acc.context) acc.occ += raw_lh[i++].occ;
            raw_lh[out++] = acc;
          }
          ucnt[g] = uint32_t(out - a);
        }
      });
      const size_t tot_u = prefix_sum_1d(ucnt, ctx.gen_left_off);
      ctx.gen_boundaries.resize(tot_u);
      parallel_dynamic(ng, 256, nt, [&](size_t lo, size_t hi) {
        for (size_t g = lo; g < hi; ++g) {
          const size_t a = size_t(raw_off[g]), n = size_t(ucnt[g]), dst = size_t(ctx.gen_left_off[g]);
          std::copy_n(raw_lh.begin() + a, n, ctx.gen_boundaries.begin() + dst);
        }
      });
    }
    free_vec(splits.hot);
    free_vec(splits.ext3);
    free_vec(splits.em_int1_bref);
    free_vec(splits.rw_bloom);
    free_vec(splits.first);
    free_vec(splits.prefix_dst);
    free_vec(splits.suffix_dst);
    free_vec(splits.t0_merge);
    free_vec(workers);
    free_vec(ctx.row_locks);
    free_vec(ctx.edge_locks);
    free_vec(ctx.caux_locks);
    free_vec(ctx.doc_order);
    free_vec(bank.sets);
    ag_trim_heap();
  }

  // ---- [6.7] Global Adjoint Accumulation (4 Emit -> 3 Settle) & Gain Finalization ----
  void accumulate_global_adjoint(LooCtx& ctx) const {
    double w_invZ = 0.0;
    for (size_t d = 0; d < ctx.nd; ++d) {
      ctx.sum_R1_Z += ctx.R1_Z[d];
      ctx.sum_R2_Z += ctx.R2_Z[d];
      ctx.sum_G_Nraw += ctx.G_Nraw[d];
      if (m.tot_c1 > ctx.base_lost[d]) w_invZ += ctx.R1_Z[d] / double(m.tot_c1 - ctx.base_lost[d]);
    }
    ctx.avg_invZ0 = (ctx.sum_R1_Z > 0.0) ? (w_invZ / ctx.sum_R1_Z) : (m.tot_c1 ? 1.0 / double(m.tot_c1) : 0.0);
    if (!ctx.sparse_mode && ctx.has_splits) {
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
        const auto* hin3 = ctx.hi_n3_slot.data();
        uint64_t* shp = ctx.edge_n3_shared.data();
        for (size_t w = wlo; w < whi; ++w) {
          uint64_t bits = dwp[w].n3;
          if (!bits) continue;
          size_t r = ctx.dual_rb.word_pos_n3(w);
          uint64_t smask = 0ULL;
          for (; bits; bits &= bits - 1ULL) {
            const auto& s = n3sp[r++];
            const bool is_sh = __builtin_expect(s.is_hi(), 0)
                ? (!hin3[s.hi_idx()].is_zero() && !hin3[s.hi_idx()].empty())
                : (!s.is_zero() && !s.empty());
            if (is_sh) smask |= (1ULL << unsigned(__builtin_ctzll(bits)));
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
    const auto& hi_row_grad = ctx.hi_row_grad;
    const auto& n3_edge_slot = ctx.n3_edge_slot;
    const auto& hi_n3_slot = ctx.hi_n3_slot;
    const uint16_t* leaf_alpha_ptr = ctx.leaf_edge_alpha.data(), *p2_s0_ptr = ctx.p2_slot0.data(), *p2_s1_ptr = ctx.p2_slot1.data();
    const uint64_t* edge_n3_shared_ptr = ctx.edge_n3_shared.empty() ? nullptr : ctx.edge_n3_shared.data();
    const size_t n_cands = ctx.n_cands, M = ctx.M, lbase = ctx.lbase;
    const int nt = ctx.nt;
    const Discounts& fd = m.discounts;
    const typename CM::template Statistics<false> cm_full{m, nullptr};
    auto read_n3_edge_slot = [&](IdxT v, uint32_t tok, uint64_t es) __attribute__((always_inline)) -> EdgeSlotD {
      if (__builtin_expect(sparse, 0)) {
        const uint64_t ev = ctx.sparse_edges.find(v, tok);
        return (ev != SparseEdgeMap::kMiss && (ev >> SparseEdgeMap::kKindShift) == 0u) ? hi_n3_slot[size_t(ev & SparseEdgeMap::kSlotMask)] : EdgeSlotD{};
      }
      return read_tagged(false, dual_rb.rank_n3(size_t(es)), n3_edge_slot, hi_n3_slot);
    };
    auto edge_owner_slot = [&](IdxT v, uint32_t tok, uint64_t es, const StateRef& dst, uint32_t parent_owner) __attribute__((always_inline)) -> uint32_t {
      if (!dst) return kNone32;
      if (dst.kind == StateRef::Leaf) return doc_of(ctx, size_t(dst.a));
      if (dst.kind == StateRef::Pair2) {
        const uint32_t d0 = doc_of(ctx, size_t(dst.a)), d1 = doc_of(ctx, size_t(dst.b));
        return (d0 == d1) ? d0 : kShared32;
      }
      if (v && size_t(v) < n_states && es != UINT64_MAX && !(es & CM::kInlineSlotFlag)) {
        if (!sparse && edge_n3_shared_ptr && ((edge_n3_shared_ptr[size_t(es) >> 6] >> (size_t(es) & 63)) & 1ULL)) return kShared32;
        const EdgeSlotD s = read_n3_edge_slot(v, tok, es);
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
      if (max_gk <= 1u || tgt <= dbeg) return std::max(m.p1[y_own], 1e-12);
      const uint32_t avail = uint32_t(std::min<size_t>(tgt - dbeg, std::min<uint32_t>(max_gk - 1u, 8u)));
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
        if (longest) if (const Row ro = flat_cont_n3(m, cur).row; ro.total) {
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
        if (m.node_occ(size_t(lv)) > docc) if (const Row ro = flat_cont_n3(m, lv).row; ro.total) {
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
        IdxT occ;
        };
        struct EmInfo { IdxT dst; IdxT slot; uint8_t kind;
      };
      struct EdgeMod {
        uint64_t e_slot;
        IdxT v;
        uint32_t y, c_old;
        int32_t dc;
        uint32_t src_owner;
        IdxT loc_occ;
      };
      struct LayerBirthHit {
        IdxT tgt;
        uint32_t len;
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
      std::vector<std::pair<uint32_t, int32_t>> dc0_list;
      std::vector<uint32_t> new_left_x, new_left_own;
      std::vector<L1OwnFix> l1_own_fix;
      std::vector<EdgeMod> emods;
      std::vector<RowGrp> rgrps;
      std::vector<EmInfo> eminfo;
      std::vector<RowLocOcc> row_locs;
      std::vector<LayerBirthHit> layer_births;
      struct GenTriple {
        uint32_t u, v, prev, owner;
        int64_t delta;
      };
      std::vector<GenTriple> gen_triples;
      l1_own_fix.reserve(512);
      emods.reserve(1024);
      rgrps.reserve(256);
      eminfo.reserve(1024);
      row_locs.reserve(256);
      layer_births.reserve(128);
      for (size_t idx = idx_lo; idx < idx_hi; ++idx) {
        const size_t cid = ctx.cid_order[idx];
        const uint64_t H = ctx.tot_counts[cid];
        const bool is_g = (!ctx.gen.is_gen.empty() && ctx.gen.is_gen[cid] != 0u);
        if (!H || (!is_g && splits.w_in_B[cid])) continue;
        const uint32_t gid = is_g ? ctx.gen.cid_to_gid[cid] : 0u;
        const uint32_t w = is_g ? ctx.gen.meta[gid].src[0] : splits.words[cid];
        const bool skip_src_w = !is_g;
        const uint32_t len_b = is_g ? uint32_t(ctx.gen.meta[gid].q) : splits.length(cid);
        const uint32_t sh = len_b > 0u ? (len_b - 1u) : 0u;
        const uint32_t p_lim = std::min(len_b, kMaxB);
        const uint32_t* seq = is_g ? ctx.gen.meta[gid].dst : splits.sequence(cid);
        const uint32_t a0 = seq[0], a_last = seq[len_b - 1u];
        const IdxT rw_id = is_g ? IdxT(0) : splits.root[cid];
        const StateRef rw = is_g ? ctx.gen.meta[gid].S_src : ref_of(rw_id);
        const StateRef r_last = (a_last < m.V) ? root_ref_of(a_last) : StateRef{};
        const uint32_t w_owner = (use_cache && !ctx.use_loo) ? kShared32 : ctx.cand_owner[cid];
        const size_t l1_b = is_g ? 0u : size_t(ctx.left1_off[w]);
        const size_t l1_e = is_g ? 0u : size_t(ctx.left1_off[w + 1]);
        dc0_list.clear();
        new_left_x.clear();
        new_left_own.clear();
        emods.clear();
        row_locs.clear();
        layer_births.clear();
        auto next_tok = [&](size_t p) __attribute__((always_inline)) -> uint32_t {
          return (p + 1 < M) ? m.corpus_at(p + 1) : m.V;
        };
        auto map_w_a0 = [&](uint32_t t) __attribute__((always_inline)) -> uint32_t { return (t == w) ? a0 : t; };
        auto walk_seq = [&](const uint32_t* s, uint32_t n) {
          return walk_full(StateRef{IdxT(0), IdxT(0), StateRef::Node3}, s, n);
        };
        auto push_emod = [&](IdxT v, uint32_t y, uint32_t co, int32_t dc, uint32_t ow, uint64_t es, IdxT lo = IdxT(0)) __attribute__((always_inline)) {
          emods.push_back({es, v, y, co, dc, ow, lo});
        };
        auto emit_mod = [&](IdxT v, uint32_t y, int32_t dc, uint32_t src_ow, IdxT loc_o = IdxT(0)) {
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
            const size_t pa = size_t(src.sr.a), pb = size_t(src.sr.b);
            const uint32_t ya = map_w_a0(next_tok(pa)), yb = map_w_a0(next_tok(pb));
            if (ya < m.V && ya == yb) {
              sy[0] = ya;
              sc[0] = uint32_t(full_st.cstar_p2(LinkT(src.sl), pa + 1, pb + 1));
              n_it = 1u;
              rep_use_take = true;
            } else {
              // The hit budget is shared: visit successors in token order, not corpus order.
              if (ya < m.V) { sy[n_it] = ya; sc[n_it++] = 1u; }
              if (yb < m.V) { sy[n_it] = yb; sc[n_it++] = 1u; }
              if (n_it == 2u && sy[0] > sy[1]) std::swap(sy[0], sy[1]);
            }
          } else is_n3 = true;
          if (is_n3) { src_row = flat_cont_n3(m, src.sr.a, src.sl).row; if (!src_row.total) return; }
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
            layer_births.push_back({static_cast<IdxT>(tgt), gk, has_oth ? Affine{y_own == y_oth ? (1.0 - d0) : 0.0, d0} : Affine{0.0, 1.0}, rn.layer(cy, fd.at(gk + 1u, Discounts::rbin(rn.total)))});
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
          const EdgeSlotD s = read_n3_edge_slot(par, tok_c, es_c);
          if (!s.is_zero()) return;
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
            const IdxT loc = occ_ref(dst_w);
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
                else if (size_t(d) >= n_states) m.prefetch_p2(d);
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
                if (y_raw == w) carry.w_follows_w = true;
                else if (next_sub_b[0]) dc0_list.emplace_back(y_raw, -1);
                else if (y_raw == a0) carry.rb_a_last_a0 = true;
              }
              const uint32_t ow_wn = (next_sub_b[0] && dst_w.kind == StateRef::Node3) ? edge_owner_slot(dst_w.a, y_raw, es_w, dst_wn, ow_w) : ow_w;
              if (t >= 1u && next_sub_b[0] && sub_y.kind == StateRef::Node3 && uint32_t(m.node_len(size_t(sub_y.a))) == t) {
                const IdxT loc_o = (t < kH) ? occ_ref(dst_wn) : IdxT(0);
                if (y_raw != w || !full_st.next_ref(dst_w, a0)) emit_mod(sub_y.a, y, -1, kShared32, loc_o);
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
          int32_t dc0_a0 = int32_t(new_left_x.size());
          if (carry.rb_a_last_a0 && in_new_left(a_last)) --dc0_a0;
          if (carry.w_follows_w && !(r_last && full_st.next_ref(r_last, a0)) && !carry.rb_a_last_a0 && !in_new_left(a_last)) {
            ++dc0_a0;
            carry.rb_a_last_a0 = true;
          }
          for_novel_bigrams(ctx, cid, seq, len_b, rw, a0, a_last, carry.rb_a_last_a0, in_new_left,
            [&](uint32_t) { ++dc0_a0; },
            [&](uint32_t, uint32_t vt) { dc0_list.emplace_back(vt, +1); });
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
          auto add_base_word = [&](const BaseWordGradD& g, const BaseZeroAcc& bz, uint64_t den, double d_num, double d_zero) {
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
            if (dt > 0 && y == a0 && (ctx.base_zero[y].cnt + ctx.base_zero[y].lo_cnt) > 0 && w_owner != ctx.base_zero[y].doc)
              dt_eff -= int32_t(std::count(new_left_own.begin(), new_left_own.end(), ctx.base_zero[y].doc));
            add_base_word(ctx.g_base_num[y], ctx.base_zero[y], uint64_t(m.root_cs[y]), double(dt) * Z_scale, dt_eff > 0 ? Z_scale * double(dt_eff) : 0.0);
          }
          for (uint32_t j = 0; j < len_b; ++j) {
            const uint32_t pj = seq[j];
            if (std::find(seq, seq + j, pj) != seq + j) continue;
            const double d_emp = double(uint64_t(std::count(seq + j, seq + len_b, pj)) * H);
            add_base_word(ctx.g_emp_num[pj], ctx.emp_zero[pj], m.root_trans[pj] ? uint64_t(m.occ_any(m.root_trans[pj])) : 0ULL, d_emp, d_emp);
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
              a.loc_occ = static_cast<IdxT>(std::min<uint64_t>(uint64_t(a.loc_occ) + uint64_t(b.loc_occ), uint64_t(std::numeric_limits<IdxT>::max())));
              a.src_owner = merge_owner(a.src_owner, b.src_owner);
            },
            [](const EdgeMod& a) { return a.dc != 0; });
          sort_merge(row_locs, [](const RowLocOcc& a, const RowLocOcc& b) { return a.v < b.v; }, [](const RowLocOcc& a, const RowLocOcc& b) { return a.v == b.v; },
            [](RowLocOcc& a, const RowLocOcc& b) { a.occ = static_cast<IdxT>(std::min<uint64_t>(uint64_t(a.occ) + uint64_t(b.occ), uint64_t(std::numeric_limits<IdxT>::max()))); }, [](const RowLocOcc&) { return true; });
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
              const bool skip_y = (skip_src_w && em.y == w) || em.y >= m.V;
              const uint64_t ev = (skip_y || em.e_slot == UINT64_MAX || (em.e_slot & CM::kInlineSlotFlag)) ? SparseEdgeMap::kMiss : ctx.sparse_edges.find(em.v, em.y);
              eminfo[j] = (!skip_y && em.e_slot != UINT64_MAX && (em.e_slot & CM::kInlineSlotFlag)) ? EmInfo{IdxT(0), IdxT(0), 1u}
                        : (ev != SparseEdgeMap::kMiss && ((ev >> SparseEdgeMap::kKindShift) <= 1u || em.dc > 0)) ? EmInfo{m.edst(size_t(em.e_slot)), static_cast<IdxT>(ev & SparseEdgeMap::kSlotMask), uint8_t((ev >> SparseEdgeMap::kKindShift) + 2u)} : EmInfo{IdxT(0), IdxT(0), 0u};
            }
          } else {
            for_prefetched<8u>(uint32_t(m_n),
              [&](uint32_t j) __attribute__((always_inline)) {
                const auto& em = emods[j];
                const bool skip_y = (skip_src_w && em.y == w) || em.y >= m.V;
                if (!skip_y && em.e_slot != UINT64_MAX && !(em.e_slot & CM::kInlineSlotFlag)) {
                  dual_rb.prefetch(size_t(em.e_slot));
                  prefetch_edge(size_t(em.e_slot));
                }
              },
              [&](uint32_t j) __attribute__((always_inline)) {
                const auto& em = emods[j];
                const bool skip_y = (skip_src_w && em.y == w) || em.y >= m.V;
                if (skip_y || em.e_slot == UINT64_MAX) { eminfo[j] = {IdxT(0), IdxT(0), 0u}; return; }
                if (em.e_slot & CM::kInlineSlotFlag) { eminfo[j] = {IdxT(0), IdxT(0), 1u}; return; }
                const size_t ea = size_t(em.e_slot);
                const auto& wd = dual_rb.words[ea >> 6];
                const uint64_t bit = 1ULL << (ea & 63);
                if (wd.n3 & bit) eminfo[j] = {m.edst(ea), static_cast<IdxT>(dual_rb.rank_n3(ea)), 2u};
                else if (wd.p2 & bit) eminfo[j] = {m.edst(ea), static_cast<IdxT>(dual_rb.rank_p2(ea)), 3u};
                else if (em.dc > 0) eminfo[j] = {m.edst(ea), static_cast<IdxT>(dual_rb.rank_leaf(ea)), 4u};
                else eminfo[j] = {IdxT(0), IdxT(0), 0u};
              });
          }
          auto keep_frac = [](uint64_t loc, uint64_t occ) __attribute__((always_inline)) -> double {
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
                  if (sparse) __builtin_prefetch(hi_n3_slot.data() + ei.slot, 0, 1);
                  else __builtin_prefetch(n3_edge_slot.data() + ei.slot, 0, 1);
                  m.prefetch_node(size_t(ei.dst));
                }
                else if (ei.kind == 3u) {
                  __builtin_prefetch(p2_s0_ptr + ei.slot, 0, 1);
                  __builtin_prefetch(p2_s1_ptr + ei.slot, 0, 1);
                  m.prefetch_p2(ei.dst);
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
              uint32_t vlen = 0u;
              IdxT v_occ_raw = IdxT(0);
              const Row ro = full_row_meta(v, &vlen, &v_occ_raw);
              if (!ro.total) return;
              Row r = ro;
              r.total = uint32_t(std::max<int64_t>(0, int64_t(r.total) + dT));
              for (int b = 0; b < 3; ++b) r.b[b] = uint32_t(std::max<int64_t>(0, int64_t(r.b[b]) + db[b]));
              if (!r.total) return;
              while (rl_ptr < row_locs.size() && row_locs[rl_ptr].v < v) ++rl_ptr;
              const double rk = keep_frac((rl_ptr < row_locs.size() && row_locs[rl_ptr].v == v) ? uint64_t(row_locs[rl_ptr].occ) : 0ULL, std::max<uint64_t>(1ULL, uint64_t(v_occ_raw)));
              const RowGradD arg = sparse ? (ctx.act_row_rb.test(size_t(v)) ? hi_row_grad[ctx.act_row_rb.rank(size_t(v))] : RowGradD{})
                                          : read_tagged(false, size_t(v), row_grad, hi_row_grad);
              const double r1a = arg.R1_a, r1g = arg.R1_g, r2a = arg.R2_a, r2g = arg.R2_g, r11 = arg.R11_ag;
              const double r1T = r1a + r1g, r2T = r2a + 2.0 * r11 + r2g, G1_T = arg.G1_T, G1_g = arg.G1_g;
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
              const double row_rT = (r1T * rk > 1e-15) ? std::min(1.0, r2T / r1T) : 1.0;
              for (size_t j = eb; j < ee; ++j) {
                const auto& ei = eminfo[j];
                if (!ei.kind) continue;
                const auto& em = emods[j];
                EdgeAdjointView vw{};
                auto zero_ok = [&](uint32_t zd) __attribute__((always_inline)) {
                  if (em.src_owner == kNone32 && is_g) return false;
                  return zd == kShared32 || (zd != kNone32 && zd != em.src_owner && zd != w_owner);
                };
                auto push_zpos = [&](size_t pos, uint32_t zd, float alpha) __attribute__((always_inline)) {
                  if (alpha > 0.0f && !in_local_old(pos, zd, w)) vw.add_zero(1u, double(alpha));
                };
                auto set_shared = [&](double r1_raw, double r2_raw, uint64_t e_occ, double cfo, double a_old) __attribute__((always_inline)) {
                  if (const double R1 = r1_raw * keep_frac(uint64_t(em.loc_occ), e_occ); R1 > 1e-15)
                    vw.set_cont(R1, std::min(1.0, std::max(r2_raw / r1_raw, r1_raw / double(e_occ))), cfo, a_old, 1u);
                };
                if (ei.kind == 1u) {
                  set_shared(r1a, r2a, std::max<uint64_t>(1ULL, uint64_t(m.occ_any(m.node_inline_dst(size_t(v))))), To, effective_a(To, dv0));
                } else if (ei.kind == 2u) {
                  const EdgeSlotD es = read_tagged(sparse, size_t(ei.slot), n3_edge_slot, hi_n3_slot);
                  if (es.empty()) continue;
                  if (!es.is_zero()) {
                    const double R1_raw = es.r1_a(), a1 = 1.0 - dv0[0], a2 = 2.0 - dv0[1], a3 = 3.0 - dv0[2];
                    double cfo = double(em.c_old), a_old = effective_a(cfo, dv0);
                    const double r_a = es.r1_alpha(), a_emp = (r_a > 1e-12 && R1_raw > 1e-15) ? (R1_raw / r_a) : a_old;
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
                    set_shared(R1_raw, es.r2_a(), std::max<uint64_t>(1ULL, uint64_t(m.node_occ(size_t(ei.dst)))), cfo, a_old);
                  } else if (em.dc > 0 && es.zero_cnt() > 0 && zero_ok(es.zero_doc())) {
                    vw.add_zero(es.zero_cnt(), std::exp2(es.zero_alpha_sum() / double(es.zero_cnt())) - 1.0);
                  }
                } else if (ei.kind == 3u) {
                  const uint16_t h0 = p2_s0_ptr[size_t(ei.slot)], h1 = p2_s1_ptr[size_t(ei.slot)];
                  if (!h0 && !h1) continue;
                  const auto& pr = m.p2_of(ei.dst);
                  const size_t p0 = size_t(pr.p0), p1 = size_t(pr.p1);
                  const uint32_t d0 = doc_of(ctx, p0), d1 = doc_of(ctx, p1);
                  const float v0 = h0 ? unpack_bf16(h0) : 0.0f, v1 = h1 ? unpack_bf16(h1) : 0.0f;
                  if (ctx.use_loo && d0 == d1) {
                    if (em.dc > 0 && zero_ok(d0)) { push_zpos(p0, d0, v0); push_zpos(p1, d1, v1); }
                  } else {
                    const double r0 = (v0 > 0.0f && (d0 == kNone32 || !in_local_old(p0, d0, w))) ? double(v0) : 0.0;
                    const double r1 = (v1 > 0.0f && (d1 == kNone32 || !in_local_old(p1, d1, w))) ? double(v1) : 0.0;
                    const double cfo = ctx.use_loo ? 1.0 : double(em.c_old);
                    if (const double R1 = r0 + r1; R1 > 1e-15) vw.set_cont(R1, std::min(1.0, (r0 * r0 + r1 * r1) / R1), cfo, effective_a(cfo, dv0), 0u);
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
            const IdxT tgt = layer_births[i].tgt;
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
        if (!is_g) {
          emit_left_1step();
          emit_right_dfs();
          emit_internal_B();
          emit_left_deep();
          out_gains[cid] -= settle_base_delta();
          const double dL_tot = settle_row_edge_and_zero_birth() + settle_layer_birth();
          if (std::isfinite(dL_tot)) out_gains[cid] -= dL_tot;
        } else {
          const auto& gm = ctx.gen.meta[gid];
          int64_t dT_total = 0;
          const uint32_t s0 = gm.src[0], b0 = gm.dst[0];
          gen_triples.clear();
          auto emit_boundaries = [&](const uint32_t* seq, uint32_t n, const GenLeftHit& hit, int64_t delta) {
            const auto [x, xx, y, yy] = hit.context;
            const uint32_t first = seq[0], last = seq[n - 1u];
            const uint32_t left = x == kGenAdjacent ? last : x;
            const uint32_t right = y == kGenAdjacent ? first : y;
            // A touching pair emits last->first on the right only. Its predecessor
            // can itself be a replaced token, including in a run of singleton blocks.
            if (x != kGenAdjacent && (!gm.s0_eq_b0 || xx == kGenAdjacent))
              gen_triples.push_back({x, first, xx == kGenAdjacent ? last : xx, kShared32, delta});
            if (n > 1u) gen_triples.push_back({first, seq[1], left, w_owner, delta});
            if (right != kGenBoundary)
              gen_triples.push_back({last, right, n > 1u ? seq[n - 2u] : left, w_owner, delta});
            if (yy != kGenBoundary && !gm.sp_eq_bq)
              gen_triples.push_back({y, yy, last, kNone32, delta});
          };
          for (uint32_t j = 2; j < gm.p; ++j)
            gen_triples.push_back({gm.src[j - 1u], gm.src[j], gm.src[j - 2u], kShared32, -int64_t(H)});
          for (uint32_t j = 2; j < gm.q; ++j)
            gen_triples.push_back({gm.dst[j - 1u], gm.dst[j], gm.dst[j - 2u], w_owner, int64_t(H)});
          const size_t gl_b = size_t(ctx.gen_left_off[gid]), gl_e = size_t(ctx.gen_left_off[gid + 1u]);
          for (size_t lp = gl_b; lp < gl_e; ) {
            const uint32_t x = ctx.gen_boundaries[lp].context[0];
            uint64_t occ_m = 0;
            do {
              const auto& hit = ctx.gen_boundaries[lp++];
              emit_boundaries(gm.src, gm.p, hit, -int64_t(hit.occ));
              emit_boundaries(gm.dst, gm.q, hit, int64_t(hit.occ));
              occ_m += hit.occ;
            } while (lp < gl_e && ctx.gen_boundaries[lp].context[0] == x);
            if (gm.s0_eq_b0 || x >= m.V) continue;
            const StateRef rx = root_ref_of(x);
            if (rx.kind != StateRef::Node3 || m.node_len(size_t(rx.a)) != 1u) continue;
            const StateRef d_xs0 = full_st.next_ref(rx, s0);
            const StateRef d_xb0 = b0 < m.V ? full_st.next_ref(rx, b0) : StateRef{};
            const StateRef d_xsrc = full_st.walk_ref(d_xs0, gm.src + 1u, gm.p - 1u);
            const uint32_t c_src = uint32_t(std::min<uint64_t>(occ_m, full_st.cstar_ref(LinkT(gm.p), d_xsrc)));
            if (gm.q >= 2u && c_src && d_xb0.kind == StateRef::Node3 && uint32_t(m.node_len(size_t(d_xb0.a))) == 2u) {
              const uint32_t b1 = gm.dst[1];
              if (b1 >= m.V) {
                push_emod(d_xb0.a, b1, 0u, int32_t(c_src), w_owner, UINT64_MAX);
              } else {
                const uint64_t es_b1 = m.edge_slot(d_xb0.a, b1);
                const StateRef d_xb01 = full_st.next_ref(d_xb0, b1);
                const uint32_t co_b1 = d_xb01 ? uint32_t(full_st.cstar_ref(LinkT(2), d_xb01, nullptr)) : 0u;
                const uint32_t ov_b1 = co_b1 ? est_cap(c_src, co_b1, std::max<uint32_t>(1u, m.node_cstar(size_t(d_xb0.a)))) : 0u;
                if (c_src > ov_b1) push_emod(d_xb0.a, b1, co_b1, int32_t(c_src - ov_b1), w_owner, es_b1);
              }
            }
            if (gm.p >= 2u && d_xs0.kind == StateRef::Node3 && uint32_t(m.node_len(size_t(d_xs0.a))) == 2u) {
              const uint32_t s1 = gm.src[1];
              const StateRef d_xs01 = full_st.next_ref(d_xs0, s1);
              if (d_xs01) {
                const uint64_t es_d2 = m.edge_slot(d_xs0.a, s1);
                const uint32_t c_old2 = uint32_t(full_st.cstar_ref(LinkT(2), d_xs01, nullptr));
                const uint64_t o_d2 = uint64_t(occ_ref(d_xs01));
                const bool d2_dies = occ_m >= o_d2;
                const uint32_t c_rem2 = d2_dies ? 0u : rem_cstar(c_old2, o_d2, uint64_t(occ_m), c_src);
                const int32_t dc_d2 = int32_t(c_rem2) - int32_t(c_old2);
                const IdxT loc_d2 = static_cast<IdxT>(std::min<uint64_t>(uint64_t(occ_m), o_d2));
                if (dc_d2) push_emod(d_xs0.a, s1, c_old2, dc_d2, w_owner, es_d2, loc_d2);
                row_locs.push_back({d_xs0.a, loc_d2});
              }
            }
          }
          // Each distinct (prev,u,v) crossing zero changes one row count. Only
          // (u,v) crossing zero changes continuation support.
          std::sort(gen_triples.begin(), gen_triples.end(), [](const GenTriple& a, const GenTriple& b) {
            if (a.u != b.u) return a.u < b.u;
            return a.v != b.v ? a.v < b.v : a.prev < b.prev;
          });
          for (size_t i = 0; i < gen_triples.size(); ) {
            const uint32_t u = gen_triples[i].u, v = gen_triples[i].v;
            const StateRef ru = u == kGenBoundary ? root_ref_of(m.V) : (u < m.V ? root_ref_of(u) : StateRef{});
            const StateRef duv = v < m.V ? full_st.next_ref(ru, v) : StateRef{};
            const bool row = u < m.V && ru.kind == StateRef::Node3 && m.node_len(size_t(ru.a)) == 1u;
            int64_t d_occ = 0;
            int32_t dc = 0;
            uint64_t loc = 0;
            uint32_t owner = kNone32;
            do {
              const uint32_t prev = gen_triples[i].prev;
              int64_t delta = 0;
              do {
                const auto& t = gen_triples[i++];
                delta += t.delta;
                if (t.delta < 0) loc += uint64_t(-t.delta);
                else owner = merge_owner(owner, t.owner);
              } while (i < gen_triples.size() && gen_triples[i].u == u && gen_triples[i].v == v && gen_triples[i].prev == prev);
              d_occ += delta;
              if (row && delta) {
                uint64_t before = 0;
                if (duv && (prev == kGenBoundary || prev < m.V)) {
                  const StateRef rp = root_ref_of(prev == kGenBoundary ? m.V : prev);
                  before = uint64_t(occ_ref(full_st.next_ref(full_st.next_ref(rp, u), v)));
                }
                dc += int32_t(int64_t(before) + delta > 0) - int32_t(before > 0);
              }
            } while (i < gen_triples.size() && gen_triples[i].u == u && gen_triples[i].v == v);
            const int32_t support = int32_t(int64_t(occ_ref(duv)) + d_occ > 0) - int32_t(duv.valid());
            if (support) {
              dT_total += support;
              dc0_list.emplace_back(v, support);
            }
            if (row) {
              if (loc) row_locs.push_back({ru.a, static_cast<IdxT>(loc)});
              if (dc) push_emod(ru.a, v, uint32_t(full_st.cstar_ref(LinkT(1), duv)), dc, owner,
                                v < m.V ? m.edge_slot(ru.a, v) : UINT64_MAX, static_cast<IdxT>(loc));
            }
          }
          // Settle base delta for general rule
          sort_merge(dc0_list, std::less<>{}, [](const auto& a, const auto& b) { return a.first == b.first; },
            [](auto& a, const auto& b) { a.second += b.second; }, [](const auto& a) { return a.second != 0; });
          const auto& ca = ctx.caux[cid];
          const double invH = H > 0ULL ? (1.0 / double(H)) : 0.0;
          const auto& moments = ctx.gen_moments[gid];
          const double excl_doc_r1 = ctx.use_loo ? moments.excluded_doc.R1 * invH : 0.0;
          const double excl_doc_r2 = ctx.use_loo ? moments.excluded_doc.R2 * invH : 0.0;
          double dL_base_den = double(ca.dlost_bits), dL_base_num = 0.0;
          if (const double cR1 = std::max(0.0, ctx.sum_R1_Z - double(ca.loc_R1_Z) - excl_doc_r1), cR2 = std::max(0.0, ctx.sum_R2_Z - double(ca.loc_R2_Z) - excl_doc_r2); dT_total && cR1 > 0.0 && ctx.avg_invZ0 > 0.0) {
            const double u = -double(dT_total) / std::max(1.0, (1.0 / ctx.avg_invZ0) + double(dT_total));
            dL_base_den += hessian_log_loss(u * cR1, u * u * cR2);
          }
          const int64_t dN = int64_t(int32_t(gm.q) - int32_t(gm.p)) * int64_t(H);
          dL_base_den += (ctx.sum_G_Nraw - double(ca.emp_den_doc0_w)) * double(dN) - double(ca.emp_den_loo_sub);
          if (gm.V_eff > m.V) {
            dL_base_den += (ctx.sum_G_Nraw - double(ca.emp_den_doc0_w)) * (kUnigramEps * double(gm.V_eff - m.V));
            // V changes even in the source's own LOO fold; only replayed positions are covered.
            dL_base_den += ctx.prior.loss_outside(ctx.gen_loc_prior[gid], m.V, gm.V_eff);
          }
          const double Z_scale = m.tot_c1 > 0 ? double(m.tot_c1) / double(std::max<int64_t>(1, int64_t(m.tot_c1) + dT_total)) : 1.0;
          auto add_base_word_g = [&](const BaseWordGradD& g, const BaseZeroAcc& bz, uint64_t den, double d_num, double d_zero, bool is_emp) {
            if (den > 0 && g.R1 > 0.0) {
              if (!is_emp && d_num < 0.0 && double(den) + d_num <= 0.5 && m.tot_c1 > 0ULL) {
                const double q_old = continuation_base_v(uint32_t(den), m.tot_c1, m.V);
                const double q_new = kUnigramEps / double(gm.V_eff);
                const double ratio = (q_old > 1e-300) ? (q_new / q_old) : 1.0;
                const double rho = (g.R2 > 1e-30) ? std::min(1.0, g.R2 / g.R1) : 1.0;
                const double eff_cnt = (rho > 1e-12) ? (g.R1 / rho) : g.R1;
                // Condition the disappearance on the prior-only change already settled above.
                const double prior_ratio = 1.0 + rho * ((q_new - kUnigramEps / double(m.V)) / q_old);
                dL_base_num -= eff_cnt * std::log2(std::max(1e-12, 1.0 + (ratio - 1.0) * rho) / prior_ratio);
              } else {
                const double z = d_num / double(den);
                dL_base_num += hessian_log_loss(z * g.R1, z * z * g.R2);
              }
            }
            if (d_zero > 0.0 && w_owner != bz.doc) {
              if (bz.cnt > 0) dL_base_num -= double(bz.cnt) * fast_log2_pos(1.0 + (bz.alpha_sum / double(bz.cnt)) * d_zero);
              if (use_cache && bz.lo_cnt > 0) dL_base_num -= double(bz.lo_cnt) * fast_log2_pos(1.0 + (bz.lo_alpha_sum / double(bz.lo_cnt)) * d_zero);
            }
          };
          const bool s0_vanishes_all = gm.p == 1u && gm.freq_of(s0).net < 0;
          for (const auto& [y, dt] : dc0_list) {
            if (y >= m.V || (s0_vanishes_all && y == s0)) continue;
            const auto freq = gm.freq_of(y);
            BaseWordGradD g = ctx.g_base_num[y];
            if (y == s0 || (gm.p >= 2u && y == gm.src[1])) {
              const unsigned j = y == s0 ? 0u : 1u;
              const double ex_r1 = moments.local[j].R1 + (ctx.use_loo ? moments.excluded[j].R1 * invH : 0.0);
              const double ex_r2 = moments.local[j].R2 + (ctx.use_loo ? moments.excluded[j].R2 * invH : 0.0);
              g.R1 = std::max(0.0, g.R1 - ex_r1);
              g.R2 = std::max(0.0, g.R2 - ex_r2);
            } else if (gm.p >= 3u && y != s0 && y != gm.src[1] && freq.n_src) {
              const uint64_t oy = m.root_trans[y] ? uint64_t(m.occ_any(m.root_trans[y])) : 0ULL;
              const uint64_t loc = uint64_t(freq.n_src) * H;
              const double kf = (loc < oy && oy > 0ULL) ? (double(oy - loc) / double(oy)) : 0.0;
              g.R1 *= kf; g.R2 *= kf;
            }
            // Only in-vocab dst tokens can cause true zero-to-nonzero base births outside their owner doc.
            const bool in_dst_tok = freq.n_src + freq.net > 0;
            add_base_word_g(g, ctx.base_zero[y], uint64_t(m.root_cs[y]), double(dt) * Z_scale, (dt > 0 && in_dst_tok) ? Z_scale * double(dt) : 0.0, false);
          }
          if (ctx.use_loo && H > 0ULL) {
            for (unsigned j = 0; j < 2 && j < gm.p; ++j) {
              if (!moments.occ[j]) continue;
              const StateRef rs = root_ref_of(gm.src[j]);
              if (rs.kind == StateRef::Node3) row_locs.push_back({rs.a, static_cast<IdxT>(moments.occ[j] / H)});
            }
          }
          // Empirical unigram numerator deltas for all distinct in-vocab tokens in src U dst
          for (uint32_t ti = 0; ti < gm.n_freq; ++ti) {
            const auto [tk, net, n_src] = gm.freq[ti];
            if (!net || (s0_vanishes_all && tk == s0)) continue;
            const double d_emp = double(int64_t(net) * int64_t(H));
            add_base_word_g(ctx.g_emp_num[tk], ctx.emp_zero[tk], m.root_trans[tk] ? uint64_t(m.occ_any(m.root_trans[tk])) : 0ULL, d_emp, d_emp > 0.0 ? d_emp : 0.0, true);
          }
          out_gains[cid] -= (dL_base_den + dL_base_num - double(ca.emp_num_loo_sub));
          const double dL_tot = settle_row_edge_and_zero_birth();
          if (std::isfinite(dL_tot)) out_gains[cid] -= dL_tot;
        }
        if (emods.capacity() > 32768) { free_vec(emods); emods.reserve(1024); }
      }
    });
  }

  static bool can_run_turbo(const CM& model, const std::vector<const Rule*>& rules) {
    if (model.n_docs >= kShared32) return false;
    if constexpr (sizeof(IdxT) == 4) {
      if (model.n_docs + 1 >= kNarrowOccLimit) return false;
    }
    if (model.max_doc_len >= UINT32_MAX) return false;
    if constexpr (sizeof(IdxT) == 4) {
      if (model.max_doc_len > kNarrowLengthMax) return false;
    }
    if (!model.V || model.V > kMaxVocab) return false;
    const uint64_t max_idx = (sizeof(IdxT) == 4) ? uint64_t(UINT32_MAX) : ((1ULL << 40) - 1ULL);
    const uint64_t max_st = (sizeof(IdxT) == 4) ? (1ULL << 31) : (1ULL << 40);
    if (model.n_states >= max_st || model.edges.size() > max_idx ||
        model.leaf_base > max_idx || model.corpus_len > max_idx ||
        model.leaf_base + model.corpus_len > max_idx + 1ULL) return false;
    if constexpr (sizeof(IdxT) == 4) {
      if (model.corpus_len > uint64_t(kNarrowLengthMax)) return false;
    }
    if (!edge_mode_fits(model.edges.mode, model.V, model.leaf_base + model.corpus_len)) return false;
    if (rules.size() >= kShared32) return false;
    uint64_t sum_to = 0;
    for (const Rule* r : rules) sum_to += r->to.len;
    if (sum_to >= UINT32_MAX) return false;

    // Local row totals use signed 32-bit differences and are bounded by the first token's frequency.
    const uint64_t occ_limit = sizeof(IdxT) == 4 ? kNarrowOccLimit : (1ULL << 31);
    for (uint32_t w = 0; w < model.V; ++w)
      if (model.root_occ[w] >= occ_limit) return false;
    return true;
  }
};

template <typename IdxT> struct PerturbTurboEngine : PerturbTurboBase<IdxT> {
  using Base = PerturbTurboBase<IdxT>;
  using CM = typename Base::CM;
  using LinkT = typename Base::LinkT;
  using Cursor = typename Base::Cursor;
  using FoldTotals = typename Base::FoldTotals;
  using StateRef = typename Base::StateRef;
  using ContInfo = typename Base::ContInfo;
  using Edge = typename Base::Edge;
  using ExclNode = typename Base::ExclNode;
  using ExclTable = typename Base::ExclTable;
  using DocWalkBuf = typename Base::DocWalkBuf;
  using CandHot = typename Base::CandHot;
  using CandExt3 = typename Base::CandExt3;
  using CandidateIndex = typename Base::CandidateIndex;
  using GenRuleMeta = typename Base::GenRuleMeta;
  using GenIndex = typename Base::GenIndex;
  using GenLeftHit = typename Base::GenLeftHit;
  using BridgeBank = typename Base::BridgeBank;
  using BridgeMemo = typename Base::BridgeMemo;
  using AncCache = typename Base::AncCache;
  using N3Query = typename Base::N3Query;
  using LeftSplitJob = typename Base::LeftSplitJob;
  using CurStep = typename Base::CurStep;
  using CurStepCache = typename Base::CurStepCache;
  using Left2BatchScratch = typename Base::Left2BatchScratch;
  using Left3BatchScratch = typename Base::Left3BatchScratch;
  using SparseEdgeMap = typename Base::SparseEdgeMap;
  using LooCtx = typename Base::LooCtx;
  using WorkerOut = typename Base::WorkerOut;
  template <bool LOO> using FastStats = typename Base::template FastStats<LOO>;
  template <uint32_t PF = 10u, uint32_t kChunk = 256u> using BatchStepKernel = typename Base::template BatchStepKernel<PF, kChunk>;
  template <uint32_t BatchN = 64u> using LeftBatchScratch = typename Base::template LeftBatchScratch<BatchN>;
  using Base::kDeleteHorizon, Base::kCacheHorizon, Base::kMaxB, Base::bref_unif, Base::bref_cont,
        Base::rem_cstar, Base::continuation_base_v, Base::empirical_base_v, Base::root_ref_of,
        Base::m, Base::em_cfg_, Base::n_states, Base::E_out, Base::active_vocab_cnt,
        Base::ref_of, Base::prefetch_corpus, Base::batch_bkt_edge_search, Base::batch_r1_fwd,
        Base::flat_cont_n3, Base::walk_docs_batch, Base::finish_perturb_excl_from_walk, Base::build_perturb_excl_from_rep,
        Base::cursor_ref, Base::exact_cursor, Base::extend_exact, Base::prefetch_cand_hot, Base::cs1_to_lc, Base::prefetch_lp2_ref,
        Base::exact_ov_at, Base::append_merged_row, Base::base_tot_for_cand, Base::try_get_int1_fast, Base::walk_j_interval,
        Base::finish_bridge_n3_impl, Base::del_bridge_layer, Base::prepare_candidates, Base::scan_corpus_pre,
        Base::accumulate_global_adjoint, Base::finalize_gains, Base::can_run_turbo;
  explicit PerturbTurboEngine(const CM& model) : Base(model) {}

  // ---- [6.8] StepOut/StepTrace, Forward Kernels & Local Corpus Scan ----
  struct Up1Slot {
    Affine upper{};
    uint32_t wdeg = 0, wz = 0;
    double b_ref = 1.0;
  };

  template <uint32_t H> struct StepOutT {
    Prediction tail[H]{};
    Up1Slot up[H]{};
    Affine up2[H]{};
    IdxT anc_v[H + 1]{};
    Row f1_row{};
    uint32_t f1_c = 0, st_l = 0;
    inline Up1Slot upper_at(uint32_t t) const { return t < st_l ? up[t] : Up1Slot{}; }
    inline Affine upper2_at(uint32_t t) const { return t < st_l ? up2[t] : Affine{}; }
  };

  template <uint32_t H> struct StepTraceT {
    StepOutT<H>& out;
    bool need_up2 = false;
    Affine tail_lay[H + 1], sh_lay[H + 1], sh2_lay[H + 1];
    double tail_bref[H + 1], top_bref = 1.0;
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
        tail_bref[d] = 1.0;
      }
    }
    inline void record_layer(uint32_t d, Affine orig, Affine shifted, Affine shifted2, double bref_step) {
      if (d <= H) {
        tail_lay[d] = orig;
        tail_bref[d] = bref_step;
        tail_mask |= (1u << d);
        sh_lay[d] = shifted;
        if (need_up2) sh2_lay[d] = shifted2;
        sh_mask |= (1u << d);
      } else {
        top_sh.append(shifted.direct, shifted.keep);
        if (need_up2) top_sh2.append(shifted2.direct, shifted2.keep);
        top_bref *= bref_step;
      }
    }
    inline void record_source(uint32_t d, uint32_t deg, bool hit) {
      if (d >= 1 && d <= H) { src_deg[d] = deg; src_hit[d] = hit ? 1u : 0u; }
    }
    inline void record_interval(const Discounts& disc, uint32_t lo, uint32_t hi, uint32_t deg, bool hit, bool sh_hit, bool src_h) {
      if (!deg || lo > hi) return;
      const size_t rb = Discounts::rbin(deg);
      const double inv_deg = fast_inv_count(deg);
      if (hi > H) {
        const uint32_t top_lo = std::max(lo, H + 1u);
        const double ps = disc.product(top_lo + 1u, hi + 1u, rb);
        top_sh.append(sh_hit ? (1.0 - ps) * inv_deg : 0.0, ps);
        if (need_up2) {
          const double ps2 = disc.product(top_lo + 2u, hi + 2u, rb);
          top_sh2.append(sh_hit ? (1.0 - ps2) * inv_deg : 0.0, ps2);
        }
        top_bref *= bref_unif(top_lo, hi);
      }
      for (uint32_t d = std::min(hi, H); d >= lo; --d) {
        const double g = disc.at(d + 1u, rb)[0], gs = disc.at(d + 2u, rb)[0];
        Affine lay_s2{};
        if (need_up2) {
          const double gs2 = disc.at(d + 3u, rb)[0];
          lay_s2 = {sh_hit ? (1.0 - gs2) * inv_deg : 0.0, gs2};
        }
        record_layer(d, {hit ? (1.0 - g) * inv_deg : 0.0, g}, {sh_hit ? (1.0 - gs) * inv_deg : 0.0, gs}, lay_s2, 0.5);
        record_source(d, deg, src_h);
        if (d == 1) break;
      }
    }
    inline void finish(uint32_t st_l, double base_q0, uint32_t max_t) const {
      const uint32_t lim_t = std::min(max_t + 1u, H), t_hi = std::min(st_l + 1u, lim_t);
      double p = base_q0, bk = 1.0, br = 1.0;
      out.tail[0] = {base_q0, bk, 1.0};
      for (uint32_t d = 1; d < t_hi; ++d) {
        if (tail_mask & (1u << d)) {
          const auto& l = tail_lay[d];
          p = l.direct + l.keep * p;
          bk *= l.keep;
          br *= tail_bref[d];
        }
        out.tail[d] = {p, bk, br};
      }
      for (uint32_t d = t_hi; d < lim_t; ++d) out.tail[d] = {p, bk, br};
      if (const uint32_t u_lim = std::min(st_l, H); u_lim > 0) {
        Affine cur_sh = top_sh, cur_sh2 = top_sh2;
        double cur_br = top_bref;
        for (uint32_t t = u_lim; t-- > 0; ) {
          if (sh_mask & (1u << (t + 1u))) {
            cur_sh.append(sh_lay[t + 1u].direct, sh_lay[t + 1u].keep);
            if (need_up2) cur_sh2.append(sh2_lay[t + 1u].direct, sh2_lay[t + 1u].keep);
            cur_br *= tail_bref[t + 1u];
          }
          out.up[t] = {cur_sh, src_deg[t + 1u], src_hit[t + 1u], cur_br};
          if (need_up2) out.up2[t] = cur_sh2;
        }
      }
    }
  };

  using StepOut = StepOutT<kDeleteHorizon>;

  struct LayerRec { double a, g; };

  struct HotFrame {
    IdxT v;
    uint32_t tot, c, layer_idx, k;
    uint8_t dst_kind, is_inl, same_doc_p2, active_mask;
    double keep_before, sd, a, g;
  };

  struct CaptureBuf {
    static constexpr uint32_t kMaxL = 128, kMaxF = 64;
    LayerRec layers[kMaxL];
    HotFrame frames[kMaxF];
    uint32_t nl = 0, nf = 0;
    inline void clear() { nl = 0; nf = 0; }
    inline void push_layer(double a, double g) { if (nl < kMaxL) layers[nl++] = {a, g}; }
  };

  template <bool RecordTrace, uint32_t H, typename TraceT>
  [[gnu::always_inline]] inline void record_cont_trace(
      StepOutT<H>* step_out, TraceT& trace, bool need_up2, uint32_t k, size_t rb, const Row& row, uint32_t c,
      double invT, uint32_t deg, bool live, const Affine& lay, double br_step) const {
    if constexpr (RecordTrace) {
      if (k == 1u) { step_out->f1_row = row; step_out->f1_c = c; }
      const Affine lay_sh_w = (k + 1u < Discounts::k_ord) ? eval_cont_layer(m.discounts.at(k + 2u, rb), c, row.b[0], row.b[1], row.b[2], invT) : lay;
      const Affine lay_sh2_w = need_up2 ? ((k + 2u < Discounts::k_ord) ? eval_cont_layer(m.discounts.at(k + 3u, rb), c, row.b[0], row.b[1], row.b[2], invT) : lay_sh_w) : lay;
      trace.record_layer(k, lay, lay_sh_w, lay_sh2_w, br_step);
      if (k <= H) trace.record_source(k, deg, live);
    }
  }

  template <bool RecordTrace, int EmitMode = 0, uint32_t H = kDeleteHorizon> Prediction score_step_fast_loo(
      const FastStats<true>& stats, const ExclTable& ex, typename CM::LooWalkState& ws,
      uint32_t i, uint32_t w, [[maybe_unused]] uint32_t prev_w, FoldTotals totals, StepOutT<H>* step_out,
      [[maybe_unused]] uint32_t max_t, [[maybe_unused]] bool need_up2,
      CurStepCache* cur_cache, CaptureBuf& cap, double& base_out, uint64_t& c_emp0_out,
      [[maybe_unused]] const uint8_t* node_act = nullptr) const {
    if constexpr (EmitMode != 2) { cap.clear(); } if (cur_cache) cur_cache->n = 0;
    if (i == 0) {
      const IdxT r = m.root_trans[w];
      const uint64_t cnt = r ? uint64_t(m.occ_any(r)) : 0ULL;
      c_emp0_out = cnt > ex.doc0_cnt ? cnt - ex.doc0_cnt : 0ULL;
      const double p_emp = m.empirical_base(double(c_emp0_out), double(totals.tokens));
      base_out = p_emp;
      m.advance_loo_walk_state(ex, ws, 0u);
      return {p_emp, 1.0, 1.0};
    }
    if constexpr (EmitMode == 0) { if (prev_w < m.V) m.ea_prefetch_r1(prev_w, w); }
    Affine chain;
    double b_ref_tot = 1.0;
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
      double& b_ref_tot;
      CaptureBuf& cap;
      CurStepCache* cur_cache;
      StepOutT<H>* step_out;
      TraceT& trace;
      const uint8_t* node_act;
      bool need_up2;
      [[gnu::always_inline]] void push_cc(const typename CM::LooStepHit& h, uint32_t fl, uint32_t cw, uint32_t pcs, Row rw_v, bool lng) const {
        if (cur_cache && cur_cache->n < 16u)
          cur_cache->s[cur_cache->n++] = {h.v, h.k, fl, h.deg, cw, pcs, rw_v, h.live ? (h.via_p2 ? StateRef::make_leaf(size_t(h.par_i)) : StateRef::make_node3(h.dst_n3)) : StateRef{}, h.live, lng};
      }
      [[gnu::always_inline]] void on_leaf(uint32_t lo, uint32_t hi, bool live, size_t next_pos) const {
        const Affine ul = eval_unif_interval(m.discounts, lo, hi, 1u, live);
        if constexpr (EmitMode != 2) cap.push_layer(ul.direct, ul.keep);
        chain.append(ul);
        b_ref_tot *= bref_unif(lo, hi);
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
        const uint32_t tot32 = uint32_t(h.tot);  // Bounded by can_run_turbo.
        const uint32_t b0 = pos_u32(h.vnd.b0_loo), b1 = pos_u32(h.vnd.b1_loo), b2 = pos_u32(h.vnd.b2_loo);
        const double invT = fast_inv_count(tot32);
        double sd = 0.0;
        const Affine lay = eval_cont_layer(m.discounts.at(h.k + 1u, rb), h.c, b0, b1, b2, invT, &sd);
        const double br_step = bref_cont(b0, b1, b2, invT);
        b_ref_tot *= br_step;
        if constexpr (EmitMode != 2) if (cap.nl < CaptureBuf::kMaxL) {
          const uint32_t li = cap.nl++;
          cap.layers[li] = {lay.direct, lay.keep};
          const uint8_t af = (EmitMode == 1) ? node_act[h.vi] : 0u;
          if ((EmitMode == 0 || af) && cap.nf < CaptureBuf::kMaxF) {
            const uint8_t dk = (EmitMode == 0 || (af & 2u)) ? (h.has_rep ? 0u : ((h.par_i != CM::kNoPar && h.l2_i > h.k) ? 1u : 2u)) : 2u;
            const uint32_t fi = cap.nf++;
            cap.frames[fi] = {h.v, tot32, h.c, li, h.k, dk, h.vnd.is_inl, uint8_t(dk == 1u && !h.par_i_cross), af, chain.keep, sd, lay.direct, lay.keep};
          }
        }
        const Row row_v{tot32, {b0, b1, b2}};
        push_cc(h, h.vnd.parent_len, h.c, h.vnd.cstar_full > h.vnd.d_cstar ? h.vnd.cstar_full - h.vnd.d_cstar : 0u, row_v, true);
        chain.append(lay);
        eng.template record_cont_trace<RecordTrace, H>(step_out, trace, need_up2, h.k, rb, row_v, h.c, invT, h.deg, h.live, lay, br_step);
      }
      [[gnu::always_inline]] void on_non_cont(const typename CM::LooStepHit& h) const {
        push_cc(h, h.lo - 1u, 0u, 1u, Row{}, false);
      }
      [[gnu::always_inline]] void on_unif(uint32_t lo, uint32_t hi, const typename CM::LooStepHit& h) const {
        const Affine ul = eval_unif_interval(m.discounts, lo, hi, h.deg, h.live);
        if constexpr (EmitMode != 2) cap.push_layer(ul.direct, ul.keep);
        chain.append(ul);
        b_ref_tot *= bref_unif(lo, hi);
        if constexpr (RecordTrace) {
          bool sh_hit = false;
          if (h.live) sh_hit = h.via_p2 ? (size_t(h.par_i) != size_t(h.k))
            : (h.target_vi != UINT32_MAX ? ((nds[h.target_vi].len != h.k + 1u) || (nds[h.target_vi].cstar_full > nds[h.target_vi].d_cstar)) : true);
          trace.record_interval(m.discounts, lo, hi, h.deg, h.live, sh_hit, h.live);
        }
      }
    };
    m.template walk_loo_rep_step<true>(ex, ws, i, w,
        FastLooVis{*this, m, stats, nds, chain, b_ref_tot, cap, cur_cache, step_out, trace, node_act, need_up2});
    const uint32_t rcs_v = ex.lost_c1 ? ex.get_uni_cs_loo(w) : 0u;
    base_out = m.continuation_base(rcs_v ? rcs_v - 1u : m.root_cs[w], totals.continuations);
    if constexpr (RecordTrace) trace.finish(st_l, base_out, max_t);
    m.advance_loo_walk_state(ex, ws, i);
    return {chain.apply(base_out), chain.keep, b_ref_tot};
  }

  template <bool RecordTrace, uint32_t H, bool Sparse = false> Prediction score_step_cache_nonloo(
      const FastStats<false>& stats, Cursor& st, uint32_t i, uint32_t w, FoldTotals totals,
      StepOutT<H>* step_out, [[maybe_unused]] uint32_t max_t, [[maybe_unused]] bool need_up2, CaptureBuf& cap,
      double& base_out, uint64_t& c_emp0_out, [[maybe_unused]] const uint64_t* act_v2_bp = nullptr) const {
    cap.clear();
    const typename CM::template Statistics<false> cm_full{m, nullptr};
    if (i == 0u) {
      const IdxT r = m.root_trans[w];
      const uint64_t cnt = r ? uint64_t(m.occ_any(r)) : 0ULL;
      c_emp0_out = cnt;
      const double p_emp = m.empirical_base(double(cnt), double(totals.tokens));
      base_out = p_emp;
      st = m.init_cursor(w);
      return {p_emp, 1.0, 1.0};
    }
    Affine chain;
    double b_ref_tot = 1.0;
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
        b_ref_tot *= bref_unif(st.l2 + 1u, k);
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
        const double br_step = bref_cont(ci.row.b[0], ci.row.b[1], ci.row.b[2], fast_inv_count(ci.row.total));
        b_ref_tot *= br_step;
        cap.push_layer(lay.direct, lay.keep);
        chain.append(lay.direct, lay.keep);
        if constexpr (RecordTrace) {
          if (k == 1u) { step_out->f1_row = ci.row; step_out->f1_c = ed.count; }
          const Affine lay_sh = (k + 1u < Discounts::k_ord) ? ci.row.layer(ed.count, m.discounts.at(k + 2u, rb)) : lay;
          const Affine lay_sh2 = need_up2 ? ((k + 2u < Discounts::k_ord) ? ci.row.layer(ed.count, m.discounts.at(k + 3u, rb)) : lay_sh) : lay;
          trace.record_layer(k, lay, lay_sh, lay_sh2, br_step);
          if (k <= H) trace.record_source(k, ci.degree, ed.dst.valid());
        }
      } else if constexpr (RecordTrace) { if (k <= H) trace.record_source(k, ci.degree, ed.dst.valid()); }
      if (hi > fl && ci.degree) {
        const double prod = m.discounts.product(fl + 1u, hi, Discounts::rbin(ci.degree));
        cap.push_layer(ed.dst ? (1.0 - prod) * fast_inv_count(ci.degree) : 0.0, prod);
        chain.append_interval(prod, ci.degree, ed.dst.valid());
        b_ref_tot *= bref_unif(fl + 1u, hi);
        if constexpr (RecordTrace) trace.record_interval(m.discounts, fl + 1u, hi, ci.degree, ed.dst.valid(), ed.dst.valid(), ed.dst.valid());
      }
      k = fl;
    }
    for (IdxT v = st.v3; k && v; ) {
      IdxT link = 0;
      uint32_t vlen = 0;
      m.node_link_and_len(size_t(v), link, vlen);
      const uint32_t fl = m.context_len(size_t(link));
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
          const double sd = ci.row.returned(D), invT = fast_inv_count(tot);
          const Affine lay{c ? std::max(double(c) - disc_of(c, D), 0.0) * invT : 0.0, std::min(1.0, sd * invT)};
          const double br_step = bref_cont(ci.row.b[0], ci.row.b[1], ci.row.b[2], invT);
          b_ref_tot *= br_step;
          const uint8_t is_inl = uint8_t(m.node_is_inline(size_t(v)));
          if (cap.nl < CaptureBuf::kMaxL) {
            const uint32_t li = cap.nl++;
            cap.layers[li] = {lay.direct, lay.keep};
            const uint8_t af = Sparse ? uint8_t((act_v2_bp[size_t(v) >> 5] >> ((size_t(v) & 31) << 1)) & 3ULL) : 0u;
            if ((!Sparse || af) && cap.nf < CaptureBuf::kMaxF) {
              const uint8_t dkind = (!raw_dst) ? 2u : ((size_t(raw_dst) < n_states) ? 0u : ((size_t(raw_dst) < m.leaf_base) ? 1u : 2u));
              const uint32_t fi = cap.nf++;
              cap.frames[fi] = {v, tot, c, li, k, dkind, is_inl, 0u, af, chain.keep, sd, lay.direct, lay.keep};
            }
          }
          chain.append(lay.direct, lay.keep);
          record_cont_trace<RecordTrace, H>(step_out, trace, need_up2, k, rb, ci.row, c, invT, ci.degree, live, lay, br_step);
        } else if constexpr (RecordTrace) { if (k <= H) trace.record_source(k, ci.degree, live); }
      }
      if (fl + 1u <= hi && ci.degree) {
        const double prod = m.discounts.product(fl + 1u, hi, Discounts::rbin(ci.degree));
        cap.push_layer(live ? (1.0 - prod) * fast_inv_count(ci.degree) : 0.0, prod);
        chain.append_interval(prod, ci.degree, live);
        b_ref_tot *= bref_unif(fl + 1u, hi);
        if constexpr (RecordTrace) {
          const bool sh_hit = live && (dref.kind != StateRef::Node3 || m.context_len(size_t(dref.a)) != k + 1u || m.node_cstar(size_t(dref.a)) > 0u);
          trace.record_interval(m.discounts, fl + 1u, hi, ci.degree, live, sh_hit, live);
        }
      }
      v = link;
      k = fl;
    }
    base_out = m.p1[w];
    if constexpr (RecordTrace) trace.finish(st_l, base_out, max_t);
    st.advance(cm_full, w, 0u);
    return {chain.apply(base_out), chain.keep, b_ref_tot};
  }

  template <bool LOO = true> Prediction del_score_step(
      const FastStats<LOO>& stats, const Cursor& st, uint32_t pos, const CandidateIndex& splits, uint32_t cid, uint32_t j, bool alive, uint32_t source_cs,
      AncCache& anc, FoldTotals totals, uint32_t prev_w = UINT32_MAX, FastTransCache<IdxT>* ftc = nullptr) const {
    const CandHot& ch = splits.hot[cid];
    const uint32_t* seq = splits.sequence(cid);
    const uint32_t w = ch.w, piece = seq[j], len_b = ch.len_b, rw_cs = ch.rw_cs;
    const bool w_in_b = (ch.flags & CandHot::kWInB) != 0;
    if (!j && !pos) {
      const uint32_t mult = uint32_t(std::count(seq, seq + len_b, piece));
      const double added = double(alive ? stats.occ_root(splits.root[cid]) : 0ULL);
      const double base = (piece == w) ? 0.0 : double(stats.occ_root(m.root_trans[piece]));
      return {m.empirical_base(base + mult * added, double(totals.tokens) + double(len_b - 1u) * added), 1.0, 1.0};
    }
    const bool redirect = (j == 0), same = (redirect && piece == w);
    Affine chain;
    double b_ref_tot = 1.0;
    uint32_t k = st.l;
    IdxT cur = st.v3;
    auto append_row = [&](StateRef node, uint32_t depth, uint32_t incoming, uint64_t population, int known = -1, int exact_ov = -1) -> uint32_t {
      if (!node) {
        if (incoming) {
          Row r{};
          r.add(incoming);
          r.append_to(chain, incoming, m.discounts.at(depth + 1u, Discounts::rbin(incoming)));
          b_ref_tot *= bref_cont(r.b[0], r.b[1], r.b[2], fast_inv_count(r.total));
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
      if (alive && !w_in_b && depth >= 1u && depth < len_b && node.kind == StateRef::Node3 && node.a && m.context_len(size_t(node.a)) == depth) {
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
        const size_t rb_r = Discounts::rbin(r.total);
        Affine lay = r.layer(merged, m.discounts.at(depth + 1u, rb_r));
        b_ref_tot *= bref_cont(r.b[0], r.b[1], r.b[2], fast_inv_count(r.total));
        chain.append(lay.direct, lay.keep);
      }
      return ci.degree;
    };
    auto interval = [&](uint32_t deg, bool hit, uint32_t lo, uint32_t hi) {
      if (deg && lo <= hi) {
        chain.append_interval(m.discounts.product(lo, hi, Discounts::rbin(deg)), deg, hit);
        b_ref_tot *= bref_unif(lo, hi);
      }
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
      return m.continuation_base(count, total);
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
      const uint32_t floor = m.context_len(size_t(link));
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
        } else if (hi > floor) walk_j_interval(stats, chain, dst, hi, floor, j, piece, pair_alive, hop.hit, ftc, &b_ref_tot);
      }
      cur = link;
      k = floor;
    }
    const uint64_t av = stats.active_vocab();
    for (uint32_t m_dep = j; m_dep; --m_dep) {
      const uint32_t incoming = (m_dep == j) ? source_cs : uint32_t(alive);
      if (m_dep == 1u) {
        if (j == 1u) {
          Affine fast_lay{};
          if (try_get_int1_fast(stats, ch, source_cs, pair_corr, stats.find_excl(ch.r_a0), fast_lay)) {
            chain.append(fast_lay);
            b_ref_tot *= splits.em_int1_bref[cid];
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
    return {chain.apply(compute_base(pair_alive)), chain.keep, b_ref_tot};
  }

  [[gnu::always_inline]] static inline void acc_prob_bits(double& prod, double& bits, uint8_t& ok, double p) {
    if (ok && p > 1e-100 && p < 1.0 && prod * p > 1e-300) prod *= p;
    else { ok = 0u; bits += fast_token_bits(p); }
  }
  [[gnu::always_inline]] static inline double finalize_prob_bits(double prod, double bits, uint8_t ok) {
    return ok ? fast_token_bits(prod) : (prod < 1.0 ? bits + fast_token_bits(prod) : bits);
  }

  template <uint32_t LenB, uint32_t BatchN = 64u> void del_score_short_batch(
      const FastStats<true>& stats, const CandidateIndex& splits, FoldTotals totals,
      FastTransCache<IdxT>& ftc, LeftBatchScratch<BatchN>& sc) const {
    static_assert(LenB == 2u || LenB == 3u, "del_score_short_batch only supports LenB == 2 or 3");
    const uint32_t n = sc.n_jobs;
    if (!n) return;
    constexpr uint32_t PF = (LenB == 2u) ? 12u : 10u, kCap = LeftBatchScratch<BatchN>::kCsCap;
    const double base_uniform = kUnigramEps / double(m.V), inv_V = 1.0 / double(m.V);
    auto loo_rcs = [&](uint32_t tok, uint32_t full_rcs) __attribute__((always_inline)) -> uint32_t {
      if (stats.ex->lost_c1) if (const uint32_t v = stats.ex->get_uni_cs_loo(tok)) return v - 1u;
      return full_rcs;
    };
    auto piece_of = [](const LeftSplitJob& jb, uint32_t j) __attribute__((always_inline)) -> uint32_t {
      return j == 1u ? jb.a1 : jb.a2;
    };
    auto compute_base_scale = [&](const CandHot& ch, bool alive, uint64_t& tot_c_base) __attribute__((always_inline)) -> double {
      tot_c_base = base_tot_for_cand(ch, alive, totals.continuations);
      return tot_c_base ? ((1.0 - kUnigramEps) / double(tot_c_base)) : 0.0;
    };
    auto base_for_j0_of = [&](const CandHot& ch, bool alive, uint32_t source_cs, uint64_t tot_c_base, double base_scale) __attribute__((always_inline)) -> double {
      uint32_t count = loo_rcs(ch.a0, ch.rcs_a0);
      if (!(ch.flags & CandHot::kWInB) && alive) {
        const uint32_t ov = ch.rw_cs ? std::min({count, source_cs, scale_ov(ch.exact_ov_a0, source_cs, ch.rw_cs)})
                                     : est_cap(count, source_cs, stats.active_vocab());
        count += source_cs - ov;
      }
      return tot_c_base ? (base_uniform + base_scale * double(count)) : inv_V;
    };
    auto finish_internal_row = [&](const CandHot& ch, uint32_t j, uint32_t piece, bool alive, uint32_t source_cs,
                                   uint64_t tot_c_base, double base_scale, Affine& chain, bool pair_alive, const ExclNode* pair_corr) __attribute__((always_inline)) -> double {
      const bool w_in_b = (ch.flags & CandHot::kWInB) != 0;
      if (j == 1u) {
        const ExclNode* nd_ra0 = (ch.r_a0 && size_t(ch.r_a0) < n_states) ? stats.find_excl(ch.r_a0) : nullptr;
        Affine fast_lay{};
        if (try_get_int1_fast(stats, ch, source_cs, pair_corr, nd_ra0, fast_lay)) {
          chain.append(fast_lay.direct, fast_lay.keep);
        } else {
          const uint32_t cnt = pair_alive ? uint32_t(stats.cstar_ref(1, ch.pair01_ref(), pair_corr)) : 0u;
          const uint32_t ov = (cnt && source_cs) ? ((!w_in_b && ch.rw_cs) ? std::min({cnt, source_cs, scale_ov(ch.exact_ov_a0a1, source_cs, ch.rw_cs)})
                                                                          : est_cap(cnt, source_cs, stats.active_vocab())) : 0u;
          Row r = ch.r_a0 ? (size_t(ch.r_a0) < n_states ? stats.node_cont_n3(ch.r_a0, 1u, nd_ra0).row : stats.node_cont(ref_of(ch.r_a0), 1u).row) : Row{};
          append_merged_row(r, chain, 0u, cnt, source_cs, ov, 2u);
        }
        uint32_t count = loo_rcs(piece, ch.rcs_a1);
        if (!w_in_b && alive && !pair_alive) ++count;
        const double q0 = tot_c_base ? (base_uniform + base_scale * double(count)) : inv_V;
        return chain.apply(q0);
      } else {
        const CandExt3& ext = splits.ext3[ch.ext3_idx];
        for (uint32_t m_dep = 2u; m_dep >= 1u; --m_dep) {
          const uint32_t inc = (m_dep == 2u) ? source_cs : uint32_t(alive);
          if (m_dep == 2u && (ch.flags & CandHot::kInt2Valid) && source_cs == ch.rw_cs &&
              (!(ch.flags & CandHot::kInt2NeedsAv0) || stats.ex->lost_vocab == 0) &&
              (!ext.pair01_c2 || !stats.find_excl(ext.pair01_c2.a)) && (!ext.v_a0a1a2 || !stats.find_excl(ext.v_a0a1a2.a))) {
            Affine lay = ext.int2_aff;
            chain.append(lay.direct, lay.keep);
            continue;
          }
          if (m_dep == 1u && alive && (ch.flags & CandHot::kInt2M1Valid) && !pair_corr && !stats.find_excl(ext.r_a1) &&
              (!ext.v_a0a1a2 || !stats.find_excl(ext.v_a0a1a2.a))) {
            Affine lay = ext.int2_m1_aff;
            chain.append(lay.direct, lay.keep);
            continue;
          }
          const StateRef node = (m_dep == 1u) ? stats.live_dst(ext.r_a1) : stats.live_ref(ext.pair01_c2);
          Row r = node ? stats.node_cont(node, m_dep).row : Row{};
          const uint32_t cnt = !node ? 0u : ((m_dep == 1u) ? (pair_alive ? uint32_t(stats.cstar_ref(1, ext.pair12, pair_corr)) : 0u)
                                                           : stats.edge(node, 2u, piece, true, &ftc).count);
          uint32_t ov = 0u;
          if (m_dep == 1u) ov = uint32_t(node && inc && ext.v_a0a1a2 && stats.alive_ref(ext.v_a0a1a2));
          else if (cnt && inc) ov = (!w_in_b && ch.rw_cs) ? std::min({cnt, inc, scale_ov(ext.exact_ov_a0a1a2, inc, ch.rw_cs)}) : est_cap(cnt, inc, stats.active_vocab());
          append_merged_row(r, chain, 0u, cnt, inc, ov, m_dep + 1u);
        }
        uint32_t count = loo_rcs(piece, ext.rcs_a2);
        if (!w_in_b && alive && !pair_alive) ++count;
        const double q0 = tot_c_base ? (base_uniform + base_scale * double(count)) : inv_V;
        return chain.apply(q0);
      }
    };
    auto append_src_only = [&](Affine& ch, const CurStep& cs, uint32_t j) __attribute__((always_inline)) {
      const uint32_t hi = cs.k - uint32_t(cs.longest);
      if (cs.longest && cs.cw) { Row r{}; r.add(cs.cw); r.append_to(ch, cs.cw, m.discounts.at(cs.k + j + 1u, Discounts::rbin(cs.cw))); }
      if (hi > cs.floor) ch.append_interval(m.discounts.product(cs.floor + j + 1u, hi + j, 0), 1u, true);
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
        acc_prob_bits(prod, bits, ok, (jb.pred_p - jb.pred_backoff * jb.orig_base) + jb.pred_backoff * base_for_j0_of(ch, alive, jb.w_rcs, tot_c_base, base_scale));
        const bool leaf_hit = jb.ct_in_leaf && jb.ct_l > jb.ct_l2 && stats.live_leaf(jb.ct_leaf_pos) &&
                              jb.ct_leaf_pos + 1 < m.corpus_len && m.corpus_at(jb.ct_leaf_pos + 1) == ch.w;
        const CurStep* cs_arr = sc.cs_pool + jb.cs_off;
        for (uint32_t j = 1u; j < LenB; ++j) {
          Affine chain_j;
          if (leaf_hit) chain_j.append_interval(m.discounts.product(jb.ct_l2 + 1u + j, jb.ct_l + j, 0), 1u, true);
          for (uint32_t ii = 0u; ii < jb.cn; ++ii) if (cs_arr[ii].hit_w) append_src_only(chain_j, cs_arr[ii], j);
          const StateRef pair = (j == 1u) ? ch.pair01_ref() : splits.ext3[ch.ext3_idx].pair12;
          const ExclNode* pc = nullptr;
          const bool pa = pair && stats.alive_ref(pair, &pc);
          acc_prob_bits(prod, bits, ok, finish_internal_row(ch, j, piece_of(jb, j), alive, jb.w_rcs, tot_c_base, base_scale, chain_j, pa, pc));
        }
        sc.cost_out[k] = finalize_prob_bits(prod, bits, ok);
      });
    }
    if (!nB) return;

    // ---- Stage 3: Path B — Wavefront climb cur_cache for a0 ----
    uint32_t active_b[BatchN], n_act = 0u;
    for (uint32_t bi = 0u; bi < nB; ++bi) {
      const uint32_t k = pathB[bi], cn = sc.jobs[k].cn;
      sc.fst_arr[bi][cn - 1u] = sc.fst_bot[k];
      sc.fst_nd[bi][cn - 1u] = sc.bot_nd[k];
      for (uint32_t ii = 0u; ii + 1u < cn; ++ii) { sc.fst_arr[bi][ii] = {}; sc.fst_nd[bi][ii] = nullptr; }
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
          sc.fst_arr[bi][ii] = ed; sc.fst_nd[bi][ii] = nd;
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
          append_merged_row(r, chain0, incoming, count, incoming, ov, cs.k + 1u);
        }
        if (hi > cs.floor) {
          uint32_t deg = cs.deg;
          if (fst_e.dst && cs.hit_w && deg > 1) --deg;
          if (deg) chain0.append_interval(m.discounts.product(cs.floor + 1u, hi, Discounts::rbin(deg)), deg, fst_e.dst.valid() || cs.hit_w);
        }
      }
      p_prod[bi] = 1.0; bits_acc[bi] = 0.0; prod_ok[bi] = 1u;
      acc_prob_bits(p_prod[bi], bits_acc[bi], prod_ok[bi], chain0.apply(base_for_j0_of(ch, alive, jb.w_rcs, tot_c_arr[bi], bscale_arr[bi])));
      const ExclNode* pc1 = nullptr;
      const StateRef p01 = ch.pair01_ref();
      pa_arr[bi] = uint8_t(p01 && stats.alive_ref(p01, &pc1));
      pc_arr[bi] = pc1;
    });

    // ---- Stage 4b: Unified wavefront for j = 1 .. LenB - 1 ----
    constexpr uint32_t kPB = (LenB == 2u) ? 1u : BatchN, kPS = (LenB == 2u) ? 1u : 16u;
    [[maybe_unused]] StateRef dst_next[kPB][kPS];
    [[maybe_unused]] const ExclNode* nd_next[kPB][kPS];
    for (uint32_t j = 1u; j < LenB; ++j) {
      const bool has_next = (LenB == 3u) && (j == 1u);
      auto cur_dst_at = [&](uint32_t bi, uint32_t ii) __attribute__((always_inline)) {
        return (LenB == 2u || j == 1u) ? sc.fst_arr[bi][ii].dst : dst_next[bi][ii];
      };
      auto cur_nd_at = [&](uint32_t bi, uint32_t ii) __attribute__((always_inline)) {
        return (LenB == 2u || j == 1u) ? sc.fst_nd[bi][ii] : nd_next[bi][ii];
      };
      auto set_nxt = [&]([[maybe_unused]] uint32_t bi, [[maybe_unused]] uint32_t ii,
                         [[maybe_unused]] const StateRef& d, [[maybe_unused]] const ExclNode* nd) __attribute__((always_inline)) {
        if constexpr (LenB == 3u) { dst_next[bi][ii] = d; nd_next[bi][ii] = nd; }
      };
      struct QItem { uint8_t bi, ii; uint32_t depth; StateRef ref; };
      QItem qs[kCap];
      Row res_row[kCap];
      uint32_t res_cnt[kCap], n_q = 0u;
      uint16_t slot_of[BatchN][16];
      for (uint32_t bi = 0u; bi < nB; ++bi) {
        const LeftSplitJob& jb = sc.jobs[pathB[bi]];
        if (j == 2u) {
          const StateRef pair = splits.ext3[splits.hot[jb.cid].ext3_idx].pair12;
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
            res_row[q] = ci.row; res_cnt[q] = 0u;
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
          const bool matched = (leaf_tok == ch.a0 && st_j < m.corpus_len) && (j == 1u || m.corpus_at(jb.ct_leaf_pos + 2u) == ch.a1);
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
            append_merged_row(r, chain, 0u, count, cs.cw, ov, hk + j + 1u);
          }
          if (hi > cs.floor) walk_j_interval(stats, chain, rd, hi, cs.floor, j, piece, palive, cs.hit_w, &ftc);
        }
        acc_prob_bits(p_prod[bi], bits_acc[bi], prod_ok[bi], finish_internal_row(ch, j, piece, jb.alive != 0u, jb.w_rcs, tot_c_arr[bi], bscale_arr[bi], chain, palive, pc_arr[bi]));
        if (!has_next) sc.cost_out[pathB[bi]] = finalize_prob_bits(p_prod[bi], bits_acc[bi], prod_ok[bi]);
      });
    }
  }

  template <bool LOO> Affine del_score_restored(
      const FastStats<LOO>& stats, const Cursor& st, const Cursor* bcs, uint32_t shift, uint32_t z, uint32_t t,
      IdxT w_root, bool w_alive, BridgeMemo& memo, double* out_bref = nullptr) const {
    Affine chain;
    double b_ref_tot = 1.0;
    uint32_t k = st.l;
    IdxT cur = st.v3;
    bool need_source = w_alive && k > t;
    uint32_t deg = 0;
    bool hit = false;
    if (st.in_leaf && k > std::max(st.l2, t)) {
      const uint32_t fl = std::max(st.l2, t), next = st.leaf_next(m);
      const bool live = next < m.V && stats.live_leaf(st.leaf_pos);
      if (live) {
        chain.append_interval(m.discounts.product(fl + 1u + shift, k + shift, 0), 1u, next == z);
        b_ref_tot *= bref_unif(fl + 1u + shift, k + shift);
      }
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
        const size_t rb_r = Discounts::rbin(ci.row.total);
        Affine lay = ci.row.layer(ed.count, m.discounts.at(k + shift + 1u, rb_r));
        b_ref_tot *= bref_cont(ci.row.b[0], ci.row.b[1], ci.row.b[2], fast_inv_count(ci.row.total));
        chain.append(lay.direct, lay.keep);
      }
      if (hi > fl && ci.degree) {
        chain.append_interval(m.discounts.product(fl + 1u + shift, hi + shift, Discounts::rbin(ci.degree)), ci.degree, ed.dst.valid());
        b_ref_tot *= bref_unif(fl + 1u + shift, hi + shift);
      }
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
      const uint32_t floor = std::max(m.context_len(size_t(link)), t);
      step_node(StateRef::make_node3(cur), floor, cur_len == k);
      cur = link;
      k = floor;
    }
    const StateRef wc_ref = t ? cursor_ref(st, t + 1u) : ref_of(w_root);
    for (uint32_t s = shift; s; --s) {
      double bl_br = 1.0;
      Affine bl = this->template del_bridge_layer<LOO>(stats, bcs[s - 1u], wc_ref, t + s, t, z, deg, hit, memo, nullptr,
                                        UINT32_MAX, false, false, UINT32_MAX, UINT32_MAX, UINT32_MAX, false, UINT64_MAX, nullptr, nullptr,
                                        &bl_br);
      b_ref_tot *= bl_br;
      chain.append(bl.direct, bl.keep);
    }
    if (out_bref) *out_bref = b_ref_tot;
    return chain;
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

  struct DocCandStat {
    uint32_t cid, hits;
    double r1, r2, gain;
    bool doc0_hit;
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

  [[gnu::always_inline]] static inline StateRef ref_of_cursor(const Cursor& c) {
    return !c.l ? StateRef{} : (c.in_leaf ? StateRef::make_leaf(c.leaf_pos) : (c.in_p2 ? StateRef::make_p2(c.p2_a, c.p2_b) : StateRef::make_node3(c.v3)));
  }

  [[gnu::always_inline]] inline void append_wdeg(Affine& ch, uint32_t ord, uint32_t wdeg, bool wz) const {
    const double d0 = m.discounts.at(ord, Discounts::rbin(wdeg))[0];
    ch.append(wz ? (1.0 - d0) * fast_inv_count(wdeg) : 0.0, d0);
  }

  template <bool LOO> [[gnu::always_inline]] inline StateRef live_ref_vi(
      const FastStats<LOO>& stats, const ExclTable& ex, const StateRef& dst, uint32_t* out_vi) const {
    if constexpr (!LOO) { if (out_vi) *out_vi = UINT32_MAX; return dst; }
    else {
      if (!dst || dst.kind != StateRef::Node3) return dst ? stats.live_ref(dst) : StateRef{};
      const uint32_t dvi = ex.find_vi(dst.a);
      if (out_vi) *out_vi = dvi;
      return (dvi == UINT32_MAX || !ex.nodes[dvi].dead) ? dst : StateRef{};
    }
  }

  template <bool LOO, uint32_t H>
  inline void try_t0_merge(const CandidateIndex& splits, const FastStats<LOO>& stats, FastTransCache<IdxT>& ftc,
                           Affine& ch, uint32_t cid,
                           const StepOutT<H>& so, uint32_t sh, bool has_nxt, uint32_t w, double* out_bref = nullptr) const {
    const StateRef fb = splits.full_B_dst[cid];
    if (fb.kind != StateRef::Node3 || !fb.a) return;
    const ExclNode* nd_b = nullptr;
    if (!stats.alive(fb.a, &nd_b)) return;
    const uint32_t dep = sh + 1u;
    const auto ci_b = stats.node_cont_n3(fb.a, dep, nd_b);
    if (!ci_b.row.total) return;
    ch = (sh == 1u) ? so.upper_at(1).upper : so.upper2_at(1);
    const uint32_t c_bz = has_nxt ? stats.edge(fb, dep, w, true, &ftc).count : 0u;
    Row rm = ci_b.row;
    rm.total += so.f1_row.total;
    const auto& t0m = splits.t0_merge[cid];
    for (int b = 0; b < 3; ++b) rm.b[b] = uint32_t(std::max<int64_t>(0, int64_t(rm.b[b]) + int64_t(so.f1_row.b[b]) + int64_t(t0m.db[b])));
    Affine lay = rm.layer(c_bz + so.f1_c, m.discounts.at(dep + 1u, Discounts::rbin(rm.total)));
    if (out_bref) *out_bref = so.upper_at(1).b_ref * bref_cont(rm.b[0], rm.b[1], rm.b[2], fast_inv_count(rm.total));
    ch.append(lay.direct, lay.keep);
  }

  template <bool LOO, uint32_t H> [[gnu::always_inline]] inline Affine eval_rg_sh2(
      const CandidateIndex& splits, const FastStats<LOO>& stats, FastTransCache<IdxT>& ftc, BridgeMemo& memo,
      const RgItem& ev, const StepOutT<H>& so, const Cursor& ct_before, const Cursor* cs, uint32_t w, uint32_t t,
      Cursor* nxt_cs, double* out_bref = nullptr) const {
    const auto up = so.upper_at(t);
    const uint32_t wdeg = ev.alive ? up.wdeg : 0u;
    const bool wz = ev.alive && up.wz;
    const CandHot& ch_ev = splits.hot[ev.cid];
    const StateRef wc_ref = !t ? ref_of(ch_ev.rw_node) : (so.anc_v[t + 1u] ? StateRef::make_node3(so.anc_v[t + 1u]) : cursor_ref(ct_before, t + 1u));
    const ContInfo ci_rl{ch_ev.r_last_row, ch_ev.r_last_deg};
    double br1 = 1.0, br2 = 1.0;
    Affine bl1 = this->template del_bridge_layer<LOO>(stats, cs[0], wc_ref, t + 1u, t, w, wdeg, wz, memo, &nxt_cs[0], ev.rw_vi, LOO && !t, false,
      !t ? ch_ev.a_last : UINT32_MAX, !t ? ev.w : UINT32_MAX, !t ? ev.rlast_vi : UINT32_MAX, LOO && !t,
      !t ? splits.rw_bloom[ev.cid] : UINT64_MAX, (!t && ch_ev.r_last_deg) ? &ci_rl : nullptr, &ftc, out_bref ? &br1 : nullptr);
    Affine bl2{};
    if (!cs[1].l) { if (wdeg) { append_wdeg(bl2, t + 3u, wdeg, wz); br2 = 0.5; } }
    else {
      bl2 = this->template del_bridge_layer<LOO>(stats, cs[1], wc_ref, t + 2u, t, w, wdeg, wz, memo, &nxt_cs[1], ev.rw_vi, LOO && !t, !nxt_cs[0].l,
        UINT32_MAX, !t ? ev.w : UINT32_MAX, UINT32_MAX, false, !t ? splits.rw_bloom[ev.cid] : UINT64_MAX, nullptr, &ftc, out_bref ? &br2 : nullptr);
    }
    Affine ch = so.upper2_at(t);
    if (out_bref) *out_bref = up.b_ref;
    if (__builtin_expect(!t && (ch_ev.flags & CandHot::kT0MergeValid) != 0 && so.f1_row.total != 0u, 0))
      try_t0_merge<LOO, H>(splits, stats, ftc, ch, ev.cid, so, 2u, nxt_cs[1].l != 0u, w, out_bref);
    ch.append(bl2.direct, bl2.keep);
    ch.append(bl1.direct, bl1.keep);
    if (out_bref) *out_bref *= br2 * br1;
    return ch;
  }

  [[gnu::noinline]] void run_rg_microblock(
      const CandidateIndex& splits, const ExclTable& ex, const FastStats<true>& stats,
      FastTransCache<IdxT>& ftc, BridgeMemo& memo, RgScratch& rg_sc, uint32_t blk_beg, uint32_t blk_end) const {
    constexpr uint32_t PF = 10u;
    auto &b_n3_t0 = rg_sc.b_n3_t0, &b_n3_t1p = rg_sc.b_n3_t1p, &b_lp2 = rg_sc.b_lp2, &b_multi = rg_sc.b_multi;
    auto &rg_snaps = rg_sc.rg_snaps;
    auto &rg_q = rg_sc.rg_q, &rg_nxt = rg_sc.rg_nxt, &rg_carry = rg_sc.rg_carry;
    auto &rg_mc_cur = rg_sc.rg_mc_cur, &rg_mc_nxt = rg_sc.rg_mc_nxt, &rg_mc_carry = rg_sc.rg_mc_carry;
    auto &doc_cands = rg_sc.doc_cands;
    auto add_rg = [&](const RgItem& ev, const RgPosSnap& sn, const Affine& ch, uint32_t t) __attribute__((always_inline)) {
      if (const double rp = ch.direct + ch.keep * sn.step.tail[t].p; rp != sn.pred_p) doc_cands[ev.dci].gain += sn.bits - fast_token_bits(rp);
    };
    auto wc_ref_of = [&](uint32_t t, uint32_t cid, const RgPosSnap& sn) __attribute__((always_inline)) -> StateRef {
      return !t ? ref_of(splits.hot[cid].rw_node) : (sn.step.anc_v[t + 1u] ? StateRef::make_node3(sn.step.anc_v[t + 1u]) : cursor_ref(sn.ct_before, t + 1u));
    };
    auto push_survivor = [&](const RgItem& ev_in, const StateRef& nxt_ref, uint8_t nxt_z, const Cursor* nxt_mc, uint32_t nxt_pos) __attribute__((always_inline)) {
      RgItem nev = ev_in;
      nev.t = uint8_t(ev_in.t + 1u); nev.c0_ref = nxt_ref; nev.c0_zero = nxt_z;
      auto& q_dst = (nxt_pos < blk_end) ? rg_nxt : rg_carry;
      auto& mc_dst = (nxt_pos < blk_end) ? rg_mc_nxt : rg_mc_carry;
      if (nev.sh > 1u) { nev.multi_off = uint32_t(mc_dst.size()); mc_dst.insert(mc_dst.end(), nxt_mc, nxt_mc + nev.sh); }
      q_dst.push_back(nev);
    };
    auto finish_rg_sh1 = [&](const RgItem& ev, const RgPosSnap& sn, uint32_t t, uint32_t eval_pos,
                             const Affine& up_upper, const StateRef& nxt_ref, Affine bl, uint8_t t0_flags = 0u) __attribute__((always_inline)) {
      const bool orig_surv = sn.l_after > t + 1u;
      if (t + 1u < kDeleteHorizon && sn.has_next && (orig_surv || nxt_ref.valid()))
        push_survivor(ev, nxt_ref, uint8_t(!nxt_ref.valid()), nullptr, eval_pos + 1u);
      Affine ch = up_upper;
      if (!t && __builtin_expect((t0_flags & CandHot::kT0MergeValid) != 0 && sn.step.f1_row.total != 0u, 0))
        try_t0_merge<true, kDeleteHorizon>(splits, stats, ftc, ch, ev.cid, sn.step, 1u, nxt_ref.valid(), sn.w);
      ch.append(bl.direct, bl.keep);
      add_rg(ev, sn, ch, t);
    };
    auto finish_zero_rg = [&](const RgItem& ev, const RgPosSnap& sn, uint32_t t, uint32_t sh, const Cursor* cursors, uint32_t eval_pos) __attribute__((always_inline)) {
      if (sn.ct_before.l <= t) return;
      const auto up = sn.step.upper_at(t);
      Affine ch = (sh == 1u) ? up.upper : sn.step.upper2_at(t);
      if (ev.alive && up.wdeg) {
        if (sh == 2u) append_wdeg(ch, t + 3u, up.wdeg, up.wz);
        append_wdeg(ch, t + 2u, up.wdeg, up.wz);
      }
      const bool orig_surv = sn.l_after > t + 1u;
      if (t + 1u < kDeleteHorizon && sn.has_next && orig_surv) push_survivor(ev, StateRef{}, uint8_t(sh == 1u), cursors, eval_pos + 1u);
      add_rg(ev, sn, ch, t);
    };
    auto run_sh1_bridge = [&](const RgItem& ev, const RgPosSnap& sn, uint32_t t, const StateRef& wc_ref, bool use_r1,
                              uint32_t a_last, bool use_rl_vi, const ContInfo* ci_rl, uint8_t t0_flags) __attribute__((always_inline)) {
      const uint32_t m_dep = t + 1u;
      const auto up = sn.step.upper_at(t);
      Cursor next_c{};
      const Affine bl = del_bridge_layer(stats, exact_cursor(ev.c0_ref, m_dep), wc_ref, m_dep, t, sn.w, ev.alive ? up.wdeg : 0u, ev.alive && up.wz,
        memo, &next_c, ev.rw_vi, !t, false, use_r1 ? a_last : UINT32_MAX, use_r1 ? ev.w : UINT32_MAX,
        use_rl_vi ? ev.rlast_vi : UINT32_MAX, use_rl_vi, use_r1 ? splits.rw_bloom[ev.cid] : UINT64_MAX, ci_rl, &ftc);
      finish_rg_sh1(ev, sn, t, ev.pos + m_dep, up.upper, ref_of_cursor(next_c), bl, t0_flags);
    };
    struct T0Rec {
      ContInfo ci; const ExclNode* na; IdxT rw_node; uint32_t a_last; BridgeDelta first0; uint8_t flags, fb;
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
        const Affine bl = finish_bridge_n3_impl(stats, ev.c0_ref, ci, ed, na,
          {wc_ref, m_dep, t, sn.w, wdeg, ev.alive && up.wz, memo, ev.rw_vi, kIsT0, a_last_t0, kIsT0 ? ev.w : UINT32_MAX,
           kIsT0 ? splits.rw_bloom[ev.cid] : UINT64_MAX, &ftc, nullptr});
        finish_rg_sh1(ev, sn, t, ev.pos + m_dep, up.upper, ed.dst, bl, kIsT0 ? r0->flags : 0u);
      }
    };
    BatchStepKernel<PF, 256u> rg_ker{*this, stats, ftc};
    while (!rg_q.empty()) {
      b_n3_t0.clear(); b_n3_t1p.clear(); b_lp2.clear(); b_multi.clear();
      for (uint32_t qi = 0u, nq = uint32_t(rg_q.size()); qi < nq; ++qi) {
        const RgItem& ev = rg_q[qi];
        const uint32_t t = uint32_t(ev.t), sh = uint32_t(ev.sh), eval_pos = ev.pos + 1u + t;
        const RgPosSnap& sn = rg_snaps[eval_pos - blk_beg];
        if (ev.w == sn.w) continue;
        if (sh == 1u) {
          if (ev.c0_zero) { finish_zero_rg(ev, sn, t, 1u, nullptr, eval_pos); continue; }
          if (sn.ct_before.l <= t && !ev.c0_ref) continue;
          (ev.c0_ref.kind == StateRef::Node3 ? (!t ? b_n3_t0 : b_n3_t1p) : b_lp2).push_back(qi);
        } else {
          const Cursor* cs = rg_mc_cur.data() + ev.multi_off;
          if (sh == 2u && !cs[0].l && !cs[1].l) { finish_zero_rg(ev, sn, t, 2u, cs, eval_pos); continue; }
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
              raw_dst[bi] = IdxT(0); lc_arr[bi] = 0u;
              const ExclNode* na = (ev.rlast_vi != UINT32_MAX) ? &ex.nodes[ev.rlast_vi] : nullptr;
              const ContInfo ci = (!na && ch_ev.r_last_deg > 0u) ? ContInfo{ch_ev.r_last_row, ch_ev.r_last_deg} : stats.node_cont_n3(ev.c0_ref.a, 1u, na);
              const uint8_t fb = uint8_t(ci.row.total && ((ci.degree == 1u && m.node_is_inline(size_t(ev.c0_ref.a))) || ch_ev.a_last >= m.V));
              rec[bi] = {ci, na, ch_ev.rw_node, ch_ev.a_last, ch_ev.first0_bd(), ch_ev.flags, fb};
              if (ci.row.total && !fb) {
                r1_map[n_r1] = bi; r1_u[n_r1] = ch_ev.a_last; r1_v[n_r1] = ev.c0_ref.a;
                r1_y[n_r1++] = rg_snaps[ev.pos + 1u - blk_beg].w;
              }
            });
          if (n_r1) {
            IdxT r1_dst[kC];
            uint32_t r1_cs1[kC];
            batch_r1_fwd(r1_u, r1_v, r1_y, n_r1, r1_dst, r1_cs1);
            for (uint32_t ri = 0u; ri < n_r1; ++ri) { raw_dst[r1_map[ri]] = r1_dst[ri]; lc_arr[r1_map[ri]] = cs1_to_lc(1u, r1_cs1[ri]); }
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
            bool active = sn.ct_before.l > t;
            for (uint32_t j = 0u; j < sh && !active; ++j) active = (cs[j].l != 0u);
            if (!active) return;
            const bool more = (t + 1u < kDeleteHorizon) && sn.has_next;
            const bool orig_surv = sn.l_after > t + 1u;
            Affine ch;
            if (!t) memo.first = splits.first.data() + splits.offsets[ev.cid];
            if (sh == 2u) {
              Cursor next_cs[2]{};
              ch = eval_rg_sh2<true, kDeleteHorizon>(splits, stats, ftc, memo, ev, sn.step, sn.ct_before, cs, sn.w, t, next_cs);
              if (more && (orig_surv || next_cs[0].l || next_cs[1].l)) push_survivor(ev, StateRef{}, 0u, next_cs, eval_pos + 1u);
            } else {
              ch = del_score_restored(stats, sn.ct_before, cs, sh, sn.w, t, splits.root[ev.cid], ev.alive, memo);
              if (more) {
                bool any_c = false;
                for (uint32_t j = 0u; j < sh; ++j) if (cs[j].l) { extend_exact(stats, cs[j], sn.w); any_c |= (cs[j].l != 0u); }
                if (orig_surv || any_c) push_survivor(ev, StateRef{}, 0u, cs, eval_pos + 1u);
              }
            }
            add_rg(ev, sn, ch, t);
          });
      }
      rg_q.swap(rg_nxt); rg_nxt.clear();
      rg_mc_cur.swap(rg_mc_nxt); rg_mc_nxt.clear();
    }
  }

  template <bool LOO> [[gnu::always_inline]] inline uint32_t cstar_ref_loo(const FastStats<LOO>& stats, LinkT k, const StateRef& r) const {
    if (!r) return 0u;
    if constexpr (!LOO) return uint32_t(stats.cstar_ref(k, r, nullptr));
    else {
      const ExclNode* nd = nullptr;
      if (!stats.alive_ref(r, &nd)) return 0u;
      return uint32_t(stats.cstar_ref(k, r, nd));
    }
  }

  template <bool LOO> [[gnu::always_inline]] inline uint64_t occ_ref_loo(const FastStats<LOO>& stats, const StateRef& r) const {
    if (!r) return 0ULL;
    if (r.kind == StateRef::Node3) {
      const uint64_t o = uint64_t(m.node_occ(size_t(r.a)));
      if constexpr (LOO) {
        if (const ExclNode* nd = stats.find_excl(r.a)) {
          const uint64_t lost = uint64_t(nd->occ_e);
          return o > lost ? o - lost : 0ULL;
        }
      }
      return o;
    }
    if (r.kind == StateRef::Pair2) {
      return uint64_t(stats.live_leaf(size_t(r.a))) + uint64_t(stats.live_leaf(size_t(r.b)));
    }
    return uint64_t(stats.live_leaf(size_t(r.a)));
  }

  struct GenFold { uint64_t hits, continuations; };

  template <bool LOO> inline GenFold gen_fold(const FastStats<LOO>& stats, const GenRuleMeta& gm, FoldTotals totals) const {
    uint64_t hits = gm.H_nonov;
    if constexpr (LOO) {
      hits = occ_ref_loo(stats, gm.S_src);
      if (hits && gm.can_ov) hits = std::max<uint64_t>(1, uint64_t(std::llround(double(hits) * gm.ov_ratio)));
    }
    if (!hits) return {0, totals.continuations};
    return {hits, uint64_t(std::max<int64_t>(1, int64_t(totals.continuations) + gm.dT_est))};
  }

  template <bool LOO> void gen_score_match(
      const FastStats<LOO>& stats, const Cursor& st, uint32_t pos, const GenRuleMeta& gm,
      FoldTotals totals, bool consec_match,
      FastTransCache<IdxT>* ftc, Prediction* out_preds) const {
    const auto [F_loo, tot_c1_new] = gen_fold(stats, gm, totals);
    uint32_t cs_src_loo = F_loo ? cstar_ref_loo(stats, LinkT(gm.p - 1u), gm.S_src) : 0u;
    if (gm.can_ov && uint64_t(cs_src_loo) > F_loo) cs_src_loo = uint32_t(F_loo);
    const int64_t dN_loo = int64_t(int32_t(gm.q) - int32_t(gm.p)) * int64_t(F_loo);
    const double N_new = double(std::max<int64_t>(0, int64_t(totals.tokens) + dN_loo));
    const uint32_t s0 = gm.src[0], b0 = gm.dst[0];
    const int32_t consec_shift = (consec_match && gm.p >= 2u) ? (int32_t(gm.q) - int32_t(gm.p)) : 0;

    for (uint32_t j = 0u; j < gm.q; ++j) {
      const uint32_t piece = gm.dst[j];
      if (pos == 0u && j == 0u) {
        const double c_base = (piece < m.V) ? double(stats.occ_root(m.root_trans[piece])) : 0.0;
        const double c_new = std::max(0.0, c_base + double(gm.dst_freq[0].net) * double(F_loo));
        out_preds[0] = {empirical_base_v(c_new, N_new, gm.V_eff), 1.0, 1.0};
        continue;
      }
      Affine chain;
      double b_ref_tot = 1.0;
      auto interval = [&](uint32_t deg, bool hit, uint32_t lo, uint32_t hi) {
        if (deg && lo <= hi) {
          chain.append_interval(m.discounts.product(lo, hi, Discounts::rbin(deg)), deg, hit);
          b_ref_tot *= bref_unif(lo, hi);
        }
      };

      if (j == 0u) {
        uint32_t k = st.l;
        IdxT cur = st.v3;
        const uint32_t min_k = (consec_match && gm.p >= 2u) ? uint32_t(gm.p) : 1u;
        if (st.in_leaf && k > st.l2 && k >= min_k) {
          const uint32_t lo_k = std::max<uint32_t>(st.l2 + 1u, min_k);
          const size_t start = st.leaf_pos + 1;
          if (stats.live_leaf(st.leaf_pos) && start < m.corpus_len) {
            const uint32_t nxt = m.corpus_at(start);
            if (nxt < m.V) {
              const bool hit_src = (start + gm.p <= m.corpus_len && m.slice_equals(start, gm.src, gm.p));
              const bool hit_b0 = (piece < m.V && nxt == piece);
              const bool hit_new = gm.s0_eq_b0 ? (nxt == s0) : (hit_src || hit_b0);
              const uint32_t lo_e = uint32_t(std::max<int32_t>(1, int32_t(lo_k) + consec_shift));
              const uint32_t hi_e = uint32_t(std::max<int32_t>(1, int32_t(k) + consec_shift));
              interval(1u, hit_new, lo_e, hi_e);
            }
          }
          k = st.l2;
        }
        if (st.in_p2 && k > st.l3 && k >= min_k) {
          const uint32_t floor = std::max<uint32_t>(st.l3, min_k - 1u);
          const size_t pa = st.p2_a, pb = st.p2_b;
          const bool longest = (pa < size_t(k) || pb < size_t(k) || m.corpus_at(pa - size_t(k)) != m.corpus_at(pb - size_t(k)));
          const uint32_t hi = k - uint32_t(longest);
          const StateRef p2r = StateRef::make_p2(pa, pb);
          const StateRef d_s0 = stats.next_ref(p2r, s0, nullptr, ftc);
          const StateRef d_src = d_s0 ? ((gm.p == 1u) ? d_s0 : stats.walk_ref(d_s0, gm.src + 1u, gm.p - 1u, ftc)) : StateRef{};
          const uint64_t o_s0 = occ_ref_loo(stats, d_s0);
          uint64_t o_src = occ_ref_loo(stats, d_src);
          if (gm.can_ov && o_src > 1ULL) o_src = std::max<uint64_t>(1ULL, uint64_t(std::llround(double(o_src) * gm.ov_ratio)));
          const StateRef d_b0 = (piece < m.V) ? (gm.s0_eq_b0 ? d_s0 : stats.next_ref(p2r, piece, nullptr, ftc)) : StateRef{};
          if (longest) {
            const auto ci = stats.node_cont(p2r, k);
            Row r = ci.row;
            const uint32_t c_s0 = cstar_ref_loo(stats, LinkT(k), d_s0);
            uint32_t c_src = cstar_ref_loo(stats, LinkT(k + gm.p - 1u), d_src);
            if (gm.can_ov && uint64_t(c_src) > o_src) c_src = uint32_t(o_src);
            uint32_t c_tgt = c_s0;
            if (!gm.s0_eq_b0) {
              const uint32_t c_rem = rem_cstar(c_s0, o_s0, o_src, c_src);
              const uint32_t c_b0_old = cstar_ref_loo(stats, LinkT(k), d_b0);
              const uint32_t pop = cstar_ref_loo(stats, LinkT(k - 1u), p2r);
              const uint32_t ov = (c_b0_old && c_src) ? est_cap(c_b0_old, c_src, std::max(pop, 1u)) : 0u;
              c_tgt = c_b0_old + c_src - ov;
              if (c_s0) r.remove(c_s0);
              if (c_rem) r.add(c_rem);
              if (c_b0_old) r.remove(c_b0_old);
              if (c_tgt) r.add(c_tgt);
            }
            if (r.total) {
              const uint32_t k_e = uint32_t(std::max<int32_t>(1, int32_t(k) + consec_shift));
              r.append_to(chain, c_tgt, m.discounts.at(k_e + 1u, Discounts::rbin(r.total)));
              b_ref_tot *= bref_cont(r.b[0], r.b[1], r.b[2], fast_inv_count(r.total));
            }
          }
          if (hi > floor) {
            uint32_t deg = stats.node_cont(p2r, hi).degree;
            const bool hit_s0 = d_s0.valid(), s0_dies = (o_s0 > 0ULL && o_src >= o_s0);
            const bool hit_b0_old = d_b0.valid(), hit_b0_new = gm.s0_eq_b0 ? hit_s0 : (hit_b0_old || d_src.valid());
            if (!gm.s0_eq_b0) {
              if (s0_dies && deg > 0u) --deg;
              if (hit_b0_new && !hit_b0_old) ++deg;
            }
            const uint32_t lo_e = uint32_t(std::max<int32_t>(1, int32_t(floor + 1u) + consec_shift));
            const uint32_t hi_e = uint32_t(std::max<int32_t>(1, int32_t(hi) + consec_shift));
            interval(deg, hit_b0_new, lo_e, hi_e);
          }
          k = st.l3;
        }
        while (k >= min_k && cur) {
          const IdxT link = static_cast<IdxT>(m.node_link(size_t(cur)));
          const uint32_t floor_raw = uint32_t(m.node_len(size_t(link)));
          const uint32_t floor = std::max<uint32_t>(floor_raw, min_k - 1u);
          const bool longest = (uint32_t(m.node_len(size_t(cur))) == k);
          const uint32_t hi = k - uint32_t(longest);
          const StateRef cr = StateRef::make_node3(cur);
          const StateRef d_s0 = stats.next_ref(cr, s0, nullptr, ftc);
          const StateRef d_src = d_s0 ? ((gm.p == 1u) ? d_s0 : stats.walk_ref(d_s0, gm.src + 1u, gm.p - 1u, ftc)) : StateRef{};
          const uint64_t o_s0 = occ_ref_loo(stats, d_s0);
          uint64_t o_src = occ_ref_loo(stats, d_src);
          if (gm.can_ov && o_src > 1ULL) o_src = std::max<uint64_t>(1ULL, uint64_t(std::llround(double(o_src) * gm.ov_ratio)));
          const StateRef d_b0 = (piece < m.V) ? (gm.s0_eq_b0 ? d_s0 : stats.next_ref(cr, piece, nullptr, ftc)) : StateRef{};
          if (longest) {
            const auto ci = stats.node_cont_n3(cur, k, stats.find_excl(cur));
            Row r = ci.row;
            const uint32_t c_s0 = cstar_ref_loo(stats, LinkT(k), d_s0);
            uint32_t c_src = cstar_ref_loo(stats, LinkT(k + gm.p - 1u), d_src);
            if (gm.can_ov && uint64_t(c_src) > o_src) c_src = uint32_t(o_src);
            uint32_t c_tgt = c_s0;
            if (!gm.s0_eq_b0) {
              const uint32_t c_rem = rem_cstar(c_s0, o_s0, o_src, c_src);
              const uint32_t c_b0_old = cstar_ref_loo(stats, LinkT(k), d_b0);
              const uint32_t pop = std::max<uint32_t>(1u, cstar_ref_loo(stats, LinkT(k - 1u), cr));
              const uint32_t ov = (c_b0_old && c_src) ? est_cap(c_b0_old, c_src, pop) : 0u;
              c_tgt = c_b0_old + c_src - ov;
              if (c_s0) r.remove(c_s0);
              if (c_rem) r.add(c_rem);
              if (c_b0_old) r.remove(c_b0_old);
              if (c_tgt) r.add(c_tgt);
            }
            if (r.total) {
              const uint32_t k_e = uint32_t(std::max<int32_t>(1, int32_t(k) + consec_shift));
              Affine lay = r.layer(c_tgt, m.discounts.at(k_e + 1u, Discounts::rbin(r.total)));
              b_ref_tot *= bref_cont(r.b[0], r.b[1], r.b[2], fast_inv_count(r.total));
              chain.append(lay.direct, lay.keep);
            }
          }
          if (hi > floor) {
            uint32_t deg = stats.node_cont_n3(cur, hi, stats.find_excl(cur)).degree;
            const bool hit_s0 = d_s0.valid(), s0_dies = (o_s0 > 0ULL && o_src >= o_s0);
            const bool hit_b0_old = d_b0.valid(), hit_b0_new = gm.s0_eq_b0 ? hit_s0 : (hit_b0_old || d_src.valid());
            if (!gm.s0_eq_b0) {
              if (s0_dies && deg > 0u) --deg;
              if (hit_b0_new && !hit_b0_old) ++deg;
            }
            const uint32_t lo_e = uint32_t(std::max<int32_t>(1, int32_t(floor + 1u) + consec_shift));
            const uint32_t hi_e = uint32_t(std::max<int32_t>(1, int32_t(hi) + consec_shift));
            interval(deg, hit_b0_new, lo_e, hi_e);
          }
          cur = link;
          k = floor_raw;
        }
        uint32_t c_b0_base = 0u;
        if (piece >= m.V) {
          c_b0_base = cs_src_loo;
          if (F_loo > 0ULL) {
            for (uint32_t r = 1u; r < gm.q; ++r) {
              if (gm.dst[r] != piece) continue;
              bool dup_p = false;
              for (uint32_t q2 = 1u; q2 < r; ++q2) if (gm.dst[q2] == piece && gm.dst[q2 - 1u] == gm.dst[r - 1u]) { dup_p = true; break; }
              if (!dup_p) ++c_b0_base;
            }
          }
        } else {
          c_b0_base = stats.root_continuations(piece);
          if (!gm.s0_eq_b0 && cs_src_loo > 0u) {
            const uint32_t ov = est_cap(c_b0_base, cs_src_loo, stats.active_vocab());
            c_b0_base += cs_src_loo - ov;
          }
        }
        const double q0 = continuation_base_v(c_b0_base, tot_c1_new, gm.V_eff);
        out_preds[0] = {chain.apply(q0), chain.keep, b_ref_tot};
      } else {
        // j >= 1 (gm.q >= 2): predict gm.dst[j] given [h_left, dst[0..j-1]]
        bool pref_in_v = true;
        for (uint32_t r = 0u; r < j; ++r) if (gm.dst[r] >= m.V) { pref_in_v = false; break; }
        uint32_t k = st.l;
        IdxT cur = st.v3;
        const uint32_t min_k = (consec_match && gm.p >= 2u) ? uint32_t(gm.p) : 1u;
        auto append_ext = [&](const StateRef& node, uint32_t depth_k, uint32_t c_inc) {
          const StateRef dst_pref = (pref_in_v && node) ? stats.walk_ref(node, gm.dst, j, ftc) : StateRef{};
          const uint32_t k_e = uint32_t(std::max<int32_t>(1, int32_t(depth_k + j) + consec_shift));
          if (!dst_pref) {
            if (c_inc) {
              Row r{};
              r.add(c_inc);
              r.append_to(chain, c_inc, m.discounts.at(k_e + 1u, Discounts::rbin(c_inc)));
              b_ref_tot *= bref_cont(r.b[0], r.b[1], r.b[2], fast_inv_count(r.total));
            }
            return;
          }
          const auto ci = stats.node_cont(dst_pref, depth_k + j);
          const uint32_t c_old = (piece < m.V) ? stats.edge(dst_pref, depth_k + j, piece, true, ftc).count : 0u;
          const uint32_t ov = (c_old && c_inc) ? est_cap(c_old, c_inc, std::max<uint32_t>(1u, cstar_ref_loo(stats, LinkT(depth_k + j - 1u), dst_pref))) : 0u;
          const uint32_t merged = c_old + c_inc - ov;
          Row r = ci.row;
          r.merge_replace(c_old, 0u, merged);
          if (r.total) {
            r.append_to(chain, merged, m.discounts.at(k_e + 1u, Discounts::rbin(r.total)));
            b_ref_tot *= bref_cont(r.b[0], r.b[1], r.b[2], fast_inv_count(r.total));
          }
        };
        if (st.in_leaf && k > st.l2 && k >= min_k) {
          const size_t start = st.leaf_pos + 1;
          if (stats.live_leaf(st.leaf_pos) && start < m.corpus_len) {
            const bool hit_src = (start + gm.p <= m.corpus_len && m.slice_equals(start, gm.src, gm.p));
            const uint32_t nxt = (pref_in_v && start + j < m.corpus_len && m.slice_equals(start, gm.dst, j)) ? m.corpus_at(start + j) : m.V;
            if (hit_src || nxt < m.V) {
              const uint32_t lo_k = std::max<uint32_t>(st.l2 + 1u, min_k);
              const uint32_t lo_e = uint32_t(std::max<int32_t>(1, int32_t(lo_k + j) + consec_shift));
              const uint32_t hi_e = uint32_t(std::max<int32_t>(1, int32_t(k + j) + consec_shift));
              interval(1u + uint32_t(hit_src && nxt < m.V && nxt != piece), hit_src || (piece < m.V && nxt == piece), lo_e, hi_e);
            }
          }
          k = st.l2;
        }
        if (st.in_p2 && k > st.l3 && k >= min_k) {
          const uint32_t floor = std::max<uint32_t>(st.l3, min_k - 1u);
          const size_t pa = st.p2_a, pb = st.p2_b;
          const bool longest = (pa < size_t(k) || pb < size_t(k) || m.corpus_at(pa - size_t(k)) != m.corpus_at(pb - size_t(k)));
          const uint32_t hi = k - uint32_t(longest);
          const StateRef p2r = StateRef::make_p2(pa, pb);
          const StateRef d_src = stats.walk_ref(p2r, gm.src, gm.p, ftc);
          uint32_t c_src = cstar_ref_loo(stats, LinkT(k + gm.p - 1u), d_src);
          if (gm.can_ov && c_src > 1u) c_src = uint32_t(std::max<int64_t>(1, std::llround(double(c_src) * gm.ov_ratio)));
          if (longest && (c_src || pref_in_v)) append_ext(p2r, k, c_src);
          if (hi > floor && c_src) {
            const uint32_t lo_e = uint32_t(std::max<int32_t>(1, int32_t(floor + 1u + j) + consec_shift));
            const uint32_t hi_e = uint32_t(std::max<int32_t>(1, int32_t(hi + j) + consec_shift));
            interval(1u, true, lo_e, hi_e);
          }
          k = st.l3;
        }
        while (k >= min_k && cur) {
          const IdxT link = static_cast<IdxT>(m.node_link(size_t(cur)));
          const uint32_t floor_raw = uint32_t(m.node_len(size_t(link)));
          const uint32_t floor = std::max<uint32_t>(floor_raw, min_k - 1u);
          const bool longest = (uint32_t(m.node_len(size_t(cur))) == k);
          const uint32_t hi = k - uint32_t(longest);
          const StateRef cr = StateRef::make_node3(cur);
          const StateRef d_src = stats.walk_ref(cr, gm.src, gm.p, ftc);
          uint32_t c_src = cstar_ref_loo(stats, LinkT(k + gm.p - 1u), d_src);
          if (gm.can_ov && c_src > 1u) c_src = uint32_t(std::max<int64_t>(1, std::llround(double(c_src) * gm.ov_ratio)));
          if (longest && (c_src || pref_in_v)) append_ext(cr, k, c_src);
          if (hi > floor && (c_src || pref_in_v)) {
            const StateRef dp = pref_in_v ? stats.walk_ref(cr, gm.dst, j, ftc) : StateRef{};
            const bool hit_dp = dp && (piece < m.V) && stats.next_ref(dp, piece, nullptr, ftc).valid();
            const uint32_t deg = (dp ? stats.node_cont(dp, hi + j).degree : 0u) + uint32_t(c_src > 0u && !hit_dp);
            if (deg) {
              const uint32_t lo_e = uint32_t(std::max<int32_t>(1, int32_t(floor + 1u + j) + consec_shift));
              const uint32_t hi_e = uint32_t(std::max<int32_t>(1, int32_t(hi + j) + consec_shift));
              interval(deg, hit_dp || (c_src > 0u), lo_e, hi_e);
            }
          }
          cur = link;
          k = floor_raw;
        }
        // Internal dst layers: m_dep = j down to 1
        bool pair_alive_j = false;
        auto walk_from_root = [&](const uint32_t* s_ptr, uint32_t s_len) -> StateRef {
          if (!s_len || s_ptr[0] >= m.V) return {};
          const StateRef r0 = stats.live_dst(m.root_trans[s_ptr[0]]);
          return (s_len == 1u || !r0) ? r0 : stats.walk_ref(r0, s_ptr + 1u, s_len - 1u, ftc);
        };
        for (uint32_t m_dep = j; m_dep >= 1u; --m_dep) {
          const uint32_t inc = (m_dep == j) ? cs_src_loo : (F_loo > 0ULL ? 1u : 0u);
          bool sub_in_v = true;
          for (uint32_t r = j - m_dep; r < j; ++r) if (gm.dst[r] >= m.V) { sub_in_v = false; break; }
          const StateRef v_int = sub_in_v ? walk_from_root(gm.dst + (j - m_dep), m_dep) : StateRef{};
          if (!v_int) {
            if (inc) {
              Row r{};
              r.add(inc);
              r.append_to(chain, inc, m.discounts.at(m_dep + 1u, Discounts::rbin(inc)));
              b_ref_tot *= bref_cont(r.b[0], r.b[1], r.b[2], fast_inv_count(r.total));
            }
          } else {
            const auto ci = stats.node_cont(v_int, m_dep);
            const auto ed = (piece < m.V) ? stats.edge(v_int, m_dep, piece, true, ftc) : Edge{};
            if (m_dep == 1u) pair_alive_j = ed.dst.valid();
            const uint32_t ov = (ed.count && inc) ? ((m_dep < j) ? uint32_t(walk_from_root(gm.dst + (j - m_dep - 1u), m_dep + 2u).valid()) : est_cap(ed.count, inc, stats.active_vocab())) : 0u;
            const uint32_t merged = ed.count + inc - ov;
            Row r = ci.row;
            r.merge_replace(ed.count, 0u, merged);
            if (r.total) {
              r.append_to(chain, merged, m.discounts.at(m_dep + 1u, Discounts::rbin(r.total)));
              b_ref_tot *= bref_cont(r.b[0], r.b[1], r.b[2], fast_inv_count(r.total));
            }
          }
        }
        uint32_t c_bj_base = 0u;
        if (piece >= m.V) {
          c_bj_base = (piece == b0) ? cs_src_loo : 0u;
          if (F_loo > 0ULL) {
            for (uint32_t r = 1u; r < gm.q; ++r) {
              if (gm.dst[r] != piece) continue;
              bool dup_p = false;
              for (uint32_t q2 = 1u; q2 < r; ++q2) if (gm.dst[q2] == piece && gm.dst[q2 - 1u] == gm.dst[r - 1u]) { dup_p = true; break; }
              if (!dup_p) ++c_bj_base;
            }
          }
        } else {
          c_bj_base = stats.root_continuations(piece) + uint32_t(F_loo > 0ULL && !pair_alive_j);
        }
        const double q0 = continuation_base_v(c_bj_base, tot_c1_new, gm.V_eff);
        out_preds[j] = {chain.apply(q0), chain.keep, b_ref_tot};
      }
    }
  }

  template <bool LOO> Row merge_gen_rows(
      const FastStats<LOO>& stats, const StateRef& a, uint32_t da, Row ra, uint32_t ca,
      const StateRef& b, uint32_t db, Row rb, uint32_t cb) const {
    if (!ra.total) return rb;
    if (!rb.total) return ra;
    auto small = [&](const StateRef& r) { return r.kind != StateRef::Node3 || m.deg_non_sep(r.a) <= 16u; };
    Row out{};
    if (small(a) || small(b)) {
      out.total = ra.total + rb.total;
      for (unsigned j = 0; j < 3; ++j) out.b[j] = ra.b[j] + rb.b[j];
      this->common_followers_full(a, b, [&](uint32_t, const StateRef& x, const StateRef& z) {
        const uint32_t cx = cstar_ref_loo(stats, LinkT(da), x);
        const uint32_t cz = db ? cstar_ref_loo(stats, LinkT(db), z) : uint32_t(stats.alive_ref(z));
        if (cx && cz) out.merge_replace(cx, cz, cx + cz);
      });
      return out;
    }
    // Estimate only unobserved overlaps. Each original bucket entry can be paired once.
    ra.remove(ca);
    rb.remove(cb);
    uint32_t left = est_cap(ra.degree(), rb.degree(), stats.active_vocab());
    out.total = ra.total + rb.total;
    for (unsigned i = 0; i < 3 && left; ++i) {
      for (unsigned j = 0; j < 3 && left; ++j) {
        const uint32_t n = std::min({left, ra.b[i], rb.b[j]});
        ra.b[i] -= n;
        rb.b[j] -= n;
        out.b[std::min(2u, i + j + 1u)] += n;
        left -= n;
      }
    }
    for (unsigned j = 0; j < 3; ++j) out.b[j] += ra.b[j] + rb.b[j];
    out.add(ca + cb);
    return out;
  }

  template <bool LOO> Prediction gen_score_right(
      const FastStats<LOO>& stats, const Cursor& st, uint32_t i, uint32_t t, const GenRuleMeta& gm,
      FoldTotals totals, const uint32_t* doc, FastTransCache<IdxT>* ftc, bool& dst_survives) const {
    const uint32_t y = doc[i];
    const uint32_t src_dep = t + uint32_t(gm.p);
    const int32_t shift = int32_t(gm.q) - int32_t(gm.p);
    const auto fold = gen_fold(stats, gm, totals);
    dst_survives = false;
    Affine chain;
    double b_ref_tot = 1.0;
    auto interval = [&](uint32_t deg, bool hit, uint32_t lo, uint32_t hi) {
      if (deg && lo <= hi) {
        chain.append_interval(m.discounts.product(lo, hi, Discounts::rbin(deg)), deg, hit);
        b_ref_tot *= bref_unif(lo, hi);
      }
    };
    auto append_row = [&](const Row& r, uint32_t cy, uint32_t depth) {
      if (!r.total) return;
      r.append_to(chain, cy, m.discounts.at(depth + 1u, Discounts::rbin(r.total)));
      b_ref_tot *= bref_cont(r.b[0], r.b[1], r.b[2], fast_inv_count(r.total));
    };
    StateRef src{};
    ContInfo src_ci{};
    uint32_t src_cy = 0u;
    auto top_row = [&](const StateRef& ref, const ContInfo& ci, uint32_t cy, uint32_t depth) {
      if (depth == src_dep) { src = ref; src_ci = ci; src_cy = cy; }
      else append_row(ci.row, cy, uint32_t(int32_t(depth) + shift));
    };
    auto top_interval = [&](const StateRef& ref, uint32_t deg, bool hit, uint32_t lo, uint32_t hi) {
      if (lo == src_dep) {
        top_row(ref, {Row{deg, {deg, 0u, 0u}}, deg}, uint32_t(hit), lo);
        ++lo;
      }
      interval(deg, hit, uint32_t(int32_t(lo) + shift), uint32_t(int32_t(hi) + shift));
    };

    // Shift only depths strictly above the full source; merge the boundary once below.
    uint32_t k = st.l;
    IdxT cur = st.v3;
    if (st.in_leaf && k > st.l2) {
      if (k >= src_dep) {
        const uint32_t lo = std::max<uint32_t>(st.l2 + 1u, src_dep);
        if (stats.live_leaf(st.leaf_pos) && st.leaf_pos + 1 < m.corpus_len) {
          const uint32_t nxt = m.corpus_at(st.leaf_pos + 1);
          if (nxt < m.V) top_interval(StateRef::make_leaf(st.leaf_pos), 1u, nxt == y, lo, k);
        }
      }
      k = st.l2;
    }
    if (st.in_p2 && k > st.l3) {
      const size_t pa = st.p2_a, pb = st.p2_b;
      const bool longest = (pa < size_t(k) || pb < size_t(k) || m.corpus_at(pa - size_t(k)) != m.corpus_at(pb - size_t(k)));
      const uint32_t hi = k - uint32_t(longest);
      const StateRef p2r = StateRef::make_p2(pa, pb);
      if (k >= src_dep) {
        if (longest) {
          const auto ci = stats.node_cont(p2r, k);
          const uint32_t cy = stats.edge(p2r, k, y, true, ftc).count;
          top_row(p2r, ci, cy, k);
        }
        const uint32_t lo = std::max<uint32_t>(st.l3 + 1u, src_dep);
        if (hi >= lo) {
          const uint32_t deg = stats.node_cont(p2r, hi).degree;
          const bool hit = stats.next_ref(p2r, y, nullptr, ftc).valid();
          top_interval(p2r, deg, hit, lo, hi);
        }
      }
      k = st.l3;
    }
    while (k >= src_dep && cur) {
      const IdxT link = static_cast<IdxT>(m.node_link(size_t(cur)));
      const uint32_t floor = uint32_t(m.node_len(size_t(link)));
      const bool longest = (uint32_t(m.node_len(size_t(cur))) == k);
      const uint32_t hi = k - uint32_t(longest);
      const ExclNode* nd = stats.find_excl(cur);
      const StateRef cr = StateRef::make_node3(cur);
      const auto ed = stats.edge(cr, k, y, longest, ftc);
      if (longest) top_row(cr, stats.node_cont_n3(cur, k, nd), ed.count, k);
      const uint32_t lo = std::max<uint32_t>(floor + 1u, src_dep);
      if (hi >= lo) top_interval(cr, stats.node_cont_n3(cur, hi, nd).degree, ed.dst.valid(), lo, hi);
      if (floor < src_dep) {
        // Don't drop cur yet if floor < t (cur itself may span down into [1, t]!)
        if (floor < t) { k = t; break; }
        cur = link;
        k = floor;
        break;
      }
      cur = link;
      k = floor;
    }

    // Proper suffixes receive one vote per source follower; the full target receives the source row.
    auto append_dst = [&](uint32_t s, StateRef dst) {
      const uint32_t depth = t + s;
      const bool full = s == gm.q;
      const uint32_t deg = src_ci.degree;
      const Row incoming = full ? src_ci.row : Row{deg, {deg, 0u, 0u}};
      const uint32_t cy = full ? src_cy : uint32_t(src_cy != 0u);
      if (gm.shared_tail == gm.p && s > gm.p) dst = {};
      dst = stats.live_ref(dst);
      if (dst && t) dst = stats.walk_ref(dst, doc + (i - t), t, ftc);
      if (!dst) return append_row(incoming, cy, depth);
      const Row base = stats.node_cont(dst, depth).row;
      const auto ed = stats.edge(dst, depth, y, true, ftc);
      const uint32_t old = ed.count;
      if (s == 1u) dst_survives = ed.dst.valid();
      if (s <= gm.shared_tail) return append_row(base, old, depth);
      const Row merged = merge_gen_rows(stats, dst, depth, base, old, src, full ? src_dep : 0u, incoming, cy);
      append_row(merged, old + cy, depth);
    };
    append_dst(gm.q, gm.dst_full);
    for (uint32_t s = std::min<uint32_t>(gm.q - 1u, kMaxB); s; --s) append_dst(s, gm.dst_suf[s - 1u]);

    // 3. Bottom layers: 1 <= d <= t (strictly after the match)
    if (t >= 1u) {
      // Advance down to k <= t
      if (st.in_leaf && st.l2 < t) {
        const uint32_t hi_l = std::min<uint32_t>(st.l, t);
        if (hi_l > st.l2 && stats.live_leaf(st.leaf_pos) && st.leaf_pos + 1 < m.corpus_len) {
          const uint32_t nxt = m.corpus_at(st.leaf_pos + 1);
          if (nxt < m.V) interval(1u, nxt == y, st.l2 + 1u, hi_l);
        }
      }
      if (st.in_p2 && st.l3 < t) {
        const uint32_t hi_p = std::min<uint32_t>(st.l2, t);
        if (hi_p > st.l3) {
          const StateRef p2r = StateRef::make_p2(st.p2_a, st.p2_b);
          const uint32_t deg = stats.node_cont(p2r, hi_p).degree;
          const bool hit = stats.next_ref(p2r, y, nullptr, ftc).valid();
          interval(deg, hit, st.l3 + 1u, hi_p);
        }
      }
      while (cur && uint32_t(m.node_len(size_t(cur))) > t) {
        const IdxT link = static_cast<IdxT>(m.node_link(size_t(cur)));
        if (uint32_t(m.node_len(size_t(link))) < t) { k = t; break; }
        cur = link;
        k = uint32_t(m.node_len(size_t(cur)));
      }
      if (k > t) k = t;
      while (k >= 1u && cur) {
        const IdxT link = static_cast<IdxT>(m.node_link(size_t(cur)));
        const uint32_t floor = uint32_t(m.node_len(size_t(link)));
        const bool longest = (uint32_t(m.node_len(size_t(cur))) == k);
        const uint32_t hi = k - uint32_t(longest);
        const ExclNode* nd = stats.find_excl(cur);
        const StateRef cr = StateRef::make_node3(cur);
        const auto ed = stats.edge(cr, k, y, longest, ftc);
        if (longest) {
          const auto ci = stats.node_cont_n3(cur, k, nd);
          if (ci.row.total) {
            Affine lay = ci.row.layer(ed.count, m.discounts.at(k + 1u, Discounts::rbin(ci.row.total)));
            b_ref_tot *= bref_cont(ci.row.b[0], ci.row.b[1], ci.row.b[2], fast_inv_count(ci.row.total));
            chain.append(lay.direct, lay.keep);
          }
        }
        if (hi > floor) {
          const uint32_t deg = stats.node_cont_n3(cur, hi, nd).degree;
          interval(deg, ed.dst.valid(), floor + 1u, hi);
        }
        cur = link;
        k = floor;
      }
    }

    // 4. Base d = 0
    uint32_t c_y = stats.root_continuations(y);
    if (t == 0u && fold.hits && !gm.sp_eq_bq) {
      const StateRef d_sy = stats.next_ref(gm.S_src, y, nullptr, ftc);
      const uint64_t o_sy = occ_ref_loo(stats, d_sy);
      const StateRef r_sp = stats.live_dst(m.root_trans[gm.src[gm.p - 1u]]);
      const StateRef d_vy = r_sp ? stats.next_ref(r_sp, y, nullptr, ftc) : StateRef{};
      const uint64_t o_vy = occ_ref_loo(stats, d_vy);
      const bool vy_dies = (o_vy > 0ULL && o_sy >= o_vy);
      const bool by_born = o_sy && !dst_survives;
      if (vy_dies && c_y > 0u) --c_y;
      if (by_born) ++c_y;
    }
    const double q0 = continuation_base_v(c_y, fold.continuations, gm.V_eff);
    return {chain.apply(q0), chain.keep, b_ref_tot};
  }

  template <bool LOO> struct AdjointDoc {
    const FastStats<LOO>& stats;
    uint32_t d;
    size_t beg;
    double invZ0, invZ_emp, prior_mass;
    struct Moments { double r1 = 0.0, r2 = 0.0, G_Nraw = 0.0, ae = 0.0; } sum{};
  };

  struct AdjointWriter {
    const PerturbTurboEngine& engine;
    LooCtx& ctx;
    WorkerOut& wk;
    const CM& m = engine.m;
    const DualRankBits& dual_rb = ctx.dual_rb;
    uint16_t* const leaf_alpha_ptr = ctx.leaf_edge_alpha.data();
    uint16_t* const p2_s0_ptr = ctx.p2_slot0.data(), *const p2_s1_ptr = ctx.p2_slot1.data();
    const TaggedSink<RowGradF, RowGradD> row_sink{ctx.row_grad.data(), ctx.hi_row_grad.data()};
    const TaggedSink<EdgeSlot12, EdgeSlotD> edge_sink{ctx.n3_edge_slot.data(), ctx.hi_n3_slot.data()};
    const bool use_raw_n3_cache = !ctx.sparse_mode && engine.E_out < UINT32_MAX;
    FastWriteCache<RowGradD, false, 4096, 256, IdxT> row1_cache;
    FastWriteCache<RowGradD, false, 8192, 256, IdxT> row2_cache;
    FastWriteCache<EdgeSlotD, true, 8192, 256, uint32_t> n3_raw_cache{use_raw_n3_cache};
    FastWriteCache<EdgeSlotD, false, 8192, 256, size_t> n3_edge_cache{!use_raw_n3_cache};

    struct SlotCacheEnt {
      IdxT v = 0;
      uint32_t w = UINT32_MAX;
      uint64_t es = UINT64_MAX;
    };
    std::vector<SlotCacheEnt> es_cache;
    struct EmitPend {
      IdxT v;
      uint32_t tok, tok_u;
      size_t cur_pos;
      uint64_t es;
      IdxT dst;
      EdgeSlotD delta;
      uint16_t h;
    };
    struct PendBuf {
      EmitPend d[256];
      uint32_t n = 0u;
    };
    PendBuf n3_buf, p2_buf, leaf_buf;

    AdjointWriter(const PerturbTurboEngine& engine, LooCtx& ctx, WorkerOut& wk)
        : engine(engine), ctx(ctx), wk(wk), es_cache(ctx.sparse_mode ? 0 : 4096) {}

    [[gnu::always_inline]] inline SlotCacheEnt& es_slot_ref(IdxT v, uint32_t tok) {
      return es_cache[((uint64_t(v) * 2654435761ULL) ^ (uint64_t(tok) * 2246822519ULL)) & 4095u];
    }
    [[gnu::always_inline]] inline void add_n3_slot(uint64_t es, const EdgeSlotD& delta) {
      if (__builtin_expect(use_raw_n3_cache, 1)) n3_raw_cache.add(uint32_t(es), delta, dual_rb, edge_sink, ctx.edge_locks);
      else n3_edge_cache.add(dual_rb.rank_n3(size_t(es)), delta, edge_sink, ctx.edge_locks);
    }

    template <int kKind> void drain_emit(PendBuf& pb) {
      if (!pb.n) return;
      constexpr uint32_t PF = 12u;
      EmitPend* buf = pb.d;
      uint32_t& cnt = pb.n;
      uint16_t need[256], h_a[256];
      uint64_t es_a[256], eb_arr[256], ee_arr[256];
      IdxT dst_a[256];
      size_t pos_a[256], ids[256];
      uint32_t bm_arr[256], n_need = 0u, valid = 0u;
      uint8_t sides[256];
      auto on_valid = [&](uint32_t bi, uint64_t es, IdxT dst, bool from_res) __attribute__((always_inline)) {
        if constexpr (kKind == 0) {
          es_slot_ref(buf[bi].v, buf[bi].tok) = {buf[bi].v, buf[bi].tok, es};
          add_n3_slot(es, buf[bi].delta);
        }
        else {
          es_a[valid] = es;
          h_a[valid] = buf[bi].h;
          if constexpr (kKind == 1) { dst_a[valid] = from_res ? dst : buf[bi].dst; pos_a[valid] = buf[bi].cur_pos; }
          ++valid;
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
        engine.template batch_bkt_edge_search<PF>(n_need, eb_arr, ee_arr, bm_arr, m.ea.has_bkt,
          [&](uint32_t j) { return buf[need[j]].tok; }, [](uint32_t) { return false; },
          [&](uint32_t j, uint64_t es, IdxT dst) { if (es != UINT64_MAX && !(es & CM::kInlineSlotFlag)) on_valid(need[j], es, dst, true); });
      }
      if constexpr (kKind != 0) {
        for_prefetched<PF>(valid,
          [&](uint32_t i) __attribute__((always_inline)) {
            dual_rb.prefetch(size_t(es_a[i]));
            if constexpr (kKind == 1) m.prefetch_p2(dst_a[i]);
          },
          [&](uint32_t i) __attribute__((always_inline)) {
            if constexpr (kKind == 1) {
              ids[i] = dual_rb.rank_p2(size_t(es_a[i]));
              sides[i] = uint8_t(pos_a[i] != size_t(m.p2_of(dst_a[i]).p0));
            }
            else ids[i] = dual_rb.rank_leaf(size_t(es_a[i]));
          });
        auto sptr = [&](uint32_t i) __attribute__((always_inline)) -> uint16_t* {
          return (kKind == 1 ? (sides[i] ? p2_s1_ptr : p2_s0_ptr) : leaf_alpha_ptr) + ids[i];
        };
        for_prefetched<PF>(valid, [&](uint32_t i) __attribute__((always_inline)) { __builtin_prefetch(sptr(i), 1, 0); },
                                  [&](uint32_t i) __attribute__((always_inline)) { *sptr(i) = h_a[i]; });
      }
      cnt = 0u;
    }
    template <int kKind> [[gnu::always_inline]] inline void push_pend(PendBuf& pb, const EmitPend& it) {
      pb.d[pb.n++] = it;
      if (pb.n == 256u) drain_emit<kKind>(pb);
    }
    [[gnu::always_inline]] inline bool lookup_hot1(uint32_t prev_w_tok, uint32_t tok_w, uint64_t& es, IdxT* out_dst) const {
      if (prev_w_tok >= m.V || !m.ea.active) return true;
      const uint16_t rid = m.ea.root_row_id[prev_w_tok], rw = m.ea.tok_rank[tok_w];
      if (rid >= m.ea.tab_rows || rw >= m.ea.tab_cols) return true;
      const uint64_t pk = m.ea.hot1_tab[(size_t(rid) << m.ea.tab_shift) + rw];
      if (!pk) return false;
      es = m.unpack_ht_slot(pk);
      if (out_dst) *out_dst = m.unpack_ht_dst(pk);
      return true;
    }

    template <typename Sparse> inline void emit_hot(Sparse sparse, const HotFrame& f, double p_in, double invP,
                                                   size_t cur_pos, uint32_t d, uint32_t tok_w, uint32_t prev_w_tok) {
      const double w_p = f.keep_before * invP, invT = fast_inv_count(f.tot), ra = w_p * f.a;
      if (!sparse || (f.active_mask & 1u)) {
        const IdxT rid = sparse ? static_cast<IdxT>(ctx.act_row_rb.rank(size_t(f.v))) : f.v;
        const double row_g = w_p * p_in * f.g;
        RowGradD row_gd{ra, row_g, ra * ra, row_g * row_g, ra * row_g, (ra + row_g) * invT,
                        f.sd > 0.0 ? (__builtin_expect(f.g < 1.0, 1) ? (w_p * p_in * invT) : (row_g / f.sd)) : 0.0};
        auto add_row = [&](auto& sink) {
          if (f.k == 1u) row1_cache.add(rid, row_gd, sink, ctx.row_locks);
          else row2_cache.add(rid, row_gd, sink, ctx.row_locks);
        };
        if (sparse) add_row(ctx.hi_row_grad);
        else add_row(row_sink);
      }
      if (f.is_inl || (sparse && !(f.active_mask & 2u))) return;
      constexpr double kFMax = double(std::numeric_limits<float>::max());
      const double alpha_d = w_p * invT;
      const float alpha_f = float(alpha_d < kFMax ? alpha_d : kFMax);
      auto n3_delta = [&]() {
        return f.c ? EdgeSlotD::make_shared(ra, ra * ra, alpha_d) : EdgeSlotD::make_zero(d, 1u, fast_log2_pos(1.0 + alpha_d));
      };
      auto packed_alpha = [&]() -> uint16_t {
        if (f.dst_kind == 1u) return f.c ? pack_bf16(float(ra)) : (f.same_doc_p2 ? pack_bf16(alpha_f) : 0u);
        return f.c ? 0u : pack_bf16(alpha_f);
      };
      if (sparse) {
        const uint64_t ev = ctx.sparse_edges.find(f.v, tok_w);
        if (ev == SparseEdgeMap::kMiss || (ev >> SparseEdgeMap::kKindShift) != f.dst_kind) return;
        const size_t sl = size_t(ev & SparseEdgeMap::kSlotMask);
        if (f.dst_kind == 0u) n3_edge_cache.add(sl, n3_delta(), ctx.hi_n3_slot, ctx.edge_locks);
        else if (const uint16_t h = packed_alpha()) {
          if (f.dst_kind == 1u) (cur_pos != size_t(m.p2_of(ctx.p2_dst_sparse[sl]).p0) ? p2_s1_ptr : p2_s0_ptr)[sl] = h;
          else if (f.dst_kind == 2u) leaf_alpha_ptr[sl] = h;
        }
        return;
      }
      const uint32_t tu = (f.k == 1u && prev_w_tok < m.V) ? prev_w_tok : UINT32_MAX;
      uint64_t es = UINT64_MAX;
      IdxT dst = IdxT(0);
      if (f.dst_kind == 0u) {
        const EdgeSlotD delta = n3_delta();
        if (f.k == 1u && !lookup_hot1(prev_w_tok, tok_w, es, nullptr)) return;
        if (es == UINT64_MAX) {
          const auto& ce = es_slot_ref(f.v, tok_w);
          if (ce.v == f.v && ce.w == tok_w) es = ce.es;
          else {
            push_pend<0>(n3_buf, {f.v, tok_w, tu, 0, UINT64_MAX, IdxT(0), delta, 0u});
            return;
          }
        }
        if (es != UINT64_MAX && !(es & CM::kInlineSlotFlag)) add_n3_slot(es, delta);
      } else {
        const uint16_t h = packed_alpha();
        if (!h || (f.k == 1u && !lookup_hot1(prev_w_tok, tok_w, es, f.dst_kind == 1u ? &dst : nullptr))) return;
        if (f.dst_kind == 1u) push_pend<1>(p2_buf, {f.v, tok_w, tu, cur_pos, es, dst, {}, h});
        else push_pend<2>(leaf_buf, {f.v, tok_w, tu, 0, es, IdxT(0), {}, h});
      }
    }

    struct Position { double rho, prior; };
    template <bool LOO, typename Sparse>
    [[gnu::always_inline]] inline Position record(
        Sparse sparse, AdjointDoc<LOO>& doc, uint32_t i, uint32_t w, uint32_t prev_w,
        const Prediction& pred, double base_p, uint64_t c_emp0,
        const CaptureBuf* cap, const doc_cache::QueryOut* qout = nullptr) {
      const auto record_zero = qout ? BaseZeroAcc::record<true> : BaseZeroAcc::record<false>;
      auto active = [&](const std::vector<uint64_t>& bits) { return !sparse || ((bits[w >> 6] >> (w & 63)) & 1ULL); };
      auto add = [](BaseWordGradD& g, double r) { g.R1 += r; g.R2 += r * r; };
      if (!i) {
        if (pred.p > 1e-300 && pred.p < 1.0) {
          doc.sum.G_Nraw = doc.invZ_emp * kInvLn2;
          const double ae = doc.invZ_emp / pred.p;
          if (c_emp0) {
            if constexpr (LOO) doc.sum.ae = ae;
            if (active(ctx.act_emp_bits)) add(wk.g_emp_num[w], double(c_emp0) * ae);
          } else if (active(ctx.act_emp_bits)) record_zero(ctx.emp_zero, ctx.caux_locks, w, doc.d, ae);
        }
        return {};
      }
      const double P = qout ? qout->P : pred.p;
      if (!(P > kProbFloor)) return {};
      const double invP = qout ? (pred.p > kProbFloor ? (qout->K_eff * qout->k_0) / P : 0.0) : 1.0 / P;
      double rho = 0.0, prior = 0.0;
      if (doc.prior_mass) {
        prior = doc.prior_mass * pred.backoff * invP;
        wk.prior.add(prior);
      }
      if (P >= 1.0 || (qout && !(invP > 0.0))) return {0.0, prior};
      if (doc.invZ0 > 0.0) {
        const uint32_t cs = doc.stats.root_continuations(w);
        const double a0 = (pred.backoff * (1.0 - kUnigramEps) * doc.invZ0) * invP;
        if (cs) {
          rho = double(cs) * a0;
          doc.sum.r1 += rho;
          doc.sum.r2 += rho * rho;
          if (active(ctx.act_base_bits)) add(wk.g_base_num[w], rho);
        } else if (active(ctx.act_base_bits)) record_zero(ctx.base_zero, ctx.caux_locks, w, doc.d, a0);
      }
      if (cap && cap->nf) {
        uint32_t fidx = cap->nf;
        double p_cur = base_p;
        for (int li = int(cap->nl) - 1; li >= 0; --li) {
          const double p_in = p_cur;
          p_cur = cap->layers[li].a + cap->layers[li].g * p_in;
          if (cap->frames[fidx - 1u].layer_idx == uint32_t(li)) {
            emit_hot(sparse, cap->frames[--fidx], p_in, invP, doc.beg + i, doc.d, w, prev_w);
            if (!fidx) break;
          }
        }
      }
      return {rho, prior};
    }

    void flush() {
      if (ctx.sparse_mode) {
        row1_cache.flush(ctx.hi_row_grad, ctx.row_locks);
        row2_cache.flush(ctx.hi_row_grad, ctx.row_locks);
        n3_edge_cache.flush(ctx.hi_n3_slot, ctx.edge_locks);
      } else {
        drain_emit<0>(n3_buf);
        row1_cache.flush(row_sink, ctx.row_locks);
        row2_cache.flush(row_sink, ctx.row_locks);
        if (use_raw_n3_cache) n3_raw_cache.flush(dual_rb, edge_sink, ctx.edge_locks);
        else n3_edge_cache.flush(edge_sink, ctx.edge_locks);
        drain_emit<1>(p2_buf);
        drain_emit<2>(leaf_buf);
      }
    }
  };

  void scan_corpus(LooCtx& ctx, double* out_gains) const {
    std::vector<WorkerOut> workers;
    BridgeBank bank;
    this->scan_corpus_pre(ctx, workers, bank);
    std::shared_lock<std::shared_mutex> rep_lk(m.rep_mu);
    const bool use_cached_rep = ctx.use_loo && m.has_cached_rep();
    if (ctx.use_cache) {
      if (ctx.use_loo) scan_corpus_cache<true>(ctx, workers, bank, use_cached_rep);
      else scan_corpus_cache<false>(ctx, workers, bank, use_cached_rep);
    } else if (ctx.sparse_mode) scan_corpus_local<true>(ctx, workers, bank, use_cached_rep);
    else scan_corpus_local<false>(ctx, workers, bank, use_cached_rep);
    rep_lk.unlock();
    this->scan_corpus_post(ctx, workers, bank, use_cached_rep, out_gains);
  }

  struct GenDocCand {
    uint32_t gid = 0, hits = 0, last_end = 0, left = 0, left2 = 0;
    bool doc0_hit = false;
    double gain = 0.0, r1 = 0.0, r2 = 0.0;
    BaseWordGradD local[2];
    ContinuationPrior prior{};

    void add_source(const GenRuleMeta& gm, uint32_t j, double rho, double pos_prior) {
      r1 += rho;
      r2 += rho * rho;
      if (gm.has_new_id) prior.add(pos_prior);
      if (j < 2u) {
        local[j].R1 += rho;
        local[j].R2 += rho * rho;
      }
    }
  };

  struct GenCacheCand : GenDocCand {
    uint32_t hits_done = 0, match_root = 0;
    double cut_g = 0.0, cut_u = 0.0;
    int32_t cut_delta = 0;

    void close_interval(const GenRuleMeta& gm, double before_g, double before_u) {
      if (!hits_done) return;
      this->gain += double(cut_delta) * (before_u - cut_u)
                  - double(int64_t(int32_t(gm.q) - int32_t(gm.p)) * int64_t(hits_done)) * (before_g - cut_g);
    }
  };

  template <bool Cache, bool LOO = true>
  struct GenDoc {
    using Cand = std::conditional_t<Cache, GenCacheCand, GenDocCand>;
    struct Window { uint32_t dci, t; };
    struct TokStat { double r1 = 0.0, r2 = 0.0; uint32_t occ = 0; };
    const GenIndex& gen;
    WorkerOut& wk;
    const uint32_t V;
    const uint32_t* doc = nullptr;
    uint32_t L = 0;
    FlatMap<uint32_t, 512> ids;
    std::vector<Cand> cands;
    std::vector<uint32_t> spans, used;
    std::vector<Window> windows, next;
    std::vector<TokStat> stats;
    std::unordered_map<uint32_t, TokStat> fallback;

    GenDoc(const GenIndex& index, WorkerOut& worker, uint32_t vocab)
        : gen(index), wk(worker), V(vocab) {
      if (!gen.n_gen) return;
      cands.reserve(64);
      spans.reserve(16);
      windows.reserve(32);
      next.reserve(32);
      if (LOO && V <= doc_cache::kDirectVMax) {
        stats.resize(V);
        used.reserve(512);
      }
    }

    void reset(const uint32_t* tokens, uint32_t len) {
      doc = tokens;
      L = len;
      ids.clear();
      cands.clear();
      spans.clear();
      windows.clear();
      next.clear();
      for (uint32_t w : used) stats[w] = {};
      used.clear();
      fallback.clear();
    }

    template <typename MatchCost>
    void advance(uint32_t i, double bits, double rho, double pos_prior, MatchCost match_cost,
                 double through_g = 0.0, double through_u = 0.0) {
      const uint32_t w = doc[i];
      const bool has_next = i + 1u < L;
      if (LOO && w < V) {
        TokStat& st = stats.empty() ? fallback[w] : stats[w];
        if (!st.occ && !stats.empty()) used.push_back(w);
        ++st.occ;
        st.r1 += rho;
        st.r2 += rho * rho;
      }
      auto complete = [&](uint32_t dci, Cand& gs) {
        if constexpr (Cache) {
          ++gs.hits_done;
          gs.cut_g = through_g;
          gs.cut_u = through_u;
        }
        if (has_next) next.push_back({dci, 0u});
      };
      size_t keep = 0;
      for (uint32_t dci : spans) {
        auto& gs = cands[dci];
        const auto& gm = gen.meta[gs.gid];
        gs.gain += bits;
        gs.add_source(gm, i - (gs.last_end - gm.p), rho, pos_prior);
        if (i + 1u == gs.last_end) complete(dci, gs);
        else spans[keep++] = dci;
      }
      spans.resize(keep);

      auto try_match = [&](uint32_t gid) {
        const auto& gm = gen.meta[gid];
        if (gm.p > L - i) return;
        if (gm.p > 2u && std::memcmp(doc + i + 2u, gm.src + 2u, size_t(gm.p - 2u) * sizeof(uint32_t)) != 0) return;
        uint32_t& slot = ids.upsert(gid);
        if (!slot) {
          cands.emplace_back().gid = gid;
          slot = uint32_t(cands.size());
        }
        const uint32_t dci = slot - 1u;
        auto& gs = cands[dci];
        if (i < gs.last_end) return;
        const bool consec = wk.track_gen_match(gs, doc, i);
        gs.last_end = i + gm.p;
        ++gs.hits;
        gs.add_source(gm, 0u, rho, pos_prior);
        gs.doc0_hit |= (i == 0u);
        const double cost = match_cost(gm, gs, dci, consec);
        gs.gain += bits - cost;
        if (gm.p == 1u) complete(dci, gs);
        else spans.push_back(dci);
      };
      if (gen.n_gen1 && w < V) {
        for (uint32_t g = gen.head1[w]; g; g = gen.next1[g]) try_match(g - 1u);
      }
      if (gen.n_gen2 && has_next && w < V && ((gen.s0_bits[w >> 6] >> (w & 63u)) & 1ULL)) {
        for (uint32_t g = gen.find_pair(w, doc[i + 1u]); g; g = gen.next2[g]) try_match(g - 1u);
      }
    }

    template <typename ScoreRight>
    void advance_right(uint32_t i, double pos_prior, ScoreRight score_right) {
      for (const auto& win : windows) {
        auto& gs = cands[win.dci];
        if (i < gs.last_end) continue;
        const auto& gm = gen.meta[gs.gid];
        if (gm.has_new_id) gs.prior.add(pos_prior);
        if (score_right(gm, gs, win.t)) next.push_back({win.dci, win.t + 1u});
      }
      windows.swap(next);
      next.clear();
    }

    void finish_doc(LooCtx& ctx, uint32_t d, double doc0_ae,
                    double before_g = 0.0, double before_u = 0.0) {
      const double doc_G_Nraw = ctx.G_Nraw[d];
      const uint32_t doc0_word = doc[0];
      for (auto& gs : cands) {
        wk.track_gen_match(gs, doc, L, true);
        const uint32_t gid = gs.gid, cid = gen.gid_to_cid[gid];
        const auto& gm = gen.meta[gid];
        if constexpr (Cache) {
          if (L > 1u) gs.close_interval(gm, before_g, before_u);
        }
        wk.local_gain[cid] += gs.gain;
        wk.counts[cid] += gs.hits;
        auto& moments = wk.gen_moments[gid];
        for (unsigned j = 0; j < 2 && j < gm.p; ++j) {
          moments.local[j].R1 += gs.local[j].R1;
          moments.local[j].R2 += gs.local[j].R2;
          if constexpr (LOO) {
            const uint32_t w = gm.src[j];
            if (w >= V || (j && w == gm.src[0])) continue;
            const auto& st = stats.empty() ? fallback.at(w) : stats[w];
            moments.excluded[j].R1 += double(gs.hits) * std::max(0.0, st.r1 - gs.local[j].R1);
            moments.excluded[j].R2 += double(gs.hits) * std::max(0.0, st.r2 - gs.local[j].R2);
            moments.occ[j] += uint64_t(gs.hits) * uint64_t(st.occ > gs.hits ? st.occ - gs.hits : 0u);
          }
        }
        double d_emp_num_loo = 0.0;
        if constexpr (LOO) {
          moments.excluded_doc.R1 += double(gs.hits) * std::max(0.0, ctx.R1_Z[d] - gs.r1);
          moments.excluded_doc.R2 += double(gs.hits) * std::max(0.0, ctx.R2_Z[d] - gs.r2);
          if (!gs.doc0_hit && doc0_ae > 0.0) {
            const int32_t net = gm.freq_of(doc0_word).net;
            if (net != 0) d_emp_num_loo = -fast_log2_pos(std::max(1e-12, 1.0 + doc0_ae * double(int64_t(net) * int64_t(gs.hits))));
          }
        }
        auto& lk = ctx.caux_locks[cid & 2047u];
        lk.lock();
        auto& ca = ctx.caux[cid];
        if (gm.has_new_id) ctx.gen_loc_prior[gid].merge(gs.prior);
        ca.loc_R1_Z += gs.r1;
        ca.loc_R2_Z += gs.r2;
        ca.emp_den_doc0_w += gs.doc0_hit ? doc_G_Nraw : 0.0;
        if constexpr (LOO) {
          ca.emp_den_loo_sub += gs.doc0_hit ? 0.0 : (doc_G_Nraw * double(int64_t(int32_t(gm.q) - int32_t(gm.p)) * int64_t(gs.hits)));
          ca.emp_num_loo_sub += d_emp_num_loo;
        }
        uint32_t& ow = ctx.cand_owner[cid];
        ow = (ow == kNone32 || ow == d) ? d : kShared32;
        lk.unlock();
      }
    }
  };

  template <bool Sparse>
  void scan_corpus_local(LooCtx& ctx, std::vector<WorkerOut>& workers, BridgeBank& bank, bool use_cached_rep) const {
    auto& splits = ctx.splits;
    const int nt = ctx.nt;
    [[maybe_unused]] const uint64_t* cwb_ptr = Sparse ? ctx.cand_w_bits.data() : nullptr;
    [[maybe_unused]] const uint64_t* act_v2_bp = Sparse ? ctx.act_v2_bits.data() : nullptr;
    const size_t n_docs_active = ctx.doc_order.size(), doc_heavy_cut = std::min(n_docs_active, size_t(nt) * 8);
    std::atomic<size_t> next_dh{0}, next_dl{doc_heavy_cut};
    parallel_for(size_t(nt), nt, [&](size_t, size_t, int tid_i) {
      auto& wk = workers[size_t(tid_i)];
      const auto& gen = ctx.gen;
      const bool has_gen = (gen.n_gen > 0u);
      wk.init(ctx.n_cands, m.V, gen.n_gen);
      GenDoc<false> gen_doc(gen, wk, m.V);
      Prediction gen_preds_buf[256];
      ExclTable ex;
      FastTransCache<IdxT> ftc;
      const FastStats<true> stats{m, &ex, n_states, active_vocab_cnt};
      BridgeMemo memo;
      memo.bank = bank.sets.empty() ? nullptr : &bank;
      CurStepCache cur_cache;
      CaptureBuf cap;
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
      auto drain_left = [&](auto& sc, auto len_tag, FoldTotals cur_totals) {
        if (!sc.n_jobs) return;
        del_score_short_batch<decltype(len_tag)::value>(stats, splits, cur_totals, ftc, sc);
        for (uint32_t k = 0u; k < sc.n_jobs; ++k) doc_cands[sc.jobs[k].dci].gain += sc.jobs[k].bits - sc.cost_out[k];
        sc.clear();
      };
      AdjointWriter writer(*this, ctx, wk);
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
          if (use_cached_rep) this->template build_perturb_excl_from_rep<decltype(tl)::value>(m.cached_rep, m.cached_has_p2, doc, L, beg, end, ex);
          else if (pre_walk) this->template finish_perturb_excl_from_walk<decltype(tl)::value>(*pre_walk, ex);
          else {
            prep_walk(walk_bufs[0], d);
            walk_docs_batch(&walk_bufs[0], 1);
            this->template finish_perturb_excl_from_walk<decltype(tl)::value>(walk_bufs[0], ex);
          }
        };
        if (Sparse && !doc_has_cand) build_ex(std::false_type{});
        else build_ex(std::true_type{});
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
        const double prior_mass = gen.expands_vocab ? (Z0 ? kUnigramEps : 1.0) / double(m.V) : 0.0;
        AdjointDoc<true> adj{stats, d, beg, invZ0, invZ_emp, prior_mass};
        auto& [doc_r1, doc_r2, doc_G_Nraw, doc0_ae] = adj.sum;
        typename CM::LooWalkState ws;
        uint32_t prev_w = m.V;
        if constexpr (Sparse) if (!doc_has_cand) {
          auto scan_nc = [&](auto em) {
            for (uint32_t i = 0; i < L; ++i) {
              const uint32_t w = doc[i];
              double bp = 0.0;
              uint64_t ce0 = 0;
              const Prediction p = score_step_fast_loo<false, decltype(em)::value, kDeleteHorizon>(
                  stats, ex, ws, i, w, prev_w, totals, nullptr, 0u, false, nullptr, cap,
                  bp, ce0, node_act.data());
              writer.record(std::bool_constant<Sparse>{}, adj, i, w, prev_w, p, bp, ce0,
                            decltype(em)::value == 1 ? &cap : nullptr);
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
        if (__builtin_expect(has_gen, 0)) gen_doc.reset(doc, L);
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
            uint64_t c_emp0 = 0;
            CurStepCache* ccp = head_w ? &cur_cache : nullptr;
            auto run_score = [&](auto tr) __attribute__((always_inline)) {
              constexpr bool kTr = decltype(tr)::value;
              return score_step_fast_loo<kTr, Sparse ? 1 : 0>(stats, ex, ws, i, w, prev_w, totals,
                kTr ? &sn.step : nullptr, kTr ? uint32_t(63 - __builtin_clzll(cm6)) : 0u, kTr && ((sh2_mask & 0x3FULL) != 0ULL), ccp, cap, base_p, c_emp0,
                Sparse ? node_act.data() : nullptr);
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
            const auto pos = writer.record(std::bool_constant<Sparse>{}, adj, i, w, prev_w, pred, base_p, c_emp0, &cap);
            const double pos_rho0 = pos.rho, pos_prior = pos.prior;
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
                if (sc.n_jobs >= ScT::kBatch || sc.n_cs + cur_cache.n > ScT::kCsCap) drain_left(sc, len_tag, totals);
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
                  doc_cands.push_back({cid, 1u, pos_rho0, pos_rho0 * pos_rho0, 0.0, i == 0});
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
                    if (!l_after && !any_c) mc_dst.resize(m_off);
                  }
                  if (l_after > 0 || any_c) {
                    any_rg_i = true;
                    any_sh2_i |= (sh == 2u);
                    q_dst.push_back({i, cid, w, rw_vi, rlast_vi, dci, m_off, dref, uint16_t(sh), uint8_t(sh == 1u && !any_c), uint8_t(alive), 0u});
                  }
                }
                const bool left_batch_ok = left_base_ok && ch_c.a0 != w && prev_w != ch_c.a0 && prev_w != ch_c.a1 && ch_c.a0 != ch_c.a1;
                const uint32_t a2_ok = (len_b == 3u && left_batch_ok && ch_c.ext3_idx != UINT32_MAX) ? splits.ext3[ch_c.ext3_idx].a2 : UINT32_MAX;
                if (len_b == 2u && left_batch_ok) enqueue_left(left2_sc, std::integral_constant<uint32_t, 2u>{}, cid, dci, ch_c, 0u);
                else if (a2_ok != UINT32_MAX && prev_w != a2_ok && ch_c.a0 != a2_ok && ch_c.a1 != a2_ok)
                  enqueue_left(left3_sc, std::integral_constant<uint32_t, 3u>{}, cid, dci, ch_c, a2_ok);
                else {
                  double cost = 0.0, p_prod = 1.0;
                  AncCache anc;
                  for (uint32_t j = 0; j < len_b; ++j) {
                    const double pj = del_score_step<true>(stats, ct_before, i, splits, cid, j, alive, w_rcs, anc, totals, prev_w, &ftc).p;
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
            if (__builtin_expect(has_gen, 0)) {
              auto match_cost = [&](const GenRuleMeta& gm, GenDocCand&, uint32_t, bool consec) {
                gen_score_match<true>(stats, ct_before, i, gm, totals, consec, &ftc, gen_preds_buf);
                double cost = 0.0, p_prod = 1.0;
                for (uint32_t j = 0u; j < gm.q; ++j) {
                  const double pj = gen_preds_buf[j].p;
                  if (pj > 1e-100 && pj < 1.0) {
                    p_prod *= pj;
                    if (p_prod < 1e-150) { cost += fast_token_bits(p_prod); p_prod = 1.0; }
                  } else cost += fast_token_bits(pj);
                }
                if (p_prod < 1.0) cost += fast_token_bits(p_prod);
                return cost;
              };
              gen_doc.advance(i, bits, pos_rho0, pos_prior, match_cost);
              gen_doc.advance_right(i, pos_prior, [&](const GenRuleMeta& gm, GenDocCand& gs, uint32_t t) {
                bool dst_survives = false;
                const Prediction rp = gen_score_right<true>(stats, ct_before, i, t, gm, totals, doc, &ftc, dst_survives);
                if (rp.p != pred.p) gs.gain += bits - fast_token_bits(rp.p);
                return t + 1u < kDeleteHorizon && has_next && (gm.q >= 2u || dst_survives || l_after > t + 1u);
              });
            }
            cand_mask = (cand_mask << 1) | uint64_t(any_rg_i);
            sh2_mask = (sh2_mask << 1) | uint64_t(any_sh2_i);
            prev_w = w;
          }
          if (!rg_q.empty()) {
            run_rg_microblock(splits, ex, stats, ftc, memo, rg_sc, blk_beg, blk_end);
          }
        }
        drain_left(left2_sc, std::integral_constant<uint32_t, 2u>{}, totals);
        drain_left(left3_sc, std::integral_constant<uint32_t, 3u>{}, totals);
        ctx.R1_Z[d] = doc_r1;
        ctx.R2_Z[d] = doc_r2;
        ctx.G_Nraw[d] = doc_G_Nraw;
        ctx.base_lost[d] = uint32_t(ex.lost_c1);
        for (const auto& ds : doc_cands) {
          const uint32_t cid = ds.cid, w = splits.words[cid], sh = splits.shift(cid);
          wk.local_gain[cid] += ds.gain;
          wk.counts[cid] += ds.hits;
          double d_emp_num_loo = 0.0, d_dlost = 0.0;
          if (!ds.doc0_hit && doc0_ae > 0.0) {
            const uint32_t* seq = splits.sequence(cid);
            if (const uint32_t mult = uint32_t(std::count(seq, seq + splits.length(cid), doc0_word)))
              d_emp_num_loo = -fast_log2_pos(1.0 + doc0_ae * double(uint64_t(mult) * ds.hits));
          }
          if (!splits.w_in_B[cid] && Z0 > 0)
            if (const uint32_t cs_full = m.root_cs[w], cs_loo = stats.root_continuations(w); cs_full > cs_loo)
              d_dlost = (double(cs_full - cs_loo) * invZ0) * std::max(0.0, doc_r1 - ds.r1) * kInvLn2;
          auto& lk = ctx.caux_locks[cid & 2047u];
          lk.lock();
          auto& ca = ctx.caux[cid];
          ca.loc_R1_Z += ds.r1;
          ca.loc_R2_Z += ds.r2;
          ca.emp_den_doc0_w += ds.doc0_hit ? doc_G_Nraw : 0.0;
          ca.emp_den_loo_sub += ds.doc0_hit ? 0.0 : (doc_G_Nraw * double(uint64_t(ds.hits) * sh));
          ca.emp_num_loo_sub += d_emp_num_loo;
          ca.dlost_bits += d_dlost;
          uint32_t& ow = ctx.cand_owner[cid];
          ow = (ow == kNone32 || ow == d) ? d : kShared32;
          lk.unlock();
        }
        if (__builtin_expect(has_gen, 0)) gen_doc.finish_doc(ctx, d, doc0_ae);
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
      writer.flush();
    });
  }

  // ---- [6.9] Cache Corpus Scan, Engine Entrypoints, Batch & Order-1 Cache Perturbation ----
  template <bool LOO>
  void scan_corpus_cache(LooCtx& ctx, std::vector<WorkerOut>& workers, BridgeBank& bank, bool use_cached_rep) const {
    constexpr uint32_t kH = kCacheHorizon;
    const bool sparse = ctx.sparse_mode;
    auto& splits = ctx.splits;
    const int nt = ctx.nt;
    const uint64_t* act_v2_bp = sparse ? ctx.act_v2_bits.data() : nullptr;
    const size_t n_docs_active = ctx.doc_order.size(), doc_heavy_cut = std::min(n_docs_active, size_t(nt) * 8);
    std::atomic<size_t> next_dh{0}, next_dl{doc_heavy_cut};
    const double base_uniform = kUnigramEps / double(m.V), inv_V = 1.0 / double(m.V);
    const bool direct_v = (m.V <= doc_cache::kDirectVMax);
    parallel_for(size_t(nt), nt, [&](size_t, size_t, int tid_i) {
      auto& wk = workers[size_t(tid_i)];
      const auto& gen = ctx.gen;
      const bool has_gen = (gen.n_gen > 0u);
      wk.init(ctx.n_cands, m.V, gen.n_gen);
      GenDoc<true, LOO> gen_doc(gen, wk, m.V);
      struct GenActiveEnt { uint32_t dci, next; int32_t net_delta; };
      gated::GenMatchHistory gen_history;
      std::vector<uint32_t> gen_act_head(has_gen && direct_v ? m.V : 0u, 0u), gen_act_used;
      FlatMap<uint32_t, 1024> gen_act_head_fb;
      std::vector<GenActiveEnt> gen_active_pool;
      Prediction gen_preds_buf[256];
      gated::GenMatchPath prev_matches;
      if (has_gen) {
        gen_history.nodes.reserve(256);
        gen_active_pool.reserve(256);
      }
      auto gen_act_get = [&](uint32_t tok) __attribute__((always_inline)) -> uint32_t {
        return direct_v ? gen_act_head[tok] : gen_act_head_fb.get(tok);
      };
      auto gen_act_push = [&](uint32_t tok, uint32_t dci, int32_t net_delta) __attribute__((always_inline)) {
        if (direct_v) {
          uint32_t& hd = gen_act_head[tok];
          if (!hd) gen_act_used.push_back(tok);
          gen_active_pool.push_back({dci, hd, net_delta});
          hd = uint32_t(gen_active_pool.size());
        } else {
          uint32_t& hd = gen_act_head_fb.upsert(tok);
          gen_active_pool.push_back({dci, hd, net_delta});
          hd = uint32_t(gen_active_pool.size());
        }
      };
      ExclTable ex;
      FastTransCache<IdxT> ftc;
      const FastStats<LOO> stats{m, LOO ? &ex : nullptr, n_states, active_vocab_cnt};
      BridgeMemo memo;
      memo.bank = bank.sets.empty() ? nullptr : &bank;
      CurStepCache cur_cache;
      CaptureBuf cap;
      std::vector<uint8_t> node_act;
      if (sparse && LOO) node_act.reserve(2048);
      doc_cache::State cache;
      cache.init(m.V);
      doc_cache::QueryPath orig_path;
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
      std::vector<RgItem> active_wins, next_wins;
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
      };
      FlatMap<uint32_t, 1024> doc_cid_map;
      std::vector<CacheDocCand> doc_cands;
      doc_cands.reserve(256);
      StepOutT<kH> step_out;
      AdjointWriter writer(*this, ctx, wk);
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
          if (use_cached_rep) this->template build_perturb_excl_from_rep<true>(m.cached_rep, m.cached_has_p2, doc, L, beg, end, ex);
          else if (pre_walk) this->template finish_perturb_excl_from_walk<true>(*pre_walk, ex);
          else {
            prep_walk(walk_bufs[0], d);
            walk_docs_batch(&walk_bufs[0], 1);
            this->template finish_perturb_excl_from_walk<true>(walk_bufs[0], ex);
          }
          if (sparse) {
            node_act.resize(ex.nodes.size());
            for (size_t vi = 0; vi < ex.nodes.size(); ++vi) {
              const size_t k = size_t(ex.node_keys[vi]);
              node_act[vi] = uint8_t((act_v2_bp[k >> 5] >> ((k & 31) << 1)) & 3ULL);
            }
          }
        }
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
        if (__builtin_expect(has_gen, 0)) {
          if (direct_v) {
            for (uint32_t tok : gen_act_used) gen_act_head[tok] = 0u;
            gen_act_used.clear();
          } else {
            gen_act_head_fb.clear();
          }
          gen_active_pool.clear();
          gen_history.clear();
          gen_doc.reset(doc, L);
        }
        double before_g = 0.0, before_u = 0.0;
        const double prior_mass = gen.expands_vocab ? (Z0 ? kUnigramEps : 1.0) / double(m.V) : 0.0;
        AdjointDoc<LOO> adj{stats, d, beg, invZ0, invZ_emp, prior_mass};
        auto& [doc_r1, doc_r2, doc_G_Nraw, doc0_ae] = adj.sum;
        const uint32_t doc0_word = doc[0];
        typename CM::LooWalkState ws;
        uint32_t prev_w = m.V;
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
          uint64_t c_emp0 = 0ULL;
          CurStepCache* ccp = (LOO && head_w) ? &cur_cache : nullptr;
          Prediction pred{};
          if constexpr (LOO) {
            if (sparse) {
              pred = need_trace
                ? score_step_fast_loo<true, 1, kH>(
                      stats, ex, ws, i, w, prev_w, totals, &step_out, max_t, need_up2, ccp, cap,
                      base_p, c_emp0, node_act.data())
                : score_step_fast_loo<false, 1, kH>(
                      stats, ex, ws, i, w, prev_w, totals, nullptr, 0u, false, ccp, cap,
                      base_p, c_emp0, node_act.data());
            } else {
              pred = need_trace
                ? score_step_fast_loo<true, 0, kH>(
                      stats, ex, ws, i, w, prev_w, totals, &step_out, max_t, need_up2, ccp, cap,
                      base_p, c_emp0, nullptr)
                : score_step_fast_loo<false, 0, kH>(
                      stats, ex, ws, i, w, prev_w, totals, nullptr, 0u, false, ccp, cap,
                      base_p, c_emp0, nullptr);
            }
          } else {
            if (sparse) {
              pred = need_trace
                ? score_step_cache_nonloo<true, kH, true>(stats, st_nonloo, i, w, totals, &step_out, max_t, need_up2, cap, base_p, c_emp0, act_v2_bp)
                : score_step_cache_nonloo<false, kH, true>(stats, st_nonloo, i, w, totals, nullptr, 0u, false, cap, base_p, c_emp0, act_v2_bp);
            } else {
              pred = need_trace
                ? score_step_cache_nonloo<true, kH, false>(stats, st_nonloo, i, w, totals, &step_out, max_t, need_up2, cap, base_p, c_emp0, nullptr)
                : score_step_cache_nonloo<false, kH, false>(stats, st_nonloo, i, w, totals, nullptr, 0u, false, cap, base_p, c_emp0, nullptr);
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
            qout.p_glob = std::max(pred.p, kProbFloor);
          } else {
            qout = gated::cache_query_only(cache, doc, i, w, pred.p, pred.b_ref, doc_cache::kMaxTrieDepth, em_cfg_, orig_path);
          }
          const double bits_00 = fast_token_bits(qout.P);
          const double through_g = before_g + qout.g_i, through_u = before_u + qout.u_i;
          const auto pos = writer.record(sparse, adj, i, w, prev_w, pred, base_p, c_emp0, &cap, &qout);
          const double pos_rho0 = pos.rho, pos_prior = pos.prior;
          if (i >= 1u) {
            for (uint32_t e = act_get(w); e; e = active_pool[e - 1u].next) {
              const auto& ent = active_pool[e - 1u];
              auto& ds = doc_cands[ent.dci];
              const uint32_t src_w = splits.words[ds.cid], h_src = cache.rt.uni_get(src_w);
              const uint32_t delta_c = ent.mult * h_src;
              if (delta_c) ds.gain += gated::cache_hit_gain_corr(qout, em_cfg_, bits_00, i, delta_c, splits.shift(ds.cid) * h_src, ds.cut_delta);
              if (qout.c0 == 0u) { ds.gain += (through_u - ds.cut_u); --ds.cut_delta; }
            }
          }
          if (need_trace) {
            auto push_surv = [&](const RgItem& ev_in, const StateRef& nxt_ref, uint8_t nxt_z, const Cursor* nxt_mc) __attribute__((always_inline)) {
              RgItem nev = ev_in;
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
              double ch_g_bref = 1.0;
              bool any_g_alive = false;
              const bool more = (t + 1u < kH) && has_next;
              const bool orig_surv = l_after > t + 1u;
              const bool doc_surv = (orig_path.max_d >= t) && (orig_path.max_d > t || cache.rt.uni_get(ch_ev.a_last) > 0u);
              if (sh == 1u) {
                StateRef nxt_ref{};
                uint8_t nxt_z = 0u;
                const auto up = step_out.upper_at(t);
                if (ev.c0_zero) {
                  ch_g = up.upper;
                  ch_g_bref = up.b_ref;
                  if (ev.alive && up.wdeg) { append_wdeg(ch_g, t + 2u, up.wdeg, up.wz); ch_g_bref *= 0.5; }
                  nxt_z = 1u;
                } else {
                  const uint32_t m_dep = t + 1u, wdeg = ev.alive ? up.wdeg : 0u;
                  const StateRef wc_ref = wdeg ? wc_ref_of(t, ev.cid) : StateRef{};
                  const BridgeDelta f0_bd = ch_ev.first0_bd();
                  if (!t) memo.first = &f0_bd;
                  const ContInfo ci_rl{ch_ev.r_last_row, ch_ev.r_last_deg};
                  Cursor next_c{};
                  double bl_br = 1.0;
                  Affine bl = this->template del_bridge_layer<LOO>(stats, exact_cursor(ev.c0_ref, m_dep), wc_ref, m_dep, t, w, wdeg, ev.alive && up.wz,
                    memo, &next_c, ev.rw_vi, LOO && !t, false, !t ? ch_ev.a_last : UINT32_MAX,
                    !t ? ev.w : UINT32_MAX, !t ? ev.rlast_vi : UINT32_MAX, LOO && !t, !t ? splits.rw_bloom[ev.cid] : UINT64_MAX,
                    (!t && ch_ev.r_last_deg) ? &ci_rl : nullptr, &ftc, &bl_br);
                  if (!t) memo.first = nullptr;
                  nxt_ref = ref_of_cursor(next_c);
                  any_g_alive = nxt_ref.valid();
                  nxt_z = uint8_t(!any_g_alive);
                  ch_g = up.upper;
                  ch_g_bref = up.b_ref;
                  if (!t && __builtin_expect((ch_ev.flags & CandHot::kT0MergeValid) != 0 && step_out.f1_row.total != 0u, 0))
                    try_t0_merge<LOO, kH>(splits, stats, ftc, ch_g, ev.cid, step_out, 1u, any_g_alive, w, &ch_g_bref);
                  ch_g.append(bl.direct, bl.keep);
                  ch_g_bref *= bl_br;
                }
                if (more && (orig_surv || any_g_alive || doc_surv)) push_surv(ev, nxt_ref, nxt_z, nullptr);
              } else if (sh == 2u) {
                Cursor nxt_cs[2]{};
                const Cursor* cs = rg_mc_cur.data() + ev.multi_off;
                if (!t) memo.first = splits.first.data() + splits.offsets[ev.cid];
                ch_g = eval_rg_sh2<LOO, kH>(splits, stats, ftc, memo, ev, step_out, ct_before, cs, w, t,
                                             nxt_cs, &ch_g_bref);
                if (!t) memo.first = nullptr;
                if (more && (orig_surv || nxt_cs[0].l || nxt_cs[1].l || doc_surv)) push_surv(ev, StateRef{}, 0u, nxt_cs);
              } else {
                Cursor* cs = rg_mc_cur.data() + ev.multi_off;
                if (!t) memo.first = splits.first.data() + splits.offsets[ev.cid];
                ch_g = del_score_restored<LOO>(stats, ct_before, cs, sh, w, t, splits.root[ev.cid], ev.alive, memo, &ch_g_bref);
                if (!t) memo.first = nullptr;
                if (more) {
                  for (uint32_t j = 0u; j < sh; ++j) if (cs[j].l) {
                    this->template extend_exact<LOO>(stats, cs[j], w);
                    any_g_alive |= (cs[j].l != 0u);
                  }
                  if (orig_surv || any_g_alive || doc_surv) push_surv(ev, StateRef{}, 0u, cs);
                }
              }
              const double rp = ch_g.direct + ch_g.keep * step_out.tail[t].p;
              const double rb_ref = ch_g_bref * step_out.tail[t].b_ref;
              const double P11 = gated::cache_right_step<true>(
                  cache, doc, i, m.V, w, t, 1u, seq_ev, len_ev, 0u, rp, rb_ref, qout, em_cfg_, orig_path, nullptr);
              if (P11 != qout.P) doc_cands[ev.dci].gain += bits_00 - fast_token_bits(P11);
            }
          }
          if (const uint32_t head = head_w) {
            const uint32_t cid_first = head - 1u;
            uint32_t w_rcs = splits.hot[cid_first].rw_cs;
            if constexpr (LOO) if (ex.lost_c1) if (const uint32_t rv = ex.get_uni_cs_loo(w)) w_rcs = rv - 1u;
            uint32_t rw_vi = UINT32_MAX;
            const bool alive = live_ref_vi<LOO>(stats, ex, ref_of(splits.hot[cid_first].rw_node), &rw_vi).valid();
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
                doc_cands.push_back({cid, 1u, pos_rho0, pos_rho0 * pos_rho0, 0.0, through_g, through_u, 0, i == 0u});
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
                if (len_b == 2u && left_base_ok && ch_c.a0 != w && prev_w != ch_c.a0 && prev_w != ch_c.a1 && ch_c.a0 != ch_c.a1) {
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
                    g_preds[0] = {(pred.p - pred.backoff * base_p) + pred.backoff * q0, pred.backoff, pred.b_ref};
                    Affine ch1;
                    double bref1 = 1.0;
                    if (ct_before.in_leaf && ct_before.l > ct_before.l2 && stats.live_leaf(ct_before.leaf_pos) &&
                        ct_before.leaf_pos + 1 < m.corpus_len && m.corpus_at(ct_before.leaf_pos + 1) == ch_c.w) {
                      ch1.append_interval(m.discounts.product(ct_before.l2 + 2u, ct_before.l + 1u, 0), 1u, true);
                      bref1 *= bref_unif(ct_before.l2 + 2u, ct_before.l + 1u);
                    }
                    for (uint32_t ii = 0u; ii < cur_cache.n; ++ii) {
                      const auto& cs = cur_cache.s[ii];
                      if (!cs.hit_w) continue;
                      const uint32_t hi = cs.k - uint32_t(cs.longest);
                      if (cs.longest && cs.cw) {
                        Row r{};
                        r.add(cs.cw);
                        r.append_to(ch1, cs.cw, m.discounts.at(cs.k + 2u, Discounts::rbin(cs.cw)));
                        bref1 *= bref_cont(r.b[0], r.b[1], r.b[2], fast_inv_count(r.total));
                      }
                      if (hi > cs.floor) {
                        ch1.append_interval(m.discounts.product(cs.floor + 2u, hi + 1u, 0), 1u, true);
                        bref1 *= bref_unif(cs.floor + 2u, hi + 1u);
                      }
                    }
                    const StateRef pair = ch_c.pair01_ref();
                    const ExclNode* pc = nullptr;
                    const bool pa = pair && stats.alive_ref(pair, &pc);
                    const ExclNode* nd_ra0 = (ch_c.r_a0 && size_t(ch_c.r_a0) < n_states) ? stats.find_excl(ch_c.r_a0) : nullptr;
                    Affine fast_lay{};
                    if (this->template try_get_int1_fast<LOO>(stats, ch_c, w_rcs, pc, nd_ra0, fast_lay)) {
                      bref1 *= splits.em_int1_bref[cid];
                      ch1.append(fast_lay.direct, fast_lay.keep);
                    } else {
                      const uint32_t cnt1 = pa ? uint32_t(stats.cstar_ref(1, pair, pc)) : 0u;
                      const uint32_t ov1 = (cnt1 && w_rcs) ? ((!(ch_c.flags & CandHot::kWInB) && ch_c.rw_cs) ? std::min({cnt1, w_rcs, scale_ov(ch_c.exact_ov_a0a1, w_rcs, ch_c.rw_cs)})
                                                                                                             : est_cap(cnt1, w_rcs, stats.active_vocab())) : 0u;
                      Row r = ch_c.r_a0 ? (size_t(ch_c.r_a0) < n_states ? stats.node_cont_n3(ch_c.r_a0, 1u, nd_ra0).row : stats.node_cont(ref_of(ch_c.r_a0), 1u).row) : Row{};
                      const uint32_t merged1 = uint32_t(int64_t(cnt1) + int64_t(w_rcs) - int64_t(ov1));
                      r.merge_replace(cnt1, 0u, merged1);
                      if (r.total) {
                        const size_t rb1 = Discounts::rbin(r.total);
                        Affine lay1 = r.layer(merged1, m.discounts.at(2u, rb1));
                        bref1 *= bref_cont(r.b[0], r.b[1], r.b[2], fast_inv_count(r.total));
                        ch1.append(lay1.direct, lay1.keep);
                      }
                    }
                    uint32_t cnt_b1 = loo_rcs(ch_c.a1, ch_c.rcs_a1);
                    if (!(ch_c.flags & CandHot::kWInB) && alive && !pa) ++cnt_b1;
                    const double q1 = tot_c_base ? (base_uniform + bscale * double(cnt_b1)) : inv_V;
                    g_preds[1] = {ch1.apply(q1), ch1.keep, bref1};
                    fast_done = true;
                  }
                }
              }
              if (!fast_done) {
                AncCache anc;
                for (uint32_t j = 0u; j < len_b; ++j)
                  g_preds[j] = del_score_step<LOO>(stats, ct_before, i, splits, cid, j, alive, w_rcs, anc, totals, prev_w, &ftc);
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
                const double P_j = gated::cache_split_step(cache, doc, i, w, seq, j, h_src, last_w_p, doc_cache::kMaxTrieDepth, g_preds[j].p, g_preds[j].b_ref, Z_cur, U_cur, c_j, em_cfg_, orig_path);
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
                  dref = live_ref_vi<LOO>(stats, ex, ref_of(ch_c.r_last), &rlast_vi);
                  any_c = dref.valid();
                }
                else {
                  m_off = uint32_t(rg_mc_nxt.size());
                  for (uint32_t j = 0u; j < sh; ++j) {
                    const StateRef sr = live_ref_vi<LOO>(stats, ex, splits.suffix_dst[splits.offsets[cid] + j], !j ? &rlast_vi : nullptr);
                    any_c |= sr.valid();
                    rg_mc_nxt.push_back(exact_cursor(sr, j + 1u));
                  }
                }
                const bool need_win = (l_after > 0u || any_c || (i > 0u && (cache.rt.uni_get(ch_c.a_last) > 0u || h_src > 0u)));
                if (need_win) {
                  next_wins.push_back({i, cid, w, rw_vi, rlast_vi, dci, m_off, dref, uint16_t(sh), uint8_t(sh == 1u && !any_c), uint8_t(alive), 0u});
                } else if (sh > 1u) {
                  rg_mc_nxt.resize(m_off);
                }
              }
            }
          }
          if (__builtin_expect(has_gen, 0)) {
            auto match_cost = [&](const GenRuleMeta& gm, GenCacheCand& gs, uint32_t dci, bool consec) {
              const uint32_t h_src = gs.hits_done;
              gs.close_interval(gm, before_g, before_u);
              gen_score_match<LOO>(stats, ct_before, i, gm, totals, consec, &ftc, gen_preds_buf);
              uint64_t Z_cur = uint64_t(std::max<int64_t>(0, int64_t(i) + int64_t(int32_t(gm.q) - int32_t(gm.p)) * int64_t(h_src)));
              uint32_t U_cur = uint32_t(std::max<int64_t>(0, int64_t(qout.U0) + int64_t(gs.cut_delta)));
              const bool all_s0_matched = gm.s0_once && cache.rt.uni_get(gm.src[0]) == h_src;
              gen_history.observe(doc, i, gs.match_root, prev_matches);
              double cost = 0.0;
              for (uint32_t j = 0u; j < gm.q; ++j) {
                const uint32_t piece = gm.dst[j];
                const auto [net, prev] = gm.dst_freq[j];
                const int64_t c_base = (piece < m.V) ? int64_t(cache.rt.uni_get(piece)) : 0;
                const uint64_t c_j = uint64_t(std::max<int64_t>(0, c_base + int64_t(net) * int64_t(h_src) + prev));
                const double P_j = gated::cache_gen_match_step(
                    cache, doc, i, m.V, gm.src, gm.p, gm.dst, j, prev_matches, all_s0_matched,
                    doc_cache::kMaxTrieDepth, gen_preds_buf[j].p, gen_preds_buf[j].b_ref,
                    Z_cur, U_cur, c_j, em_cfg_, orig_path);
                cost += fast_token_bits(P_j);
                ++Z_cur;
                if (c_j == 0ULL) ++U_cur;
              }
              if (h_src == 0u) {
                uint32_t src_unseen = 0u;
                for (uint32_t ti = 0; ti < gm.n_freq; ++ti) {
                  const auto [tk, net, n_src] = gm.freq[ti];
                  if (n_src && cache.rt.uni_get(tk) == 0u) ++src_unseen;
                  if (net) gen_act_push(tk, dci, net);
                }
                gs.cut_delta = int32_t(U_cur) - int32_t(qout.U0) - int32_t(src_unseen);
              }
              return cost;
            };
            gen_doc.advance(i, bits_00, pos_rho0, pos_prior, match_cost, through_g, through_u);
            // Unigram cache correction at untouched positions for active general rules
            if (i >= 1u && w < m.V) {
              for (uint32_t e = gen_act_get(w); e; e = gen_active_pool[e - 1u].next) {
                const auto& ent = gen_active_pool[e - 1u];
                auto& gs = gen_doc.cands[ent.dci];
                if (i < gs.last_end || !gs.hits_done) continue;
                const auto& gm = gen.meta[gs.gid];
                const int64_t dc = int64_t(ent.net_delta) * int64_t(gs.hits_done);
                const int64_t dZ = int64_t(int32_t(gm.q) - int32_t(gm.p)) * int64_t(gs.hits_done);
                gs.gain += gated::cache_hit_gain_corr_signed(qout, em_cfg_, bits_00, i, dc, dZ, gs.cut_delta);
                if (ent.net_delta > 0 && qout.c0 == 0u) {
                  gs.gain += (through_u - gs.cut_u);
                  --gs.cut_delta;
                } else if (ent.net_delta < 0 && qout.c0 > 0u && int64_t(qout.c0) + dc <= 0) {
                  gs.gain -= (through_u - gs.cut_u);
                  ++gs.cut_delta;
                }
              }
            }
            gen_doc.advance_right(i, pos_prior, [&](const GenRuleMeta& gm, GenCacheCand& gs, uint32_t t) {
              bool dst_survives = false;
              const Prediction rp = gen_score_right<LOO>(stats, ct_before, i, t, gm, totals, doc, &ftc, dst_survives);
              const double P11 = gated::cache_right_step<false>(
                  cache, doc, i, m.V, w, t, gm.p, gm.dst, gm.q, gm.shared_tail,
                  rp.p, rp.b_ref, qout, em_cfg_, orig_path, &dst_survives);
              if (P11 != qout.P) gs.gain += bits_00 - fast_token_bits(P11);
              return t + 1u < kH && has_next && (gm.q >= 2u || dst_survives || l_after > t + 1u || orig_path.max_d > t + 1u);
            });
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
          double d_emp_num_loo = 0.0, d_dlost = 0.0;
          if constexpr (LOO) {
            if (!ds.doc0_hit && doc0_ae > 0.0) {
              const uint32_t* seq = splits.sequence(cid);
              if (const uint32_t mult = uint32_t(std::count(seq, seq + splits.length(cid), doc0_word)))
                d_emp_num_loo = -fast_log2_pos(1.0 + doc0_ae * double(uint64_t(mult) * ds.hits));
            }
            if (!splits.w_in_B[cid] && Z0 > 0)
              if (const uint32_t cs_full = m.root_cs[w], cs_loo = stats.root_continuations(w); cs_full > cs_loo)
                d_dlost = (double(cs_full - cs_loo) * invZ0) * std::max(0.0, doc_r1 - ds.r1) * kInvLn2;
          }
          auto& lk = ctx.caux_locks[cid & 2047u];
          lk.lock();
          auto& ca = ctx.caux[cid];
          ca.loc_R1_Z += ds.r1;
          ca.loc_R2_Z += ds.r2;
          ca.emp_den_doc0_w += ds.doc0_hit ? doc_G_Nraw : 0.0;
          if constexpr (LOO) {
            ca.emp_den_loo_sub += ds.doc0_hit ? 0.0 : (doc_G_Nraw * double(uint64_t(ds.hits) * sh));
            ca.emp_num_loo_sub += d_emp_num_loo;
            ca.dlost_bits += d_dlost;
          }
          uint32_t& ow = ctx.cand_owner[cid];
          ow = (ow == kNone32 || ow == d) ? d : kShared32;
          lk.unlock();
        }
        if (__builtin_expect(has_gen, 0)) gen_doc.finish_doc(ctx, d, doc0_ae, before_g, before_u);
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
      writer.flush();
    });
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
        if (r.may_overflow(model.max_doc_len, cnt)) model.check_rewrite_lengths(r, cnt);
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

// Order-two rescoring updates counts at fixed gates without rebuilding the suffix index.
template <typename IdxT>
struct BigramDeltaEngine {
  template <typename ValT>
  struct FlatU64Map {
    struct Slot { uint64_t key = UINT64_MAX; ValT val = ValT(0); };
    std::vector<Slot> slots;
    std::vector<uint32_t> used;
    size_t mask = 0;

    static inline uint64_t mix(uint64_t k) {
      k *= 0x9E3779B97F4A7C15ULL;
      k ^= k >> 30;
      k *= 0xBF58476D1CE4E5B9ULL;
      return k ^ (k >> 27);
    }

    void init(size_t cap) {
      size_t sz = 64;
      while (sz < cap) sz <<= 1;
      slots.assign(sz, Slot{});
      used.clear();
      mask = sz - 1;
    }

    void grow() {
      std::vector<Slot> old = std::move(slots);
      const size_t nsz = old.size() << 1;
      slots.assign(nsz, Slot{});
      mask = nsz - 1;
      used.clear();
      for (const auto& s : old) {
        if (s.key == UINT64_MAX) continue;
        size_t idx = size_t(mix(s.key)) & mask;
        while (slots[idx].key != UINT64_MAX) idx = (idx + 1) & mask;
        slots[idx] = s;
        used.push_back(uint32_t(idx));
      }
    }

    inline ValT& upsert(uint64_t key) {
      if ((used.size() + 1) * 2 > slots.size()) grow();
      size_t idx = size_t(mix(key)) & mask;
      while (slots[idx].key != UINT64_MAX) {
        if (slots[idx].key == key) return slots[idx].val;
        idx = (idx + 1) & mask;
      }
      slots[idx].key = key;
      slots[idx].val = ValT(0);
      used.push_back(uint32_t(idx));
      return slots[idx].val;
    }

    inline ValT get(uint64_t key) const {
      if (used.empty()) return ValT(0);
      size_t idx = size_t(mix(key)) & mask;
      while (slots[idx].key != UINT64_MAX) {
        if (slots[idx].key == key) return slots[idx].val;
        idx = (idx + 1) & mask;
      }
      return ValT(0);
    }

    void clear_used(size_t max_keep_slots = 0) {
      if (max_keep_slots && slots.size() > max_keep_slots) {
        std::vector<Slot>().swap(slots);
        std::vector<uint32_t>().swap(used);
        init(256);
        return;
      }
      for (uint32_t s : used) {
        slots[s].key = UINT64_MAX;
        slots[s].val = ValT(0);
      }
      used.clear();
    }
  };

  struct Bk { uint32_t b0 = 0, b1 = 0, b2 = 0; };
  struct TouchedDoc { size_t d = 0, off = 0; uint32_t len = 0; };

  CompactModel<IdxT>& m;
  uint32_t V = 0, SEP = 0;
  size_t n_docs = 0, N0 = 0;
  std::vector<uint32_t> base_flat;
  std::vector<size_t> doc_off;
  std::vector<uint64_t> uni0, ctx_tf0;
  std::vector<uint32_t> rcs0;
  std::vector<Bk> ctx_bk0;
  uint64_t tot_c1_0 = 0;
  FlatU64Map<uint32_t> bi_base;

  explicit BigramDeltaEngine(CompactModel<IdxT>& model)
      : m(model), V(model.V), SEP(model.V), n_docs(model.n_docs), N0(model.total_tokens) {
    base_flat.resize(N0);
    doc_off.resize(n_docs + 1, 0);
    std::vector<uint32_t> buf;
    size_t pos = 0;
    for (size_t d = 0; d < n_docs; ++d) {
      doc_off[d] = pos;
      const size_t beg = size_t(m.doc_starts[d]) + 1, end = size_t(m.doc_starts[d + 1]);
      if (beg < end) {
        const uint32_t len = uint32_t(end - beg);
        const uint32_t* dv = m.doc_view(beg, end, buf);
        std::memcpy(base_flat.data() + pos, dv, size_t(len) * sizeof(uint32_t));
        pos += len;
      }
    }
    doc_off[n_docs] = pos;

    uni0.assign(V, 0ULL);
    rcs0.assign(V, 0u);
    ctx_tf0.assign(V, 0ULL);
    ctx_bk0.assign(V, Bk{});
    bi_base.init(std::max<size_t>(64, std::min<size_t>(N0 * 2 + 64, N0 + size_t(V) * 4 + 64)));
    for (size_t d = 0; d < n_docs; ++d) {
      const size_t lo = doc_off[d], hi = doc_off[d + 1];
      if (lo == hi) continue;
      uint32_t prev = SEP;
      for (size_t i = lo; i < hi; ++i) {
        const uint32_t w = base_flat[i];
        ++uni0[w];
        ++bi_base.upsert((uint64_t(prev) << 32) | uint64_t(w));
        prev = w;
      }
    }
    for (uint32_t s : bi_base.used) {
      const auto& sl = bi_base.slots[s];
      const uint32_t u = uint32_t(sl.key >> 32), y = uint32_t(sl.key), c = sl.val;
      ++rcs0[y];
      ++tot_c1_0;
      if (u < V) {
        ctx_tf0[u] += c;
        if (c == 1u) ++ctx_bk0[u].b0;
        else if (c == 2u) ++ctx_bk0[u].b1;
        else ++ctx_bk0[u].b2;
      }
    }
  }

  static inline void shift_bk(uint64_t old_c, uint64_t new_c, int32_t& b0, int32_t& b1, int32_t& b2) {
    if (old_c == 1ULL) --b0; else if (old_c == 2ULL) --b1; else if (old_c >= 3ULL) --b2;
    if (new_c == 1ULL) ++b0; else if (new_c == 2ULL) ++b1; else if (new_c >= 3ULL) ++b2;
  }

  void run(const std::vector<const Rule*>& rules, const std::vector<size_t>& rule_indices,
           bool loo, const gated::Cfg& cfg, bool use_cache, double before,
           int threads, std::vector<double>& uniq_gains) {
    if (rule_indices.empty()) return;
    const double* __restrict__ inv_p = inv2049_tbl();

    const size_t n_tasks = rule_indices.size();
    const size_t worker_bytes = size_t(64) * size_t(V) + std::min<size_t>(N0 * 4, size_t(64) << 20) + 65536;
    const size_t bi_mem_cap = std::max<size_t>(1, (size_t(1) << 30) / std::max<size_t>(1, worker_bytes));
    const size_t n_workers = std::min({n_tasks, bi_mem_cap, size_t(clamp_threads(threads))});
    const size_t rew_shrink_lim = std::max<size_t>(65536, N0 / 2);
    std::atomic<size_t> next{0};
    parallel_for(n_workers, int(n_workers), [&](size_t, size_t, int) {
      std::vector<int64_t> d_uni(V, 0), d_ctx_tf(V, 0);
      std::vector<int32_t> d_rcs(V, 0), d_b0(V, 0), d_b1(V, 0), d_b2(V, 0);
      std::vector<uint32_t> dirty_w, dirty_y, dirty_u;
      FlatU64Map<int64_t> d_bi;
      d_bi.init(256);

      std::vector<uint32_t> doc_uni, doc_lost_rcs, doc_u_tf;
      std::vector<int32_t> doc_db0, doc_db1, doc_db2;
      std::vector<uint32_t> du_w, du_y, du_u;
      FlatU64Map<uint32_t> doc_bi;
      if (loo) {
        doc_uni.assign(V, 0u);
        doc_lost_rcs.assign(V, 0u);
        doc_u_tf.assign(V, 0u);
        doc_db0.assign(V, 0);
        doc_db1.assign(V, 0);
        doc_db2.assign(V, 0);
        doc_bi.init(256);
      }
      doc_cache::State cs;
      if (use_cache) cs.init(V);
      gated::CacheStep csteps[doc_cache::kMaxTrieDepth * 2u];
      std::vector<uint32_t> rew_flat;
      std::vector<TouchedDoc> touched_docs;

      for (size_t tk; (tk = next.fetch_add(1, std::memory_order_relaxed)) < n_tasks; ) {
        const size_t ri = rule_indices[tk];
        const Rule& rule = *rules[ri];
        rew_flat.clear();
        touched_docs.clear();
        int64_t dN = 0;
        size_t max_len_after = 0;
        size_t total_hits = 0;

        for (size_t d = 0; d < n_docs; ++d) {
          const size_t lo = doc_off[d], hi = doc_off[d + 1];
          const uint32_t len = uint32_t(hi - lo);
          if (len < rule.from.len) {
            if (len > max_len_after) max_len_after = len;
            continue;
          }
          const uint32_t* src = base_flat.data() + lo;
          const size_t bef = rew_flat.size();
          const size_t h = rule.scan_slice(src, len, [&](size_t a, size_t b, bool put_to) {
            rew_flat.insert(rew_flat.end(), src + a, src + b);
            if (put_to) rew_flat.insert(rew_flat.end(), rule.to.begin(), rule.to.end());
          });
          if (!h) {
            if (len > max_len_after) max_len_after = len;
            continue;
          }
          total_hits += h;
          const size_t new_len_sz = rew_flat.size() - bef;
          if (new_len_sz > size_t(UINT32_MAX)) throw std::overflow_error("rewritten document length exceeds uint32_t limit");
          const uint32_t new_len = uint32_t(new_len_sz);
          if (new_len > max_len_after) max_len_after = new_len;
          touched_docs.push_back({d, bef, new_len});
          dN += int64_t(new_len) - int64_t(len);

          uint32_t prev = SEP;
          for (uint32_t i = 0; i < len; ++i) {
            const uint32_t w = src[i];
            if (d_uni[w] == 0) dirty_w.push_back(w);
            --d_uni[w];
            --d_bi.upsert((uint64_t(prev) << 32) | uint64_t(w));
            prev = w;
          }
          prev = SEP;
          const uint32_t* dst = rew_flat.data() + bef;
          for (uint32_t i = 0; i < new_len; ++i) {
            const uint32_t w = dst[i];
            if (d_uni[w] == 0) dirty_w.push_back(w);
            ++d_uni[w];
            ++d_bi.upsert((uint64_t(prev) << 32) | uint64_t(w));
            prev = w;
          }
        }

        if (!total_hits) continue;

        const uint64_t N_new = uint64_t(int64_t(N0) + dN);
        double after = 0.0;
        if (N_new > 0ULL) {
          int64_t d_tot_c1 = 0;
          const bool act_cache = use_cache && (max_len_after > 1);

          for (uint32_t s : d_bi.used) {
            const auto& sl = d_bi.slots[s];
            const int64_t delta = sl.val;
            if (!delta) continue;
            const uint32_t u = uint32_t(sl.key >> 32), y = uint32_t(sl.key);
            const uint64_t old_c = uint64_t(bi_base.get(sl.key));
            const uint64_t new_c = uint64_t(int64_t(old_c) + int64_t(delta));
            if (old_c == 0ULL && new_c > 0ULL) {
              if (d_rcs[y] == 0) dirty_y.push_back(y);
              ++d_rcs[y];
              ++d_tot_c1;
            } else if (old_c > 0ULL && new_c == 0ULL) {
              if (d_rcs[y] == 0) dirty_y.push_back(y);
              --d_rcs[y];
              --d_tot_c1;
            }
            if (u < V) {
              if (d_ctx_tf[u] == 0 && d_b0[u] == 0 && d_b1[u] == 0 && d_b2[u] == 0) dirty_u.push_back(u);
              d_ctx_tf[u] += delta;
              shift_bk(old_c, new_c, d_b0[u], d_b1[u], d_b2[u]);
            }
          }

          const uint64_t tot_c1_new = uint64_t(int64_t(tot_c1_0) + d_tot_c1);
          const bool has_d_bi = !d_bi.used.empty();

          double sum = 0.0, comp = 0.0;
          size_t ti = 0;
          for (size_t d = 0; d < n_docs; ++d) {
            const uint32_t* doc;
            uint32_t Le;
            if (ti < touched_docs.size() && touched_docs[ti].d == d) {
              doc = rew_flat.data() + touched_docs[ti].off;
              Le = touched_docs[ti].len;
              ++ti;
            } else {
              doc = base_flat.data() + doc_off[d];
              Le = uint32_t(doc_off[d + 1] - doc_off[d]);
            }
            if (!Le) continue;

            double doc_bits = 0.0;
            if (!loo) {
              const uint32_t w0 = doc[0];
              const double c0 = double(int64_t(uni0[w0]) + d_uni[w0]);
              doc_bits += token_bits(m.empirical_base(c0, double(N_new)));
              if (Le > 1u) {
                if (act_cache) { cs.reset(); cs.observe_first(w0); }
                for (uint32_t i = 1u; i < Le; ++i) {
                  const uint32_t u = doc[i - 1u], w = doc[i];
                  const uint64_t rcs_w = uint64_t(int64_t(rcs0[w]) + int64_t(d_rcs[w]));
                  const double q_0 = m.continuation_base(rcs_w, tot_c1_new);
                  gated::BaseLayer lay{};
                  size_t m_lay = 0;
                  const uint64_t kept = uint64_t(int64_t(ctx_tf0[u]) + d_ctx_tf[u]);
                  if (kept > 0ULL) {
                    const uint64_t bkey = (uint64_t(u) << 32) | uint64_t(w);
                    const uint64_t c_uy = uint64_t(int64_t(bi_base.get(bkey)) + (has_d_bi ? int64_t(d_bi.get(bkey)) : 0LL));
                    lay.is_unif = 0u;
                    lay.bin = uint8_t(Discounts::rbin(kept));
                    lay.ko = 2u;
                    lay.c = c_uy;
                    lay.b0 = uint32_t(int32_t(ctx_bk0[u].b0) + d_b0[u]);
                    lay.b1 = uint32_t(int32_t(ctx_bk0[u].b1) + d_b1[u]);
                    lay.b2 = uint32_t(int32_t(ctx_bk0[u].b2) + d_b2[u]);
                    lay.inv_val = __builtin_expect(kept <= 2048ULL, 1) ? inv_p[kept] : (1.0 / double(kept));
                    m_lay = 1;
                  }
                  uint32_t U0_cache = 0, c0_cache = 0, n_csteps = 0;
                  if (act_cache) CompactModel<IdxT>::em_run_cache_step(cs, doc, i, w, 1u, U0_cache, c0_cache, csteps, n_csteps);
                  const double P_final = gated::eval_token<false>(
                      cfg, q_0, &lay, m_lay, act_cache, uint64_t(i), U0_cache, c0_cache,
                      csteps, n_csteps, nullptr, nullptr);
                  doc_bits += token_bits(P_final);
                }
              }
            } else {
              uint32_t prev = SEP;
              for (uint32_t i = 0; i < Le; ++i) {
                const uint32_t w = doc[i];
                if (doc_uni[w] == 0u) du_w.push_back(w);
                ++doc_uni[w];
                ++doc_bi.upsert((uint64_t(prev) << 32) | uint64_t(w));
                prev = w;
              }
              uint64_t lost_c1 = 0;
              for (uint32_t s : doc_bi.used) {
                const auto& sl = doc_bi.slots[s];
                const uint32_t cnt = sl.val;
                const uint32_t u = uint32_t(sl.key >> 32), y = uint32_t(sl.key);
                const uint64_t g_cnt = uint64_t(int64_t(bi_base.get(sl.key)) + (has_d_bi ? int64_t(d_bi.get(sl.key)) : 0LL));
                if (g_cnt == uint64_t(cnt)) {
                  if (doc_lost_rcs[y] == 0u) du_y.push_back(y);
                  ++doc_lost_rcs[y];
                  ++lost_c1;
                }
                if (u < V) {
                  if (doc_u_tf[u] == 0u) du_u.push_back(u);
                  doc_u_tf[u] += cnt;
                  shift_bk(g_cnt, g_cnt - uint64_t(cnt), doc_db0[u], doc_db1[u], doc_db2[u]);
                }
              }

              const uint64_t fold_tokens = (N_new > Le) ? (N_new - Le) : 0ULL;
              const uint64_t fold_conts = (tot_c1_new > lost_c1) ? (tot_c1_new - lost_c1) : 0ULL;
              const uint32_t w0 = doc[0];
              const uint64_t g0 = uint64_t(int64_t(uni0[w0]) + d_uni[w0]);
              const uint64_t c0 = (g0 > doc_uni[w0]) ? (g0 - doc_uni[w0]) : 0ULL;
              doc_bits += token_bits(m.empirical_base(double(c0), double(fold_tokens)));
              if (Le > 1u) {
                if (act_cache) { cs.reset(); cs.observe_first(w0); }
                for (uint32_t i = 1u; i < Le; ++i) {
                  const uint32_t u = doc[i - 1u], w = doc[i];
                  const uint64_t rcs_w = uint64_t(int64_t(rcs0[w]) + int64_t(d_rcs[w]) - int64_t(doc_lost_rcs[w]));
                  const double q_0 = m.continuation_base(rcs_w, fold_conts);
                  gated::BaseLayer lay{};
                  size_t m_lay = 0;
                  const uint64_t kept = uint64_t(int64_t(ctx_tf0[u]) + d_ctx_tf[u] - int64_t(doc_u_tf[u]));
                  if (kept > 0ULL) {
                    const uint64_t bkey = (uint64_t(u) << 32) | uint64_t(w);
                    const uint64_t c_uy = uint64_t(int64_t(bi_base.get(bkey)) +
                                                   (has_d_bi ? int64_t(d_bi.get(bkey)) : 0LL) -
                                                   int64_t(doc_bi.get(bkey)));
                    lay.is_unif = 0u;
                    lay.bin = uint8_t(Discounts::rbin(kept));
                    lay.ko = 2u;
                    lay.c = c_uy;
                    lay.b0 = uint32_t(int32_t(ctx_bk0[u].b0) + d_b0[u] + doc_db0[u]);
                    lay.b1 = uint32_t(int32_t(ctx_bk0[u].b1) + d_b1[u] + doc_db1[u]);
                    lay.b2 = uint32_t(int32_t(ctx_bk0[u].b2) + d_b2[u] + doc_db2[u]);
                    lay.inv_val = __builtin_expect(kept <= 2048ULL, 1) ? inv_p[kept] : (1.0 / double(kept));
                    m_lay = 1;
                  }
                  uint32_t U0_cache = 0, c0_cache = 0, n_csteps = 0;
                  if (act_cache) CompactModel<IdxT>::em_run_cache_step(cs, doc, i, w, 1u, U0_cache, c0_cache, csteps, n_csteps);
                  const double P_final = gated::eval_token<false>(
                      cfg, q_0, &lay, m_lay, act_cache, uint64_t(i), U0_cache, c0_cache,
                      csteps, n_csteps, nullptr, nullptr);
                  doc_bits += token_bits(P_final);
                }
              }

              for (uint32_t w : du_w) doc_uni[w] = 0u;
              du_w.clear();
              for (uint32_t y : du_y) doc_lost_rcs[y] = 0u;
              du_y.clear();
              for (uint32_t u : du_u) { doc_u_tf[u] = 0u; doc_db0[u] = doc_db1[u] = doc_db2[u] = 0; }
              du_u.clear();
              doc_bi.clear_used(65536);
            }

            const double t = sum + doc_bits;
            comp += (std::abs(sum) >= std::abs(doc_bits)) ? ((sum - t) + doc_bits) : ((doc_bits - t) + sum);
            sum = t;
          }
          after = sum + comp;
        }

        uniq_gains[ri + 1] = before - after;

        if (rew_flat.capacity() > rew_shrink_lim) std::vector<uint32_t>().swap(rew_flat);
        for (uint32_t w : dirty_w) d_uni[w] = 0;
        dirty_w.clear();
        for (uint32_t y : dirty_y) d_rcs[y] = 0;
        dirty_y.clear();
        for (uint32_t u : dirty_u) { d_ctx_tf[u] = 0; d_b0[u] = d_b1[u] = d_b2[u] = 0; }
        dirty_u.clear();
        d_bi.clear_used(65536);
      }
    });
  }
};

template <typename IdxT>
void dispatch_unigram_cache_gains(CompactModel<IdxT>& m, const std::vector<const Rule*>& unique, bool loo,
                                  std::vector<double>& out_uniq) {
  const size_t K = unique.size(), nd = (m.doc_starts.size() > 1) ? (m.doc_starts.size() - 1) : 0;
  if (!K || !nd || !m.total_tokens) return;
  const auto& gates = m.cache_gates();
  const double inv_V = 1.0 / double(m.V), epsV = kUnigramEps * double(m.V);
  struct Prefix {
    uint32_t U0 = 0, c0 = 0;
    double P = 0, k_0 = 1, g_i = 0, u_i = 0;
  };
  auto prefix = [&](uint64_t z, uint32_t u, uint64_t c, double pg, Prefix* out) {
    if (!z) return pg;
    const uint32_t band = gated::u0_bin_of(z, u);
    const double pi = gates[gated::idx_cache_ord1_pi0(band)];
    const double phi = z > u ? gates[gated::idx_cache_ord1_phi0(band)] : 0.0;
    const double seen = c ? (1.0 - phi) / u : 0.0;
    const double repeat = c > 1 ? phi * double(c - 1) / double(z - u) : 0.0;
    const double p = pi * pg + (1.0 - pi) * (repeat + seen);
    if (out) {
      out->k_0 = pi;
      const double scale = kInvLn2 * (1.0 - pi) / p;
      out->g_i = repeat ? scale * repeat / double(z - u) : 0.0;
      out->u_i = out->g_i - scale * seen / u;
    }
    return p;
  };
  std::vector<uint32_t> head(m.V, 0u), next(K + 1, 0u);
  std::vector<uint64_t> glob_cnt(m.V, 0ULL);
  for (uint32_t w = 0; w < m.V; ++w) glob_cnt[w] = uint64_t(m.root_occ[w]);
  for (size_t c = 0; c < K; ++c) {
    const uint32_t w = unique[c]->from[0];
    if (w < m.V && glob_cnt[w] > 0ULL && unique[c]->to.len >= 2u) {
      next[c + 1] = head[w];
      head[w] = uint32_t(c + 1);
    }
  }

  const auto doc_order = m.sorted_doc_order();
  if (doc_order.empty()) return;
  const int nt = worker_count(doc_order.size(), m.threads);
  const bool direct_v = (m.V <= doc_cache::kDirectVMax);
  auto zero_loss = [](const BaseZeroAcc& bz, double dn) {
    double s = 0.0;
    if (dn > 0.0) {
      if (bz.cnt) s -= double(bz.cnt) * fast_log2_pos(1.0 + (bz.alpha_sum / double(bz.cnt)) * dn);
      if (bz.lo_cnt) s -= double(bz.lo_cnt) * fast_log2_pos(1.0 + (bz.lo_alpha_sum / double(bz.lo_cnt)) * dn);
    }
    return s;
  };
  std::vector<BaseWordGradD> local(K);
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
    doc_cache::RootTable cache;
    cache.init(m.V);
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
    std::vector<BaseWordGradD> doc_w_alpha(direct_v ? m.V : 0u);
    std::vector<uint32_t> doc_w_alpha_used;
    std::unordered_map<uint32_t, BaseWordGradD> doc_w_alpha_fb;
    auto act_get = [&](uint32_t tok) { return direct_v ? act_head[tok] : act_head_fb.get(tok); };
    auto act_push = [&](uint32_t tok, uint32_t dci, uint32_t mult) {
      if (direct_v) {
        uint32_t& hd = act_head[tok];
        if (!hd) act_used.push_back(tok);
        act_pool.push_back({dci, mult, hd});
        hd = uint32_t(act_pool.size());
      } else {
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
          for (uint32_t t : doc_w_alpha_used) doc_w_alpha[t] = {};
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
      cache.clear();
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
        Prefix qout;
        qout.U0 = cache.distinct();
        qout.c0 = cache.uni_get(w);
        qout.P = prefix(i, qout.U0, qout.c0, p_glob, &qout);
        const double bits_00 = fast_token_bits(qout.P);
        const double through_g = before_g + qout.g_i, through_u = before_u + qout.u_i;
        double pos_rho = 0.0, pos_alpha = 0.0;
        if (N_fold > 0ULL && qout.P > kProbFloor && qout.P < 1.0) {
          pos_rho = (qout.k_0 * p_glob) / qout.P;
          const double alpha_i = (qout.k_0 * inv_Zf) / qout.P;
          pos_alpha = alpha_i;
          doc_r1 += pos_rho;
          doc_r2 += pos_rho * pos_rho;
          if (c_f > 0ULL) {
            wk.g_num[w].R1 += alpha_i;
            wk.g_num[w].R2 += alpha_i * alpha_i;
            if (loo) {
              if (direct_v) {
                if (doc_w_alpha[w].R1 == 0.0) doc_w_alpha_used.push_back(w);
                doc_w_alpha[w].R1 += alpha_i;
                doc_w_alpha[w].R2 += alpha_i * alpha_i;
              } else {
                auto& ga = doc_w_alpha_fb[w];
                ga.R1 += alpha_i;
                ga.R2 += alpha_i * alpha_i;
              }
            }
          } else {
            BaseZeroAcc::record<true>(uni_zero, locks, w, d, alpha_i);
          }
        }
        if (i >= 1u) {
          for (uint32_t e = act_get(w); e; e = act_pool[e - 1u].next) {
            const auto& ent = act_pool[e - 1u];
            auto& ds = dcands[ent.dci];
            const uint32_t src_w = unique[ds.cid]->from[0], h_src = cache.uni_get(src_w);
            const uint64_t delta_c = uint64_t(ent.mult) * h_src;
            if (delta_c) {
              const uint32_t sh = uint32_t(unique[ds.cid]->to.len - 1u);
              const uint64_t dz = uint64_t(sh) * h_src;
              const uint32_t u = uint32_t(int64_t(qout.U0) + ds.cut_delta);
              const uint64_t f_w = loo ? (glob_cnt[src_w] - uint64_t(get_dcnt(src_w))) : glob_cnt[src_w];
              const uint64_t N_new = N_fold + uint64_t(sh) * f_w;
              const double Z_new = double(N_new) + epsV;
              const double p_glob_new = (N_new > 0ULL) ? ((double(c_f + uint64_t(ent.mult) * f_w) + kUnigramEps) / Z_new) : inv_V;
              const double p = prefix(i + dz, u, qout.c0 + delta_c, p_glob_new, nullptr);
              ds.gain += bits_00 - fast_token_bits(p) + qout.g_i * double(dz) - qout.u_i * ds.cut_delta;
              if (pos_alpha > 0.0) {
                ds.r1 += pos_rho;
                ds.r2 += pos_rho * pos_rho;
                const double d_eff = double(uint64_t(ent.mult) * f_w) * (Z_fold / Z_new);
                if (d_eff > 0.0) ds.gain -= fast_log2_pos(1.0 + pos_alpha * d_eff);
              }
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
            } else {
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
              const uint64_t c_uni = uint64_t(pc == w ? 0u : cache.uni_get(pc)) + uint64_t(m_tot) * uint64_t(h_src) + uint64_t(m_prev);
              const double P_j = prefix(Z_cur, U_cur, c_uni, pj_g, nullptr);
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
        (void)cache.uni_get_and_inc(w);
      }
      wk.sum_r1 += doc_r1;
      wk.sum_r2 += doc_r2;
      auto correct_fold = [&](uint32_t cid, uint32_t hits, double r1, double r2) {
        const auto& to = unique[cid]->to;
        const uint32_t w = unique[cid]->from[0], sh = uint32_t(to.len - 1u);
        const uint64_t H = glob_cnt[w], f_w = H - hits;
        const double dz_full = double(sh * H), dz_doc = double(sh * f_w);
        const double u_full = -dz_full / (Z_glob_full + dz_full), u_doc = -dz_doc / (Z_fold + dz_doc);
        double adj = hessian_log_loss(u_doc * r1, u_doc * u_doc * r2) - hessian_log_loss(u_full * r1, u_full * u_full * r2);
        const double Zs_doc = Z_fold / (Z_fold + dz_doc), Zs_full = Z_glob_full / (Z_glob_full + dz_full);
        for (uint32_t j = 0u; j < to.len; ++j) {
          const uint32_t pc = to[j];
          if (pc == w || std::find(to.begin(), to.begin() + j, pc) != to.begin() + j) continue;
          const uint32_t cnt = get_dcnt(pc);
          if (!cnt) continue;
          const uint32_t mult = uint32_t(std::count(to.begin() + j, to.end(), pc));
          const double d_full = double(mult * H) * Zs_full, d_doc = double(mult * f_w) * Zs_doc;
          if (cnt == glob_cnt[pc]) {
            // Only the document containing every occurrence can write this zero-fold accumulator.
            const auto& bz = uni_zero[pc];
            adj += zero_loss(bz, d_doc) - zero_loss(bz, d_full);
          } else {
            BaseWordGradD ga{};
            if (direct_v) ga = doc_w_alpha[pc];
            else if (auto it = doc_w_alpha_fb.find(pc); it != doc_w_alpha_fb.end()) ga = it->second;
            adj += hessian_log_loss(d_doc * ga.R1, d_doc * d_doc * ga.R2)
                 - hessian_log_loss(d_full * ga.R1, d_full * d_full * ga.R2);
          }
          if (!hits) {
            // At the first occurrence the cache has zero mass, so the numerator ratio is unscaled.
            const double cf = double(glob_cnt[pc] - cnt) + kUnigramEps;
            adj -= fast_log2_pos((cf + double(mult * f_w)) / (cf + d_doc));
          }
        }
        wk.gain[cid] -= adj;
      };
      for (auto& ds : dcands) {
        const uint32_t cid = ds.cid, w = unique[cid]->from[0];
        if (L > 1u) close_iv(ds, cache.uni_get(w));
        wk.gain[cid] += ds.gain;
        if (loo && N_fold) correct_fold(cid, ds.hits, std::max(0.0, doc_r1 - ds.r1), std::max(0.0, doc_r2 - ds.r2));
        auto& lk = locks[cid & 2047u];
        lk.lock();
        local[cid].R1 += ds.r1;
        local[cid].R2 += ds.r2;
        lk.unlock();
      }
      // At most 32 folds need a dense pass; smaller missed folds lose < 1/32 of the full denominator.
      if (loo && N_fold && uint64_t(L) * 32 >= m.total_tokens) {
        for (uint32_t cid = 0; cid < K; ++cid)
          if (!get_dcnt(unique[cid]->from[0])) correct_fold(cid, 0u, doc_r1, doc_r2);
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
    const double cR1 = std::max(0.0, sum_r1 - local[c].R1), cR2 = std::max(0.0, sum_r2 - local[c].R2);
    const double u_den = -double(uint64_t(sh) * H) / (Z_glob_full + double(uint64_t(sh) * H));
    const double dL_den = hessian_log_loss(u_den * cR1, u_den * u_den * cR2);
    const double Z_scale = Z_glob_full / (Z_glob_full + double(uint64_t(sh) * H));
    double dL_num = 0.0;
    for (uint32_t j = 0u; j < to.len; ++j) {
      const uint32_t pc = to[j];
      if (pc == w || std::find(to.begin(), to.begin() + j, pc) != to.begin() + j) continue;
      const uint32_t mult = uint32_t(std::count(to.begin() + j, to.end(), pc));
      const double d_num = double(uint64_t(mult) * H) * Z_scale;
      if (g_num[pc].R1 > 0.0) {
        dL_num += hessian_log_loss(d_num * g_num[pc].R1, d_num * d_num * g_num[pc].R2);
      }
      dL_num += zero_loss(uni_zero[pc], d_num);
    }
    out_uniq[c + 1] -= (dL_den + dL_num);
  }
}

#ifdef AG_PART
#if AG_PART != 1
extern template struct CompactModel<uint32_t>;
extern template std::unique_ptr<CompactModel<uint32_t>> build_model<uint32_t>(const Documents&, uint32_t, int, bool*, bool, bool);
extern template struct BigramDeltaEngine<uint32_t>;
extern template void dispatch_unigram_cache_gains<uint32_t>(CompactModel<uint32_t>&, const std::vector<const Rule*>&, bool, std::vector<double>&);
#endif
#if AG_PART != 2
extern template struct CompactModel<uint64_t>;
extern template std::unique_ptr<CompactModel<uint64_t>> build_model<uint64_t>(const Documents&, uint32_t, int, bool*, bool, bool);
extern template struct BigramDeltaEngine<uint64_t>;
extern template void dispatch_unigram_cache_gains<uint64_t>(CompactModel<uint64_t>&, const std::vector<const Rule*>&, bool, std::vector<double>&);
#endif
#if AG_PART != 3
extern template struct PerturbTurboBase<uint32_t>;
extern template struct PerturbTurboEngine<uint32_t>;
#endif
#if AG_PART != 4
extern template struct PerturbTurboBase<uint64_t>;
extern template struct PerturbTurboEngine<uint64_t>;
#endif

#if AG_PART == 1
template struct CompactModel<uint32_t>;
template std::unique_ptr<CompactModel<uint32_t>> build_model<uint32_t>(const Documents&, uint32_t, int, bool*, bool, bool);
template struct BigramDeltaEngine<uint32_t>;
template void dispatch_unigram_cache_gains<uint32_t>(CompactModel<uint32_t>&, const std::vector<const Rule*>&, bool, std::vector<double>&);
#elif AG_PART == 2
template struct CompactModel<uint64_t>;
template std::unique_ptr<CompactModel<uint64_t>> build_model<uint64_t>(const Documents&, uint32_t, int, bool*, bool, bool);
template struct BigramDeltaEngine<uint64_t>;
template void dispatch_unigram_cache_gains<uint64_t>(CompactModel<uint64_t>&, const std::vector<const Rule*>&, bool, std::vector<double>&);
#elif AG_PART == 3
template struct PerturbTurboBase<uint32_t>;
template struct PerturbTurboEngine<uint32_t>;
#elif AG_PART == 4
template struct PerturbTurboBase<uint64_t>;
template struct PerturbTurboEngine<uint64_t>;
#else
#error "AG_PART must be 1, 2, 3, or 4"
#endif
#endif  // AG_PART

// ============================================================================
// [7] Session (std::variant State Machine) & C ABI (extern "C" ag_*)
// ============================================================================
#if !defined(AG_PART) || AG_PART == 4
inline std::unique_ptr<ModelBase> build_index(const Documents& docs, uint32_t vocab_size, int n_threads,
                                              bool lightweight = false, bool need_rep = true) {
  if (!vocab_size || vocab_size > kMaxVocab) throw std::invalid_argument("invalid vocabulary size");
  const int nt = clamp_threads(n_threads);
  if (!docs.valid(vocab_size, nt)) throw std::invalid_argument("token exceeds vocabulary");
  if (!force_64bit_env() && docs.total() <= SIZE_MAX - docs.size() - 1 && docs.total() + docs.size() + 1 <= kNarrowLengthMax) {
    bool overflow = false;
    if (auto m = build_model<uint32_t>(docs, vocab_size, nt, &overflow, lightweight, need_rep)) return m;
    if (!overflow) throw std::runtime_error("failed to build model");
  }

  if (auto m = build_model<uint64_t>(docs, vocab_size, nt, nullptr, lightweight, need_rep)) return m;
  throw std::runtime_error("failed to build 64-bit model");
}

inline std::unique_ptr<ModelBase> load_model_dispatch(const char* path, int n_threads, bool verify = false) {
  auto req = [](bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); };
  MMapFile mf;
  req(mf.open(path), "failed to open model file");
  req(mf.size >= sizeof(AgmleHeader), "truncated ANYGRAM2 header");
  AgmleHeader hdr{};
  std::memcpy(&hdr, mf.addr, sizeof(hdr));
  req(std::memcmp(hdr.magic, kAgmleMagic, 8) == 0, "invalid ANYGRAM2 magic");
  req(hdr.version == kAgmleVersion, "unsupported ANYGRAM2 version");
  req(hdr.reserved64[0] == gated::kSchemaTag, "incompatible ANYGRAM2 parameter schema (expected F408); refit the model");
  constexpr uint8_t known_flags = kFlagHasLooInf | kFlagHasDeg1Inline | kFlagHasCompactSeq | kFlagHasFlat24 |
                                  kFlagHasDocCache | kFlagHasChecksum | kFlagHasColdNodes;
  req(!(hdr.flags & ~known_flags), "invalid ANYGRAM2 flags");
  req(hdr.format_mode == kFormatFlatMmap, "invalid ANYGRAM2 format mode");
  req(hdr.idx_bytes == 4 || hdr.idx_bytes == 8, "invalid ANYGRAM2 index width");
  req(hdr.node_layout == (hdr.idx_bytes == 8 ? kLayoutWide : kLayoutNarrow), "incompatible ANYGRAM2 layout tag; refit the model");
  req(((hdr.flags & kFlagHasFlat24) != 0u) == (hdr.idx_bytes == 4), "inconsistent ANYGRAM2 flat layout flag");
  req(hdr.V && hdr.V <= kMaxVocab, "invalid ANYGRAM2 vocab size");
  req(hdr.eps == kUnigramEps, "incompatible ANYGRAM2 unigram smoothing; refit the model");
  req(CompactSeq::valid_mode(hdr.corpus_mode), "invalid ANYGRAM2 corpus mode");
  req(hdr.edge_mode <= kMaxEdgeMode, "invalid ANYGRAM2 edge mode");
  req(hdr.edge_w == edge_byte_width(static_cast<EdgeMode>(hdr.edge_mode)), "invalid ANYGRAM2 edge width");
  if (hdr.flags & kFlagHasLooInf) req(std::isfinite(hdr.loo_inf_bits) && hdr.loo_inf_bits >= 0.0, "invalid ANYGRAM2 loo_inf_bits");
  for (double d : hdr.discounts) req(std::isfinite(d), "invalid ANYGRAM2 discount parameter");
  if (verify) {
    req((hdr.flags & kFlagHasChecksum) != 0, "missing ANYGRAM2 checksum");
    const size_t data_len = mf.size - sizeof(AgmleHeader);
    const ByteSeg seg{0ULL, mf.addr + sizeof(AgmleHeader), data_len};
    req(hash_agmle_parallel(hdr, &seg, data_len ? 1u : 0u, data_len, clamp_threads(n_threads)) == hdr.checksum, "ANYGRAM2 checksum mismatch");
  }

  const uint64_t max_idx = (hdr.idx_bytes == 4) ? uint64_t(UINT32_MAX) : (1ULL << 40);
  req(hdr.n_states >= 1 && hdr.n_states <= max_idx && hdr.n_inline <= hdr.n_states, "invalid ANYGRAM2 state count");
  req(hdr.n_pair2 <= max_idx && hdr.corpus_len <= max_idx && hdr.n_docs <= max_idx, "invalid ANYGRAM2 table dimensions");
  req(hdr.n_states <= max_idx - hdr.n_pair2 && (hdr.n_states + hdr.n_pair2) <= max_idx - hdr.corpus_len, "ANYGRAM2 index overflow");
  if (hdr.idx_bytes == 4) {
    req(hdr.n_states <= (1ULL << 31), "invalid ANYGRAM2 32-bit state count");
    req(hdr.corpus_len <= kNarrowLengthMax, "ANYGRAM2 narrow stream too long");
  }
  const uint64_t max_dst_hdr = hdr.n_states + hdr.n_pair2 + hdr.corpus_len;
  const EdgeMode hdr_em = static_cast<EdgeMode>(hdr.edge_mode);
  req(edge_mode_fits(hdr_em, hdr.V, max_dst_hdr), "ANYGRAM2 edge mode capacity exceeded");
  if (hdr.corpus_len == 0) req(hdr.n_states == 1 && hdr.n_pair2 == 0 && hdr.total_tokens == 0 && hdr.tot_c1 == 0, "invalid empty ANYGRAM2 header");
  else req(hdr.n_docs >= 1 && hdr.total_tokens <= hdr.corpus_len && (hdr.corpus_len - hdr.total_tokens) == hdr.n_docs + 1, "inconsistent ANYGRAM2 corpus dimensions");
  std::unique_ptr<ModelBase> m = (hdr.idx_bytes == 4) ? std::unique_ptr<ModelBase>(CompactModel<uint32_t>::load_from_mmap(std::move(mf), hdr, n_threads, verify))
                                                      : std::unique_ptr<ModelBase>(CompactModel<uint64_t>::load_from_mmap(std::move(mf), hdr, n_threads, verify));
  req(bool(m), "corrupted or truncated ANYGRAM2 file");
  return m;
}

inline std::unique_ptr<ModelBase> fit_joint(const Documents& docs, uint32_t vocab_size, int threads,
                                            bool keep_transient_rep = false) {
  auto m = build_index(docs, vocab_size, threads);
  m->gates = m->solve_joint();
  if (!keep_transient_rep) m->release_transient_rep();
  m->install_base();
  m->saved_cache = true;
  return m;
}

struct Session {
  struct FittedState { std::unique_ptr<ModelBase> model; };
  struct PendingWords {
    BigVec<Word> flat_words;
    BigVec<Id> doc_lens;
  };

  std::variant<FittedState, PendingWords> state;
  Word vocab = 0;
  int threads = 1;
  std::mutex scores_mu, gains_mu;
  std::unordered_map<uint64_t, double> scores;

  Session(const Word* x, const Id* lengths, size_t n, Word v, unsigned nt, bool keep_transient_rep = false)
      : vocab(v), threads(clamp_threads(int(nt))) {
    Documents packed(x, lengths, n);
    state = FittedState{fit_joint(packed, vocab, threads, keep_transient_rep)};
  }

  Session(std::unique_ptr<ModelBase> loaded, unsigned nt)
      : vocab(loaded->V), threads(clamp_threads(int(nt))) {
    loaded->threads = threads;
    state = FittedState{std::move(loaded)};
  }

  void save(const char* path, int32_t save_cache = -1) {
    auto& m = fitted();
    if (save_cache > 0) m.cache_gates();
    if (!m.save_model(path, save_cache != 0)) {
      throw std::runtime_error("failed to save ANYGRAM2 model");
    }
  }

  ModelBase& fitted() {
    if (auto* pend = std::get_if<PendingWords>(&state)) {
      Documents packed(pend->flat_words.data(), pend->doc_lens.data(), pend->doc_lens.size());
      state = FittedState{fit_joint(packed, vocab, threads)};
    }
    return *std::get<FittedState>(state).model;
  }

  double training(Id order, bool loo, bool use_cache = false) {
    auto& model = fitted();
    if (model.max_doc_len <= 1) use_cache = false;
    // Keep the fitted LOO total separate: its floating-point reduction differs from a finite-order pass.
    const uint64_t key_order = order > model.max_doc_len ? model.max_doc_len + 1 : order;
    const uint64_t key = 4 * key_order + (use_cache ? 2ULL : 0ULL) + uint64_t(loo);
    {
      std::lock_guard<std::mutex> lk(scores_mu);
      if (auto it = scores.find(key); it != scores.end()) return it->second;
    }
    if (use_cache) model.cache_gates();
    const double val = model.em_tree_train_bits(order, loo, use_cache);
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
      if (rule.may_overflow(len)) rule.rewritten_length(len, rule.count_slice(src, len));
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
                  bool use_cache = false) {
    if (rules.empty()) return;
    auto& base = fitted();
    const Batch batch(rules, base);
    if (batch.unique.empty()) { std::fill_n(out, rules.size(), 0.0); return; }
    std::vector<double> uniq_gains(batch.unique.size() + 1, 0.0);
    auto* m32 = dynamic_cast<CompactModel<uint32_t>*>(&base);
    auto* m64 = m32 ? nullptr : dynamic_cast<CompactModel<uint64_t>*>(&base);
    if (!m32 && !m64) throw std::logic_error("unsupported model index width");
    auto all_single_splits = [&]() {
      return std::all_of(batch.unique.begin(), batch.unique.end(), [&](const Rule* r) {
        return r->from.len == 1 && r->to.len >= 2 && r->to.len <= 256 &&
               std::all_of(r->to.begin(), r->to.end(), [&](Word w) { return w < base.V; });
      });
    };
    auto all_turbo_eligible = [&](bool ban_split_w_in_b) {
      return std::all_of(batch.unique.begin(), batch.unique.end(), [&](const Rule* r) {
        if (r->from.len < 1 || r->from.len > 256 || r->to.len < 1 || r->to.len > 256) return false;
        bool all_in_v = true;
        for (Word w : r->to) {
          if (w >= kMaxVocab) return false;
          if (w >= base.V) all_in_v = false;
        }
        if (ban_split_w_in_b && r->from.len == 1 && r->to.len >= 2 && all_in_v &&
            std::find(r->to.begin(), r->to.end(), r->from[0]) != r->to.end()) return false;
        return true;
      });
    };
    if (!use_cache && order == 1) {
      auto run_u = [&](auto* cm) {
        if (loo) {
          Unigram::dispatch_loo(*cm, batch.unique, uniq_gains);
        } else {
          steal_chunks(batch.unique.size(), 32, cm->threads, [&](size_t i, int) {
            uniq_gains[i + 1] = Unigram::gain_no_loo(*cm, *batch.unique[i], batch.occurrences[i]);
          });
        }
      };
      if (m32) run_u(m32);
      else run_u(m64);
    } else if (use_cache && !exact && order == 1 && base.total_tokens > 0 && all_single_splits()) {
      if (m32) dispatch_unigram_cache_gains(*m32, batch.unique, loo, uniq_gains);
      else dispatch_unigram_cache_gains(*m64, batch.unique, loo, uniq_gains);
    } else {
      bool turbo_ok = false;
      const bool cache_eff_req = use_cache && (base.max_doc_len > 1);
      if (!exact && order == 0 && (loo || cache_eff_req) && base.total_tokens > 0 &&
          base.stream_len() >= 4 && all_turbo_eligible(!cache_eff_req)) {
        if (cache_eff_req) base.cache_gates();
        auto try_turbo = [&](auto* cm) -> bool {
          using IdxT = typename std::decay_t<decltype(*cm)>::Index;
          if (!PerturbTurboEngine<IdxT>::can_run_turbo(*cm, batch.unique)) return false;
          std::lock_guard<std::mutex> glk(gains_mu);
          PerturbTurboEngine<IdxT>(*cm).run(batch.unique, loo, cache_eff_req, uniq_gains.data() + 1);
          return true;
        };
        turbo_ok = m32 ? try_turbo(m32) : try_turbo(m64);
      }
      if (!turbo_ok) {
        const bool fast_finite = (!exact && order >= 2u);
        const double before = training(order, loo, use_cache);
        if (fast_finite && use_cache) base.cache_gates();
        const auto schedule = batch.by_frequency();
        std::vector<size_t> rem_schedule;
        if (fast_finite && order == 2u && base.stream_len() <= (size_t(1) << 25)) {
          std::vector<size_t> in_vocab_sched;
          in_vocab_sched.reserve(schedule.size());
          for (size_t i : schedule) {
            const Rule& r = *batch.unique[i];
            const bool in_v = std::all_of(r.to.begin(), r.to.end(), [&](Word w) { return w < vocab; });
            if (in_v) in_vocab_sched.push_back(i);
            else rem_schedule.push_back(i);
          }
          if (!in_vocab_sched.empty()) {
            auto run_bi = [&](auto* cm) {
              using IdxT = typename std::decay_t<decltype(*cm)>::Index;
              BigramDeltaEngine<IdxT>(*cm).run(batch.unique, in_vocab_sched, loo, base.cfg_,
                                               use_cache, before, threads, uniq_gains);
            };
            if (m32) run_bi(m32);
            else run_bi(m64);
          }
        } else {
          rem_schedule = schedule;
        }
        if (!rem_schedule.empty()) {
          const size_t mem_cap = std::max<size_t>(1, (size_t(2) << 30) / 64 / std::max<size_t>(1, base.stream_len()));
          const size_t lanes = std::min({rem_schedule.size(), mem_cap, size_t(threads)});
          // Nested pool calls run serially. Give large refits the pool if rules alone would leave half of it idle.
          const size_t outer = lanes * 2 <= size_t(threads) && base.stream_len() >= size_t(threads) * 16384 ? 1 : lanes;
          const int inner = outer == 1 ? threads : 1;
          std::atomic<size_t> next{0};
          parallel_for(outer, int(outer), [&](size_t, size_t, int) {
            BigVec<Word> wf;
            BigVec<Id> wl;
            for (size_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < rem_schedule.size(); ) {
              const size_t i = rem_schedule[k];
              Word nv = vocab;
              if (!base.rewrite_flat(*batch.unique[i], true, wf, wl, nv)) continue;
              Documents docs(wf.data(), wl.data(), wl.size());
              if (fast_finite && nv == vocab) {
                auto refit = build_index(docs, nv, inner, true, false);
                const double after = refit->em_tree_train_bits(order, loo, use_cache, &base.cfg_);
                uniq_gains[i + 1] = before - after;
              } else {
                auto refit = fit_joint(docs, nv, inner);
                const double after = refit->em_tree_train_bits(order, loo, use_cache);
                uniq_gains[i + 1] = before - after;
              }
            }
          });
        }
        if (fast_finite) ag_trim_heap();
      }
    }
    // Emit delta_bits = after - before (negative means fewer bits / better); canonicalize -0.0 to +0.0.
    for (size_t i = 0; i < batch.slot.size(); ++i) {
      const double delta = -uniq_gains[batch.slot[i]];
      out[i] = (delta == 0.0) ? 0.0 : delta;
    }
  }
};

inline bool valid_loo(double threshold) { return std::isfinite(threshold) && threshold <= 1.0; }

template <class F> const char* checked(F f) noexcept {
  static thread_local std::string error;
  try { f(); return nullptr; } catch (const std::exception& e) { error = e.what(); return error.c_str(); }
}

#endif  // !defined(AG_PART) || AG_PART == 4
}  // namespace ag

#if !defined(AG_PART) || AG_PART == 4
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

AG_API void ag_free(void* handle) { delete static_cast<ag::Session*>(handle); }

AG_API const char* ag_bits(ag::Session* s, const uint32_t* x, const uint32_t* lengths, size_t n,
                           uint32_t order, double loo, bool use_cache,
                           double* output, double* total) {
  return ag::checked([&] {
    if (!s || !total) throw std::invalid_argument("null pointer argument");
    if (!ag::valid_loo(loo)) throw std::invalid_argument("invalid loo threshold");
    if (lengths && n > 0 && !x && std::any_of(lengths, lengths + n, [](uint32_t l) { return l > 0; }))
      throw std::invalid_argument("null token buffer");
    if (!lengths) *total = s->training(order, loo >= 0, use_cache);
    else {
      auto& m = s->fitted();
      if (use_cache) m.cache_gates();
      *total = m.em_tree_eval_bits(x, lengths, n, order, loo, use_cache, output);
    }
  });
}

AG_API const char* ag_next_probs(ag::Session* s, const uint32_t* prefix, size_t prefix_len,
                                 uint32_t order, bool use_cache, double* out_probs) {
  return ag::checked([&] {
    if (!s || !out_probs || (prefix_len > 0 && !prefix)) throw std::invalid_argument("null pointer argument");
    auto& m = s->fitted();
    if (use_cache) m.cache_gates();
    m.em_tree_next_probs(prefix, prefix_len, order, use_cache, out_probs);
  });
}

AG_API const char* ag_generate(ag::Session* s, const uint32_t* prefix, size_t prefix_len,
                               size_t max_tokens, uint32_t order, double temperature,
                               int64_t eos_token, uint64_t seed, bool use_cache,
                               uint32_t* out_tokens, size_t* out_len) {
  return ag::checked([&] {
    if (!s || !out_len || (prefix_len > 0 && !prefix) || (max_tokens > 0 && !out_tokens))
      throw std::invalid_argument("null pointer argument");
    auto& m = s->fitted();
    if (use_cache) m.cache_gates();
    *out_len = m.em_tree_generate(prefix, prefix_len, max_tokens, order, temperature, eos_token,
                                  seed, use_cache, out_tokens);
  });
}

AG_API const char* ag_base_params(ag::Session* s, double* out) {
  return ag::checked([&] {
    if (!s || !out) throw std::invalid_argument("null pointer argument");
    const auto& g = s->fitted().gates;
    for (size_t j = 0; j < ag::gated::kBaseNP; ++j) out[j] = g[j] * double(1 + j % 3);
  });
}

AG_API size_t ag_num_base_params() { return ag::Discounts::n_param; }

AG_API const char* ag_cache_params(ag::Session* s, double* out) {
  return ag::checked([&] {
    if (!s || !out) throw std::invalid_argument("null pointer argument");
    const auto& p = s->fitted().cache_gates();
    std::copy_n(p.data() + ag::gated::kCacheOff, ag::gated::kCacheNP, out);
  });
}

AG_API size_t ag_num_cache_params() { return ag::gated::kCacheNP; }

AG_API const char* ag_replace(ag::Session* s, const uint32_t* a, size_t n,
                              const uint32_t* b, size_t m, size_t* hits) {
  return ag::checked([&] {
    if (!s || !hits || (n > 0 && !a) || (m > 0 && !b)) throw std::invalid_argument("null pointer argument");
    *hits = s->apply(ag::Rule(a, n, b, m));
  });
}

AG_API const char* ag_delta_bits(ag::Session* s, const uint32_t* ids, const uint32_t* offsets,
                                 size_t nr, uint32_t order, double loo, bool use_cache,
                                 bool exact, double* out) {
  return ag::checked([&] {
    if (!s || (nr > 0 && (!ids || !offsets || !out))) throw std::invalid_argument("null pointer argument");
    if (!ag::valid_loo(loo)) throw std::invalid_argument("invalid loo threshold");
    if (nr > UINT32_MAX / 2) throw std::invalid_argument("too many replacement rules");
    std::vector<ag::Rule> rules;
    rules.reserve(nr);
    for (size_t i = 0; i < nr; ++i) {
      const auto* p = offsets + 2 * i;
      if (p[0] >= p[1] || p[1] >= p[2]) throw std::invalid_argument("invalid replacement offsets");
      for (uint32_t k = p[1]; k < p[2]; ++k) {
        if (ids[k] >= ag::kMaxVocab) throw std::invalid_argument("replacement token exceeds maximum vocabulary");
      }
      rules.emplace_back(ids + p[0], p[1] - p[0], ids + p[1], p[2] - p[1]);
    }
    s->delta_bits(rules, order, loo >= 0, exact, out, use_cache);
  });
}

AG_API const char* ag_save(ag::Session* s, const char* path, int32_t save_cache) {
  return ag::checked([&] {
    if (!s || !path || !*path) throw std::invalid_argument("invalid save arguments");
    if (save_cache < -1 || save_cache > 1) {
      throw std::invalid_argument("save_cache must be -1, 0, or 1");
    }
    s->save(path, save_cache);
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

// BytePiece uses the session corpus for deletions. Bit 0 enables the prefix cache.
AG_API void* ag_fit_trainer(const uint32_t* x, const uint32_t* lengths, size_t n, uint32_t v,
                            int32_t, double, double, int threads, int) {
  ag::Session* s = nullptr;
  const char* err = ag::checked([&] {
    if (n > 0 && !lengths) throw std::invalid_argument("null pointer argument");
    if (n > 0 && !x && std::any_of(lengths, lengths + n, [](uint32_t l) { return l > 0; }))
      throw std::invalid_argument("null token buffer");
    s = new ag::Session(x, lengths, n, v, unsigned(ag::clamp_threads(threads)), true);
  });
  return err ? nullptr : s;
}

AG_API double ag_score_ex(void* handle, const uint32_t* x, const uint32_t* lengths, size_t n,
                          int32_t order, double loo, int, double* output, int options) {
  if (order < 0 || (options & ~1) || (n && !lengths)) return -1.0;
  double total = 0;
  const char* err = ag_bits(static_cast<ag::Session*>(handle), x, lengths, n, order, loo,
                            options != 0, output, &total);
  return err ? -1.0 : total;
}

AG_API int ag_score_delete_words_ex(void* handle, const uint32_t*, const uint32_t*, size_t,
                                    const uint32_t* words, const uint32_t* pieces, const uint32_t* offsets,
                                    size_t n, int32_t order, double loo, int, double* left, double* right,
                                    uint64_t* counts, int options) {
  if (!handle || order < 0 || (options & ~1) || !ag::valid_loo(loo)) return -1;
  if (!n) return 0;
  if (!words || !pieces || !offsets || !left || !right || !counts || offsets[0] || n > UINT32_MAX) return -1;
  const char* err = ag::checked([&] {
    auto& s = *static_cast<ag::Session*>(handle);
    auto& model = s.fitted();
    std::vector<ag::Rule> rules;
    rules.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      const uint32_t a = offsets[i], b = offsets[i + 1];
      if (words[i] >= model.V || b <= a || b - a < 2) throw std::invalid_argument("invalid vocabulary split");
      rules.emplace_back(words + i, 1, pieces + a, b - a);
      for (uint32_t w : rules.back().to) if (w >= model.V) throw std::invalid_argument("invalid split token");
      counts[i] = model.match_count(words + i, 1);
    }
    s.delta_bits(rules, order, loo >= 0, false, left, options != 0);
    // The pruner consumes left + right as a gain (before minus after).
    for (size_t i = 0; i < n; ++i) left[i] = -left[i];
    std::fill_n(right, n, 0.0);
  });
  return err ? -1 : 0;
}

AG_API double ag_score_loo(void* handle, const uint32_t* x, const uint32_t* lengths, size_t n,
                           int32_t order, double loo, int threads, double* output) {
  return ag_score_ex(handle, x, lengths, n, order, loo, threads, output, 0);
}

AG_API int ag_score_delete_words(void* handle, const uint32_t* x, const uint32_t* lengths, size_t n_docs,
                                  const uint32_t* words, const uint32_t* pieces, const uint32_t* offsets,
                                  size_t n, int32_t order, double loo, int threads, double* left, double* right,
                                  uint64_t* counts) {
  return ag_score_delete_words_ex(handle, x, lengths, n_docs, words, pieces, offsets, n, order, loo,
                                  threads, left, right, counts, 0);
}

}  // extern "C"
#endif  // !defined(AG_PART) || AG_PART == 4
