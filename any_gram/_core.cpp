// _core.cpp — Single-File Production Engine for any-gram 0.2.0
//
// Section Map (exact line ranges):
//   [1]   L110-424     Foundations, Math, Parallel, Locks, BigAlloc, ZeroBuf
//   [1b]  L425-1357    ANYGRAM2 SectionTable I/O, xxHash64, mmap, Containers, Maps & Documents
//   [2]   L1358-2937   Parallel Repeat-Only Suffix Index (EdgeStore, Hot/Cold Nodes, PackedRep)
//   [3]   L2938-3005   84-Param 4-Bin Discounts & Base Layer Helpers
//   [4]   L3006-3409   Online Document-Prefix Cache (PatriciaTrie, Split/Bridge for Turbo)
//   [4b]  L3410-4402   408-Param Hierarchical Gated Model & One-Pass Stationary Calibration
//   [5]   L4403-7993   ModelBase, CompactModel, Root-1 Buckets & Reverse Bitmap, Gated Scoring/ntp/gen & build_model
//   [6]   L7994-16259  Perturbation Foundations & PerturbTurboEngine (Streaming, General p->q, 4 Emit -> 3 Settle)
//   [7]   L16260-16705 Session (std::variant State Machine) & C ABI (extern "C" ag_*)
//
// Training uses the full leave-one-document-out objective. Floating-point reductions may vary.
//
// Explicit states occupy [0, n_states), followed by pairs of end positions, then leaves.
// Both index widths split the explicit states into hot and cold segments; the hot sentinel
// marks the end of their edge array. Edge width is independent of position width.
//
// Fast deltas use the fitted gates for both shared estimates and per-rule recounts.
// An exact delta recalibrates on the edited corpus.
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
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#ifdef _WIN32
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#ifndef NTDDI_VERSION
#define NTDDI_VERSION 0x0A000002
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#undef small
#define AG_EXPORT __declspec(dllexport)
#else
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define AG_EXPORT __attribute__((visibility("default")))
#endif
#ifdef AG_PYTHON_EXT
#include <Python.h>
#endif
#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif

static inline void ag_trim_heap() {
#if defined(__linux__) && defined(__GLIBC__)
  ::malloc_trim(0);
#endif
}
#ifndef AG_API
#define AG_API AG_EXPORT
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#pragma warning(disable: 5030)
#define __attribute__(x)
#define __restrict__ __restrict
#define __builtin_expect(expr, hint) (expr)
#define __builtin_prefetch(ptr, rw, locality) _mm_prefetch(reinterpret_cast<const char*>(ptr), _MM_HINT_T0)
#define __builtin_ia32_pause _mm_pause
#define __builtin_bswap64 _byteswap_uint64
inline unsigned __builtin_ctzll(uint64_t x) { unsigned long b; _BitScanForward64(&b, x); return b; }
inline unsigned __builtin_ctz(uint32_t x) { return __builtin_ctzll(x); }
inline unsigned __builtin_clzll(uint64_t x) { unsigned long b; _BitScanReverse64(&b, x); return 63u - b; }
inline unsigned __builtin_clz(uint32_t x) { return __builtin_clzll(x) - 32u; }
#define __atomic_fetch_or(p, v, order) _InterlockedOr64(reinterpret_cast<volatile __int64*>(p), v)
#define __atomic_fetch_add(p, v, order) _InterlockedExchangeAdd(reinterpret_cast<volatile long*>(p), v)
#define __atomic_sub_fetch(p, v, order) (_InterlockedExchangeAdd64(p, -(v)) - (v))
#define __atomic_load_n(p, order) _InterlockedCompareExchange64(reinterpret_cast<volatile __int64*>(p), 0, 0)
#define __atomic_store_n(p, v, order) _InterlockedExchange64(reinterpret_cast<volatile __int64*>(p), v)
#endif

namespace ag {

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

constexpr int clamp_threads(int64_t nt) { return int(std::clamp<int64_t>(nt, 1, 256)); }
static_assert(clamp_threads(-1) == 1 && clamp_threads(UINT32_MAX) == 256);
inline int worker_count(size_t n, int req) { return int(std::min(std::max<size_t>(1, n), size_t(std::max(1, req)))); }
inline uint64_t popcnt64(uint64_t x) {
  x -= (x >> 1) & 0x5555555555555555ULL;
  x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
  return (((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56;
}
inline uint32_t ctz64(uint64_t x) { return uint32_t(__builtin_ctzll(x)); }
inline uint32_t log2_floor_u32(uint64_t x) { return 31u - uint32_t(__builtin_clz(uint32_t(std::min<uint64_t>(x, UINT32_MAX)) | 1u)); }
inline uint64_t mix64(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
template <typename T> inline size_t bsearch_le(const T* beg, size_t len, T key) {
  size_t lo = 0;
  while (len > 1) { const size_t half = len >> 1; lo += (beg[lo + half] <= key) ? half : 0; len -= half; }
  return lo;
}

struct ThreadPool {
  struct Task {
    void (*fn)(void*, size_t, size_t, int) = nullptr;
    void* ctx = nullptr;
    size_t n = 0, step = 0;
    int n_threads = 1;
    Task() = default;
    Task(void (*f)(void*, size_t, size_t, int), void* c, size_t n_, int nt)
        : fn(f), ctx(c), n(n_), step((n_ + nt - 1) / nt), n_threads(nt) {}
  };
  std::mutex run_mu, mu;
  std::exception_ptr err;
  Task cur{};
  static inline thread_local bool in_pool = false;
  static std::exception_ptr invoke(const Task& t, int tid) noexcept {
    const size_t lo = size_t(tid) * t.step;
    if (lo >= t.n) return nullptr;
    in_pool = true;
    std::exception_ptr e;
    try { t.fn(t.ctx, lo, std::min(t.n, lo + t.step), tid); } catch (...) { e = std::current_exception(); }
    in_pool = false;
    return e;
  }
  void record_unlocked(std::exception_ptr e) { if (e && !err) err = e; }
#ifdef _WIN32
  // The DLL loader lock must never be held while joining worker threads.
  std::atomic<int> next{0};
  static void CALLBACK run_one(PTP_CALLBACK_INSTANCE, void* arg, PTP_WORK) {
    auto& pool = *static_cast<ThreadPool*>(arg);
    const auto e = invoke(pool.cur, pool.next.fetch_add(1, std::memory_order_relaxed));
    if (e) { std::lock_guard<std::mutex> lk(pool.mu); pool.record_unlocked(e); }
  }
  void run_erased(size_t n, int nt, void (*fn)(void*, size_t, size_t, int), void* ctx) {
    std::lock_guard<std::mutex> lk(run_mu);
    cur = Task(fn, ctx, n, nt);
    next.store(0, std::memory_order_relaxed);
    PTP_WORK work = CreateThreadpoolWork(run_one, this, nullptr);
    if (!work) throw std::bad_alloc();
    for (int i = 1; i < nt; ++i) SubmitThreadpoolWork(work);
    run_one(nullptr, this, work);
    WaitForThreadpoolWorkCallbacks(work, FALSE);
    CloseThreadpoolWork(work);
    if (err) std::rethrow_exception(std::exchange(err, nullptr));
  }
};
inline ThreadPool& global_pool() { static ThreadPool pool; return pool; }
#else
  std::condition_variable cv_work, cv_done;
  std::vector<std::thread> workers;
  uint64_t gen = 0;
  int active = 0;
  bool stop = false;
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
      const auto e = invoke(t, tid);
      std::lock_guard<std::mutex> lk(mu);
      record_unlocked(e);
      if (--active == 0) cv_done.notify_one();
    }
  }
  [[gnu::noinline]] void run_erased(size_t n, int n_threads, void (*fn)(void*, size_t, size_t, int), void* ctx) {
    std::lock_guard<std::mutex> run_lk(run_mu);
    {
      std::lock_guard<std::mutex> lk(mu);
      while (int(workers.size()) < n_threads - 1) { const int tid = int(workers.size()) + 1; workers.emplace_back([this, tid]() { worker_loop(tid); }); }
      cur = Task(fn, ctx, n, n_threads);
      active = n_threads - 1;
      err = nullptr;
      ++gen;
    }
    cv_work.notify_all();
    const auto merr = invoke(cur, 0);
    std::unique_lock<std::mutex> lk(mu);
    cv_done.wait(lk, [&] { return active == 0; });
    const auto werr = std::exchange(err, nullptr);
    lk.unlock();
    if (const auto e = merr ? merr : werr) std::rethrow_exception(e);
  }
};

// Fork-safe POSIX pool owner: the atfork child hook drops inherited worker threads.
struct PoolHolder {
  std::atomic<ThreadPool*> p{nullptr};
  PoolHolder() {
    p.store(new ThreadPool(), std::memory_order_release);
    ::pthread_atfork(nullptr, nullptr, &PoolHolder::on_child);
  }
  ~PoolHolder() { delete p.exchange(nullptr, std::memory_order_acq_rel); }
  static PoolHolder& inst() { static PoolHolder h; return h; }
  static void on_child() noexcept { ThreadPool::in_pool = false; inst().p.store(nullptr, std::memory_order_relaxed); }
  ThreadPool& get() {
    ThreadPool* cur = p.load(std::memory_order_acquire);
    if (__builtin_expect(cur != nullptr, 1)) return *cur;
    ThreadPool* fresh = new ThreadPool();
    if (!p.compare_exchange_strong(cur, fresh, std::memory_order_acq_rel, std::memory_order_acquire)) delete fresh;
    else cur = fresh;
    return *cur;
  }
};

inline ThreadPool& global_pool() { return PoolHolder::inst().get(); }
#endif

template <typename Fn> inline void parallel_for(size_t n, int n_threads, Fn&& fn) {
  if (!n) return;
  n_threads = worker_count(n, n_threads);
  if (n_threads <= 1 || n <= 1 || ThreadPool::in_pool) { fn(size_t(0), n, 0); return; }
  using F = std::remove_reference_t<Fn>;
  global_pool().run_erased(n, n_threads, [](void* p, size_t lo, size_t hi, int tid) { (*static_cast<F*>(p))(lo, hi, tid); }, &fn);
}
template <typename Fn> inline void steal_blocks(std::atomic<size_t>& nxt, size_t n, size_t blk, Fn&& fn) {
  auto next = [&] { return nxt.fetch_add(blk, std::memory_order_relaxed); };
  for (size_t lo = next(); lo < n; lo = next()) fn(lo, std::min(n, lo + blk));
}
template <typename Fn> inline void steal_range(std::atomic<size_t>& nxt, size_t n, size_t blk, Fn&& fn) {
  steal_blocks(nxt, n, blk, [&](size_t lo, size_t hi) { for (size_t i = lo; i < hi; ++i) fn(i); });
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
  parallel_for(size_t(nt), nt, [&](size_t, size_t, int) { steal_blocks(next, n, block, fn); });
}

struct alignas(64) TTASLock {
  std::atomic<uint8_t> flag{0};
  inline void lock() noexcept { if (__builtin_expect(flag.exchange(1u, std::memory_order_acquire), 0)) lock_slow(); }
  [[gnu::noinline]] void lock_slow() noexcept {
    for (;;) {
      for (uint32_t spins = 0; spins < 64u; ++spins) {
        if (!flag.load(std::memory_order_relaxed) && !flag.exchange(1u, std::memory_order_acquire)) return;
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

constexpr size_t kBigMmapThresh = 1u << 17;
inline void* mmap_anon_hp(size_t bytes) {
#ifdef _WIN32
  void* p = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
  if (!p) throw std::bad_alloc();
#else
  void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) throw std::bad_alloc();
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  ::madvise(p, bytes, MADV_HUGEPAGE);
#endif
#endif
  return p;
}
inline void unmap_anon(void* p, [[maybe_unused]] size_t bytes) noexcept {
#ifdef _WIN32
  VirtualFree(p, 0, MEM_RELEASE);
#else
  ::munmap(p, bytes);
#endif
}

// One size-driven backing policy for BigAlloc and ZeroBuf: >= kBigMmapThresh uses hugepage-advised anonymous
// mappings (zero-filled by the OS); below it uses calloc (zeroed) or std::allocator (uninitialized).
template <typename T> T* alloc_backing(size_t n, bool zero) {
  if (!n) return nullptr;
  if (n > SIZE_MAX / sizeof(T)) throw std::bad_alloc();
  const size_t bytes = n * sizeof(T);
  if (bytes >= kBigMmapThresh) return static_cast<T*>(mmap_anon_hp(bytes));
  if (!zero) return std::allocator<T>{}.allocate(n);
  if (void* p = std::calloc(n, sizeof(T))) return static_cast<T*>(p);
  throw std::bad_alloc();
}
template <typename T> void free_backing(T* p, size_t n, bool zero) noexcept {
  if (!p) return;
  const size_t bytes = n * sizeof(T);
  if (bytes >= kBigMmapThresh) unmap_anon(p, bytes);
  else if (zero) std::free(p);
  else std::allocator<T>{}.deallocate(p, n);
}

template <typename T> struct BigAlloc {
  using value_type = T;
  static constexpr size_t kThreshold = kBigMmapThresh;
  BigAlloc() = default;
  template <typename U> BigAlloc(const BigAlloc<U>&) noexcept {}
  T* allocate(size_t n) { return alloc_backing<T>(n, false); }
  void deallocate(T* p, size_t n) noexcept { free_backing(p, n, false); }
  template <typename U, typename... Args> void construct(U* p, Args&&... args) {
    // Zero-arg form default-initializes (no zero-fill); mmap pages already start zeroed.
    if constexpr (sizeof...(Args) == 0) ::new (static_cast<void*>(p)) U;
    else ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
  }
  template <typename U> bool operator==(const BigAlloc<U>&) const noexcept { return true; }
  template <typename U> bool operator!=(const BigAlloc<U>&) const noexcept { return false; }
};

template <typename T> struct ZeroBuf {
  static_assert(std::is_trivially_copyable_v<T>);
  T* ptr = nullptr;
  size_t len = 0;
  ZeroBuf() = default;
  ~ZeroBuf() { reset(); }
  ZeroBuf(const ZeroBuf&) = delete;
  ZeroBuf& operator=(const ZeroBuf&) = delete;
  ZeroBuf(ZeroBuf&& o) noexcept : ptr(std::exchange(o.ptr, nullptr)), len(std::exchange(o.len, 0)) {}
  ZeroBuf& operator=(ZeroBuf&& o) noexcept {
    if (this != &o) { reset(); ptr = std::exchange(o.ptr, nullptr); len = std::exchange(o.len, 0); }
    return *this;
  }
  bool empty() const { return len == 0; }
  void reset() noexcept { free_backing(ptr, len, true); ptr = nullptr; len = 0; }
  void alloc_zero(size_t n) { reset(); ptr = alloc_backing<T>(n, true); len = n; }
  T* data() { return ptr; }
  const T* data() const { return ptr; }
  size_t size() const { return len; }
  T& operator[](size_t i) { return ptr[i]; }
  const T& operator[](size_t i) const { return ptr[i]; }
};

template <typename T> using BigVec = std::vector<T, BigAlloc<T>>;
inline void madvise_dontneed_bytes([[maybe_unused]] void* base, [[maybe_unused]] size_t byte_lo, [[maybe_unused]] size_t byte_hi) {
#if defined(__linux__) && defined(MADV_DONTNEED)
  if (!base || byte_hi <= byte_lo) return;
  static const uintptr_t kPage = [] { const long ps = ::sysconf(_SC_PAGESIZE); return (ps > 0 && (ps & (ps - 1)) == 0) ? uintptr_t(ps) : uintptr_t(4096); }();
  const uintptr_t p = reinterpret_cast<uintptr_t>(base);
  const uintptr_t a0 = (p + byte_lo + kPage - 1) & ~(kPage - 1), a1 = (p + byte_hi) & ~(kPage - 1);
  if (a1 > a0) ::madvise(reinterpret_cast<void*>(a0), a1 - a0, MADV_DONTNEED);
#endif
}
template <typename T> inline void madvise_dontneed_inner(BigVec<T>& v, size_t lo, size_t hi) {
  if (hi > lo && v.size() * sizeof(T) >= kBigMmapThresh) madvise_dontneed_bytes(v.data(), lo * sizeof(T), hi * sizeof(T));
}

// ============================================================================
// [1b] ANYGRAM2 SectionTable I/O, xxHash64, mmap, Containers, Maps & Documents
// ============================================================================
constexpr char kModelMagic[8] = {'A', 'N', 'Y', 'G', 'R', 'A', 'M', '2'};
constexpr uint16_t kModelVersion = 2u;
constexpr uint8_t kFormatFlatMmap = 0u;
constexpr uint8_t kLayoutNarrow = 0u, kLayoutWide = 1u;
constexpr uint8_t kFlagHasFlat24 = 1u << 0, kFlagHasChecksum = 1u << 1, kFlagHasColdNodes = 1u << 2;
constexpr size_t kBlobAlign = 64, kHashBlock = 1ULL << 20, kMaxSections = 256;
constexpr size_t blob_pad64(size_t bytes) { return (kBlobAlign - (bytes & (kBlobAlign - 1))) & (kBlobAlign - 1); }
constexpr uint32_t sec_tag(uint32_t grp, uint32_t id) { return (grp << 8) | id; }
constexpr uint32_t kSecFlatNodes = sec_tag(0, 0), kSecEdges = sec_tag(0, 1), kSecOvIdx = sec_tag(0, 2), kSecOvVal = sec_tag(0, 3);
constexpr uint32_t kSecPair2 = sec_tag(0, 4), kSecCorpusMain = sec_tag(0, 5), kSecCorpusAux = sec_tag(0, 6);
constexpr uint32_t kSecRootTrans = sec_tag(0, 7), kSecRootCs = sec_tag(0, 8), kSecRootOcc = sec_tag(0, 9), kSecDocStarts = sec_tag(0, 10);
constexpr uint32_t kSecLinkHi = sec_tag(0, 11);
constexpr uint32_t kSecColdNodes = sec_tag(1, 0), kSecColdEdgeBase = sec_tag(1, 1);
constexpr uint32_t kSecParameters = sec_tag(2, 0);
struct SectionEntry { uint32_t tag, elem_bytes; uint64_t count, offset; };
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
      : width(bytes), dst_bits(bits), lsh(64 - 8 * bytes), s_key(lsh + bits), dmask((1ULL << bits) - 1), vmask(UINT64_MAX >> lsh) {}
};
// Indexed by the on-disk EdgeMode. Raw8 uses the index-specific EdgePack instead.
constexpr EdgeLayout kEdgeLayout[] = {{8, 0}, {6, 28}, {6, 32}, {5, 30}, {6, 33}, {7, 40}, {7, 36}, {6, 38}, {6, 31}};
static_assert(std::size(kEdgeLayout) == kMaxEdgeMode + 1);
constexpr const EdgeLayout& edge_layout(EdgeMode m) { return kEdgeLayout[uint8_t(m)]; }

template <typename T, T... Vs> struct TagList {};
// Invokes |fn| with the integral_constant tag matching |m|; the last tag is the fallback.
template <typename Fn, typename T, T V, T... Rest>
inline decltype(auto) dispatch_tags(T m, Fn&& fn, TagList<T, V, Rest...>) {
  if constexpr (sizeof...(Rest) == 0) { (void)m; return fn(std::integral_constant<T, V>{}); }
  else if (m == V) return fn(std::integral_constant<T, V>{});
  else return dispatch_tags(m, std::forward<Fn>(fn), TagList<T, Rest...>{});
}
template <typename Fn> inline decltype(auto) dispatch_edge_mode(EdgeMode m, Fn&& fn) {
  using M = EdgeMode;
  return dispatch_tags(m, std::forward<Fn>(fn), TagList<M, M::Pack20_28, M::Pack10_30, M::Pack16_32, M::Pack17_31, M::Pack15_33,
                                                       M::Pack16_40, M::Pack20_36, M::Pack10_38, M::Raw8>{});
}
inline bool edge_mode_fits(EdgeMode m, uint32_t V, uint64_t bound) {
  if (m == EdgeMode::Raw8) return true;
  if (uint8_t(m) > kMaxEdgeMode) return false;
  const auto& lay = edge_layout(m);
  return V < (1ULL << (64 - lay.s_key)) && bound <= lay.dmask + 1;
}
inline EdgeMode select_edge_mode(uint32_t V, size_t bound) {
  using M = EdgeMode;
  for (EdgeMode mode : {M::Pack10_30, M::Pack20_28, M::Pack16_32, M::Pack17_31, M::Pack15_33, M::Pack10_38, M::Pack16_40, M::Pack20_36})
    if (edge_mode_fits(mode, V, bound)) return mode;
  return EdgeMode::Raw8;
}
constexpr uint8_t edge_byte_width(EdgeMode m) { return edge_layout(m).width; }
constexpr size_t edge_pad_bytes(EdgeMode m) { return 8u - edge_byte_width(m); }
inline uint64_t load_u64_unaligned(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
inline void store_u48_ptr(uint8_t* dst, uint64_t v) { std::memcpy(dst, &v, 6); }
inline uint64_t load_packed_edge(EdgeMode m, const uint8_t* p, size_t idx) { return load_u64_unaligned(p + size_t(edge_layout(m).width) * idx) & edge_layout(m).vmask; }
inline void store_packed_edge(EdgeMode m, uint8_t* p, size_t idx, uint64_t v) {
  const size_t w = edge_byte_width(m);
  uint8_t* dst = p + w * idx;
  if (w == 6) store_u48_ptr(dst, v);
  else if (w == 7) std::memcpy(dst, &v, 7);
  else std::memcpy(dst, &v, w == 8 ? size_t(8) : size_t(5));
}
inline uint64_t pack_packed_edge(EdgeMode m, uint32_t tok, uint64_t dst) { const auto& lay = edge_layout(m); return (uint64_t(tok) << lay.dst_bits) | (dst & lay.dmask); }
constexpr uint32_t tok_of_packed_raw(EdgeMode m, uint64_t raw64) { const auto& l = edge_layout(m); return uint32_t((raw64 << l.lsh) >> l.s_key); }
constexpr uint64_t dst_u64_of_packed_raw(EdgeMode m, uint64_t raw64) { return raw64 & edge_layout(m).dmask; }
template <typename IdxT> constexpr IdxT dst_of_packed_raw(EdgeMode m, uint64_t r) { return IdxT(dst_u64_of_packed_raw(m, r)); }

struct XXH64 {
  static constexpr uint64_t P1 = 0x9E3779B185EBCA87ULL, P2 = 0xC2B2AE3D27D4EB4FULL, P3 = 0x165667B19E3779F9ULL,
                            P4 = 0x85EBCA77C2B2AE63ULL, P5 = 0x27D4EB2F165667C5ULL;
  uint64_t v[4], total = 0;
  uint8_t mem[32]{};
  size_t mlen = 0;
  explicit XXH64(uint64_t seed = 0) : v{seed + P1 + P2, seed + P2, seed, seed - P1} {}
  static inline uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
  static inline uint64_t rnd(uint64_t acc, uint64_t in) { return rotl(acc + in * P2, 31) * P1; }
  static inline uint64_t mrnd(uint64_t acc, uint64_t val) { return (acc ^ rnd(0, val)) * P1 + P4; }
  inline void stripe(const uint8_t* p) { for (int k = 0; k < 4; ++k) v[k] = rnd(v[k], load_u64_unaligned(p + 8 * k)); }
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
    uint64_t h = (total >= 32) ? mrnd(mrnd(mrnd(mrnd(rotl(v[0], 1) + rotl(v[1], 7) + rotl(v[2], 12) + rotl(v[3], 18), v[0]), v[1]), v[2]), v[3]) : (v[2] + P5);
    h += total;
    const uint8_t *p = mem, *end = mem + mlen;
    for (; p + 8 <= end; p += 8) h = rotl(h ^ rnd(0, load_u64_unaligned(p)), 27) * P1 + P4;
    if (p + 4 <= end) { uint32_t u; std::memcpy(&u, p, 4); h = rotl(h ^ (uint64_t(u) * P1), 23) * P2 + P3; p += 4; }
    for (; p < end; ++p) h = rotl(h ^ (uint64_t(*p) * P5), 11) * P1;
    h = (h ^ (h >> 33)) * P2;
    h = (h ^ (h >> 29)) * P3;
    return h ^ (h >> 32);
  }
};

struct ModelHeader {
  char magic[8];
  uint16_t version;
  uint8_t format_mode, idx_bytes, corpus_mode, edge_w, edge_mode, flags;
  uint16_t sep_code;
  uint8_t flat_bytes, node_layout;
  uint32_t V;
  double eps;
  uint64_t total_tokens, n_docs, n_states, n_pair2, corpus_len, tot_c1, reserved_inline;
  uint64_t checksum, n_sections, schema_tag, reserved64[2];
};
static_assert(sizeof(ModelHeader) == 128 && sizeof(ModelHeader) % kBlobAlign == 0);
struct ByteSeg { uint64_t off; const char* data; size_t len; };
inline uint64_t hash_model_parallel(const ModelHeader& hdr, const ByteSeg* segs, size_t n_segs, uint64_t data_len, int n_threads) {
  const size_t n_blk = size_t((data_len + kHashBlock - 1) / kHashBlock);
  std::vector<uint64_t> bhash(n_blk, 0);
  parallel_for(n_blk, std::min(n_threads, 16), [&](size_t lo, size_t hi, int) {
    size_t si = n_segs > 1
        ? size_t(std::upper_bound(segs, segs + n_segs, uint64_t(lo) * kHashBlock,
                                  [](uint64_t off, const ByteSeg& s) { return off < s.off; }) - segs - 1) : 0;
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
  ModelHeader h0 = hdr;
  h0.checksum = 0;
  XXH64 fin(data_len);
  fin.update(&h0, sizeof(h0));
  fin.update(bhash.data(), n_blk * sizeof(uint64_t));
  return fin.digest();
}

#ifdef _WIN32
inline std::wstring win_path(const char* path) {
  const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, nullptr, 0);
  if (n <= 1) throw std::invalid_argument("invalid model path");
  std::wstring name(n, L'\0');
  if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, name.data(), n)) throw std::invalid_argument("invalid UTF-8 path");
  const DWORD size = GetFullPathNameW(name.c_str(), 0, nullptr, nullptr);
  std::wstring full(size, L'\0');
  const DWORD len = GetFullPathNameW(name.c_str(), size, full.data(), nullptr);
  if (!len || len >= size) throw std::invalid_argument("invalid model path");
  full.resize(len);
  if (full.compare(0, 4, L"\\\\?\\") == 0) return full;
  if (full.compare(0, 2, L"\\\\") == 0) return L"\\\\?\\UNC\\" + full.substr(2);
  return L"\\\\?\\" + full;
}
#endif

struct MMapFile {
  const char* addr = nullptr;
  size_t size = 0;
  MMapFile() = default;
  MMapFile(const MMapFile&) = delete;
  MMapFile& operator=(const MMapFile&) = delete;
  MMapFile(MMapFile&& o) noexcept : addr(std::exchange(o.addr, nullptr)), size(std::exchange(o.size, 0)) {}
  MMapFile& operator=(MMapFile&& o) noexcept {
    if (this != &o) { close(); addr = std::exchange(o.addr, nullptr); size = std::exchange(o.size, 0); }
    return *this;
  }
  ~MMapFile() { close(); }
  bool open(const char* path) {
    close();
#ifdef _WIN32
    HANDLE file = CreateFileW(win_path(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                              OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER length{};
    HANDLE mapping = GetFileType(file) == FILE_TYPE_DISK && GetFileSizeEx(file, &length) && length.QuadPart > 0
        ? CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
    CloseHandle(file);
    if (!mapping) return false;
    const size_t len = static_cast<size_t>(length.QuadPart);
    void* p = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len);
    CloseHandle(mapping);
    if (!p) return false;
#else
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    const bool regular = ::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
    const size_t len = regular ? static_cast<size_t>(st.st_size) : 0;
    void* p = regular ? ::mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
    ::close(fd);
    if (p == MAP_FAILED) return false;
#endif
    addr = static_cast<const char*>(p);
    size = len;
    return true;
  }
  void close() noexcept {
    if (!addr) return;
#ifdef _WIN32
    UnmapViewOfFile(addr);
#else
    ::munmap(const_cast<char*>(addr), size);
#endif
    addr = nullptr;
    size = 0;
  }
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
  void release() { borrow(nullptr, 0); mapped = false; }
  void borrow(const T* p, size_t n) { BigVec<T>().swap(storage); ptr = p; len = n; mapped = true; }
  void swap(MappedVec& o) noexcept { storage.swap(o.storage); std::swap(ptr, o.ptr); std::swap(len, o.len); std::swap(mapped, o.mapped); }
  size_t size() const { return len; }
  bool empty() const { return len == 0; }
  const T* data() const { return ptr; }
  T* mut_data() { return storage.data(); }
  const T& operator[](size_t i) const { return ptr[i]; }
  T& mut(size_t i) { return storage[i]; }
  const T& back() const { return ptr[len - 1]; }
  bool map_sec(const char* base, const SectionEntry& s) {
    if (s.elem_bytes != sizeof(T)) return false;
    borrow(s.count ? reinterpret_cast<const T*>(base + s.offset) : nullptr, static_cast<size_t>(s.count));
    return true;
  }
};

struct Section { uint32_t tag, elem_bytes; uint64_t count; const char* data; size_t bytes; };
template <typename Vec> inline Section as_sec(uint32_t tag, const Vec& v) {
  using T = std::decay_t<decltype(*v.data())>;
  return {tag, uint32_t(sizeof(T)), uint64_t(v.size()), reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T)};
}

// Sibling temp file backing atomic model saves; unlinked on destruction unless commit() succeeds.
static inline std::atomic<uint64_t> tmp_file_seq{0};
#ifdef _WIN32
struct TmpModelFile {
  HANDLE fd = INVALID_HANDLE_VALUE;
  std::wstring tmp_path;
  bool committed = false;
  ~TmpModelFile() { if (fd != INVALID_HANDLE_VALUE) CloseHandle(fd); if (!committed && !tmp_path.empty()) DeleteFileW(tmp_path.c_str()); }
  bool open_new(const std::wstring& dest) {
    const std::wstring prefix = dest.substr(0, dest.find_last_of(L'\\') + 1) + L".agm." + std::to_wstring(GetCurrentProcessId()) + L".";
    for (int i = 0; i < 128; ++i) {
      tmp_path = prefix + std::to_wstring(tmp_file_seq.fetch_add(1, std::memory_order_relaxed));
      if (CompareStringOrdinal(tmp_path.c_str(), -1, dest.c_str(), -1, TRUE) == CSTR_EQUAL) continue;
      fd = CreateFileW(tmp_path.c_str(), GENERIC_WRITE | DELETE, FILE_SHARE_READ | FILE_SHARE_DELETE,
                       nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
      if (fd != INVALID_HANDLE_VALUE || GetLastError() != ERROR_FILE_EXISTS) break;
    }
    if (fd == INVALID_HANDLE_VALUE) tmp_path.clear();
    return fd != INVALID_HANDLE_VALUE;
  }
  bool commit(const std::wstring& dest) {
#if defined(FILE_RENAME_FLAG_POSIX_SEMANTICS) && NTDDI_VERSION >= NTDDI_WIN10_RS1
    // Allow a loaded model to be replaced while readers retain its old mapping.
    const DWORD bytes = static_cast<DWORD>(dest.size() * sizeof(wchar_t));
    std::vector<uint8_t> buf(sizeof(FILE_RENAME_INFO) + bytes);
    auto* info = reinterpret_cast<FILE_RENAME_INFO*>(buf.data());
    info->Flags = FILE_RENAME_FLAG_REPLACE_IF_EXISTS | FILE_RENAME_FLAG_POSIX_SEMANTICS;
    info->FileNameLength = bytes;
    std::memcpy(info->FileName, dest.data(), bytes);
    if (SetFileInformationByHandle(fd, FileRenameInfoEx, info, static_cast<DWORD>(buf.size()))) {
      committed = true;
      return true;
    }
#endif
    if (!CloseHandle(std::exchange(fd, INVALID_HANDLE_VALUE))) return false;
    if (!MoveFileExW(tmp_path.c_str(), dest.c_str(), MOVEFILE_REPLACE_EXISTING)) {
      const DWORD error = GetLastError();
      if (error != ERROR_ACCESS_DENIED && error != ERROR_SHARING_VIOLATION && error != ERROR_USER_MAPPED_FILE) return false;
      const DWORD attrs = GetFileAttributesW(dest.c_str());
      if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))) return false;
      if (!ReplaceFileW(dest.c_str(), tmp_path.c_str(), nullptr, 0, nullptr, nullptr)) return false;
    }
    committed = true;
    return true;
  }
};
#else
inline bool pwrite_all(int fd, const char* data, size_t len, uint64_t off) {
  for (size_t done = 0; done < len; ) {
    const ssize_t w = ::pwrite(fd, data + done, len - done, static_cast<off_t>(off + done));
    if (w > 0) done += static_cast<size_t>(w);
    else if (w == 0 || errno != EINTR) return false;
  }
  return true;
}
inline void sync_range_write([[maybe_unused]] int fd, [[maybe_unused]] uint64_t off, [[maybe_unused]] uint64_t len, [[maybe_unused]] bool wait) {
#ifdef __linux__
  if (len) ::sync_file_range(fd, static_cast<off_t>(off), static_cast<off_t>(len),
                             SYNC_FILE_RANGE_WRITE | (wait ? (SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WAIT_AFTER) : 0));
#endif
}
struct TmpModelFile {
  int fd = -1;
  std::string tmp_path;
  ~TmpModelFile() { if (fd >= 0) ::close(fd); if (!tmp_path.empty()) ::unlink(tmp_path.c_str()); }
  bool open_new(const char* path) {
    const char* slash = std::strrchr(path, '/');
    const std::string prefix = std::string(path, slash ? slash + 1 : path) + ".agm." + std::to_string(::getpid()) + ".";
    for (int i = 0; i < 128; ++i) {
      tmp_path = prefix + std::to_string(tmp_file_seq.fetch_add(1, std::memory_order_relaxed));
      if (tmp_path == path) continue;
      fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
      if (fd >= 0 || errno != EEXIST) break;
    }
    if (fd < 0) tmp_path.clear();
    return fd >= 0;
  }
  bool commit(const char* path) {
    if (::close(std::exchange(fd, -1)) != 0 || ::rename(tmp_path.c_str(), path) != 0) return false;
    tmp_path.clear();
    return true;
  }
};
#endif

inline bool write_sections_parallel(const char* path, ModelHeader& hdr, std::vector<Section> secs, int n_threads) {
  if (secs.empty() || secs.size() > kMaxSections) return false;
  std::sort(secs.begin(), secs.end(), [](const Section& a, const Section& b) { return a.tag < b.tag; });
  for (size_t i = 1; i < secs.size(); ++i) if (secs[i].tag == secs[i - 1].tag) return false;
#ifdef _WIN32
  const auto dest = win_path(path);
#else
  const auto* dest = path;
#endif
  TmpModelFile tmp;
  if (!tmp.open_new(dest)) return false;
  constexpr size_t hdr_bytes = sizeof(ModelHeader), kChunkBytes = 32ULL << 20, kWindow = 128ULL << 20;
  static const char kZero64[64] = {};
  const size_t tab_bytes = secs.size() * sizeof(SectionEntry);
  std::vector<SectionEntry> entries(secs.size());
  uint64_t off = hdr_bytes + tab_bytes + blob_pad64(tab_bytes);
  for (size_t i = 0; i < secs.size(); ++i) { entries[i] = {secs[i].tag, secs[i].elem_bytes, secs[i].count, off}; off += secs[i].bytes + blob_pad64(secs[i].bytes); }
  std::vector<ByteSeg> chunks{{0, reinterpret_cast<const char*>(&hdr), hdr_bytes}}, hsegs;
  chunks.reserve(secs.size() * 2 + 8);
  hsegs.reserve(secs.size() * 2 + 4);
  auto push_both = [&](uint64_t file_off, const char* data, size_t len) { chunks.push_back({file_off, data, len}); hsegs.push_back({file_off - hdr_bytes, data, len}); };
  auto push_pad = [&](uint64_t file_off, size_t bytes) {
    if (const size_t pad = blob_pad64(bytes)) push_both(file_off + bytes, kZero64, pad);
  };  push_both(hdr_bytes, reinterpret_cast<const char*>(entries.data()), tab_bytes);
  push_pad(hdr_bytes, tab_bytes);
  for (size_t i = 0; i < secs.size(); ++i) {
    const auto& s = secs[i];
    const uint64_t so = entries[i].offset;
    if (s.bytes) hsegs.push_back({so - hdr_bytes, s.data, s.bytes});
    for (size_t p = 0; p < s.bytes; p += kChunkBytes) chunks.push_back({so + p, s.data + p, std::min(kChunkBytes, s.bytes - p)});
    push_pad(so, s.bytes);
  }
  hdr.n_sections = uint64_t(secs.size());
  hdr.flags |= kFlagHasChecksum;
  hdr.checksum = hash_model_parallel(hdr, hsegs.data(), hsegs.size(), off - hdr_bytes, n_threads);
#ifdef _WIN32
  for (const auto& c : chunks) {
    DWORD written;
    if (!WriteFile(tmp.fd, c.data, static_cast<DWORD>(c.len), &written, nullptr) || written != c.len) return false;
  }
#else
  std::atomic<bool> io_ok{::ftruncate(tmp.fd, static_cast<off_t>(off)) == 0};
  if (io_ok.load()) parallel_for(chunks.size(), std::max(1, std::min(n_threads, 16)), [&](size_t lo, size_t hi, int) {
    uint64_t prev_off = 0, prev_len = 0, win_off = 0, win_len = 0;
    for (size_t i = lo; i < hi && io_ok.load(std::memory_order_relaxed); ++i) {
      const auto& c = chunks[i];
      if (!pwrite_all(tmp.fd, c.data, c.len, c.off)) { io_ok.store(false, std::memory_order_relaxed); break; }
      if (!win_len) win_off = c.off;
      if ((win_len += c.len) >= kWindow) {
        sync_range_write(tmp.fd, prev_off, prev_len, true);
        sync_range_write(tmp.fd, win_off, win_len, false);
        prev_off = win_off;
        prev_len = win_len;
        win_len = 0;
      }
    }
    sync_range_write(tmp.fd, prev_off, prev_len, true);
    sync_range_write(tmp.fd, win_off, win_len, true);
  });
  if (!io_ok.load()) return false;
#endif
  return tmp.commit(dest);
}

template <typename PosT, typename ValT = uint32_t> struct OvTable {
  MappedVec<PosT> idx;
  MappedVec<ValT> val;
  bool empty() const { return idx.empty(); }
  size_t size() const { return idx.size(); }
  inline ValT get(PosT key) const { return __builtin_expect(!val.empty(), 1) ? val[bsearch_le(idx.data(), idx.size(), key)] : ValT(0); }
  bool validate(size_t n_lim, uint32_t shift, uint32_t last_field) const {
    const uint32_t mask = (1u << shift) - 1u;
    if (idx.size() != val.size()) return false;
    for (size_t i = 0; i < idx.size(); ++i) {
      const PosT k = idx[i];
      if (size_t(k >> shift) >= n_lim || (k & mask) > last_field || (i && k <= idx[i - 1])) return false;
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
    return __builtin_expect(x != kOv, 1) ? uint64_t(x) : uint64_t(ov.get(IdxT(i)));
  }
  static inline SmallT pack(size_t i, uint64_t val, [[maybe_unused]] std::vector<std::pair<IdxT, ValT>>& ov_out) {
    if constexpr (sizeof(SmallT) == sizeof(ValT)) return SmallT(val);
    if (val < uint64_t(kOv)) return SmallT(val);
    ov_out.emplace_back(IdxT(i), ValT(val));
    return kOv;
  }
  inline void set_direct(size_t i, uint64_t val, std::vector<std::pair<IdxT, ValT>>& ov_out) { lo[i] = pack(i, val, ov_out); }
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
  struct Block { uint64_t base; uint16_t sub[8]; };
  static_assert(sizeof(Block) == 24);
  MappedVec<uint64_t> bits;
  MappedVec<Block> rb;
  inline size_t count() const { return rb.empty() ? 0 : size_t(rb.back().base); }
  inline bool test(size_t i) const { return ((bits[i >> 6] >> (i & 63)) & 1ULL) != 0ULL; }
  inline size_t word_pos(size_t w) const { return size_t(rb[w >> 3].base) + rb[w >> 3].sub[w & 7]; }
  inline size_t rank(size_t i) const { return word_pos(i >> 6) + size_t(popcnt64(bits[i >> 6] & ((1ULL << (i & 63)) - 1))); }
  inline void prefetch(size_t i) const { __builtin_prefetch(bits.data() + (i >> 6), 0, 1); __builtin_prefetch(rb.data() + (i >> 9), 0, 1); }
  void index(int n_threads = 1) {
    const size_t nw = bits.size(), nsb = (nw + 7) / 8;
    const uint64_t* bp = bits.data();
    rb.resize(nsb + 1);
    auto fill = [&](size_t lo, size_t hi) {
      uint64_t acc = 0;
      for (size_t sb = lo; sb < hi; ++sb) {
        auto& b = rb.mut(sb);
        b = {acc, {}};
        uint16_t sub = 0;
        for (size_t j = 0; j < 8 && ((sb << 3) + j) < nw; ++j) { b.sub[j] = sub; sub += uint16_t(popcnt64(bp[(sb << 3) + j])); }        acc += sub;
      }
      return acc;
    };
    const int nt = worker_count(nsb, n_threads);
    if (nt <= 1) { rb.mut(nsb) = {fill(0, nsb), {}}; return; }
    std::vector<uint64_t> off(size_t(nt) + 1);
    parallel_for(nsb, nt, [&](size_t lo, size_t hi, int tid) { off[tid + 1] = fill(lo, hi); });
    std::partial_sum(off.begin(), off.end(), off.begin());
    parallel_for(nsb, nt, [&](size_t lo, size_t hi, int tid) { if (const uint64_t add = off[tid]) for (size_t sb = lo; sb < hi; ++sb) rb.mut(sb).base += add; });
    rb.mut(nsb) = {off.back(), {}};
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
  struct Planes { uint8_t *p8, *h8; uint16_t* p16; uint64_t* h1; };
  template <uint8_t MD> struct Store {
    static constexpr uint8_t kMode = MD;
    Planes p;
    inline void put(size_t pos, uint32_t w) const {
      if constexpr (MD == 0) p.p8[pos] = uint8_t(w);
      else p.p16[pos] = uint16_t(w);
      if constexpr (MD == 4) p.h8[pos] = uint8_t(w >> 16);
    }
    // Bit-plane update safe across parallel doc ranges: only words shared by [wf, wl] need atomic OR.
    inline void write(size_t pos, uint32_t w, size_t wf, size_t wl) const {
      put(pos, w);
      if constexpr (MD == 3) if (w >> 16) {
        const size_t wd = pos >> 6;
        const uint64_t b = 1ULL << (pos & 63);
        if (wd == wf || wd == wl) __atomic_fetch_or(&p.h1[wd], b, __ATOMIC_RELAXED);
        else p.h1[wd] |= b;
      }
    }
  };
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
  static inline size_t hi1_words(size_t len) { return (len + 63) >> 6; }
  void clear() {
    n = 0;
    sep_code = sep_val = 0;
    d8.release();
    hi8.release();
    d16.release();
    hi1.release();
  }
  void allocate(size_t len, uint32_t max_val, int n_threads = 1, int32_t unused_sep_code = -1) {
    clear();
    n = len;
    sep_val = max_val;
    const bool byte_sep = unused_sep_code >= 0 && unused_sep_code <= 255 && max_val == 256u;
    mode = byte_sep ? uint8_t(5) : pick_mode(max_val);
    sep_code = byte_sep ? static_cast<uint8_t>(unused_sep_code) : uint8_t(0);
    if (!len) return;
    if (is_byte_mode()) d8.resize(len);
    else d16.resize(len);
    if (has_hi1()) {
      const size_t nw = hi1_words(len);
      hi1.resize(nw);
      uint64_t* hp = hi1.mut_data();
      parallel_for(nw, n_threads, [&](size_t lo, size_t hi, int) { std::memset(hp + lo, 0, (hi - lo) * sizeof(uint64_t)); });
    } else if (mode == 4) hi8.resize(len);
  }
  void release_range(size_t lo, size_t hi) {
    if (hi <= lo) return;
    if (is_byte_mode()) madvise_dontneed_inner(d8.storage, lo, hi);
    else madvise_dontneed_inner(d16.storage, lo, hi);
    if (has_hi1()) madvise_dontneed_inner(hi1.storage, (lo + 63) >> 6, hi >> 6);
    else if (mode == 4) madvise_dontneed_inner(hi8.storage, lo, hi);
  }
  template <typename Fn> inline void dispatch_store(Fn&& fn) {
    const Planes p{d8.mut_data(), hi8.mut_data(), d16.mut_data(), hi1.mut_data()};
    dispatch_tags(mode == 5 ? uint8_t(0) : mode, [&](auto t) { fn(Store<decltype(t)::value>{p}); }, TagList<uint8_t, 0, 2, 3, 4>{});
  }
  template <typename Fn> inline decltype(auto) with_reader(Fn&& fn) const {
    const uint8_t *p8 = d8.data(), *h8 = hi8.data(), sc = sep_code;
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
  inline void prefetch_at(size_t pos) const {
    if (is_byte_mode()) { __builtin_prefetch(d8.data() + pos, 0, 1); return; }
    __builtin_prefetch(d16.data() + pos, 0, 1);
    if (has_hi1()) __builtin_prefetch(hi1.data() + (pos >> 6), 0, 1);
    else if (mode == 4) __builtin_prefetch(hi8.data() + pos, 0, 1);
  }
  inline void copy_to_u32(size_t beg, size_t len, uint32_t* __restrict__ out) const {
    if (!has_hi1()) { with_reader([&](auto get) { for (size_t i = 0; i < len; ++i) out[i] = get(beg + i); }); return; }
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
  }
  template <typename Fn> inline void for_each_skip(size_t lo, size_t hi, size_t skip, Fn&& fn) const {
    with_reader([&](auto get) { for (size_t i = lo; i < hi; ++i) if (i != skip) fn(i, get(i)); });
  }
  inline bool equals_u32(size_t beg, const uint32_t* doc, uint32_t L) const {
    return with_reader([&](auto get) { for (uint32_t i = 0; i < L; ++i) if (get(beg + i) != doc[i]) return false; return true; });
  }
  template <typename GenFn> void fill_by_word(int n_threads, GenFn&& sym_at) {
    if (!n) return;
    const bool map_sep = (mode == 5);
    const uint32_t sv = sep_val, sc = sep_code;
    dispatch_store([&](auto st) {
      constexpr uint8_t MD = decltype(st)::kMode;
      parallel_for(hi1_words(n), n_threads, [&](size_t wlo, size_t whi, int) {
        for (size_t w = wlo; w < whi; ++w) {
          const size_t i0 = w << 6, i1 = std::min(n, i0 + 64);
          uint64_t bits = 0;
          for (size_t i = i0; i < i1; ++i) {
            uint32_t sym = sym_at(i);
            if (map_sep && sym == sv) sym = sc;
            st.put(i, sym);
            if constexpr (MD == 3) if (sym >> 16) bits |= 1ULL << (i - i0);
          }
          if constexpr (MD == 3) st.p.h1[w] = bits;
        }
      });
    });
  }
  template <typename DocsT> void fill_docs(const DocsT& docs, size_t M, uint32_t SEP, int n_threads, int32_t unused_sep_code) {
    allocate(M, SEP, n_threads, unused_sep_code);
    if (!M) return;
    const uint32_t sep_w = (mode == 5) ? uint32_t(sep_code) : SEP;
    dispatch_store([&](auto st) {
      st.write(0, sep_w, SIZE_MAX, SIZE_MAX);
      parallel_for(docs.size(), n_threads, [&](size_t lo, size_t hi, int) {
        if (lo >= hi) return;
        const size_t wf = docs.corpus_begin(lo) >> 6, wl = (docs.corpus_begin(hi - 1) + docs.lens[hi - 1]) >> 6;
        for (size_t d = lo; d < hi; ++d) {
          const size_t pos = docs.corpus_begin(d);
          const uint32_t* p = docs[d];
          const uint32_t L = docs.lens[d];
          for (uint32_t i = 0; i < L; ++i) st.write(pos + i, p[i], wf, wl);
          st.write(pos + L, sep_w, wf, wl);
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
    const bool ok_main = is_byte_mode() ? (d8.map_sec(base, *main_s) && d8.size() == len)
                                        : (d16.map_sec(base, *main_s) && d16.size() == len);
    if (!ok_main) return false;
    if (has_hi1()) return aux_s && hi1.map_sec(base, *aux_s) && hi1.size() == (len ? hi1_words(len) : 0);
    if (mode == 4) return aux_s && hi8.map_sec(base, *aux_s) && hi8.size() == len;
    return aux_s == nullptr;
  }
};

template <typename K> inline uint32_t flat_hash32(K k) {
  if constexpr (sizeof(K) == 4) return uint32_t(k) * 2654435761u;
  uint64_t x = uint64_t(k);
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  return uint32_t(x ^ (x >> 33));
}

// Open-addressing u32-valued table (FlatMap/GenFlatMap aliases + preallocated EdgeMap); empty slots have val <= gen_base.
template <typename K, bool UseGen, uint32_t InitCap = 1024, bool PreAlloc = false> struct OpenHashTable {
  struct Entry { K key; uint32_t val; };
  BigVec<Entry> tab;
  std::vector<uint32_t> used;
  uint32_t mask = 0, shift = 32, cnt = 0, gen_base = 0, small_streak = 0;
  OpenHashTable() { if constexpr (PreAlloc) init(InitCap); }
  void init(uint32_t cap = InitCap) {
    tab.assign(cap, Entry{K(0), 0u});
    used.clear();
    if constexpr (!UseGen && PreAlloc) used.reserve(cap / 2u);
    mask = cap - 1u;
    shift = 32u - uint32_t(__builtin_ctz(cap));
    cnt = gen_base = small_streak = 0;
  }
  inline uint32_t probe_h(K k, uint32_t h, bool& hit) const {
    const Entry* __restrict__ tp = tab.data();
    const uint32_t base = UseGen ? gen_base : 0u, m = mask;
    uint32_t i = UseGen ? (h >> shift) : (h & m);
    while (tp[i].val > base) {
      if (tp[i].key == k) { hit = true; return i; }
      i = (i + 1u) & m;
    }
    hit = false;
    return i;
  }
  inline uint32_t probe(K k, bool& hit) const { return probe_h(k, flat_hash32(k), hit); }
  inline bool load_exceeded() const { return (uint64_t(cnt) + 1ULL) * 10ULL > (uint64_t(mask) + 1ULL) * 6ULL; }
  void clear() {
    if constexpr (UseGen) {
      if (tab.empty() || (tab.size() > 4096 && cnt < 1000)) { init(4096); return; }
      if (tab.size() > 2048 && cnt < 450) { init(2048); return; }
      // Dense one-based IDs occupy (gen_base, gen_base + cnt]. A grow rebases them to zero.
      gen_base += cnt;
      if (gen_base > UINT32_MAX - mask) { std::memset(tab.data(), 0, tab.size() * sizeof(Entry)); gen_base = 0; }
    } else if (mask) {
      // Shrink after two consecutive sparse clears, releasing oversized storage first.
      const bool low = used.size() * 8 < tab.size(), sparse = tab.size() > InitCap && low;
      small_streak = sparse ? uint32_t(small_streak + 1) : 0u;
      if (sparse && small_streak >= 2u) {
        uint32_t ncap = InitCap;
        while (ncap < tab.size() / 2u && uint64_t(used.size()) * 4ULL > ncap) ncap <<= 1;
        if (tab.capacity() >= size_t(ncap) * 4u && tab.capacity() * sizeof(Entry) > 65536u) { BigVec<Entry>().swap(tab); std::vector<uint32_t>().swap(used); }
        init(ncap);
        return;
      }
      if (low) for (uint32_t i : used) tab[i].val = 0u;
      else std::memset(tab.data(), 0, tab.size() * sizeof(Entry));
      used.clear();
    }
    cnt = 0;
  }
  void grow() {
    if (tab.size() >= (1ULL << 31)) throw std::overflow_error("OpenHashTable capacity exceeded");
    const uint32_t ncap = tab.empty() ? InitCap : uint32_t(tab.size() * 2), base = UseGen ? gen_base : 0u;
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
  inline uint32_t get(K k) const { return get_h(k, flat_hash32(k)); }
  [[gnu::always_inline]] inline uint32_t get_h(K k, uint32_t h) const {
    if constexpr (!PreAlloc) if (!mask) return 0u;
    bool hit;
    const uint32_t i = probe_h(k, h, hit);
    return hit ? tab[i].val - (UseGen ? gen_base : 0u) : 0u;
  }
  inline uint32_t& upsert(K k, bool& is_new) {
    if (__builtin_expect(!mask || load_exceeded(), 0)) grow();
    bool hit;
    const uint32_t i = probe(k, hit);
    is_new = !hit;
    if (!hit) { tab[i].key = k; used.push_back(i); ++cnt; }
    return tab[i].val;
  }
  inline uint32_t& upsert(K k) { bool is_new; return upsert(k, is_new); }
  inline void set_nz(K k, uint32_t v) { bool is_new; upsert(k, is_new) = v; }
  inline uint32_t get_or_insert(K k, bool& inserted) { return get_or_insert_h(k, flat_hash32(k), inserted); }
  inline uint32_t get_or_insert_h(K k, uint32_t h, bool& inserted) {
    static_assert(UseGen);
    if (__builtin_expect(!mask, 0)) init();
    bool hit;
    uint32_t i = probe_h(k, h, hit);
    if (hit) { inserted = false; return tab[i].val - gen_base; }
    if (__builtin_expect(load_exceeded(), 0)) { grow(); i = probe_h(k, h, hit); }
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
inline const double* const g_inv64k = [] {
  alignas(64) static std::array<double, 65537> a{};
  for (uint32_t i = 1; i < a.size(); ++i) a[i] = 1.0 / double(i);
  return a.data();
}();
template <typename T> static inline double fast_inv_count(T x) { return __builtin_expect(uint64_t(x) <= 65536ULL, 1) ? g_inv64k[x] : (1.0 / double(x)); }

struct Affine {
  double direct = 0.0, keep = 1.0;
  inline void append(double a, double b) { direct += keep * a; keep *= b; }
  inline void append(const Affine& o) { direct += keep * o.direct; keep *= o.keep; }
  inline void append_interval(double prod, uint32_t deg, bool hit) { if (hit) direct += keep * ((1.0 - prod) * fast_inv_count(deg)); keep *= prod; }
  inline double apply(double q) const { return direct + keep * q; }
};

struct Documents {
  const uint32_t* tokens;
  const uint32_t* lens;
  std::vector<size_t> offsets, nonempty;
  std::atomic<size_t> next{0};
  Documents(const uint32_t* t, const uint32_t* l, size_t n) : tokens(t), lens(l), offsets(n + 1, 0) { for (size_t d = 0; d < n; ++d) offsets[d + 1] = offsets[d] + l[d]; }
  size_t size() const { return offsets.size() - 1; }
  size_t total() const { return offsets.back(); }
  size_t corpus_begin(size_t d) const { return offsets[d] + d + 1; }
  const uint32_t* operator[](size_t d) const { return tokens + offsets[d]; }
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
  template <class Visit> void consume(size_t batch, Visit visit) { steal_range(next, nonempty.size(), batch, [&](size_t i) { visit(nonempty[i]); }); }
};

struct Rule {
  static constexpr uint32_t kMaxFastLength = 256;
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
  Word new_vocab;
  std::vector<size_t> border;
  Rule(const Word* a, size_t n, const Word* b, size_t m, Word vocab) : from{a, n}, to{b, m} {
    if (!n || !m) throw std::invalid_argument("empty replacement");
    if (n > UINT32_MAX || m > UINT32_MAX) throw std::invalid_argument("rule length exceeds uint32_t limit");
    for (Word w : from) if (w >= vocab) throw std::invalid_argument("source token exceeds vocabulary");
    const Word max_id = *std::max_element(to.begin(), to.end());
    if (max_id >= kMaxVocab) throw std::invalid_argument("replacement token exceeds maximum vocabulary");
    new_vocab = std::max(vocab, max_id + 1u);
    if (n == 1) return;
    border.resize(n);    for (size_t i = 1, k = 0; i < n; ++i) {
      while (k && a[i] != a[k]) k = border[k - 1];
      if (a[i] == a[k]) ++k;
      border[i] = k;
    }
  }
  bool is_split(Word vocab) const { return from.len == 1 && to.len >= 2 && to.len <= kMaxFastLength && new_vocab == vocab; }
  bool ordinary_split(Word vocab) const { return is_split(vocab) && std::find(to.begin(), to.end(), from[0]) == to.end(); }
  bool can_overlap() const { return !border.empty() && border.back() != 0; }
  uint64_t max_length(size_t len, uint64_t occurrences) const { return to.len > from.len ? len + std::min<uint64_t>(occurrences, len / from.len) * (to.len - from.len) : len; }
  bool may_overflow(size_t len, uint64_t occurrences = UINT64_MAX) const { return max_length(len, occurrences) > UINT32_MAX; }
  Id rewritten_length(size_t len, size_t hits) const {
    if (to.len > from.len && uint64_t(hits) > (UINT32_MAX - len) / (to.len - from.len))
      throw std::overflow_error("rewritten document length exceeds uint32_t limit");
    return Id(len - hits * from.len + hits * to.len);
  }
  template <typename TokT> size_t count_slice(const TokT* src, size_t len) const {
    if (from.len != 1) return scan_slice(src, len, [](size_t, size_t, bool) {});
    if (from[0] > std::numeric_limits<TokT>::max()) return 0;
    return size_t(std::count(src, src + len, TokT(from[0])));
  }
  template <typename TokT, typename Emit> size_t scan_slice(const TokT* src, size_t len, Emit&& emit_range) const {
    const size_t m = from.len;
    size_t hits = 0, start = 0, k = 0;
    for (size_t i = 0; i < len; ++i) {
      if (!k) {
        const TokT* next = std::find(src + i, src + len, from[0]);
        if (next == src + len) break;
        i = size_t(next - src);
        k = 1;
      } else {
        const Word w = Word(src[i]);
        while (k && w != from[k]) k = border[k - 1];
        if (w == from[k]) ++k;
      }
      if (k == m) { emit_range(start, i + 1 - m, true); start = i + 1; k = 0; ++hits; }
    }
    if (hits) emit_range(start, len, false);
    return hits;
  }
  template <class Offset, class WithDoc>
  size_t rewrite(const Offset* starts, size_t nd, size_t skip, int threads, bool materialize, BigVec<Word>& out_flat,
                 BigVec<Id>& out_lens, WithDoc&& with_doc) const {
    const size_t m_from = from.len, m_to = to.len;
    const Word f0 = from[0], *to_p = to.ptr;
    const int nt = worker_count(nd, threads);
    std::vector<size_t> t_hits(size_t(nt), 0);
    auto run_docs = [&](auto&& body) {
      parallel_for(nd, nt, [&](size_t lo, size_t hi, int tid) {
        std::vector<uint32_t> tmp;
        size_t lh = 0;
        for (size_t d = lo; d < hi; ++d) { const size_t beg = size_t(starts[d]) + skip, len = size_t(starts[d + 1]) - beg; body(d, beg, len, lh, tmp); }
        t_hits[size_t(tid)] = lh;
      });
    };
    if (materialize) out_lens.resize(nd);
    std::vector<uint8_t> has_hit(materialize ? nd : 0, 0);
    run_docs([&](size_t d, size_t beg, size_t len, size_t& lh, std::vector<uint32_t>& tmp) {
      const size_t h = (len < m_from) ? 0 : with_doc(beg, len, tmp, [&](const auto* src) { return count_slice(src, len); });
      lh += h;
      if (materialize) { out_lens[d] = rewritten_length(len, h); has_hit[d] = uint8_t(h != 0); }
    });
    const size_t total_hits = std::accumulate(t_hits.begin(), t_hits.end(), size_t(0));
    if (!materialize) return total_hits;
    if (!total_hits) { out_flat.clear(); return 0; }
    std::vector<size_t> doc_offs(nd + 1, 0);
    for (size_t d = 0; d < nd; ++d) doc_offs[d + 1] = doc_offs[d] + size_t(out_lens[d]);
    out_flat.resize(doc_offs[nd]);
    Word* out_p = out_flat.data();
    run_docs([&](size_t d, size_t beg, size_t len, size_t&, std::vector<uint32_t>& tmp) {
      with_doc(beg, len, tmp, [&](const auto* src) {
        Word* wp = out_p + doc_offs[d];
        if (!has_hit[d]) { std::copy_n(src, len, wp); return; }
        auto emit_to = [&] { std::memcpy(wp, to_p, m_to * sizeof(Word)); wp += m_to; };
        if (m_from == 1) {
          const Word t0 = to_p[0], t1 = m_to == 2 ? to_p[1] : Word(0);
          auto scan1 = [&](auto&& emit) { for (size_t i = 0; i < len; ++i) { const Word w = Word(src[i]); if (w == f0) emit(); else *wp++ = w; } };
          if (m_to == 2) scan1([&] { wp[0] = t0; wp[1] = t1; wp += 2; });
          else scan1(emit_to);
          return;
        }
        scan_slice(src, len, [&](size_t a, size_t b, bool put_to) { wp = std::copy(src + a, src + b, wp); if (put_to) emit_to(); });
      });
    });
    return total_hits;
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
  static constexpr EdgeLayout kRawLayout{8, EdgePack<IdxT>::TOK_SHIFT};
  inline bool is_packed() const { return mode != EdgeMode::Raw8; }
  inline const EdgeLayout& layout() const { return is_packed() ? edge_layout(mode) : kRawLayout; }
  inline const uint8_t* data_bytes() const { return is_packed() ? e6.data() : reinterpret_cast<const uint8_t*>(e8.data()); }
  inline uint64_t raw_at(size_t idx) const { return load_u64_unaligned(data_bytes() + size_t(layout().width) * idx); }
  inline uint32_t tok_at(size_t idx) const {
    const EdgeLayout& lay = layout();
    return uint32_t((raw_at(idx) << lay.lsh) >> lay.s_key);
  }
  inline IdxT dst_at(size_t idx) const { return static_cast<IdxT>(raw_at(idx) & layout().dmask); }
  static constexpr uint64_t first_probe(uint64_t len) { return len ? (len - 1) >> 1 : 0u; }

  void allocate(size_t n, EdgeMode m) {
    clear();
    mode = m;
    n_edges = n;
    if (!is_packed()) { e8.resize(n); return; }
    if (!n) return;
    const size_t w = edge_byte_width(m), pad = edge_pad_bytes(m);
    e6.resize(n * w + pad);
    std::memset(e6.mut_data() + n * w, 0, pad);
  }
  void clear() { n_edges = 0; e6.release(); e8.release(); }
  size_t size() const { return n_edges; }
  static inline void store_edge(EdgeMode m, uint8_t* p6, uint64_t* p8, size_t idx, uint32_t w, IdxT dst) {
    if (m != EdgeMode::Raw8) store_packed_edge(m, p6, idx, pack_packed_edge(m, w, uint64_t(dst)));
    else p8[idx] = EdgePack<IdxT>::pack(w, dst);
  }
  inline void set_edge(size_t idx, uint32_t w, IdxT dst) { store_edge(mode, e6.mut_data(), e8.mut_data(), idx, w, dst); }

  // Raw8 shares the packed modes' shift/mask description, with the index-specific EdgePack width and token shift.
  template <EdgeMode EM, bool WantIdx>
  static inline std::conditional_t<WantIdx, uint64_t, IdxT> find_impl(
      const uint8_t* p6, const uint64_t* p8, uint64_t lo, uint64_t hi, uint32_t w, IdxT* out_dst = nullptr) {
    constexpr EdgeLayout lay = EM == EdgeMode::Raw8 ? EdgeLayout(8, EdgePack<IdxT>::TOK_SHIFT) : edge_layout(EM);
    constexpr size_t stride = lay.width;
    constexpr int lsh = lay.lsh, s_key = lay.s_key;
    using R = std::conditional_t<WantIdx, uint64_t, IdxT>;
    const uint8_t* base = (EM == EdgeMode::Raw8) ? reinterpret_cast<const uint8_t*>(p8) : p6;
    auto load_raw = [&](uint64_t i) { return load_u64_unaligned(base + stride * i); };
    auto tok_of = [](uint64_t raw) { return (raw << lsh) >> s_key; };
    auto dst_of = [](uint64_t raw) { return static_cast<IdxT>(raw & lay.dmask); };
    auto finish = [&](uint64_t i, uint64_t raw, bool ok) -> R {
      if constexpr (!WantIdx) return ok ? dst_of(raw) : IdxT(0);
      else { if (ok && out_dst) *out_dst = dst_of(raw); return ok ? i : UINT64_MAX; }
    };
    const uint64_t len = hi - lo;
    if (!len) return finish(0, 0, false);
    if (len == 1) {
      const uint64_t raw = load_raw(lo);
      return finish(lo, raw, tok_of(raw) == w);
    }
    // target has >= 32 trailing zeros, so its top 32 bits (last four stored bytes on LE) suffice for ordering.
    const uint64_t target = uint64_t(w) << s_key;
    auto below = [&](uint64_t i) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
      uint32_t key;
      std::memcpy(&key, base + stride * i + (stride - 4), 4);
      return key < uint32_t(target >> 32);
#else
      return (load_raw(i) << lsh) < target;
#endif
    };
    if (len == 2) {
      const uint64_t first = load_raw(lo);
      if (tok_of(first) == w) return finish(lo, first, true);
      ++lo;
    } else {
      uint64_t last = hi - 1, rem = len;
      auto quarter = [&]() {
        const uint64_t half = rem >> 1, q = (rem - half) >> 1, mid = last - half;
        const uint64_t left = below(mid - q) ? mid : mid - q, right = below(last - q) ? last : last - q;
        last = below(mid) ? right : left;
        rem -= half + q;
      };
      while (rem > 4) quarter();
      quarter();
      lo = last;
    }
    const uint64_t raw = load_raw(lo);
    return finish(lo, raw, tok_of(raw) == w);
  }

  template <bool WantIdx>
  inline std::conditional_t<WantIdx, uint64_t, IdxT> find_runtime(uint64_t lo, uint64_t hi, uint32_t w, IdxT* out_dst = nullptr) const {
    return dispatch_edge_mode(mode, [&](auto t) { return find_impl<decltype(t)::value, WantIdx>(e6.data(), e8.data(), lo, hi, w, out_dst); });
  }
  template <EdgeMode EM>
  inline IdxT find_dst_em(uint64_t lo, uint64_t hi, uint32_t w) const {
    return find_impl<EM, false>(e6.data(), e8.data(), lo, hi, w);
  }
  template <EdgeSpec ES>
  inline IdxT find_dst_spec(uint64_t lo, uint64_t hi, uint32_t w) const {
    if constexpr (ES == EdgeSpec::Runtime) return find_runtime<false>(lo, hi, w);
    else return find_dst_em<ES == EdgeSpec::Pack20_28 ? EdgeMode::Pack20_28 : EdgeMode::Pack10_30>(lo, hi, w);
  }
  inline uint64_t find_range(uint64_t lo, uint64_t hi, uint32_t w, IdxT* out_dst = nullptr) const { return find_runtime<true>(lo, hi, w, out_dst); }

  void append_sections(std::vector<Section>& secs) const { secs.push_back(is_packed() ? as_sec(kSecEdges, e6) : as_sec(kSecEdges, e8)); }

  bool map_section(const char* base, const SectionEntry& s, EdgeMode m) {
    clear();
    mode = m;
    if (!is_packed()) {
      if (!e8.map_sec(base, s)) return false;
      n_edges = e8.size();
      return true;
    }
    const size_t w = edge_byte_width(m), pad = edge_pad_bytes(m);
    if (!e6.map_sec(base, s)) return false;
    const size_t sz = e6.size();
    if (sz && (sz <= pad || (sz - pad) % w != 0)) return false;
    n_edges = sz ? (sz - pad) / w : 0;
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
struct ColdNode12 { int32_t link; uint32_t w0, w1; };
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
  return corpus_len <= (1ULL << 32) ? 8u : (corpus_len <= (1ULL << 36) ? 9u : 10u);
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

  // Record bytes 8/9/10 pack p0 in the low W*4 bits and p1 in the next W*4 bits (16 stores the raw struct).
  template <uint8_t W> static inline void store_rec(uint8_t* d, uint64_t p0, uint64_t p1) {
    constexpr int Bits = 4 * W, kTail = (8 * W - 64) / 8;
    const uint64_t lo = (p0 & ((1ULL << Bits) - 1)) | (p1 << Bits), hi = kTail ? (p1 >> (64 - Bits)) : 0;
    std::memcpy(d, &lo, 8);
    if constexpr (kTail > 0) std::memcpy(d + 8, &hi, kTail);
  }
  template <uint8_t W> static inline Pair2<uint64_t> load_rec(const uint8_t* s) {
    constexpr int Bits = 4 * W, kTail = (8 * W - 64) / 8;
    if constexpr (W == 16) { Pair2<uint64_t> w; std::memcpy(&w, s, 16); return w; }
    else {
      uint64_t lo = load_u64_unaligned(s), hi = 0;
      if constexpr (kTail > 0) std::memcpy(&hi, s + 8, kTail);
      return {lo & ((1ULL << Bits) - 1), (lo >> Bits) | (hi << (64 - Bits))};
    }
  }

  inline void set(size_t i, Pair2<IdxT> pr) {
    uint8_t* d = raw.mut_data() + size_t(width) * i;
    if constexpr (!kWide) std::memcpy(d, &pr, 8);
    else switch (width) {
      case 9u: store_rec<9>(d, pr.p0, pr.p1); break;
      case 10u: store_rec<10>(d, pr.p0, pr.p1); break;
      case 16u: { const Pair2<uint64_t> w{pr.p0, pr.p1}; std::memcpy(d, &w, 16); break; }
      default: store_rec<8>(d, uint32_t(pr.p0), uint32_t(pr.p1)); break;
    }
  }

  [[gnu::always_inline]] inline Pair2<IdxT> get(size_t i) const {
    const uint8_t* s = raw.data() + size_t(width) * i;
    if constexpr (!kWide) {
      Pair2<uint32_t> pr;
      std::memcpy(&pr, s, 8);
      return pr;
    } else {
      if (__builtin_expect(width == 9u, 1)) return load_rec<9>(s);
      return dispatch_tags(width, [&](auto t) { return load_rec<decltype(t)::value>(s); }, TagList<uint8_t, 8, 10, 16>{});
    }
  }

  [[gnu::always_inline]] inline void prefetch(size_t i) const { __builtin_prefetch(raw.data() + size_t(width) * i, 0, 1); }
  void append_section(std::vector<Section>& secs) const {
    secs.push_back({kSecPair2, width, uint64_t(count), reinterpret_cast<const char*>(raw.data()), raw.size()});
  }
  bool map_section(const char* base, const SectionEntry& s, size_t expected_count, uint64_t corpus_len) {
    clear();
    const uint32_t eb = s.elem_bytes;
    const bool ok_w = kWide ? ((eb >= select_pair2_width(corpus_len) && eb <= 10u) || eb == 16u) : (eb == 8u);
    if (s.count != uint64_t(expected_count) || !ok_w) return false;
    width = uint8_t(eb);
    count = expected_count;
    if (count) raw.borrow(reinterpret_cast<const uint8_t*>(base + s.offset), count * size_t(width));
    return true;
  }
};

struct P2BitSet {
  ZeroBuf<uint64_t> bits;
  void allocate(size_t M) { bits.alloc_zero((M + 63) / 64); }
  // Test-then-atomic-or avoids a locked RMW when another thread already set the bit.
  static inline void set_bit(uint64_t* word, size_t b) {
    const uint64_t m = 1ULL << (b & 63);
    if (!(__atomic_load_n(word, __ATOMIC_RELAXED) & m)) __atomic_fetch_or(word, m, __ATOMIC_RELAXED);
  }
  inline void set_mt(size_t pos) { set_bit(&bits[pos >> 6], pos & 63); }
  inline bool test(size_t pos) const { return !bits.empty() && (((bits[pos >> 6] >> (pos & 63)) & 1ULL) != 0ULL); }
};

template <typename IdxT> struct PackedRep {
  uint8_t mode = 2;
  size_t n = 0;
  ZeroBuf<uint16_t> lo16;
  ZeroBuf<uint8_t> hi8;
  ZeroBuf<uint64_t> hi1;
  ZeroBuf<uint32_t> w32;  // Mode 2 packs the full 32-bit node id into one array (one cache line per access).
  // Admission uses the model width; any admitted table has S_rep <= M <= UINT32_MAX.
  static inline size_t est_bytes(size_t M, size_t S_rep) {
    const size_t p2 = ((M + 63) >> 6) * sizeof(uint64_t);
    return (sizeof(IdxT) == 4 && S_rep <= (1ULL << 25)) ? (M * 3ULL + p2 * (S_rep <= (1ULL << 24) ? 1ULL : 2ULL)) : (M * sizeof(IdxT) + p2);
  }
  void clear() { n = 0; lo16.reset(); hi8.reset(); hi1.reset(); w32.reset(); }
  void allocate(size_t len, size_t S_rep) {
    clear();
    n = len;
    if (!len) return;
    mode = S_rep <= (1ULL << 24) ? 0 : (S_rep <= (1ULL << 25) ? 1 : 2);
    if (mode == 2) { w32.alloc_zero(len); return; }
    lo16.alloc_zero(len);
    hi8.alloc_zero(len);
    if (mode == 1) hi1.alloc_zero((len + 63) >> 6);
  }
  inline void prefetch_w(size_t pos) const {
    if (mode == 2) { __builtin_prefetch(w32.data() + pos, 1, 0); return; }
    __builtin_prefetch(lo16.data() + pos, 1, 0);
    __builtin_prefetch(hi8.data() + pos, 1, 0);
  }
  inline void set_mt(size_t pos, IdxT val) {
    const uint32_t v = static_cast<uint32_t>(val);
    if (mode == 2) { w32[pos] = v; return; }
    lo16[pos] = static_cast<uint16_t>(v);
    hi8[pos] = static_cast<uint8_t>(v >> 16);
    if (mode == 1 && (v >> 24)) P2BitSet::set_bit(&hi1[pos >> 6], pos & 63);
  }
  inline IdxT at(size_t pos) const {
    if (mode == 2) return static_cast<IdxT>(w32[pos]);
    uint32_t v = uint32_t(lo16[pos]) | (uint32_t(hi8[pos]) << 16);
    if (mode == 1) v |= static_cast<uint32_t>((hi1[pos >> 6] >> (pos & 63)) & 1ULL) << 24;
    return static_cast<IdxT>(v);
  }
};

template <typename IdxT> struct DocsCorpusView {
  const uint32_t* flat = nullptr;
  const IdxT* ds = nullptr;
  size_t n_docs = 0, M = 0;
  uint32_t SEP = 0;
  BigVec<uint32_t> doc_hint;
  void init(const uint32_t* fl, const IdxT* doc_starts, size_t nd, size_t m_len, uint32_t sep) {
    flat = fl; ds = doc_starts; n_docs = nd; M = m_len; SEP = sep;
    const size_t nb = (M >> 6) + 2;
    doc_hint.resize(nb);
    uint32_t* hp = doc_hint.data();
    for (size_t b = 0, d = 0; b < nb; ++b) {
      while (d < nd && size_t(ds[d + 1]) <= (b << 6)) ++d;
      hp[b] = static_cast<uint32_t>(d);
    }
  }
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
  static PackedPos from(uint64_t v) noexcept { PackedPos x; std::memcpy(x.data, &v, Bytes); return x; }
  uint64_t get() const noexcept { uint64_t v = 0; std::memcpy(&v, data, Bytes); return v; }
};
static_assert(sizeof(PackedPos<5>) == 5 && sizeof(PackedPos<6>) == 6);

template <typename T> using SaElemT = std::conditional_t<sizeof(T) == 4, uint32_t, PackedPos<5>>;
// A construction cursor needs the full destination range plus an inline flag.
template <typename T> using EdgeHeadT = std::conditional_t<sizeof(T) == 4, uint32_t, PackedPos<6>>;
template <typename T> constexpr uint64_t kInlineBit = 1ULL << (sizeof(T) == 4 ? 31 : 40);
template <typename T> inline size_t pos_get(T x) noexcept { if constexpr (std::is_integral_v<T>) return size_t(x); else return size_t(x.get()); }
template <typename T> inline T pos_make(size_t v) noexcept { if constexpr (std::is_integral_v<T>) return static_cast<T>(v); else return T::from(uint64_t(v)); }
template <typename V> static inline void release_vec(V& v) { V().swap(v); }

// Concatenates per-thread vectors in thread order and releases each source.
template <typename VecT> inline VecT merge_parts(std::vector<VecT>& src) {
  size_t tot = 0;
  for (const auto& v : src) tot += v.size();
  VecT dst;
  dst.reserve(tot);
  for (auto& v : src) { dst.insert(dst.end(), v.begin(), v.end()); release_vec(v); }
  src.clear();
  return dst;
}

template <typename IdxT, typename OutT, typename KeyFn, typename ValFn>
void parallel_bucket_sort_vals(size_t n, size_t n_buckets, int n_threads, KeyFn key_of, ValFn val_of, BigVec<IdxT>& off, BigVec<OutT>& out) {
  const size_t nt = size_t((n_buckets > 262144) ? std::min(worker_count(n, n_threads), 8) : worker_count(n, n_threads));
  BigVec<IdxT> cnt(nt * n_buckets);
  const size_t step = (n + nt - 1) / nt;
  auto each_part = [&](auto&& body) {
    parallel_for(nt, int(nt), [&](size_t t0, size_t t1, int) {
      for (size_t t = t0; t < t1; ++t) {
        const size_t lo = std::min(n, t * step);
        body(cnt.data() + t * n_buckets, lo, std::min(n, lo + step));
      }
    });
  };
  each_part([&](IdxT* c, size_t lo, size_t hi) {
    std::memset(c, 0, n_buckets * sizeof(IdxT));
    for (size_t i = lo; i < hi; ++i) if (const int64_t k = key_of(i); k >= 0) ++c[size_t(k)];
  });
  off.resize(n_buckets + 1);
  auto prefix_range = [&](size_t blo, size_t bhi, size_t cur) {
    for (size_t b = blo; b < bhi; ++b) {
      off[b] = static_cast<IdxT>(cur);
      for (size_t t = 0; t < nt; ++t) {
        IdxT& cell = cnt[t * n_buckets + b];
        cell = static_cast<IdxT>(std::exchange(cur, cur + size_t(cell)));
      }
    }
    return cur;
  };
  size_t acc = 0;
  if (nt > 1 && n_buckets >= 1024) {
    const int pnt = worker_count(n_buckets / 256, int(nt));
    std::vector<size_t> bsum(size_t(pnt) + 1, 0);
    parallel_for(n_buckets, pnt, [&](size_t blo, size_t bhi, int tid) {
      size_t s = 0;
      for (size_t t = 0; t < nt; ++t) {
        const IdxT* c = cnt.data() + t * n_buckets;
        for (size_t b = blo; b < bhi; ++b) s += size_t(c[b]);
      }
      bsum[size_t(tid) + 1] = s;
    });
    std::partial_sum(bsum.begin() + 1, bsum.end(), bsum.begin() + 1);
    acc = bsum.back();
    parallel_for(n_buckets, pnt, [&](size_t blo, size_t bhi, int tid) { prefix_range(blo, bhi, bsum[size_t(tid)]); });
  } else acc = prefix_range(0, n_buckets, 0);
  off[n_buckets] = static_cast<IdxT>(acc);
  out.resize(acc);
  OutT* op = out.data();
  each_part([&](IdxT* c, size_t lo, size_t hi) {
    for (size_t i = lo; i < hi; ++i) if (const int64_t k = key_of(i); k >= 0) op[size_t(c[size_t(k)]++)] = val_of(i);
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
  constexpr int Passes = (KeyBits + 10) / 11, kLastLim = 1 << ((KeyBits - 1) % 11 + 1);
  size_t cnt[Passes][2048]{};
  for (size_t i = 0; i < n; ++i) {
    const uint64_t k = key_of(a[i]);
    for (int p = 0; p < Passes; ++p) ++cnt[p][(k >> (p * 11)) & 2047u];
  }
  T* src = a;
  T* dst = b;
  for (int p = 0; p < Passes; ++p) {
    size_t* c = cnt[p];
    const size_t sh = size_t(p * 11);
    const int lim = (p + 1 == Passes) ? kLastLim : 2048;
    if (std::any_of(c, c + lim, [&](size_t v) { return v == n; })) continue;
    size_t sum = 0;
    for (int v = 0; v < lim; ++v) sum += std::exchange(c[v], sum);
    for (size_t i = 0; i < n; ++i) dst[c[(key_of(src[i]) >> sh) & 2047u]++] = src[i];
    std::swap(src, dst);
  }
  return src;
}

template <typename PosT, typename TokT>
void parallel_sa_lcp_bwt(BigVec<TokT>& T, size_t M, uint32_t alpha, int n_threads, BigVec<SaElemT<PosT>>& sa, BigVec<PosT>& b_off, size_t& rank_of_last,
                         BigVec<uint32_t>& lcp32, BigVec<uint64_t>& lcp64, CompactSeq& bwt, size_t& idx_sa0, uint32_t orig_max_bwt = 0, const uint16_t* dec_map = nullptr,
                         int32_t unused_sep_code = -1, size_t max_sym_occ = SIZE_MAX, bool* out_sym_ov = nullptr) {
  using ElemPos = SaElemT<PosT>;
  constexpr bool is32 = (sizeof(PosT) == 4);
  lcp32.clear();
  lcp64.clear();
  if (!M) {
    sa.clear();
    b_off.assign(size_t(alpha) + 2, PosT(0));
    rank_of_last = idx_sa0 = 0;
    bwt.clear();
    return;
  }

  const TokT* tp = T.data();
  const size_t NB = size_t(alpha) + 1, ntu = size_t(worker_count(M, n_threads));
  const int nt = int(ntu);
  // (H0, kbits) tier for the initial H0-symbol key (values lie in [0, alpha], so minimal-bit packing shortens radix passes).
  const uint32_t sym_bits = 32u - uint32_t(__builtin_clz(std::max(1u, alpha)));
  uint32_t H0 = 3, kbits = 32;
  int kv_bits = 64;
  if constexpr (sizeof(TokT) == 1) { H0 = 8; kbits = 8; kv_bits = alpha < 128u ? 55 : 64; }
  else if constexpr (sizeof(TokT) == 2) {
    H0 = alpha < 512u ? 8u : (alpha < 4096u ? 6u : 5u);
    kbits = alpha < 512u ? 9u : sym_bits;
    kv_bits = int(H0 - 1u) * int(kbits);
  } else if (alpha < (1u << 21)) {
    H0 = 4;
    kv_bits = alpha < (1u << 17) ? 55 : 64;
    kbits = kv_bits == 55 ? 17u : 21u;
  }
  uint32_t CMP_D = H0;
  while (CMP_D < 32u) CMP_D *= 2u;

  parallel_bucket_sort_vals(M, NB, nt, [&](size_t i) -> int64_t { return tp[i]; }, [](size_t i) -> ElemPos { return pos_make<ElemPos>(i); }, b_off, sa);
  for (size_t b = 1; max_sym_occ < SIZE_MAX && b < NB; ++b) {
    if (size_t(b_off[b + 1]) - size_t(b_off[b]) >= max_sym_occ) {
      if (out_sym_ov) *out_sym_ov = true;
      sa.clear();
      b_off.clear();
      return;
    }
  }
  ElemPos* sap = sa.data();
  struct Unres { PosT lo, hi; };
  auto range_of = [](size_t a, size_t b) { return Unres{static_cast<PosT>(a), static_cast<PosT>(b)}; };
  auto by_len_desc = [](const Unres& a, const Unres& b) { return size_t(a.hi) - size_t(a.lo) > size_t(b.hi) - size_t(b.lo); };
  // Steals heavy tasks singly, then light tasks in blocks of blk; body(tid, steal) owns its thread-local state.
  auto with_stealing = [&](size_t n_heavy, size_t n_light, size_t blk, auto&& body) {
    std::atomic<size_t> nh{0}, nl{n_heavy};
    parallel_for(ntu, nt, [&](size_t, size_t, int tid) {
      body(tid, [&](auto&& fn) { steal_range(nh, n_heavy, 1, fn); steal_range(nl, n_heavy + n_light, blk, fn); });
    });
  };

  // Split oversized first-symbol buckets by their second symbol into sub-tasks of ~sub_target.
  BigVec<Unres> tasks;
  tasks.reserve(NB);
  const size_t split_thresh = std::min<size_t>(
      size_t(8ULL << 20), std::max<size_t>((NB <= 1024) ? 131072 : 262144, M / std::max<size_t>(1, ntu * (NB <= 1024 ? 10 : 6))));
  const size_t sub_target = std::max<size_t>(16384, split_thresh / 4);
  BigVec<PosT> sub_off;
  BigVec<ElemPos> tmp_s;
  for (size_t b = 0; b < NB; ++b) {
    const size_t lo = size_t(b_off[b]), hi = size_t(b_off[b + 1]);
    if (hi == lo) continue;
    if (hi - lo <= split_thresh) { tasks.push_back(range_of(lo, hi)); continue; }
    parallel_bucket_sort_vals(hi - lo, NB, nt, [&](size_t i) -> int64_t { return tp[pos_get(sap[lo + i]) + 1]; },
                              [&](size_t i) -> ElemPos { return sap[lo + i]; }, sub_off, tmp_s);
    parallel_for(hi - lo, nt, [&](size_t s0, size_t s1, int) { std::memcpy(sap + lo + s0, tmp_s.data() + s0, (s1 - s0) * sizeof(ElemPos)); });
    for (size_t s = 0, cur_lo = lo; s < NB; ++s) {
      const size_t end_s = lo + size_t(sub_off[s + 1]);
      if (end_s > cur_lo && (end_s - cur_lo >= sub_target || s + 1 == NB)) {
        tasks.push_back(range_of(cur_lo, end_s));
        cur_lo = end_s;
      }
    }
  }
  release_vec(sub_off);
  release_vec(tmp_s);

  BigVec<ElemPos> isa(M);
  ElemPos* isap = isa.data();
  std::sort(tasks.begin(), tasks.end(), by_len_desc);
  size_t heavy_end = 0;
  while (heavy_end < tasks.size() && size_t(tasks[heavy_end].hi) - size_t(tasks[heavy_end].lo) >= 2048) ++heavy_end;
  auto key_next = [&](size_t p) -> uint64_t {
    if constexpr (sizeof(TokT) == 1) {
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
      return __builtin_bswap64(load_u64_unaligned(tp + p + 1)) >> 8;
#else
      return load_u64_unaligned(tp + p + 1) >> 8;
#endif
    }
    uint64_t k = tp[p + 1];
    for (uint32_t d = 2; d < H0; ++d) k = (k << kbits) | uint64_t(tp[p + d]);
    return k;
  };
  auto cmpD_from = [&](size_t pa, size_t pb, uint32_t d) -> int {
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    if constexpr (sizeof(TokT) <= 4) {
      constexpr uint32_t step = uint32_t(8u / sizeof(TokT)), tshift = sizeof(TokT) == 1 ? 3u : (sizeof(TokT) == 2 ? 4u : 5u);
      const uint8_t* base8 = reinterpret_cast<const uint8_t*>(tp);
      for (; d + step <= CMP_D && pa + d + step <= M && pb + d + step <= M; d += step) {
        const uint64_t x = load_u64_unaligned(base8 + (pa + d) * sizeof(TokT)) ^ load_u64_unaligned(base8 + (pb + d) * sizeof(TokT));
        if (x) {
          const size_t off = d + size_t(__builtin_ctzll(x) >> tshift);
          return tp[pa + off] < tp[pb + off] ? -1 : 1;
        }
      }
    }
#endif
    for (; d < CMP_D; ++d) {
      const TokT ta = tp[pa + d], tb = tp[pb + d];
      if (ta != tb) return ta < tb ? -1 : 1;
      if (!ta) return 0;
    }
    return 0;
  };
  auto set_rank = [&](size_t a, size_t b) {
    const ElemPos rk = pos_make<ElemPos>(b - 1);
    for (size_t k = a; k < b; ++k) isap[pos_get(sap[k])] = rk;
  };
  // Orders sap[lo, lo+len) by elem key (via |sort_fn|, scratch buffer for len >= 512), then calls on_run(a, b, at_end) per equal-key run.
  auto sort_runs = [&](size_t lo, size_t len, auto& buf, auto& tmp, auto&& fill, auto&& sort_fn, auto&& key_of, auto&& pos_of, auto&& on_run) {
    using E = typename std::decay_t<decltype(buf)>::value_type;
    E sbuf[32];
    E* in = len <= 32 ? sbuf : (buf.resize(len), buf.data());
    fill(in);
    const E* bp = sort_fn(in, len >= 512 ? (tmp.resize(len), tmp.data()) : nullptr, len);
    for (size_t i = 0; i < len; ) {
      const uint64_t k0 = key_of(bp[i]);
      size_t j = i + 1;
      while (j < len && key_of(bp[j]) == k0) ++j;
      for (size_t k = i; k < j; ++k) sap[lo + k] = pos_make<ElemPos>(pos_of(bp[k]));
      on_run(lo + i, lo + j, j == len);
      i = j;
    }
    if constexpr (!is32) if (buf.capacity() > (2ULL << 20)) { release_vec(buf); release_vec(tmp); }
  };
  struct KV {
    uint32_t lo, hi;
    PosT pos;
    uint64_t key() const { return (uint64_t(hi) << 32) | lo; }
    static uint64_t key_of(const KV& x) { return x.key(); }
    static size_t pos_of(const KV& x) { return size_t(x.pos); }
    bool operator<(const KV& b) const { return key() < b.key() || (key() == b.key() && pos < b.pos); }
  };
  auto kv_sort = [&](KV* a, KV* b, size_t n) {
    using Fn = KV* (*)(KV*, KV*, size_t, uint64_t (*)(const KV&));
    static constexpr Fn sorts[] = {
        radix11_sort<50, KV, uint64_t (*)(const KV&)>, radix11_sort<52, KV, uint64_t (*)(const KV&)>,
        radix11_sort<55, KV, uint64_t (*)(const KV&)>, radix11_sort<56, KV, uint64_t (*)(const KV&)>,
        radix11_sort<60, KV, uint64_t (*)(const KV&)>, radix11_sort<63, KV, uint64_t (*)(const KV&)>,
        radix11_sort<64, KV, uint64_t (*)(const KV&)>};
    static constexpr int bits[] = {50, 52, 55, 56, 60, 63, 64};
    for (size_t i = 0; i < 7; ++i) if (kv_bits == bits[i]) return sorts[i](a, b, n, &KV::key_of);
    return radix11_sort<55>(a, b, n, &KV::key_of);
  };
  // Pack the next K2 tokens into a 64-bit key; tp has >= 16 zero tokens past M, keeping p + H0 + K2 - 1 <= M + 14
  // in bounds (all real symbols are >= 1, so zero padding orders identically to symbol comparison).
  const uint32_t K2 = std::max<uint32_t>(1u, std::min<uint32_t>(CMP_D - H0, 64u / std::max(1u, kbits)));
  auto key2_at = [&](size_t p) {
    uint64_t k = uint64_t(tp[p + H0]);
    for (uint32_t d = 1; d < K2; ++d) k = (k << kbits) | uint64_t(tp[p + H0 + d]);
    return k;
  };
  // Resolve short equal-key runs (<= 64) against CMP_D symbols via packed K2-symbol keys, falling back to
  // word-parallel comparison on K2-ties; surviving ties wait for deferred doubling.
  auto resolve_short = [&](size_t a, size_t b, BigVec<Unres>& dq) {
    auto defer_group = [&](size_t x, size_t y) { set_rank(x, y); dq.push_back(range_of(x, y)); };
    auto deep_group = [&](size_t x, size_t y) {
      const uint32_t d0 = H0 + K2;
      if (d0 >= CMP_D) return defer_group(x, y);
      auto assign = [&](size_t pos, size_t rk) { isap[pos] = pos_make<ElemPos>(rk); };
      if (y - x == 2) {
        const size_t p0 = pos_get(sap[x]), p1 = pos_get(sap[x + 1]);
        const int c = cmpD_from(p0, p1, d0);
        if (!c) return defer_group(x, y);
        const size_t first = c > 0 ? p1 : p0, second = c > 0 ? p0 : p1;
        sap[x] = pos_make<ElemPos>(first);
        sap[x + 1] = pos_make<ElemPos>(second);
        assign(first, x);
        assign(second, x + 1);
        return;
      }
      auto cmp = [&](ElemPos u, ElemPos v) { return cmpD_from(pos_get(u), pos_get(v), d0); };
      std::sort(sap + x, sap + y, [&](ElemPos u, ElemPos v) { return cmp(u, v) < 0; });
      for (size_t u = x; u < y; ) {
        size_t v = u + 1;
        while (v < y && cmp(sap[u], sap[v]) == 0) ++v;
        if (v - u == 1) assign(pos_get(sap[u]), u);
        else defer_group(u, v);
        u = v;
      }
    };
    const size_t rn = b - a;
    struct KeyPos { uint64_t key; size_t pos; };
    KeyPos kp[64];
    for (size_t q = a; q < b; ++q) __builtin_prefetch(tp + pos_get(sap[q]) + H0, 0, 1);
    for (size_t i = 0; i < rn; ++i) {
      const size_t p = pos_get(sap[a + i]);
      kp[i] = {key2_at(p), p};
    }
    if (rn == 2) {
      if (kp[0].key == kp[1].key) return deep_group(a, b);
      if (kp[0].key > kp[1].key) std::swap(kp[0], kp[1]);
      sap[a] = pos_make<ElemPos>(kp[0].pos);
      sap[a + 1] = pos_make<ElemPos>(kp[1].pos);
      isap[kp[0].pos] = pos_make<ElemPos>(a);
      isap[kp[1].pos] = pos_make<ElemPos>(a + 1);
      return;
    }
    std::sort(kp, kp + rn, [](const KeyPos& u, const KeyPos& v) { return u.key < v.key; });
    for (size_t i = 0; i < rn; ++i) sap[a + i] = pos_make<ElemPos>(kp[i].pos);
    for (size_t x = a; x < b; ) {
      const uint64_t k = kp[x - a].key;
      size_t y = x + 1;
      while (y < b && kp[y - a].key == k) ++y;
      if (y - x == 1) isap[pos_get(sap[x])] = pos_make<ElemPos>(x);
      else deep_group(x, y);
      x = y;
    }
  };
  std::vector<BigVec<Unres>> unres_t(ntu), def_t(ntu);
  with_stealing(heavy_end, tasks.size() - heavy_end, 64, [&](int tid, auto&& steal) {
    BigVec<KV> buf, tmp;
    BigVec<Unres> &uq = unres_t[size_t(tid)], &dq = def_t[size_t(tid)];
    steal([&](size_t bi) {
      const size_t lo = size_t(tasks[bi].lo), len = size_t(tasks[bi].hi) - lo;
      if (len == 1) { isap[pos_get(sap[lo])] = pos_make<ElemPos>(lo); return; }
      sort_runs(lo, len, buf, tmp,
          [&](KV* in) {
            for (size_t i = 0; i < len; ++i) {
              if (i + 16 < len) __builtin_prefetch(tp + pos_get(sap[lo + i + 16]) + 1, 0, 0);
              const size_t p = pos_get(sap[lo + i]);
              const uint64_t k = key_next(p);
              in[i] = {uint32_t(k), uint32_t(k >> 32), static_cast<PosT>(p)};
            }
          }, kv_sort, &KV::key_of, &KV::pos_of,
          [&](size_t a, size_t b, bool) {
            if (b - a == 1 || b - a > 64) {
              set_rank(a, b);
              if (b - a > 64) uq.push_back(range_of(a, b));
              return;
            }
            resolve_short(a, b, dq);
          });
    });
  });
  BigVec<Unres> large = merge_parts(unres_t), small, deferred = merge_parts(def_t);

  using RkElem = std::conditional_t<is32, uint64_t, std::pair<uint64_t, PosT>>;
  auto rk_key = [](const RkElem& e) -> uint64_t { if constexpr (is32) return e >> 32; else return e.first; };
  auto rk_pos = [](const RkElem& e) -> size_t { if constexpr (is32) return size_t(uint32_t(e)); else return size_t(e.second); };
  auto rk_make = [](uint64_t rk, size_t p) -> RkElem { if constexpr (is32) return (rk << 32) | uint64_t(p); else return {rk, static_cast<PosT>(p)}; };
  auto rk_sort = [&](RkElem* a, RkElem* b, size_t n) { return radix11_sort<(is32 ? 32 : 40)>(a, b, n, rk_key); };
  for (size_t h = H0; !large.empty() || !small.empty() || !deferred.empty(); h *= 2) {
    if (!deferred.empty() && (h >= CMP_D || (large.empty() && small.empty()))) {
      h = std::max<size_t>(h, CMP_D);
      if (small.empty()) small.swap(deferred);
      else {
        const size_t doff = small.size();
        small.resize(doff + deferred.size());
        parallel_for(deferred.size(), nt, [&](size_t lo, size_t hi, int) {
          std::copy(deferred.data() + lo, deferred.data() + hi, small.data() + doff + lo);
        });
        release_vec(deferred);
      }
    }
    if (large.size() > 1) std::sort(large.begin(), large.end(), by_len_desc);
    std::vector<BigVec<Unres>> next_l(ntu), next_s(ntu), upd_t(ntu);
    const size_t n_large = large.size();
    auto rank_at = [&](size_t p) -> uint64_t { return (p + h < M) ? (uint64_t(pos_get(isap[p + h])) + 1ULL) : 0ULL; };
    with_stealing(n_large, small.size(), 512, [&](int tid, auto&& steal) {
      BigVec<RkElem> buf, tmp;
      BigVec<Unres> &nl = next_l[size_t(tid)], &ns = next_s[size_t(tid)], &up = upd_t[size_t(tid)];
      steal([&](size_t idx) {
        const Unres blk = idx < n_large ? large[idx] : small[idx - n_large];
        const size_t lo = size_t(blk.lo), len = size_t(blk.hi) - lo;
        if (len == 2) {
          const uint64_t r0 = rank_at(pos_get(sap[lo])), r1 = rank_at(pos_get(sap[lo + 1]));
          if (r0 == r1) ns.push_back(blk);
          else {
            if (r0 > r1) std::swap(sap[lo], sap[lo + 1]);
            up.push_back(range_of(lo, lo + 1));
          }
          return;
        }
        sort_runs(lo, len, buf, tmp,
            [&](RkElem* in) {
              for (size_t i = 0; i < len; ++i) {
                if (i + 16 < len) {
                  const size_t pn = pos_get(sap[lo + i + 16]) + h;
                  if (pn < M) __builtin_prefetch(isap + pn, 0, 0);
                }
                const size_t p = pos_get(sap[lo + i]);
                in[i] = rk_make(rank_at(p), p);
              }
            }, rk_sort, rk_key, rk_pos,
            [&](size_t a, size_t b, bool at_end) {
              const Unres sub = range_of(a, b);
              if (!at_end) up.push_back(sub);
              if (b - a > 64) nl.push_back(sub);
              else if (b - a > 1) ns.push_back(sub);
            });
      });
    });
    parallel_for(ntu, nt, [&](size_t lo, size_t hi, int) {
      for (size_t t = lo; t < hi; ++t) {
        const auto& u = upd_t[t];
        for (size_t i = 0; i < u.size(); ++i) {
          if (i + 8 < u.size()) __builtin_prefetch(isap + pos_get(sap[size_t(u[i + 8].lo)]), 1, 0);
          const size_t a = size_t(u[i].lo), b = size_t(u[i].hi);
          const ElemPos rk = pos_make<ElemPos>(b - 1);
          for (size_t k = a; k < b; ++k) {
            if (k + 16 < b) __builtin_prefetch(isap + pos_get(sap[k + 16]), 1, 0);
            isap[pos_get(sap[k])] = rk;
          }
        }
      }
    });
    large = merge_parts(next_l);
    small = merge_parts(next_s);
  }

  rank_of_last = pos_get(isap[M - 1]);
  idx_sa0 = pos_get(isap[0]);
  const uint32_t max_bwt = dec_map ? orig_max_bwt : alpha - 1u;
  auto bwt_sym = [&](size_t p) -> uint32_t { return p ? (dec_map ? uint32_t(dec_map[tp[p - 1]]) : uint32_t(tp[p - 1]) - 1u) : 0u; };
  auto match_from = [&](size_t i, size_t j, size_t k) -> size_t {
    if constexpr (sizeof(TokT) == 1) {
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
      while (i + k + 8 <= M && j + k + 8 <= M) {
        if (const uint64_t x = load_u64_unaligned(tp + i + k) ^ load_u64_unaligned(tp + j + k)) return k + size_t(__builtin_ctzll(x) >> 3);
        k += 8;
      }
#endif
    }
    while (tp[i + k] == tp[j + k] && tp[i + k] != 0) ++k;
    return k;
  };
  // A consumed narrow rank holds the BWT symbol and a flagged PLCP residue; wide stores plain PLCP.
  const uint32_t bits = __builtin_clz(std::max(1u, max_bwt)), limit = 1u << (bits - 1u);
  using Jump = std::pair<uint32_t, uint32_t>;
  std::vector<std::vector<Jump>> jumps(is32 ? ntu : 0);
  std::atomic<size_t> max_plcp{0}, n_ov_plcp{0};
  parallel_for(M, nt, [&](size_t lo, size_t hi, int tid) {
    size_t loc_max = 0, loc_ov = 0;
    for (size_t i = lo, k = 0; i < hi; ++i) {
      const size_t r = pos_get(isap[i]);
      if (r) {
        if (i + 32 < hi) if (const size_t rn = pos_get(isap[i + 32])) __builtin_prefetch(sap + rn - 1, 0, 0);
        if (i + 16 < hi) if (const size_t rn = pos_get(isap[i + 16])) __builtin_prefetch(tp + pos_get(sap[rn - 1]), 0, 0);
        k = match_from(i, pos_get(sap[r - 1]), k);
      } else k = 0;
      if constexpr (is32) {
        uint32_t code = uint32_t(k);
        if (__builtin_expect(k >= limit, 0)) {
          // i + PLCP[i] never decreases, so a new high part costs at most one event per 'limit' positions.
          auto& out = jumps[size_t(tid)];
          const uint32_t high = (uint32_t(i) + code) & ~(limit - 1u);
          if (out.empty() || out.back().second != high) out.emplace_back(uint32_t(i), high);
          code = limit | (code & (limit - 1u));
        }
        isap[i] = (bwt_sym(i) << bits) | code;
      } else {
        isap[i] = pos_make<ElemPos>(k);
        loc_ov += (k >= 65535u);
      }
      loc_max = std::max(loc_max, k);
      if (k) --k;
    }
    size_t cur = max_plcp.load(std::memory_order_relaxed);
    while (loc_max > cur && !max_plcp.compare_exchange_weak(cur, loc_max, std::memory_order_relaxed)) {}
    if (loc_ov) n_ov_plcp.fetch_add(loc_ov, std::memory_order_relaxed);
  });

  const size_t max_lcp_val = max_plcp.load(std::memory_order_relaxed);
  const bool fits32 = max_lcp_val <= uint64_t(UINT32_MAX);
  if constexpr (is32) {
    release_vec(T);
    const auto all = merge_parts(jumps);
    bwt.allocate(M, max_bwt, nt, unused_sep_code);
    auto fill_lcp_bwt = [&](auto* lcp_dst) {
      using LcpT = std::remove_pointer_t<decltype(lcp_dst)>;
      bwt.fill_by_word(nt, [&](size_t i) -> uint32_t {
        if (i + 24 < M) __builtin_prefetch(isap + sap[i + 24], 0, 0);
        const uint32_t pos = sap[i], v = isap[pos];
        uint32_t k = v & (limit - 1u);
        if (__builtin_expect(v & limit, 0)) {
          const uint32_t hi_part = (std::upper_bound(all.begin(), all.end(), Jump{pos, UINT32_MAX}) - 1)->second;
          k = (hi_part | ((pos + k) & (limit - 1u))) - pos;
        }
        lcp_dst[i] = static_cast<LcpT>(k);
        return v >> bits;
      });
    };
    if (max_lcp_val <= UINT16_MAX) {
      BigVec<uint16_t> lcp16(M);
      fill_lcp_bwt(lcp16.data());
      lcp32.swap(isa);
      parallel_for(M, nt, [&](size_t lo, size_t hi, int) { std::copy(lcp16.data() + lo, lcp16.data() + hi, lcp32.data() + lo); });
    } else {
      lcp32.resize(M);
      fill_lcp_bwt(lcp32.data());
    }
    return;
  }

  // Wide path (narrow returned above): per PLCP layout (1: chunked u16 + ov, 2: chunked u32, 0: raw ElemPos),
  // compact PLCP blocks in place, materialize BWT (freeing T), then scatter LCP in SA order.
  constexpr size_t kPlcpShift = 20, kPlcpBlk = size_t(1) << kPlcpShift, kPlcpMask = kPlcpBlk - 1;
  constexpr size_t kBlkBytes = kPlcpBlk * sizeof(ElemPos);
  uint8_t* raw_plcp = reinterpret_cast<uint8_t*>(isap);
  const bool blockable = M >= kPlcpBlk && M * sizeof(ElemPos) >= BigAlloc<ElemPos>::kThreshold;
  const int plcp_mode = !blockable ? 0 : (n_ov_plcp.load(std::memory_order_relaxed) <= M / 32) ? 1 : (fits32 ? 2 : 0);
  BigVec<PosT> ov_pos, ov_val;
  dispatch_tags(plcp_mode, [&](auto pm_tag) {
    constexpr int PM = decltype(pm_tag)::value;
    auto blk_ptr = [&](auto ct_tag, size_t p) -> const decltype(ct_tag)* {
      return reinterpret_cast<const decltype(ct_tag)*>(raw_plcp + (p >> kPlcpShift) * kBlkBytes) + (p & kPlcpMask);
    };
    auto ptr_at = [&](size_t p) {
      if constexpr (PM == 1) return blk_ptr(uint16_t{}, p);
      else if constexpr (PM == 2) return blk_ptr(uint32_t{}, p);
      else return isap + p;
    };
    if constexpr (PM) {
      using CT = std::conditional_t<PM == 1, uint16_t, uint32_t>;
      const size_t n_pblk = (M + kPlcpMask) >> kPlcpShift;
      std::vector<std::vector<std::pair<PosT, PosT>>> blk_ov(PM == 1 ? n_pblk : 0);
      parallel_for(n_pblk, nt, [&](size_t blo, size_t bhi, int) {
        for (size_t b = blo; b < bhi; ++b) {
          const size_t lo = b << kPlcpShift, len = std::min(M, lo + kPlcpBlk) - lo;
          CT* dst = reinterpret_cast<CT*>(raw_plcp + b * kBlkBytes);
          for (size_t j = 0; j < len; ++j) {
            const size_t v = pos_get(isap[lo + j]);
            if constexpr (PM == 1) {
              if (v >= 65535u) { dst[j] = 65535u; blk_ov[b].emplace_back(static_cast<PosT>(lo + j), static_cast<PosT>(v)); continue; }
            }
            dst[j] = static_cast<CT>(v);
          }
          madvise_dontneed_bytes(raw_plcp, b * kBlkBytes + len * sizeof(CT), b * kBlkBytes + len * sizeof(ElemPos));
        }
      });
      const auto all_ov = merge_parts(blk_ov);
      ov_pos.resize(all_ov.size());
      ov_val.resize(all_ov.size());
      for (size_t i = 0; i < all_ov.size(); ++i) { ov_pos[i] = all_ov[i].first; ov_val[i] = all_ov[i].second; }
    }

    bwt.allocate(M, max_bwt, nt, unused_sep_code);
    bwt.fill_by_word(nt, [&](size_t i) -> uint32_t {
      if (i + 16 < M) if (const size_t sn = pos_get(sap[i + 16])) __builtin_prefetch(tp + sn - 1, 0, 0);
      return bwt_sym(pos_get(sap[i]));
    });
    release_vec(T);

    auto read_plcp = [&](size_t p) -> size_t {
      const size_t v = pos_get(*ptr_at(p));
      if constexpr (PM == 1) if (__builtin_expect(v == 65535u, 0)) return pos_get(ov_val[bsearch_le(ov_pos.data(), ov_pos.size(), static_cast<PosT>(p))]);
      return v;
    };
    auto scatter = [&](auto& lcp_dst) {
      using LcpT = typename std::decay_t<decltype(lcp_dst)>::value_type;
      lcp_dst.resize(M);
      LcpT* lcpp = lcp_dst.data();
      parallel_for(M, nt, [&](size_t lo, size_t hi, int) {
        for (size_t r = lo; r < hi; ++r) {
          if (r + 16 < hi) __builtin_prefetch(ptr_at(pos_get(sap[r + 16])), 0, 0);
          lcpp[r] = static_cast<LcpT>(read_plcp(pos_get(sap[r])));
        }
      });
    };
    if (fits32) scatter(lcp32); else scatter(lcp64);
  }, TagList<int, 1, 2, 0>{});
}

struct ChunkRange { size_t lo, hi; int32_t giant_id; };
struct GiantBucket { size_t lo, hi, c_first, c_last, node_id; };

static inline std::vector<size_t> order_chunks_desc(const std::vector<ChunkRange>& ch) {
  std::vector<size_t> ord(ch.size());
  std::iota(ord.begin(), ord.end(), 0);
  std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return (ch[a].hi - ch[a].lo) > (ch[b].hi - ch[b].lo); });
  return ord;
}
// Steals chunk indices from |ord| (largest first) and invokes fn(chunk, tid, state) with thread-local state.
template <typename MakeState, typename Fn> static inline void steal_ordered_tls(const std::vector<size_t>& ord, int n_threads, MakeState&& mk, Fn&& fn) {
  steal_chunks_tls(ord.size(), 1, n_threads, std::forward<MakeState>(mk), [&](size_t ci, int tid, auto&& st) { fn(ord[ci], tid, st); });
}

template <typename PosT, typename LcpT>
void plan_suffix_chunks(size_t M, const BigVec<PosT>& b_off, const LcpT* lcpp, uint32_t vocab_size, int n_threads,
                        std::vector<ChunkRange>& st_chunks, std::vector<GiantBucket>& giant_buckets) {
  const size_t st_nt = size_t(worker_count(M, n_threads));
  st_chunks.clear();
  giant_buckets.clear();
  const size_t max_c_mem = std::max<size_t>(st_nt * 2, (64ULL << 20) / std::max<size_t>(1, (size_t(vocab_size) + 1) * sizeof(PosT)));
  // Smaller per-chunk node/edge ranges keep chunk-local link/edge-head state cache-resident in tree passes.
  const size_t want_chunks = std::max<size_t>(st_nt * 15, (M + (16ULL << 20) - 1) / (16ULL << 20));
  const size_t target = std::max<size_t>(65536, M / std::max<size_t>(1, std::min(max_c_mem, want_chunks)));
  const size_t giant_thresh = std::max<size_t>(262144, target * 2);
  size_t cur_lo = 0;
  auto push_to = [&](size_t hi) {
    if (hi > cur_lo) { st_chunks.push_back({cur_lo, hi, -1}); cur_lo = hi; }
  };
  for (size_t b = 1; b < b_off.size(); ++b) {
    const size_t b_lo = size_t(b_off[b - 1]), b_hi = size_t(b_off[b]);
    if (b_hi - b_lo > giant_thresh) {
      push_to(b_lo);
      const int32_t gid = static_cast<int32_t>(giant_buckets.size());
      const size_t cf = st_chunks.size();
      size_t sub_lo = b_lo;
      for (size_t i = b_lo + 1; i < b_hi; ++i) {
        if (size_t(lcpp[i]) == 1 && i - sub_lo >= target) { st_chunks.push_back({sub_lo, i, gid}); sub_lo = i; }
      }
      if (st_chunks.size() > cf) {
        st_chunks.push_back({sub_lo, b_hi, gid});
        giant_buckets.push_back({b_lo, b_hi, cf, st_chunks.size() - 1, 0});
        cur_lo = b_hi;
        continue;
      }
    }
    if (b_hi > cur_lo && (b_hi - cur_lo >= target || b + 1 == b_off.size())) push_to(b_hi);
  }
  push_to(M);
}

struct SuffixFrame { size_t id, l, d; uint32_t deg; bool has_eos; };

template <bool CountOnly, typename PosT, typename LcpT, uint64_t MaxStates,
          typename StateT = PosT, typename LenT = uint16_t, typename OccT = uint16_t, typename CstarT = uint16_t>
std::conditional_t<CountOnly, size_t, bool> scan_suffix_states(
    const LcpT* lcp_ro, const BigVec<SaElemT<PosT>>* sa_ptr, BigVec<StateT>* lcp_as_lp,
    const std::vector<ChunkRange>& st_chunks, std::vector<GiantBucket>& giant_buckets, int n_threads,
    std::vector<size_t>& chunk_base, BigVec<StateT>* st_link = nullptr,
    CompactArr<LenT, StateT, PosT>* st_len = nullptr, CompactArr<OccT, StateT, PosT>* st_occ = nullptr,
    CompactArr<CstarT, StateT, uint32_t>* st_cstar = nullptr, P2BitSet* has_p2 = nullptr) {
  static_assert(CountOnly || std::is_same_v<LcpT, StateT>);
  // below counts retained levels on the deepest closed path under this frame (count pass).
  struct CountFrame { LcpT d, below; };
  using StkElem = std::conditional_t<CountOnly, CountFrame, SuffixFrame>;
  const size_t n_chunks = st_chunks.size();
  const auto chunk_order = order_chunks_desc(st_chunks);
  std::atomic<int> ov{0};
  std::vector<size_t> chunk_cnt, chunk_md;
  std::vector<std::vector<std::pair<StateT, PosT>>> ov_len, ov_occ;
  std::vector<std::vector<std::pair<StateT, uint32_t>>> ov_cs;
  std::vector<uint32_t> root_deg;
  std::vector<uint8_t> root_eos;
  const LcpT* lcps = lcp_ro;
  size_t M = 0;
  const SaElemT<PosT>* sap = nullptr;
  StateT *lpp = nullptr, *lkp = nullptr;
  LenT* lenp = nullptr;
  OccT* occp = nullptr;
  CstarT* csp = nullptr;
  if constexpr (CountOnly) { chunk_cnt.assign(n_chunks, 0); chunk_md.assign(n_chunks, 1); }
  else {
    const size_t S_rep = chunk_base[n_chunks];
    st_link->resize(S_rep); st_len->resize(S_rep); st_occ->resize(S_rep); st_cstar->resize(S_rep);
    M = sa_ptr->size();
    sap = sa_ptr->data();
    if (has_p2) has_p2->allocate(M);
    ov_len.resize(n_chunks); ov_occ.resize(n_chunks); ov_cs.resize(n_chunks);
    root_deg.assign(n_chunks, 0); root_eos.assign(n_chunks, 0);
    lpp = lcp_as_lp->data(); lcps = lpp; lkp = st_link->data();
    lenp = st_len->lo.data(); occp = st_occ->lo.data(); csp = st_cstar->lo.data();
  }

  steal_ordered_tls(chunk_order, n_threads,
      [](int) { std::vector<StkElem> stk; stk.reserve(4096); return stk; },
      [&](size_t c, int, std::vector<StkElem>& stk) {
        if (ov.load(std::memory_order_relaxed)) return;
        const size_t lo = st_chunks[c].lo, hi = st_chunks[c].hi;
        const int32_t gid = st_chunks[c].giant_id;
        const size_t root_d = (gid >= 0) ? 1 : 0;
        [[maybe_unused]] const StateT parent_root = (!CountOnly && gid >= 0) ? static_cast<StateT>(giant_buckets[size_t(gid)].node_id) : StateT(0);
        [[maybe_unused]] size_t cur_nid = CountOnly ? 0 : chunk_base[c], cnt = 0, md = 1 + root_d;
        stk.clear();
        if constexpr (CountOnly) stk.push_back({static_cast<LcpT>(root_d), 0});
        else stk.push_back({size_t(parent_root), lo, root_d, 0, false});
        auto top_d = [&]() -> size_t { return size_t(stk.back().d); };
        auto close_top = [&]([[maybe_unused]] size_t r_excl, size_t next_d, size_t& last_popped, [[maybe_unused]] size_t& lb) {
          const StkElem top = stk.back();
          stk.pop_back();
          last_popped = 0;
          if constexpr (CountOnly) {
            // A descending LCP inserts a parent above an already closed subtree.
            const LcpT height = top.below + 1;
            if (top_d() < next_d) last_popped = size_t(height);
            else stk.back().below = std::max(stk.back().below, height);
          } else {
            const size_t nid = top.id;
            const uint64_t occ_val = r_excl - top.l;
            if (sizeof(PosT) == 4 && occ_val >= kNarrowOccLimit) ov.store(1, std::memory_order_relaxed);
            occp[nid] = CompactArr<OccT, StateT, PosT>::pack(nid, occ_val, ov_occ[c]);
            csp[nid] = CompactArr<CstarT, StateT, uint32_t>::pack(nid, top.deg - (top.has_eos ? 1U : 0U), ov_cs[c]);
            if (top_d() >= next_d) { lkp[nid] = static_cast<StateT>(stk.back().id); ++stk.back().deg; }
            else { last_popped = nid; lb = top.l; }
          }
        };
        size_t lc = root_d;
        bool pending = false;
        for (size_t i = lo; i < hi; ++i) {
          const size_t nxt_lc = (i + 1 < hi) ? size_t(lcps[i + 1]) : root_d;
          if constexpr (!CountOnly) lpp[i] = parent_root;
          size_t lb = (i == lo) ? lo : (i - 1), last_popped = 0;
          const bool use_pending = std::exchange(pending, false);
          if (use_pending) lb = i - 2;
          else while (top_d() > lc) close_top(i, lc, last_popped, lb);
          if (i > lo && top_d() < lc) {
            // A falling pair joins the current frame directly, or defers (pending) until LCP drops below nxt_lc.
            if (!last_popped && !use_pending && nxt_lc < lc) {
              const bool defer = top_d() < nxt_lc;
              if constexpr (!CountOnly) {
                if (has_p2) { has_p2->set_mt(M - 1 - pos_get(sap[i - 1])); has_p2->set_mt(M - 1 - pos_get(sap[i])); }
                if (!defer) { lpp[i - 1] = lpp[i] = static_cast<StateT>(stk.back().id); ++stk.back().deg; }
              }
              pending = defer;
              lc = nxt_lc;
              continue;
            }
            if constexpr (CountOnly) {
              if (cnt + 1 >= MaxStates || (sizeof(PosT) == 4 && uint64_t(lc) > kNarrowLengthMax)) { ov.store(1, std::memory_order_relaxed); break; }
              ++cnt;
              stk.push_back({static_cast<LcpT>(lc), static_cast<LcpT>(last_popped)});
              md = std::max(md, stk.size() + root_d + last_popped);
            } else {
              const StateT nid = static_cast<StateT>(cur_nid++);
              lkp[nid] = StateT(0);
              lenp[nid] = CompactArr<LenT, StateT, PosT>::pack(nid, lc, ov_len[c]);
              occp[nid] = OccT(0);
              csp[nid] = CstarT(0);
              bool eos0 = false;
              if (last_popped) lkp[last_popped] = nid;
              else if (use_pending) lpp[i - 2] = lpp[i - 1] = nid;
              else { lpp[i - 1] = nid; eos0 = (M - pos_get(sap[i - 1]) == lc); }
              stk.push_back({nid, lb, lc, 1, eos0});
            }
          }
          if constexpr (!CountOnly) {
            if (auto& top = stk.back(); nxt_lc <= top.d) {
              lpp[i] = static_cast<StateT>(top.id);
              ++top.deg;
              top.has_eos = top.has_eos || (M - pos_get(sap[i]) == top.d);
            }
          }
          lc = nxt_lc;
        }
        if constexpr (CountOnly) { chunk_cnt[c] = cnt; chunk_md[c] = md; }
        else {
          size_t lp = 0, lb = 0;
          while (stk.size() > 1) close_top(hi, root_d, lp, lb);
          root_deg[c] = stk[0].deg;
          root_eos[c] = stk[0].has_eos ? 1u : 0u;
        }
      });

  if constexpr (CountOnly) {
    size_t next_id = 1, max_depth = 1;
    for (auto& gb : giant_buckets) gb.node_id = next_id++;
    chunk_base.assign(n_chunks + 1, next_id);
    for (size_t c = 0; c < n_chunks; ++c) {
      chunk_base[c + 1] = chunk_base[c] + chunk_cnt[c];
      max_depth = std::max(max_depth, chunk_md[c]);
    }
    return (ov.load(std::memory_order_relaxed) || chunk_base[n_chunks] >= MaxStates) ? SIZE_MAX : max_depth;
  } else {
    if (ov.load(std::memory_order_relaxed)) return false;
    lkp[0] = 0;
    for (const auto& gb : giant_buckets) lkp[gb.node_id] = 0;
    auto finish_ov = [&](auto& arr, auto& ov_chunks, uint64_t root_v, auto&& giant_v) {
      using OvVec = typename std::decay_t<decltype(ov_chunks)>::value_type;
      OvVec all_ov;
      arr.set_direct(0, root_v, all_ov);
      for (const auto& gb : giant_buckets) arr.set_direct(gb.node_id, giant_v(gb), all_ov);
      for (auto& part : ov_chunks) { all_ov.insert(all_ov.end(), part.begin(), part.end()); release_vec(part); }
      arr.build_ov(all_ov);
    };
    finish_ov(*st_len, ov_len, 0, [](const GiantBucket&) -> uint64_t { return 1; });
    finish_ov(*st_occ, ov_occ, M, [](const GiantBucket& gb) -> uint64_t { return gb.hi - gb.lo; });
    finish_ov(*st_cstar, ov_cs, 0, [&](const GiantBucket& gb) -> uint64_t {
      uint32_t deg = 0;
      bool eos = false;
      for (size_t c = gb.c_first; c <= gb.c_last; ++c) { deg += root_deg[c]; eos = eos || (root_eos[c] != 0u); }
      return deg - (eos ? 1u : 0u);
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
                      CompactArr<OccT, StateT, PosT>& st_occ, CompactArr<CstarT, StateT, uint32_t>& st_cstar, P2BitSet* has_p2) {
  return scan_suffix_states<false, PosT, StateT, 0ULL, StateT, LenT, OccT, CstarT>(
      nullptr, &sa, &lcp_as_lp, st_chunks, giant_buckets, n_threads, chunk_base, &st_link, &st_len, &st_occ, &st_cstar, has_p2);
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
  StateT *szp = sz.data(), *hvp = heavy.data();
  for (size_t i = 1; i < S; ++i) {
    for (size_t v = i, p = 0; v != 0 && deg[v] == 0; --deg[p], v = p) {
      p = size_t(lk[v]);
      deg[v] = kDone;
      const StateT sv = szp[v];
      szp[p] += sv;
      const size_t hp = size_t(hvp[p]);
      if (!hp || sv > szp[hp]) hvp[p] = static_cast<StateT>(v);
    }
  }
  release_vec(sz);
  auto set_chain = [&](size_t v, StateT top) { for (size_t c = v; c; c = size_t(hvp[c])) deg[c] = top; };
  deg[0] = 0;
  set_chain(size_t(hvp[0]), 0);
  for (size_t v = 1; v < S; ++v) if (size_t(hvp[size_t(lk[v])]) != v) set_chain(v, static_cast<StateT>(v));
}

template <typename T> struct BucketBuf {
  std::vector<T> off, tmp;
  BigVec<T> pos;
  void release() { release_vec(off); release_vec(tmp); release_vec(pos); }
};

template <typename IdxT, typename StateT, typename LenT, typename OccT>
bool build_weiner_links(BigVec<SaElemT<IdxT>>& sa, const BigVec<IdxT>& b_off, size_t rank_of_last, CompactSeq& bwt, size_t idx_sa0,
                        const std::vector<ChunkRange>& st_chunks, const std::vector<size_t>& chunk_base, const std::vector<GiantBucket>& giant_buckets,
                        const BigVec<StateT>& st_link, const CompactArr<LenT, StateT, IdxT>& st_len, const CompactArr<OccT, StateT, IdxT>& st_occ, BigVec<StateT>& leaf_parent,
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
  // LF rank of the k-th BWT symbol w after lf_base, stepping over the terminal sentinel row for SEP.
  auto lf_step = [&](uint32_t w, size_t lf_base, size_t k) -> size_t {
    const size_t b = lf_base + k;
    return (w == SEP && b >= rank_of_last) ? b + 1 : b;
  };
  auto stop_root_of = [&](int32_t gid) -> size_t { return gid >= 0 ? giant_buckets[size_t(gid)].node_id : 0; };
  size_t leaf_base = 0;  // S_rep + all walk/root pair slots (fixed before the first walk)
  auto leaf_dst_of = [&](IdxT left) -> IdxT { return static_cast<IdxT>(leaf_base + size_t(left)); };
  auto set_pair = [&](size_t slot, Pair2<IdxT> pr) -> IdxT { pair2.set(slot, pr); return static_cast<IdxT>(S_rep + slot); };
  auto par_chunk_nodes = [&](auto&& fn) {
    parallel_for(n_chunks, n_threads, [&](size_t clo, size_t chi, int) {
      for (size_t c = clo; c < chi; ++c) fn(c, chunk_base[c], chunk_base[c + 1]);
    });
  };
  const auto chunk_order = order_chunks_desc(st_chunks);
  const std::vector<uint32_t> kNoP2{};

  std::vector<std::pair<uint32_t, IdxT>> root_leaf;
  std::vector<std::pair<uint32_t, Pair2<IdxT>>> root_p2;
  root_trans.assign(NV, 0);
  for (uint32_t w = 0; w <= vocab_size; ++w) {
    const size_t lo = size_t(b_off[w + 1]), cnt = size_t(b_off[w + 2]) - lo;
    if (cnt == 1) root_leaf.emplace_back(w, rev_pos(lo));
    else if (cnt == 2) root_p2.emplace_back(w, ordered_pair(rev_pos(lo), rev_pos(lo + 1)));
    else if (cnt) {
      size_t u = size_t(lp_p[lo]);
      while (lk_p[u]) u = size_t(lk_p[u]);
      root_trans[w] = static_cast<IdxT>(u);
    }
  }

  // base_lf[c * NV + w]: occurrences of BWT symbol w across chunks [0, c) (built only when chunked).
  BigVec<IdxT> base_lf;
  if (n_chunks > 1) {
    base_lf.assign((n_chunks + 1) * NV, IdxT(0));
    IdxT* lf = base_lf.data();
    steal_chunks(n_chunks, 1, n_threads, [&](size_t c, int) {
      bwt.for_each_skip(st_chunks[c].lo, st_chunks[c].hi, idx_sa0, [&](size_t, uint32_t w) { ++lf[(c + 1) * NV + w]; });
    });
    parallel_for(NV, worker_count((NV + 255) / 256, n_threads), [&](size_t wlo, size_t whi, int) {
      for (size_t c = 1; c <= n_chunks; ++c)
        for (size_t w = wlo; w < whi; ++w) lf[c * NV + w] = static_cast<IdxT>(size_t(lf[c * NV + w]) + size_t(lf[(c - 1) * NV + w]));
    });
  }

  struct GiantEdgeInfo { uint32_t w; uint8_t kind; IdxT a, b; };  // kind: 1 leaf, 2 shared pair, 3 LCA of endpoint rows
  std::vector<std::vector<GiantEdgeInfo>> giant_edges(giant_buckets.size());
  std::vector<std::vector<uint32_t>> giant_p2_w(giant_buckets.size());
  for (size_t g = 0; g < giant_buckets.size(); ++g) {
    const auto& gb = giant_buckets[g];
    const IdxT *b0 = base_lf.data() + gb.c_first * NV, *b1 = base_lf.data() + (gb.c_last + 1) * NV;
    auto& ge = giant_edges[g];
    for (uint32_t w = 0; w <= vocab_size; ++w) {
      const size_t cnt = size_t(b1[w]) - size_t(b0[w]);
      if (!cnt) continue;
      const size_t lf_base = size_t(b_off[w + 1]) + size_t(b0[w]);
      const size_t f0 = lf_step(w, lf_base, 0), f1 = lf_step(w, lf_base, cnt - 1);
      if (cnt == 1) ge.push_back({w, 1, rev_pos(f0), IdxT(0)});
      else if (cnt == 2) {
        const auto pr = ordered_pair(rev_pos(f0), rev_pos(f1));
        ge.push_back({w, 2, pr.p0, pr.p1});
        giant_p2_w[g].push_back(w);
      } else ge.push_back({w, 3, static_cast<IdxT>(f0), static_cast<IdxT>(f1)});
    }
  }

  BigVec<StateT> hld_top;
  if (max_depth > 512) build_hld<StateT>(st_link, hld_top);
  const StateT* top_p = hld_top.data();
  auto with_lca = [&](auto&& fn) {
    if (max_depth <= 512) fn([&](size_t u, size_t v) -> size_t {
      while (u != v) { if (ln_of(u) > ln_of(v)) u = size_t(lk_p[u]); else v = size_t(lk_p[v]); }
      return u;
    });
    else fn([&](size_t u, size_t v) -> size_t {
      while (top_p[u] != top_p[v]) {
        if (ln_of(size_t(top_p[u])) < ln_of(size_t(top_p[v]))) std::swap(u, v);
        u = size_t(lk_p[size_t(top_p[u])]);
      }
      return ln_of(u) < ln_of(v) ? u : v;
    });
  };

  struct VFrame { size_t node, first_k; };
  struct WalkScratch {
    BucketBuf<uint32_t> b32;
    BucketBuf<IdxT> b64;
    std::vector<uint32_t> active_w;
    std::vector<VFrame> vstk;
    WalkScratch() { vstk.reserve(4096); }
  };
  std::vector<size_t> giant_p2_base(giant_buckets.size(), 0);
  // Virtual-frame walk over one chunk's per-symbol leaf buckets (covers cnt == 1 and 2 uniformly).
  // Bucket layout (PackedRep positions, relative u32 SA indices, or full SA indices) binds per chunk.
  auto walk_chunk = [&](auto&& lca, size_t c, size_t& cur_p2, WalkScratch& ws, auto&& emit) {
    const size_t lo = st_chunks[c].lo, hi = st_chunks[c].hi;
    const int32_t gid = st_chunks[c].giant_id;
    const size_t stop_root = stop_root_of(gid);
    const IdxT* base_c = (n_chunks > 1) ? (base_lf.data() + c * NV) : nullptr;
    auto fill_buckets = [&](auto& bb, auto&& make_pos) {
      using OffT = typename std::decay_t<decltype(bb.off)>::value_type;
      bb.off.resize(NV + 1);
      if (!base_c) {
        bb.tmp.assign(NV, OffT(0));
        bwt.for_each_skip(lo, hi, idx_sa0, [&](size_t, uint32_t w) { ++bb.tmp[w]; });
      }
      const IdxT* b1 = base_c ? base_c + NV : nullptr;
      size_t acc = 0;
      for (size_t w = 0; w < NV; ++w) {
        bb.off[w] = static_cast<OffT>(acc);
        if (const size_t cnt = base_c ? (size_t(b1[w]) - size_t(base_c[w])) : size_t(bb.tmp[w])) { ws.active_w.push_back(uint32_t(w)); acc += cnt; }
      }
      bb.off[NV] = static_cast<OffT>(acc);
      bb.pos.resize(acc);
      if (acc) {
        bb.tmp.resize(NV);
        std::memcpy(bb.tmp.data(), bb.off.data(), NV * sizeof(OffT));
        OffT* cp = bb.tmp.data();
        auto* bp = bb.pos.data();
        bwt.for_each_skip(lo, hi, idx_sa0, [&](size_t i, uint32_t w) { bp[size_t(cp[w]++)] = make_pos(i); });
      }
    };
    // loc(b, k) yields a cached corpus position when IsRep, else an SA index.
    const auto walk = [&](auto is_rep, const auto& bb, auto&& loc) {
      constexpr bool IsRep = decltype(is_rep)::value;
      auto parent_at = [&](size_t b, size_t k) -> size_t {
        if constexpr (IsRep) return size_t(scatter_rep->at(loc(b, k)));
        return size_t(lp_p[loc(b, k)]);
      };
      auto left_pos = [&](size_t b, size_t k) -> IdxT { return (IsRep ? IdxT(loc(b, k)) : IdxT(rev_pos(loc(b, k)))) + 1; };
      auto prefetch_at = [&](size_t b, size_t k) {
        if constexpr (IsRep) scatter_rep->prefetch_w(loc(b, k));
        else __builtin_prefetch(lp_p + loc(b, k), 0, 1);
      };
      // Giant-bucket pair slots are shared by every chunk holding the same pair (such symbols have cnt <= 2 here).
      const auto& gp2 = (gid >= 0) ? giant_p2_w[size_t(gid)] : kNoP2;
      size_t gp2_cur = 0;
      bwt.release_range(lo, hi);
      for (uint32_t w : ws.active_w) {
        const size_t beg = size_t(bb.off[w]), cnt = size_t(bb.off[w + 1]) - beg;
        auto flush = [&](size_t top_node, size_t fk, size_t lk_k, size_t stop_anc) {
          if (top_node == stop_anc) return;
          IdxT dst;
          if (lk_k == fk + 1) {
            while (gp2_cur < gp2.size() && gp2[gp2_cur] < w) ++gp2_cur;
            if (gp2_cur < gp2.size() && gp2[gp2_cur] == w) dst = static_cast<IdxT>(S_rep + giant_p2_base[size_t(gid)] + gp2_cur);
            else dst = set_pair(cur_p2++, ordered_pair(left_pos(beg, fk), left_pos(beg, lk_k)));
          } else if (fk == lk_k) dst = leaf_dst_of(left_pos(beg, fk));
          else {
            const size_t lf_base = size_t(b_off[w + 1]) + (base_c ? size_t(base_c[w]) : 0);
            // LF prepends one symbol, advancing the original corpus position by one.
            auto lf_parent = [&](size_t k) -> size_t {
              if constexpr (IsRep) return size_t(scatter_rep->at(left_pos(beg, k)));
              return size_t(lp_p[lf_step(w, lf_base, k)]);
            };
            dst = static_cast<IdxT>(lca(lf_parent(fk), lf_parent(lk_k)));
          }
          for (size_t x = top_node; x != stop_anc; x = size_t(lk_p[x])) emit(x, w, dst);
        };
        auto pop_top = [&](size_t lk_k, size_t stop_anc) {
          const VFrame top = ws.vstk.back();
          ws.vstk.pop_back();
          flush(top.node, top.first_k, lk_k, stop_anc);
          return top.first_k;
        };
        // Every node in the chunk descends from stop_root, so lca(stop_root, u) == stop_root.
        ws.vstk.clear();
        ws.vstk.push_back({stop_root, 0});
        if (cnt > 12) prefetch_at(beg, 12);
        if (const size_t u0 = parent_at(beg, 0); u0 != stop_root) ws.vstk.push_back({u0, 0});
        for (size_t k = 1; k < cnt; ++k) {
          if (k + 12 < cnt) prefetch_at(beg, k + 12);
          const size_t u = parent_at(beg, k);
          if (u == ws.vstk.back().node) continue;
          const size_t anc = lca(ws.vstk.back().node, u);
          size_t last_fk = k;
          while (ln_of(ws.vstk.back().node) > ln_of(anc)) {
            const size_t below = ws.vstk[ws.vstk.size() - 2].node;
            last_fk = pop_top(k - 1, ln_of(below) >= ln_of(anc) ? below : anc);
          }
          if (ws.vstk.back().node != anc) ws.vstk.push_back({anc, last_fk});
          if (ws.vstk.back().node != u) ws.vstk.push_back({u, k});
        }
        while (ws.vstk.size() > 1) pop_top(cnt - 1, ws.vstk[ws.vstk.size() - 2].node);
      }
    };
    auto fill_and_walk = [&](auto is_rep, auto& bb, auto&& make_pos, auto&& decode) {
      fill_buckets(bb, make_pos);
      if constexpr (decltype(is_rep)::value) madvise_dontneed_inner(sa, lo, hi);
      walk(is_rep, bb, [&](size_t b, size_t k) { return decode(size_t(bb.pos[b + k])); });
    };
    ws.active_w.clear();
    const bool wide = (sizeof(IdxT) == 8) && !scatter_rep && (hi - lo > size_t(UINT32_MAX));
    if (__builtin_expect(!wide, 1)) {
      if constexpr (sizeof(IdxT) == 8) ws.b64.release();
      const size_t base = (!scatter_rep && sizeof(IdxT) == 8) ? lo : 0;
      auto id = [](size_t x) { return x; };
      // The 2 GiB PackedRep budget bounds every cached corpus position to 32 bits.
      if (scatter_rep) fill_and_walk(std::true_type{}, ws.b32, [&](size_t i) { return uint32_t(rev_pos(i)); }, id);
      else fill_and_walk(std::false_type{}, ws.b32, [base](size_t i) { return uint32_t(i - base); }, [base](size_t x) { return base + x; });
    } else {
      ws.b32.release();
      fill_and_walk(std::false_type{}, ws.b64, [](size_t i) { return static_cast<IdxT>(i); }, [](size_t x) { return x; });
    }
  };

  using EhdT = EdgeHeadT<IdxT>;
  constexpr bool kIsFlat24 = (sizeof(IdxT) == 4);
  constexpr uint64_t kFlagBit = kInlineBit<IdxT>, kValMask = kFlagBit - 1;
  edge_head.resize(S_rep + 1);
  EhdT* ehd = edge_head.data();
  ehd[0] = pos_make<EhdT>(0);
  std::vector<size_t> chunk_E(n_chunks, 0), chunk_inl(n_chunks, 0), chunk_p2(n_chunks + 1, 0);
  struct Seen { IdxT end, depth_rise; };
  struct CountScratch { std::vector<Seen> seen; BigVec<IdxT> first; };
  steal_ordered_tls(chunk_order, n_threads, [](int) { return CountScratch{}; }, [&](size_t c, int, CountScratch& ws) {
    const size_t nlo = chunk_base[c], nhi = chunk_base[c + 1];
    if (nlo == nhi) return;
    const auto& ch = st_chunks[c];
    const int32_t gid = ch.giant_id;
    const size_t root = stop_root_of(gid);
    std::memset(ehd + nlo, 0, (nhi - nlo) * sizeof(EhdT));
    ws.seen.assign(NV, Seen{});
    ws.first.resize(nhi - nlo);
    size_t cnt_e = 0, cnt_p2 = 0;
    bwt.for_each_skip(ch.lo, ch.hi, idx_sa0, [&](size_t i, uint32_t w) {
      auto& prev = ws.seen[w];
      size_t u = size_t(lp_p[i]);
      // An interval acquires w exactly once. The first ancestor containing its
      // previous occurrence is their LCA; skipping SA=0 cannot change that test.
      while (u != root) {
        const uint64_t raw = pos_get(ehd[u]);
        if (!raw) ws.first[u - nlo] = static_cast<IdxT>(i);
        else if (ws.first[u - nlo] < prev.end) break;
        ehd[u] = pos_make<EhdT>((raw + 1) | (w == SEP ? kFlagBit : 0));
        ++cnt_e;
        u = size_t(lk_p[u]);
      }
      // A pair is a strict local maximum in adjacent LCA depths. Charge
      // each rise immediately and undo it unless followed by a decrease.
      const size_t depth = u == root ? 0 : ln_of(u), last = prev.depth_rise >> 1;
      const bool rise = depth > last;
      if ((prev.depth_rise & 1u) && depth >= last) --cnt_p2;
      cnt_p2 += rise;
      prev = {static_cast<IdxT>(i + 1), static_cast<IdxT>(2 * depth + rise)};
    });
    if (gid >= 0) for (uint32_t w : giant_p2_w[size_t(gid)]) cnt_p2 -= ws.seen[w].depth_rise & 1u;
    chunk_E[c] = cnt_e;
    chunk_p2[c + 1] = cnt_p2;
  });

  size_t p2_acc = 0;
  for (size_t g = 0; g < giant_buckets.size(); ++g) { giant_p2_base[g] = p2_acc; p2_acc += giant_p2_w[g].size(); }
  for (size_t c = 0; c < n_chunks; ++c) chunk_p2[c] = std::exchange(p2_acc, p2_acc + chunk_p2[c + 1]);
  chunk_p2[n_chunks] = p2_acc;
  const size_t S2_walk = p2_acc, n_p2 = S2_walk + root_p2.size();
  leaf_base = S_rep + n_p2;
  const EdgeMode emode = select_edge_mode(vocab_size, leaf_base + M);
  const bool can_inline = (S_rep > 1) && (!kIsFlat24 || edge_byte_width(emode) <= 6u), safe_cs16 = (vocab_size < 65534u);
  par_chunk_nodes([&](size_t c, size_t nlo, size_t nhi) {
    size_t eo = 0, ni = 0;
    for (size_t v = nlo; v < nhi; ++v) {
      const uint64_t raw = pos_get(ehd[v]), d = raw & kValMask;
      const bool inl = can_inline && d == 1 && !(raw & kFlagBit) && (!kIsFlat24 || safe_cs16 || !st_occ.is_ov(v));
      ni += inl;
      if (!inl) eo += size_t(d);
      ehd[v] = pos_make<EhdT>(inl ? kFlagBit : d);
    }
    chunk_E[c] = eo;
    chunk_inl[c] = ni;
  });

  out_giant_e_off.resize(giant_buckets.size());
  size_t e_acc = 0;
  for (size_t g = 0; g < giant_buckets.size(); ++g) {
    out_giant_e_off[g] = e_acc;
    ehd[giant_buckets[g].node_id] = pos_make<EhdT>(e_acc);
    e_acc += giant_edges[g].size();
  }
  auto prefix_off = [](std::vector<size_t>& off, const std::vector<size_t>& cnt, size_t init) {
    off.resize(cnt.size() + 1);
    size_t acc = init;
    for (size_t i = 0; i < cnt.size(); ++i) { off[i] = acc; acc += cnt[i]; }
    off[cnt.size()] = acc;
    return acc;
  };
  const size_t E_out = prefix_off(out_chunk_e_off, chunk_E, e_acc), inl_acc = prefix_off(out_chunk_inl_off, chunk_inl, 0);
  const bool ok_edges = !(E_out > kValMask || inl_acc > kValMask || leaf_base + M > (kIsFlat24 ? uint64_t(UINT32_MAX) : ((1ULL << 40) - 1)));
  if (ok_edges) {
    ehd[0] = pos_make<EhdT>(0);
    par_chunk_nodes([&](size_t c, size_t nlo, size_t nhi) {
      size_t acc = out_chunk_e_off[c], iacc = out_chunk_inl_off[c];
      for (size_t v = nlo; v < nhi; ++v) {
        const uint64_t raw = pos_get(ehd[v]);
        ehd[v] = pos_make<EhdT>(raw == kFlagBit ? (kFlagBit | iacc++) : acc);
        if (raw != kFlagBit) acc += size_t(raw);
      }
    });
    ehd[S_rep] = pos_make<EhdT>(E_out);
    pair2.allocate(n_p2, M);
    edges.allocate(E_out, emode);
    out_inl.allocate(inl_acc, emode);
    uint8_t *e6p = edges.e6.mut_data(), *i6p = out_inl.e6.mut_data();
    uint64_t *etd = edges.e8.mut_data(), *i8p = out_inl.e8.mut_data();
    std::unique_ptr<std::atomic<uint8_t>[]> lf_done;
    if (n_chunks > 1) {
      lf_done = std::make_unique<std::atomic<uint8_t>[]>(n_chunks + 1);
      for (size_t i = 0; i <= n_chunks; ++i) lf_done[i].store(0, std::memory_order_relaxed);
    }
    with_lca([&](auto&& lca) {
      for (size_t g = 0; g < giant_buckets.size(); ++g) {
        size_t pos = pos_get(ehd[giant_buckets[g].node_id]), gp2 = giant_p2_base[g];
        for (const auto& ge : giant_edges[g]) {
          const IdxT dst = (ge.kind == 1) ? leaf_dst_of(ge.a) : (ge.kind == 2) ? set_pair(gp2++, {ge.a, ge.b})
                         : static_cast<IdxT>(lca(size_t(lp_p[size_t(ge.a)]), size_t(lp_p[size_t(ge.b)])));
          edges.set_edge(pos++, ge.w, dst);
        }
        ehd[giant_buckets[g].node_id] = pos_make<EhdT>(pos);
      }
      if (scatter_rep) {
        std::vector<BigVec<uint32_t>> runs;
        // At most two parent changes occur per interval; cap split runs at 16 so (parent, len-1) fits u32.
        if (S_rep <= M / 4 && S_rep <= (1u << 28)) {
          runs.resize(n_chunks);
          steal_chunks(n_chunks, 1, n_threads, [&](size_t c, int) {
            auto& out = runs[c];
            const size_t lo = st_chunks[c].lo, hi = st_chunks[c].hi;
            out.reserve(std::min(hi - lo, 2 * (chunk_base[c + 1] - chunk_base[c]) + 1 + (hi - lo) / 16));
            for (size_t i = lo; i < hi;) {
              const StateT v = lp_p[i];
              size_t j = i + 1;
              while (j < hi && j - i < 16 && lp_p[j] == v) ++j;
              out.push_back(uint32_t(v) << 4 | uint32_t(j - i - 1));
              i = j;
            }
          });
          release_vec(leaf_parent);
        }
        scatter_rep->allocate(M, S_rep);
        steal_chunks(n_chunks, 1, n_threads, [&](size_t ci, int) {
          const size_t c = chunk_order[ci], hi = st_chunks[c].hi;
          size_t r = st_chunks[c].lo;
          auto put_pos = [&](IdxT v) {
            if (r + 12 < hi) scatter_rep->prefetch_w(rev_pos(r + 12));
            scatter_rep->set_mt(rev_pos(r++), v);
          };
          if (runs.empty()) while (r < hi) put_pos(static_cast<IdxT>(lp_p[r]));
          else for (uint32_t run : runs[c]) for (uint32_t k = (run & 15u) + 1; k; --k) put_pos(IdxT(run >> 4));
        });
        release_vec(leaf_parent);
      }
      steal_ordered_tls(chunk_order, n_threads, [](int) { return WalkScratch{}; }, [&](size_t c, int, WalkScratch& ws) {
        const size_t nlo = chunk_base[c], nhi = chunk_base[c + 1];
        if (nlo < nhi) {
          size_t cur_p2 = chunk_p2[c];
          walk_chunk(lca, c, cur_p2, ws, [&](size_t x, uint32_t w, IdxT dst) {
            const uint64_t cur = pos_get(ehd[x]);
            const bool inl = (cur & kFlagBit) != 0;
            EdgeStore<IdxT>::store_edge(emode, inl ? i6p : e6p, inl ? i8p : etd, inl ? size_t(cur & kValMask) : size_t(cur), w, dst);
            if (!inl) ehd[x] = pos_make<EhdT>(cur + 1);
          });
        } else bwt.release_range(st_chunks[c].lo, st_chunks[c].hi);
        if (lf_done) for (size_t r : {c, c + 1}) {
          const uint8_t need = (r == 0 || r == n_chunks) ? 1u : 2u;
          if (lf_done[r].fetch_add(1, std::memory_order_acq_rel) + 1u == need) madvise_dontneed_inner(base_lf, r * NV, (r + 1) * NV);
        }
        if (!scatter_rep || nlo == nhi) madvise_dontneed_inner(sa, st_chunks[c].lo, st_chunks[c].hi);
      });
    });
    for (const auto& [w, pos] : root_leaf) root_trans[w] = leaf_dst_of(pos);
    for (size_t i = 0; i < root_p2.size(); ++i) root_trans[root_p2[i].first] = set_pair(S2_walk + i, root_p2[i].second);
  }
  bwt.clear();
  release_vec(base_lf);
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

  Discounts() { std::array<double, n_param> g; g.fill(0.5); set_from_gates(g.data()); }

  // out[0..n] = 1, step, step^2, ... by repeated multiplication (bit-exact for the model's tail tables).
  static constexpr void fill_powers(double* out, double step, size_t n) {
    out[0] = 1.0;
    for (size_t i = 1; i <= n; ++i) out[i] = out[i - 1] * step;
  }
  void set_from_gates(const double* gates) {
    for (size_t b = 0; b < n_bins; ++b) {
      for (size_t k = 2; k <= k_ord; ++k)
        for (size_t r = 0; r < 3; ++r) {
          const double g = gates[pidx(k, b, r)], a = double(r + 1u);
          d[b][k][r] = std::clamp(std::isfinite(g) ? (g * a) : (0.5 * a), box_eps, a - box_eps);
        }
      pref[b][2] = 1.0;
      for (size_t k = 2; k < k_ord; ++k) pref[b][k + 1] = pref[b][k] * d[b][k][0];
      fill_powers(tail_pow[b], d[b][k_ord][0], k_tail_table);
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

[[gnu::always_inline]] static inline Affine eval_cont_layer(
    const D3& D, uint64_t c, uint64_t b0, uint64_t b1, uint64_t b2, double inv_tot, double* out_sd = nullptr) {
  const double sd = double(b0) * D[0] + double(b1) * D[1] + double(b2) * D[2];
  if (out_sd) *out_sd = sd;
  const double disc = D[size_t(c > 1u) + size_t(c > 2u)];
  return {std::max(double(c) - disc, 0.0) * inv_tot, std::min(1.0, sd * inv_tot)};
}

[[gnu::always_inline]] static inline Affine eval_unif_interval(
    const Discounts& disc, uint32_t lo, uint32_t hi, uint32_t deg, bool live) {
  const double prod = disc.product(lo, hi, Discounts::rbin(deg));
  return {live ? (1.0 - prod) * fast_inv_count(deg) : 0.0, prod};
}

// Unigram base probabilities parameterized by the effective vocabulary (supports vocab expansion).
inline double continuation_base_v(uint32_t count, uint64_t total, uint32_t V_eff) {
  return total ? (1.0 - kUnigramEps) * (double(count) / double(total)) + kUnigramEps / double(V_eff) : 1.0 / double(V_eff);
}
inline double empirical_base_v(double count, double total, uint32_t V_eff) { return (count + kUnigramEps) / (total + kUnigramEps * double(V_eff)); }

// ============================================================================
// [4] Online Document-Prefix Cache (PatriciaTrie, Split/Bridge for Turbo)
// ============================================================================
namespace doc_cache {
constexpr uint32_t kLeafDepth = UINT32_MAX, kDirectVMax = 262144u;
inline uint32_t max_depth_for(uint32_t order) { return order ? order - 1u : UINT32_MAX; }

using EdgeMap = OpenHashTable<uint64_t, false, 1024u, true>;
struct RootTable {
  struct Slot { uint32_t uni_cnt, child_nid; };
  std::vector<Slot> tab;
  std::vector<uint32_t> used;
  uint32_t V = 0;
  FlatMap<uint64_t> fb_uni, fb_d1;
  inline bool direct() const { return V <= kDirectVMax; }
  void init(uint32_t vocab) {
    if (V == vocab) return;
    if (V) clear();
    V = vocab;
    if (direct()) { tab.assign(V, {0u, 0u}); used.clear(); used.reserve(std::min(V, 4096u)); }
    else { decltype(tab)().swap(tab); decltype(used)().swap(used); }
  }
  void clear() {
    if (direct()) { for (uint32_t w : used) tab[w] = {0u, 0u}; used.clear(); }
    else { fb_uni.clear(); fb_d1.clear(); }
  }
  inline uint32_t distinct() const { return uint32_t((direct() ? used : fb_uni.used).size()); }
  inline uint32_t uni_get(uint32_t w) const { return __builtin_expect(direct(), 1) ? tab[w].uni_cnt : fb_uni.get(w); }
  inline uint32_t uni_get_and_inc(uint32_t w) {
    if (__builtin_expect(direct(), 1)) {
      uint32_t& c = tab[w].uni_cnt;
      if (!c) used.push_back(w);
      return c++;
    }
    return fb_uni.upsert(w)++;
  }
  template <typename Fn> inline void for_each_uni(Fn&& fn) const {
    if (__builtin_expect(direct(), 1)) { for (uint32_t w : used) fn(w, tab[w].uni_cnt); }
    else { for (uint32_t idx : fb_uni.used) fn(uint32_t(fb_uni.tab[idx].key), fb_uni.tab[idx].val); }
  }
  inline uint32_t d1_get(uint32_t tok) const { return __builtin_expect(direct(), 1) ? tab[tok].child_nid : fb_d1.get(tok); }
  inline void d1_set(uint32_t tok, uint32_t nid) {
    if (__builtin_expect(direct(), 1)) tab[tok].child_nid = nid;
    else fb_d1.set_nz(tok, nid);
  }
};

struct FPair { uint32_t tok, cnt; };
// Followers: singleton in token_or_row; U in [2, kIndexAt) in an arena chunk (tokens then counts) with a presence
// bitmask in token_or_row; U >= kIndexAt in a Row (arena token list + per-node open-addressing hash; fhead = row id).
struct PatriciaTrie {
  static constexpr uint32_t kIndexAt = 16u, kMaxArena64 = 1u << 24;
  struct Node { uint32_t Z = 0, U = 0, depth = 0, ref_pos = 0, token_or_row = 0, fhead = kNone32; };
  struct Row { uint32_t toks_off = 0, toks_cap = 0, h_off = 0, hlog = 0, u = 0; };
  EdgeMap edge;
  BigVec<Node> nodes;
  std::vector<Row> rows{1};
  std::vector<uint64_t> arena;
  uint32_t used = 1;
  void reset() {
    edge.clear(); nodes.clear(); rows.resize(1); used = 1u;
    if (arena.size() > kMaxArena64) { std::vector<uint64_t>().swap(arena); arena.resize(1024); }
  }
  static inline uint64_t make_key(uint32_t parent, uint32_t tok) { return (uint64_t(parent) << 24) | tok; }
  static inline uint32_t follower_bit(uint32_t w) { return 1u << (w & 31u); }
  inline const Node& node(uint32_t nid) const { return nodes[nid - 1u]; }
  inline Node& node(uint32_t nid) { return nodes[nid - 1u]; }
  inline uint32_t ref_at(uint32_t nid) const { return nid ? node(nid).ref_pos : 0u; }
  inline uint32_t foll_nid(uint32_t nid, uint32_t w) const { return foll_count(node(nid), w); }
  inline uint32_t foll_at(uint32_t nid, uint32_t w) const { return nid ? foll_nid(nid, w) : 0u; }

  uint32_t alloc64(size_t n64) {
    const size_t off = used, end = off + n64;
    if (__builtin_expect(end > UINT32_MAX, 0)) throw std::overflow_error("doc_cache arena exceeded");
    used = uint32_t(end);
    if (__builtin_expect(end > arena.size(), 0)) arena.resize(std::max(end, std::max(arena.size() * 2u, size_t(1024))));
    return uint32_t(off);
  }
  inline uint32_t* uptr(uint32_t off) { return reinterpret_cast<uint32_t*>(arena.data() + off); }
  inline const uint32_t* uptr(uint32_t off) const { return reinterpret_cast<const uint32_t*>(arena.data() + off); }
  inline FPair* fp(uint32_t off) { return reinterpret_cast<FPair*>(arena.data() + off); }
  inline const FPair* fp(uint32_t off) const { return reinterpret_cast<const FPair*>(arena.data() + off); }
  static inline uint32_t chunk_cap(uint32_t u) { return u <= 2u ? 2u : (u <= 4u ? 4u : (u <= 8u ? 8u : 16u)); }
  static inline uint32_t fhash(uint32_t tok, uint32_t hlog) { return (tok * 2654435761u) >> (32u - hlog); }
  static inline uint32_t fit_hlog(uint32_t u) {
    uint32_t hlog = 5u;
    while (uint64_t(u) * 10ULL > (1ULL << hlog) * 6ULL) ++hlog;
    return hlog;
  }
  static inline uint32_t hslot(const FPair* sl, uint32_t hlog, uint32_t tok) {
    const uint32_t mask = (1u << hlog) - 1u;
    for (uint32_t i = fhash(tok, hlog); sl[i].tok != kNone32; i = (i + 1u) & mask) if (sl[i].tok == tok) return i;
    return kNone32;
  }
  static inline void hplace(FPair* sl, uint32_t hlog, FPair e) {
    const uint32_t mask = (1u << hlog) - 1u;
    uint32_t i = fhash(e.tok, hlog);
    for (; sl[i].tok != kNone32; i = (i + 1u) & mask) {}
    sl[i] = e;
  }
  inline uint32_t hfind(const Row& r, uint32_t tok) const { return hslot(fp(r.h_off), r.hlog, tok); }
  inline void hinsert(Row& r, uint32_t tok, uint32_t cnt) { hplace(fp(r.h_off), r.hlog, {tok, cnt}); }
  void init_hash(Row& r, uint32_t hlog) {
    r.h_off = alloc64(size_t(1) << hlog);
    r.hlog = hlog;
    FPair* sl = fp(r.h_off);
    for (size_t k = 0, cap = size_t(1) << hlog; k < cap; ++k) sl[k].tok = kNone32;
  }
  void hgrow(Row& r) {
    const uint32_t old_off = r.h_off, olog = r.hlog;
    init_hash(r, olog + 1u);
    FPair* ns = fp(r.h_off);
    const FPair* os = fp(old_off);
    for (uint32_t k = 0, ocap = 1u << olog; k < ocap; ++k) if (os[k].tok != kNone32) hplace(ns, r.hlog, os[k]);
  }
  void alloc_tok_list(Row& r, uint32_t cap) {
    r.toks_off = alloc64((cap + 1u) / 2u);
    r.toks_cap = cap;
  }
  void row_push_tok(Row& r, uint32_t tok) {
    if (__builtin_expect(r.u == r.toks_cap, 0)) {
      const uint32_t old_off = r.toks_off;
      alloc_tok_list(r, r.toks_cap * 2u);
      std::memcpy(uptr(r.toks_off), uptr(old_off), size_t(r.u) * sizeof(uint32_t));
    }
    uptr(r.toks_off)[r.u] = tok;
  }
  inline uint32_t chunk_slot(const Node& nd, uint32_t w) const {
    if (!(nd.token_or_row & follower_bit(w))) return kNone32;
    const uint32_t* p = uptr(nd.fhead);
    for (uint32_t k = 0, u = nd.U; k < u; ++k) if (p[k] == w) return k;
    return kNone32;
  }
  void promote_to_row(Node& nd) {
    const uint32_t old_off = nd.fhead, nu = nd.U;
    rows.emplace_back();
    nd.fhead = uint32_t(rows.size()) - 1u;
    Row& r = rows.back();
    alloc_tok_list(r, 32u);
    r.u = nu;
    init_hash(r, 5u);
    const uint32_t* src = uptr(old_off), cap = chunk_cap(nu);
    std::memcpy(uptr(r.toks_off), src, size_t(nu) * sizeof(uint32_t));
    for (uint32_t k = 0; k < nu; ++k) hinsert(r, src[k], src[cap + k]);
    nd.token_or_row = 0u;
  }
  void clone_followers_into(const Node& src, Node& dst) {
    if (src.fhead == kNone32) { dst.token_or_row = src.token_or_row; return; }
    if (src.U < kIndexAt) {
      const uint32_t cap = chunk_cap(src.U), off = alloc64(cap);
      const uint32_t* op = uptr(src.fhead);
      uint32_t* np = uptr(off);
      std::memcpy(np, op, size_t(src.U) * sizeof(uint32_t));
      std::memcpy(np + cap, op + cap, size_t(src.U) * sizeof(uint32_t));
      dst.token_or_row = src.token_or_row;
      dst.fhead = off;
      return;
    }
    const Row s = rows[src.fhead];
    rows.emplace_back();
    dst.fhead = uint32_t(rows.size()) - 1u;
    Row& dr = rows.back();
    uint32_t cap = 32u;
    while (cap < s.u) cap <<= 1;
    alloc_tok_list(dr, cap);
    dr.u = s.u;
    init_hash(dr, std::max(s.hlog, fit_hlog(s.u)));
    std::memcpy(uptr(dr.toks_off), uptr(s.toks_off), size_t(s.u) * sizeof(uint32_t));
    const FPair* sl = fp(s.h_off);
    for (uint32_t k = 0, hcap = 1u << s.hlog; k < hcap; ++k) if (sl[k].tok != kNone32) hinsert(dr, sl[k].tok, sl[k].cnt);
  }
  inline uint32_t foll_count(const Node& nd, uint32_t w, uint32_t* index = nullptr) const {
    if (nd.fhead == kNone32) return w == nd.token_or_row ? nd.Z : 0u;
    if (nd.U < kIndexAt) {
      const uint32_t k = chunk_slot(nd, w);
      if (index) *index = k;
      return k != kNone32 ? uptr(nd.fhead)[chunk_cap(nd.U) + k] : 0u;
    }
    const Row& r = rows[nd.fhead];
    const uint32_t s = hfind(r, w);
    if (index) *index = s;
    return s != kNone32 ? fp(r.h_off)[s].cnt : 0u;
  }
  // Record follower w at pos, returning its prior count (promoting singleton followers into chunks/rows on demand).
  inline uint32_t get_and_update_node(Node& nd, uint32_t w, uint32_t pos, const uint32_t* index = nullptr) {
    nd.ref_pos = pos;
    if (nd.fhead == kNone32) {
      if (w == nd.token_or_row) return nd.Z++;
      const uint32_t off = alloc64(2u);
      uint32_t* p = uptr(off);
      p[0] = nd.token_or_row; p[1] = w; p[2] = nd.Z; p[3] = 1u;
      nd.token_or_row = follower_bit(nd.token_or_row) | follower_bit(w);
      nd.fhead = off;
      ++nd.Z; ++nd.U;
      return 0u;
    }
    ++nd.Z;
    if (nd.U < kIndexAt) {
      const uint32_t k = index ? *index : chunk_slot(nd, w);
      uint32_t cap = chunk_cap(nd.U);
      uint32_t* p = uptr(nd.fhead);
      if (k != kNone32) return p[cap + k]++;
      const uint32_t u = nd.U;
      if (u == cap && u + 1u < kIndexAt) {
        const uint32_t old_off = nd.fhead, ncap = chunk_cap(u + 1u), noff = alloc64(ncap);
        uint32_t* np = uptr(noff);
        const uint32_t* op = uptr(old_off);  // refetch after alloc64 (arena may reallocate)
        std::memcpy(np, op, size_t(u) * sizeof(uint32_t));
        std::memcpy(np + ncap, op + cap, size_t(u) * sizeof(uint32_t));
        nd.fhead = noff;
        cap = ncap;
        p = np;
      }
      p[u] = w;
      p[cap + u] = 1u;
      nd.token_or_row |= follower_bit(w);
      if (++nd.U == kIndexAt) promote_to_row(nd);
      return 0u;
    }
    Row& r = rows[nd.fhead];
    const uint32_t s = index ? *index : hfind(r, w);
    if (s != kNone32) return fp(r.h_off)[s].cnt++;
    row_push_tok(r, w);
    ++nd.U;
    if (++r.u * 10u > (1u << r.hlog) * 6u) hgrow(r);
    hinsert(r, w, 1u);
    return 0u;
  }
  inline uint32_t add_leaf(uint32_t pos, uint32_t w) {
    nodes.push_back({1u, 1u, kLeafDepth, pos, w, kNone32});
    return uint32_t(nodes.size());
  }
  template <typename Fn>
  inline void for_each_follower(const Node& nd, Fn&& fn) const {
    if (nd.fhead == kNone32) { fn(nd.token_or_row, nd.Z); return; }
    if (nd.U < kIndexAt) {
      const uint32_t* p = uptr(nd.fhead), cap = chunk_cap(nd.U);
      for (uint32_t k = 0, u = nd.U; k < u; ++k) fn(p[k], p[cap + k]);
      return;
    }
    const Row& r = rows[nd.fhead];
    const FPair* sl = fp(r.h_off);
    for (uint32_t k = 0, hcap = 1u << r.hlog; k < hcap; ++k) if (sl[k].tok != kNone32) fn(sl[k].tok, sl[k].cnt);
  }
  inline uint32_t union_size(const Node& na, const Node& nb) const {
    if (na.fhead == kNone32) return nb.U + (foll_count(nb, na.token_or_row) == 0u);
    if (nb.fhead == kNone32) return na.U + (foll_count(na, nb.token_or_row) == 0u);
    const Node &sm = na.U <= nb.U ? na : nb, &lg = na.U <= nb.U ? nb : na;
    uint32_t u = lg.U;
    for_each_follower(sm, [&](uint32_t tok, uint32_t) { u += (foll_count(lg, tok) == 0u); });
    return u;
  }
};

struct Segment {
  uint32_t nid, d_lo, d_hi, Z, U, old_c, ref_pos, fid;
  uint8_t hit_last;
};
using QueryPath = std::vector<Segment>;
struct QueryOut {
  double P = 0.0, R_suf = 0.0, K_eff = 1.0, k_0 = 1.0;
  // Affine form of depth >= 2 suffix layers (x -> R_ge2 + K_ge2 * x), composed on top of depth 1: x1 = pi_1 * x + r_1.
  double R_ge2 = 0.0, K_ge2 = 1.0, pi_1 = 1.0, r_1 = 0.0;
  double p_glob = 0.0, g_i = 0.0, u_i = 0.0;
  uint32_t U0 = 0, c0 = 0;
  uint8_t b_bin = 0;
  bool valid_uni = false;
  uint32_t next_longest = 0;
};

struct State {
  RootTable rt;
  PatriciaTrie pat;
  uint32_t longest = 0;
  void init(uint32_t V) { rt.init(V); }
  void reset() { rt.clear(); pat.reset(); longest = 0u; }
  inline void observe_first(uint32_t w) { rt.uni_get_and_inc(w); }
  inline uint32_t get_child(uint32_t parent, uint32_t tok) const {
    return parent ? pat.edge.get(PatriciaTrie::make_key(parent, tok)) : rt.d1_get(tok);
  }
  inline void link_edge(uint32_t parent, uint32_t tok, uint32_t child) {
    if (parent) pat.edge.set_nz(PatriciaTrie::make_key(parent, tok), child);
    else rt.d1_set(tok, child);
  }
  inline void link_leaf(uint32_t parent, uint32_t tok, uint32_t pos, uint32_t w) {
    link_edge(parent, tok, pat.add_leaf(pos, w));
  }
  // Existing child for (parent, tok), linking a fresh leaf and returning 0 when absent.
  [[gnu::always_inline]] inline uint32_t get_or_link_leaf(uint32_t parent, uint32_t tok, uint32_t pos, uint32_t w) {
    if (!parent) {
      if (const uint32_t nid = rt.d1_get(tok)) return nid;
      link_leaf(0u, tok, pos, w);
      return 0u;
    }
    bool is_new = false;
    uint32_t& slot = pat.edge.upsert(PatriciaTrie::make_key(parent, tok), is_new);
    return is_new ? (slot = pat.add_leaf(pos, w), 0u) : slot;
  }
  [[gnu::always_inline]] static inline bool is_split(const PatriciaTrie::Node& nd, uint32_t match_d) {
    return nd.depth != kLeafDepth && match_d < nd.depth;
  }
  inline void split_edge(const uint32_t* doc, uint32_t i, uint32_t w, uint32_t lim, uint32_t parent,
                         uint32_t edge_tok, uint32_t nid, const PatriciaTrie::Node& nd_copy, uint32_t match_d) {
    const uint32_t attach = uint32_t(pat.nodes.size()) + 1u;
    pat.nodes.push_back({nd_copy.Z, nd_copy.U, match_d, i});
    auto& nd = pat.node(attach);
    pat.clone_followers_into(nd_copy, nd);
    (void)pat.get_and_update_node(nd, w, i);
    link_edge(parent, edge_tok, attach);
    link_edge(attach, doc[nd_copy.ref_pos - 1u - match_d], nid);
    if (match_d < lim) link_leaf(attach, doc[i - 1u - match_d], i, w);
  }
  inline void finish_leaf(const uint32_t* doc, uint32_t i, uint32_t w, uint32_t lim,
                          uint32_t nid, const PatriciaTrie::Node& nd_copy, uint32_t match_d) {
    pat.node(nid).depth = match_d;
    if (match_d >= lim) return;
    if (nd_copy.ref_pos > match_d)
      link_leaf(nid, doc[nd_copy.ref_pos - 1u - match_d], nd_copy.ref_pos, nd_copy.token_or_row);
    link_leaf(nid, doc[i - 1u - match_d], i, w);
  }
  // Shared terminal mutation for a visited edge; true when the suffix stops here (leaf finished or edge split).
  [[gnu::always_inline]] inline bool apply_edge_terminal(
      const uint32_t* doc, uint32_t i, uint32_t w, uint32_t lim, uint32_t parent,
      uint32_t edge_tok, uint32_t nid, const PatriciaTrie::Node& nd_copy, uint32_t match_d) {
    if (nd_copy.depth == kLeafDepth) finish_leaf(doc, i, w, lim, nid, nd_copy, match_d);
    else if (is_split(nd_copy, match_d)) split_edge(doc, i, w, lim, parent, edge_tok, nid, nd_copy, match_d);
    else return false;
    return true;
  }
  template <typename Fn>
  inline void walk_readonly(const uint32_t* doc, uint32_t i, Fn&& on_seg) const {
    for (uint32_t cur = 0u, d = 0u; d < longest;) {
      cur = get_child(cur, doc[i - 1u - d]);
      const auto& nd = pat.node(cur);
      const uint32_t hi = std::min(longest, nd.depth);
      on_seg(cur, nd, d + 1u, hi);
      d = hi;
    }
  }
  template <typename Fn>
  inline void walk_and_update_trie(const uint32_t* doc, uint32_t i, uint32_t w, uint32_t max_d, uint32_t c0, Fn&& emit) {
    const uint32_t lim = std::min(i, max_d);
    // A suffix of length d extends to d+1 exactly when w was already one of its followers.
    uint32_t next = uint32_t(c0 != 0u), cur = 0u;
    for (uint32_t cur_d = 0u; cur_d < lim;) {
      const uint32_t edge_tok = doc[i - 1u - cur_d], nid = get_or_link_leaf(cur, edge_tok, i, w);
      if (!nid) break;
      const auto nd_copy = pat.node(nid);
      const uint32_t match_d = std::min(longest, nd_copy.depth);
      const uint32_t old_c = is_split(nd_copy, match_d) ? pat.foll_count(nd_copy, w)
                                                        : pat.get_and_update_node(pat.node(nid), w, i);
      if (old_c) next = match_d + 1u;
      emit(cur_d + 1u, match_d, nd_copy.Z, nd_copy.U, old_c, doc[nd_copy.ref_pos] == w);
      if (apply_edge_terminal(doc, i, w, lim, cur, edge_tok, nid, nd_copy, match_d)) break;
      cur = nid;
      cur_d = match_d;
    }
    longest = std::min(next, max_d);
  }
  inline void update_only(const uint32_t* doc, uint32_t i, uint32_t w, uint32_t max_d) {
    const uint32_t c0 = rt.uni_get_and_inc(w);
    if (i && max_d) walk_and_update_trie(doc, i, w, max_d, c0, [](auto...) {});
  }
  // Replay a query's recorded suffix path (reusing its follower indices), then extend beyond its last edge.
  inline void update_from_path(const uint32_t* doc, uint32_t i, uint32_t w, const QueryPath& path, uint32_t next_longest) {
    rt.uni_get_and_inc(w);
    longest = next_longest;
    if (path.empty()) { link_leaf(0u, doc[i - 1u], i, w); return; }
    for (size_t si = 0; si + 1u < path.size(); ++si)
      pat.get_and_update_node(pat.node(path[si].nid), w, i, &path[si].fid);
    const auto& last = path.back();
    const auto nd_copy = pat.node(last.nid);
    const uint32_t match_d = last.d_hi;
    if (!is_split(nd_copy, match_d)) pat.get_and_update_node(pat.node(last.nid), w, i, &last.fid);
    const uint32_t parent = path.size() >= 2u ? path[path.size() - 2u].nid : 0u;
    if (!apply_edge_terminal(doc, i, w, i, parent, doc[i - last.d_lo], last.nid, nd_copy, match_d))
      link_leaf(last.nid, doc[i - 1u - match_d], i, w);
  }
};

struct TrieCursor {
  bool alive = true, at_node = true, is_leaf = false;
  uint32_t cur_nid = 0u, edge_end = 0u, edge_ref = 0u;
  inline void enter(const State& cache, uint32_t nid) {
    const auto& nd = cache.pat.node(nid);
    cur_nid = nid; is_leaf = nd.depth == kLeafDepth; edge_ref = nd.ref_pos;
    edge_end = is_leaf ? edge_ref : nd.depth;
  }
  inline void set_at(bool at) { at_node = at; alive = !at || !is_leaf; }
  inline void seek(const State& cache, uint32_t nid, uint32_t t) { enter(cache, nid); set_at(t >= edge_end); }
  inline uint32_t step(const State& cache, const uint32_t* doc, uint32_t lo, uint32_t hi, uint32_t ch) {
    if (!alive) return 0u;
    if (at_node) {
      const uint32_t nid = cache.get_child(cur_nid, ch);
      if (!nid) { alive = false; return 0u; }
      enter(cache, nid);
    } else if (doc[edge_ref - lo] != ch) { alive = false; return 0u; }
    set_at(hi == edge_end);
    return cur_nid;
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
static constexpr size_t kCoarseDepthBins = 4, kPi0BBins = 4, kU0Bins = 6;  // depth 1,2,3..4,5+; pi0 b<5e-3; u0 0..5

// Cache parameter blocks (offsets relative to parameter start; sizes are 24, 5, 280, 4, 6, 5 => 324).
static constexpr size_t kCacheOff = kBaseNP;
static constexpr size_t kCachePi0Off = kCacheOff;
static constexpr size_t kCachePhi0Off = kCachePi0Off + kPi0BBins * kU0Bins;
static constexpr size_t kCachePiSufOff = kCachePhi0Off + (kU0Bins - 1);
static constexpr size_t kCachePsiRecOff = kCachePiSufOff + kSufOBins * kSufBBins * kZUBins;
static constexpr size_t kCacheOrd1Pi0Off = kCachePsiRecOff + kCoarseDepthBins;
static constexpr size_t kCacheOrd1Phi0Off = kCacheOrd1Pi0Off + kU0Bins;
static constexpr size_t kCacheNP = kCacheOrd1Phi0Off + (kU0Bins - 1) - kCacheOff;
static constexpr size_t kTotalNP = kCacheOff + kCacheNP;
static constexpr uint64_t kSchemaTag = 0x4634303800000000ULL | (uint64_t(kBaseNP) << 16) | kCacheNP;
static constexpr double kProbEps = 1e-6;

static inline uint32_t b7_of(double b_ref) {
  return 6u - ((b_ref >= 0.15) + (b_ref >= 0.03) + (b_ref >= 0.005) +
               (b_ref >= 5e-4) + (b_ref >= 3e-5) + (b_ref >= 1e-6));
}
static inline uint32_t pi0_b_of_b7(uint32_t b7) { return std::min(b7, 3u); }
static inline uint32_t u0_bin_of(uint64_t Z0, uint32_t U0) {
  if (Z0 <= U0) return 0u;
  const uint64_t exc = Z0 - U0, denom = uint64_t(U0) + 4u;
  return 1u + (exc >= (denom + 3u) / 4u) + (exc >= denom) + (exc >= 4u * denom) + (exc >= 16u * denom);
}
static inline uint32_t zu_bin_of(uint64_t Z, uint64_t U) {
  if (U == 1u) return Z == 1u ? 0u : (Z == 2u ? 1u : 2u + (Z > 5u));
  return 4u + (2u * Z >= 3u * U) + (Z >= 3u * U) + (Z >= 8u * U);
}
// ceil(log2(d)) = floor(log2(2*d - 1)), including d == 1.
static inline uint32_t octave_band(uint32_t d) { return 63u - __builtin_clzll(2ULL * d - 1u); }
template <typename Fn>
static inline void for_octave_bands(uint32_t d_lo, uint32_t d_hi, Fn&& fn, bool extend = false) {
  const uint32_t end = octave_band(d_hi);
  for (uint32_t b = octave_band(d_lo - extend) + extend; b <= end; ++b) fn(std::min(b, uint32_t(kSufOBins - 1u)));
}
static inline size_t idx_cache_pi0(uint32_t b4, uint32_t u0_bin) { return kCachePi0Off + size_t(b4) * kU0Bins + u0_bin; }
static inline size_t idx_cache_phi0(uint32_t u0_bin) { return kCachePhi0Off + (u0_bin - 1u); }
static inline size_t idx_cache_pi_suf(uint32_t ob, uint32_t b7, uint32_t zu) {
  return kCachePiSufOff + (size_t(ob) * kSufBBins + b7) * kZUBins + zu;
}
static inline size_t idx_cache_psi_rec(uint32_t ob) {
  return kCachePsiRecOff + std::min<uint32_t>(ob, uint32_t(kCoarseDepthBins - 1u));
}
static inline size_t idx_cache_ord1_pi0(uint32_t u0_bin) { return kCacheOrd1Pi0Off + u0_bin; }
static inline size_t idx_cache_ord1_phi0(uint32_t u0_bin) { return kCacheOrd1Phi0Off + (u0_bin - 1u); }
template <bool IsOrd1> static inline size_t idx_cache_uni_pi0(uint32_t b7, uint32_t u0_bin) {
  return IsOrd1 ? idx_cache_ord1_pi0(u0_bin) : idx_cache_pi0(pi0_b_of_b7(b7), u0_bin);
}
template <bool IsOrd1> static inline size_t idx_cache_uni_phi0(uint32_t u0_bin) {
  return IsOrd1 ? idx_cache_ord1_phi0(u0_bin) : idx_cache_phi0(u0_bin);
}
static inline double coord_eps(size_t j) {
  return j < kBaseNP ? Discounts::box_eps / double(1u + (j % 3u)) : kProbEps;
}
static inline double clip_coord(size_t j, double v) { return std::clamp(v, coord_eps(j), 1.0 - coord_eps(j)); }

static constexpr uint16_t kInitU16[] = {
  59042, 53309, 54742, 53382, 43089, 41088, 51586, 37919, 31958, 48901, 36136, 36398, 59407, 42739, 28377, 55991,
  42947, 32089, 52112, 41970, 35129, 47447, 36291, 31066, 59179, 39954, 27438, 58843, 48171, 38079, 56772, 42455,
  41118, 57156, 48213, 48840, 55825, 41413, 29515, 58658, 47692, 39889, 58518, 45315, 46180, 46927, 44138, 52428,
  57851, 40399, 25885, 60928, 49760, 37135, 61204, 47994, 47519, 41941, 51950, 54788, 56895, 36373, 30154, 60330,
  49073, 42400, 61386, 45477, 48756, 49589, 52149, 55467, 62767, 39119, 30319, 64833, 53302, 44112, 63286, 53996,
  51463, 58564, 52409, 57199, 63879, 61137, 57283, 50340, 42700, 40076, 64865, 62567, 59336, 54975, 57260, 61620,
  65308, 64798, 63420, 63969, 64510, 64716, 65442, 65293, 65428, 65485, 65485, 65475, 14887, 31233, 40502, 47267,
  33022, 51480, 30776, 16393,  4170, 51750, 40163, 23451,  8183, 53483, 35786, 28456, 13697, 55717, 42495, 31654,
  24300, 60523, 49023, 39816, 19606, 60185, 56385, 51525, 46085, 63335, 58710, 49847, 27393, 63761, 62304, 61236,
  60804, 63932, 62367, 57984, 41573, 64916, 64217, 63336, 63480, 65030, 61884, 61393, 50923, 65334, 65087, 65161,
  65090, 65441, 65103, 64417, 58129, 65515, 65514, 65498, 65426, 48085, 34418, 22265,  9656, 57794, 43263, 34515,
  13329, 50513, 31877, 18824,  7021, 55702, 44912, 29288, 11703, 47036, 34468, 28146, 13210, 53035, 39109, 26417,
  14630, 53417, 42588, 32539, 18984, 55237, 47355, 38223, 29464, 62500, 55483, 48405, 38747, 61486, 58314, 54659,
  48058, 64456, 63055, 59470, 42557, 64618, 63938, 63617, 59727, 65149, 65040, 63539, 53613, 65381, 65203, 64983,
  63313, 52905, 41022, 30497, 19200, 62581, 53462, 43686, 34137, 50854, 40050, 27897, 15733, 61027, 53472, 43775,
  38526, 46427, 34162, 22377, 11065, 56719, 49938, 41422, 26659, 43952, 35016, 28149, 13727, 55876, 48443, 37236,
  29942, 51018, 37058, 27450, 20263, 57039, 49255, 38487, 26586, 59748, 49154, 38268, 21924, 59820, 54435, 47109,
  40033, 64192, 58019, 48010, 34693, 63531, 60713, 59151, 58179, 51412, 43649, 35966, 27245, 63592, 56865, 48181,
  48487, 51210, 42854, 36833, 22019, 63675, 56703, 51890, 34847, 45925, 37864, 30599, 20880, 62640, 55199, 50780,
  29430, 42684, 33637, 25844, 19154, 60266, 54355, 48635, 39282, 49583, 39321, 31324, 21291, 57337, 54050, 48331,
  33728, 52490, 39951, 37885, 25498, 59915, 53241, 44138, 25648, 59388, 48801, 37993, 21788, 61942, 56159, 54292,
  56042, 43420, 39097, 33519, 28286, 63435, 60521, 56445, 50783, 51069, 44756, 38510, 26027, 64675, 62965, 62343,
  54013, 54405, 46616, 38887, 27181, 64936, 62318, 60105, 55130, 50725, 44084, 36680, 28074, 63186, 59469, 53540,
  45231, 47863, 41726, 36456, 30199, 62221, 58207, 51795, 46074, 48430, 43223, 38883, 34503, 61264, 56741, 51250,
  45504, 47292, 40098, 34893, 32945, 60185, 54535, 50763, 60685, 10391, 16778, 11862, 17456, 63751, 55906, 45266,
  28004, 19900,  5890, 15237, 32583, 48430, 57338, 63929
};
static_assert(sizeof(kInitU16) / sizeof(kInitU16[0]) == kTotalNP, "kInitU16 size mismatch");

using Params = std::array<double, kTotalNP>;

static inline Params default_params() {
  Params p{};
  for (size_t j = 0; j < kTotalNP; ++j) p[j] = clip_coord(j, (double(kInitU16[j]) + 0.5) * (1.0 / 65536.0));
  return p;
}

// Number of order >= k_ord layers in [lo_ord, hi_e] (0 if hi_e stays below the tail order).
static constexpr uint32_t tail_len(uint32_t lo_ord, uint32_t hi_e) {
  return hi_e >= Discounts::k_ord ? hi_e - std::max(lo_ord, Discounts::k_ord) + 1u : 0u;
}
static constexpr uint32_t head_hi_of(uint32_t hi_e) { return std::min(hi_e, Discounts::k_ord - 1u); }

static inline double pow2_neg(uint32_t n) {
  static constexpr auto t = [] {
    std::array<double, Discounts::k_tail_table + 1> a{};
    Discounts::fill_powers(a.data(), 0.5, a.size() - 1);
    return a;
  }();
  return __builtin_expect(n < t.size(), 1) ? t[n] : (n <= 1074u ? std::ldexp(1.0, -int(n)) : 0.0);
}

struct Cfg {
  Params p{};
  double prod_ord[Discounts::n_bins][Discounts::k_ord][Discounts::k_ord]{};
  double q_over_p[Discounts::n_bins][Discounts::k_ord]{};
  double tail_pow[Discounts::n_bins][Discounts::k_tail_table + 1]{}, geom_minus_nxn[Discounts::n_bins][Discounts::k_tail_table + 1]{};

  void build_base_tables() {
    for (size_t b = 0; b < Discounts::n_bins; ++b) {
      for (uint32_t lo = 2u; lo < Discounts::k_ord; ++lo) {
        const double x_lo = p[Discounts::pidx(lo, b, 0)];
        q_over_p[b][lo] = (1.0 - x_lo) / x_lo;
        double pr = 1.0;
        for (uint32_t hi = lo; hi < Discounts::k_ord; ++hi) prod_ord[b][lo][hi] = (pr *= p[Discounts::pidx(hi, b, 0)]);
      }
      const double x8 = p[Discounts::pidx(Discounts::k_ord, b, 0)], q8 = 1.0 - x8;
      Discounts::fill_powers(tail_pow[b], x8, Discounts::k_tail_table);
      double sk = 0.0;
      for (uint32_t n = 1; n <= Discounts::k_tail_table; ++n) {
        geom_minus_nxn[b][n] = q8 * sk;
        sk += double(n) * tail_pow[b][n];
      }
    }
  }
  [[gnu::always_inline]] inline double product_ord(uint32_t lo_ord, uint32_t hi_e, size_t b) const {
    if (lo_ord > hi_e) return 1.0;
    if (__builtin_expect(hi_e < Discounts::k_ord, 1)) return prod_ord[b][lo_ord][hi_e];
    const double head = (lo_ord < Discounts::k_ord) ? prod_ord[b][lo_ord][Discounts::k_ord - 1] : 1.0;
    return head * Discounts::tail_power(tail_pow[b], tail_len(lo_ord, hi_e));
  }
  inline void accum_tail(size_t b, uint32_t n, double scale, double& A, double& B) const {
    if (__builtin_expect(n <= Discounts::k_tail_table, 1)) {
      A += scale * (1.0 - tail_pow[b][n]);
      B += scale * geom_minus_nxn[b][n];
    } else {
      const double x = tail_pow[b][1], log_xn = double(n) * std::log(x), q = (1.0 - x) / x;
      A += scale * -std::expm1(log_xn);
      B += scale * (-std::expm1(log_xn + std::log1p(double(n) * q)) / q);
    }
  }
};

// Uniform gate mixing used by both cache layers (suffices, unigram local & recency gates).
[[gnu::always_inline]] static inline double gate_mix(double g, double a, double b) { return g * a + (1.0 - g) * b; }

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

// Gate-mixing step for one suffix band (p = pi * p + r, composing the depth-1 and depth>=2 affine forms).
template <bool TrackAffine = false>
[[gnu::always_inline]] static inline void band_affine(double& p, doc_cache::QueryOut* q, uint32_t oband, double pi, double r) {
  p = pi * p + r;
  if constexpr (TrackAffine) {
    if (!oband) { q->pi_1 = pi; q->r_1 = r; }
    else { q->K_ge2 *= pi; q->R_ge2 = pi * q->R_ge2 + r; }
  }
}

template <bool AccumStats, bool TrackAffine = false, bool SlimBack = false>
[[gnu::always_inline]] static inline void cache_suffix_step(
    double& p, doc_cache::QueryOut* q, const Cfg& cfg, uint32_t b7, uint32_t oband,
    uint64_t Z, uint32_t U, uint32_t c, bool hit_last, CacheBack* bk = nullptr) {
  const uint16_t idx_pi = uint16_t(idx_cache_pi_suf(oband, b7, zu_bin_of(Z, U)));
  const double pi = cfg.p[idx_pi];
  const bool has_rec = (U > 1u);
  double q_loc = c ? 1.0 : 0.0, q_last = 0.0, q_cnt = 0.0;
  uint16_t idx_rec = 0u;
  if (has_rec) {
    idx_rec = uint16_t(idx_cache_psi_rec(oband));
    q_last = hit_last ? 1.0 : 0.0;
    q_cnt = c ? (double(c) * fast_inv_count(Z)) : 0.0;
    q_loc = gate_mix(cfg.p[idx_rec], q_last, q_cnt);
  }
  if constexpr (AccumStats) {
    if constexpr (SlimBack) *bk = {0u, idx_pi, 0u, p, 0.0, 0.0, 0.0};
    else *bk = {uint8_t(has_rec), idx_pi, idx_rec, p, q_loc, q_last, q_cnt};
  }
  band_affine<TrackAffine>(p, q, oband, pi, (1.0 - pi) * q_loc);
}

// Precomputed (1 - gate) suffix tables per b_ref bin (built once per scan; avoids parameter reloads/subtractions).
struct SufGateRow {
  double pi[kSufOBins][kZUBins], opi[kSufOBins][kZUBins];
  double psi[kCoarseDepthBins], opsi[kCoarseDepthBins];
};
struct CacheGateTab {
  SufGateRow suf[kSufBBins];
  void build(const Cfg& cfg) {
    for (uint32_t b7 = 0; b7 < kSufBBins; ++b7) {
      SufGateRow& g = suf[b7];
      for (uint32_t ob = 0; ob < kSufOBins; ++ob)
        for (uint32_t zu = 0; zu < kZUBins; ++zu) {
          g.pi[ob][zu] = cfg.p[idx_cache_pi_suf(ob, b7, zu)];
          g.opi[ob][zu] = 1.0 - g.pi[ob][zu];
        }
      for (uint32_t cb = 0; cb < kCoarseDepthBins; ++cb) {
        g.psi[cb] = cfg.p[kCachePsiRecOff + cb];
        g.opsi[cb] = 1.0 - g.psi[cb];
      }
    }
  }
};

template <bool TrackAffine = false>
[[gnu::always_inline]] static inline void apply_cache_band(
    double& p, doc_cache::QueryOut* q, const SufGateRow& g, uint32_t oband,
    uint64_t Z, uint32_t U, uint32_t c, bool hit_last) {
  const uint32_t zu = zu_bin_of(Z, U);
  double q_loc = 0.0;
  if (U <= 1u) q_loc = c ? 1.0 : 0.0;
  else if (c || hit_last) {
    const uint32_t cb = std::min(oband, uint32_t(kCoarseDepthBins - 1u));
    q_loc = g.psi[cb] * double(hit_last) + g.opsi[cb] * (c ? double(c) * fast_inv_count(Z) : 0.0);
  }
  band_affine<TrackAffine>(p, q, oband, g.pi[oband][zu], g.opi[oband][zu] * q_loc);
}

template <bool TrackAffine = false>
[[gnu::always_inline]] static inline void apply_cache_range(
    double& p, doc_cache::QueryOut* q, const SufGateRow& g, uint32_t d_lo, uint32_t d_hi,
    uint64_t Z, uint32_t U, uint32_t c, bool hit_last, bool extend = false) {
  const uint32_t end = octave_band(d_hi);
  uint32_t b = octave_band(d_lo - extend) + extend;
  if (__builtin_expect(b == end, 1))
    return apply_cache_band<TrackAffine>(p, q, g, std::min(end, uint32_t(kSufOBins - 1u)), Z, U, c, hit_last);
  const uint32_t zu = zu_bin_of(Z, U);
  const double q_last = double(hit_last), q_cnt = (U > 1u && c) ? double(c) * fast_inv_count(Z) : 0.0;
  for (; b <= end; ++b) {
    const uint32_t ob = std::min(b, uint32_t(kSufOBins - 1u));
    const uint32_t cb = std::min(ob, uint32_t(kCoarseDepthBins - 1u));
    const double q_loc = U <= 1u ? (c ? 1.0 : 0.0) : (g.psi[cb] * q_last + g.opsi[cb] * q_cnt);
    band_affine<TrackAffine>(p, q, ob, g.pi[ob][zu], g.opi[ob][zu] * q_loc);
  }
}

struct UniCacheBack {
  size_t idx_pi0 = 0, idx_phi0 = 0;
  double p_in = 0.0, q0_loc = 0.0, q0_exc = 0.0, q0_unif = 0.0;
  bool has_phi0 = false;
};
struct UniCacheGrad { double pi0 = 1.0, dp_dZ = 0.0, dp_dU = 0.0; };

template <bool IsOrd1 = false, bool SlimBack = false>
[[gnu::always_inline]] static inline double cache_uni_step(
    double p_in, const Cfg& cfg, uint32_t b7, uint64_t Z0, uint32_t U0, uint64_t c0,
    UniCacheBack* bk = nullptr, UniCacheGrad* grad = nullptr) {
  if (!Z0 || !U0) {
    if (bk) *bk = {};
    if (grad) *grad = {};
    return p_in;
  }
  const uint32_t u0_bin = u0_bin_of(Z0, U0);
  const size_t idx_pi0 = idx_cache_uni_pi0<IsOrd1>(b7, u0_bin);
  const double pi0 = cfg.p[idx_pi0];
  const bool has_phi0 = Z0 > U0;
  if (SlimBack && bk && !c0 && !grad) {
    bk->idx_pi0 = idx_pi0;
    bk->p_in = p_in;
    return pi0 * p_in;
  }
  if (!c0 && !bk) {
    if (grad) *grad = {pi0, has_phi0 ? -0.0 : 0.0, has_phi0 ? 0.0 : -0.0};
    return pi0 * p_in;
  }
  const double inv_U0 = c0 || grad ? fast_inv_count(U0) : 0.0, q0_unif = c0 ? inv_U0 : 0.0;
  double q0_exc = 0.0, q0_loc = q0_unif;
  size_t idx_phi0 = 0;
  if (has_phi0) {
    idx_phi0 = idx_cache_uni_phi0<IsOrd1>(u0_bin);
    const double phi0 = cfg.p[idx_phi0], inv_E0 = c0 > 1 || grad ? fast_inv_count(Z0 - U0) : 0.0;
    q0_exc = c0 > 1 ? double(c0 - 1) * inv_E0 : 0.0;
    q0_loc = gate_mix(phi0, q0_exc, q0_unif);
    if (grad) *grad = {pi0, -(1.0 - pi0) * phi0 * q0_exc * inv_E0,
                       (1.0 - pi0) * (phi0 * q0_exc * inv_E0 - (1.0 - phi0) * q0_unif * inv_U0)};
  } else if (grad) *grad = {pi0, 0.0, -(1.0 - pi0) * q0_unif * inv_U0};
  if (bk) {
    if constexpr (SlimBack) { bk->idx_pi0 = idx_pi0; bk->p_in = p_in; }
    else *bk = {idx_pi0, idx_phi0, p_in, q0_loc, q0_exc, q0_unif, has_phi0};
  }
  return gate_mix(pi0, p_in, q0_loc);
}

static inline doc_cache::QueryOut cache_query_only(
    const doc_cache::State& cache, const uint32_t* doc, uint32_t i, uint32_t w, double p_glob, double b_ref,
    const Cfg& cfg, const CacheGateTab& tab, doc_cache::QueryPath& path, uint32_t top = UINT32_MAX) {
  doc_cache::QueryOut q{};
  path.clear();
  const uint32_t U0 = cache.rt.distinct(), c0 = cache.rt.uni_get(w), b_bin = b7_of(b_ref);
  q.U0 = U0; q.c0 = c0; q.b_bin = uint8_t(b_bin); q.p_glob = p_glob;
  q.valid_uni = (i > 0u && U0 > 0u);
  UniCacheGrad grad;
  double p = cache_uni_step(p_glob, cfg, b_bin, i, U0, c0, nullptr, &grad);
  q.k_0 = grad.pi0;
  q.next_longest = uint32_t(c0 != 0u);
  cache.walk_readonly(doc, i, [&](uint32_t nid, const auto& nd, uint32_t lo, uint32_t hi) {
    // A missed follower stays absent on all longer suffixes.
    uint32_t fid = kNone32;
    const uint32_t old_c = q.next_longest == lo ? cache.pat.foll_count(nd, w, &fid) : 0u;
    if (old_c) q.next_longest = hi + 1u;
    const bool hit_last = old_c && doc[nd.ref_pos] == w;
    path.push_back({nid, lo, hi, nd.Z, nd.U, old_c, nd.ref_pos, fid, uint8_t(hit_last)});
    // Updates and contractions still need the full original path.
    if (lo <= top) apply_cache_range<true>(p, &q, tab.suf[b_bin], lo, std::min(hi, top), nd.Z, nd.U, old_c, hit_last);
  });
  q.P = p;
  q.R_suf = q.R_ge2 + q.K_ge2 * q.r_1;
  q.K_eff = q.K_ge2 * q.pi_1;
  if (q.valid_uni && q.P > kProbFloor && q.P < 1.0) {
    const double sc = (q.K_eff * kInvLn2) / q.P;
    q.g_i = -sc * grad.dp_dZ;
    q.u_i = sc * grad.dp_dU;
  }
  return q;
}

template <typename UniFn>
static inline double cache_hit_gain_corr_fn(const doc_cache::QueryOut& q, double bits_00, uint32_t Z0,
                                            int64_t delta_c, int64_t delta_Z, int32_t delta_U, UniFn&& uni) {
  if (!q.valid_uni || (!delta_c && !delta_Z && !delta_U)) return 0.0;
  const auto sat = [](int64_t v, int64_t lo) { return uint64_t(std::max(lo, v)); };
  const double P_pre_n = q.R_suf + q.K_eff * uni(q.p_glob, sat(int64_t(Z0) + delta_Z, 1),
                                                 uint32_t(sat(int64_t(q.U0) + delta_U, 1)),
                                                 sat(int64_t(q.c0) + delta_c, 0));
  return (bits_00 - token_bits(P_pre_n)) - (-q.g_i * double(delta_Z) + q.u_i * double(delta_U));
}

struct GenMatchPath {
  struct Hit { uint32_t count, last; };
  std::vector<Hit> hits;
  inline Hit get(size_t seg) const { return seg < hits.size() ? hits[seg] : Hit{}; }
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

  // Restricting the historical positions to rule matches preserves equality along each original edge.
  inline void observe(const uint32_t* doc, uint32_t i, uint32_t& root, const doc_cache::QueryPath& path, GenMatchPath& prev) {
    prev.hits.clear();
    if (!root) { root = append(i, 1u, i); return; }
    prev.hits.push_back(nodes[root - 1u].hit);
    uint32_t* link = &root;
    for (uint32_t d = 0u;;) {
      const uint32_t nid = *link;
      const auto nd = nodes[nid - 1u];
      while (d < nd.depth && doc[i - 1u - d] == doc[nd.hit.last - 1u - d]) {
        d = path[prev.hits.size() - 1u].d_hi;
        prev.hits.push_back(nd.hit);
      }
      if (d < nd.depth) {
        const uint32_t mid = append(d, nd.hit.count + 1u, i);
        *link = mid;
        edges.set_nz(key(mid, doc[nd.hit.last - 1u - d]), nid);
        edges.set_nz(key(mid, doc[i - 1u - d]), append(i, 1u, i));
        return;
      }
      nodes[nid - 1u].hit = {nd.hit.count + 1u, i};
      link = &edges.upsert(key(nid, doc[i - 1u - d]));
      if (!*link) { *link = append(i, 1u, i); return; }
    }
  }
};

struct CacheRow {
  uint32_t Z, U, c;
  bool hit_last;
  static inline CacheRow of(const doc_cache::Segment& sg) { return {sg.Z, sg.U, sg.old_c, bool(sg.hit_last)}; }
  inline void inject(uint32_t n, bool latest) {
    Z += n; U += n && !c; c += n; hit_last |= n && latest;
  }
  // Record n occurrences of follower y (novelty !known) for prediction target w.
  inline void observe(uint32_t w, uint32_t y, uint32_t n, bool known) { Z += n; U += !known; c += (w == y) * n; }
  // All deeper rows have subsets of these followers. Stop probing once a rename cannot affect them.
  template <typename Count>
  inline bool rename(uint32_t w, uint32_t from, uint32_t to, uint32_t last, Count&& count) {
    if (U == 1u && w != from && w != to) return false;
    const uint32_t moved = w == from ? c : count(from);
    if (!moved) return false;
    const bool merged = (w == to ? c : count(to)) != 0u;
    U -= merged;
    if (w == to) { c += moved; hit_last |= last == from; }
    if (w == from) { c = 0u; hit_last = false; }
    return merged || w == to || w == from;
  }
};

// Gate-mixing accumulator for a replayed cache state (started from the unigram layer).
struct CacheReplay {
  const SufGateRow& gr;
  double p;
  uint32_t end = 0u;
  CacheRow row{};
  CacheReplay(const Cfg& cfg, const CacheGateTab& tab, double p_glob, double b_ref, uint64_t Z, uint32_t U, uint64_t c)
      : gr(tab.suf[b7_of(b_ref)]), p(cache_uni_step(p_glob, cfg, b7_of(b_ref), Z, U, c)) {}
  // Extending an equivalent row (Extend) charges only bands beyond the previous endpoint.
  template <bool Extend>
  inline void apply(uint32_t lo, uint32_t hi, const CacheRow& r) {
    const bool extend = Extend && lo == end + 1u && row.Z == r.Z && row.U == r.U && row.c == r.c && row.hit_last == r.hit_last;
    apply_cache_range(p, nullptr, gr, lo, hi, r.Z, r.U, r.c, r.hit_last, extend);
    if constexpr (Extend) { end = hi; row = r; }
  }
  inline void push(uint32_t lo, uint32_t hi, const CacheRow& r) { apply<true>(lo, hi, r); }
  inline bool emit_boundary(const CacheRow& r) {
    if (!r.Z) return false;
    apply<false>(1u, 1u, r);
    return true;
  }
};

static inline CacheRow cache_join_rows(const doc_cache::PatriciaTrie& pat, const uint32_t* doc,
                                       uint32_t a, uint32_t b, uint32_t w, uint32_t from = UINT32_MAX, uint32_t to = 0u) {
  if (!a && !b) return {};
  const auto& x = pat.node(a ? a : b);
  const auto* y = a && b && a != b ? &pat.node(b) : nullptr;
  auto count = [&](uint32_t tok) { return pat.foll_count(x, tok) + (y ? pat.foll_count(*y, tok) : 0u); };
  const uint32_t last = doc[y ? std::max(x.ref_pos, y->ref_pos) : x.ref_pos];
  CacheRow r{x.Z + (y ? y->Z : 0u), y ? pat.union_size(x, *y) : x.U, count(w), last == w};
  if (from != UINT32_MAX && from != to) r.rename(w, from, to, last, count);
  return r;
}

// Each original bigram x y gives tail(x) -> head(y). Count internal pairs in
// every completed expansion and the j pieces already read in this one.
static inline CacheRow cache_boundary_row(const doc_cache::State& cache, const uint32_t* doc, uint32_t i, uint32_t V,
                                          uint32_t src, const uint32_t* dst, uint32_t q, uint32_t w, uint32_t last,
                                          uint32_t j = 0u) {
  const uint32_t prev = !i ? UINT32_MAX : doc[i - 1u] == src ? dst[q - 1u] : doc[i - 1u], s = j ? dst[j - 1u] : prev;
  const auto& pat = cache.pat;
  const uint32_t a = s < V && s != src ? cache.rt.d1_get(s) : 0u, b = s == dst[q - 1u] ? cache.rt.d1_get(src) : 0u;
  CacheRow r = cache_join_rows(pat, doc, a, b, w, src, dst[0]);
  const uint32_t h = cache.rt.uni_get(src);
  const bool boundary = j && s == prev;
  if (!h && !boundary && j <= 1u) return r;
  auto seen = [&](uint32_t x) { return pat.foll_at(a, x) || pat.foll_at(b, x); };
  uint32_t recent = std::max(pat.ref_at(a), pat.ref_at(b));
  auto add = [&](uint32_t y, uint32_t count, uint32_t pos, bool known) {
    r.observe(w, y, count, known);
    if (pos >= recent) { r.hit_last = y == w; recent = pos; }
  };
  if (boundary) add(dst[0], 1u, i, seen(dst[0]) || seen(src));
  for (uint32_t k = 1u; k < (h ? q : j); ++k) if (dst[k - 1u] == s) {
    const uint32_t y = dst[k];
    bool known = (y != src && seen(y)) || (y == dst[0] && (boundary || seen(src)));
    for (uint32_t l = 1u; l < k && !known; ++l) known = dst[l - 1u] == s && dst[l] == y;
    add(y, h + (k < j), k < j ? i : last, known);
  }
  return r;
}

// Reuse the renamed depth-one row unless another predecessor or internal pair joins it.
static inline bool split_boundary(const doc_cache::State& cache, uint32_t prev, uint32_t src, const uint32_t* dst, uint32_t q) {
  if (prev == src) {
    prev = dst[--q];
    if (cache.rt.d1_get(prev)) return true;
  }
  return std::find(dst, dst + q, prev) != dst + q;
}
template <bool Split = false, typename HitAt>
static inline double cache_replace_step(
    const doc_cache::State& cache, const uint32_t* doc, uint32_t i, uint32_t V, uint32_t src_w, uint32_t p_len,
    const uint32_t* dst, uint32_t q_len, uint32_t j, bool all_matched, HitAt&& hit_at, double p_glob, double b_ref,
    uint64_t Z_uni, uint32_t U_uni, uint64_t c_uni, const Cfg& cfg, const CacheGateTab& tab, const doc_cache::QueryPath& path,
    bool unique_prev = false, uint32_t shared_head = 0u, const int16_t* subseq = nullptr, uint32_t src_j = UINT32_MAX,
    uint32_t top = UINT32_MAX) {
  if (!Z_uni) return p_glob;
  CacheReplay run(cfg, tab, p_glob, b_ref, Z_uni, U_uni, c_uni);
  if (!top) return run.p;
  const auto& pat = cache.pat;
  const uint32_t target = dst[j];
  const bool single = Split || p_len == 1u;
  if (!j) {
    // First piece: replay old path segments (shifted past an emitted boundary), injecting follower hits.
    const uint32_t prev = i ? doc[i - 1u] : UINT32_MAX;
    const auto h0 = hit_at(0);
    const bool bd = single && (!Split || (h0.count && split_boundary(cache, prev, src_w, dst, q_len)));
    uint32_t shift = 0u;
    if (bd) {
      if (!run.emit_boundary(cache_boundary_row(cache, doc, i, V, src_w, dst, q_len, target, h0.last))) return run.p;
      if (!Split && q_len >= 2u && prev == src_w && (dst[q_len - 1u] == src_w || dst[q_len - 2u] == src_w) &&
          std::count(dst, dst + q_len, src_w) == 1) shift = q_len - 1u;
    }
    bool probe = Split ? c_uni != 0 : target < V;
    for (size_t si = 0; si < path.size(); ++si) {
      const auto& sg = path[si];
      const uint32_t lo = bd && !si ? 2u : sg.d_lo + shift, hi = sg.d_hi + shift;
      if (lo > top) break;
      if (lo > hi) continue;
      CacheRow r = CacheRow::of(sg);
      if (Split || target != src_w) {
        const uint32_t ca = probe ? pat.foll_nid(sg.nid, target) : 0u;
        probe = ca != 0u;
        uint32_t moved = sg.old_c;
        if (!Split && !all_matched) {
          const auto hit = hit_at(si + 1u);
          moved = std::min(hit.count, sg.old_c);
          r.hit_last = moved && sg.ref_pos == hit.last && hit.last + p_len <= i;
        }
        r.c = ca + moved;
        if (moved) r.U = r.U + (moved != sg.old_c) - (ca != 0u);
        r.hit_last = r.hit_last || (ca && doc[sg.ref_pos] == target);
      }
      run.apply<false>(lo, std::min(hi, top), r);
    }
    return run.p;
  }

  // Later pieces: walk the rewritten prefix and then the shifted path under one cursor, injecting match counts.
  doc_cache::TrieCursor cur;
  uint32_t hi = 0u;
  const bool same_pref = !Split && j < shared_head, ctx_kept = !Split && j <= shared_head && j < p_len;
  const bool keeps_tail = single && dst[q_len - 1u] == src_w;
  bool current = single && j == 1u && i && doc[i - 1u] == dst[0] && (dst[0] != src_w || keeps_tail);
  if (single) {
    const uint32_t pred = dst[j - 1u];
    const uint32_t root = pred < V && (pred != src_w || keeps_tail) ? cache.rt.d1_get(pred) : 0u;
    const auto h0 = hit_at(0);
    // A unique internal predecessor gains just the current pair per past match.
    const bool uniq = unique_prev && (!i || doc[i - 1u] != pred);
    CacheRow r = uniq ? cache_join_rows(pat, doc, root, 0u, target, h0.count ? src_w : UINT32_MAX, dst[0])
                      : cache_boundary_row(cache, doc, i, V, src_w, dst, q_len, target, h0.last, j);
    if (uniq) r.inject(h0.count, h0.last >= pat.ref_at(root));
    if (!run.emit_boundary(r)) return run.p;
    hi = 1u;
    if (root) cur.seek(cache, root, hi);
    else cur.alive = false;
  }
  for (size_t si = 0; hi < top && (hi < j || si < path.size());) {
    const uint32_t lo = hi + 1u, ch = lo <= j ? dst[j - lo] : doc[i - (lo - j)];
    hi = lo <= j ? lo : j + path[si++].d_hi;
    if (!Split && (ch >= V || (single && lo <= j && ch == src_w))) cur.alive = false;
    const uint32_t nid = cur.step(cache, doc, lo, hi, ch);
    const auto hit = hit_at(si);
    const uint32_t inj = same_pref ? 0u : hit.count;
    if (current && (lo > i || doc[i - lo] != dst[0])) current = false;
    if (!nid) {
      if (ctx_kept || (!inj && !current)) break;
      hi = std::max(hi, j);
    }
    CacheRow r = cache_join_rows(pat, doc, nid, 0u, target, single ? src_w : UINT32_MAX, dst[0]);
    const uint32_t ref = pat.ref_at(nid);
    if (!ctx_kept) {
      if (current) {
        // At the second piece the current first piece is already an observed follower of the old suffix.
        const bool seen = nid && (pat.foll_nid(nid, dst[0]) || pat.foll_nid(nid, src_w));
        r.observe(target, dst[0], 1u, seen);
        r.hit_last = target == dst[0];
      }
      r.inject(inj, !current && hit.last >= ref);
    } else if (lo > j ? inj : hit.count) {
      const uint32_t src_c = pat.foll_at(nid, src_j);
      if (lo > j) {
        r.U += uint32_t(!r.c) - uint32_t(src_c && inj >= src_c);
        r.c += inj;
        if (hit.last + j >= ref) r.hit_last = true;
      } else {
        // Triangular layout from build_subseq_diff: entry (e, m) at e*(e-1)/2 + m-1 for 1 <= m <= e.
        const int64_t dz = int64_t(subseq[j * (j - 1u) / 2u + lo - 1u]) * hit.count;
        const int64_t dc = same_pref ? int64_t(subseq[(j + 1u) * j / 2u + lo]) * hit.count : inj;
        uint32_t k = q_len;
        while (k > j && !std::equal(dst + k - lo, dst + k, dst + j - lo)) --k;
        const uint32_t end = hit.last + p_len;
        if (ref <= end) r.hit_last = (k < q_len ? dst[k] : end < i ? doc[end] : dst[0]) == target;
        r.Z = uint32_t(std::max<int64_t>(1, int64_t(r.Z) + dz));
        r.U = std::min(r.Z, r.U + uint32_t(inj && !r.c) - uint32_t(k == j && src_c && inj >= src_c));
        r.c = uint32_t(std::clamp<int64_t>(int64_t(r.c) + dc, 0, same_pref ? r.Z : r.Z - r.U + 1u));
        r.U = std::clamp(r.U, 1u + (r.c && r.c < r.Z), r.Z - r.c + (r.c != 0u));
        if (!r.c || r.c == r.Z) r.hit_last = r.c != 0u;
      }
    }
    run.push(lo, std::min(hi, top), r);
  }
  return run.p;
}

template <bool Split = false>
static inline double cache_right_step(
    const doc_cache::State& cache, const uint32_t* doc, uint32_t i, uint32_t V, uint32_t z, uint32_t t,
    uint32_t p_len, const uint32_t* dst, uint32_t q_len, uint32_t shared_tail, double p_glob, double b_ref,
    uint64_t Z_uni, uint32_t U_uni, uint64_t c_uni, const Cfg& cfg, const CacheGateTab& tab, const doc_cache::QueryPath& orig_path,
    bool* dst_survives, uint32_t shared_head = 0u, uint32_t src_at_q = UINT32_MAX,
    const int16_t* subseq = nullptr, uint32_t top = UINT32_MAX) {
  if (!i) return p_glob;
  CacheReplay run(cfg, tab, p_glob, b_ref, Z_uni, U_uni, c_uni);
  if (!top) return run.p;
  const auto& pat = cache.pat;
  const uint32_t src_dep = t + p_len, dst_dep = t + q_len, e = i - src_dep;
  const uint32_t from = p_len == 1u ? doc[e] : UINT32_MAX, to = dst[0];
  auto mark_survives = [&](const CacheRow& r) { if (q_len == 1u && r.c) *dst_survives = true; };
  const bool bd = from != UINT32_MAX && (!Split || split_boundary(cache, doc[i - 1u], from, dst, q_len));
  if (bd) {
    const auto r = cache_boundary_row(cache, doc, i, V, from, dst, q_len, z, e);
    if (!run.emit_boundary(r)) return run.p;
    if (!t) mark_survives(r);
  }
  bool probe = from != UINT32_MAX && from != to;
  auto renamed = [&](const doc_cache::Segment& sg) {
    CacheRow r = CacheRow::of(sg);
    if (probe) probe = r.rename(z, from, to, doc[sg.ref_pos], [&](uint32_t tok) { return pat.foll_nid(sg.nid, tok); });
    return r;
  };
  doc_cache::TrieCursor cur;
  size_t si = 0;
  if (t) for (; si < orig_path.size(); ++si) {
    const auto& sg = orig_path[si];
    const uint32_t lo = sg.d_lo + uint32_t(!si && bd), hi = std::min({sg.d_hi, t, top});
    if (lo <= hi) run.push(lo, hi, renamed(sg));
    if (hi == top) return run.p;
    if (sg.d_hi >= t) { cur.seek(cache, sg.nid, t); break; }
  }
  if (t >= top || t > cache.longest) return run.p;
  while (si < orig_path.size() && orig_path[si].d_hi < src_dep) ++si;
  const auto* src = si < orig_path.size() ? &orig_path[si] : nullptr;

  const bool dst_pref_src = !Split && shared_head == q_len && q_len < p_len;
  const uint32_t* rt = doc + (i - t);
  uint32_t blocks = t ? 0u : 1u + (src ? src->Z : 0u), resume = dst_dep + 1u;
  for (uint32_t j = 1u; j <= q_len; ++j) {
    const uint32_t d = t + j, ch = dst[q_len - j];
    if (d > top) return run.p;
    if (!Split && (ch >= V || ch == from || (shared_tail == p_len && j > p_len))) cur.alive = false;
    // An old full target plus R_t beginning with the entire source is already consumed by the rewrite.
    if (dst_pref_src && j == q_len && t >= p_len - q_len && rt[0] == src_at_q &&
        std::equal(doc + e + q_len + 1u, rt, rt + 1u)) cur.alive = false;
    const uint32_t nid = cur.step(cache, doc, d, d, ch);
    if (d == 1u && bd) continue;
    if (!nid) { resume = d; break; }
    const uint32_t incoming = src && j > shared_tail ? src->nid : 0u;
    CacheRow r = cache_join_rows(pat, doc, nid, incoming, z, from, to);
    // Subtract transitions of the full suffix s R_t ending inside the deleted tail (dst prefixes src).
    if (dst_pref_src && (t || j > shared_tail || subseq[q_len * (q_len - 1u) / 2u + j - 1u])) {
      const auto& nd = pat.node(nid);
      auto matches = [&](const uint32_t* end) {
        return std::equal(end - d, end - t, dst + q_len - j) && std::equal(end - t, end, rt);
      };
      // At t=0 the current block has an internal follower but no source-row follower yet.
      uint32_t lost[Rule::kMaxFastLength], n = 0u;
      for (uint32_t k = std::max(d, q_len); k < p_len; ++k) {
        if (!matches(doc + e + k)) continue;
        if (!blocks) {
          doc_cache::TrieCursor block;
          uint32_t id = 0u;
          for (uint32_t l = 1u; l <= p_len; ++l) id = block.step(cache, doc, l, l, rt[-int(l)]);
          blocks = id ? pat.node(id).Z : 1u;
        }
        const uint32_t w = doc[e + k], old = pat.foll_count(nd, w);
        const uint64_t prev = uint64_t(std::count(lost, lost + n, w)) * blocks;
        if (prev >= old) continue;
        lost[n++] = w;
        const uint32_t rm = std::min(blocks, old - uint32_t(prev));
        r.Z -= rm;
        if (w == z) r.c -= rm;
        if (prev + rm == old && !pat.foll_at(incoming, w)) --r.U;
      }
      if (!r.Z) break;
      if (n && (nd.ref_pos < i - t || !r.c || r.c == r.Z)) {
        r.hit_last = r.c == r.Z;
        if (r.c && r.c < r.Z) {
          r.hit_last = src && src->hit_last;
          for (uint32_t k = e + q_len, fl = (src ? src->ref_pos : d - 1u) + 1u; k > fl;)
            if (matches(doc + --k)) { r.hit_last = doc[k] == z; break; }
        }
      }
    }
    mark_survives(r);
    run.push(d, d, r);
  }
  // When the target ends early, stretch the source edge over the remaining depths.
  for (; si < orig_path.size(); ++si) {
    const auto& sg = orig_path[si];
    const uint32_t lo = sg.d_lo <= src_dep ? resume : dst_dep + (sg.d_lo - src_dep), hi = dst_dep + (sg.d_hi - src_dep);
    if (lo > top) break;
    if (lo > hi) continue;
    const CacheRow r = renamed(sg);
    if (!Split && lo == dst_dep) mark_survives(r);
    run.push(lo, std::min(hi, top), r);
  }
  return run.p;
}

struct BaseLayer {
  uint8_t is_unif, bin, ko;
  union { struct { uint32_t lo_ord, hi_ord; }; struct { uint32_t b0, b1, b2; }; };
  uint64_t c;
  double inv_val;
  size_t pidx0() const { return Discounts::pidx(ko, bin, 0); }
  uint32_t b_at(uint32_t r) const { return r == 0 ? b0 : (r == 1 ? b1 : b2); }
};
static_assert(sizeof(BaseLayer) == 32);

struct LayerBack { double p_in, b_eff; };
struct CacheStep { uint32_t Z, U, c; uint8_t dbin, hit_last; };
using CacheSteps = std::vector<CacheStep>;

template <typename T, size_t kCap = 64> struct BackBuf {
  T stk[kCap];
  std::vector<T> heap;
  [[gnu::always_inline]] inline T* ensure(size_t n) {
    if (__builtin_expect(n <= kCap, 1)) return stk;
    if (heap.size() < n) heap.resize(n);
    return heap.data();
  }
};

template <typename T, size_t kCap> class ScratchList {
  static_assert(kCap > 0 && std::is_trivially_copyable_v<T>);
  BackBuf<T, kCap> buf;
  T* ptr = buf.stk;
  size_t n = 0, capacity = kCap;
  [[gnu::noinline]] void grow() {
    ptr = buf.ensure(2 * capacity);
    if (capacity == kCap) std::memcpy(ptr, buf.stk, sizeof(buf.stk));
    capacity *= 2;
  }
public:
  ScratchList() = default;
  ScratchList(const ScratchList&) = delete;
  ScratchList& operator=(const ScratchList&) = delete;
  void clear() { n = 0; }
  size_t size() const { return n; }
  const T* data() const { return ptr; }
  [[gnu::always_inline]] inline T& push_slot() {
    if (__builtin_expect(n == capacity, 0)) grow();
    return ptr[n++];
  }
};

template <size_t kCap = 64> struct LayerBuf : ScratchList<BaseLayer, kCap> {
  [[gnu::always_inline]] inline void push_unif(uint8_t bin, uint32_t lo_ord, uint32_t hi_ord, double inv_val) {
    BaseLayer& L = this->push_slot();
    L.is_unif = 1u; L.bin = bin; L.lo_ord = lo_ord; L.hi_ord = hi_ord; L.inv_val = inv_val;
  }
  [[gnu::always_inline]] inline void push_cont(uint8_t bin, uint8_t ko, uint64_t c, uint32_t b0, uint32_t b1, uint32_t b2, double inv_val) {
    BaseLayer& L = this->push_slot();
    L.is_unif = 0u; L.bin = bin; L.ko = ko;
    L.b0 = b0; L.b1 = b1; L.b2 = b2; L.c = c; L.inv_val = inv_val;
  }
};

struct alignas(64) Acc { std::array<double, kTotalNP> A{}, B{}; };

// Reverse one gate-mixing layer: p_out = g * p_in + (1 - g) * (sub * q_a + (1 - sub) * q_b).
[[gnu::always_inline]] static inline void mix_gate_bwd(
    double& W, const Cfg& cfg, size_t idx, size_t idx_sub, bool has_sub,
    double p_in, double q_loc, double q_a, double q_b, double* acc_A, double* acc_B) {
  const double g = cfg.p[idx];
  accum_gate(acc_A, acc_B, idx, W, g, p_in, q_loc);
  if (has_sub) accum_gate(acc_A, acc_B, idx_sub, W * (1.0 - g), cfg.p[idx_sub], q_a, q_b);
  W *= g;
}
// Visit the uniform-discount coordinates touched by [lo_ord, hi_ord]: tail order once (if any), then head orders.
template <typename TailFn, typename HeadFn>
static inline void for_unif_params(const BaseLayer& L, TailFn&& tail_fn, HeadFn&& head_fn) {
  if (const uint32_t n_tail = tail_len(L.lo_ord, L.hi_ord))
    tail_fn(Discounts::pidx(Discounts::k_ord, L.bin, 0), n_tail);
  for (uint32_t l = L.lo_ord; l <= head_hi_of(L.hi_ord); ++l) head_fn(Discounts::pidx(l, L.bin, 0), l);
}
static inline void accum_unif_B(const BaseLayer& L, double step_b, double* acc_B) {
  for_unif_params(L, [&](size_t idx, uint32_t n) { acc_B[idx] += double(n) * step_b; },
                  [&](size_t idx, uint32_t) { acc_B[idx] += step_b; });
}
static inline void peel_layer_bwd(const Cfg& cfg, const BaseLayer& L, const LayerBack& B, double* acc_B) {
  if (L.is_unif) { accum_unif_B(L, 1.0, acc_B); return; }
  const size_t bi = L.pidx0();
  const double inv_S = L.inv_val / B.b_eff;
  for (uint32_t r = 0; r < 3u; ++r) acc_B[bi + r] += inv_S * double(L.b_at(r)) * (double(r + 1u) * cfg.p[bi + r]);
}

static inline void unif_layer_bwd(double& W, const Cfg& cfg, const BaseLayer& L, const LayerBack& B,
                                  double* acc_A, double* acc_B) {
  const double diff0 = B.p_in - L.inv_val, W_next = W * B.b_eff;
  if (diff0 >= 0.0) accum_unif_B(L, W_next * diff0, acc_B);
  else {
    const double ndiff0 = -diff0, step_a = W_next * ndiff0;
    for_unif_params(L, [&](size_t idx8, uint32_t n_tail) {
      const double c_tail = W * (L.lo_ord < Discounts::k_ord
          ? cfg.prod_ord[L.bin][L.lo_ord][Discounts::k_ord - 1] : 1.0) * ndiff0;
      cfg.accum_tail(L.bin, n_tail, c_tail, acc_A[idx8], acc_B[idx8]);
    }, [&](size_t idx, uint32_t l) { acc_A[idx] += step_a * cfg.q_over_p[L.bin][l]; });
  }
  W = W_next;
}

static inline void cont_layer_bwd(double& W, const Cfg& cfg, const BaseLayer& L, const LayerBack& B,
                                  double* acc_A, double* acc_B) {
  const size_t bi = L.pidx0();
  const uint32_t r_hit = (L.c > 0ULL) ? ((L.c < 3ULL) ? uint32_t(L.c - 1ULL) : 2u) : 3u;
  const double W_inv = W * L.inv_val, W_pin_inv = W_inv * B.p_in;
  double add_A[3], add_B[3];
  for (uint32_t r = 0; r < 3u; ++r) {
    const double cnt = double(L.b_at(r)), a_r = double(r + 1u), x_r = cfg.p[bi + r];
    const bool hit = r == r_hit;
    const double delta = cnt * B.p_in - 1.0;
    const double term_b = hit ? W_inv * (a_r * x_r * delta) : W_pin_inv * (cnt * a_r * x_r);
    add_B[r] = (!hit || delta >= 0.0) ? term_b : 0.0;
    add_A[r] = (hit && delta < 0.0) ? W_inv * (a_r * (1.0 - x_r) * (-delta)) : 0.0;
  }
  for (uint32_t r = 0; r < 3u; ++r) {
    acc_B[bi + r] += add_B[r];
    acc_A[bi + r] += add_A[r];
  }
  W *= B.b_eff;
}

template <bool AccumStats, bool BaseOnlyStats = false>
inline double eval_token(const Cfg& cfg, double q_0, const BaseLayer* lays, size_t m_lay, bool use_cache_eff,
                         uint64_t Z0_cache, uint32_t U0_cache, uint32_t c0_cache, const CacheSteps& csteps,
                         double* acc_A, double* acc_B, LayerBack* lback = nullptr, CacheBack* cback = nullptr) {
  uint32_t n_csteps = uint32_t(csteps.size());
  double p = q_0, b_ref = 1.0;
  for (size_t s = m_lay; s-- > 0;) {
    const auto& L = lays[s];
    if constexpr (AccumStats) lback[s].p_in = p;
    double keep;
    if (L.is_unif) {
      keep = cfg.product_ord(L.lo_ord, L.hi_ord, L.bin);
      p = (1.0 - keep) * L.inv_val + keep * p;
      if (use_cache_eff) b_ref *= pow2_neg(L.hi_ord - L.lo_ord + 1u);
    } else {
      const size_t bi = L.pidx0();
      keep = base_gam(cfg, bi, L.b0, L.b1, L.b2, L.inv_val);
      p = base_cont_r(cfg, bi, L.c, L.inv_val) + keep * p;
      if (use_cache_eff) b_ref *= base_bfac(L.b0, L.b1, L.b2, L.inv_val);
    }
    if constexpr (AccumStats) lback[s].b_eff = keep;
  }

  UniCacheBack ubk;
  bool uni_zq = false;
  if (use_cache_eff) {
    const uint32_t b7 = b7_of(b_ref);
    if constexpr (AccumStats) {
      // First occurrence in the doc: q0_loc == 0 (phi0 sees zero diff), so p just scales by pi0.
      if (!c0_cache && Z0_cache && U0_cache) {
        const size_t idx_pi0 = idx_cache_pi0(pi0_b_of_b7(b7), u0_bin_of(Z0_cache, U0_cache));
        ubk = {idx_pi0, 0, p, 0.0, 0.0, 0.0, false};
        p *= cfg.p[idx_pi0];
        uni_zq = true;
      } else p = cache_uni_step<false, BaseOnlyStats>(p, cfg, b7, Z0_cache, U0_cache, c0_cache, &ubk);
    } else p = cache_uni_step(p, cfg, b7, Z0_cache, U0_cache, c0_cache, nullptr);
    for (uint32_t t = 0; t < n_csteps; ++t) {
      const auto& S = csteps[t];
      if constexpr (AccumStats) {
        const bool hit_last = S.hit_last != 0u;
        const uint16_t idx_pi = uint16_t(idx_cache_pi_suf(S.dbin, b7, zu_bin_of(S.Z, S.U)));
        const double pi = cfg.p[idx_pi];
        // Tag 2 marks q_loc == 0 (and zero psi diff), letting backward skip the gate-mix work.
        if (S.U <= 1u) {
          if (S.c) { cback[t] = {0u, idx_pi, 0u, p, 1.0, 0.0, 0.0}; band_affine(p, nullptr, S.dbin, pi, 1.0 - pi); }
          else { cback[t] = {2u, idx_pi, 0u, p, 0.0, 0.0, 0.0}; p *= pi; }
        } else if (!S.c && !hit_last) {
          cback[t] = {2u, idx_pi, 0u, p, 0.0, 0.0, 0.0};
          p *= pi;
        } else {
          cache_suffix_step<true, false, BaseOnlyStats>(p, nullptr, cfg, b7, S.dbin, S.Z, S.U, S.c, hit_last, &cback[t]);
        }
      } else {
        cache_suffix_step<false>(p, nullptr, cfg, b7, S.dbin, S.Z, S.U, S.c, S.hit_last != 0u);
      }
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
          if constexpr (!BaseOnlyStats) acc_B[B.idx_pi] += 1.0;
          p = B.p_in;
        }
        if (p < kRescale) {
          if (Z0_cache && U0_cache) {
            if constexpr (!BaseOnlyStats) acc_B[ubk.idx_pi0] += 1.0;
            p = ubk.p_in;
          }
          use_cache_eff = false;
        }
      }
      while (first < m_lay && p < kRescale) {
        peel_layer_bwd(cfg, lays[first], lback[first], acc_B);
        p = lback[first++].p_in;
      }
    }
    if (p > 0.0 && std::isfinite(p)) {
      double W = 1.0 / p;
      if (use_cache_eff) {
        for (uint32_t t = n_csteps; t-- > 0;) {
          const auto& B = cback[t];
          const double pi = cfg.p[B.idx_pi];
          if constexpr (!BaseOnlyStats) {
            if (B.has_rec == 2u) acc_B[B.idx_pi] += W * pi * B.p_in;
            else {
              accum_gate(acc_A, acc_B, B.idx_pi, W, pi, B.p_in, B.q_loc);
              if (B.has_rec) accum_gate(acc_A, acc_B, B.idx_rec, W * (1.0 - pi), cfg.p[B.idx_rec], B.q_last, B.q_cnt);
            }
          }
          W *= pi;
        }
        if constexpr (BaseOnlyStats) {
          if (Z0_cache && U0_cache) W *= cfg.p[ubk.idx_pi0];
        } else if (uni_zq) {
          const double pi0 = cfg.p[ubk.idx_pi0];
          acc_B[ubk.idx_pi0] += W * pi0 * ubk.p_in;
          W *= pi0;
        } else {
          mix_gate_bwd(W, cfg, ubk.idx_pi0, ubk.idx_phi0, ubk.has_phi0, ubk.p_in, ubk.q0_loc, ubk.q0_exc, ubk.q0_unif,
                       acc_A, acc_B);
        }
      }
      for (size_t s = first; s < m_lay; ++s) {
        if (lays[s].is_unif) unif_layer_bwd(W, cfg, lays[s], lback[s], acc_A, acc_B);
        else cont_layer_bwd(W, cfg, lays[s], lback[s], acc_A, acc_B);
      }
    }
  }
  return P_final;
}

static inline double eval_ord1_cache(const Cfg& cfg, double q_0, uint64_t Z0, uint32_t U0, uint32_t c0,
                                     double* acc_A, double* acc_B) {
  if (!Z0 || !U0) return q_0;
  UniCacheBack bk;
  const double p_out = cache_uni_step<true>(q_0, cfg, 0u, Z0, U0, c0, &bk);
  if (p_out > 0.0 && std::isfinite(p_out)) {
    double W = 1.0 / p_out;
    mix_gate_bwd(W, cfg, bk.idx_pi0, bk.idx_phi0, bk.has_phi0, bk.p_in, bk.q0_loc, bk.q0_exc, bk.q0_unif, acc_A, acc_B);
  }
  return p_out;
}

static constexpr double kPriorKappa = 2.0;
inline void update(Params& p, const Params& At, const Params& Bt, const Params& center) {
  for (size_t j = 0; j < kTotalNP; ++j) {
    const double a = At[j] > 0.0 ? At[j] : 0.0, b = Bt[j] > 0.0 ? Bt[j] : 0.0, ab = a + b;
    const double v = ab > 0.0 ? (b + kPriorKappa * center[j]) / (ab + kPriorKappa) : center[j];
    if (!std::isfinite(v)) throw std::domain_error("nonfinite calibration update");
    p[j] = clip_coord(j, v);
  }
}

}  // namespace gated

// ============================================================================
// [5] ModelBase, CompactModel, Root-1 Buckets & Reverse Bitmap, Gated Scoring/ntp/gen & build_model
// ============================================================================
struct ModelBase {
  uint32_t V = 0;
  int threads = 1;
  uint64_t total_tokens = 0;
  size_t n_docs = 0, max_doc_len = 0;
  Discounts discounts;
  gated::Cfg cfg_{};

  gated::Params solve_joint(bool base_only_stats = false) {
    const auto init = gated::default_params();
    auto p = init;
    gated::Params At{}, Bt{};
    em_tree_loo_estep(p, At, Bt, base_only_stats);
    gated::update(p, At, Bt, init);
    return p;
  }

  void install_base() {
    discounts.set_from_gates(cfg_.p.data());
    cfg_.build_base_tables();
  }

  virtual ~ModelBase() = default;
  virtual void release_transient_rep() {}
  virtual void em_tree_loo_estep(const gated::Params& params, gated::Params& out_A, gated::Params& out_B,
                                 bool base_only_stats = false) = 0;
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
                              BigVec<Id>& out_lens) const = 0;
  virtual bool save_model(const char* path) const = 0;
  virtual uint64_t doc_start(size_t d) const = 0;

  uint64_t nonoverlapping_count(const Rule& rule, uint64_t occurrences) const {
    if (occurrences < 2 || !rule.can_overlap()) return occurrences;
    BigVec<Word> words;
    BigVec<Id> lens;
    return rewrite_flat(rule, false, words, lens);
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
  size_t n_states = 0, n_hot = 0, n_pair2 = 0, leaf_base = 0, corpus_len = 0;
  static constexpr uint32_t kOvLen = 0u, kOvCstar = 1u, kOvB1 = 2u, kOvB2 = 3u, kOvOcc = 4u, kOvTotCs = 5u;
  static inline IdxT ov_key(size_t v, uint32_t field) { return (static_cast<IdxT>(v) << kOvShift) | static_cast<IdxT>(field); }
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
  struct Positions { PackedRep<IdxT> nodes; P2BitSet pairs; };
  mutable Positions positions;
  bool transient_rep = false;
  void release_transient_rep() override {
    if (!transient_rep) return;
    positions = {};
    transient_rep = false;
    ag_trim_heap();
  }
  inline bool has_cached_rep() const { return positions.nodes.n == corpus_len && corpus_len > 0 && !flat_nodes.empty(); }

  // ---- [5.2] Root-1 Edge Metadata, Quantile Buckets & Reverse Predecessor Bitmap ----
  struct EdgeAccel {
    static constexpr unsigned kCdfBits = 20u;
    struct Root1Meta {
      uint32_t eoff = UINT32_MAX;
      uint32_t len_bkt = 0;      // 0: none; odd: (len << 1) | 1; even: (bkt_off_idx << 5) | (b_bits << 1)
      uint32_t h_off_log = 0;    // 0: not hashed; else (slot_off << 5) | cap_log for direct (tok, dst) slots
    };
    std::vector<Root1Meta> r1_meta;
    std::vector<int16_t> rev_slot;
    std::vector<uint32_t> tok_cdf;
    BigVec<uint16_t> bkt_off;
    BigVec<uint64_t> bs_rev;
    size_t r1_bs_words = 0;
    BigVec<uint8_t> r1h;  // Packed (tok, dst) slots in model edge layout (all-zero slot = empty).
    size_t r1h_stride = 0;
    EdgeMode r1h_mode = EdgeMode::Raw8;
  };
  mutable EdgeAccel ea;
  void clear_edge_accel() const { ea = EdgeAccel{}; }

  template <EdgeMode EM, typename Fn> [[gnu::always_inline]] inline void for_edges_fixed(uint64_t lo, uint64_t hi, Fn&& cb) const {
    constexpr size_t stride = size_t(edge_layout(EM).width);
    const uint8_t* ep = edges.e6.data() + stride * lo;
    for (uint64_t e = lo; e < hi; ++e, ep += stride) {
      const uint64_t raw = load_u64_unaligned(ep);
      cb(e, tok_of_packed_raw(EM, raw), dst_of_packed_raw<IdxT>(EM, raw));
    }
  }

  template <typename Fn> [[gnu::always_inline]] inline void for_flat_edges(uint64_t lo, uint64_t hi, Fn&& cb) const {
    if (__builtin_expect(edges.mode == EdgeMode::Pack20_28, 1)) return for_edges_fixed<EdgeMode::Pack20_28>(lo, hi, cb);
    if (edges.mode != EdgeMode::Raw8) {
      const auto lay = edge_layout(edges.mode);
      const uint8_t* ep = edges.e6.data() + size_t(lay.width) * lo;
      for (uint64_t e = lo; e < hi; ++e, ep += lay.width) {
        const uint64_t raw = load_u64_unaligned(ep);
        cb(e, uint32_t((raw << lay.lsh) >> lay.s_key), static_cast<IdxT>(raw & lay.dmask));
      }
      return;
    }
    for (uint64_t e = lo; e < hi; ++e) { const uint64_t td = edges.e8[e]; cb(e, EP::tok_of(td), EP::dst_of(td)); }
  }

  [[gnu::noinline]] void build_edge_accel_root1(const uint32_t* const* pieces, const IdxT* cand_root, size_t n_cands, int nt,
                              size_t max_rev_bytes = 9u << 20, bool skip_rev = false) const {
    clear_edge_accel();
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
        if (node_is_inline(size_t(r))) continue;
        uint64_t eb = 0, ee = 0;
        node_non_sep_range(size_t(r), eb, ee);
        if (eb < UINT32_MAX && ee > eb && ee - eb <= (UINT32_MAX >> 1)) ea.r1_meta[u] = {uint32_t(eb), (uint32_t(ee - eb) << 1) | 1u};
      }
    });
    if (skip_rev) return;
    build_r1_hash(nt);
    auto pick_bbits = [](uint32_t deg) -> uint32_t { return std::clamp((31u - uint32_t(__builtin_clz(deg))) - 2u, 2u, 13u); };
    std::vector<uint32_t> brows, boff;
    size_t tot_off = 0;
    for (uint32_t u = 0; u < V; ++u) {
      const uint32_t lb = ea.r1_meta[u].len_bkt, len = lb >> 1;
      if (!(lb & 1u) || len < 32u || len > 65535u) continue;
      brows.push_back(u);
      boff.push_back(uint32_t(tot_off));
      tot_off += (size_t(1) << pick_bbits(len)) + 1u;
    }
    if (!brows.empty() && tot_off < (1ULL << 27)) {
      auto* rmp = ea.r1_meta.data();
      ea.tok_cdf.resize(V);
      const uint64_t den = std::max<uint64_t>(1, tot_c1), scale = uint64_t(1) << EdgeAccel::kCdfBits;
      uint64_t acc = 0;
      for (uint32_t t = 0; t < V; ++t, acc += root_cs[t]) {
#if defined(__SIZEOF_INT128__)
        const uint64_t q = uint64_t((static_cast<unsigned __int128>(acc) << EdgeAccel::kCdfBits) / den);
#else
        const uint64_t q = acc <= (UINT64_MAX >> EdgeAccel::kCdfBits) ? ((acc << EdgeAccel::kCdfBits) / den) : scale;
#endif
        ea.tok_cdf[t] = uint32_t(std::min(scale - 1u, q));
      }
      ea.bkt_off.resize(tot_off);
      const uint32_t* cdf = ea.tok_cdf.data();
      uint16_t* bop = ea.bkt_off.data();
      parallel_for(brows.size(), worker_count(brows.size(), nt), [&](size_t lo, size_t hi, int) {
        for (size_t i = lo; i < hi; ++i) {
          const uint32_t u = brows[i], cur = boff[i];
          const uint64_t eb = rmp[u].eoff, deg = rmp[u].len_bkt >> 1;
          const uint32_t b_bits = pick_bbits(uint32_t(deg)), B = 1u << b_bits, sh = EdgeAccel::kCdfBits - b_bits;
          uint16_t* ob = bop + cur;
          uint32_t cur_b = 0;
          for_flat_edges(eb, eb + deg, [&](uint64_t e, uint32_t tok, IdxT) {
            const uint32_t bj = cdf[tok] >> sh;
            while (cur_b <= bj) ob[cur_b++] = uint16_t(e - eb);
          });
          while (cur_b <= B) ob[cur_b++] = uint16_t(deg);
          rmp[u].len_bkt = (cur << 5) | (b_bits << 1);
        }
      });
    }
    for (size_t c = 0; c < n_cands; ++c)
      if (const IdxT rw = cand_root[c]) rev_w[pieces[c][0]] += uint64_t(occ_any(rw));
    std::vector<uint32_t> elig;
    elig.reserve(V);
    for (uint32_t y = 0; y < V; ++y) if (rev_w[y]) elig.push_back(y);
    const size_t nr = std::min({elig.size(), size_t(1024), max_rev_bytes / (bsw * 8u)});
    if (!nr) return;
    std::partial_sort(elig.begin(), elig.begin() + ptrdiff_t(nr), elig.end(), [&](uint32_t a, uint32_t b) { return rev_w[a] > rev_w[b]; });
    for (size_t s = 0; s < nr; ++s) ea.rev_slot[elig[s]] = int16_t(s);
    ea.bs_rev.assign(nr * bsw, 0ULL);
    const int16_t* rslot = ea.rev_slot.data();
    uint64_t* bsr = ea.bs_rev.data();
    parallel_dynamic(bsw, 8, nt, [&](size_t w_lo, size_t w_hi) {
      for (size_t uw = w_lo; uw < w_hi; ++uw)
        for (uint32_t u = uint32_t(uw << 6), u_end = std::min(V, u + 64u); u < u_end; ++u) {
          const IdxT r = root_trans[u];
          if (!r) continue;
          const uint64_t ubit = 1ULL << (u & 63u);
          auto set_tok = [&](uint32_t t) { if (const int16_t s = rslot[t]; s >= 0) bsr[size_t(s) * bsw + uw] |= ubit; };
          auto mark_pos = [&](size_t p) { if (p < corpus_len) if (const uint32_t t = corpus_at(p); t < V) set_tok(t); };
          if (size_t(r) < n_states) for_non_sep_edges(r, [&](uint32_t tok, IdxT) { set_tok(tok); });
          else if (is_p2(r)) { const auto& pr = p2_of(r); mark_pos(size_t(pr.p0) + 1); mark_pos(size_t(pr.p1) + 1); }
          else mark_pos(leaf_pos_of(r) + 1);
        }
    });
  }

  static inline uint32_t r1h_home(uint32_t eoff, uint32_t y, uint32_t cap_log) {
    uint64_t h = (uint64_t(y) * 0x9E3779B97F4A7C15ULL) ^ (uint64_t(eoff) * 0xBF58476D1CE4E5B9ULL);
    h ^= h >> 31;
    return uint32_t(h >> (64u - cap_log));
  }

  // Direct open-addressed (tok -> dst) tables for the highest-degree root-1 states (capped slot budget).
  [[gnu::noinline]] void build_r1_hash(int nt) const {
    constexpr uint32_t kMinDeg = 16u, kMaxLog = 20u;
    constexpr size_t kMaxSlots = size_t(12) << 20;
    struct HRow { uint32_t u, deg, log, off; };
    std::vector<HRow> rows;
    for (uint32_t u = 0; u < V; ++u) {
      const auto& mt = ea.r1_meta[u];
      const uint32_t deg = mt.len_bkt >> 1;
      if (!mt.len_bkt || deg < kMinDeg) continue;
      const uint64_t need = uint64_t(deg) + (uint64_t(deg) + 1u) / 2u;
      const uint32_t lg = std::max<uint32_t>(5u, uint32_t(64u - __builtin_clzll(need - 1u)));
      if (lg <= kMaxLog) rows.push_back({u, deg, lg, 0u});
    }
    std::stable_sort(rows.begin(), rows.end(), [](const HRow& a, const HRow& b) { return a.deg > b.deg; });
    size_t off = 0, kept = 0;
    for (; kept < rows.size(); ++kept) {
      const size_t cap = size_t(1) << rows[kept].log;
      if (off + cap > kMaxSlots) break;
      rows[kept].off = uint32_t(off);
      off += cap;
    }
    if (!kept) return;
    const EdgeMode em = edges.mode;
    const size_t stride = em == EdgeMode::Raw8 ? 8u : size_t(edge_byte_width(em));
    ea.r1h_mode = em;
    ea.r1h_stride = stride;
    ea.r1h.assign(off * stride + 8u, uint8_t(0));
    auto* hmp = ea.r1_meta.data();
    for (size_t i = 0; i < kept; ++i) hmp[rows[i].u].h_off_log = (rows[i].off << 5) | rows[i].log;
    uint8_t* base = ea.r1h.data();
    parallel_for(kept, worker_count(kept, nt), [&](size_t lo_i, size_t hi_i, int) {
      for (size_t i = lo_i; i < hi_i; ++i) {
        const HRow& r = rows[i];
        const uint32_t eoff = hmp[r.u].eoff, mask = (1u << r.log) - 1u;
        for_flat_edges(eoff, uint64_t(eoff) + r.deg, [&](uint64_t, uint32_t tok, IdxT dst) {
          if (!dst) return;
          for (uint32_t s = r1h_home(eoff, tok, r.log), pr = 0; pr <= mask; ++pr, s = (s + 1u) & mask) {
            uint8_t* sp = base + (size_t(r.off) + s) * stride;
            if (em == EdgeMode::Raw8) {
              if (!load_u64_unaligned(sp)) { const uint64_t v = EP::pack(tok, dst); std::memcpy(sp, &v, 8); break; }
            } else if (!load_packed_edge(em, sp, 0)) {
              store_packed_edge(em, sp, 0, pack_packed_edge(em, tok, uint64_t(dst)));
              break;
            }
          }
        });
      }
    });
  }

  template <EdgeMode EM>
  [[gnu::always_inline]] inline IdxT r1h_probe(const uint8_t* base, uint32_t slot_off, uint32_t eoff, uint32_t cap_log, uint32_t y) const {
    constexpr size_t stride = (EM == EdgeMode::Raw8) ? 8u : size_t(edge_layout(EM).width);
    const uint32_t mask = (1u << cap_log) - 1u;
    const uint8_t* row = base + size_t(slot_off) * stride;
    for (uint32_t s = r1h_home(eoff, y, cap_log), pr = 0; pr <= mask; ++pr, s = (s + 1u) & mask) {
      const uint64_t raw = load_u64_unaligned(row + size_t(s) * stride);
      if constexpr (EM == EdgeMode::Raw8) {
        if (!raw) return IdxT(0);
        if (EP::tok_of(raw) == y) return EP::dst_of(raw);
      } else {
        constexpr auto lay = edge_layout(EM);
        const uint64_t pk = raw & lay.vmask;
        if (!pk) return IdxT(0);
        if (uint32_t((pk << lay.lsh) >> lay.s_key) == y) return static_cast<IdxT>(pk & lay.dmask);
      }
    }
    return IdxT(0);
  }

  [[gnu::always_inline]] inline IdxT ea_r1_hash(const typename EdgeAccel::Root1Meta& mt, uint32_t y) const {
    const uint32_t slot_off = mt.h_off_log >> 5, cap_log = mt.h_off_log & 31u;
    const uint8_t* base = ea.r1h.data();
    return dispatch_edge_mode(ea.r1h_mode, [&](auto t) { return r1h_probe<decltype(t)::value>(base, slot_off, mt.eoff, cap_log, y); });
  }

  inline const uint16_t* r1_bkt_ptr(const typename EdgeAccel::Root1Meta& mt, uint32_t y) const {
    return ea.bkt_off.data() + (mt.len_bkt >> 5) + (ea.tok_cdf[y] >> (EdgeAccel::kCdfBits - ((mt.len_bkt >> 1) & 15u)));
  }
  inline int16_t ea_rev_slot(uint32_t y) const { return (y < V && !ea.rev_slot.empty()) ? ea.rev_slot[y] : int16_t(-1); }
  inline const uint64_t* ea_rev_row(int16_t rs) const { return ea.bs_rev.data() + size_t(rs) * ea.r1_bs_words; }
  inline const uint64_t* ea_rev_bits_for(uint32_t y) const {
    const int16_t rs = ea_rev_slot(y);
    return rs >= 0 ? ea_rev_row(rs) : nullptr;
  }
  inline bool r1_range(uint32_t u, uint32_t y, uint64_t& lo, uint64_t& hi) const {
    const auto& mt = ea.r1_meta[u];
    if (!mt.len_bkt) return false;
    lo = uint64_t(mt.eoff);
    if (mt.len_bkt & 1u) hi = lo + (mt.len_bkt >> 1);
    else { const uint16_t* bp = r1_bkt_ptr(mt, y); hi = lo + bp[1]; lo += bp[0]; }
    return true;
  }
  inline void ea_prefetch_r1(uint32_t u, uint32_t y) const {
    if (u >= V || y >= V) return;
    if (const int16_t rs = ea.rev_slot[y]; rs >= 0) __builtin_prefetch(ea_rev_row(rs) + (u >> 6), 0, 1);
    const auto& mt = ea.r1_meta[u];
    if (!mt.len_bkt) return;
    if (mt.h_off_log) {
      const uint32_t home = r1h_home(mt.eoff, y, mt.h_off_log & 31u);
      __builtin_prefetch(ea.r1h.data() + (size_t(mt.h_off_log >> 5) + home) * ea.r1h_stride, 0, 1);
      return;
    }
    if (!(mt.len_bkt & 1u)) { __builtin_prefetch(r1_bkt_ptr(mt, y), 0, 1); return; }
    const uint64_t mid = uint64_t(mt.eoff) + EdgeStore<IdxT>::first_probe(mt.len_bkt >> 1);
    __builtin_prefetch(edges.mode == EdgeMode::Raw8 ? reinterpret_cast<const uint8_t*>(edges.e8.data() + mid)
                                                    : edges.e6.data() + edge_byte_width(edges.mode) * mid, 0, 1);
  }
  inline bool ea_may_have_r1(uint32_t u, uint32_t y) const {
    const int16_t rs = u < V ? ea_rev_slot(y) : int16_t(-1);
    return rs < 0 || ((ea_rev_row(rs)[u >> 6] >> (u & 63)) & 1ULL);
  }
  inline uint64_t ea_slot_r1(uint32_t u, IdxT v_u, uint32_t y, IdxT* out_dst) const {
    if (u < V && y < V) {
      if (!ea_may_have_r1(u, y)) return UINT64_MAX;
      uint64_t lo = 0, hi = 0;
      if (r1_range(u, y, lo, hi)) return lo >= hi ? UINT64_MAX : find_flat_range(lo, hi, y, out_dst);
    }
    return find_edge_packed(v_u, y, out_dst);
  }
  inline IdxT ea_trans_r1(uint32_t u, IdxT v_u, uint32_t y) const {
    if (u < V && y < V) {
      const auto& mt = ea.r1_meta[u];
      if (mt.h_off_log) return ea_may_have_r1(u, y) ? ea_r1_hash(mt, y) : IdxT(0);
    }
    IdxT dst = 0;
    return ea_slot_r1(u, v_u, y, &dst) == UINT64_MAX ? IdxT(0) : dst;
  }
  inline uint64_t find_flat_range(uint64_t lo, uint64_t hi, uint32_t w, IdxT* out_dst = nullptr) const {
    if (__builtin_expect(edges.mode == EdgeMode::Pack20_28, 1)) return EdgeStore<IdxT>::template find_impl<EdgeMode::Pack20_28, true>(edges.e6.data(), nullptr, lo, hi, w, out_dst);
    if (edges.mode == EdgeMode::Pack10_30) return EdgeStore<IdxT>::template find_impl<EdgeMode::Pack10_30, true>(edges.e6.data(), nullptr, lo, hi, w, out_dst);
    return edges.find_range(lo, hi, w, out_dst);
  }

  inline uint32_t corpus_at(size_t pos) const { return corpus.at(pos); }
  [[gnu::always_inline]] inline bool leaf_follows(size_t pos, uint32_t w) const { return pos + 1 < corpus_len && corpus_at(pos + 1) == w; }
  [[gnu::always_inline]] inline std::pair<bool, bool> p2_follows(size_t pa, size_t pb, uint32_t w) const { return {leaf_follows(pa, w), leaf_follows(pb, w)}; }
  inline bool slice_equals(size_t beg, const uint32_t* doc, uint32_t L) const { return corpus.equals_u32(beg, doc, L); }

  inline const uint32_t* doc_view(size_t beg, size_t end, std::vector<uint32_t>& buf) const {
    const size_t L = end - beg;
    buf.resize(L);
    corpus.copy_to_u32(beg, L, buf.data());
    if (mmap_file.addr && std::any_of(buf.begin(), buf.end(), [&](uint32_t w) { return w >= V; }))
      throw std::invalid_argument("token exceeds vocabulary");
    return buf.data();
  }

  inline uint64_t doc_start(size_t d) const override { return uint64_t(doc_starts[d]); }
  template <typename DocId = size_t>
  std::vector<DocId> sorted_docs(uint32_t min_len = 1u, bool check_mmap_oob = false) const {
    std::vector<DocId> dorder;
    dorder.reserve(n_docs);
    for (size_t d = 0; d < n_docs; ++d) {
      const size_t beg = size_t(doc_starts[d]) + 1, end = doc_starts[d + 1];
      if (end >= beg + min_len) dorder.push_back(DocId(d));
      else if (check_mmap_oob && end == beg + 1 && mmap_file.addr && corpus_at(beg) >= V)
        throw std::invalid_argument("token exceeds vocabulary");
    }
    std::sort(dorder.begin(), dorder.end(), [&](size_t a, size_t b) {
      const size_t la = size_t(doc_starts[a + 1] - doc_starts[a]), lb = size_t(doc_starts[b + 1] - doc_starts[b]);
      return la != lb ? la > lb : a < b;
    });
    return dorder;
  }

  // ---- [5.3] Node/Edge Accessors (Flat24/32W, Cold12/16W, Pair2, Leaf) ----
  static constexpr unsigned kLinkLoBits = 32;
  static constexpr uint64_t kLinkLoMask = (1ULL << kLinkLoBits) - 1;
  // Cold-header bit layout (ColdNode16W::meta vs ColdNode12::w1), shared by decoding below and repack encoding.
  static constexpr uint32_t kCLenSh = kIsWide ? 22u : 24u, kCLenMask = kIsWide ? 0xFFu : 0x7Fu;
  static constexpr uint32_t kCOccSh = kIsWide ? 16u : 20u, kCCsSh = kIsWide ? 10u : 16u, kCFieldMask = kIsWide ? 0x3Fu : 0xFu;
  static constexpr uint32_t kCDegSh = kIsWide ? 4u : 11u, kCSepBit = kIsWide ? (1u << 30) : (1u << 15);
  static constexpr uint32_t kHotOccCut = kIsWide ? 64u : 32u, kMidOccCut = kIsWide ? 16u : 6u;
  template <typename Node> static constexpr bool kIsColdNode = std::is_same_v<std::decay_t<Node>, ColdT>;

  [[gnu::always_inline]] static inline uint32_t cold_hdr(const ColdT& cn) { if constexpr (kIsWide) return cn.meta; else return cn.w1; }
  [[gnu::always_inline]] static inline uint32_t cold_is_inl(const ColdT& cn) { return cold_hdr(cn) >> 31; }
  [[gnu::always_inline]] static inline uint32_t cold_has_sep(const ColdT& cn) { return uint32_t((cold_hdr(cn) & kCSepBit) != 0u); }
  [[gnu::always_inline]] static inline uint32_t cold_len(const ColdT& cn) { return ((cold_hdr(cn) >> kCLenSh) & kCLenMask) + 1u; }
  [[gnu::always_inline]] static inline uint32_t cold_occ(const ColdT& cn) { return (cold_hdr(cn) >> kCOccSh) & kCFieldMask; }
  [[gnu::always_inline]] static inline uint32_t cold_cstar(const ColdT& cn) { return (cold_hdr(cn) >> kCCsSh) & kCFieldMask; }
  [[gnu::always_inline]] static inline uint32_t cold_edge_cnt(const ColdT& cn) { return (cold_hdr(cn) >> kCDegSh) & kCFieldMask; }
  [[gnu::always_inline]] static inline uint32_t cold_tot_cs(const ColdT& cn) {
    if (cold_is_inl(cn)) return cold_cstar(cn);
    if constexpr (kIsWide) return uint32_t(cn.full.tot_cs); else return (cn.w1 >> 7) & 0xFu;
  }
  [[gnu::always_inline]] static inline uint32_t cold_b1(const ColdT& cn) { if constexpr (kIsWide) return uint32_t(cn.full.b1); else return (cn.w1 >> 4) & 7u; }
  [[gnu::always_inline]] static inline uint32_t cold_b2(const ColdT& cn) { if constexpr (kIsWide) return uint32_t(cn.full.b2); else return (cn.w1 >> 1) & 7u; }
  [[gnu::always_inline]] inline uint64_t cold_edge_lo(size_t ci, const ColdT& cn) const {
    if constexpr (kIsWide) return cold_edge_base[ci >> kColdBlkShift] + uint64_t(cn.full.edge_off);
    else { (void)ci; return uint64_t(cn.w0); }
  }

  // Whether a flat node fits its cold encoding; thresholds derive from the cold field widths above.
  static inline bool cold_eligible(const FlatNode<IdxT>& fv, size_t deg) {
    constexpr uint32_t kCB = kIsWide ? 255u : 7u, kCTot = kIsWide ? 65535u : 15u;
    const uint32_t len = fv.len16, occ = fv.occ_flags & 0x3FFFFFFFu, cs = fv.cstar16;
    if (len < 2u || len > kCLenMask + 1u || occ < 3u || occ > kCFieldMask || cs < 1u || cs > occ) return false;
    const bool inl = flat_is_inl(fv) != 0u;
    const uint32_t tot = [&] { if constexpr (kIsWide) return fv.tot_cs32; else return inl ? uint32_t(fv.inl.tot_cs16) : fv.full.tot_cs; }();
    if (inl) return !flat_has_sep(fv) && deg == 0u && tot == cs;
    return deg <= kCFieldMask && tot <= kCTot && fv.full.b1_16 <= kCB && fv.full.b2_16 <= kCB;
  }

  // Encode a flat node (link and inline raw already remapped) into its cold representation.
  static inline ColdT encode_cold(const FlatNode<IdxT>& node, uint32_t deg, uint64_t eb_new,
                                  [[maybe_unused]] uint64_t cb_lo, uint64_t inl_raw) {
    const uint32_t inl = flat_is_inl(node), hs = flat_has_sep(node);
    const uint32_t hdr = ((node.len16 - 1u) << kCLenSh) | ((node.occ_flags & 0x3FFFFFFFu) << kCOccSh) | (uint32_t(node.cstar16) << kCCsSh);
    ColdT cn{};
    if constexpr (kIsWide) {
      cn.link_p1 = node.link_p1;
      cn.meta = (inl << 31) | (hs << 30) | hdr | (deg << 4);
      if (inl) cn.inline_td = inl_raw;
      else {
        if (eb_new < cb_lo || (eb_new - cb_lo) > UINT32_MAX) throw std::overflow_error("cold_edge_off overflow");
        cn.full.edge_off = uint32_t(eb_new - cb_lo);
        cn.full.tot_cs = uint16_t(node.tot_cs32);
        cn.full.b1 = uint8_t(node.full.b1_16);
        cn.full.b2 = uint8_t(node.full.b2_16);
      }
    } else {
      cn.link = node.link;
      cn.w0 = inl ? uint32_t(inl_raw) : uint32_t(eb_new);
      cn.w1 = inl ? (0x80000000u | hdr | uint32_t((inl_raw >> 32) & 0xFFFFu))
                  : (hdr | (hs << 15) | (deg << 11) | (node.full.tot_cs << 7) | (uint32_t(node.full.b1_16) << 4) | (uint32_t(node.full.b2_16) << 1));
    }
    return cn;
  }

  [[gnu::always_inline]] static inline uint32_t flat_has_sep(const FlatNode<IdxT>& fv) { return fv.occ_flags >> 31; }
  [[gnu::always_inline]] static inline uint32_t flat_is_inl(const FlatNode<IdxT>& fv) { return (fv.occ_flags >> 30) & 1u; }
  template <typename Node> [[gnu::always_inline]] static inline uint32_t node_is_inl(const Node& nd) { if constexpr (kIsColdNode<Node>) return cold_is_inl(nd); else return flat_is_inl(nd); }
  template <typename Node> [[gnu::always_inline]] static inline uint32_t node_has_sep(const Node& nd) { if constexpr (kIsColdNode<Node>) return cold_has_sep(nd); else return flat_has_sep(nd); }
  template <typename Node> [[gnu::always_inline]] inline LinkT link_at(size_t v, const Node& node) const {
    if constexpr (kIsWide) return LinkT(((link_hi.empty() ? 0ULL : uint64_t(link_hi[v])) << kLinkLoBits) | node.link_p1) - 1;
    else return node.link;
  }
  [[gnu::always_inline]] static inline void set_flat_link(FlatNode<IdxT>& fv, LinkT lk) {
    if constexpr (kIsWide) fv.link_p1 = uint32_t(uint64_t(lk + 1) & kLinkLoMask); else fv.link = lk;
  }

  // Single hot/cold dispatch for node-level accessors; fn(node, v) runs with the concrete node type.
  template <typename Fn> [[gnu::always_inline]] inline decltype(auto) with_node(size_t v, Fn&& fn) const {
    if (v < n_hot) return fn(flat_nodes[v], v);
    return fn(cold_nodes[v - n_hot], v);
  }
  template <typename Node> [[gnu::always_inline]] inline uint64_t node_edge_lo(size_t v, const Node& nd) const {
    if constexpr (kIsColdNode<Node>) return cold_edge_lo(v - n_hot, nd); else return uint64_t(nd.edge_begin);
  }
  template <typename Node> [[gnu::always_inline]] inline uint64_t node_edge_hi(size_t v, const Node& nd) const {
    if constexpr (kIsColdNode<Node>) return cold_edge_lo(v - n_hot, nd) + cold_edge_cnt(nd);
    else return uint64_t(flat_nodes[v + 1].edge_begin);
  }

  // Inline edges use EdgePack for wide indices and the model's packed layout for narrow indices.
  template <typename Node> [[gnu::always_inline]] static inline uint64_t inl_raw(const Node& nd) {
    if constexpr (kIsWide) return nd.inline_td;
    else if constexpr (kIsColdNode<Node>) return uint64_t(nd.w0) | (uint64_t(nd.w1) << 32);
    else return load_u64_unaligned(nd.inl.edge6);
  }
  [[gnu::always_inline]] inline uint32_t inl_raw_tok(uint64_t raw) const {
    if constexpr (kIsWide) return EP::tok_of(raw); else return tok_of_packed_raw(edges.mode, raw);
  }
  [[gnu::always_inline]] inline IdxT inl_raw_dst(uint64_t raw) const {
    if constexpr (kIsWide) return EP::dst_of(raw); else return dst_of_packed_raw<IdxT>(edges.mode, raw);
  }
  template <typename Node> [[gnu::always_inline]] inline uint32_t inl_tok(const Node& nd) const { return inl_raw_tok(inl_raw(nd)); }
  template <typename Node> [[gnu::always_inline]] inline IdxT inl_dst(const Node& nd) const { return inl_raw_dst(inl_raw(nd)); }
  template <EdgeSpec ES> [[gnu::always_inline]] inline IdxT inl_match(uint64_t raw, uint32_t w) const {
    if constexpr (kIsWide) return EP::tok_of(raw) == w ? EP::dst_of(raw) : IdxT(0);
    else {
      constexpr EdgeMode EM = ES == EdgeSpec::Pack20_28 ? EdgeMode::Pack20_28
                            : (ES == EdgeSpec::Pack10_30 ? EdgeMode::Pack10_30 : EdgeMode::Raw8);
      const EdgeMode em = ES == EdgeSpec::Runtime ? edges.mode : EM;
      return tok_of_packed_raw(em, raw) == w ? dst_of_packed_raw<IdxT>(em, raw) : IdxT(0);
    }
  }
  template <EdgeSpec ES, typename Node> [[gnu::always_inline]] inline IdxT inl_trans(const Node& nd, uint32_t w) const { return inl_match<ES>(inl_raw(nd), w); }

  [[gnu::always_inline]] inline void prefetch_node(size_t v) const {
    __builtin_prefetch(v < n_hot ? static_cast<const void*>(flat_nodes.data() + v) : static_cast<const void*>(cold_nodes.data() + (v - n_hot)), 0, 1);
  }
  [[gnu::always_inline]] inline void prefetch_node_range(size_t v) const {
    const bool hot = v < n_hot;
    const char* p0 = hot ? reinterpret_cast<const char*>(flat_nodes.data() + v) : reinterpret_cast<const char*>(cold_nodes.data() + (v - n_hot));
    __builtin_prefetch(p0, 0, 1);
    __builtin_prefetch(p0 + (hot ? sizeof(FlatNode<IdxT>) : 0u), 0, 1);
  }
  [[gnu::always_inline]] static inline uint32_t sat_u32(uint64_t x) { if constexpr (kIsWide) return x > UINT32_MAX ? UINT32_MAX : uint32_t(x); else return uint32_t(x); }
  [[gnu::always_inline]] inline uint32_t ov16(uint16_t x, size_t v, uint32_t fid) const { return __builtin_expect(x != 0xFFFFu, 1) ? uint32_t(x) : uint32_t(ov_get(v, fid)); }
  [[gnu::always_inline]] inline uint32_t len16_or_ov(uint16_t x, size_t v) const { return __builtin_expect(x != 0xFFFFu, 1) ? uint32_t(x) : sat_u32(uint64_t(ov_get(v, kOvLen))); }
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

  [[gnu::always_inline]] inline LinkT node_link(size_t v) const { return with_node(v, [&](const auto& nd, size_t i) __attribute__((always_inline)) { return link_at(i, nd); }); }
  [[gnu::always_inline]] inline LinkT flat_len(size_t v) const {
    return with_node(v, [&](const auto& nd, size_t i) __attribute__((always_inline)) -> LinkT {
      if constexpr (kIsColdNode<decltype(nd)>) return LinkT(cold_len(nd));
      else { const uint16_t x = nd.len16; return __builtin_expect(x != 0xFFFFu, 1) ? LinkT(x) : LinkT(ov_get(i, kOvLen)); }
    });
  }
  [[gnu::always_inline]] inline LinkT node_len(size_t v) const { return flat_len(v); }
  [[gnu::always_inline]] inline uint32_t context_len(size_t v) const { return sat_u32(uint64_t(flat_len(v))); }
  [[gnu::always_inline]] inline void node_link_and_len(size_t v, IdxT& out_link, uint32_t& out_len) const {
    with_node(v, [&](const auto& nd, size_t i) __attribute__((always_inline)) {
      out_link = static_cast<IdxT>(link_at(i, nd));
      out_len = [&] { if constexpr (kIsColdNode<decltype(nd)>) return cold_len(nd); else return len16_or_ov(nd.len16, i); }();
    });
  }
  [[gnu::always_inline]] inline IdxT node_occ(size_t v) const {
    return with_node(v, [&](const auto& nd, size_t i) __attribute__((always_inline)) -> IdxT { if constexpr (kIsColdNode<decltype(nd)>) return static_cast<IdxT>(cold_occ(nd)); else return hot_occ(i); });
  }
  [[gnu::always_inline]] inline uint32_t node_cstar(size_t v) const {
    return with_node(v, [&](const auto& nd, size_t i) __attribute__((always_inline)) { if constexpr (kIsColdNode<decltype(nd)>) return cold_cstar(nd); else return ov16(nd.cstar16, i, kOvCstar); });
  }
  [[gnu::always_inline]] inline IdxT node_tot_cs(size_t v) const {
    return with_node(v, [&](const auto& nd, size_t i) __attribute__((always_inline)) -> IdxT { if constexpr (kIsColdNode<decltype(nd)>) return static_cast<IdxT>(cold_tot_cs(nd)); else return hot_tot_cs(i); });
  }
  [[gnu::always_inline]] inline uint32_t node_is_inline(size_t v) const { return with_node(v, [&](const auto& nd, size_t) __attribute__((always_inline)) { return node_is_inl(nd); }); }
  [[gnu::always_inline]] inline uint32_t node_inline_tok(size_t v) const { return with_node(v, [&](const auto& nd, size_t) __attribute__((always_inline)) { return inl_tok(nd); }); }
  [[gnu::always_inline]] inline IdxT node_inline_dst(size_t v) const { return with_node(v, [&](const auto& nd, size_t) __attribute__((always_inline)) { return inl_dst(nd); }); }
  [[gnu::always_inline]] inline void node_edge_range_t(size_t v, uint64_t& lo, uint64_t& hi, bool sub_sep) const {
    with_node(v, [&](const auto& nd, size_t i) __attribute__((always_inline)) {
      lo = node_edge_lo(i, nd);
      hi = node_edge_hi(i, nd) - (sub_sep ? uint64_t(node_has_sep(nd)) : 0ULL);
    });
  }
  [[gnu::always_inline]] inline void node_edge_range(size_t v, uint64_t& lo, uint64_t& hi) const { node_edge_range_t(v, lo, hi, false); }
  [[gnu::always_inline]] inline void node_non_sep_range(size_t v, uint64_t& lo, uint64_t& hi) const { node_edge_range_t(v, lo, hi, true); }
  [[gnu::always_inline]] static inline DiscountBuckets inline_cont_buckets(uint64_t tot) { return {uint32_t(tot == 1ULL), uint32_t(tot == 2ULL), uint32_t(tot >= 3ULL)}; }
  [[gnu::always_inline]] inline uint32_t deg_non_sep(IdxT v) const {
    return with_node(size_t(v), [&](const auto& nd, size_t i) __attribute__((always_inline)) -> uint32_t {
      return node_is_inl(nd) ? 1u : uint32_t(node_edge_hi(i, nd) - node_edge_lo(i, nd)) - node_has_sep(nd);
    });
  }
  [[gnu::always_inline]] inline std::pair<uint32_t, uint32_t> node_b12(size_t v) const {
    if (node_is_inline(v)) { const auto b = inline_cont_buckets(uint64_t(node_tot_cs(v))); return {b.twice, b.three_plus}; }
    return with_node(v, [&](const auto& nd, size_t i) __attribute__((always_inline)) -> std::pair<uint32_t, uint32_t> {
      if constexpr (kIsColdNode<decltype(nd)>) return {cold_b1(nd), cold_b2(nd)};
      else return {ov16(nd.full.b1_16, i, kOvB1), ov16(nd.full.b2_16, i, kOvB2)};
    });
  }
  inline IdxT occ_any(IdxT dst) const { return size_t(dst) < n_states ? node_occ(size_t(dst)) : (size_t(dst) < leaf_base ? IdxT(2) : IdxT(1)); }
  inline IdxT sep_dst(IdxT v) const {
    return with_node(size_t(v), [&](const auto& nd, size_t i) __attribute__((always_inline)) -> IdxT {
      const bool sep = kIsColdNode<decltype(nd)> ? (!node_is_inl(nd) && node_has_sep(nd)) : (node_has_sep(nd) != 0u);
      return sep ? edges.dst_at(size_t(node_edge_hi(i, nd)) - 1) : IdxT(0);
    });
  }
  template <typename Fn> inline void for_non_sep_edges(IdxT v, Fn&& fn) const {
    if (node_is_inline(size_t(v))) { fn(node_inline_tok(size_t(v)), node_inline_dst(size_t(v))); return; }
    uint64_t lo = 0, hi = 0;
    node_non_sep_range(size_t(v), lo, hi);
    for_flat_edges(lo, hi, [&](uint64_t, uint32_t tok, IdxT dst) { fn(tok, dst); });
  }
  template <EdgeMode EM> inline IdxT trans_em(IdxT v, uint32_t w) const {
    if (v == 0) return root_trans[w];
    return with_node(size_t(v), [&](const auto& nd, size_t i) __attribute__((always_inline)) -> IdxT {
      if (node_is_inl(nd)) {
        const uint64_t raw = inl_raw(nd);
        if constexpr (kIsWide) return EP::tok_of(raw) == w ? EP::dst_of(raw) : IdxT(0);
        else return tok_of_packed_raw(EM, raw) == w ? dst_of_packed_raw<IdxT>(EM, raw) : IdxT(0);
      }
      return edges.template find_dst_em<EM>(node_edge_lo(i, nd), node_edge_hi(i, nd), w);
    });
  }
  template <EdgeSpec ES> inline IdxT trans_spec(IdxT v, uint32_t w) const {
    if (v == 0) return root_trans[w];
    return with_node(size_t(v), [&](const auto& nd, size_t i) __attribute__((always_inline)) -> IdxT {
      if (node_is_inl(nd)) return inl_trans<ES>(nd, w);
      return edges.template find_dst_spec<ES>(node_edge_lo(i, nd), node_edge_hi(i, nd), w);
    });
  }
  [[gnu::always_inline]] inline IdxT clamp_len_flat(IdxT nd, uint32_t len) const {
    if (nd == 0 || size_t(nd) >= n_states || flat_len(size_t(nd)) <= LinkT(len)) return nd;
    while (nd != 0) { const IdxT lk = static_cast<IdxT>(node_link(size_t(nd))); if (flat_len(size_t(lk)) < LinkT(len)) break; nd = lk; }
    return nd;
  }
  inline uint32_t cstar_at_noloo(LinkT k, IdxT dst) const { return Statistics<false>{*this, nullptr}.cstar_at(k, dst, nullptr); }
  inline uint64_t eoff(size_t v) const {
    if (v > n_hot) {
      for (size_t k = v; k < n_states; ++k) if (!cold_is_inl(cold_nodes[k - n_hot])) return cold_edge_lo(k - n_hot, cold_nodes[k - n_hot]);
      return uint64_t(edges.size());
    }
    return uint64_t(flat_nodes[v].edge_begin);
  }
  inline IdxT edst(size_t e) const { return edges.dst_at(e); }
  [[gnu::always_inline]] static inline uint64_t match_inline_slot(size_t v, uint32_t tok, IdxT dst, uint32_t w, IdxT* out_dst) {
    if (tok != w) return UINT64_MAX;
    if (out_dst) *out_dst = dst;
    return kInlineSlotFlag | uint64_t(v);
  }
  inline IdxT edst_slot(uint64_t es) const { return (es & kInlineSlotFlag) ? node_inline_dst(size_t(es & ~kInlineSlotFlag)) : edst(size_t(es)); }
  inline uint64_t find_edge_packed(IdxT v, uint32_t w, IdxT* out_dst = nullptr) const {
    return with_node(size_t(v), [&](const auto& nd, size_t i) __attribute__((always_inline)) -> uint64_t {
      if (node_is_inl(nd)) { const uint64_t raw = inl_raw(nd); return match_inline_slot(i, inl_raw_tok(raw), inl_raw_dst(raw), w, out_dst); }
      const uint64_t lo = node_edge_lo(i, nd), hi = node_edge_hi(i, nd);
      return lo >= hi ? UINT64_MAX : find_flat_range(lo, hi, w, out_dst);
    });
  }
  inline uint64_t edge_slot(IdxT v, uint32_t w) const { return find_edge_packed(v, w, nullptr); }
  inline IdxT trans(IdxT v, uint32_t w) const { return trans_flat(v, w); }
  inline IdxT trans_flat(IdxT v, uint32_t w) const {
    if (v == 0) return root_trans[w];
    IdxT d = 0;
    return find_edge_packed(v, w, &d) == UINT64_MAX ? IdxT(0) : d;
  }

  template <EdgeSpec ES> inline uint32_t doc_leaf_from_t(const uint32_t* doc, uint32_t len) const {
    if (len && root_cs[doc[0]] == root_occ[doc[0]]) return 0u;
    IdxT v = root_trans[V];
    if (!v || size_t(v) >= n_states) return 0u;
    for (uint32_t i = 0; i < len; ++i) {
      v = trans_spec<ES>(v, doc[i]);
      if (size_t(v) >= leaf_base) return i;
      if (size_t(v) >= n_states) {
        const auto& pr = p2_of(v);
        size_t pa = size_t(pr.p0), pb = size_t(pr.p1);
        for (uint32_t j = i + 1; j < len; ++j, ++pa, ++pb) {
          const auto [ma, mb] = p2_follows(pa, pb, doc[j]);
          if (!ma || !mb) return j;
        }
        return UINT32_MAX;
      }
    }
    return UINT32_MAX;
  }

  inline double empirical_base(double count, double total) const { return empirical_base_v(count, total, V); }
  inline double continuation_base(uint32_t count, uint64_t total) const { return continuation_base_v(count, total, V); }

  // ---- [5.4] Document Exclusion Table (ExclNode, ExclTable), Statistics, Hit & Cursor ----
  static constexpr IdxT kNoPar = std::numeric_limits<IdxT>::max();
  struct ExclDeadEdge { uint32_t tok; int32_t next; };
  struct ExclCstarEdge { uint32_t tok : 24, bef_bk : 4, aft_bk : 4; int32_t next; };  // kMaxVocab bounds token IDs.

  struct ExclNode {
    uint32_t occ_e = 0, d_cstar = 0, any_i = UINT32_MAX, cstar = 0;
    // Once counts are propagated, the reverse pass stores the nearest live row and parent depth.
    union { IdxT occ_full; uint32_t live_vi; };
    LinkT tot_cs_loo = 0;
    uint32_t len = 0, parent_vi = UINT32_MAX;
    union { uint32_t children = 0; uint32_t parent_len; };
    int32_t deg_loo = 0, b0_loo = 0, b1_loo = 0, b2_loo = 0, cstar_head = -1;
    // Nearest strict ancestor with occ_e > 1 (filled only when TrackLists == false, where dead_head is unused).
    union { int32_t dead_head = -1; uint32_t near_act; };
    uint8_t dead = 0, is_inl = 0;
  };

  struct DocCounts {
    std::vector<uint32_t> direct, used;
    FlatMap<uint32_t, 128> sparse;
    explicit DocCounts(uint32_t vocab) : direct(vocab <= doc_cache::kDirectVMax ? vocab : 0u) {}
    void clear() {
      for (uint32_t w : used) direct[w] = 0;
      used.clear();
      if (sparse.cnt) sparse.clear();
    }
    uint32_t get(uint32_t w) const { return w < direct.size() ? direct[w] : sparse.get(w); }
    uint32_t& upsert(uint32_t w) {
      if (w >= direct.size()) return sparse.upsert(w);
      if (!direct[w]) used.push_back(w);
      return direct[w];
    }
    void add_doc(const uint32_t* doc, uint32_t length) { for (uint32_t i = 0; i < length; ++i) ++upsert(doc[i]); }
  };

  struct ExclTable {
    struct RawEdge { uint32_t tok, cnt, next; };
    struct RawNode {
      uint32_t eff_e = 0, tok0 = UINT32_MAX, cnt0 = 0, edge_head = kNone32;
      mutable DiscountBuckets top_buckets{};
      mutable uint32_t full_total = 0;
      mutable bool buckets_cached = false;
      uint8_t degree = 0;
    };
    GenFlatMap<IdxT> node_idx;
    BigVec<ExclNode> nodes;
    BigVec<IdxT> node_keys;
    BigVec<uint32_t> queue, rep_vi, p2_l2;
    BigVec<ExclDeadEdge> dead_edges;
    BigVec<ExclCstarEdge> cstar_edges;
    DocCounts uni;  // Raw counts at order 1; otherwise corrected continuation counts plus one.
    FlatMap<uint64_t, 128> raw_index;
    std::vector<RawEdge> raw_edges;
    std::vector<RawNode> raw_nodes;
    // TrackLists raw queries are confined to states whose suffix-link parent depth is below this cap.
    bool raw_buckets_only = false;
    uint32_t raw_depth_cap = UINT32_MAX;
    BigVec<IdxT> p2_par;
    static constexpr uint32_t kBloomMinWords = 16u, kBloomMaxWords = 256u;
    uint64_t node_bloom[kBloomMaxWords]{};
    uint32_t bloom_shift = 26u - __builtin_ctz(kBloomMinWords);
    uint64_t lost_c1 = 0, lost_vocab = 0, row_work = 0;
    size_t e_beg = 0, e_end = 0;
    uint32_t excl_len = 0, doc0_cnt = 0;
    explicit ExclTable(uint32_t vocab = 0) : uni(vocab) {
      node_idx.init(4096);
      nodes.reserve(2048); node_keys.reserve(2048); queue.reserve(2048);
    }
    void reset(uint32_t Le, size_t beg, size_t end, bool with_perturb = false, bool with_bloom = true) {
      const size_t prev_nodes = nodes.size();
      node_idx.clear();
      nodes.clear(); node_keys.clear(); queue.clear();
      uint32_t words = kBloomMinWords;
      while (words < kBloomMaxWords && uint64_t(words) * 6u < prev_nodes) words <<= 1;
      bloom_shift = 26u - uint32_t(__builtin_ctz(words));
      if (with_bloom) std::memset(node_bloom, 0, size_t(words) * sizeof(uint64_t));
      if (with_perturb) { dead_edges.clear(); cstar_edges.clear(); }
      uni.clear();
      if (!raw_nodes.empty()) { raw_nodes.clear(); raw_edges.clear(); raw_index.clear(); }
      rep_vi.resize(Le);
      e_beg = beg; e_end = end; excl_len = Le;
      lost_c1 = lost_vocab = row_work = 0;
    }
    void shrink_if_large() {
      if (node_idx.tab.size() > 32768) node_idx.init(4096);
      auto sv = [](auto& v, size_t lim = 16384) { if (v.capacity() > lim) std::decay_t<decltype(v)>().swap(v); };
      sv(nodes); sv(node_keys); sv(queue); sv(dead_edges); sv(cstar_edges, 8192); sv(rep_vi); sv(p2_par); sv(p2_l2);
    }
    inline bool is_excl_leaf(size_t pos) const { return e_beg < e_end && pos >= e_beg && pos < e_end; }
    [[gnu::always_inline]] inline uint32_t bloom_slot(uint32_t h) const { return (h * 2246822519u) >> bloom_shift; }
    template <bool UseBloom = true> inline uint32_t get_node(IdxT k) {
      const uint32_t h = flat_hash32(k);
      bool ins = false;
      const uint32_t slot = node_idx.get_or_insert_h(k, h, ins);
      if (ins) {
        if constexpr (UseBloom) { const uint32_t b = bloom_slot(h); node_bloom[b >> 6] |= 1ULL << (b & 63u); }
        nodes.emplace_back(); node_keys.push_back(k);
      }
      return slot - 1u;
    }
    [[gnu::always_inline]] inline uint32_t find_vi(IdxT k) const {
      const uint32_t h = flat_hash32(k), b = bloom_slot(h);
      return (node_bloom[b >> 6] & (1ULL << (b & 63u))) ? node_idx.get_h(k, h) - 1u : UINT32_MAX;
    }
    inline const ExclNode* find_node(IdxT k) const {
      const uint32_t vi = find_vi(k);
      return vi != UINT32_MAX ? &nodes[vi] : nullptr;
    }
    template <typename E> inline void push_edge(BigVec<E>& vec, int32_t& head, E e) {
      e.next = head; vec.push_back(e); head = int32_t(vec.size()) - 1;
    }
    inline void push_dead_edge(uint32_t vi, uint32_t tok) { push_edge(dead_edges, nodes[vi].dead_head, ExclDeadEdge{tok, -1}); }
    inline void push_cstar_edge(uint32_t vi, uint32_t tok, uint8_t bef_bk, uint8_t aft_bk) {
      push_edge(cstar_edges, nodes[vi].cstar_head, ExclCstarEdge{tok, bef_bk, aft_bk, -1});
    }
    template <typename Vec, typename Fn> static inline void for_edge_list(const Vec& vec, int32_t head, Fn&& fn) {
      for (int32_t e = head; e >= 0; e = vec[size_t(e)].next) fn(vec[size_t(e)]);
    }
    template <typename Fn> inline void for_dead_edges(const ExclNode& nd, Fn&& fn) const {
      for_edge_list(dead_edges, nd.dead_head, [&](const auto& e) { fn(e.tok); });
    }
    template <typename Fn> inline void for_cstar_edges(const ExclNode& nd, Fn&& fn) const {
      for_edge_list(cstar_edges, nd.cstar_head, [&](const auto& e) { fn(e.tok, e.bef_bk, e.aft_bk); });
    }
    inline void set_uni_cs_loo(uint32_t w, uint32_t cs1) { uni.upsert(w) = cs1 + 1u; }
    inline uint32_t get_uni_cs_loo(uint32_t w) const { return uni.get(w); }
    inline uint32_t sub_cnt_m(const CompactModel& m, IdxT dst, uint32_t cnt) const {
      if (size_t(dst) < m.n_states) return cnt;
      if (size_t(dst) >= m.leaf_base) return uint32_t(is_excl_leaf(m.leaf_pos_of(dst)));
      const auto& pr = m.p2_of(dst);
      return uint32_t(is_excl_leaf(size_t(pr.p0))) + uint32_t(is_excl_leaf(size_t(pr.p1)));
    }
    static inline uint64_t raw_key(size_t vi, uint32_t w) { return (uint64_t(vi) << 32) | w; }
    inline uint32_t raw_edge(size_t vi, uint32_t w) const {
      const auto& rn = raw_nodes[vi];
      if (rn.degree == kWideRow) return raw_index.get(raw_key(vi, w)) - 1u;
      for (uint32_t e = rn.edge_head; e != kNone32; e = raw_edges[e].next)
        if (raw_edges[e].tok == w) return e;
      return kNone32;
    }
    inline void add_raw_next(uint32_t vi, uint32_t w, uint32_t cnt = 1) {
      if (vi >= raw_nodes.size()) raw_nodes.resize(vi + 1);
      auto& rn = raw_nodes[vi];
      if (!rn.degree) { rn.tok0 = w; rn.cnt0 = cnt; rn.degree = 1; return; }
      if (rn.tok0 == w) { rn.cnt0 += cnt; return; }
      if (const uint32_t e = raw_edge(vi, w); e != kNone32) { raw_edges[e].cnt += cnt; return; }
      if (raw_edges.size() == kNone32) throw std::overflow_error("too many raw successors in one document");
      raw_edges.push_back({w, cnt, rn.edge_head});
      const uint32_t ei = uint32_t(raw_edges.size()) - 1u;
      rn.edge_head = ei;
      if (rn.degree == kWideRow) raw_index.set_nz(raw_key(vi, w), ei + 1u);
      else if (++rn.degree == kWideRow)
        for (uint32_t e = rn.edge_head; e != kNone32; e = raw_edges[e].next)
          raw_index.set_nz(raw_key(vi, raw_edges[e].tok), e + 1u);
    }
    inline uint32_t raw_next_cnt(size_t vi, uint32_t w) const {
      if (vi >= raw_nodes.size()) return 0u;
      if (raw_nodes[vi].tok0 == w) return raw_nodes[vi].cnt0;
      const uint32_t e = raw_edge(vi, w);
      return e == kNone32 ? 0u : raw_edges[e].cnt;
    }
    template <typename Fn> inline void for_raw_edges(size_t vi, Fn&& fn) const {
      if (vi >= raw_nodes.size()) return;
      const auto& rn = raw_nodes[vi];
      const uint32_t tok0 = rn.tok0, cnt0 = rn.cnt0, head = rn.edge_head;
      if (tok0 != UINT32_MAX) fn(tok0, cnt0);
      for (uint32_t e = head; e != kNone32; e = raw_edges[e].next) fn(raw_edges[e].tok, raw_edges[e].cnt);
    }
  };

  static inline void apply_cstar_delta_inplace(ExclNode& vnd, uint64_t before, uint64_t after) {
    if (after == before) return;
    vnd.tot_cs_loo += static_cast<LinkT>(after) - static_cast<LinkT>(before);
    auto bump = [&](uint64_t c, int d) { if (c == 1) vnd.b0_loo += d; else if (c == 2) vnd.b1_loo += d; else if (c >= 3) vnd.b2_loo += d; };
    bump(before, -1); bump(after, 1);
  }

  struct FoldTotals { uint64_t tokens, continuations; };
  template <bool LOO> struct Statistics {
    const CompactModel& m;
    const ExclTable* ex;
    FoldTotals totals() const {
      if constexpr (!LOO) return {m.total_tokens, m.tot_c1};
      return {m.total_tokens > ex->excl_len ? m.total_tokens - ex->excl_len : 0, m.tot_c1 > ex->lost_c1 ? m.tot_c1 - ex->lost_c1 : 0};
    }
    inline uint32_t loo_root_cs(uint32_t w) const { const uint32_t v = ex->lost_c1 ? ex->get_uni_cs_loo(w) : 0; return v ? v - 1u : m.root_cs[w]; }
    double empirical(uint32_t w, FoldTotals fold, bool unigram) const {
      if constexpr (!LOO) return m.p_emp[w];
      const uint64_t c = uint64_t(m.root_occ[w]);
      const uint32_t lost = unigram ? ex->uni.get(w) : ex->doc0_cnt;
      return m.empirical_base(c > lost ? double(c - lost) : 0.0, double(fold.tokens));
    }
    double continuation(uint32_t w, FoldTotals fold) const {
      if constexpr (!LOO) return m.p1[w];
      return m.continuation_base(loo_root_cs(w), fold.continuations);
    }
    const ExclNode* correction(IdxT v) const { return LOO ? ex->find_node(v) : nullptr; }
    bool live_leaf(size_t pos) const { return !LOO || !ex->is_excl_leaf(pos); }
    inline bool alive(IdxT dst, const ExclNode** out = nullptr) const {
      if (out) *out = nullptr;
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
        return nd ? nd->cstar : m.node_cstar(size_t(dst));
      }
      const size_t kk = size_t(k);
      if (size_t(dst) >= m.leaf_base) return m.leaf_pos_of(dst) <= kk ? IdxT(0) : IdxT(1);
      const auto& pr = m.p2_of(dst);
      const size_t p0 = size_t(pr.p0), p1 = size_t(pr.p1);
      const bool l0 = live_leaf(p0), l1 = live_leaf(p1);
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
      DiscountBuckets buckets = m.raw_buckets(hi, degree, total);
      if (rn.tok0 != UINT32_MAX || rn.edge_head != kNone32) {
        auto move = [&](auto&& trans, uint32_t tok, uint32_t cnt) {
          if (const IdxT dst = trans(tok)) {
            const uint64_t before = uint64_t(m.occ_any(dst));
            const uint32_t sub = ex->sub_cnt_m(m, dst, cnt);
            buckets.move(before, before > sub ? before - sub : 0);
          }
        };
        if constexpr (ES == EdgeSpec::Runtime)
          dispatch_edge_mode(m.edges.mode, [&](auto em) {
            ex->for_raw_edges(vi, [&](uint32_t tok, uint32_t cnt) { move([&](uint32_t t) { return m.template trans_em<decltype(em)::value>(v, t); }, tok, cnt); });
          });
        else
          ex->for_raw_edges(vi, [&](uint32_t tok, uint32_t cnt) { move([&](uint32_t t) { return m.template trans_spec<ES>(v, t); }, tok, cnt); });
      }
      rn.top_buckets = buckets;
      rn.full_total = uint32_t(total);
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
      v3 = dst; l3 = nl;
      if (l2 <= nl) { in_p2 = false; l2 = nl; }
      if (l <= nl) { in_leaf = false; l = nl; }
    }
    [[gnu::always_inline]] inline void record_leaf_pos(size_t pos, uint32_t new_len) { if (new_len > l) { in_leaf = true; leaf_pos = pos; l = new_len; } }
    [[gnu::always_inline]] inline void record_p2_pos(size_t pa, size_t pb, uint32_t new_len) {
      if (new_len > l2 && new_len > l3) {
        in_p2 = true; p2_a = pa; p2_b = pb; l2 = new_len;
        if (new_len >= l) { l = new_len; in_leaf = false; }
      }
    }
    template <bool LOO> [[gnu::always_inline]] inline void record_dst(const Statistics<LOO>& stats, IdxT dst, uint32_t depth) {
      if (v3 || !dst) return;
      const auto& m = stats.m;
      const uint32_t nl = depth + 1u;
      if (size_t(dst) < m.n_states) record_v3(dst, nl);
      else if (size_t(dst) >= m.leaf_base) { const size_t pos = m.leaf_pos_of(dst); if (stats.live_leaf(pos)) record_leaf_pos(pos, nl); }
      else {
        const auto& pr = m.p2_of(dst);
        const size_t pa = size_t(pr.p0), pb = size_t(pr.p1);
        const bool la = stats.live_leaf(pa), lb = stats.live_leaf(pb);
        if (la && lb) record_p2_pos(pa, pb, nl);
        else if (la || lb) record_leaf_pos(la ? pa : pb, nl);
      }
    }
    // Extend leaf/pair-2 upper tiers on the current token (ma/mb: pair-2 positions follow and stay live).
    [[gnu::always_inline]] inline void extend_upper(bool leaf_follow, bool ma, bool mb, Hit& hit) const {
      if (leaf_follow) hit.record_leaf_pos(leaf_pos + 1, l + 1u);
      if (in_p2) {
        if (ma && mb) hit.record_p2_pos(p2_a + 1, p2_b + 1, l2 + 1u);
        else if (ma || mb) hit.record_leaf_pos((ma ? p2_a : p2_b) + 1, l2 + 1u);
      }
    }
  };

  struct Cursor : Hit {
    [[gnu::always_inline]] inline bool trim(const CompactModel& m, uint32_t order) {
      if (order < 2 || this->l < order - 1) return false;
      this->l = order - 1;
      if (this->l2 >= this->l) {
        this->l2 = this->l; this->in_leaf = false;
        if (this->l3 >= this->l) { this->v3 = m.clamp_len_flat(this->v3, this->l); this->l3 = this->l; this->in_p2 = false; }
      }
      return true;
    }
    [[gnu::always_inline]] inline void set_from_hit(const Hit& h) {
      this->v3 = h.v3; this->l3 = h.l3;
      this->in_p2 = h.in_p2 && h.l2 > h.l3;
      this->l2 = this->in_p2 ? h.l2 : h.l3;
      this->p2_a = h.p2_a; this->p2_b = h.p2_b;
      this->in_leaf = h.in_leaf && h.l > this->l2;
      this->l = this->in_leaf ? h.l : this->l2;
      this->leaf_pos = h.leaf_pos;
    }
    template <bool LOO> inline void apply_hits(const Statistics<LOO>& stats, uint32_t w, Hit hit) {
      const auto& m = stats.m;
      auto live_next = [&](size_t pos) { return m.leaf_follows(pos, w) && stats.live_leaf(pos + 1); };
      const bool leaf_follow = this->in_leaf && stats.live_leaf(this->leaf_pos) && live_next(this->leaf_pos);
      const bool ma = this->in_p2 && live_next(this->p2_a), mb = this->in_p2 && live_next(this->p2_b);
      this->extend_upper(leaf_follow, ma, mb, hit);
      if (!hit.v3) if (const IdxT r = m.root_trans[w]; r && stats.alive(r)) hit.record_dst(stats, r, 0u);
      this->set_from_hit(hit);
    }
    template <EdgeSpec ES = EdgeSpec::Runtime> inline void advance(const Statistics<false>& stats, uint32_t w, uint32_t order = 0) {
      if (order == 1) return;
      const auto& m = stats.m;
      trim(m, order);
      Hit hit;
      IdxT v = this->v3;
      uint32_t k = this->l3;
      while (v && k && !hit.v3) {
        const IdxT link = static_cast<IdxT>(m.node_link(size_t(v)));
        if (link) m.prefetch_node(size_t(link));
        if (const IdxT dst = m.template trans_spec<ES>(v, w); dst && stats.alive(dst)) hit.record_dst(stats, dst, k);
        v = link;
        k = v ? m.context_len(size_t(v)) : 0u;
      }
      apply_hits(stats, w, hit);
    }
  };

  inline Cursor init_cursor(uint32_t w) const {
    Cursor c;
    if (const IdxT r = root_trans[w]) {
      Hit h;
      h.record_dst(Statistics<false>{*this, nullptr}, r, 0u);
      c.set_from_hit(h);
    }
    return c;
  }

  template <EdgeSpec ES>
  bool find_exact_doc_t(const uint32_t* doc, uint32_t L, size_t& beg, size_t& end, uint32_t& leaf_from) const {
    if (!corpus_len || !L || L > max_doc_len) return false;
    IdxT v = root_trans[V];
    if (!v || is_leaf(v)) return false;
    uint32_t i = 0;
    while (i < L && size_t(v) < n_states) {
      v = trans_spec<ES>(v, doc[i++]);
      if (!v) return false;
    }
    leaf_from = UINT32_MAX;
    if (size_t(v) < n_states) {
      const IdxT sd = sep_dst(v);
      if (!sd) return false;
      if (!is_leaf(sd)) { beg = end = 0; return true; }
      end = leaf_pos_of(sd);
      if (end <= L || end >= corpus_len) return false;
      beg = end - L;
      return true;
    }
    size_t pos;
    if (is_p2(v)) {
      const auto pr = p2_of(v);
      size_t a = size_t(pr.p0), b = size_t(pr.p1);
      for (;;) {
        const auto [ma, mb] = p2_follows(a, b, i < L ? doc[i] : V);
        if (!ma && !mb) return false;
        if (!ma || !mb || i == L) { pos = (ma ? a : b) + 1; break; }
        ++a; ++b; ++i;
      }
    } else { pos = leaf_pos_of(v); --i; }
    const uint32_t tail = L - i;
    if (pos <= i || pos >= corpus_len || tail >= corpus_len - pos) return false;
    if (corpus_at(pos + tail) != V || !slice_equals(pos, doc + i, tail)) return false;
    if (i < L) leaf_from = i;
    beg = pos - i; end = pos + tail;
    return true;
  }

  struct Overlap {
    struct Span { size_t pos; uint32_t end, length; };
    struct Coverage { uint32_t count = 0, end = 0; };
    std::vector<Span> spans;
    FlatMap<IdxT, 128> slots;
    std::vector<Coverage> coverage;
    uint32_t upper = 0;
    void reset() { spans.clear(); upper = 0; }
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
      slots.clear(); coverage.clear();
      const IdxT* starts = m.doc_starts.data();
      const IdxT* starts_end = starts + m.doc_starts.size();
      size_t lo = 0, hi = 0;
      uint32_t best = 0;
      for (const auto& span : spans) {
        if (span.pos < lo || span.pos >= hi) {
          const auto* it = std::upper_bound(starts, starts_end, span.pos);
          if (it == starts || it == starts_end || span.pos == it[-1])
            throw std::runtime_error("invalid leaf position in training corpus");
          lo = size_t(it[-1]) + 1; hi = *it;
        }
        uint32_t& slot = slots.upsert(IdxT(lo));
        if (!slot) { coverage.emplace_back(); slot = uint32_t(coverage.size()); }
        auto& hit = coverage[slot - 1];
        hit.count += std::min(span.length, span.end - hit.end);
        hit.end = span.end;
        if (hit.count > best || (hit.count == best && lo < beg)) { best = hit.count; beg = lo; end = hi; }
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
        if (beg + len != doc_starts[d + 1] || !slice_equals(beg, p, len) ||
            (mmap_file.addr && (corpus_at(beg + len) != V || std::any_of(p, p + len, [&](uint32_t w) { return w >= V; })))) {
          ok.store(false, std::memory_order_relaxed);
          break;
        }
      }
    });
    return ok.load(std::memory_order_relaxed);
  }

  // Read the query doc contiguously (it mirrors corpus at pos - k = beg + i - k) instead of striding corpus_at.
  inline void p2_partner_lcp(const uint32_t* doc, IdxT dst, size_t pos, uint32_t i, uint32_t min_l, IdxT& par, uint32_t& l2) const {
    const auto& pr = p2_of(dst);
    par = (size_t(pr.p0) == pos) ? pr.p1 : pr.p0;
    const size_t pb = size_t(par);
    size_t k = min_l;
    while (k <= i && pb >= k && doc[size_t(i) - k] == corpus_at(pb - k)) ++k;
    l2 = uint32_t(k);
  }

  template <bool TrackLists> inline void apply_low_occ_edge_t(
      ExclTable& ex, uint32_t v_vi, uint32_t lv, uint32_t w, size_t pos, IdxT par, uint32_t l2, bool par_in_doc) const {
    auto& vnd = ex.nodes[v_vi];
    const size_t i = pos - ex.e_beg;
    size_t depth = lv;
    if constexpr (kIsWide) if (__builtin_expect(lv == UINT32_MAX, 0)) depth = size_t(flat_len(ex.node_keys[v_vi]));
    auto delta = [&](uint64_t before, uint64_t after, bool dead_edge) {
      apply_cstar_delta_inplace(vnd, before, after);
      if constexpr (TrackLists) {
        if (dead_edge) ex.push_dead_edge(v_vi, w);
        if (before != after) ex.push_cstar_edge(v_vi, w, uint8_t(before), uint8_t(after));
      }
    };
    if (par == kNoPar || std::min(i, depth) >= l2) {
      vnd.deg_loo -= 1;
      if constexpr (TrackLists) ex.push_dead_edge(v_vi, w);
      if (pos != depth) delta(1ULL, 0ULL, false);
      return;
    }
    // A full-prefix pair shares the entire source state. Only its two left neighbors matter beyond SEP.
    const bool split = depth < i ? depth + 1 == l2 :
        pos <= depth || size_t(par) <= depth || corpus_at(pos - depth - 1) != corpus_at(size_t(par) - depth - 1);
    if (!par_in_doc) {
      if (split) {
        if (size_t(par) == depth) delta(1ULL, 0ULL, false);
        else if (pos != depth) delta(2ULL, 1ULL, false);
      }
    } else if (pos > size_t(par)) {
      vnd.deg_loo -= 1;
      delta((split && size_t(par) != depth) ? 2ULL : 1ULL, 0ULL, true);
    }
  }

  template <bool TrackLists, bool UseBloom = TrackLists> inline void walk_low_occ_links_known(
      ExclTable& ex, IdxT v, uint32_t vlen, uint32_t vi_prev, uint32_t u_len, uint32_t w, size_t pos, IdxT par, uint32_t l2, bool par_in_doc) const {
    if (vlen < u_len || pos - ex.e_beg < u_len) return;
    apply_low_occ_edge_t<TrackLists>(ex, vi_prev, vlen, w, pos, par, l2, par_in_doc);
    // When raw_buckets_only holds, TrackLists tracks raw outgoing counts only for states whose
    // suffix-link parent depth is below the depth cap (infinite-order-mode or deep states are
    // never queried). Each iteration learns the parent's length of the previously applied state
    // before the u_len break.
    const bool raw_only = TrackLists && ex.raw_buckets_only;
    const uint32_t cap = ex.raw_depth_cap;
    uint32_t pend = vi_prev;
    while (v) {
      IdxT nxt = 0;
      uint32_t ln = 0;
      node_link_and_len(size_t(v), nxt, ln);
      if constexpr (TrackLists) if (raw_only) { if (ln < cap) ex.add_raw_next(pend, w); pend = UINT32_MAX; }
      if (ln < u_len) break;
      const uint32_t cvi = ex.template get_node<UseBloom>(v);
      apply_low_occ_edge_t<TrackLists>(ex, cvi, ln, w, pos, par, l2, par_in_doc);
      if constexpr (TrackLists) if (raw_only) pend = cvi;
      v = nxt;
    }
    if constexpr (TrackLists) if (raw_only && pend != UINT32_MAX && cap) ex.add_raw_next(pend, w);
  }

  template <bool TrackLists> inline void apply_root_low_occ_t(ExclTable& ex, uint32_t w, size_t pos, IdxT par, bool par_in_doc) const {
    const uint32_t cs0 = root_cs[w];
    if (par == kNoPar || (par_in_doc && pos > size_t(par))) {
      if constexpr (TrackLists) ex.lost_vocab += 1;
      if (cs0) { ex.set_uni_cs_loo(w, 0u); ex.lost_c1 += cs0; }
    } else if (!par_in_doc && cs0 > 1u) { ex.set_uni_cs_loo(w, 1u); ex.lost_c1 += cs0 - 1u; }
  }

  struct BatchDocSpan { const uint32_t* ptr; uint32_t len; size_t beg, idx; };
  struct RepView { const IdxT *rep, *par; const uint32_t* l2; };

  struct RepDocState {
    const uint32_t* doc;
    IdxT *dr, *dp;
    uint32_t* dl;
    size_t beg;
    uint32_t len, i;
    IdxT v, prev_par, rprev;
    uint32_t prev_l2;
  };

  // Steps up to 4 independent documents round-robin to overlap their suffix-chain/edge cache misses (exact same
  // per-token output), prefetching edge/range targets and using root-1 accel (d1-EA) at depth-1 states.
  template <EdgeSpec ES>
  void compute_batch_rep_spec(const BatchDocSpan* docs, size_t n_batch, const std::vector<size_t>& out_off,
                              IdxT* rep_all, IdxT* par_all, uint32_t* l2_all) const {
    const IdxT* rt = root_trans.data();
    const IdxT r_sep = rt[V], sep_v3 = (size_t(r_sep) < n_states) ? r_sep : IdxT(0);
    const size_t ns = n_states, lb = leaf_base;
    const bool use_ea = !ea.r1_meta.empty();
    const size_t estride = edges.mode == EdgeMode::Raw8 ? 0u : size_t(edge_byte_width(edges.mode));
    const uint8_t* const e6p = edges.e6.data();
    const uint64_t* const e8p = edges.e8.data();
    auto pf_edge = [&](size_t e) __attribute__((always_inline)) {
      if (estride) __builtin_prefetch(e6p + estride * e, 0, 1);
      else __builtin_prefetch(e8p + e, 0, 1);
    };
    auto prefetch_round = [&](const RepDocState& st) __attribute__((always_inline)) {
      if (!st.v || st.i >= st.len) return;
      const size_t v = size_t(st.v);
      const uint32_t w = st.doc[st.i];
      if (use_ea && st.rprev && st.v == st.rprev && w < V) ea_prefetch_r1(st.doc[st.i - 1u], w);
      if (!node_is_inline(v)) {
        uint64_t lo = 0, hi = 0;
        node_edge_range(v, lo, hi);
        if (hi > lo) pf_edge(size_t(lo + EdgeStore<IdxT>::first_probe(hi - lo)));
      }
      if (const IdxT lk = static_cast<IdxT>(node_link(v))) prefetch_node_range(size_t(lk));
    };
    auto step = [&](RepDocState& st) __attribute__((always_inline)) {
      const uint32_t i = st.i++;
      const uint32_t w = st.doc[i], uprev = i ? st.doc[i - 1u] : V;
      const size_t pos = st.beg + i;
      const IdxT rw = rt[w], rprev = st.rprev;
      st.rprev = (rw && size_t(rw) < ns) ? rw : IdxT(0);
      IdxT v = st.v, par = kNoPar, nxt = 0;
      uint32_t l2 = 0u;
      if (st.prev_par != kNoPar && leaf_follows(size_t(st.prev_par), w)) {
        par = static_cast<IdxT>(size_t(st.prev_par) + 1);
        l2 = st.prev_l2 + 1u;
      }
      if (rw && size_t(rw) < ns) {
        nxt = rw;
        for (; v; ) {
          const IdxT lk = static_cast<IdxT>(node_link(size_t(v)));
          if (lk) prefetch_node_range(size_t(lk));
          const IdxT dst = (use_ea && rprev && v == rprev) ? ea_trans_r1(uprev, v, w) : trans_spec<ES>(v, w);
          if (dst && size_t(dst) < ns) { nxt = dst; break; }
          if (dst && par == kNoPar && size_t(dst) < lb)
            p2_partner_lcp(st.doc, dst, pos, i, std::min(context_len(size_t(v)), i) + 1u, par, l2);
          v = lk;
        }
      } else if (par == kNoPar && rw && size_t(rw) < lb) p2_partner_lcp(st.doc, rw, pos, i, 1u, par, l2);
      if (par != kNoPar && l2 <= i && l2 <= (nxt ? context_len(size_t(nxt)) : 0u)) { par = kNoPar; l2 = 0u; }
      if (nxt) prefetch_node_range(size_t(nxt));
      st.dr[i] = nxt; st.dp[i] = par; st.dl[i] = l2;
      st.prev_par = par; st.prev_l2 = l2; st.v = nxt;
    };
    constexpr size_t K = 4;
    RepDocState grp[K];
    for (size_t b0 = 0; b0 < n_batch; ) {
      size_t g = 0;
      while (g < K && b0 < n_batch) {
        const size_t b = b0++;
        const auto& di = docs[b];
        if (!di.len) continue;
        const size_t off = out_off[b];
        auto& st = grp[g++];
        st = {di.ptr, rep_all + off, par_all + off, l2_all + off, di.beg, di.len, 0u, sep_v3, kNoPar, IdxT(0), 0u};
        if (r_sep && is_p2(r_sep)) { const auto& pr = p2_of(r_sep); st.prev_par = (size_t(pr.p0) == di.beg - 1) ? pr.p1 : pr.p0; }
      }
      if (g <= 1) {
        if (g) for (uint32_t t = grp[0].len; grp[0].i < t;) step(grp[0]);
        continue;
      }
      uint32_t lock = grp[0].len;
      for (size_t j = 1; j < g; ++j) lock = std::min(lock, grp[j].len);
      for (uint32_t t = 0; t < lock; ++t) {
        for (size_t j = 0; j < g; ++j) prefetch_round(grp[j]);
        for (size_t j = 0; j < g; ++j) step(grp[j]);
      }
      for (bool left = true; left;) {
        left = false;
        for (size_t j = 0; j < g; ++j) if (grp[j].i < grp[j].len) { step(grp[j]); left |= grp[j].i < grp[j].len; }
      }
    }
  }

  void compute_batch_rep_t(const BatchDocSpan* docs, size_t n_batch, std::vector<IdxT>& out_rep, std::vector<size_t>& out_off,
                           std::vector<IdxT>* out_par, std::vector<uint32_t>* out_l2) const {
    out_off.resize(n_batch + 1);
    size_t tot = 0;
    for (size_t b = 0; b < n_batch; ++b) { out_off[b] = tot; tot += docs[b].len; }
    out_off[n_batch] = tot;
    out_rep.resize(tot); out_par->resize(tot); out_l2->resize(tot);
    if (!tot) return;
    if constexpr (sizeof(IdxT) == 4) {
      if (edges.mode == EdgeMode::Pack20_28)
        return compute_batch_rep_spec<EdgeSpec::Pack20_28>(docs, n_batch, out_off, out_rep.data(), out_par->data(), out_l2->data());
      if (edges.mode == EdgeMode::Pack10_30)
        return compute_batch_rep_spec<EdgeSpec::Pack10_30>(docs, n_batch, out_off, out_rep.data(), out_par->data(), out_l2->data());
    }
    compute_batch_rep_spec<EdgeSpec::Runtime>(docs, n_batch, out_off, out_rep.data(), out_par->data(), out_l2->data());
  }

  void reconstruct_p2_at(
      const uint32_t* doc, uint32_t i, size_t pos, uint32_t w, uint32_t u_len, IdxT rv_prev, uint32_t rv_prev_len,
      IdxT prev_par, uint32_t prev_l2, bool use_ea, IdxT& par, uint32_t& l2) const {
    if (prev_par != kNoPar && prev_l2 >= u_len && leaf_follows(size_t(prev_par), w)) {
      par = static_cast<IdxT>(size_t(prev_par) + 1); l2 = prev_l2 + 1u; return;
    }
    IdxT v = 0, dst;
    if (!u_len) dst = root_trans[w];
    else {
      if (u_len > i || !rv_prev || rv_prev_len < u_len) return;
      v = u_len == 1u ? root_trans[doc[i - 1]] : clamp_len_flat(rv_prev, u_len);
      dst = use_ea && u_len == 1u ? ea_trans_r1(doc[i - 1], v, w) : trans_flat(v, w);
    }
    if (is_p2(dst)) p2_partner_lcp(doc, dst, pos, i, v ? std::min(context_len(size_t(v)), i) + 1u : 1u, par, l2);
  }

  // Unified exclusion-table token walk. IsBatch (build_fast_excl_t) drives states from precomputed reps or stored
  // positions and tracks p2 partner arrays; the query mode (build_excl_table_t) advances an online cursor.
  template <bool TrackLists, bool UseBloom, bool IsBatch, bool UseEA = false, EdgeSpec ES = EdgeSpec::Runtime>
  void build_excl_core(ExclTable& ex, const BatchDocSpan& span, size_t e_end, uint32_t query_first, bool has_pos,
                       bool with_raw, uint32_t raw_cap, [[maybe_unused]] RepView reps = {},
                       [[maybe_unused]] const Positions* stored = nullptr, [[maybe_unused]] uint32_t leaf_from = UINT32_MAX) const {
    const uint32_t* doc = span.ptr;
    const uint32_t Le = span.len;
    const size_t e_beg = span.beg;
    ex.reset(Le, e_beg, e_end, TrackLists, UseBloom);
    ex.raw_buckets_only = TrackLists && with_raw;
    ex.raw_depth_cap = ex.raw_buckets_only ? raw_cap : UINT32_MAX;
    ex.doc0_cnt = 0;
    if constexpr (IsBatch) { ex.p2_par.resize(Le); ex.p2_l2.resize(Le); }
    if (!Le) return;
    const auto [doc_rep, pre_p2_par, pre_p2_l2] = reps;
    [[maybe_unused]] const Statistics<false> full{*this, nullptr};
    Cursor st;
    IdxT rv_prev = 0, rv_prev_lk = 0, prev_par = kNoPar;
    uint32_t rv_prev_len = 0, vi_prev = UINT32_MAX, prev_l2 = 0u;
    for (uint32_t i = 0; i < Le; ++i) {
      const uint32_t w = doc[i];
      ex.doc0_cnt += (w == query_first);
      const size_t pos = e_beg + i;
      IdxT rv = 0, rv_lk = 0, par = kNoPar;
      uint32_t rv_len = 0, u_len = 0u, l2 = 0u;
      bool pos_has_p2 = false;
      if constexpr (IsBatch) {
        if (Le - i > 16u) if (const IdxT pf = doc_rep ? doc_rep[i + 16] : stored->nodes.at(pos + 16)) prefetch_node_range(size_t(pf));
        const IdxT u = doc_rep ? doc_rep[i] : stored->nodes.at(pos);
        if (u) node_link_and_len(size_t(u), rv_lk, u_len);
        const bool clamped = u && u_len > i + 1u;
        rv = clamped ? clamp_len_flat(u, i + 1u) : u;
        if (rv) {
          rv_len = u_len;
          if (clamped) { rv_lk = 0; rv_len = 0; node_link_and_len(size_t(rv), rv_lk, rv_len); }
        }
        if (pre_p2_par) {
          par = pre_p2_par[i]; l2 = pre_p2_l2[i]; pos_has_p2 = (par != kNoPar);
        } else if ((pos_has_p2 = stored->pairs.test(pos))) {
          reconstruct_p2_at(doc, i, pos, w, u_len, rv_prev, rv_prev_len, prev_par, prev_l2, UseEA, par, l2);
        }
      } else {
        st.template advance<ES>(full, w);
        rv = st.v3;
        if (rv) node_link_and_len(size_t(rv), rv_lk, u_len);
        rv_len = u_len;
        if (has_pos && st.in_p2) {
          par = (st.p2_a == pos) ? static_cast<IdxT>(st.p2_b) : static_cast<IdxT>(st.p2_a);
          l2 = st.l2;
        }
      }
      const bool par_in_doc = (par != kNoPar) && ex.is_excl_leaf(size_t(par));
      if constexpr (IsBatch) {
        ex.p2_par[i] = par; ex.p2_l2[i] = l2;
        prev_par = par; prev_l2 = l2;
      }
      if (!TrackLists && with_raw && vi_prev != UINT32_MAX) ex.add_raw_next(vi_prev, w);
      if (has_pos && rv_prev) walk_low_occ_links_known<TrackLists, UseBloom>(ex, rv_prev_lk, rv_prev_len, vi_prev, u_len, w, pos, par, l2, par_in_doc);
      if (!rv) {
        ex.rep_vi[i] = UINT32_MAX; rv_prev = 0; rv_prev_lk = 0; rv_prev_len = 0; vi_prev = UINT32_MAX;
        if (has_pos) apply_root_low_occ_t<TrackLists>(ex, w, pos, par, par_in_doc);
        continue;
      }
      const uint32_t vi = ex.template get_node<UseBloom>(rv);
      ex.rep_vi[i] = vi; rv_prev = rv; rv_prev_lk = rv_lk; rv_prev_len = rv_len; vi_prev = vi;
      auto& nd = ex.nodes[vi];
      nd.any_i = std::min(nd.any_i, i);
      if constexpr (IsBatch) {
        nd.d_cstar += u_len <= i + 1u && (!pos_has_p2 || (u_len <= i && par_in_doc && pos > size_t(par)));
      } else {
        if (i >= leaf_from && st.l3 == i + 1 && u_len == i + 1) nd.d_cstar += 1;
        if (st.l3 >= 1 && i >= st.l3 && u_len == st.l3) {
          if (st.in_p2) {
            if (ex.is_excl_leaf(st.p2_a) && ex.is_excl_leaf(st.p2_b) && pos == std::max(st.p2_a, st.p2_b)) nd.d_cstar += 1;
          } else if (st.in_leaf && st.l > st.l3 && ex.is_excl_leaf(st.leaf_pos)) nd.d_cstar += 1;
        }
      }
      nd.occ_e += 1;
    }
    finish_levelb_excl_topo<TrackLists, UseBloom>(doc, ex, with_raw, vi_prev);
  }

  template <bool TrackLists, bool UseEA = false>
  void build_fast_excl_t(const BatchDocSpan& span, RepView reps, ExclTable& ex, const Positions& stored, bool with_raw = false,
                         uint32_t raw_cap = UINT32_MAX) const {
    build_excl_core<TrackLists, TrackLists, true, UseEA>(ex, span, span.beg + span.len, span.len ? span.ptr[0] : 0u,
                                                         true, with_raw, raw_cap, reps, &stored);
  }

  template <EdgeSpec ES>
  void build_excl_table_t(const uint32_t* excl, uint32_t Le, ExclTable& ex, size_t known_beg, size_t known_end,
                          uint32_t leaf_from, uint32_t query_first, uint32_t order) const {
    const uint32_t depth = doc_cache::max_depth_for(order);
    if (!depth) {
      ex.reset(Le, known_beg, known_end, false, true); ex.doc0_cnt = 0;
      if (Le) ex.uni.add_doc(excl, Le);
      return;
    }
    build_excl_core<false, true, false, false, ES>(ex, BatchDocSpan{excl, Le, known_beg, 0}, known_end, query_first,
                                                   known_beg < known_end, order != 0u, UINT32_MAX, {}, nullptr, leaf_from);
  }

  template <bool TrackLists, bool UseBloom = TrackLists> void finish_levelb_excl_topo(const uint32_t* doc, ExclTable& ex, bool with_raw = false, uint32_t last_vi = UINT32_MAX) const {
    for (size_t vi = 0; vi < ex.nodes.size(); ++vi) {
      if (vi + 24 < ex.nodes.size()) prefetch_node_range(size_t(ex.node_keys[vi + 24]));
      const size_t key = size_t(ex.node_keys[vi]);
      auto& nd = ex.nodes[vi];
      IdxT p = 0;
      uint32_t inl = 0, b1 = 0, b2 = 0, deg_full = 0;
      LinkT tot_f = 0;
      with_node(key, [&](const auto& x, size_t i) __attribute__((always_inline)) {
        p = static_cast<IdxT>(link_at(i, x));
        inl = node_is_inl(x);
        if constexpr (kIsColdNode<decltype(x)>) {
          tot_f = static_cast<LinkT>(cold_tot_cs(x));
          nd.len = cold_len(x); nd.occ_full = static_cast<IdxT>(cold_occ(x)); nd.cstar = cold_cstar(x);
        } else {
          tot_f = static_cast<LinkT>(hot_tot_cs(i));
          nd.len = len16_or_ov(x.len16, i); nd.occ_full = hot_occ(i); nd.cstar = ov16(x.cstar16, i, kOvCstar);
        }
        if (!inl) {
          deg_full = uint32_t(node_edge_hi(i, x) - node_edge_lo(i, x)) - node_has_sep(x);
          if constexpr (kIsColdNode<decltype(x)>) { b1 = cold_b1(x); b2 = cold_b2(x); }
          else { b1 = ov16(x.full.b1_16, i, kOvB1); b2 = ov16(x.full.b2_16, i, kOvB2); }
        }
      });
      if (inl) { deg_full = 1u; b1 = uint32_t(tot_f == 2); b2 = uint32_t(tot_f >= 3); }
      nd.is_inl = uint8_t(inl);
      nd.deg_loo += int32_t(deg_full);
      nd.tot_cs_loo += tot_f;
      nd.b0_loo += int32_t(deg_full - b1 - b2);
      nd.b1_loo += int32_t(b1);
      nd.b2_loo += int32_t(b2);
      if (!p) continue;
      const uint32_t pi = ex.template get_node<UseBloom>(p);
      ex.nodes[vi].parent_vi = pi;
      ex.nodes[pi].children += 1;
    }
    const size_t n_nodes = ex.nodes.size();
    ExclNode* nds = ex.nodes.data();
    // Pre-size !TrackLists raw_nodes before queue propagation (its for_raw_edges callback grows raw_nodes).
    if (!TrackLists && with_raw) ex.raw_nodes.resize(n_nodes);
    for (uint32_t vi = 0; vi < n_nodes; ++vi) if (!nds[vi].children) ex.queue.push_back(vi);
    for (size_t qi = 0; qi < ex.queue.size(); ++qi) {
      const uint32_t vi = ex.queue[qi], pi = nds[vi].parent_vi;
      if (pi == UINT32_MAX) continue;
      nds[pi].occ_e += nds[vi].occ_e;
      if (nds[pi].any_i == UINT32_MAX) nds[pi].any_i = nds[vi].any_i;
      if (!TrackLists && with_raw) ex.for_raw_edges(vi, [&](uint32_t tok, uint32_t cnt) { ex.add_raw_next(pi, tok, cnt); });
      if (--nds[pi].children == 0) ex.queue.push_back(pi);
    }
    for (size_t qi = ex.queue.size(); qi-- > 0;) {
      const uint32_t vi = ex.queue[qi], pi = nds[vi].parent_vi;
      auto& nd = nds[vi];
      nd.parent_len = pi == UINT32_MAX ? 0u : nds[pi].len;
      // Perturbation only needs bucket changes. The low-occurrence walk handled leaves and pairs;
      // a Node3 target crosses 3+ only if fewer than three survive. Its incoming edges have
      // source depths in [parent_len, len) on the preceding position's suffix chain.
      if (TrackLists && with_raw && nd.occ_full - nd.occ_e < 3u && nd.any_i && nd.any_i != UINT32_MAX) {
        const uint32_t cap = ex.raw_depth_cap;
        for (uint32_t p = ex.rep_vi[nd.any_i - 1u]; p != UINT32_MAX && nds[p].len >= nd.parent_len; ) {
          const uint32_t pp = nds[p].parent_vi;
          if ((nd.len == UINT32_MAX || nds[p].len < nd.len) && (pp == UINT32_MAX ? 0u : nds[pp].len) < cap)
            ex.add_raw_next(p, doc[nd.any_i], nd.occ_e);
          p = pp;
        }
      }
      if constexpr (!TrackLists) {
        // Parents precede children in reversed-queue order (already relied on for live_vi).
        ex.row_work += (nd.parent_len & (nd.parent_len - 1u)) ? nd.occ_e : 1u;
        nd.near_act = (pi == UINT32_MAX || nds[pi].occ_e > 1u) ? pi : nds[pi].near_act;
      }
      nd.dead = nd.occ_e >= nd.occ_full;
      if (nd.dead && pi != UINT32_MAX) nds[pi].d_cstar += 1;
      nd.live_vi = !nd.dead ? vi : (pi == UINT32_MAX ? UINT32_MAX : nds[pi].live_vi);
    }
    // TrackLists queries only states below the depth cap; slots < kept_hi cover every kept state (Prop. 5).
    if (with_raw) {
      size_t kept_hi = n_nodes;
      if constexpr (TrackLists) while (kept_hi && nds[kept_hi - 1u].parent_len >= ex.raw_depth_cap) --kept_hi;
      if (ex.raw_nodes.size() < kept_hi) ex.raw_nodes.resize(kept_hi);
      if (ex.excl_len > 1u) {
        for (size_t vi = 0; vi < kept_hi; ++vi) ex.raw_nodes[vi].eff_e = nds[vi].occ_e;
        for (uint32_t vi = last_vi; vi != UINT32_MAX; vi = nds[vi].parent_vi)
          if (!TrackLists || nds[vi].parent_len < ex.raw_depth_cap) ex.raw_nodes[vi].eff_e -= 1u;
      }
    }
    for (size_t vi = 0; vi < n_nodes; ++vi) {
      auto& nd = nds[vi];
      if (!nd.dead && !nd.d_cstar) continue;
      const uint32_t full = nd.cstar, kept = full > nd.d_cstar ? full - nd.d_cstar : 0u;
      nd.cstar = kept;
      if (nd.parent_vi == UINT32_MAX && nd.any_i != UINT32_MAX) {
        const uint32_t w = doc[nd.any_i];
        if (root_trans[w] == ex.node_keys[vi]) {
          if constexpr (TrackLists) if (nd.dead) ex.lost_vocab += 1;
          const uint32_t cs0 = root_cs[w], cs1 = nd.dead ? 0u : (nd.len != 1u ? 1u : kept);
          if (cs1 != cs0) { ex.set_uni_cs_loo(w, cs1); ex.lost_c1 += cs0 - cs1; }
        }
      }
      const uint32_t L = nd.len;
      if (L < 2u || nd.any_i == 0 || nd.any_i == UINT32_MAX) continue;
      const uint32_t Lp = nd.parent_len, tok = doc[nd.any_i];
      uint32_t vvi = ex.rep_vi[nd.any_i - 1];
      while (vvi != UINT32_MAX && nds[vvi].len > L - 1u) vvi = nds[vvi].parent_vi;
      auto rec = [&](uint32_t u, uint32_t before, uint32_t after) {
        apply_cstar_delta_inplace(nds[u], before, after);
        if constexpr (TrackLists) {
          const uint8_t b0 = uint8_t(std::min(before, 3u)), a0 = uint8_t(std::min(after, 3u));
          if (b0 != a0) ex.push_cstar_edge(u, tok, b0, a0);
        }
      };
      if (!nd.dead) {
        if (vvi != UINT32_MAX && nds[vvi].len == L - 1u) rec(vvi, full, kept);
      } else for (; vvi != UINT32_MAX && nds[vvi].len >= Lp; vvi = nds[vvi].parent_vi) {
        nds[vvi].deg_loo -= 1;
        rec(vvi, (nds[vvi].len + 1u == L) ? full : 1u, 0u);
        if constexpr (TrackLists) ex.push_dead_edge(vvi, tok);
      }
    }
  }

  // ---- [5.5] LOO Batch Walk, Discount Fitting & Raw Counts ----
  // Callback payload shared with tools/meta_init.cpp via run_corpus_loo_batches.
  struct LooDocCtx { const uint32_t* doc = nullptr; uint32_t Le = 0; ExclTable* ex = nullptr; };
  struct LooWalkState { uint32_t v_vi = UINT32_MAX, l_rep = 0, prev_l_leaf = 0; IdxT prev_par_pos = 0; };
  struct LooStepHit {
    uint32_t vi, k, deg, c, target_vi;
    IdxT tot, v;
    uint8_t dst_kind;
    bool live, par_i_cross;
    const ExclNode& vnd;
  };

  [[gnu::always_inline]] inline bool advance_loo_walk_state(const ExclTable& ex, LooWalkState& ws, uint32_t i) const {
    const ExclNode* nds = ex.nodes.data();
    const IdxT par_i = ex.p2_par[i];
    const bool pc = (par_i != kNoPar) && !ex.is_excl_leaf(size_t(par_i));
    const uint32_t vi = ex.rep_vi[i], cvi = vi != UINT32_MAX ? nds[vi].live_vi : UINT32_MAX;
    ws = {cvi, (cvi != UINT32_MAX) ? std::min<uint32_t>(nds[cvi].len, i + 1u) : 0u, pc ? std::min<uint32_t>(ex.p2_l2[i], i + 1u) : 0u, par_i};
    return pc;
  }

  template <bool NeedKeys, typename Visitor>
  [[gnu::always_inline]] inline void walk_loo_rep_step(
      const ExclTable& ex, LooWalkState& ws, uint32_t i, uint32_t y, Visitor&& vis) const {
    const ExclNode* nds = ex.nodes.data();
    const uint32_t cur_vi = ex.rep_vi[i], l2_i = ex.p2_l2[i];
    const IdxT par_i = ex.p2_par[i];
    if (ws.prev_l_leaf > ws.l_rep) {
      const size_t pos = size_t(ws.prev_par_pos) + 1;
      if (const uint32_t nl = pos < corpus_len ? corpus_at(pos) : V; nl < V) vis.on_leaf(ws.l_rep + 1u, ws.prev_l_leaf, y == nl, pos);
    }
    const uint32_t cur_rep_len = cur_vi != UINT32_MAX ? nds[cur_vi].len : 0u;
    uint32_t vi = ws.v_vi, k = ws.l_rep;
    const bool par_i_cross = advance_loo_walk_state(ex, ws, i);
    uint32_t dst_vi = ws.v_vi;
    const uint32_t live_len = dst_vi != UINT32_MAX ? nds[dst_vi].len : 0u;
    while (vi != UINT32_MAX && k) {
      const auto& vnd = nds[vi];
      const IdxT v = NeedKeys ? ex.node_keys[vi] : IdxT(0);
      // All lengths in this state share end positions, even if its longest history crosses SEP.
      const uint32_t pvi = vnd.parent_vi, lo = vnd.parent_len + 1u, target_len = k + 1u;
      const bool is_cont = (vnd.len == k);
      const uint32_t hi = is_cont ? (k - 1u) : k;
      if constexpr (NeedKeys) vis.on_node(v, lo, k);
      const uint8_t dk = target_len <= cur_rep_len ? 0u : ((par_i != kNoPar && target_len <= l2_i) ? 1u : 2u);
      uint32_t target_vi = UINT32_MAX, c = 0u;
      bool live = false;
      if (target_len <= live_len) {
        while (nds[dst_vi].parent_len >= target_len) dst_vi = nds[dst_vi].parent_vi;
        target_vi = dst_vi;
        live = true;
        const auto& tnd = nds[target_vi];
        c = (tnd.len != target_len) ? 1u : tnd.cstar;
      } else if (dk == 1u && par_i_cross) { live = true; c = size_t(par_i) != size_t(k); }
      const uint32_t deg = vnd.deg_loo > 0 ? uint32_t(vnd.deg_loo) : 0u;
      const IdxT tot = (is_cont && vnd.tot_cs_loo > 0) ? static_cast<IdxT>(vnd.tot_cs_loo) : IdxT(0);
      const LooStepHit h{vi, k, deg, c, target_vi, tot, v, dk, live, par_i_cross, vnd};
      if (is_cont) vis.on_cont(h);
      else if constexpr (NeedKeys) vis.on_non_cont(h);
      if (lo <= hi && deg) vis.on_unif(lo, hi, h);
      vi = pvi; k = vnd.parent_len;
    }
  }

  struct WalkScratch {
    std::vector<uint32_t> docs[16], l2;
    std::vector<IdxT> rep, par;
    std::vector<size_t> off;
    void trim_reps(size_t limit) {
      if (rep.capacity() > limit) { std::vector<IdxT>().swap(rep); std::vector<IdxT>().swap(par); std::vector<uint32_t>().swap(l2); }
    }
  };

  template <typename DocId, typename Visit>
  void walk_reps(const std::vector<DocId>& order, size_t first, size_t last, bool online,
                 WalkScratch& buf, Visit&& visit) const {
    for (size_t k = first; k < last;) {
      BatchDocSpan spans[16];
      size_t n = 0, tokens = 0;
      for (; k < last && n < 16; ++k) {
        const size_t d = order[k], beg = doc_starts[d] + 1, end = doc_starts[d + 1];
        if (beg == end) continue;
        if (n && tokens + (end - beg) > 65536u) break;
        const BatchDocSpan span{doc_view(beg, end, buf.docs[n]), uint32_t(end - beg), beg, k};
        if (!online) { visit(span, RepView{}); continue; }
        spans[n++] = span;
        tokens += span.len;
      }
      if (!n) continue;
      compute_batch_rep_t(spans, n, buf.rep, buf.off, &buf.par, &buf.l2);
      for (size_t b = 0; b < n; ++b) {
        const size_t o = buf.off[b];
        visit(spans[b], RepView{buf.rep.data() + o, buf.par.data() + o, buf.l2.data() + o});
        if (buf.docs[b].capacity() > 32768) std::vector<uint32_t>().swap(buf.docs[b]);
      }
      buf.trim_reps(98304);
    }
  }

  template <typename WorkerFn>
  void run_corpus_loo_batches(const std::vector<size_t>& doc_list, int n_threads, WorkerFn&& on_worker) const {
    const size_t n_items = doc_list.size();
    if (!n_items) return;
    std::shared_lock<std::shared_mutex> rep_lk(rep_mu);
    const bool online_rep = !flat_nodes.empty() && !has_cached_rep();
    const size_t chunk = std::max<size_t>(1u, std::min<size_t>(online_rep ? 16u : 4u, n_items / std::max<size_t>(1u, size_t(n_threads) * 8u)));
    std::atomic<size_t> next_it{0};
    parallel_for(size_t(n_threads), n_threads, [&](size_t, size_t, int tid) {
      ExclTable ex(V);
      WalkScratch buf;
      on_worker(tid, [&](auto&& on_doc) __attribute__((always_inline)) {
        for (size_t i0; (i0 = next_it.fetch_add(chunk, std::memory_order_relaxed)) < n_items;) {
          walk_reps(doc_list, i0, std::min(n_items, i0 + chunk), online_rep, buf, [&](const BatchDocSpan& span, RepView reps) {
            build_fast_excl_t<false>(span, reps, ex, positions);
            on_doc(span.idx, LooDocCtx{span.ptr, span.len, &ex});
          });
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
    if (const uint64_t packed = __atomic_load_n(slot, __ATOMIC_RELAXED)) {
      const uint32_t once = uint32_t(packed - 1), three_plus = uint32_t(packed >> 32);
      return {once, degree - once - three_plus, three_plus};
    }
    const auto b = count_raw_edges(lo, hi);
    __atomic_store_n(slot, (uint64_t(b.three_plus) << 32) | (b.once + 1u), __ATOMIC_RELAXED);
    return b;
  }

  // ---- [5.6] Scoring Helpers ----
  static inline double sum_doc_bits(const std::vector<double>& bits) {
    double sum = 0.0, comp = 0.0;
    for (double b : bits) {
      if (b < 0.0) throw std::invalid_argument("token exceeds vocabulary");
      const double t = sum + b;
      comp += (std::abs(sum) >= std::abs(b)) ? ((sum - t) + b) : ((b - t) + sum);
      sum = t;
    }
    return sum + comp;
  }

  template <typename Fn> inline double dispatch_order_mode(uint32_t order, Fn&& fn) const {
    auto run_es = [&](auto oi_tag) {
      if constexpr (sizeof(IdxT) == 4) {
        if (edges.mode == EdgeMode::Pack20_28) return fn(oi_tag, std::integral_constant<EdgeSpec, EdgeSpec::Pack20_28>{});
        if (edges.mode == EdgeMode::Pack10_30) return fn(oi_tag, std::integral_constant<EdgeSpec, EdgeSpec::Pack10_30>{});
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
      s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
      s[2] ^= t; s[3] = rotl(s[3], 45);
      return res;
    }
    inline double next_u01() { return double(next_u64() >> 11) * (1.0 / 9007199254740992.0); }
  };

  static inline doc_cache::State& tls_cache_state(uint32_t vocab) {
    static thread_local doc_cache::State cs;
    cs.init(vocab); cs.reset();
    return cs;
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
      for (uint32_t w = 0; w < vocab; ++w) sum += (probs[w] = std::exp((probs[w] - peak) / temperature));
    } else if (temperature != 1.0) {
      const double pmax = std::max(0.0, *std::max_element(probs, probs + vocab));
      const double inv_max = (pmax > 0.0) ? (1.0 / pmax) : 1.0, inv_t = 1.0 / temperature;
      sum = 0.0;
      for (uint32_t w = 0; w < vocab; ++w) {
        const double pw = probs[w];
        sum += (probs[w] = (pw > 0.0) ? ((pw >= pmax) ? 1.0 : std::pow(pw * inv_max, inv_t)) : 0.0);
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
      uint32_t& U0_cache, uint32_t& c0_cache, gated::CacheSteps& csteps) {
    U0_cache = cs.rt.distinct();
    c0_cache = cs.rt.uni_get_and_inc(w);
    csteps.clear();
    cs.walk_and_update_trie(doc, i, w, max_d, c0_cache,
      [&](uint32_t lo, uint32_t hi, uint32_t Z, uint32_t U, uint32_t c, bool hit_last) {
        gated::for_octave_bands(lo, hi, [&](uint32_t oband) {
          csteps.push_back({Z, U, c, uint8_t(oband), uint8_t(hit_last)});
        });
      });
  }

  template <bool OrderInf, typename OnLeaf, typename OnP2>
  [[gnu::always_inline]] inline void visit_upper_tiers(
      const Cursor& st, uint32_t order, bool& raw, uint32_t& next_leaf, uint32_t& p2_ya, uint32_t& p2_yb,
      OnLeaf&& on_leaf, OnP2&& on_p2) const {
    auto probe = [&](size_t pos) { return pos + 1 < corpus_len ? corpus_at(pos + 1) : V; };
    if (st.in_leaf) {
      next_leaf = probe(st.leaf_pos);
      const uint32_t k = st.l, lo = st.l2 + 1u, hi = (!OrderInf && raw) ? (k - 1u) : k;
      if (next_leaf < V) on_leaf(next_leaf, !OrderInf && raw, lo, hi);
      raw = false;
    }
    if (st.in_p2) {
      const size_t pa = st.p2_a, pb = st.p2_b;
      const uint32_t k = st.l2, lo = st.l3 + 1u;
      p2_ya = probe(pa); p2_yb = probe(pb);
      const bool va = p2_ya < V, vb = p2_yb < V, raw_p2 = !OrderInf && raw;
      const uint32_t deg = uint32_t(va) + uint32_t(vb) - uint32_t(va && p2_ya == p2_yb);
      const bool is_exact = !raw_p2 && (pa < size_t(k) || pb < size_t(k) || corpus_at(pa - size_t(k)) != corpus_at(pb - size_t(k)));
      const uint32_t hi = (raw_p2 || is_exact) ? (k - 1u) : k;
      const uint32_t ko = std::min(raw_p2 ? order : (k + 1u), Discounts::k_ord);
      on_p2(p2_ya, p2_yb, va, vb, raw_p2, is_exact, ko, deg, lo, hi, k, pa, pb);
      raw = false;
    }
  }

  // Decoded bin-0 continuation tier from the leaf/pair-2 upper levels (shared by scoring & planning).
  // Token IDs are < V; UINT32_MAX marks "no target" (checked against w < V).
  struct TierRow {
    uint32_t ta = UINT32_MAX, tb = UINT32_MAX;
    uint64_t ca = 0, cb = 0;
    uint32_t ko = 0;
    double inv = 1.0;
    DiscountBuckets bk{};
    explicit operator bool() const { return ca || cb; }
  };

  [[gnu::always_inline]] static inline TierRow leaf_raw_tier(uint32_t nl, uint32_t order) {
    return {nl, UINT32_MAX, 1u, 0u, std::min(order, Discounts::k_ord), 1.0, {1u, 0u, 0u}};
  }

  [[gnu::always_inline]] static inline TierRow p2_exact_tier(
      uint32_t ya, uint32_t yb, bool va, bool vb, bool raw_p2, uint32_t ko, uint32_t k, size_t pa, size_t pb) {
    if (ya == yb) {
      if (!va) return {};
      const uint32_t cs = (raw_p2 || (pa >= size_t(k) && pb >= size_t(k))) ? 2u : 1u;
      return {ya, UINT32_MAX, cs, 0u, ko, (cs == 1u) ? 1.0 : 0.5, {uint32_t(cs == 1u), uint32_t(cs == 2u), 0u}};
    }
    const uint32_t ca = uint32_t(va && (raw_p2 || pa >= size_t(k))), cb = uint32_t(vb && (raw_p2 || pb >= size_t(k))), tot = ca + cb;
    return {ya, yb, ca, cb, ko, (tot == 1u) ? 1.0 : 0.5, {tot, 0u, 0u}};
  }

  template <size_t kCap>
  [[gnu::always_inline]] static inline void push_tier_row(gated::LayerBuf<kCap>& lays, uint32_t w, const TierRow& r) {
    if (!r) return;
    const uint64_t c = (w == r.ta ? r.ca : 0ULL) + (w == r.tb ? r.cb : 0ULL);
    lays.push_cont(0u, uint8_t(r.ko), c, r.bk.once, r.bk.twice, r.bk.three_plus, r.inv);
  }

  template <typename Mass>
  [[gnu::always_inline]] static inline void plan_apply_tier(
      const gated::Cfg& cfg, Mass& keep, std::vector<double>& b_facs, Mass* ma, Mass* mb, const TierRow& r) {
    if (!r) return;
    const size_t bi = Discounts::pidx(r.ko, 0u, 0u);
    if (r.ca) *ma += keep * gated::base_cont_r(cfg, bi, r.ca, r.inv);
    if (r.cb) *mb += keep * gated::base_cont_r(cfg, bi, r.cb, r.inv);
    keep *= gated::base_gam(cfg, bi, r.bk.once, r.bk.twice, r.bk.three_plus, r.inv);
    b_facs.push_back(gated::base_bfac(r.bk.once, r.bk.twice, r.bk.three_plus, r.inv));
  }

  struct PrefixRow { uint32_t z, u, last; };
  struct WordCounts { uint32_t full, prefix; };
  [[gnu::always_inline]] static inline WordCounts cache_loo_step(const ExclTable& ex, PrefixRow* rows, const uint32_t* doc,
                                         uint32_t i, uint32_t y, gated::CacheSteps& steps) {
    const auto* nds = ex.nodes.data();
    const size_t pos = ex.e_beg + i;
    uint32_t vi = ex.rep_vi[i - 1], target = ex.rep_vi[i];
    const IdxT par = ex.p2_par[i], prev = ex.p2_par[i - 1];
    const bool pair_seen = size_t(par) >= ex.e_beg && size_t(par) < pos;
    steps.clear();
    // Nested suffixes have the same prefix end positions iff their counts
    // agree. Emit one step per intersection of that class with an octave.
    uint32_t last_z = 0, last_band = 0;
    auto push = [&](uint32_t lo, uint32_t hi, uint32_t z, uint32_t u, uint32_t c, bool hit) {
      uint32_t b = gated::octave_band(hi) + 1u;
      if (z == last_z && b == last_band + 1u) --b;
      last_z = z;
      last_band = gated::octave_band(lo);
      while (b > last_band) {
        --b;
        steps.push_back({z, u, c, uint8_t(std::min(b, uint32_t(gated::kSufOBins - 1u))), uint8_t(hit)});
      }
    };
    if (size_t(prev) >= ex.e_beg && size_t(prev) < pos - 1) {
      const uint32_t hi = std::min(i, ex.p2_l2[i - 1]), n = vi == UINT32_MAX ? 0 : nds[vi].len;
      if (hi > n) {
        const bool hit = doc[size_t(prev) + 1 - ex.e_beg] == y;
        push(n + 1u, hi, 1u, 1u, uint32_t(hit), hit);
      }
    }
    // Jump directly along nearest strict ancestors with occ_e > 1 (precomputed in near_act).
    for (uint32_t cur = (vi != UINT32_MAX && nds[vi].occ_e <= 1u) ? nds[vi].near_act : vi; cur != UINT32_MAX; cur = nds[cur].near_act) {
      const auto& nd = nds[cur];
      const uint32_t hi = std::min(nd.len, i), d = hi + 1u;
      auto& r = rows[cur];
      if (const uint32_t z = r.z++) {
        // Longer histories have already acquired the current end position.
        uint32_t c = 0;
        if (target != UINT32_MAX && d <= nds[target].len) {
          while (nds[target].parent_len >= d) target = nds[target].parent_vi;
          c = rows[target].z;
        } else if (pair_seen && d <= ex.p2_l2[i]) c = 1;
        push(nd.parent_len + 1u, hi, z, r.u, c, r.last == y);
        r.u += (c == 0);
      } else r.u = 1;
      r.last = y;
    }
    std::reverse(steps.begin(), steps.end());
    if (target == UINT32_MAX) return {1u + uint32_t(ex.is_excl_leaf(size_t(par))), uint32_t(pair_seen)};
    while (nds[target].parent_vi != UINT32_MAX) target = nds[target].parent_vi;
    return {nds[target].occ_e, rows[target].z};
  }

  struct LooCacheTrack {
    BigVec<PrefixRow> rows;
    std::unique_ptr<doc_cache::State> cs;
    DocCounts doc_cnt{0};
    gated::CacheSteps csteps;
    bool use_trie = false;
    uint32_t distinct = 1;
    void init_doc(uint32_t vocab, const ExclTable& ex, const uint32_t* doc, uint32_t Le, bool count_tokens) {
      // Rows jump directly across occ_e<=1 nodes (near_act), so only pathological documents (row_work proxy
      // precomputed during exclusion build) fall back to the compressed trie.
      use_trie = ex.row_work > 64ULL * Le;
      if (use_trie) {
        if (!cs) { cs = std::make_unique<doc_cache::State>(); cs->init(vocab); }
        cs->reset(); cs->observe_first(doc[0]);
        if (count_tokens) { doc_cnt.clear(); doc_cnt.add_doc(doc, Le); }
      } else rows.assign(ex.nodes.size(), PrefixRow{});
      distinct = 1;
    }
    uint32_t step(const ExclTable& ex, const uint32_t* doc, uint32_t i, uint32_t y, bool need_full_cnt,
                  uint32_t& U0, uint32_t& c0) {
      if (use_trie) {
        em_run_cache_step(*cs, doc, i, y, UINT32_MAX, U0, c0, csteps);
        return need_full_cnt ? doc_cnt.get(y) : 0u;
      }
      const WordCounts wc = cache_loo_step(ex, rows.data(), doc, i, y, csteps);
      U0 = distinct; c0 = wc.prefix;
      distinct += (c0 == 0);
      return wc.full;
    }
  };

  // Shared corpus LOO pass: AccumStats=true accumulates gate attributions for both calibration objectives,
  // AccumStats=false accumulates per-document bits (and optional per-token bits). BaseOnlyStats accumulates only
  // base-layer stats while keeping the identical cache forward pass and gate-scaled adjoint (bit-identical base params).
  template <bool AccumStats, bool UseCache, bool BaseOnlyStats = false>
  void run_loo_corpus_pass(const gated::Cfg& cfg, const std::vector<size_t>& dorder,
                           std::vector<gated::Acc>* accs, std::vector<double>* losses, double* out_bits) const {
    const int nt = worker_count(dorder.size(), threads);
    if constexpr (AccumStats) accs->assign(size_t(nt), gated::Acc{});
    else losses->assign(n_docs, 0.0);
    run_corpus_loo_batches(dorder, nt, [&](int tid, auto&& run_loop) {
      LooCacheTrack ct;
      gated::LayerBuf<64> lays;
      gated::BackBuf<gated::LayerBack> lback_buf;
      gated::BackBuf<gated::CacheBack> cback_buf;
      run_loop([&](size_t idx, const LooDocCtx& ctx) {
        const uint32_t* doc = ctx.doc;
        const uint32_t Le = ctx.Le;
        if (!Le) return;
        ExclTable& ex = *ctx.ex;
        const Statistics<true> stats{*this, &ex};
        const FoldTotals fold = stats.totals();
        double inv_fold_emp = 0.0, inv_fold_conts = 0.0, eps_over_V = 0.0, sum = 0.0;
        double* out = nullptr;
        if constexpr (UseCache) ct.init_doc(V, ex, doc, Le, AccumStats && !BaseOnlyStats);
        if constexpr (AccumStats) {
          if constexpr (!BaseOnlyStats) inv_fold_emp = 1.0 / (double(fold.tokens) + kUnigramEps * double(V));
          inv_fold_conts = fold.continuations ? (1.0 - kUnigramEps) / double(fold.continuations) : 0.0;
          eps_over_V = kUnigramEps / double(V);
        } else {
          const size_t d = dorder[idx];
          out = out_bits ? out_bits + (size_t(doc_starts[d]) - d) : nullptr;
          (*losses)[d] = sum = token_bits(stats.empirical(doc[0], fold, false));
          if (out) out[0] = sum;
          if (Le == 1u) return;
        }
        // First-occurrence tokens contribute (W * pi0 * p_in) = 1 (to ~1 ULP) to the matching order-1 pi0 gate's B
        // and zero to phi0; tally them as exact integers per doc instead of running the FP step.
        [[maybe_unused]] uint32_t ord1_first[gated::kU0Bins]{};
        LooWalkState ws;
        advance_loo_walk_state(ex, ws, 0u);
        for (uint32_t i = 1u; i < Le; ++i) {
          const uint32_t y = doc[i];
          const double q_0 = AccumStats
              ? (fold.continuations ? (inv_fold_conts * double(stats.loo_root_cs(y)) + eps_over_V) : (1.0 / double(V)))
              : stats.continuation(y, fold);
          lays.clear();
          walk_loo_rep_step<false>(ex, ws, i, y, EmVis{lays});
          [[maybe_unused]] uint32_t U0 = 0, c0 = 0, d_cnt = 0;
          if constexpr (UseCache) d_cnt = ct.step(ex, doc, i, y, AccumStats && !BaseOnlyStats, U0, c0);
          if constexpr (AccumStats) {
            auto& acc = (*accs)[size_t(tid)];
            if constexpr (!BaseOnlyStats) {
              if (!c0 && U0) ++ord1_first[gated::u0_bin_of(uint64_t(i), U0)];
              else {
                const uint64_t r_occ = uint64_t(root_occ[y]);
                const double q_0_emp = (double(r_occ > d_cnt ? r_occ - d_cnt : 0ULL) + kUnigramEps) * inv_fold_emp;
                (void)gated::eval_ord1_cache(cfg, q_0_emp, uint64_t(i), U0, c0, acc.A.data(), acc.B.data());
              }
            }
            (void)gated::eval_token<true, BaseOnlyStats>(cfg, q_0, lays.data(), lays.size(), true, uint64_t(i), U0, c0, ct.csteps,
                                                         acc.A.data(), acc.B.data(), lback_buf.ensure(lays.size()), cback_buf.ensure(ct.csteps.size()));
          } else {
            const double bits = token_bits(gated::eval_token<false>(cfg, q_0, lays.data(), lays.size(), UseCache,
                                                                    uint64_t(i), U0, c0, ct.csteps, nullptr, nullptr));
            sum += bits;
            if (out) out[i] = bits;
          }
        }
        if constexpr (AccumStats) {
          for (uint32_t b = 0; b < gated::kU0Bins; ++b)
            if (ord1_first[b]) (*accs)[size_t(tid)].B[gated::idx_cache_ord1_pi0(b)] += double(ord1_first[b]);
        } else (*losses)[dorder[idx]] = sum;
      });
    });
  }

  void em_tree_loo_estep(const gated::Params& params, gated::Params& out_A, gated::Params& out_B, bool base_only_stats = false) override {
    gated::Cfg cfg{params};
    cfg.build_base_tables();
    const std::vector<size_t> dorder = sorted_docs(2u, true);
    std::vector<gated::Acc> accs;
    if (!dorder.empty()) {
      if (base_only_stats) run_loo_corpus_pass<true, true, true>(cfg, dorder, &accs, nullptr, nullptr);
      else run_loo_corpus_pass<true, true>(cfg, dorder, &accs, nullptr, nullptr);
    }
    std::array<long double, gated::kTotalNP> tot_A{}, tot_B{};
    for (const auto& a : accs) for (size_t j = 0; j < gated::kTotalNP; ++j) { tot_A[j] += a.A[j]; tot_B[j] += a.B[j]; }
    for (size_t j = 0; j < gated::kTotalNP; ++j) { out_A[j] = static_cast<double>(tot_A[j]); out_B[j] = static_cast<double>(tot_B[j]); }
  }

  bool prepare_em_tree_query(uint32_t order, size_t max_len, bool use_cache) {
    if (max_len <= 1) return false;
    if (order >= 2u && order <= max_len) std::call_once(top_init, [&] {
      top_counts.alloc_zero(edges.size() / kWideRow);
    });
    return use_cache;
  }

  // Decoded view of one suffix-chain node (cold/hot folded into one place, continuation buckets pre-decoded).
  // Callers compute next_k lazily at the loop tail so the issued prefetch of next_v has lead time.
  struct ChainNode {
    IdxT v = 0, next_v = 0, dst = 0;
    uint64_t lo_e = 0, hi_e = 0;
    uint32_t v_len = 0, d0 = 1, b1 = 0, b2 = 0;
    bool is_inl = false, has_sep = false;
  };

  template <EdgeSpec ES, bool NeedDst>
  [[gnu::always_inline]] inline void read_chain_node(ChainNode& nd, uint32_t w) const {
    const size_t vs = size_t(nd.v);
    with_node(vs, [&](const auto& x, size_t i) __attribute__((always_inline)) {
      nd.next_v = static_cast<IdxT>(link_at(i, x));
      nd.is_inl = node_is_inl(x) != 0u;
      if constexpr (kIsColdNode<decltype(x)>) {
        nd.v_len = cold_len(x);
        nd.has_sep = !nd.is_inl && cold_has_sep(x);
        if (!nd.is_inl) { nd.lo_e = node_edge_lo(i, x); nd.hi_e = node_edge_hi(i, x); nd.b1 = cold_b1(x); nd.b2 = cold_b2(x); }
      } else {
        nd.v_len = len16_or_ov(x.len16, i);
        nd.has_sep = flat_has_sep(x) != 0u;
        if (!nd.is_inl) {
          nd.lo_e = uint64_t(x.edge_begin); nd.hi_e = uint64_t(flat_nodes[i + 1].edge_begin);
          nd.b1 = ov16(x.full.b1_16, i, kOvB1); nd.b2 = ov16(x.full.b2_16, i, kOvB2);
        }
      }
      if constexpr (NeedDst) if (nd.is_inl) nd.dst = inl_trans<ES>(x, w);
    });
    if (nd.is_inl) nd.d0 = 1u;
    else {
      nd.d0 = uint32_t(nd.hi_e - nd.lo_e) - uint32_t(nd.has_sep);
      if constexpr (NeedDst) nd.dst = edges.template find_dst_spec<ES>(nd.lo_e, nd.hi_e, w);
    }
    if (nd.next_v) prefetch_node_range(size_t(nd.next_v));
  }

  [[gnu::always_inline]] inline uint64_t raw_tf_full(const ChainNode& nd) const {
    const IdxT sd = (!nd.is_inl && nd.has_sep) ? edges.dst_at(size_t(nd.hi_e) - 1) : IdxT(0);
    return uint64_t(node_occ(size_t(nd.v))) - (sd ? uint64_t(occ_any(sd)) : 0ULL);
  }

  [[gnu::always_inline]] static inline DiscountBuckets cont_buckets_full(const ChainNode& nd, uint64_t tot) {
    if (nd.is_inl) return inline_cont_buckets(tot);
    if (tot == uint64_t(nd.d0)) return {nd.d0, 0u, 0u};
    return {nd.d0 - nd.b1 - nd.b2, nd.b1, nd.b2};
  }

  template <size_t kCap>
  [[gnu::always_inline]] static inline void push_cont_row(
      gated::LayerBuf<kCap>& lays, uint64_t tot, uint32_t ko, uint64_t c, const DiscountBuckets& bk, double inv_val) {
    lays.push_cont(uint8_t(Discounts::rbin(tot)), uint8_t(std::min(ko, Discounts::k_ord)), c,
                   bk.once, bk.twice, bk.three_plus, inv_val);
  }

  struct ChainStep {
    ChainNode nv{};
    uint32_t k = 0, lo = 0, hi = 0;
    bool is_raw = false, is_cont = false;
  };

  // Shared suffix-chain walk for layer collection and planning (upper tiers consume raw first via caller).
  template <bool OrderInf, EdgeSpec ES, bool NeedDst, typename Fn>
  [[gnu::always_inline]] inline void walk_suffix_chain(const Cursor& st, uint32_t w, bool& raw, Fn&& fn) const {
    IdxT v = st.v3;
    uint32_t k = st.l3;
    for (bool first = true; v && k; first = false) {
      ChainStep cs;
      cs.nv.v = v; cs.k = k;
      read_chain_node<ES, NeedDst>(cs.nv, w);
      cs.is_raw = !OrderInf && raw;
      cs.is_cont = !cs.is_raw && (!first || cs.nv.v_len == k);
      cs.hi = (cs.is_raw || cs.is_cont) ? (k - 1u) : k;
      const uint32_t next_k = cs.nv.next_v ? context_len(size_t(cs.nv.next_v)) : 0u;
      cs.lo = next_k + 1u;
      fn(cs);
      v = cs.nv.next_v; k = next_k; raw = false;
    }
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
    visit_upper_tiers<OrderInf>(st, order, raw, next_leaf, p2_ya, p2_yb,
      [&](uint32_t nl, bool is_raw, uint32_t lo, uint32_t hi) {
        if constexpr (!OrderInf) if (is_raw) push_tier_row(lays, w, leaf_raw_tier(nl, order));
        if (lo <= hi) lays.push_unif(0u, lo + 1u, hi + 1u, (w == nl) ? 1.0 : 0.0);
      },
      [&](uint32_t ya, uint32_t yb, bool va, bool vb, bool raw_p2, bool is_exact, uint32_t ko, uint32_t deg, uint32_t lo, uint32_t hi, uint32_t k, size_t pa, size_t pb) {
        const bool live = (va && w == ya) || (vb && w == yb);
        if (raw_p2 || is_exact) push_tier_row(lays, w, p2_exact_tier(ya, yb, va, vb, raw_p2, ko, k, pa, pb));
        if (lo <= hi && deg) lays.push_unif(uint8_t(Discounts::rbin(uint64_t(deg))), lo + 1u, hi + 1u, live ? fast_inv_count(deg) : 0.0);
      });
    const Statistics<false> full{*this, nullptr};
    auto record = [&](IdxT dst, uint32_t depth) {
      if constexpr (LOO) hit.record_dst(*loo_stats, dst, depth); else hit.record_dst(full, dst, depth);
    };
    walk_suffix_chain<OrderInf, ES, true>(st, w, raw, [&](const ChainStep& cs) {
      const ChainNode& nv = cs.nv;
      const IdxT v = nv.v;
      const ExclNode *target = nullptr, *nd = LOO ? loo_stats->correction(v) : nullptr;
      const bool corr = LOO && nd;
      const bool live = LOO ? loo_stats->alive(nv.dst, &target) : (nv.dst != 0);
      if (live) record(nv.dst, cs.k);
      if constexpr (!OrderInf) if (cs.is_raw) {
        const uint64_t tf = raw_tf_full(nv);
        const uint64_t lost = corr ? loo_stats->ex->raw_nodes[size_t(nd - loo_stats->ex->nodes.data())].eff_e : 0ULL;
        if (tf > lost) {
          const uint64_t kept = tf - lost, end = nv.hi_e - uint64_t(nv.has_sep);
          const uint64_t c = live ? (LOO ? loo_stats->raw_at(nv.dst, nd, w) : uint64_t(occ_any(nv.dst))) : 0ULL;
          const DiscountBuckets bk = !corr ? raw_buckets(end, nv.d0, tf)
                                           : loo_stats->template raw_buckets_loo<ES>(v, *nd, end, nv.d0, tf);
          push_cont_row(lays, kept, order, c, bk, fast_inv_count(kept));
        }
      }
      if (cs.is_cont) {
        const uint64_t tot = corr ? (nd->tot_cs_loo > 0 ? uint64_t(nd->tot_cs_loo) : 0ULL) : uint64_t(node_tot_cs(size_t(v)));
        if (tot) {
          const DiscountBuckets bk = corr ? DiscountBuckets{uint32_t(nd->b0_loo), uint32_t(nd->b1_loo), uint32_t(nd->b2_loo)}
                                          : cont_buckets_full(nv, tot);
          uint64_t c = 0ULL;
          if (live) {
            if (nv.is_inl && !corr) c = tot;
            else if constexpr (LOO) c = uint64_t(loo_stats->cstar_at(LinkT(cs.k), nv.dst, target));
            else c = uint64_t(cstar_at_noloo(LinkT(cs.k), nv.dst));
          }
          push_cont_row(lays, tot, cs.k + 1u, c, bk, fast_inv_count(tot));
        }
      }
      const uint32_t deg = corr ? (nd->deg_loo > 0 ? uint32_t(nd->deg_loo) : 0u) : nv.d0;
      if (cs.lo <= cs.hi && deg)
        lays.push_unif(uint8_t(Discounts::rbin(uint64_t(deg))), cs.lo + 1u, cs.hi + 1u, live ? fast_inv_count(deg) : 0.0);
    });
    if constexpr (LOO) st.apply_hits(*loo_stats, w, hit);
    else {
      // Reuse the upper-tier next-token probes already read this step instead of touching packed corpus again.
      st.extend_upper(had_leaf && next_leaf == w, had_p2 && p2_ya == w, had_p2 && p2_yb == w, hit);
      if (!hit.v3) if (const IdxT r = root_trans[w]) record(r, 0u);
      st.set_from_hit(hit);
    }
  }

  template <bool LOO, bool OrderInf, EdgeSpec ES>
  [[gnu::noinline]] double em_tree_score_doc_impl(
      const Statistics<true>* stats_p, const uint32_t* doc, uint32_t length, uint32_t order,
      const gated::Cfg& cfg, double* out, doc_cache::State* cs,
      gated::LayerBuf<64>& lays, gated::CacheSteps& csteps, Overlap* overlap = nullptr) const {
    if (!length) return 0.0;
    const uint32_t w0 = doc[0];
    if (__builtin_expect(w0 >= V, 0)) return -1.0;
    const uint32_t max_d = doc_cache::max_depth_for(order);
    const FoldTotals totals = LOO ? stats_p->totals() : FoldTotals{};
    const double p0 = LOO ? stats_p->empirical(w0, totals, !max_d) : p_emp[w0];
    const double b0 = token_bits(p0);
    double sum = b0;
    if (out) out[0] = b0;
    Cursor st;
    if (max_d) {
      if constexpr (!LOO) st = init_cursor(w0);
      else st.apply_hits(*stats_p, w0, {});
    } else lays.clear();
    if constexpr (OrderInf && !LOO) if (overlap) overlap->observe(st, 1u);
    if (length == 1u) return sum;
    if (cs) { cs->reset(); cs->observe_first(w0); }
    for (uint32_t i = 1u; i < length; ++i) {
      const uint32_t w = doc[i];
      if (__builtin_expect(w >= V, 0)) return -1.0;
      if (max_d) {
        if constexpr (!LOO) {
          __builtin_prefetch(p1.data() + w, 0, 1);
          __builtin_prefetch(root_trans.data() + w, 0, 1);
          auto pf_next = [&](bool active, size_t pos) { if (active && pos + 1 < corpus_len) corpus.prefetch_at(pos + 1); };
          pf_next(st.in_leaf, st.leaf_pos);
          pf_next(st.in_p2, st.p2_a);
          pf_next(st.in_p2, st.p2_b);
        }
        em_tree_collect_layers<LOO, OrderInf, ES>(st, w, order, stats_p, lays);
        if constexpr (OrderInf && !LOO) if (overlap) overlap->observe(st, i + 1u);
      }
      const double q_0 = max_d ? (LOO ? stats_p->continuation(w, totals) : p1[w])
                               : (LOO ? stats_p->empirical(w, totals, true) : p_emp[w]);
      uint32_t U0_cache = 0, c0_cache = 0;
      if (cs) em_run_cache_step(*cs, doc, i, w, max_d, U0_cache, c0_cache, csteps);
      const double p = cs && !max_d
          ? gated::cache_uni_step<true>(q_0, cfg, 0u, i, U0_cache, c0_cache)
          : gated::eval_token<false>(cfg, q_0, lays.data(), lays.size(), cs != nullptr, i,
                                     U0_cache, c0_cache, csteps, nullptr, nullptr);
      const double bits = token_bits(p);
      sum += bits;
      if (out) out[i] = bits;
    }
    return sum;
  }

  struct ScoreScratch {
    doc_cache::State cs;
    ExclTable excluded;
    gated::LayerBuf<64> lays;
    gated::CacheSteps csteps;
    std::vector<uint32_t> buffer;
    uint32_t excluded_first = 0;
    bool use_cache_eff = false;
    void init(uint32_t vocab, bool cache_eff) { excluded_first = vocab; use_cache_eff = cache_eff; if (cache_eff) cs.init(vocab); }
    template <bool OrderInf, EdgeSpec ES, typename LooTag>
    double score(const CompactModel& m, LooTag, const uint32_t* doc, uint32_t length, uint32_t order,
                 const gated::Cfg& cfg, double* out, Overlap* ov = nullptr) {
      constexpr bool LOO = LooTag::value;
      const Statistics<true> f{m, &excluded};
      return m.template em_tree_score_doc_impl<LOO, OrderInf, ES>(
          LOO ? &f : nullptr, doc, length, order, cfg, out, use_cache_eff ? &cs : nullptr, lays, csteps, ov);
    }
  };

  template <typename BodyFn>
  void run_score_workers(size_t n_tasks, bool use_cache_eff, BodyFn&& body) const {
    const int nt = worker_count(n_tasks, threads);
    parallel_for(size_t(nt), nt, [&](size_t, size_t, int) {
      ScoreScratch ws;
      ws.init(V, use_cache_eff);
      body(ws);
    });
  }

  template <bool OrderInf, EdgeSpec ES>
  double em_tree_eval_docs_impl(Documents& docs, uint32_t order, double loo, const gated::Cfg& cfg,
                                bool use_cache_eff, double* out_bits) const {
    std::vector<double> doc_bits(docs.size(), 0.0);
    const size_t batch = use_cache_eff ? 2 : 4;
    const bool do_loo = loo >= 0 && total_tokens;
    run_score_workers((docs.nonempty.size() + batch - 1) / batch, use_cache_eff, [&](ScoreScratch& ws) {
      Overlap overlap;
      docs.consume(batch, [&](size_t d) {
        const uint32_t* doc = docs[d];
        const uint32_t length = docs.lens[d];
        double* out = out_bits ? out_bits + docs.offsets[d] : nullptr;
        auto score_full = [&](Overlap* capture = nullptr) {
          return ws.template score<OrderInf, ES>(*this, std::false_type{}, doc, length, order, cfg, out, capture);
        };
        if (!do_loo) { doc_bits[d] = score_full(); return; }
        if (std::any_of(doc, doc + length, [&](uint32_t w) { return w >= V; })) { doc_bits[d] = -1.0; return; }
        size_t beg = 0, end = 0;
        uint32_t leaf_from = UINT32_MAX;
        const bool excerpt = !find_exact_doc_t<ES>(doc, length, beg, end, leaf_from);
        if (excerpt) {
          overlap.reset();
          const bool fused = OrderInf && loo > 0;
          if (fused) doc_bits[d] = score_full(&overlap);
          else {
            const Statistics<false> full{*this, nullptr};
            Cursor st;
            for (uint32_t i = 0; i < length; ++i) { st.template advance<ES>(full, doc[i]); overlap.observe(st, i + 1u); }
          }
          if (!overlap.match(*this, length, loo, beg, end)) {
            if (!fused) doc_bits[d] = score_full();
            return;
          }
        }
        ExclTable& ex = ws.excluded;
        if (beg >= end || ex.e_beg != beg || ex.e_end != end || ws.excluded_first != doc[0]) {
          const uint32_t* source = excerpt ? doc_view(beg, end, ws.buffer) : doc;
          const uint32_t source_len = excerpt ? uint32_t(end - beg) : length;
          if (excerpt) leaf_from = doc_leaf_from_t<ES>(source, source_len);
          build_excl_table_t<ES>(source, source_len, ex, beg, end, leaf_from, doc[0], order);
          ws.excluded_first = beg < end ? doc[0] : V;
        }
        doc_bits[d] = ws.template score<OrderInf, ES>(*this, std::true_type{}, doc, length, order, cfg, out);
      });
    });
    return sum_doc_bits(doc_bits);
  }

  double em_tree_eval_bits(const uint32_t* tokens, const uint32_t* lens, size_t n_docs_q,
                           uint32_t order, double loo, bool use_cache, double* out_bits) override {
    Documents docs(tokens, lens, n_docs_q);
    if (docs.total() == 0) return 0.0;
    if (loo >= 0 && is_own_corpus_exact(docs, threads))
      return em_tree_corpus_bits(order, true, use_cache, nullptr, &docs, out_bits);
    docs.schedule();
    const bool use_cache_eff = prepare_em_tree_query(order, lens[docs.nonempty.front()], use_cache);
    return dispatch_order_mode(order, [&](auto oi, auto es) {
      return em_tree_eval_docs_impl<decltype(oi)::value, decltype(es)::value>(docs, order, loo, cfg_, use_cache_eff, out_bits);
    });
  }

  double em_tree_train_bits(uint32_t order, bool loo, bool use_cache,
                            const gated::Cfg* custom_cfg = nullptr) override {
    return em_tree_corpus_bits(order, loo, use_cache, custom_cfg, nullptr, nullptr);
  }

  double em_tree_train_bits_inf_loo_fast(bool use_cache_eff, const gated::Cfg& cfg, double* out_bits = nullptr) const {
    const std::vector<size_t> dorder = sorted_docs();
    if (dorder.empty()) return 0.0;
    std::vector<double> losses;
    if (use_cache_eff) run_loo_corpus_pass<false, true>(cfg, dorder, nullptr, &losses, out_bits);
    else run_loo_corpus_pass<false, false>(cfg, dorder, nullptr, &losses, out_bits);
    return sum_doc_bits(losses);
  }

  double em_tree_corpus_bits(uint32_t order, bool loo, bool use_cache, const gated::Cfg* custom_cfg,
                             const Documents* known_docs, double* out_bits) {
    if (!n_docs || !total_tokens) return 0.0;
    const bool use_cache_eff = prepare_em_tree_query(order, max_doc_len, use_cache);
    const gated::Cfg& cfg = custom_cfg ? *custom_cfg : cfg_;
    if (order == 0u && loo) return em_tree_train_bits_inf_loo_fast(use_cache_eff, cfg, out_bits);
    const size_t chunk = use_cache_eff ? 2 : 4;
    std::vector<double> losses(n_docs, 0.0);
    const std::vector<size_t> dorder = ((known_docs && max_doc_len > 1) || (use_cache_eff && threads > 1)) ? sorted_docs() : std::vector<size_t>{};
    const size_t count = dorder.empty() ? n_docs : dorder.size();
    dispatch_order_mode(order, [&](auto oi_t, auto es_t) -> double {
      constexpr bool OI = decltype(oi_t)::value;
      constexpr EdgeSpec ES = decltype(es_t)::value;
      auto run_mode = [&](auto loo_tag) {
        constexpr bool LOO = decltype(loo_tag)::value;
        std::atomic<size_t> next{0};
        run_score_workers(count, use_cache_eff, [&](ScoreScratch& ws) {
          steal_range(next, count, chunk, [&](size_t k) {
            const size_t d = dorder.empty() ? k : dorder[k];
            const size_t begin = size_t(doc_starts[d]) + 1, end = size_t(doc_starts[d + 1]);
            if (begin == end) return;
            const uint32_t length = uint32_t(end - begin);
            const uint32_t* doc = known_docs ? (*known_docs)[d] : doc_view(begin, end, ws.buffer);
            double* out = out_bits ? out_bits + (begin - d - 1) : nullptr;
            if constexpr (LOO) build_excl_table_t<ES>(doc, length, ws.excluded, begin, end, doc_leaf_from_t<ES>(doc, length), doc[0], order);
            losses[d] = ws.template score<OI, ES>(*this, loo_tag, doc, length, order, cfg, out);
          });
        });
      };
      if (loo) run_mode(std::true_type{}); else run_mode(std::false_type{});
      return 0.0;
    });
    return sum_doc_bits(losses);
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
  struct EmBasePlan {
    struct Step {
      IdxT v = 0;
      uint32_t k = 0;
      bool is_raw = false, is_cont = false, is_inl = false, has_sep = false;
      uint64_t lo_e = 0, hi_e = 0;
      uint8_t ko[2]{0, 0}, bin[2]{0, 0};  // [0] = raw layer, [1] = continuation layer
      uint64_t tot[2]{0, 0};
      Mass keep[2] = {Mass(0.0), Mass(0.0)};
      Mass share_int = 0.0;
      [[gnu::always_inline]] Mass cont_r(const gated::Cfg& cfg, bool raw_layer, uint64_t c, Mass mult) const {
        const int li = raw_layer ? 0 : 1;
        const size_t bi = Discounts::pidx(ko[li], bin[li], 0u);
        return (mult * keep[li]) * gated::base_cont_r(cfg, bi, c, fast_inv_count(tot[li]));
      }
    };
    uint32_t leaf_tok = 0, p2_tok_a = 0, p2_tok_b = 0;
    Mass leaf_mass = 0.0, p2_mass_a = 0.0, p2_mass_b = 0.0, keep_total = 1.0;
    double b_ref = 1.0;
    std::vector<Step> nodes;
    std::vector<double> b_facs;
  };

  template <typename Mass>
  struct EmCachePlan {
    struct RawStep { uint32_t nid, oband; };
    struct Step { uint32_t nid = 0, last_tok = 0; Mass w_last = 0.0, w_cnt = 0.0; };
    Mass scale_glob = 1.0, w0_unif = 0.0, w0_exc = 0.0;
    std::vector<RawStep> raw;
    std::vector<Step> steps;
  };

  struct EmTlsPlans { EmBasePlan<double> base; EmCachePlan<double> cache; };
  static inline EmTlsPlans& tls_em_plans() { static thread_local EmTlsPlans p; return p; }

  template <typename Mass>
  void build_em_base_plan(Cursor st, uint32_t order, const gated::Cfg& cfg, EmBasePlan<Mass>& plan) const {
    const bool order_inf = (order == 0u);
    bool raw = order_inf ? false : st.trim(*this, order);
    plan.leaf_tok = plan.p2_tok_a = plan.p2_tok_b = V;
    plan.leaf_mass = plan.p2_mass_a = plan.p2_mass_b = 0.0;
    plan.nodes.clear(); plan.b_facs.clear();
    Mass keep = 1.0;
    auto push_unif = [&](uint32_t lo, uint32_t hi, uint32_t deg, Mass& out_share) {
      const uint32_t lo_ord = lo + 1u, hi_e = hi + 1u;
      const size_t bin = Discounts::rbin(uint64_t(deg));
      const double k_s = cfg.product_ord(lo_ord, hi_e, bin);
      out_share = keep * ((1.0 - k_s) * fast_inv_count(deg));
      if constexpr (std::is_same_v<Mass, LogMass>) {
        keep *= cfg.product_ord(lo_ord, std::min(hi_e, Discounts::k_ord - 1u), bin);
        if (hi_e >= Discounts::k_ord) {
          const uint32_t n_tail = hi_e - std::max(lo_ord, Discounts::k_ord) + 1u;
          keep.ln += double(n_tail) * std::log(cfg.p[Discounts::pidx(Discounts::k_ord, bin, 0u)]);
        }
      } else keep *= k_s;
      plan.b_facs.push_back(gated::pow2_neg(hi_e - lo_ord + 1u));
    };
    auto run_mode = [&](auto oi_tag) {
      constexpr bool OrderInf = decltype(oi_tag)::value;
      uint32_t tmp_nl = V, tmp_ya = V, tmp_yb = V;
      visit_upper_tiers<OrderInf>(st, order, raw, tmp_nl, tmp_ya, tmp_yb,
        [&](uint32_t nl, bool is_raw, uint32_t lo, uint32_t hi) {
          plan.leaf_tok = nl;
          if (is_raw) plan_apply_tier(cfg, keep, plan.b_facs, &plan.leaf_mass, static_cast<Mass*>(nullptr), leaf_raw_tier(nl, order));
          if (lo <= hi) { Mass sh; push_unif(lo, hi, 1u, sh); plan.leaf_mass += sh; }
        },
        [&](uint32_t ya, uint32_t yb, bool va, bool vb, bool raw_p2, bool is_exact, uint32_t ko, uint32_t deg, uint32_t lo, uint32_t hi, uint32_t k, size_t pa, size_t pb) {
          if (va) plan.p2_tok_a = ya;
          if (vb && (!va || yb != ya)) plan.p2_tok_b = yb;
          if (raw_p2 || is_exact)
            plan_apply_tier(cfg, keep, plan.b_facs, &plan.p2_mass_a, &plan.p2_mass_b, p2_exact_tier(ya, yb, va, vb, raw_p2, ko, k, pa, pb));
          if (lo <= hi && deg) {
            Mass share;
            push_unif(lo, hi, deg, share);
            if (plan.p2_tok_a < V) plan.p2_mass_a += share;
            if (plan.p2_tok_b < V) plan.p2_mass_b += share;
          }
        });
      walk_suffix_chain<OrderInf, EdgeSpec::Runtime, false>(st, V, raw, [&](const ChainStep& cs) {
        const ChainNode& nv = cs.nv;
        typename EmBasePlan<Mass>::Step step{};
        step.v = nv.v; step.k = cs.k;
        step.is_inl = nv.is_inl; step.has_sep = nv.has_sep;
        step.lo_e = nv.lo_e; step.hi_e = nv.hi_e;
        auto add_layer = [&](bool raw_layer, uint64_t tot, uint32_t ko, const DiscountBuckets& bk) {
          const int li = raw_layer ? 0 : 1;
          const uint32_t bin = uint32_t(Discounts::rbin(tot)), ko_c = std::min(ko, Discounts::k_ord);
          const double inv_val = fast_inv_count(tot);
          (raw_layer ? step.is_raw : step.is_cont) = true;
          step.ko[li] = uint8_t(ko_c); step.bin[li] = uint8_t(bin);
          step.tot[li] = tot; step.keep[li] = keep;
          const size_t bi = Discounts::pidx(ko_c, bin, 0u);
          keep *= gated::base_gam(cfg, bi, bk.once, bk.twice, bk.three_plus, inv_val);
          plan.b_facs.push_back(gated::base_bfac(bk.once, bk.twice, bk.three_plus, inv_val));
        };
        if (cs.is_raw) if (const uint64_t tf = raw_tf_full(nv); tf > 0ULL)
          add_layer(true, tf, order, raw_buckets(nv.hi_e - uint64_t(nv.has_sep), nv.d0, tf));
        if (cs.is_cont) if (const uint64_t tot = uint64_t(node_tot_cs(size_t(nv.v))); tot > 0ULL)
          add_layer(false, tot, cs.k + 1u, cont_buckets_full(nv, tot));
        if (cs.lo <= cs.hi && nv.d0) push_unif(cs.lo, cs.hi, nv.d0, step.share_int);
        if (step.is_raw || step.is_cont || step.share_int > 0.0) plan.nodes.push_back(step);
      });
    };
    if (order_inf) run_mode(std::true_type{}); else run_mode(std::false_type{});
    plan.keep_total = keep;
    double b_ref = 1.0;
    for (size_t i = plan.b_facs.size(); i-- > 0;) b_ref *= plan.b_facs[i];
    plan.b_ref = b_ref;
  }

  template <typename Mass>
  void prepare_em_cache_plan(const doc_cache::State* cs, const uint32_t* hist, uint32_t pos,
                             double b_ref, const gated::Cfg& cfg, EmCachePlan<Mass>& cplan,
                             bool empirical) const {
    cplan.steps.clear(); cplan.raw.clear();
    cplan.scale_glob = 1.0;
    cplan.w0_unif = cplan.w0_exc = 0.0;
    if (!cs || pos == 0u) return;
    const uint32_t b7 = gated::b7_of(b_ref), U0 = cs->rt.distinct(), u0_bin = gated::u0_bin_of(pos, U0);
    const bool has_phi0 = (uint64_t(pos) > uint64_t(U0));
    const size_t pi0_idx = empirical ? gated::idx_cache_ord1_pi0(u0_bin)
                                     : gated::idx_cache_pi0(gated::pi0_b_of_b7(b7), u0_bin);
    const double pi0 = cfg.p[pi0_idx];
    const double phi0 = has_phi0 ? cfg.p[empirical ? gated::idx_cache_ord1_phi0(u0_bin) : gated::idx_cache_phi0(u0_bin)] : 0.0;
    cs->walk_readonly(hist, pos, [&](uint32_t nid, const auto&, uint32_t lo, uint32_t hi) {
      gated::for_octave_bands(lo, hi, [&](uint32_t oband) { cplan.raw.push_back({nid, oband}); });
    });
    Mass w_cur = 1.0;
    for (size_t t = cplan.raw.size(); t-- > 0;) {
      const auto [nid, oband] = cplan.raw[t];
      const auto& nd = cs->pat.nodes[nid - 1u];
      const double pi = cfg.p[gated::idx_cache_pi_suf(oband, b7, gated::zu_bin_of(nd.Z, nd.U))];
      const Mass w_loc = w_cur * (1.0 - pi);
      Mass w_last = w_loc, w_cnt = 0.0;
      if (nd.U > 1u) {
        const double psi = cfg.p[gated::idx_cache_psi_rec(oband)];
        w_last = w_loc * psi;
        w_cnt = w_loc * (1.0 - psi) * fast_inv_count(nd.Z);
      }
      if (!cplan.steps.empty() && cplan.steps.back().nid == nid) {
        cplan.steps.back().w_last += w_last;
        cplan.steps.back().w_cnt += w_cnt;
      } else cplan.steps.push_back({nid, hist[nd.ref_pos], w_last, w_cnt});
      w_cur *= pi;
    }
    cplan.scale_glob = w_cur * pi0;
    const Mass w_q0 = w_cur * (1.0 - pi0);
    if (U0 > 0u) {
      cplan.w0_unif = (has_phi0 ? w_q0 * (1.0 - phi0) : w_q0) / double(U0);
      if (has_phi0) cplan.w0_exc = w_q0 * phi0 / double(uint64_t(pos) - uint64_t(U0));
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
      cs->pat.for_each_follower(nd, [&](uint32_t tok, uint32_t cnt) { out[tok] += wc * double(cnt); });
      if (s.w_last > 0.0) out[s.last_tok] += s.w_last;
    }
  }

  using ReadoutRow = std::vector<double>;
  // Evict by frequency. Within each node, raw_ko == 0 denotes its sole continuation row.
  using ReadoutKey = std::tuple<IdxT, IdxT, uint8_t>;
  mutable std::mutex readout_mu;
  mutable std::map<ReadoutKey, std::shared_ptr<const ReadoutRow>> readout;
  mutable size_t readout_size = 0;

  template <class MassAt>
  std::shared_ptr<const ReadoutRow> readout_row(IdxT v, uint8_t raw_ko, uint64_t lo, uint64_t hi, MassAt mass) const {
    constexpr size_t limit = (8u << 20) / sizeof(double);
    const size_t degree = size_t(hi - lo);
    if (degree < kWideRow || degree > limit) return {};
    const ReadoutKey key(node_occ(size_t(v)), v, raw_ko);
    {
      std::lock_guard<std::mutex> lock(readout_mu);
      if (auto it = readout.find(key); it != readout.end()) return it->second;
      if (readout_size + degree > limit && key < readout.begin()->first) return {};
    }
    auto row = std::make_shared<ReadoutRow>();
    row->reserve(degree);
    for_flat_edges(lo, hi, [&](uint64_t, uint32_t, IdxT dst) { row->push_back(mass(dst)); });
    std::lock_guard<std::mutex> lock(readout_mu);
    if (readout.emplace(key, row).second) readout_size += degree;
    while (readout_size > limit) {
      readout_size -= readout.begin()->second->size();
      readout.erase(readout.begin());
    }
    return row;
  }

  template <typename Mass>
  void apply_em_base_plan(const EmBasePlan<Mass>& plan, const gated::Cfg& cfg, const double* prior, Mass mult, Mass* out) const {
    const Mass base_s = mult * plan.keep_total;
    for (uint32_t w = 0u; w < V; ++w) out[w] = base_s * prior[w];
    const uint32_t toks[3] = {plan.leaf_tok, plan.p2_tok_a, plan.p2_tok_b};
    const Mass masses[3] = {plan.leaf_mass, plan.p2_mass_a, plan.p2_mass_b};
    for (int t = 0; t < 3; ++t) if (toks[t] < V) out[toks[t]] += mult * masses[t];
    for (const auto& s : plan.nodes) {
      if (s.is_inl) {
        Mass add = mult * s.share_int;
        if (s.is_raw) add += s.cont_r(cfg, true, uint64_t(occ_any(node_inline_dst(size_t(s.v)))), mult);
        if (s.is_cont) add += s.cont_r(cfg, false, s.tot[1], mult);
        out[node_inline_tok(size_t(s.v))] += add;
        continue;
      }
      const uint64_t non_sep_end = s.hi_e - uint64_t(s.has_sep);
      const Mass share_m = mult * s.share_int;
      if (s.is_raw || s.is_cont) {
        const int li = s.is_raw ? 0 : 1;
        auto mass = [&](IdxT dst) {
          const uint64_t c = s.is_raw ? occ_any(dst) : cstar_at_noloo(LinkT(s.k), dst);
          return gated::base_cont_r(cfg, Discounts::pidx(s.ko[li], s.bin[li], 0u), c, fast_inv_count(s.tot[li]));
        };
        const Mass weight = mult * s.keep[li];
        const auto row = readout_row(s.v, s.ko[0], s.lo_e, non_sep_end, mass);
        for_flat_edges(s.lo_e, non_sep_end, [&](uint64_t e, uint32_t tok, IdxT dst) {
          out[tok] += share_m + weight * (row ? (*row)[size_t(e - s.lo_e)] : mass(dst));
        });
      } else if (share_m > 0.0) {
        for_flat_edges(s.lo_e, non_sep_end, [&](uint64_t, uint32_t tok, IdxT) { out[tok] += share_m; });
      }
    }
  }

  template <typename Mass>
  bool expand_em_plans(const Cursor& st, const uint32_t* hist, uint32_t pos, uint32_t order,
                       const gated::Cfg& cfg, const doc_cache::State* cs,
                       EmBasePlan<Mass>& base, EmCachePlan<Mass>& cache, Mass* out) const {
    const bool empirical = !pos || !doc_cache::max_depth_for(order);
    build_em_base_plan(st, order, cfg, base);
    if (cs) prepare_em_cache_plan(cs, hist, pos, base.b_ref, cfg, cache, empirical);
    const Mass scale = cs ? cache.scale_glob : Mass(1.0);
    if constexpr (std::is_same_v<Mass, double>) {
      constexpr double limit = std::numeric_limits<double>::min() / kUnigramEps;
      if (base.keep_total * scale < limit * double(V)) return false;
    }
    apply_em_base_plan(base, cfg, empirical ? p_emp.data() : p1.data(), scale, out);
    if (cs) apply_em_cache_sparse(cs, cache, out);
    return true;
  }

  // Returns true iff out_probs holds log-probabilities (double underflow fell back to LogMass).
  bool em_tree_predict_next_probs(const Cursor& st, const uint32_t* hist, size_t cur_len, uint32_t order,
                                  const gated::Cfg& cfg, const doc_cache::State* cs, double* out_probs) const {
    auto& tp = tls_em_plans();
    if (expand_em_plans(st, hist, uint32_t(cur_len), order, cfg, cs, tp.base, tp.cache, out_probs)) return false;
    EmBasePlan<LogMass> base;
    EmCachePlan<LogMass> cache;
    std::vector<LogMass> logs(V);
    expand_em_plans(st, hist, uint32_t(cur_len), order, cfg, cs, base, cache, logs.data());
    for (uint32_t w = 0; w < V; ++w) out_probs[w] = logs[w].ln;
    return true;
  }

  struct PrefixQueryCtx { doc_cache::State* cs = nullptr; Cursor st; };

  PrefixQueryCtx setup_prefix_query(const uint32_t* prefix, size_t prefix_len, size_t extra_len, uint32_t order, bool use_cache) {
    if (prefix_len + extra_len >= size_t(UINT32_MAX))
      throw std::overflow_error(extra_len ? "sequence length exceeds uint32_t limit" : "prefix length exceeds uint32_t limit");
    for (size_t i = 0; i < prefix_len; ++i) if (prefix[i] >= V) throw std::invalid_argument("token exceeds vocabulary");
    auto* cs = prepare_em_tree_query(order, prefix_len + std::max<size_t>(1u, extra_len), use_cache) ? &tls_cache_state(V) : nullptr;
    const Statistics<false> full{*this, nullptr};
    const size_t start = order && prefix_len >= order ? prefix_len - (order - 1u) : 0;
    const uint32_t depth = doc_cache::max_depth_for(order);
    Cursor st;
    for (size_t i = cs ? 0 : start; i < prefix_len; ++i) {
      if (i >= start) st.advance(full, prefix[i], order);
      if (cs) cs->update_only(prefix, uint32_t(i), prefix[i], depth);
    }
    return {cs, st};
  }

  void em_tree_next_probs(const uint32_t* prefix, size_t prefix_len, uint32_t order,
                          bool use_cache, double* out_probs) override {
    const auto [cs, st] = setup_prefix_query(prefix, prefix_len, 0u, order, use_cache);
    if (em_tree_predict_next_probs(st, prefix, prefix_len, order, cfg_, cs, out_probs))
      for (uint32_t w = 0; w < V; ++w)
        out_probs[w] = std::max(std::exp(out_probs[w]), std::numeric_limits<double>::denorm_min());
  }

  size_t em_tree_generate(const uint32_t* prefix, size_t prefix_len, size_t max_tokens, uint32_t order,
                          double temperature, int64_t eos_token, uint64_t seed,
                          bool use_cache, uint32_t* out_tokens) override {
    if (!(std::isfinite(temperature) && temperature >= 0.0)) throw std::invalid_argument("temperature must be a non-negative finite number");
    if (eos_token >= int64_t(V)) throw std::invalid_argument("eos_token exceeds vocabulary");
    auto [cs, st] = setup_prefix_query(prefix, prefix_len, max_tokens, order, use_cache);
    if (max_tokens == 0u) return 0u;
    const uint32_t cache_max_d = doc_cache::max_depth_for(order);
    const Statistics<false> full{*this, nullptr};
    std::vector<uint32_t> hist;
    if (cs) { hist.reserve(prefix_len + max_tokens); if (prefix_len) hist.assign(prefix, prefix + prefix_len); }
    std::vector<double> probs(V);
    SampleRng rng(seed);
    for (size_t gen = 0; gen < max_tokens; ++gen) {
      const size_t cur_len = prefix_len + gen;
      const bool log_space = em_tree_predict_next_probs(st, hist.data(), cur_len, order, cfg_, cs, probs.data());
      const uint32_t next_w = sample_from_probs(probs.data(), V, temperature, rng, log_space);
      out_tokens[gen] = next_w;
      if (eos_token >= 0 && int64_t(next_w) == eos_token) return gen + 1u;
      if (gen + 1u < max_tokens) {
        st.advance(full, next_w, order);
        if (cs) { hist.push_back(next_w); cs->update_only(hist.data(), uint32_t(cur_len), next_w, cache_max_d); }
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
        const auto [ma, mb] = p2_follows(pa, pb, w);
        if (ma && mb) { ++pa; ++pb; continue; }
        if (!ma && !mb) return 0;
        p2 = false;
        v = static_cast<IdxT>(leaf_base + (ma ? pa : pb) + 1);
      } else if (size_t(v) < n_states) {
        v = trans(v, w);
        if (!v) return 0;
        if (is_p2(v)) { const auto& pr = p2_of(v); p2 = true; pa = size_t(pr.p0); pb = size_t(pr.p1); }
      } else {
        if (!leaf_follows(leaf_pos_of(v), w)) return 0;
        v = static_cast<IdxT>(v + 1);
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

  size_t rewrite_flat(const Rule& rule, bool materialize, BigVec<Word>& out_flat, BigVec<Id>& out_lens) const override {
    if (!corpus_len || doc_starts.size() <= 1) {
      if (materialize) { out_flat.clear(); out_lens.assign(n_docs, 0); } return 0;
    }
    const uint8_t cmode = corpus.mode;
    const uint8_t* d8 = (cmode == 0 || cmode == 5) ? corpus.d8.data() : nullptr;
    const uint16_t* d16 = (cmode == 2) ? corpus.d16.data() : nullptr;
    auto with_doc = [&](size_t beg, size_t len, std::vector<uint32_t>& tmp, auto&& fn) {
      if (d8) return fn(d8 + beg);
      if (d16) return fn(d16 + beg);
      tmp.resize(len);
      corpus.copy_to_u32(beg, len, tmp.data());
      return fn(tmp.data());
    };
    return rule.rewrite(doc_starts.data(), n_docs, 1, threads, materialize, out_flat, out_lens, with_doc);
  }

  void recompute_base_probs() {
    p_emp.assign(V, 0.0); p1.assign(V, 0.0);
    const double denom_emp = double(total_tokens) + kUnigramEps * double(V), inv_v = 1.0 / double(V);
    for (uint32_t w = 0; w < V; ++w) {
      p_emp[w] = total_tokens ? (double(root_occ[w]) + kUnigramEps) / denom_emp : inv_v;
      p1[w] = (1.0 - kUnigramEps) * (tot_c1 > 0 ? double(root_cs[w]) / double(tot_c1) : inv_v) + kUnigramEps * inv_v;
    }
  }

  template <typename Val, typename OvVec>
  static inline uint32_t set_or_ov_store(Val val, uint64_t sent, size_t v, uint32_t fid, OvVec& ov) {
    if (uint64_t(val) < sent) return uint32_t(val);
    ov.emplace_back(ov_key(v, fid), static_cast<OvValT>(val));
    return uint32_t(sent);
  }
  template <typename Val, typename OvVec>
  static inline void set_or_ov16(uint16_t& dst, Val val, size_t v, uint32_t fid, OvVec& ov) {
    dst = uint16_t(set_or_ov_store(val, 0xFFFFu, v, fid, ov));
  }

  template <typename OvVec>
  static inline void init_flat_ends(FlatNode<IdxT>* fn, size_t S, size_t E_out, IdxT occ0, uint32_t cs0, [[maybe_unused]] OvVec& ov0) {
    FlatNode<IdxT> r0{}, r1{};
    set_flat_link(r0, LinkT(-1)); set_flat_link(r1, LinkT(-1));
    r1.edge_begin = static_cast<IdxT>(E_out);
    if constexpr (kIsWide) {
      r0.occ_flags = set_or_ov_store(uint64_t(occ0), 0x3FFFFFFFULL, 0, kOvOcc, ov0);
      set_or_ov16(r0.cstar16, cs0, 0, kOvCstar, ov0);
    } else {
      // The root count is implicit in corpus_len when it exceeds the 30-bit field.
      r0.occ_flags = (occ0 < kNarrowOccLimit) ? static_cast<uint32_t>(occ0) : 0u;
      r0.cstar16 = static_cast<uint16_t>(cs0);
    }
    fn[0] = r0; fn[S] = r1;
  }

  template <typename OvVec> [[gnu::always_inline]]
  static inline void pack_flat_node(FlatNode<IdxT>& node, size_t v, uint64_t L_v, uint32_t cs_v, IdxT occ_v, IdxT tot_v,
                                    uint32_t b1c, uint32_t b2c, bool hs, bool inl, uint64_t inl_v48,
                                    uint64_t inl_td, OvVec& ov_out) {
    set_or_ov16(node.len16, static_cast<OvValT>(L_v), v, kOvLen, ov_out);
    set_or_ov16(node.cstar16, cs_v, v, kOvCstar, ov_out);
    uint32_t occ_lo = uint32_t(occ_v);
    if constexpr (kIsWide) {
      occ_lo = set_or_ov_store(uint64_t(occ_v), 0x3FFFFFFFULL, v, kOvOcc, ov_out);
      node.tot_cs32 = set_or_ov_store(uint64_t(tot_v), 0xFFFFFFFFULL, v, kOvTotCs, ov_out);
    }
    node.occ_flags = occ_lo | ((hs && (kIsWide || !inl)) ? 0x80000000u : 0u) | (inl ? 0x40000000u : 0u);
    if constexpr (kIsWide) {
      if (inl) node.inline_td = inl_td;
      else {
        set_or_ov16(node.full.b1_16, b1c, v, kOvB1, ov_out);
        set_or_ov16(node.full.b2_16, b2c, v, kOvB2, ov_out);
        node.full._pad = 0u;
      }
    } else if (inl) {
      store_u48_ptr(node.inl.edge6, inl_v48);
      node.inl.tot_cs16 = uint16_t(tot_v);
    } else {
      node.full.tot_cs = static_cast<uint32_t>(tot_v);
      set_or_ov16(node.full.b1_16, b1c, v, kOvB1, ov_out);
      set_or_ov16(node.full.b2_16, b2c, v, kOvB2, ov_out);
    }
  }

  static void merge_ov_table(const std::vector<std::vector<std::pair<IdxT, OvValT>>>& src, OvTable<IdxT, OvValT>& dst) {
    std::vector<std::pair<IdxT, OvValT>> all;
    size_t tot = 0;
    for (const auto& vec : src) tot += vec.size();
    if (!tot) return;
    all.reserve(tot);
    for (const auto& vec : src) all.insert(all.end(), vec.begin(), vec.end());
    std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    dst.idx.resize(tot); dst.val.resize(tot);
    for (size_t i = 0; i < tot; ++i) { dst.idx.mut(i) = all[i].first; dst.val.mut(i) = all[i].second; }
  }

  bool save_model(const char* path) const override {
    const bool has_cold = !cold_nodes.empty();
    ModelHeader hdr{};
    std::memcpy(hdr.magic, kModelMagic, 8);
    hdr.version = kModelVersion; hdr.format_mode = kFormatFlatMmap; hdr.idx_bytes = uint8_t(sizeof(IdxT));
    hdr.corpus_mode = corpus.mode; hdr.sep_code = corpus.sep_code; hdr.flat_bytes = uint8_t(sizeof(FlatNode<IdxT>));
    hdr.node_layout = kIsWide ? kLayoutWide : kLayoutNarrow; hdr.edge_mode = uint8_t(edges.mode); hdr.edge_w = edge_byte_width(edges.mode);
    hdr.V = V; hdr.eps = kUnigramEps; hdr.total_tokens = total_tokens; hdr.n_docs = n_docs; hdr.n_states = n_states;
    hdr.n_pair2 = n_pair2; hdr.corpus_len = corpus_len; hdr.tot_c1 = tot_c1; hdr.schema_tag = gated::kSchemaTag;
    hdr.flags = (kIsFlat24 ? kFlagHasFlat24 : 0u) | (has_cold ? kFlagHasColdNodes : 0u);
    std::vector<Section> secs;
    secs.reserve(15);
    auto add = [&](uint32_t tag, const auto& v) { secs.push_back(as_sec(tag, v)); };
    add(kSecFlatNodes, flat_nodes);
    edges.append_sections(secs);
    if (!ov.empty()) { add(kSecOvIdx, ov.idx); add(kSecOvVal, ov.val); }
    pair2.append_section(secs);
    corpus.append_sections(secs);
    add(kSecRootTrans, root_trans); add(kSecRootCs, root_cs); add(kSecRootOcc, root_occ); add(kSecDocStarts, doc_starts);
    if (!link_hi.empty()) add(kSecLinkHi, link_hi);
    if (has_cold) { add(kSecColdNodes, cold_nodes); if constexpr (kIsWide) add(kSecColdEdgeBase, cold_edge_base); }
    add(kSecParameters, cfg_.p);
    return write_sections_parallel(path, hdr, std::move(secs), threads);
  }

  static std::unique_ptr<CompactModel<IdxT>> load_from_mmap(MMapFile&& mf, const ModelHeader& hdr, int n_threads, bool verify = false) {
    auto m = std::make_unique<CompactModel<IdxT>>();
    m->mmap_file = std::move(mf);
    m->V = hdr.V;
    m->threads = clamp_threads(n_threads);
    m->total_tokens = hdr.total_tokens;
    m->n_docs = size_t(hdr.n_docs);
    m->n_states = size_t(hdr.n_states);
    m->n_pair2 = size_t(hdr.n_pair2);
    m->leaf_base = m->n_states + m->n_pair2;
    m->corpus_len = size_t(hdr.corpus_len);
    m->tot_c1 = hdr.tot_c1;
    const char* base = m->mmap_file.addr;
    const size_t fsz = m->mmap_file.size;
    const uint64_t n_sec = hdr.n_sections;
    if (!n_sec || n_sec > kMaxSections) return nullptr;
    const size_t tab_bytes = size_t(n_sec) * sizeof(SectionEntry), tab_end = sizeof(ModelHeader) + tab_bytes + blob_pad64(tab_bytes);
    if (tab_end > fsz) return nullptr;
    const auto* secs = reinterpret_cast<const SectionEntry*>(base + sizeof(ModelHeader));
    // Index all known (unflagged) section tags in one pass while checking layout and tag validity.
    const SectionEntry* S[kSecParameters + 1] = {};
    size_t cur = tab_end;
    for (size_t i = 0; i < size_t(n_sec); ++i) {
      const auto& s = secs[i];
      if ((i && s.tag <= secs[i - 1].tag) || s.offset != cur || !s.elem_bytes || s.count > (fsz - cur) / s.elem_bytes) return nullptr;
      const size_t bytes = size_t(s.count) * size_t(s.elem_bytes), pad = blob_pad64(bytes);
      if (pad > fsz - cur - bytes) return nullptr;
      cur += bytes + pad;
      if (s.tag & 0x80000000u) continue;
      if (!(s.tag <= kSecLinkHi || s.tag == kSecColdNodes || s.tag == kSecColdEdgeBase || s.tag == kSecParameters)) return nullptr;
      S[s.tag] = &s;
    }
    if (cur != fsz) return nullptr;
    for (uint32_t t : {kSecFlatNodes, kSecEdges, kSecPair2, kSecCorpusMain, kSecRootTrans, kSecRootCs, kSecRootOcc, kSecDocStarts, kSecParameters})
      if (!S[t]) return nullptr;
    auto& params = m->cfg_.p;
    const SectionEntry& sp = *S[kSecParameters];
    if (sp.elem_bytes != sizeof(double) || sp.count != gated::kTotalNP || hdr.flat_bytes != sizeof(FlatNode<IdxT>) ||
        ((S[kSecOvIdx] != nullptr) != (S[kSecOvVal] != nullptr))) return nullptr;
    std::memcpy(params.data(), base + sp.offset, params.size() * sizeof(double));
    for (size_t j = 0; j < params.size(); ++j)
      if (const double eps = gated::coord_eps(j); !(params[j] >= eps && params[j] <= 1.0 - eps)) return nullptr;
    auto map_eq = [&](auto& vec, uint32_t tag, size_t exp) { return S[tag] && vec.map_sec(base, *S[tag]) && vec.size() == exp; };
    if (kIsWide && m->n_states > kLinkLoMask) {
      if (!map_eq(m->link_hi, kSecLinkHi, m->n_states) || m->link_hi[0]) return nullptr;
    } else if (S[kSecLinkHi]) return nullptr;
    const bool has_cold = S[kSecColdNodes] != nullptr;
    if (((hdr.flags & kFlagHasColdNodes) != 0u) != has_cold) return nullptr;
    if (!m->flat_nodes.map_sec(base, *S[kSecFlatNodes]) || m->flat_nodes.size() < 2) return nullptr;
    if (has_cold) {
      if (!m->cold_nodes.map_sec(base, *S[kSecColdNodes]) || m->cold_nodes.empty()) return nullptr;
      m->n_hot = m->flat_nodes.size() - 1;
      if (m->n_hot >= m->n_states || m->cold_nodes.size() != m->n_states - m->n_hot) return nullptr;
      if constexpr (kIsWide) {
        if (!map_eq(m->cold_edge_base, kSecColdEdgeBase, ((m->cold_nodes.size() - 1) >> kColdBlkShift) + 1)) return nullptr;
      } else if (S[kSecColdEdgeBase]) return nullptr;
    } else {
      m->n_hot = m->n_states;
      if (S[kSecColdEdgeBase] || m->flat_nodes.size() != m->n_states + 1) return nullptr;
    }
    if (!m->edges.map_section(base, *S[kSecEdges], static_cast<EdgeMode>(hdr.edge_mode))) return nullptr;
    const size_t E = m->edges.size(), E_hot = size_t(m->flat_nodes[m->n_hot].edge_begin);
    if (has_cold ? (E_hot > E) : (E_hot != E)) return nullptr;
    if constexpr (!kIsWide) { if (E > size_t(UINT32_MAX)) return nullptr; }
    else if (has_cold) for (size_t b = 0; b < m->cold_edge_base.size(); ++b) {
      const uint64_t cb = m->cold_edge_base[b];
      if (cb < E_hot || cb > E || (b && cb < m->cold_edge_base[b - 1])) return nullptr;
    }
    const auto& fn0 = m->flat_nodes[0];
    if (fn0.edge_begin != IdxT(0) || m->link_at(0, fn0) != LinkT(-1) ||
        m->link_at(0, m->flat_nodes[m->n_hot]) != LinkT(-1) || flat_is_inl(fn0) || flat_has_sep(fn0) ||
        size_t(m->flat_nodes[1].edge_begin) > E_hot) return nullptr;
    if constexpr (kIsFlat24) if (m->corpus_len >= (1ULL << 30) && fn0.occ_flags != 0u) return nullptr;
    if (S[kSecOvIdx]) {
      if (!map_eq(m->ov.idx, kSecOvIdx, S[kSecOvIdx]->count) || !map_eq(m->ov.val, kSecOvVal, S[kSecOvVal]->count)) return nullptr;
      if constexpr (kIsFlat24) if (!m->ov.empty() && m->n_hot > (1ULL << 30)) return nullptr;
      if (!m->ov.validate(m->n_hot, kOvShift, kIsWide ? kOvTotCs : kOvB2)) return nullptr;
    }
    auto wide_ov_ok = [&](size_t v, const FlatNode<IdxT>& fv, bool check_b12) -> bool {
      if constexpr (!kIsWide) { (void)v; (void)fv; (void)check_b12; return true; }
      else {
        auto req = [&](bool sent, uint32_t fid) { return sent && !m->ov_has(v, fid); };
        return !(req((fv.occ_flags & 0x3FFFFFFFu) == 0x3FFFFFFFu, kOvOcc) || req(fv.len16 == 0xFFFFu, kOvLen) ||
                 req(fv.cstar16 == 0xFFFFu, kOvCstar) || req(fv.tot_cs32 == 0xFFFFFFFFu, kOvTotCs) ||
                 (check_b12 && (req(fv.full.b1_16 == 0xFFFFu, kOvB1) || req(fv.full.b2_16 == 0xFFFFu, kOvB2))));
      }
    };
    if (!wide_ov_ok(0, fn0, false) || m->flat_len(0) != LinkT(0)) return nullptr;
    if (!m->pair2.map_section(base, *S[kSecPair2], m->n_pair2, m->corpus_len) ||
        !m->corpus.map_sections(base, S[kSecCorpusMain], S[kSecCorpusAux], m->corpus_len, hdr.corpus_mode, hdr.sep_code, m->V) ||
        !map_eq(m->root_trans, kSecRootTrans, size_t(m->V) + 1) || !map_eq(m->root_cs, kSecRootCs, size_t(m->V)) ||
        !map_eq(m->root_occ, kSecRootOcc, size_t(m->V)) || !map_eq(m->doc_starts, kSecDocStarts, m->n_docs + 1)) return nullptr;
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
    auto parallel_check = [&](size_t n, auto&& fn, size_t dyn_block = 0) -> bool {
      std::atomic<bool> ok{true};
      auto run_range = [&](size_t lo, size_t hi) {
        for (size_t i = lo; i < hi && ok.load(std::memory_order_relaxed); ++i)
          if (!fn(i)) { ok.store(false, std::memory_order_relaxed); return; }
      };
      if (dyn_block) parallel_dynamic(n, dyn_block, m->threads, run_range);
      else parallel_for(n, m->threads, [&](size_t lo, size_t hi, int) { run_range(lo, hi); });
      return ok.load(std::memory_order_relaxed);
    };
    const bool no_inline_flat24 = kIsFlat24 && (edge_byte_width(m->edges.mode) > 6u);
    auto verify_slice = [&](auto em_tag, size_t eb0, size_t eb1, bool hs) -> bool {
      constexpr EdgeMode EM = decltype(em_tag)::value;
      constexpr bool pk = (EM != EdgeMode::Raw8);
      int64_t prev = -1;
      const size_t last = eb1 - 1;
      for (size_t e = eb0; e < eb1; ++e) {
        const uint64_t raw = pk ? load_u64_unaligned(m->edges.e6.data() + size_t(edge_layout(EM).width) * e) : m->edges.e8[e];
        const uint32_t tk = pk ? tok_of_packed_raw(EM, raw) : EP::tok_of(raw);
        const uint64_t dst = pk ? dst_u64_of_packed_raw(EM, raw) : uint64_t(EP::dst_of(raw));
        const bool tok_ok = (e == last) ? (hs ? (tk == m->V) : (tk < m->V)) : (tk < m->V);
        if (__builtin_expect(dst >= max_dst || !tok_ok || int64_t(tk) <= prev, 0)) return false;
        prev = int64_t(tk);
      }
      return true;
    };
    auto link_ok = [&](size_t v, LinkT lk) { return lk >= 0 && size_t(lk) < m->n_states && m->flat_len(v) > m->flat_len(size_t(lk)); };
    auto inline_ok = [&](const auto& nd) { return !(no_inline_flat24 || m->inl_tok(nd) >= m->V || size_t(m->inl_dst(nd)) >= max_dst); };
    auto validate_nodes = [&](auto slice_ok) -> bool {
      if (m->n_hot > 1) {
        const FlatNode<IdxT>* fn = m->flat_nodes.data();
        const bool ok = parallel_check(m->n_hot - 1, [&](size_t idx) -> bool {
          const size_t v = idx + 1;
          const auto& fv = fn[v];
          const size_t eb0 = size_t(fv.edge_begin), eb1 = size_t(fn[v + 1].edge_begin);
          const bool hs = flat_has_sep(fv) != 0u, inl = flat_is_inl(fv) != 0u;
          if (eb0 > eb1 || eb1 > E_hot || !link_ok(v, m->link_at(v, fv)) || !wide_ov_ok(v, fv, !inl)) return false;
          if (inl) return !(hs || eb0 != eb1) && inline_ok(fv);
          const auto [b1, b2] = m->node_b12(v);
          return !(hs && eb1 == eb0) && uint64_t(b1) + uint64_t(b2) <= uint64_t(eb1 - eb0 - size_t(hs)) &&
                 (eb1 == eb0 || slice_ok(eb0, eb1, hs));
        }, verify ? 256u : 0u);
        if (!ok) return false;
      }
      const ColdT* cn_p = m->cold_nodes.data();
      return m->cold_nodes.empty() || parallel_check(m->cold_nodes.size(), [&](size_t ci) -> bool {
        const auto cn = cn_p[ci];
        const uint32_t occ = cold_occ(cn), cs = cold_cstar(cn);
        if (occ < 3u || cs < 1u || cs > occ || !link_ok(m->n_hot + ci, m->link_at(m->n_hot + ci, cn))) return false;
        if (cold_is_inl(cn)) return !(kIsWide && (cold_has_sep(cn) || cold_edge_cnt(cn))) && inline_ok(cn);
        const uint32_t ec = cold_edge_cnt(cn), hs = cold_has_sep(cn);
        const uint64_t eb0 = m->cold_edge_lo(ci, cn), eb1 = eb0 + uint64_t(ec);
        return eb0 >= E_hot && eb1 <= uint64_t(E) && !(hs && ec == 0u) && cold_b1(cn) + cold_b2(cn) <= ec - hs &&
               (ec == 0u || slice_ok(size_t(eb0), size_t(eb1), hs != 0u));
      });
    };
    const bool nodes_ok = verify
        ? dispatch_edge_mode(m->edges.mode, [&](auto em_tag) {
            return validate_nodes([&, em_tag](size_t eb0, size_t eb1, bool hs) { return verify_slice(em_tag, eb0, eb1, hs); });
          })
        : validate_nodes([](size_t, size_t, bool) { return true; });
    if (!nodes_ok) return nullptr;
    if (m->n_pair2) {
      auto p2_ok = [&](size_t i) { const auto pr = m->pair2.get(i); return size_t(pr.p0) < m->corpus_len && size_t(pr.p1) < m->corpus_len; };
      if (verify ? !parallel_check(m->n_pair2, p2_ok) : (!p2_ok(0) || !p2_ok(m->n_pair2 - 1))) return nullptr;
    }
    if (verify && m->corpus_len &&
        !m->corpus.with_reader([&](auto get) { return parallel_check(m->corpus_len, [&](size_t i) { return get(i) <= m->V; }); })) return nullptr;
    m->install_base();
    m->recompute_base_probs();
    return m;
  }

  void repack_hot_nodes(PackedRep<IdxT>* rep_at_pos, int n_threads) {
    if (n_states <= 2) return;
    const size_t S = n_states, E = edges.size();
    const FlatNode<IdxT>* old_fn = flat_nodes.data();
    constexpr size_t kTiers = 4, kShift = 14, kMask = (1u << kShift) - 1;
    const size_t blocks = (S - 1 + kMask) >> kShift;
    const int nt = worker_count(blocks, n_threads);
    using TierArr = std::array<size_t, kTiers>;
    std::vector<TierArr> n_off(blocks), e_off(blocks);
    BigVec<uint16_t> rank(S);
    parallel_for(blocks, nt, [&](size_t b0, size_t b1, int) {
      for (size_t b = b0; b < b1; ++b) {
        TierArr nc{}, ec{};
        const size_t end = std::min(S - 1, (b + 1) << kShift);
        for (size_t v = (b << kShift) + 1; v <= end; ++v) {
          const auto& fv = old_fn[v];
          const size_t deg = size_t(old_fn[v + 1].edge_begin - fv.edge_begin);
          const uint32_t occ = fv.occ_flags & 0x3FFFFFFFu;
          const uint8_t k = (occ >= kHotOccCut || fv.len16 <= 1u) ? 0u
                          : (cold_eligible(fv, deg) ? (occ >= kMidOccCut ? 2u : 3u) : 1u);
          rank[v] = uint16_t((size_t(k) << kShift) | nc[k]++);
          ec[k] += deg;
        }
        n_off[b] = nc; e_off[b] = ec;
      }
    });
    size_t n_acc = 1, e_acc = 0;
    int non_empty_tiers = 0;
    for (size_t k = 0; k < kTiers; ++k) {
      const size_t n0 = n_acc;
      for (size_t b = 0; b < blocks; ++b) {
        n_acc += std::exchange(n_off[b][k], n_acc);
        e_acc += std::exchange(e_off[b][k], e_acc);
      }
      non_empty_tiers += (n_acc > n0);
    }
    const size_t n_hot_new = n_off[0][2], n_cold_new = S - n_hot_new, e_hot_end = e_off[0][2];
    if (non_empty_tiers <= 1 && n_cold_new == 0) return;
    auto each_part = [&](auto&& fn) {
      parallel_for(blocks, nt, [&](size_t b0, size_t b1, int) { fn(b0 << kShift, std::min(S - 1, b1 << kShift), b0); });
    };
    auto pp_get = [&](size_t i) __attribute__((always_inline)) -> size_t {
      if (!i) return 0;
      const uint16_t r = rank[i];
      return n_off[(i - 1) >> kShift][r >> kShift] + (r & kMask);
    };
    auto pp_pf = [&](size_t i) { __builtin_prefetch(rank.data() + i, 0, 0); };
    // Remap the low-order dst field of a raw edge (packed layout or EdgePack) via the permutation.
    auto remap_raw = [&](uint64_t raw, uint64_t dmask, uint64_t vmask) -> uint64_t {
      const uint64_t d = raw & dmask;
      return d < S ? ((raw & (vmask ^ dmask)) | uint64_t(pp_get(size_t(d)))) : (raw & vmask);
    };
    // Inline edges use EdgePack for wide indices and the model's packed layout for narrow indices.
    const auto lay = edges.layout();
    const uint64_t inl_dmask = kIsWide ? EP::DST_MASK : lay.dmask, inl_vmask = kIsWide ? UINT64_MAX : lay.vmask;
    // Walk the remapped nodes of one worker part, yielding (v, tier, deg, new edge_begin, new id).
    auto scan_part = [&](size_t lo, size_t hi, size_t part, auto&& cb) {
      auto cur_n = n_off[part], cur_e = e_off[part];
      for (size_t idx = lo; idx < hi; ++idx) {
        const size_t v = idx + 1, k = rank[v] >> kShift, deg = size_t(old_fn[v + 1].edge_begin - old_fn[v].edge_begin);
        const size_t eb_new = cur_e[k], dst_v = cur_n[k]++;
        cur_e[k] += deg;
        cb(v, k, deg, eb_new, dst_v);
      }
    };
    const EdgeMode em = edges.mode;
    if (E > 0) {
      EdgeStore<IdxT> new_edges;
      new_edges.allocate(E, em);
      auto remap_edges = [&](auto pk_tag) {
        constexpr bool kPk = decltype(pk_tag)::value;
        const size_t stride = kPk ? size_t(edge_layout(em).width) : 8u;
        const uint64_t dmask = kPk ? lay.dmask : EP::DST_MASK, vmask = kPk ? lay.vmask : UINT64_MAX;
        const uint8_t* src6 = kPk ? edges.e6.data() : nullptr;
        uint8_t* dst6 = kPk ? new_edges.e6.mut_data() : nullptr;
        const uint64_t* src8 = kPk ? nullptr : edges.e8.data();
        uint64_t* dst8 = kPk ? nullptr : new_edges.e8.mut_data();
        auto load_raw = [&](size_t e) { if constexpr (kPk) return load_u64_unaligned(src6 + stride * e); else return src8[e]; };
        auto store_raw = [&](size_t p, uint64_t nv) { if constexpr (kPk) std::memcpy(dst6 + stride * p, &nv, stride); else dst8[p] = nv; };
        auto advise = [&](size_t a, size_t b) {
          if constexpr (kPk) { if (b * stride > a * stride + 4) madvise_dontneed_inner(edges.e6.storage, a * stride + 4, b * stride); }
          else madvise_dontneed_inner(edges.e8.storage, a, b);
        };
        each_part([&](size_t lo, size_t hi, size_t part) {
          auto cur_e = e_off[part];
          const size_t end_e = size_t(old_fn[hi + 1].edge_begin);
          size_t prev_e = size_t(old_fn[lo + 1].edge_begin);
          for (size_t idx = lo; idx < hi; ++idx) {
            const size_t v = idx + 1, e0 = size_t(old_fn[v].edge_begin), e1 = size_t(old_fn[v + 1].edge_begin);
            if (e0 == e1) continue;
            const size_t tier = rank[v] >> kShift;
            size_t out_p = std::exchange(cur_e[tier], cur_e[tier] + (e1 - e0));
            for (size_t e = e0; e < e1; ++e) {
              if (e + 16 < end_e) if (const uint64_t pd = load_raw(e + 16) & dmask; pd < S) pp_pf(size_t(pd));
              store_raw(out_p++, remap_raw(load_raw(e), dmask, vmask));
            }
            if (e1 >= prev_e + 524288u) { advise(prev_e, e1); prev_e = e1; }
          }
          if (end_e > prev_e) advise(prev_e, end_e);
        });
      };
      if (em != EdgeMode::Raw8) remap_edges(std::true_type{}); else remap_edges(std::false_type{});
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
      set_flat_link(nfn[n_hot_new], LinkT(-1));
      nfn[n_hot_new].edge_begin = static_cast<IdxT>(e_hot_end);
      MappedVec<ColdT> new_cn;
      MappedVec<uint64_t> new_ceb;
      if (n_cold_new > 0) {
        new_cn.resize(n_cold_new);
        if constexpr (kIsWide) {
          constexpr size_t kBlk = 1u << kColdBlkShift;
          new_ceb.resize((n_cold_new - 1) / kBlk + 1);
          uint64_t* nceb = new_ceb.mut_data();
          each_part([&](size_t lo, size_t hi, size_t part) {
            scan_part(lo, hi, part, [&](size_t, size_t k, size_t, size_t eb_new, size_t dst_v) {
              if (k >= 2u) { const size_t ci = dst_v - n_hot_new; if ((ci & (kBlk - 1u)) == 0u) nceb[ci / kBlk] = eb_new; }
            });
          });
        }
      }
      const uint64_t* nceb_c = new_ceb.data();
      each_part([&](size_t lo, size_t hi, size_t part) {
        size_t prev_v = lo + 2;
        scan_part(lo, hi, part, [&](size_t v, size_t k, size_t deg, size_t eb_new, size_t dst_v) {
          if (v + 16 <= hi) if (const LinkT plk = link_at(v + 16, old_fn[v + 16]); plk >= 0) pp_pf(size_t(plk));
          FlatNode<IdxT> node = old_fn[v];
          LinkT lk = link_at(v, node);
          if (lk >= 0) lk = static_cast<LinkT>(pp_get(size_t(lk)));
          set_flat_link(node, lk);
          if constexpr (kIsWide) if (!new_hi.empty()) new_hi.mut(dst_v) = uint8_t(uint64_t(lk + 1) >> kLinkLoBits);
          const bool inl = flat_is_inl(node) != 0u;
          const uint64_t rinl = inl ? remap_raw(inl_raw(node), inl_dmask, inl_vmask) : 0ULL;
          if (k >= 2u) {
            const size_t ci = dst_v - n_hot_new;
            const uint64_t cb_lo = (kIsWide && !inl) ? nceb_c[ci >> kColdBlkShift] : 0ULL;
            new_cn.mut(ci) = encode_cold(node, uint32_t(deg), eb_new, cb_lo, rinl);
          } else {
            node.edge_begin = static_cast<IdxT>(eb_new);
            if (inl) {
              if constexpr (kIsFlat24) store_u48_ptr(node.inl.edge6, rinl); else node.inline_td = rinl;
            }
            nfn[dst_v] = node;
          }
          if (v >= prev_v + 131072u) { madvise_dontneed_inner(flat_nodes.storage, prev_v, v); prev_v = v; }
        });
        if (hi > prev_v) madvise_dontneed_inner(flat_nodes.storage, prev_v, hi);
      });
      flat_nodes.swap(new_fn); new_fn.release();
      cold_nodes.swap(new_cn); new_cn.release();
      cold_edge_base.swap(new_ceb); new_ceb.release();
      link_hi.swap(new_hi);
      n_hot = n_hot_new;
    }
    for (size_t w = 0; w < root_trans.size(); ++w)
      if (const IdxT d = root_trans[w]; d > 0 && size_t(d) < S) root_trans.mut(w) = static_cast<IdxT>(pp_get(size_t(d)));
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
      for (size_t i = 0; i < n; ++i) { ov.idx.mut(i) = tmp[i].first; ov.val.mut(i) = tmp[i].second; }
    }
    if (rep_at_pos && rep_at_pos->n > 0) {
      const size_t rn = rep_at_pos->n;
      const int rnt = worker_count(rn, n_threads);
      if (rep_at_pos->mode == 2) {
        uint32_t* wp = rep_at_pos->w32.data();
        parallel_for(rn, rnt, [&](size_t lo, size_t hi, int) {
          for (size_t i = lo; i < hi; ++i) {
            if (i + 16 < hi) pp_pf(size_t(wp[i + 16]));
            wp[i] = uint32_t(pp_get(size_t(wp[i])));
          }
        });
        return;
      }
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
};

// ---- [5.11] Parallel Model Construction (build_model) ----
template <typename IdxT> std::unique_ptr<CompactModel<IdxT>> build_model(const Documents& docs, uint32_t vocab_size, int n_threads,
    bool* out_overflow = nullptr, bool lightweight = false) {
  using CM = CompactModel<IdxT>;
  using LinkT = typename CM::LinkT;
  constexpr bool kIsFlat24 = CM::kIsFlat24;
  auto m = std::make_unique<CM>();
  m->V = vocab_size;
  m->threads = clamp_threads(n_threads);
  const size_t N = docs.total(), n_docs = docs.size();
  m->total_tokens = N;
  m->n_docs = n_docs;
  auto fail = [&]() { if (out_overflow) *out_overflow = true; return std::unique_ptr<CM>{}; };
  const uint32_t SEP = vocab_size;
  if (N == 0) {
    m->n_states = m->n_hot = m->leaf_base = 1;
    m->root_trans.assign(size_t(SEP) + 1, 0);
    m->flat_nodes.resize(2);
    FlatNode<IdxT> z{};
    CM::set_flat_link(z, LinkT(-1));
    m->flat_nodes.mut(0) = m->flat_nodes.mut(1) = z;
    m->edges.allocate(0, select_edge_mode(SEP, 1));
    m->pair2.allocate(0, 8u);
    m->corpus.mode = CompactSeq::pick_mode(SEP);
    m->root_cs.assign(SEP, 0);
    m->root_occ.assign(SEP, 0);
    m->doc_starts.assign(n_docs + 1, 0);
    m->recompute_base_probs();
    return m;
  }

  const size_t M = N + n_docs + 1;
  const bool size_ov = N > SIZE_MAX - n_docs - 1 || (sizeof(IdxT) == 4
      ? (M > kNarrowLengthMax || n_docs + 1 >= kNarrowOccLimit) : M >= (1ULL << 40));
  if (size_ov) return fail();
  auto fill_rev = [&](auto& T, auto sep_s, auto&& map_tok) {
    using TokT = typename std::decay_t<decltype(T)>::value_type;
    T.resize(M + 16);
    TokT* tp = T.data();
    parallel_for(n_docs, m->threads, [&](size_t lo, size_t hi, int) {
      for (size_t d = lo; d < hi; ++d) {
        size_t pos = (N - docs.offsets[d + 1]) + (n_docs - 1 - d);
        tp[pos++] = sep_s;
        for (const uint32_t* p = docs[d] + docs.lens[d], *beg = docs[d]; p != beg;) tp[pos++] = map_tok(*--p);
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
  int32_t unused_byte = -1;
  auto run_sa_plain = [&](auto tok_tag) {
    using TokT = decltype(tok_tag);
    BigVec<TokT> T;
    fill_rev(T, static_cast<TokT>(SEP + 1), [](uint32_t w) { return static_cast<TokT>(w + 1); });
    parallel_sa_lcp_bwt<IdxT, TokT>(T, M, SEP + 1, m->threads, sa, b_off, rank_of_last, lcp32, lcp64, bwt, idx_sa0,
                                    0u, nullptr, unused_byte, sym_occ_lim, &sym_ov);
  };
  auto run_sa = [&]() {
    if (vocab_size <= 254u) return run_sa_plain(uint8_t(0));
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
      if (vocab_size == 256u) for (uint32_t w = 0; w < 256u && unused_byte < 0; ++w) if (!used[w]) unused_byte = int32_t(w);
      if (n_used <= 254u) {
        uint8_t enc[257]{};
        uint16_t dec[256]{};
        uint32_t nxt = 1u;
        for (uint32_t w = 0; w < vocab_size; ++w) if (used[w]) { enc[w] = uint8_t(nxt); dec[nxt++] = uint16_t(w); }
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
        for (uint32_t w = 0; w <= SEP; ++w) { b_off[w + 1] = b_off_c[cur_c]; cur_c += (enc[w] != 0u); }
        b_off[size_t(SEP) + 2] = b_off_c[cur_c];
        return;
      }
    }
    if (vocab_size < 65535) run_sa_plain(uint16_t(0)); else run_sa_plain(uint32_t(0));
  };
  run_sa();
  if (sym_ov) return fail();
  constexpr uint64_t kMaxStates = (sizeof(IdxT) == 4) ? (1ULL << 30) : (1ULL << 40);

  std::vector<ChunkRange> st_chunks;
  std::vector<size_t> chunk_base;
  std::vector<GiantBucket> giant_buckets;
  size_t max_depth = SIZE_MAX;
  auto plan_and_count = [&](const auto* lcp_lp) {
    using LcpT = std::remove_const_t<std::remove_pointer_t<decltype(lcp_lp)>>;
    plan_suffix_chunks<IdxT, LcpT>(M, b_off, lcp_lp, vocab_size, m->threads, st_chunks, giant_buckets);
    max_depth = count_suffix_states<IdxT, LcpT, kMaxStates>(lcp_lp, st_chunks, giant_buckets, m->threads, chunk_base);
  };
  if (!lcp32.empty()) plan_and_count(lcp32.data()); else plan_and_count(lcp64.data());
  if (max_depth == SIZE_MAX) return fail();
  const size_t S_rep = chunk_base.back();
  const size_t rep_bytes = PackedRep<IdxT>::est_bytes(M, S_rep);
  auto* rep_at_pos = !lightweight && M <= UINT32_MAX && rep_bytes <= (2048ULL << 20) ? &m->positions.nodes : nullptr;
  m->transient_rep = rep_at_pos && rep_bytes > (256ULL << 20);

  auto finish_tree_typed = [&](auto& lcp_lp, auto cstar_tag) -> bool {
    using StateT = typename std::decay_t<decltype(lcp_lp)>::value_type;
    BigVec<StateT> st_link;
    CompactArr<uint16_t, StateT, IdxT> st_len, st_occ;
    CompactArr<decltype(cstar_tag), StateT, uint32_t> st_cstar;
    if (!fill_suffix_tree<IdxT, StateT, uint16_t, uint16_t, decltype(cstar_tag)>(
        sa, lcp_lp, st_chunks, chunk_base, giant_buckets, m->threads, st_link, st_len, st_occ, st_cstar,
        rep_at_pos ? &m->positions.pairs : nullptr)) return false;
    m->n_states = S_rep;
    BigVec<EdgeHeadT<IdxT>> st_ehd;
    std::vector<size_t> giant_e_off, chunk_e_off, chunk_inl_off;
    EdgeStore<IdxT> inl_edges;
    if (!build_weiner_links<IdxT, StateT, uint16_t, uint16_t>(sa, b_off, rank_of_last, bwt, idx_sa0, st_chunks, chunk_base, giant_buckets, st_link, st_len, st_occ, lcp_lp, vocab_size, max_depth, m->threads,
        st_ehd, m->edges, m->pair2, m->root_trans.storage, giant_e_off, chunk_e_off, chunk_inl_off, inl_edges, rep_at_pos)) return false;
    m->root_trans.sync();
    m->n_pair2 = m->pair2.size();
    const size_t leaf_base = (m->leaf_base = S_rep + m->n_pair2);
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
    DocsCorpusView<IdxT> cv;
    if (m->n_pair2) cv.init(docs.tokens, m->doc_starts.data(), n_docs, M, SEP);
    m->root_cs.assign(vocab_size, 0);
    m->root_occ.assign(vocab_size, 0);
    auto edge_cs = [&](size_t dst, uint64_t L_v) -> uint64_t {
      if (dst < S_rep) return st_len.get(dst) == L_v + 1 ? st_cstar.get(dst) : 1ULL;
      if (dst >= leaf_base) return (dst - leaf_base <= L_v) ? 0ULL : 1ULL;
      const auto pr = m->pair2.get(dst - S_rep);
      const size_t p0 = size_t(pr.p0), p1 = size_t(pr.p1);
      return (p0 <= size_t(L_v) || p1 <= size_t(L_v) || cv.at(p0 - size_t(L_v) - 1) == cv.at(p1 - size_t(L_v) - 1)) ? 1ULL : 2ULL;
    };
    uint64_t tot_c1 = 0;
    for (uint32_t w = 0; w < vocab_size; ++w) if (const IdxT vw = m->root_trans[w]) {
      const IdxT ro = size_t(vw) < S_rep ? static_cast<IdxT>(st_occ.get(vw)) : (size_t(vw) < leaf_base ? IdxT(2) : IdxT(1));
      const uint32_t cs = size_t(vw) < leaf_base ? uint32_t(edge_cs(size_t(vw), 0ULL)) : 1u;
      m->root_occ.mut(w) = ro; m->root_cs.mut(w) = cs;
      tot_c1 += cs;
    }
    m->tot_c1 = tot_c1;
    m->recompute_base_probs();
    constexpr uint64_t kInlFlag = kInlineBit<IdxT>, kInlMask = kInlFlag - 1;
    m->n_hot = S_rep;
    m->flat_nodes.resize(S_rep + 1);
    if (S_rep > CM::kLinkLoMask) { m->link_hi.resize(S_rep); m->link_hi.mut(0) = 0; }
    FlatNode<IdxT>* fn = m->flat_nodes.mut_data();
    const size_t n_chunks_ft = st_chunks.size();
    const int fnt = worker_count(std::max<size_t>(1, n_chunks_ft), m->threads);
    using OvVec = std::vector<std::pair<IdxT, typename CM::OvValT>>;
    std::vector<OvVec> t_ov(static_cast<size_t>(fnt));
    CM::init_flat_ends(fn, S_rep, m->edges.size(), static_cast<IdxT>(st_occ.get(0)), uint32_t(st_cstar.get(0)), t_ov[0]);
    std::atomic<bool> pack_ov{false};
    if (S_rep > 1) {
      const EdgeMode em = m->edges.mode;
      const EdgeHeadT<IdxT>* oehd = st_ehd.data();
      const uint8_t* i6p = inl_edges.e6.data();
      const uint64_t* i8p = inl_edges.e8.data();
      auto fill_one = [&](size_t v, size_t os, size_t oe, bool is_inl, size_t inl_idx, size_t tid) __attribute__((always_inline)) {
        const uint64_t L_v = st_len.get(v);
        const IdxT occ_v = static_cast<IdxT>(st_occ.get(v));
        if constexpr (kIsFlat24) {
          if (occ_v >= kNarrowOccLimit || L_v > kNarrowLengthMax) { pack_ov.store(true, std::memory_order_relaxed); return; }
        }
        FlatNode<IdxT> node{};
        node.edge_begin = static_cast<IdxT>(os);
        CM::set_flat_link(node, LinkT(st_link[v]));
        if constexpr (!kIsFlat24) if (!m->link_hi.empty()) m->link_hi.mut(v) = uint8_t((uint64_t(st_link[v]) + 1ULL) >> CM::kLinkLoBits);
        uint64_t tot = 0, v48 = 0, itd = 0;
        uint32_t b1c = 0, b2c = 0;
        bool has_sep = false;
        if (is_inl) {
          IdxT dst;
          if (em != EdgeMode::Raw8) {
            v48 = load_packed_edge(em, i6p, inl_idx);
            dst = dst_of_packed_raw<IdxT>(em, v48);
            if constexpr (!kIsFlat24) itd = EdgePack<IdxT>::pack(tok_of_packed_raw(em, v48), dst);
          } else { itd = i8p[inl_idx]; dst = EdgePack<IdxT>::dst_of(itd); }
          tot = edge_cs(size_t(dst), L_v);
        } else {
          for (size_t e = os; e < oe; ++e) {
            if (m->edges.tok_at(e) == SEP) { has_sep = true; continue; }
            const uint64_t cs = edge_cs(size_t(m->edges.dst_at(e)), L_v);
            tot += cs; b1c += (cs == 2); b2c += (cs >= 3);
          }
        }
        CM::pack_flat_node(node, v, L_v, uint32_t(st_cstar.get(v)), occ_v, static_cast<IdxT>(tot), b1c, b2c, has_sep, is_inl, v48, itd, t_ov[tid]);
        fn[v] = node;
      };
      for (size_t g = 0; g < giant_buckets.size(); ++g) {
        const size_t gid = giant_buckets[g].node_id;
        fill_one(gid, giant_e_off[g], pos_get(oehd[gid]), false, 0, 0);
      }
      std::atomic<size_t> nxt_fc{0};
      parallel_for(size_t(fnt), fnt, [&](size_t, size_t, int tid) {
        for (size_t c; (c = nxt_fc.fetch_add(1, std::memory_order_relaxed)) < n_chunks_ft;) {
          const size_t v_lo = chunk_base[c], v_hi = chunk_base[c + 1];
          size_t ec = chunk_e_off[c];
          for (size_t a = v_lo; a < v_hi; ) {
            const size_t b = std::min(v_hi, a + 131072u);
            for (size_t v = a; v < b; ++v) {
              const uint64_t raw = pos_get(oehd[v]);
              if (raw & kInlFlag) fill_one(v, ec, ec, true, size_t(raw & kInlMask), size_t(tid));
              else { const size_t oe = size_t(raw); fill_one(v, ec, oe, false, 0, size_t(tid)); ec = oe; }
            }
            madvise_dontneed_inner(st_occ.lo, a, b);
            madvise_dontneed_inner(st_link, a, b);
            madvise_dontneed_inner(st_ehd, a, b);
            a = b;
          }
          const size_t ilo = chunk_inl_off[c], ihi = chunk_inl_off[c + 1];
          if (em != EdgeMode::Raw8) {
            const size_t ew = edge_byte_width(em);
            if (ihi * ew > ilo * ew + 4) madvise_dontneed_inner(inl_edges.e6.storage, ilo * ew + 4, ihi * ew);
          } else madvise_dontneed_inner(inl_edges.e8.storage, ilo, ihi);
        }
      });
      if (pack_ov.load(std::memory_order_relaxed)) return false;
    }
    CM::merge_ov_table(t_ov, m->ov);
    return true;
  };

  auto run_finish = [&](auto cstar_tag) -> bool {
    if constexpr (sizeof(IdxT) == 4) return finish_tree_typed(lcp32, cstar_tag);
    if (!lcp32.empty() && S_rep < size_t(UINT32_MAX)) return finish_tree_typed(lcp32, cstar_tag);
    if (lcp64.empty()) {
      lcp64.resize(M);
      parallel_for(M, m->threads, [&](size_t lo, size_t hi, int) {
        for (size_t i = lo; i < hi; ++i) lcp64[i] = lcp32[i];
      });
      BigVec<uint32_t>().swap(lcp32);
    }
    return finish_tree_typed(lcp64, cstar_tag);
  };
  const bool tree_ok = (vocab_size <= 512u) ? run_finish(uint8_t(0)) : run_finish(uint16_t(0));
  if (!tree_ok) return fail();
  if (!lightweight) {
    ag_trim_heap();
    m->repack_hot_nodes(rep_at_pos, m->threads);
    ag_trim_heap();
  }
  m->corpus.fill_docs(docs, M, SEP, m->threads, unused_byte);
  if (!lightweight) ag_trim_heap();
  return m;
}

static inline bool force_64bit_env() {
  const char* s = std::getenv("ANY_GRAM_FORCE_64");
  return s && s[0] != '\0' && std::strcmp(s, "0") != 0;
}

// ============================================================================
// [6] Perturbation Foundations & PerturbTurboEngine (Streaming, General p->q, 4 Emit -> 3 Settle)
// ============================================================================

// ---- [6.1] Perturbation Primitives (Log2Lut128, Row, Empirical, RowGradF, EdgeSlot12, Caches) ----
template <typename To, typename From> [[gnu::always_inline]] inline To bits_of(const From& x) {
  static_assert(sizeof(To) == sizeof(From));
  To r;
  std::memcpy(&r, &x, sizeof(To));
  return r;
}

inline uint16_t pack_bf16(float x) {
  uint32_t u = bits_of<uint32_t>(x);
  if ((u & 0x7FFFFFFFu) == 0u) return 0u;
  if ((u & 0x7F800000u) == 0x7F800000u) return uint16_t((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// A nonnegative sensitivity can reuse the sign bit for a logarithmic tail.
inline uint16_t pack_alpha(double x) {
  if (x <= 0x1.fep127) return pack_bf16(float(x));
  if (!(x <= 1.0 / kProbFloor)) return 0x7f80u;
  return uint16_t(0x8000u | uint32_t(std::log2(x) * 32.0 + 0.5));
}

inline double unpack_alpha(uint16_t h) {
  return (h & 0x8000u) ? std::exp2((h & 0x7fffu) / 32.0) : bits_of<float>(uint32_t(h) << 16);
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
  const uint64_t u = bits_of<uint64_t>(x);
  const int64_t e = int64_t((u >> 52) & 0x7FFu) - 1023;
  const uint64_t mant = u & 0x000FFFFFFFFFFFFFULL;
  const uint32_t idx = uint32_t((mant + (1ULL << 44)) >> 45);
  const double m = bits_of<double>((uint64_t(1023) << 52) | mant);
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
  // Symmetric in the two channels: channel a takes the cross-capped share and b the raw correlation share.
  const bool swap_ab = R1_1 * R1_1 * R2_2 > R1_2 * R1_2 * R2_1;
  const double ra = swap_ab ? R1_2 : R1_1, rb = swap_ab ? R1_1 : R1_2, g2 = swap_ab ? R2_2 : R2_1;
  const double ca = std::min(1.0, std::max(R12 / rb, g2 / ra)), cb = std::min(1.0, R12 / ra);
  const double r1_c = swap_ab ? cb : ca, r2_c = swap_ab ? ca : cb;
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
// Continuation-bucket deltas (count-1, count-2, count-3+). The wide form is used for computation;
// the narrow form stores memoized values with the same semantics at half the width.
template <typename IntT> struct BridgeDeltaT {
  IntT m1 = 0, m2 = 0, m3 = 0;
  BridgeDeltaT() = default;
  BridgeDeltaT(IntT a, IntT b, IntT c) : m1(a), m2(b), m3(c) {}
  template <typename Other> BridgeDeltaT(const BridgeDeltaT<Other>& o)
      : m1(IntT(o.m1)), m2(IntT(o.m2)), m3(IntT(o.m3)) {}
  inline bool shared() const { return (m1 | m2 | m3) != 0; }
  void overlap(uint64_t a, uint64_t b, int sign) {
    if (a && b) { add(a, -sign); add(b, -sign); add(a + b, sign); }
  }
  inline void add(uint64_t x, int32_t sgn) {
    if (x == 1) m1 += sgn;
    else if (x == 2) m2 += sgn;
    else if (x >= 3) m3 += sgn;
  }
};
using BridgeDelta = BridgeDeltaT<int64_t>;

struct Prediction { double p = 0.0, backoff = 1.0, b_ref = 1.0; };
struct Row {
  uint32_t total = 0, b[3] = {0, 0, 0};
  // Bucket index of a positive continuation count (1, 2, 3+).
  static inline uint32_t bucket(uint32_t c) { return c < 3u ? c - 1u : 2u; }
  inline uint32_t degree() const { return b[0] + b[1] + b[2]; }
  inline double b_ref() const { return total ? gated::base_bfac(b[0], b[1], b[2], fast_inv_count(total)) : 1.0; }
  inline void add(uint32_t c) { if (c) { total += c; ++b[bucket(c)]; } }
  inline void remove(uint32_t c) {
    if (!c) return;
    total = total > c ? total - c : 0u;
    if (uint32_t& bk = b[bucket(c)]; bk) --bk;
  }

  [[gnu::always_inline]] inline void merge_replace(uint32_t rem1, uint32_t rem2, uint32_t add_v) {
    remove(rem1);
    remove(rem2);
    add(add_v);
    if (total < add_v) total = add_v;
  }

  [[gnu::always_inline]] inline void apply_bridge(uint32_t wdeg, const BridgeDelta& bd) {
    auto clamp = [](int64_t x) { return uint32_t(std::max<int64_t>(0, x)); };
    total += wdeg;
    b[0] = clamp(int64_t(b[0]) + int64_t(wdeg) - 2 * bd.m1 - bd.m2 - bd.m3);
    b[1] = clamp(int64_t(b[1]) + bd.m1 - bd.m2);
    b[2] = clamp(int64_t(b[2]) + bd.m2);
  }

  inline double returned(const D3& d) const { return d[0] * b[0] + d[1] * b[1] + d[2] * b[2]; }
  inline Affine layer(uint32_t c, const D3& d) const {
    return total ? eval_cont_layer(d, c, b[0], b[1], b[2], fast_inv_count(total)) : Affine{};
  }

  [[gnu::always_inline]] inline Affine scored(uint32_t c, const Discounts& disc, uint32_t order, double* out_bref = nullptr) const {
    if (out_bref) *out_bref = b_ref();
    return total ? layer(c, disc.at(order, Discounts::rbin(total))) : Affine{};
  }

  inline void append_to(Affine& ch, uint32_t c, const D3& d) const {
    if (!total) return;
    const Affine l = layer(c, d);
    ch.append(l.direct, l.keep);
  }
};

struct BaseWordGradD {
  double R1 = 0.0, R2 = 0.0;
  void add(double rho) { R1 += rho; R2 += rho * rho; }
  void merge(BaseWordGradD other) { R1 += other.R1; R2 += other.R2; }
  void add_uncovered(BaseWordGradD total, BaseWordGradD covered, double weight) {
    R1 += weight * std::max(0.0, total.R1 - covered.R1);
    R2 += weight * std::max(0.0, total.R2 - covered.R2);
  }
};

struct DocGain {
  BaseWordGradD covered_den;
  double gain = 0.0;
  uint32_t hits = 0;
  bool doc0_hit = false;
};

static_assert(Rule::kMaxFastLength - 1u <= UINT8_MAX);
struct SplitPiece {
  uint16_t total = 1;
  uint8_t prev = 0;
  int8_t dc0 = 1;  // Internal pair birth, or the ww/wa correction at offset zero.
  bool repeated_pair = false;  // Prefix replay sees only earlier pairs, not the full corpus.

  uint64_t added(uint32_t hits) const { return uint64_t(total) * hits + prev; }

  static void index(const uint32_t* seq, size_t n, SplitPiece* out) {
    for (size_t j = 1; j < n; ++j) {
      for (size_t k = 0; k < j; ++k) if (seq[k] == seq[j]) {
        ++out[k].total;
        ++out[j].total;
        ++out[j].prev;
        if (k && seq[k - 1] == seq[j - 1]) {
          out[j].repeated_pair = true;
          out[j].dc0 = 0;
        }
      }
    }
  }
};

struct ContinuationPrior {
  BaseWordGradD mixed{};
  uint64_t pure = 0;

  inline void add(double rho) {
    if (rho >= 1.0 - 1e-12) ++pure;
    else mixed.add(rho);
  }
  inline void merge(const ContinuationPrior& o) {
    pure += o.pure;
    mixed.merge(o.mixed);
  }
  inline double loss_outside(const ContinuationPrior& local, uint32_t V, uint32_t V_eff) const {
    const double u = double(V) / double(V_eff) - 1.0;
    const double r1 = std::max(0.0, mixed.R1 - local.mixed.R1);
    const double r2 = std::max(0.0, mixed.R2 - local.mixed.R2);
    return double(pure - local.pure) * std::log2(double(V_eff) / double(V)) + hessian_log_loss(u * r1, u * u * r2);
  }
};

struct Empirical {
  static double ln_diff(double a, double b, double delta) noexcept {
    if (!delta) return 0.0;
    const double ad = std::abs(delta);
    if (ad > 0.5 * a) return std::log(b) - std::log(a);
    const double x = delta / a;
    if (ad > 1e-3 * a) return std::log1p(x);
    return x * (1.0 + x * (-0.5 + x * (1.0 / 3.0 + x * (-0.25 + x * (0.2 + x * (-1.0 / 6.0))))));
  }

  struct HistEntry { uint32_t val, freq; };

  // Holding out the only nonempty document leaves a uniform distribution.
  static double uniform_gain(const ModelBase& m, const Rule& r, uint64_t occurrences) {
    const long double hits = m.nonoverlapping_count(r, occurrences);
    const int64_t extra = int64_t(r.to.len) - int64_t(r.from.len);
    const long double n = m.total_tokens;
    return double(n * std::log2(static_cast<long double>(m.V)) - (n + extra * hits) * std::log2(static_cast<long double>(r.new_vocab)));
  }

  static std::vector<HistEntry> length_histogram(const ModelBase& m) {
    std::vector<uint32_t> lengths;
    lengths.reserve(m.n_docs);
    for (size_t d = 0; d < m.n_docs; ++d)
      if (const size_t len = m.doc_start(d + 1) - m.doc_start(d) - 1u) lengths.push_back(uint32_t(len));
    std::sort(lengths.begin(), lengths.end());
    std::vector<HistEntry> hist;
    for (auto it = lengths.begin(); it != lengths.end(); ) {
      const auto eq = std::equal_range(it, lengths.end(), *it);
      hist.push_back({*it, uint32_t(eq.second - it)});
      it = eq.second;
    }
    return hist;
  }

  template <typename Key, typename Eval>
  static std::vector<double> denominator_terms(size_t n, int nt, uint32_t V, Key key, Eval eval) {
    using Shift = std::pair<int64_t, uint32_t>;
    std::vector<std::pair<Shift, size_t>> order;
    order.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      const Shift shift = key(i);
      if (shift.first || shift.second != V) order.emplace_back(shift, i);
    }
    std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<double> terms(n);
    steal_chunks(order.size(), 32, nt, [&](size_t i, int) {
      const auto& shift = order[i].first;
      if (i && order[i - 1].first == shift) return;
      const double value = eval(shift.first, shift.second);
      for (size_t j = i; j < order.size() && order[j].first == shift; ++j) terms[order[j].second] = value;
    });
    return terms;
  }
};

struct BaseZeroAcc {
  static constexpr uint64_t kNoPos = ~uint64_t(0);
  uint32_t doc = kNone32, cnt = 0, lo_cnt = 0;
  uint64_t pos = kNoPos;
  double alpha_sum = 0.0, lo_alpha_sum = 0.0;
  double loss(double delta) const {
    if (delta <= 0.0) return 0.0;
    double s = 0.0;
    if (cnt) s -= double(cnt) * fast_log2_pos(1.0 + (alpha_sum / double(cnt)) * delta);
    if (lo_cnt) s -= double(lo_cnt) * fast_log2_pos(1.0 + (lo_alpha_sum / double(lo_cnt)) * delta);
    return s;
  }
  template <bool SplitLo> void add(double alpha, uint64_t p = kNoPos) {
    pos = (cnt + lo_cnt == 0u) ? p : kNoPos;
    if (SplitLo && alpha < 1.0) { ++lo_cnt; lo_alpha_sum += alpha; }
    else { ++cnt; alpha_sum += alpha; }
  }
  void remove(const BaseZeroAcc& local) {
    cnt -= local.cnt;
    lo_cnt -= local.lo_cnt;
    if (local.cnt || local.lo_cnt) pos = kNoPos;
    alpha_sum = std::max(0.0, alpha_sum - local.alpha_sum);
    lo_alpha_sum = std::max(0.0, lo_alpha_sum - local.lo_alpha_sum);
  }
  void merge(const BaseZeroAcc& o) {
    if (o.cnt || o.lo_cnt) pos = (cnt + lo_cnt == 0u) ? o.pos : kNoPos;
    cnt += o.cnt;
    lo_cnt += o.lo_cnt;
    alpha_sum += o.alpha_sum;
    lo_alpha_sum += o.lo_alpha_sum;
  }
  template <bool SplitLo>
  static inline void record(std::vector<BaseZeroAcc>& vec, std::vector<TTASLock>& locks, uint32_t w, uint32_t d, uint64_t p, double alpha) {
    auto& lk = locks[w & 2047u];
    lk.lock();
    auto& bz = vec[w];
    bz.doc = (bz.doc == kNone32 || bz.doc == d) ? d : kShared32;
    bz.add<SplitLo>(alpha, p);
    lk.unlock();
  }
};

template <typename T> struct RowGradBase {
  T R1_a = 0, R1_g = 0, R2_a = 0, R2_g = 0, R11_ag = 0, G1_T = 0, G1_g = 0;
  inline void add(const RowGradBase& o) {
    R1_a += o.R1_a; R1_g += o.R1_g; R2_a += o.R2_a; R2_g += o.R2_g;
    R11_ag += o.R11_ag; G1_T += o.G1_T; G1_g += o.G1_g;
  }
};

struct RowGradF : RowGradBase<float> {
  // Gradients are finite; this NaN bit pattern redirects hot slots to a double table.
  static constexpr uint32_t kHiTag = 0x7FC00001u;
  inline bool is_hi() const { return bits_of<uint32_t>(R1_a) == kHiTag; }
  inline uint32_t hi_idx() const { return bits_of<uint32_t>(R1_g); }
  inline void set_hi(uint32_t idx) {
    R1_a = bits_of<float>(kHiTag);
    R1_g = bits_of<float>(idx);
  }
};
static_assert(sizeof(RowGradF) == 28);

struct RowGradD : RowGradBase<double> {
  inline RowGradF to_lo() const {
    return {{float(R1_a >= 0.0 ? R1_a : 0.0), float(R1_g), float(R2_a), float(R2_g), float(R11_ag), float(G1_T), float(G1_g)}};
  }
  static inline RowGradD from_lo(const RowGradF& f) {
    return {{double(f.R1_a), double(f.R1_g), double(f.R2_a), double(f.R2_g), double(f.R11_ag), double(f.G1_T), double(f.G1_g)}};
  }
};

template <typename F> struct EdgeSlot {
  using U = std::conditional_t<sizeof(F) == 4, uint32_t, uint64_t>;
  using Low = EdgeSlot<float>;
  static_assert(sizeof(U) == sizeof(F));
  // Shared entries have nonnegative mass. Zero entries use its sign bit and store (count, document) as integers.
  U raw_a = 0;
  F val_b = 0;
  U raw_r2 = 0;
  static constexpr U kZeroBit = U(1) << (8u * sizeof(U) - 1u);
  static constexpr uint32_t kCntMask = 0x7FFFFFFFu, kHiTag = 0x7FC00001u;
  inline bool is_hi() const { return raw_a == kHiTag; }
  inline uint32_t hi_idx() const { return uint32_t(raw_r2); }
  inline void set_hi(uint32_t idx) { *this = {kHiTag, F(0), idx}; }
  inline bool empty() const { return raw_a == 0 && val_b == 0; }
  inline bool is_zero() const { return (raw_a & kZeroBit) != 0; }
  static inline F unpack(U bits) { return bits_of<F>(bits); }
  static inline U pack(F f) { return bits_of<U>(f); }
  inline F shared_val(U bits) const { return is_zero() ? F(0) : unpack(bits); }
  inline F r1_a() const { return shared_val(raw_a); }
  inline F r2_a() const { return shared_val(raw_r2); }
  inline F r1_alpha() const { return is_zero() ? F(0) : val_b; }
  inline uint32_t zero_cnt() const { return is_zero() ? uint32_t(raw_a & kCntMask) : 0u; }
  inline uint32_t zero_doc() const { return is_zero() ? uint32_t(raw_r2) : kShared32; }
  inline F zero_alpha_sum() const { return is_zero() ? val_b : F(0); }
  static inline EdgeSlot make_shared(F ra, F r2a, F ralpha) { return {pack(ra >= 0 ? ra : F(0)) & ~kZeroBit, ralpha, pack(r2a)}; }
  static inline EdgeSlot make_zero(uint32_t doc, uint32_t cnt, F alpha) { return {kZeroBit | std::min(cnt, kCntMask), alpha, doc}; }
  inline void add(const EdgeSlot& o) {
    if (o.empty()) return;
    if (empty() || (is_zero() && !o.is_zero())) { *this = o; return; }
    if (is_zero() != o.is_zero()) return;  // zero metadata never alters an existing shared mass
    if (!is_zero()) {
      raw_a = pack(unpack(raw_a) + unpack(o.raw_a)) & ~kZeroBit;
      raw_r2 = pack(unpack(raw_r2) + unpack(o.raw_r2));
    } else {
      raw_a = kZeroBit | std::min(kCntMask, zero_cnt() + o.zero_cnt());
      if (raw_r2 != o.raw_r2) raw_r2 = kShared32;
    }
    val_b += o.val_b;
  }
  inline Low to_lo() const {
    if (empty()) return {};
    auto narrow = [](F f) { return float(std::min(F(std::numeric_limits<float>::max()), f)); };
    return is_zero() ? Low::make_zero(zero_doc(), zero_cnt(), narrow(val_b))
                     : Low::make_shared(narrow(r1_a()), narrow(r2_a()), narrow(val_b));
  }
  static inline EdgeSlot from_lo(const Low& s) {
    if (s.empty()) return {};
    return s.is_zero() ? make_zero(s.zero_doc(), s.zero_cnt(), s.zero_alpha_sum())
                       : make_shared(s.r1_a(), s.r2_a(), s.r1_alpha());
  }
};
using EdgeSlot12 = EdgeSlot<float>;
using EdgeSlotD = EdgeSlot<double>;
static_assert(sizeof(EdgeSlot12) == 12 && sizeof(EdgeSlotD) == 24);

// Group updates even on one thread: a long run of float additions can lose small contributions.
template <typename LoT, typename ValT, typename KeyT, unsigned Bits> struct FastWriteCache {
  static constexpr KeyT kEmpty = std::numeric_limits<KeyT>::max();
  static constexpr size_t Slots = 1u << Bits, Batch = 256u;
  struct alignas(std::is_same_v<ValT, RowGradD> ? 64 : 32) Entry {
    KeyT key = kEmpty;
    ValT val;
  };
  LoT* lo;
  ValT* hi;
  std::vector<TTASLock>& locks;
  const RankBits* raw = nullptr;
  std::vector<Entry> tab = std::vector<Entry>(Slots);
  Entry ev_buf[Batch];
  uint32_t ev_cnt = 0;

  template <bool Sync> void write() {
    auto* lp = locks.data();
    const size_t mask = locks.size() - 1;
    for_prefetched<12>(ev_cnt,
      [&](uint32_t i) __attribute__((always_inline)) {
        const size_t k = ev_buf[i].key;
        __builtin_prefetch(lo ? static_cast<const void*>(lo + k) : static_cast<const void*>(hi + k), 1, 0);
        if constexpr (Sync) __builtin_prefetch(lp + (k & mask), 1, 0);
      },
      [&](uint32_t i) __attribute__((always_inline)) {
        const auto& e = ev_buf[i];
        if constexpr (Sync) lp[e.key & mask].lock();
        if (!lo) hi[e.key].add(e.val);
        else if (__builtin_expect(lo[e.key].is_hi(), 0)) hi[lo[e.key].hi_idx()].add(e.val);
        else lo[e.key].add(e.val.to_lo());
        if constexpr (Sync) lp[e.key & mask].unlock();
      });
  }

  void drain() {
    if (raw) for_prefetched<12>(ev_cnt,
      [&](uint32_t i) __attribute__((always_inline)) { raw->prefetch(ev_buf[i].key); },
      [&](uint32_t i) __attribute__((always_inline)) { ev_buf[i].key = KeyT(raw->rank(ev_buf[i].key)); });
    locks.empty() ? write<false>() : write<true>();
    ev_cnt = 0;
  }

  // Hash the original key width: collisions set the order of partial sums.
  template <typename K> inline Entry& slot(K key) { return tab[flat_hash32(key) >> (32u - Bits)]; }

  template <typename K> inline void add(K key, const ValT& v) {
    Entry& e = slot(key);
    if (e.key == key) { e.val.add(v); return; }
    if (e.key != kEmpty) push(e);
    e = {key, v};
  }

  inline void push(const Entry& e) {
    ev_buf[ev_cnt++] = e;
    if (ev_cnt == Batch) drain();
  }

  void finish() {
    for (const auto& e : tab) if (e.key != kEmpty) push(e);
    if (ev_cnt) drain();
  }
};

// ---- [6.2] Shared Perturbation State ----
struct EditBudget {
  static constexpr uint32_t kCacheHorizon = 8;
  static constexpr uint64_t kLocal = 1u << 13, kBlock = 1u << 25;

  static uint64_t stride(const Rule& r, size_t max_len, uint32_t top) {
    const uint64_t radius = std::max<size_t>(kCacheHorizon, std::min<size_t>(top, max_len));
    return r.from.len + r.to.len + 4 * radius + 2;
  }

  static uint64_t cost(const ModelBase& m, const Rule& r, uint64_t hits, uint32_t top) {
    const auto width = stride(r, m.max_doc_len, top);
    // Adjacent edits share context windows. Bound both sides by their combined corpus length.
    const uint64_t cells = std::min(hits * std::min(width, kBlock + 1), 4 * m.total_tokens + hits * (r.to.len + 2));
    const auto depth = std::min<uint64_t>(top, r.max_length(m.max_doc_len, hits));
    if (depth < top && hits > kLocal / width) return 3 * hits;
    if (cells > kBlock || (depth > Rule::kMaxFastLength && cells > (1u << 29) / depth)) return UINT64_MAX;
    return cells + 4 * std::min(cells, kLocal);
  }
};

template <typename IdxT> struct PerturbTurboBase {
  using CM = CompactModel<IdxT>;
  using LinkT = std::make_signed_t<IdxT>;
  using Cursor = typename CM::Cursor;
  using Hit = typename CM::Hit;
  using FoldTotals = typename CM::FoldTotals;
  using ExclNode = typename CM::ExclNode;
  using ExclTable = typename CM::ExclTable;

  static constexpr uint32_t kDeleteHorizon = 6, kCacheHorizon = EditBudget::kCacheHorizon;
  static constexpr size_t kBlockShift = 8;
  static constexpr size_t kLocks = 8192;
  static constexpr uint32_t kMaxB = 32;
  static constexpr uint32_t kMaxRightDepth = 16;

  static inline double bref_unif(uint32_t lo, uint32_t hi) {
    return gated::pow2_neg(hi - lo + 1u);
  }

  inline void append_unif_interval(Affine& chain, uint32_t deg, bool hit, uint32_t lo, uint32_t hi) const {
    if (deg && lo <= hi) chain.append_interval(m.discounts.product(lo, hi, Discounts::rbin(deg)), deg, hit);
  }

  [[gnu::always_inline]] inline void append_unif_interval(Affine& chain, double* b_ref, uint32_t deg, bool hit, uint32_t lo, uint32_t hi) const {
    if (deg && lo <= hi) {
      append_unif_interval(chain, deg, hit, lo, hi);
      if (b_ref) *b_ref *= bref_unif(lo, hi);
    }
  }

  [[gnu::always_inline]] inline void append_unif_interval(Affine& chain, double& b_ref, uint32_t deg, bool hit, uint32_t lo, uint32_t hi) const {
    append_unif_interval(chain, &b_ref, deg, hit, lo, hi);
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
  const uint32_t top;

  PerturbTurboBase(const CM& model, uint32_t order)
      : m(model), em_cfg_(model.cfg_), n_states(model.n_states), n_hot(model.n_hot), E_out(model.edges.size()),
        edge_stride(edge_byte_width(model.edges.mode)), e6_ptr(model.edges.mode != EdgeMode::Raw8 ? model.edges.e6.data() : nullptr),
        e8_ptr(model.edges.mode == EdgeMode::Raw8 ? model.edges.e8.data() : nullptr),
        fn_ptr(model.flat_nodes.data()), cn_ptr(model.cold_nodes.data()), top(doc_cache::max_depth_for(order)) {
    uint64_t av = 0;
    for (uint32_t w = 0; w < m.V; ++w) av += (m.root_trans[w] != 0);
    active_vocab_cnt = av;
  }

  // ---- [6.3] StateRef, Batched Prefetch Edge Search & FastStats ----
  struct StateRef {
    enum Kind : uint8_t { Empty = 0, Node3 = 1, Leaf = 2, Pair2 = 3 };
    // Pair positions use at most 31 or 40 bits; the top three b values encode other kinds.
    static constexpr IdxT kEmpty = std::numeric_limits<IdxT>::max();
    IdxT a = 0, b = kEmpty;
    StateRef() = default;
    StateRef(IdxT x, IdxT y, Kind k) : a(x), b(k == Pair2 ? y : kEmpty - k) {}
    inline Kind kind() const { return b <= kEmpty - Pair2 ? Pair2 : Kind(kEmpty - b); }
    inline bool valid() const { return b != kEmpty; }
    explicit inline operator bool() const { return valid(); }
    static inline StateRef make_node3(IdxT v) { return v ? StateRef{v, IdxT(0), Node3} : StateRef{}; }
    static inline StateRef make_p2(size_t p0, size_t p1) { return {static_cast<IdxT>(p0), static_cast<IdxT>(p1), Pair2}; }
    static inline StateRef make_leaf(size_t pos) { return {static_cast<IdxT>(pos), IdxT(0), Leaf}; }
  };

  static inline StateRef ref_of_dst(const CM& m, size_t n_states, IdxT dst) {
    if (!dst) return {};
    if (size_t(dst) < n_states) return StateRef::make_node3(dst);
    if (size_t(dst) >= m.leaf_base) return StateRef::make_leaf(m.leaf_pos_of(dst));
    const auto& pr = m.p2_of(dst);
    return StateRef::make_p2(size_t(pr.p0), size_t(pr.p1));
  }
  inline StateRef ref_of(IdxT dst) const { return ref_of_dst(m, n_states, dst); }

  inline IdxT occ_ref(const StateRef& r) const {
    const auto k = r.kind();
    if (k == StateRef::Node3) return m.node_occ(size_t(r.a));
    return IdxT(k == StateRef::Pair2 ? 2 : (k == StateRef::Leaf ? 1 : 0));
  }

  int32_t support_delta(const StateRef& before, int64_t delta) const {
    return int32_t(int64_t(occ_ref(before)) + delta > 0) - int32_t(before.valid());
  }

  [[gnu::always_inline]] inline void prefetch_edge(size_t e) const {
    if (e6_ptr) __builtin_prefetch(e6_ptr + size_t(edge_stride) * e, 0, 1);
    else __builtin_prefetch(m.edges.e8.data() + e, 0, 1);
  }

  [[gnu::always_inline]] inline void prefetch_edge_mid(uint64_t eb, uint64_t ee) const {
    if (eb < ee) prefetch_edge(size_t(eb + EdgeStore<IdxT>::first_probe(ee - eb)));
  }

  inline void prefetch_corpus(size_t pos) const {
    const auto& cp = m.corpus;
    if (__builtin_expect(cp.mode == 3, 1)) {
      __builtin_prefetch(cp.d16.data() + pos, 0, 1);
      __builtin_prefetch(cp.hi1.data() + (pos >> 6), 0, 1);
      return;
    }
    if (cp.mode == 0 || cp.mode == 5) __builtin_prefetch(cp.d8.data() + pos, 0, 1);
    else __builtin_prefetch(cp.d16.data() + pos, 0, 1);
    if (cp.mode != 0 && cp.mode != 2 && cp.mode != 5) __builtin_prefetch(cp.hi8.data() + pos, 0, 1);
  }

  struct ContInfo {
    Row row{};
    uint32_t degree = 0;
    static inline ContInfo all_once(uint32_t deg) { return {Row{deg, {deg, 0u, 0u}}, deg}; }
    static inline ContInfo single(uint32_t tot) {
      return {Row{tot, {uint32_t(tot == 1u), uint32_t(tot == 2u), uint32_t(tot >= 3u)}}, 1u};
    }
    static inline ContInfo buckets(uint32_t tot, uint32_t deg, uint32_t b1, uint32_t b2) {
      return {Row{tot, {tot && deg >= b1 + b2 ? deg - b1 - b2 : 0u, b1, b2}}, deg};
    }
  };

  struct Edge {
    StateRef dst{};
    uint32_t count = 0;
  };

  [[gnu::always_inline]] static inline ContInfo flat_cont_n3(
      const CM& m, IdxT v, uint32_t expect_len = 0u, uint32_t* out_len = nullptr, IdxT* out_occ = nullptr) {
    const size_t idx = size_t(v);
    const bool hot = idx < m.n_hot;
    bool inl;
    uint32_t deg, vlen;
    if (hot) {
      const auto* fn = m.flat_nodes.data();
      const auto& fv = fn[idx];
      inl = CM::flat_is_inl(fv);
      deg = inl ? 1u : (uint32_t(fn[idx + 1].edge_begin - fv.edge_begin) - CM::flat_has_sep(fv));
      if (out_occ) *out_occ = m.hot_occ(idx);
      vlen = __builtin_expect(fv.len16 != 0xFFFFu, 1) ? uint32_t(fv.len16) : CM::sat_u32(uint64_t(m.ov_get(idx, CM::kOvLen)));
    } else {
      const auto cn = m.cold_nodes[idx - m.n_hot];
      inl = CM::cold_is_inl(cn);
      deg = inl ? 1u : (CM::cold_edge_cnt(cn) - CM::cold_has_sep(cn));
      if (out_occ) *out_occ = static_cast<IdxT>(CM::cold_occ(cn));
      vlen = CM::cold_len(cn);
    }
    if (out_len) *out_len = vlen;
    if (!deg || (expect_len && vlen != expect_len)) return deg ? ContInfo::all_once(deg) : ContInfo{};
    if (!hot) {
      const auto cn = m.cold_nodes[idx - m.n_hot];
      return inl ? ContInfo::single(CM::cold_cstar(cn))
                 : ContInfo::buckets(CM::cold_tot_cs(cn), deg, CM::cold_b1(cn), CM::cold_b2(cn));
    }
    const uint32_t tot = uint32_t(m.hot_tot_cs(idx));
    if (inl) return ContInfo::single(tot);
    const auto& fv = m.flat_nodes[idx];
    auto f16 = [&](uint16_t x, uint8_t key) {
      return __builtin_expect(x != 0xFFFFu, 1) ? uint32_t(x) : uint32_t(m.ov_get(idx, key));
    };
    const uint32_t b1 = f16(fv.full.b1_16, CM::kOvB1), b2 = f16(fv.full.b2_16, CM::kOvB2);
    return ContInfo::buckets(tot, deg, b1, b2);
  }

  template <bool LOO> struct FastStats : CM::template Statistics<LOO> {
    using BaseSt = typename CM::template Statistics<LOO>;
    using BaseSt::m;
    using BaseSt::ex;
    using BaseSt::totals;
    using BaseSt::live_leaf;
    using BaseSt::alive;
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
    static inline StateRef compose_pos(size_t p0, size_t p1, bool ok0, bool ok1) {
      if (ok0 && ok1) return StateRef::make_p2(p0, p1);
      return ok0 ? StateRef::make_leaf(p0) : (ok1 ? StateRef::make_leaf(p1) : StateRef{});
    }
    inline StateRef live_p2(size_t p0, size_t p1) const {
      if constexpr (!LOO) return StateRef::make_p2(p0, p1);
      return compose_pos(p0, p1, live_leaf(p0), live_leaf(p1));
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
      if constexpr (!LOO) return ref_of_dst(m, n_states, dst);
      if (size_t(dst) >= n_states) return live_ref(ref_of_dst(m, n_states, dst));
      const ExclNode* nd = find_excl(dst);
      if (out) *out = nd;
      return (nd && nd->dead) ? StateRef{} : StateRef::make_node3(dst);
    }
    inline StateRef live_ref(const StateRef& r, const ExclNode** out = nullptr) const {
      if (out) *out = nullptr;
      if constexpr (!LOO) return r;
      if (!r) return {};
      if (r.kind() == StateRef::Node3) return alive(r.a, out) ? r : StateRef{};
      return r.kind() == StateRef::Pair2 ? live_p2(size_t(r.a), size_t(r.b)) : (live_leaf(size_t(r.a)) ? r : StateRef{});
    }
    inline bool alive_ref(const StateRef& r, const ExclNode** out = nullptr) const {
      if (out) *out = nullptr;
      if constexpr (!LOO) return r.valid();
      if (r.kind() == StateRef::Node3) return BaseSt::alive(r.a, out);
      return r && (live_leaf(size_t(r.a)) || (r.kind() == StateRef::Pair2 && live_leaf(size_t(r.b))));
    }
    inline StateRef next_ref(const StateRef& r, uint32_t w, const ExclNode** nd = nullptr) const {
      if (nd) *nd = nullptr;
      if (r.kind() == StateRef::Empty) return {};
      if (r.kind() == StateRef::Node3) return live_dst(m.trans_flat(r.a, w), nd);
      auto step = [&](size_t p) __attribute__((always_inline)) { return p < m.corpus_len && m.corpus_at(p) == w && live_leaf(p); };
      const size_t pa = size_t(r.a) + 1;
      if (r.kind() != StateRef::Pair2) return step(pa) ? StateRef::make_leaf(pa) : StateRef{};
      const size_t pb = size_t(r.b) + 1;
      const bool ma = step(pa), mb = step(pb);
      return compose_pos(pa, pb, ma, mb);
    }
    [[gnu::always_inline]] inline Edge count_edge(const StateRef& dst, const ExclNode* nd, uint32_t depth, bool need_count,
                                                  const ExclNode** out_nd) const {
      if (out_nd) *out_nd = nd;
      return {dst, dst && need_count ? uint32_t(cstar_ref(LinkT(depth), dst, nd)) : 0u};
    }
    [[gnu::always_inline]] inline Edge edge_r1(uint32_t u, IdxT v, uint32_t depth, uint32_t w, bool need_count = true,
                                               const ExclNode** out_nd = nullptr) const {
      const ExclNode* nd = nullptr;
      const StateRef dst = live_dst(m.ea_trans_r1(u, v, w), &nd);
      return count_edge(dst, nd, depth, need_count, out_nd);
    }
    inline Edge edge(const StateRef& v, uint32_t depth, uint32_t w, bool need_count = true, const ExclNode** out_nd = nullptr) const {
      const ExclNode* nd = nullptr;
      const StateRef dst = next_ref(v, w, &nd);
      return count_edge(dst, nd, depth, need_count, out_nd);
    }
    inline StateRef walk_ref(StateRef r, const uint32_t* seq, uint32_t n) const {
      for (uint32_t i = 0; i < n && r; ++i) r = next_ref(r, seq[i], nullptr);
      return r;
    }
    inline IdxT cstar_ref(LinkT k, const StateRef& r, const ExclNode* nd = nullptr) const {
      if (r.kind() == StateRef::Empty) return IdxT(0);
      if (r.kind() == StateRef::Node3) {
        if constexpr (LOO) if (nd) return LinkT(nd->len) != k + 1 ? IdxT(1) : IdxT(nd->cstar);
        return m.flat_len(size_t(r.a)) != k + 1 ? IdxT(1) : IdxT(m.node_cstar(size_t(r.a)));
      }
      if (r.kind() == StateRef::Leaf) return (LOO && !live_leaf(size_t(r.a))) || size_t(r.a) == size_t(k) ? IdxT(0) : IdxT(1);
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
    inline Row node_raw(IdxT v, const ExclNode* nd) const {
      if constexpr (LOO) if (nd) {
        const auto& rn = ex->raw_nodes[size_t(nd - ex->nodes.data())];
        if (rn.buckets_cached) {
          const auto& tb = rn.top_buckets;
          return rn.full_total > rn.eff_e ? Row{rn.full_total - rn.eff_e, {tb.once, tb.twice, tb.three_plus}} : Row{};
        }
      }
      const IdxT sep = m.sep_dst(v);
      const uint32_t total = uint32_t(m.node_occ(v) - (sep ? m.occ_any(sep) : 0u));
      const uint32_t lost = nd ? ex->raw_nodes[size_t(nd - ex->nodes.data())].eff_e : 0u;
      if (total <= lost) return {};
      uint64_t lo = 0, hi = 1;
      if (!m.node_is_inline(v)) m.node_non_sep_range(v, lo, hi);
      const uint32_t deg = uint32_t(hi - lo);
      const auto b = nd ? this->template raw_buckets_loo<EdgeSpec::Runtime>(v, *nd, hi, deg, total)
                        : m.raw_buckets(hi, deg, total);
      return {total - lost, {b.once, b.twice, b.three_plus}};
    }
    [[gnu::always_inline]] inline ContInfo node_cont_n3(IdxT v, uint32_t len, const ExclNode* nd) const {
      if constexpr (LOO) if (nd) {
        if (nd->dead) return {};
        const uint32_t deg = pos_u32(nd->deg_loo);
        if (!deg) return {};
        if (nd->len != len) return ContInfo::all_once(deg);
        return {Row{pos_u32(nd->tot_cs_loo), {pos_u32(nd->b0_loo), pos_u32(nd->b1_loo), pos_u32(nd->b2_loo)}}, deg};
      }
      return flat_cont_n3(m, v, len);
    }
    [[gnu::always_inline]] inline uint32_t node_cont_degree(const StateRef& r, uint32_t len) const {
      if (!r || !len) return 0u;
      if (r.kind() == StateRef::Node3) {
        if constexpr (LOO) if (const ExclNode* nd = find_excl(r.a)) return nd->dead ? 0u : pos_u32(nd->deg_loo);
        return m.deg_non_sep(r.a);
      }
      return node_cont(r, len).degree;
    }
    inline ContInfo node_cont(const StateRef& r, uint32_t len) const {
      if (!r || !len) return {};
      if (r.kind() == StateRef::Node3) return node_cont_n3(r.a, len, find_excl(r.a));
      auto tok_after = [&](size_t pos) { return pos + 1 < m.corpus_len ? m.corpus_at(pos + 1) : m.V; };
      auto leaf_ci = [&](size_t pos) { return tok_after(pos) < m.V ? ContInfo::single(1u) : ContInfo{}; };
      if (r.kind() == StateRef::Leaf) return live_leaf(size_t(r.a)) ? leaf_ci(size_t(r.a)) : ContInfo{};
      const size_t pa = size_t(r.a), pb = size_t(r.b), klen = size_t(len);
      const bool la = live_leaf(pa), lb = live_leaf(pb);
      if (!la || !lb) return (la || lb) ? leaf_ci(la ? pa : pb) : ContInfo{};
      const uint32_t ya = tok_after(pa), yb = tok_after(pb);
      const uint32_t deg = uint32_t(ya < m.V) + uint32_t(yb < m.V) - uint32_t(ya < m.V && ya == yb);
      if (!deg) return {};
      const bool pa_ok = pa >= klen, pb_ok = pb >= klen;
      if (pa_ok && pb_ok && m.corpus_at(pa - klen) == m.corpus_at(pb - klen)) return ContInfo::all_once(deg);
      if (ya == yb) return ContInfo::single(!pa_ok || !pb_ok ? 1u : 2u);
      const uint32_t tot = uint32_t(ya < m.V && pa_ok) + uint32_t(yb < m.V && pb_ok);
      return {Row{tot, {tot, 0u, 0u}}, deg};
    }
  };

  inline StateRef root_ref_of(uint32_t w) const { return ref_of(m.root_trans[w]); }

  inline StateRef walk_full(StateRef r, const uint32_t* seq, uint32_t n) const {
    return FastStats<false>{m, nullptr, n_states, active_vocab_cnt}.walk_ref(r, seq, n);
  }

  inline StateRef walk_root(const uint32_t* seq, uint32_t n) const {
    return walk_full(StateRef{IdxT(0), IdxT(0), StateRef::Node3}, seq, n);
  }
  // The row that reports continuation counts at `depth` (or its truncated top-order stand-in).
  inline bool covers_depth(IdxT v, uint32_t depth) const { return depth == top || m.node_len(size_t(v)) == LinkT(depth); }
  inline bool ea_r1_possible(const uint64_t* bits, uint32_t x) const {
    return !bits || x >= m.V || ((bits[x >> 6] >> (x & 63u)) & 1ULL);
  }
  [[gnu::always_inline]] inline IdxT r1_trans_flat(uint32_t u, IdxT v, uint32_t y) const {
    return u < m.V ? m.ea_trans_r1(u, v, y) : m.trans_flat(v, y);
  }

  // Follow one `tok` edge from the root state of predecessor x, using the depth-1 accelerator for Node3 rows.
  [[gnu::always_inline]] inline StateRef left_follow(
      const FastStats<false>& full, const StateRef& rx, uint32_t x, uint32_t tok, uint64_t* out_slot = nullptr) const {
    if (out_slot) *out_slot = UINT64_MAX;
    if (rx.kind() == StateRef::Node3) {
      IdxT d = 0;
      const uint64_t es = x < m.V ? m.ea_slot_r1(x, rx.a, tok, &d) : m.find_edge_packed(rx.a, tok, &d);
      if (out_slot) *out_slot = es;
      return es == UINT64_MAX ? StateRef{} : ref_of(d);
    }
    return rx ? full.next_ref(rx, tok) : StateRef{};
  }

  // Advance through in-vocab tokens only, stopping at separators or out-of-vocab ids.
  template <typename St> inline StateRef walk_vocab_ref(const St& stats, StateRef r, const uint32_t* seq, uint32_t n) const {
    for (uint32_t i = 0; i < n && r; ++i) r = seq[i] < m.V ? stats.next_ref(r, seq[i]) : StateRef{};
    return r;
  }

  struct NodeLevel {
    IdxT v = 0, link = 0;
    uint32_t depth = 0, floor = 0;
    bool longest = false;
    inline uint32_t hi() const { return depth - uint32_t(longest); }
  };

  // Walk a node's suffix-link chain from depth `k` down to `min_k`: `visit` sees the current cur/k,
  // then cur/k advance to (link, floor); returning false ends the walk after advancing.
  template <bool Prefetch = false, typename Fn>
  [[gnu::always_inline]] inline void for_node_levels(IdxT& cur, uint32_t& k, uint32_t min_k, Fn&& visit) const {
    for (; cur && k >= min_k;) {
      IdxT link = 0;
      uint32_t vlen = 0;
      m.node_link_and_len(size_t(cur), link, vlen);
      if constexpr (Prefetch) if (link) m.prefetch_node(size_t(link));
      const NodeLevel lv{cur, link, k, m.context_len(size_t(link)), vlen == k};
      const bool keep_going = visit(lv);
      cur = link;
      k = lv.floor;
      if (!keep_going) break;
    }
  }

  // Node3 id of the exact depth-2 context [a, b], or 0 if absent. Shared by sparse demand discovery and settlement.
  inline IdxT depth2_row(const FastStats<false>& full, uint32_t a, uint32_t b) const {
    if (a >= m.V || b >= m.V) return IdxT(0);
    const StateRef ra = root_ref_of(a);
    if (ra.kind() != StateRef::Node3 || m.node_len(size_t(ra.a)) != 1u) return IdxT(0);
    const StateRef rab = full.next_ref(ra, b);
    return (rab.kind() == StateRef::Node3 && m.node_len(size_t(rab.a)) == 2u) ? rab.a : IdxT(0);
  }

  inline Row full_row_meta(IdxT v, uint32_t* out_len = nullptr, IdxT* out_occ = nullptr) const {
    return flat_cont_n3(m, v, 0u, out_len, out_occ).row;
  }

  inline StateRef cursor_ref(const Cursor& c, uint32_t len) const {
    if (len > c.l || !len) return {};
    if (c.in_leaf && len > c.l2) return StateRef::make_leaf(c.leaf_pos);
    return StateRef::make_node3(m.clamp_len_flat(c.v3, len));
  }

  template <typename Fn> inline void for_followers_full_slot(const StateRef& r, Fn&& fn) const {
    const auto kind = r.kind();
    if (kind == StateRef::Empty) return;
    if (kind == StateRef::Node3) {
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
    // Leaf behaves as a single-position row (yb stays m.V); Pair2 visits its distinct followers in token order.
    auto tok_after = [&](size_t p) { return p < m.corpus_len ? m.corpus_at(p) : m.V; };
    const bool pair = kind == StateRef::Pair2;
    size_t pa = size_t(r.a) + 1, pb = size_t(r.b) + 1;
    uint32_t ya = tok_after(pa), yb = pair ? tok_after(pb) : m.V;
    if (ya > yb) { std::swap(ya, yb); std::swap(pa, pb); }
    if (ya >= m.V) return;
    if (pair && ya == yb) fn(ya, UINT64_MAX, StateRef::make_p2(pa, pb));
    else {
      fn(ya, UINT64_MAX, StateRef::make_leaf(pa));
      if (yb < m.V) fn(yb, UINT64_MAX, StateRef::make_leaf(pb));
    }
  }

  // Decodes token/dst from packed edge arrays (IsPk) or Raw8 slots, sharing one accessor across scans.
  template <bool IsPk> struct EdgeView {
    const uint8_t* p6 = nullptr;
    const uint64_t* p8 = nullptr;
    EdgeLayout lay{8, 0};
    explicit EdgeView(const PerturbTurboBase& e) : p6(e.e6_ptr), p8(e.e8_ptr) {
      if constexpr (IsPk) lay = edge_layout(e.m.edges.mode);
    }
    [[gnu::always_inline]] inline uint64_t raw(uint64_t i) const {
      if constexpr (IsPk) return load_u64_unaligned(p6 + size_t(lay.width) * i);
      else return p8[i];
    }
    [[gnu::always_inline]] inline uint32_t tok(uint64_t i) const {
      if constexpr (IsPk) { const uint64_t r = raw(i); return uint32_t((r << lay.lsh) >> lay.s_key); }
      else return EdgePack<IdxT>::tok_of(raw(i));
    }
    [[gnu::always_inline]] inline IdxT dst(uint64_t i) const {
      if constexpr (IsPk) return static_cast<IdxT>(raw(i) & lay.dmask);
      else return EdgePack<IdxT>::dst_of(raw(i));
    }
    [[gnu::always_inline]] inline std::pair<uint32_t, IdxT> read(uint64_t i) const {
      const uint64_t r = raw(i);
      if constexpr (IsPk) return {uint32_t((r << lay.lsh) >> lay.s_key), static_cast<IdxT>(r & lay.dmask)};
      else return {EdgePack<IdxT>::tok_of(r), EdgePack<IdxT>::dst_of(r)};
    }
  };

  template <typename Fn> [[gnu::always_inline]] inline void with_packed_edges(Fn&& fn) const {
    if (__builtin_expect(e6_ptr != nullptr, 1)) fn(std::true_type{});
    else fn(std::false_type{});
  }

  struct SortedCursor {
    const PerturbTurboBase* eng = nullptr;
    uint64_t cur = 0, hi = 0;
    bool is_sorted_arr = false;
    SortedCursor() = default;
    SortedCursor(const PerturbTurboBase& e, const StateRef& r, uint64_t max_len = UINT64_MAX) : eng(&e) {
      if (r.kind() != StateRef::Node3 || e.m.node_is_inline(size_t(r.a))) return;
      uint64_t eb = 0, ee = 0;
      e.m.node_non_sep_range(size_t(r.a), eb, ee);
      if (ee > eb && ee - eb <= max_len) { cur = eb; hi = ee; is_sorted_arr = true; }
    }
    template <bool IsPk> [[gnu::always_inline]] inline StateRef advance_ev(const EdgeView<IsPk>& ev, uint32_t tok, uint64_t* out_es = nullptr) {
      if (out_es) *out_es = UINT64_MAX;
      if (cur >= hi) return {};
      auto ret_hit = [&]() __attribute__((always_inline)) -> StateRef {
        if (out_es) *out_es = cur;
        return eng->ref_of(ev.dst(cur++));
      };
      if (const uint32_t ctok = ev.tok(cur); ctok >= tok) return ctok == tok ? ret_hit() : StateRef{};
      uint64_t step = 1;
      while (cur + step < hi && ev.tok(cur + step) < tok) { cur += step; step <<= 1; }
      uint64_t lo = cur + 1, end = std::min(hi, cur + step + 1);
      while (lo < end) {
        const uint64_t mid = lo + ((end - lo) >> 1);
        if (ev.tok(mid) < tok) lo = mid + 1;
        else end = mid;
      }
      cur = lo;
      return cur < hi && ev.tok(cur) == tok ? ret_hit() : StateRef{};
    }
    [[gnu::always_inline]] inline StateRef advance_sorted(uint32_t tok, uint64_t* out_es = nullptr) {
      if (out_es) *out_es = UINT64_MAX;
      if (cur >= hi) return {};
      StateRef hit{};
      eng->with_packed_edges([&](auto pk) { hit = advance_ev(EdgeView<decltype(pk)::value>(*eng), tok, out_es); });
      return hit;
    }
  };

  template <class Visit> void common_followers_full(const StateRef& a, const StateRef& b, Visit&& visit) const {
    if (!a || !b) return;
    const FastStats<false> full{m, nullptr, n_states, active_vocab_cnt};
    auto deg_of = [&](const StateRef& r) {
      return r.kind() == StateRef::Node3 ? m.deg_non_sep(r.a) : (r.kind() == StateRef::Pair2 ? 2u : 1u);
    };
    const uint32_t da = deg_of(a), db = deg_of(b);
    if (!da || !db) return;
    const bool swap_ab = da > db;
    const StateRef small = swap_ab ? b : a, large = swap_ab ? a : b;
    auto emit = [&](uint32_t y, const StateRef& rs, const StateRef& rl) { if (rl) { if (swap_ab) visit(y, rl, rs); else visit(y, rs, rl); } };
    if (small.kind() != StateRef::Node3 || m.node_is_inline(size_t(small.a)) || large.kind() != StateRef::Node3 || m.node_is_inline(size_t(large.a))) {
      for_followers_full_slot(small, [&](uint32_t y, uint64_t, const StateRef& rs) { emit(y, rs, full.next_ref(large, y)); });
      return;
    }
    uint64_t sb = 0, se = 0, lb = 0, le = 0;
    m.node_non_sep_range(size_t(small.a), sb, se);
    m.node_non_sep_range(size_t(large.a), lb, le);
    with_packed_edges([&](auto pk_tag) {
      constexpr bool is_pk = decltype(pk_tag)::value;
      const EdgeView<is_pk> ev(*this);
      if (std::max(da, db) <= 8u * std::min(da, db)) {
        for (uint64_t i = sb, j = lb; i < se && j < le; ) {
          const auto [ts, ds_i] = ev.read(i);
          const auto [tl, dl_j] = ev.read(j);
          if (ts == tl) {
            if (ts < m.V) emit(ts, ref_of(ds_i), ref_of(dl_j));
            ++i; ++j;
          } else ++(ts < tl ? i : j);
        }
      } else {
        SortedCursor sc(*this, large);
        for (uint64_t i = sb; i < se && sc.cur < sc.hi; ++i) {
          const auto [y, ds_i] = ev.read(i);
          if (y >= m.V) break;
          if (const StateRef r = sc.advance_ev(ev, y)) emit(y, ref_of(ds_i), r);
        }
      }
    });
  }

  // ---- [6.4] CandidateIndex, BridgeMemo & Candidate Preparation ----
  struct MergeRowDelta {
    int32_t db[3] = {0, 0, 0};
  };

  // A raw pair removes at most two contributions per follower; even 2*kMaxVocab fits in int32.
  using BridgeCounts = BridgeDeltaT<int32_t>;

  struct FirstBridge {
    BridgeCounts counts{};
    uint64_t bloom = UINT64_MAX;
  };

  struct alignas(64) CandHot {
    int64_t exact_dT_total = 0;
    uint32_t w = 0, a0 = 0, a1 = 0, a_last = 0, rw_cs = 0, exact_ov_a0 = 0, exact_ov_a0a1 = 0, rcs_a0 = 0;
    uint32_t rcs_a1 = 0, r_last_deg = 0;
    IdxT r_a0 = 0, r_last = 0, rw_node = 0;
    uint16_t len_b = 0;
    uint8_t flags = 0;
    Affine int1_aff{};
    uint64_t ov_bloom = 0ULL;
    Row r_last_row{};
    uint32_t first_slot = 0, ov_id = 0;
    StateRef pair01{};
    static constexpr int64_t kRawWork = 32;
    mutable int64_t raw_budget = INT64_MAX;
    static constexpr uint8_t kInt1Valid = 1u << 1, kT0MergeValid = 1u << 6;
    static constexpr uint8_t kRawPrefix = 1u << 3, kRawUnique = 1u << 4;
  };

  static_assert(sizeof(IdxT) != 4 || sizeof(CandHot) == 128, "CandHot must be 128B for uint32_t");

  static constexpr uint32_t kMultiSplit = UINT32_MAX, kNoCand = UINT32_MAX - 1u;
  struct CandidateIndex {
    std::vector<uint32_t> words, offsets, first_piece;
    std::vector<const uint32_t*> pieces;
    size_t size;
    std::vector<uint32_t> head, next;
    std::vector<IdxT> root;
    std::vector<StateRef> pair_dst, suffix_dst, prefix_dst;
    std::vector<int32_t> pair_cnt_full;  // Per offset+j: Node3 full cstar, -1 if empty pair, -2 for Leaf/Pair2 fallback.
    std::vector<SplitPiece> piece_freq;
    std::vector<FirstBridge> first;
    std::vector<MergeRowDelta> t0_merge;
    std::vector<uint32_t> prefix_ov;  // At offset+j: predecessors x != w of both w and B[0..j], j < kMaxB.
    std::vector<CandHot> hot;
    std::vector<double> em_int1_bref;
    struct Overlap {
      std::unique_ptr<IdxT[]> data;  // Hash slots, then sorted overflow keys and their counts.
      uint64_t bloom = 0;
      uint32_t leader = 0;
      IdxT mask = 0, overflow = 0;
      size_t size() const { return size_t(mask) + 1; }
    };
    std::vector<Overlap> ov_data;
    size_t ov_bits = 0;
    IdxT ov_key_mask = 0;
    std::vector<uint32_t> ov_id;
    static uint64_t ov_hash(IdxT u) { return uint64_t(u) * 0x9E3779B97F4A7C15ULL; }
    size_t ov_slot(const IdxT* slots, size_t mask, IdxT u, uint64_t hash) const {
      size_t i = (hash >> 16) & mask;
      for (size_t budget = std::min<size_t>(mask + 1, size_t(64)); budget; --budget) {
        const IdxT key = slots[i] & ov_key_mask;
        if (!key || key == u) return i;
        i = (i + 1) & mask;
      }
      return SIZE_MAX;
    }
    inline void prefetch_ov(uint32_t id, IdxT u, uint64_t bloom) const {
      const uint64_t hash = ov_hash(u);
      if (!(bloom & (1ULL << (hash >> 58)))) return;
      const auto& row = ov_data[id];
      if (row.data) __builtin_prefetch(row.data.get() + ((hash >> 16) & row.mask), 0, 1);
    }
    inline int lookup_ov(uint32_t id, IdxT u, uint64_t bloom) const {
      const uint64_t hash = ov_hash(u);
      if (!(bloom & (1ULL << (hash >> 58)))) return 0;
      const auto& row = ov_data[id];
      const size_t i = ov_slot(row.data.get(), row.mask, u, hash);
      if (i != SIZE_MAX && row.data[i] != u) return int(row.data[i] >> ov_bits);
      const IdxT* keys = row.data.get() + row.size();
      const IdxT* it = std::lower_bound(keys, keys + row.overflow, u);
      return it != keys + row.overflow && *it == u ? int(it[row.overflow]) : 0;
    }
    // Group splits (same-word chains sharing a first piece when multi-split) and build each group's
    // predecessor-overlap hash table from collected hot predecessors.
    template <typename OffVec, typename NodeVec>
    void build_overlaps(const CM& m, const OffVec& left_hot_off, const NodeVec& left_hot_v, size_t n_states, int nt) {
      ov_id.resize(size);
      ov_data.reserve(size);
      std::vector<uint32_t> last;
      for (uint32_t i = 0; i < size; ++i) {
        if (!root[i] || head[words[i]] != i + 1) continue;
        for (uint32_t h = i + 1; h; h = next[h]) {
          const uint32_t c = h - 1;
          if (next[i + 1]) {
            if (last.empty()) last.resize(head.size());
            auto& prev = last[pieces[c][0]];
            if (prev && words[prev - 1] == words[c]) { ov_id[c] = ov_id[prev - 1]; continue; }
            prev = h;
          }
          ov_id[c] = uint32_t(ov_data.size());
          ov_data.emplace_back().leader = c;
        }
      }
      ov_bits = 64u - __builtin_clzll(n_states);
      ov_key_mask = (IdxT(1) << ov_bits) - 1u;
      const IdxT max_ov = std::numeric_limits<IdxT>::max() >> ov_bits;
      const size_t groups = ov_data.size();
      const IdxT* lvp = left_hot_v.data();
      parallel_lpt2(groups, std::min(groups, size_t(nt) * 32), 64, nt, [&](size_t lo, size_t hi) {
        std::vector<IdxT> links, slots, dedup;
        std::vector<size_t> touched;
        std::vector<std::pair<IdxT, uint64_t>> tail;
        for (size_t g = lo; g < hi; ++g) {
          auto& row = ov_data[g];
          const uint32_t c = row.leader, w = words[c];
          links.clear();
          for (size_t i = left_hot_off[w], e = left_hot_off[w + 1]; i < e; ++i) {
            if (i + 8 < e) m.prefetch_node(size_t(lvp[i + 8]));
            const IdxT v = lvp[i], u = static_cast<IdxT>(m.node_link(v));
            if (u && (first_piece[w] != kMultiSplit || m.trans_flat(v, sequence(c)[0]))) links.push_back(u);
          }
          if (links.empty()) continue;
          // Hash-count links directly (no sort). A quick open-addressed dedup pass over reusable worker scratch
          // yields the exact distinct count so the persistent group table stays tightly sized. Oversized counts
          // redirect their slot to a bare link (key == u) sharing the deduplicated sorted tail with probe spills.
          const size_t lc = links.size();
          const size_t dn = size_t(1) << (64u - __builtin_clzll(lc + lc / 2));
          if (dedup.size() < dn || dn < (dedup.size() >> 2)) {
            if (dedup.capacity() > (dn << 2)) std::vector<IdxT>().swap(dedup);
            dedup.assign(dn, IdxT(0));
          }
          const size_t dmask = dn - 1;
          touched.clear();
          size_t distinct = 0;
          for (IdxT u : links) {
            size_t s = (ov_hash(u) >> 16) & dmask;
            for (;; s = (s + 1) & dmask) {
              if (dedup[s] == u) break;
              if (!dedup[s]) { dedup[s] = u; touched.push_back(s); ++distinct; break; }
            }
          }
          for (size_t s : touched) dedup[s] = 0;
          const size_t n = size_t(1) << (64u - __builtin_clzll(distinct + distinct / 4));
          row.mask = IdxT(n - 1);
          slots.assign(n, 0);
          tail.clear();
          row.bloom = 0;
          auto add_tail = [&](IdxT u, uint64_t d) {
            for (auto& e : tail) if (e.first == u) { e.second += d; return; }
            tail.emplace_back(u, d);
          };
          for (IdxT u : links) {
            const uint64_t hash = ov_hash(u);
            row.bloom |= 1ULL << (hash >> 58);
            const size_t j = ov_slot(slots.data(), row.mask, u, hash);
            if (j == SIZE_MAX) { add_tail(u, 1u); continue; }
            const uint64_t ov = uint64_t(slots[j]) >> ov_bits;
            if (!ov) {
              if (!slots[j]) slots[j] = u | (IdxT(1) << ov_bits);
              else add_tail(u, 1u);
            } else if (ov < uint64_t(max_ov)) slots[j] = u | (IdxT(ov + 1) << ov_bits);
            else { slots[j] = u; add_tail(u, uint64_t(max_ov) + 1u); }
          }
          const size_t ovn = tail.size();
          if (ovn) std::sort(tail.begin(), tail.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
          row.overflow = IdxT(ovn);
          row.data.reset(new IdxT[n + 2 * ovn]);
          IdxT* dp = row.data.get();
          std::copy(slots.begin(), slots.end(), dp);
          for (size_t i = 0; i < ovn; ++i) { dp[n + i] = tail[i].first; dp[n + ovn + i] = IdxT(tail[i].second); }
        }
      });
    }
    CandidateIndex(const CM& m, const std::vector<const Rule*>& rules)
        : words(rules.size()), offsets(rules.size() + 1), pieces(rules.size()), size(rules.size()),
          head(m.V), next(size + 1), root(size) {
      for (size_t c = 0; c < size; ++c) {
        const Rule& r = *rules[c];
        const uint32_t w = words[c] = r.from[0];
        pieces[c] = r.to.ptr;
        offsets[c + 1] = offsets[c];
        if (!r.ordinary_split(m.V)) continue;
        root[c] = m.root_trans[w];
        if (!root[c]) continue;
        offsets[c + 1] += uint32_t(r.to.len);
        if (first_piece.empty()) first_piece.assign(m.V, kNoCand);
        if (!head[w]) first_piece[w] = r.to[0];
        else if (first_piece[w] != r.to[0]) first_piece[w] = kMultiSplit;
        next[c + 1] = head[w];
        head[w] = uint32_t(c + 1);
      }
    }
    inline uint32_t length(size_t c) const { return offsets[c + 1] - offsets[c]; }
    inline uint32_t shift(size_t c) const { return length(c) - 1; }
    inline const uint32_t* sequence(size_t c) const { return pieces[c]; }
    inline const StateRef* suffixes(size_t c) const { return suffix_dst.data() + offsets[c]; }
    inline const SplitPiece* freq(size_t c) const { return piece_freq.data() + offsets[c]; }
    inline uint32_t multiplicity(size_t c, uint32_t word) const {
      const auto& ch = hot[c];
      if (ch.len_b <= 3u) return uint32_t(word == ch.a0) + uint32_t(word == ch.a1) + uint32_t(ch.len_b == 3u && word == ch.a_last);
      const auto* seq = sequence(c);
      const auto* end = seq + length(c);
      const auto* it = std::find(seq, end, word);
      return it == end ? 0u : freq(c)[it - seq].total;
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

  static constexpr uint32_t kGenAdjacent = UINT32_MAX, kGenBoundary = UINT32_MAX - 1u;
  static inline uint32_t merge_doc_owner(uint32_t a, uint32_t b) {
    return (a == kNone32) ? b : ((b == kNone32 || a == b) ? a : kShared32);
  }
  struct GenLeftHit {
    uint32_t gid;
    std::array<uint32_t, 6> context;
    uint32_t owner = kNone32;
    uint32_t occ;  // Bounded by root_occ[src[0]] in can_run_turbo.
  };

  struct GenWordFreq { uint32_t word; int16_t net; uint16_t n_src; };
  struct GenDstFreq { int16_t net; uint16_t n_src; uint8_t prev, new_left; };
  struct GenRuleMeta {
    const uint32_t *src = nullptr, *dst = nullptr;
    int16_t* subseq = nullptr;
    GenWordFreq* freq = nullptr;
    GenDstFreq* dst_freq = nullptr;
    StateRef* dst_suf = nullptr;
    uint32_t cid = 0, V_eff = 0, hits = 0, leader = 0;
    uint32_t next_source = 0, next_target = 0;
    uint16_t p = 0, q = 0, shared_tail = 0, shared_head = 0, n_freq = 0;
    uint16_t first_mult = 0;
    int32_t shift() const { return int32_t(q) - int32_t(p); }
    bool can_ov = false, has_new_id = false;
    StateRef S_src{}, dst_full{};
    uint64_t source_key() const {
      // The state (or one end position) and length identify the source. Reserve two bits for coverage.
      return (uint64_t(S_src.a) << 20) | (uint32_t(p) << 4) | (S_src.kind() << 2);
    }
    uint32_t suffix_count() const { return std::min<uint32_t>(q - 1u, kMaxB); }
    bool full_local = false;
    double ov_ratio = 1.0;
    int64_t dT_est = 0;

    struct CommonLeft {
      const uint32_t* left = nullptr;
      std::vector<IdxT> pair_docs;
      uint32_t count = 0, degree = 0;
      bool boundary = false;

      void add(const CM& m, uint32_t x, const StateRef& rx) {
        ++count;
        if (x == m.V) { boundary = true; return; }
        if (rx.kind() == StateRef::Node3) return;
        // A Pair2 row with two different followers loses the overlap in either owner's fold.
        const auto [p, q] = std::minmax(rx.a, rx.b);
        pair_docs.push_back(p);
        if (*std::upper_bound(m.doc_starts.data(), m.doc_starts.data() + m.doc_starts.size(), p) < q) pair_docs.push_back(q);
      }

      uint32_t folded(const FastStats<true>& st, uint32_t a, uint32_t f) const {
        const auto& m = st.m;
        if (!count || !st.ex->lost_c1) return count;
        const uint32_t cf = st.root_continuations(f);
        if (!cf) return 0;
        if (cf == m.root_cs[f] && st.root_continuations(a) == m.root_cs[a]) return count;
        const auto lo = std::lower_bound(pair_docs.begin(), pair_docs.end(), st.ex->e_beg);
        const auto hi = std::lower_bound(lo, pair_docs.end(), st.ex->e_end);
        uint32_t n = count - uint32_t(hi - lo);
        if (boundary) {
          const StateRef sep = st.live_dst(m.root_trans[m.V]);
          n -= !st.next_ref(sep, a) || !st.next_ref(sep, f);
        }
        auto lost = [&](IdxT row) {
          const IdxT xa = m.trans_flat(row, a), xf = m.trans_flat(row, f);
          return xa && xf && (!st.alive(xa) || !st.alive(xf));
        };
        if (degree <= st.ex->nodes.size()) {
          for (uint32_t i = 0; i < degree; ++i) {
            const uint32_t x = left[i];
            if (x < m.V && size_t(m.root_trans[x]) < st.n_states) n -= lost(m.root_trans[x]);
          }
        } else {
          for (size_t i = 0; i < st.ex->nodes.size(); ++i) {
            const auto& nd = st.ex->nodes[i];
            if (nd.parent_vi == UINT32_MAX && (nd.dead || nd.dead_head >= 0)) n -= lost(st.ex->node_keys[i]);
          }
        }
        return n;
      }
    };
    struct Expansion {
      CommonLeft* left = nullptr;
      std::vector<std::pair<uint32_t, uint32_t>> internal;
      uint32_t common_right = 0;
    };
    std::unique_ptr<Expansion> expansion;

    // For A -> F...L, push (x,y) to (x == A ? L : x, y == A ? F : y), then union the internal pairs.
    static bool edge(const FastStats<true>& st, uint32_t x, uint32_t y) {
      return x < st.m.V && y < st.m.V && st.next_ref(st.live_dst(st.m.root_trans[x]), y).valid();
    }
    bool redirected(const FastStats<true>& st, uint32_t x, uint32_t y) const {
      return (y != src[0] && edge(st, x, y)) || (y == dst[0] && edge(st, x, src[0]));
    }
    bool row_overlap(const FastStats<true>& st, uint32_t y) const {
      return !shared_tail && redirected(st, src[0], y) && redirected(st, dst[q - 1u], y);
    }
    bool internal_birth(const FastStats<true>& st, uint32_t x, uint32_t y) const {
      return !(x != src[0] && redirected(st, x, y)) && !(x == dst[q - 1u] && redirected(st, src[0], y));
    }
    uint32_t expanded_count(const FastStats<true>& st, uint32_t y, uint32_t transfer) const {
      uint32_t count = y < st.m.V && y != src[0] ? st.root_continuations(y) : 0u;
      if (y == dst[0]) count += transfer;
      count -= row_overlap(st, y);
      for (auto [v, u] : expansion->internal) if (v == y) count += internal_birth(st, u, v);
      return count;
    }

    size_t sub_size() const { const size_t e = shared_head; return e * (e + 1u) / 2u; }

    // diff(e, m) = count(dst, dst[e-m..e-1]) - count(src, dst[e-m..e-1]) for 1 <= m <= e <= E,
    // stored at out[e*(e-1)/2 + m-1], built in O(E * (p + q)) total time via per-start Z-algorithm.
    static void build_subseq_diff(const uint32_t* src, uint32_t p, const uint32_t* dst, uint32_t q, uint32_t E, int16_t* out) {
      uint32_t buf[3 * Rule::kMaxFastLength];
      uint16_t z[3 * Rule::kMaxFastLength] = {};
      int16_t hist[Rule::kMaxFastLength + 1];
      for (uint32_t d = 0; d < E; ++d) {
        const uint32_t M = E - d, seg2 = M + q, L = seg2 + p;
        std::copy(dst + d, dst + E, buf);
        std::copy(dst, dst + q, buf + M);
        std::copy(src, src + p, buf + seg2);
        for (uint32_t k = 1, l = 0, r = 0; k < L; ++k) {
          if (k > r) l = r = k;
          uint32_t v = std::min(r - k + 1u, uint32_t(z[k - l]));
          const uint32_t end = k < M ? M : (k < seg2 ? seg2 : L);
          while (v < M && k + v < end && buf[v] == buf[k + v]) ++v;
          z[k] = uint16_t(v);
          if (v && k + v - 1u > r) { l = k; r = k + v - 1u; }
        }
        std::fill(hist, hist + M + 1u, int16_t(0));
        for (uint32_t k = M; k < L; ++k) if (z[k]) hist[z[k]] = int16_t(hist[z[k]] + (k < seg2 ? 1 : -1));
        for (uint32_t m = M; m >= 1u; --m) {
          if (m < M) hist[m] = int16_t(hist[m] + hist[m + 1u]);
          const uint32_t e = d + m;
          out[(e * (e - 1u)) / 2u + (m - 1u)] = hist[m];
        }
      }
    }

    void build_freq(const PerturbTurboBase& eng, const FastStats<false>& full) {
      const CM& m = eng.m;
      const uint32_t cs = shared_head || expansion ? 0u : std::min(hits, uint32_t(full.cstar_ref(LinkT(p - 1u), S_src)));
      std::pair<uint32_t, int> order[2 * Rule::kMaxFastLength], left[2 * Rule::kMaxFastLength];
      for (int i = 0; i < p; ++i) order[i] = {src[i], i};
      for (int j = 0; j < q; ++j) order[p + j] = {dst[j], p + j};
      std::sort(order, order + p + q);
      // Sorted (word, pos) puts all src entries (pos < p) before dst entries of the same word.
      for (int i = 0; i < p + q;) {
        const uint32_t w = order[i].first;
        const int start = i;
        int ns = 0, nd = 0;
        for (; i < p + q && order[i].first == w; ++i) ++(order[i].second < p ? ns : nd);
        const uint16_t n_src = uint16_t(ns);
        const int16_t net = int16_t(nd - ns);
        if (w == src[0]) first_mult = n_src;
        if (w < m.V) freq[n_freq++] = {w, net, n_src};

        int n = 0;
        for (int k = start; k < i; ++k) {
          const int j = order[k].second;
          if (0 < j && j < p) left[n++] = {src[j - 1], -1};
          else if (j > p) left[n++] = {dst[j - p - 1], 1};
        }
        if (n > 1) std::sort(left, left + n);
        uint8_t new_left = 0, lost = 0;
        for (int k = 0; k < n;) {
          const uint32_t u = left[k].first;
          int removed = 0, added = 0;
          for (; k < n && left[k].first == u; ++k) ++(left[k].second < 0 ? removed : added);
          new_left += added != 0;
          if (expansion) expansion->internal.emplace_back(w, u);
          else {
            const StateRef uv = u < m.V && w < m.V ? full.next_ref(eng.root_ref_of(u), w) : StateRef{};
            lost += removed && eng.occ_ref(uv) == uint64_t(hits) * removed;
            dT_est += eng.support_delta(uv, int64_t(hits) * (added - removed));
          }
        }
        // Only the old predecessors surviving internal removals participate in the left boundary transfer.
        if (cs && w == src[0]) {
          const uint64_t occ = m.root_occ[w] - uint64_t(n_src - 1u) * hits;
          const uint32_t old = m.root_cs[w] - lost;
          dT_est += int64_t(cs) - (old - rem_cstar(old, occ, hits, cs));
        }
        if (cs && w == dst[0] && w < m.V) dT_est -= est_cap(cs, m.root_cs[w] - lost, eng.active_vocab_cnt);
        const int first_dst = start + ns;
        for (int k = first_dst; k < i; ++k) dst_freq[order[k].second - p] = {net, n_src, uint8_t(k - first_dst), new_left};
      }
    }

    GenWordFreq freq_of(uint32_t w) const {
      const auto* it = std::lower_bound(freq, freq + n_freq, w, [](GenWordFreq f, uint32_t x) { return f.word < x; });
      return it != freq + n_freq && it->word == w ? *it : GenWordFreq{};
    }

    bool local_right_count(uint32_t y, uint32_t t) const {
      if (full_local) return true;
      if (expansion && expansion->common_right) return true;
      if (!expansion && (t || shared_tail)) return false;
      const auto f = freq_of(y);
      // A boundary-only update cannot also account for votes inside either block.
      const bool in_block = f.n_src || f.net;
      return expansion ? in_block : !in_block;
    }
  };

  struct GenEdits {
    struct Hit { uint32_t doc, pos; };
    struct Event {
      uint32_t offset, doc;
      uint32_t pos() const { return offset & 0x7fffffffu; }
      int sign() const { return offset >> 31 ? -1 : 1; }
    };
    std::vector<Hit> hits;
    std::vector<uint32_t> words, starts;
    std::vector<Event> events;

    struct Change {
      uint32_t word, prev;
      int sign;
      bool operator<(const Change& b) const { return word != b.word ? word < b.word : prev < b.prev; }
    };
    std::vector<Change> votes;
    std::vector<std::pair<uint32_t, uint32_t>> vote_offsets;

    // Store negative document deltas and the global delta separately: a globally
    // cancelled bigram may still change support when one document is excluded.
    void build_base_votes() {
      std::vector<std::pair<uint32_t, Change>> input;
      input.reserve(events.size() * 2);
      for (auto e : events) {
        const uint32_t w = words[e.pos()], x = words[e.pos() - 1u], s = e.sign();
        input.push_back({kNone32, {w, x, int(s)}});
        input.push_back({e.doc, {w, x, -int(s)}});
      }
      std::sort(input.begin(), input.end());
      auto open = [&](uint32_t doc) {
        if (vote_offsets.empty() || vote_offsets.back().first != doc) vote_offsets.emplace_back(doc, votes.size());
      };
      for (size_t i = 0; i < input.size();) {
        const auto& key = input[i];
        auto [doc, c] = key;
        while (++i < input.size() && !(key < input[i])) c.sign += input[i].second.sign;
        if (!c.sign) continue;
        open(doc);
        votes.push_back(c);
      }
      open(kNone32);
    }

    void base_votes(uint32_t excluded, std::vector<Change>& out) const {
      const auto global = votes.begin() + vote_offsets.back().second;
      const auto it = std::lower_bound(vote_offsets.begin(), vote_offsets.end(), excluded,
          [](auto entry, uint32_t d) { return entry.first < d; });
      if (it->first != excluded) return out.assign(global, votes.end());
      const auto first = votes.begin() + it->second, last = votes.begin() + it[1].second;
      out.resize((votes.end() - global) + (last - first));
      std::merge(global, votes.end(), first, last, out.begin());
    }

    // Each edited block owns its predictions and the following gap up to the
    // next edit or the last affected n-gram. Prefixes are shared across close edits.
    void build(const CM& m, const GenRuleMeta& gm, const std::vector<Hit>& selected, uint32_t top, bool cache) {
      starts.reserve(selected.size());
      for (bool old : {true, false}) {
        if (old && gm.p == 1u && !gm.full_local) continue;
        const uint32_t horizon = !old && cache ? std::max(top, kCacheHorizon) : top;
        const uint32_t* seq = old ? gm.src : gm.dst;
        const uint32_t n = old ? gm.p : gm.q;
        uint32_t last = 0, available = 0;
        for (size_t j = 0; j < selected.size(); ++j) {
          const auto [doc, i] = selected[j];
          const size_t beg = m.doc_starts[doc] + 1;
          const bool fresh = !j || doc != selected[j - 1u].doc;
          if (fresh || i - last >= top) {
            words.push_back(kNone32);
            available = std::min(i, top);
            for (uint32_t k = available; k; --k) words.push_back(m.corpus_at(beg + i - k));
          }
          if (!old) starts.push_back(uint32_t(words.size()));
          const uint32_t end = i + gm.p;
          const bool same_doc_next = j + 1u < selected.size() && selected[j + 1u].doc == doc;
          const uint32_t next = same_doc_next ? selected[j + 1u].pos : uint32_t(m.doc_starts[doc + 1] - beg);
          const uint32_t gap = std::min(horizon, next - end), affected = n + std::min(gap, top);
          for (uint32_t k = 0; k < n + gap; ++k, ++available) {
            if (k < affected && (gm.full_local || available >= top))
              events.push_back({uint32_t(words.size()) | (old ? 0x80000000u : 0u), doc});
            words.push_back(k < n ? seq[k] : m.corpus_at(beg + end + k - n));
          }
          last = end;
        }
      }
      words.shrink_to_fit();
      events.shrink_to_fit();
      std::sort(events.begin(), events.end(), [&](Event a, Event b) {
        const uint32_t *x = words.data() + a.pos(), *y = words.data() + b.pos();
        for (ptrdiff_t k = 1; k <= top; ++k) {
          if (x[-k] != y[-k]) return x[-k] < y[-k];
          if (x[-k] == kNone32) break;
        }
        if (*x != *y) return *x < *y;
        if (a.sign() != b.sign()) return a.sign() < b.sign();
        return a.doc < b.doc;
      });
    }
  };

  struct GenIndex {
    std::vector<GenEdits> edits;
    std::vector<uint32_t> cid_to_gid;
    std::vector<GenRuleMeta> meta;
    std::unordered_map<uint64_t, typename GenRuleMeta::CommonLeft> common_left;
    std::vector<int16_t> subseq;
    std::vector<GenWordFreq> freq;
    std::vector<GenDstFreq> dst_freq;
    std::vector<StateRef> dst_suf;
    uint32_t n_gen = 0;
    bool expands_vocab = false;
    std::vector<uint32_t> head1;
    std::vector<uint64_t> s0_bits;
    RankBits stat_words;
    FlatMap<uint64_t> pair_tab;

    static inline uint64_t pair_key(uint32_t s0, uint32_t s1) { return (uint64_t(s0) << 32) | uint64_t(s1); }

    // Event preparation and streaming select the same source groups in the same order.
    template <typename Fn>
    void for_matches(const uint32_t* doc, uint32_t i, uint32_t n, Fn&& visit) const {
      const uint32_t w = doc[i];
      auto scan = [&](uint32_t slot) {
        while (slot) {
          const auto& gm = meta[slot - 1u];
          if (gm.p <= 2u || (gm.p <= n - i && std::equal(gm.src + 2u, gm.src + gm.p, doc + i + 2u)))
            visit(slot - 1u, gm);
          slot = gm.next_source;
        }
      };
      if (!head1.empty()) scan(head1[w]);
      if (!s0_bits.empty() && i + 1u < n && ((s0_bits[w >> 6] >> (w & 63u)) & 1u))
        scan(pair_tab.get(pair_key(w, doc[i + 1u])));
    }

    bool index_rules(const PerturbTurboBase& eng, const std::vector<const Rule*>& rules, const CandidateIndex& splits, int nt, bool cache) {
      const CM& m = eng.m;
      cid_to_gid.assign(rules.size(), UINT32_MAX);
      meta.clear();
      meta.reserve(std::count(splits.root.begin(), splits.root.end(), IdxT(0)));
      n_gen = 0u;
      expands_vocab = false;
      std::unordered_map<uint64_t, uint32_t> ov_leaders;
      std::vector<uint32_t> overlaps, ov_leader;
      size_t n_freq = 0, n_dst = 0, n_sub = 0, n_suf = 0;
      auto shared = [](const uint32_t* a, uint32_t na, const uint32_t* b, uint32_t nb, bool from_end) {
        const uint32_t lim = std::min(na, nb);
        uint32_t s = 0;
        while (s < lim && a[from_end ? na - 1u - s : s] == b[from_end ? nb - 1u - s : s]) ++s;
        return uint16_t(s);
      };
      for (size_t c = 0; c < rules.size(); ++c) {
        if (splits.root[c]) continue;
        const Rule& r = *rules[c];
        const uint32_t g = cid_to_gid[c] = n_gen++;
        auto& gm = meta.emplace_back();
        gm.src = r.from.ptr; gm.dst = r.to.ptr; gm.cid = uint32_t(c);
        gm.p = uint16_t(r.from.len); gm.q = uint16_t(r.to.len);
        gm.can_ov = r.can_overlap();
        gm.S_src = eng.walk_root(gm.src, gm.p);
        uint32_t ol = 0u;
        if (gm.can_ov) {
          auto [it, fresh] = ov_leaders.try_emplace(gm.source_key(), g);
          if (fresh) overlaps.push_back(g);
          ol = gm.leader = it->second;
        }
        ov_leader.push_back(ol);
        gm.V_eff = r.new_vocab;
        expands_vocab |= (gm.has_new_id = r.new_vocab > m.V);
        gm.shared_head = shared(gm.src, gm.p, gm.dst, gm.q, false);
        gm.shared_tail = shared(gm.src, gm.p, gm.dst, gm.q, true);
        if (cache && gm.p > 1u) n_sub += gm.sub_size();
        n_freq += gm.p + gm.q;
        n_dst += gm.q;
        n_suf += gm.suffix_count();
      }
      if (!n_gen) return false;
      // Count each self-overlapping source once, before targets split into coverage groups.
      parallel_for(overlaps.size(), nt, [&](size_t lo, size_t hi, int) {
        for (size_t i = lo; i < hi; ++i) {
          auto& gm = meta[overlaps[i]];
          gm.hits = uint32_t(m.nonoverlapping_count(*rules[gm.cid], eng.occ_ref(gm.S_src)));
        }
      });
      subseq.resize(n_sub);
      freq.resize(n_freq);
      dst_freq.resize(n_dst);
      dst_suf.resize(n_suf);
      common_left.clear();
      stat_words.bits.assign((size_t(m.V) + 63u) >> 6, 0ULL);
      uint32_t n_gen1 = 0, n_gen2 = 0;
      size_t off = 0, dst_off = 0, sub_off = 0, suf_off = 0;
      auto rank_a = [&](uint32_t a, uint32_t b) {
        return m.root_cs[a] != m.root_cs[b] ? m.root_cs[a] < m.root_cs[b] : a < b;
      };
      for (uint32_t g = 0; g < n_gen; ++g) {
        auto& gm = meta[g];
        gm.freq = freq.data() + off; gm.dst_freq = dst_freq.data() + dst_off;
        off += gm.p + gm.q; dst_off += gm.q;
        if (gm.q > 1u) { gm.dst_suf = dst_suf.data() + suf_off; suf_off += gm.suffix_count(); }
        if (cache && gm.p > 1u && gm.shared_head) { gm.subseq = subseq.data() + sub_off; sub_off += gm.sub_size(); }
        if (!gm.S_src) continue;
        const uint64_t occ = eng.occ_ref(gm.S_src);
        if (!gm.can_ov) gm.hits = uint32_t(occ);
        else if (ov_leader[g] != g) gm.hits = meta[ov_leader[g]].hits;
        if (gm.hits != occ) gm.ov_ratio = double(gm.hits) / double(occ);
        if (eng.top != UINT32_MAX) gm.full_local = gm.hits <= EditBudget::kLocal / EditBudget::stride(*rules[gm.cid], m.max_doc_len, eng.top);
        if (gm.p == 1u) ++n_gen1;
        else {
          ++n_gen2;
          for (uint32_t j = 0; j < gm.p; ++j) stat_words.bits.mut(gm.src[j] >> 6) |= 1ULL << (gm.src[j] & 63u);
        }
        if (gm.p == 1u && gm.q >= 2u && std::find(gm.dst, gm.dst + gm.q, gm.src[0]) != gm.dst + gm.q) {
          gm.expansion = std::make_unique<typename GenRuleMeta::Expansion>();
          gm.expansion->internal.reserve(gm.q - 1u);
          if (!gm.shared_head && gm.dst[0] < m.V && m.root_trans[gm.dst[0]]) {
            const auto [a, b] = rank_a(gm.src[0], gm.dst[0]) ? std::pair(gm.src[0], gm.dst[0]) : std::pair(gm.dst[0], gm.src[0]);
            gm.expansion->left = &common_left[pair_key(a, b)];
          }
        }
      }
      stat_words.index();
      if (n_gen1) head1.assign(m.V, 0u);
      if (n_gen2) {
        s0_bits.assign(stat_words.bits.size(), 0ULL);
        size_t cap = 64;
        while (cap < size_t(n_gen2) * 2u + 16u) cap <<= 1;
        pair_tab.init(uint32_t(cap));
      }
      std::unordered_map<uint64_t, uint32_t> cov_leaders;
      for (uint32_t g = 0; g < n_gen; ++g) {
        auto& gm = meta[g];
        if (!gm.S_src) continue;
        // Share coverage only when the targets replay the same right counts.
        const uint64_t key = gm.source_key() | (unsigned(gm.full_local) << 1) | bool(gm.expansion);
        gm.leader = cov_leaders.try_emplace(key, g).first->second;
        if (gm.leader != g) { gm.next_target = std::exchange(meta[gm.leader].next_target, g + 1u); continue; }
        const uint32_t w = gm.src[0];
        if (gm.p > 1u) s0_bits[w >> 6] |= 1ULL << (w & 63u);
        uint32_t& hd = gm.p == 1u ? head1[w] : pair_tab.upsert(pair_key(w, gm.src[1]));
        gm.next_source = std::exchange(hd, g + 1u);
      }
      const FastStats<false> full{m, nullptr, eng.n_states, eng.active_vocab_cnt};
      parallel_for(size_t(n_gen), worker_count(size_t(n_gen), nt), [&](size_t lo, size_t hi, int) {
        for (size_t g = lo; g < hi; ++g) {
          auto& gm = meta[g];
          if (!gm.S_src) continue;
          gm.build_freq(eng, full);
          if (gm.subseq) GenRuleMeta::build_subseq_diff(gm.src, gm.p, gm.dst, gm.q, gm.shared_head, gm.subseq);
          for (uint32_t s = 1; s <= gm.suffix_count() && gm.dst[gm.q - s] < m.V; ++s)
            if (!(gm.dst_suf[s - 1u] = eng.walk_root(gm.dst + (gm.q - s), s))) break;
          if (!gm.has_new_id) gm.dst_full = eng.walk_root(gm.dst, gm.q);
          if (gm.expansion) {
            if (!gm.shared_tail && gm.dst_suf[0])
              eng.common_followers_full(gm.S_src, gm.dst_suf[0], [&](uint32_t, const StateRef&, const StateRef&) { ++gm.expansion->common_right; });
          } else if (!gm.shared_tail) {
            const uint32_t sp = gm.src[gm.p - 1u], bq = gm.dst[gm.q - 1u];
            const StateRef r_sp = eng.root_ref_of(sp);
            const StateRef r_bq = (bq < m.V) ? eng.root_ref_of(bq) : StateRef{};
            eng.for_followers_full_slot(gm.S_src, [&](uint32_t y, uint64_t, const StateRef& dst_sy) {
              const uint64_t osy = uint64_t(eng.occ_ref(dst_sy));
              const StateRef dvy = full.next_ref(r_sp, y);
              if (dvy && uint64_t(eng.occ_ref(dvy)) <= osy) --gm.dT_est;
              if (bq >= m.V || !(r_bq && full.next_ref(r_bq, y))) ++gm.dT_est;
            });
          }
        }
      });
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

  static uint64_t bridge_bit(uint32_t y) { return 1ULL << ((y * 2654435761u) >> 26); }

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
      BridgeCounts value{};
    };
    std::vector<std::array<Cell, 4>> sets;
    BridgeBank() = default;
    explicit BridgeBank(size_t limit) : sets(limit) {}
    template <class Compute> inline BridgeDelta get(uint64_t hash, IdxT a, IdxT b, uint32_t m_dep, Compute&& compute) {
      // A cell only goes 0 -> writing -> Node3 id. Its payload is immutable after publication.
      constexpr IdxT writing = std::numeric_limits<IdxT>::max();
      for (uint32_t h : {uint32_t(hash), uint32_t(hash >> 32)}) {
        auto& set = sets[(uint64_t(h) * sets.size()) >> 32];
        for (auto& cell : set) {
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
      }
      return compute();
    }
  };

  struct BridgeMemo {
    BridgeBank* bank = nullptr;
    struct Entry {
      IdxT base = 0, source = 0;
      uint32_t depth = 0, cost = 0, doc = UINT32_MAX;
      BridgeCounts global{}, folded{};
    };
    struct Bucket { Entry recent, heavy; };
    struct T0Entry {
      uint32_t slot = 0, doc = UINT32_MAX;
      BridgeCounts folded{};
    };
    std::vector<Bucket> rows;
    T0Entry t0_cache[1024]{};
    const FirstBridge* first = nullptr;
    uint32_t doc = 0;
  };

  inline BridgeDelta fold_bridge_loo(
      const FastStats<true>& stats, IdxT a, IdxT b, uint32_t m_dep, BridgeDelta global_val, const ExclNode* na, const ExclNode* nb,
      uint32_t tok_a = UINT32_MAX, uint32_t tok_b = UINT32_MAX, uint64_t shared_bloom = UINT64_MAX) const {
    const bool b_has = (nb && nb->dead_head >= 0), a_exact = (na && na->len == m_dep);
    const bool a_has = na && (a_exact ? (na->cstar_head >= 0) : (na->dead_head >= 0));
    if (!b_has && !a_has) return global_val;
    const FastStats<false> full{m, nullptr, n_states, active_vocab_cnt};
    BridgeDelta val = global_val;
    auto in_bloom = [&](uint32_t y) { return (shared_bloom & bridge_bit(y)) != 0; };
    if (b_has) {
      for (int32_t e = nb->dead_head; e >= 0; e = stats.ex->dead_edges[size_t(e)].next) {
        const uint32_t y = stats.ex->dead_edges[size_t(e)].tok;
        const IdxT ay = in_bloom(y) ? r1_trans_flat(tok_a, a, y) : IdxT(0);
        if (!ay) continue;
        val.add(uint64_t(full.cstar(LinkT(m_dep), ay)), -1);
        if (!val.shared()) return val;
      }
    }
    if (a_has) {
      auto by_alive = [&](uint32_t y) { return in_bloom(y) && stats.alive(r1_trans_flat(tok_b, b, y)); };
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

  BridgeDelta bridge_delta(const FastStats<true>& stats, const StateRef& ar, const StateRef& br,
                           uint32_t m_dep, uint32_t cost, BridgeMemo& memo, const ExclNode* na) const {
    const IdxT a = ar.a, b = br.a;
    if (memo.rows.empty()) {
      size_t buckets = 1;
      const size_t limit = n_states > 12000000 ? 32768 : (memo.bank ? 4096 : 8192);
      while (buckets < n_states && buckets < limit) buckets *= 2;
      memo.rows.resize(buckets);
    }
    const uint64_t hash = mix64((uint64_t(a) << 32) ^ uint64_t(b) ^ (uint64_t(m_dep) * 0x9e3779b97f4a7c15ULL));
    auto& bucket = memo.rows[hash & (memo.rows.size() - 1)];
    auto match = [&](const auto& e) { return e.base == a && e.source == b && e.depth == m_dep; };
    auto& slot = match(bucket.heavy) ? bucket.heavy : bucket.recent;
    if (!match(slot)) {
      if (slot.cost > bucket.heavy.cost) bucket.heavy = slot;
      slot.cost = cost;
      slot.base = a; slot.source = b; slot.depth = m_dep; slot.doc = UINT32_MAX;
      auto compute = [&] {
        if (m_dep) return bridge_intersection<false>(FastStats<false>{m, nullptr, n_states, active_vocab_cnt}, ar, br, m_dep);
        BridgeDelta delta;
        common_followers_full(ar, br, [&](uint32_t, const StateRef& x, const StateRef& y) {
          delta.overlap(occ_ref(x), occ_ref(y), 1);
        });
        return delta;
      };
      slot.global = memo.bank ? memo.bank->get(hash, a, b, m_dep, compute) : compute();
    }
    if (slot.doc == memo.doc) return slot.folded;
    if (!slot.global.shared()) return {};
    slot.doc = memo.doc;
    if (m_dep) slot.folded = fold_bridge_loo(stats, a, b, m_dep, slot.global, na, stats.find_excl(b));
    else {
      // Depth zero keys the change to raw buckets when two preimages coalesce.
      BridgeDelta delta = slot.global;
      auto fold = [&](IdxT v, IdxT other, const ExclNode* nd, bool second) {
        if (!nd) return;
        stats.ex->for_raw_edges(size_t(nd - stats.ex->nodes.data()), [&](uint32_t z, uint32_t lost) {
          if (const IdxT dst = m.trans_flat(other, z)) {
            const auto alt = second ? stats.occ_root(dst) : m.occ_any(dst);
            const IdxT edge = m.trans_flat(v, z);
            const auto before = m.occ_any(edge);
            delta.overlap(before, alt, -1);
            delta.overlap(before - stats.ex->sub_cnt_m(m, edge, lost), alt, 1);
          }
        });
      };
      fold(a, b, na, false);
      fold(b, a, stats.find_excl(b), true);
      slot.folded = delta;
    }
    return slot.folded;
  }

  template <typename Emit> int64_t split_dc0(const CandidateIndex& splits, size_t cid, uint32_t common, Emit&& emit) const {
    const uint32_t* seq = splits.sequence(cid);
    const auto* freq = splits.freq(cid);
    const uint32_t cw = m.root_cs[splits.words[cid]];
    int64_t dT = -int64_t(cw) - common;
    for (uint32_t j = 0; j < splits.length(cid); ++j) {
      const int32_t dt = freq[j].dc0 + (j ? 0 : int32_t(cw - splits.prefix_ov[splits.offsets[cid]]));
      if (dt) { dT += dt; emit(seq[j], dt); }
    }
    return dT;
  }

  void prepare_contexts(CandidateIndex& splits, int n_threads) const {
    const FastStats<false> full{m, nullptr, n_states, active_vocab_cnt};
    splits.hot.resize(splits.size);
    splits.em_int1_bref.assign(splits.size, 1.0);
    const size_t n = splits.offsets.back();
    splits.piece_freq.resize(n);
    for (auto* v : {&splits.pair_dst, &splits.suffix_dst, &splits.prefix_dst}) v->assign(n, StateRef{});
    splits.pair_cnt_full.assign(n, -2);
    splits.first.assign(n, FirstBridge{});
    splits.t0_merge.assign(splits.size, MergeRowDelta{});
    const auto is_n3 = [](const StateRef& s) { return s.kind() == StateRef::Node3; };
    parallel_lpt2(splits.size, std::min(splits.size, size_t(n_threads) * 32), 64, n_threads, [&](size_t lo, size_t hi) {
      for (size_t c = lo; c < hi; ++c) {
        const IdxT rw = splits.root[c];
        if (!rw) continue;
        const StateRef source = ref_of(rw);
        const uint32_t start = splits.offsets[c], k = splits.length(c), w = splits.words[c];
        const uint32_t* seq = splits.sequence(c), a = seq[0], l = seq[k - 1u];
        auto* freq = splits.piece_freq.data() + start;
        SplitPiece::index(seq, k, freq);
        const bool ww = full.next_ref(source, w).valid(), wa = full.next_ref(source, a).valid();
        const StateRef rl = root_ref_of(l);
        // Redirect xw to xa first. Both ww and wa then supply the same la.
        freq[0].dc0 = int8_t(((ww || wa) && !full.next_ref(rl, a) && !full.next_ref(rl, w)) - ww - wa);
        StateRef pv = root_ref_of(a);
        splits.prefix_dst[start] = pv;
        for (uint32_t j = 1; j < k; ++j) {
          const uint32_t u = seq[j - 1u], v = seq[j];
          const StateRef ru = root_ref_of(u), pair = full.next_ref(ru, v);
          splits.pair_dst[start + j] = pair;
          splits.pair_cnt_full[start + j] = !pair ? -1 : (is_n3(pair) ? int32_t(full.cstar_ref(1, pair)) : -2);
          if (pair || (v == a && full.next_ref(ru, w)) ||
              (u == l && (v == a ? ww || wa : full.next_ref(source, v).valid()))) freq[j].dc0 = 0;
          pv = j == 1u ? pair : full.next_ref(pv, v);
          splits.prefix_dst[start + j] = pv;
        }
        uint32_t common = 0;
        for (uint32_t m_dep = 1; m_dep < k; ++m_dep) {
          const uint32_t slot = start + m_dep - 1u, pos = k - m_dep;
          const StateRef suffix = m_dep == 1u ? root_ref_of(seq[pos])
              : full.walk_ref(splits.pair_dst[start + pos + 1u], seq + pos + 2u, m_dep - 2u);
          if (!suffix) break;
          splits.suffix_dst[slot] = suffix;
          const bool bridge = is_n3(suffix) && is_n3(source);
          if (!bridge && m_dep != 1u) continue;
          auto& first = splits.first[slot];
          if (bridge) first.bloom = 0;
          BridgeDelta bd{};
          common_followers_full(suffix, source, [&](uint32_t y, const StateRef& dst, const StateRef&) {
            common += m_dep == 1u && y != w && y != a;
            if (!bridge) return;
            first.bloom |= bridge_bit(y);
            bd.add(full.cstar_ref(LinkT(m_dep), dst), +1);
          });
          first.counts = bd;
        }
        const StateRef fb = pv;
        splits.suffix_dst[start + k - 1u] = fb;
        auto& ch = splits.hot[c];
        if (is_n3(fb) && m.context_len(size_t(fb.a)) == k && is_n3(source)) {
          MergeRowDelta md{};
          common_followers_full(fb, source, [&](uint32_t, const StateRef& a_dst, const StateRef& w_dst) {
            const uint32_t c1 = uint32_t(full.cstar_ref(LinkT(k), a_dst)), c2 = uint32_t(full.cstar_ref(1, w_dst));
            if (!c1 || !c2) return;
            --md.db[Row::bucket(c1)];
            --md.db[Row::bucket(c2)];
            ++md.db[Row::bucket(c1 + c2)];
          });
          splits.t0_merge[c] = md;
          ch.flags |= CandHot::kT0MergeValid;
        }
        ch.w = w; ch.a0 = a; ch.a1 = seq[1]; ch.a_last = l;
        ch.len_b = uint16_t(k); ch.rw_cs = m.root_cs[w]; ch.rw_node = rw;
        ch.r_a0 = m.root_trans[a]; ch.r_last = m.root_trans[l]; ch.pair01 = splits.pair_dst[start + 1u];
        ch.rcs_a0 = m.root_cs[a]; ch.rcs_a1 = m.root_cs[ch.a1]; ch.first_slot = start;
        ch.exact_ov_a0 = splits.prefix_ov[start]; ch.exact_ov_a0a1 = splits.prefix_ov[start + 1u];
        ch.exact_dT_total = split_dc0(splits, c, common, [](uint32_t, int32_t) {});
        if (top != UINT32_MAX) {
          ch.raw_budget = CandHot::kRawWork * (m.total_tokens + uint64_t(k - 1u) * m.root_occ[w]);
          // The backward scan, forward walk and failed literal pieces stay below the work guard.
          if (2ULL * top + k < CandHot::kRawWork && freq[0].total == 1u) {
            ch.flags |= CandHot::kRawPrefix | (!fb ? CandHot::kRawUnique : 0u);
          }
        }
        if (l != a && ch.r_a0 && size_t(ch.r_a0) < n_states && (!ch.pair01 || is_n3(ch.pair01))) {
          Row r = full.node_cont_n3(ch.r_a0, 1u, nullptr).row;
          const uint32_t cnt = uint32_t(full.cstar_ref(1, ch.pair01));
          const uint32_t merged = cnt + ch.rw_cs - std::min({cnt, ch.rw_cs, ch.exact_ov_a0a1});
          r.merge_replace(cnt, 0u, merged);
          splits.em_int1_bref[c] = r.b_ref();
          if (r.total) ch.int1_aff = r.layer(merged, m.discounts.at(2u, Discounts::rbin(r.total)));
          ch.flags |= CandHot::kInt1Valid;
        }
        ch.ov_id = splits.ov_id[c];
        ch.ov_bloom = splits.ov_data[ch.ov_id].bloom;
        if (is_n3(rl)) {
          const auto ci_rl = full.node_cont_n3(rl.a, 1u, nullptr);
          ch.r_last_row = ci_rl.row; ch.r_last_deg = ci_rl.degree;
        }
      }
    });
  }


  // ---- [6.5] Right-Bridge Scoring ----
  // Callers may pass proven LOO==full flags (live ExclNodes keep full cstar unless d_cstar > 0).
  inline int exact_ov_at(
      const CandidateIndex& splits, const CandHot& ch, IdxT v_cur, uint32_t hk, uint32_t floor_v,
      uint32_t c_w_loo, uint32_t c_a_loo, const StateRef& dst_w_ref, const StateRef& dst_a_ref,
      uint32_t prev_w, uint32_t tok_a, bool cw_matches_full = false, bool ca_matches_full = false) const {
    const int ov_full = splits.lookup_ov(ch.ov_id, v_cur, ch.ov_bloom);
    if (ov_full <= 0 || (cw_matches_full && ca_matches_full)) return std::max(ov_full, 0);
    const FastStats<false> fst{m, nullptr, n_states, active_vocab_cnt};
    auto full_cs = [&](const StateRef& dr, uint32_t tok, bool use_r1) __attribute__((always_inline)) -> uint32_t {
      if (dr.kind() == StateRef::Node3) return m.flat_len(size_t(dr.a)) == LinkT(hk + 1u) ? m.node_cstar(size_t(dr.a)) : 1u;
      const IdxT df = (use_r1 && prev_w < m.V && v_cur == m.root_trans[prev_w]) ? r1_trans_flat(prev_w, v_cur, tok) : m.trans_flat(v_cur, tok);
      return df ? uint32_t(fst.cstar(LinkT(hk), df)) : 0u;
    };
    const uint32_t cw_f = cw_matches_full ? c_w_loo : full_cs(dst_w_ref, ch.w, false);
    const uint32_t ca_f = ca_matches_full ? c_a_loo : full_cs(dst_a_ref, tok_a, floor_v == 0u || hk == 1u);
    if (cw_f == c_w_loo && ca_f == c_a_loo) return ov_full;
    if (cw_f > 0 && ca_f > 0) {
      const int est = int(std::round(double(ov_full) * (double(c_w_loo) / double(cw_f)) * (double(c_a_loo) / double(ca_f))));
      const int lo_b = std::max(0, ov_full - int(cw_f - c_w_loo) - int(ca_f - c_a_loo));
      return std::max(lo_b, std::min({int(c_w_loo), int(c_a_loo), ov_full, est}));
    }
    return 0;
  }

  [[gnu::always_inline]] static inline uint64_t base_tot_for_cand(const CandHot& ch, bool alive, uint64_t tot_c) {
    if (alive) if (const int64_t tn = int64_t(tot_c) + ch.exact_dT_total; tn > 0) return uint64_t(tn);
    return tot_c;
  }

  [[gnu::always_inline]] static inline bool try_get_int1_fast(
      const CandHot& ch, uint32_t source_cs, const ExclNode* pair_corr, const ExclNode* nd_ra0, Affine& out_lay) {
    if ((ch.flags & CandHot::kInt1Valid) && source_cs == ch.rw_cs && !nd_ra0 && !pair_corr) {
      out_lay = ch.int1_aff;
      return true;
    }
    return false;
  }

  // `row_clamped`/`row_dst` (from a row_layer call at this j) let the first level reuse its identical transition lookup.
  inline void walk_j_interval(
      const FastStats<true>& stats, Affine& chain, const StateRef& dst, uint32_t hi, uint32_t floor_v, uint32_t j_idx,
      uint32_t piece, bool pair_alive, bool hop_hit, double* out_bref = nullptr,
      const StateRef* row_clamped = nullptr, const StateRef* row_dst = nullptr) const {
    if (j_idx >= top || floor_v >= top - 1u - j_idx) return;
    const uint32_t stop = floor_v + j_idx;
    uint32_t end = std::min(hi, top - 1u - j_idx) + j_idx;
    StateRef v = (dst.kind() == StateRef::Node3) ? StateRef::make_node3(m.clamp_len_flat(dst.a, end)) : dst;
    bool reuse_first = row_clamped && row_dst && row_clamped->kind() == StateRef::Node3 &&
                       v.kind() == StateRef::Node3 && v.a == row_clamped->a;
    while (end > stop) {
      const IdxT below_id = (v.kind() == StateRef::Node3) ? static_cast<IdxT>(m.node_link(size_t(v.a))) : IdxT(0);
      const uint32_t lo = below_id ? std::max(m.context_len(size_t(below_id)), stop) : stop;
      const bool hit = pair_alive && (reuse_first ? row_dst->valid() : (v && stats.next_ref(v, piece, nullptr).valid()));
      reuse_first = false;
      const uint32_t d_eff = (v ? stats.node_cont_degree(v, end) : 0u) + uint32_t(hop_hit && !hit);
      append_unif_interval(chain, out_bref, d_eff, hit || hop_hit, lo + 1u, end);
      end = lo;
      v = StateRef::make_node3(below_id);
    }
  }

  struct CurStep {
    IdxT v = 0;
    uint32_t k = 0, floor = 0, deg = 0, cw = 0, par_cs = 0;
    Row row{};
    uint32_t target_vi = UINT32_MAX;
    bool hit_w = false, longest = false, only_w = false;
  };

  struct CurStepCache {
    static constexpr uint32_t kCapacity = 16;
    CurStep s[kCapacity]{};
    Edge left[kCapacity]{};
    uint32_t n = 0;
    uint32_t left_eq_mask = 0;  // Bit i: left[i]'s LOO count provably equals the full-model count (see matches_full_cstar).
    bool complete = false;
  };

  // Live ExclNodes store the model's own len/cstar (adjusted only when dead or d_cstar > 0), so without an
  // ExclNode LOO cstar_ref matches the full-model count trivially, and otherwise checking doc-local fields suffices.
  [[gnu::always_inline]] inline bool matches_full_cstar(const StateRef& dst, const ExclNode* nd, uint32_t depth) const {
    if (dst.kind() != StateRef::Node3) return false;
    if (!nd) return true;
    return !nd->dead && (size_t(nd->len) != size_t(depth) + 1u || !nd->d_cstar);
  }

  struct BridgeArgs {
    StateRef wc_ref;
    uint32_t m_dep, z, wdeg;
    bool wz_alive;
    BridgeMemo& memo;
    const CandHot* t0;
    uint32_t rw_vi, rlast_vi;
    double* out_bref;
    bool force_edge_zero = false;

    uint32_t first_slot() const { return t0->first_slot + m_dep - 1u; }
  };

  inline BridgeDelta bridge_first(const FastStats<true>& stats, IdxT a, const ExclNode* na, const BridgeArgs& ba) const {
    const uint32_t d = ba.m_dep, slot = ba.first_slot();
    const auto& first = ba.memo.first[slot];
    const BridgeDelta gv = first.counts;
    if (!gv.shared()) return gv;
    const IdxT b = ba.wc_ref.a;
    const ExclNode* nb = ba.rw_vi != UINT32_MAX ? &stats.ex->nodes[ba.rw_vi] : nullptr;
    if (!(nb && nb->dead_head >= 0) && !(na && (na->len == d ? na->cstar_head : na->dead_head) >= 0)) return gv;
    auto& te = ba.memo.t0_cache[slot & 1023u];
    const uint32_t doc = ba.memo.doc;
    if (te.doc != doc || te.slot != slot) {
      const uint32_t tok_a = d == 1u ? ba.t0->a_last : UINT32_MAX;
      te = {slot, doc, fold_bridge_loo(stats, a, b, d, gv, na, nb, tok_a, ba.t0->w, first.bloom)};
    }
    return te.folded;
  }

  [[gnu::always_inline]] inline Affine score_bridged(Row& r, uint32_t wdeg, const BridgeDelta& bd, uint32_t cs0, uint32_t order, bool wz_alive, double* out_bref) const {
    if (wdeg) r.apply_bridge(wdeg, bd);
    return r.scored(cs0 + uint32_t(wz_alive), m.discounts, order, out_bref);
  }

  [[gnu::always_inline]] inline Affine finish_bridge_n3_impl(
      const FastStats<true>& stats, const StateRef& bnd, const ContInfo& ci, const Edge& ed, const ExclNode* na, const BridgeArgs& ba) const {
    const uint32_t cs0 = ed.count;
    Row r = ci.row;
    BridgeDelta bd{};
    if (ba.wdeg && ci.row.total) {
      auto add_shared_z = [&]() { if (cs0 && ba.wz_alive) bd.add(cs0, +1); };
      auto add_wc_follower = [&](uint32_t yw) __attribute__((always_inline)) {
        if (yw >= m.V) return;
        if (const uint32_t x = (yw == ba.z) ? cs0 : stats.edge(bnd, ba.m_dep, yw, true).count) bd.add(x, +1);
      };
      const auto wk = ba.wc_ref.kind();
      if ((ba.wdeg == 1 && ba.wz_alive) || (ci.degree == 1 && cs0)) {
        add_shared_z();
      } else if (wk == StateRef::Leaf) {
        const size_t pw = size_t(ba.wc_ref.a), p1w = pw + 1;
        if (stats.live_leaf(pw) && p1w < m.corpus_len && stats.live_leaf(p1w)) add_wc_follower(m.corpus_at(p1w));
      } else if (wk != StateRef::Node3) {
        bd = bridge_intersection<true>(stats, bnd, ba.wc_ref, ba.m_dep);
      } else if (ba.t0) {
        bd = bridge_first(stats, bnd.a, na, ba);
      } else if (m.node_is_inline(size_t(ba.wc_ref.a))) {
        if (stats.alive(m.node_inline_dst(size_t(ba.wc_ref.a)))) add_wc_follower(m.node_inline_tok(size_t(ba.wc_ref.a)));
      } else {
        const uint32_t da = m.deg_non_sep(bnd.a), db = m.deg_non_sep(ba.wc_ref.a), cost = std::min(da, db);
        if (cost > 8u) {
          bd = bridge_delta(stats, bnd, ba.wc_ref, ba.m_dep, cost, ba.memo, na);
        } else {
          const bool from_a = da <= db;
          SortedCursor cursor(*this, from_a ? ba.wc_ref : bnd);
          m.for_non_sep_edges(from_a ? bnd.a : ba.wc_ref.a, [&](uint32_t y, IdxT dst) {
            if (y == ba.z) { add_shared_z(); return; }
            const StateRef other = cursor.advance_sorted(y);
            // The continuation count always comes from the suffix row (bnd); the w row only gates liveness.
            if (!other || !(from_a ? stats.alive_ref(other) : stats.alive(dst))) return;
            const ExclNode* nd = nullptr;
            const StateRef live = from_a ? stats.live_dst(dst, &nd) : stats.live_ref(other, &nd);
            if (live) bd.add(stats.cstar_ref(LinkT(ba.m_dep), live, nd), +1);
          });
        }
      }
    }
    return score_bridged(r, ba.wdeg, bd, cs0, ba.m_dep + 1u, ba.wz_alive, ba.out_bref);
  }

  [[gnu::always_inline]] inline Affine empty_bridge_aff(uint32_t m_dep, uint32_t wdeg, bool wz_alive, double* out_bref) const {
    if (out_bref) *out_bref = wdeg ? 0.5 : 1.0;
    if (!wdeg) return {};
    const double d0 = m.discounts.at(m_dep + 1u, Discounts::rbin(wdeg))[0];
    return {wz_alive ? (1.0 - d0) / double(wdeg) : 0.0, d0};
  }

  [[gnu::always_inline]] inline Affine del_bridge_ref(
      const FastStats<true>& stats, const StateRef& bnd, const BridgeArgs& ba, StateRef& next, bool full_advance = false) const {
    const uint32_t m_dep = ba.m_dep, z = ba.z, wdeg = ba.wdeg;
    const bool wz_alive = ba.wz_alive, force_edge_zero = ba.force_edge_zero;
    double* const out_bref = ba.out_bref;
    auto empty_bridge = [&]() -> Affine {
      next = {};
      return empty_bridge_aff(m_dep, wdeg, wz_alive, out_bref);
    };
    if (!bnd) return empty_bridge();
    auto wc_has = [&](uint32_t y) -> bool {
      return (y == z) ? wz_alive : (ba.wc_ref && stats.next_ref(ba.wc_ref, y).valid());
    };
    auto finish_single = [&](Row r, uint32_t y_only, uint32_t x_only, uint32_t cs0, const StateRef& adv_dst) -> Affine {
      next = adv_dst;
      BridgeDelta bd{};
      if (wdeg && x_only && y_only < m.V && wc_has(y_only)) bd.add(x_only, +1);
      return score_bridged(r, wdeg, bd, cs0, m_dep + 1u, wz_alive, out_bref);
    };
    if (bnd.kind() == StateRef::Leaf) {
      const size_t p1 = size_t(bnd.a) + 1;
      const uint32_t nxt = (p1 < m.corpus_len) ? m.corpus_at(p1) : m.V;
      if (nxt >= m.V) return empty_bridge();
      const bool p1_live = stats.live_leaf(p1), hit_z = !force_edge_zero && nxt == z && p1_live;
      const uint32_t x_only = uint32_t(p1_live && p1 != size_t(m_dep));
      return finish_single(Row{1u, {1u, 0u, 0u}}, nxt, x_only, hit_z ? x_only : 0u, hit_z ? StateRef::make_leaf(p1) : StateRef{});
    }
    if (bnd.kind() == StateRef::Pair2) {
      const size_t pa = size_t(bnd.a), pb = size_t(bnd.b), dep = size_t(m_dep);
      const ContInfo ci = stats.node_cont(bnd, m_dep);
      if (!ci.degree) return empty_bridge();
      const Edge ed = force_edge_zero ? Edge{} : stats.edge(bnd, m_dep, z);
      next = ed.dst;
      Row r = ci.row;
      BridgeDelta bd{};
      if (wdeg) {
        auto tok_at = [&](size_t p) { return (p + 1 < m.corpus_len) ? m.corpus_at(p + 1) : m.V; };
        const uint32_t ya = tok_at(pa), yb = tok_at(pb);
        const bool is_exact = pa < dep || pb < dep || m.corpus_at(pa - dep) != m.corpus_at(pb - dep);
        const bool la1 = ya < m.V && stats.live_leaf(pa + 1), lb1 = yb < m.V && stats.live_leaf(pb + 1);
        auto add_if_shared = [&](bool ok, uint32_t y, uint32_t x) { if (ok && x && wc_has(y)) bd.add(x, +1); };
        if (!is_exact) {
          add_if_shared(la1, ya, 1u);
          add_if_shared(lb1 && yb != ya, yb, 1u);
        } else if (ya == yb) {
          const size_t p = la1 ? pa : pb;
          add_if_shared(la1 || lb1, ya, (la1 && lb1) ? r.total : uint32_t(p + 1 != dep));
        } else if (r.total) {
          add_if_shared(la1 && pa + 1 != dep, ya, 1u);
          add_if_shared(lb1 && pb + 1 != dep, yb, 1u);
        }
      }
      return score_bridged(r, wdeg, bd, ed.count, m_dep + 1u, wz_alive, out_bref);
    }
    const bool root = ba.t0 && m_dep == 1u;
    const ExclNode* na = root ? (ba.rlast_vi == UINT32_MAX ? nullptr : &stats.ex->nodes[ba.rlast_vi]) : stats.find_excl(bnd.a);
    const ContInfo ci = root && !na && ba.t0->r_last_deg ? ContInfo{ba.t0->r_last_row, ba.t0->r_last_deg}
                                                             : stats.node_cont_n3(bnd.a, m_dep, na);
    if (ci.row.total && ci.degree == 1u && m.node_is_inline(size_t(bnd.a))) {
      const uint32_t y_only = m.node_inline_tok(size_t(bnd.a));
      const IdxT dst_only = m.node_inline_dst(size_t(bnd.a));
      const uint32_t x_only = (size_t(dst_only) >= m.leaf_base && m.leaf_pos_of(dst_only) == size_t(m_dep)) ? 0u : ci.row.total;
      const StateRef adv_dst = (!force_edge_zero && y_only == z) ? stats.live_dst(dst_only) : StateRef{};
      return finish_single(ci.row, y_only, x_only, adv_dst ? x_only : 0u, adv_dst);
    }
    Edge ed{};
    // In the t=0 scan z is a raw follower of w, so any suffix->z is shared, even if LOO removes w->z.
    if (ci.row.total && !force_edge_zero && (!ba.t0 || (ba.memo.first[ba.first_slot()].bloom & bridge_bit(z)))) {
      ed = root ? stats.edge_r1(ba.t0->a_last, bnd.a, m_dep, z) : stats.edge(bnd, m_dep, z);
    }
    // A long suffix still follows a live edge when its continuation row contributes no score.
    next = full_advance && !ci.row.total ? stats.next_ref(bnd, z) : ed.dst;
    return finish_bridge_n3_impl(stats, bnd, ci, ed, na, ba);
  }

  // ---- [6.6] LooCtx, Candidate Preparation & Worker Reduction ----

  struct SlotStore {
    static constexpr uint32_t kInlineBit = 0x80000000u;
    bool c32 = false;
    BigVec<uint32_t> s32;
    BigVec<uint64_t> s64;
    void resize(size_t n, bool compact) { c32 = compact; if (c32) s32.resize(n); else s64.resize(n); }
    template <typename Fn> inline void for_data(Fn&& fn) { if (c32) fn(s32.data()); else fn(s64.data()); }
    [[gnu::always_inline]] inline void set(size_t i, uint64_t es) {
      if (!c32) { s64[i] = es; return; }
      const uint32_t inl = (es & CM::kInlineSlotFlag) ? kInlineBit : 0u;
      s32[i] = es == UINT64_MAX ? UINT32_MAX : (inl | uint32_t(es & ~CM::kInlineSlotFlag));
    }
    [[gnu::always_inline]] inline uint64_t get(size_t i) const {
      if (!c32) return s64[i];
      const uint32_t pe = s32[i];
      return pe == UINT32_MAX ? UINT64_MAX : (((pe & kInlineBit) ? CM::kInlineSlotFlag : 0ULL) | uint64_t(pe & ~kInlineBit));
    }
  };

  struct SparseEdgeMap {
    static constexpr size_t kShards = 16;
    static constexpr unsigned kKindShift = 62u;
    static constexpr uint64_t kSlotMask = (1ULL << kKindShift) - 1ULL, kMiss = UINT64_MAX;
    struct Entry { IdxT v; uint32_t tok; uint64_t val; };
    struct Shard { BigVec<uint64_t> keys, values; size_t mask = 0; } shards[kShards];
    uint64_t radix = 0, key_mask = 0;
    unsigned key_bits = 0;

    // The shard carries the low row bits. Keep zero for empty and leave two bits for the kind.
    inline uint64_t key(IdxT v, uint32_t tok) const { return uint64_t(v / kShards) * radix + tok + 1; }
    void init(size_t states, uint32_t V) {
      radix = uint64_t(V) + 1;
      key_bits = 0;
      for (uint64_t hi = ((states - 1) / kShards + 1) * radix; hi; hi >>= 1) ++key_bits;
      key_mask = (1ULL << key_bits) - 1;
    }
    // Store the kind in the top bits and lift the slot above the key bits; fall back to a side array when slots do not fit.
    inline uint64_t inline_entry(uint64_t val, uint64_t k) const { return (val & ~kSlotMask) | ((val & kSlotMask) << key_bits) | k; }
    inline uint64_t inline_value(uint64_t entry) const { return (entry & ~kSlotMask) | ((entry & kSlotMask) >> key_bits); }
    void build(size_t sh, const std::vector<Entry>& it, size_t slots) {
      if (it.empty()) return;
      auto& t = shards[sh];
      size_t cap = 32;
      while (cap < it.size() * 5 / 2 + 8) cap <<= 1;
      t.mask = cap - 1;
      t.keys.assign(cap, 0);
      if (slots - 1 > (kSlotMask >> key_bits)) t.values.resize(cap);
      for (const auto& e : it) {
        const uint64_t k = key(e.v, e.tok);
        size_t i = size_t(mix64(k)) & t.mask;
        while (t.keys[i]) i = (i + 1) & t.mask;
        t.keys[i] = t.values.empty() ? inline_entry(e.val, k) : k;
        if (!t.values.empty()) t.values[i] = e.val;
      }
    }
    [[gnu::always_inline]] inline uint64_t find(IdxT v, uint32_t tok) const {
      const auto& t = shards[size_t(v) & (kShards - 1)];
      if (!t.mask || tok >= radix) return kMiss;
      const uint64_t k = key(v, tok);
      for (size_t i = size_t(mix64(k)) & t.mask; ; i = (i + 1) & t.mask) {
        const uint64_t entry = t.keys[i];
        if (!entry) return kMiss;
        if ((entry & key_mask) == k) return t.values.empty() ? inline_value(entry) : t.values[i];
      }
    }
  };

  // Staging buffer for deep-left contexts (one per edge-balanced chunk, packed in chunk order).
  struct LHChunkBuf {
    BigVec<IdxT> v;
    BigVec<uint32_t> w;
    void reserve(size_t n) { v.reserve(n); w.reserve(n); }
    inline void push(IdxT vv, uint32_t ww) { v.push_back(vv); w.push_back(ww); }
    void release() { free_vec(v); free_vec(w); }
  };

  struct FirstWords {
    std::vector<uint64_t> keys;
    std::vector<uint32_t> offsets;
    std::vector<Empirical::HistEntry> bins;
    std::vector<double> denominators;

    void index(uint32_t V) {
      std::sort(keys.begin(), keys.end());
      offsets.assign(size_t(V) + 1, 0);
      for (size_t i = 0, j; i < keys.size() && keys[i] != UINT64_MAX; i = j) {
        for (j = i + 1; j < keys.size() && keys[j] == keys[i]; ++j) {}
        ++offsets[(keys[i] >> 32) + 1];
        bins.push_back({uint32_t(keys[i]), uint32_t(j - i)});
      }
      std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
      free_vec(keys);
    }

    static double loss(int64_t count, int64_t delta, uint32_t v = 1, uint32_t extra = 0) {
      const int64_t after = count + delta;
      // A negative provisional count implies a match in this document; correction supplies its fold.
      if (after < 0) return 0.0;
      return -Empirical::ln_diff(count + kUnigramEps * v, after + kUnigramEps * (v + extra),
                               double(delta) + kUnigramEps * extra) * kInvLn2;
    }

    double total(uint32_t w, int64_t delta) const {
      double sum = 0.0;
      for (uint32_t j = offsets[w]; j < offsets[w + 1]; ++j) sum += bins[j].freq * loss(bins[j].val, delta);
      return sum;
    }

    static double correction(int64_t count, int64_t net, uint64_t hits, uint32_t excluded, bool covered,
                             uint32_t v = 1, uint32_t extra = 0) {
      if ((!net && !extra) || (!covered && (!net || !excluded))) return 0.0;
      const int64_t delta = net * int64_t(hits);
      return (covered ? 0.0 : loss(count, delta - net * excluded, v, extra)) - loss(count, delta, v, extra);
    }
  };

  struct CandAuxF {
    BaseWordGradD covered_den;
    double emp_correction = 0.0, dlost_bits = 0.0;
  };

  struct GenWordCover {
    BaseWordGradD mass;
    BaseZeroAcc zero;
    void merge(const GenWordCover& other) {
      mass.merge(other.mass);
      zero.merge(other.zero);
    }
  };

  struct GenMoments {
    std::unordered_map<uint32_t, GenWordCover> covered;
    BaseWordGradD excluded_doc;
    uint64_t occ[2]{};
  };

  struct LooCtx {
    CandidateIndex splits;
    GenIndex gen;
    const std::vector<const Rule*>& rules;
    size_t n_cands, nd, M, lbase;
    int nt;
    FastStats<false> full_st;
    BigVec<uint32_t> block_doc;
    RankBits n3_rb, repeated;
    ZeroBuf<uint32_t> full_folds;
    size_t E_n3 = 0, E_p2 = 0, E_leaf = 0;
    ZeroBuf<RowGradF> row_grad;
    uint32_t dense_hot_occ = UINT32_MAX;
    ZeroBuf<RowGradD> hi_row_grad;
    ZeroBuf<EdgeSlot12> n3_edge_slot;
    ZeroBuf<EdgeSlotD> hi_n3_slot;
    ZeroBuf<uint16_t> p2_slot0, p2_slot1, leaf_edge_alpha, alpha_by_start;
    // With a cached mode-2 rep, settle's per-start alphas alias its w32 slots (moved here after scan, saves a u16 array).
    ZeroBuf<uint32_t> alpha_by_start_w32;
    uint8_t alpha_src = 0;  // 0: own alpha_by_start; 1: input.nodes.lo16; 2: input.nodes.w32 (low 16 bits)
    inline uint16_t* scan_alpha_u16() { return alpha_src == 1 ? input.nodes.lo16.data() : (alpha_src == 0 ? alpha_by_start.data() : nullptr); }
    inline uint32_t* scan_alpha_w32() { return alpha_src == 2 ? input.nodes.w32.data() : nullptr; }
    inline uint16_t alpha_slot(size_t s) const { return alpha_by_start_w32.empty() ? alpha_by_start[s] : uint16_t(alpha_by_start_w32[s]); }
    inline void prefetch_alpha(size_t s) const {
      if (!alpha_by_start_w32.empty()) __builtin_prefetch(alpha_by_start_w32.data() + s, 0, 1);
      else __builtin_prefetch(alpha_by_start.data() + s, 0, 1);
    }
    typename CM::Positions input;
    std::vector<TTASLock> row_locks, edge_locks, caux_locks;
    std::vector<uint32_t> doc_order, base_lost, cand_owner, cid_order;
    std::vector<uint32_t> held_occ;
    bool compact_es32 = false, sparse_mode = false, use_cache = false;
    BigVec<uint64_t> left1_off, left_hot_off;
    BigVec<uint32_t> left1_x;
    BigVec<IdxT> left_hot_v;
    std::vector<uint32_t> wfp_off, wfp_vals;  // Per-word first-piece lists (multi-split words only).
    SlotStore left1_es;
    BigVec<uint64_t> gen_left_off;
    BigVec<GenLeftHit> gen_boundaries;
    std::vector<GenMoments> gen_moments;
    std::vector<double> R1_Z, R2_Z;
    ContinuationPrior prior{};
    std::vector<ContinuationPrior> gen_loc_prior;
    std::vector<CandAuxF> caux;
    FirstWords first;
    std::vector<BaseZeroAcc> base_zero;
    std::vector<BaseWordGradD> g_base_num;
    std::vector<uint64_t> cand_w_bits, act_base_bits;
    RankBits act_row_rb;
    BigVec<uint64_t> act_v2_bits;
    SparseEdgeMap sparse_edges;
    BigVec<IdxT> p2_dst_sparse;
    double sum_R1_Z = 0.0, sum_R2_Z = 0.0, avg_invZ0 = 0.0;
    LooCtx(const PerturbTurboBase& e, const std::vector<const Rule*>& rules, bool cache, size_t batch_size)
        : splits(e.m, rules), rules(rules), n_cands(rules.size()), nd(e.m.doc_starts.size() - 1), M(e.m.corpus_len), lbase(e.m.leaf_base),
          nt(worker_count(nd, e.m.threads)), full_st{e.m, nullptr, e.n_states, e.active_vocab_cnt},
          compact_es32((e.E_out < (1ULL << 31)) && (e.n_states < (1ULL << 31))),
          sparse_mode((e.n_states >= 4096) && (batch_size * 24 < size_t(e.m.V))),
          use_cache(cache) {}

    void merge_doc(uint32_t cid, uint32_t d, const DocGain& local, double empirical) {
      caux[cid].covered_den.merge(local.covered_den);
      caux[cid].emp_correction += empirical;
      cand_owner[cid] = merge_doc_owner(cand_owner[cid], d);
    }
  };

  template <typename LoT, typename HiT>
  static inline HiT read_tagged(bool sparse, size_t k, const ZeroBuf<LoT>& lo, const ZeroBuf<HiT>& hi) {
    if (sparse) return hi[k];
    const LoT& s = lo[k];
    return __builtin_expect(s.is_hi(), 0) ? hi[s.hi_idx()] : HiT::from_lo(s);
  }

  template <typename V> static inline void free_vec(V& v) { std::decay_t<V>().swap(v); }

  template <typename... V> static inline void release_all(V&... vecs) { (free_vec(vecs), ...); }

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
    if (nt <= 1 || n_keys < 4096u) {
      const size_t tot = scan_range(0, n_keys);
      off[n_keys] = uint64_t(tot);
      return tot;
    }
    const int ntw = worker_count(n_keys, nt);
    std::vector<size_t> seg(static_cast<size_t>(ntw) + 1, 0);
    parallel_for(n_keys, ntw, [&](size_t lo, size_t hi, int tid) { seg[size_t(tid) + 1] = scan_range(lo, hi); });
    std::partial_sum(seg.begin(), seg.end(), seg.begin());
    parallel_for(n_keys, ntw, [&](size_t lo, size_t hi, int tid) {
      const uint64_t base = uint64_t(seg[size_t(tid)]);
      if (!base) return;
      for (size_t t = 0; t <= ntb; ++t) {
        uint64_t* p = t < ntb ? tcnt[t].data() : off.data();
        for (size_t k = lo; k < hi; ++k) p[k] += base;
      }
    });
    const size_t tot = seg.back();
    off[n_keys] = uint64_t(tot);
    return tot;
  }

  // After prefix_sum_tcnt, scatter each thread bucket's items to its key offsets (in worker order) and free it.
  template <typename Sel, typename KeyOf, typename Emit>
  static void scatter_tcnt(std::vector<std::vector<uint64_t>>& tcnt, size_t n, Sel&& sel, KeyOf&& key_of, Emit&& emit) {
    parallel_for(n, int(n), [&](size_t t0, size_t t1, int) {
      for (size_t t = t0; t < t1; ++t) {
        uint64_t* cur = tcnt[t].data();
        auto* items = sel(t);
        for (const auto& it : *items) emit(size_t(cur[key_of(it)]++), it);
        free_vec(*items);
      }
    });
  }

  // Order indices 0..n (with key >= min_key) by descending key: parallel counting sort for small integer keys
  // plus a sorted overflow bucket for larger keys. Ties follow ascending shard/index order.
  template <typename KeyFn>
  static void parallel_bucket_sort_desc(size_t n, int nt, uint64_t min_key, KeyFn&& key_fn, std::vector<uint32_t>& out) {
    constexpr uint32_t kHist = 4096u;
    auto desc = [&](uint32_t a, uint32_t b) { return key_fn(a) > key_fn(b); };
    if (nt <= 1 || n < 16384u) {
      out.clear();
      out.reserve(n);
      for (size_t i = 0; i < n; ++i) if (key_fn(i) >= min_key) out.push_back(uint32_t(i));
      std::sort(out.begin(), out.end(), desc);
      return;
    }
    const int ntw = worker_count(n, nt);
    // The prefix sum also reads tail shards skipped by parallel_for.
    std::vector<std::array<uint32_t, kHist>> hist(static_cast<size_t>(ntw));
    std::vector<std::vector<uint32_t>> big(static_cast<size_t>(ntw));
    parallel_for(n, ntw, [&](size_t lo, size_t hi, int tid) {
      auto& h = hist[size_t(tid)];
      auto& bg = big[size_t(tid)];
      for (size_t i = lo; i < hi; ++i) {
        const uint64_t k = key_fn(i);
        if (k < min_key) continue;
        if (k < kHist) ++h[size_t(k)];
        else bg.push_back(uint32_t(i));
      }
    });
    std::vector<uint32_t> all_big;
    for (const auto& bg : big) all_big.insert(all_big.end(), bg.begin(), bg.end());
    std::sort(all_big.begin(), all_big.end(), [&](uint32_t a, uint32_t b) {
      const uint64_t ka = key_fn(a), kb = key_fn(b);
      return ka != kb ? ka > kb : a < b;
    });
    size_t tot = all_big.size();
    for (int k = int(kHist) - 1; k >= int(min_key); --k)
      for (auto& h : hist) tot += std::exchange(h[size_t(k)], uint32_t(tot));
    out.resize(tot);
    std::copy(all_big.begin(), all_big.end(), out.begin());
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
    const size_t span = n_states > 1 ? n_states - 1 : 0;
    for (int t = 1; t < nb; ++t) {
      if (!span || !E_out) { sp[size_t(t)] = 1 + (span * size_t(t)) / size_t(nb); continue; }
      const uint64_t tgt = (uint64_t(E_out) * uint64_t(t)) / uint64_t(nb);
      size_t lo = 1, hi = n_states;
      while (lo < hi) {
        const size_t mid = lo + ((hi - lo) >> 1);
        if (m.eoff(mid) < tgt) lo = mid + 1;
        else hi = mid;
      }
      sp[size_t(t)] = std::max(sp[size_t(t - 1)], lo);
    }
    return sp;
  }

  // Sorted tokens captured in one pass over a node's (strictly ascending) edges; spills to a vector above kCap.
  struct SortedTokList {
    static constexpr size_t kCap = 256;
    uint32_t tok[kCap];
    size_t n = 0;
    std::vector<uint32_t> big;
    inline void clear() { n = 0; big.clear(); }
    inline bool empty() const { return !n && big.empty(); }
    inline void add(uint32_t t) {
      if (!big.empty()) { big.push_back(t); return; }
      if (n < kCap) { tok[n++] = t; return; }
      big.reserve(kCap * 2);
      big.assign(tok, tok + kCap);
      n = 0;
      big.push_back(t);
    }
    inline bool contains(uint32_t q) const {
      if (!big.empty()) return std::binary_search(big.begin(), big.end(), q);
      size_t lo = 0, hi = n;
      while (lo < hi) { const size_t mid = (lo + hi) >> 1; if (tok[mid] < q) lo = mid + 1; else hi = mid; }
      return lo < n && tok[lo] == q;
    }
  };

  // Single pass over each deep node's edges: bit0 flags candidate words (hits), bit1 candidate first pieces (fps).
  // Applies the depth cutoffs up front; multi-split words pass when any of their rules' first pieces is present.
  template <typename OnItem>
  void scan_deep_left_nodes(size_t v_lo, size_t v_hi, const uint32_t* ca0p, const uint8_t* flags,
                            const LooCtx& ctx, OnItem&& on_item) const {
    SortedTokList fps, hits;
    auto visit = [&](IdxT v, uint64_t ulen, uint64_t eb, uint64_t ee, const auto& ev) __attribute__((always_inline)) {
      if (ulen < 2u || ee <= eb + 1u) return;
      if (top != UINT32_MAX && ulen > top && m.context_len(size_t(m.node_link(size_t(v)))) >= top) return;
      if constexpr (CM::kIsWide) if (top == UINT32_MAX && ulen > kMaxLeftDepth) return;
      fps.clear(); hits.clear();
      for (uint64_t e = eb; e < ee; ++e) {
        const uint32_t t = ev.tok(e);
        if (t >= m.V) continue;
        const uint8_t f = flags[t];
        if (f & 2u) fps.add(t);
        if (f & 1u) hits.add(t);
      }
      if (fps.empty() || hits.empty()) return;
      auto emit_hits = [&](uint32_t w) {
        const uint32_t a0 = ca0p[w];
        if (a0 == kMultiSplit) {
          const auto any_fp = [&](uint32_t fp) { if (fps.contains(fp)) { on_item(v, w); return true; } return false; };
          for (size_t i = ctx.wfp_off[w], e = ctx.wfp_off[w + 1u]; i < e; ++i) if (any_fp(ctx.wfp_vals[i])) break;
        } else if (a0 != kNoCand && a0 < m.V && fps.contains(a0)) on_item(v, w);
      };
      for (size_t i = 0; i < hits.n; ++i) emit_hits(hits.tok[i]);
      for (uint32_t w : hits.big) emit_hits(w);
    };
    const size_t lo_s = std::max<size_t>(1, v_lo), hot_hi = std::min(v_hi, n_hot);
    with_packed_edges([&](auto pk_tag) {
      constexpr bool is_pk = decltype(pk_tag)::value;
      const EdgeView<is_pk> ev(*this);
      for (size_t v = lo_s; v < hot_hi; ++v) {
        const auto& fv = fn_ptr[v];
        if (CM::flat_is_inl(fv)) continue;
        visit(static_cast<IdxT>(v), m.flat_len(v), uint64_t(fv.edge_begin), uint64_t(fn_ptr[v + 1].edge_begin) - uint64_t(CM::flat_has_sep(fv)), ev);
      }
      for (size_t v = std::max(lo_s, n_hot); v < v_hi; ++v) {
        const size_t ci = v - n_hot;
        const auto cn = cn_ptr[ci];
        if (CM::cold_is_inl(cn)) continue;
        const uint64_t eb = m.cold_edge_lo(ci, cn);
        visit(static_cast<IdxT>(v), CM::cold_len(cn), eb, eb + CM::cold_edge_cnt(cn) - CM::cold_has_sep(cn), ev);
      }
    });
  }

  // Group per-worker item lists into CSR by key, keeping (worker ascending, forward item order).
  // Light mode uses a serial two-pass cursor walk (small/sparse lists, no per-worker histograms);
  // otherwise per-worker histograms feed prefix_sum_tcnt and a parallel scatter.
  template <typename T, typename KeyOf, typename Alloc, typename Put>
  static void group_by_key_csr(std::vector<BigVec<T>>& tb, size_t n_keys, int nt, BigVec<uint64_t>& off, bool light,
                               KeyOf&& key_of, Alloc&& alloc, Put&& put) {
    const size_t ntb = tb.size();
    if (!light) {
      std::vector<std::vector<uint64_t>> cnt(ntb);
      parallel_for(ntb, int(ntb), [&](size_t t0, size_t t1, int) {
        for (size_t t = t0; t < t1; ++t) {
          cnt[t].assign(n_keys, 0ULL);
          for (const auto& it : tb[t]) ++cnt[t][key_of(it)];
        }
      });
      alloc(prefix_sum_tcnt(cnt, off, n_keys, nt));
      scatter_tcnt(cnt, ntb, [&](size_t t) { return &tb[t]; }, key_of, put);
      return;
    }
    off.assign(n_keys + 1, 0ULL);
    for (const auto& v : tb) for (const auto& it : v) ++off[size_t(key_of(it)) + 1];
    std::partial_sum(off.begin(), off.end(), off.begin());
    alloc(off.back());
    std::vector<uint64_t> cur(off.begin(), off.begin() + ptrdiff_t(n_keys));
    for (size_t t = 0; t < ntb; ++t) {
      for (const auto& it : tb[t]) put(size_t(cur[key_of(it)]++), it);
      free_vec(tb[t]);
    }
  }

  void build_left1(LooCtx& ctx) const {
    const size_t Vp1 = size_t(m.V) + 1;
    const int ntb = worker_count(Vp1, ctx.nt);
    // Dense split-only runs stream twice over x with weighted shards and prefetched fills; otherwise collect then scatter.
    const bool direct_scatter = !ctx.cand_w_bits.empty() || !ctx.gen.common_left.empty();
    std::vector<uint64_t> wanted(ctx.cand_w_bits.empty() ? (size_t(m.V) + 63) / 64 : 0);
    if (!ctx.cand_w_bits.empty()) wanted = ctx.cand_w_bits;
    else for (uint32_t w = 0; w < m.V; ++w) if (ctx.splits.head[w]) wanted[w >> 6] |= 1ULL << (w & 63);
    for (const auto& [key, both] : ctx.gen.common_left) {
      const uint32_t w = uint32_t(key >> 32);
      wanted[w >> 6] |= 1ULL << (w & 63);
    }
    const uint64_t* cwb = wanted.data();
    auto for_rx = [&](size_t x, auto&& fn) __attribute__((always_inline)) {
      for_followers_full_slot(ref_of(m.root_trans[x]), [&](uint32_t w, uint64_t es, const StateRef&) {
        if ((cwb[w >> 6] >> (w & 63)) & 1ULL) fn(w, es);
      });
    };
    auto alloc = [&](size_t tot) { ctx.left1_x.resize(tot); ctx.left1_es.resize(tot, ctx.compact_es32); };
    auto put = [&](size_t p, uint32_t x, uint64_t es) { ctx.left1_x[p] = x; ctx.left1_es.set(p, es); };
    if (direct_scatter) {
      struct L1I { uint32_t w, x; uint64_t es; };
      std::vector<BigVec<L1I>> tb(static_cast<size_t>(ntb));
      parallel_for(Vp1, ntb, [&](size_t lo, size_t hi, int tid) {
        for (size_t x = lo; x < hi; ++x)
          for_rx(x, [&](uint32_t w, uint64_t es) { tb[size_t(tid)].push_back({w, uint32_t(x), es}); });
      });
      group_by_key_csr(tb, m.V, ctx.nt, ctx.left1_off, true, [](const L1I& it) { return it.w; }, alloc,
                       [&](size_t p, const L1I& it) { put(p, it.x, it.es); });
      for (auto& [key, both] : ctx.gen.common_left) {
        const uint32_t a = uint32_t(key >> 32), b = uint32_t(key);
        both.left = ctx.left1_x.data() + ctx.left1_off[a];
        both.degree = uint32_t(ctx.left1_off[a + 1u] - ctx.left1_off[a]);
        for (uint32_t p = 0; p < both.degree; ++p) {
          const uint32_t x = both.left[p];
          const StateRef rx = root_ref_of(x);
          if (ctx.full_st.next_ref(rx, b)) both.add(m, x, rx);
        }
        std::sort(both.pair_docs.begin(), both.pair_docs.end());
      }
      return;
    }
    // Weight shards by root follower degree plus one (positions contribute to the two-pass count/fill cost).
    std::vector<uint64_t> cw(ntb > 1 ? Vp1 + 1 : 0, 0ULL);
    for (size_t x = 0; x + 1 < cw.size(); ++x) {
      const IdxT r = m.root_trans[x];
      const uint64_t d = !r ? 0ULL : (size_t(r) < n_states ? uint64_t(m.deg_non_sep(r)) : (size_t(r) < m.leaf_base ? 2ULL : 1ULL));
      cw[x + 1] = cw[x] + d + 1ULL;
    }
    std::vector<size_t> x_sp(size_t(ntb) + 1, Vp1);
    x_sp[0] = 0;
    for (int t = 1; t < ntb; ++t) {
      const uint64_t tgt = (cw.back() * uint64_t(t)) / uint64_t(ntb);
      x_sp[size_t(t)] = std::min(Vp1, size_t(std::lower_bound(cw.begin() + ptrdiff_t(x_sp[size_t(t - 1)]), cw.end(), tgt) - cw.begin()));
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
    alloc(tot_l1);
    uint32_t* const out_x = ctx.left1_x.data();
    if (tot_l1 >= 65536u && ntb > 1) {
      parallel_for(tot_l1, ntb, [&](size_t lo, size_t hi, int) {
        for (size_t i = lo; i < hi; i += 1024u) out_x[i] = 0;
        ctx.left1_es.for_data([&](auto* p) {
          for (size_t i = lo, step = 4096u / sizeof(*p); i < hi; i += step) p[i] = 0;
        });
      });
    }
    parallel_for(size_t(ntb), ntb, [&](size_t t0, size_t t1, int) {
      struct SIt { size_t pos; uint32_t x; uint64_t es; };
      for (size_t tid = t0; tid < t1; ++tid) {
        uint64_t* cur = lcnt[tid].data();
        SIt buf[256];
        uint32_t bn = 0;
        auto flush = [&]() {
          for_prefetched<16u>(bn,
            [&](uint32_t i) __attribute__((always_inline)) {
              __builtin_prefetch(out_x + buf[i].pos, 1, 0);
              ctx.left1_es.for_data([&](auto* p) { __builtin_prefetch(p + buf[i].pos, 1, 0); });
            },
            [&](uint32_t i) __attribute__((always_inline)) {
              const SIt& it = buf[i];
              out_x[it.pos] = it.x;
              ctx.left1_es.set(it.pos, it.es);
            });
          bn = 0;
        };
        for (size_t x = x_sp[tid], xe = x_sp[tid + 1]; x < xe; ++x)
          for_rx(x, [&](uint32_t w, uint64_t es) {
            buf[bn++] = {size_t(cur[w]++), uint32_t(x), es};
            if (bn == 256u) flush();
          });
        if (bn) flush();
      }
    });
  }

  template <typename OnStep> [[gnu::always_inline]] inline void for_internal_b(const LooCtx& ctx, size_t cid, const uint32_t* seq, uint32_t lb, OnStep&& fn) const {
    for (uint32_t j = 1; j < lb; ++j) for (uint32_t md = 1; md <= j; ++md) {
      StateRef vj;
      if (md == 1u) vj = root_ref_of(seq[j - 1u]);
      else vj = md == 2u ? ctx.splits.pair_dst[ctx.splits.offsets[cid] + j - 1u] : walk_root(seq + (j - md), md);
      StateRef pa{};
      if (vj && vj.kind() == StateRef::Node3 && md >= 2u) pa = md == 2u ? root_ref_of(seq[j - 2u]) : walk_root(seq + (j - md), md - 1u);
      if (!vj || !fn(j, md, seq[j], vj, pa)) break;
    }
  }

  static constexpr uint32_t kMaxLeftDepth = UINT32_MAX - 2u;  // Reserve the next layer and its discount order.
  // A shorter member of the same left state may reach the cutoff after j pieces.
  // Length one is handled separately by the unigram predecessor pass.
  inline bool prefix_top(IdxT u, uint32_t ul, uint32_t j) const {
    if (top == UINT32_MAX || top <= j + 1u || top - j >= ul) return false;
    return m.context_len(size_t(m.node_link(size_t(u)))) < top - j;
  }

  template <typename OnStep> [[gnu::always_inline]] inline void walk_prefix_chain(const LooCtx& ctx, uint32_t ul, const StateRef& da, const uint32_t* seq, uint32_t lb, OnStep&& fn) const {
    StateRef cur = (da && da.kind() != StateRef::Leaf) ? da : StateRef{}, nxt{};
    for (uint32_t j = 1; j < lb && cur; cur = nxt, ++j) {
      if constexpr (CM::kIsWide) if (ul > kMaxLeftDepth - j) break;
      IdxT dst = 0;
      const uint64_t ej = cur.kind() == StateRef::Node3 ? m.find_edge_packed(cur.a, seq[j], &dst) : UINT64_MAX;
      nxt = cur.kind() == StateRef::Node3 ? ref_of(dst) : ctx.full_st.next_ref(cur, seq[j]);
      fn(j, ul + j, seq[j], cur, ej, nxt);
      if (j + 1u < lb && nxt.kind() == StateRef::Leaf) break;
    }
  }

  // Frame-invariant suffix-state facts for the right-side DFS (one slot per recursion depth).
  struct CandFramePrep {
    uint32_t lens[kMaxB]{};
    uint32_t grow_mask = 0, top_mask = 0;  // top_mask: Node3 row at depth == top; grow_mask: covered row with s+1 < len_b
    bool vb_ok = false;
    uint32_t vb_cstar = 0;
  };

  template <typename OnEdge> [[gnu::always_inline]] inline void walk_cand_right(
      const LooCtx& ctx, const StateRef& rw, uint32_t w, uint32_t a0, uint32_t al,
      uint32_t s_lim, const StateRef* isb, uint32_t iow, OnEdge&& fn,
      CandFramePrep* prep = nullptr, uint32_t len_b = 0u) const {
    with_packed_edges([&](auto pk_tag) {
    constexpr bool is_pk = decltype(pk_tag)::value;
    const EdgeView<is_pk> main_ev(*this);
    auto dfs = [&](auto&& self, uint32_t t, const StateRef& dw, const StateRef& sy, const StateRef* sb, uint32_t ow) -> void {
      const uint32_t deg = (dw.kind() == StateRef::Node3 && !m.node_is_inline(size_t(dw.a))) ? m.deg_non_sep(dw.a) : 0u;
      const bool use_sorted = deg >= 4u;
      alignas(SortedCursor) unsigned char mc_buf[sizeof(SortedCursor) * kMaxB];
      SortedCursor* const mc = reinterpret_cast<SortedCursor*>(mc_buf);
      if (use_sorted) for (uint32_t s = 0; s < s_lim; ++s) ::new (static_cast<void*>(mc + s)) SortedCursor(*this, sb[s], uint64_t(deg) * 16ULL);
      if (prep) {
        auto& fp = prep[t];
        fp.grow_mask = fp.top_mask = 0;
        fp.vb_ok = false;
        for (uint32_t s = 0; s < s_lim && sb[s]; ++s) {
          if (sb[s].kind() != StateRef::Node3) continue;
          const uint32_t depth = s + 1u + t;
          if (depth > top) break;
          if (depth == top) { fp.top_mask |= 1u << s; continue; }
          if (const LinkT ln = m.node_len(size_t(sb[s].a)); s + 1u < len_b && ln == LinkT(depth)) {
            fp.lens[s] = uint32_t(ln);
            fp.grow_mask |= 1u << s;
          }
        }
        if (len_b && len_b <= kMaxB && len_b + t < top) {
          const StateRef& vb = sb[len_b - 1u];
          if (vb.kind() == StateRef::Node3 && covers_depth(vb.a, len_b + t)) {
            fp.vb_ok = true;
            fp.vb_cstar = m.node_cstar(size_t(vb.a));
          }
        }
      }
      StateRef nb[kMaxB];
      uint64_t esb[kMaxB];
      std::fill_n(esb, s_lim, UINT64_MAX);
      uint32_t live = 0;
      for_followers_full_slot(dw, [&](uint32_t yr, uint64_t ew, const StateRef& dwn) {
        const uint32_t y = yr == w ? a0 : yr;
        uint32_t s = 0;
        for (; s < s_lim && sb[s]; ++s) {
          if (sb[s].kind() == StateRef::Node3) {
            if (yr != w && use_sorted && mc[s].is_sorted_arr) nb[s] = mc[s].advance_ev(main_ev, y, &esb[s]);
            else {
              IdxT ds = 0;
              esb[s] = (!t && !s && al < m.V) ? m.ea_slot_r1(al, sb[s].a, y, &ds) : m.find_edge_packed(sb[s].a, y, &ds);
              nb[s] = esb[s] == UINT64_MAX ? StateRef{} : ref_of(ds);
            }
          } else nb[s] = ctx.full_st.next_ref(sb[s], y);
          if (!nb[s]) break;
        }
        for (uint32_t i = s; i < live; ++i) { nb[i] = {}; esb[i] = UINT64_MAX; }
        live = s;
        IdxT dy = 0;
        const uint64_t ey = (nb[0] && sy.kind() == StateRef::Node3) ? m.find_edge_packed(sy.a, y, &dy) : UINT64_MAX;
        const uint32_t own = fn(t, dw, sy, sb, ow, yr, y, ew, dwn, nb, esb, ey, dy);
        if (yr != w && nb[0] && nb[0].kind() != StateRef::Leaf && t + 1u < kMaxRightDepth && t + 1u < top) {
          const StateRef nsy = !t ? root_ref_of(y) : (sy.kind() == StateRef::Node3 ? ref_of(dy) : ctx.full_st.next_ref(sy, y));
          if (nb[0].kind() == StateRef::Node3 || nsy.kind() == StateRef::Node3 || t < 3u) self(self, t + 1u, dwn, nsy, nb, own);
        }
      });
    };
    dfs(dfs, 0u, rw, StateRef{}, isb, iow);
    });
  }

  // Depth/first-piece prefilters ran when left_hot was built; edge slots for (w, a0) are re-resolved on each node's
  // sorted non-sep edges a few items ahead so owner/node prefetches overlap emit_left_transfer (order preserved).
  template <typename Fn> inline void for_left_hot_cid(const LooCtx& ctx, uint32_t w, IdxT rw_id, uint32_t a0, Fn&& fn) const {
    if (top == 1u) return;
    const size_t lhb = size_t(ctx.left_hot_off[w]), n = size_t(ctx.left_hot_off[w + 1]) - lhb;
    // A predecessor v of w can have suffix w only if ww occurs.
    const bool ww = n && size_t(rw_id) < n_states && m.trans(rw_id, w);
    const bool dense = !ctx.sparse_mode;
    const IdxT* vp = ctx.left_hot_v.data() + lhb;
    auto link_of = [](IdxT x, const CM& m) { return static_cast<IdxT>(m.node_link(size_t(x))); };
    auto pf_range = [&](size_t i) __attribute__((always_inline)) {
      m.prefetch_node_range(size_t(vp[i]));
      uint64_t eb = 0, ee = 0;
      m.node_non_sep_range(size_t(vp[i]), eb, ee);
      prefetch_edge_mid(eb, ee);
    };
    struct Res { IdxT v; uint32_t len; uint64_t ew, ea; StateRef dw, da; };
    auto resolve = [&](size_t i) __attribute__((always_inline)) -> Res {
      const IdxT v = vp[i];
      const Res miss{v, 0u, UINT64_MAX, UINT64_MAX, {}, {}};
      uint64_t eb = 0, ee = 0;
      m.node_non_sep_range(size_t(v), eb, ee);
      if (eb >= ee) return miss;
      uint64_t ew = UINT64_MAX, ea = UINT64_MAX;
      if (ee - eb <= 6u) {
        with_packed_edges([&](auto pk_tag) {
          const EdgeView<decltype(pk_tag)::value> ev(*this);
          for (uint64_t e = eb; e < ee; ++e) {
            const uint32_t t = ev.tok(e);
            if (t == w) ew = e;
            if (t == a0) ea = e;
            if (t > w && t > a0) break;
          }
        });
      } else {
        ew = m.find_flat_range(eb, ee, w);
        if (a0 == w) ea = ew;
        else if (ew != UINT64_MAX) ea = a0 < w ? m.find_flat_range(eb, ew, a0) : m.find_flat_range(ew + 1u, ee, a0);
      }
      if (ew == UINT64_MAX || ea == UINT64_MAX) return miss;
      if (ww) for (IdxT lv = link_of(v, m); lv; lv = link_of(lv, m)) if (lv == rw_id) return miss;
      if (dense) {
        ctx.n3_rb.prefetch(size_t(ew));
        ctx.n3_rb.prefetch(size_t(ea));
        __builtin_prefetch(ctx.n3_edge_slot.data() + ctx.n3_rb.rank(size_t(ew)), 0, 1);
        __builtin_prefetch(ctx.n3_edge_slot.data() + ctx.n3_rb.rank(size_t(ea)), 0, 1);
      }
      const StateRef dw = ref_of(m.edst(size_t(ew))), da = ref_of(m.edst(size_t(ea)));
      if (dw.kind() == StateRef::Node3) m.prefetch_node(size_t(dw.a));
      if (da.kind() == StateRef::Node3) { m.prefetch_node(size_t(da.a)); m.prefetch_node_range(size_t(da.a)); }
      const uint64_t len = uint64_t(m.node_len(size_t(v)));
      return {v, len > top ? top : uint32_t(len), ew, ea, dw, da};
    };
    constexpr size_t kAhead = 6, kPf = 16;
    Res ring[kAhead];
    for (size_t i = 0; i < std::min(n, kPf); ++i) pf_range(i);
    for (size_t i = 0; i < std::min(n, kAhead); ++i) ring[i] = resolve(i);
    for (size_t i = 0; i < n; ++i) {
      if (i + kPf < n) pf_range(i + kPf);
      Res& r = ring[i % kAhead];
      if (r.len) fn(r.v, r.len, r.ew, r.dw, r.ea, r.da);
      if (i + kAhead < n) r = resolve(i + kAhead);
    }
  }

  // Sparse runs allocate accumulators only for rows, edges and base tokens that candidates can touch.
  // Each demand row carries a 2-bit flag in act_v2_bits (bit0: row active, bit1: has demanded edges).
  static inline size_t act_row_shift(size_t v) { return (v & 31) << 1; }

  void discover_sparse_demand(LooCtx& ctx) const {
    constexpr size_t kSh = SparseEdgeMap::kShards;
    const auto& splits = ctx.splits;
    struct RawE { IdxT v; uint32_t tok; uint64_t es; };
    std::vector<uint32_t> left_head, left_next(ctx.gen.n_gen);
    for (uint32_t g = 0; g < ctx.gen.n_gen; ++g) {
      const auto& gm = ctx.gen.meta[g];
      if (!gm.S_src || gm.shared_head) continue;
      if (left_head.empty()) left_head.resize(m.V);
      left_next[g] = std::exchange(left_head[gm.src[0]], g + 1u);
    }
    const size_t work = left_head.empty() ? ctx.n_cands : std::max(ctx.n_cands, n_states);
    const int ndt = worker_count(work, ctx.nt), nsh = worker_count(kSh, ctx.nt);
    std::vector<std::vector<IdxT>> th_r(static_cast<size_t>(ndt));
    std::vector<std::array<std::vector<RawE>, kSh>> th_e(static_cast<size_t>(ndt));
    std::vector<std::vector<uint32_t>> th_b(static_cast<size_t>(ndt));
    auto for_each_shard = [&](auto&& fn) { parallel_for(kSh, nsh, [&](size_t lo, size_t hi, int) { for (size_t sh = lo; sh < hi; ++sh) fn(sh); }); };
    parallel_for(size_t(ndt), ndt, [&](size_t lo, size_t hi, int tid) {
      const size_t c_lo = ctx.n_cands * lo / ndt, c_hi = ctx.n_cands * hi / ndt;
      auto& rv = th_r[size_t(tid)];
      auto& bv = th_b[size_t(tid)];
      auto& esh = th_e[size_t(tid)];
      auto is_n3 = [&](IdxT v) { return v && size_t(v) < n_states; };
      auto mr = [&](IdxT v) { if (is_n3(v)) rv.push_back(v); };
      auto me = [&](IdxT v, uint32_t tk, uint64_t es) {
        if (is_n3(v) && es != UINT64_MAX && !(es & CM::kInlineSlotFlag)) esh[size_t(v) & (kSh - 1)].push_back({v, tk, es});
      };
      auto mre = [&](IdxT v, uint32_t tk, uint64_t es) { mr(v); me(v, tk, es); };
      auto mo = [&](IdxT v, uint32_t tk, uint64_t es, const StateRef& d) { if (d.kind() == StateRef::Node3) me(v, tk, es); };
      auto mark_edge = [&](IdxT row, uint32_t v) { if (row && v < m.V) me(row, v, m.edge_slot(row, v)); };
      auto row_of1 = [&](uint32_t u) -> IdxT {
        const StateRef r = u < m.V ? root_ref_of(u) : StateRef{};
        return (r.kind() == StateRef::Node3 && m.node_len(size_t(r.a)) == 1u) ? r.a : IdxT(0);
      };
      auto mark_row = [&](uint32_t u) { const IdxT r = row_of1(u); if (r) mr(r); return r; };
      auto mark_pair = [&](uint32_t a, uint32_t b) { const IdxT r = depth2_row(ctx.full_st, a, b); if (r) mr(r); return r; };
      // Two unchanged left neighbors can precede a changed first token.
      // Find all such rows in one pass across rules, including inline rows.
      if (!left_head.empty()) for (size_t i = std::max<size_t>(1, n_states * lo / ndt); i < n_states * hi / ndt; ++i) {
        if (m.node_len(i) != 2u) continue;
        const IdxT row = static_cast<IdxT>(i);
        for_followers_full_slot(StateRef::make_node3(row), [&](uint32_t w, uint64_t es, const StateRef& dst) {
          for (uint32_t h = left_head[w]; h; h = left_next[h - 1u]) {
            const auto& gm = ctx.gen.meta[h - 1u];
            if (!ctx.full_st.walk_ref(dst, gm.src + 1u, gm.p - 1u)) continue;
            mre(row, w, es);
            mark_edge(row, gm.dst[0]);
          }
        });
      }
      for (size_t cid = c_lo; cid < c_hi; ++cid) {
        if (const uint32_t gid = ctx.gen.cid_to_gid[cid]; gid != UINT32_MAX) {
          const auto& gm = ctx.gen.meta[gid];
          if (!gm.S_src) continue;
          const uint32_t s0 = gm.src[0], b0 = gm.dst[0];
          const uint32_t tails[2] = {gm.src[gm.p - 1u], gm.dst[gm.q - 1u]};
          const uint32_t* seqs[2] = {gm.src, gm.dst};
          const uint32_t lens[2] = {gm.p, gm.q};
          auto mark_next = [&](IdxT row, const StateRef& state) {
            if (!row) return;
            for_followers_full_slot(state, [&](uint32_t y, uint64_t, const StateRef&) {
              mark_edge(row, y);
              if (y == s0 && !gm.shared_head) mark_edge(row, b0);
            });
          };
          // Mark (x -> rest[0]), the depth-2 pair row, and its continuation rest[1] (or state's followers at the end).
          auto mark_step = [&](uint32_t x, const uint32_t* rest, uint32_t n_rest, const StateRef& state) {
            mark_edge(mark_row(x), rest[0]);
            const IdxT row = mark_pair(x, rest[0]);
            if (n_rest >= 2u) mark_edge(row, rest[1]);
            else mark_next(row, state);
          };
          const size_t lp0 = size_t(ctx.left1_off[s0]), lp1 = size_t(ctx.left1_off[s0 + 1u]);
          for (size_t lp = lp0; lp < lp1; ++lp) {
            const uint32_t x = ctx.left1_x[lp];
            const uint64_t es = ctx.left1_es.get(lp);
            if (x >= m.V || es == UINT64_MAX) continue;
            if (const StateRef state = walk_full(ref_of(m.edst_slot(es)), gm.src + 1u, gm.p - 1u))
              for (uint32_t k = 0; k < 2u; ++k) mark_step(x, seqs[k], lens[k], state);
          }
          const bool self_next = ctx.full_st.next_ref(gm.S_src, s0).valid();
          for (uint32_t k = 0; k < 2u; ++k) {
            for (uint32_t j = 0; j < lens[k]; ++j) if (seqs[k][j] < m.V) bv.push_back(seqs[k][j]);
            if (self_next) mark_step(tails[k], seqs[k], lens[k], gm.S_src);
            for (uint32_t j = 1; j < lens[k]; ++j) mark_step(seqs[k][j - 1u], seqs[k] + j, lens[k] - j, gm.S_src);
          }
          if (gm.shared_tail >= 2u) continue;
          const uint32_t n_last = gm.shared_tail ? 1u : 2u;
          IdxT r_last[2]{};
          for (uint32_t k = 0; k < n_last; ++k) r_last[k] = mark_row(tails[k]);
          for_followers_full_slot(gm.S_src, [&](uint32_t y, uint64_t, const StateRef& dst_sy) {
            bv.push_back(y);
            for (uint32_t k = 0; k < n_last; ++k) {
              mark_edge(r_last[k], y);
              mark_next(mark_pair(tails[k], y), dst_sy);
            }
            if (gm.shared_tail) return;
            const IdxT ry = mark_row(y);
            for_followers_full_slot(dst_sy, [&](uint32_t yy, uint64_t, const StateRef& dst_syy) {
              mark_edge(ry, yy);
              mark_next(mark_pair(y, yy), dst_syy);
            });
          });
          continue;
        }
        const IdxT rw_id = splits.root[cid];
        if (!rw_id) continue;
        const uint32_t w = splits.words[cid], lb = splits.length(cid), *seq = splits.sequence(cid), a0 = seq[0], al = seq[lb - 1], s_lim = std::min(lb, kMaxB);
        const StateRef rw = ref_of(rw_id), rl = root_ref_of(al);
        bv.insert(bv.end(), seq, seq + lb);
        auto dwalk = [&](IdxT u, uint32_t ul, uint64_t esa, const StateRef& da) {
          if (da.kind() == StateRef::Node3) me(u, a0, esa);
          walk_prefix_chain(ctx, ul, da, seq, lb, [&](uint32_t j, uint32_t cl, uint32_t aj, const StateRef& c, uint64_t ej, const StateRef& nx) {
            if (c.kind() != StateRef::Node3) return;
            const bool depth_row = covers_depth(c.a, cl) || prefix_top(u, ul, j);
            if (depth_row) mr(c.a);
            if (depth_row || nx.kind() == StateRef::Node3) me(c.a, aj, ej);
          });
        };
        const uint64_t* bsr = m.ea_rev_bits_for(a0);
        for (size_t p = size_t(ctx.left1_off[w]), pe = size_t(ctx.left1_off[w + 1]); p < pe; ++p) {
          const uint32_t x = ctx.left1_x[p];
          const StateRef rx = x != w ? ref_of(m.root_trans[x]) : StateRef{};
          if (rx.kind() != StateRef::Node3) continue;
          const uint64_t ew = ctx.left1_es.get(p);
          const StateRef dw = ew != UINT64_MAX ? ref_of(m.edst_slot(ew)) : StateRef{};
          if (x < m.V) mo(rx.a, w, ew, dw);
          if (!dw || x >= m.V || !ea_r1_possible(bsr, x)) continue;
          IdxT da0 = 0;
          const uint64_t ea = m.ea_slot_r1(x, rx.a, a0, &da0);
          if (ea == UINT64_MAX) continue;
          if (top == 1u || m.node_len(size_t(rx.a)) == 1) mre(rx.a, a0, ea);
          dwalk(rx.a, 1u, ea, ref_of(da0));
        }
        const StateRef* isb = splits.suffixes(cid);
        const StateRef v_fB = lb <= kMaxB ? isb[lb - 1u] : StateRef{};
        if (rl.kind() == StateRef::Node3 && m.node_len(size_t(rl.a)) == 1u) mr(rl.a);
        walk_cand_right(ctx, rw, w, a0, al, s_lim, isb, 0u,
          [&](uint32_t t, const StateRef& dw, const StateRef& sy, const StateRef* sb, uint32_t,
              uint32_t yr, uint32_t y, uint64_t ew, const StateRef& dwn,
              const StateRef* nb, const uint64_t* esb, uint64_t ey, IdxT) -> uint32_t {
          if (!t && yr != w && nb[0]) bv.push_back(yr);
          if (nb[0] && dw.kind() == StateRef::Node3) mo(dw.a, yr, ew, dwn);
          if (t >= 1u && nb[0] && sy.kind() == StateRef::Node3 && m.node_len(size_t(sy.a)) == LinkT(t)) mre(sy.a, y, ey);
          for (uint32_t s = 0; s < s_lim && s + 1u < lb && sb[s]; ++s) {
            if (sb[s].kind() != StateRef::Node3) continue;
            const uint32_t depth = s + 1u + t;
            if (covers_depth(sb[s].a, depth) && (depth == top || s + 1u >= s_lim || !nb[s + 1u])) mre(sb[s].a, y, esb[s]);
          }
          if (yr != w) for (uint32_t s = 0; s < s_lim && nb[s]; ++s)
            if (sb[s].kind() == StateRef::Node3 && nb[s].kind() == StateRef::Node3) me(sb[s].a, y, esb[s]);
          if (lb <= kMaxB) if (const StateRef& vb = sb[lb - 1u]; vb.kind() == StateRef::Node3 && covers_depth(vb.a, lb + t)) mre(vb.a, y, esb[lb - 1u]);
          return 0u;
        });
        for_internal_b(ctx, cid, seq, lb, [&](uint32_t j, uint32_t md, uint32_t aj, const StateRef& vj, const StateRef& pa) -> bool {
          if (vj.kind() == StateRef::Node3 && covers_depth(vj.a, md)) {
            mr(vj.a);
            mark_edge(vj.a, aj);
          }
          mark_edge(pa.kind() == StateRef::Node3 ? pa.a : IdxT(0), seq[j - 1u]);
          return vj.kind() != StateRef::Leaf;
        });
        if (v_fB.kind() == StateRef::Node3 && lb >= 2u) {
          const StateRef pa = splits.prefix_dst[splits.offsets[cid] + lb - 2u];
          if (pa.kind() == StateRef::Node3) mark_edge(pa.a, al);
        }
        for_left_hot_cid(ctx, w, rw_id, a0, [&](IdxT v, uint32_t len, uint64_t ew, const StateRef& dw, uint64_t ea, const StateRef& da) {
          mo(v, w, ew, dw);
          mre(v, a0, ea);
          dwalk(v, len, ea, da);
        });
      }
    });
    ctx.act_v2_bits.assign((n_states + 31) / 32, 0ULL);
    auto set_flag = [&](size_t v, uint64_t bits) { ctx.act_v2_bits[v >> 5] |= bits << act_row_shift(v); };
    for (auto& v : th_r) {
      for (IdxT x : v) set_flag(size_t(x), 1ULL);
      free_vec(v);
    }
    ctx.act_row_rb.build(n_states, [&](size_t v) { return (ctx.act_v2_bits[v >> 5] >> act_row_shift(v)) & 1ULL; }, ctx.nt);
    // Per shard: sort & dedupe demanded edges, assign dense slots per destination kind (N3, P2, Leaf).
    struct ShOut { std::vector<typename SparseEdgeMap::Entry> ent; std::vector<IdxT> p2d; size_t c[3]{}, off[3]{}; } shs[kSh];
    for_each_shard([&](size_t sh) {
      std::vector<RawE> buf;
      for (auto& sv_all : th_e) {
        auto& sv = sv_all[sh];
        buf.insert(buf.end(), sv.begin(), sv.end());
        free_vec(sv);
      }
      std::sort(buf.begin(), buf.end(), [](const RawE& a, const RawE& b) { return a.v != b.v ? a.v < b.v : a.tok < b.tok; });
      auto& so = shs[sh];
      so.ent.reserve(buf.size());
      for (size_t i = 0; i < buf.size(); ++i) {
        if (i && buf[i].v == buf[i - 1].v && buf[i].tok == buf[i - 1].tok) continue;
        const IdxT dst = m.edst(size_t(buf[i].es));
        const size_t d = size_t(dst);
        const uint32_t ek = d < n_states ? 0u : (d < ctx.lbase ? (so.p2d.push_back(dst), 1u) : 2u);
        so.ent.push_back({buf[i].v, buf[i].tok, (uint64_t(ek) << SparseEdgeMap::kKindShift) | uint64_t(so.c[ek]++)});
      }
    });
    size_t tot_e[3]{};
    for (auto& so : shs) {
      for (int k = 0; k < 3; ++k) { so.off[k] = tot_e[k]; tot_e[k] += so.c[k]; }
      for (const auto& e : so.ent) set_flag(size_t(e.v), 2ULL);  // shards share 32-row flag words, so merge serially
    }
    ctx.E_n3 = tot_e[0]; ctx.E_p2 = tot_e[1]; ctx.E_leaf = tot_e[2];
    ctx.p2_dst_sparse.resize(ctx.E_p2);
    ctx.sparse_edges.init(n_states, m.V);
    const size_t max_slots = std::max({ctx.E_n3, ctx.E_p2, ctx.E_leaf});
    for_each_shard([&](size_t sh) {
      auto& so = shs[sh];
      if (!so.p2d.empty()) std::copy(so.p2d.begin(), so.p2d.end(), ctx.p2_dst_sparse.data() + so.off[1]);
      // Kind occupies the top bits; adding the kind base rebases only the low slot bits.
      for (auto& e : so.ent) e.val += uint64_t(so.off[e.val >> SparseEdgeMap::kKindShift]);
      ctx.sparse_edges.build(sh, so.ent, max_slots);
      free_vec(so.ent);
    });
    ctx.act_base_bits.assign((size_t(m.V) + 63) / 64, 0ULL);
    for (auto& tb : th_b) for (uint32_t y : tb) if (y < m.V) ctx.act_base_bits[y >> 6] |= 1ULL << (y & 63);
    ctx.hi_row_grad.alloc_zero(ctx.act_row_rb.count());
    ctx.hi_n3_slot.alloc_zero(ctx.E_n3);
    ctx.p2_slot0.alloc_zero(ctx.E_p2);
    ctx.p2_slot1.alloc_zero(ctx.E_p2);
    ctx.leaf_edge_alpha.alloc_zero(ctx.E_leaf);
  }

  // Choose which hot rows and depth-one edges store double-precision accumulators.
  // Hot destinations pick a frequency tier within a capacity cap; structural (many-continuation) edges
  // fill leftover capacity bucket-by-bucket (whole buckets from the top, then whole nodes by id at the cut).
  void build_precision_tiers(LooCtx& ctx, bool any_split) const {
    const bool dense = !ctx.sparse_mode;
    // A sparse scan needs only the row histogram to use the same rounding bound as a dense scan.
    if (!dense && !any_split) return;
    constexpr uint64_t kHiThrs[5] = {256ULL, 1024ULL, 4096ULL, 16384ULL, 65536ULL};
    constexpr uint8_t kStructBit = 128u;
    using Hist = std::array<uint64_t, 6>;
    auto cap_for = [](size_t n) { return std::clamp<size_t>(n / 32u, 65536u, UINT32_MAX - 1u); };
    // Cumulatively fold bins 5..1 (in place), then pick the lowest cut tier within the cap (0 = nothing promoted).
    auto pick_cut = [&](std::vector<Hist>& hist, size_t cap) -> unsigned {
      Hist total{};
      for (auto& h : hist) {
        for (int b = 4; b >= 0; --b) h[size_t(b)] += h[size_t(b) + 1];
        for (unsigned b = 0; b < 6; ++b) total[b] += h[b];
      }
      unsigned b = 0;
      while (b < 5 && total[b] > cap) ++b;
      return total[b] ? b + 1u : 0u;
    };
    auto total_at = [](const std::vector<Hist>& hist, unsigned cut) {
      uint64_t sum = 0;
      if (cut) for (const auto& h : hist) sum += h[cut - 1u];
      return sum;
    };
    const int ntw = worker_count(n_hot, ctx.nt);
    std::vector<Hist> rows(static_cast<size_t>(ntw));
    BigVec<uint8_t> level(dense ? n_hot + 1 : 0), smeta(dense ? n_hot + 1 : 0);
    if (dense) { level[n_hot] = 0; std::fill(smeta.begin(), smeta.end(), uint8_t(0u)); }
    parallel_for(n_hot, ntw, [&](size_t lo, size_t hi, int tid) {
      for (size_t v = lo; v < hi; ++v) {
        const uint64_t occ = m.hot_occ(v);
        unsigned b = 0;
        while (b < 5 && occ >= kHiThrs[b]) ++b;
        if (dense) {
          // Level 1 marks structural (multi-continuation) nodes bucketed by log2(occ); b+1 (2..6) marks frequency tiers.
          const uint32_t c = (v && !b && occ > 3u) ? m.node_cstar(v) : 0u;
          const bool structural = c >= 3u && uint64_t(c) < occ;
          level[v] = structural ? uint8_t(1u) : uint8_t(b ? b + 1u : 0u);
          if (structural) smeta[v] = uint8_t(log2_floor_u32(occ));
        }
        // Level six is mandatory for depth-one rows only, never for their incoming edges.
        const unsigned rb = (v && m.flat_len(v) == 1) ? 6u : (v ? b : 0u);
        if (rb) ++rows[tid][rb - 1u];
      }
    });
    const unsigned row_cut = pick_cut(rows, cap_for(n_states));
    if (row_cut && row_cut <= std::size(kHiThrs)) ctx.dense_hot_occ = uint32_t(kHiThrs[row_cut - 1u]);
    if (dense) {
      ctx.row_grad.alloc_zero(n_states);
      if (row_cut) {
        std::vector<uint32_t> row_off(size_t(ntw) + 1, 0u);
        for (int t = 0; t < ntw; ++t) row_off[size_t(t) + 1] = row_off[size_t(t)] + uint32_t(rows[t][row_cut - 1u]);
        ctx.hi_row_grad.alloc_zero(row_off.back());
        parallel_for(n_hot, ntw, [&](size_t lo, size_t hi, int tid) {
          uint32_t cur = row_off[tid];
          for (size_t v = std::max<size_t>(1, lo); v < hi; ++v)
            if (level[v] > row_cut || m.flat_len(v) == 1) ctx.row_grad[v].set_hi(cur++);
        });
      }
    }
    const size_t nw_e = dense ? (E_out + 63) / 64 : 0;
    ctx.n3_rb.bits.resize(nw_e);
    const int ed_nt = worker_count(nw_e, ctx.nt);
    std::vector<Hist> edges(dense ? size_t(ed_nt) : 0u);
    BigVec<uint8_t> word_level(dense ? nw_e : 0u);
    std::array<uint64_t, 32> oct_total{};
    uint64_t* n3_bits = ctx.n3_rb.bits.mut_data();
    if (dense) parallel_for(nw_e, ed_nt, [&](size_t lo, size_t hi, int tid) {
      std::array<uint64_t, 32> loc_oct{};
      for (size_t w = lo; w < hi; ++w) {
        const size_t base = w << 6;
        uint64_t bits = 0;
        uint8_t high = 0;
        m.for_flat_edges(base, std::min(base + 64u, E_out), [&](uint64_t e, uint32_t tok, IdxT dst) {
          const size_t d = size_t(dst);
          bits |= uint64_t(tok != m.V && d < n_states) << (e & 63);
          if (tok == m.V || d >= n_hot) return;
          const uint8_t lv = level[d];
          if (lv >= 2u) { high = uint8_t((high & kStructBit) | std::max<uint8_t>(high & 15u, lv)); ++edges[tid][lv - 2u]; }
          else if (lv == 1u) { high |= kStructBit; ++loc_oct[smeta[d] & 31u]; }
        });
        n3_bits[w] = bits;
        word_level[w] = high;
      }
      for (unsigned b = 0; b < 32; ++b)
        if (loc_oct[b]) __atomic_fetch_add(&oct_total[b], loc_oct[b], __ATOMIC_RELAXED);
    });
    ctx.n3_rb.index(ctx.nt);
    ctx.E_n3 = ctx.n3_rb.count();
    ctx.n3_edge_slot.alloc_zero(ctx.E_n3);
    if (!dense) return;
    // Iterate hot destinations of edge word w in set-bit order (k = set-bit index, matching n3_rb ranks).
    auto for_hot_word = [&](size_t w, auto&& fn) {
      uint64_t k = 0;
      for (uint64_t b = n3_bits[w]; b; b &= b - 1ULL, ++k) {
        const size_t d = size_t(m.edst((w << 6) + size_t(__builtin_ctzll(b))));
        if (d < n_hot) fn(k, d);
      }
    };
    auto scan_words = [&](auto&& pred, auto&& fn) {
      parallel_for(nw_e, ed_nt, [&](size_t lo, size_t hi, int tid) {
        for (size_t w = lo; w < hi; ++w) if (pred(word_level[w]))
          for_hot_word(w, [&](size_t k, size_t d) { fn(tid, ctx.n3_rb.word_pos(w) + k, d); });
      });
    };
    const unsigned freq_cut = pick_cut(edges, cap_for(ctx.E_n3));
    const size_t edge_cap = cap_for(ctx.E_n3);
    const uint64_t freq_promoted = total_at(edges, freq_cut);
    const size_t rem = edge_cap > freq_promoted ? edge_cap - freq_promoted : 0;
    const bool struct_on = std::accumulate(oct_total.begin(), oct_total.end(), uint64_t(0)) && rem;
    auto bucket_of = [&](size_t d) { return int(smeta[d] & 31u); };
    int b_cut = -1;
    uint64_t above = 0, quota = 0;
    if (struct_on) {
      for (int b = 31; b >= 0; --b) {
        if (above + oct_total[size_t(b)] <= rem) { above += oct_total[size_t(b)]; continue; }
        b_cut = b; quota = rem - above; break;
      }
      if (b_cut >= 0 && quota) {
        ZeroBuf<uint32_t> in_cnt;
        in_cnt.alloc_zero(n_hot + 1);
        uint32_t* icp = in_cnt.data();
        scan_words([](uint8_t wl) { return (wl & kStructBit) != 0; }, [&](int, size_t, size_t d) {
          if (level[d] == 1u && bucket_of(d) == b_cut) __atomic_fetch_add(icp + d, 1u, __ATOMIC_RELAXED);
        });
        for (size_t v = 1, taken = 0; v < n_hot; ++v)
          if (icp[v] && taken + icp[v] <= quota) { smeta[v] |= kStructBit; taken += icp[v]; }
      }
    }
    if (!freq_cut && !struct_on) return;
    auto promoted = [&](size_t d) {
      const uint8_t lv = level[d];
      if (freq_cut && lv > freq_cut) return true;
      const int bk = bucket_of(d);
      return struct_on && lv == 1u && (bk > b_cut || (bk == b_cut && (smeta[d] & kStructBit)));
    };
    // Collect promoted edge ranks per thread (word/set-bit order), then publish hi slots in thread order.
    std::vector<std::vector<uint32_t>> chosen(static_cast<size_t>(ed_nt));
    scan_words([&](uint8_t wl) { return (freq_cut && (wl & 15u) > freq_cut) || (struct_on && (wl & kStructBit)); },
               [&](int tid, size_t rank, size_t d) { if (promoted(d)) chosen[tid].push_back(uint32_t(rank)); });
    std::vector<uint32_t> off(size_t(ed_nt) + 1, 0u);
    for (int t = 0; t < ed_nt; ++t) off[size_t(t) + 1] = off[size_t(t)] + uint32_t(chosen[t].size());
    if (!off.back()) return;
    ctx.hi_n3_slot.alloc_zero(off.back());
    parallel_for(chosen.size(), ed_nt, [&](size_t t0, size_t t1, int) {
      for (size_t t = t0; t < t1; ++t) {
        uint32_t cur = off[t];
        for (uint32_t r : chosen[t]) ctx.n3_edge_slot[r].set_hi(cur++);
      }
    });
  }

  bool prepare_candidates(LooCtx& ctx) const {
    auto& splits = ctx.splits;
    const bool any_split = splits.offsets.back() != 0;
    const bool any_gen = ctx.gen.index_rules(*this, ctx.rules, splits, ctx.nt, ctx.use_cache);
    if (!any_split && !any_gen) return false;
    if (any_gen) {
      ctx.repeated.build(n_states, [&](size_t v) {
        if (!v) return false;
        const uint64_t len = uint64_t(m.node_len(v));
        const uint32_t c = m.node_cstar(v);
        return len >= 2u && len <= 3u && c >= 2u && c < m.node_occ(v);
      }, ctx.nt);
      ctx.full_folds.alloc_zero(ctx.repeated.count());
    }
    if (ctx.sparse_mode) {
      ctx.cand_w_bits.assign((size_t(m.V) + 63) / 64, 0ULL);
      auto set_w = [&](uint32_t w) { if (w < m.V) ctx.cand_w_bits[w >> 6] |= 1ULL << (w & 63); };
      for (uint32_t w = 0; w < m.V; ++w) if (splits.head[w]) set_w(w);
      for (uint32_t g = 0; g < ctx.gen.n_gen; ++g) if (ctx.gen.meta[g].S_src) set_w(ctx.gen.meta[g].src[0]);
    }
    m.build_edge_accel_root1(splits.pieces.data(), splits.root.data(), any_split ? ctx.n_cands : 0, ctx.nt, 9u << 20, ctx.sparse_mode && ctx.n_cands <= 1024);
    ctx.block_doc.resize((ctx.M >> kBlockShift) + 2);
    const size_t bd_last = ctx.block_doc.size() - 1;
    parallel_for(ctx.nd, ctx.nt, [&](size_t d_lo, size_t d_hi, int) {
      for (size_t d = d_lo; d < d_hi; ++d) {
        const size_t sb = d ? ((m.doc_starts[d] >> kBlockShift) + 1) : 0;
        const size_t eb = (d + 1 == ctx.nd) ? bd_last : (m.doc_starts[d + 1] >> kBlockShift);
        std::fill_n(ctx.block_doc.data() + sb, eb - sb + 1, uint32_t(d));
      }
    });
    if (ctx.nt > 1) {
      ctx.row_locks = std::vector<TTASLock>(kLocks);
      ctx.edge_locks = std::vector<TTASLock>(kLocks);
    }
    build_precision_tiers(ctx, any_split);
    if (any_split || ctx.sparse_mode || !ctx.gen.common_left.empty()) build_left1(ctx);
    if (any_split) {
      splits.prefix_ov.assign(splits.offsets.back(), 0);
      parallel_lpt2(ctx.n_cands, std::min(ctx.n_cands, size_t(ctx.nt) * 32), 64, ctx.nt, [&](size_t lo, size_t hi) {
        for (size_t cid = lo; cid < hi; ++cid) {
          if (!splits.root[cid]) continue;
          const uint32_t w = splits.words[cid], lim = std::min(splits.length(cid), kMaxB);
          const uint32_t* seq = splits.sequence(cid), a0 = seq[0];
          const size_t lb = size_t(ctx.left1_off[w]), le = size_t(ctx.left1_off[w + 1]);
          const uint64_t* bsr_a0 = m.ea_rev_bits_for(a0);
          uint32_t* ov = splits.prefix_ov.data() + splits.offsets[cid];
          const size_t np = le - lb;
          const uint32_t* xp = ctx.left1_x.data() + lb;
          const bool has_r1 = !m.ea.r1_meta.empty();
          auto pf_far = [&](size_t i) __attribute__((always_inline)) {
            const uint32_t xa = xp[i];
            __builtin_prefetch(m.root_trans.data() + xa, 0, 1);
            if (bsr_a0 && xa < m.V) __builtin_prefetch(bsr_a0 + (xa >> 6), 0, 1);
            if (has_r1 && xa < m.V) __builtin_prefetch(m.ea.r1_meta.data() + xa, 0, 1);
          };
          auto pf_near = [&](size_t i) __attribute__((always_inline)) {
            const uint32_t xa = xp[i];
            if (xa == w || !ea_r1_possible(bsr_a0, xa)) return;
            if (xa < m.V) m.ea_prefetch_r1(xa, a0);
            const size_t rt = size_t(m.root_trans[xa]);
            if (rt && rt < n_states) m.prefetch_node_range(rt);
          };
          constexpr size_t kFar = 24, kNear = 12;
          for (size_t i = 0; i < std::min(np, kFar); ++i) pf_far(i);
          for (size_t i = 0; i < std::min(np, kNear); ++i) pf_near(i);
          for (size_t i = 0; i < np; ++i) {
            if (i + kFar < np) pf_far(i + kFar);
            if (i + kNear < np) pf_near(i + kNear);
            const uint32_t x = xp[i];
            if (x == w || !ea_r1_possible(bsr_a0, x)) continue;
            StateRef x_a0 = left_follow(ctx.full_st, ref_of(m.root_trans[x]), x, a0);
            if (x_a0.kind() == StateRef::Node3) { m.prefetch_node(size_t(x_a0.a)); m.prefetch_node_range(size_t(x_a0.a)); }
            if (!x_a0) continue;
            ++ov[0];
            for (uint32_t j = 1; j < lim && (x_a0 = ctx.full_st.next_ref(x_a0, seq[j])); ++j) ++ov[j];
          }
        }
      });
      const uint32_t* ca0p = splits.first_piece.data();
      // Token flags (bit0: candidate word; bit1: candidate first piece) + per-word first-piece lists for multi-split.
      std::vector<uint8_t> flags(m.V, 0u);
      uint8_t* flp = flags.data();
      ctx.wfp_off.assign(size_t(m.V) + 1, 0u);
      auto word_fps = [&](uint32_t w, std::vector<uint32_t>& out) {
        out.clear();
        for (uint32_t h = splits.head[w]; h; h = splits.next[h]) {
          const uint32_t fp = splits.sequence(h - 1u)[0];
          if (fp < m.V) out.push_back(fp);
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
      };
      auto pass_multi = [&](auto&& fn) {
        parallel_for(size_t(m.V), ctx.nt, [&](size_t lo, size_t hi, int) {
          std::vector<uint32_t> tmp;
          for (size_t w = lo; w < hi; ++w) if (ca0p[w] == kMultiSplit) { word_fps(uint32_t(w), tmp); fn(uint32_t(w), tmp); }
        });
      };
      parallel_for(size_t(m.V), ctx.nt, [&](size_t lo, size_t hi, int) {
        for (size_t w = lo; w < hi; ++w) {
          if (!splits.head[w]) continue;
          __atomic_fetch_or(flp + w, uint8_t(1u), __ATOMIC_RELAXED);
          for (uint32_t h = splits.head[w]; h; h = splits.next[h]) {
            const uint32_t fp = splits.sequence(h - 1u)[0];
            if (fp < m.V) __atomic_fetch_or(flp + fp, uint8_t(2u), __ATOMIC_RELAXED);
          }
        }
      });
      pass_multi([&](uint32_t w, const auto& tmp) { ctx.wfp_off[size_t(w) + 1] = uint32_t(tmp.size()); });
      if (std::any_of(ctx.wfp_off.begin(), ctx.wfp_off.end(), [](uint32_t x) { return x != 0u; })) {
        std::partial_sum(ctx.wfp_off.begin(), ctx.wfp_off.end(), ctx.wfp_off.begin());
        ctx.wfp_vals.resize(ctx.wfp_off.back());
        pass_multi([&](uint32_t w, const auto& tmp) {
          std::copy(tmp.begin(), tmp.end(), ctx.wfp_vals.begin() + ptrdiff_t(ctx.wfp_off[w]));
        });
      }
      // Edge-balanced chunks (~8 per worker, capped by the dense histogram budget); scan and pack left_hot_v.
      const int ntb = worker_count(n_states, ctx.nt);
      const size_t cnt_budget = std::max<size_t>(size_t(ntb), (size_t(16) << 20) / (sizeof(uint64_t) * std::max<size_t>(1, size_t(m.V))));
      const size_t want_nc = std::max<size_t>(size_t(ntb) * 8, 8);
      const size_t n_chunks = std::max<size_t>(1, ctx.sparse_mode ? want_nc : std::min(want_nc, cnt_budget));
      const auto v_sp = make_edge_splits(int(n_chunks));
      std::vector<LHChunkBuf> cbufs(n_chunks);
      std::vector<std::vector<uint64_t>> lcnt(ctx.sparse_mode ? 0u : n_chunks);
      const int ntw = worker_count(n_chunks, ctx.nt);
      std::atomic<size_t> next_ch{0};
      parallel_for(size_t(ntw), ntw, [&](size_t, size_t, int) {
        size_t last_items = 1024;
        for (size_t ch = next_ch.fetch_add(1, std::memory_order_relaxed); ch < n_chunks;
             ch = next_ch.fetch_add(1, std::memory_order_relaxed)) {
          uint64_t* cp = ctx.sparse_mode ? nullptr : (lcnt[ch].assign(m.V, 0), lcnt[ch].data());
          auto& b = cbufs[ch];
          b.reserve(last_items + (last_items >> 2) + 64u);  // edge-balanced chunks have similar yield
          scan_deep_left_nodes(v_sp[ch], v_sp[ch + 1], ca0p, flags.data(), ctx, [&](IdxT v, uint32_t w) {
            if (cp) ++cp[w];
            b.push(v, w);
          });
          last_items = b.v.size();
        }
      });
      free_vec(ctx.wfp_off);
      free_vec(ctx.wfp_vals);
      const size_t tot = ctx.sparse_mode ? size_t(0) : prefix_sum_tcnt(lcnt, ctx.left_hot_off, m.V, ctx.nt);
      if (ctx.sparse_mode) {
        auto& off = ctx.left_hot_off;
        off.assign(size_t(m.V) + 1, 0ULL);
        for (const auto& b : cbufs) for (uint32_t w : b.w) ++off[w];
        std::partial_sum(off.begin(), off.end(), off.begin());
        ctx.left_hot_v.resize(size_t(off.back()));
        for (size_t t = n_chunks; t-- > 0;) {
          const auto& b = cbufs[t];
          for (size_t i = b.v.size(); i-- > 0;) ctx.left_hot_v[size_t(--off[b.w[i]])] = b.v[i];
          cbufs[t].release();
        }
      } else {
        ctx.left_hot_v.resize(tot);
        if (tot >= 65536u && ctx.nt > 1)
          parallel_for(tot, ctx.nt, [&](size_t lo, size_t hi, int) {
            for (size_t i = lo; i < hi; i += 4096u / sizeof(IdxT)) ctx.left_hot_v[i] = IdxT(0);
          });
        parallel_for(n_chunks, int(n_chunks), [&](size_t t0, size_t t1, int) {
          for (size_t t = t0; t < t1; ++t) {
            uint64_t* cur = lcnt[t].data();
            const auto& b = cbufs[t];
            for (size_t i = 0, n = b.v.size(); i < n; ++i) ctx.left_hot_v[size_t(cur[b.w[i]]++)] = b.v[i];
            cbufs[t].release();
          }
        });
      }
      splits.build_overlaps(m, ctx.left_hot_off, ctx.left_hot_v, n_states, ctx.nt);
      free_vec(splits.first_piece);
    }
    ag_trim_heap();
    if (any_split) prepare_contexts(splits, ctx.nt);
    if (ctx.sparse_mode) discover_sparse_demand(ctx);
    if (ctx.use_cache || ctx.nt == 1) ctx.doc_order = m.template sorted_docs<uint32_t>();
    else parallel_bucket_sort_desc(ctx.nd, ctx.nt, 2ULL, [&](size_t d) { return uint64_t(m.doc_starts[d + 1] - m.doc_starts[d]); }, ctx.doc_order);
    return !ctx.doc_order.empty();
  }

  struct WorkerOut {
    BigVec<double> local_gain;
    ZeroBuf<BaseWordGradD> g_base_num;
    ContinuationPrior prior{};
    BigVec<GenLeftHit> gen_left;
    size_t gen_compact_at = 524288u;
    void init(size_t nc, uint32_t V) { local_gain.assign(nc, 0.0); g_base_num.alloc_zero(V); }
    void compact_gen_left() {
      if (gen_left.size() <= 1u) return;
      std::sort(gen_left.begin(), gen_left.end(), [](const GenLeftHit& a, const GenLeftHit& b) {
        return a.gid != b.gid ? a.gid < b.gid : a.context < b.context;
      });
      size_t out = 0;
      for (size_t i = 0; i < gen_left.size(); ) {
        GenLeftHit acc = gen_left[i++];
        while (i < gen_left.size() && gen_left[i].gid == acc.gid && gen_left[i].context == acc.context) {
          acc.occ += gen_left[i].occ;
          acc.owner = merge_doc_owner(acc.owner, gen_left[i++].owner);
        }
        gen_left[out++] = acc;
      }
      gen_left.resize(out);
    }
    // Store the three nearest units on either side. A previous hit is one
    // unit: it expands to different suffixes on the two sides of the edit.
    template <typename Cand> inline void track_gen_match(Cand& gs, const uint32_t* doc, uint32_t i, uint32_t doc_id, bool finish = false) {
      const uint32_t gap = i - gs.last_end;
      if (gs.hits) {
        auto right = [&](uint32_t j) {
          return j < gap ? doc[gs.last_end + j] : (finish ? kGenBoundary : kGenAdjacent);
        };
        gen_left.push_back({gs.gid, {gs.left[0], gs.left[1], gs.left[2], right(0), right(1), right(2)}, doc_id, 1ULL});
        if (gen_left.size() >= gen_compact_at) {
          compact_gen_left();
          gen_compact_at = std::max<size_t>(524288u, 2u * gen_left.size());
        }
      }
      if (!finish) for (uint32_t j = 3u; j-- > 0u; ) {
        if (j < gap) gs.left[j] = doc[i - 1u - j];
        else if (!gs.hits) gs.left[j] = kGenBoundary;
        else gs.left[j] = j == gap ? kGenAdjacent : gs.left[j - gap - 1u];
      }
    }
  };

  void scan_corpus_pre(LooCtx& ctx, std::vector<WorkerOut>& workers, BridgeBank& bank) const {
    const size_t n_cands = ctx.n_cands, nd = ctx.nd;
    const int nt = ctx.nt;
    // Scale the shared bridge cache with corpus/state size so low-thread runs do not saturate early.
    constexpr size_t kMaxBankSets = size_t(1) << 20;
    size_t bank_cap = std::min(kMaxBankSets,
        std::max(size_t(std::min(nt, 32)) * 8192, std::min<size_t>(m.total_tokens / 512, n_states / 64)));
    if (ctx.sparse_mode) bank_cap = std::min(bank_cap, std::max<size_t>(1, n_cands) * 64);
    bank = BridgeBank(n_states > 8192 ? std::min<size_t>(bank_cap, m.total_tokens / 64) : 0);
    ctx.R1_Z.assign(nd, 0.0);
    ctx.R2_Z.assign(nd, 0.0);
    ctx.base_lost.assign(nd, 0);
    ctx.caux.assign(n_cands, CandAuxF{});
    ctx.gen_moments.resize(ctx.gen.n_gen);
    if (ctx.gen.expands_vocab) ctx.gen_loc_prior.resize(ctx.gen.n_gen);
    ctx.cand_owner.assign(n_cands, kNone32);
    if (top != UINT32_MAX) ctx.held_occ.resize(ctx.splits.offsets.back());
    ctx.base_zero.assign(m.V, BaseZeroAcc{});
    ctx.first.keys.assign(nd, UINT64_MAX);
    ctx.caux_locks = std::vector<TTASLock>(2048);
    workers.resize(static_cast<size_t>(nt));
  }

  // Merge per-worker contributions (in worker order, preserving accumulation order) over parallel index ranges.
  template <typename Merge>
  static void reduce_workers(const std::vector<WorkerOut>& workers, size_t n, int nt, Merge&& merge) {
    parallel_for(n, nt, [&](size_t lo, size_t hi, int) {
      for (size_t i = lo; i < hi; ++i) for (const auto& wk : workers) merge(i, wk);
    });
  }

  void scan_corpus_post(LooCtx& ctx, std::vector<WorkerOut>& workers, BridgeBank& bank, double* out_gains) const {
    auto& splits = ctx.splits;
    const size_t n_cands = ctx.n_cands;
    const int nt = ctx.nt;
    if (!ctx.input.nodes.lo16.empty()) ctx.alpha_by_start = std::move(ctx.input.nodes.lo16);
    else if (ctx.alpha_src == 2) ctx.alpha_by_start_w32 = std::move(ctx.input.nodes.w32);
    ctx.input = {};
    release_all(ctx.gen.edits, splits.hot, splits.em_int1_bref, splits.pair_cnt_full, splits.first, splits.prefix_dst,
                splits.t0_merge, splits.head, splits.next, ctx.row_locks, ctx.edge_locks,
                ctx.caux_locks, ctx.doc_order, bank.sets);
    ctx.g_base_num.assign(m.V, BaseWordGradD{});
    reduce_workers(workers, n_cands, nt, [&](size_t c, const WorkerOut& wk) { out_gains[c] += wk.local_gain[c]; });
    if (ctx.sparse_mode) {
      auto merge_v = [&](size_t v) { for (const auto& wk : workers) ctx.g_base_num[v].merge(wk.g_base_num[v]); };
      for (size_t wi = 0; wi < ctx.act_base_bits.size(); ++wi)
        for (uint64_t b = ctx.act_base_bits[wi]; b; b &= b - 1) merge_v((wi << 6) + size_t(ctz64(b)));
    } else {
      reduce_workers(workers, m.V, nt, [&](size_t v, const WorkerOut& wk) { ctx.g_base_num[v].merge(wk.g_base_num[v]); });
    }
    if (ctx.gen.n_gen > 0u) {
      const size_t ng = ctx.gen.n_gen;
      if (ctx.gen.expands_vocab) for (const auto& wk : workers) ctx.prior.merge(wk.prior);
      // Reduce worker-local boundary counts into flat CSR (settle_contexts combines integer deltas & owners first).
      const size_t nwk = workers.size();
      std::vector<std::vector<uint64_t>> gcnt(nwk);
      parallel_for(nwk, int(nwk), [&](size_t t0, size_t t1, int) {
        for (size_t t = t0; t < t1; ++t) {
          workers[t].compact_gen_left();
          gcnt[t].assign(ng, 0ULL);
          for (const auto& lh : workers[t].gen_left) ++gcnt[t][lh.gid];
        }
      });
      const size_t total = prefix_sum_tcnt(gcnt, ctx.gen_left_off, ng, nt);
      if (nwk == 1) ctx.gen_boundaries.swap(workers.front().gen_left);
      else {
        ctx.gen_boundaries.resize(total);
        scatter_tcnt(gcnt, nwk, [&](size_t t) { return &workers[t].gen_left; }, [](const GenLeftHit& lh) { return lh.gid; },
                     [&](size_t p, const GenLeftHit& lh) { ctx.gen_boundaries[p] = lh; });
      }
    }
    free_vec(workers);
    ctx.first.index(m.V);
    const auto lengths = Empirical::length_histogram(m);
    ctx.first.denominators = Empirical::denominator_terms(n_cands, nt, m.V,
      [&](size_t cid) {
        const Rule& r = *ctx.rules[cid];
        return std::make_pair((int64_t(r.to.len) - int64_t(r.from.len)) * int64_t(match_count(ctx, cid)), r.new_vocab);
      },
      [&](int64_t delta, uint32_t v) {
        double sum = 0.0;
        for (auto [excluded, freq] : lengths) sum -= freq * FirstWords::loss(m.total_tokens - excluded, delta, m.V, v - m.V);
        return sum;
      });
    ag_trim_heap();
  }

  // ---- [6.7] Global Adjoint Accumulation (4 Emit -> 3 Settle) & Gain Finalization ----
  uint64_t match_count(const LooCtx& ctx, size_t cid) const {
    const uint32_t gid = ctx.gen.cid_to_gid[cid];
    return gid == UINT32_MAX ? uint64_t(m.root_occ[ctx.splits.words[cid]]) : ctx.gen.meta[gid].hits;
  }

  // Extract a `kbits`-bit digit at bit offset `sh` from a key split as [lo (lo_bits bits) | hi].
  static inline uint32_t split_digit(uint64_t lo, uint64_t hi, size_t lo_bits, size_t sh, size_t kbits) {
    if (sh >= lo_bits) return uint32_t(hi >> (sh - lo_bits));
    if (sh + kbits <= lo_bits) return uint32_t(lo >> sh);
    const size_t keep = lo_bits - sh, extra = kbits - keep;
    return uint32_t(((lo >> sh) & ((uint64_t(1) << keep) - 1u)) | ((hi & ((uint64_t(1) << extra) - 1u)) << keep));
  }

  // Stable LSD radix (one upfront histogram per digit, constant-digit skipped; scratch grows on demand).
  // Returns the buffer holding the sorted data (`a` or scratch). DigitFn(x, bit_shift, kbits) yields a digit.
  template <size_t kBits, size_t kPass, typename T, typename DigitFn>
  static T* radix_sort_core(BigVec<T>& scratch, T* a, size_t n, DigitFn&& dig) {
    static_assert(kPass <= 255);
    constexpr unsigned kBins = 1u << kBits;
    constexpr uint32_t kMask = kBins - 1u;
    uint32_t hist[kPass][kBins];
    std::memset(hist, 0, sizeof(hist));
    for (size_t i = 0; i < n; ++i) for (size_t p = 0; p < kPass; ++p) ++hist[p][dig(a[i], p * kBits, kBits) & kMask];
    uint8_t active[kPass];
    size_t n_act = 0;
    for (size_t p = 0; p < kPass; ++p) {
      unsigned seen = 0;
      for (unsigned b = 0; b < kBins; ++b) if (hist[p][b] && ++seen > 1u) { active[n_act++] = uint8_t(p); break; }
    }
    if (!n_act) return a;
    scratch.resize(n);
    T *src = a, *dst = scratch.data();
    for (size_t ai = 0; ai < n_act; ++ai) {
      const size_t p = active[ai];
      uint32_t off[kBins], acc = 0;
      for (unsigned b = 0; b < kBins; ++b) { off[b] = acc; acc += hist[p][b]; }
      for (size_t i = 0; i < n; ++i) dst[off[dig(src[i], p * kBits, kBits) & kMask]++] = src[i];
      std::swap(src, dst);
    }
    return src;
  }

  // Width-adaptive stable sort (kTotalBits key width; may reorder ties differently from std::sort only when stable):
  // insertion for tiny n, std::sort for tiny-mid n, 11-bit bins for large n, 8-bit otherwise.
  template <size_t kTotalBits, typename T, typename DigitFn, typename LessFn>
  static T* stable_sort_adaptive(BigVec<T>& scratch, T* a, size_t n, DigitFn&& dig, LessFn&& less) {
    if (n < 2) return a;
    if (n <= 24u) {
      for (size_t i = 1; i < n; ++i) {
        T key = a[i];
        size_t j = i;
        while (j && less(key, a[j - 1])) { a[j] = a[j - 1]; --j; }
        a[j] = key;
      }
      return a;
    }
    if (n < 96u || n >= UINT32_MAX) { std::sort(a, a + n, less); return a; }
    return n >= 2048u ? radix_sort_core<11, (kTotalBits + 10) / 11>(scratch, a, n, dig)
                      : radix_sort_core<8, (kTotalBits + 7) / 8>(scratch, a, n, dig);
  }

  void accumulate_global_adjoint(LooCtx& ctx) const {
    double w_invZ = 0.0;
    for (size_t d = 0; d < ctx.nd; ++d) {
      ctx.sum_R1_Z += ctx.R1_Z[d];
      ctx.sum_R2_Z += ctx.R2_Z[d];
      if (m.tot_c1 > ctx.base_lost[d]) w_invZ += ctx.R1_Z[d] / double(m.tot_c1 - ctx.base_lost[d]);
    }
    if (ctx.held_occ.empty()) free_vec(ctx.R2_Z);
    ctx.avg_invZ0 = (ctx.sum_R1_Z > 0.0) ? (w_invZ / ctx.sum_R1_Z) : (m.tot_c1 ? 1.0 / double(m.tot_c1) : 0.0);
    parallel_bucket_sort_desc(ctx.n_cands, ctx.nt, 0ULL, [&](size_t c) { return match_count(ctx, c); }, ctx.cid_order);
  }

  struct RowReach {
    double sum = 0.0, sum_sq = 0.0, occurrences = 0.0;
    IdxT max_cold = 0;
    void add(double first, double second, IdxT occ, bool always_hot) {
      sum += first; sum_sq += second; occurrences += double(occ);
      if (!always_hot) max_cold = std::max(max_cold, occ);
    }
    bool needs_recount(uint64_t positions) const {
      if (occurrences < double(positions) || !sum_sq) return false;
      // Use the same rounding envelope for sparse and dense slots. At equality the
      // Cauchy–Schwarz test is inconclusive; recount instead of trusting the last bit.
      constexpr double uf = std::numeric_limits<float>::epsilon() / 2, ud = std::numeric_limits<double>::epsilon() / 2;
      const double error = 3 * (double(max_cold) * uf + (occurrences + 8) * ud);
      const double bound = double(positions) * sum_sq;
      return bound - sum * sum <= bound * error;
    }
  };

  [[gnu::always_inline]] static inline double keep_frac(uint64_t loc, uint64_t occ) {
    return !loc ? 1.0 : (loc < occ ? double(occ - loc) / double(occ) : 0.0);
  }

  template <typename T>
  [[gnu::always_inline]] static inline void pf(const T* p) { __builtin_prefetch(p, 0, 1); }

  [[gnu::noinline]] void finalize_gains(LooCtx& ctx, double* out_gains, bool use_cache,
                                       std::vector<uint8_t>& replay) const {
    const uint32_t kH = use_cache ? kCacheHorizon : std::min(kDeleteHorizon, top);
    const bool sparse = ctx.sparse_mode;
    const auto &splits = ctx.splits, &n3_rb = ctx.n3_rb, &full_st = ctx.full_st;
    const auto &row_grad = ctx.row_grad, &hi_row_grad = ctx.hi_row_grad;
    const auto &n3_edge_slot = ctx.n3_edge_slot, &hi_n3_slot = ctx.hi_n3_slot;
    const uint16_t* leaf_alpha_ptr = ctx.leaf_edge_alpha.data();
    const uint16_t *p2_s0_ptr = ctx.p2_slot0.data(), *p2_s1_ptr = ctx.p2_slot1.data();
    const size_t n_cands = ctx.n_cands, M = ctx.M, lbase = ctx.lbase;
    const int nt = ctx.nt;
    const Discounts& fd = m.discounts;
    const typename CM::template Statistics<false> cm_full{m, nullptr};
    auto alpha_at = [&](size_t p, uint32_t depth) __attribute__((always_inline)) -> uint16_t {
      const size_t s = p - size_t(depth);
      return depth < m.max_doc_len && s < M ? ctx.alpha_slot(s) : 0u;
    };
    struct EdgeOwner { uint32_t doc, cnt; };
    // Shared slots already report kShared32 and zero count. Only empty slots inherit the owner.
    auto owner = [](const auto& s, uint32_t fallback) -> EdgeOwner {
      return {s.empty() ? fallback : s.zero_doc(), s.zero_cnt()};
    };
    auto dense_n3_owner = [&](size_t es, uint32_t fallback) __attribute__((always_inline)) {
      return owner(read_tagged(false, n3_rb.rank(es), n3_edge_slot, hi_n3_slot), fallback);
    };
    auto read_n3_owner = [&](IdxT v, uint32_t tok, uint64_t es, uint32_t fallback) __attribute__((always_inline)) -> EdgeOwner {
      if (!sparse) return dense_n3_owner(size_t(es), fallback);
      const uint64_t ev = ctx.sparse_edges.find(v, tok);
      if (ev == SparseEdgeMap::kMiss || (ev >> SparseEdgeMap::kKindShift) != 0u) return {fallback, 0u};
      return owner(hi_n3_slot[size_t(ev & SparseEdgeMap::kSlotMask)], fallback);
    };
    auto edge_owner_slot = [&](IdxT v, uint32_t tok, uint64_t es, const StateRef& dst, uint32_t parent_owner) __attribute__((always_inline)) -> uint32_t {
      if (!dst) return kNone32;
      if (dst.kind() == StateRef::Leaf) return doc_of(ctx, size_t(dst.a));
      if (dst.kind() == StateRef::Pair2) {
        const uint32_t d0 = doc_of(ctx, size_t(dst.a)), d1 = doc_of(ctx, size_t(dst.b));
        return (d0 == d1) ? d0 : kShared32;
      }
      if (v && size_t(v) < n_states && es < CM::kInlineSlotFlag) return read_n3_owner(v, tok, es, parent_owner).doc;
      return parent_owner;
    };
    auto in_local_old = [&](size_t pos, uint32_t own, uint32_t w_cand) -> bool {
      const size_t dbeg = m.doc_starts[own] + 1;
      for (uint32_t dt = 1, lim = uint32_t(std::min<size_t>(kH, pos >= dbeg ? pos - dbeg : 0)); dt <= lim; ++dt) if (m.corpus_at(pos - dt) == w_cand) return true;
      return false;
    };
    // General rules replay only actual matches and their right windows, not every occurrence of src[0].
    auto in_local_gen = [&](size_t pos, uint32_t own, const GenRuleMeta& gm) -> bool {
      const size_t dbeg = m.doc_starts[own] + 1, dend = m.doc_starts[own + 1];
      const size_t back = size_t(gm.p) + kH - 1u;
      const size_t lo = pos >= dbeg + back ? pos - back : dbeg;
      auto match = [&](size_t i) { return m.corpus_at(i) == gm.src[0] && m.slice_equals(i, gm.src, gm.p); };
      if (dend - dbeg < gm.p) return false;
      for (size_t i = std::min(pos, dend - gm.p) + 1; i-- > lo; ) {
        if (!match(i)) continue;
        // Even a rejected start is covered by an accepted one at most p-1 places earlier.
        if (gm.ov_ratio == 1.0 || lo == dbeg || i - lo >= gm.p - 1u) return true;
        // Only the trailing fringe is ambiguous. Replay the connected run of overlapping starts.
        size_t first = i;
        for (size_t j = i; j > dbeg && first - j < gm.p - 1u; )
          if (match(--j)) first = j;
        size_t next = first;
        while (next < lo) next += match(next) ? gm.p : 1u;
        return next <= i;
      }
      return false;
    };
    auto est_p_old_deep_slow = [&](size_t tgt, uint32_t own, uint32_t y_own, uint32_t max_gk) __attribute__((noinline)) -> double {
      const size_t dbeg = m.doc_starts[own] + 1;
      const uint32_t avail = uint32_t(std::min<size_t>(tgt - dbeg, std::min<uint32_t>(max_gk - 1u, 8u)));
      Cursor st = m.init_cursor(m.corpus_at(tgt - avail));
      for (uint32_t k = avail - 1u; k > 0; --k) st.advance(cm_full, m.corpus_at(tgt - k), 0);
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
      IdxT dst = 0;
      IdxT cur = st.v3;
      for_node_levels<true>(cur, cl, 1u, [&](const NodeLevel& lv) {
        // A shorter context followed by the same token is a suffix of the previous transition.
        dst = dst && size_t(dst) < n_states ? m.clamp_len_flat(dst, lv.depth + 1u)
          : lv.depth == 1u ? m.ea_trans_r1(m.corpus_at(tgt - 1), lv.v, y_own) : m.trans(lv.v, y_own);
        if (lv.longest) if (const Row ro = flat_cont_n3(m, lv.v).row; ro.total) {
          uint32_t cy = 0;
          if (dst) cy = (size_t(dst) >= lbase) ? uint32_t(m.leaf_pos_of(dst) != tgt)
            : (size_t(dst) >= n_states ? uint32_t(doc_of(ctx, size_t(m.p2_of(dst).p0)) != own || doc_of(ctx, size_t(m.p2_of(dst).p1)) != own)
                                       : uint32_t(full_st.cstar(LinkT(lv.depth), dst)));
          ro.append_to(ch, cy, fd.at(lv.depth + 1u, Discounts::rbin(ro.total)));
        }
        if (const uint32_t hi = lv.hi(); hi > lv.floor) if (const uint32_t deg = m.deg_non_sep(lv.v))
          ch.append_interval(fd.product(lv.floor + 1u, hi, Discounts::rbin(deg)), deg, dst && (size_t(dst) < lbase || m.leaf_pos_of(dst) != tgt));
        return true;
      });
      return std::max(ch.apply(m.p1[y_own]), 1e-12);
    };
    auto est_p_old_deep = [&](size_t tgt, uint32_t own, uint32_t y_own, uint32_t max_gk) __attribute__((always_inline)) -> double {
      if (max_gk <= 1u || tgt <= m.doc_starts[own] + 1) return std::max(m.p1[y_own], 1e-12);
      return est_p_old_deep_slow(tgt, own, y_own, max_gk);
    };
    auto prefetch_pold_target = [&](size_t tgt) __attribute__((always_inline)) {
      for (size_t k = 0; k <= 8u && tgt >= k; ++k) prefetch_corpus(tgt - k);
      pf(ctx.block_doc.data() + (tgt >> kBlockShift));
      if (tgt >= 8u) pf(ctx.block_doc.data() + ((tgt - 8u) >> kBlockShift));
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
    parallel_lpt2(n_cands, std::min(n_cands, size_t(nt) * 64), 16, nt, [&](size_t idx_lo, size_t idx_hi) {
      struct RowGrp {
        IdxT v;
        uint32_t eb, ee;
        int32_t dT = 0, bins[4]{};  // Bin zero absorbs absent edges; discounts use bins 1, 2 and 3+.
        uint64_t row_loc = 0;
      };
      struct EmInfo { IdxT dst = 0, slot = 0; uint8_t kind = 0; };
      struct EdgeMod {
        uint64_t e_slot;
        uint32_t c_old;
        int32_t dc;
        uint32_t src_owner;
        IdxT loc_occ;
        uint32_t dropped_cs = 0, row_loc = 0;
        void merge(const EdgeMod& b) {
          dc = int32_t(int64_t(dc) + b.dc);
          loc_occ = static_cast<IdxT>(std::min<uint64_t>(uint64_t(loc_occ) + uint64_t(b.loc_occ), uint64_t(std::numeric_limits<IdxT>::max())));
          src_owner = merge_doc_owner(src_owner, b.src_owner);
          row_loc += b.row_loc;
          dropped_cs += b.dropped_cs;
        }
      };
      // Unit changes need only an owner or a local count. Transfers and non-fitting changes use side records.
      constexpr uint32_t kRowOnly = kMaxVocab, kSmallCount = 1u << 5;
      static_assert(kRowOnly < (1u << 23));
      struct Event {
        // Only general rules shrink raw counts. They emit one reduced event per (v, y).
        enum Op : uint32_t { Add, Remove, RemoveLocal, Count, Extra, Shrink, PrivateShrink };
        struct Direct { IdxT slot, arg; };
        IdxT v;
        uint32_t y : 23, count : 5, inl : 1, op : 3;
        union { Direct direct; size_t index; };
        EdgeMod read(const BigVec<EdgeMod>& extra) const {
          if (op >= Extra) return extra[index];
          const uint64_t es = direct.slot == std::numeric_limits<IdxT>::max() ? UINT64_MAX : direct.slot | (inl ? CM::kInlineSlotFlag : 0);
          if (op == Add) return {es, count, 1, uint32_t(direct.arg), 0};
          if (op == Count) return {es, count, int32_t(direct.arg), kShared32, 0};
          return {es, count, -1, kShared32, direct.arg, 0, op == RemoveLocal ? uint32_t(direct.arg) : 0u};
        }
      };
      struct Feedback { uint32_t y; uint8_t op; EdgeMod em; EmInfo info; uint32_t cn; };
      struct LayerBirthHit {
        // Both positions and the covered lengths fit below the high bit (can_run_turbo).
        IdxT tgt : sizeof(IdxT) * 8 - 1, has_oth : 1;
        IdxT len : sizeof(IdxT) * 8 - 1, match : 1;
        Affine ch_new;
        Affine old_layer(const Discounts& fd) const {
          if (!has_oth) return {};
          const double d = fd.at(len + 1u, 0)[0];
          return {match ? 1.0 - d : 0.0, d};
        }
      };
      struct LayerBirthSrc {
        StateRef sr{};
        uint32_t sl = 0u, yn = UINT32_MAX, cnt = 0u;
        static LayerBirthSrc one(uint32_t y, uint32_t c) { return {{}, 0u, y, c}; }
        static LayerBirthSrc row(const StateRef& r, uint32_t l) { return {r, l, UINT32_MAX, 0u}; }
      };
      struct EmitCarry {
        uint32_t emitted_t0_a0_mask = 0u;
        StateRef v_full_B{};
        double dL_rep_layer_birth = 0.0;
      };
      std::vector<std::pair<uint32_t, int32_t>> dc0_list;
      std::vector<uint32_t> new_left_own;
      BigVec<Event> emods, emods_scratch;
      BigVec<EdgeMod> extra;
      BigVec<RowGrp> rgrps;
      BigVec<Feedback> eminfo;
      BigVec<LayerBirthHit> layer_births, lb_scratch;
      struct ZeroBirthHit { IdxT tgt; uint32_t depth; double delta; };
      BigVec<ZeroBirthHit> zero_births;
      struct GenTriple { uint32_t u, v, prev, owner; int64_t delta; uint32_t key() const { return u; } };
      struct GenQuad {
        IdxT row;
        uint32_t u1, u2, v, prev, owner;
        int64_t delta;
        IdxT key() const { return row; }
      };
      std::vector<GenTriple> gen_triples;
      std::vector<GenQuad> gen_quads;
      constexpr size_t kEdgeBatch = 1024;
      emods.reserve(kEdgeBatch);
      rgrps.reserve(256);
      eminfo.reserve(kEdgeBatch);
      layer_births.reserve(128);
      zero_births.reserve(128);
      for (size_t idx = idx_lo; idx < idx_hi; ++idx) {
        const size_t cid = ctx.cid_order[idx];
        if (replay[cid]) continue;
        const uint64_t H = match_count(ctx, cid);
        const uint32_t gid = ctx.gen.cid_to_gid[cid];
        const bool is_g = gid != UINT32_MAX;
        if (!H) continue;
        const uint32_t w = splits.words[cid];
        const uint32_t len_b = is_g ? ctx.gen.meta[gid].q : splits.length(cid);
        const uint32_t p_lim = is_g ? 0u : std::min(len_b, kMaxB);
        const uint32_t* seq = splits.sequence(cid);
        const uint32_t a0 = seq[0], a_last = seq[len_b - 1u];
        const IdxT rw_id = is_g ? IdxT(0) : splits.root[cid];
        const StateRef rw = is_g ? ctx.gen.meta[gid].S_src : ref_of(rw_id);
        const uint32_t w_owner = ctx.cand_owner[cid];
        const bool private_split = !is_g && !ctx.held_occ.empty() && w_owner < kShared32;
        auto outside_frac = [&](uint32_t j) {
          const uint32_t held = ctx.held_occ[splits.offsets[cid] + j];
          return held ? 1.0 - double(held) / double(m.root_occ[seq[j]]) : 1.0;
        };
        const size_t l1_b = is_g ? 0u : size_t(ctx.left1_off[w]);
        const size_t l1_e = is_g ? 0u : size_t(ctx.left1_off[w + 1]);
        dc0_list.clear();
        new_left_own.clear();
        emods.clear();
        extra.clear();
        if (!is_g) {
          // A left context contributes at most one transfer.
          const size_t left = ctx.left_hot_off[w + 1] - ctx.left_hot_off[w] + l1_e - l1_b;
          extra.reserve(left);
          if (H > kEdgeBatch) {
            emods.reserve(left + std::min<uint64_t>(H * p_lim, n_states));
            layer_births.reserve(std::min<uint64_t>(H, n_states));
          }
        }
        layer_births.clear();
        zero_births.clear();
        auto next_tok = [&](size_t p) __attribute__((always_inline)) -> uint32_t {
          return (p + 1 < M) ? m.corpus_at(p + 1) : m.V;
        };
        auto map_w_a0 = [&](uint32_t t) __attribute__((always_inline)) -> uint32_t { return (t == w) ? a0 : t; };
        auto push_row = [&](IdxT v, IdxT n) {
          emods.push_back({v, kRowOnly, 0, 0, Event::Count, {{0, n}}});
        };
        auto push_extra = [&](IdxT v, uint32_t y, EdgeMod change, typename Event::Op op = Event::Extra) {
          Event event{v, y, 0, 0, op, {}};
          event.index = extra.size();
          emods.push_back(event);
          extra.push_back(change);
        };
        auto push_emod = [&](IdxT v, uint32_t y, uint32_t co, int32_t dc, uint32_t ow, uint64_t es, IdxT lo = 0, bool local = false) {
          if (co >= kSmallCount || (dc != 1 && ow != kShared32)) {
            push_extra(v, y, {es, co, dc, ow, lo});
            if (local) extra.back().row_loc = uint32_t(lo);
            return;
          }
          const auto op = dc == -1 ? (local ? Event::RemoveLocal : Event::Remove) : dc == 1 ? Event::Add : Event::Count;
          const IdxT arg = dc == -1 ? lo : dc == 1 ? ow : uint32_t(dc);
          emods.push_back({v, y, co, uint32_t((es & CM::kInlineSlotFlag) != 0), op, {{IdxT(es), arg}}});
        };
        EmitCarry carry{};
        RowReach rows, bin_changes;
        uint64_t support = H;
        auto cover = [&](uint32_t y) {
          if (support < m.total_tokens && y < m.V) support += m.root_occ[y];
        };
        for (uint32_t s = 0; s + 1u < p_lim; ++s) {
          if (seq[s + 1u] != a0 || !std::equal(seq + (len_b - 1u - s), seq + len_b, seq)) continue;
          const StateRef rx = root_ref_of(seq[len_b - 2u - s]);
          if (full_st.next_ref(rx, w) && !full_st.walk_ref(rx, seq, s + 2u)) carry.emitted_t0_a0_mask |= (1u << s);
        }
        auto clb_precheck = [&](IdxT par, uint32_t tok_c, uint64_t es_c, const StateRef& dst, uint32_t gk, bool is_one,
                                uint32_t src_ow, uint32_t& n_occ) __attribute__((always_inline)) -> bool {
          n_occ = 0;
          if (gk > top || !dst) return false;
          if (dst.kind() != StateRef::Node3) return true;
          if (!dst.a || size_t(dst.a) >= n_states || es_c >= CM::kInlineSlotFlag || !par || size_t(par) >= n_states) return false;
          const LinkT dl = m.node_len(size_t(dst.a));
          if (is_one ? (dl < LinkT(gk)) : (dl != LinkT(gk))) return false;
          const auto [own, count] = read_n3_owner(par, tok_c, es_c, kShared32);
          if (!count || own >= kShared32 || own == src_ow || own == w_owner) return false;
          n_occ = count;
          return true;
        };
        auto clb_core = [&](const StateRef& dst, uint32_t gk, const LayerBirthSrc& src, uint32_t src_ow, uint32_t n_occ,
                            const Row* pre_src_row) __attribute__((noinline)) {
          const bool is_one = !src.sr;
          const bool is_n3 = !is_one && src.sr.kind() == StateRef::Node3;
          bool rep_use_take = false;
          uint32_t sy[2]{}, sc[2]{}, n_it = 0u;
          Row src_row{};
          auto set_single = [&](uint32_t y, uint32_t c) { sy[0] = y; sc[0] = c; n_it = 1u; rep_use_take = true; };
          if (is_n3) {
            src_row = pre_src_row ? *pre_src_row
                                  : (gk == top ? full_st.node_raw(src.sr.a, nullptr) : flat_cont_n3(m, src.sr.a, src.sl).row);
            if (!src_row.total) return;
          } else {
            if (is_one) {
              if (!src.cnt) return;
              set_single(src.yn, src.cnt);
            } else if (src.sr.kind() == StateRef::Leaf) {
              const uint32_t yr = next_tok(size_t(src.sr.a));
              if (yr >= m.V) return;
              set_single(map_w_a0(yr), 1u);
            } else {
              const size_t pa = size_t(src.sr.a), pb = size_t(src.sr.b);
              const uint32_t ya = map_w_a0(next_tok(pa)), yb = map_w_a0(next_tok(pb));
              if (ya < m.V && ya == yb) {
                set_single(ya, gk == top ? 2u : uint32_t(full_st.cstar_p2(LinkT(src.sl), pa + 1, pb + 1)));
              } else {
                // The hit budget is shared: visit successors in token order, not corpus order.
                if (ya < m.V) { sy[n_it] = ya; sc[n_it++] = 1u; }
                if (yb < m.V) { sy[n_it] = yb; sc[n_it++] = 1u; }
                if (n_it == 2u && sy[0] > sy[1]) std::swap(sy[0], sy[1]);
              }
            }
            for (uint32_t k = 0; k < n_it; ++k) src_row.add(sc[k]);
          }
          auto src_cnt_of = [&](uint32_t tok) -> uint32_t {
            if (!is_n3) {
              uint32_t c = 0u;
              for (uint32_t k = 0; k < n_it; ++k) if (sy[k] == tok) c += sc[k];
              return c;
            }
            auto count = [&](uint32_t y) -> uint32_t {
              const IdxT dst = m.trans(src.sr.a, y);
              return !dst ? 0u : (gk == top ? uint32_t(m.occ_any(dst)) : uint32_t(full_st.cstar(LinkT(src.sl), dst)));
            };
            return count(tok) + (tok == a0 ? count(w) : 0u);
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
            layer_births.push_back({static_cast<IdxT>(tgt), has_oth, gk, y_own == y_oth, rn.layer(cy, fd.at(gk + 1u, Discounts::rbin(rn.total)))});
          };
          if (dst.kind() == StateRef::Leaf) return on_pos(size_t(dst.a), m.V);
          if (dst.kind() == StateRef::Pair2) {
            const size_t pa = size_t(dst.a), pb = size_t(dst.b);
            const bool same = (doc_of(ctx, pa) == doc_of(ctx, pb));
            on_pos(pa, same ? m.V : next_tok(pb));
            return on_pos(pb, same ? m.V : next_tok(pa));
          }
          const IdxT dv = dst.a;
          if (!src_row.total) return;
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
          } else common_followers_full(dst, src.sr, [&](uint32_t yf, const StateRef& d_dst, const StateRef& d_src) {
            const uint32_t om = uint32_t(occ_ref(d_dst));
            const uint32_t cy = gk == top ? uint32_t(occ_ref(d_src)) : uint32_t(full_st.cstar_ref(LinkT(src.sl), d_src, nullptr));
            if (om && cy) add_rep_match(yf, om, cy);
          });
          if (n_occ > c_match_tot) carry.dL_rep_layer_birth += double(n_occ - c_match_tot) * (-fast_log2_pos(std::max(std::min(1.0, src_row.returned(D) / double(src_row.total)), 1e-30)));
        };
        auto check_layer_birth = [&](IdxT par, uint32_t tok_c, uint64_t es_c, const StateRef& dst, uint32_t gk, const LayerBirthSrc& src, uint32_t src_ow) __attribute__((always_inline)) {
          uint32_t n_occ = 0;
          if (clb_precheck(par, tok_c, es_c, dst, gk, !src.sr, src_ow, n_occ)) clb_core(dst, gk, src, src_ow, n_occ, nullptr);
        };
        auto emit_left_transfer = [&](IdxT u, uint32_t u_len, uint32_t u_cs, const StateRef& dst_w,
                                      uint64_t es_a0, const StateRef& dst_a0, uint32_t ow_uw, bool check_ov_exact) __attribute__((noinline)) {
          if (u_len > top) return;
          const uint32_t cw = uint32_t(full_st.cstar_ref(LinkT(u_len), dst_w, nullptr));
          const uint32_t raw = top == UINT32_MAX ? 0u : uint32_t(occ_ref(dst_w));
          if (!cw) return;
          auto push_inc = [&](IdxT v_t, uint32_t tok_t, uint32_t dep_t, uint64_t es_t, const StateRef& d_t, int ov_ex, bool transfer = false) {
            if (dep_t > top) return;
            if (dep_t == top) {
              push_extra(v_t, tok_t, {es_t, d_t ? uint32_t(occ_ref(d_t)) : 0u, int32_t(raw), ow_uw, 0,
                                      transfer ? raw : 0u, transfer ? raw : 0u});
              return;
            }
            const uint32_t co = d_t ? uint32_t(full_st.cstar_ref(LinkT(dep_t), d_t, nullptr)) : 0u;
            const uint32_t ov = !co ? 0u : (ov_ex >= 0 ? std::min({cw, co, uint32_t(ov_ex)}) : est_cap(cw, co, u_cs));
            if (transfer) push_extra(v_t, tok_t, {es_t, co, int32_t(cw - ov), cw > ov ? ow_uw : kNone32, 0, cw, uint32_t(occ_ref(dst_w))});
            else if (cw > ov) push_emod(v_t, tok_t, co, int32_t(cw - ov), ow_uw, es_t);
          };
          if (covers_depth(u, u_len)) {
            const uint32_t id = splits.ov_id[cid];
            push_inc(u, a0, u_len, es_a0, dst_a0, check_ov_exact ? splits.lookup_ov(id, u, splits.ov_data[id].bloom) : -1, true);
          }
          check_layer_birth(u, a0, es_a0, dst_a0, u_len + 1u, LayerBirthSrc::one(seq[1], u_len + 1u == top ? raw : cw), ow_uw);
          walk_prefix_chain(ctx, u_len, dst_a0, seq, len_b, [&](uint32_t j, uint32_t cur_len, uint32_t aj, const StateRef& cur, uint64_t es_j, const StateRef& nxt) {
            if (cur.kind() == StateRef::Node3) {
              if (prefix_top(u, u_len, j)) push_inc(cur.a, aj, top, es_j, nxt, -1);
              else if (covers_depth(cur.a, cur_len)) push_inc(cur.a, aj, cur_len, es_j, nxt, -1);
            }
            if (!nxt) return;
            const IdxT par_n3 = (cur.kind() == StateRef::Node3) ? cur.a : IdxT(0);
            const LayerBirthSrc src_j = j + 1u < len_b ? LayerBirthSrc::one(seq[j + 1u], cur_len + 1u == top ? raw : cw) : LayerBirthSrc::row(dst_w, u_len + 1u);
            check_layer_birth(par_n3, aj, es_j, nxt, cur_len + 1u, src_j, ow_uw);
          });
        };
        // ---- Settle 1/3: unigram continuation & empirical base delta ----
        const auto& ca = ctx.caux[cid];
        auto settle_denominators = [&](int64_t dT, BaseWordGradD excluded, double& loss) {
          if (is_g) std::sort(dc0_list.begin(), dc0_list.end());
          size_t n = 0;
          for (size_t i = 0; i < dc0_list.size(); ) {
            auto [y, dt] = dc0_list[i++];
            while (i < dc0_list.size() && dc0_list[i].first == y) dt += dc0_list[i++].second;
            if (dt) dc0_list[n++] = {y, dt};
          }
          dc0_list.resize(n);
          double invZ = ctx.avg_invZ0;
          double r1 = std::max(0.0, ctx.sum_R1_Z - ca.covered_den.R1 - excluded.R1);
          double r2 = std::max(0.0, ctx.sum_R2_Z - ca.covered_den.R2 - excluded.R2);
          if (private_split) {
            r1 = std::max(0.0, ctx.sum_R1_Z - ctx.R1_Z[w_owner]);
            r2 = std::max(0.0, ctx.sum_R2_Z - ctx.R2_Z[w_owner]);
            const double removed = ctx.R1_Z[w_owner] / double(std::max<uint64_t>(1, m.tot_c1 - ctx.base_lost[w_owner]));
            if (r1) invZ = (invZ * ctx.sum_R1_Z - removed) / r1;
          }
          loss = ca.dlost_bits;
          if (dT && r1 > 0.0 && invZ > 0.0) {
            const double u = -double(dT) / std::max(1.0, 1.0 / invZ + double(dT));
            loss += hessian_log_loss(u * r1, u * u * r2);
          }
          if (!private_split) for (uint32_t ow : new_left_own) if (ow < kShared32) {
            const uint64_t z = m.tot_c1 > ctx.base_lost[ow] ? m.tot_c1 - ctx.base_lost[ow] : 1ULL;
            loss -= (1.0 / double(z)) * ctx.R1_Z[ow] * kInvLn2;
          }
          loss += ctx.first.denominators[cid];
          return m.tot_c1 ? double(m.tot_c1) / double(std::max<int64_t>(1, int64_t(m.tot_c1) + dT)) : 1.0;
        };
        auto add_base_zero = [&](double& loss, const BaseZeroAcc& bz, double birth) {
          if (birth <= 0.0) return;
          if (bz.cnt + bz.lo_cnt == 1u && bz.pos != BaseZeroAcc::kNoPos) {
            zero_births.push_back({IdxT(bz.pos), 0u, (bz.cnt ? bz.alpha_sum : bz.lo_alpha_sum) * birth});
          } else {
            loss += bz.loss(birth);
          }
        };
        auto add_base_word = [&](double& loss, const BaseWordGradD& g, const BaseZeroAcc& bz, uint64_t den, double delta, double birth) {
          if (den && g.R1 > 0.0) {
            const double z = delta / double(den);
            loss += hessian_log_loss(z * g.R1, z * z * g.R2);
          }
          if (w_owner != bz.doc) add_base_zero(loss, bz, birth);
        };
        // ---- Settle 2/3: row mass, edge count delta, and zero-to-nonzero edge birth ----
        auto settle_row_edge_and_zero_birth = [&]() -> double {
          double dL_row = 0.0, dL_edge = 0.0, dL_zero_birth = 0.0;
          if (emods.empty() && zero_births.empty()) return 0.0;
          static constexpr auto emod_less = [](const Event& a, const Event& b) {
            if constexpr (sizeof(IdxT) == 4) return (uint64_t(a.v) << 32 | a.y) < (uint64_t(b.v) << 32 | b.y);
            return a.v != b.v ? a.v < b.v : a.y < b.y;
          };
          // Conceptual key [y (24 bits) | v (IdxT width)]; stable radix over emods (result may land in scratch).
          const Event* const evs = stable_sort_adaptive<24u + 8u * sizeof(IdxT)>(emods_scratch, emods.data(), emods.size(),
              [](const Event& e, size_t sh, size_t kb) { return split_digit(e.y, uint64_t(e.v), 24u, sh, kb); }, emod_less);
          const size_t nev = emods.size();
          auto sub_birth_log = [&](double cnt, double ratio) __attribute__((always_inline)) {
            dL_zero_birth -= cnt * (std::isfinite(ratio) ? fast_log2_pos(ratio) : ratio);
          };
          auto slot_alpha = [&](const uint16_t* sp_arr, size_t slot, size_t pos, uint32_t depth) __attribute__((always_inline)) -> uint16_t {
            return sparse ? sp_arr[slot] : alpha_at(pos, depth);
          };
          for (size_t pos = 0; pos < nev; ) {
            const size_t start = pos;
            rgrps.clear();
            eminfo.clear();
            do {
              const IdxT v = evs[pos].v;
              RowGrp row{v, uint32_t(eminfo.size()), 0};
              bool changed = false;
              do {
                const Event& key = evs[pos++];
                if (key.y == kRowOnly) {
                  if (is_g) row.row_loc += key.direct.arg;
                  else { row.dT += int32_t(key.direct.arg); row.bins[1] += int32_t(key.direct.arg); changed = true; }
                  continue;
                }
                EdgeMod em = key.read(extra);
                while (pos < nev && evs[pos].v == v && evs[pos].y == key.y) em.merge(evs[pos++].read(extra));
                row.row_loc += em.row_loc;
                changed |= (em.dc != 0 || em.dropped_cs != 0);
                const uint32_t co = em.c_old;
                const int64_t dc = std::max<int64_t>(em.dc, -int64_t(co));
                const uint32_t cn = uint32_t(co + dc);
                row.dT += int32_t(dc - em.dropped_cs);
                --row.bins[std::min(3u, em.dropped_cs)];
                --row.bins[std::min(3u, co)];
                ++row.bins[std::min(3u, cn)];
                if (!em.dc || em.e_slot == UINT64_MAX) continue;
                if (!sparse && em.e_slot < CM::kInlineSlotFlag) {
                  n3_rb.prefetch(size_t(em.e_slot));
                  prefetch_edge(size_t(em.e_slot));
                }
                eminfo.push_back({key.y, uint8_t(key.op), em, {}, cn});
              } while (pos < nev && evs[pos].v == v);
              row.ee = uint32_t(eminfo.size());
              if (changed) rgrps.push_back(row);
            } while (pos < nev && pos - start < kEdgeBatch);
            auto resolve = [&](IdxT v, uint32_t y, const EdgeMod& em) __attribute__((always_inline)) -> EmInfo {
              if (em.e_slot & CM::kInlineSlotFlag) return {0, 0, 1u};
              const size_t ea = size_t(em.e_slot);
              if (sparse) {
                const auto ev = ctx.sparse_edges.find(v, y);
                if (ev == SparseEdgeMap::kMiss) return {};
                const auto kind = ev >> SparseEdgeMap::kKindShift;
                if (kind > 1u && em.dc <= 0) return {};
                return {m.edst(ea), IdxT(ev & SparseEdgeMap::kSlotMask), uint8_t(kind + 2u)};
              }
              const IdxT dst = m.edst(ea);
              if (size_t(dst) < n_states) return {dst, IdxT(n3_rb.rank(ea)), 2u};
              if (size_t(dst) < lbase) { m.prefetch_p2(dst); return {dst, 0, 3u}; }
              if (em.dc > 0) return {dst, 0, 4u};
              return {};
            };
            for_prefetched<12u>(rgrps.size(),
              [&](uint32_t gidx) __attribute__((always_inline)) {
                const auto& gp = rgrps[gidx];
                m.prefetch_node_range(size_t(gp.v));
                if (!sparse) pf(row_grad.data() + size_t(gp.v));
                for (uint32_t j = gp.eb; j < gp.ee; ++j) {
                  auto& fb = eminfo[j];
                  const EmInfo ei = resolve(gp.v, fb.y, fb.em);
                  fb.info = ei;
                  if (ei.kind <= 1u) continue;
                  if (ei.kind == 2u) {
                    if (sparse) pf(hi_n3_slot.data() + ei.slot); else pf(n3_edge_slot.data() + ei.slot);
                    m.prefetch_node(size_t(ei.dst));
                  } else if (ei.kind == 3u) {
                    if (sparse) { pf(p2_s0_ptr + ei.slot); pf(p2_s1_ptr + ei.slot); m.prefetch_p2(ei.dst); }
                    else {
                      const auto pr = m.p2_of(ei.dst);
                      ctx.prefetch_alpha(size_t(pr.p0));
                      ctx.prefetch_alpha(size_t(pr.p1));
                      pf(ctx.block_doc.data() + (size_t(pr.p0) >> kBlockShift));
                      pf(ctx.block_doc.data() + (size_t(pr.p1) >> kBlockShift));
                    }
                  } else {
                    if (sparse) pf(leaf_alpha_ptr + ei.slot);
                    if (size_t(ei.dst) >= lbase) {
                      const size_t lp = m.leaf_pos_of(ei.dst);
                      if (!sparse) ctx.prefetch_alpha(lp);
                      pf(ctx.block_doc.data() + (lp >> kBlockShift));
                      prefetch_corpus(lp);
                    }
                  }
                }
              },
              [&](uint32_t gi) __attribute__((always_inline)) {
                const auto& [v, eb, ee, dT, bins, row_loc] = rgrps[gi];
                const auto* db = bins + 1;
                uint32_t vlen = 0u;
                IdxT v_occ_raw = IdxT(0);
                Row ro = full_row_meta(v, &vlen, &v_occ_raw);
                // The top is the only explicit readout on a compressed interval that straddles it.
                const bool implicit_top = vlen > top;
                if (implicit_top) {
                  if (m.context_len(size_t(m.node_link(size_t(v)))) >= top) return;
                  vlen = top;
                }
                if (vlen == top) {
                  if (is_g) return;
                  ro = full_st.node_raw(v, nullptr);
                }
                if (!ro.total) return;
                const uint32_t total = uint32_t(std::max<int64_t>(0, int64_t(ro.total) + dT));
                if (!total) return;
                double rk = keep_frac(row_loc, std::max<uint64_t>(1ULL, uint64_t(v_occ_raw)));
                if (private_split && vlen == 1u)
                  for (uint32_t i = 0; i < len_b; ++i)
                    if (m.root_trans[seq[i]] == v) { rk = outside_frac(i); break; }
                const RowGradD arg = sparse ? (ctx.act_row_rb.test(size_t(v)) ? hi_row_grad[ctx.act_row_rb.rank(size_t(v))] : RowGradD{})
                                            : read_tagged(false, size_t(v), row_grad, hi_row_grad);
                const double r1a = arg.R1_a, r1g = arg.R1_g, r2a = arg.R2_a, r2g = arg.R2_g, r11 = arg.R11_ag;
                const double r1T = r1a + r1g, r2T = r2a + 2.0 * r11 + r2g, G1_T = arg.G1_T, G1_g = arg.G1_g;
                const bool always_hot = size_t(v) < n_hot && ((vlen == 1u && !implicit_top) || v_occ_raw >= ctx.dense_hot_occ);
                if (!is_g && r2T > 0.0) rows.add(r1T, r2T, v_occ_raw, always_hot);
                const double To = (G1_T > 1e-12 && r1T > 0.0) ? (r1T / G1_T) : double(ro.total);
                const double Tn = (dT < 0) ? std::max(1.0, To * (double(total) / double(ro.total))) : std::max(1.0, To + double(dT));
                const size_t bR0 = Discounts::rbin(uint64_t(To + 0.5001));
                const D3& dv0 = fd.at(vlen + 1u, bR0);
                const double scale = To / Tn, uT = -(Tn - To) / Tn;
                double ug = 0.0;
                if (r1T * rk > 1e-15 && (dT || db[0] || db[1] || db[2])) {
                  const double SDo = (G1_g > 1e-12 && r1g > 0.0) ? (r1g / G1_g) : ro.returned(dv0);
                  const double dSD = dv0[0] * db[0] + dv0[1] * db[1] + dv0[2] * db[2], dSD_e = (dSD < 0.0) ? dSD * (To / double(ro.total)) : dSD;
                  ug = std::max(-0.99 * scale, SDo > 0.0 ? (dSD_e / SDo) * scale : 0.0);
                  dL_row += split_channel_log_loss(uT, uT + ug, r1a * rk, r2a * rk, r1g * rk, r2g * rk, r11 * rk);
                  if (const size_t bR1 = Discounts::rbin(uint64_t(Tn + 0.5001)); bR1 != bR0) {
                    Row r = ro;
                    for (int b = 0; b < 3; ++b) r.b[b] = uint32_t(std::max<int64_t>(0, int64_t(ro.b[b]) + db[b]));
                    if (!is_g && r2T > 0.0) bin_changes.add(r1T, r2T, v_occ_raw, always_hot);
                    const double sd0_n = r.returned(dv0), sd1_n = r.returned(fd.at(vlen + 1u, bR1)), a0_n = double(total) - sd0_n;
                    if (sd0_n > 1e-9 && a0_n > 1e-9) dL_row += split_channel_log_loss((sd1_n - sd0_n) / sd0_n, -(sd1_n - sd0_n) / a0_n, r1g * rk, r2g * rk, r1a * rk, r2a * rk, r11 * rk);
                  }
                }
                if (eb == ee) return;
                const double row_rT = (r1T * rk > 1e-15) ? std::min(1.0, r2T / r1T) : 1.0;
                for (size_t j = eb; j < ee; ++j) {
                  const auto& ei = eminfo[j].info;
                  if (!ei.kind) continue;
                  const auto& em = eminfo[j].em;
                  const uint32_t cn = eminfo[j].cn;
                  const auto op = static_cast<typename Event::Op>(eminfo[j].op);
                  const bool survives = em.dc < 0 && cn && op < Event::Shrink;
                  auto zero_ok = [&](uint32_t zd) __attribute__((always_inline)) {
                    if (em.src_owner == kNone32 && is_g) return false;
                    return zd == kShared32 || (zd != kNone32 && zd != em.src_owner && zd != w_owner);
                  };
                  auto in_local_pos = [&](size_t pos, uint32_t own) __attribute__((always_inline)) -> bool {
                    return is_g ? in_local_gen(pos, own, ctx.gen.meta[gid]) : in_local_old(pos, own, w);
                  };
                  auto add_cont = [&](double R1, double rb, double cfo, double a_old) {
                    if (!(a_old > 1e-12)) return;
                    double cfn = (em.dc < 0 && em.c_old > 2u && double(em.c_old) > cfo + 0.5)
                      ? (cfo * (double(cn) / double(em.c_old))) : std::max(0.0, cfo + double(em.dc));
                    // Global survival (cn >= 1) keeps a LOO predecessor only when the bigram does not shrink.
                    if (survives) cfn = std::max(std::min(1.0, cfo), cfn);
                    if (const double dA = effective_a(cfn, dv0) - a_old; dA != 0.0) {
                      const double rTe = std::max(rb, row_rT), z = ((dA / a_old) * scale) / std::max(0.05, 1.0 + uT * rTe + ug * std::max(0.0, rTe - rb));
                      dL_edge += hessian_log_loss(z * R1, z * z * (R1 * rb));
                    }
                  };
                  auto zero_da = [&, node = v]() __attribute__((always_inline)) -> double {
                    double da = double(em.dc) - disc_of(uint64_t(em.dc), dv0);
                    if (implicit_top && em.dropped_cs && ro.degree()) {
                      // A private target becomes live throughout the uniform part of the same interval.
                      const uint32_t lo = m.context_len(size_t(m.node_link(size_t(node)))) + 1u;
                      const uint32_t deg = std::min(ro.degree(), std::max(1u, uint32_t(To + 0.5)));
                      if (lo < top) {
                        const double sd = G1_g > 1e-12 ? r1g / G1_g : ro.returned(dv0);
                        da += sd * (1.0 - fd.product(lo, top - 1u, Discounts::rbin(deg))) / deg;
                      }
                    }
                    return da;
                  };
                  auto add_zero = [&](double cnt, double alpha) { sub_birth_log(cnt, 1.0 + alpha * scale * zero_da()); };
                  auto push_zpos = [&](size_t pos, uint32_t zd, uint16_t h) __attribute__((always_inline)) {
                    if (!h || in_local_pos(pos, zd)) return;
                    // In the logarithmic tail, recount births supported by a single source document.
                    if ((h & 0x8000u) && w_owner < kShared32) replay[cid] = 1;
                    else zero_births.push_back({IdxT(pos), vlen, unpack_alpha(h) * scale * zero_da()});
                  };
                  auto add_shared = [&](double r1_raw, double r2_raw, uint64_t e_occ, double cfo, double a_old) __attribute__((always_inline)) {
                    if (const double R1 = r1_raw * keep_frac(uint64_t(em.loc_occ), e_occ); R1 > 1e-15)
                      add_cont(R1, std::min(1.0, std::max(r2_raw / r1_raw, r1_raw / double(e_occ))), cfo, a_old);
                  };
                  if (ei.kind == 1u) {
                    add_shared(r1a, r2a, std::max<uint64_t>(1ULL, uint64_t(m.occ_any(m.node_inline_dst(size_t(v))))), To, effective_a(To, dv0));
                  } else if (ei.kind == 2u) {
                    const EdgeSlotD es = read_tagged(sparse, size_t(ei.slot), n3_edge_slot, hi_n3_slot);
                    if (es.empty()) continue;
                    if (!es.is_zero()) {
                      const double R1_raw = es.r1_a(), a1 = 1.0 - dv0[0], a2 = 2.0 - dv0[1], a3 = 3.0 - dv0[2];
                      const double c_old = double(em.c_old);
                      const double r_a = es.r1_alpha(), a_emp = (r_a > 1e-12 && R1_raw > 1e-15) ? (R1_raw / r_a) : effective_a(c_old, dv0);
                      const bool separable = a1 > 1e-4 && (a2 - a1) > 1e-4 && (a3 - a2) > 1e-4;
                      double cfo, a_old;
                      if (separable || a_emp > a3 + 1e-3) {
                        a_old = a_emp;
                        cfo = std::min(c_old, separable ? inv_effective_a(a_old, dv0) : a_emp + dv0[2]);
                      } else {
                        cfo = std::min(3.0, double(em.c_old > 1u ? em.c_old - 1u : 1u));
                        a_old = effective_a(cfo, dv0);
                      }
                      const uint64_t e_occ = std::max<uint64_t>(1ULL, uint64_t(m.node_occ(size_t(ei.dst))));
                      if (op == Event::PrivateShrink && em.dc < 0 && cn && em.loc_occ < e_occ) {
                        // The document losing a private predecessor cannot contribute a full-count fold.
                        const uint32_t k = ctx.repeated.test(ei.dst) ? ctx.full_folds[ctx.repeated.rank(ei.dst)] : 0u;
                        if (k && k <= e_occ - em.loc_occ) {
                          cfo = double(em.c_old - 1u) + double(k) / double(e_occ - em.loc_occ);
                          a_old = effective_a(cfo, dv0);
                        }
                      }
                      add_shared(R1_raw, es.r2_a(), e_occ, cfo, a_old);
                    } else if (em.dc > 0 && es.zero_cnt() > 0 && zero_ok(es.zero_doc())) {
                      // Occurrences already rescored by gen_score_right (t = 0) must not be born twice.
                      const double zc_eff = is_g ? double(es.zero_cnt()) * keep_frac(uint64_t(em.loc_occ), uint64_t(es.zero_cnt())) : double(es.zero_cnt());
                      if (zc_eff > 0.0) add_zero(zc_eff, std::exp2(es.zero_alpha_sum() / double(es.zero_cnt())) - 1.0);
                    }
                  } else if (ei.kind == 3u) {
                    // On a surviving pair, LOO either removes both hits or keeps cfo = cfn = 1.
                    if (survives) continue;
                    const auto& pr = m.p2_of(ei.dst);
                    const size_t p0 = size_t(pr.p0), p1 = size_t(pr.p1);
                    const uint16_t h0 = slot_alpha(p2_s0_ptr, ei.slot, p0, vlen);
                    const uint16_t h1 = slot_alpha(p2_s1_ptr, ei.slot, p1, vlen);
                    if (!h0 && !h1) continue;
                    const uint32_t d0 = doc_of(ctx, p0), d1 = doc_of(ctx, p1);
                    if (d0 == d1) {
                      if (em.dc > 0 && zero_ok(d0)) { push_zpos(p0, d0, h0); push_zpos(p1, d1, h1); }
                    } else {
                      auto live = [&](size_t p, uint32_t d, uint16_t h) {
                        return h && (d == kNone32 || !in_local_pos(p, d)) ? unpack_alpha(h) : 0.0;
                      };
                      const double r0 = live(p0, d0, h0), r1 = live(p1, d1, h1);
                      if (const double R1 = r0 + r1; R1 > 1e-15) add_cont(R1, std::min(1.0, (r0 * r0 + r1 * r1) / R1), 1.0, effective_a(1.0, dv0));
                    }
                  } else if (em.dc > 0 && size_t(ei.dst) >= lbase) {
                    const size_t lpos = m.leaf_pos_of(ei.dst);
                    const uint16_t h = slot_alpha(leaf_alpha_ptr, ei.slot, lpos, vlen);
                    if (!h) continue;
                    const uint32_t zdoc = doc_of(ctx, lpos);
                    if (zero_ok(zdoc)) push_zpos(lpos, zdoc, h);
                  }
                }
              });
          }
          if (!zero_births.empty()) {
            // Under the frozen backoff chain, zero-births at the same target add linearly in probability
            // (their keep weights are already folded into delta), so take a single log of the summed ratio.
            std::sort(zero_births.begin(), zero_births.end(), [](const ZeroBirthHit& a, const ZeroBirthHit& b) {
              return std::tie(a.tgt, a.depth) < std::tie(b.tgt, b.depth);
            });
            auto add_one = [&](double delta) { sub_birth_log(1.0, 1.0 + delta); };
            for (size_t i = 0; i < zero_births.size(); ) {
              const ZeroBirthHit& first = zero_births[i++];
              const size_t start = i - 1;
              if (i == zero_births.size() || zero_births[i].tgt != first.tgt) { add_one(first.delta); continue; }
              double sum = first.delta;
              bool ok = std::isfinite(first.delta);
              do { const double d = zero_births[i++].delta; sum += d; ok &= std::isfinite(d); } while (i < zero_births.size() && zero_births[i].tgt == first.tgt);
              if (ok && std::isfinite(1.0 + sum) && 1.0 + sum > 0.0) add_one(sum);
              else for (size_t k = start; k < i; ++k) add_one(zero_births[k].delta);
            }
          }
          return dL_row + dL_edge + dL_zero_birth;
        };
        double dL_base = 0.0, dL_layer = 0.0;
        if (!is_g) {
          for (uint32_t j = 0; j < len_b; ++j) cover(seq[j]);
          // ---- Emit 1/4: left 1-step contexts ----
          const uint64_t* bsr_a0 = m.ea_rev_bits_for(a0);
          const size_t n1 = l1_e - l1_b;
          const uint32_t* xp = ctx.left1_x.data() + l1_b;
          const bool has_r1 = !m.ea.r1_meta.empty();
          auto pf_far = [&](size_t oi) __attribute__((always_inline)) {
            const size_t p = l1_b + oi;
            const uint32_t xa = xp[oi];
            const uint64_t esa = ctx.left1_es.get(p);
            pf(m.root_trans.data() + xa);
            if (bsr_a0 && xa < m.V) pf(bsr_a0 + (xa >> 6));
            if (!sparse && has_r1 && xa < m.V) pf(m.ea.r1_meta.data() + xa);
            if (!sparse && esa < CM::kInlineSlotFlag) {
              prefetch_edge(size_t(esa));
              n3_rb.prefetch(size_t(esa));
            }
          };
          auto pf_near = [&](size_t oi) __attribute__((always_inline)) {
            const size_t p = l1_b + oi;
            const uint32_t xa = xp[oi];
            const uint64_t esa = ctx.left1_es.get(p);
            if (!sparse && esa < CM::kInlineSlotFlag) pf(n3_edge_slot.data() + n3_rb.rank(size_t(esa)));
            if (xa != w && (sparse || ea_r1_possible(bsr_a0, xa)) && xa < m.V) m.ea_prefetch_r1(xa, a0);
          };
          constexpr size_t kFar = 16u, kNear = 8u;
          for (size_t oi = 0; oi < std::min(n1, kFar); ++oi) pf_far(oi);
          for (size_t oi = 0; oi < std::min(n1, kNear); ++oi) pf_near(oi);
          for (size_t oi = 0; oi < n1; ++oi) {
            if (oi + kFar < n1) pf_far(oi + kFar);
            if (oi + kNear < n1) pf_near(oi + kNear);
            const size_t p = l1_b + oi;
            const uint32_t x = xp[oi];
            if (x == w) continue;
            cover(x);
            const bool may_have_a0 = ea_r1_possible(bsr_a0, x);
            const uint64_t es_w = ctx.left1_es.get(p);
            if (!sparse && !may_have_a0 && es_w < CM::kInlineSlotFlag && n3_rb.test(size_t(es_w))) {
              new_left_own.push_back(dense_n3_owner(size_t(es_w), w_owner).doc);
              continue;
            }
            const StateRef rx = ref_of(m.root_trans[x]);
            const bool rx_n3 = (rx.kind() == StateRef::Node3);
            uint64_t es_a0 = UINT64_MAX;
            const StateRef dst_w = (rx_n3 && es_w != UINT64_MAX) ? ref_of(m.edst_slot(es_w)) : StateRef{};
            const StateRef x_a0 = may_have_a0 ? left_follow(full_st, rx, x, a0, &es_a0) : StateRef{};
            const uint32_t ow_xw = rx_n3
              ? ((x < m.V) ? edge_owner_slot(rx.a, w, es_w, dst_w, w_owner) : ((dst_w.kind() == StateRef::Leaf) ? doc_of(ctx, size_t(dst_w.a)) : w_owner))
              : edge_owner_slot(IdxT(0), 0u, UINT64_MAX, top != UINT32_MAX && rx ? full_st.next_ref(rx, w) : rx, kShared32);
            if (!x_a0) new_left_own.push_back(ow_xw);
            else if (rx_n3 && dst_w && x < m.V) emit_left_transfer(rx.a, 1u, m.root_cs[x], dst_w, es_a0, x_a0, ow_xw, top != UINT32_MAX);
          }
          // ---- Emit 2/4: right-side DFS ----
          const StateRef* init_sub_b = splits.suffixes(cid);
          const uint32_t ov_full_B = splits.prefix_ov[splits.offsets[cid] + p_lim - 1u];
          carry.v_full_B = (len_b <= kMaxB) ? init_sub_b[len_b - 1u] : StateRef{};
          const uint32_t cs_full_B = carry.v_full_B ? uint32_t(full_st.cstar_ref(LinkT(len_b - 1u), carry.v_full_B, nullptr)) : 0u;
          size_t singletons[kMaxB + kMaxRightDepth]{};
          const bool unique_last = !splits.freq(cid)[len_b - 1u].prev;
          CandFramePrep frame_prep[kMaxRightDepth];
          walk_cand_right(ctx, rw, w, a0, a_last, p_lim, init_sub_b, w_owner,
            [&](uint32_t t, const StateRef& dst_w, const StateRef& sub_y, const StateRef* sub_b, uint32_t ow_w,
                uint32_t y_raw, uint32_t y, uint64_t es_w, const StateRef& dst_wn,
                const StateRef* next_sub_b, const uint64_t* es_sub_b, uint64_t ey, IdxT dy) -> uint32_t {
              const CandFramePrep& fp = frame_prep[t];
              if (next_sub_b[0]) {
                cover(y);
                if (!t && y != a0) dc0_list.emplace_back(y, -1);
              }
              const uint32_t ow_wn = next_sub_b[0] && ow_w == kShared32
                ? edge_owner_slot(dst_w.kind() == StateRef::Node3 ? dst_w.a : IdxT(0), y_raw, es_w, dst_wn, ow_w) : ow_w;
              if (t >= 1u && t < top && next_sub_b[0] && sub_y.kind() == StateRef::Node3 && m.node_len(size_t(sub_y.a)) == LinkT(t) &&
                  (y_raw != w || !full_st.next_ref(dst_w, a0)))
                push_emod(sub_y.a, y, uint32_t(full_st.cstar(LinkT(t), dy)), -1, kShared32, ey, (t < kH) ? occ_ref(dst_wn) : IdxT(0), y_raw != w);
              for (uint32_t mask = fp.grow_mask | fp.top_mask; mask; mask &= mask - 1u) {
                const uint32_t s = uint32_t(__builtin_ctz(mask));
                const StateRef& sb = sub_b[s];
                if ((fp.top_mask >> s) & 1u) {
                  push_emod(sb.a, y, uint32_t(occ_ref(next_sub_b[s])), int32_t(occ_ref(dst_wn)), ow_wn, es_sub_b[s]);
                  continue;
                }
                if (s + 1u >= p_lim || !next_sub_b[s + 1u]) {
                  const uint32_t depth = s + 1u + t;
                  if (!t && y == a0) {
                    if (carry.emitted_t0_a0_mask & (1u << s)) continue;
                    carry.emitted_t0_a0_mask |= (1u << s);
                  }
                  // A unique last piece makes B suffixes prefix-free. At t=0 it also rules out
                  // any internal or left-prefix contribution; later those target only pieces of B.
                  if (es_sub_b[s] == UINT64_MAX && (unique_last || (!s && !t)) &&
                      ((!t && unique_last) || std::find(seq, seq + len_b, y) == seq + len_b)) {
                    size_t& pos = singletons[depth];
                    if (pos && emods[pos - 1u].v == sb.a) ++emods[pos - 1u].direct.arg;
                    else { push_row(sb.a, 1u); pos = emods.size(); }
                    continue;
                  }
                  push_emod(sb.a, y, next_sub_b[s] ? uint32_t(full_st.cstar_ref(LinkT(fp.lens[s]), next_sub_b[s], nullptr)) : 0u, +1, ow_wn, es_sub_b[s]);
                }
              }
              if (fp.vb_ok)
                if (const uint32_t inc_r = uint32_t(full_st.cstar_ref(LinkT(t + 1u), dst_wn, nullptr))) {
                  const IdxT vb = sub_b[len_b - 1u].a;
                  const StateRef& dst_ly = next_sub_b[len_b - 1u];
                  const uint32_t co = dst_ly ? uint32_t(full_st.cstar_ref(LinkT(len_b + t), dst_ly, nullptr)) : 0u;
                  const uint32_t ov = co ? ((!t && ov_full_B && m.root_cs[w] && cs_full_B)
                      ? std::min({co, inc_r, uint32_t(std::round(double(inc_r) * (double(ov_full_B) / double(m.root_cs[w])) * (double(co) / double(cs_full_B))))})
                      : est_cap(co, inc_r, fp.vb_cstar)) : 0u;
                  if (inc_r > ov) push_emod(vb, y, co, int32_t(inc_r - ov), ow_wn, es_sub_b[len_b - 1u]);
                }
              // Within a DFS step all layer-birth checks share source (dst_wn at depth t+2): compute its row once.
              if (y_raw != w) {
                Row shared_row{};
                bool shared_done = false;
                const LayerBirthSrc lsrc = LayerBirthSrc::row(dst_wn, t + 2u);
                for (uint32_t s = 0; s < p_lim && next_sub_b[s]; ++s) {
                  const IdxT par = (sub_b[s].kind() == StateRef::Node3) ? sub_b[s].a : IdxT(0);
                  const uint32_t gk = s + t + 2u;
                  uint32_t n_occ = 0;
                  if (!clb_precheck(par, y, es_sub_b[s], next_sub_b[s], gk, false, ow_wn, n_occ)) continue;
                  const Row* pre = nullptr;
                  if (dst_wn.kind() == StateRef::Node3 && gk != top) {
                    if (!shared_done) { shared_row = flat_cont_n3(m, dst_wn.a, t + 2u).row; shared_done = true; }
                    pre = &shared_row;
                  }
                  clb_core(next_sub_b[s], gk, lsrc, ow_wn, n_occ, pre);
                }
              }
              return ow_wn;
            }, frame_prep, len_b);
          // ---- Emit 3/4: internal B transitions & full-B birth ----
          const uint32_t* ov = splits.prefix_ov.data() + splits.offsets[cid];
          const uint32_t n_left = uint32_t(new_left_own.size()) + ov[0];
          for_internal_b(ctx, cid, seq, len_b, [&](uint32_t j, uint32_t m_dep, uint32_t aj, const StateRef& vj, const StateRef& par) -> bool {
            if (m_dep > top) return false;
            uint32_t dc_int = (m_dep == j) ? (j < kMaxB ? n_left - ov[j] : 1u) : 0u;
            if (m_dep == top) dc_int = uint32_t(H);
            else if (m_dep != j) {
              bool dup = (m_dep == 1u && seq[j - 2u] == seq[j - 1u] && seq[j - 1u] == aj && (carry.emitted_t0_a0_mask & 1u) != 0u);
              for (uint32_t q = m_dep + 1u; q < j && !dup; ++q) dup = std::equal(seq + (q - m_dep - 1u), seq + (q + 1u), seq + (j - m_dep - 1u));
              if (!dup && !walk_root(seq + (j - m_dep - 1u), m_dep + 2u)) dc_int = 1u;
            }
            if (!dc_int) return true;
            if (vj.kind() != StateRef::Node3) {
              check_layer_birth(IdxT(0), 0u, UINT64_MAX, vj, m_dep, LayerBirthSrc::one(aj, dc_int), w_owner);
              return vj.kind() != StateRef::Leaf;
            }
            if (covers_depth(vj.a, m_dep)) {
              IdxT dst = 0;
              const uint64_t es = m.find_edge_packed(vj.a, aj, &dst);
              const uint32_t co = m_dep == top ? (dst ? uint32_t(m.occ_any(dst)) : 0u) : uint32_t(full_st.cstar(LinkT(m_dep), dst));
              push_emod(vj.a, aj, co, int32_t(dc_int), w_owner, es);
            }
            if (par.kind() == StateRef::Node3) check_layer_birth(par.a, seq[j - 1u], m.edge_slot(par.a, seq[j - 1u]), vj, m_dep, LayerBirthSrc::one(aj, dc_int), w_owner);
            return true;
          });
          if (carry.v_full_B) {
            const bool node_dst = carry.v_full_B.kind() == StateRef::Node3;
            const StateRef par = (node_dst && len_b >= 2u) ? (len_b == 2u ? root_ref_of(a0) : walk_root(seq, len_b - 1u)) : StateRef{};
            if (!node_dst || par.kind() == StateRef::Node3) {
              const uint64_t es = par.kind() == StateRef::Node3 ? m.edge_slot(par.a, a_last) : UINT64_MAX;
              check_layer_birth(par.a, a_last, es, carry.v_full_B, len_b, LayerBirthSrc::row(rw, 1u), w_owner);
            }
          }
          // ---- Emit 4/4: deep left contexts (len >= 2) ----
          for_left_hot_cid(ctx, w, rw_id, a0, [&](IdxT v, uint32_t len, uint64_t es_w, const StateRef& dst_w, uint64_t es_a0, const StateRef& dst_a0) {
            emit_left_transfer(v, len, m.node_cstar(size_t(v)), dst_w, es_a0, dst_a0, edge_owner_slot(v, w, es_w, dst_w, w_owner), true);
          });
          // ---- Settle 1/3 (split base delta) ----
          // The t=0 DFS emitted the common followers in token order, each with delta -1.
          const int64_t dT = split_dc0(splits, cid, uint32_t(dc0_list.size()), [&](uint32_t y, int32_t dt) {
            const auto item = std::make_pair(y, dt);
            dc0_list.insert(std::lower_bound(dc0_list.begin(), dc0_list.end(), item), item);
          });
          double dL_base_den, dL_base_num = 0.0;
          const double Z_scale = settle_denominators(dT, {}, dL_base_den);
          const auto& bz = ctx.base_zero[a0];
          const bool fold_birth = !ctx.held_occ.empty() && bz.doc < kShared32 && bz.doc != w_owner;
          int32_t new_left = 0;
          for (const auto& [y, dt] : dc0_list) {
            int32_t dt_eff = dt;
            if (dt > 0 && y == a0 && (bz.cnt || bz.lo_cnt) && w_owner != bz.doc) {
              dt_eff -= int32_t(std::count(new_left_own.begin(), new_left_own.end(), bz.doc));
              if (fold_birth) { new_left = std::max(0, dt_eff); dt_eff = 0; }
            }
            auto g = ctx.g_base_num[y];
            if (private_split && dt > 0) {
              const uint32_t j = uint32_t(std::find(seq, seq + len_b, y) - seq);
              if (j < len_b) { const double f = outside_frac(j); g.R1 *= f; g.R2 *= f; }
            }
            add_base_word(dL_base_num, g, ctx.base_zero[y], m.root_cs[y], dt * Z_scale, dt_eff * Z_scale);
          }
          const auto* freq = splits.freq(cid);
          for (uint32_t j = 0; j < len_b; ++j) if (!freq[j].prev) dL_base_num += ctx.first.total(seq[j], int64_t(freq[j].total) * int64_t(H));
          if (fold_birth) {
            // SEP is a left neighbor but has no prediction row to account for a folded birth.
            const bool sep = m.corpus_at(m.doc_starts[bz.doc] + 1u) == a0 && full_st.next_ref(root_ref_of(m.V), w);
            const double z = double(m.tot_c1 - ctx.base_lost[bz.doc]);
            const double zn = std::max(1.0, z + double(dT) + double(sep));
            add_base_zero(dL_base_num, bz, (double(new_left) + double(sep)) * z / zn);
            // An absent history a0 now predicts only a1. Each miss pays the row's backoff.
            const auto ra = root_ref_of(a0);
            if (!use_cache && top > 1u && freq[0].total == 1u && ra.kind() == StateRef::Node3 &&
                (private_split || (sep && m.root_cs[w] == 1u))) {
              const auto hit = full_st.next_ref(ra, seq[1]);
              const uint64_t queries = m.root_occ[a0] - (m.corpus_at(m.doc_starts[bz.doc + 1u] - 1u) == a0);
              const uint64_t miss = queries - (hit ? occ_ref(hit) : 0u);
              const uint32_t count = m.root_cs[w];
              const auto& D = fd.at(2u, Discounts::rbin(count));
              if (miss) dL_base_num -= double(miss) * fast_log2_pos(disc_of(count, D) / double(count));
            }
          }
          dL_base = dL_base_den + dL_base_num + ca.emp_correction;
          // ---- Settle 3/3: higher-order layer birth ----
          dL_layer = carry.dL_rep_layer_birth;
          if (!layer_births.empty()) {
            auto lb_best = [](const LayerBirthHit& a, const LayerBirthHit& b) {
              return a.ch_new.direct != b.ch_new.direct ? a.ch_new.direct > b.ch_new.direct : a.ch_new.keep < b.ch_new.keep;
            };
            auto lb_less = [&](const LayerBirthHit& a, const LayerBirthHit& b) {
              return a.tgt != b.tgt ? a.tgt < b.tgt : (a.len != b.len ? a.len > b.len : lb_best(a, b));
            };
            LayerBirthHit* const lbp = layer_births.data();
            const size_t nlb = layer_births.size();
            // Stable radix by (tgt asc, len desc); settle only keeps each (tgt, len)'s best (direct desc, keep asc).
            const LayerBirthHit* const slb = stable_sort_adaptive<16u * sizeof(IdxT)>(lb_scratch, lbp, nlb,
                [](const LayerBirthHit& h, size_t sh, size_t kb) {
                  return split_digit(~uint64_t(uint64_t(h.len)), uint64_t(h.tgt), 8u * sizeof(IdxT), sh, kb);
                }, lb_less);
            size_t nkept = 0;
            for (size_t i = 0; i < nlb; ) {
              size_t best = i, j = i + 1;
              while (j < nlb && slb[j].tgt == slb[i].tgt && slb[j].len == slb[i].len) { if (lb_best(slb[j], slb[best])) best = j; ++j; }
              lbp[nkept++] = slb[best];
              i = j;
            }
            // Targets arrive in ascending order: prefetch context windows of up to 4 upcoming targets.
            size_t look = 0, n_look = 0, n_seen = 0;
            for (size_t i = 0; i < nkept; ) {
              const auto& first = lbp[i++];
              const IdxT tgt = first.tgt;
              Affine comb_old = first.old_layer(fd), comb_new = first.ch_new;
              uint32_t min_l = first.len;
              for (; i < nkept && lbp[i].tgt == tgt; ++i) {
                comb_old.append(lbp[i].old_layer(fd));
                comb_new.append(lbp[i].ch_new);
                min_l = lbp[i].len;
              }
              ++n_seen;
              if (comb_old.direct == comb_new.direct && comb_old.keep == comb_new.keep) continue;
              if (comb_old.direct == 0.0 && comb_new.direct == 0.0) dL_layer += -fast_log2_pos(std::max(comb_new.keep, 1e-30) / std::max(comb_old.keep, 1e-30));
              else {
                while (look < nkept && n_look < n_seen + 4) {
                  const IdxT t = lbp[look].tgt;
                  prefetch_pold_target(size_t(t));
                  while (look < nkept && lbp[look].tgt == t) ++look;
                  ++n_look;
                }
                const double p0 = est_p_old_deep(size_t(tgt), doc_of(ctx, size_t(tgt)), m.corpus_at(size_t(tgt)), min_l);
                dL_layer += fast_token_bits(comb_new.apply(p0)) - fast_token_bits(comb_old.apply(p0));
              }
            }
          }
        } else {
          const auto& gm = ctx.gen.meta[gid];
          int64_t dT_total = 0;
          const uint32_t s0 = gm.src[0];
          gen_triples.clear();
          gen_quads.clear();
          auto quad = [&](uint32_t prev, uint32_t a, uint32_t b, uint32_t v, uint32_t owner, int64_t delta) {
            if (const IdxT row = depth2_row(full_st, a, b)) {
              if (v != kGenBoundary) gen_quads.push_back({row, a, b, v, prev, owner, delta});
              else if (delta < 0) push_row(row, static_cast<IdxT>(-delta));
            }
          };
          auto emit_boundaries = [&](const uint32_t* seq, uint32_t n, const GenLeftHit& hit, int64_t delta) {
            const auto& c = hit.context;
            const uint32_t first = seq[0], last = seq[n - 1u];
            const uint32_t y = c[3], yy = c[4], yyy = c[5], ow = hit.owner;
            auto trip = [&](uint32_t u, uint32_t v, uint32_t prev, uint32_t owner) { gen_triples.push_back({u, v, prev, owner, delta}); };
            auto qd = [&](uint32_t prev, uint32_t a, uint32_t b, uint32_t v) { quad(prev, a, b, v, ow, delta); };
            uint32_t left[3];
            for (uint32_t i = 0, j = 0; j < 3u; ++i) {
              if (c[i] != kGenAdjacent) left[j++] = c[i];
              else for (uint32_t k = n; k && j < 3u; ) left[j++] = seq[--k];
            }
            const auto [x, xx, xxx] = left;
            const uint32_t penult = n >= 2u ? seq[n - 2u] : x;
            const uint32_t third = n >= 3u ? seq[n - 3u] : (n == 2u ? x : xx);
            // Own each window by its final token. A touching block's first
            // token goes to the earlier block; a nonempty gap ends before it.
            if (c[0] != kGenAdjacent) {
              if (!gm.shared_head || c[1] == kGenAdjacent) trip(x, first, xx, ow);
              qd(xxx, xx, x, first);
            }
            if (n >= 2u) { trip(first, seq[1], x, ow); qd(xx, x, first, seq[1]); }
            if (n >= 3u) qd(x, first, seq[1], seq[2]);
            const uint32_t right = y == kGenAdjacent ? first : y;
            if (right != kGenBoundary) trip(last, right, penult, ow);
            qd(third, penult, last, right);
            if (y >= m.V || yy == kGenAdjacent) return;
            const uint32_t removed_by = delta < 0 ? ow : kNone32;
            if (yy != kGenBoundary && !gm.shared_tail) trip(y, yy, last, removed_by);
            qd(penult, last, y, yy);
            if (yy < m.V && yyy != kGenAdjacent) quad(last, y, yy, yyy, removed_by, delta);
          };
          auto emit_internal = [&](const uint32_t* seq, uint32_t n, int64_t delta) {
            for (uint32_t j = 2; j < n; ++j) {
              gen_triples.push_back({seq[j - 1u], seq[j], seq[j - 2u], w_owner, delta});
              if (j >= 3u) quad(seq[j - 3u], seq[j - 2u], seq[j - 1u], seq[j], w_owner, delta);
            }
          };
          const uint32_t* sides[2] = {gm.src, gm.dst};
          const uint32_t side_n[2] = {gm.p, gm.q};
          for (int side = 0; side < 2; ++side) emit_internal(sides[side], side_n[side], (side ? 1 : -1) * int64_t(H));
          for (size_t lp = size_t(ctx.gen_left_off[gm.leader]), e = size_t(ctx.gen_left_off[gm.leader + 1u]); lp < e; ++lp) {
            const auto& hit = ctx.gen_boundaries[lp];
            for (int side = 0; side < 2; ++side)
              emit_boundaries(sides[side], side_n[side], hit, (side ? 1 : -1) * int64_t(hit.occ));
          }
          // A predecessor votes once, even when several edits add or remove the same sequence.
          auto settle_contexts = [&](auto& changes) {
            constexpr bool triple = std::is_same_v<typename std::decay_t<decltype(changes)>::value_type, GenTriple>;
            std::sort(changes.begin(), changes.end(), [](const auto& a, const auto& b) {
              if (a.key() != b.key()) return a.key() < b.key();
              return a.v != b.v ? a.v < b.v : a.prev < b.prev;
            });
            for (size_t i = 0; i < changes.size(); ) {
              const auto& head = changes[i];
              StateRef context;
              IdxT row = 0;
              if constexpr (triple) {
                if (head.u == kGenBoundary) context = root_ref_of(m.V);
                else if (head.u < m.V) {
                  context = root_ref_of(head.u);
                  if (context.kind() == StateRef::Node3 && m.node_len(size_t(context.a)) == 1u) row = context.a;
                }
              } else {
                row = head.row;
                context = StateRef::make_node3(row);
              }
              uint64_t row_loc = 0;
              do {
                const uint32_t v = changes[i].v;
                const StateRef dst = v < m.V ? full_st.next_ref(context, v) : StateRef{};
                int64_t d_occ = 0;
                int32_t dc = 0;
                uint64_t loc = 0;
                uint32_t owner = kNone32, die_owner = kNone32;
                auto same_edge = [&]() { return i < changes.size() && changes[i].key() == head.key() && changes[i].v == v; };
                do {
                  const uint32_t prev = changes[i].prev;
                  int64_t delta = 0;
                  do {
                    const auto& item = changes[i++];
                    delta += item.delta;
                    if (item.delta < 0) { loc += uint64_t(-item.delta); die_owner = merge_doc_owner(die_owner, item.owner); }
                    else owner = merge_doc_owner(owner, item.owner);
                  } while (same_edge() && changes[i].prev == prev);
                  d_occ += delta;
                  if (row && delta) {
                    StateRef before{};
                    if (dst && (prev == kGenBoundary || prev < m.V)) {
                      StateRef r = root_ref_of(prev == kGenBoundary ? m.V : prev);
                      if constexpr (triple) r = full_st.next_ref(r, head.u);
                      else r = full_st.next_ref(full_st.next_ref(r, head.u1), head.u2);
                      before = full_st.next_ref(r, v);
                    }
                    dc += support_delta(before, delta);
                  }
                } while (same_edge());
                if constexpr (triple) if (const int32_t support = support_delta(dst, d_occ)) {
                  dT_total += support;
                  dc0_list.emplace_back(v, support);
                }
                row_loc += loc;
                if (dc) {
                  const auto op = d_occ >= 0 ? Event::Extra : die_owner < kShared32 ? Event::PrivateShrink : Event::Shrink;
                  push_extra(row, v, {v < m.V ? m.edge_slot(row, v) : UINT64_MAX, uint32_t(full_st.cstar_ref(LinkT(triple ? 1 : 2), dst)),
                                      dc, owner, static_cast<IdxT>(loc)}, op);
                }
              } while (i < changes.size() && changes[i].key() == head.key());
              if (row && row_loc) push_row(row, static_cast<IdxT>(row_loc));
            }
          };
          settle_contexts(gen_triples);
          settle_contexts(gen_quads);
          const auto& moments = ctx.gen_moments[gm.leader];
          const auto& doc = ctx.gen_moments[gid].excluded_doc;
          const double invH = 1.0 / double(H);
          const BaseWordGradD excluded{doc.R1 * invH, doc.R2 * invH};
          double dL_base_den, dL_base_num = 0.0;
          const double Z_scale = settle_denominators(dT_total, excluded, dL_base_den);
          // V changes even in the source's own LOO fold; only replayed positions are covered.
          if (gm.V_eff > m.V) dL_base_den += ctx.prior.loss_outside(ctx.gen_loc_prior[gid], m.V, gm.V_eff);
          // With a singleton source every original occurrence, including document starts, was replayed locally.
          for (const auto& [y, dt] : dc0_list) {
            if (y >= m.V || (gm.p == 1u && y == s0)) continue;
            const auto freq = gm.freq_of(y);
            BaseWordGradD g = ctx.g_base_num[y];
            BaseZeroAcc bz = ctx.base_zero[y];
            if (const auto it = moments.covered.find(y); it != moments.covered.end() && (freq.n_src || gm.local_right_count(y, 0))) {
              g.R1 = std::max(0.0, g.R1 - it->second.mass.R1);
              g.R2 = std::max(0.0, g.R2 - it->second.mass.R2);
              bz.remove(it->second.zero);
            }
            const uint32_t den = m.root_cs[y];
            const double delta = dt * Z_scale;
            if (den && g.R1 > 0.0 && delta < 0.0 && double(den) + delta <= 0.5 && m.tot_c1) {
              const double q_old = continuation_base_v(den, m.tot_c1, m.V);
              const double q_new = kUnigramEps / double(gm.V_eff);
              const double rho = (g.R2 > 1e-30) ? std::min(1.0, g.R2 / g.R1) : 1.0;
              const double eff_cnt = (rho > 1e-12) ? (g.R1 / rho) : g.R1;
              // Condition the disappearance on the prior-only change already settled above.
              const double prior_ratio = 1.0 + rho * ((q_new - kUnigramEps / double(m.V)) / q_old);
              dL_base_num -= eff_cnt * std::log2(std::max(1e-12, 1.0 + (q_new / q_old - 1.0) * rho) / prior_ratio);
            } else add_base_word(dL_base_num, g, bz, den, delta, freq.n_src + freq.net > 0 ? delta : 0.0);
          }
          for (unsigned j = 0; j < 2 && j < gm.p; ++j) if (moments.occ[j])
            if (const StateRef rs = root_ref_of(gm.src[j]); rs.kind() == StateRef::Node3) push_row(rs.a, static_cast<IdxT>(moments.occ[j] / H));
          // Empirical unigram numerator deltas for all distinct in-vocab tokens in src U dst
          for (uint32_t ti = 0; ti < gm.n_freq; ++ti) {
            const auto& f = gm.freq[ti];
            if (f.net && !(gm.p == 1u && f.word == s0)) dL_base_num += ctx.first.total(f.word, int64_t(f.net) * int64_t(H));
          }
          dL_base = dL_base_den + dL_base_num + ca.emp_correction;
        }
        out_gains[cid] -= dL_base;
        const double dL_row_edge = settle_row_edge_and_zero_birth();
        out_gains[cid] -= is_g ? dL_row_edge : dL_row_edge + dL_layer;
        replay[cid] |= !std::isfinite(out_gains[cid]) || rows.needs_recount(m.total_tokens) ||
                      bin_changes.needs_recount(std::min(support, m.total_tokens));
        if (emods.capacity() > 32768 || emods_scratch.capacity() > 65536 || lb_scratch.capacity() > 65536) {
          free_vec(emods); free_vec(emods_scratch); free_vec(extra); free_vec(layer_births); free_vec(lb_scratch);
          emods.reserve(kEdgeBatch);
        }
      }
    });
  }

  static bool can_run_turbo(const CM& model, const std::vector<const Rule*>& rules) {
    constexpr bool is32 = sizeof(IdxT) == 4;
    const uint64_t max_idx = is32 ? uint64_t(UINT32_MAX) : ((1ULL << 40) - 1ULL);
    const uint64_t max_st = 1ULL << (is32 ? 31 : 40);
    if (model.n_docs >= kShared32 || !model.V || model.V > kMaxVocab || model.max_doc_len >= UINT32_MAX ||
        rules.size() >= kShared32 || model.n_states >= max_st || model.edges.size() > max_idx ||
        model.leaf_base > max_idx || model.corpus_len > max_idx ||
        model.leaf_base + model.corpus_len > max_idx + 1ULL ||
        !edge_mode_fits(model.edges.mode, model.V, model.leaf_base + model.corpus_len)) return false;
    if constexpr (is32) {
      if (model.n_docs + 1 >= kNarrowOccLimit || model.max_doc_len > kNarrowLengthMax ||
          model.corpus_len > uint64_t(kNarrowLengthMax)) return false;
    }
    uint64_t sum_to = 0;
    for (const Rule* r : rules) sum_to += r->to.len;
    if (sum_to >= UINT32_MAX) return false;

    // Local row totals use signed 32-bit differences and are bounded by the first token's frequency.
    const uint64_t occ_limit = is32 ? uint64_t(kNarrowOccLimit) : (1ULL << 31);
    for (uint32_t w = 0; w < model.V; ++w)
      if (model.root_occ[w] >= occ_limit) return false;
    return true;
  }
};

template <typename Delta>
struct ActiveByToken {
  struct Entry { uint32_t dci, next; Delta delta; };
  std::vector<Entry> pool;
  std::vector<uint32_t> head, used;
  FlatMap<uint32_t> fallback;

  ActiveByToken(uint32_t V, size_t reserve) : head(V <= doc_cache::kDirectVMax ? V : 0u) {
    pool.reserve(reserve);
  }
  void clear() {
    if (head.empty()) fallback.clear();
    else { for (uint32_t w : used) head[w] = 0u; used.clear(); }
    pool.clear();
  }
  inline uint32_t head_of(uint32_t w) const { return head.empty() ? fallback.get(w) : head[w]; }
  // Prefetch the chain line one link ahead, plus the next entry's candidate (and tail) line before visiting.
  template <typename Self, typename Cand, typename Tail, typename Fn>
  static void walk_from(uint32_t e, Self& self, std::vector<Cand>& cands, const Tail* tails, Fn&& visit) {
    for (; e;) {
      auto& entry = self.pool[e - 1u];
      const uint32_t nxt = entry.next;
      if (__builtin_expect(nxt != 0u, 0)) {
        const auto& np = self.pool[nxt - 1u];
        if (np.next) __builtin_prefetch(&self.pool[np.next - 1u]);
        __builtin_prefetch(&cands[np.dci]);
        if (tails) __builtin_prefetch(&tails[np.dci]);
      }
      visit(cands[entry.dci], entry);
      e = nxt;
    }
  }
  template <typename Cand, typename Fn>
  void for_from(uint32_t e, std::vector<Cand>& cands, Fn&& visit) const { walk_from(e, *this, cands, static_cast<const char*>(nullptr), visit); }
  template <typename Cand, typename Fn>
  void for_from(uint32_t e, std::vector<Cand>& cands, Fn&& visit) { walk_from(e, *this, cands, static_cast<const char*>(nullptr), visit); }
  template <typename Cand, typename Tail, typename Fn>
  void for_from(uint32_t e, std::vector<Cand>& cands, const std::vector<Tail>& tails, Fn&& visit) {
    walk_from(e, *this, cands, tails.data(), visit);
  }
  template <typename Cand, typename Fn>
  void for_token(uint32_t w, std::vector<Cand>& cands, Fn&& visit) const {
    for_from(head_of(w), cands, std::forward<Fn>(visit));
  }
  void push(uint32_t w, uint32_t dci, Delta delta) {
    uint32_t& hd = head.empty() ? fallback.upsert(w) : head[w];
    if (!hd && !head.empty()) used.push_back(w);
    pool.push_back({dci, hd, delta});
    hd = uint32_t(pool.size());
  }
};

struct CachePrefix { double g = 0.0, u = 0.0; };
struct CacheCand : DocGain {
  CachePrefix cut;
  int32_t delta_u = 0;
  uint32_t replayed = 0;

  void close_interval(int32_t shift, uint32_t completed, CachePrefix end) {
    if (completed) gain += delta_u * (end.u - cut.u) - double(int64_t(shift) * completed) * (end.g - cut.g);
  }
  struct BlockPrefix {
    uint64_t Z;
    uint32_t U;
    double cost = 0.0;
    void score(double p, uint64_t count) { cost += fast_token_bits(p); ++Z; U += !count; }
  };
  BlockPrefix begin_block(int32_t shift, uint32_t i, uint32_t distinct, CachePrefix before) {
    const uint32_t completed = hits - 1u;
    close_interval(shift, completed, before);
    return {uint64_t(int64_t(i) + int64_t(shift) * completed), distinct + delta_u};
  }
  void replace_linear(const doc_cache::QueryOut& q, uint32_t i, uint64_t dz) {
    replayed = i;
    gain += q.g_i * double(dz) - q.u_i * delta_u;
  }
  template <typename UniFn>
  void hit_correction(const doc_cache::QueryOut& q, double bits, uint32_t i,
                      int32_t net, int32_t shift, double through_u, UniFn&& uni) {
    const int64_t dc = int64_t(net) * hits;
    if (replayed != i) gain += gated::cache_hit_gain_corr_fn(q, bits, i, dc, int64_t(shift) * hits, delta_u, uni);
    // A first occurrence changes the distinct count only after scoring this token.
    const int sign = (net > 0 && !q.c0) ? 1 : ((net < 0 && q.c0 && int64_t(q.c0) + dc <= 0) ? -1 : 0);
    if (sign) { gain += double(sign) * (through_u - cut.u); delta_u -= sign; }
  }
  void hit_correction(const doc_cache::QueryOut& q, const gated::Cfg& cfg, double bits, uint32_t i,
                      int32_t net, int32_t shift, double through_u) {
    hit_correction(q, bits, i, net, shift, through_u, [&](double p, uint64_t Z, uint32_t U, uint64_t c) {
      return gated::cache_uni_step(p, cfg, uint32_t(q.b_bin), Z, U, c);
    });
  }
};

// Target chains are immutable. A source needs only the first slot of its contiguous document group.
template <class Map>
uint32_t doc_group_start(Map& index, uint32_t key, size_t size) {
  uint32_t& slot = index.upsert(key);
  if (!slot) slot = uint32_t(size) + 1u;
  return slot - 1u;
}

inline uint32_t cache_foll_count(const doc_cache::State& cache, uint32_t nid, uint32_t tok) { return cache.pat.foll_count(cache.pat.nodes[nid - 1u], tok); }
// Follower count for the document's recorded context of word `s` (zero if unseen).
inline uint32_t cache_foll_from(const doc_cache::State& cache, uint32_t s, uint32_t tok) {
  const uint32_t nid = cache.rt.d1_get(s);
  return nid ? cache_foll_count(cache, nid, tok) : 0u;
}

struct CacheSplits {
  struct Cand : CacheCand { uint32_t cid, last_pos = 0; };
  std::vector<Cand> cands;
  FlatMap<uint32_t> index;
  // Compact 24B target: rule id lives in Cand (ds.cid); len_b (<= 256) and multiplicity (1..len_b) pack biased into bytes.
  struct Target {
    static constexpr uint8_t kInit = 1u, kSeenA0 = 2u, kSeenNext = 4u;
    static_assert(Rule::kMaxFastLength <= 256u);
    uint32_t w, a0, a1_or_next, a_last, moved;
    uint8_t at, flags, len_m2, mult_m1;
    bool has(uint8_t f) const { return (flags & f) != 0u; }
    void set(uint8_t f) { flags = uint8_t(flags | f); }
    uint32_t len_b() const { return uint32_t(len_m2) + 2u; }
    uint32_t mult() const { return uint32_t(mult_m1) + 1u; }
    uint32_t next_piece() const { return len_b() <= 3u ? (at == 0u ? a1_or_next : a_last) : a1_or_next; }
  };
  using Active = ActiveByToken<Target>;
  Active active;

  struct Tail {
    static constexpr uint8_t kInline = 4u;
    uint32_t moved = 0, extra = 0;
    uint32_t next4[kInline];
    uint8_t n_next = 0;
    bool seen_a0 = false;
    // For source S and last piece L, extra = |followers(S) \ followers(L)| before renaming S.
    // The new S follower can be accounted for here: the next step has predecessor S, never L.
    void observe(const doc_cache::State& cache, uint32_t s, uint32_t a0, uint32_t l, uint32_t prev, uint32_t next) {
      const bool joined = prev == l || prev == s;
      moved += joined;
      if (next == kNone32) return;
      seen_a0 |= next == a0;
      if (n_next < kInline) next4[n_next++] = next;
      if (joined && next == s) return;
      if (!cache_foll_from(cache, s, next) && !cache_foll_from(cache, l, next)) ++extra;
    }
  };
  std::vector<Tail> tails;

  explicit CacheSplits(uint32_t V) : active(V, 512) { cands.reserve(256); }
  void clear() { active.clear(); tails.clear(); index.clear(); cands.clear(); }
  void activate(uint32_t dci, uint32_t w, const uint32_t* seq, uint32_t len, const SplitPiece* freq) {
    Target t{w, seq[0], seq[1], seq[len - 1u], 0u, 0u, 0u, uint8_t(len - 2u), 0u};
    for (uint32_t j = 0; j < len; ++j) if (seq[j] != w && !freq[j].prev) {
      t.mult_m1 = uint8_t(freq[j].total - 1u);
      t.at = uint8_t(j);
      if (len > 3u) t.a1_or_next = j + 1u < len ? seq[j + 1u] : 0u;
      active.push(seq[j], dci, t);
    }
  }
  template <typename Index>
  inline uint32_t multiplicity(const Index& splits, uint32_t cid, const Target& ch, uint32_t word) const {
    const uint32_t lb = ch.len_b();
    if (lb <= 3u)
      return uint32_t(word == ch.a0) + uint32_t(word == ch.a1_or_next) + uint32_t(lb == 3u && word == ch.a_last);
    return splits.multiplicity(cid, word);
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
  using CandHot = typename Base::CandHot;
  using CandidateIndex = typename Base::CandidateIndex;
  using GenRuleMeta = typename Base::GenRuleMeta;
  using GenIndex = typename Base::GenIndex;
  using BridgeBank = typename Base::BridgeBank;
  using BridgeMemo = typename Base::BridgeMemo;
  using CurStep = typename Base::CurStep;
  using CurStepCache = typename Base::CurStepCache;
  using BridgeArgs = typename Base::BridgeArgs;
  using SparseEdgeMap = typename Base::SparseEdgeMap;
  using LooCtx = typename Base::LooCtx;
  using WorkerOut = typename Base::WorkerOut;
  using FastStats = typename Base::template FastStats<true>;
  using NodeLevel = typename Base::NodeLevel;
  using Base::kDeleteHorizon, Base::kCacheHorizon, Base::bref_unif,
        Base::rem_cstar, Base::pf,
        Base::m, Base::em_cfg_, Base::n_states, Base::E_out, Base::active_vocab_cnt, Base::ref_of,
        Base::cursor_ref, Base::for_node_levels, Base::walk_vocab_ref, Base::append_unif_interval,
        Base::exact_ov_at, Base::base_tot_for_cand, Base::try_get_int1_fast, Base::walk_j_interval, Base::matches_full_cstar,
        Base::del_bridge_ref, Base::prepare_candidates, Base::scan_corpus_pre,
        Base::accumulate_global_adjoint, Base::finalize_gains, Base::top;
  using Base::Base;

  static inline uint64_t scaled_hits(uint64_t n, double ov_ratio) {
    return std::max<uint64_t>(1, uint64_t(std::llround(double(n) * ov_ratio)));
  }

  // Exact overlap scaled to the surviving source counts, or -1 when unavailable.
  [[gnu::always_inline]] static inline int scaled_ov_or_none(uint32_t raw_ov, uint32_t source_cs, uint32_t rw_cs) {
    return rw_cs > 0 ? int(scale_ov(raw_ov, source_cs, rw_cs)) : -1;
  }

  template <bool TrackBref>
  [[gnu::always_inline]] inline void append_unif_t(Affine& chain, double& b_ref, uint32_t deg, bool hit, uint32_t lo, uint32_t hi) const {
    if constexpr (TrackBref) this->append_unif_interval(chain, b_ref, deg, hit, lo, hi);
    else this->append_unif_interval(chain, deg, hit, lo, hi);
  }

  // Count the observed edge via the known next position in the held-out document.
  uint32_t raw_hit(const FastStats& stats, uint32_t i, uint32_t depth) const {
    const auto& ex = *stats.ex;
    typename CM::LooWalkState ws;
    m.advance_loo_walk_state(ex, ws, i);
    if (ws.l_rep <= depth) return uint32_t(ws.prev_l_leaf > depth);
    uint32_t vi = ws.v_vi;
    while (ex.nodes[vi].parent_len > depth) vi = ex.nodes[vi].parent_vi;
    return uint32_t(m.node_occ(ex.node_keys[vi])) - ex.nodes[vi].occ_e;
  }

  Row raw_row(const FastStats& stats, const StateRef& ref, const ExclNode* nd) const {
    if (ref.kind() == StateRef::Node3) return stats.node_raw(ref.a, nd);
    Row r;
    this->for_followers_full_slot(ref, [&](uint32_t, uint64_t, StateRef dst) { r.add(uint32_t(occ_ref_loo(stats, dst))); });
    return r;
  }

  Row raw_row(const FastStats& stats, const StateRef& ref) const {
    return raw_row(stats, ref, ref.kind() == StateRef::Node3 ? stats.find_excl(ref.a) : nullptr);
  }

  // A rewritten row is bounded by the original first-token count plus hits * len_b,
  // both at most INT32_MAX for finite splits. Keep exact counts even in the spill table.
  struct RawExtra {
    uint32_t used = 0;
    struct Slot { uint32_t token, count; } tiny[8];
    FlatMap<uint32_t, 32> spill;
    void add(uint32_t z, uint32_t c) {
      if (!c) return;
      for (uint32_t i = 0; i < used; ++i) if (tiny[i].token == z) { tiny[i].count += c; return; }
      if (used < 8) tiny[used++] = {z, c};
      else spill.upsert(z) += c;
    }
    template <typename Fn> void for_each(Fn&& fn) const {
      for (uint32_t u = 0; u < used; ++u) fn(tiny[u].token, tiny[u].count);
      for (uint32_t u : spill.used) fn(spill.tab[u].key, spill.tab[u].val);
    }
  };

  inline StateRef doc_ctx_at(const FastStats& stats, const Cursor& before, uint32_t i, uint32_t depth, const ExclNode*& nd) const {
    if (depth > before.l2) return StateRef::make_leaf(before.leaf_pos);
    const auto& ex = *stats.ex;
    uint32_t vi = ex.nodes[ex.rep_vi[i - 1u]].live_vi;
    while (ex.nodes[vi].parent_len >= depth) vi = ex.nodes[vi].parent_vi;
    nd = &ex.nodes[vi];
    return StateRef::make_node3(ex.node_keys[vi]);
  }

  [[gnu::noinline]] Affine raw_after(const FastStats& stats, BridgeMemo& memo, const Cursor& before, const uint32_t* doc, uint32_t i,
                                    const CandHot& ch, const uint32_t* seq, uint32_t j, uint32_t y,
                                    double* bref = nullptr, const StateRef* boundary = nullptr) const {
    if (bref) *bref = 1.0;
    const uint32_t w = ch.w, n = ch.len_b;
    if (!top) {
      // Order 1 (order parameter == 2): exact empirical LOO prediction directly from occurrence totals.
      const uint64_t h = stats.occ_root(ch.rw_node), cy = y < m.V ? stats.occ_root(m.root_trans[y]) : 0ULL;
      const uint32_t mult = uint32_t(std::count(seq, seq + n, y));
      const uint64_t add = h * mult, rem = (y == w) ? h : 0ULL;
      const double tot = double(stats.totals().tokens) + double(h) * double(n - 1u);
      return {m.empirical_base(double(cy + add > rem ? cy + add - rem : 0ULL), tot), 0.0};
    }
    if (uint64_t(i) * n + j < top) return {};
    const int64_t budget = __atomic_load_n(&ch.raw_budget, __ATOMIC_RELAXED);
    if (budget < CandHot::kRawWork) return {};
    // Cheap events are bounded by the local window per hit. Charge only
    // costly walks against a candidate-wide allowance per rewritten token.
    auto spent = [&](int64_t work) {
      return __builtin_expect(work >= CandHot::kRawWork, 0) &&
             __atomic_sub_fetch(&ch.raw_budget, work, __ATOMIC_RELAXED) < CandHot::kRawWork;
    };
    struct Pos { uint32_t i, j, left; };
    Pos start{i, j, top};
    bool has_src = false, has_head = false;
    if (start.j >= top) start.j -= top;
    else {
      uint32_t need = top - j;
      while (start.i && need) {
        const uint32_t tok = doc[--start.i], len = tok == w ? n : 1u;
        has_src |= tok == w;
        has_head |= tok == ch.a0;
        if (len >= need) start.j = len - need;
        need = need > len ? need - len : 0u;
      }
      if (need) { spent(i / CandHot::kRawWork); return {}; }
    }
    int64_t work = (int64_t(i - start.i) + n) / CandHot::kRawWork;
    auto take = [&](Pos& p) {
      ++work;
      --p.left;
      const uint32_t x = p.i == i ? w : doc[p.i];
      if (x != w) { ++p.i; return x; }
      const uint32_t z = seq[p.j++];
      if (p.j == n) { ++p.i; p.j = 0; }
      return z;
    };
    RawExtra extra;
    StateRef big, other;
    uint32_t degree = 0;
    auto emit = [&](StateRef r) {
      const uint32_t deg = r.kind() == StateRef::Node3 ? m.deg_non_sep(r.a) : 1u;
      const uint32_t cost = std::min(deg, degree);
      work += cost;
      if (work >= budget) return;
      if (!big || deg > degree) { degree = deg; std::swap(big, r); }
      if (!other && cost > std::size(extra.tiny)) { other = r; return; }
      if (r) this->for_followers_full_slot(r, [&](uint32_t z, uint64_t, StateRef dst) {
        extra.add(z == w ? seq[0] : z, uint32_t(occ_ref_loo(stats, dst)));
      });
    };
    // Each live preimage has a distinct original start (including the first
    // piece offset). At a fork the two extensions partition a subset of its
    // occurrences: following the smaller one first halves mass on each push.
    struct Frame { Pos p; StateRef r; } pending[std::numeric_limits<uint32_t>::digits];
    uint32_t size = 0;
    auto matches = [&](Pos& q, uint32_t b, StateRef src) {
      while (b < n && q.left) if (take(q) != seq[b++]) return false;
      if (b == n) return true;
      extra.add(seq[b], uint32_t(occ_ref_loo(stats, src)));
      return false;
    };
    // Depth-1 Node3 states step directly via root-1 edge acceleration (r1_u set only for the initial token).
    const bool has_ea = !m.ea.r1_meta.empty();
    auto next_r1 = [&](const StateRef& r, uint32_t tok, uint32_t u) __attribute__((always_inline)) {
      if (r.kind() != StateRef::Node3) return stats.next_ref(r, tok);
      const bool d1 = has_ea && u < m.V && size_t(r.a) < n_states && m.context_len(size_t(r.a)) == 1u;
      return stats.live_dst(d1 ? m.ea_trans_r1(u, r.a, tok) : m.trans_flat(r.a, tok));
    };
    auto run = [&](StateRef r, Pos p, uint32_t r1_u = UINT32_MAX) {
      for (;;) {
        while (r && p.left) {
          if (__builtin_expect(work >= budget, 0)) return;
          const uint32_t x = take(p);
          const uint32_t u = std::exchange(r1_u, UINT32_MAX);
          StateRef plain = u != UINT32_MAX ? next_r1(r, x, u) : stats.next_ref(r, x);
          if (x == seq[0]) {
            StateRef src = u != UINT32_MAX ? next_r1(r, w, u) : stats.next_ref(r, w);
            Pos q = p;
            if (src && matches(q, 1u, src)) {
              if (plain) {
                if (this->occ_ref(plain) < this->occ_ref(src)) { std::swap(src, plain); std::swap(p, q); }
                pending[size++] = {p, plain};
              }
              p = q;
              r = src;
              continue;
            }
          }
          r = plain;
        }
        if (r) emit(r);
        if (!size) return;
        const Frame f = pending[--size];
        p = f.p;
        r = f.r;
      }
    };
    Pos tail = start;
    const uint32_t x = take(tail);
    // A right window ends at the next w. A unique suffix start and no later head leave
    // only the literal suffix and w; defer two live paths to the ordinary work accounting.
    if (boundary && !has_head && (ch.flags & CandHot::kRawPrefix) && before.l3 <= CandHot::kRawWork &&
        (!*boundary || i - start.i > before.l) && std::count(seq, seq + n, x) == 1) {
      big = *boundary ? *boundary : cursor_ref(before, i - start.i);
    } else if ((ch.flags & (has_src ? CandHot::kRawUnique : CandHot::kRawPrefix)) && !has_head &&
        !start.j && start.i < i && std::find(seq + 1, seq + n, doc[start.i]) == seq + n) {
      const uint32_t depth = i - start.i;
      if (depth > before.l) return {};
      const auto& ex = *stats.ex;
      const ExclNode* nd = nullptr;
      big = doc_ctx_at(stats, before, i, depth, nd);
      if (!j && big.kind() == StateRef::Leaf) {
        const size_t p = size_t(big.a) + 1u;
        if (p >= m.corpus_len || !stats.live_leaf(p)) return {};
        const uint32_t z = m.corpus_at(p);
        if (z >= m.V) return {};
        if (bref) *bref = 0.5;
        const double d = m.discounts.at(top + 1u, 0)[0];
        return {(z == w ? ch.a0 : z) == y ? 1.0 - d : 0.0, d};
      }
      const uint32_t c = raw_hit(stats, i, depth);
      // A row with both w and a0 contributes its nonroot suffix link to ov_bloom.
      const bool joint = !nd || nd->parent_vi == UINT32_MAX ||
          (ch.ov_bloom & (1ULL << (CandidateIndex::ov_hash(ex.node_keys[nd->parent_vi]) >> 58)));
      if (j) {
        extra.add(y, c);
        big = !joint || (j > 1u && !ch.pair01) ? StateRef{} : stats.walk_ref(big, seq, j);
      } else {
        Row row = stats.node_raw(big.a, nd);
        const bool ea_d1 = depth == 1u && has_ea && m.context_len(size_t(big.a)) == 1u;
        auto count = [&](uint32_t z) {
          if (z == doc[i]) return c;
          const IdxT d = ea_d1 ? m.ea_trans_r1(doc[i - 1u], big.a, z) : m.trans_flat(big.a, z);
          return uint32_t(stats.occ_root(d));
        };
        uint32_t cy = c;
        if ((y == ch.a0 && !c) || (joint && row.degree() > 1u)) {
          const uint32_t cw = count(w);
          if (!cw && !row.total) return {};
          const uint32_t ca = cw || y == ch.a0 ? count(ch.a0) : 0u;
          if (cw && ca) row.merge_replace(cw, ca, cw + ca);
          if (y == ch.a0) cy = cw + ca;
        }
        if (bref) *bref = row.b_ref();
        return row.layer(cy, m.discounts.at(top + 1u, Discounts::rbin(row.total)));
      }
    } else if (!has_src && !has_head && !start.j && start.i < i &&
               std::find(seq + 1, seq + n, doc[start.i]) == seq + n) {
      // Unique start context: walk it directly from the document's suffix state, collecting partial-rule extras.
      const uint32_t depth = i - start.i;
      if (depth > before.l) return {};
      const ExclNode* nd0 = nullptr;
      StateRef r = doc_ctx_at(stats, before, i, depth, nd0);
      for (uint32_t k = 0; k < j && ++work < budget; ++k) {
        if (seq[k] == seq[0]) {
          const uint32_t rem = j - 1u - k;
          if (std::equal(seq + k + 1u, seq + k + 1u + rem, seq + 1u))
            if (const StateRef src = stats.next_ref(r, w)) extra.add(seq[j - k], uint32_t(occ_ref_loo(stats, src)));
        }
        r = r ? stats.next_ref(r, seq[k]) : StateRef{};
      }
      if (r && !big) emit(r);
    } else {
      if (const StateRef r = stats.live_dst(m.root_trans[x])) run(r, tail, x);
      if (const StateRef src = stats.live_dst(m.root_trans[w]))
        for (uint32_t b = 0; b < n && work < budget; ++b) if (x == seq[b]) {
          Pos q = tail;
          if (matches(q, b + 1u, src)) run(src, q, w);
        }
    }
    if (spent(work) || (!big && !extra.used)) return {};
    if (!big && !other) {
      Row r{};
      uint32_t cy = 0;
      extra.for_each([&](uint32_t tok, uint32_t cnt) { r.add(cnt); if (tok == y) cy += cnt; });
      if (bref) *bref = r.b_ref();
      return r.layer(cy, m.discounts.at(top + 1u, Discounts::rbin(r.total)));
    }
    const ExclNode* big_nd = big.kind() == StateRef::Node3 ? stats.find_excl(big.a) : nullptr;
    Row r = raw_row(stats, big, big_nd);
    if (other) {
      const Row more = raw_row(stats, other);
      const auto d = this->bridge_delta(stats, big, other, 0, degree, memo, big_nd);
      const int64_t dm[3] = {d.m1, d.m2, d.m3};
      r.total += more.total;
      for (int i = 0; i < 3; ++i) r.b[i] += more.b[i] + dm[i];
    }
    auto count_of = [&](const StateRef& a, uint32_t z) -> uint32_t {
      return a.kind() == StateRef::Node3 ? uint32_t(stats.occ_root(m.trans_flat(a.a, z)))
                                         : uint32_t(this->occ_ref(stats.next_ref(a, z)));
    };
    auto old = [&](uint32_t z) -> uint32_t { return count_of(big, z) + (other ? count_of(other, z) : 0u); };
    if (const uint32_t cw = old(w)) {
      r.remove(cw);
      extra.add(seq[0], cw);
    }
    uint32_t cy = old(y);
    auto merge = [&](uint32_t z, uint32_t inc) {
      const uint32_t before = z == y ? cy : old(z);
      r.remove(before);
      r.add(before + inc);
      if (z == y) cy += inc;
    };
    extra.for_each(merge);
    if (bref) *bref = r.b_ref();
    return r.layer(cy, m.discounts.at(top + 1u, Discounts::rbin(r.total)));
  }

  // ---- [6.8] StepOut/StepTrace, Forward Kernels & Local Corpus Scan ----
  struct Up1Slot {
    Affine upper{};
    uint32_t wdeg = 0, wz = 0;
    double b_ref = 1.0, b_ref2 = 1.0;
  };

  template <uint32_t H> struct StepOutT {
    struct Tail { double p = 0.0, b_ref = 1.0; } tail[H]{};
    Up1Slot up[H]{};
    Affine up2[H]{};
    IdxT anc_v[H + 1]{};
    Row f1_row{};
    uint32_t f1_c = 0, st_l = 0;
    inline Up1Slot upper_at(uint32_t t) const { return t < H && t < st_l ? up[t] : Up1Slot{}; }
    inline Affine upper2_at(uint32_t t) const { return t < H && t < st_l ? up2[t] : Affine{}; }
  };

  template <uint32_t H, bool Cache> struct StepTraceT {
    StepOutT<H>& out;
    bool need_up2 = false;
    struct Layer { double direct, keep, b_ref; } layers[H + 1];
    double top_bref = 1.0, top_bref2 = 1.0;
    uint32_t layer_mask = 0;
    Affine top_sh{}, top_sh2{};
    // H bounds the number of right-hand events. The continuation bound applies after shifting.
    const uint32_t limit;
    explicit StepTraceT(StepOutT<H>& o, bool nu2, uint32_t sl, uint32_t depth)
        : out(o), need_up2(nu2), limit(depth - 1u) {
      out.st_l = sl;
      out.f1_row = {};
      out.f1_c = 0;
      for (uint32_t d = 1, d_hi = std::min(sl, H); d <= d_hi; ++d) {
        out.anc_v[d] = 0;
        out.up[d - 1u].wdeg = out.up[d - 1u].wz = 0;
      }
    }
    inline void record_layer(uint32_t d, Affine orig, Affine shifted, Affine shifted2, double bref_step) {
      if (d <= H) {
        layers[d] = {orig.direct, orig.keep, bref_step};
        out.up[d - 1u].upper = shifted;
        if (need_up2) out.up2[d - 1u] = shifted2;
        layer_mask |= (1u << d);
      } else if (d < limit) {
        top_sh.append(shifted.direct, shifted.keep);
        if constexpr (Cache) top_bref *= bref_step;
        if (need_up2 && d + 1u < limit) {
          top_sh2.append(shifted2.direct, shifted2.keep);
          if constexpr (Cache) top_bref2 *= bref_step;
        }
      }
    }
    inline void record_source(uint32_t d, uint32_t deg, bool hit) {
      if (d >= 1 && d <= H) { out.up[d - 1u].wdeg = deg; out.up[d - 1u].wz = hit; }
    }
    inline void record_interval(const Discounts& disc, uint32_t lo, uint32_t hi, uint32_t deg, bool hit, bool sh_hit, bool src_h) {
      if (!deg || lo > hi) return;
      const size_t rb = Discounts::rbin(deg);
      const double inv_deg = fast_inv_count(deg);
      if (hi > H) {
        const uint32_t top_lo = std::max(lo, H + 1u);
        auto shifted = [&](uint32_t shift, Affine& ch, double& br) {
          if (shift >= limit || top_lo > limit - shift) return;
          const uint32_t last = std::min(hi, limit - shift);
          const double ps = disc.product(top_lo + shift, last + shift, rb);
          ch.append(sh_hit ? (1.0 - ps) * inv_deg : 0.0, ps);
          if constexpr (Cache) br *= bref_unif(top_lo, last);
        };
        shifted(1u, top_sh, top_bref);
        if (need_up2) shifted(2u, top_sh2, top_bref2);
      }
      auto unif_layer = [&](uint32_t ord, bool h) -> Affine {
        const double g = disc.at(ord, rb)[0];
        return {h ? (1.0 - g) * inv_deg : 0.0, g};
      };
      for (uint32_t d = std::min(hi, H); d >= lo; --d) {
        record_layer(d, unif_layer(d + 1u, hit), unif_layer(d + 2u, sh_hit),
                     need_up2 ? unif_layer(d + 3u, sh_hit) : Affine{}, 0.5);
        record_source(d, deg, src_h);
        if (d == 1) break;
      }
    }
    inline void finish(double base_q0, uint32_t max_t) const {
      const uint32_t st_l = out.st_l, depth = limit + 1u;
      const uint32_t lim_t = std::min(max_t, H - 1u) + 1u, t_hi = std::min({std::min(st_l, H) + 1u, lim_t, depth});
      double p = base_q0, br = 1.0;
      out.tail[0] = {p, br};
      for (uint32_t d = 1; d < t_hi; ++d) {
        if (layer_mask & (1u << d)) {
          const auto& l = layers[d];
          p = l.direct + l.keep * p;
          if constexpr (Cache) br *= l.b_ref;
        }
        out.tail[d] = {p, br};
      }
      for (uint32_t d = t_hi; d < lim_t; ++d) out.tail[d] = {p, br};
      Affine cur_sh = top_sh, cur_sh2 = top_sh2;
      double cur_br = top_bref, cur_br2 = top_bref2;
      for (uint32_t t = std::min(st_l, H); t-- > 0; ) {
        if (layer_mask & (1u << (t + 1u))) {
          if (t + 2u < depth) {
            cur_sh.append(out.up[t].upper);
            if constexpr (Cache) cur_br *= layers[t + 1u].b_ref;
          }
          if (need_up2 && t + 3u < depth) {
            cur_sh2.append(out.up2[t]);
            if constexpr (Cache) cur_br2 *= layers[t + 1u].b_ref;
          }
        }
        out.up[t].upper = cur_sh;
        if constexpr (Cache) out.up[t].b_ref = cur_br;
        if (need_up2) {
          out.up2[t] = cur_sh2;
          if constexpr (Cache) out.up[t].b_ref2 = cur_br2;
        }
      }
    }
  };

  struct HotFrame {
    Affine lay;
    IdxT v;
    uint8_t dst_kind, active_mask;
    bool has_c;
    uint32_t depth;
    double keep_before, sd, invT;
  };

  struct CaptureBuf : gated::ScratchList<HotFrame, 64> {
    inline void push_cont(Affine lay, IdxT v, uint8_t kind, bool inl, bool same_doc, uint8_t active,
                          uint32_t c, uint32_t k, double keep, double sd, double invT) {
      if (inl || (kind == 1u && !same_doc && !c)) active &= 1u;
      this->push_slot() = {lay, v, kind, active, c != 0, k, keep, sd, invT};
    }
    inline void push_passive(Affine lay) {
      if (!this->size()) return;
      auto& f = this->push_slot();
      f.lay = lay;
      f.v = 0;
    }
  };

  template <bool RecordTrace, uint32_t H, typename TraceT>
  [[gnu::always_inline]] inline void record_cont_trace(
      StepOutT<H>* step_out, TraceT& trace, bool need_up2, uint32_t k, size_t rb, const Row& row, uint32_t c,
      double invT, uint32_t deg, bool live, const Affine& lay, double br_step) const {
    if constexpr (RecordTrace) {
      if (k == 1u) { step_out->f1_row = row; step_out->f1_c = c; }
      const Affine lay_sh_w = (k < Discounts::k_ord - 1u) ? eval_cont_layer(m.discounts.at(k + 2u, rb), c, row.b[0], row.b[1], row.b[2], invT) : lay;
      const Affine lay_sh2_w = need_up2 ? ((k < Discounts::k_ord - 2u) ? eval_cont_layer(m.discounts.at(k + 3u, rb), c, row.b[0], row.b[1], row.b[2], invT) : lay_sh_w) : lay;
      trace.record_layer(k, lay, lay_sh_w, lay_sh2_w, br_step);
      if (k <= H) trace.record_source(k, deg, live);
    }
  }

  template <bool RecordTrace, int EmitMode, uint32_t H, bool Cache = false> [[gnu::noinline]] Prediction score_step_fast_loo(
      const FastStats& stats, const ExclTable& ex, typename CM::LooWalkState& ws,
      uint32_t i, uint32_t w, FoldTotals totals, StepOutT<H>* step_out,
      [[maybe_unused]] uint32_t max_t, [[maybe_unused]] bool need_up2,
      CurStepCache* cur_cache, CaptureBuf& cap, double& base_out, uint64_t& base_count_out,
      [[maybe_unused]] const uint8_t* node_act = nullptr) const {
    if constexpr (EmitMode != 2) cap.clear();
    if (cur_cache) { cur_cache->n = 0; cur_cache->complete = true; }
    if (i == 0) {
      const IdxT r = m.root_trans[w];
      const uint64_t cnt = r ? uint64_t(m.occ_any(r)) : 0ULL;
      base_count_out = cnt > ex.doc0_cnt ? cnt - ex.doc0_cnt : 0ULL;
      base_out = m.empirical_base(double(base_count_out), double(totals.tokens));
      m.advance_loo_walk_state(ex, ws, 0u);
      return {base_out, 1.0, 1.0};
    }
    Affine chain;
    double b_ref_tot = 1.0;
    if (ws.l_rep > top) {
      while (ex.nodes[ws.v_vi].parent_len >= top) ws.v_vi = ex.nodes[ws.v_vi].parent_vi;
      ws.l_rep = top;
    }
    ws.prev_l_leaf = std::min(ws.prev_l_leaf, top);
    const uint32_t st_l = std::min(std::max(ws.prev_l_leaf, ws.l_rep), top - 1u);
    using TraceT = std::conditional_t<RecordTrace, StepTraceT<H, Cache>, int>;
    TraceT trace = [&]() {
      if constexpr (RecordTrace) return StepTraceT<H, Cache>(*step_out, need_up2, st_l, top);
      else return 0;
    }();
    struct FastLooVis {
      const PerturbTurboEngine& eng;
      const CM& m;
      const FastStats& stats;
      Affine& chain;
      double& b_ref_tot;
      CaptureBuf& cap;
      CurStepCache* cur_cache;
      StepOutT<H>* step_out;
      TraceT& trace;
      const uint8_t* node_act;
      bool need_up2;
      [[gnu::always_inline]] void push_cc(const typename CM::LooStepHit& h, uint32_t cw, uint32_t pcs, Row rw_v, bool lng) const {
        if (cur_cache && cur_cache->n < CurStepCache::kCapacity)
          cur_cache->s[cur_cache->n++] = {h.v, h.k, h.vnd.parent_len, h.deg, cw, pcs, rw_v, h.target_vi, h.live, lng, bool(h.vnd.is_inl)};
      }
      [[gnu::always_inline]] void on_leaf(uint32_t lo, uint32_t hi, bool live, size_t next_pos) const {
        if (lo > eng.top) return;
        hi = std::min(hi, eng.top);
        chain.append(eval_unif_interval(m.discounts, lo, hi, 1u, live));
        if constexpr (Cache) b_ref_tot *= bref_unif(lo, hi);
        if constexpr (RecordTrace) trace.record_interval(m.discounts, lo, std::min(hi, eng.top - 1u), 1u, live, live, live && stats.live_leaf(next_pos));
      }
      [[gnu::always_inline]] void on_node(IdxT v, uint32_t lo, uint32_t k) const {
        if constexpr (RecordTrace) for (uint32_t d = lo, d_hi = std::min(k, H); d <= d_hi; ++d) step_out->anc_v[d] = v;
      }
      [[gnu::always_inline]] void apply_row(const typename CM::LooStepHit& h, Row row, uint32_t c, bool raw) const {
        const size_t rb = Discounts::rbin(row.total);
        const double invT = fast_inv_count(row.total);
        double sd;
        const Affine lay = eval_cont_layer(m.discounts.at(h.k + 1u, rb), c, row.b[0], row.b[1], row.b[2], invT, &sd);
        const double br_step = Cache ? (row.total ? gated::base_bfac(row.b[0], row.b[1], row.b[2], invT) : 1.0) : 1.0;
        if constexpr (Cache) b_ref_tot *= br_step;
        if constexpr (EmitMode != 2) {
          const uint8_t af = EmitMode == 1 ? node_act[h.vi] : 3u;
          if (af) cap.push_cont(lay, h.v, h.dst_kind, h.vnd.is_inl, !h.par_i_cross, af, c, h.k, chain.keep, sd, invT);
          else if (!raw) cap.push_passive(lay);
        }
        chain.append(lay);
        if (raw) return;
        push_cc(h, c, h.vnd.cstar, row, true);
        eng.template record_cont_trace<RecordTrace, H>(step_out, trace, need_up2, h.k, rb, row, c, invT, h.deg, h.live, lay, br_step);
      }
      void on_top(const typename CM::LooStepHit& h) const {
        // The top row is raw. Its shorter lengths share the same end positions.
        if (cur_cache && h.vnd.parent_len + 1u < h.k && cur_cache->n < CurStepCache::kCapacity) {
          push_cc(h, 0u, 1u, Row{}, false);
          --cur_cache->s[cur_cache->n - 1u].k;
        }
        const Row row = stats.node_raw(h.v, &h.vnd);
        if (!row.total) return;
        // A live target outside the explicit states has exactly one copy left in the fold.
        const uint32_t c = h.target_vi == UINT32_MAX ? uint32_t(h.live)
            : uint32_t(m.node_occ(stats.ex->node_keys[h.target_vi])) - stats.ex->nodes[h.target_vi].occ_e;
        apply_row(h, row, c, true);
      }
      [[gnu::always_inline]] void on_cont(const typename CM::LooStepHit& h) const {
        if (h.k == eng.top) return on_top(h);
        // Zero-mass rows are skipped here, but a split may add mass to them.
        if (cur_cache && (!h.tot || !h.deg)) cur_cache->complete = false;
        if (!h.tot) {
          if constexpr (RecordTrace) if (h.k <= H) trace.record_source(h.k, h.deg, h.live);
          return;
        }
        const Row row{uint32_t(h.tot), {pos_u32(h.vnd.b0_loo), pos_u32(h.vnd.b1_loo), pos_u32(h.vnd.b2_loo)}};
        apply_row(h, row, h.c, false);
      }
      [[gnu::always_inline]] void on_non_cont(const typename CM::LooStepHit& h) const {
        if (h.k == eng.top) return on_top(h);
        push_cc(h, 0u, 1u, Row{}, false);
      }
      [[gnu::always_inline]] void on_unif(uint32_t lo, uint32_t hi, const typename CM::LooStepHit& h) const {
        if (lo >= eng.top) return;
        hi = std::min(hi, eng.top - 1u);
        const Affine ul = eval_unif_interval(m.discounts, lo, hi, h.deg, h.live);
        if constexpr (EmitMode != 2) cap.push_passive(ul);
        chain.append(ul);
        if constexpr (Cache) b_ref_tot *= bref_unif(lo, hi);
        if constexpr (RecordTrace) trace.record_interval(m.discounts, lo, hi, h.deg, h.live, h.c != 0, h.live);
      }
    };
    m.template walk_loo_rep_step<true>(ex, ws, i, w,
        FastLooVis{*this, m, stats, chain, b_ref_tot, cap, cur_cache, step_out, trace, node_act, need_up2});
    const uint32_t cs = stats.root_continuations(w);
    base_count_out = cs;
    base_out = m.continuation_base(cs, totals.continuations);
    if constexpr (RecordTrace) trace.finish(base_out, max_t);
    return {chain.apply(base_out), chain.keep, b_ref_tot};
  }

  struct MatchScratch {
    Prediction preds[Rule::kMaxFastLength];
    Affine chains[Rule::kMaxFastLength];
    StateRef suffix[Rule::kMaxFastLength + 1];
  };

  // A missing suffix rules out every longer left context for the same first piece. One-level pipeline:
  // advance each context (prefetching its node for cstar), then materialize the previous level's cstar.
  uint32_t prepare_split_left(const FastStats& stats, CurStepCache& cc, uint32_t prev_w, uint32_t piece,
                              bool want_eq_flags = false) const {
    cc.left_eq_mask = 0u;
    uint32_t pi = 0, pk = 0;
    StateRef pdst{};
    const ExclNode* pnd = nullptr;
    bool p_longest = false, p_want_eq = false, pending = false;
    auto finish = [&]() __attribute__((always_inline)) {
      if (!pending) return;
      pending = false;
      const uint32_t cnt = (pdst && p_longest) ? uint32_t(stats.cstar_ref(LinkT(pk), pdst, pnd)) : 0u;
      cc.left[pi] = {pdst, cnt};
      if (p_want_eq && matches_full_cstar(pdst, pnd, pk)) cc.left_eq_mask |= 1u << pi;
    };
    uint32_t i = cc.n;
    for (; i; --i) {
      const auto& cs = cc.s[i - 1u];
      if (cs.only_w) { finish(); return i; }
      const ExclNode* nd = nullptr;
      const StateRef dst = (!cs.floor && prev_w < m.V && (cs.k == 1u || cs.v == m.root_trans[prev_w]))
                               ? stats.live_dst(m.ea_trans_r1(prev_w, cs.v, piece), &nd)
                               : stats.next_ref(StateRef::make_node3(cs.v), piece, &nd);
      if (!dst) { finish(); return i; }
      if (cs.longest && dst.kind() == StateRef::Node3 && !nd) m.prefetch_node(size_t(dst.a));
      finish();
      pi = i - 1u; pk = cs.k; pdst = dst; pnd = nd; p_longest = cs.longest;
      p_want_eq = want_eq_flags && cs.longest;
      pending = true;
    }
    finish();
    return 0u;
  }

  struct SplitLayer { Affine affine{}; double b_ref = 1.0; };

  // Continuation layer of a row whose only observed follower has continuation count `inc`, scored as a Row.
  [[gnu::always_inline]] static inline SplitLayer singleton_layer(const Discounts& disc, uint32_t inc, uint32_t depth, bool want_br = true) {
    Row r{};
    r.add(inc);
    if (!r.total) return {};
    const double inv = fast_inv_count(r.total);
    const auto& d = disc.at(depth + 1u, Discounts::rbin(r.total));
    return {eval_cont_layer(d, inc, r.b[0], r.b[1], r.b[2], inv), want_br ? gated::base_bfac(r.b[0], r.b[1], r.b[2], inv) : 1.0};
  }

  // Downstream only uses b7_of(b_ref) (all factors lie in [0, 1]): once below its lowest threshold (1e-6, bin 6)
  // pin b_ref at 0.0 and skip further tracking (memo-stored layers are always computed exactly).
  [[gnu::always_inline]] static inline void bref_accum(double& br, double f) {
    if (br != 0.0) {
      br *= f;
      if (br < 1e-6) br = 0.0;
    }
  }

  template <bool TrackBref = true>
  [[gnu::always_inline]] inline void append_singleton(Affine& ch, double& b_ref, uint32_t inc, uint32_t depth) const {
    if (!inc || depth >= top) return;
    const SplitLayer lay = singleton_layer(m.discounts, inc, depth);
    ch.append(lay.affine);
    if constexpr (TrackBref) b_ref *= lay.b_ref;
  }

  template <bool TrackBref = true>
  [[gnu::always_inline]] inline void append_row_layer(Affine& ch, double& b_ref, const Row& r, uint32_t cy, uint32_t depth) const {
    if (depth >= top || !r.total) return;
    r.append_to(ch, cy, m.discounts.at(depth + 1u, Discounts::rbin(r.total)));
    if constexpr (TrackBref) b_ref *= r.b_ref();
  }

  // Next token at a live leaf extension, or m.V when absent/dead/out of vocab.
  [[gnu::always_inline]] inline uint32_t live_leaf_next(const FastStats& stats, const Cursor& st) const {
    if (!st.in_leaf || st.leaf_pos + 1u >= m.corpus_len || !stats.live_leaf(st.leaf_pos)) return m.V;
    return m.corpus_at(st.leaf_pos + 1u);
  }

  // A repeating rule stores n piece records and n*(n-1)/2 individual layers in the same slots.
  // Keep the scratch linear in document length; an uncached rule follows the same recurrence.
  struct SplitMemo {
    struct Item { uint32_t count; int pair_count; SplitLayer layer; };
    std::vector<uint32_t> offsets;
    std::vector<Item> items;
    uint32_t used = 0;
    Item* get(uint32_t dci, bool first, uint32_t n, uint32_t L) {
      if (dci >= L) return nullptr;
      if (first) {
        if (offsets.size() <= dci) offsets.resize(dci + 1u);
        const uint32_t size = std::max(n, n * (n - 1u) / 2u);
        if (size > L - used) offsets[dci] = UINT32_MAX;
        else {
          offsets[dci] = used;
          used += size;
          if (items.size() < used) items.resize(used);
        }
      }
      return offsets[dci] == UINT32_MAX ? nullptr : items.data() + offsets[dci];
    }
  };

  template <bool Cache> bool del_score_split(
      const FastStats& stats, const Cursor& before, uint32_t pos, const CandidateIndex& splits, uint32_t cid, bool alive, uint32_t source_cs,
      FoldTotals totals, uint32_t prev_w, CurStepCache* cc, Prediction pred, double orig_base, MatchScratch& scratch,
      typename SplitMemo::Item* memo, bool first_hit, const uint32_t* doc, BridgeMemo& bridge) const {
    const CandHot& ch = splits.hot[cid];
    const uint32_t* seq = splits.sequence(cid);
    const uint32_t off_c = splits.offsets[cid];
    const uint32_t w = ch.w, len_b = ch.len_b, rw_cs = ch.rw_cs;
    Cursor st = before;
    if (top <= 1u) st = {};
    else if (st.l >= top) {
      if (cc && cc->complete) st.l = top - 1u;
      else st.trim(m, top);
    }
    const bool distinct = top == UINT32_MAX && cc && prev_w != ch.a0 && prev_w != ch.a1 && ch.a0 != ch.a1;
    const bool eligible = distinct && (len_b == 2u || (len_b == 3u && prev_w != ch.a_last && ch.a0 != ch.a_last && ch.a1 != ch.a_last));
    const bool reuse = cc && cc->complete;
    const uint32_t begin = reuse || eligible ? prepare_split_left(stats, *cc, prev_w, ch.a0, ch.ov_bloom != 0u) : 0u;
    // The shortcut uses a different rounding order; reusing the source path alone must not enable it.
    const bool shortcut = top == UINT32_MAX && eligible && (!Cache || begin == cc->n);
    const double base_scale = shortcut && totals.continuations ? (1.0 - kUnigramEps) / double(totals.continuations) : 0.0;
    auto& preds = scratch.preds;
    auto& chains = scratch.chains;
    auto& suffix = scratch.suffix;
    // Interior layers depend only on the rule and fold. Replay individual layers in descending depth order.
    const bool replay = memo && !first_hit;
    if ((reuse || eligible) && begin < cc->n) {
      const bool pre_fast = shortcut && begin == cc->n;
      for (uint32_t i = begin; i < cc->n; ++i) {
        const auto& pcs = cc->s[i];
        const Edge& pf = cc->left[i];
        if (pf.dst.kind() == StateRef::Node3) m.prefetch_node_range(size_t(pf.dst.a));
        if (!pre_fast && pcs.cw && pf.count && ch.ov_bloom) {
          const uint32_t low = pos_u32(int64_t(pcs.cw) + pf.count - pcs.par_cs);
          if (low < std::min(pcs.cw, pf.count)) splits.prefetch_ov(ch.ov_id, pcs.v, ch.ov_bloom);
        }
      }
    }
    int pair_count[Rule::kMaxFastLength];
    const ExclNode* first_corr = nullptr;
    for (uint32_t j = 0; j < len_b; ++j) {
      const uint32_t piece = seq[j];
      preds[j].b_ref = 1.0;
      chains[j] = top == UINT32_MAX ? Affine{} : raw_after(stats, bridge, before, doc, pos, ch, seq, j, piece, Cache ? &preds[j].b_ref : nullptr);
      uint32_t count;
      if (replay) {
        if (j) pair_count[j] = memo[j].pair_count;
        count = memo[j].count;
      } else {
        if (j) {
          const uint32_t off_j = off_c + j;
          const int32_t pc_full = splits.pair_cnt_full[off_j];
          const StateRef pair = (pc_full < 0 && j == 1u) ? ch.pair01 : splits.pair_dst[off_j];
          const ExclNode* corr = nullptr;
          if (pc_full == -1) pair_count[j] = -1;
          // Node3 pairs differ under LOO only when the pair state has an exclusion node in this document.
          else if (pc_full >= 0 && !stats.find_excl(pair.a)) pair_count[j] = pc_full;
          else pair_count[j] = stats.alive_ref(pair, &corr) ? int(stats.cstar_ref(1, pair, corr)) : -1;
          if (j == 1u) first_corr = corr;
        }
        const uint32_t v = stats.ex->lost_c1 ? stats.ex->get_uni_cs_loo(piece) : 0u;
        count = v ? v - 1u : (!j ? ch.rcs_a0 : j == 1u ? ch.rcs_a1 : m.root_cs[piece]);
        if (alive) {
          if (!count && splits.freq(cid)[0].total == len_b) {
            // For w -> a^n with a absent, the new a->a edge also receives any old w->w edge.
            count = source_cs + uint32_t(!stats.next_ref(stats.live_dst(ch.rw_node), w));
          } else if (!j) {
            const int ov_ex = scaled_ov_or_none(ch.exact_ov_a0, source_cs, rw_cs);
            const uint32_t ov = ov_ex >= 0 ? std::min({count, source_cs, uint32_t(ov_ex)})
                                           : est_cap(count, source_cs, stats.active_vocab());
            count += source_cs - ov;
          } else if (pair_count[j] < 0) ++count;
        }
        if (memo) {
          if (j) memo[j].pair_count = pair_count[j];
          memo[j].count = count;
        }
      }
      preds[j].p = shortcut ? (totals.continuations ? kUnigramEps / double(m.V) + base_scale * double(count) : 1.0 / double(m.V))
                            : m.continuation_base(count, totals.continuations);
    }
    const bool fast_head = shortcut && begin == cc->n;
    if constexpr (Cache) for (uint32_t j = 0; j < len_b; ++j) if (preds[j].b_ref < 1e-6) preds[j].b_ref = 0.0;
    auto append = [&](uint32_t j, const SplitLayer& layer) __attribute__((always_inline)) {
      chains[j].append(layer.affine);
      if constexpr (Cache) bref_accum(preds[j].b_ref, layer.b_ref);
    };
    auto single = [&](uint32_t inc, uint32_t depth, bool want_br) -> SplitLayer {
      if (depth >= top) return {};
      return singleton_layer(m.discounts, inc, depth, Cache && want_br);
    };
    auto correct_row = [&](Row& r, uint32_t depth, const StateRef& node, uint32_t piece, uint32_t count) __attribute__((noinline)) {
      const StateRef& pref_d = splits.prefix_dst[off_c + depth - 1u];
      if (pref_d.kind() == StateRef::Node3 && pref_d.a == node.a && seq[depth] != piece) {
        const uint32_t c_nxt = stats.edge(node, depth, seq[depth]).count;
        int ov_ex = -1;
        if (depth == 1u) ov_ex = scaled_ov_or_none(ch.exact_ov_a0a1, source_cs, rw_cs);
        else if (depth == 2u) ov_ex = scaled_ov_or_none(splits.prefix_ov[off_c + 2u], source_cs, rw_cs);
        const uint32_t ov_nxt = ov_ex >= 0 ? std::min({c_nxt, source_cs, uint32_t(ov_ex)})
                                           : est_cap(c_nxt, source_cs, stats.active_vocab());
        if (const uint32_t inc_nxt = source_cs > ov_nxt ? source_cs - ov_nxt : 0u) r.merge_replace(c_nxt, 0u, c_nxt + inc_nxt);
      }
      const StateRef& suf_d = splits.suffix_dst[off_c + depth - 1u];
      if (suf_d.kind() == StateRef::Node3 && suf_d.a == node.a) {
        const StateRef rw_ref = ref_of(splits.root[cid]);
        if (uint32_t wdeg_eff = stats.node_cont(rw_ref, 1u).degree) {
          BridgeDelta bd = splits.first[off_c + depth - 1u].counts;
          if (stats.next_ref(rw_ref, piece).valid()) { --wdeg_eff; if (count) bd.add(count, -1); }
          if (wdeg_eff) {
            int64_t ms[3] = {std::min<int64_t>(bd.m1, r.b[0]), std::min<int64_t>(bd.m2, r.b[1]), std::min<int64_t>(bd.m3, r.b[2])};
            if (ms[0] + ms[1] + ms[2] > int64_t(wdeg_eff)) {
              int64_t rem = int64_t(wdeg_eff);
              for (int b = 2; b >= 0; --b) { ms[b] = std::min(ms[b], rem); rem -= ms[b]; }
            }
            const int64_t nb0 = int64_t(r.b[0]) + int64_t(wdeg_eff) - 2 * ms[0] - ms[1] - ms[2], nb1 = int64_t(r.b[1]) + ms[0] - ms[1], nb2 = int64_t(r.b[2]) + ms[1];
            if (nb0 >= 0 && nb1 >= 0 && nb2 >= 0 && (nb0 + nb1 + nb2) > 0) r = {r.total + wdeg_eff, {uint32_t(nb0), uint32_t(nb1), uint32_t(nb2)}};
          }
        }
      }
    };
    auto merged_layer = [&](uint32_t j, StateRef node, uint32_t depth, Row r, uint32_t count,
                            uint32_t incoming, uint32_t overlap, bool want_br) __attribute__((always_inline)) -> SplitLayer {
      if (depth >= top) return {};
      const uint32_t merged = uint32_t(int64_t(count) + int64_t(incoming) - int64_t(overlap));
      r.merge_replace(count, j ? 0u : incoming, merged);
      const uint32_t tail = j ? seq[j - 1u] : prev_w;
      if (alive && depth < len_b && node.kind() == StateRef::Node3 && node.a &&
          (tail == ch.a_last || (tail == seq[depth - 1u] && seq[depth] != seq[j])) && m.context_len(size_t(node.a)) == depth)
        correct_row(r, depth, node, seq[j], count);
      if (r.total < merged) r.total = merged;
      if (!r.total) return {};
      const double inv = fast_inv_count(r.total);
      const auto& d = m.discounts.at(depth + 1u, Discounts::rbin(r.total));
      return {eval_cont_layer(d, merged, r.b[0], r.b[1], r.b[2], inv),
              (Cache && want_br) ? gated::base_bfac(r.b[0], r.b[1], r.b[2], inv) : 1.0};
    };
    auto row_layer = [&](uint32_t j, StateRef node, uint32_t depth, uint32_t incoming, uint64_t population,
                         int known, int exact_ov, const ExclNode* root_corr,
                         StateRef* out_clamped, StateRef* out_dst, const Edge* pre_edge, bool pre_clamped, bool want_br) -> SplitLayer {
      if (!node) return single(incoming, depth, want_br);
      const uint32_t piece = seq[j];
      if (known < 0 && node.kind() == StateRef::Node3 && !pre_clamped) node.a = m.clamp_len_flat(node.a, depth);
      if (out_clamped) *out_clamped = node;
      const Row r = depth == 1u && node.kind() == StateRef::Node3 ? stats.node_cont_n3(node.a, depth, root_corr).row : stats.node_cont(node, depth).row;
      uint32_t count = uint32_t(known);
      if (known < 0) {
        const Edge e = pre_edge ? *pre_edge : stats.edge(node, depth, piece, true);
        if (out_dst) *out_dst = e.dst;
        count = e.count;
      }
      const uint32_t overlap = depth < j
          ? uint32_t(incoming && (depth + 1u == j ? stats.alive_ref(splits.prefix_dst[off_c + j]) : suffix[depth + 2u].valid()))
          : (exact_ov >= 0 ? std::min({count, incoming, uint32_t(exact_ov)}) : est_cap(count, incoming, population));
      return merged_layer(j, node, depth, r, count, incoming, overlap, want_br);
    };
    auto interval = [&](uint32_t j, uint32_t deg, bool hit, uint32_t lo, uint32_t hi) {
      if (j >= top || lo >= top - j) return;
      hi = std::min(hi, top - j - 1u);
      if (Cache && preds[j].b_ref == 0.0) append_unif_t<false>(chains[j], preds[j].b_ref, deg, hit, lo + j, hi + j);
      else {
        append_unif_t<Cache>(chains[j], preds[j].b_ref, deg, hit, lo + j, hi + j);
        if constexpr (Cache) if (preds[j].b_ref < 1e-6) preds[j].b_ref = 0.0;
      }
    };
    uint32_t k = st.l;
    if (st.in_leaf && k > st.l2) {
      const size_t start = st.leaf_pos + 1;
      if (stats.live_leaf(st.leaf_pos) && start < m.corpus_len) {
        const bool source = m.corpus_at(start) == w;
        bool prefix = !shortcut || !Cache;
        for (uint32_t j = 0; j < len_b && (source || prefix); ++j) {
          const uint32_t next = prefix && start + j < m.corpus_len ? m.corpus_at(start + j) : m.V;
          prefix = next == seq[j];
          if (source || next < m.V) interval(j, 1u + uint32_t(j && source && next < m.V && !prefix), source || prefix, st.l2 + 1u, k);
        }
      }
      k = st.l2;
    }
    auto extend = [&](const StateRef& node, const CurStep& cs, const Edge& first, StateRef source = {}, bool ca_matches_full = false) {
      const uint32_t hi = cs.k - uint32_t(cs.longest);
      if (!fast_head) {
        if (cs.longest) {
          const uint32_t count = first.count;
          uint32_t observed = 0;
          const uint32_t lower = pos_u32(int64_t(cs.cw) + count - cs.par_cs);
          // When lower reaches min(cw, count), observed cannot change ov.
          if (cs.cw && count && ch.ov_bloom && lower < std::min(cs.cw, count)) {
            bool cw_matches_full = false;
            if (cs.target_vi != UINT32_MAX) {
              const auto& tnd = stats.ex->nodes[cs.target_vi];
              cw_matches_full = tnd.len != cs.k + 1u || (!tnd.dead && !tnd.d_cstar);
              source = StateRef::make_node3(stats.ex->node_keys[cs.target_vi]);
            }
            observed = exact_ov_at(splits, ch, cs.v, cs.k, cs.floor, cs.cw, count, source, first.dst, prev_w, ch.a0,
                                   cw_matches_full, ca_matches_full);
          }
          const uint32_t ov = std::min({cs.cw, count, std::max(lower, observed)});
          append(0u, merged_layer(0u, node, cs.k, cs.row, count, cs.cw, ov, preds[0u].b_ref != 0.0));
        }
        if (hi > cs.floor) interval(0u, cs.deg - uint32_t(cs.deg > 1 && cs.hit_w && first.dst), cs.hit_w || first.dst, cs.floor + 1u, hi);
      }
      StateRef dst = first.dst;
      for (uint32_t j = 1u; j < len_b && (dst || cs.hit_w); ++j) {
        if (j >= top || cs.floor >= top - 1u - j) break;
        const bool pair_alive = pair_count[j] >= 0;
        const bool want_br = Cache && preds[j].b_ref != 0.0;
        StateRef rl_clamped{}, rl_dst{};
        bool rl_ran = false;
        if (cs.longest && cs.k < top - j) {
          if (dst) {
            rl_ran = pair_alive;
            append(j, row_layer(j, dst, cs.k + j, cs.cw, cs.par_cs, pair_alive ? -1 : 0, -1, nullptr,
                                &rl_clamped, rl_ran ? &rl_dst : nullptr, nullptr, false, want_br));
          } else if (cs.cw) append(j, single(cs.cw, cs.k + j, want_br));
        }
        if (hi > cs.floor) {
          if (!dst) interval(j, 1u, true, cs.floor + 1u, hi);
          else {
            double* const brp = (Cache && preds[j].b_ref != 0.0) ? &preds[j].b_ref : nullptr;
            walk_j_interval(stats, chains[j], dst, hi, cs.floor, j, seq[j], pair_alive, cs.hit_w,
                            brp, rl_ran ? &rl_clamped : nullptr, rl_ran ? &rl_dst : nullptr);
            if constexpr (Cache) if (brp && preds[j].b_ref < 1e-6) preds[j].b_ref = 0.0;
          }
        }
        if (j + 1u < len_b && dst)
          // Reuse row_layer's edge destination when clamping left the node unchanged (identical transition).
          dst = pair_alive ? ((rl_ran && (dst.kind() != StateRef::Node3 || rl_clamped.a == dst.a)) ? rl_dst : stats.next_ref(dst, seq[j])) : StateRef{};
      }
    };
    if (shortcut || reuse) {
      const uint32_t left_eq_mask = cc->left_eq_mask;
      for (uint32_t i = 0; i < cc->n; ++i) {
        const auto& cs = cc->s[i];
        if (fast_head && !cs.hit_w) continue;
        extend(StateRef::make_node3(cs.v), cs, i < begin ? Edge{} : cc->left[i], {},
               i >= begin && ((left_eq_mask >> i) & 1u));
      }
    } else {
      IdxT cur = st.v3;
      this->template for_node_levels<true>(cur, k, 1u, [&](const NodeLevel& lv) {
        const StateRef node = StateRef::make_node3(lv.v);
        const auto source = stats.edge(node, lv.depth, w, lv.longest);
        const ExclNode* first_nd = nullptr;
        const auto first = stats.edge(node, lv.depth, ch.a0, lv.longest, lv.longest ? &first_nd : nullptr);
        const uint32_t par = source.count && first.dst ? uint32_t(stats.cstar(LinkT(lv.depth - 1u), lv.v)) : 0u;
        const auto ci = stats.node_cont(node, lv.depth);
        extend(node, {lv.v, lv.depth, lv.floor, ci.degree, source.count, par, ci.row, UINT32_MAX, source.dst.valid(), lv.longest}, first, source.dst,
               lv.longest && matches_full_cstar(first.dst, first_nd, lv.depth));
        return true;
      });
    }
    if (!pos) {
      const uint32_t mult = splits.freq(cid)[0].total;
      const double added = double(alive ? stats.occ_root(ch.rw_node) : 0ULL);
      const double base = double(stats.occ_root(ch.r_a0));
      preds[0] = {m.empirical_base(base + mult * added, double(totals.tokens) + double(len_b - 1u) * added), 1.0, 1.0};
    } else if (fast_head) preds[0] = {(pred.p - pred.backoff * orig_base) + pred.backoff * preds[0].p, pred.backoff, pred.b_ref};
    else preds[0] = {chains[0].apply(preds[0].p), chains[0].keep, preds[0].b_ref};
    const uint64_t av = stats.active_vocab();
    uint32_t ix = 0;
    for (uint32_t j = 1u; j < len_b; ++j) {
      // The deepest continuation needs one extra predecessor for suffix[d+2].
      if (top > 1u && j > top && !replay) suffix[top + 1u] = stats.next_ref(suffix[top], seq[j]);
      for (uint32_t m_dep = top > 1u ? std::min(j, top - 1u) : 0u; m_dep; --m_dep) {
        if (replay) { append(j, memo[ix++].layer); continue; }
        // Memo-stored layers replay at other contexts, so they must carry exact backoff factors.
        const bool want_br = Cache && (memo != nullptr || preds[j].b_ref != 0.0);
        SplitLayer layer;
        const uint32_t incoming = (m_dep == j) ? source_cs : uint32_t(alive);
        if (m_dep == 1u) {
          const ExclNode* root_corr = nullptr;
          const StateRef root = stats.live_dst(j == 1u ? ch.r_a0 : m.root_trans[seq[j - 1u]], &root_corr);
          if (j == 1u && try_get_int1_fast(ch, source_cs, first_corr, root_corr, layer.affine)) {
            if constexpr (Cache) layer.b_ref = splits.em_int1_bref[cid];
          } else {
            const int ex_ov = j == 1u ? scaled_ov_or_none(ch.exact_ov_a0a1, source_cs, rw_cs) : -1;
            layer = row_layer(j, root, 1u, incoming, av, std::max(pair_count[j], 0), ex_ov, root_corr,
                              nullptr, nullptr, nullptr, false, want_br);
          }
          if (j > 1u && j + 1u < len_b) suffix[2] = stats.live_ref(splits.pair_dst[off_c + j]);
        } else {
          const int ex_ov = (m_dep == 2u && j == 2u) ? scaled_ov_or_none(splits.prefix_ov[off_c + 2u], source_cs, rw_cs) : -1;
          StateRef node = (m_dep == j) ? splits.prefix_dst[off_c + j - 1u] : suffix[m_dep];
          Edge pre_edge{};
          const Edge* pre_ptr = nullptr;
          bool pre_clamped = false;
          if (m_dep == j) {
            pre_clamped = (node.kind() == StateRef::Node3);
            if (pre_clamped) node.a = m.clamp_len_flat(node.a, m_dep);
            node = stats.live_ref(node);
          } else {
            const ExclNode* nd = nullptr;
            const StateRef nxt = node ? stats.next_ref(node, seq[j], &nd) : StateRef{};
            suffix[m_dep + 1u] = nxt;
            // Reuse the transition just computed (identical edge) whenever clamping leaves the node unchanged.
            if (node && (node.kind() != StateRef::Node3 || m.clamp_len_flat(node.a, m_dep) == node.a)) {
              pre_edge = {nxt, nxt ? uint32_t(stats.cstar_ref(LinkT(m_dep), nxt, nd)) : 0u};
              pre_ptr = &pre_edge;
              pre_clamped = true;
            }
          }
          layer = row_layer(j, node, m_dep, incoming, av, -1, ex_ov, nullptr, nullptr, nullptr, pre_ptr, pre_clamped, want_br);
        }
        append(j, layer);
        if (memo) memo[ix++].layer = layer;
      }
      preds[j] = {chains[j].apply(preds[j].p), chains[j].keep, preds[j].b_ref};
    }
    return shortcut;
  }

  [[gnu::always_inline]] static inline double prob_prod_bits(const Prediction* p, uint32_t n) {
    double cost = 0.0, prod = 1.0;
    for (uint32_t j = 0u; j < n; ++j) {
      const double pj = p[j].p;
      if (pj > 1e-100 && pj < 1.0) {
        prod *= pj;
        if (prod < 1e-150) { cost += fast_token_bits(prod); prod = 1.0; }
      } else cost += fast_token_bits(pj);
    }
    return prod < 1.0 ? cost + fast_token_bits(prod) : cost;
  }

  struct RgItem {
    uint32_t cid, w, rw_vi, rlast_vi, dci;
    uint8_t sh, alive, t;
  };

  template <bool Cache> Affine del_score_restored(
      const FastStats& stats, const Cursor& before, StateRef* bcs, uint32_t z, const CandHot& ch,
      const RgItem& ev, BridgeMemo& memo, bool& any_g_alive, double* out_bref) const {
    const uint32_t shift = ev.sh, t = ev.t;
    const uint32_t last = shift < top ? top - 1u - shift : 0u;
    Cursor st = before;
    if (st.l > last) st.trim(m, std::max(last, t + 1u) + 1u);
    Affine chain;
    double b_ref_tot = 1.0;
    uint32_t k = st.l;
    IdxT cur = st.v3;
    bool need_source = ev.alive && k > t;
    uint32_t deg = 0;
    bool hit = false;
    if (st.in_leaf && k > std::max(st.l2, t)) {
      const uint32_t fl = std::max(st.l2, t), next = live_leaf_next(stats, st);
      const bool live = next < m.V;
      if (live && fl < last) append_unif_t<Cache>(chain, b_ref_tot, 1u, next == z, fl + 1u + shift, std::min(k, last) + shift);
      if (need_source && fl == t) {
        deg = uint32_t(live);
        hit = live && next == z && stats.live_leaf(st.leaf_pos + 1);
        need_source = false;
      }
      k = fl;
    }
    this->template for_node_levels<true>(cur, k, t + 1u, [&](const NodeLevel& lv) {
      const uint32_t fl = std::max(lv.floor, t), hi = std::min(lv.hi(), last);
      const StateRef r = StateRef::make_node3(lv.v);
      const bool want_cnt = lv.longest && lv.depth <= last;
      const auto ed = stats.edge(r, lv.depth, z, want_cnt);
      const auto ci = stats.node_cont(r, lv.depth);
      if (want_cnt) append_row_layer<Cache>(chain, b_ref_tot, ci.row, ed.count, lv.depth + shift);
      if (hi > fl) append_unif_t<Cache>(chain, b_ref_tot, ci.degree, ed.dst.valid(), fl + 1u + shift, hi + shift);
      if (need_source && fl == t) { deg = ci.degree; hit = ed.dst.valid(); need_source = false; }
      return true;
    });
    const StateRef wc_ref = !deg ? StateRef{} : t ? cursor_ref(st, t + 1u) : ref_of(ch.rw_node);
    for (uint32_t s = std::min(shift, top - 1u - t); s; --s) {
      double bl_br = 1.0;
      StateRef next;
      const Affine bl = del_bridge_ref(stats, bcs[s - 1u],
          {wc_ref, t + s, z, deg, hit, memo, t ? nullptr : &ch, ev.rw_vi, ev.rlast_vi, Cache ? &bl_br : nullptr}, next, true);
      bcs[s - 1u] = next;
      any_g_alive |= next.valid();
      if constexpr (Cache) b_ref_tot *= bl_br;
      chain.append(bl.direct, bl.keep);
    }
    if constexpr (Cache) *out_bref = b_ref_tot;
    return chain;
  }

  struct RgWins {
    std::vector<RgItem> cur;
    std::vector<StateRef> refs;
    bool need_up2 = false;
    void clear() { cur.clear(); refs.clear(); need_up2 = false; }
  };

  [[gnu::always_inline]] inline void append_wdeg(Affine& ch, uint32_t ord, uint32_t wdeg, bool wz) const {
    const double d0 = m.discounts.at(ord, Discounts::rbin(wdeg))[0];
    ch.append(wz ? (1.0 - d0) * fast_inv_count(wdeg) : 0.0, d0);
  }

  [[gnu::always_inline]] inline StateRef live_ref_vi(
      const FastStats& stats, const ExclTable& ex, const StateRef& dst, uint32_t* out_vi) const {
    if (!dst || dst.kind() != StateRef::Node3) return dst ? stats.live_ref(dst) : StateRef{};
    const uint32_t dvi = ex.find_vi(dst.a);
    if (out_vi) *out_vi = dvi;
    return (dvi == UINT32_MAX || !ex.nodes[dvi].dead) ? dst : StateRef{};
  }

  inline void try_t0_merge(const CandidateIndex& splits, const FastStats& stats, Affine& ch, uint32_t cid, const Up1Slot& up1, const Affine& up2_1,
                           const Row& f1_row, uint32_t f1_c, uint32_t sh, bool has_nxt, uint32_t w,
                           double* out_bref = nullptr) const {
    const StateRef fb = splits.suffixes(cid)[sh];
    if (fb.kind() != StateRef::Node3 || !fb.a) return;
    const ExclNode* nd_b = nullptr;
    if (!stats.alive(fb.a, &nd_b)) return;
    const uint32_t dep = sh + 1u;
    const auto ci_b = stats.node_cont_n3(fb.a, dep, nd_b);
    if (!ci_b.row.total) return;
    ch = (sh == 1u) ? up1.upper : up2_1;
    const uint32_t c_bz = has_nxt ? stats.edge(fb, dep, w, true).count : 0u;
    Row rm = ci_b.row;
    rm.total += f1_row.total;
    const auto& t0m = splits.t0_merge[cid];
    for (int b = 0; b < 3; ++b) rm.b[b] = uint32_t(std::max<int64_t>(0, int64_t(rm.b[b]) + int64_t(f1_row.b[b]) + int64_t(t0m.db[b])));
    Affine lay = rm.layer(c_bz + f1_c, m.discounts.at(dep + 1u, Discounts::rbin(rm.total)));
    if (out_bref) *out_bref = (sh == 1u ? up1.b_ref : up1.b_ref2) * rm.b_ref();
    ch.append(lay.direct, lay.keep);
  }

  [[gnu::always_inline]] inline void push_right_win(
      const CandidateIndex& splits, const FastStats& stats, const ExclTable& ex,
      uint32_t cid, uint32_t w, uint32_t rw_vi, bool alive, uint32_t sh, uint32_t dci,
      uint32_t l_after, bool has_next, bool extra_need, RgWins& rw) const {
    if (!has_next) return;
    const uint32_t offset = uint32_t(rw.refs.size());
    uint32_t rlast_vi = UINT32_MAX;
    const auto& ch = splits.hot[cid];
    __builtin_prefetch(splits.first.data() + ch.first_slot, 0, 1);
    const StateRef last = live_ref_vi(stats, ex, ref_of(ch.r_last), &rlast_vi);
    bool any_c = last.valid();
    rw.refs.push_back(last);
    for (uint32_t j = 1; j < sh; ++j) {
      const StateRef sr = stats.live_ref(splits.suffix_dst[ch.first_slot + j]);
      any_c |= sr.valid();
      rw.refs.push_back(sr);
    }
    if (l_after || any_c || extra_need) {
      rw.need_up2 |= sh == 2u;
      rw.cur.push_back({cid, w, rw_vi, rlast_vi, dci, uint8_t(sh), uint8_t(alive), 0u});
    } else rw.refs.resize(offset);
  }

  template <bool Cache, uint32_t H, typename DocSurvFn, typename EmitFn>
  [[gnu::always_inline]] inline void eval_right_wins(
      const CandidateIndex& splits, const FastStats& stats, BridgeMemo& memo,
      RgWins& rw, const StepOutT<H>& so, const Cursor& ct_before, uint32_t w, uint32_t l_after, bool has_next,
      DocSurvFn&& doc_surv_fn, EmitFn&& emit) const {
    size_t kept = 0;
    // Stable compaction keeps the oldest window first and the write cursor at or behind the read cursor.
    uint32_t read = 0, offset = 0;
    rw.need_up2 = false;
    for (auto& ev : rw.cur) {
      const uint32_t t = ev.t, sh = ev.sh;
      StateRef* cs = rw.refs.data() + read;
      read += sh;
      if (ev.w == w) continue;
      StateRef* out = rw.refs.data() + offset;
      const CandHot& ch_ev = splits.hot[ev.cid];
      // Capture the literal suffix before the window advances or compacts in place.
      StateRef boundary;
      const StateRef* cut = nullptr;
      if (top - t <= sh) { boundary = cs[top - t - 1u]; cut = &boundary; }
      const auto up = so.upper_at(t);
      const uint32_t wdeg = ev.alive ? up.wdeg : 0u;
      const bool wz = ev.alive && up.wz;
      auto make_ba = [&](uint32_t m_dep, double* ob) __attribute__((always_inline)) -> BridgeArgs {
        const StateRef wc_ref = wdeg
            ? (!t ? ref_of(ch_ev.rw_node) : (so.anc_v[t + 1u] ? StateRef::make_node3(so.anc_v[t + 1u]) : cursor_ref(ct_before, t + 1u)))
            : StateRef{};
        return {wc_ref, m_dep, w, wdeg, wz, memo, t ? nullptr : &ch_ev, ev.rw_vi, ev.rlast_vi, ob};
      };
      Affine ch_g{};
      double ch_g_bref = 1.0;
      bool any_g_alive = false;
      const bool more = (t + 1u < H) && (t + 1u < top) && has_next;
      if (t + 1u == top) {
        emit(ev, ch_g, ch_g_bref, t, cut);
        continue;
      }
      if (sh <= 2u) {
        ch_g = sh == 1u ? up.upper : so.upper2_at(t);
        if constexpr (Cache) ch_g_bref = sh == 1u ? up.b_ref : up.b_ref2;
        if (sh == 1u && !cs[0]) {
          out[0] = {};
          if (wdeg) {
            append_wdeg(ch_g, t + 2u, wdeg, wz);
            if constexpr (Cache) ch_g_bref *= 0.5;
          }
        } else {
          StateRef next;
          double br1 = 1.0, br2 = 1.0;
          const Affine bl1 = del_bridge_ref(stats, cs[0], make_ba(t + 1u, Cache ? &br1 : nullptr), next);
          out[0] = next;
          Affine bl2{};
          if (sh == 2u && t + 2u >= top) out[1] = {};
          else if (sh == 2u) {
            if (cs[1]) {
              auto ba2 = make_ba(t + 2u, Cache ? &br2 : nullptr);
              ba2.force_edge_zero = !out[0];
              bl2 = del_bridge_ref(stats, cs[1], ba2, next);
              out[1] = next;
            } else {
              out[1] = {};
              if (wdeg) { append_wdeg(bl2, t + 3u, wdeg, wz); br2 = 0.5; }
            }
          }
          const bool has_nxt = out[sh - 1u].valid();
          any_g_alive = out[0].valid() || has_nxt;
          if (__builtin_expect(!t && sh + 1u < top && (ch_ev.flags & CandHot::kT0MergeValid) != 0 && so.f1_row.total != 0u, 0))
            try_t0_merge(splits, stats, ch_g, ev.cid, so.upper_at(1), so.upper2_at(1), so.f1_row, so.f1_c, sh, has_nxt, w, Cache ? &ch_g_bref : nullptr);
          if (sh == 2u && t + 2u < top) ch_g.append(bl2.direct, bl2.keep);
          ch_g.append(bl1.direct, bl1.keep);
          if constexpr (Cache) ch_g_bref *= br2 * br1;
        }
      } else {
        ch_g = del_score_restored<Cache>(stats, ct_before, cs, w, ch_ev, ev, memo, any_g_alive, Cache ? &ch_g_bref : nullptr);
      }
      const bool changed_predecessor = emit(ev, ch_g, ch_g_bref, t, cut);
      if (more && (l_after > t + 1u || any_g_alive || changed_predecessor || doc_surv_fn(ch_ev, t))) {
        if (sh > 2u && out != cs) std::memmove(out, cs, sh * sizeof(StateRef));
        ++ev.t;
        rw.need_up2 |= sh == 2u;
        rw.cur[kept++] = ev;
        offset += sh;
      }
    }
    rw.cur.resize(kept);
    rw.refs.resize(offset);
  }

  [[gnu::always_inline]] inline uint32_t cstar_ref_loo(const FastStats& stats, LinkT k, const StateRef& r) const {
    if (!r) return 0u;
    const ExclNode* nd = nullptr;
    if (!stats.alive_ref(r, &nd)) return 0u;
    return uint32_t(stats.cstar_ref(k, r, nd));
  }

  [[gnu::always_inline]] inline uint64_t occ_ref_loo(const FastStats& stats, const StateRef& r) const {
    if (!r) return 0ULL;
    if (r.kind() == StateRef::Node3) return stats.occ_root(r.a);
    if (r.kind() == StateRef::Pair2) {
      return uint64_t(stats.live_leaf(size_t(r.a))) + uint64_t(stats.live_leaf(size_t(r.b)));
    }
    return uint64_t(stats.live_leaf(size_t(r.a)));
  }

  [[gnu::always_inline]] inline uint64_t next_occ_loo(const FastStats& stats, const StateRef& r, uint32_t w) const {
    return occ_ref_loo(stats, stats.next_ref(r, w));
  }

  [[gnu::always_inline]] inline StateRef walk_root_loo(const FastStats& stats, uint32_t first, const uint32_t* seq, uint32_t n) const {
    return walk_vocab_ref(stats, stats.live_dst(m.root_trans[first]), seq, n);
  }

  [[gnu::always_inline]] inline uint32_t ov_cap(const FastStats& stats, uint32_t a, uint32_t b, const StateRef& parent, uint32_t dep) const {
    return a && b ? est_cap(a, b, std::max(1u, cstar_ref_loo(stats, LinkT(dep - 1u), parent))) : 0u;
  }

  struct GenFold { uint64_t hits, continuations; uint32_t source_cs = 0, transfer = 0; };

  inline GenFold gen_fold(const FastStats& stats, const GenRuleMeta& gm, FoldTotals totals) const {
    uint64_t hits = occ_ref_loo(stats, gm.S_src);
    if (hits && gm.can_ov) hits = scaled_hits(hits, gm.ov_ratio);
    if (!hits) return {0, totals.continuations};
    uint32_t cs = cstar_ref_loo(stats, LinkT(gm.p - 1u), gm.S_src);
    if (gm.can_ov && cs > hits) cs = uint32_t(hits);
    if (!gm.expansion) return {hits, uint64_t(std::max<int64_t>(1, int64_t(totals.continuations) + gm.dT_est)), cs};
    const auto& exp = *gm.expansion;
    const uint32_t a = gm.src[0], f = gm.dst[0], l = gm.dst[gm.q - 1u];
    const uint32_t ca = stats.root_continuations(a);
    const uint32_t left = exp.left ? exp.left->folded(stats, a, f) : 0u;
    int64_t right = exp.common_right;
    if (right) {
      const auto& rl = gm.dst_suf[0];
      if (gm.S_src.kind() == StateRef::Node3 && rl.kind() == StateRef::Node3) {
        const auto* na = stats.find_excl(gm.S_src.a);
        const auto* nl = stats.find_excl(rl.a);
        right = nl && nl->dead ? 0 : this->fold_bridge_loo(stats, gm.S_src.a, rl.a, 0u, {right, 0, 0}, na, nl).m1;
      } else right = this->bridge_intersection(stats, gm.S_src, rl, 0u).m1;
    }
    // Merging columns A and F first folds AA, AF, LA and LF onto a single boundary.
    if (a != f && a != l) {
      for (uint32_t y : {a, f}) right -= gm.edge(stats, a, y) && gm.edge(stats, l, y);
      right += gm.row_overlap(stats, f);
    }
    uint64_t total = totals.continuations - left - right;
    for (auto [v, u] : exp.internal) total += gm.internal_birth(stats, u, v);
    return {hits, total, cs, ca - left};
  }

  Cursor gen_cont_cursor(Cursor st, const GenRuleMeta& gm, bool shift) const {
    if (top == 1u) return {};
    const uint32_t extra = shift && gm.p > gm.q ? gm.p - gm.q : 0u;
    if (top <= st.l && st.l - top >= extra) st.trim(m, top + extra);
    return st;
  }

  void prepare_gen_edits(LooCtx& ctx) const {
    auto& gen = ctx.gen;
    if (!gen.n_gen || top == UINT32_MAX) return;
    gen.edits.resize(gen.n_gen);
    using Hit = typename Base::GenEdits::Hit;
    const int nt = worker_count(ctx.nd, ctx.nt);
    std::vector<std::vector<std::pair<uint32_t, Hit>>> chunks(nt);
    parallel_for(ctx.nd, nt, [&](size_t lo, size_t hi, int tid) {
      auto& out = chunks[tid];
      std::vector<uint32_t> buf;
      FlatMap<uint32_t, 512> ends;
      for (size_t d = lo; d < hi; ++d) {
        const size_t beg = m.doc_starts[d] + 1, end = m.doc_starts[d + 1];
        const uint32_t n = uint32_t(end - beg);
        const uint32_t* doc = m.doc_view(beg, end, buf);
        ends.clear();
        for (uint32_t i = 0; i < n; ++i) {
          gen.for_matches(doc, i, n, [&](uint32_t leader, const GenRuleMeta& gm) {
            if (gm.can_ov) {
              auto& stop = ends.upsert(leader);
              if (i < stop) return;
              stop = i + gm.p;
            }
            out.push_back({leader, {uint32_t(d), i}});
          });
        }
      }
    });
    for (auto& chunk : chunks) {
      for (const auto& [g, h] : chunk) gen.edits[g].hits.push_back(h);
      this->free_vec(chunk);
    }
    parallel_for(size_t(gen.n_gen), worker_count(gen.n_gen, ctx.nt), [&](size_t lo, size_t hi, int) {
      for (size_t g = lo; g < hi; ++g) {
        auto& gm = gen.meta[g];
        auto& ed = gen.edits[g];
        const auto& selected = gen.edits[gm.leader].hits;
        const auto max_len = ctx.rules[gm.cid]->max_length(m.max_doc_len, gm.hits);
        if (top >= max_len && !gm.full_local) continue;
        ed.build(m, gm, selected, top, ctx.use_cache);
        if (gm.full_local) ed.build_base_votes();
      }
    });
  }

  struct GenLocal {
    std::vector<typename Base::GenEdits::Change> changes;
    std::vector<std::pair<uint32_t, int>> base;
    uint32_t hit = 0, excluded = kNone32, start = 0;
  };

  using GenEdits = typename Base::GenEdits;
  using GenEvent = typename GenEdits::Event;
  using GenRange = std::pair<typename std::vector<GenEvent>::const_iterator, typename std::vector<GenEvent>::const_iterator>;

  // Aggregate signed (predecessor, history, follower) changes before deciding
  // which predecessors cease to vote or start voting in this training fold.
  template <class Fn> void gen_votes(const FastStats& stats, const GenEdits& ed, GenLocal& loc,
                                    GenRange range, const uint32_t* h, uint32_t d, Fn&& apply) const {
    auto& changes = loc.changes;
    if (!d) ed.base_votes(loc.excluded, changes);
    else {
      changes.clear();
      for (auto it = range.first; it != range.second; ++it) if (it->doc != loc.excluded) {
        const auto p = it->pos();
        changes.push_back({ed.words[p], ed.words[p - d - 1u], it->sign()});
      }
      std::sort(changes.begin(), changes.end());
    }
    const size_t n = changes.size();
    for (size_t i = 0; i < n;) {
      const uint32_t w = changes[i].word;
      int dc = 0;
      do {
        const uint32_t x = changes[i].prev;
        int delta = 0;
        do delta += changes[i++].sign; while (i < n && changes[i].word == w && changes[i].prev == x);
        if (!delta) continue;
        int64_t old = 0;
        if (w < m.V) {
          if (x == kNone32) {
            // ExclTable only indexes histories inside a document. A separator
            // prefix can lose one occurrence, exactly at the excluded start.
            const auto& ex = *stats.ex;
            const auto sep = d && std::any_of(h, h + d, [&](uint32_t u) { return u >= m.V; })
                           ? StateRef{} : this->walk_full(this->root_ref_of(m.V), h, d);
            old = this->occ_ref(this->walk_full(sep, &w, 1u));
            if (old && d < ex.excl_len && m.corpus_at(ex.e_beg + d) == w && (!d || m.slice_equals(ex.e_beg, h, d))) --old;
          } else if (x < m.V) {
            old = int64_t(next_occ_loo(stats, walk_root_loo(stats, x, h, d), w));
          }
        }
        dc += int(old + delta > 0) - int(old > 0);
      } while (i < n && changes[i].word == w);
      if (dc) apply(w, dc);
    }
  }

  void gen_local_begin(const FastStats& stats, const GenIndex& gen, const GenRuleMeta& gm, uint32_t gid,
                       uint32_t doc, FoldTotals totals, GenLocal& loc, GenFold& fold) const {
    const auto& selected = gen.edits[gm.leader].hits;
    const auto [first, last] = std::equal_range(selected.begin(), selected.end(), doc, [](auto a, auto b) {
      auto dv = [](auto x) { if constexpr (std::is_same_v<std::decay_t<decltype(x)>, uint32_t>) return x; else return x.doc; };
      return dv(a) < dv(b);
    });
    loc.hit = uint32_t(first - selected.begin());
    loc.excluded = doc;
    const uint32_t hits = gm.hits - uint32_t(last - first);
    if (!gm.full_local) {
      fold = gen_fold(stats, gm, totals);
      fold.hits = hits;
      return;
    }
    fold = {hits, totals.continuations};
    const auto& ed = gen.edits[gid];
    if (hits) gen_votes(stats, ed, loc, {ed.events.begin(), ed.events.end()}, nullptr, 0u, [&](uint32_t w, int dc) {
      loc.base.emplace_back(w, dc);
      fold.continuations += dc;
    });
  }

  // The same signed records give raw multiplicities at the finite cutoff.
  // Look up the *edited* suffix, which may span multiple previous contractions.
  Prediction gen_local_score(const FastStats& stats, const GenRuleMeta& gm, const GenFold& fold,
                             const GenEdits& ed, GenLocal& loc, uint32_t j, Prediction lower = {}) const {
    const uint32_t* p = ed.words.data() + loc.start + j;
    const uint32_t y = *p;
    if (p[-1] == kNone32) {
      const int64_t total = int64_t(stats.totals().tokens) + gm.shift() * int64_t(fold.hits);
      const int64_t count = (y < m.V ? int64_t(stats.occ_root(m.root_trans[y])) : 0)
                          + int64_t(gm.dst_freq[j].net) * int64_t(fold.hits);
      return {empirical_base_v(count, total, gm.V_eff), 1.0, 1.0};
    }
    if (gm.full_local) {
      int64_t count = y < m.V ? stats.root_continuations(y) : 0u;
      const auto it = std::lower_bound(loc.base.begin(), loc.base.end(), y, [](auto a, uint32_t w) { return a.first < w; });
      if (it != loc.base.end() && it->first == y) count += it->second;
      lower = {continuation_base_v(count, fold.continuations, gm.V_eff), 1.0, 1.0};
    }
    auto lo = ed.events.begin(), hi = ed.events.end();
    for (uint32_t d = 1; d <= top; ++d) {
      const uint32_t* h = p - d;
      if (*h == kNone32) break;
      auto cmp = [&](auto a, auto b) {
        auto key = [&](GenEvent e) { return ed.words[e.pos() - d]; };
        if constexpr (std::is_same_v<std::decay_t<decltype(a)>, GenEvent>) return key(a) < b;
        else return a < key(b);
      };
      std::tie(lo, hi) = std::equal_range(lo, hi, *h, cmp);
      const bool raw = d == top;
      if (!raw && !gm.full_local) continue;
      // For a one-token source all old n-grams containing it are removed.
      // Drop the whole row if the history contains it, else just its column.
      const uint32_t drop = !gm.full_local && gm.p == 1u ? gm.src[0] : kNone32;
      const bool dropped = *h >= m.V || (drop != kNone32 && std::find(h, p, drop) != p);
      const StateRef ref = dropped ? StateRef{} : walk_root_loo(stats, *h, h + 1, d - 1u);
      auto count = [&](uint32_t w) -> uint32_t {
        if (!ref || w >= m.V || w == drop) return 0u;
        return raw ? uint32_t(next_occ_loo(stats, ref, w)) : stats.edge(ref, d, w).count;
      };
      Row row = raw ? raw_row(stats, ref) : stats.node_cont(ref, d).row;
      if (raw && ref && drop != kNone32) row.remove(uint32_t(next_occ_loo(stats, ref, drop)));
      uint32_t cy = count(y);
      auto change = [&](uint32_t w, int dc) {
        const uint32_t before = w == y ? cy : count(w);
        const uint32_t after = uint32_t(int64_t(before) + dc);
        row.remove(before);
        row.add(after);
        if (w == y) cy = after;
      };
      if (fold.hits && !raw) gen_votes(stats, ed, loc, {lo, hi}, h, d, change);
      else if (fold.hits) for (auto it = lo; it != hi;) {
        const uint32_t w = ed.words[it->pos()];
        int delta = 0;
        if (hi - it > 16 && ed.words[it[16].pos()] == w) {
          // Repeated contexts can have thousands of copies. Within each
          // sign, the excluded document occupies a single contiguous run.
          const auto end = std::upper_bound(it + 16, hi, w, [&](uint32_t u, GenEvent a) { return u < ed.words[a.pos()]; });
          const auto mid = std::partition_point(it, end, [](GenEvent a) { return a.sign() < 0; });
          auto kept = [&](auto a, auto b) {
            const auto l = std::lower_bound(a, b, loc.excluded, [](GenEvent e, uint32_t z) { return e.doc < z; });
            const auto r = std::upper_bound(l, b, loc.excluded, [](uint32_t z, GenEvent e) { return z < e.doc; });
            return int((l - a) + (b - r));
          };
          delta = kept(mid, end) - kept(it, mid);
          it = end;
        } else do {
          if (it->doc != loc.excluded) delta += it->sign();
          ++it;
        } while (it != hi && ed.words[it->pos()] == w);
        if (delta) change(w, delta);
      }
      if (!row.total) continue;
      const auto layer = row.layer(cy, m.discounts.at(d + 1u, Discounts::rbin(row.total)));
      lower.p = layer.apply(lower.p);
      lower.backoff *= layer.keep;
      lower.b_ref *= row.b_ref();
    }
    return lower;
  }

  void gen_score_match(
      const FastStats& stats, const Cursor& st, uint32_t pos, const GenRuleMeta& gm,
      const GenFold& fold, uint64_t tokens, bool consec_match, MatchScratch& scratch) const {
    const uint32_t s0 = gm.src[0], b0 = gm.dst[0];
    const uint32_t min_k = consec_match ? gm.p : 1u;
    auto shifted = [&](uint32_t k) { return (top == UINT32_MAX ? min_k > 1u : consec_match) ? k - gm.p + gm.q : k; };
    auto& preds = scratch.preds;
    auto& chains = scratch.chains;
    for (uint32_t j = 0; j < gm.q; ++j) { chains[j] = {}; preds[j].b_ref = 1.0; }
    auto interval = [&](uint32_t j, uint32_t deg, bool hit, uint32_t lo, uint32_t hi) {
      this->append_unif_interval(chains[j], preds[j].b_ref, deg, hit, shifted(lo + j), std::min(top - 1u, shifted(hi + j)));
    };
    auto merge = [&](uint32_t j, const StateRef& node, uint32_t dep, uint32_t old, uint32_t inc,
                     uint32_t ov, bool sub, uint32_t depth) {
      Row r = stats.node_cont(node, dep).row;
      uint32_t merged = old + inc - ov;
      if (gm.expansion && gm.dst[j] == s0 && !gm.dst_freq[j].net && old) {
        const uint32_t prior = b0 < m.V ? stats.edge(node, dep, b0).count : 0u;
        const uint32_t pop = std::max(1u, cstar_ref_loo(stats, LinkT(dep - 1u), node));
        r.merge_replace(old, prior, prior + old - est_cap(prior, old, pop));
        merged = inc;
        r.add(inc);
      } else {
        // At the first divergent token the shared prefix also loses its old source edge.
        const uint32_t lost = sub && inc ? stats.edge(node, dep, gm.src[j]).count : 0u;
        r.merge_replace(old, lost, merged);
        if (lost > inc) r.add(lost - inc);
      }
      append_row_layer(chains[j], preds[j].b_ref, r, merged, depth);
    };
    auto merge_or_single = [&](uint32_t j, const StateRef& node, uint32_t dep, uint32_t old, uint32_t inc,
                               uint32_t ov, bool sub, uint32_t depth) {
      if (node) merge(j, node, dep, old, inc, ov, sub, depth);
      else append_singleton(chains[j], preds[j].b_ref, inc, depth);
    };

    // Walk each left context once, extending its target prefix in order. Each chain
    // still receives its layers from the longest context down to the shortest.
    uint32_t k = st.l;
    if (st.in_leaf && k > st.l2 && k >= min_k) {
      const size_t start = st.leaf_pos + 1;
      if (stats.live_leaf(st.leaf_pos) && start < m.corpus_len) {
        const uint32_t lo = std::max(st.l2 + 1u, min_k);
        const bool src = start + gm.p <= m.corpus_len && m.slice_equals(start, gm.src, gm.p);
        bool prefix = true;
        for (uint32_t j = 0; j < gm.q && (src || prefix); ++j) {
          const uint32_t nxt = prefix && start + j < m.corpus_len ? m.corpus_at(start + j) : m.V;
          prefix = nxt < m.V && nxt == gm.dst[j];
          if (src || nxt < m.V) interval(j, 1u, src || prefix, lo, k);
        }
      }
      k = st.l2;
    }
    auto left = [&](StateRef node, uint32_t floor, bool longest) {
      floor = std::max(floor, min_k - 1u);
      const uint32_t hi = k - uint32_t(longest);
      const StateRef first = stats.next_ref(node, s0);
      const StateRef src = stats.walk_ref(first, gm.src + 1u, gm.p - 1u);
      StateRef dst = gm.shared_head ? first : (b0 < m.V ? stats.next_ref(node, b0) : StateRef{});
      const uint32_t cs = cstar_ref_loo(stats, LinkT(k + gm.p - 1u), src);
      const auto ci = stats.node_cont(node, k);
      Row r = ci.row;
      uint32_t count = longest ? cstar_ref_loo(stats, LinkT(k), first) : 0u;
      uint32_t deg = ci.degree;
      if (!gm.shared_head) {
        const uint64_t occ = occ_ref_loo(stats, first);
        uint64_t hits = gm.p == 1u ? occ : occ_ref_loo(stats, src);
        if (gm.can_ov && hits > 1) hits = scaled_hits(hits, gm.ov_ratio);
        if (longest) {
          const uint32_t inc = gm.can_ov && cs > hits ? uint32_t(hits) : cs;
          const uint32_t rem = rem_cstar(count, occ, hits, inc);
          const uint32_t old = cstar_ref_loo(stats, LinkT(k), dst);
          const uint32_t ov = ov_cap(stats, old, inc, node, k);
          r.remove(count);
          r.add(rem);
          r.remove(old);
          count = old + inc - ov;
          r.add(count);
        }
        if (occ && hits >= occ && deg) --deg;
        if (!dst && src) ++deg;
      }
      if (longest) append_row_layer(chains[0], preds[0].b_ref, r, count, shifted(k));
      if (hi > floor) interval(0u, deg, dst || src, floor + 1u, hi);
      if (gm.q == 1u) return;
      const uint32_t moved = gm.can_ov && cs > 1u ? uint32_t(scaled_hits(cs, gm.ov_ratio)) : cs;
      for (uint32_t j = 1u; j < gm.q; ++j) {
        if (!gm.shared_tail && j == gm.p && gm.shared_head == gm.p) dst = {};
        const bool same = j < gm.shared_head, sub = j == gm.shared_head && j < gm.p;
        const uint32_t inc = same ? 0u : moved, dep = k + j;
        const Edge ed = dst && gm.dst[j] < m.V ? stats.edge(dst, dep, gm.dst[j], longest) : Edge{};
        if (longest) merge_or_single(j, dst, dep, ed.count, inc, !sub ? ov_cap(stats, ed.count, inc, dst, dep) : 0u, sub, shifted(dep));
        if (hi > floor && (dst || inc)) {
          bool dies = false;
          if (sub && inc && dst) {
            const uint64_t occ = next_occ_loo(stats, dst, gm.src[j]);
            dies = occ && occ_ref_loo(stats, src) >= occ;
          }
          const uint32_t degree = stats.node_cont(dst, hi + j).degree + uint32_t(inc && !ed.dst) - uint32_t(dies);
          interval(j, degree, ed.dst || inc, floor + 1u, hi);
        }
        dst = ed.dst;
      }
    };
    IdxT cur = st.v3;
    for_node_levels(cur, k, min_k, [&](const NodeLevel& lv) {
      left(StateRef::make_node3(lv.v), lv.floor, lv.longest);
      return true;
    });

    auto finish = [&](uint32_t j, bool pair_alive) {
      const uint32_t piece = gm.dst[j];
      uint32_t count = piece < m.V ? stats.root_continuations(piece) : 0u;
      if (fold.hits) {
        const auto& f = gm.dst_freq[j];
        if (gm.expansion) count = gm.expanded_count(stats, piece, fold.transfer);
        else if (!count || (f.n_src && stats.occ_root(m.root_trans[piece]) == f.n_src * fold.hits))
          count = f.new_left + (piece == b0 ? fold.source_cs : 0u);
        else if (j) count += !pair_alive;
        else if (!gm.shared_head) count += fold.source_cs - est_cap(count, fold.source_cs, stats.active_vocab());
      }
      preds[j].p = chains[j].apply(continuation_base_v(count, fold.continuations, gm.V_eff));
      preds[j].backoff = chains[j].keep;
    };
    if (pos) finish(0u, false);
    else {
      const int64_t dN = gm.shift() * int64_t(fold.hits);
      const double N = double(std::max<int64_t>(0, int64_t(tokens) + dN));
      const double base = b0 < m.V ? double(stats.occ_root(m.root_trans[b0])) : 0.0;
      const double count = std::max(0.0, base + double(gm.dst_freq[0].net) * double(fold.hits));
      preds[0] = {empirical_base_v(count, N, gm.V_eff), 1.0, 1.0};
    }
    auto& suffix = scratch.suffix;
    for (uint32_t j = 1u; j < gm.q; ++j) {
      const uint32_t prev = gm.dst[j - 1u], piece = gm.dst[j];
      suffix[1] = prev < m.V ? stats.live_dst(m.root_trans[prev]) : StateRef{};
      const bool redirect = !gm.shared_tail && j >= gm.p && std::equal(gm.src, gm.src + gm.p, gm.dst + j - gm.p);
      // Descending depth keeps suffix[d+2] at the already extended target.
      for (uint32_t d = j; d; --d) {
        const uint32_t inc = j < gm.shared_head ? 0u : (d == j ? fold.source_cs : uint32_t(fold.hits > 0));
        const StateRef node = suffix[d];
        const Edge ed = node && piece < m.V ? stats.edge(node, d, piece) : Edge{};
        suffix[d + 1u] = ed.dst;
        const bool direct_single = !node || (redirect && d >= gm.p);
        const bool sub = !direct_single && d == j && j == gm.shared_head && j < gm.p;
        const uint32_t ov = !direct_single && !sub && ed.count && inc
            ? (d < j ? uint32_t(suffix[d + 2u].valid()) : est_cap(ed.count, inc, stats.active_vocab())) : 0u;
        merge_or_single(j, direct_single ? StateRef{} : node, d, ed.count, inc, ov, sub, d);
      }
      finish(j, suffix[2].valid());
    }
  }

  static constexpr uint32_t kGenSmall = 16u;

  bool small_gen_row(const StateRef& r) const {
    return r.kind() != StateRef::Node3 || m.deg_non_sep(r.a) <= kGenSmall;
  }

  // Known followers have already been removed from both rows and settled in out.
  static Row merge_gen_buckets(const FastStats& stats, Row ra, Row rb, Row out) {
    uint32_t left = est_cap(ra.degree(), rb.degree(), stats.active_vocab());
    out.total += ra.total + rb.total;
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
    return out;
  }

  Row merge_gen_rows(
      const FastStats& stats, const StateRef& a, uint32_t da, Row ra, uint32_t ca,
      const StateRef& b, uint32_t db, Row rb, uint32_t cb) const {
    if (!ra.total) return rb;
    if (!rb.total) return ra;
    Row out{};
    if (small_gen_row(a) || small_gen_row(b)) {
      out.total = ra.total + rb.total;
      for (unsigned j = 0; j < 3; ++j) out.b[j] = ra.b[j] + rb.b[j];
      this->common_followers_full(a, b, [&](uint32_t, const StateRef& x, const StateRef& z) {
        const uint32_t cx = cstar_ref_loo(stats, LinkT(da), x);
        const uint32_t cz = db ? cstar_ref_loo(stats, LinkT(db), z) : uint32_t(stats.alive_ref(z));
        if (cx && cz) out.merge_replace(cx, cz, cx + cz);
      });
      return out;
    }
    ra.remove(ca);
    rb.remove(cb);
    out.add(ca + cb);
    return merge_gen_buckets(stats, ra, rb, out);
  }

  Row merge_gen_prefix(
      const FastStats& stats, const GenRuleMeta& gm, uint64_t hits, const uint32_t* right, uint32_t t,
      uint32_t s, const StateRef& dst, Row base, const StateRef& src, Row incoming, uint32_t y, uint32_t& cy) const {
    // For U = V W -> V, replay H = suffix_s(V) R. An old occurrence at offset k
    // loses an internal follower if H ends inside U, or the row of U R[r:] if
    // only the first r symbols of R lie inside U. The latter includes shared tails.
    const uint32_t start = gm.q - s, depth = s + t;
    const bool full = !start;
    const uint32_t* suffix = gm.dst + start;
    constexpr uint32_t horizon = std::max(kDeleteHorizon, kCacheHorizon);
    struct Shift { StateRef ref; uint32_t prev, r; Row rest; };
    Shift extra[horizon];
    uint32_t ne = 0;
    // H may also straddle the new boundary r positions earlier. Its followers
    // then come from U R[r:], including when the original H row was empty.
    const uint32_t begin = start - std::min(start, t);
    for (uint32_t k = begin; k < start; ++k) {
      const uint32_t r = start - k;
      if (!std::equal(suffix, suffix + s, gm.dst + k) ||
          !std::equal(right, right + r, gm.dst + k + s)) continue;
      const auto ref = stats.walk_ref(gm.S_src, right + r, t - r);
      const auto ci = stats.node_cont(ref, gm.p + t - r);
      extra[ne++] = {ref, k ? gm.dst[k - 1u] : UINT32_MAX, r, k ? Row{ci.degree, {ci.degree, 0u, 0u}} : ci.row};
    }
    if (!base.total && !ne) return incoming;
    uint64_t remaining = occ_ref_loo(stats, dst);
    struct Loss {
      uint32_t word, prev;
      uint64_t occ;
      bool operator<(const Loss& b) const { return word != b.word ? word < b.word : prev < b.prev; }
    };
    // Internal offsets, t+1 old and t+1 new crossing offsets, the base row and the target.
    Loss loss[Rule::kMaxFastLength + (2u * horizon + 1u) * kGenSmall + 1u];
    uint32_t n = 0u;
    loss[n++] = {y, UINT32_MAX, 0};
    auto include = [&](const StateRef& ref, uint32_t prev, bool drop) {
      auto visit = [&](uint32_t w, uint64_t, const StateRef& edge) {
        uint64_t occ = drop ? occ_ref_loo(stats, edge) : 0;
        if (occ && gm.ov_ratio < 1.) occ = uint64_t(std::llround(double(occ) * gm.ov_ratio));
        loss[n++] = {w, prev, occ};
      };
      if (small_gen_row(ref)) this->for_followers_full_slot(ref, visit);
      else if (drop) visit(y, 0, stats.next_ref(ref, y));
    };
    for (uint32_t k = begin; remaining && k + s <= gm.p; ++k) {
      const uint32_t r = std::min<uint32_t>(t, gm.p - k - s);
      if (!std::equal(suffix, suffix + s, gm.src + k) ||
          !std::equal(right, right + r, gm.src + k + s)) continue;
      const uint32_t prev = k ? gm.src[k - 1u] : UINT32_MAX;
      if (k + depth < gm.p) {
        remaining -= std::min(remaining, hits);
        loss[n++] = {gm.src[k + depth], prev, hits};
      } else {
        // H starts with U: every old H starts a match or overlaps a selected one.
        if (!k) { remaining = 0; break; }
        const StateRef ext = stats.walk_ref(gm.S_src, right + r, t - r);
        if (gm.ov_ratio == 1.) remaining -= std::min(remaining, occ_ref_loo(stats, ext));
        if (remaining) include(ext, prev, true);
      }
    }
    if (!remaining || !base.total) {
      if (!ne) return incoming;
      base = {};
      n = 1u;
    }
    if (base.total) include(dst, UINT32_MAX, false);
    if (ne || !small_gen_row(dst)) include(src, UINT32_MAX, false);
    for (uint32_t h = 0; h < ne; ++h) include(extra[h].ref, UINT32_MAX, false);
    std::sort(loss, loss + n);
    const bool leading = ne && extra[0].prev == UINT32_MAX;
    const uint32_t pop = full || leading ? cstar_ref_loo(stats, LinkT(gm.q - 1u), gm.dst_full) : 0u;
    auto occurrences = [&](uint32_t prev, uint32_t w) {
      const StateRef p = walk_root_loo(stats, prev, suffix, s);
      return next_occ_loo(stats, walk_vocab_ref(stats, p, right, t), w);
    };
    Row out{};
    uint64_t unseen = ne ? stats.active_vocab() : 0u;
    for (uint32_t j = 0; j < n;) {
      const uint32_t w = loss[j].word;
      if (unseen && stats.live_dst(m.root_trans[w])) --unseen;
      const auto old = remaining ? stats.edge(dst, depth, w) : Edge{};
      const uint32_t inc = full ? stats.edge(src, gm.p + t, w).count : uint32_t(stats.next_ref(src, w).valid());
      uint32_t fixed[horizon], nf = 0, moved = full ? inc : 0u, pool = pop;
      if (!full && inc) fixed[nf++] = gm.dst[start - 1u];
      for (uint32_t h = 0; h < ne; ++h) {
        auto& a = extra[h];
        const bool first = a.prev == UINT32_MAX;
        const auto e = stats.edge(a.ref, gm.p + t - a.r, w, first);
        if (!e.dst) continue;
        if (first) moved = e.count;
        else if (std::find(fixed, fixed + nf, a.prev) == fixed + nf) fixed[nf++] = a.prev;
        a.rest.remove(first ? e.count : 1u);
      }
      // Each known incoming predecessor is one certain vote. Remove it from
      // both populations before estimating any variable-predecessor overlap.
      uint32_t rem = old.count;
      uint64_t occ = occ_ref_loo(stats, old.dst), covered = 0;
      for (uint32_t h = 0; h < nf; ++h) {
        const uint32_t prev = fixed[h];
        if (rem) {
          const uint64_t count = occurrences(prev, w);
          if (count) { --rem; occ -= std::min(occ, count); }
        }
        if (leading) {
          const auto pv = walk_root_loo(stats, prev, gm.dst, gm.q);
          if (pv && pool) --pool;
          const auto pu = walk_vocab_ref(stats, pv, gm.src + gm.q, gm.p - gm.q);
          covered += occ_ref_loo(stats, pu);
          if (moved && stats.next_ref(walk_vocab_ref(stats, pu, right + start, t - start), w)) --moved;
        }
      }
      do {
        const uint32_t prev = loss[j].prev;
        uint64_t lost = 0;
        do { lost += loss[j++].occ; } while (j < n && loss[j].word == w && loss[j].prev == prev);
        if (!lost || !rem) continue;
        // The leading occurrence has variable predecessors; all later occurrences
        // with the same predecessor remove a single vote only on its last copy.
        if (prev == UINT32_MAX) {
          lost -= std::min(lost, covered);
          rem = rem_cstar(rem, occ, lost, cstar_ref_loo(stats, LinkT(gm.p - 1u), gm.S_src));
        } else if (std::find(fixed, fixed + nf, prev) == fixed + nf) {
          if (occurrences(prev, w) <= lost) --rem;
          occ = occ > lost ? occ - lost : 0;
        }
      } while (j < n && loss[j].word == w);
      const uint32_t merged = rem + moved - est_cap(rem, moved, pool) + nf;
      base.remove(old.count);
      incoming.remove(inc);
      out.add(merged);
      if (w == y) cy = merged;
    }
    // For large rows from the same fixed predecessor, a shared follower
    // contributes one vote even in the unenumerated part.
    for (uint32_t h = 0; h < ne; ++h) {
      auto& a = extra[h];
      if (!a.rest.total || a.prev == UINT32_MAX) continue;
      Row* same = a.prev == gm.dst[start - 1u] ? &incoming : nullptr;
      for (uint32_t l = h + 1u; !same && l < ne; ++l) if (a.prev == extra[l].prev) same = &extra[l].rest;
      if (!same) continue;
      const uint32_t ov = est_cap(same->total, a.rest.total, unseen);
      same->total = same->b[0] = same->total + a.rest.total - ov;
      a.rest = {};
    }
    for (uint32_t h = 0; h < ne; ++h) if (extra[h].rest.total)
      incoming = merge_gen_buckets(stats, incoming, extra[h].rest, {});
    return merge_gen_buckets(stats, base, incoming, out);
  }

  Prediction gen_score_right(
      const FastStats& stats, const Cursor& st, uint32_t i, uint32_t t, const GenRuleMeta& gm,
      const GenFold& fold, const uint32_t* doc, bool& dst_survives, uint16_t& live_depth,
      uint32_t c_y, bool local_count) const {
    const uint32_t y = doc[i];
    const uint32_t src_dep = t + uint32_t(gm.p);
    auto shifted = [&](uint32_t k) { return k - gm.p + gm.q; };
    dst_survives = false;
    Affine chain;
    double b_ref_tot = 1.0;
    auto interval = [&](uint32_t deg, bool hit, uint32_t lo, uint32_t hi) { this->append_unif_interval(chain, b_ref_tot, deg, hit, lo, std::min(top - 1u, hi)); };
    auto append_row = [&](const Row& r, uint32_t cy, uint32_t depth) {
      append_row_layer(chain, b_ref_tot, r, cy, depth);
    };
    StateRef src{};
    ContInfo src_ci{};
    uint32_t src_cy = 0u;
    const bool dst_is_src_prefix = (gm.shared_head == gm.q && gm.q < gm.p && fold.hits);
    const bool left_pair = dst_is_src_prefix && i > src_dep;
    auto top_row = [&](const StateRef& ref, const ContInfo& ci, uint32_t cy, uint32_t depth) {
      if (depth == src_dep) { src = ref; src_ci = ci; src_cy = cy; }
      else if (!left_pair || depth > src_dep + 1u) append_row(ci.row, cy, shifted(depth));
    };
    auto top_interval = [&](const StateRef& ref, uint32_t deg, bool hit, uint32_t lo, uint32_t hi) {
      if (lo == src_dep) {
        top_row(ref, {Row{deg, {deg, 0u, 0u}}, deg}, uint32_t(hit), lo);
        ++lo;
      }
      if (left_pair && lo == src_dep + 1u) ++lo;
      interval(deg, hit, shifted(lo), shifted(hi));
    };

    // Shift only depths above the merged boundary rows.
    uint32_t k = st.l;
    IdxT cur = st.v3;
    if (st.in_leaf && k > st.l2) {
      if (k >= src_dep) {
        const uint32_t lo = std::max<uint32_t>(st.l2 + 1u, src_dep);
        if (const uint32_t nxt = live_leaf_next(stats, st); nxt < m.V)
          top_interval(StateRef::make_leaf(st.leaf_pos), 1u, nxt == y, lo, k);
      }
      k = st.l2;
    }
    // Don't drop cur when floor < t (cur itself may span down into [1, t]); restore it after the walk.
    IdxT hold_cur = 0;
    auto emit_level = [&](const NodeLevel& lv, bool top_mode) {
      const ExclNode* nd = stats.find_excl(lv.v);
      const StateRef cr = StateRef::make_node3(lv.v);
      const auto ed = stats.edge(cr, lv.depth, y, lv.longest);
      if (top_mode) {
        if (lv.longest) top_row(cr, stats.node_cont_n3(lv.v, lv.depth, nd), ed.count, lv.depth);
        const uint32_t lo = std::max<uint32_t>(lv.floor + 1u, src_dep), hi = lv.hi();
        if (hi >= lo) top_interval(cr, stats.node_cont_n3(lv.v, hi, nd).degree, ed.dst.valid(), lo, hi);
      } else {
        const auto ci = stats.node_cont_n3(lv.v, lv.depth, nd);
        if (lv.longest) append_row(ci.row, ed.count, lv.depth);
        if (lv.hi() > lv.floor) interval(ci.degree, ed.dst.valid(), lv.floor + 1u, lv.hi());
      }
    };
    for_node_levels(cur, k, src_dep, [&](const NodeLevel& lv) {
      emit_level(lv, true);
      if (lv.floor < src_dep && lv.floor < t) hold_cur = lv.v;
      return lv.floor >= src_dep;
    });
    if (hold_cur) { cur = hold_cur; k = t; }

    // For U = VW -> V, the row xVR retains followers from outside xU.
    if (left_pair) {
      GenRuleMeta ext;
      ext.src = ext.dst = doc + i - src_dep - 1u;
      ext.p = gm.p + 1u;
      ext.q = gm.q + 1u;
      ext.ov_ratio = gm.ov_ratio;
      ext.dst_full = walk_root_loo(stats, ext.src[0], gm.dst, gm.q);
      ext.S_src = walk_vocab_ref(stats, ext.dst_full, gm.src + gm.q, gm.p - gm.q);
      const StateRef base = walk_vocab_ref(stats, ext.dst_full, doc + i - t, t);
      const StateRef from = walk_vocab_ref(stats, ext.S_src, doc + i - t, t);
      const uint32_t depth = ext.q + t;
      uint32_t cy = stats.edge(from, ext.p + t, y).count;
      const Row merged = merge_gen_prefix(stats, ext, occ_ref_loo(stats, ext.S_src), doc + i - t, t, ext.q,
                                          base, stats.node_cont(base, depth).row, from, stats.node_cont(from, ext.p + t).row, y, cy);
      append_row(merged, cy, depth);
    }
    // A missing suffix at t cannot reappear after appending another right token.
    const uint32_t limit = t ? live_depth : gm.q;
    live_depth = 0;
    // Proper suffixes receive one vote per source follower; the full target receives the source row.
    auto append_dst = [&](uint32_t s, StateRef dst) {
      const uint32_t depth = t + s;
      const bool full = s == gm.q;
      const uint32_t deg = src_ci.degree;
      const Row incoming = full ? src_ci.row : Row{deg, {deg, 0u, 0u}};
      const uint32_t cy = full ? src_cy : uint32_t(src_cy != 0u);
      if (s > limit || (gm.shared_tail == gm.p && s > gm.p)) dst = {};
      else dst = stats.live_ref(dst);
      if (dst && t) dst = stats.walk_ref(dst, doc + (i - t), t);
      if (!dst && !(dst_is_src_prefix && !full && t)) return append_row(incoming, cy, depth);
      const Row base = stats.node_cont(dst, depth).row;
      const auto ed = stats.edge(dst, depth, y, true);
      const uint32_t old = ed.count;
      if (!live_depth && ed.dst) live_depth = uint16_t(s);
      if (s == 1u) dst_survives = ed.dst.valid();
      if (dst_is_src_prefix) {
        uint32_t cy_new = cy;
        const Row merged = merge_gen_prefix(stats, gm, fold.hits, doc + (i - t), t, s, dst, base, src, incoming, y, cy_new);
        return append_row(merged, cy_new, depth);
      }
      if (gm.p == 1u && gm.shared_tail && s == 1u && gm.q > 1u && !gm.dst_freq[gm.q - 1u].net && fold.hits)
        return append_row(incoming, cy, depth);
      if (s <= gm.shared_tail) return append_row(base, old, depth);
      const Row merged = merge_gen_rows(stats, dst, depth, base, old, src, full ? src_dep : 0u, incoming, cy);
      return append_row(merged, old + cy, depth);
    };
    append_dst(gm.q, gm.dst_full);
    for (uint32_t s = gm.suffix_count(); s; --s) append_dst(s, gm.dst_suf[s - 1u]);

    // 3. Bottom layers: 1 <= d <= t (strictly after the match)
    if (t >= 1u) {
      const uint32_t hi_l = std::min<uint32_t>(st.l, t);
      if (st.in_leaf && st.l2 < hi_l) {
        if (const uint32_t nxt = live_leaf_next(stats, st); nxt < m.V) interval(1u, nxt == y, st.l2 + 1u, hi_l);
      }
      if (k > t) {
        cur = m.clamp_len_flat(cur, t);
        k = t;
      }
      for_node_levels(cur, k, 1u, [&](const NodeLevel& lv) {
        emit_level(lv, false);
        return true;
      });
    }

    // 4. Base d = 0
    if (local_count && fold.hits) {
      if (gm.expansion) c_y = gm.expanded_count(stats, y, fold.transfer);
      else {
        const uint64_t o_sy = next_occ_loo(stats, gm.S_src, y);
        const StateRef r_sp = stats.live_dst(m.root_trans[gm.src[gm.p - 1u]]);
        const uint64_t o_vy = r_sp ? next_occ_loo(stats, r_sp, y) : 0ULL;
        if (o_vy > 0ULL && o_sy >= o_vy && c_y > 0u) --c_y;
        if (o_sy && !dst_survives) ++c_y;
      }
    }
    const double q0 = continuation_base_v(c_y, fold.continuations, gm.V_eff);
    return {chain.apply(q0), chain.keep, b_ref_tot};
  }

  struct AdjointDoc {
    const FastStats& stats;
    uint32_t d;
    size_t beg;
    double invZ0, prior_mass;
    uint64_t tokens;
    BaseWordGradD sum{};
    uint32_t first_count = 0;

    double empirical(const DocGain& local, uint64_t total_hits, int32_t shift, int32_t net, uint32_t extra = 0) const {
      const auto numerator = Base::FirstWords::correction(first_count, net, total_hits, local.hits, local.doc0_hit);
      return numerator - Base::FirstWords::correction(tokens, shift, total_hits, local.hits, local.doc0_hit, stats.m.V, extra);
    }
  };

  struct AdjointWriter {
    const PerturbTurboEngine& engine;
    LooCtx& ctx;
    WorkerOut& wk;
    const CM& m = engine.m;
    const RankBits& n3_rb = ctx.n3_rb;
    uint16_t* const alpha_by_start = ctx.scan_alpha_u16();
    uint32_t* const alpha_w32 = ctx.scan_alpha_w32();
    uint16_t* const leaf_alpha_ptr = ctx.leaf_edge_alpha.data();
    uint16_t* const p2_s0_ptr = ctx.p2_slot0.data(), *const p2_s1_ptr = ctx.p2_slot1.data();
    FastWriteCache<RowGradF, RowGradD, IdxT, 12> row1_cache{ctx.row_grad.data(), ctx.hi_row_grad.data(), ctx.row_locks};
    FastWriteCache<RowGradF, RowGradD, IdxT, 13> row2_cache{ctx.row_grad.data(), ctx.hi_row_grad.data(), ctx.row_locks};
    FastWriteCache<EdgeSlot12, EdgeSlotD, size_t, 13> n3_cache{ctx.n3_edge_slot.data(), ctx.hi_n3_slot.data(), ctx.edge_locks,
                                                            !ctx.sparse_mode && engine.E_out < UINT32_MAX ? &n3_rb : nullptr};

    struct SlotCacheEnt { IdxT v = 0; uint32_t w = UINT32_MAX; uint64_t es = UINT64_MAX; };
    std::vector<SlotCacheEnt> es_cache;
    struct N3Update { IdxT v; uint32_t tok, tok_u; EdgeSlotD value; } n3_buf[256];
    uint32_t n3_count = 0;

    AdjointWriter(const PerturbTurboEngine& engine, LooCtx& ctx, WorkerOut& wk)
        : engine(engine), ctx(ctx), wk(wk), es_cache(ctx.sparse_mode ? 0 : 4096) {}

    [[gnu::always_inline]] inline SlotCacheEnt& es_slot_ref(IdxT v, uint32_t tok) {
      return es_cache[((uint32_t(v) * 2654435761u) ^ (tok * 2246822519u)) & 4095u];
    }
    [[gnu::always_inline]] inline void add_n3_slot(uint64_t es, const EdgeSlotD& delta) {
      if (__builtin_expect(n3_cache.raw != nullptr, 1)) n3_cache.add(uint32_t(es), delta);
      else n3_cache.add(n3_rb.rank(size_t(es)), delta);
    }

    void drain_n3() {
      if (!n3_count) return;
      constexpr uint32_t PF = 12u;
      const auto* buf = n3_buf;
      uint64_t slots[256], ends[256];
      for_prefetched<PF>(n3_count,
        [&](uint32_t j) __attribute__((always_inline)) {
          const auto& p = buf[j];
          if (p.tok_u < m.V) pf(m.ea.r1_meta.data() + p.tok_u);
          else m.prefetch_node_range(size_t(p.v));
        },
        [&](uint32_t j) __attribute__((always_inline)) {
          const auto& p = buf[j];
          uint64_t eb = 0, ee = 0;
          if (p.tok_u >= m.V || !m.r1_range(p.tok_u, p.tok, eb, ee)) m.node_edge_range(size_t(p.v), eb, ee);
          slots[j] = eb; ends[j] = ee;
          engine.prefetch_edge_mid(eb, ee);
        });
      // Reuse the range starts for the resolved slots and preserve the cache insertion order.
      for (uint32_t j = 0; j < n3_count; ++j) {
        auto& es = slots[j];
        es = es < ends[j] ? m.find_flat_range(es, ends[j], buf[j].tok) : UINT64_MAX;
        if (n3_cache.raw) __builtin_prefetch(&n3_cache.slot(uint32_t(es)), 1, 3);
      }
      for (uint32_t j = 0; j < n3_count; ++j) {
        const uint64_t es = slots[j];
        if (es == UINT64_MAX || (es & CM::kInlineSlotFlag)) continue;
        const auto& p = buf[j];
        es_slot_ref(p.v, p.tok) = {p.v, p.tok, es};
        add_n3_slot(es, p.value);
      }
      n3_count = 0;
    }

    template <bool sparse> [[gnu::always_inline]] inline void emit_hot(
        const HotFrame& f, double p_in, double invP, size_t cur_pos, uint32_t d, uint32_t tok_w, uint32_t prev_w_tok) {
      const double w_p = f.keep_before * invP, invT = f.invT, ra = w_p * f.lay.direct;
      if (!sparse || (f.active_mask & 1u)) {
        const IdxT rid = sparse ? static_cast<IdxT>(ctx.act_row_rb.rank(size_t(f.v))) : f.v;
        const double row_g = w_p * p_in * f.lay.keep;
        RowGradD row_gd{{ra, row_g, ra * ra, row_g * row_g, ra * row_g, (ra + row_g) * invT,
                         f.sd > 0.0 ? (__builtin_expect(f.lay.keep < 1.0, 1) ? (w_p * p_in * invT) : (row_g / f.sd)) : 0.0}};
        if (f.depth == 1u) row1_cache.add(rid, row_gd);
        else row2_cache.add(rid, row_gd);
      }
      if (!(f.active_mask & 2u)) return;
      const double alpha_d = w_p * invT;
      auto n3_delta = [&]() {
        return f.has_c ? EdgeSlotD::make_shared(ra, ra * ra, alpha_d) : EdgeSlotD::make_zero(d, 1u, fast_log2_pos(1.0 + alpha_d));
      };
      auto packed_alpha = [&]() -> uint16_t {
        return f.has_c ? (f.dst_kind == 1u ? pack_bf16(float(ra)) : 0u) : pack_alpha(alpha_d);
      };
      size_t sl = 0;
      if constexpr (sparse) {
        const uint64_t ev = ctx.sparse_edges.find(f.v, tok_w);
        if (ev == SparseEdgeMap::kMiss || (ev >> SparseEdgeMap::kKindShift) != f.dst_kind) return;
        sl = size_t(ev & SparseEdgeMap::kSlotMask);
      }
      if (f.dst_kind == 0u) {
        const EdgeSlotD delta = n3_delta();
        if constexpr (sparse) { n3_cache.add(sl, delta); return; }
        const auto& ce = es_slot_ref(f.v, tok_w);
        if (ce.v == f.v && ce.w == tok_w) add_n3_slot(ce.es, delta);
        else {
          n3_buf[n3_count++] = {f.v, tok_w, f.depth == 1u ? prev_w_tok : UINT32_MAX, delta};
          if (n3_count == std::size(n3_buf)) drain_n3();
        }
        return;
      }
      if (const uint16_t h = packed_alpha()) {
        if constexpr (sparse) {
          if (f.dst_kind == 1u) (cur_pos != size_t(m.p2_of(ctx.p2_dst_sparse[sl]).p0) ? p2_s1_ptr : p2_s0_ptr)[sl] = h;
          else if (f.dst_kind == 2u) leaf_alpha_ptr[sl] = h;
        } else {
          // A prefix starting here can drop from >=3 corpus occurrences to <3 only once.
          const size_t s = cur_pos - size_t(f.depth);
          if (__builtin_expect(alpha_by_start != nullptr, 1)) alpha_by_start[s] = h;
          else alpha_w32[s] = h;
        }
      }
    }

    template <bool sparse>
    [[gnu::noinline]] void replay(const CaptureBuf& cap, double p, double invP, size_t cur_pos, uint32_t d, uint32_t w, uint32_t prev_w) {
      const HotFrame* frames = cap.data();
      for (size_t j = cap.size(); j-- > 0; ) {
        const auto& f = frames[j];
        const double p_in = p;
        p = f.lay.apply(p_in);
        if (f.v) emit_hot<sparse>(f, p_in, invP, cur_pos, d, w, prev_w);
      }
    }

    struct Position { double rho, prior, zero_alpha = -1.0; };
    template <typename Sparse>
    [[gnu::always_inline]] inline Position record(
        Sparse sparse, AdjointDoc& doc, uint32_t i, uint32_t w, uint32_t prev_w,
        const Prediction& pred, double base_p, uint64_t base_count,
        const CaptureBuf* cap, const doc_cache::QueryOut* qout = nullptr) {
      const auto record_zero = qout ? BaseZeroAcc::record<true> : BaseZeroAcc::record<false>;
      const bool base_on = !sparse || ((ctx.act_base_bits[w >> 6] >> (w & 63)) & 1ULL);
      if (!i) {
        doc.first_count = uint32_t(base_count);
        if (base_on) ctx.first.keys[doc.d] = (uint64_t(w) << 32) | base_count;
        return {};
      }
      const double P = qout ? qout->P : pred.p;
      if (!(P > kProbFloor)) return {};
      const double invP = qout ? (pred.p > kProbFloor ? (qout->K_eff * qout->k_0) / P : 0.0) : 1.0 / P;
      Position pos{};
      if (doc.prior_mass) {
        pos.prior = doc.prior_mass * pred.backoff * invP;
        wk.prior.add(pos.prior);
      }
      if ((m.V == 1u && P >= 1.0) || (qout && !(invP > 0.0))) return {0.0, pos.prior};  // V > 1 implies P < 1 before rounding.
      if (doc.invZ0 > 0.0) {
        const uint32_t cs = uint32_t(base_count);
        const double a0 = (pred.backoff * (1.0 - kUnigramEps) * doc.invZ0) * invP;
        if (cs) {
          pos.rho = double(cs) * a0;
          doc.sum.add(pos.rho);
          if (base_on) wk.g_base_num[w].add(pos.rho);
        } else if (base_on) {
          record_zero(ctx.base_zero, ctx.caux_locks, w, doc.d, uint64_t(doc.beg) + i, a0);
          pos.zero_alpha = a0;
        }
      }
      if (!cap) return pos;
      if (sparse) replay<true>(*cap, base_p, invP, doc.beg + i, doc.d, w, prev_w);
      else replay<false>(*cap, base_p, invP, doc.beg + i, doc.d, w, prev_w);
      return pos;
    }

    void finish_split(const AdjointDoc& doc, uint32_t doc0_word, const CacheSplits::Cand& ds) {
      const auto& splits = ctx.splits;
      const uint32_t cid = ds.cid, w = splits.words[cid];
      wk.local_gain[cid] += ds.gain;
      const int32_t net = ds.doc0_hit ? 0 : int32_t(splits.multiplicity(cid, doc0_word));
      const double empirical = doc.empirical(ds, m.root_occ[w], splits.shift(cid), net);
      double d_dlost = 0.0;
      if (!ctx.held_occ.empty() && ds.hits == m.root_occ[w]) {
        // All edits are in this document. Its training fold is invariant.
        for (uint32_t j = 0; j < splits.length(cid); ++j) {
          const uint32_t y = splits.sequence(cid)[j];
          ctx.held_occ[splits.offsets[cid] + j] = uint32_t(m.root_occ[y] - doc.stats.occ_root(m.root_trans[y]));
        }
      } else if (doc.invZ0 > 0.0) {
        const uint32_t cs_full = m.root_cs[w], cs_loo = doc.stats.root_continuations(w);
        if (cs_full > cs_loo)
          d_dlost = (double(cs_full - cs_loo) * doc.invZ0) * std::max(0.0, doc.sum.R1 - ds.covered_den.R1) * kInvLn2;
      }
      std::lock_guard<TTASLock> lock(ctx.caux_locks[cid & 2047u]);
      ctx.merge_doc(cid, doc.d, ds, empirical);
      ctx.caux[cid].dlost_bits += d_dlost;
    }

    void flush() {
      drain_n3();
      row1_cache.finish();
      row2_cache.finish();
      n3_cache.finish();
    }
  };

  void scan_corpus(LooCtx& ctx, double* out_gains, std::vector<uint8_t>& replay) const {
    std::vector<WorkerOut> workers;
    BridgeBank bank;
    this->scan_corpus_pre(ctx, workers, bank);
    std::shared_lock<std::shared_mutex> rep_lk(m.rep_mu, std::defer_lock);
    if (ctx.sparse_mode) rep_lk.lock();
    else {
      std::unique_lock<std::shared_mutex> consume(m.rep_mu);
      if (m.has_cached_rep()) ctx.input = std::exchange(m.positions, {});
    }
    const bool use_cached_rep = ctx.sparse_mode ? m.has_cached_rep() : ctx.input.nodes.n != 0;
    if (!ctx.sparse_mode) {
      // Consume the cached rep buffer in place for per-start alphas (modes 0/1: lo16; mode 2: w32).
      ctx.alpha_src = !ctx.input.nodes.lo16.empty() ? 1 : ((use_cached_rep && !ctx.input.nodes.w32.empty()) ? 2 : 0);
      if (ctx.alpha_src == 0) ctx.alpha_by_start.alloc_zero(ctx.M);
      else if (ctx.alpha_src == 1) for (size_t i = 0; i <= ctx.nd; ++i) ctx.input.nodes.lo16[m.doc_starts[i]] = 0;
      else for (size_t i = 0; i <= ctx.nd; ++i) ctx.input.nodes.w32[m.doc_starts[i]] = 0u;
    }
    if (ctx.use_cache && top == UINT32_MAX) scan_corpus_impl<true, false, true>(ctx, workers, bank, use_cached_rep);
    else if (ctx.use_cache) scan_corpus_impl<true, false>(ctx, workers, bank, use_cached_rep);
    else if (ctx.sparse_mode) scan_corpus_impl<false, true>(ctx, workers, bank, use_cached_rep);
    else scan_corpus_impl<false, false>(ctx, workers, bank, use_cached_rep);
    if (rep_lk.owns_lock()) rep_lk.unlock();
    if (top != UINT32_MAX) for (size_t c = 0; c < ctx.splits.hot.size(); ++c)
      if (ctx.splits.hot[c].raw_budget < CandHot::kRawWork) replay[c] = 1;
    this->scan_corpus_post(ctx, workers, bank, out_gains);
  }

  template <bool Cache>
  struct GenDoc {
    struct Cand : std::conditional_t<Cache, CacheCand, DocGain> {
      GenFold fold{};
      GenLocal local;
      uint32_t gid = 0, last_end = 0, match_root = 0;
      std::array<uint32_t, 3> left{};
      uint16_t live_depth = 0;
      bool live = false;
      ContinuationPrior prior{};
      std::unordered_map<uint32_t, typename Base::GenWordCover> covered;
    };
    using Position = typename AdjointWriter::Position;
    struct TokStat { BaseWordGradD mass; uint32_t occ = 0; };
    const GenIndex& gen;
    WorkerOut& wk;
    const uint32_t V;
    const uint32_t* doc = nullptr;
    uint32_t L = 0, doc_id = kNone32;
    FlatMap<uint32_t, 512> ids;
    std::vector<Cand> cands;
    std::vector<uint32_t> live, used;
    std::vector<TokStat> stats;
    std::unordered_map<uint32_t, TokStat> fallback;

    GenDoc(const GenIndex& index, WorkerOut& worker, uint32_t vocab)
        : gen(index), wk(worker), V(vocab) {
      if (!gen.n_gen) return;
      cands.reserve(64);
      live.reserve(32);
      if (gen.stat_words.count() <= doc_cache::kDirectVMax) {
        stats.resize(gen.stat_words.count());
        used.reserve(std::min<size_t>(stats.size(), 512));
      }
    }

    void reset(const uint32_t* tokens, uint32_t len, uint32_t d) {
      doc = tokens;
      L = len;
      doc_id = d;
      ids.clear();
      cands.clear();
      live.clear();
      for (uint32_t w : used) stats[w] = {};
      used.clear();
      fallback.clear();
    }

    void cover(const GenRuleMeta& gm, Cand& gs, uint32_t w, Position pos, bool numerator = true, bool denominator = true) {
      if (denominator) gs.covered_den.add(pos.rho);
      if (gm.has_new_id) gs.prior.add(pos.prior);
      if (!numerator || gm.leader != gs.gid || (gm.p == 1u && w == gm.src[0])) return;
      auto& local = gs.covered[w];
      local.mass.add(pos.rho);
      if (pos.zero_alpha >= 0.0) local.zero.template add<Cache>(pos.zero_alpha);
    }

    template <typename MatchCost, typename ScoreRight>
    void advance(uint32_t i, double bits, Position pos, CachePrefix through, MatchCost&& match_cost, ScoreRight&& score_right) {
      const uint32_t w = doc[i];
      if (w < V && gen.stat_words.test(w)) {
        const uint32_t slot = uint32_t(gen.stat_words.rank(w));
        TokStat& st = stats.empty() ? fallback[w] : stats[slot];
        if (!st.occ && !stats.empty()) used.push_back(slot);
        ++st.occ;
        st.mass.add(pos.rho);
      }

      gen.for_matches(doc, i, L, [&](uint32_t leader, const GenRuleMeta& source) {
        const uint32_t start = doc_group_start(ids, leader, cands.size());
        // Store the targets together, leader first: one overlap check and history query per group.
        if (start == cands.size())
          for (uint32_t g = leader + 1u; g; g = gen.meta[g - 1u].next_target) cands.emplace_back().gid = g - 1u;
        auto& first = cands[start];
        if (i < first.last_end) return;
        const bool consec = first.hits && i == first.last_end;
        wk.track_gen_match(first, doc, i, doc_id);
        for (uint32_t dci = start;; ++dci) {
          auto& gs = cands[dci];
          const auto& gm = gen.meta[gs.gid];
          if (!gs.live) live.push_back(dci);
          gs.live = true;
          gs.last_end = i + source.p;
          ++gs.hits;
          gs.doc0_hit |= (i == 0u);
          gs.gain += bits - match_cost(gm, gs, dci, consec);
          if (!gm.next_target) break;
        }
      });

      // Each candidate owns at most one block or right window. A new match resets its endpoint.
      size_t keep = 0;
      for (uint32_t dci : live) {
        auto& gs = cands[dci];
        const auto& gm = gen.meta[gs.gid];
        if (i < gs.last_end) {
          if (i != gs.last_end - gm.p) gs.gain += bits;
          cover(gm, gs, w, pos);
          if constexpr (Cache) if (i + 1u == gs.last_end) gs.cut = through;
        } else {
          const uint32_t t = i - gs.last_end;
          const bool local_count = gm.local_right_count(w, t);
          gs.live = score_right(gm, gs, t, local_count);
          // A group's leader collects the union; each target filters it at settlement.
          const bool collect = gm.full_local || !gm.next_target ? local_count : gm.expansion || (!t && !gm.freq_of(w).n_src);
          cover(gm, gs, w, pos, collect, gm.full_local || gm.expansion || gm.dT_est);
        }
        if (gs.live) live[keep++] = dci;
      }
      live.resize(keep);
    }

    void finish_doc(LooCtx& ctx, const AdjointDoc& adj, CachePrefix end) {
      const uint32_t doc0_word = doc[0];
      for (auto& gs : cands) {
        const uint32_t gid = gs.gid;
        const auto& gm = gen.meta[gid];
        const uint32_t cid = gm.cid;
        if (gm.leader == gid) wk.track_gen_match(gs, doc, L, doc_id, true);
        if constexpr (Cache) gs.close_interval(gm.shift(), gs.hits, end);
        wk.local_gain[cid] += gs.gain;
        const int32_t net = gm.p == 1u && gs.doc0_hit ? 0 : gm.freq_of(doc0_word).net;
        const double empirical = adj.empirical(gs, gm.hits, gm.shift(), net, gm.V_eff - V);
        std::lock_guard<TTASLock> lock(ctx.caux_locks[cid & 2047u]);
        auto& moments = ctx.gen_moments[gid];
        for (auto& [w, local] : gs.covered) {
          if (const auto mult = gm.freq_of(w).n_src) {
            const auto& st = stats.empty() ? fallback.at(w) : stats[gen.stat_words.rank(w)];
            local.mass.add_uncovered(st.mass, local.mass, double(gs.hits) / gm.hits);
            if (w == gm.src[0] || (gm.p >= 2u && w == gm.src[1]))
              moments.occ[w != gm.src[0]] += uint64_t(gs.hits) * (st.occ - gs.hits * mult);
          }
          moments.covered[w].merge(local);
        }
        moments.excluded_doc.add_uncovered(adj.sum, gs.covered_den, gs.hits);
        if (gm.has_new_id) ctx.gen_loc_prior[gid].merge(gs.prior);
        ctx.merge_doc(cid, doc_id, gs, empirical);
      }
    }
  };

  struct DocSchedule {
    size_t heavy_cut;
    std::atomic<size_t> next_heavy{0}, next_light;
    explicit DocSchedule(const LooCtx& ctx)
        : heavy_cut(std::min(ctx.doc_order.size(), size_t(ctx.nt) * 8)), next_light(heavy_cut) {}
  };

  template <typename ProcessDoc>
  void scan_docs(const LooCtx& ctx, DocSchedule& schedule, bool use_cached_rep, ExclTable& ex, ProcessDoc&& process_doc) const {
    const bool walk = !use_cached_rep;
    const size_t batch = walk ? 12u : 8u;
    typename CM::WalkScratch buf;
    auto run = [&](size_t lo, size_t n) {
      m.walk_reps(ctx.doc_order, lo, lo + n, walk, buf, process_doc);
    };
    for (size_t i; (i = schedule.next_heavy.fetch_add(1, std::memory_order_relaxed)) < schedule.heavy_cut; ) {
      run(i, 1u);
      const uint32_t d = ctx.doc_order[i];
      if (m.doc_starts[d + 1] - m.doc_starts[d] > 4096) {
        ex.shrink_if_large();
        if (buf.docs[0].capacity() > 16384) std::vector<uint32_t>().swap(buf.docs[0]);
        buf.trim_reps(16384);
      }
    }
    const size_t n = ctx.doc_order.size();
    for (size_t lo; (lo = schedule.next_light.fetch_add(batch, std::memory_order_relaxed)) < n; ) run(lo, std::min(batch, n - lo));
  }

  // ---- [6.9] Unified Streaming Corpus Scan (Base & Cache), Engine Entrypoints ----
  // H is a template argument rather than a local constant so nested lambdas read a compile-time value.
  template <bool Cache, bool Sparse, bool Infinite = false,
            uint32_t H = Cache ? Base::kCacheHorizon : Base::kDeleteHorizon>
  void scan_corpus_impl(LooCtx& ctx, std::vector<WorkerOut>& workers, BridgeBank& bank, bool use_cached_rep) const {
    const uint32_t top = Infinite ? UINT32_MAX : this->top;
    const bool sparse = Cache ? ctx.sparse_mode : Sparse;
    auto& splits = ctx.splits;
    const int nt = ctx.nt;
    [[maybe_unused]] const uint64_t* cwb_ptr = (!Cache && Sparse) ? ctx.cand_w_bits.data() : nullptr;
    [[maybe_unused]] const uint64_t* act_v2_bp = sparse ? ctx.act_v2_bits.data() : nullptr;
    const auto& stored = sparse ? m.positions : ctx.input;
    gated::CacheGateTab em_tab{};
    if constexpr (Cache) em_tab.build(em_cfg_);
    DocSchedule schedule(ctx);
    parallel_for(size_t(nt), nt, [&](size_t, size_t, int tid_i) {
      auto& wk = workers[size_t(tid_i)];
      const auto& gen = ctx.gen;
      const bool has_gen = (gen.n_gen > 0u);
      wk.init(ctx.n_cands, m.V);
      using GenCand = typename GenDoc<Cache>::Cand;
      GenDoc<Cache> gen_doc(gen, wk, m.V);
      [[maybe_unused]] gated::GenMatchHistory gen_history;
      [[maybe_unused]] ActiveByToken<int32_t> gen_active((Cache && has_gen) ? m.V : 0u, (Cache && has_gen) ? 256 : 0);
      [[maybe_unused]] gated::GenMatchPath prev_matches;
      if (Cache && has_gen) gen_history.nodes.reserve(256);
      MatchScratch match;
      ExclTable ex(m.V);
      const FastStats stats{m, &ex, n_states, active_vocab_cnt};
      BridgeMemo memo;
      memo.first = splits.first.data();
      memo.bank = bank.sets.empty() ? nullptr : &bank;
      CurStepCache cur_cache;
      SplitMemo inner;
      CaptureBuf cap;
      std::vector<uint8_t> node_act;
      if (sparse) node_act.reserve(2048);
      [[maybe_unused]] doc_cache::State cache;
      [[maybe_unused]] doc_cache::QueryPath orig_path;
      [[maybe_unused]] std::vector<uint32_t> src_refs;
      if constexpr (Cache) cache.init(m.V);
      CacheSplits split_doc(Cache ? m.V : 0u);
      RgWins rw;
      StepOutT<H> step_out;
      struct Pending {
        uint32_t n = 0, idx[64];
        double gain[64];
        void drain(CacheSplits& sd) {
          for (uint32_t i = 0; i < n; ++i) sd.cands[idx[i]].gain += gain[i];
          n = 0;
        }
        void push(uint32_t cap, uint32_t dci, double g, CacheSplits& sd) {
          if (n == cap) drain(sd);
          idx[n] = dci;
          gain[n++] = g;
        }
      };
      [[maybe_unused]] Pending pending[2];
      AdjointWriter writer(*this, ctx, wk);
      auto process_doc = [&](const typename CM::BatchDocSpan& span, typename CM::RepView reps) {
        const uint32_t d = ctx.doc_order[span.idx], L = span.len;
        const uint32_t* doc = span.ptr;
        [[maybe_unused]] bool doc_has_cand = true;
        [[maybe_unused]] uint8_t any_act = 0;
        if constexpr (!Cache && Sparse) {
          doc_has_cand = std::any_of(doc, doc + L, [&](uint32_t w) { return w < m.V && ((cwb_ptr[w >> 6] >> (w & 63)) & 1ULL); });
        }
        if (!Cache && Sparse && !doc_has_cand && top == UINT32_MAX) m.template build_fast_excl_t<false, true>(span, reps, ex, stored);
        else m.template build_fast_excl_t<true, true>(span, reps, ex, stored, top != UINT32_MAX, top);
        if (ctx.alpha_src == 1) std::fill_n(ctx.input.nodes.lo16.data() + span.beg, L, uint16_t(0));
        else if (ctx.alpha_src == 2) std::fill_n(ctx.input.nodes.w32.data() + span.beg, L, 0u);
        if (has_gen) for (size_t vi = 0; vi < ex.nodes.size(); ++vi) {
          const auto& nd = ex.nodes[vi];
          if (nd.len >= 2u && nd.len <= 3u && !nd.dead && !nd.d_cstar && nd.cstar >= 2u) {
            const size_t v = ex.node_keys[vi];
            if (ctx.repeated.test(v)) __atomic_fetch_add(&ctx.full_folds[ctx.repeated.rank(v)], nd.occ_e, __ATOMIC_RELAXED);
          }
        }
        if (sparse) {
          node_act.resize(ex.nodes.size());
          for (size_t vi = 0; vi < ex.nodes.size(); ++vi) {
            const size_t k = size_t(ex.node_keys[vi]);
            const uint8_t af = uint8_t((act_v2_bp[k >> 5] >> ((k & 31) << 1)) & 3ULL);
            node_act[vi] = af;
            if constexpr (!Cache) any_act |= af;
          }
        }

        const FoldTotals totals = stats.totals();
        const uint64_t Z0 = totals.continuations;
        const double invZ0 = Z0 > 0 ? 1.0 / double(Z0) : 0.0;
        const double prior_mass = gen.expands_vocab ? (Z0 ? kUnigramEps : 1.0) / double(m.V) : 0.0;
        AdjointDoc adj{stats, d, span.beg, invZ0, prior_mass, totals.tokens};
        typename CM::LooWalkState ws;
        uint32_t prev_w = m.V;
        auto save_doc_stats = [&]() __attribute__((always_inline)) {
          ctx.R1_Z[d] = adj.sum.R1;
          ctx.R2_Z[d] = adj.sum.R2;
          ctx.base_lost[d] = uint32_t(ex.lost_c1);
        };
        if constexpr (!Cache && Sparse) if (!doc_has_cand) {
          for (uint32_t i = 0; i < L; ++i) {
            const uint32_t w = doc[i];
            double base_p = 0.0;
            uint64_t base_count = 0;
            const Prediction p = any_act
                ? score_step_fast_loo<false, 1, H>(
                    stats, ex, ws, i, w, totals, nullptr, 0u, false, nullptr, cap, base_p, base_count, node_act.data())
                : score_step_fast_loo<false, 2, H>(
                    stats, ex, ws, i, w, totals, nullptr, 0u, false, nullptr, cap, base_p, base_count, node_act.data());
            writer.record(std::bool_constant<Sparse>{}, adj, i, w, prev_w, p, base_p, base_count,
                          any_act ? &cap : nullptr);
            prev_w = w;
          }
          save_doc_stats();
          return;
        }
        memo.doc = d;
        if constexpr (Cache) { cache.reset(); }
        split_doc.clear();
        inner.used = 0;
        rw.clear();
        if (__builtin_expect(has_gen, 0)) {
          if constexpr (Cache) { gen_active.clear(); gen_history.clear(); }
          gen_doc.reset(doc, L, d);
        }
        CachePrefix before;
        uint32_t head_cur = (L > 0) ? splits.head[doc[0]] : 0u, head_nxt = (L > 1) ? splits.head[doc[1]] : 0u;
        if (head_cur) __builtin_prefetch(splits.hot.data() + (head_cur - 1u), 0, 1);
        if (head_nxt) __builtin_prefetch(splits.hot.data() + (head_nxt - 1u), 0, 1);
        for (uint32_t i = 0u; i < L; ++i) {
          const uint32_t w = doc[i], head_w = head_cur;
          head_cur = head_nxt;
          head_nxt = (i + 2u < L) ? splits.head[doc[i + 2u]] : 0u;
          if (head_nxt) __builtin_prefetch(splits.hot.data() + (head_nxt - 1u), 0, 1);
          if (!sparse && i + 1u < L && w < m.V && doc[i + 1u] < m.V) m.ea_prefetch_r1(w, doc[i + 1u]);
          const bool has_lf = ws.prev_l_leaf > ws.l_rep;
          // A pair containing the held-out occurrence has at most one position left.
          const Cursor ct_before{ws.v_vi != UINT32_MAX ? ex.node_keys[ws.v_vi] : IdxT(0), ws.l_rep, ws.l_rep,
                                 has_lf ? ws.prev_l_leaf : ws.l_rep, false, has_lf, 0, 0, has_lf ? ws.prev_par_pos : 0};
          const bool need_trace = !rw.cur.empty();
          const uint32_t max_t = need_trace ? rw.cur.front().t : 0u;
          const bool need_up2 = rw.need_up2;
          double base_p = 0.0;
          uint64_t base_count = 0ULL;
          CurStepCache* ccp = head_w ? &cur_cache : nullptr;
          if (head_cur && w < m.V) m.ea_prefetch_r1(w, splits.hot[head_cur - 1u].a0);
          if (head_w) {
            const uint32_t pw_cur = i ? doc[i - 1u] : m.V;
            for (uint32_t ch_l = head_w; ch_l; ch_l = splits.next[ch_l]) {
              const uint32_t cid = ch_l - 1u, off = splits.offsets[cid];
              if (pw_cur < m.V) m.ea_prefetch_r1(pw_cur, splits.hot[cid].a0);
              if (splits.length(cid) >= 2u) {
                __builtin_prefetch(splits.pair_cnt_full.data() + off + 1u, 0, 1);
                __builtin_prefetch(splits.pair_dst.data() + off + 1u, 0, 1);
                __builtin_prefetch(splits.piece_freq.data() + off, 0, 1);
                __builtin_prefetch(splits.prefix_dst.data() + off + 1u, 0, 1);
              }
            }
          }
          auto score_step = [&](auto trace_tag, auto sparse_tag) {
            constexpr bool trace = decltype(trace_tag)::value;
            constexpr int emit_mode = decltype(sparse_tag)::value ? 1 : 0;
            return score_step_fast_loo<trace, emit_mode, H, Cache>(
                stats, ex, ws, i, w, totals, trace ? &step_out : nullptr, max_t, need_up2,
                ccp, cap, base_p, base_count, emit_mode ? node_act.data() : nullptr);
          };
          auto score_with = [&](auto sparse_tag) {
            return need_trace ? score_step(std::true_type{}, sparse_tag) : score_step(std::false_type{}, sparse_tag);
          };
          const Prediction pred = sparse ? score_with(std::true_type{}) : score_with(std::false_type{});
          const bool has_next = (i + 1u < L);
          const uint32_t l_after = std::max(ws.prev_l_leaf, ws.l_rep);
          [[maybe_unused]] doc_cache::QueryOut qout{};
          CachePrefix through;
          if constexpr (Cache) {
            if (i == 0u) {
              orig_path.clear();
              qout.P = pred.p; qout.R_suf = 0.0; qout.K_eff = 1.0; qout.k_0 = 1.0;
              qout.p_glob = std::max(pred.p, kProbFloor);
            } else qout = gated::cache_query_only(cache, doc, i, w, pred.p, pred.b_ref, em_cfg_, em_tab, orig_path, top);
            through = {before.g + qout.g_i, before.u + qout.u_i};
          }
          const double bits = fast_token_bits(Cache ? qout.P : pred.p);
          const auto pos = writer.record(sparse, adj, i, w, prev_w, pred, base_p, base_count, &cap,
                                         Cache ? &qout : nullptr);
          [[maybe_unused]] uint32_t w_active_head = 0u;
          if constexpr (Cache) w_active_head = split_doc.active.head_of(w);
          if (need_trace) {
            eval_right_wins<Cache, H>(
                splits, stats, memo, rw, step_out, ct_before, w, l_after, has_next,
                [&](const CandHot& ch_ev, uint32_t t) __attribute__((always_inline)) {
                  if constexpr (!Cache) return false;
                  else return (cache.longest >= t) && (cache.longest > t || cache.rt.uni_get(ch_ev.a_last) > 0u);
                },
                [&](const RgItem& ev, const Affine& ch_g, [[maybe_unused]] double ch_g_bref, uint32_t t, const StateRef* cut) __attribute__((always_inline)) {
                  double rp = ch_g.direct + ch_g.keep * step_out.tail[t].p;
                  const auto& hot = splits.hot[ev.cid];
                  const uint32_t short_seq[] = {hot.a0, hot.a1, hot.a_last};
                  const uint32_t n = ev.sh + 1u;
                  const uint32_t* seq = n <= 3u ? short_seq : splits.sequence(ev.cid);
                  double raw_ref = 1.0;
                  if (top != UINT32_MAX) rp = raw_after(stats, memo, ct_before, doc, i, hot, seq, 0u, w, Cache ? &raw_ref : nullptr, cut).apply(rp);
                  auto& ds = split_doc.cands[ev.dci];
                  if constexpr (!Cache) {
                    if (rp != pred.p) ds.gain += bits - fast_token_bits(rp);
                    return false;
                  } else {
                    const double rb_ref = ch_g_bref * step_out.tail[t].b_ref * raw_ref;
                    const uint32_t mult = w_active_head ? splits.multiplicity(ev.cid, w) : 0u;
                    const uint64_t dz = uint64_t(ev.sh) * ds.hits, dc = uint64_t(mult) * ds.hits;
                    const double P11 = gated::cache_right_step<true>(
                        cache, doc, i, m.V, w, t, 1u, seq, n, 0u, rp, rb_ref,
                        i + dz, qout.U0 + ds.delta_u, qout.c0 + dc, em_cfg_, em_tab, orig_path, nullptr, 0u, UINT32_MAX, nullptr, top);
                    ds.replace_linear(qout, i, dz);
                    if (P11 != qout.P) ds.gain += bits - fast_token_bits(P11);
                    return mult != 0;
                  }
                });
          }
          if constexpr (Cache) if (i >= 1u) {
            const uint32_t prev_active_head = split_doc.active.head_of(prev_w);
            struct UniFast {
              double pi0[gated::kU0Bins], one_m_pi0[gated::kU0Bins];
              double phi0[gated::kU0Bins], one_m_phi0[gated::kU0Bins];
              void init(const gated::Cfg& cfg, uint32_t b7) {
                const uint32_t b4 = gated::pi0_b_of_b7(b7);
                for (uint32_t b = 0; b < gated::kU0Bins; ++b) {
                  pi0[b] = cfg.p[gated::idx_cache_pi0(b4, b)];
                  one_m_pi0[b] = 1.0 - pi0[b];
                  phi0[b] = b ? cfg.p[gated::idx_cache_phi0(b)] : 0.0;
                  one_m_phi0[b] = 1.0 - phi0[b];
                }
              }
              double operator()(double p_in, uint64_t Z0, uint32_t u, uint64_t c0m) const {
                if (!Z0 || !u) return p_in;
                const uint32_t b = gated::u0_bin_of(Z0, u);
                double q_loc = 0.0;
                if (c0m) {
                  const double unif = fast_inv_count(u);
                  const double exc = (b && c0m > 1u) ? double(c0m - 1u) * fast_inv_count(Z0 - u) : 0.0;
                  q_loc = b ? (phi0[b] * exc + one_m_phi0[b] * unif) : unif;
                }
                return pi0[b] * p_in + one_m_pi0[b] * q_loc;
              }
            } uni_fast;
            if (prev_active_head || w_active_head) uni_fast.init(em_cfg_, qout.b_bin);
            auto replay_split = [&](CacheSplits::Cand& ds, uint32_t mult, const CacheSplits::Active::Entry& ent,
                                    bool has_boundary, uint32_t cb = 0u) __attribute__((always_inline)) {
              const auto& ch = ent.delta;
              const uint32_t t = i - ds.last_pos - 1u, n = ch.len_b();
              const uint64_t dz = uint64_t(n - 1u) * ds.hits, dc = uint64_t(mult) * ds.hits;
              const uint32_t u = qout.U0 + ds.delta_u;
              double p;
              if (t >= top || t > cache.longest) {
                p = uni_fast(pred.p, i + dz, u, qout.c0 + dc);
                const bool once = ds.hits == 1u;
                bool probe = !orig_path.empty() && (!once || (ds.last_pos && doc[ds.last_pos - 1u] == prev_w));
                if (has_boundary) {
                  const bool tail = prev_w == ch.a_last;
                  const auto& tl = split_doc.tails[ent.dci];
                  gated::CacheRow r{};
                  uint32_t recent = 0;
                  if (!orig_path.empty()) {
                    const auto& sg = orig_path.front();
                    r = {sg.Z, sg.U, sg.old_c, bool(sg.hit_last)};
                    recent = sg.ref_pos;
                  }
                  bool row_changed = tail;
                  if (tail) {
                    r.U += tl.extra;
                    r.Z += ds.hits;
                    r.c += cb;
                    if (ds.last_pos + 1u > recent) { recent = ds.last_pos + 1u; r.hit_last = doc[recent] == w; }
                  }
                  const uint32_t moved = tail ? tl.moved : once ? uint32_t(probe) : ch.moved;
                  if (!moved || (r.U == 1u && w != ch.a0)) {
                    probe = false;
                  } else {
                    const bool merged = (w == ch.a0) ? (r.c != 0u) : (ch.has(CacheSplits::Target::kSeenA0) || (tail && tl.seen_a0));
                    r.U -= uint32_t(merged);
                    row_changed |= merged || w == ch.a0;
                    if (w == ch.a0) { r.c += moved; r.hit_last |= doc[recent] == ch.w; }
                    probe = merged || w == ch.a0;
                  }
                  if (ch.at + 1u < n) {
                    row_changed = true;
                    auto add_piece = [&](uint32_t y, bool known) __attribute__((always_inline)) {
                      r.Z += ds.hits;
                      r.U += !known;
                      if (w == y) r.c += ds.hits;
                      if (ds.last_pos >= recent) r.hit_last = w == y;
                    };
                    const uint32_t k0 = ch.at + 1u, y0 = ch.next_piece();
                    if (ch.mult() == 1u && !tail) {
                      add_piece(y0, (moved && y0 == ch.a0) || ch.has(CacheSplits::Target::kSeenNext));
                    } else {
                      auto count = [&](uint32_t y) {
                        const uint32_t ca = orig_path.empty() ? 0u : cache_foll_count(cache, orig_path.front().nid, y);
                        return (!tail || ca) ? ca : cache_foll_from(cache, ch.w, y);
                      };
                      const auto* freq = splits.freq(ds.cid);
                      auto add_at = [&](uint32_t k, uint32_t y) __attribute__((always_inline)) {
                        add_piece(y, (moved && y == ch.a0) || count(y) || (ch.mult() > 1u && freq[k].repeated_pair));
                      };
                      add_at(k0, y0);
                      if (ch.mult() > 1u && k0 + 1u < n) {
                        const uint32_t small[] = {ch.a0, ch.a1_or_next, ch.a_last};
                        const auto* seq = n <= 3u ? small : splits.sequence(ds.cid);
                        for (uint32_t k = k0 + 1u; k < n; ++k) if (seq[k - 1u] == prev_w) add_at(k, seq[k]);
                      }
                    }
                  }
                  // An unmodified depth-1 row reproduces the query's band-0 affine exactly (query applied band 0 iff top >= 1).
                  if (!row_changed && !orig_path.empty() && top >= 1u) p = qout.pi_1 * p + qout.r_1;
                  else if (r.Z) gated::apply_cache_band(p, nullptr, em_tab.suf[qout.b_bin], 0u, r.Z, r.U, r.c, r.hit_last);
                } else if (!probe) {
                  p = qout.pi_1 * p + qout.r_1;
                }
                if (!probe) {
                  p = qout.R_ge2 + qout.K_ge2 * p;
                } else {
                  for (const auto& sg : orig_path) {
                    const uint32_t lo = std::max(sg.d_lo, 1u + uint32_t(has_boundary));
                    if (lo > top) break;
                    if (lo > sg.d_hi) continue;
                    gated::CacheRow r{sg.Z, sg.U, sg.old_c, bool(sg.hit_last)};
                    if (probe) probe = r.rename(w, ch.w, ch.a0, doc[sg.ref_pos], [&](uint32_t tok) {
                      return cache_foll_count(cache, sg.nid, tok);
                    });
                    gated::apply_cache_range(p, nullptr, em_tab.suf[qout.b_bin], lo, std::min(sg.d_hi, top), r.Z, r.U, r.c, r.hit_last);
                    if (sg.d_hi >= top) break;
                  }
                }
              } else {
                const uint32_t small[] = {ch.a0, ch.a1_or_next, ch.a_last};
                const auto* seq = n <= 3u ? small : splits.sequence(ds.cid);
                p = gated::cache_right_step<true>(cache, doc, i, m.V, w, t, 1u, seq, n, 0u,
                    pred.p, pred.b_ref, i + dz, u, qout.c0 + dc, em_cfg_, em_tab, orig_path, nullptr,
                    0u, UINT32_MAX, nullptr, top);
              }
              ds.replace_linear(qout, i, dz);
              if (p != qout.P) ds.gain += bits - fast_token_bits(p);
            };
            const bool novel = orig_path.empty() || !orig_path.front().old_c;
            // An inserted predecessor also changes old followers outside the right window.
            split_doc.active.for_from(prev_active_head, split_doc.cands, split_doc.tails, [&](CacheSplits::Cand& ds, CacheSplits::Active::Entry& ent) {
              using Target = CacheSplits::Target;
              auto& ch = ent.delta;
              auto& tl = split_doc.tails[ent.dci];
              const bool tail = prev_w == ch.a_last;
              uint32_t cb = 0u;
              if (tail) {
                if (tl.n_next == ds.hits) for (uint8_t k = 0; k < tl.n_next; ++k) cb += uint32_t(tl.next4[k] == w);
                else cb = cache_foll_from(cache, ch.w, w);
              }
              const bool want_next = ch.mult() == 1u && !tail && ch.at + 1u < ch.len_b();
              const uint32_t y_next = want_next ? ch.next_piece() : 0u;
              if (!ch.has(Target::kInit)) {
                ch.set(Target::kInit);
                if (!orig_path.empty()) {
                  const uint32_t nid = orig_path.front().nid;
                  const bool seen_a0 = cache_foll_count(cache, nid, ch.a0) != 0u;
                  if (seen_a0) ch.set(Target::kSeenA0);
                  if (want_next && (y_next == ch.a0 ? seen_a0 : cache_foll_count(cache, nid, y_next) != 0u)) ch.set(Target::kSeenNext);
                  if (!tail) ch.moved = cache_foll_count(cache, nid, ch.w);
                }
              }
              if (ds.replayed != i && w != ch.w) {
                const uint32_t mult = w_active_head ? split_doc.multiplicity(splits, ds.cid, ch, w) : 0u;
                replay_split(ds, mult, ent, true, cb);
              }
              if (novel && cb) --tl.extra;
              if (w == ch.a0) ch.set(Target::kSeenA0);
              if (want_next && w == y_next) ch.set(Target::kSeenNext);
              if (!tail && w == ch.w) ++ch.moved;
            });
            split_doc.active.for_from(w_active_head, split_doc.cands, [&](CacheSplits::Cand& ds, const CacheSplits::Active::Entry& ent) {
              const auto& ch = ent.delta;
              bool replayed = ds.replayed == i;
              if (!replayed && !orig_path.empty() && !ch.at) {
                replay_split(ds, ch.mult(), ent, false);
                replayed = true;  // replace_linear() always marks ds.replayed = i
              }
              // Splits have positive net multiplicity (mult >= 1): skip the pre-replay correction once replayed at i,
              // then apply the first-occurrence adjustment directly.
              if (!replayed) {
                const int64_t h = int64_t(ds.hits);
                ds.gain += gated::cache_hit_gain_corr_fn(qout, bits, i, int64_t(ch.mult()) * h, int64_t(ch.len_b() - 1u) * h, ds.delta_u, uni_fast);
              }
              if (!qout.c0) { ds.gain += through.u - ds.cut.u; --ds.delta_u; }
            });
          }
          if (const uint32_t head = head_w) {
            const uint32_t cid_first = head - 1u;
            const uint32_t w_rcs = i ? uint32_t(base_count) : stats.root_continuations(w);
            uint32_t rw_vi = UINT32_MAX;
            const bool alive = live_ref_vi(stats, ex, ref_of(splits.hot[cid_first].rw_node), &rw_vi).valid();
            const uint32_t doc_occ = rw_vi != UINT32_MAX ? ex.nodes[rw_vi].occ_e : 0u;
            const bool left_base_ok = i && cur_cache.n && cur_cache.n < CurStepCache::kCapacity &&
                ((cur_cache.complete && ct_before.l2 >= top) ||
                 (cur_cache.s[0].v == ct_before.v3 && cur_cache.s[0].k == ct_before.l2));
            [[maybe_unused]] const uint32_t h_src = Cache ? qout.c0 : 0u;
            [[maybe_unused]] doc_cache::TrieCursor by_source;
            if constexpr (Cache) src_refs.clear();
            // Pair2 has no exclusion node and can occur twice in one document.
            uint32_t dci = doc_occ == 1u ? uint32_t(split_doc.cands.size()) : doc_group_start(split_doc.index, w, split_doc.cands.size());
            for (uint32_t ch_l = head; ch_l; ch_l = splits.next[ch_l], ++dci) {
              const uint32_t cid = ch_l - 1u;
              const CandHot& ch_c = splits.hot[cid];
              const uint32_t len_b = ch_c.len_b, sh = len_b - 1u;
              if (dci == split_doc.cands.size()) split_doc.cands.emplace_back().cid = cid;
              auto& ds = split_doc.cands[dci];
              ++ds.hits;
              ds.covered_den.add(pos.rho);
              ds.doc0_hit |= i == 0u;
              push_right_win(splits, stats, ex, cid, w, rw_vi, alive, sh, dci, l_after, has_next, Cache, rw);
              const uint32_t* seq = splits.sequence(cid);
              const uint64_t total = base_tot_for_cand(ch_c, alive, totals.continuations);
              const bool first_hit = ds.hits == 1u;
              const bool short_split = del_score_split<Cache>(
                  stats, ct_before, i, splits, cid, alive, w_rcs, {totals.tokens, total}, prev_w,
                  left_base_ok ? &cur_cache : nullptr, pred, base_p, match,
                  doc_occ > 1u ? inner.get(dci, first_hit, len_b, L) : nullptr, first_hit, doc, memo);
              if constexpr (!Cache) {
                const double gain = bits - prob_prod_bits(match.preds, len_b);
                if (short_split) pending[len_b - 2u].push(len_b == 2u ? 64u : 32u, dci, gain, split_doc);
                else ds.gain += gain;
              } else {
                if (!h_src) split_doc.tails.emplace_back();
                split_doc.tails[dci].observe(cache, w, ch_c.a0, ch_c.a_last, prev_w, has_next ? doc[i + 1u] : kNone32);
                const auto* freq = splits.freq(cid);
                auto hit_at = [&](size_t k) -> gated::GenMatchPath::Hit {
                  if (!k) return {h_src, ds.last_pos};
                  const auto& sg = orig_path[k - 1u];
                  if (!sg.old_c || sg.hit_last) return {sg.old_c, sg.ref_pos};
                  // If w is not the last follower of h, its last occurrence after h already has a successor.
                  if (src_refs.empty()) by_source.step(cache, doc, 1u, 1u, w);
                  while (src_refs.size() < k) {
                    const auto& s = orig_path[src_refs.size()];
                    const auto nid = by_source.step(cache, doc, s.d_lo + 1u, s.d_hi + 1u, doc[i - s.d_lo]);
                    src_refs.push_back(cache.pat.nodes[nid - 1u].ref_pos - 1u);
                  }
                  return {sg.old_c, src_refs[k - 1u]};
                };
                auto prefix = ds.begin_block(sh, i, qout.U0, before);
                for (uint32_t j = 0; j < len_b; ++j) {
                  const uint64_t count = cache.rt.uni_get(seq[j]) + freq[j].added(h_src);
                  const double p = gated::cache_replace_step<true>(
                      cache, doc, i, m.V, w, 1u, seq, len_b, j, true, hit_at, match.preds[j].p, match.preds[j].b_ref,
                      prefix.Z, prefix.U, count, em_cfg_, em_tab, orig_path, j && freq[j - 1u].total == 1u,
                      0u, nullptr, UINT32_MAX, top);
                  prefix.score(p, count);
                }
                ds.gain += bits - prefix.cost;
                if (first_hit) ds.delta_u = int32_t(prefix.U) - int32_t(qout.U0) - 1;
                ds.cut = through;
                ds.last_pos = i;
                if (first_hit) split_doc.activate(dci, w, seq, len_b, freq);
              }
            }
          }
          if (__builtin_expect(has_gen, 0)) {
            auto edits_for = [&](uint32_t gid) -> const GenEdits* {
              return (top != UINT32_MAX && !gen.edits[gid].starts.empty()) ? &gen.edits[gid] : nullptr;
            };
            auto match_cost = [&](const GenRuleMeta& gm, GenCand& gs, [[maybe_unused]] uint32_t dci, bool consec) {
              if (gs.hits == 1u) {
                if (top == UINT32_MAX) gs.fold = gen_fold(stats, gm, totals);
                else gen_local_begin(stats, gen, gm, gs.gid, d, totals, gs.local, gs.fold);
              }
              if (!gm.full_local)
                gen_score_match(stats, gen_cont_cursor(ct_before, gm, consec), i, gm, gs.fold, totals.tokens, consec, match);
              if (const GenEdits* ed = edits_for(gs.gid)) {
                gs.local.start = ed->starts[gs.local.hit++];
                for (uint32_t j = 0; j < gm.q; ++j)
                  match.preds[j] = gen_local_score(stats, gm, gs.fold, *ed, gs.local, j, match.preds[j]);
              }
              if constexpr (!Cache) return prob_prod_bits(match.preds, gm.q);
              else {
                if (gm.leader == gs.gid) gen_history.observe(doc, i, gs.match_root, orig_path, prev_matches);
                uint32_t unseen = 0u;
                if (gs.hits == 1u) for (uint32_t ti = 0; ti < gm.n_freq; ++ti) {
                  const auto [tk, net, n_src] = gm.freq[ti];
                  if (n_src && cache.rt.uni_get(tk) == 0u) ++unseen;
                  if (net) gen_active.push(tk, dci, net);
                }
                const uint32_t gh = gs.hits - 1u;
                const bool all_matched = gm.first_mult == 1u && qout.c0 == gh;
                auto prefix = gs.begin_block(gm.shift(), i, qout.U0, before);
                for (uint32_t j = 0; j < gm.q; ++j) {
                  const uint32_t piece = gm.dst[j];
                  const auto& f = gm.dst_freq[j];
                  const int64_t old = piece < m.V ? cache.rt.uni_get(piece) : 0u;
                  const uint64_t count = uint64_t(std::max<int64_t>(0, old + int64_t(f.net) * gh + f.prev));
                  const double p = gated::cache_replace_step(
                      cache, doc, i, m.V, gm.src[0], gm.p, gm.dst, gm.q, j, all_matched,
                      [&](size_t k) { return prev_matches.get(k); }, match.preds[j].p, match.preds[j].b_ref,
                      prefix.Z, prefix.U, count, em_cfg_, em_tab, orig_path, false, gm.shared_head, gm.subseq, j < gm.p ? gm.src[j] : UINT32_MAX, top);
                  prefix.score(p, count);
                }
                if (!gh) gs.delta_u = int32_t(prefix.U) - int32_t(qout.U0) - int32_t(unseen);
                return prefix.cost;
              }
            };
            auto score_cache_right = [&](const GenRuleMeta& gm, auto& gs, uint32_t t, const Prediction& rp, bool& survives) {
              uint64_t Z = i, c = qout.c0;
              uint32_t U = qout.U0;
              if (gm.expansion) {
                Z += uint64_t(gm.q - 1u) * gs.hits;
                c += uint64_t(gm.freq_of(w).net) * gs.hits;
                U += gs.delta_u;
                gs.replace_linear(qout, i, Z - i);
              }
              const double P11 = gated::cache_right_step(
                  cache, doc, i, m.V, w, t, gm.p, gm.dst, gm.q, gm.shared_tail,
                  rp.p, rp.b_ref, Z, U, c, em_cfg_, em_tab, orig_path, &survives,
                  gm.shared_head, gm.q < gm.p ? gm.src[gm.q] : UINT32_MAX, gm.subseq, top);
              if (P11 != qout.P) gs.gain += bits - fast_token_bits(P11);
            };
            auto score_right = [&](const GenRuleMeta& gm, GenCand& gs, uint32_t t, bool local_count) {
              bool dst_survives = false;
              Prediction rp{};
              if (!gm.full_local)
                rp = gen_score_right(stats, gen_cont_cursor(ct_before, gm, true), i, t, gm, gs.fold, doc,
                                     dst_survives, gs.live_depth, uint32_t(base_count), local_count);
              if (const GenEdits* ed = edits_for(gs.gid))
                rp = gen_local_score(stats, gm, gs.fold, *ed, gs.local, gm.q + t, rp);
              if constexpr (Cache) score_cache_right(gm, gs, t, rp, dst_survives);
              else if (rp.p != pred.p) gs.gain += bits - fast_token_bits(rp.p);
              return has_next && t + 1u < H && (Cache || t + 1u < top) &&
                  (top != UINT32_MAX || gm.q >= 2u || dst_survives || l_after > t + 1u || (Cache && cache.longest > t + 1u));
            };
            gen_doc.advance(i, bits, pos, through, match_cost, score_right);
            if constexpr (Cache) if (i) {
              bool survives = false;
              auto replay_expansion = [&](GenCand& gs) {
                if (i >= gs.last_end && gs.replayed != i) {
                  const auto& gm = gen.meta[gs.gid];
                  if (gm.expansion) score_cache_right(gm, gs, i - gs.last_end, pred, survives);
                }
              };
              if (!gen.head1.empty()) gen_active.for_token(prev_w, gen_doc.cands,
                  [&](GenCand& gs, const ActiveByToken<int32_t>::Entry&) { replay_expansion(gs); });
              gen_active.for_token(w, gen_doc.cands, [&](GenCand& gs, const ActiveByToken<int32_t>::Entry& ent) {
                if (i < gs.last_end) return;
                replay_expansion(gs);
                gs.hit_correction(qout, em_cfg_, bits, i, ent.delta, gen.meta[gs.gid].shift(), through.u);
              });
            }
          }
          if constexpr (Cache) {
            before = through;
            if (has_next) {
              if (i) cache.update_from_path(doc, i, w, orig_path, qout.next_longest);
              else cache.observe_first(w);
            }
          }
          prev_w = w;
        }
        if constexpr (!Cache) for (auto& q : pending) q.drain(split_doc);
        save_doc_stats();
        for (auto& ds : split_doc.cands) {
          if constexpr (Cache) ds.close_interval(splits.shift(ds.cid), ds.hits, before);
          writer.finish_split(adj, doc[0], ds);
        }
        if (__builtin_expect(has_gen, 0)) gen_doc.finish_doc(ctx, adj, before);
      };
      scan_docs(ctx, schedule, use_cached_rep, ex, process_doc);
      writer.flush();
    });
  }

  std::vector<uint8_t> run(const std::vector<const Rule*>& rules, bool use_cache, double* out_gains, size_t batch_size) const {
    LooCtx ctx(*this, rules, use_cache, batch_size);
    if (!prepare_candidates(ctx)) return {};
    prepare_gen_edits(ctx);
    std::vector<uint8_t> replay(rules.size());
    scan_corpus(ctx, out_gains, replay);
    accumulate_global_adjoint(ctx);
    finalize_gains(ctx, out_gains, use_cache, replay);
    m.clear_edge_accel();
    return replay;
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

  std::vector<size_t> by_frequency(const std::vector<uint8_t>& replay) const {
    std::vector<size_t> order;
    for (size_t i = 0; i < unique.size(); ++i) if (replay.empty() || replay[i]) order.push_back(i);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return occurrences[a] > occurrences[b]; });
    return order;
  }
};

#ifdef AG_PART
#if AG_PART != 1
extern template struct CompactModel<uint32_t>;
extern template std::unique_ptr<CompactModel<uint32_t>> build_model<uint32_t>(const Documents&, uint32_t, int, bool*, bool);
#endif
#if AG_PART != 2
extern template struct CompactModel<uint64_t>;
extern template std::unique_ptr<CompactModel<uint64_t>> build_model<uint64_t>(const Documents&, uint32_t, int, bool*, bool);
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
template std::unique_ptr<CompactModel<uint32_t>> build_model<uint32_t>(const Documents&, uint32_t, int, bool*, bool);
#elif AG_PART == 2
template struct CompactModel<uint64_t>;
template std::unique_ptr<CompactModel<uint64_t>> build_model<uint64_t>(const Documents&, uint32_t, int, bool*, bool);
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
                                              bool lightweight = false) {
  if (!vocab_size || vocab_size > kMaxVocab) throw std::invalid_argument("invalid vocabulary size");
  const int nt = clamp_threads(n_threads);
  if (!docs.valid(vocab_size, nt)) throw std::invalid_argument("token exceeds vocabulary");
  if (!force_64bit_env() && docs.total() <= SIZE_MAX - docs.size() - 1 && docs.total() + docs.size() + 1 <= kNarrowLengthMax) {
    bool overflow = false;
    if (auto m = build_model<uint32_t>(docs, vocab_size, nt, &overflow, lightweight)) return m;
    if (!overflow) throw std::runtime_error("failed to build model");
  }
  if (auto m = build_model<uint64_t>(docs, vocab_size, nt, nullptr, lightweight)) return m;
  throw std::runtime_error("failed to build 64-bit model");
}

inline std::unique_ptr<ModelBase> load_model_dispatch(const char* path, int n_threads, bool verify = false) {
  auto req = [](bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); };
  MMapFile mf;
  req(mf.open(path), "failed to open model file");
  req(mf.size >= sizeof(ModelHeader), "truncated ANYGRAM2 header");
  ModelHeader hdr{};
  std::memcpy(&hdr, mf.addr, sizeof(hdr));
  req(std::memcmp(hdr.magic, kModelMagic, 8) == 0, "invalid ANYGRAM2 magic");
  req(hdr.version == kModelVersion, "unsupported ANYGRAM2 version; refit the model");
  req(hdr.schema_tag == gated::kSchemaTag, "incompatible ANYGRAM2 parameter schema (expected F408); refit the model");
  req(!hdr.reserved64[0] && !hdr.reserved64[1], "invalid ANYGRAM2 reserved fields");
  constexpr uint8_t known_flags = kFlagHasFlat24 | kFlagHasChecksum | kFlagHasColdNodes;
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
  if (verify) {
    req((hdr.flags & kFlagHasChecksum) != 0, "missing ANYGRAM2 checksum");
    const size_t data_len = mf.size - sizeof(ModelHeader);
    const ByteSeg seg{0ULL, mf.addr + sizeof(ModelHeader), data_len};
    req(hash_model_parallel(hdr, &seg, data_len ? 1u : 0u, data_len, clamp_threads(n_threads)) == hdr.checksum, "ANYGRAM2 checksum mismatch");
  }
  const uint64_t max_idx = (hdr.idx_bytes == 4) ? uint64_t(UINT32_MAX) : (1ULL << 40);
  req(hdr.n_states >= 1 && hdr.n_states <= max_idx, "invalid ANYGRAM2 state count");
  req(hdr.n_pair2 <= max_idx && hdr.corpus_len <= max_idx && hdr.n_docs <= max_idx, "invalid ANYGRAM2 table dimensions");
  req(hdr.n_states <= max_idx - hdr.n_pair2 && (hdr.n_states + hdr.n_pair2) <= max_idx - hdr.corpus_len, "ANYGRAM2 index overflow");
  if (hdr.idx_bytes == 4) {
    req(hdr.n_states <= (1ULL << 31), "invalid ANYGRAM2 32-bit state count");
    req(hdr.corpus_len <= kNarrowLengthMax, "ANYGRAM2 narrow stream too long");
  }
  const uint64_t max_dst_hdr = hdr.n_states + hdr.n_pair2 + hdr.corpus_len;
  req(edge_mode_fits(static_cast<EdgeMode>(hdr.edge_mode), hdr.V, max_dst_hdr), "ANYGRAM2 edge mode capacity exceeded");
  if (hdr.corpus_len == 0) req(hdr.n_states == 1 && hdr.n_pair2 == 0 && hdr.total_tokens == 0 && hdr.tot_c1 == 0, "invalid empty ANYGRAM2 header");
  else req(hdr.n_docs >= 1 && hdr.total_tokens <= hdr.corpus_len && (hdr.corpus_len - hdr.total_tokens) == hdr.n_docs + 1, "inconsistent ANYGRAM2 corpus dimensions");
  std::unique_ptr<ModelBase> m = hdr.idx_bytes == 4 ? std::unique_ptr<ModelBase>(CompactModel<uint32_t>::load_from_mmap(std::move(mf), hdr, n_threads, verify))
                                                    : std::unique_ptr<ModelBase>(CompactModel<uint64_t>::load_from_mmap(std::move(mf), hdr, n_threads, verify));
  req(bool(m), "corrupted or truncated ANYGRAM2 file");
  return m;
}

inline std::unique_ptr<ModelBase> fit_joint(const Documents& docs, uint32_t vocab_size, int threads,
                                            bool keep_transient_rep = false, bool base_only_stats = false) {
  auto m = build_index(docs, vocab_size, threads);
  m->cfg_.p = m->solve_joint(base_only_stats);
  if (!keep_transient_rep) m->release_transient_rep();
  m->install_base();
  return m;
}

struct Session {
  struct FittedState { std::unique_ptr<ModelBase> model; };
  struct PendingWords { BigVec<Word> flat_words; BigVec<Id> doc_lens; };
  static constexpr size_t kWorkGrain = 16384;
  Word vocab = 0;
  int threads = 1;
  std::variant<FittedState, PendingWords> state;
  std::mutex scores_mu, gains_mu;
  std::unordered_map<uint64_t, double> scores;
  Session(const Word* x, const Id* lengths, size_t n, Word v, int64_t nt, bool keep_transient_rep = false, bool base_only_stats = false)
      : vocab(v), threads(clamp_threads(nt)),
        state(FittedState{fit_joint(Documents(x, lengths, n), v, threads, keep_transient_rep, base_only_stats)}) {}
  explicit Session(std::unique_ptr<ModelBase> loaded)
      : vocab(loaded->V), threads(loaded->threads), state(FittedState{std::move(loaded)}) {}
  void save(const char* path) { if (!fitted().save_model(path)) throw std::runtime_error("failed to save ANYGRAM2 model"); }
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
    // The unbounded LOO walk and the finite-order walk reduce losses in different orders.
    const uint64_t key_order = order > model.max_doc_len ? model.max_doc_len + 1 : order;
    const uint64_t key = 4 * key_order + (use_cache ? 2ULL : 0ULL) + uint64_t(loo);
    { std::lock_guard<std::mutex> lk(scores_mu); if (auto it = scores.find(key); it != scores.end()) return it->second; }
    const double val = model.em_tree_train_bits(order, loo, use_cache);
    std::lock_guard<std::mutex> lk(scores_mu);
    return scores.emplace(key, val).first->second;
  }
  // Same-length rewrite of pending (unfitted) words: record hits into an atomic bitmap (adjacent docs may share
  // a word), then overwrite matches serially once every worker has finished.
  static size_t apply_pending_eq(Documents& docs, Word* src, const Rule& rule, int threads) {
    ZeroBuf<uint64_t> matches;
    matches.alloc_zero((docs.total() + 63) >> 6);
    parallel_for(docs.size(), threads, [&](size_t lo, size_t hi, int) {
      for (size_t d = lo; d < hi; ++d) {
        if (docs.lens[d] < rule.from.len) continue;
        rule.scan_slice(docs[d], docs.lens[d], [&](size_t, size_t pos, bool hit) {
          if (!hit) return;
          const size_t p = docs.offsets[d] + pos;
          __atomic_fetch_or(&matches[p >> 6], 1ULL << (p & 63), __ATOMIC_RELAXED);
        });
      }
    });
    size_t hits = 0;
    for (size_t i = 0; i < matches.size(); ++i)
      for (uint64_t b = matches[i]; b; b &= b - 1) { std::copy(rule.to.begin(), rule.to.end(), src + (i << 6) + ctz64(b)); ++hits; }
    return hits;
  }
  size_t apply(const Rule& rule) {
    const bool change = !(rule.from == rule.to);
    if (auto* fit = std::get_if<FittedState>(&state)) {
      auto& m = *fit->model;
      const uint64_t occurrences = m.match_count(rule.from.ptr, rule.from.len);
      if (!occurrences) return 0;
      if (!change) return m.nonoverlapping_count(rule, occurrences);
      PendingWords pend;
      const size_t hits = m.rewrite_flat(rule, true, pend.flat_words, pend.doc_lens);
      if (!hits) return 0;
      std::lock_guard<std::mutex> lk(scores_mu);
      state = std::move(pend);
      scores.clear();
      vocab = rule.new_vocab;
      return hits;
    }
    auto& pend = std::get<PendingWords>(state);
    Word* src = pend.flat_words.data();
    Documents docs(src, pend.doc_lens.data(), pend.doc_lens.size());
    PendingWords next;
    size_t hits;
    if (change && rule.from.len == rule.to.len) hits = apply_pending_eq(docs, src, rule, threads);
    else {
      hits = rule.rewrite(docs.offsets.data(), docs.size(), 0, threads, change, next.flat_words, next.doc_lens,
                          [&](size_t beg, size_t, auto&, auto&& fn) { return fn(src + beg); });
      if (change && hits) pend = std::move(next);
    }
    if (change && hits) vocab = rule.new_vocab;
    return hits;
  }
  // Rules Turbo can evaluate; for finite orders (beyond ordinary splits), split into EditBudget-bounded blocks.
  void plan_turbo(const ModelBase& base, const Batch& batch, Id order, std::vector<const Rule*>& active, std::vector<size_t>& cuts) const {
    const size_t n = batch.unique.size();
    active.reserve(n);
    uint64_t used = 0;
    for (size_t i = 0; i < n; ++i) {
      const Rule& r = *batch.unique[i];
      if (r.from.len > Rule::kMaxFastLength || r.to.len > Rule::kMaxFastLength) continue;
      // Added counts must fit signed row deltas, even if all pieces are identical.
      const uint64_t hits = std::min<uint64_t>(batch.occurrences[i], base.total_tokens / r.from.len);
      if (hits > INT32_MAX / r.to.len) continue;
      if (order && !r.ordinary_split(vocab)) {
        auto cost = EditBudget::cost(base, r, hits, order - 1u);
        if (cost == UINT64_MAX && r.can_overlap())
          cost = EditBudget::cost(base, r, base.nonoverlapping_count(r, batch.occurrences[i]), order - 1u);
        if (cost == UINT64_MAX) continue;
        if (used && used + cost > EditBudget::kBlock) { cuts.push_back(active.size()); used = 0; }
        used += cost;
      }
      active.push_back(&r);
    }
  }
  template <class CM> void run_turbo(CM& cm, Id order, bool use_cache, const Batch& batch, std::vector<const Rule*>& active,
                                     std::vector<size_t>& cuts, std::vector<double>& gains, std::vector<uint8_t>& replay) {
    using Engine = PerturbTurboEngine<typename CM::Index>;
    if (active.empty()) return;
    if (order && (active.size() < 2 || cm.stream_len() <= kWorkGrain / active.size())) return;
    if (!Engine::can_run_turbo(cm, active)) return;
    std::lock_guard<std::mutex> glk(gains_mu);
    if (order) cm.prepare_em_tree_query(order, order, false);
    Engine engine(cm, order);
    const size_t m = active.size();
    cuts.push_back(m);
    const bool single = (cuts.size() == 1);
    if (!single) replay.assign(m, 1);
    std::vector<const Rule*> part;
    size_t start = 0;
    for (size_t end : cuts) {
      part.assign(active.begin() + start, active.begin() + end);
      auto flags = engine.run(part, use_cache, gains.data() + 1 + start, m);
      if (single) replay = std::move(flags);
      else std::copy(flags.begin(), flags.end(), replay.begin() + start);
      start = end;
    }
    if (replay.empty() || m == batch.unique.size()) return;
    // Expand back to all unique rules in reverse so unread compact scores remain intact.
    const auto& uniq = batch.unique;
    const size_t n = uniq.size();
    replay.resize(n);
    for (size_t i = n, j = m; i-- > 0;) { if (!j || uniq[i] != active[j - 1]) replay[i] = 1; else { gains[i + 1] = gains[j]; replay[i] = replay[--j]; } }
  }
  // Exact order-1 LOO recount from the rewritten corpus alone (order 1 never touches the suffix index).
  static double order1_loo_bits(const Word* tokens, const Id* lens, size_t n_docs, uint32_t vocab,
                                bool use_cache, const gated::Cfg& cfg, int n_threads) {
    std::vector<size_t> off(n_docs + 1, 0);
    uint64_t total = 0;
    uint32_t max_len = 0;
    for (size_t d = 0; d < n_docs; ++d) { total += lens[d]; off[d + 1] = size_t(total); max_len = std::max(max_len, lens[d]); }
    if (!n_docs || !total) return 0.0;
    const bool use_cache_eff = use_cache && max_len > 1u;
    std::vector<uint64_t> occ(vocab, 0);
    for (size_t t = 0; t < size_t(total); ++t) if (tokens[t] < vocab) ++occ[tokens[t]];
    std::vector<double> losses(n_docs, 0.0);
    parallel_for(n_docs, n_threads, [&](size_t lo, size_t hi, int) {
      doc_cache::State cs;
      if (use_cache_eff) cs.init(vocab);
      doc_cache::RootTable cnt;
      cnt.init(vocab);
      std::vector<double> b_of(vocab);
      auto emp = [&](uint32_t w, uint64_t fold) {
        const uint64_t lost = cnt.uni_get(w), c = occ[w];
        return empirical_base_v(c > lost ? double(c - lost) : 0.0, double(fold), vocab);
      };
      for (size_t d = lo; d < hi; ++d) {
        const uint32_t Le = lens[d];
        if (!Le) continue;
        const Word* doc = tokens + off[d];
        cnt.clear();
        bool ok = true;
        for (uint32_t i = 0; i < Le && ok; ++i) { if (doc[i] >= vocab) ok = false; else cnt.uni_get_and_inc(doc[i]); }
        if (!ok) { losses[d] = -1.0; continue; }
        const uint64_t fold = total > Le ? total - Le : 0;
        double sum = token_bits(emp(doc[0], fold));
        if (Le > 1u) {
          if (!use_cache_eff) {
            cnt.for_each_uni([&](uint32_t w, uint32_t) { b_of[w] = token_bits(emp(w, fold)); });
            for (uint32_t i = 1u; i < Le; ++i) sum += b_of[doc[i]];
          } else {
            cs.reset();
            cs.observe_first(doc[0]);
            for (uint32_t i = 1u; i < Le; ++i) {
              const uint32_t w = doc[i];
              const double q0 = emp(w, fold);
              const uint32_t U0 = cs.rt.distinct(), c0 = cs.rt.uni_get_and_inc(w);
              sum += token_bits(gated::cache_uni_step<true>(q0, cfg, 0u, i, U0, c0));
            }
          }
        }
        losses[d] = sum;
      }
    });
    return CompactModel<uint32_t>::sum_doc_bits(losses);
  }

  void refit_schedule(ModelBase& base, const Batch& batch, const std::vector<size_t>& schedule, Id order,
                      bool use_cache, bool exact, std::vector<double>& gains) {
    const double before = training(order, true, use_cache);
    const size_t stream = base.stream_len();
    const size_t mem_cap = std::max<size_t>(1, (size_t(2) << 30) / 64 / std::max<size_t>(1, stream));
    const size_t lanes = std::min({schedule.size(), mem_cap, size_t(threads)});
    // Nested pool calls run serially. Give large refits the pool if rules alone would leave half of it idle.
    const size_t outer = lanes * 2 <= size_t(threads) && stream >= size_t(threads) * kWorkGrain ? 1 : lanes;
    const int inner = outer == 1 ? threads : 1;
    std::atomic<size_t> next{0};
    parallel_for(outer, int(outer), [&](size_t, size_t, int) {
      BigVec<Word> wf; BigVec<Id> wl;
      for (size_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < schedule.size(); ) {
        const size_t i = schedule[k];
        const Rule& rule = *batch.unique[i];
        if (!base.rewrite_flat(rule, true, wf, wl)) continue;
        if (order == 1u && (!exact || !use_cache)) {
          gains[i + 1] = before - order1_loo_bits(wf.data(), wl.data(), wl.size(), rule.new_vocab, use_cache, base.cfg_, inner);
          continue;
        }
        Documents docs(wf.data(), wl.data(), wl.size());
        auto refit = exact ? fit_joint(docs, rule.new_vocab, inner) : build_index(docs, rule.new_vocab, inner, true);
        gains[i + 1] = before - refit->em_tree_train_bits(order, true, use_cache, exact ? nullptr : &base.cfg_);
      }
    });
  }
  void delta_bits(const std::vector<Rule>& rules, Id order, bool use_cache, bool exact, double* out) {
    if (rules.empty()) return;
    auto& base = fitted();
    const Batch batch(rules, base);
    if (batch.unique.empty()) { std::fill_n(out, rules.size(), 0.0); return; }
    const size_t n = batch.unique.size();
    std::vector<double> gains(n + 1, 0.0);
    auto* m32 = dynamic_cast<CompactModel<uint32_t>*>(&base);
    auto* m64 = m32 ? nullptr : dynamic_cast<CompactModel<uint64_t>*>(&base);
    if (!m32 && !m64) throw std::logic_error("unsupported model index width");
    const bool empty_fold = base.total_tokens == base.max_doc_len && order && (!exact || order == 1);
    if (!use_cache && empty_fold) {
      steal_chunks(n, 32, threads, [&](size_t i, int) { gains[i + 1] = Empirical::uniform_gain(base, *batch.unique[i], batch.occurrences[i]); });
    } else {
      std::vector<uint8_t> replay;
      if (!exact && (!order || (order >= 2 && n > 1)) && base.total_tokens && base.stream_len() >= 4) {
        std::vector<const Rule*> active;
        std::vector<size_t> cuts;
        plan_turbo(base, batch, order, active, cuts);
        auto run = [&](auto& cm) { run_turbo(cm, order, use_cache, batch, active, cuts, gains, replay); };
        if (m32) run(*m32); else run(*m64);
      }
      const auto schedule = batch.by_frequency(replay);
      if (!schedule.empty()) refit_schedule(base, batch, schedule, order, use_cache, exact, gains);
      if (!exact && (!schedule.empty() || !replay.empty())) ag_trim_heap();
    }
    // Emit delta_bits = after - before (negative means fewer bits / better); canonicalize -0.0 to +0.0.
    for (size_t i = 0; i < batch.slot.size(); ++i) { const double delta = -gains[batch.slot[i]]; out[i] = (delta == 0.0) ? 0.0 : delta; }
  }
};

inline bool valid_loo(double threshold) { return std::isfinite(threshold) && threshold <= 1.0; }
inline void require(bool ok, const char* msg = "null pointer argument") { if (!ok) throw std::invalid_argument(msg); }
inline bool span_ok(const void* p, size_t len) { return len == 0 || p != nullptr; }
inline std::string& abi_error() { static thread_local std::string error; return error; }
inline void check_token_buffer(const uint32_t* x, const uint32_t* lengths, size_t n) {
  require(!(lengths && n && !x && std::any_of(lengths, lengths + n, [](uint32_t l) { return l > 0; })), "null token buffer");
}
template <class F> const char* checked(F&& f) noexcept {
  try { f(); return nullptr; } catch (const std::exception& e) { auto& err = abi_error(); err = e.what(); return err.c_str(); }
}
template <class F> const char* checked_session(Session* s, F&& f) noexcept { return checked([&] { require(s != nullptr); f(*s); }); }
template <class F> const char* checked_out(const void* out, Session* s, F&& f) noexcept {
  return checked_session(s, [&](Session& ss) { require(out != nullptr); f(ss.fitted()); });
}
template <class Build> std::vector<Rule> build_rules(size_t nr, Build&& build) {
  std::vector<Rule> rules;
  rules.reserve(nr);
  for (size_t i = 0; i < nr; ++i) build(i, rules);
  return rules;
}
#endif  // !defined(AG_PART) || AG_PART == 4
}  // namespace ag

#if !defined(AG_PART) || AG_PART == 4
extern "C" {

AG_API const char* ag_new(const uint32_t* x, const uint32_t* lengths, size_t n, uint32_t v, unsigned threads, ag::Session** result) {
  return ag::checked([&] { ag::require(result && ag::span_ok(lengths, n)); ag::check_token_buffer(x, lengths, n); *result = new ag::Session(x, lengths, n, v, threads); });
}
AG_API void ag_free(void* handle) { delete static_cast<ag::Session*>(handle); }
AG_API const char* ag_bits(ag::Session* s, const uint32_t* x, const uint32_t* lengths, size_t n,
                           uint32_t order, double loo, bool use_cache, double* output, double* total) {
  return ag::checked_session(s, [&](ag::Session& ss) {
    ag::require(total != nullptr);
    ag::require(ag::valid_loo(loo), "invalid loo threshold");
    ag::check_token_buffer(x, lengths, n);
    if (lengths) { *total = ss.fitted().em_tree_eval_bits(x, lengths, n, order, loo, use_cache, output); return; }
    ag::require(!(n || x || output), "missing document lengths");
    *total = ss.training(order, loo >= 0, use_cache);
  });
}
AG_API const char* ag_next_probs(ag::Session* s, const uint32_t* prefix, size_t prefix_len, uint32_t order, bool use_cache, double* out_probs) {
  return ag::checked_session(s, [&](ag::Session& ss) {
    ag::require(out_probs && ag::span_ok(prefix, prefix_len));
    ss.fitted().em_tree_next_probs(prefix, prefix_len, order, use_cache, out_probs);
  });
}
AG_API const char* ag_generate(ag::Session* s, const uint32_t* prefix, size_t prefix_len, size_t max_tokens, uint32_t order,
                               double temperature, int64_t eos_token, uint64_t seed, bool use_cache, uint32_t* out_tokens, size_t* out_len) {
  return ag::checked_session(s, [&](ag::Session& ss) {
    ag::require(out_len && ag::span_ok(prefix, prefix_len) && ag::span_ok(out_tokens, max_tokens));
    *out_len = ss.fitted().em_tree_generate(prefix, prefix_len, max_tokens, order, temperature, eos_token, seed, use_cache, out_tokens);
  });
}
AG_API const char* ag_base_params(ag::Session* s, double* out) {
  return ag::checked_out(out, s, [&](ag::ModelBase& m) {
    for (size_t k = 2; k <= ag::Discounts::k_ord; ++k) for (size_t b = 0; b < ag::Discounts::n_bins; ++b)
      std::copy_n(m.discounts.at(k, b).begin(), 3, out + ag::Discounts::pidx(k, b, 0));
  });
}
AG_API size_t ag_num_base_params() { return ag::Discounts::n_param; }
AG_API const char* ag_cache_params(ag::Session* s, double* out) {
  return ag::checked_out(out, s, [&](ag::ModelBase& m) { std::copy_n(m.cfg_.p.data() + ag::gated::kCacheOff, ag::gated::kCacheNP, out); });
}
AG_API size_t ag_num_cache_params() { return ag::gated::kCacheNP; }
AG_API const char* ag_replace(ag::Session* s, const uint32_t* a, size_t n, const uint32_t* b, size_t m, size_t* hits) {
  return ag::checked_session(s, [&](ag::Session& ss) { ag::require(hits && ag::span_ok(a, n) && ag::span_ok(b, m)); *hits = ss.apply(ag::Rule(a, n, b, m, ss.vocab)); });
}
AG_API const char* ag_delta_bits(ag::Session* s, const uint32_t* ids, const uint32_t* offsets,
                                 size_t nr, uint32_t order, bool use_cache, bool exact, double* out) {
  return ag::checked_session(s, [&](ag::Session& ss) {
    ag::require(ag::span_ok(ids, nr) && ag::span_ok(offsets, nr) && ag::span_ok(out, nr));
    ag::require(nr <= UINT32_MAX / 2, "too many replacement rules");
    ag::require(nr == 0 || offsets[0] == 0, "invalid replacement offsets");
    auto rules = ag::build_rules(nr, [&](size_t i, std::vector<ag::Rule>& v) {
      const auto* p = offsets + 2 * i;
      ag::require(p[0] < p[1] && p[1] < p[2], "invalid replacement offsets");
      v.emplace_back(ids + p[0], p[1] - p[0], ids + p[1], p[2] - p[1], ss.vocab);
    });
    ss.delta_bits(rules, order, use_cache, exact, out);
  });
}
AG_API const char* ag_set_threads(ag::Session* s, uint32_t n_threads) {
  return ag::checked([&] {
    ag::require(s && n_threads, "invalid thread arguments");
    s->threads = ag::clamp_threads(n_threads);
    if (auto* fit = std::get_if<ag::Session::FittedState>(&s->state)) fit->model->threads = s->threads;
  });
}
AG_API const char* ag_save(ag::Session* s, const char* path) { return ag::checked([&] { ag::require(s && path && *path, "invalid save arguments"); s->save(path); }); }
AG_API const char* ag_load(const char* path, uint32_t n_threads, bool verify, ag::Session** out_h, uint32_t* out_V, size_t* out_N) {
  return ag::checked([&] {
    ag::require(path && *path && out_h, "invalid load arguments");
    auto m = ag::load_model_dispatch(path, ag::clamp_threads(n_threads), verify);
    if (out_V) *out_V = m->V;
    if (out_N) *out_N = static_cast<size_t>(m->total_tokens);
    *out_h = new ag::Session(std::move(m));
  });
}
AG_API const char* ag_bp_probe_v1(const uint32_t* x, const uint32_t* lengths, size_t n,
                                  uint32_t v, int threads, uint32_t order, double* total) {
  return ag::checked([&] { ag::require(total && (n == 0 || (lengths && x))); ag::Session s(x, lengths, n, v, threads, true); *total = s.training(order, true, false); });
}
AG_API const char* ag_bp_splits_v1(const uint32_t* x, const uint32_t* lengths, size_t docs, uint32_t v, int threads, uint32_t order,
                                   int cache, const uint32_t* words, const uint32_t* pieces, const uint32_t* offsets, size_t n, double* delta) {
  return ag::checked([&] {
    ag::require((!docs || (lengths && x)) && words && pieces && offsets && delta &&
                offsets[0] == 0 && n <= UINT32_MAX && (cache & ~1) == 0, "invalid split batch");
    ag::Session s(x, lengths, docs, v, threads, true, cache == 0);
    auto& model = s.fitted();
    auto rules = ag::build_rules(n, [&](size_t i, std::vector<ag::Rule>& rs) {
      const uint32_t a = offsets[i], b = offsets[i + 1];
      ag::require(b > a && b - a >= 2, "invalid vocabulary split");
      rs.emplace_back(words + i, 1, pieces + a, b - a, model.V);
      ag::require(rs.back().new_vocab == model.V, "invalid split token");
    });
    s.delta_bits(rules, order, cache != 0, false, delta);
  });
}

}  // extern "C"

#ifdef AG_PYTHON_EXT  // Python 3.8's PyMODINIT_FUNC lacks default visibility on Unix.
extern "C" AG_EXPORT PyObject* PyInit__core() {
  static PyModuleDef def = {PyModuleDef_HEAD_INIT, "any_gram._core", nullptr, -1, nullptr};
  return PyModule_Create(&def);
}
#endif
#endif  // !defined(AG_PART) || AG_PART == 4
