#define AG_API static
#include "_core.cpp"

namespace meta {
using namespace ag;
using namespace ag::gated;
using Scores = std::array<double, 3>;
static_assert(kTotalNP == kCacheOrd1Phi0Off + kU0Bins - 1, "extend the objective and pullback for new gate groups");

// The tangent of log P contracts the two attribution vectors as beta.B - alpha.A.
// Its reverse pass differentiates that scalar, including the local choice of sign.
struct Direction {
  Params alpha{}, beta{};
  struct Shift { double value, derivative; };
  Shift shift(size_t j, double x, double d) const {
    return d >= 0.0 ? Shift{beta[j] * x, beta[j]} : Shift{alpha[j] * (1.0 - x), -alpha[j]};
  }
};

struct Tape {
  struct Layer { double keep, tangent; size_t begin; };
  struct Partial { size_t j; double d, tangent, dk = 0; };
  const Cfg& cfg;
  const Direction& dir;
  Params& grad;
  std::vector<Layer> layers;
  std::vector<Partial> terms;
  double p = 0, dot = 0;
  size_t safe = 0;
  double safe_p = 0, safe_dot = 0;

  void start(double q) {
    layers.clear();
    terms.clear();
    p = safe_p = q;
    dot = safe_dot = 0;
    safe = 0;
  }

  void advance(double value, double tangent, bool hit) {
    p = value;
    dot = tangent;
    if (hit && p >= 0x1p-900) {
      safe = layers.size();
      safe_p = p;
      safe_dot = dot;
    }
  }

  void backward() {
    double w = 1 / safe_p, dw = -w * (safe_dot / safe_p);
    for (size_t i = layers.size(); i-- > 0;) {
      const auto& l = layers[i];
      // Only a trailing run of pure misses is peeled. Its variable terms come from explicit rows.
      const bool peeled = i >= safe;
      while (terms.size() > l.begin) {
        const auto& t = terms.back();
        if (!peeled) grad[t.j] += dw * t.d + w * t.tangent;
        else if (t.dk) grad[t.j] += t.dk * (dir.beta[t.j] - l.tangent / l.keep) / l.keep;
        terms.pop_back();
      }
      if (!peeled) {
        dw = dw * l.keep + w * l.tangent;
        w *= l.keep;
      }
    }
  }

  void gate(double value, size_t j, double d, bool nested, size_t k, double dq, bool hit) {
    const double x = cfg.p[j];
    const auto u = dir.shift(j, x, d);
    layers.push_back({x, u.value, terms.size()});
    double qdot = 0;
    if (nested) {
      const auto v = dir.shift(k, cfg.p[k], dq);
      qdot = v.value * dq;
      terms.push_back({k, (1 - x) * dq, ((1 - x) * v.derivative - u.value) * dq});
    }
    terms.push_back({j, d, dot - qdot + u.derivative * d});
    advance(value, x * dot + (1 - x) * qdot + u.value * d, hit);
  }

  void uniform(size_t bin, uint32_t n, double q, double pin, double head) {
    const size_t j = Discounts::pidx(Discounts::k_ord, bin, 0);
    const double x = cfg.p[j], d = head * (pin - q);
    const double keep = Discounts::tail_power(cfg.tail_pow[bin], n);
    const double dk = n * keep / x;
    double v = dir.beta[j] * n * keep, dv = dir.beta[j] * n * dk;
    if (d < 0) {
      double a = 0, b = 0;
      cfg.accum_tail(bin, n, 1.0, a, b);
      const double db = b / (x * (1 - x)) - (n - 1) * dk;
      v = dir.alpha[j] * a - dir.beta[j] * b;
      dv = -dir.alpha[j] * dk - dir.beta[j] * db;
    }
    const double value = (1 - head * keep) * q + (head * keep) * pin;
    layers.push_back({keep, v, terms.size()});
    terms.push_back({j, d * dk, dot * dk + d * dv});
    advance(value, keep * dot + v * d, q > 0);
  }

  void base(const BaseLayer& row, double& ref) {
    if (row.is_unif) {
      const double pin = p, q = row.inv_val;
      double head = 1.0;
      uint32_t k = row.lo_ord;
      for (; k < Discounts::k_ord && k <= row.hi_ord; ++k) {
        const size_t j = Discounts::pidx(k, row.bin, 0);
        const double d = head * (pin - q);
        head *= cfg.p[j];
        gate((1 - head) * q + head * pin, j, d, false, 0, 0, q > 0);
      }
      if (k <= row.hi_ord) uniform(row.bin, row.hi_ord - k + 1u, q, pin, head);
      ref *= pow2_neg(row.hi_ord - row.lo_ord + 1u);
      return;
    }
    const size_t j = Discounts::pidx(row.ko, row.bin, 0);
    const double keep = base_gam(cfg, j, row.b0, row.b1, row.b2, row.inv_val);
    const double value = base_cont_r(cfg, j, row.c, row.inv_val) + keep * p;
    const uint32_t b[] = {row.b0, row.b1, row.b2};
    const uint32_t hit = row.c ? uint32_t(std::min<uint64_t>(row.c, 3) - 1) : 3;
    double v = 0, tangent = keep * dot;
    layers.push_back({keep, 0, terms.size()});
    for (size_t r = 0; r < 3; ++r) {
      if (!b[r]) continue;
      const double scale = (r + 1) * row.inv_val, dk = b[r] * scale;
      const double d = (b[r] * p - (r == hit)) * scale;
      const auto u = dir.shift(j + r, cfg.p[j + r], d);
      tangent += u.value * d;
      v += u.value * dk;
      terms.push_back({j + r, d, dk * dot + u.derivative * d, dk});
    }
    layers.back().tangent = v;
    ref *= base_bfac(row.b0, row.b1, row.b2, row.inv_val);
    advance(value, tangent, row.c > 0);
  }

  template <bool FirstOrder>
  void unigram(uint32_t bin, uint32_t i, uint32_t U, uint32_t c) {
    UniCacheBack b;
    const double value = cache_uni_step<FirstOrder>(p, cfg, bin, i, U, c, &b);
    gate(value, b.idx_pi0, p - b.q0_loc, b.has_phi0, b.idx_phi0, b.q0_exc - b.q0_unif, b.q0_loc > 0);
  }

  void suffix(uint32_t bin, const CacheStep& s) {
    CacheBack b;
    double value = p;
    cache_suffix_step<true>(value, nullptr, cfg, bin, s.dbin, s.Z, s.U, s.c, s.hit_last, &b);
    gate(value, b.idx_pi, p - b.q_loc, b.has_rec, b.idx_rec, b.q_last - b.q_cnt, b.q_loc > 0);
  }
};

template <typename Model>
Params pullback(const Model& m, const Cfg& cfg, const Direction& dir) {
  std::vector<size_t> docs(m.n_docs);
  std::iota(docs.begin(), docs.end(), 0);
  std::vector<Params> grads(m.threads);
  m.run_corpus_loo_batches(docs, m.threads, [&](int tid, auto run) {
    Tape tape{cfg, dir, grads[tid]};
    doc_cache::State cs;
    cs.init(m.V);
    LayerBuf<> rows;
    CacheSteps steps;
    FlatMap<uint32_t> counts;
    run([&](size_t, const auto& ctx) {
      const auto& ex = *ctx.ex;
      const auto* doc = ctx.doc;
      const uint64_t n = m.total_tokens - ctx.Le, z = m.tot_c1 - ex.lost_c1;
      const double inv_fold_emp = 1.0 / (double(n) + kUnigramEps * double(m.V));
      const double factor = z ? (1.0 - kUnigramEps) / double(z) : 0;
      counts.clear();
      for (uint32_t i = 0; i < ctx.Le; ++i) ++counts.upsert(doc[i]);
      typename Model::LooWalkState ws;
      cs.reset();
      cs.observe_first(doc[0]);
      m.advance_loo_walk_state(ex, ws, 0u);
      for (uint32_t i = 1; i < ctx.Le; ++i) {
        const uint32_t w = doc[i];
        uint32_t U, c;
        Model::em_run_cache_step(cs, doc, i, w, UINT32_MAX, U, c, steps);
        tape.start((double(m.root_occ[w] - counts.get(w)) + kUnigramEps) * inv_fold_emp);
        tape.unigram<true>(0, i, U, c);
        tape.backward();
        const uint32_t r = ex.lost_c1 ? ex.get_uni_cs_loo(w) : 0;
        tape.start(z ? factor * (r ? r - 1 : m.root_cs[w]) + kUnigramEps / m.V : 1.0 / m.V);
        rows.clear();
        m.template walk_loo_rep_step<false>(ex, ws, i, w, typename Model::EmVis{rows});
        double ref = 1.0;
        for (size_t j = rows.size(); j-- > 0;) tape.base(rows.data()[j], ref);
        const auto bin = b7_of(ref);
        tape.unigram<false>(bin, i, U, c);
        for (const auto& step : steps) tape.suffix(bin, step);
        tape.backward();
      }
    });
  });
  Params sum{};
  for (const auto& g : grads) for (size_t j = 0; j < kTotalNP; ++j) sum[j] += g[j];
  return sum;
}

template <typename Model>
Params heldout(Model& m, const Documents& docs, const Cfg& cfg, double* scores) {
  constexpr uint32_t orders = Discounts::k_ord - 1u;
  m.prepare_em_tree_query(2u, docs.total(), false);
  std::vector<Acc> acc(m.threads);
  std::vector<Scores> loss(m.threads);
  parallel_for(docs.size(), m.threads, [&](size_t lo, size_t hi, int tid) {
    doc_cache::State cs;
    cs.init(m.V);
    LayerBuf<> rows;
    CacheSteps steps;
    BackBuf<LayerBack> lb;
    BackBuf<CacheBack> cb;
    auto& sums = loss[tid];
    auto* a = acc[tid].A.data();
    auto* b = acc[tid].B.data();
    for (size_t d = lo; d < hi; ++d) {
      if (!docs.lens[d]) continue;
      const auto* doc = docs[d];
      for (uint32_t k = 2; k <= Discounts::k_ord; ++k) {
        const uint32_t order = k == Discounts::k_ord ? 0 : k;
        cs.reset();
        cs.observe_first(doc[0]);
        auto st = m.init_cursor(doc[0]);
        for (auto& s : sums) s += token_bits(m.p_emp[doc[0]]);
        for (uint32_t i = 1; i < docs.lens[d]; ++i) {
          const uint32_t w = doc[i];
          uint32_t U, c;
          Model::em_run_cache_step(cs, doc, i, w, doc_cache::max_depth_for(order), U, c, steps);
          if (order) m.template em_tree_collect_layers<false, false, EdgeSpec::Runtime>(st, w, order, nullptr, rows);
          else m.template em_tree_collect_layers<false, true, EdgeSpec::Runtime>(st, w, order, nullptr, rows);
          for (int cache = 0; cache < 2; ++cache) {
            const double p = eval_token<false>(cfg, m.p1[w], rows.data(), rows.size(), cache, i, U, c, steps, nullptr, nullptr);
            sums[cache] += token_bits(p);
            if (p > kProbFloor && p < 1.0)
              eval_token<true>(cfg, m.p1[w], rows.data(), rows.size(), cache, i, U, c, steps, a, b,
                               lb.ensure(rows.size()), cb.ensure(steps.size()));
          }
          if (!order) sums[2] += orders * token_bits(eval_ord1_cache<true>(cfg, m.p_emp[w], i, U, c, a, b));
        }
      }
    }
  });
  Params grad{};
  for (int t = 0; t < m.threads; ++t) {
    for (size_t j = 0; j < kTotalNP; ++j)
      grad[j] += kInvLn2 * (acc[t].A[j] / (1 - cfg.p[j]) - acc[t].B[j] / cfg.p[j]);
    for (size_t k = 0; k < loss[t].size(); ++k) scores[k] += loss[t][k] / orders;
  }
  for (size_t j = 0; j < kCacheOrd1Pi0Off; ++j) grad[j] /= orders;
  return grad;
}

template <typename Model>
void evaluate(Model& m, const Documents& docs, const Params& center, double* scores, double* fitted, double* gradient) {
  Params a{}, b{};
  m.em_tree_loo_estep(center, a, b);
  Cfg cfg{};
  update(cfg.p, a, b, center);
  cfg.build_base_tables();
  std::copy(cfg.p.begin(), cfg.p.end(), fitted);
  auto g = heldout(m, docs, cfg, scores);
  if (!gradient) return;
  Direction dir;
  for (size_t j = 0; j < kTotalNP; ++j) {
    const double x = cfg.p[j], eps = coord_eps(j);
    const double r = (x > eps && x < 1 - eps) ? g[j] / (a[j] + b[j] + kPriorKappa) : 0;
    dir.alpha[j] = r * x;
    dir.beta[j] = r * (1 - x);
    gradient[j] = kPriorKappa * r;
  }
  cfg.p = center;
  cfg.build_base_tables();
  const auto vjp = pullback(m, cfg, dir);
  for (size_t j = 0; j < kTotalNP; ++j) gradient[j] += vjp[j];
}

#define META_API extern "C" __attribute__((visibility("default")))
META_API size_t meta_size() { return kTotalNP; }

META_API void meta_defaults(uint16_t* table, double* eps) {
  std::copy_n(kInitU16, kTotalNP, table);
  for (size_t j = 0; j < kTotalNP; ++j) eps[j] = coord_eps(j);
}

META_API const char* meta_open(const Word* x, const Id* lens, size_t n, uint32_t vocab, int threads, ModelBase** out) {
  return checked([&] { *out = build_index(Documents(x, lens, n), vocab, threads).release(); });
}

META_API void meta_close(ModelBase* m) { delete m; }

META_API const char* meta_step(ModelBase* m, const Word* x, const Id* lens, size_t n,
                              const double* seed, double* scores, double* fitted, double* grad) {
  return checked([&] {
    Documents docs(x, lens, n);
    Params center;
    for (size_t j = 0; j < kTotalNP; ++j) center[j] = clip_coord(j, seed[j]);
    if (auto* narrow = dynamic_cast<CompactModel<uint32_t>*>(m)) evaluate(*narrow, docs, center, scores, fitted, grad);
    else evaluate(dynamic_cast<CompactModel<uint64_t>&>(*m), docs, center, scores, fitted, grad);
  });
}
}  // namespace meta
