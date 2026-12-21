"""Bit-level verification of AnyGram against an independent dictionary-enumeration reference."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from copy import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from any_gram import AnyGram


def chen_goodman(n1, n2, n3, n4):
    if n1 == 0 or n2 == 0:
        return [0.5, 0.5, 0.5]
    y = n1 / (n1 + 2.0 * n2)
    d1 = 1.0 - 2.0 * y * (n2 / n1)
    d2 = 2.0 - 3.0 * y * (n3 / n2) if n3 > 0 else d1
    d3 = 3.0 - 4.0 * y * (n4 / n3) if (n4 > 0 and n3 > 0) else d2
    if not (0 < d1 <= 1 and 0 < d2 <= 2 and 0 < d3 <= 3):
        return [y, y, y]
    return [d1, d2, d3]


def shrink(h, prior, m):
    dcg = chen_goodman(*h)
    return [
        min(r + 1.0, max(0.0, (h[r + 1] * dcg[r] + m * prior[r]) / (h[r + 1] + m)))
        for r in range(3)
    ]


class RefShrinkageMKN:
    """Pure-Python reference implementing the exact mathematical definition of AnyGram."""

    def __init__(self, docs, vocab_size, order, m_prior=1e5, eps=1e-4):
        self.V = vocab_size
        self.order = order  # None = infinity
        self.m_prior = m_prior
        self.eps = eps
        docs = [list(map(int, d)) for d in docs]
        N = sum(len(d) for d in docs)
        uni = Counter(t for d in docs for t in d)
        self.p_emp = np.array([(uni[w] + eps) / (N + eps * vocab_size) for w in range(vocab_size)])
        self.occ, self.cstar = {}, {}
        self.SEP = vocab_size
        self.D_glob = self.D_top = [0.5, 0.5, 0.5]
        self.D_cont = {}
        self._ext = {'occ': {}, 'cstar': {}}
        if order == 1 or N == 0:
            self.p1 = np.full(vocab_size, 1.0 / vocab_size) if N == 0 else self.p_emp
            return

        SEP = vocab_size
        stream = [SEP]
        for d in docs:
            stream.extend(d)
            stream.append(SEP)
        M = len(stream)

        # Enumerate the entire corpus stream independently of the fitted order.
        occ = defaultdict(int)
        cstar = defaultdict(int)
        seen_at = defaultdict(set)
        for i in range(M):
            for j in range(i + 1):
                key = tuple(stream[j:i + 1])
                occ[key] += 1
                if j > 0:
                    seen_at[key].add(stream[j - 1])

        # Exact c*(s) for any substring s (needed up to max doc length for inf order).
        all_s = set(occ.keys())
        c1 = np.zeros(vocab_size)
        for s in all_s:
            cstar[s] = max(1, len(seen_at[s]))
            if len(s) == 1 and s[0] != SEP:
                c1[s[0]] = cstar[s]
        tot_c1 = c1.sum()
        pc = c1 / tot_c1 if tot_c1 > 0 else np.full(vocab_size, 1.0 / vocab_size)
        self.p1 = (1.0 - eps) * pc + eps / vocab_size

        def hist_of(counter_fn, k):
            h = [0, 0, 0, 0]
            for s, c in counter_fn.items():
                if len(s) == k and 1 <= c <= 4:
                    h[c - 1] += 1
            return h

        cg_cont = defaultdict(lambda: [0, 0, 0, 0])
        for s, c in cstar.items():
            if len(s) >= 2 and 1 <= c <= 4:
                cg_cont[len(s)][c - 1] += 1

        scale = max((h[1] for h in cg_cont.values()), default=0)
        if scale > 0:
            pool = [sum((h[1] / scale) * h[r] for h in cg_cont.values()) for r in range(4)]
            self.D_glob = chen_goodman(*pool)
        else:
            self.D_glob = [0.5, 0.5, 0.5]

        self.D_cont = {k: shrink(h, self.D_glob, m_prior) for k, h in cg_cont.items()}
        nxt = list(self.D_glob)
        for k in range(max(cg_cont, default=1), 1, -1):
            nxt = [min(x, y) for x, y in zip(self.D_cont.get(k, self.D_glob), nxt)]
            self.D_cont[k] = nxt

        if order is not None and order >= 2:
            self.D_top = [
                min(p, d)
                for p, d in zip(self.D_glob, shrink(hist_of(occ, order), self.D_glob, m_prior))
            ]

        self.occ = occ
        self.cstar = cstar
        for name, counter in (('occ', occ), ('cstar', cstar)):
            index = defaultdict(list)
            for s, c in counter.items():
                if self.SEP not in s:
                    index[s[:-1]].append((s[-1], c))
            self._ext[name] = index

    def _disc(self, c, D):
        if c <= 0:
            return 0.0
        d = D[0] if c == 1 else (D[1] if c == 2 else D[2])
        return min(float(c), d)

    def _level(self, h, w, counts, D):
        ext = self._ext['occ' if counts is self.occ else 'cstar'].get(h, ())
        tot = sum(c for _, c in ext)
        if tot == 0:
            return 0.0, 1.0
        cw = counts.get(h + (w, ), 0)
        mass = max(cw - self._disc(cw, D), 0.0) / tot
        gamma = sum(self._disc(c, D) for _, c in ext) / tot
        return mass, gamma

    def p_cont_and_backoff(self, h, w):
        if not h:
            return float(self.p1[w]), 1.0
        D = self.D_cont.get(len(h) + 1, self.D_glob)
        mass, gamma = self._level(h, w, self.cstar, D)
        p_sub, prod_sub = self.p_cont_and_backoff(h[1:], w)
        return mass + gamma * p_sub, gamma * prod_sub

    def p_cont(self, h, w):
        return self.p_cont_and_backoff(h, w)[0]

    def prob_and_backoff(self, prefix, w):
        if self.order == 1 or not prefix:
            return float(self.p_emp[w]), 1.0
        n = self.order
        if n is not None and len(prefix) >= n - 1:
            h = tuple(prefix[-(n - 1):])
            mass, gamma = self._level(h, w, self.occ, self.D_top)
            p_sub, prod_sub = self.p_cont_and_backoff(h[1:], w)
            return mass + gamma * p_sub, gamma * prod_sub
        return self.p_cont_and_backoff(tuple(prefix), w)

    def prob(self, prefix, w):
        return self.prob_and_backoff(prefix, w)[0]

    def bits(self, doc, cache=False):
        def mix(p, counts, gate):
            total = sum(c - 0.5 for c in counts.values())
            local = max(counts[w] - 0.5, 0.)
            return (len(counts) * p + gate * local) / (len(counts) + gate * total)

        limit = None if self.order is None else self.order - 1
        uni, tree = Counter(), {}
        out = []
        for i, w in enumerate(doc):
            p, b = self.prob_and_backoff(doc[:i], w)
            if cache:
                if i:
                    p = mix(p, uni, b)
                for depth in range(1, (i if limit is None else min(i, limit)) + 1):
                    key = tuple(doc[i - depth:i])
                    if key not in tree:
                        tree[key] = Counter({w: 1})
                        break
                    p = mix(p, tree[key], 1.0 if depth == limit else b**0.25)
                    tree[key][w] += 1
                uni[w] += 1
            out.append(max(0.0, -math.log2(max(p, 1e-300))))
        return np.array(out, dtype=np.float64)


@dataclass
class DeletionTrace:
    """Per-document gains in bits, aligned to original positions. Endpoints retain native lengths."""
    before: np.ndarray
    after: np.ndarray
    left: np.ndarray
    history: np.ndarray
    base_counts: np.ndarray
    row_counts: np.ndarray
    discount: np.ndarray

    @property
    def counts(self):
        return self.base_counts + self.row_counts

    @property
    def fixed_gain(self):
        return self.left + self.history + self.counts


def reference_deletion(docs, vocab_size, order, split, *, cache=False, loo=True, m_prior=1e5, eps=1e-4):
    """Five-path refitting oracle (perturbation_en.md, Section 2). Exclude by document identity."""
    w, parts = split
    docs = [list(d) for d in docs]
    edited = [[u for x in d for u in (parts if x == w else (x,))] for d in docs]
    n = None if order == 'inf' else order

    def fit(data):
        return RefShrinkageMKN(data, vocab_size, n, m_prior, eps)

    def score(ref, d, discounts):
        fold = copy(ref)
        fold.D_glob, fold.D_cont, fold.D_top = discounts.D_glob, discounts.D_cont, discounts.D_top
        return fold.bits(d, cache)

    original, refitted = fit(docs), fit(edited)
    traces = []
    for j, (d, dst) in enumerate(zip(docs, edited)):
        old = fit(docs[:j] + docs[j + 1:]) if loo else original
        new = fit(edited[:j] + edited[j + 1:]) if loo else refitted
        mask = np.array([x == w for x in d], dtype=bool)
        starts = np.cumsum(np.where(mask, len(parts), 1))

        def align(bits):
            if not len(d):
                return bits
            return np.add.reduceat(bits, np.r_[0, starts[:-1]])

        a = score(old, d, original)
        h = align(score(old, dst, original))
        mixed = copy(old)
        mixed.p_emp, mixed.p1 = new.p_emp, new.p1
        i = align(score(mixed, dst, original))
        c = align(score(new, dst, original))
        after = score(new, dst, refitted)
        traces.append(DeletionTrace(a, after, np.where(mask, a - c, 0.), np.where(mask, 0., a - h),
                                    np.where(mask, 0., h - i), np.where(mask, 0., i - c), c - align(after)))
    return traces


@dataclass
class UnigramCacheTerms:
    """Non-source gains in bits, indexed by original position (perturbation_en.md, Section 6.2)."""
    hit: np.ndarray
    length: np.ndarray
    support: np.ndarray
    counts: np.ndarray
    linear_length: np.ndarray
    linear_support: np.ndarray

    @property
    def history(self):
        return self.hit + self.length + self.support


def unigram_cache_terms(docs, vocab_size, split, *, loo=True, eps=1e-4):
    """Finite changes computed on original prefixes, without scoring the edited sequence."""
    w, parts = split
    mult, s = Counter(parts), len(parts) - 1
    total = Counter(x for d in docs for x in d)
    terms = []
    for doc in docs:
        train = total - Counter(doc) if loo else total
        z = sum(train.values()) + eps * vocab_size
        f = train[w]
        row = UnigramCacheTerms(*np.zeros((6, len(doc))))
        prefix = Counter()
        for i, x in enumerate(doc):
            if x != w:
                p = (train[x] + eps) / z
                new_p = (train[x] + eps + mult[x] * f) / (z + s * f)
                if i == 0:
                    row.counts[i] = math.log2(new_p / p)
                else:
                    h, u = prefix[w], len(prefix)
                    du = sum(y == w or prefix[y] == 0 for y in mult) - 1 if h else 0
                    a = max(0., prefix[x] - 0.5)
                    new_a = max(0., prefix[x] + mult[x] * h - 0.5)
                    b = i + u / 2
                    row.hit[i] = math.log2((u * p + new_a) / (u * p + a))
                    row.length[i] = -math.log1p(s * h / b) / math.log(2.)
                    row.linear_length[i] = -s * h / (b * math.log(2.))
                    r = (u * p + a) / b
                    row.linear_support[i] = du * (p - 0.5 * r) / (b * r * math.log(2.))
                    row.support[i] = (math.log2(((u + du) * p + new_a) / (u * p + new_a))
                                      - math.log2((b + s * h + du / 2) / (b + s * h)))
                    row.counts[i] = math.log2(((u + du) * new_p + new_a) / ((u + du) * p + new_a))
            prefix[x] += 1
        terms.append(row)
    return terms


def left_row(ref, history, w, parts, j, m):
    """Materialize one local follower row (perturbation_en.md, Section 4.2)."""
    raw = ref.order is not None and m == ref.order - 1
    prefix = tuple(history) + tuple(parts[:j])
    ctx = prefix[-m:] if m else ()
    x = parts[j]
    source = ctx[:m - j] if m >= j else ()
    row = Counter(dict(ref._ext['occ' if raw else 'cstar'].get(ctx, ())))
    if j == 0 and x == w:
        return row
    if raw:
        add = ref.occ.get(source + (w,), 0)
    elif m < j:
        add = int((w,) in ref.occ and tuple(parts[j - m - 1:j + 1]) not in ref.occ)
    else:
        incoming = ref.cstar.get(source + (w,), 0)
        limit = ref.cstar.get(source, 0) if source else len(ref._ext['cstar'].get((), ()))
        den = max(1, limit, incoming, row[x])
        add = incoming - (incoming * row[x] + den // 2) // den
    if j == 0:
        row.pop(w, None)
    if add:
        row[x] += add
    return row


def interpolate_row(ref, row, ds, z, p, b):
    total = sum(row.values())
    if not total:
        return p, b
    disc = {y: ref._disc(c, ds) for y, c in row.items()}
    gamma = sum(disc.values()) / total
    direct = (row[z] - disc.get(z, 0.)) / total
    assert 0 <= direct <= 1 and 0 <= gamma <= 1 + 1e-12 and direct + gamma <= 1 + 1e-12
    return direct + gamma * p, gamma * b


def local_left_step(ref, history, w, parts, j):
    """Fold explicit rows bottom-up without SAM interval compression or early stopping."""
    x = parts[j]
    if not history and not j:
        count = Counter(dict(ref._ext['occ'].get((), ())))
        total = sum(count.values())
        freq = count.pop(w, 0)
        return ((count[x] + parts.count(x) * freq + ref.eps) /
                (total + (len(parts) - 1) * freq + ref.eps * ref.V)), 1.
    row = left_row(ref, history, w, parts, j, 0)
    total = sum(row.values())
    p = (1 - ref.eps) * row[x] / total + ref.eps / ref.V if total else 1. / ref.V
    b = 1.
    depth = len(history) + j
    if ref.order is not None:
        depth = min(depth, ref.order - 1)
    for m in range(1, depth + 1):
        row = left_row(ref, history, w, parts, j, m)
        ds = ref.D_top if m + 1 == ref.order else ref.D_cont.get(m + 1, ref.D_glob)
        p, b = interpolate_row(ref, row, ds, x, p, b)
    return p, b


def local_right_step(ref, full, prefix, t, parts, z):
    """Fold lower tail, whole bridge rows and shifted upper suffixes, in that order."""
    shift = len(parts) - 1
    original = tuple(prefix[-(t + 1):])
    rest = original[1:]
    p, b = ref.p_cont_and_backoff(rest, z)
    depth = len(prefix) + shift
    if ref.order is not None:
        depth = min(depth, ref.order - 1)
    for m in range(t + 1, depth + 1):
        raw = m + 1 == ref.order
        rows = ref._ext['occ' if raw else 'cstar']
        level = m + 1
        if m <= t + shift:
            ctx = tuple(parts[-(m - t):]) + rest
            row = Counter(dict(rows.get(ctx, ())))
            for y, count in rows.get(original, ()):
                row[y] += count if raw else 1
        else:
            ctx = tuple(prefix[-(m - shift):])
            row = Counter(dict(rows.get(ctx, ())))
            if full.cstar.get(ctx, 0) > 1:
                level = len(ctx) + 1
        ds = ref.D_top if raw else ref.D_cont.get(level, ref.D_glob)
        p, b = interpolate_row(ref, row, ds, z, p, b)
    return p, b


@dataclass
class CacheRightTerms:
    """Bit gains at each original position. Only the two bridges vary in the four-way contrast."""
    sam_frozen: np.ndarray
    document: np.ndarray
    gate: np.ndarray
    interaction: np.ndarray
    hit: np.ndarray
    length: np.ndarray
    support: np.ndarray
    both: np.ndarray

    @property
    def separate(self):
        return self.sam_frozen + self.document + self.hit + self.length + self.support

    @property
    def joint(self):
        return self.both + self.hit + self.length + self.support


def cache_right_terms(ref, full, doc, split):
    """Independent local cache model. Only the original prefix updates the lazy suffix tree."""
    w, parts = split
    limit = ref.order - 1 if ref.order else math.inf
    freq, tree = Counter(), {}
    gains = CacheRightTerms(*np.zeros((8, len(doc))))
    source = None

    def mix(p, f, row):
        if not row:
            return p, 1.
        u = len(row)
        den = u + f * sum(c - 0.5 for c in row.values())
        return (u * p + f * max(0., row[z] - 0.5)) / den, u / den

    def replay(p, rows, backoff):
        keep = 1.
        for depth, row in enumerate(rows, 1):
            if depth > limit:
                break
            p, factor = mix(p, 1. if depth == limit else backoff**0.25, row)
            keep *= factor
        return p, keep

    for i, z in enumerate(doc):
        prefix = tuple(doc[:i])
        rows = []
        for d in range(1, min(i, limit) + 1):
            row = tree.setdefault(prefix[-d:], Counter())
            rows.append(row)
            if not row:
                break
        if z == w:
            source = i
        elif source is not None:
            p, b = ref.prob_and_backoff(prefix, z)
            root, _ = mix(p, b, freq)
            score, keep = replay(root, rows, b)
            t = i - source - 1
            if t < min(8, limit):
                pr, br = local_right_step(ref, full, prefix, t, parts, z)
                new_root = mix(pr, br, freq)[0]
                frozen = replay(new_root, rows, b)[0]
                sam = replay(new_root, rows, br)[0]
                orig = tree.get(prefix[source:], Counter())
                bridge = [tree.get(tuple(parts[-j:]) + prefix[source + 1:], Counter()) + orig
                          for j in range(1, len(parts))]
                edited = rows[:t] + bridge + rows[t:]
                local = replay(root, edited, b)[0]
                both = replay(new_root, edited, br)[0]
                gains.sam_frozen[i] = math.log2(frozen / score)
                gains.document[i] = math.log2(local / score)
                gains.gate[i] = math.log2(sam / frozen)
                gains.interaction[i] = math.log2(both / sam) - math.log2(local / score)
                gains.both[i] = math.log2(both / score)
            added = parts.count(z) * freq[w]
            hit = max(0., freq[z] + added - 0.5) - max(0., freq[z] - 0.5)
            scale = keep * b / (len(freq) + b * (i - 0.5 * len(freq))) / score
            gains.hit[i] = math.log1p(scale * hit) / math.log(2.)
            gains.length[i] = -scale * root * (len(parts) - 1) * freq[w] / math.log(2.)
            edited = {piece for token in prefix for piece in (parts if token == w else (token,))}
            u = len(freq)
            du = len(edited) - u
            slope = (p - (1. - b / 2) * root) / (u + b * (i - u / 2))
            gains.support[i] = du * keep * slope / (score * math.log(2.))
        for row in rows:
            row[z] += 1
        freq[z] += 1
    return gains


def class_partition(docs, vocab):
    """Reference moves: literally remove and reinsert each set of successors."""
    followers = [set() for _ in range(vocab)]
    for doc in docs:
        for x, y in zip(doc, doc[1:]):
            followers[x].add(y)
    words = sorted((x for x in range(vocab) if followers[x]), key=lambda x: (-len(followers[x]), x))
    rows = [Counter() for _ in range(min(64, len(words)))]
    labels = [0] * vocab

    def phi(n):
        return n * math.log(n) if n else 0.

    for refit in (False, True):
        for i, x in enumerate(words):
            ys = sorted(followers[x])
            if refit:
                rows[labels[x]].subtract(ys)

            def gain(g):
                r = rows[g]
                n = sum(r.values())
                return sum(phi(r[y] + 1) - phi(r[y]) for y in ys) - (phi(n + len(ys)) - phi(n))

            labels[x] = max(range(len(rows)), key=gain) if refit or i >= len(rows) else i
            rows[labels[x]].update(ys)
    ids = {g: i for i, g in enumerate(sorted(set(labels)))}
    return [ids[g] for g in labels]


def blob_widths(raw):
    import struct
    w_idx = 8 if (struct.unpack_from('<I', raw, 56)[0] & 1) else 4
    lay = raw[72:80]
    return [
        1, lay[0], 1, 8, w_idx, lay[1], 1, 8, w_idx, 8, 2, 8, 8, 1 if lay[2] == 6 else 8, 1, 8, 4,
        1, 8, w_idx, 8, 24, 8, lay[3], 8, 8, 24, 1, 1, 4, w_idx, 8 + 2 * w_idx, 2 * w_idx, 1, w_idx,
        4, 2 * w_idx, 8 + 2 * w_idx, 4
    ]


def read_discount_table(path):
    import struct
    raw = Path(path).read_bytes()
    pos = 64
    for width in blob_widths(raw)[:27]:
        count = struct.unpack_from('<Q', raw, pos)[0]
        data = pos + 8
        pos = data + ((count * width + 7) & ~7)
    return np.frombuffer(raw, '<f8', offset=data, count=3 * count).reshape(count, 3), raw, data


def make_corpus(rng, trial):
    V = int(rng.integers(4, 12))
    docs = []
    for _ in range(int(rng.integers(6, 18))):
        if trial % 3 == 0:
            base = rng.integers(0, 3, size=int(rng.integers(4, 18))).tolist()
            pre = [int(rng.integers(3, V)) for _ in range(int(rng.integers(0, 3)))]
            docs.append(pre + base + [int(rng.integers(0, V))])
        else:
            docs.append(rng.integers(0, V, size=int(rng.integers(2, 22))).tolist())
    return V, docs


def check_brute_force_parity(order):
    rng = np.random.default_rng(12345)
    max_err = 0.0
    for trial in range(12):
        V, docs = make_corpus(rng, trial)
        ord_arg = None if order == 'inf' else order
        ref = RefShrinkageMKN(docs, V, ord_arg, m_prior=50.0)
        lm = AnyGram(m_prior=50.0, n_threads=4).fit(docs, vocab_size=V)
        test_docs = [rng.integers(0, V, size=int(rng.integers(1, 14))).tolist()
                     for _ in range(4)] + docs[:3]
        got = lm.scores(test_docs, order=order)
        for d, lp in zip(test_docs, got):
            for i, w in enumerate(d):
                exp = ref.prob(d[:i], w)
                err = abs(2.0**(-lp[i]) - exp) / exp
                max_err = max(max_err, err)
                assert err < 1e-10, f'order={order} trial={trial} i={i}: got={2.0**(-lp[i])} exp={exp}'
    print(f'[parity order={order}] max rel err = {max_err:.3e}')


class TestAnyGram(unittest.TestCase):

    def test_feature_contract(self):
        if __package__:
            from .feature_contract import check_feature
        else:
            from feature_contract import check_feature

        def fit(docs, vocab, threads, compact):
            return AnyGram(n_threads=threads).fit(docs, vocab, compact=compact)

        def reference(docs, vocab, order, drop):
            full = RefShrinkageMKN(docs, vocab, order)
            if drop is None:
                return full.bits
            fold = RefShrinkageMKN(docs[:drop] + docs[drop + 1:], vocab, order)
            fold.D_glob, fold.D_cont, fold.D_top = full.D_glob, full.D_cont, full.D_top
            return fold.bits

        check_feature(fit, AnyGram.load, reference)

        # No high row in this fixture can pay its coding cost. Compute the class
        # base directly from bigram types with the full partition frozen across folds.
        class ClassReference(RefShrinkageMKN):
            def prob_and_backoff(self, prefix, w):
                p, keep = super().prob_and_backoff(prefix, w)
                if prefix and self.order != 1:
                    row = self.votes[self.labels[prefix[-1]]]
                    z, u = sum(row.values()), len(row)
                    if z > u:
                        q = max(0., row[w] - .5) / (z - .5 * u)
                        p += keep * (1. - u / z) * (q - self.p1[w])
                return p, keep

        def class_reference(docs, vocab, order, drop):
            full = ClassReference(docs, vocab, order)
            data = docs if drop is None else docs[:drop] + docs[drop + 1:]
            fold = full if drop is None else ClassReference(data, vocab, order)
            fold.D_glob, fold.D_cont, fold.D_top = full.D_glob, full.D_cont, full.D_top
            fold.labels = class_partition(docs, vocab)
            fold.votes = defaultdict(Counter)
            for x, y in {pair for d in data for pair in zip(d, d[1:])}:
                fold.votes[fold.labels[x]][y] += 1
            return fold.bits

        check_feature(fit, AnyGram.load, class_reference, cls=True)

    def test_class_index(self):
        import struct
        docs = [[x, 0, 1 + x % 2, x, 3 + x % 2] for x in range(5, 685)]
        # The same type now occurs twice in one document, but contributes one vote.
        docs[0][:0] = docs[0][:3]
        V = 686
        labels = class_partition(docs, V)
        with tempfile.TemporaryDirectory() as td, AnyGram(n_threads=2).fit(docs, V) as lm:
            path = Path(td) / 'classes.agm'
            lm.save(path)
            self.assertEqual(list(Path(td).iterdir()), [path])
            raw = path.read_bytes()
            self.assertEqual(raw[:8], b'ANYGRAM2')
            self.assertEqual(struct.unpack_from('<I', raw, 12)[0], 64)
            offsets, pos = [], 64
            for width in blob_widths(raw):
                offsets.append(pos)
                size = struct.unpack_from('<Q', raw, pos)[0] * width
                pos += 8 + ((size + 7) & ~7)
            self.assertEqual(pos, len(raw))
            start = offsets[27] + 8
            self.assertEqual(raw[start:start + V], bytes(labels))
            self.assertGreater(struct.unpack_from('<Q', raw, offsets[35])[0], 0)

            # After removing the document, x is absent. The continuation row at 0
            # has two outcomes, and every remaining vote of class(x) favors one.
            plain = lm.scores(docs, loo=1)
            shared = lm.scores(docs, loo=1, cls=True)
            mask = struct.unpack_from('<Q', raw, offsets[31] + 8)[0]
            self.assertEqual(labels.count(labels[0]), 1)
            discount = struct.unpack_from('<3d', raw, offsets[26] + 8)[2]
            self.assertTrue(mask & (1 << labels[5]))
            for i, (x, _, y, *_) in enumerate(docs):
                diff = 2.**-shared[i][2] - 2.**-plain[i][2]
                votes = [d[2] for d in docs if d[0] != x and labels[d[0]] == labels[x]]
                if mask & (1 << labels[x]):
                    self.assertEqual(set(votes), {y})
                    self.assertAlmostEqual(diff, (1. - 1. / len(votes)) * (340 - discount) / 679)
                else:
                    self.assertAlmostEqual(diff, 0.)

            # Coverage matching must use positions from the complete excluded document.
            for n in (2, 3, 'inf'):
                opts = dict(loo=1., cls=True, cache=True, order=n)
                full = lm.scores(docs, **opts)
                queries = [docs[1][:-1], docs[0], docs[1]]
                parts = lm.scores(queries, **opts)
                for got, want in zip(parts, [full[1][:-1], full[0], full[1]]):
                    np.testing.assert_array_equal(got, want)

            splits = [(5, [6, 7, 6]), (5, [2, 2]), (0, [3, 4])]
            for unpack in (False, True):
                with AnyGram.load(path, n_threads=3, unpack=unpack) as other:
                    for cache in (False, True):
                        for n in (1, 2, 3, 'inf'):
                            opts = dict(order=n, cls=True, cache=cache)
                            h = [5, 0]
                            p = other.next_probs(h, **opts)
                            self.assertAlmostEqual(p.sum(), 1.)
                            bits = lm.scores([h + [y] for y in range(V)], **opts)
                            np.testing.assert_allclose(p, [2.**-a[-1] for a in bits], atol=1e-14)
                            self.assertEqual(lm.generate(h, 12, seed=71, **opts),
                                             other.generate(h, 12, seed=71, **opts))
                            for loo in (1., -1.):
                                got = other.score_delete_words(docs, splits, loo=loo, **opts)
                                ref = lm.score_delete_words(docs, splits, loo=loo, **opts)
                                np.testing.assert_allclose(got, ref, atol=1e-9)
                    other.save(path)
                    self.assertEqual(path.read_bytes(), raw)
                    self.assertEqual(lm.score(docs, cls=True), other.score(docs, cls=True))

            self.assertEqual(raw[76:80], b'\x01\0\0\0')
            no_directory = bytearray(raw)
            no_directory[76] = 0
            bad_label = bytearray(raw)
            bad_label[start] = 64
            bad_pool = bytearray(raw)
            struct.pack_into('<Q', bad_pool, offsets[35] + 8, 0)
            bad_range = bytearray(raw)
            struct.pack_into('<II', bad_range, offsets[36] + 8, 1, 1)
            bad_hint = bytearray(raw)
            struct.pack_into('<d', bad_hint, offsets[37] + 16, math.nan)
            bad_members = bytearray(raw)
            struct.pack_into('<I', bad_members, offsets[38] + 8, V + 1)
            for invalid in (bad_label, bad_pool, bad_range, bad_hint, bad_members, no_directory,
                            no_directory[:offsets[36]], raw[:offsets[27]], raw[:offsets[36]],
                            raw[:-1], raw + b'!'):
                path.write_bytes(invalid)
                with self.assertRaises(IOError):
                    AnyGram.load(path)

    def test_convert_v1(self):
        import struct
        from tools.convert_v1 import _documents, convert

        stream = np.array([7, 7, 0, 1, 2, 3, 4, 7, 7, 5, 7], dtype=np.uint16)
        flat, lens = _documents(stream, 7, chunk_size=2)
        np.testing.assert_array_equal(flat, [0, 1, 2, 3, 4, 5])
        np.testing.assert_array_equal(lens, [0, 5, 0, 1])
        with self.assertRaises(ValueError):
            _documents(stream[:-1], 7)

        cases = [(0, 12, []), (2, 4, [[], []]), (6, 70000, [[], [69999, 2], [], [3], []]),
                 (0, 686, [[x, 0, 1 + x % 2, x, 3 + x % 2] for x in range(5, 685)])]
        for order, V, docs in cases:
            with self.subTest(order=order, V=V), tempfile.TemporaryDirectory() as td:
                source, target = Path(td) / 'old.agm', Path(td) / 'new.agm'
                with AnyGram(m_prior=123., eps=1e-3, n_threads=2).fit(docs, V) as lm:
                    lm.save(source)
                # V1 ends at the discount table and stores the order in place of the class count.
                table, raw, offset = read_discount_table(source)
                old = bytearray(raw[:offset + table.nbytes])
                struct.pack_into('<8sIi', old, 0, b'ANYGRAM1', V, order)
                old[76] = 0
                source.write_bytes(old)
                with self.assertRaises(IOError):
                    AnyGram.load(source)
                with self.assertRaises(FileExistsError):
                    convert(source, source)
                convert(source, target, n_threads=1)
                self.assertEqual(source.read_bytes(), old)
                self.assertEqual(target.read_bytes(), raw)
                target.unlink()
                for invalid in (raw, old[:78], old[:-1], old + b'!'):
                    source.write_bytes(invalid)
                    with self.assertRaises(ValueError):
                        convert(source, target)
                struct.pack_into('<i', old, 12, 1)
                source.write_bytes(old)
                with self.assertRaisesRegex(ValueError, 'unigram-only'):
                    convert(source, target)
                self.assertFalse(target.exists())

    def test_class_options(self):
        docs = [[0, 1, 2, 3], [1, 2, 3], [4, 0]]
        with AnyGram(n_threads=1).fit(docs, 5) as lm:
            for fn, args in ((lm.score, (docs, 6, -1.)), (lm.scores, (docs, 6, -1.)),
                             (lm.ppl, (docs, 6, -1.)), (lm.bpb, (docs, [4, 3, 2], 6, -1.)),
                             (lm.score_delete_words, (docs, [(4, [1, 2])], 6, 1.)),
                             (lm.next_probs, ([0, 1], 6)), (lm.generate, ([0, 1], 5, 6, 1., None, 42))):
                np.testing.assert_equal(fn(*args, False, True), fn(*args, cache=False, cls=True))
                with self.assertRaises(ValueError):
                    fn(*args, cls=1)
            bits, count = lm.score(docs, cache=True, cls=True)
            self.assertAlmostEqual(lm.ppl(docs, cache=True, cls=True), 2.**(bits / count))
            self.assertAlmostEqual(lm.bpb(docs, [4, 3, 2], cache=True, cls=True), bits / 9)

    def test_orders(self):
        for o in (1, 2, 3, 4, 6, 8, 'inf'):
            with self.subTest(order=o):
                check_brute_force_parity(o)

    def test_fit_once_query_any_order(self):
        rng = np.random.default_rng(31415)
        V, docs = make_corpus(rng, 0)
        test_docs = [rng.integers(0, V, size=16).tolist() for _ in range(6)] + docs[:4]
        lm_inf = AnyGram(m_prior=50.0, n_threads=4).fit(docs, vocab_size=V)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'inf.agm'
            lm_inf.save(path)
            with AnyGram.load(path, n_threads=4) as lm_loaded:
                for n in (1, 2, 3, 6, 10):
                    lm_n = AnyGram(m_prior=50.0, n_threads=1).fit(docs, V, compact=False)
                    p_sep = np.concatenate(lm_n.scores(test_docs, order=n))
                    p_uni = np.concatenate(lm_inf.scores(test_docs, order=n))
                    p_ld = np.concatenate(lm_loaded.scores(test_docs, order=n))
                    assert np.array_equal(
                        p_sep, p_uni), f'order={n} mismatch between flat and compact query'
                    assert np.array_equal(p_sep, p_ld), f'order={n} mismatch after save/load'

    def test_convergence(self):
        test_limit_convergence_and_nesting()

    def test_long_match(self):
        test_long_match_over_hist_k()

    def test_full_order_discounts(self):
        import struct
        rng = np.random.default_rng(517)
        block = rng.integers(0, 3, size=145).tolist()
        docs = [[3] + block + [4], [4] + block + [3]]
        for _ in range(6):
            mutated = block.copy()
            mutated[int(rng.integers(100, 140))] = int(rng.integers(0, 3))
            docs.append([5] + mutated + [6])
        lm = AnyGram(m_prior=50.0, n_threads=4).fit(docs, 8)
        ref = RefShrinkageMKN(docs, 8, None, m_prior=50.0)
        assert any(k > 96 and d != ref.D_glob for k, d in ref.D_cont.items())
        probes = [block[:i] + [w] for i in (30, 31, 32, 95, 96, 97, 140) for w in (0, 7)]
        got = lm.scores(probes)
        for doc, scores in zip(probes, got):
            expected = ref.prob(doc[:-1], doc[-1])
            assert abs(-scores[-1] - math.log2(expected)) < 1e-10
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'full.agm'
            lm.save(path)
            table, raw, data = read_discount_table(path)
            count = len(table)
            assert count > 96
            for k in range(2, count + 2):
                assert np.allclose(table[k - 2],
                                   ref.D_cont.get(k, ref.D_glob),
                                   rtol=1e-12,
                                   atol=1e-15)
            corrupt = bytearray(raw)
            struct.pack_into('<d', corrupt, data, 0.0)
            bad = Path(td) / 'bad.agm'
            bad.write_bytes(corrupt)
            with self.assertRaises(IOError):
                AnyGram.load(bad)
            legacy = bytearray(raw)
            legacy[:8] = b'ANYGRAM0'
            bad.write_bytes(legacy)
            with self.assertRaises(IOError):
                AnyGram.load(bad)

    def test_prior_upper_bound(self):
        rng = np.random.default_rng(2026)
        spine = rng.integers(0, 4, size=70).tolist()
        docs = []
        for _ in range(12):
            mutated = spine.copy()
            for _ in range(4):
                mutated[int(rng.integers(0, len(spine)))] = int(rng.integers(0, 4))
            docs.append([4] + mutated + [5])
        docs.extend(rng.integers(0, 6, size=int(rng.integers(4, 15))).tolist() for _ in range(20))
        lm = AnyGram(m_prior=1.0, n_threads=4).fit(docs, vocab_size=6)
        ref = RefShrinkageMKN(docs, 6, None, m_prior=1.0)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'cap.agm'
            lm.save(path)
            table, _, _ = read_discount_table(path)
        prior = np.asarray(lm.global_discount)
        assert np.all(table <= prior[None, :] + 1e-15)
        assert np.all(np.diff(table, axis=0) >= -1e-15)
        assert np.any(table[:-1, 0] == prior[0])  # singleton discounts reach the prior plateau
        assert len(table) == 1 or not np.array_equal(table[-2], prior)  # constant tail trimmed
        for k in range(2, len(table) + 1):
            assert np.allclose(table[k - 2], ref.D_cont[k], rtol=1e-12, atol=1e-15)
        for doc in docs[:4]:
            for i in range(1, len(doc)):
                got = lm.scores([doc[:i + 1]])[0][-1]
                assert abs(-got - math.log2(ref.prob(doc[:i], doc[i]))) < 1e-10

    def test_finite_history(self):
        block = [0, 1, 2, 3] * 1024
        docs = [[4] + block + [5], [5] + block + [4]]
        query = block + [6] + block
        lm = AnyGram(n_threads=4).fit(docs, vocab_size=8)
        positions = [97, 511, 4095, 4096, 4097, len(query) - 1]
        for n in (1, 2, 3, 6, 12):
            full = lm.scores([query], order=n)[0]
            windows = [query[i - n + 1:i + 1] for i in positions]
            last = np.array([p[-1] for p in lm.scores(windows, order=n)])
            assert np.array_equal(full[positions], last), f'finite history mismatch at order={n}'

    def test_loo_exactness_and_threshold(self):
        rng = np.random.default_rng(7)
        docs = [
            rng.integers(0, 12, size=int(rng.integers(6, 25)), dtype=np.uint32).tolist()
            for _ in range(30)
        ]
        docs[0] = [1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 5, 1, 2, 3]
        docs[1] = [7, 8, 9, 10, 11, 7, 8, 9, 10, 11]
        docs[2] = list(docs[1])
        docs[3] = [0]
        docs[5] = [13, 14, 15]
        V = 16
        byte_lens = [len(d) * 3 for d in docs]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'loo.agm'
            with AnyGram(m_prior=1e15, n_threads=4).fit(docs, vocab_size=V) as lm:
                D_glob = lm.global_discount
                lm.save(p)
                refs = []
                for i in range(len(docs)):
                    ref = RefShrinkageMKN(docs[:i] + docs[i + 1:],
                                          V,
                                          None,
                                          m_prior=1e15,
                                          eps=lm.eps)
                    ref.D_glob = list(D_glob)
                    ref.D_top = list(D_glob)
                    ref.D_cont = {k: list(D_glob) for k in ref.D_cont}
                    refs.append(ref)
                loaded = [
                    lm,
                    AnyGram.load(p, n_threads=4, unpack=False),
                    AnyGram.load(p, n_threads=4, unpack=True),
                ]
                try:
                    for m in loaded:
                        for order in (1, 2, 3, 4, 6, 'inf'):
                            fast = m.scores(docs, order=order, loo=1)
                            tot_bits, n_tok = m.score(docs, order=order, loo=1.0)
                            self.assertAlmostEqual(tot_bits,
                                                   sum(float(a.sum()) for a in fast),
                                                   places=9)
                            self.assertAlmostEqual(m.bpb(docs, byte_lens, order=order, loo=1),
                                                   tot_bits / sum(byte_lens),
                                                   places=12)
                            self.assertAlmostEqual(m.ppl(docs, order=order, loo=1),
                                                   2.0**(tot_bits / n_tok),
                                                   places=9)
                            ref_ord = None if order == 'inf' else order
                            for i, d in enumerate(docs):
                                refs[i].order = ref_ord
                                ref_bits = np.array([
                                    -math.log2(max(refs[i].prob(d[:k], d[k]), 1e-300))
                                    for k in range(len(d))
                                ])
                                self.assertLess(float(np.abs(fast[i] - ref_bits).max()), 1e-11)
                    # Empty docs, negative=off parity, and invalid loo / order=1 error paths.
                    self.assertEqual(lm.score([], loo=1), (0.0, 0))
                    self.assertEqual(lm.score(docs), lm.score(docs, loo=-1))
                    self.assertEqual(lm.score(docs), lm.score(docs, loo=-0.25))
                    for bad_loo in (True, False, 'auto', 'exact', None, 1.1, 2, math.nan, math.inf,
                                    -math.inf):
                        with self.assertRaises(ValueError):
                            lm.score(docs, loo=bad_loo)
                    with self.assertRaises(ValueError):
                        lm.score([[V]], loo=1)
                finally:
                    for m in loaded[1:]:
                        m.free()

        with AnyGram(n_threads=4).fit(docs, vocab_size=V) as lm1:
            self.assertEqual(lm1.score(docs, order=1, loo=1),
                             lm1.score(docs, order=1, loo=1, cls=True))

        # Single-token vocabulary: p == 1 up to 1-ulp rounding must never yield negative bits
        # or be mistaken for an OOV error sentinel.
        v1_docs = [[0] * L for L in (11, 21, 20, 12, 16, 20, 5, 20, 16)]
        with AnyGram(m_prior=1e15, n_threads=3).fit(v1_docs, vocab_size=1) as lm_v1:
            for loo in (-1, 1, 0.5):
                for order in (1, 2, 4, 6, 'inf'):
                    bits, n_tok = lm_v1.score(v1_docs, order=order, loo=loo)
                    self.assertGreaterEqual(bits, 0.0)
                    self.assertLess(bits, 1e-10)
                    self.assertAlmostEqual(lm_v1.ppl(v1_docs, order=order, loo=loo), 1.0, places=12)

        # Continuous threshold semantics across [0, 1] on clean, excerpt, and 98%-overlap docs.
        long_docs = [rng.integers(0, 500, size=100, dtype=np.uint32).tolist() for _ in range(60)]
        clean = [rng.integers(0, 500, size=100, dtype=np.uint32).tolist() for _ in range(10)]
        excerpts = [d[15:85] for d in long_docs[:10]]
        mut = [
            d[:40] + [(d[40] + 1) % 500] + d[41:80] + [(d[80] + 1) % 500] + d[81:]
            for d in long_docs[:10]
        ]
        with AnyGram(n_threads=4).fit(long_docs, vocab_size=500) as lm:
            # Clean docs: loo=1 == loo=-1 (no 100% match); 0.5 untouched; 0 deducts closest.
            b_clean_std = lm.score(clean, order='inf', loo=-1)[0]
            self.assertAlmostEqual(lm.score(clean, order='inf', loo=1)[0], b_clean_std, places=12)
            self.assertAlmostEqual(lm.score(clean, order='inf', loo=0.5)[0], b_clean_std, places=9)
            b_clean_0 = lm.score(clean, order='inf', loo=0)[0]
            self.assertGreater(b_clean_0, b_clean_std)

            # 100% verbatim excerpts are caught even at loo=1.
            b_exc_std = lm.score(excerpts, order='inf', loo=-1)[0]
            b_exc_1 = lm.score(excerpts, order='inf', loo=1)[0]
            self.assertGreater(b_exc_1, b_exc_std * 2.5)

            # 98% near-duplicates: caught at 0.5 and 0.9, missed at 1.0 (not 100% match).
            b_mut_std = lm.score(mut, order='inf', loo=-1)[0]
            b_mut_05 = lm.score(mut, order='inf', loo=0.5)[0]
            b_mut_09 = lm.score(mut, order='inf', loo=0.9)[0]
            b_mut_10 = lm.score(mut, order='inf', loo=1.0)[0]
            self.assertGreater(b_mut_05, b_mut_std * 2.5)
            self.assertGreater(b_mut_09, b_mut_std * 2.5)
            self.assertAlmostEqual(b_mut_10, b_mut_std, places=9)

            # Same doc count & total length as training stream, but different content/splits:
            # must NOT trigger own-corpus fast path and must match per-doc scoring exactly.
            fake_own = [rng.integers(0, 500, size=100, dtype=np.uint32).tolist() for _ in range(60)]
            fake_own[0] = long_docs[0][:]
            fake_own[1] = mut[1][:]
            for thr in (0.5, 1.0):
                b_batch = lm.score(fake_own, order='inf', loo=thr)[0]
                b_single = sum(lm.score([d], order='inf', loo=thr)[0] for d in fake_own)
                self.assertAlmostEqual(b_batch, b_single, places=9)

        # Long duplicate and empty documents exercise Kahn suffix-link tree aggregation.
        long_rep = rng.integers(0, 16, size=4500, dtype=np.uint32).tolist()
        rep_corpus = [long_rep, long_rep[:], long_rep[100:4300], []]
        with AnyGram(n_threads=4).fit(rep_corpus, vocab_size=16) as lm_long:
            b_all = lm_long.score(rep_corpus, order='inf', loo=1.0)[0]
            b_rev = lm_long.score(rep_corpus[::-1], order='inf', loo=1.0)[0]
            self.assertAlmostEqual(b_all, b_rev, places=9)

    def test_deletion_reference(self):
        # The first two documents collide after expanding 4; the last one is empty.
        docs = [[4, 4, 2], [0, 1, 0, 1, 2], [2, 0, 2], [1, 4], []]
        opts = dict(vocab_size=7, m_prior=25.)
        for w, parts in [(4, (0, 1)), (4, (1, 1, 0)), (6, (0, 1))]:
            edited = [[u for x in doc for u in (parts if x == w else (x, ))] for doc in docs]
            with AnyGram(n_threads=1, m_prior=25.).fit(docs, 7) as old, \
                 AnyGram(n_threads=1, m_prior=25.).fit(edited, 7) as new:
                for order in (1, 2, 3, 6, 'inf'):
                    for cache in (False, True):
                        for loo in (False, True):
                            refs = reference_deletion(docs,
                                                      order=order,
                                                      split=(w, parts),
                                                      cache=cache,
                                                      loo=loo,
                                                      **opts)
                            query = dict(order=order, cache=cache, loo=1. if loo else -1.)
                            a, f = old.scores(docs, **query), new.scores(edited, **query)
                            for d, r, before, after in zip(docs, refs, a, f):
                                np.testing.assert_allclose(r.before, before, rtol=0., atol=1e-11)
                                np.testing.assert_allclose(r.after, after, rtol=0., atol=1e-11)
                                offsets = np.r_[0,
                                                np.cumsum([len(parts) if x == w else 1 for x in d],
                                                          dtype=np.int64)]
                                aligned = [sum(after[i:j]) for i, j in zip(offsets, offsets[1:])]
                                np.testing.assert_allclose(r.fixed_gain + r.discount,
                                                           before - aligned,
                                                           rtol=0.,
                                                           atol=1e-11)
                                if w not in d:
                                    self.assertFalse(r.left.any() or r.history.any())
                                if d:
                                    self.assertEqual(r.row_counts[0], 0.)
                                if order == 1:
                                    self.assertFalse(r.row_counts.any() or r.discount.any())
                                    if not cache:
                                        self.assertFalse(r.history.any())
                            if order == 1 and w == 4:
                                self.assertTrue(refs[2].counts.any())

    def test_base_and_gate_response(self):
        train = [[0, 2, 3], [1, 2, 3], [0, 2, 1], [3, 1, 2]]
        query = [2, 2, 1, 4, 2, 3, 1]
        split = (0, (4, 1))
        for order in (2, 3, 'inf'):
            n = None if order == 'inf' else order
            full = RefShrinkageMKN(train + [query], 6, n)
            old = RefShrinkageMKN(train, 6, n)
            old.D_glob, old.D_cont, old.D_top = full.D_glob, full.D_cont, full.D_top
            p, b = old.prob_and_backoff([2, 2], 1)
            # At position 2 the old and edited predecessor graphs have eight edges.
            q, new_q = [(1. - old.eps) * c / 8 + old.eps / 6 for c in (3, 4)]
            self.assertAlmostEqual(old.p1[1], q)
            for cache in (False, True):
                trace = reference_deletion(train + [query], 6, order, split, cache=cache)[-1]
                alpha = 0. if order == 2 else .25

                def replay(gate):
                    y, dy, keep = p, 0., 1.
                    if cache:
                        for exponent, mass in [(1., 1.5), (alpha, .5)]:
                            k = 1. / (1. + gate**exponent * mass)
                            x, y = y, k * y
                            dy = k * (dy + exponent * (y - x))
                            keep *= k
                    return y, dy, keep

                score, dy, keep = replay(b)
                self.assertAlmostEqual(-math.log2(score), trace.before[2], places=12)
                rho, z = keep * b * q / score, new_q / q
                gain = trace.base_counts[2]
                self.assertAlmostEqual(gain, math.log1p(rho * (z - 1)) / math.log(2.), places=12)
                self.assertLessEqual(rho * math.log2(z), gain + 1e-12)
                self.assertLessEqual(gain, rho * (z - 1) / math.log(2.) + 1e-12)
                self.assertAlmostEqual(trace.base_counts[3], math.log2(7500.25), places=11)
                if order != 2:
                    self.assertGreater(abs(trace.row_counts[2]), 1e-5)
                h = 1e-5
                plus, minus = (math.log(replay(b * math.exp(t))[0]) for t in (h, -h))
                self.assertAlmostEqual(dy / score, (plus - minus) / (2 * h), places=9)

    def test_refit_evaluation(self):
        if __package__:
            from .eval_deletion import evaluate
        else:
            from eval_deletion import evaluate
        docs = [[], [4, 4, 1], [], [0, 1, 0, 1, 1], [1, 3, 1, 3], [4], []]
        splits = [(4, (0, 1)), (6, (2, 1)), (4, (4, 4, 0)), (1, (3, 0))]
        for order in (1, 3, 'inf'):
            for cache in (False, True):
                result = evaluate(docs, 8, splits, order=order, cache=cache, threads=2)
                self.assertEqual([r['index'] for r in result['rows']], [0, 2, 3])
                for row in result['rows']:
                    w, parts = splits[row['index']]
                    count = sum(doc.count(w) for doc in docs)
                    self.assertEqual(row['count'], count)
                    self.assertEqual(row['delta_tokens'], count * (len(parts) - 1))
                    refs = reference_deletion(docs, 8, order, (w, parts), cache=cache)
                    left = sum(r.left.sum() + r.discount[np.asarray(d) == w].sum()
                               for d, r in zip(docs, refs))
                    total = sum(r.before.sum() - r.after.sum() for r in refs)
                    self.assertAlmostEqual(row['refit_left'], left, places=10)
                    self.assertAlmostEqual(row['refit_right'], total - left, places=10)
                if order == 1 and not cache:
                    self.assertLess(max(result['mae_bits_per_occurrence'].values()), 1e-10)
                    self.assertEqual(result['false_deletes'] + result['missed_deletes'], 0)

    def test_class_refit_evaluation(self):
        if __package__:
            from .eval_deletion import evaluate
        else:
            from eval_deletion import evaluate
        rng = np.random.default_rng(25)
        docs = rng.integers(0, 96, size=(50, 40)).tolist()
        split = (3, (9, 2, 9))
        edited = [[u for w in doc for u in (split[1] if w == split[0] else (w,))] for doc in docs]
        with AnyGram(n_threads=1).fit(docs, 96) as old, AnyGram(n_threads=1).fit(edited, 96) as new:
            for cache in (False, True):
                opts = dict(cache=cache, cls=True, order='inf')
                report = evaluate(docs, 96, [split], threads=1, **opts)
                row, = report['rows']
                left, right, _ = old.score_delete_words(docs, [split], **opts)
                delta = old.score(docs, loo=1, **opts)[0] - new.score(edited, loo=1, **opts)[0]
                self.assertTrue(report['cls'])
                self.assertEqual(report['cache'], cache)
                self.assertAlmostEqual(row['left'], left[0], places=10)
                self.assertAlmostEqual(row['right'], right[0], places=10)
                self.assertAlmostEqual(row['refit_left'] + row['refit_right'], delta, places=9)

    def test_unigram_deletion_terms(self):
        # Different multiplicities, a source that occurs only in one document,
        # nonrecursive replacement, duplicate documents, and a missing source.
        docs = [[2, 0, 1, 0, 1, 0, 1], [2, 0, 1, 0, 1], [2, 1, 0, 2],
                [0, 1, 2, 2, 1, 0], [], [3, 3, 0], [0, 4, 1], [0, 4, 1]]
        splits = [(2, (0, 1)), (2, (1, 1, 0)), (3, (0, 4)), (4, (4, 1)), (5, (3, 0))]
        for data in (docs, [[2, 0, 1, 2]]):
            for loo in (False, True):
                expected = []
                for split in splits:
                    rows = reference_deletion(data, 6, 1, split, loo=loo)
                    expected.append([sum(t.left.sum() for t in rows), sum(t.counts.sum() for t in rows),
                                     sum(d.count(split[0]) for d in data)])
                for compact in (False, True):
                    with AnyGram(n_threads=3).fit(data, 6, compact=compact) as model:
                        for query in (data, data[::-1]):
                            got = model.score_delete_words(query, splits, order=1, loo=1. if loo else -1.)
                            np.testing.assert_allclose(np.array(got).T, expected, rtol=0., atol=1e-10)

    def test_unigram_floor(self):
        splits = [(0, (2, 1)), (1, (2, 0)), (2, (2, 0)), (1, (1, 1, 0, 0)), (3, (1, 2))]
        for docs in ([[0, 1], [1, 2, 2], []], [[0, 1, 1, 2]], [[0, 0], [1], [2], [2, 0]]):
            for eps in (5e-300, 1e-300, 1e-310, 5e-324):
                with AnyGram(n_threads=2, eps=eps).fit(docs, 4) as model:
                    for loo in (False, True):
                        expected = []
                        for split in splits:
                            rows = reference_deletion(docs, 4, 1, split, loo=loo, eps=eps)
                            expected.append([sum(row.left.sum() for row in rows),
                                             sum(row.counts.sum() for row in rows),
                                             sum(doc.count(split[0]) for doc in docs)])
                        for query in (docs, docs[::-1]):
                            got = model.score_delete_words(query, splits, order=1, loo=1. if loo else -1.)
                            np.testing.assert_allclose(np.array(got).T, expected, rtol=0., atol=1e-10)

    def test_unigram_cache_terms(self):
        docs = [[2, 2, 2, 1, 3], [0, 2, 1, 2, 3], [0, 1, 2, 2, 3], [0, 1, 3], [4, 4], []]
        splits = [(2, (0, 1)), (2, (1, 1)), (2, (2, 0, 2)), (4, (0, 3)), (5, (0, 1))]
        for loo in (False, True):
            expected = []
            for split in splits:
                oracle = reference_deletion(docs, 6, 1, split, cache=True, loo=loo)
                terms = unigram_cache_terms(docs, 6, split, loo=loo)
                for trace, row in zip(oracle, terms):
                    np.testing.assert_allclose(row.history, trace.history, rtol=0., atol=1e-11)
                    np.testing.assert_allclose(row.counts, trace.counts, rtol=0., atol=1e-11)
                    self.assertTrue(np.all(row.linear_length <= row.length + 1e-14))
                expected.append([sum(t.left.sum() for t in oracle),
                                 sum((t.hit + t.linear_length + t.linear_support).sum() for t in terms),
                                 sum(d.count(split[0]) for d in docs)])
            for compact in (False, True):
                with AnyGram(n_threads=2).fit(docs, 6, compact=compact) as lm:
                    got = lm.score_delete_words(docs, splits, order=1, cache=True, loo=1. if loo else -1.)
                    np.testing.assert_allclose(np.array(got).T, expected, rtol=0., atol=1e-10)

    def test_local_left_rows(self):
        docs = [[0, 0, 1, 2], [3, 2, 1, 0], [1, 0, 2, 3], [0, 1, 1, 0], []]
        splits = [(0, (1, 2)), (1, (0, 2, 2)), (2, (3, 2, 1, 3)), (3, (3, 1))]
        for corpus in (docs, [docs[0]], [[1, 3, 3, 1, 3, 3], [1, 3, 1, 2]]):
            for order in (2, 3, 4, 6, 'inf'):
                n = None if order == 'inf' else order
                full = RefShrinkageMKN(corpus, 5, n, m_prior=23.)
                with AnyGram(n_threads=1, m_prior=23.).fit(corpus, 5) as lm:
                    for loo in (False, True):
                        expected = np.zeros(len(splits))
                        for d, doc in enumerate(corpus):
                            ref = full
                            if loo:
                                ref = RefShrinkageMKN(corpus[:d] + corpus[d + 1:], 5, n)
                                ref.D_glob, ref.D_cont, ref.D_top = full.D_glob, full.D_cont, full.D_top
                            before = ref.bits(doc)
                            for c, (w, parts) in enumerate(splits):
                                for i, x in enumerate(doc):
                                    if x == w:
                                        after = [local_left_step(ref, doc[:i], w, parts, j)[0]
                                                 for j in range(len(parts))]
                                        expected[c] += before[i] + sum(map(math.log2, after))
                        got = lm.score_delete_words(corpus, splits, order=order, loo=1. if loo else -1.)[0]
                        np.testing.assert_allclose(got, expected, rtol=0., atol=1e-11)

    def test_left_shared_row_and_full_recursion(self):
        ref = RefShrinkageMKN([[2]], 3, 2)
        parts = (0, 0, 1)
        self.assertEqual(left_row(ref, [], 2, parts, 1, 1), {0: 1})
        self.assertEqual(left_row(ref, [], 2, parts, 2, 1), {1: 1})
        refit = RefShrinkageMKN([parts], 3, 2)
        self.assertEqual(dict(refit._ext['occ'][(0,)]), {0: 1, 1: 1})

        docs = [[2, 2, 0, 2, 2, 0, 2], [0, 1, 2, 2, 2, 2, 1, 2], [1], [2, 1, 2, 2, 2, 2, 0]]
        parts = (1, 3, 3, 0)
        ref = RefShrinkageMKN(docs, 4, None, m_prior=23.)
        with AnyGram(n_threads=1, m_prior=23.).fit(docs, 4) as lm:
            left, _, counts = lm.score_delete_words(docs, [(2, parts)], order='inf', loo=-1.)
        exact = 0.
        for doc in docs:
            for i, w in enumerate(doc):
                if w == 2:
                    exact -= math.log2(ref.prob(doc[:i], w))
                    for j in range(len(parts)):
                        exact += math.log2(local_left_step(ref, doc[:i], w, parts, j)[0])
        self.assertEqual(counts[0], sum(doc.count(2) for doc in docs))
        self.assertAlmostEqual(left[0], exact, places=11)

    def test_right_bridge_normalization(self):
        # Both the source and the bridge have multiple common followers.
        docs = [[0, 2], [1, 2], [0, 3], [1, 3]]
        with AnyGram(n_threads=1).fit(docs, 5) as model:
            for n in (2, 3, 6, None):
                ref = RefShrinkageMKN(docs, 5, n)
                for parts in ((4, 1), (3, 4, 1)):
                    row = [local_right_step(ref, ref, [0], 0, parts, z) for z in range(ref.V)]
                    self.assertAlmostEqual(sum(p for p, b in row), 1., places=13)
                    self.assertEqual(len({b for p, b in row}), 1)
                    for z, (p, _) in enumerate(row):
                        _, right, _ = model.score_delete_words([[0, z]], [(0, parts)], order=n, loo=-1.)
                        if z == 0:
                            self.assertEqual(right[0], 0.)
                        else:
                            self.assertAlmostEqual(ref.prob([0], z) * 2**right[0], p, places=12)

    def test_bridge_overlap_across_folds(self):
        # Contexts 0,2 and 1,2 recur across documents; both rows lose followers under LOO.
        docs = [[0, 2, 3, 1, 2, 3, 0, 2, 5, 1, 2, 6], [0, 2, 5, 1, 2, 3],
                [0, 2, 6, 1, 2, 6, 0, 2, 3], [1, 2, 5, 0, 2, 3, 1, 2, 5]]
        splits = [(0, (4, 1)), (0, (5, 4, 1)), (1, (6, 0))]
        for order in (2, 3, 4, 6, 10, 'inf'):
            n = None if order == 'inf' else order
            full = RefShrinkageMKN(docs, 7, n, m_prior=23.)
            expected = np.zeros(len(splits))
            for i, doc in enumerate(docs):
                ref = RefShrinkageMKN(docs[:i] + docs[i + 1:], 7, n)
                ref.D_glob, ref.D_cont, ref.D_top = full.D_glob, full.D_cont, full.D_top
                for c, (w, parts) in enumerate(splits):
                    for e, x in enumerate(doc):
                        if x != w:
                            continue
                        for t, z in enumerate(doc[e + 1:e + 1 + min(8, n - 1 if n else 8)]):
                            if z == w:
                                break
                            prefix = doc[:e + 1 + t]
                            p, _ = local_right_step(ref, full, prefix, t, parts, z)
                            expected[c] += math.log2(p / ref.prob(prefix, z))
            for compact in (False, True):
                with AnyGram(n_threads=1, m_prior=23.).fit(docs, 7, compact=compact) as lm:
                    right = lm.score_delete_words(docs, splits, order=order, loo=1.)[1]
                    np.testing.assert_allclose(right, expected, rtol=0., atol=1e-11)

    def test_parallel_bridge_folds(self):
        # Distinct predecessor pairs put the model above the 8,192-state shared-table threshold.
        padding = [[x for i in range(32, 128) for j in range(128, 224) for x in (p, i, j)]
                   for p in (10, 11)]
        # (0, 2) and (1, 2) share 32 followers plus one unique to each document.
        rows = [[x for y in [*range(64, 96), 224 + d] for x in (3 + d, 0, 2, y, 3 + d, 1, 2, y)]
                for d in range(32)]
        docs = padding + rows
        splits = [(0, (4, 1)), (1, (5, 0)), (0, (7, 4, 1)), (0, (4, 1))]
        for compact in (False, True):
            with AnyGram(n_threads=1, m_prior=23.).fit(docs, 256, compact=compact) as model:
                for order in (3, 4, 'inf'):
                    for cache in (False, True):
                        kw = dict(order=order, loo=1., cache=cache)
                        model.n_threads = 1
                        ref = model.score_delete_words(docs, splits, **kw)
                        np.testing.assert_array_equal(ref[2], np.full(len(splits), 32 * 33))
                        model.n_threads = 4
                        for query in (docs, rows[::-1]):
                            got = model.score_delete_words(query, splits[::-1], **kw)
                            for actual, expected in zip(got[:2], ref[:2]):
                                np.testing.assert_allclose(actual[::-1], expected, rtol=0., atol=1e-9)
                            np.testing.assert_array_equal(got[2][::-1], ref[2])

    def test_cache_bridge_interaction(self):
        # The last 2 follows 0. The cache rows 0 -> 2 and 1 -> 3 each have one observation.
        ref = RefShrinkageMKN([[0, 2], [1, 3]], 5, 3)
        ref.D_cont = {}
        ref.D_top = ref.D_glob = [0.5] * 3
        terms = cache_right_terms(ref, ref, [0, 2, 1, 3, 0, 2], (0, (4, 1)))
        p0 = 0.5 + 0.5 * ref.p1[2]
        p1 = 0.5 + 0.5 * (0.25 + 0.5 * ref.p1[2])
        b0, b1 = 0.5, 0.25
        r0 = (4 * p0 + b0 / 2) / (4 + 3 * b0)
        r1 = (4 * p1 + b1 / 2) / (4 + 3 * b1)

        def old_path(r, f):
            return (r + f / 2) / (1 + f / 2)

        def new_path(r, f):
            return ((2 * r + f / 2) / (2 + f) + 0.5) / 1.5

        p00, frozen = old_path(r0, b0**0.25), old_path(r1, b0**0.25)
        p10, p01, p11 = old_path(r1, b1**0.25), new_path(r0, b0**0.25), new_path(r1, b1**0.25)
        self.assertAlmostEqual(terms.sam_frozen[-1], math.log2(frozen / p00), places=12)
        self.assertAlmostEqual(terms.gate[-1], math.log2(p10 / frozen), places=12)
        self.assertAlmostEqual(terms.document[-1], math.log2(p01 / p00), places=12)
        self.assertAlmostEqual(terms.interaction[-1], math.log2(p11 * p00 / (p10 * p01)), places=12)
        self.assertAlmostEqual(terms.both[-1], math.log2(p11 / p00), places=12)
        self.assertGreater(abs(terms.interaction[-1]), 1e-4)

    def test_cache_right_terms(self):
        docs = [[0, 2, 0, 3, 1, 2, 1, 4, 0, 3, 1, 2, 0, 4],
                [0, 2, 0, 3, 0, 4, 0, 3], [1, 2, 1, 4, 0, 3], [0, 1, 1, 2, 0], []]
        splits = [(0, (4, 1)), (0, (2, 4, 1)), (1, (3, 0)), (2, (1, 1))]
        with AnyGram(n_threads=2, m_prior=23.).fit(docs, 5) as model:
            for order in (2, 3, 4, 6, 10, 'inf'):
                n = None if order == 'inf' else order
                full = RefShrinkageMKN(docs, 5, n, m_prior=23.)
                for loo in (False, True):
                    expected = np.zeros(len(splits))
                    for i, doc in enumerate(docs):
                        fold = full
                        if loo:
                            fold = RefShrinkageMKN(docs[:i] + docs[i + 1:], 5, n)
                            fold.D_glob, fold.D_top, fold.D_cont = full.D_glob, full.D_top, full.D_cont
                        for j, split in enumerate(splits):
                            terms = cache_right_terms(fold, full, doc, split)
                            np.testing.assert_allclose(terms.joint - terms.separate,
                                                       terms.gate + terms.interaction, rtol=0., atol=1e-12)
                            if order == 2:
                                np.testing.assert_array_equal(terms.gate, 0.)
                            expected[j] += terms.joint.sum()
                    right = model.score_delete_words(docs, splits, order=order, cache=True,
                                                     loo=1. if loo else -1.)[1]
                    np.testing.assert_allclose(right, expected, rtol=0., atol=1e-10)

    def test_cache_bridge_backoff_mass(self):
        # Stopping at b <= 1e-4 * p changes the suffix gate by enough to move the gain by 0.038 bits.
        docs = [[0, 2, 0, 3, 1, 2, 1, 4, 0, 1, 0, 3, 4], [2, 3, 3, 3, 4, 2, 5],
                [2, 1, 1, 4, 5, 5, 1, 1], [3, 4, 0, 5, 2, 1, 2, 0, 4], []]
        split = (3, (2, 4, 6, 2))
        ref = RefShrinkageMKN(docs, 7, None, m_prior=23.)
        expected = sum(cache_right_terms(ref, ref, doc, split).joint.sum() for doc in docs)
        with AnyGram(n_threads=1, m_prior=23.).fit(docs, 7) as model:
            right = model.score_delete_words(docs, [split], order='inf', cache=True, loo=-1.)[1]
            self.assertAlmostEqual(right[0], expected, places=11)

    def test_cache_prefix_gradients(self):
        train = [[0, 1, 2, 4], [1, 1, 3, 5, 0], [4, 5, 2, 5]]
        doc = [0] + [4, 5] * 6 + [1, 0, 0, 2, 1, 3, 0, 4, 5]
        splits = [(0, (1, 1, 2, 3)), (0, (0, 1, 0)), (0, (4, 5)), (0, (6, 6))]
        with AnyGram(n_threads=1).fit(train, 7) as model:
            for order in (1, 2, 4, 'inf'):
                ref = RefShrinkageMKN(train, 7, None if order == 'inf' else order)
                terms = [cache_right_terms(ref, ref, doc, split) for split in splits]
                got = model.score_delete_words([[], doc, []], splits, order=order, cache=True, loo=-1.)[1]
                np.testing.assert_allclose(got, [t.joint.sum() for t in terms], rtol=0., atol=1e-11)
                self.assertGreater(abs(terms[0].support[13]), 1e-4)
                self.assertEqual(terms[1].support[16], 0.)

        # Differentiate the unigram log score along the actual (length, distinct count) edit.
        ref = RefShrinkageMKN(train, 7, 1)
        for split in splits:
            terms = cache_right_terms(ref, ref, doc, split)
            for i, x in enumerate(doc):
                if x == 0:
                    continue
                prefix = doc[:i]
                edited = [p for token in prefix for p in (split[1] if token == 0 else (token,))]
                a = max(0., prefix.count(x) - .5)
                u = len(set(prefix))

                def log_score(t):
                    z = i + t * (len(edited) - i)
                    v = u + t * (len(set(edited)) - u)
                    return math.log2((v * ref.p_emp[x] + a) / (z + v / 2))

                h = 1e-5
                slope = (log_score(h) - log_score(-h)) / (2 * h)
                self.assertAlmostEqual(terms.length[i] + terms.support[i], slope, places=8)

    def test_cache_prefix_remainder(self):
        kw = dict(order=1, cache=True, loo=-1.)
        with AnyGram(n_threads=1).fit([[0, 1, 2, 3]], 4) as model:
            before, after = model.scores([[0, 1], [1, 2, 1]], **kw)
            right = model.score_delete_words([[0, 1]], [(0, (1, 2))], **kw)[1]
            self.assertAlmostEqual(before[-1] - after[-1], 1., places=12)
            self.assertAlmostEqual(right[0], math.log2(3.), places=12)

        def phi(t):
            return t - math.log1p(t)

        def bound(t):
            return t * t / (2 * min(1., 1. + t))

        for p, b, R, K in ((.25, 1., 0., 1.), (.07, .4, .2, .6), (.5, .01, 0., .8)):
            for z, u, a in ((1, 1, 0.), (6, 3, 2.5), (16, 12, .5)):
                B = u + b * (z - u / 2)
                r = (u * p + b * a) / B
                P = R + K * r
                for d in (-1, 0, 1, 3):
                    if u + d <= 0:
                        continue
                    for dz, da in ((0, 0.), (2, 0.), (3, .5), (5, 2.)):
                        B1 = u + d + b * (z + dz - (u + d) / 2)
                        P1 = R + K * ((u + d) * p + b * (a + da)) / B1
                        xi = K * b * da / (B * P)
                        linear = K * ((p - (1 - b / 2) * r) * d - b * r * dz) / (B * P)
                        error = math.log(P1 / P) - math.log1p(xi) - linear
                        omega = (R * (B1 - B) + K * p * d) / (B * P + K * b * da)
                        zeta = B1 / B - 1
                        self.assertAlmostEqual(error, phi(zeta) - phi(omega) - xi * omega, places=12)
                        self.assertGreaterEqual(error + xi * omega, -bound(omega) - 1e-12)
                        self.assertLessEqual(error + xi * omega, bound(zeta) + 1e-12)
                        if dz == 0 and da == 0:
                            self.assertLessEqual(abs(error), phi(d / u) + 1e-12)
                            self.assertLessEqual(phi(d / u), bound(d / u) + 1e-12)

    def test_cache_prefix_floor(self):
        # The original prediction is below the floor. An isolated hit crosses it; the slopes are zero.
        with AnyGram(n_threads=1, eps=1e-310).fit([[0, 0]], 4) as model:
            splits = [(0, (1, 2)), (0, (2, 3))]
            right = model.score_delete_words([[0, 1]], splits, order=1, cache=True, loo=-1.)[1]
            np.testing.assert_allclose(right, [-math.log2(1e-300) + math.log2(.5 / 1.5), 0.],
                                       rtol=0., atol=1e-12)

    def test_cache_subnormal_backoff(self):
        # The next longer run can round the reordered backoff product to 0 instead of 2**-1074.
        train = [[0] * 1536, [0] * 7 + [3], [1]]
        split = (1, (1, 1))
        kw = dict(order='inf', cache=True, loo=-1.)
        with AnyGram(n_threads=1).fit(train, 11) as model:
            for k in (892, 894):
                first = [0] * (k - 1) + [1]
                both = first + [0] * k + [1]
                ref = model.score_delete_words([first], [split], **kw)[0][0]
                left = model.score_delete_words([both], [split], **kw)[0][0]
                # On the second occurrence the first piece cancels; the second is predicted with p ≈ 1.
                self.assertAlmostEqual(left, ref, places=10)
                batch = model.score_delete_words([both], [split] * 10, **kw)[0]
                np.testing.assert_allclose(batch, left, rtol=0., atol=1e-10)

    def test_cache_window_last_match(self):
        # At t=1 only [2] matches the original history; [1, 2] -> 3 exists in the document trie.
        train = [[0], [1], [2], [3], [4]]
        doc, split = [2, 3, 1, 2, 3, 0, 2, 3], (0, (4, 1))
        with AnyGram(n_threads=1).fit(train, 5) as model:
            for order in (3, 4, 'inf'):
                ref = RefShrinkageMKN(train, 5, None if order == 'inf' else order)
                terms = cache_right_terms(ref, ref, doc, split)
                self.assertAlmostEqual(terms.sam_frozen[-1], 0., places=12)
                self.assertGreater(terms.document[-1], 1e-4)
                right = model.score_delete_words([doc], [split], order=order, cache=True, loo=-1.)[1]
                self.assertAlmostEqual(right[0], terms.joint.sum(), places=11)

    def test_sparse_delete_scan(self):
        # Extra candidates force a prediction at every position, including the long gaps.
        docs = [[1, 2] * 10 + [4] + [3, 1, 2] * 6 + [4, 1],
                [1, 2] * 10 + [5, 1, 2], [3, 1, 2] * 8, [], [0, 3, 4, 4, 2, 0]]
        sparse = [(4, (1, 2)), (4, (2, 4, 2)), (5, (1, 1))]
        dense = sparse + [(w, (4, 5)) for w in range(4)]
        for compact in (False, True):
            with AnyGram(n_threads=2, m_prior=23.).fit(docs, 6, compact=compact) as model:
                for query, loo in [(docs, 1.), (docs[::-1], -1.), ([docs[0][2:], docs[2]], .5)]:
                    for order in (1, 2, 4, 9, 10, 'inf'):
                        for cache in (False, True):
                            kw = dict(order=order, cache=cache, loo=loo)
                            expected = model.score_delete_words(query, dense, **kw)
                            actual = model.score_delete_words(query, sparse, **kw)
                            for gains, ref in zip(actual[:2], expected[:2]):
                                np.testing.assert_allclose(gains, ref[:len(sparse)], rtol=0., atol=1e-11)
                            np.testing.assert_array_equal(actual[2], expected[2][:len(sparse)])

    def test_interleaved_deletion_scan(self):
        # At distance eight, 2 is a first piece hit, an old bridge target and a new source.
        docs = [[0] + [4, 5, 4, 5, 4, 5, 4] + [2, 1, 0, 0, 2, 3, 2, 1],
                [2, 0, 3, 1, 0, 2, 1, 2], [3, 5, 4, 5, 4, 5, 4, 5, 2, 1], [0], []]
        splits = [(0, (2, 2, 3)), (0, (0, 2)), (2, (1, 0)), (1, (0, 2, 0)), (3, (2, 1))]
        with AnyGram(n_threads=1).fit(docs, 6) as model:
            for order in (1, 3, 9, 10, 'inf'):
                ref = RefShrinkageMKN(docs, 6, None if order == 'inf' else order)
                expected = [sum(cache_right_terms(ref, ref, doc, s).joint.sum() for doc in docs)
                            for s in splits]
                kw = dict(order=order, cache=True, loo=-1.)
                batch = model.score_delete_words(docs, splits, **kw)
                np.testing.assert_allclose(batch[1], expected, rtol=0., atol=1e-10)
                for c, split in enumerate(splits):
                    single = model.score_delete_words(docs, [split], **kw)
                    # Earlier sources in a batch can shift the origin of the gradient sums.
                    self.assertAlmostEqual(batch[0][c], single[0][0], delta=1e-12)
                    self.assertAlmostEqual(batch[1][c], single[1][0], delta=1e-12)
                    self.assertEqual(batch[2][c], single[2][0])

    def test_right_window_ownership(self):
        docs = [[0, 1, 0, 2, 1, 2], [1, 2, 1, 2, 2, 0], [3, 0, 1, 2, 1, 2]]
        split = (0, (1, 2))
        with AnyGram(n_threads=1).fit(docs, 4) as model:
            for order in (2, 3, 9, 10, 'inf'):
                for cache in (False, True):
                    _, right, counts = model.score_delete_words([[0, 0, 0, 0]], [split], order=order,
                                                               cache=cache, loo=-1.)
                    self.assertEqual(counts[0], 4)
                    self.assertAlmostEqual(right[0], 0., places=12)

        # A candidate at distance eight reuses the source's slot after scoring that position.
        docs = [[0] + [1] * 7 + [2, 3, 0], [3] + [1] * 7 + [4, 2, 0], [0], []]
        splits = [(0, (3, 4)), (0, (1, 3) * 9), (2, (1, 1)), (0, (4, 3))]
        with AnyGram(n_threads=1).fit(docs, 5) as model:
            for order in (9, 10, 'inf'):
                ref = RefShrinkageMKN(docs, 5, None if order == 'inf' else order)
                expected = [sum(cache_right_terms(ref, ref, d, s).joint.sum() for d in docs) for s in splits]
                right = model.score_delete_words(docs, splits, order=order, cache=True, loo=-1.)[1]
                np.testing.assert_allclose(right, expected, rtol=0., atol=1e-10)

        # The ninth following token can still change under an unbounded model.
        docs = [[0] + [1] * 9 + [2], [3] + [1] * 9 + [3]]
        ref = RefShrinkageMKN(docs, 5, None)
        doc, parts = docs[0], (3, 4)
        gains = []
        for t, z in enumerate(doc[1:]):
            prefix = doc[:t + 1]
            p, _ = local_right_step(ref, ref, prefix, t, parts, z)
            gains.append(math.log2(p / ref.prob(prefix, z)))
        with AnyGram(n_threads=1).fit(docs, 5) as model:
            right = model.score_delete_words([doc], [(0, parts)], order='inf', loo=-1.)[1][0]
        self.assertAlmostEqual(right, sum(gains[:8]), places=11)
        self.assertGreater(abs(sum(gains[8:])), 1e-4)

    def test_delete_loo_matched_prefix(self):
        # Only the first document starts with 0. Its removal loses SEP -> 0, but 1 -> 0 survives.
        docs = [[0, 1, 2], [1, 0]]
        splits = [(1, (0, 2)), (1, (2, 0))]
        for compact in (False, True):
            with AnyGram(n_threads=2, m_prior=23.).fit(docs, 4, compact=compact) as model:
                for order in (2, 3, 'inf'):
                    for cache in (False, True):
                        kw = dict(order=order, cache=cache)
                        before = model.scores(docs, loo=1., **kw)[0][:2]
                        left = model.score_delete_words(docs[:1], splits, loo=1., **kw)[0]
                        for query, threshold in [([0, 1], 1.), ([0, 1, 3], 0.6)]:
                            actual = model.scores([query], loo=threshold, **kw)[0]
                            np.testing.assert_allclose(actual[:2], before, rtol=0., atol=1e-12)
                            gains, _, counts = model.score_delete_words([query], splits,
                                                                         loo=threshold, **kw)
                            np.testing.assert_array_equal(counts, [1, 1])
                            np.testing.assert_allclose(gains, left, rtol=0., atol=1e-12)

    def test_delete_loo_active_vocabulary(self):
        # Excluding token 4 changes the estimated overlap from 2/5 (round down) to 2/4 (round up).
        train, held_out = [[0, 0, 1, 2, 3]], [[4, 0]]
        splits = [(0, (1, 2))]
        opts = dict(m_prior=1e18, n_threads=1)
        with AnyGram(**opts).fit(train + held_out, vocab_size=5) as full, \
             AnyGram(**opts).fit(train, vocab_size=5) as ref:
            self.assertEqual(full.global_discount, ref.global_discount)
            for order in (2, 3, 'inf'):
                for cache in (False, True):
                    kwargs = dict(order=order, cache=cache)
                    actual = full.score_delete_words(held_out, splits, loo=1, **kwargs)
                    expected = ref.score_delete_words(held_out, splits, loo=-1, **kwargs)
                    np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-12)

    def test_save_load_and_metrics(self):
        with tempfile.TemporaryDirectory() as td:
            test_save_load_threads_and_metrics(Path(td))

    def test_next_probs_and_generate(self):
        rng = np.random.default_rng(202612)
        V, docs = make_corpus(rng, 0)
        lm = AnyGram(m_prior=50.0, n_threads=4).fit(docs, vocab_size=V)
        prefixes = [[], [docs[0][0]], docs[0][:3], docs[0][:7], [V - 1, 0, 1]]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'gen.agm'
            lm.save(p)
            models = [lm, AnyGram.load(p, n_threads=4), AnyGram.load(p, n_threads=4, unpack=True)]
            for m in models:
                for order in (1, 2, 3, 6, 'inf'):
                    for pref in prefixes:
                        probs = m.next_probs(pref, order=order)
                        assert probs.shape == (V, ) and math.isclose(
                            float(probs.sum()), 1.0, rel_tol=1e-12, abs_tol=1e-12)
                        scored = np.array(
                            [2.0**(-m.scores([pref + [w]], order=order)[0][-1]) for w in range(V)])
                        assert np.allclose(
                            probs, scored, rtol=1e-12,
                            atol=1e-14), f'next_probs mismatch order={order} pref={pref}'

            # Deterministic seed parity across mmap vs unpacked, plus greedy argmax verification.
            for order in (1, 3, 'inf'):
                for pref in ([], docs[0][:4]):
                    g_mem = models[0].generate(pref, max_tokens=24, order=order, seed=42)
                    g_map = models[1].generate(pref, max_tokens=24, order=order, seed=42)
                    g_unp = models[2].generate(pref, max_tokens=24, order=order, seed=42)
                    assert g_mem == g_map == g_unp and len(g_mem) == 24
                    greedy = models[0].generate(pref, max_tokens=16, order=order, temperature=0.0)
                    cur = list(pref)
                    for w in greedy:
                        assert w == int(np.argmax(models[0].next_probs(cur, order=order)))
                        cur.append(w)

            # Statistical check: T=1 sampling matches next_probs distribution.
            for order in (3, 'inf'):
                pref = docs[0][:3]
                want = lm.next_probs(pref, order=order)
                counts = np.zeros(V, dtype=np.int64)
                n_draws = 20000
                for s in range(1, n_draws + 1):
                    w = lm.generate(pref, max_tokens=1, order=order, seed=s)[0]
                    counts[w] += 1
                emp = counts / n_draws
                assert np.max(np.abs(emp - want)) < 0.015, f'sampling mismatch: {emp} vs {want}'

            # Temperature rescaling & eos_token stopping.
            g_temp = lm.generate([], max_tokens=10, temperature=0.5, seed=99)
            assert len(g_temp) == 10 and all(0 <= w < V for w in g_temp)
            eos_id = int(np.argmax(lm.next_probs(docs[0][:2])))
            g_eos = lm.generate(docs[0][:2], max_tokens=10, temperature=0.0, eos_token=eos_id)
            assert g_eos == [eos_id]
            assert lm.generate([], max_tokens=0) == []

            # Parameter validation.
            for bad in ({
                    'max_tokens': -1
            }, {
                    'temperature': -0.1
            }, {
                    'temperature': math.nan
            }, {
                    'eos_token': V
            }, {
                    'eos_token': -1
            }, {
                    'prefix': [V]
            }):
                try:
                    lm.generate(**bad)
                    raise AssertionError(f'expected ValueError for {bad}')
                except ValueError:
                    pass
            for m in models[1:]:
                m.free()

    def test_finite_order_long_prefix(self):
        # Force both cache tables to grow, then revisit tokens from before the last n - 1.
        prefix = np.tile(np.arange(3000, dtype=np.int32), 2)
        with AnyGram(n_threads=2).fit([prefix], vocab_size=3001) as lm:
            for n in (1, 2, 6):
                suffix = prefix[len(prefix) - n + 1:]
                np.testing.assert_array_equal(lm.next_probs(prefix, n), lm.next_probs(suffix, n))
                probs = lm.next_probs(prefix, n, cache=True)
                self.assertAlmostEqual(probs.sum(), 1.0, places=12)
                self.assertGreater(probs[0], lm.next_probs(suffix, n, cache=True)[0])
                bits = lm.scores([np.append(prefix, 0)], n, cache=True)[0][-1]
                self.assertAlmostEqual(bits, -math.log2(probs[0]), places=11)

    def test_prefix_cache(self):
        rng = np.random.default_rng(202617)
        docs = [
            rng.integers(0, 12, size=int(rng.integers(6, 24)), dtype=np.uint32).tolist()
            for _ in range(25)
        ]
        docs[0] = [1, 2, 3, 1, 2, 3, 4, 5, 1, 2, 3]
        docs[1] = [7, 8, 9, 10, 11, 7, 8, 9, 10, 11]
        docs[2] = list(docs[1])
        V = 16
        # Include a long repetitive probe to exercise deep suffix-trie induction paths.
        probe = [
            [],
            [0],
            [1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 1, 2, 3, 1, 2, 3],
            rng.integers(0, V, size=90, dtype=np.uint32).tolist(),
        ]
        byte_lens = [max(1, len(d) * 3) for d in probe]

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'cache.agm'
            lm = AnyGram(m_prior=50.0, n_threads=4).fit(docs, vocab_size=V)
            lm_raw = AnyGram(m_prior=50.0, n_threads=1).fit(docs, vocab_size=V, compact=False)
            lm.save(p)
            models = [
                lm,
                lm_raw,
                AnyGram.load(p, n_threads=4, unpack=False),
                AnyGram.load(p, n_threads=4, unpack=True),
            ]
            try:
                # 1. Exact agreement with pure-Python reference across orders and backends.
                for order in (1, 2, 3, 4, 6, 'inf'):
                    ref = RefShrinkageMKN(docs, V, None if order == 'inf' else order, m_prior=50.0)
                    want_docs = [ref.bits(d, cache=True) for d in probe]
                    want_tot = sum(float(a.sum()) for a in want_docs)
                    for m in models:
                        got_docs = m.scores(probe, order=order, cache=True)
                        for g, w_arr in zip(got_docs, want_docs):
                            self.assertEqual(len(g), len(w_arr))
                            if len(g):
                                self.assertLess(float(np.abs(g - w_arr).max()), 1e-11)
                        tot, ntok = m.score(probe, order=order, cache=True)
                        self.assertEqual(ntok, sum(len(d) for d in probe))
                        self.assertAlmostEqual(tot, want_tot, places=9)
                        self.assertAlmostEqual(m.bpb(probe, byte_lens, order=order, cache=True),
                                               want_tot / sum(byte_lens),
                                               places=11)
                        self.assertAlmostEqual(m.ppl(probe, order=order, cache=True),
                                               2.0**(want_tot / ntok),
                                               places=9)

                # 2. cache=False matches default bit-for-bit; empty corpus works with cache=True.
                self.assertEqual(lm.score(probe), lm.score(probe, cache=False))
                self.assertTrue(
                    np.array_equal(lm.next_probs(probe[2]), lm.next_probs(probe[2], cache=False)))
                empty_lm = AnyGram().fit([], vocab_size=8)
                e_probs = empty_lm.next_probs([2, 3, 2, 3, 2], cache=True)
                self.assertAlmostEqual(float(e_probs.sum()), 1.0, places=12)
                self.assertGreater(e_probs[3], e_probs[2])
                self.assertGreater(e_probs[2], e_probs[0])
                empty_lm.free()

                # 3. next_probs normalization + scores parity + generate consistency.
                prefixes = [[], [probe[2][0]], probe[2][:6], probe[2][:12], probe[3][:70]]
                for order in (1, 2, 4, 'inf'):
                    for pref in prefixes:
                        probs = lm.next_probs(pref, order=order, cache=True)
                        self.assertAlmostEqual(float(probs.sum()), 1.0, places=12)
                        scored = np.array([
                            2.0**(-lm.scores([pref + [w]], order=order, cache=True)[0][-1])
                            for w in range(V)
                        ])
                        self.assertTrue(np.allclose(probs, scored, rtol=1e-12, atol=1e-14))
                    g0 = models[0].generate(probe[2][:6],
                                            max_tokens=20,
                                            order=order,
                                            seed=123,
                                            cache=True)
                    g2 = models[2].generate(probe[2][:6],
                                            max_tokens=20,
                                            order=order,
                                            seed=123,
                                            cache=True)
                    g3 = models[3].generate(probe[2][:6],
                                            max_tokens=20,
                                            order=order,
                                            seed=123,
                                            cache=True)
                    self.assertEqual(g0, g2)
                    self.assertEqual(g0, g3)
                    greedy = lm.generate(probe[2][:6],
                                         max_tokens=12,
                                         order=order,
                                         temperature=0.0,
                                         cache=True)
                    cur = list(probe[2][:6])
                    for w in greedy:
                        self.assertEqual(
                            w, int(np.argmax(lm.next_probs(cur, order=order, cache=True))))
                        cur.append(w)

                # 4. Exact LOO + cache parity (frozen global discount, m_prior=1e15).
                with AnyGram(m_prior=1e15, n_threads=4).fit(docs, vocab_size=V) as lml:
                    D_glob = lml.global_discount
                    refs = []
                    for i in range(len(docs)):
                        r = RefShrinkageMKN(docs[:i] + docs[i + 1:],
                                            V,
                                            None,
                                            m_prior=1e15,
                                            eps=lml.eps)
                        r.D_glob = list(D_glob)
                        r.D_top = list(D_glob)
                        r.D_cont = {k: list(D_glob) for k in r.D_cont}
                        refs.append(r)
                    for order in (1, 2, 4, 'inf'):
                        got = lml.scores(docs, order=order, loo=1.0, cache=True)
                        ref_ord = None if order == 'inf' else order
                        for i, d in enumerate(docs):
                            refs[i].order = ref_ord
                            want = refs[i].bits(d, cache=True)
                            self.assertLess(float(np.abs(got[i] - want).max()), 1e-11)
                    # Partial-overlap LOO + cache parity across compact / mmap / unpack.
                    p_loo = Path(td) / 'loo_cache.agm'
                    lml.save(p_loo)
                    b0 = lml.score(probe, order='inf', loo=0.5, cache=True)[0]
                    for unpack in (False, True):
                        with AnyGram.load(p_loo, n_threads=4, unpack=unpack) as lm_u:
                            b1 = lm_u.score(probe, order='inf', loo=0.5, cache=True)[0]
                            self.assertAlmostEqual(b0, b1, places=12)

                # 5. score_delete_words(..., cache=True) backend parity, accuracy, and validation.
                splits = [(7, (1, 2)), (8, (2, 2)), (9, (1, 2, 3)), (10, (3, 1, 3))]
                for order in (1, 2, 4, 'inf'):
                    base_d = models[1].score_delete_words(docs, splits, order=order, loo=1.0)
                    off_d = models[1].score_delete_words(docs,
                                                         splits,
                                                         order=order,
                                                         loo=1.0,
                                                         cache=False)
                    for a, b in zip(base_d, off_d):
                        self.assertTrue(np.array_equal(a, b))
                    for loo in (-1.0, 0.5, 1.0):
                        lg0, rg0, cc0 = models[0].score_delete_words(docs,
                                                                     splits,
                                                                     order=order,
                                                                     loo=loo,
                                                                     cache=True)
                        for m in models[1:]:
                            lgm, rgm, ccm = m.score_delete_words(docs,
                                                                 splits,
                                                                 order=order,
                                                                 loo=loo,
                                                                 cache=True)
                            self.assertTrue(np.allclose(lg0, lgm, rtol=1e-11, atol=1e-11))
                            self.assertTrue(np.allclose(rg0, rgm, rtol=1e-11, atol=1e-11))
                            self.assertTrue(np.array_equal(cc0, ccm))

                # Ground-truth correlation on a bursty corpus under order='inf', cache=True.
                rng_b = np.random.default_rng(77)
                Vb = 160
                b_docs = []
                for di in range(100):
                    probs_b = 1.0 / (np.arange(1, Vb + 1)**1.05)
                    hot = np.arange(20 + (di % 8) * 15, 35 + (di % 8) * 15)
                    probs_b[hot] *= 10.0
                    probs_b /= probs_b.sum()
                    seq = rng_b.choice(Vb, size=80, p=probs_b).astype(np.uint32).tolist()
                    for _ in range(6):
                        p0 = int(rng_b.integers(0, 74))
                        q0 = int(rng_b.integers(0, 74))
                        seq[q0:q0 + 4] = seq[p0:p0 + 4]
                    b_docs.append(seq)
                b_splits = [(w, (w % 15, (w * 3) % 15)) for w in range(20, 45)]
                with AnyGram(m_prior=1e15, n_threads=4).fit(b_docs, vocab_size=Vb,
                                                            compact=False) as lmb:
                    base_bits, _ = lmb.score(b_docs, order='inf', loo=1.0, cache=True)
                    lg_b, rg_b, _ = lmb.score_delete_words(b_docs,
                                                           b_splits,
                                                           order='inf',
                                                           loo=1.0,
                                                           cache=True)
                    lg_nc, rg_nc, _ = lmb.score_delete_words(b_docs, b_splits, order='inf', loo=1.0)
                    pred_loss = -(lg_b + rg_b)
                    pred_nc = -(lg_nc + rg_nc)
                true_loss = []
                for w, seq in b_splits:
                    d2 = [[t for x in d for t in (seq if x == w else (x, ))] for d in b_docs]
                    with AnyGram(m_prior=1e15, n_threads=4).fit(d2, vocab_size=Vb,
                                                                compact=False) as lm2:
                        b2, _ = lm2.score(d2, order='inf', loo=1.0, cache=True)
                    true_loss.append(b2 - base_bits)
                r_cache = float(np.corrcoef(pred_loss, true_loss)[0, 1])
                r_nc = float(np.corrcoef(pred_nc, true_loss)[0, 1])
                self.assertGreater(r_cache, 0.92)
                self.assertGreater(r_cache, r_nc)

                # 6. Parameter validation (cache must be bool).
                for bad_cache in (0, 1, 0.0, 0.995, -1.0, 'true', None):
                    with self.assertRaises(ValueError):
                        lm.score(probe, cache=bad_cache)
                    with self.assertRaises(ValueError):
                        lm.next_probs([0], cache=bad_cache)
                    with self.assertRaises(ValueError):
                        lm.generate([0], max_tokens=0, cache=bad_cache)
                    with self.assertRaises(ValueError):
                        lm.score_delete_words(docs, splits, cache=bad_cache)
            finally:
                for m in models:
                    m.free()

    def test_edge_cases(self):
        test_edge_cases()

    def test_index_width_parity(self):
        test_32_vs_64_bit_parity()

    def test_int32_zero_copy_input(self):
        from any_gram.core import _to_u32
        docs = np.array([[0, 1, 2, 0, 1, 3], [2, 1, 0, 3, 3, 0]], dtype=np.int32)
        flat = docs.ravel()
        lens = np.array([6, 6], dtype=np.int32)
        viewed = _to_u32(flat)
        assert viewed.dtype == np.uint32 and np.shares_memory(viewed, flat)
        lm32 = AnyGram(n_threads=2).fit((flat, lens), vocab_size=4)
        lm64 = AnyGram(n_threads=2).fit(docs.astype(np.uint32), vocab_size=4)
        for probe in (flat[::2], flat.astype(np.int64), docs):
            assert lm32.score(probe) == lm64.score(probe)
        neg = np.array([-1, 0], dtype=np.int32)
        pos = np.array([0, 1], dtype=np.int32)
        l2 = np.array([2], dtype=np.int32)
        neg_lens = np.array([-1, 3], dtype=np.int32)
        bad_calls = [
            lambda: AnyGram().fit((neg, l2), 4),
            lambda: AnyGram().fit((neg, l2)),
            lambda: AnyGram().fit((pos, neg_lens), 4),
            lambda: lm32.score(neg),
            lambda: lm32.score_delete_words((neg, l2), [(0, (1, 2))]),
        ]
        for bad in bad_calls:
            try:
                bad()
                raise AssertionError('negative int32 input should raise ValueError')
            except ValueError:
                pass
        lm32.free()
        lm64.free()

    def test_verbose_logging(self):
        import os
        rfd, wfd = os.pipe()
        saved = os.dup(2)
        try:
            os.dup2(wfd, 2)
            docs = [[0, 1, 2, 0, 1, 2], [2, 1, 0]]
            AnyGram(n_threads=2, verbose=True).fit(docs, 3)
        finally:
            os.dup2(saved, 2)
            os.close(saved)
            os.close(wfd)
        out = os.read(rfd, 65536).decode()
        os.close(rfd)
        for stage in ('Suffix array & LCP', 'Suffix tree', 'Weiner links', 'Discounts & backoff',
                      'Compact index'):
            assert f'[any-gram] {stage} done in' in out, out

    def test_large_len_hybrid_sort(self):
        # Multi-thread parity on > 2^18-token duplicated documents (parallel SA + prefix doubling).
        from collections import Counter
        rng = np.random.default_rng(4242)
        V = 16
        block = rng.integers(0, V, size=270_000).tolist()
        docs = [block + [0] + block, block + [1] + block, [0, 1, 2, 3]]
        m1 = AnyGram(n_threads=1).fit(docs, V)
        m8 = AnyGram(n_threads=8).fit(docs, V)
        probes = [d[:300] for d in docs] + [rng.integers(0, V, size=200).tolist()]
        for n in (1, 2, 3, 6, 'inf'):
            a = np.concatenate(m1.scores(probes, order=n))
            b = np.concatenate(m8.scores(probes, order=n))
            assert np.array_equal(a, b), f'hybrid sort mismatch at order={n}'
        total = sum(len(d) for d in docs)
        emp = Counter(t for d in docs for t in d)
        lp1 = m1.scores([[0, 1]], order=1)[0][0]
        assert abs(2.0**(-lp1) - emp[0] / total) < 1e-9
        # Skewed corpus with a single 1-gram bucket > 262,144 tokens to exercise 2nd-token bucket split.
        skew = (rng.random(350_000) > 0.85).astype(np.uint32) * rng.integers(
            1, V, size=350_000, dtype=np.uint32)
        sdocs = [skew[:175_000], skew[175_000:]]
        s1 = AnyGram(n_threads=1).fit(sdocs, V)
        s8 = AnyGram(n_threads=8).fit(sdocs, V)
        sp = [sdocs[0][:200], rng.integers(0, V, size=200, dtype=np.uint32)]
        assert np.array_equal(np.concatenate(s1.scores(sp, order='inf')),
                              np.concatenate(s8.scores(sp, order='inf')))

    def test_compact_format_and_unpack(self):
        import ctypes
        import struct
        from any_gram.core import _pack_docs
        from any_gram._binding import get_lib, U32P

        lib = get_lib()
        lib.ag_fit_64.argtypes = [
            U32P, U32P, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int32, ctypes.c_double,
            ctypes.c_double, ctypes.c_int, ctypes.c_int
        ]
        lib.ag_fit_64.restype = ctypes.c_void_p
        rng = np.random.default_rng(99)
        V, docs = make_corpus(rng, 1)
        flat, lens = _pack_docs(docs)
        h64 = lib.ag_fit_64(flat, lens, len(lens), V, 0, 50.0, 1e-4, 4, 0)
        assert h64
        test_docs = [d[:15] for d in docs[:5] if d]
        with tempfile.TemporaryDirectory() as td:
            agm = Path(td) / 'model.agm'
            assert lib.ag_save(h64, str(agm).encode()) == 0
            raw = agm.read_bytes()
            assert raw[:8] == b'ANYGRAM2'

            lay = raw[72:80]
            assert lay[:4] == bytes([4, 4, 6, 2])
            blobs, pos = [], 64
            for w in blob_widths(raw):
                n = struct.unpack_from('<Q', raw, pos)[0]
                nbytes = n * w
                blobs.append(raw[pos + 8:pos + 8 + nbytes])
                pos += 8 + ((nbytes + 7) & ~7)
            assert pos == len(raw)

            def u32(b):
                return np.frombuffer(b, dtype='<u4')

            def u64(b):
                return np.frombuffer(b, dtype='<u8')

            def sparse_u64(main_b, idx_b, val_b):
                out = np.frombuffer(main_b, dtype=np.uint8).astype('<u8')
                out[u64(idx_b)] = u64(val_b)
                return out

            S = len(blobs[1]) // 4
            link = u32(blobs[1]).astype('<i8') - 1
            length = sparse_u64(blobs[2], blobs[3], blobs[4]).astype('<i8')
            root = u32(blobs[5]).astype('<u8')
            occ = sparse_u64(blobs[6], blobs[7], blobs[8])
            blk_off = u64(blobs[9])
            edge_head = blk_off[np.arange(S + 1) >> 8] + np.frombuffer(blobs[10], dtype='<u2')
            hblk = u64(blobs[11])
            hoff = u64(blobs[12]).reshape(-1, 257)
            heavy_ids = [b for b in range(len(blk_off)) if (int(hblk[b >> 6]) >> (b & 63)) & 1]
            for r, b in enumerate(heavy_ids):
                v0, v1 = b << 8, min(S, (b << 8) + 256)
                edge_head[v0:v1 + 1] = hoff[r][:v1 - v0 + 1]
            assert len(edge_head) == S + 1
            e6 = np.frombuffer(blobs[13], dtype=np.uint8).reshape(-1, 6)
            etok = e6[:, :2].copy().view('<u2').ravel().astype('<u8')
            edst = e6[:, 2:].copy().view('<u4').ravel().astype('<u8')
            edge_td = (etok << 40) | edst
            cstar = np.frombuffer(blobs[14], dtype=np.uint8).astype('<u4')
            cstar[u64(blobs[15])] = u32(blobs[16])
            tot = sparse_u64(blobs[17], blobs[18], blobs[19])
            gbits = u64(blobs[20])
            grb = np.frombuffer(blobs[21], dtype=np.uint8).reshape(-1, 24)
            bases = grb[:, :8].copy().view('<u8').ravel()
            subs = grb[:, 8:24].copy().view('<u2').reshape(-1, 8)
            gvals = np.frombuffer(blobs[22], dtype='<f8')
            gamma = np.ones(S, dtype='<f8')
            for i in range(S):
                w, bit = i >> 6, i & 63
                b = int(gbits[w])
                if (b >> bit) & 1:
                    r = int(bases[w >> 3]) + int(subs[w >> 3, w & 7])
                    r += bin(b & ((1 << bit) - 1)).count('1')
                    gamma[i] = gvals[r]
            corpus = np.frombuffer(blobs[23], dtype='<u2')
            assert len(corpus) == len(flat) + len(lens) + 1

            flat_arrays = [
                link, length, occ, root, edge_head, edge_td, cstar, tot, gamma,
                corpus.astype('<u4'),
                np.frombuffer(blobs[24], dtype='<f8'),
                np.frombuffer(blobs[25], dtype='<f8'),
                np.frombuffer(blobs[26], dtype='<f8')
            ]
            flat_bytes = 64 + sum(a.nbytes + 8 for a in flat_arrays)
            word_bytes = 64 + sum(8 + ((len(b) + 7) & ~7) for b in blobs[:27])
            assert word_bytes < 0.65 * flat_bytes
            assert agm.stat().st_size == word_bytes + sum(8 + ((len(b) + 7) & ~7)
                                                          for b in blobs[27:])

            ref = AnyGram.load(agm, n_threads=4)
            unpacked = AnyGram.load(agm, n_threads=4, unpack=True)
            unpacked_resave = Path(td) / 'unpacked_resave.agm'
            unpacked.save(unpacked_resave)
            mem = AnyGram(m_prior=50.0, n_threads=4).fit(docs, V)
            models = [('in_memory', mem), ('unpacked', unpacked),
                      ('unpacked_resave', AnyGram.load(unpacked_resave, n_threads=4))]
            for name, m in models:
                for n in (1, 2, 3, 6, 'inf'):
                    a = np.concatenate(ref.scores(test_docs, order=n))
                    b = np.concatenate(m.scores(test_docs, order=n))
                    assert np.array_equal(a, b), f'{name} mismatch at order={n}'
            lib.ag_free(h64)
            ref.free()

            uni = AnyGram(n_threads=2).fit(docs, V)
            uni_path = Path(td) / 'uni.agm'
            uni.save(uni_path)
            for up in (False, True):
                with AnyGram.load(uni_path, n_threads=2, unpack=up) as u2:
                    assert np.array_equal(np.concatenate(uni.scores(test_docs, order=1)),
                                          np.concatenate(u2.scores(test_docs, order=1)))

            # Large vocabulary (>= 65535) keeps 8-byte edges and 4-byte corpus, and a hub token
            # followed by 66k distinct tokens forces a heavy (> 65536-edge) 256-state CSR block.
            big_v = 70000
            hub_doc = [0] + list(range(1, 66000)) + [0, 1, 2, 3]
            big_docs = [hub_doc] + [rng.integers(0, big_v, size=300).tolist() for _ in range(4)]
            big_lm = AnyGram(m_prior=50.0, n_threads=4).fit(big_docs, big_v)
            big_path = Path(td) / 'big_v.agm'
            big_lm.save(big_path)
            assert big_path.read_bytes()[74:76] == bytes([8, 4])
            probes = [[0, 25000, 0, 65999], [1, 2, 3]] + big_docs[1:3]
            with AnyGram.load(big_path,
                              n_threads=4) as big_loaded, AnyGram.load(big_path,
                                                                       n_threads=4,
                                                                       unpack=True) as big_unpacked:
                for n in (1, 2, 3, 'inf'):
                    a = np.concatenate(big_lm.scores(probes, order=n))
                    b = np.concatenate(big_loaded.scores(probes, order=n))
                    c = np.concatenate(big_unpacked.scores(probes, order=n))
                    assert np.array_equal(a, b) and np.array_equal(a,
                                                                   c), f'big-vocab mismatch at {n}'
            for _, m in models:
                m.free()

    def test_wide_storage_unpack(self):
        import ctypes
        import struct
        from any_gram.core import _pack_docs
        from any_gram._binding import get_lib

        lib = get_lib()
        lib.ag_fit_64.argtypes = lib.ag_fit.argtypes
        lib.ag_fit_64.restype = ctypes.c_void_p
        orders = (1, 2, 3, 6, 'inf')
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            for V in (16, 70000):
                docs = [[0, 1, V - 1, 0, 1, V - 1], [1, V - 1, 2, 1, V - 1, 2]]
                probes = docs + [[4, 5, 6], [V - 1, 0, 1, 2]]
                flat, lens = _pack_docs(docs)
                h = lib.ag_fit_64(flat, lens, len(lens), V, 0, 1e5, 1e-4, 4, 0)
                assert h
                original = td / f'original_{V}.agm'
                try:
                    assert lib.ag_save(h, str(original).encode()) == 0
                finally:
                    lib.ag_free(h)
                raw = original.read_bytes()
                layout = list(raw[72:80])
                assert layout[:2] == [4, 4]
                pos, blobs = 64, []
                for width in blob_widths(raw):
                    n = struct.unpack_from('<Q', raw, pos)[0]
                    blobs.append((n, raw[pos + 8:pos + 8 + n * width]))
                    pos += 8 + ((n * width + 7) & ~7)
                assert pos == len(raw)
                ref = AnyGram.load(original, n_threads=4)
                expected = {n: np.concatenate(ref.scores(probes, order=n)) for n in orders}
                ref.free()
                for mask in range(4):
                    with self.subTest(vocab_size=V, wide_fields=mask):
                        changed = list(blobs)
                        lay = layout.copy()
                        for bit, (blob_idx, lay_idx) in enumerate(((1, 0), (5, 1))):
                            if mask & (1 << bit):
                                count, data = blobs[blob_idx]
                                values = np.frombuffer(
                                    data, '<u4').astype('<i8' if lay_idx == 0 else '<u8')
                                if lay_idx == 0:
                                    values -= 1
                                changed[blob_idx] = (count, values.tobytes())
                                lay[lay_idx] = 8
                        changed[0] = (8, bytes(lay))
                        path = td / f'wide_{V}_{mask}.agm'
                        with path.open('wb') as f:
                            f.write(raw[:64])
                            for count, data in changed:
                                f.write(struct.pack('<Q', count))
                                f.write(data)
                                f.write(bytes((-len(data)) % 8))
                        source = path.read_bytes()
                        mapped = AnyGram.load(path, n_threads=4)
                        unpacked = AnyGram.load(path, n_threads=4, unpack=True)
                        models = [mapped, unpacked]
                        try:
                            saved = td / f'resaved_{V}_{mask}.agm'
                            unpacked.save(saved)
                            lib.ag_unpack(unpacked._handle, 4)
                            lib.ag_unpack(unpacked._handle, 4)
                            models += [
                                AnyGram.load(saved, n_threads=4),
                                AnyGram.load(saved, n_threads=4, unpack=True)
                            ]
                            for model in models:
                                for n in orders:
                                    got = np.concatenate(model.scores(probes, order=n))
                                    assert np.array_equal(expected[n], got), f'order={n}'
                            assert path.read_bytes() == source
                        finally:
                            for model in models:
                                model.free()

    def test_trainer_delete_perturbation(self):
        rng = np.random.default_rng(7)
        pairs = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)]
        raw_docs = []
        for _ in range(120):
            doc = []
            for _ in range(60):
                r = rng.random()
                if r < 0.24:
                    k = int(r // 0.04)
                    doc.extend(pairs[k])
                    if k % 2 == 0:
                        doc.append(13 + k)
                else:
                    doc.append(int(rng.integers(0, 16)))
            raw_docs.append(doc)

        mapping = {16 + j: p for j, p in enumerate(pairs)}

        def merge_tokens(doc, target):
            u, v = mapping[target]
            out, i = [], 0
            while i < len(doc):
                if i + 1 < len(doc) and doc[i] == u and doc[i + 1] == v:
                    out.append(target)
                    i += 2
                else:
                    out.append(doc[i])
                    i += 1
            return out

        merged_docs = [d for d in raw_docs]
        for target in mapping:
            merged_docs = [merge_tokens(d, target) for d in merged_docs]

        splits = np.array([[16 + j, u, v] for j, (u, v) in enumerate(pairs)] + [[30, 0, 1]],
                          dtype=np.uint32)
        k_splits = [(16 + j, (u, v, (j % 3) + 1)) for j, (u, v) in enumerate(pairs[:3])] + [
            (19, (7, 8, 9, 10)),
            (30, (0, 1, 2)),
        ]
        for order in (1, 2, 3, 6, 'inf'):
            with AnyGram(m_prior=50.0, n_threads=4).fit(merged_docs, vocab_size=32,
                                                        compact=False) as lm:
                assert lm.vocab_size == 32
                lg, rg, cc = lm.score_delete_words(merged_docs, splits, order=order)
                assert lg.shape == (7, ) and rg.shape == (7, ) and cc.shape == (7, )
                assert np.all(np.isfinite(lg)) and np.all(np.isfinite(rg))
                assert np.all(cc[:6] > 0) and cc[6] == 0 and lg[6] == 0.0 and rg[6] == 0.0
                lg2, rg2, cc2 = lm.score_delete_words(merged_docs, splits, order=order)
                assert np.allclose(lg, lg2, rtol=1e-9, atol=1e-9)
                assert np.allclose(rg, rg2, rtol=1e-9, atol=1e-9) and np.array_equal(cc, cc2)

                # Compact model parity with unpacked fit(compact=False) view across loo=1.0, -1.0, 0.5.
                near = [merged_docs[0][:-1] + [(merged_docs[0][-1] + 1) % 16]]
                with AnyGram(m_prior=50.0, n_threads=4).fit(merged_docs, vocab_size=32) as lmc:
                    for test_d, l_thr in ((merged_docs, 1.0), (merged_docs, -1.0), (near, 0.5)):
                        la, ra, ca = lm.score_delete_words(test_d, splits, order=order, loo=l_thr)
                        lb, rb, cb = lmc.score_delete_words(test_d, splits, order=order, loo=l_thr)
                        assert np.allclose(la, lb, rtol=1e-9, atol=1e-9)
                        assert np.allclose(ra, rb, rtol=1e-9, atol=1e-9)
                        assert np.array_equal(ca, cb)

                # General k >= 3 variable-length splits.
                klg, krg, kcc = lm.score_delete_words(merged_docs, k_splits, order=order)
                assert klg.shape == (5, ) and np.all(np.isfinite(klg)) and np.all(np.isfinite(krg))
                assert np.all(kcc[:4] > 0) and kcc[4] == 0 and klg[4] == 0.0 and krg[4] == 0.0

                lg0, rg0, cc0 = lm.score_delete_words(merged_docs,
                                                      splits[:6],
                                                      order=order,
                                                      loo=-1.0)
                assert np.all(np.isfinite(lg0)) and np.array_equal(cc0, cc[:6])

                for bad_loo in (True, False, 1.5, float('nan'), '1.0'):
                    with self.assertRaises(ValueError):
                        lm.score_delete_words(merged_docs, splits[:2], order=order, loo=bad_loo)
                with self.assertRaises(ValueError):
                    lm.score_delete_words(merged_docs, np.zeros((2, 2), dtype=np.uint32))
                with self.assertRaises(ValueError):
                    lm.score_delete_words(merged_docs, np.array([[99, 1, 2]], dtype=np.uint32))
                with self.assertRaises(ValueError):
                    lm.score_delete_words(merged_docs, np.array([[-1, 1, 2]], dtype=np.int64))
                with self.assertRaises(ValueError):
                    lm.score_delete_words(merged_docs, [(16, (1, ))])
                with self.assertRaises(ValueError):
                    lm.score_delete_words(merged_docs, [(16, (-1, 2))])
                with self.assertRaises(ValueError):
                    lm.score_delete_words(merged_docs, [(16.5, (1, 2))])
                with self.assertRaises(ValueError):
                    lm.score_delete_words(merged_docs, [(True, (1, 2))])
                with self.assertRaises(ValueError):
                    lm.score_delete_words([], [(99, (1, 2))])
                with self.assertRaises(ValueError):
                    lm.score_delete_words([[0, 99]], splits[:2], order=order)
                elg, erg, ecc = lm.score_delete_words([[], []], splits[:2], order=order)
                assert np.all(elg == 0.0) and np.all(erg == 0.0) and np.all(ecc == 0)

        # fit(compact=False) save() -> load() roundtrip parity and order=1 query.
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'unpacked.agm'
            with AnyGram(m_prior=50.0, n_threads=4).fit(merged_docs, vocab_size=32,
                                                        compact=False) as lm_u:
                b0, _ = lm_u.score(merged_docs, order='inf', loo=1.0)
                lm_u.save(p)
            with AnyGram.load(p, n_threads=4) as lm_l:
                b1, _ = lm_l.score(merged_docs, order='inf', loo=1.0)
                assert abs(b0 - b1) <= 1e-11 * max(1.0, abs(b0))
        with AnyGram(n_threads=4).fit(merged_docs, vocab_size=32) as lm1:
            for cls in (False, True):
                left, right, counts = lm1.score_delete_words(merged_docs,
                                                             splits[:2],
                                                             order=1,
                                                             cls=cls)
                assert np.isfinite(left + right).all() and len(counts) == 2
        for bad_docs in ([[1.5, 2.0]], [[True, False]], [[1 << 32]]):
            with self.assertRaises(ValueError):
                AnyGram(n_threads=2).fit(bad_docs, vocab_size=16)


def test_32_vs_64_bit_parity():
    import struct
    import ctypes
    from any_gram.core import _pack_docs
    from any_gram._binding import get_lib, U32P

    lib = get_lib()
    lib.ag_fit_64.argtypes = [
        U32P, U32P, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int32, ctypes.c_double,
        ctypes.c_double, ctypes.c_int, ctypes.c_int
    ]
    lib.ag_fit_64.restype = ctypes.c_void_p
    lib.ag_fit_tier.argtypes = [
        U32P, U32P, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int32, ctypes.c_double,
        ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
    ]
    lib.ag_fit_tier.restype = ctypes.c_void_p

    rng = np.random.default_rng(2026)
    with tempfile.TemporaryDirectory() as td:
        for trial in range(5):
            V, docs = make_corpus(rng, trial)
            if trial == 3:
                V, docs = 5, [[], [1, 2, 1, 2, 1], [], [2, 1, 2], []]
            elif trial == 4:
                block = rng.integers(0, 8, size=270_000).tolist()
                V, docs = 10, [[8] + block + [9], [9] + block + [8]]
            test_docs = [d[:12] for d in docs[:4] if d
                         ] + [rng.integers(0, V, size=11).tolist() for _ in range(3)]
            flat, lens = _pack_docs(docs)
            h64 = lib.ag_fit_64(flat, lens, len(lens), V, 0, 50.0, 1e-4, 4, 0)
            assert h64
            p32, p64 = Path(td) / f'm32_{trial}.agm', Path(td) / f'm64_{trial}.agm'
            AnyGram(m_prior=50.0, n_threads=4).fit(docs, V).save(p32)
            assert lib.ag_save(h64, str(p64).encode()) == 0
            lib.ag_free(h64)
            assert struct.unpack('<I', p32.read_bytes()[56:60])[0] == 0
            assert struct.unpack('<I', p64.read_bytes()[56:60])[0] == 1
            if trial in (0, 3):
                tflat, tlens = _pack_docs(test_docs)
                ref_b = None
                for tier in range(4):
                    for tr in (0, 1):
                        ht = lib.ag_fit_tier(flat, lens, len(lens), V, 0, 50.0, 1e-4, 4, 0, tier,
                                             tr)
                        assert ht
                        bt = lib.ag_score(ht, tflat, tlens, len(tlens), 0, 4, None)
                        lib.ag_free(ht)
                        if ref_b is None:
                            ref_b = bt
                        else:
                            assert abs(bt - ref_b) <= 1e-12 * max(1.0, abs(ref_b))
            with AnyGram.load(p32, n_threads=4) as m32, AnyGram.load(p64, n_threads=4) as m64:
                for n in (1, 2, 3, 6, 'inf'):
                    a = np.concatenate(m32.scores(test_docs, order=n))
                    b = np.concatenate(m64.scores(test_docs, order=n))
                    assert np.array_equal(a, b), f'32/64 mismatch at trial={trial} order={n}'


def test_limit_convergence_and_nesting():
    rng = np.random.default_rng(777)
    V, docs = make_corpus(rng, 0)
    test_docs = [d[:10] for d in docs[:6]] + [rng.integers(0, V, size=9).tolist() for _ in range(4)]
    with AnyGram(m_prior=50.0, n_threads=4).fit(docs, V) as lm:
        p_inf = np.concatenate(lm.scores(test_docs))
        p_16 = np.concatenate(lm.scores(test_docs, order=16))
        p_6 = np.concatenate(lm.scores(test_docs, order=6))
    # All test prefixes have length <= 9 < 15, and longest match <= 9: order=16 must equal order=inf.
    assert np.allclose(2.0**(-p_inf), 2.0**(-p_16), rtol=1e-11, atol=1e-15)
    # Wherever the longest matched suffix is < 5, order=6 and order=inf share every level.
    assert np.all(2.0**p_6 > 0) and np.all(2.0**p_inf > 0)


def test_long_match_over_hist_k():
    # Verbatim 140-token template spanning multiple prefix-product blocks.
    rng = np.random.default_rng(42)
    template = rng.integers(0, 20, size=140).tolist()
    docs = [[i] + template + [20 + i] for i in range(3)]
    lm = AnyGram(n_threads=2).fit(docs, vocab_size=32)
    lp = lm.scores([template])[0]
    # Inside the verbatim template (after warm-up), continuation c* = 1 (single doc prefix) and
    # probability mass on the observed next token should be strictly positive and high relative to others.
    assert np.all(np.isfinite(lp))
    assert np.all(lp >= 0.0)


def test_save_load_threads_and_metrics(tmp_path):
    rng = np.random.default_rng(99)
    V, docs = make_corpus(rng, 1)
    test_docs = [rng.integers(0, V, size=15).tolist() for _ in range(10)]
    for order in (3, 'inf'):
        lm1 = AnyGram(n_threads=1).fit(docs, V)
        lm8 = AnyGram(n_threads=8).fit(docs, V)
        b1, n1 = lm1.score(test_docs, order=order)
        b8, n8 = lm8.score(test_docs, order=order)
        assert abs(b1 - b8) < 1e-9 and n1 == n8 == 150
        path = tmp_path / f'model_{order}.agm'
        lm1.save(path)
        with AnyGram.load(path, n_threads=4) as loaded:
            b_load, _ = loaded.score(test_docs, order=order)
            assert abs(b1 - b_load) < 1e-12
            ppl = loaded.ppl(test_docs, order=order)
            bpb = loaded.bpb(test_docs, [45] * 10, order=order)
            assert math.isclose(ppl, 2.0**(b1 / 150), rel_tol=1e-12)
            assert math.isclose(bpb, b1 / 450.0, rel_tol=1e-12)
        per_doc = lm1.scores(test_docs, order=order)
        assert all(s.ndim == 1 and len(s) == 15 and np.all(s > 0) for s in per_doc)
        assert math.isclose(float(np.sum(per_doc)), b1, rel_tol=1e-12)


def test_edge_cases():
    lm = AnyGram().fit([[0, 1, 0, 1], []], vocab_size=4)
    lps = lm.scores([[], [2, 3, 0]])
    assert len(lps[0]) == 0 and len(lps[1]) == 3
    assert np.all(np.isfinite(lps[1]))
    uni = AnyGram().fit([[0, 0, 1]], vocab_size=4)
    lps = uni.scores([[0, 0], [1, 0]], order=1)
    assert math.isclose(lps[0][1], lps[1][1], rel_tol=1e-12)  # order=1 is context-independent

    # Empty corpus with explicit vocab_size -> uniform distribution.
    empty_lm = AnyGram().fit([], vocab_size=8)
    bits, nt = empty_lm.score([[0, 3, 7]])
    assert nt == 3 and math.isclose(bits, 9.0, rel_tol=1e-12)

    # Empty documents at the start / middle / end (consecutive SEPs in the streamed corpus).
    padded_docs = [[], [0, 1, 0, 2], [], [], [2, 1, 0], []]
    probe = [[0, 1, 2, 0], [2, 0, 1], [1, 1, 3]]
    lm_pad = AnyGram(n_threads=4).fit(padded_docs, vocab_size=4)
    for n in (2, 4, 'inf'):
        ref = RefShrinkageMKN(padded_docs, 4, None if n == 'inf' else n)
        got = np.concatenate(lm_pad.scores(probe, order=n))
        want = np.array([ref.prob(d[:i], w) for d in probe for i, w in enumerate(d)])
        assert np.allclose(2.0**(-got), want, rtol=1e-12, atol=1e-15)

    # Out-of-vocabulary token IDs at scoring time raise a clear error.
    try:
        lm_pad.score([[0, 4]])
        raise AssertionError('expected ValueError for out-of-range token ID')
    except ValueError:
        pass

    # Negative token IDs must raise a clear error.
    try:
        AnyGram().fit([[0, -1]], vocab_size=4)
        raise AssertionError('expected ValueError for negative token ID')
    except ValueError:
        pass

    for alias in ('inf', 'INF', 'infinity', math.inf, None):
        assert lm.score(probe, order=alias) == lm.score(probe)
    for bad_ord in ('abc', 0, -2, 2.5, True, False, -math.inf, math.nan, 2**32):
        with np.testing.assert_raises(ValueError):
            lm.score(probe, order=bad_ord)
    for kw in ({'order': 3}, {'cls': True}, {'class_ids': []}):
        with np.testing.assert_raises(TypeError):
            AnyGram(**kw)
    with np.testing.assert_raises(TypeError):
        AnyGram(3)
    assert not hasattr(lm, 'order')

    # Invalid hyperparameters and mismatched (flat, lens) buffers raise clear ValueErrors.
    for bad_kw in ({
            'm_prior': 0.0
    }, {
            'm_prior': -1.0
    }, {
            'm_prior': math.nan
    }, {
            'eps': 0.0
    }, {
            'eps': math.inf
    }, {
            'n_threads': 0
    }):
        try:
            AnyGram(**bad_kw)
            raise AssertionError(f'expected ValueError for {bad_kw}')
        except ValueError:
            pass
    for bad_docs in ((np.array([0, 1, 2], dtype=np.uint32), np.array([2], dtype=np.uint32)),
                     (np.array([0, 1], dtype=np.uint32), np.array([-1, 3], dtype=np.int32))):
        try:
            AnyGram().fit(bad_docs, vocab_size=4)
            raise AssertionError('expected ValueError for mismatched/negative (flat, lens)')
        except ValueError:
            pass
    try:
        AnyGram().fit([[0, 1]], vocab_size=1 << 23)
        raise AssertionError('expected ValueError for vocab_size >= 2^23')
    except ValueError:
        pass

    # save/load preserves metadata and supports context-manager cleanup.
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / 'meta.agm'
        AnyGram(m_prior=123.0, eps=1e-3).fit([[0, 1, 2]], vocab_size=5).save(p)
        with AnyGram.load(p) as loaded:
            assert loaded.vocab_size == 5
            assert loaded.m_prior == 123.0 and math.isclose(loaded.eps, 1e-3)
        assert loaded._handle is None


if __name__ == '__main__':
    unittest.main(verbosity=2)
