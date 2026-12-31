"""Small-corpus oracle for docs/algorithm.md. All counts are rebuilt per fold."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from math import log2


def clip(i, x):
    eps = 1e-4 / (1 + i % 3) if i < 84 else 1e-6
    return min(1 - eps, max(eps, x))


def prior(source):
    table = source.read_text(encoding='utf8').split('kInitU16[] = {')[1].split('}')[0]
    values = table.strip().rstrip(',').split(',')
    assert len(values) == 408
    return [clip(i, (int(q) + 0.5) / 65536) for i, q in enumerate(values)]


def public_gates(base, cache):
    discounts = [d for order in base for row in order for d in row]
    return [float(d) / (1 + i % 3) for i, d in enumerate(discounts)] + list(map(float, cache))


class Counts:
    def implicit_stop(self, h, d, limit):
        """Exclusive end of a uniform run, or d for an explicit row."""
        n = self.raw[h[-d:-1]][h[-1]]
        for depth in range(d, limit + 1):
            s = h[-depth:]
            if self.raw[s[:-1]][s[-1]] != n:
                return depth
            # A pair has at most one occurrence left after holding out this doc.
            if n > 2 and len(self.left[s]) > 1:
                return depth
        return limit + 1

    def __init__(self, docs):
        self.raw = defaultdict(Counter)
        self.left = defaultdict(set)
        for doc in map(tuple, docs):
            for end, word in enumerate(doc):
                for start in range(end + 1):
                    self.raw[doc[start:end]][word] += 1
                    self.left[doc[start:end + 1]].add(doc[start - 1] if start else None)
        self.cont = {
            h: {w: len(self.left[h + (w,)]) for w in row}
            for h, row in self.raw.items()
        }


def suffix_steps(h, limit):
    """One interpolation per intersection of endpoint class and octave (§6.1)."""
    previous = None
    for d in range(1, limit + 1):
        ends = [a for a in range(d, len(h)) if h[a-d:a] == h[-d:]]
        if not ends:
            break
        band = (d - 1).bit_length()
        if (ends, band) != previous:
            yield min(band, 4), [h[a] for a in ends]
            previous = ends, band


class Prediction:
    """Each tape entry holds the input multiplier and local (index, B, A) terms."""

    def __init__(self, gates, target):
        self.gates = gates
        self.y = target
        self.tape = []
        self.backoff = 1.0

    def credit(self, i, derivative):
        x = self.gates[i]
        return i, x * max(derivative, 0), (1 - x) * max(-derivative, 0)

    def row(self, p, counts, depth, length=1):
        z = sum(counts.values())
        offset = 12 * min(depth - 1, 6) + 3 * bisect_left([4, 32, 256], z)
        self.backoff *= (sum(min(c, 3) for c in counts.values()) / (2 * z)) ** length
        if length > 1:
            # §2.5 assigns the geometric tail jointly, even when it hits.
            x = self.gates[offset]
            u = (self.y in counts) / z
            power = x ** length
            geom = (1 - x) * sum(k * x ** k for k in range(1, length))
            b = length * power * max(p - u, 0) + geom * max(u - p, 0)
            a = (1 - power) * max(u - p, 0)
            self.tape.append((power, [(offset, b, a)]))
            return power * p + (1 - power) * u

        hit = counts.get(self.y, 0)
        histogram = Counter(min(c, 3) for c in counts.values())
        discount = [0] + [r * self.gates[offset + r - 1] for r in (1, 2, 3)]
        gamma = sum(n * discount[r] for r, n in histogram.items()) / z
        terms = []
        for r, n in histogram.items():
            derivative = r * (n * p - (r == min(hit, 3))) / z
            terms.append(self.credit(offset + r - 1, derivative))
        self.tape.append((gamma, terms))
        return (hit - discount[min(hit, 3)]) / z + gamma * p

    def base(self, counts, vocab, h, order, limit, full):
        eps = 1e-4
        if not limit:
            row = counts.raw[()]
            return (row[self.y] + eps) / (sum(row.values()) + eps * vocab)
        row = counts.cont.get((), {})
        if not row:
            return 1 / vocab
        p = (1 - eps) * row.get(self.y, 0) / sum(row.values()) + eps / vocab
        d = 1
        while d <= limit:
            rows = counts.raw if d + 1 == order else counts.cont
            row = rows.get(h[-d:])
            if not row:
                break
            length = 1
            if full is not None and d >= 7:
                length = max(1, full.implicit_stop(h, d, limit) - d)
            p = self.row(p, row, d, length)
            d += length
        return p

    def mix(self, p, outer, local, inner=None, other=None):
        i = 84 + outer
        pi = self.gates[i]
        terms = []
        if inner is not None:
            j = 84 + inner
            g = self.gates[j]
            terms.append(self.credit(j, (1 - pi) * (local - other)))
            local = g * local + (1 - g) * other
        terms.append(self.credit(i, p - local))
        self.tape.append((pi, terms))
        return pi * p + (1 - pi) * local

    def cache(self, p, h, order, limit):
        b7 = sum(self.backoff < t for t in (0.15, 0.03, 0.005, 5e-4, 3e-5, 1e-6))
        u = len(set(h))
        repeats = len(h) - u
        c = h.count(self.y)
        uniform = (c > 0) / u
        outer, inner = (313, 319) if order == 1 else (6 * min(b7, 3), 24)
        if repeats:
            bucket = 1 + bisect_right([0.25, 1, 4, 16], repeats / (u + 4))
            excess = max(c - 1, 0) / repeats
            p = self.mix(p, outer + bucket, excess, inner + bucket - 1, uniform)
        else:
            p = self.mix(p, outer, uniform)

        for band, words in suffix_steps(h, limit):
            z, u = len(words), len(set(words))
            offset = 29 + (band * 7 + b7) * 8
            recent = float(words[-1] == self.y)
            if u == 1:
                bucket = bisect_left([1, 2, 5], z)
                p = self.mix(p, offset + bucket, recent)
            else:
                bucket = 4 + bisect_right([1.5, 3, 8], z / u)
                p = self.mix(p, offset + bucket, recent, 309 + min(band, 3),
                             words.count(self.y) / z)
        return p

    def probability(self, counts, vocab, prefix, order, cache, full=None):
        h = tuple(prefix)
        limit = len(h) if order == 'inf' else min(len(h), order - 1)
        p = self.base(counts, vocab, h, order, limit, full)
        return self.cache(p, h, order, limit) if cache and h else p


def folds(docs, leave_one_out):
    if not leave_one_out:
        full = Counts(docs)
    for i, doc in enumerate(docs):
        yield doc, Counts(docs[:i] + docs[i+1:]) if leave_one_out else full


def bits(docs, vocab, gates, order, cache, leave_one_out):
    costs = []
    for doc, counts in folds(docs, leave_one_out):
        for t, y in enumerate(doc):
            p = Prediction(gates, y).probability(counts, vocab, doc[:t], order, cache)
            costs.append(max(0, -log2(max(p, 1e-300))))
    return costs


def calibrate(docs, vocab, center):
    full = Counts(docs)
    b, a = [0.0] * 408, [0.0] * 408
    for doc, counts in folds(docs, True):
        for t, y in enumerate(doc):
            for order in (1, 'inf'):
                pred = Prediction(center, y)
                p = pred.probability(counts, vocab, doc[:t], order, True, full)
                weight = 1 / p
                for multiplier, terms in reversed(pred.tape):
                    for i, positive, negative in terms:
                        b[i] += weight * positive
                        a[i] += weight * negative
                    weight *= multiplier
    return [clip(i, (b[i] + 2 * c) / (a[i] + b[i] + 2)) for i, c in enumerate(center)]
