"""Compare single-split LOO perturbations with position-aligned, full-discount refits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from any_gram import AnyGram, __version__
from any_gram.core import _pack_docs


def expand(flat, boundaries, source, parts):
    """Map original token and document boundaries through a simultaneous, nonrecursive edit."""
    hit = flat == source
    offsets = np.arange(len(flat) + 1, dtype=np.int64)
    offsets[1:] += (len(parts) - 1) * np.cumsum(hit, dtype=np.int64)
    starts = offsets[:-1]
    edited = np.empty(offsets[-1], dtype=np.uint32)
    edited[starts] = flat
    pos = starts[hit]
    for j, token in enumerate(parts):
        edited[pos + j] = token
    return (edited, np.diff(offsets[boundaries])), starts, hit


def evaluate(docs,
             vocab_size,
             splits,
             *,
             order='inf',
             cache=False,
             cls=False,
             threads=8,
             sample=32,
             seed=42):
    """Score all candidates; uniformly sample live candidates for one independent refit each."""
    if sample < 1:
        raise ValueError('sample must be positive')
    flat, lens = _pack_docs(docs)
    boundaries = np.r_[0, np.cumsum(lens, dtype=np.int64)]
    splits = [(w, tuple(parts)) for w, parts in splits]
    query = dict(order=order, loo=1., cache=cache, cls=cls)
    with AnyGram(n_threads=threads).fit((flat, lens), vocab_size, compact=False) as model:
        start = perf_counter()
        left, right, counts = model.score_delete_words((flat, lens), splits, **query)
        elapsed = perf_counter() - start
        sources = [w for w, _ in splits]
        np.testing.assert_array_equal(counts, np.bincount(flat, minlength=vocab_size)[sources])
        active = np.flatnonzero(counts)
        if not active.size:
            raise ValueError('need at least one candidate occurring in the corpus')
        before = np.concatenate(model.scores((flat, lens), **query))
    if sample < len(active):
        active = np.sort(np.random.default_rng(seed).choice(active, sample, replace=False))
    rows = []
    for idx in active:
        w, parts = splits[idx]
        edited, starts, hit = expand(flat, boundaries, w, parts)
        with AnyGram(n_threads=threads).fit(edited, vocab_size, compact=False) as model:
            after = np.concatenate(model.scores(edited, **query))
        diff = before - np.add.reduceat(after, starts)
        rows.append(
            dict(index=int(idx),
                 count=int(counts[idx]),
                 delta_tokens=len(after) - len(before),
                 left=float(left[idx]),
                 right=float(right[idx]),
                 refit_left=float(diff[hit].sum(dtype=np.longdouble)),
                 refit_right=float(diff[~hit].sum(dtype=np.longdouble))))

    refit_left = np.array([row['refit_left'] for row in rows])
    refit_right = np.array([row['refit_right'] for row in rows])
    gain = left[active] + right[active]
    refit = refit_left + refit_right
    errors = np.array([left[active] - refit_left, right[active] - refit_right, gain - refit])
    if not np.isfinite(errors).all():
        raise ValueError('non-finite deletion gain')
    mae = np.mean(abs(errors) / counts[active], axis=1)
    # BytePiece tests llround(-gain * 1e6) < 0 before applying constraints.
    predicted, actual = gain * 1e6 >= 0.5, refit * 1e6 >= 0.5
    return dict(version=__version__,
                order=order,
                cache=cache,
                cls=cls,
                vocab_size=vocab_size,
                docs=len(lens),
                tokens=len(flat),
                candidates=len(splits),
                refits=len(rows),
                seed=seed,
                threads=threads,
                perturbation_seconds=elapsed,
                mae_bits_per_occurrence=dict(zip(('left', 'right', 'total'), mae.tolist())),
                false_deletes=int((predicted & ~actual).sum()),
                missed_deletes=int((~predicted & actual).sum()),
                rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot',
                        type=Path,
                        help='JSON with docs, vocab_size and splits: [[w, [a, b, ...]], ...]')
    parser.add_argument('--order', default='inf')
    parser.add_argument('--cache', action='store_true')
    parser.add_argument('--cls', action='store_true', help='Relearn word classes in each refit')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--sample', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--details',
                        action='store_true',
                        help='Include per-candidate gains in bits')
    args = parser.parse_args()
    with args.snapshot.open(encoding='utf-8') as f:
        data = json.load(f)
    result = evaluate(data['docs'],
                      data['vocab_size'],
                      data['splits'],
                      order='inf' if args.order == 'inf' else int(args.order),
                      cache=args.cache,
                      cls=args.cls,
                      threads=args.threads,
                      sample=args.sample,
                      seed=args.seed)
    if not args.details:
        del result['rows']
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
