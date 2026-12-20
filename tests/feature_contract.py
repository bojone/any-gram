"""Shared acceptance checks for a feature with an independent per-document bit oracle."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def check_feature(fit, load, reference, **query):
    """fit(docs, V, threads, compact), load(path, threads, unpack), reference(docs, V, n, drop)."""
    docs = [[], [0, 1, 2, 0, 1, 2], [0, 1, 2, 0, 1, 2], [3, 1, 4], [4, 1, 2], [5, 1, 4], [0, 6, 4, 0]]
    vocab = 8
    prefixes = [[], [1], [7, 1], [0, 1, 2, 0, 1], [6, 4, 0]]
    splits = [(6, [2, 3]), (6, [5, 2, 5]), (1, [2, 2]), (7, [0, 1])]
    counts = [sum(d.count(w) for d in docs) for w, _ in splits]
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        path = Path(tmp) / 'probe.agm'
        model = stack.enter_context(fit(docs, vocab, 1, True))
        model.save(path)
        models = {'compact': model, 'flat': stack.enter_context(fit(docs, vocab, 3, False)),
                  'mapped': stack.enter_context(load(path, 3, False)),
                  'unpacked': stack.enter_context(load(path, 1, True))}
        queries = [h + [w] for h in prefixes for w in range(vocab)]
        for n in (1, 2, 3, 6, None):
            full = reference(docs, vocab, n, None)
            folds = [reference(docs, vocab, n, i) for i in range(len(docs))]
            for cache in (False, True):
                opts = dict(order=n, cache=cache, **query)
                want = [full(d, cache) for d in queries]
                held = [ref(d, cache) for ref, d in zip(folds, docs)]
                baseline = None
                for layout, lm in models.items():
                    def check(site, actual, expected):
                        label = f'{site}: layout={layout}, order={n}, cache={cache}'
                        np.testing.assert_equal(np.shape(actual), np.shape(expected), err_msg=label)
                        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-10,
                                                   err_msg=label, equal_nan=False)

                    for site, batch, expected, loo in [('point', queries, want, -1.), ('loo', docs, held, 1.)]:
                        losses = lm.scores(batch, loo=loo, **opts)
                        check(site + '/lengths', list(map(len, losses)), list(map(len, batch)))
                        check(site, np.concatenate(losses), np.concatenate(expected))
                        check(site + '/total', lm.score(batch, loo=loo, **opts),
                              (sum(map(np.sum, expected)), sum(map(len, batch))))
                    for j, h in enumerate(prefixes):
                        p = lm.next_probs(h, **opts)
                        check('normalization', np.sum(p), 1.)
                        check('distribution', p, [2.**-a[-1] for a in want[j*vocab:(j+1)*vocab]])
                        if np.any(p < 0):
                            raise AssertionError(f'negative probability at {h!r}')
                    h = list(prefixes[3])
                    greedy = lm.generate(h, max_tokens=5, temperature=0., **opts)
                    check('generation/length', len(greedy), 5)
                    for y in greedy:
                        check('generation/greedy', y, np.argmax(lm.next_probs(h, **opts)))
                        h.append(y)
                    draws = lm.generate(prefixes[3], max_tokens=12, seed=17, **opts)

                    left, right, freq = lm.score_delete_words(docs, splits, **opts)
                    check('edit/counts', freq, counts)
                    for j, split in enumerate(splits):
                        single = lm.score_delete_words(docs, [split], **opts)
                        check('edit/batch', [v[0] for v in single], [left[j], right[j], freq[j]])
                        if not counts[j]:
                            check('edit/absent', [left[j], right[j]], [0., 0.])
                    # Source 6 exists only in the held-out document. The bigram fold is fixed.
                    if n == 2 and not cache:
                        for j, (_, parts) in enumerate(splits[:2]):
                            after = folds[-1]([0, *parts, 4, 0], False)
                            check('edit/left', left[j], held[-1][1] - sum(after[1:-2]))
                            check('edit/right', right[j], held[-1][2] - after[-2])
                    if baseline is None:
                        baseline = draws, (left, right)
                    else:
                        check('generation/seed', draws, baseline[0])
                        check('edit/layout', (left, right), baseline[1])
