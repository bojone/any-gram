"""Self-contained zero-dependency verification suite for any-gram 0.2.0.

Run directly with: python3 tests/test_any_gram.py
Also compatible with: python3 -m unittest / pytest
"""

import ctypes as c
import errno
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import stat
import struct
import sys
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import any_gram
from any_gram import AnyGram, MAX_VOCAB, _binding
from any_gram.core import _pack


def _sample_docs(seed=7, n_docs=40, vocab=64, min_len=20, max_len=90):
    rng = np.random.default_rng(seed)
    docs = []
    for _ in range(n_docs):
        length = int(rng.integers(min_len, max_len + 1))
        base = rng.integers(0, vocab, size=length, dtype=np.uint32)
        if length >= 16:
            pat = rng.integers(0, vocab, size=4, dtype=np.uint32)
            base[2:6] = pat
            base[10:14] = pat
        docs.append(base)
    return docs


def _clustered_docs(seed=151, n_docs=90):
    rng = np.random.default_rng(seed)
    docs = [
        [1],
        [2] * 14,
        [3, 4, 5, 6] * 24,
        [7, 8, 9, 10],
        [7, 8, 9, 11],
        [12, 13, 14],
        [12, 13, 14],
        [15, 16],
        [15, 16, 17],
        [24, 25, 26, 27, 24, 25, 26, 28, 24, 25, 26, 29, 24, 25, 26, 27],
        [30, 31, 32, 33] * 4,
    ]
    for _ in range(n_docs):
        seq = []
        for _ in range(40):
            grp = int(rng.integers(0, 4))
            sub = int(rng.integers(0, 2))
            x = 40 + grp * 36 + sub * 18 + int(rng.integers(0, 18))
            c_foll = 184 + grp * 2 + int(rng.integers(0, 2))
            s_foll = 192 + grp * 2 + sub
            z = 202 + grp * 4 + sub * 2 + int(rng.integers(0, 2))
            seq.extend([x, c_foll, x, s_foll, x, 200, z])
        docs.append(seq)
    return docs


def _shuffle_docs(docs, seed):
    rng = np.random.default_rng(seed)
    return [docs[i] for i in rng.permutation(len(docs))]


def _fork_worker(q):
    try:
        docs = _sample_docs(seed=77, n_docs=24, vocab=32, min_len=20, max_len=60)
        with AnyGram(n_threads=4).fit(docs, vocab_size=32) as m:
            b = m.train_bits(order='inf', loo=True)
            b2 = m.bits(docs[:5], order='inf', loo=False)
            rules = [([w], [w % 6, (w + 1) % 6]) for w in range(6, 18)]
            d = m.delta_bits(rules, order='inf', loo=True, exact=False)
            q.put(('ok', float(b), int(m.total_tokens), float(b2), bool(np.all(np.isfinite(d)))))
    except BaseException as exc:
        q.put(('err', repr(exc)))


class TestCoreAPI(unittest.TestCase):
    def test_version_api_surface_and_diagnostics(self):
        self.assertEqual(any_gram.__version__, '0.2.0')
        legacy_methods = (
            'score', 'scores', 'train_score', 'replace_gains', 'next_probs', 'generate',
            'fit_cache', 'fit_cls', 'discounts', 'cls_info', 'info', 'mem_stats',
        )
        for legacy in legacy_methods:
            self.assertFalse(hasattr(AnyGram, legacy), msg=f'legacy attr present: {legacy}')

        docs = _sample_docs(seed=5, n_docs=20, vocab=32)
        with AnyGram(2).fit(docs, vocab_size=32) as m:
            self.assertEqual(m.vocab_size, 32)
            self.assertEqual(m.total_tokens, sum(len(d) for d in docs))
            self.assertIn(f'vocab_size=32, total_tokens={m.total_tokens}', repr(m))
            self.assertEqual(m.base_params.shape, (7, 4, 3))
            self.assertTrue(np.all(np.isfinite(m.base_params)))
            with self.assertRaises(AttributeError):
                m.vocab_size = 99
            with self.assertRaises(AttributeError):
                m.total_tokens = 99

    def test_constructor_validation_unfitted_and_freed_errors(self):
        with self.assertRaises(TypeError):
            AnyGram(eps=0.5)
        with self.assertRaises(TypeError):
            AnyGram(1e-4, 2)
        for bad_nt in (0, -1, True, np.bool_(True), 1.5, '2'):
            with self.assertRaises(ValueError, msg=f'n_threads={bad_nt!r}'):
                AnyGram(n_threads=bad_nt)

        def assert_all_raise_runtime(m):
            self.assertEqual(repr(m), 'AnyGram(unfitted)')
            with self.assertRaises(RuntimeError):
                _ = m.base_params
            with self.assertRaises(RuntimeError):
                _ = m.cache_params
            with self.assertRaises(RuntimeError):
                _ = m.cls_params
            with self.assertRaises(RuntimeError):
                _ = m.cls_labels
            with self.assertRaises(RuntimeError):
                m.bits([[0, 1]])
            with self.assertRaises(RuntimeError):
                m.train_bits()
            with self.assertRaises(RuntimeError):
                m.bpb([[0, 1]], [2])
            with self.assertRaises(RuntimeError):
                m.train_bpb(2)
            with self.assertRaises(RuntimeError):
                m.ppl([[0, 1]])
            with self.assertRaises(RuntimeError):
                m.replace([0], [1])
            with self.assertRaises(RuntimeError):
                m.delta_bits([([0], [1, 1])])
            with self.assertRaises(RuntimeError):
                m.delta_bpb([([0], [1, 1])], 2)
            with self.assertRaises(RuntimeError):
                m.ntp([0])
            with self.assertRaises(RuntimeError):
                m.gen([0], max_tokens=2)
            with tempfile.TemporaryDirectory() as td:
                with self.assertRaises(RuntimeError):
                    m.save(Path(td) / 'unfitted.agm')

        m = AnyGram()
        self.assertFalse(hasattr(m, 'eps'))
        assert_all_raise_runtime(m)
        m.fit([[0, 1, 0, 1]], vocab_size=4)
        m.free()
        assert_all_raise_runtime(m)

    def test_single_vocab_empty_corpus_and_repeated_expanding_replace(self):
        # Empty corpus: vocab_size=None raises; explicit vocab_size works cleanly
        with self.assertRaises(ValueError):
            AnyGram().fit([])
        with self.assertRaises(ValueError):
            AnyGram().fit([[0, 5]], vocab_size=5)
        with AnyGram().fit([], vocab_size=8) as m_empty:
            self.assertEqual(m_empty.vocab_size, 8)
            self.assertEqual(m_empty.total_tokens, 0)
            self.assertEqual(m_empty.train_bits(), 0.0)
            self.assertEqual(m_empty.bits([]), 0.0)
            p_unif = m_empty.ntp([])
            np.testing.assert_allclose(p_unif, np.full(8, 1.0 / 8.0), atol=1e-14)

        # V = 1 single-token vocabulary
        with AnyGram(n_threads=2).fit([[0, 0, 0, 0], [0, 0]], vocab_size=1) as m1:
            self.assertEqual(m1.vocab_size, 1)
            self.assertEqual(m1.total_tokens, 6)
            self.assertAlmostEqual(m1.bits([[0, 0, 0]], order='inf'), 0.0, places=12)
            self.assertAlmostEqual(m1.train_bits(order='inf', loo=True), 0.0, places=12)
            np.testing.assert_allclose(m1.ntp([0, 0]), np.array([1.0]), atol=1e-14)
            self.assertEqual(m1.gen([0], max_tokens=5, temperature=0.0), [0, 0, 0, 0, 0])
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / 'v1.agm'
                m1.save(p)
                with AnyGram.load(p, verify=True) as m1l:
                    self.assertEqual(m1l.vocab_size, 1)
                    self.assertAlmostEqual(m1l.bits([[0, 0]]), 0.0, places=12)

        # Consecutive replace() calls including vocab expansion
        docs = [[0, 1, 2, 0, 1, 2], [2, 1, 0, 2, 1]]
        with AnyGram(n_threads=2).fit(docs, vocab_size=4) as mr:
            h1 = mr.replace([0, 1], [4])
            self.assertEqual(h1, 2)
            self.assertEqual(mr.vocab_size, 5)
            self.assertEqual(mr.total_tokens, 9)
            h2 = mr.replace([4, 2], [6, 7, 5])
            self.assertEqual(h2, 2)
            self.assertEqual(mr.vocab_size, 8)
            self.assertEqual(mr.total_tokens, 11)
            h3 = mr.replace([6], [6])
            self.assertEqual(h3, 2)
            self.assertEqual(mr.vocab_size, 8)
            self.assertEqual(mr.total_tokens, 11)
            b = mr.train_bits(order='inf', loo=True)
            self.assertTrue(math.isfinite(b) and b > 0.0)

    def test_pack_edge_cases_int32_zero_copy_loo_and_bpb(self):
        x, lens = _pack(([1, 2, 3], [1, 2]))
        self.assertEqual(x.tolist(), [1, 2, 3, 1, 2])
        self.assertEqual(lens.tolist(), [3, 2])

        fx = np.array([1, 2, 3, 1, 2], dtype=np.uint32)
        fl = np.array([3, 2], dtype=np.uint32)
        x2, lens2 = _pack((fx, fl))
        self.assertTrue(np.shares_memory(x2, fx))
        self.assertTrue(np.shares_memory(lens2, fl))

        # Contiguous non-negative int32 uses zero-copy uint32 view
        fx_i32 = np.array([1, 2, 3, 1, 2], dtype=np.int32)
        fl_i32 = np.array([3, 2], dtype=np.int32)
        x3, lens3 = _pack((fx_i32, fl_i32))
        self.assertEqual(x3.dtype, np.uint32)
        self.assertEqual(lens3.dtype, np.uint32)
        self.assertTrue(np.shares_memory(x3, fx_i32))
        self.assertTrue(np.shares_memory(lens3, fl_i32))
        self.assertEqual(x3.tolist(), [1, 2, 3, 1, 2])

        # Negative int32 must still be rejected
        with self.assertRaises(ValueError):
            _pack((np.array([1, -1, 2], dtype=np.int32), np.array([3], dtype=np.int32)))

        with self.assertRaises(ValueError):
            _pack([np.array(5)])

        docs = _sample_docs(seed=111, n_docs=10, vocab=16)
        with AnyGram(n_threads=2).fit((fx_i32, fl_i32), vocab_size=8) as m_i32, \
                AnyGram(n_threads=2).fit((fx, fl), vocab_size=8) as m_u32:
            self.assertEqual(m_i32.total_tokens, 5)
            self.assertEqual(m_i32.train_bits(), m_u32.train_bits())
            self.assertEqual(m_i32.bits([]), 0.0)
            self.assertEqual(m_i32.bits([], token_wise=True), [])
            for bad_loo in (1, 0, -1, 'yes'):
                with self.assertRaises(ValueError):
                    m_i32.bits(docs[:2], loo=bad_loo)
            val_list = m_i32.bpb([[1, 2, 3], [1, 2]], [3, 2])
            val_gen = m_i32.bpb([[1, 2, 3], [1, 2]], (n for n in (3, 2)))
            self.assertAlmostEqual(val_list, val_gen, places=12)
            for bad_bl in (True, [True, False], [True, 2], np.array([True, True])):
                with self.assertRaises(ValueError):
                    m_i32.bpb([[1, 2, 3], [1, 2]], bad_bl)


class TestScoring(unittest.TestCase):
    def test_bits_train_bits_bpb_ppl_and_multi_order(self):
        docs = _sample_docs(seed=11, n_docs=30, vocab=48)
        docs.extend([np.empty(0, np.uint32), np.array([3], np.uint32), np.full(120, 5, np.uint32)])
        byte_lens = [max(1, len(d) * 3) for d in docs]
        tot_bytes = float(sum(byte_lens))
        with AnyGram(n_threads=4).fit(docs, vocab_size=48) as m:
            self.assertEqual(m.base_params.shape, (7, 4, 3))
            self.assertTrue(np.all(np.isfinite(m.base_params)))
            self.assertEqual(m.cache_params.shape, (16,))
            self.assertTrue(np.all(np.isfinite(m.cache_params)))
            self.assertEqual(m.cls_params.shape, (24,))
            self.assertTrue(np.all(np.isfinite(m.cls_params)))

            for cache in (False, True):
                for use_cls in (False, True):
                    for order in (1, 2, 5, 'inf'):
                        for loo in (False, True):
                            tot = m.bits(docs, order=order, loo=loo, cache=cache, cls=use_cls)
                            per = m.bits(
                                docs, order=order, loo=loo,
                                cache=cache, cls=use_cls, token_wise=True,
                            )
                            self.assertIsInstance(tot, float)
                            self.assertEqual(len(per), len(docs))
                            self.assertLess(abs(sum(float(a.sum()) for a in per) - tot), 1e-9)
                            self.assertTrue(np.isfinite(tot) and tot >= 0.0)

            orders = [1, 2, 4, 'inf', 2]
            arr_b = m.bits(docs, order=orders, loo=False, cache=True, cls=True)
            self.assertIsInstance(arr_b, np.ndarray)
            self.assertEqual(arr_b.dtype, np.float64)
            self.assertEqual(arr_b.shape, (len(orders),))
            for idx, k in enumerate(orders):
                ref = m.bits(docs, order=k, loo=False, cache=True, cls=True)
                self.assertAlmostEqual(float(arr_b[idx]), ref, places=11)

            short = [[], [1], [2, 3], [3, 4, 5, 6, 7]]
            for loo in (False, True):
                opts = dict(loo=loo, cache=True, cls=True)
                boundary = [5, 6, 64, 'inf', 6]
                expected = [m.bits(short, order=k, **opts) for k in boundary]
                with mock.patch.object(m._lib, 'ag_bits', wraps=m._lib.ag_bits) as score:
                    np.testing.assert_array_equal(m.bits(short, order=boundary, **opts), expected)
                    self.assertEqual(score.call_count, 2)
                longest = max(map(len, docs))
                high = [longest, longest + 1, longest + 2, 'inf']
                np.testing.assert_allclose(
                    m.train_bits(order=high, **opts), [m.bits(docs, order=k, **opts) for k in high],
                    rtol=1e-13, atol=1e-9,
                )

            arr_tr = m.train_bits(order=orders, loo=True, cache=True, cls=True)
            self.assertEqual(arr_tr.shape, (len(orders),))
            for idx, k in enumerate(orders):
                ref = m.bits(docs, order=k, loo=True, cache=True, cls=True)
                self.assertAlmostEqual(float(arr_tr[idx]), ref, places=9)

            arr_bpb = m.bpb(docs, byte_lens, order=orders, loo=False, cache=True, cls=True)
            np.testing.assert_allclose(arr_bpb, arr_b / tot_bytes, rtol=0.0, atol=1e-12)
            arr_tr_bpb = m.train_bpb(byte_lens, order=orders, loo=True, cache=True, cls=True)
            np.testing.assert_allclose(arr_tr_bpb, arr_tr / tot_bytes, rtol=0.0, atol=1e-12)

            p_val = m.ppl(docs, order='inf', loo=False, cache=True, cls=True)
            self.assertAlmostEqual(p_val, 2.0 ** (float(arr_b[3]) / m.total_tokens), places=11)
            self.assertGreater(p_val, 1.0)

            self.assertEqual(m.bits([]), 0.0)
            self.assertEqual(m.bits([], token_wise=True), [])
            np.testing.assert_array_equal(
                m.bits([], order=[1, 'inf']), np.zeros(2, dtype=np.float64),
            )
            self.assertEqual(m.ppl([]), 1.0)
            with self.assertRaises(ValueError):
                m.bits(docs, order=[1, 2], token_wise=True)
            with self.assertRaises(ValueError):
                m.bits(docs, token_wise=1)
            with self.assertRaises(ValueError):
                m.bits(docs, order=[])
            with self.assertRaises(ValueError):
                m.ppl(docs, order=[1, 2])
            with self.assertRaises(ValueError):
                m.ntp([], order=[1, 2])
            with self.assertRaises(ValueError):
                m.gen([], order=[1, 2])
            with self.assertRaises(ValueError):
                m.delta_bits([([1], [2, 3])], order=[1, 2])

    def test_unbounded_training_walk_and_refits(self):
        rng = np.random.default_rng(371)
        docs = [rng.integers(0, 87, size=512, dtype=np.uint32) for _ in range(144)]
        docs.extend([[], [3], docs[0], [2, 7] * 80])
        rules = [([4], [6, 7]), ([5, 1], [87])]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'walk.agm'
            with AnyGram(4).fit(docs, 87) as m:
                expected = m.bits(docs, cache=True, loo=True)
                self.assertAlmostEqual(m.train_bits(cache=True), expected, delta=1e-8)
                m.save(path)
                batch = m.delta_bits(rules, exact=True)
                single = [m.delta_bits([r], exact=True)[0] for r in rules]
                np.testing.assert_allclose(batch, single, rtol=1e-10, atol=1e-7)
            with AnyGram.load(path, n_threads=2) as m:
                self.assertAlmostEqual(m.train_bits(cache=True), expected, delta=1e-8)

    def test_finite_top_counts_across_orders_and_loo_bins(self):
        # Every 1 follows 0: orders two and three share the same raw row.
        V = 24
        for total in (5, 33, 257):
            ends = ([2, 3, 3, 4, 4] + list(range(4, V)))[:total]
            ends += [5] * (total - len(ends))
            docs = [[0, 1, y] for y in ends]
            with AnyGram(n_threads=4).fit(docs, vocab_size=V) as m:
                params = m.base_params
                counts = np.bincount(ends, minlength=V)
                for order in (2, 3, 2):
                    for loo in (False, True):
                        costs = m.bits(docs, order=order, loo=loo, token_wise=True)
                        for y, bits in zip(ends, costs):
                            row = counts.copy()
                            row[y] -= int(loo)
                            seen = row > 0
                            n = int(seen.sum())
                            p = (1 - 1e-4) * int(seen[y]) / (n + 2) + 1e-4 / V
                            if order == 3:
                                d = params[0, int(n > 4), 0]
                                p = (1 - d) * int(seen[y]) / n + d * p
                            z = total - int(loo)
                            rbin = int(z > 4) + int(z > 32) + int(z > 256)
                            discounts = np.r_[0.0, params[order - 2, rbin]]
                            removed = discounts[np.minimum(row, 3)]
                            p = (row[y] - removed[y] + removed.sum() * p) / z
                            self.assertAlmostEqual(float(bits[-1]), -np.log2(p), places=10)

    def test_probability_distribution_normalization(self):
        V = 24
        docs = _sample_docs(seed=23, n_docs=25, vocab=V, min_len=15, max_len=45)
        probe_prefix = list(docs[0][:12])
        with AnyGram(n_threads=2).fit(docs, vocab_size=V) as m:
            for cache in (False, True):
                for use_cls in (False, True):
                    for order in (1, 2, 4, 'inf'):
                        batch = [np.asarray(probe_prefix + [w], dtype=np.uint32) for w in range(V)]
                        per = m.bits(
                            batch, order=order, loo=False,
                            cache=cache, cls=use_cls, token_wise=True,
                        )
                        last_probs = np.array(
                            [2.0 ** (-float(a[-1])) for a in per], dtype=np.float64,
                        )
                        self.assertLess(abs(float(last_probs.sum()) - 1.0), 1e-12)

    def test_order_invariance_base_cache_and_cls(self):
        V = 40
        docs = _sample_docs(seed=31, n_docs=60, vocab=V, min_len=25, max_len=70)
        ev = _sample_docs(seed=99, n_docs=10, vocab=V, min_len=20, max_len=50)
        with AnyGram(n_threads=4).fit(docs, vocab_size=V) as m0:
            d0 = m0.base_params.copy()
            c0 = m0.cache_params.copy()
            g0 = m0.cls_params.copy()
            l0 = m0.cls_labels.copy()
            ref = {
                (ca, cl): m0.bits(ev, order='inf', loo=False, cache=ca, cls=cl)
                for ca in (False, True)
                for cl in (False, True)
            }

        for seed in (101, 202, 303):
            shuf = _shuffle_docs(docs, seed)
            with AnyGram(n_threads=4).fit(shuf, vocab_size=V) as m1:
                self.assertLess(float(np.max(np.abs(m1.base_params - d0))), 1e-13)
                self.assertLess(float(np.max(np.abs(m1.cache_params - c0))), 1e-12)
                self.assertLess(float(np.max(np.abs(m1.cls_params - g0))), 1e-11)
                self.assertTrue(np.array_equal(m1.cls_labels, l0))
                for ca in (False, True):
                    for cl in (False, True):
                        b1 = m1.bits(ev, order='inf', loo=False, cache=ca, cls=cl)
                        self.assertLess(abs(b1 - ref[(ca, cl)]), 1e-10)


class TestPerturbation(unittest.TestCase):
    def test_order1_closed_form_analytical_exactness(self):
        # With 1/10000 added per type, counts 0, 1, 2 have weights 1, 10001, 20001.
        expected = -math.log2(20001 * 20003 / 9)
        with AnyGram(2).fit([[0, 2], [0, 1]], vocab_size=3) as m:
            np.testing.assert_allclose(m.ntp([], order=1), np.array([20001, 10001, 10001]) / 40003,
                                       rtol=1e-15, atol=0)
            for exact in (False, True):
                d = m.delta_bits([([2], [0, 1])], order=1, loo=True, exact=exact)
                self.assertAlmostEqual(float(d[0]), expected, delta=1e-12)
            before = m.train_bits(order=1)
            self.assertEqual(m.replace([2], [0, 1]), 1)
            self.assertAlmostEqual(m.train_bits(order=1) - before, expected, delta=1e-12)
            self.assertAlmostEqual(m.ntp([2])[2], 1e-4 / 3, delta=1e-16)

    def test_unigram_nonoverlapping_counts(self):
        docs = [[], [0, 0, 0, 0, 0], [0, 1, 0, 1, 0], [1, 2], [3], [2, 0, 1, 0]]
        rules = [
            ([0], [0, 0, 1]), ([1], [5]), ([1, 2], [3]), ([0, 1], [1, 0]),
            ([0, 0], [4]), ([0, 1, 0], [2, 2]), ([2, 3], [6]), ([0, 0], [4]),
        ]
        with AnyGram(4).fit(docs, 4) as m, tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'unigram.agm'
            m.save(path)
            self.assertEqual(m.replace([0, 0], [0, 0]), 2)
            self.assertEqual(m.replace([0, 1], [0, 1]), 3)
            for loo in (False, True):
                opts = dict(order=1, loo=loo)
                before = m.train_bits(**opts)
                ref = []
                for old, new in rules:
                    with AnyGram.load(path) as copy:
                        copy.replace(old, new)
                        ref.append(copy.train_bits(**opts) - before)
                for exact in (False, True):
                    actual = m.delta_bits(rules, exact=exact, **opts)
                    np.testing.assert_allclose(actual, ref, rtol=0, atol=1e-12)
                    self.assertEqual(actual[6], 0.0)
                    self.assertEqual(actual[4], actual[7])

    def test_delta_bits_sign_contract_and_four_quadrants(self):
        V = 100
        rng = np.random.default_rng(61)
        probs = np.array([1.0 / (i + 3.0) for i in range(V)], dtype=np.float64)
        probs /= probs.sum()
        docs = []
        for _ in range(80):
            arr = rng.choice(np.arange(V, dtype=np.uint32), size=150, p=probs)
            arr[10:25] = arr[50:65]
            docs.append(arr)
        byte_lens = [len(d) * 2 for d in docs]
        tot_bytes = float(sum(byte_lens))
        rules = [([w], [w % 12, (w + 1) % 12]) for w in range(18, 38)]

        with AnyGram(n_threads=1).fit(docs, vocab_size=V) as m:
            r_check = [([20], [1, 2])]
            for cache in (False, True):
                for use_cls in (False, True):
                    before = m.train_bits(order='inf', loo=True, cache=cache, cls=use_cls)
                    d_ex = m.delta_bits(
                        r_check, order='inf', loo=True, cache=cache, cls=use_cls, exact=True,
                    )
                    with AnyGram(n_threads=1).fit(docs, vocab_size=V) as m_copy:
                        m_copy.replace([20], [1, 2])
                        after = m_copy.train_bits(order='inf', loo=True, cache=cache, cls=use_cls)
                    tol = 1e-6 if (not cache and not use_cls) else 0.1
                    self.assertLess(
                        abs(float(d_ex[0]) - (after - before)),
                        tol,
                        msg=f'sign contract mismatch for cache={cache} cls={use_cls}',
                    )

            with AnyGram(n_threads=4).fit(docs, vocab_size=V) as m4:
                for cache in (False, True):
                    for use_cls in (False, True):
                        d_fast = m.delta_bits(
                            rules, order='inf', loo=True, cache=cache, cls=use_cls,
                        )
                        d_fast_explicit = m.delta_bits(
                            rules, order='inf', loo=True, cache=cache, cls=use_cls, exact=False,
                        )
                        np.testing.assert_allclose(d_fast, d_fast_explicit, rtol=0.0, atol=1e-12)
                        d_bpb = m.delta_bpb(
                            rules, byte_lens, order='inf', loo=True, cache=cache, cls=use_cls,
                        )
                        np.testing.assert_allclose(
                            d_bpb, d_fast / tot_bytes, rtol=0.0, atol=1e-12 / tot_bytes,
                        )
                        d_mt = m4.delta_bits(
                            rules, order='inf', loo=True, cache=cache, cls=use_cls, exact=False,
                        )
                        np.testing.assert_allclose(d_mt, d_fast, rtol=0.0, atol=1e-3)
                        self.assertTrue(np.all(np.isfinite(d_fast)))
                        if not use_cls:
                            d_ex = m.delta_bits(
                                rules, order='inf', loo=True, cache=cache, cls=False, exact=True,
                            )
                            self.assertGreater(float(np.corrcoef(d_ex, d_fast)[0, 1]), 0.85)
                            self.assertGreaterEqual(
                                float(np.mean((d_ex < 0) == (d_fast < 0))), 0.85,
                            )

            for loo in (True, False):
                for ex in (False, True):
                    d_ff = m.delta_bits(
                        rules[:4], order=1, loo=loo, cache=False, cls=False, exact=ex,
                    )
                    d_ft = m.delta_bits(
                        rules[:4], order=1, loo=loo, cache=False, cls=True, exact=ex,
                    )
                    d_tf = m.delta_bits(
                        rules[:4], order=1, loo=loo, cache=True, cls=False, exact=ex,
                    )
                    d_tt = m.delta_bits(
                        rules[:4], order=1, loo=loo, cache=True, cls=True, exact=ex,
                    )
                    self.assertEqual(float(np.max(np.abs(d_ff - d_ft))), 0.0)
                    self.assertLess(float(np.max(np.abs(d_tf - d_tt))), 1e-11)

            self.assertEqual(m.delta_bits([]).shape, (0,))
            self.assertEqual(m.delta_bpb([], byte_lens).shape, (0,))
            with self.assertRaises(ValueError):
                m.delta_bpb([], 0)
            with self.assertRaises(ValueError):
                m.delta_bits(rules[:2], cache='yes')
            with self.assertRaises(ValueError):
                m.delta_bits(rules[:2], cls='yes')
            with self.assertRaises(ValueError):
                m.delta_bits(rules[:2], exact=1)

            cp_before = m.cache_params.copy()
            gp_before = m.cls_params.copy()
            hits = m.replace([20], [1, 2])
            self.assertGreater(hits, 0)
            cp_after = m.cache_params.copy()
            self.assertTrue(np.all(np.isfinite(cp_after)))
            self.assertFalse(np.allclose(cp_before, cp_after))
            b_cls_after = m.bits(docs[:4], order='inf', loo=False, cls=True)
            self.assertTrue(math.isfinite(b_cls_after) and b_cls_after > 0.0)
            self.assertFalse(np.allclose(gp_before, m.cls_params))

    def test_four_quadrant_perturb_invariants_single_batch_and_shuffle(self):
        V = 48
        docs = _sample_docs(seed=131, n_docs=36, vocab=V, min_len=20, max_len=65)
        docs.extend([
            np.empty(0, np.uint32),
            np.array([7], np.uint32),
            np.array([10, 10, 10, 1, 2, 10, 3, 10], np.uint32),
            np.array([11, 2, 3, 11, 2, 3, 11, 2, 3], np.uint32),
        ])
        rules_clean = [
            ([10], [1, 2]),
            ([11], [2, 3]),
            ([12], [4, 4]),
            ([13], [1, 2, 3]),
            ([14], [1, 2, 3, 4]),
            ([7], [0, 1]),
        ]
        rules_cache = rules_clean + [([15], [15, 1]), ([16], [1, 16])]

        for cache in (False, True):
            for use_cls in (False, True):
                rset = rules_cache if cache else rules_clean
                loos = (True, False) if cache else (True,)
                for order in ('inf', 1):
                    for loo in loos:
                        with AnyGram(n_threads=1).fit(docs, vocab_size=V) as m:
                            batch = m.delta_bits(
                                rset, order=order, loo=loo,
                                cache=cache, cls=use_cls, exact=False,
                            )
                            singles = np.array([
                                m.delta_bits(
                                    [r], order=order, loo=loo,
                                    cache=cache, cls=use_cls, exact=False,
                                )[0]
                                for r in rset
                            ])
                            self.assertTrue(np.all(np.isfinite(batch)))
                            self.assertEqual(
                                float(np.max(np.abs(batch - singles))),
                                0.0,
                                msg=f'single vs batch c={cache} g={use_cls} o={order} loo={loo}',
                            )
                        for seed in (101, 202, 303):
                            shuf = _shuffle_docs(docs, seed)
                            with AnyGram(n_threads=1).fit(shuf, vocab_size=V) as ms:
                                d_sh = ms.delta_bits(
                                    rset, order=order, loo=loo,
                                    cache=cache, cls=use_cls, exact=False,
                                )
                                self.assertLess(
                                    float(np.max(np.abs(d_sh - batch))),
                                    1e-12,
                                    msg=(
                                        f'shuffle c={cache} g={use_cls} o={order} '
                                        f'loo={loo} seed={seed}'
                                    ),
                                )

    def test_frequent_row_thread_stability(self):
        rng = np.random.default_rng(571)
        vocab = 8192
        lens = np.full(160, 768, dtype=np.uint32)
        tokens = rng.integers(0, vocab, size=(len(lens), 768), dtype=np.uint32)
        tokens[:, ::3] = 0
        tokens[:, 1::9] = 1
        tokens[:, 7::18] = 2
        rules = [([w], [0, 1]) for w in range(2, 514)]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'frequent.agm'
            with AnyGram(1).fit((tokens.ravel(), lens), vocab) as model:
                model.save(path)
            with AnyGram.load(path, n_threads=1) as single, AnyGram.load(path, n_threads=4) as multi:
                np.testing.assert_allclose(
                    multi.delta_bits(rules), single.delta_bits(rules), rtol=3e-5, atol=1e-3,
                )

    def test_rule_buffers_and_validation(self):
        docs = [[0, 1, 2, 1], [2, 3, 0, 2], [1, 0, 2]]
        with AnyGram(1).fit(docs, vocab_size=5) as m:
            rules = [([1], [0, 2]), ([2], [3, 1]), ([1], [0, 2]), ([3], [3]), ([4], [0])]
            expected = m.delta_bits(rules)

            def reused_arrays():
                src = np.empty(1, dtype=np.int32)
                rhs = np.empty(4, dtype='>u4')
                for old, new in rules:
                    src[:] = old
                    rhs[:2 * len(new):2] = new
                    yield src, rhs[:2 * len(new):2]

            np.testing.assert_array_equal(m.delta_bits(reused_arrays()), expected)
            self.assertEqual(expected[0], expected[2])
            self.assertTrue(np.all(expected[-2:] == 0) and not np.any(np.signbit(expected[-2:])))
            self.assertEqual(m.delta_bits(iter(())).shape, (0,))
            long_rhs = np.arange(600, dtype='>i4')[::-2] % 4
            mixed = [((1,), long_rhs), (range(2), [np.int32(3), 5])]
            plain = [([1], long_rhs.tolist()), ([0, 1], [3, 5])]
            np.testing.assert_array_equal(m.delta_bits(mixed, order=1), m.delta_bits(plain, order=1))
            for side in ([], [True], [0.5], [-1], [[1]], [MAX_VOCAB], [2**64], np.array([1.0])):
                for pair in ((side, [1]), ([1], side)):
                    with self.assertRaises(ValueError):
                        m.delta_bits([rules[0], pair])
            with self.assertRaises(ValueError):
                m.delta_bits([([5], [1])])
            with mock.patch('any_gram.core._UINT32_MAX', 4):
                with self.assertRaisesRegex(ValueError, 'offset range'):
                    m.delta_bits(rules[:2])

    def test_delta_bits_self_containing_dup_and_long_rules(self):
        V = 48
        rng = np.random.default_rng(105)
        probs = np.array([1.0 / (i + 2.5) for i in range(V)], dtype=np.float64)
        probs /= probs.sum()
        docs = [rng.choice(np.arange(V, dtype=np.uint32), size=90, p=probs) for _ in range(36)]
        with AnyGram(n_threads=4).fit(docs, vocab_size=V) as m:
            self_rules = [([w], [w, (w + 1) % 8]) for w in range(10, 20)]
            d_self_ex = m.delta_bits(self_rules, order='inf', loo=True, exact=True)
            d_self_fa = m.delta_bits(self_rules, order='inf', loo=True, exact=False)
            self.assertLess(float(np.max(np.abs(d_self_ex - d_self_fa))), 1e-10)

            dup_rules = [([w], [w % 6, w % 6]) for w in range(12, 24)]
            d_dup_ex = m.delta_bits(dup_rules, order='inf', loo=True, exact=True)
            d_dup_fa = m.delta_bits(dup_rules, order='inf', loo=True, exact=False)
            self.assertTrue(np.all(np.isfinite(d_dup_fa)))
            self.assertGreater(float(np.corrcoef(d_dup_ex, d_dup_fa)[0, 1]), 0.90)

            long_rhs = [i % 6 for i in range(260)]
            long_rules = [([w], [w % 5, (w + 1) % 5]) for w in range(10, 19)] + [([19], long_rhs)]
            d_long_ex = m.delta_bits(long_rules, order='inf', loo=True, exact=True)
            d_long_fa = m.delta_bits(long_rules, order='inf', loo=True, exact=False)
            self.assertTrue(np.all(np.isfinite(d_long_fa)))
            self.assertLess(float(np.max(np.abs(d_long_ex - d_long_fa))), 1e-10)

            med_rhs = [i % 5 for i in range(64)]
            med_rules = [([w], [w % 5, (w + 1) % 5]) for w in range(10, 19)] + [([19], med_rhs)]
            d_med_fa = m.delta_bits(med_rules, order='inf', loo=True, exact=False)
            self.assertTrue(np.all(np.isfinite(d_med_fa)))


class TestNtpGen(unittest.TestCase):
    def test_ntp_four_quadrants_exactness(self):
        V = 220
        docs = _clustered_docs(seed=151, n_docs=90)
        prefixes = [
            (),
            [1],
            [219],
            [2] * 6,
            [3, 4, 5, 6] * 16,
            [7, 8, 9],
            [12, 13],
            [24, 25, 26],
            [30, 31, 32],
            [40, 200],
            [60, 200],
            [80, 200],
            list(docs[-1][:12]),
            list(docs[-2][:18]),
            [216, 217, 216, 217, 216],
        ]
        with AnyGram(n_threads=4).fit(docs, vocab_size=V) as m:
            _ = m.cache_params
            labels = m.cls_labels
            self.assertGreater(len(set(labels.tolist())), len(set((labels >> 2).tolist())))
            for cache in (False, True):
                for use_cls in (False, True):
                    for order in (1, 2, 3, 5, 'inf'):
                        for pref in prefixes:
                            probs = m.ntp(pref, order=order, cache=cache, cls=use_cls)
                            self.assertEqual(probs.dtype, np.float64)
                            self.assertEqual(probs.shape, (V,))
                            self.assertTrue(np.all(np.isfinite(probs)) and np.all(probs >= 0.0))
                            self.assertLessEqual(abs(float(probs.sum()) - 1.0), 1e-13)
                            sc = m.bits(
                                [list(pref) + [w] for w in range(V)],
                                order=order, loo=False, cache=cache,
                                cls=use_cls, token_wise=True,
                            )
                            ref_bits = np.array([float(a[-1]) for a in sc], dtype=np.float64)
                            got_bits = -np.log2(np.maximum(probs, 1e-300))
                            self.assertLessEqual(
                                float(np.max(np.abs(got_bits - ref_bits))), 1e-12,
                            )

            with tempfile.TemporaryDirectory() as td:
                p_path = Path(td) / 'np_rt.agm'
                m.save(p_path)
                with AnyGram.load(p_path, n_threads=2, verify=True) as ml:
                    for cache in (False, True):
                        for use_cls in (False, True):
                            p1 = m.ntp(prefixes[-3], order='inf', cache=cache, cls=use_cls)
                            p2 = ml.ntp(prefixes[-3], order='inf', cache=cache, cls=use_cls)
                            self.assertLessEqual(float(np.max(np.abs(p1 - p2))), 1e-15)
                            g1 = m.gen(
                                prefixes[-3], max_tokens=16, seed=77,
                                cache=cache, cls=use_cls,
                            )
                            g2 = ml.gen(
                                prefixes[-3], max_tokens=16, seed=77,
                                cache=cache, cls=use_cls,
                            )
                            self.assertEqual(g1, g2)

    def test_greedy_sparse_successors(self):
        # Token 0 has many successors. Token 1 leads back to 0.
        docs = [[0, i, 0] for i in range(1, 513)] + [[1, 0, 1, 0]] * 64
        docs += [[600, 7, 0], [601, 9], [601, 8], [602, 0], [602, 0]]
        with AnyGram(1).fit(docs, vocab_size=1024) as m:
            for pref in ([], [1], [600], [601], [602], [1, 0, 1], [999]):
                for order in (1, 2, 6, 'inf'):
                    cur = pref.copy()
                    for _ in range(12):
                        cur.append(int(m.ntp(cur, order=order).argmax()))
                    expected = cur[len(pref):]
                    for n in (1, 2, 12):
                        self.assertEqual(m.gen(pref, order=order, max_tokens=n, temperature=0),
                                         expected[:n])

        with AnyGram(1).fit([[700, 200], [700, 100]], vocab_size=1024) as m:
            self.assertEqual(m.gen([], order=1, max_tokens=8, temperature=0, eos_token=700),
                             [700])
            self.assertEqual(m.gen([700], order=2, max_tokens=8, temperature=0, eos_token=100),
                             [100])

    def test_gen_four_quadrants_and_validation(self):
        V = 64
        rng = np.random.default_rng(161)
        docs = []
        for _ in range(60):
            seq = []
            for _ in range(25):
                g = int(rng.integers(0, 4))
                w1 = g * 12 + int(rng.integers(0, 12))
                w2 = 48 + g * 4 + int(rng.integers(0, 4))
                seq.extend([w1, w2])
            docs.append(seq)
        with AnyGram(n_threads=4).fit(docs, vocab_size=V) as m:
            for cache in (False, True):
                for use_cls in (False, True):
                    for order in (1, 2, 3, 5, 'inf'):
                        for pref in ([], list(docs[0][:6])):
                            gen = m.gen(
                                pref, max_tokens=32, order=order, temperature=0.0,
                                cache=cache, cls=use_cls,
                            )
                            self.assertEqual(len(gen), 32)
                            cur = list(pref)
                            for tok in gen:
                                p = m.ntp(cur, order=order, cache=cache, cls=use_cls)
                                self.assertEqual(tok, int(np.argmax(p)))
                                cur.append(tok)

            for cache in (False, True):
                for use_cls in (False, True):
                    a = m.gen(
                        docs[0][:5], max_tokens=20, temperature=1.0,
                        seed=12345, cache=cache, cls=use_cls,
                    )
                    b = m.gen(
                        docs[0][:5], max_tokens=20, temperature=1.0,
                        seed=12345, cache=cache, cls=use_cls,
                    )
                    d = m.gen(
                        docs[0][:5], max_tokens=20, temperature=1.0,
                        seed=54321, cache=cache, cls=use_cls,
                    )
                    self.assertEqual(a, b)
                    self.assertNotEqual(a, d)

            full_seq = m.gen([], max_tokens=20, order='inf', temperature=0.0, cache=True, cls=True)
            eos_tok = full_seq[4]
            first_pos = full_seq.index(eos_tok)
            cut_seq = m.gen(
                [], max_tokens=20, order='inf', temperature=0.0,
                eos_token=eos_tok, cache=True, cls=True,
            )
            self.assertEqual(cut_seq, full_seq[:first_pos + 1])
            self.assertEqual(m.gen([], max_tokens=0, cache=True, cls=True), [])

            pref = list(docs[0][:10])
            for cache in (False, True):
                for use_cls in (False, True):
                    p_true = m.ntp(pref, order='inf', cache=cache, cls=use_cls)
                    n_draws = 10000
                    counts = np.zeros(V, dtype=np.int64)
                    for s in range(n_draws):
                        tok = m.gen(
                            pref, max_tokens=1, temperature=1.0,
                            seed=70000 + s, cache=cache, cls=use_cls,
                        )[0]
                        counts[tok] += 1
                    tv = 0.5 * float(np.abs(counts / n_draws - p_true).sum())
                    self.assertLess(tv, 0.03)

            for bad_pref in ([-1], [V], [[0, 1]], [1.5], [True], 'abc'):
                with self.assertRaises(ValueError):
                    m.ntp(bad_pref)
                with self.assertRaises(ValueError):
                    m.gen(bad_pref, max_tokens=0)
            for bad_mt in (-1, True, 1.5, '5'):
                with self.assertRaises(ValueError):
                    m.gen([], max_tokens=bad_mt)
            for bad_t in (-0.1, float('nan'), float('inf'), True, '1.0'):
                with self.assertRaises(ValueError):
                    m.gen([], max_tokens=2, temperature=bad_t)
            for bad_eos in (-1, V, True, 1.5):
                with self.assertRaises(ValueError):
                    m.gen([], max_tokens=2, eos_token=bad_eos)
            with self.assertRaises(ValueError):
                m.ntp([], cls='yes')
            with self.assertRaises(ValueError):
                m.gen([], max_tokens=2, cls='yes')


class TestPersistence(unittest.TestCase):
    def test_query_fits_only_reachable_extensions(self):
        docs = [[], [1], [1, 2, 3, 1, 2, 3], [1, 2, 3], [1, 2, 4]]
        both = dict(cache=True, cls=True)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'model.agm'

            def flags(m):
                m.save(path)
                return path.read_bytes()[15] & 0x90

            with AnyGram().fit(docs, 8) as m:
                np.testing.assert_array_equal(m.ntp([], order=4, **both), m.ntp())
                self.assertEqual(m.gen([], max_tokens=1, seed=5, **both), m.gen([], max_tokens=1, seed=5))
                first = [[], [1], [3]]
                for loo in (False, True):
                    self.assertAlmostEqual(m.bits(first, loo=loo, **both), m.bits(first, loo=loo))
                    self.assertAlmostEqual(m.bits(docs, order=1, loo=loo, cls=True), m.bits(docs, order=1, loo=loo))
                    self.assertAlmostEqual(m.train_bits(order=1, loo=loo, cls=True), m.train_bits(order=1, loo=loo))
                self.assertEqual(flags(m), 0)
                np.testing.assert_array_equal(m.ntp([1], order=1, cls=True), m.ntp())
                self.assertEqual(m.gen([1], max_tokens=4, order=1, cls=True, seed=7),
                                 m.gen([1], max_tokens=4, order=1, seed=7))
                self.assertEqual(flags(m), 0)
                m.train_bits(order=1, **both)
                self.assertEqual(flags(m), 0x10)
                m.gen([], max_tokens=2, **both)
                self.assertEqual(flags(m), 0x90)
                m.ntp([], **both)
                self.assertEqual(flags(m), 0x90)
                m.save(path, cache=False, cls=False)
            with AnyGram.load(path, verify=True) as m:
                for order in (6, 7):
                    self.assertAlmostEqual(m.train_bits(order=order, **both),
                                           m.bits(docs, order=order, loo=True, **both), places=10)
                self.assertEqual(flags(m), 0x90)
            with AnyGram().fit(first, 8) as m:
                self.assertAlmostEqual(m.train_bits(**both), m.train_bits())
                self.assertEqual(flags(m), 0)
                self.assertEqual(m.replace([3], [1, 1]), 1)
                m.train_bits(**both)
                self.assertEqual(flags(m), 0x90)

    def test_save_load_roundtrip_and_no_compact_kwarg(self):
        V = 48
        docs = _sample_docs(seed=41, n_docs=40, vocab=V, min_len=20, max_len=60)
        ev = _sample_docs(seed=42, n_docs=8, vocab=V, min_len=20, max_len=50)
        with AnyGram(n_threads=4).fit(docs, vocab_size=V) as m:
            cp = m.cache_params.copy()
            gp = m.cls_params.copy()
            ref_ev = {
                (ca, cl): m.bits(ev, cache=ca, cls=cl)
                for ca in (False, True)
                for cl in (False, True)
            }
            ref_tr = {
                (ca, cl): m.train_bits(order='inf', loo=True, cache=ca, cls=cl)
                for ca in (False, True)
                for cl in (False, True)
            }

            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / 'model.agm'
                with self.assertRaises(TypeError):
                    m.save(path, compact=True)
                with self.assertRaises(ValueError):
                    m.save(path, cache=1)
                with self.assertRaises(ValueError):
                    m.save(path, cls='yes')
                m.save(path)
                for ver in (False, True):
                    with AnyGram.load(path, n_threads=4, verify=ver) as ml:
                        self.assertEqual(ml.vocab_size, V)
                        self.assertEqual(ml.total_tokens, m.total_tokens)
                        self.assertEqual(float(np.max(np.abs(ml.cache_params - cp))), 0.0)
                        self.assertEqual(float(np.max(np.abs(ml.cls_params - gp))), 0.0)
                        for ca in (False, True):
                            for cl in (False, True):
                                b_ev = ml.bits(ev, cache=ca, cls=cl)
                                b_tr = ml.train_bits(order='inf', loo=True, cache=ca, cls=cl)
                                self.assertLess(abs(b_ev - ref_ev[(ca, cl)]), 1e-11)
                                self.assertLess(abs(b_tr - ref_tr[(ca, cl)]), 1e-10)

                # save(cache=False, cls=False) omits optional sections without mutating in-memory m
                p_base = Path(td) / 'base_only.agm'
                m.save(p_base, cache=False, cls=False)
                flags_base = p_base.read_bytes()[15]
                self.assertEqual(flags_base & ((1 << 4) | (1 << 7)), 0)
                with AnyGram.load(p_base, n_threads=2, verify=True) as mb:
                    self.assertLess(abs(mb.bits(ev) - ref_ev[(False, False)]), 1e-11)
                    # save(cache=True, cls=True) on base-only model fits and writes both sections
                    p_forced = Path(td) / 'forced_full.agm'
                    mb.save(p_forced, cache=True, cls=True)
                    flags_full = p_forced.read_bytes()[15]
                    self.assertEqual(flags_full & ((1 << 4) | (1 << 7)), (1 << 4) | (1 << 7))
                    with AnyGram.load(p_forced, n_threads=2, verify=True) as mf:
                        self.assertEqual(float(np.max(np.abs(mf.cache_params - cp))), 0.0)
                        self.assertEqual(float(np.max(np.abs(mf.cls_params - gp))), 0.0)

    def test_corrupted_agm_files_raise_value_error(self):
        docs = _sample_docs(seed=51, n_docs=20, vocab=32)
        with AnyGram(n_threads=2).fit(docs, vocab_size=32) as m:
            with tempfile.TemporaryDirectory() as td:
                good = Path(td) / 'good.agm'
                m.save(good)
                raw = good.read_bytes()

                cases = {
                    'empty': b'',
                    'tiny': raw[:12],
                    'bad_magic': b'BADMAGIC' + raw[8:],
                    'bad_version': raw[:8] + (999).to_bytes(4, 'little') + raw[12:],
                    'truncated_mid': raw[: len(raw) // 2],
                    'truncated_tail': raw[:-7],
                    'corrupt_header_vocab': raw[:20] + (0).to_bytes(4, 'little') + raw[24:],
                    'corrupt_n_states_zero': raw[:48] + (0).to_bytes(8, 'little') + raw[56:],
                }
                for name, payload in cases.items():
                    p = Path(td) / f'{name}.agm'
                    p.write_bytes(payload)
                    with self.assertRaises(ValueError, msg=name):
                        AnyGram.load(p, n_threads=2)

    def test_verify_blocks_downgrade_and_section_table_tampering(self):
        docs = _sample_docs(seed=91, n_docs=24, vocab=32)
        with AnyGram(n_threads=2).fit(docs, vocab_size=32) as m:
            with tempfile.TemporaryDirectory() as td:
                good = Path(td) / 'good.agm'
                m.save(good)
                raw = bytearray(good.read_bytes())

                with AnyGram.load(good, n_threads=2, verify=True) as ml:
                    self.assertEqual(ml.vocab_size, 32)

                self.assertEqual(struct.unpack_from('<d', raw, 24)[0], 1e-4)
                other = bytearray(raw)
                struct.pack_into('<d', other, 24, 0.5)
                incompatible = Path(td) / 'smoothing.agm'
                incompatible.write_bytes(other)
                for verify in (False, True):
                    with self.assertRaisesRegex(ValueError, 'unigram smoothing'):
                        AnyGram.load(incompatible, verify=verify)

                hdr_sz = 832
                n_sec_off = hdr_sz - 56
                ver = struct.unpack_from('<H', raw, 8)[0]
                self.assertEqual(ver, 4)
                n_sec = struct.unpack_from('<Q', raw, n_sec_off)[0]
                self.assertGreaterEqual(n_sec, 8)
                self.assertLessEqual(n_sec, 256)

                secs = [
                    struct.unpack_from('<IIQQ', raw, hdr_sz + i * 24)
                    for i in range(n_sec)
                ]
                sec0_off = secs[0][3]

                no_ck = bytearray(raw)
                no_ck[15] &= ~(1 << 5)
                p_nock = Path(td) / 'no_ck.agm'
                p_nock.write_bytes(bytes(no_ck))
                with self.assertRaises(ValueError):
                    AnyGram.load(p_nock, n_threads=2, verify=True)
                with AnyGram.load(p_nock, n_threads=2, verify=False) as ml_ok:
                    self.assertEqual(ml_ok.vocab_size, 32)

                for old_v in (2, 3):
                    downgraded = bytearray(raw)
                    struct.pack_into('<H', downgraded, 8, old_v)
                    downgraded[15] &= ~(1 << 5)
                    p_down = Path(td) / f'downgrade_v{old_v}.agm'
                    p_down.write_bytes(bytes(downgraded))
                    with self.assertRaises(ValueError):
                        AnyGram.load(p_down, n_threads=2, verify=True)
                    with self.assertRaises(ValueError):
                        AnyGram.load(p_down, n_threads=2, verify=False)

                tampered = bytearray(raw)
                tampered[len(tampered) // 2] ^= 0x01
                p_tamp = Path(td) / 'tampered.agm'
                p_tamp.write_bytes(bytes(tampered))
                with self.assertRaises(ValueError):
                    AnyGram.load(p_tamp, n_threads=2, verify=True)

                cyc = bytearray(raw)
                struct.pack_into('<i', cyc, sec0_off + 24 + 4, 1)
                p_cyc = Path(td) / 'cycle.agm'
                p_cyc.write_bytes(bytes(cyc))
                with self.assertRaises(ValueError):
                    AnyGram.load(p_cyc, n_threads=2, verify=False)

                bad_order = bytearray(raw)
                struct.pack_into('<Q', bad_order, hdr_sz + 0 * 24 + 16, secs[1][3])
                struct.pack_into('<Q', bad_order, hdr_sz + 1 * 24 + 16, secs[0][3])
                p_ord = Path(td) / 'sec_order.agm'
                p_ord.write_bytes(bytes(bad_order))
                with self.assertRaises(ValueError):
                    AnyGram.load(p_ord, n_threads=2, verify=False)

                bad_ov = bytearray(raw)
                struct.pack_into('<Q', bad_ov, hdr_sz + 1 * 24 + 16, secs[0][3])
                p_ov = Path(td) / 'sec_overlap.agm'
                p_ov.write_bytes(bytes(bad_ov))
                with self.assertRaises(ValueError):
                    AnyGram.load(p_ov, n_threads=2, verify=False)

                bad_dup = bytearray(raw)
                struct.pack_into('<I', bad_dup, hdr_sz + 1 * 24 + 0, secs[0][0])
                p_dup = Path(td) / 'sec_duptag.agm'
                p_dup.write_bytes(bytes(bad_dup))
                with self.assertRaises(ValueError):
                    AnyGram.load(p_dup, n_threads=2, verify=False)

                bad_align = bytearray(raw)
                struct.pack_into('<Q', bad_align, hdr_sz + 1 * 24 + 16, secs[1][3] + 8)
                p_aln = Path(td) / 'sec_unaligned.agm'
                p_aln.write_bytes(bytes(bad_align))
                with self.assertRaises(ValueError):
                    AnyGram.load(p_aln, n_threads=2, verify=False)

                for bad_n in (0, 257, 100000):
                    bad_nsec = bytearray(raw)
                    struct.pack_into('<Q', bad_nsec, n_sec_off, bad_n)
                    p_ns = Path(td) / f'sec_nsec_{bad_n}.agm'
                    p_ns.write_bytes(bytes(bad_nsec))
                    with self.assertRaises(ValueError):
                        AnyGram.load(p_ns, n_threads=2, verify=False)

                def with_extra_sec(tag_val):
                    new_n = n_sec + 1
                    old_tab_end = hdr_sz + n_sec * 24 + ((64 - (n_sec * 24) % 64) % 64)
                    new_tab_end = hdr_sz + new_n * 24 + ((64 - (new_n * 24) % 64) % 64)
                    shift = new_tab_end - old_tab_end
                    body = bytes(raw[old_tab_end:])
                    extra_payload = b'\xAA' * 64
                    out = bytearray(raw[:hdr_sz])
                    struct.pack_into('<Q', out, n_sec_off, new_n)
                    for tg, eb, cnt, off in secs:
                        out.extend(struct.pack('<IIQQ', tg, eb, cnt, off + shift))
                    out.extend(struct.pack('<IIQQ', tag_val, 8, 8, new_tab_end + len(body)))
                    out.extend(b'\x00' * (new_tab_end - len(out)))
                    out.extend(body)
                    out.extend(extra_payload)
                    return bytes(out)

                p_opt = Path(td) / 'sec_opt_future.agm'
                p_opt.write_bytes(with_extra_sec((1 << 31) | (4 << 8) | 0))
                with AnyGram.load(p_opt, n_threads=2, verify=False) as ml_opt:
                    self.assertEqual(ml_opt.vocab_size, 32)

                p_req = Path(td) / 'sec_req_unknown.agm'
                p_req.write_bytes(with_extra_sec((4 << 8) | 0))
                with self.assertRaises(ValueError):
                    AnyGram.load(p_req, n_threads=2, verify=False)


class TestCls(unittest.TestCase):
    def test_class_bottom_escape_boundary(self):
        for count in (254, 255, 256):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as td:
                docs = [[i, 0] for i in range(1, count + 1)]
                docs.extend([count + i, i] for i in range(1, 481))
                path = Path(td) / 'bottom.agm'
                with AnyGram(4).fit(docs, vocab_size=count + 481) as m:
                    expected = m.bits(docs, cls=True)
                    m.save(path)
                raw = path.read_bytes()
                sections = {}
                for i in range(struct.unpack_from('<Q', raw, 776)[0]):
                    tag, width, size, start = struct.unpack_from('<IIQQ', raw, 832 + i * 24)
                    sections[tag] = raw[start:start + size * width]
                for level in (4, 12):
                    tag = (1 << 31) | (3 << 8) | level
                    small = sections[tag]
                    self.assertEqual(max(small), min(count, 255))
                    self.assertEqual(small.count(b'\xff'), int(count >= 255))
                    large = struct.pack('<I', count) if count >= 255 else b''
                    self.assertEqual(sections[tag + 1], large)
                with AnyGram.load(path, n_threads=2, verify=True) as loaded:
                    self.assertEqual(loaded.bits(docs, cls=True), expected)

    def test_cls_loo_replace_saveload_and_class_section_tamper(self):
        V = 220
        docs = _clustered_docs(seed=171, n_docs=90)
        with AnyGram(n_threads=4).fit(docs, vocab_size=V) as m:
            self.assertEqual(m.cls_params.shape, (24,))
            self.assertEqual(m.cls_labels.shape, (V,))
            for cache in (False, True):
                ts = m.train_bits(order='inf', loo=True, cache=cache, cls=True)
                ds = m.bits(docs, order='inf', loo=True, cache=cache, cls=True)
                per_doc = m.bits(
                    docs, order='inf', loo=True, cache=cache, cls=True, token_wise=True,
                )
                self.assertAlmostEqual(ts, ds, places=10)
                self.assertAlmostEqual(ts, float(sum(float(a.sum()) for a in per_doc)), places=9)

            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / 'cls_full.agm'
                m.save(path)
                raw = bytearray(path.read_bytes())
                with AnyGram.load(path, n_threads=2, verify=True) as ml:
                    self.assertTrue(np.array_equal(ml.cls_labels, m.cls_labels))
                    self.assertTrue(np.array_equal(ml.cls_params, m.cls_params))
                    for cache in (False, True):
                        s1 = m.bits(docs[:8], order='inf', loo=False, cache=cache, cls=True)
                        s2 = ml.bits(docs[:8], order='inf', loo=False, cache=cache, cls=True)
                        self.assertEqual(s1, s2)

                hdr_sz = 832
                n_sec = struct.unpack_from('<Q', raw, hdr_sz - 56)[0]
                sec_map = {}
                for i in range(n_sec):
                    tag, eb, cnt, off = struct.unpack_from('<IIQQ', raw, hdr_sz + i * 24)
                    sec_map[tag] = (eb, cnt, off)
                kSecClsMeta = (1 << 31) | (3 << 8) | 0
                kSecClsParams = (1 << 31) | (3 << 8) | 1
                kSecClsLabels = (1 << 31) | (3 << 8) | 2
                kSecClsFineMap = (1 << 31) | (3 << 8) | 3
                kSecClsLv64Ids = (1 << 31) | (3 << 8) | 6
                kSecClsLv64States = (1 << 31) | (3 << 8) | 7
                kSecClsLv64Rows = (1 << 31) | (3 << 8) | 8
                kSecClsLv64SlotsSmall = (1 << 31) | (3 << 8) | 9
                self.assertIn(kSecClsMeta, sec_map)
                self.assertIn(kSecClsParams, sec_map)
                self.assertIn(kSecClsLabels, sec_map)

                def assert_rejects(mut_bytes, name):
                    bad_p = Path(td) / f'tamper_{name}.agm'
                    bad_p.write_bytes(mut_bytes)
                    with self.assertRaises(ValueError, msg=f'should reject {name}'):
                        AnyGram.load(bad_p, n_threads=2, verify=False)

                b = bytearray(raw)
                b[15] &= 0x7F
                assert_rejects(b, 'flag_cleared')

                b = bytearray(raw)
                struct.pack_into('<Q', b, sec_map[kSecClsMeta][2], 65)
                assert_rejects(b, 'bad_mode65')

                b = bytearray(raw)
                struct.pack_into('<d', b, sec_map[kSecClsParams][2], float('nan'))
                assert_rejects(b, 'nan_param')

                b = bytearray(raw)
                struct.pack_into('<d', b, sec_map[kSecClsParams][2] + 8, float('inf'))
                assert_rejects(b, 'inf_param')

                b = bytearray(raw)
                b[sec_map[kSecClsFineMap][2]] = 255
                assert_rejects(b, 'oob_finemap')

                b = bytearray(raw)
                struct.pack_into('<Q', b, sec_map[kSecClsMeta][2], 64)
                assert_rejects(b, 'invalid_cls_mode_64')

                if sec_map[kSecClsLv64Ids][1] > 0:
                    b = bytearray(raw)
                    struct.pack_into('<I', b, sec_map[kSecClsLv64Ids][2], 0x7FFFFFFF)
                    assert_rejects(b, 'oob_lv64_id')
                if sec_map[kSecClsLv64States][1] > 0:
                    b = bytearray(raw)
                    struct.pack_into('<I', b, sec_map[kSecClsLv64States][2] + 8, 0x7FFFFFFF)
                    assert_rejects(b, 'oob_lv64_first')
                    b = bytearray(raw)
                    struct.pack_into('<I', b, sec_map[kSecClsLv64States][2] + 12, 0x7FFFFFFF)
                    assert_rejects(b, 'oob_lv64_bias')
                if sec_map[kSecClsLv64Rows][1] > 0:
                    b = bytearray(raw)
                    struct.pack_into('<II', b, sec_map[kSecClsLv64Rows][2], 5, 99)
                    assert_rejects(b, 'bad_row_sup')
                if sec_map[kSecClsLv64SlotsSmall][1] > 0:
                    b = bytearray(raw)
                    off_s = sec_map[kSecClsLv64SlotsSmall][2]
                    b[off_s] = 0 if b[off_s] == 255 else 255
                    assert_rejects(b, 'bad_escape_cnt')

            old_cls_p = m.cls_params.copy()
            hits = m.replace([docs[-1][0], docs[-1][1]], [V - 1])
            self.assertGreater(hits, 0)
            s_after = m.bits(docs[:4], order='inf', loo=False, cls=True)
            self.assertTrue(math.isfinite(s_after) and s_after > 0.0)
            self.assertFalse(np.allclose(old_cls_p, m.cls_params))


class TestConcurrency(unittest.TestCase):
    def test_fork_after_pool_warmup_does_not_deadlock(self):
        if sys.platform == 'win32':
            self.skipTest('fork not available on Windows')
        docs = _sample_docs(seed=71, n_docs=32, vocab=32, min_len=20, max_len=60)
        with AnyGram(n_threads=4).fit(docs, vocab_size=32) as parent_m:
            parent_b = parent_m.train_bits(order='inf', loo=True)
            self.assertTrue(np.isfinite(parent_b))

            ctx = mp.get_context('fork')
            q = ctx.Queue()
            p = ctx.Process(target=_fork_worker, args=(q,))
            p.start()
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
                self.fail('forked child deadlocked in ThreadPool')
            self.assertEqual(p.exitcode, 0)
            res = q.get(timeout=5)
            self.assertEqual(res[0], 'ok', msg=res)
            self.assertTrue(np.isfinite(res[1]) and res[2] > 0 and res[4])

    def test_concurrent_fit_cache_cls_save_and_bits_thread_safety(self):
        V = 40
        docs = _sample_docs(seed=81, n_docs=36, vocab=V, min_len=24, max_len=64)
        ev = _sample_docs(seed=82, n_docs=8, vocab=V, min_len=20, max_len=50)
        rules = [([w], [w % 6, (w + 1) % 6]) for w in range(8, 16)]
        with AnyGram(n_threads=4).fit(docs, vocab_size=V) as m:
            errors = []
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                saved_paths = []
                saved_lock = threading.Lock()

                def worker_python(tid):
                    try:
                        for rep in range(3):
                            kind = tid % 4
                            if kind == 0:
                                _ = m.cache_params
                                _ = m.cls_params
                            elif kind == 1:
                                out_p = td_p / f'py_{tid}_{rep}.agm'
                                m.save(out_p)
                                with saved_lock:
                                    saved_paths.append(out_p)
                            elif kind == 2:
                                ord_val = (2, 3, 'inf')[rep % 3]
                                b = m.bits(
                                    ev, order=ord_val, loo=False,
                                    cache=(rep % 2 == 1), cls=(tid % 2 == 0),
                                )
                                if not (np.isfinite(b) and b > 0.0):
                                    raise AssertionError(f'invalid bits: {b}')
                            else:
                                d = m.delta_bits(
                                    rules, order='inf', loo=True,
                                    cache=(rep % 2 == 1), cls=True, exact=False,
                                )
                                if not np.all(np.isfinite(d)):
                                    raise AssertionError(f'non-finite delta_bits: {d}')
                    except BaseException as exc:
                        errors.append(('py', tid, repr(exc)))

                threads = [threading.Thread(target=worker_python, args=(t,)) for t in range(8)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=60)
                    self.assertFalse(t.is_alive(), msg='worker_python thread timed out')
                self.assertEqual(errors, [])

                x_ev, l_ev = _pack(ev)

                def worker_cabi(tid):
                    try:
                        lib = m._lib
                        h = m._handle
                        for rep in range(3):
                            if tid % 3 == 0:
                                buf = np.empty(16, dtype=np.float64)
                                lib.ag_cache_params(h, buf.ctypes.data)
                            elif tid % 3 == 1:
                                out_p = td_p / f'c_{tid}_{rep}.agm'
                                lib.ag_save(h, os.fsencode(out_p), -1, -1)
                                with saved_lock:
                                    saved_paths.append(out_p)
                            else:
                                tot = c.c_double()
                                ord_val = (2, 4, 0)[rep % 3]
                                lib.ag_bits(
                                    h, x_ev.ctypes.data, l_ev.ctypes.data,
                                    len(l_ev), ord_val, False,
                                    rep % 2 == 1, True, None, c.byref(tot),
                                )
                                if not (np.isfinite(tot.value) and tot.value > 0.0):
                                    raise AssertionError(f'invalid C ABI bits: {tot.value}')
                    except BaseException as exc:
                        errors.append(('cabi', tid, repr(exc)))

                threads2 = [threading.Thread(target=worker_cabi, args=(t,)) for t in range(6)]
                for t in threads2:
                    t.start()
                for t in threads2:
                    t.join(timeout=60)
                    self.assertFalse(t.is_alive(), msg='worker_cabi thread timed out')
                self.assertEqual(errors, [])
                self.assertGreater(len(saved_paths), 0)
                for p in saved_paths:
                    with AnyGram.load(p, n_threads=2, verify=True) as ml:
                        b = ml.bits(ev, order='inf', loo=False)
                        self.assertTrue(np.isfinite(b) and b > 0.0)


class TestBindingAndCABI(unittest.TestCase):
    def test_binding_readonly_fallback_flock_and_shlex_cxx(self):
        real_src = Path(_binding.__file__).with_name('_core.cpp')
        real_so, _ = _binding._resolve_target(real_src)
        if not real_so.exists():
            _binding.library()
            real_so, _ = _binding._resolve_target(real_src)

        with tempfile.TemporaryDirectory() as td:
            ro_dir = Path(td) / 'ro_pkg'
            cache_dir = Path(td) / 'xdg_cache'
            ro_dir.mkdir()
            src_cpp = ro_dir / '_core.cpp'
            src_cpp.write_text(
                'extern "C" __attribute__((visibility("default"))) '
                'int ag_stub_add(int a, int b) { return a + b; }\n'
            )
            os.chmod(ro_dir, stat.S_IRUSR | stat.S_IXUSR)
            try:
                env_patch = {
                    'XDG_CACHE_HOME': str(cache_dir),
                    'CXX': 'g++ -O3',
                    'ANY_GRAM_QUIET': '1',
                }
                with mock.patch.dict(os.environ, env_patch):
                    target, need_build = _binding._resolve_target(src_cpp)
                    self.assertTrue(need_build)
                    self.assertEqual(target.parent, cache_dir / 'any-gram')
                    self.assertIn(sys.platform, target.name)
                    _binding._compile_core(src_cpp, target)
                    self.assertTrue(target.exists())
                    stub = c.CDLL(str(target))
                    stub.ag_stub_add.argtypes = [c.c_int, c.c_int]
                    stub.ag_stub_add.restype = c.c_int
                    self.assertEqual(stub.ag_stub_add(20, 22), 42)
                    target2, need_build2 = _binding._resolve_target(src_cpp)
                    self.assertEqual(target2, target)
                    self.assertFalse(need_build2)
            finally:
                os.chmod(ro_dir, stat.S_IRWXU)

        # Verify fcntl.flock ENOLCK fallback genuinely runs on a fresh unbuilt target
        if _binding.fcntl is not None:
            with tempfile.TemporaryDirectory() as td:
                tmp_target = Path(td) / '_core.flock_test.so'

                def fake_compile(_src, dst):
                    shutil.copy2(real_so, dst)

                try:
                    _binding.library.cache_clear()
                    with mock.patch.object(
                        _binding, '_resolve_target', return_value=(tmp_target, True),
                    ), mock.patch.object(
                        _binding, '_compile_core', side_effect=fake_compile,
                    ) as mock_compile, mock.patch.object(
                        _binding.fcntl, 'flock', side_effect=OSError(errno.ENOLCK, 'no locks'),
                    ) as mock_flock:
                        lib = _binding.library()
                        self.assertIsNotNone(lib)
                        self.assertTrue(tmp_target.exists())
                        mock_flock.assert_called_once()
                        mock_compile.assert_called_once()
                finally:
                    _binding.library.cache_clear()

    def test_c_abi_null_pointers_and_exports(self):
        lib = _binding.library()
        for removed in (
            'ag_bits_ex', 'ag_bits_cache', 'ag_next_probs_ex',
            'ag_generate_ex', 'ag_gains', 'ag_gains_ex', 'ag_load_ex',
            'ag_fit_cache', 'ag_fit_cls', 'ag_cls_info', 'ag_discounts',
            'ag_num_params', 'ag_info', 'ag_mem_stats',
        ):
            self.assertFalse(hasattr(lib, removed), msg=f'legacy export present: {removed}')

        self.assertEqual(int(lib.ag_num_base_params()), 84)
        self.assertEqual(int(lib.ag_num_cache_params()), 16)
        self.assertEqual(int(lib.ag_num_cls_params()), 24)

        with self.assertRaises(ValueError):
            lib.ag_new(None, None, 1, 8, 1, None)
        with self.assertRaises(ValueError):
            lib.ag_bits(None, None, None, 0, 0, False, False, False, None, None)
        with self.assertRaises(ValueError):
            lib.ag_next_probs(None, None, 0, 0, False, False, None)
        with self.assertRaises(ValueError):
            lib.ag_generate(None, None, 0, 1, 0, 1.0, -1, 0, False, False, None, None)
        with self.assertRaises(ValueError):
            lib.ag_base_params(None, None)
        with self.assertRaises(ValueError):
            lib.ag_cache_params(None, None)
        with self.assertRaises(ValueError):
            lib.ag_cls_params(None, None)
        with self.assertRaises(ValueError):
            lib.ag_cls_labels(None, None)
        with self.assertRaises(ValueError):
            lib.ag_replace(None, None, 1, None, 1, None)
        with self.assertRaises(ValueError):
            lib.ag_delta_bits(None, None, None, 1, 0, True, False, False, False, None)
        with self.assertRaises(ValueError):
            lib.ag_save(None, b'/tmp/never.agm', -1, -1)
        with self.assertRaises(ValueError):
            lib.ag_load(None, 1, False, None, None, None)

        docs = _sample_docs(seed=121, n_docs=8, vocab=16)
        with AnyGram(n_threads=2).fit(docs, vocab_size=16) as m:
            before = m.train_bits(order='inf', loo=True)
            a = np.array([int(docs[0][0])], dtype=np.uint32)
            b_bad = np.array([MAX_VOCAB], dtype=np.uint32)
            hits = c.c_size_t()
            with self.assertRaises(ValueError):
                m._lib.ag_replace(
                    m._handle, a.ctypes.data, 1, b_bad.ctypes.data, 1, c.byref(hits),
                )
            after = m.train_bits(order='inf', loo=True)
            self.assertAlmostEqual(before, after, places=12)


if __name__ == '__main__':
    unittest.main(verbosity=2)
