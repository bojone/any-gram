"""Self-contained verification suite for any-gram 0.2.0.

Run directly with: python3 tests/test_any_gram.py
Also compatible with: python3 -m unittest / pytest
"""

from array import array
from concurrent.futures import ThreadPoolExecutor
import copy
from collections import Counter
from contextlib import contextmanager
import ctypes as c
import errno
import gzip
import hashlib
import importlib.util
import json
import inspect
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import stat
import struct
import subprocess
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


def _patterned_docs(seed=151, n_docs=90):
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


def _sections(raw):
    count, = struct.unpack_from('<Q', raw, 96)
    return list(struct.iter_unpack('<IIQQ', raw[128:128 + count * 24]))


@contextmanager
def _fixed_gates(model, docs, vocab_size=None):
    def parameter_slice(raw):
        _, width, count, start = next(s for s in _sections(raw) if s[0] == 0x200)
        return slice(start, start + width * count)

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / 'model.agm'
        model.save(path)
        src = path.read_bytes()
        with AnyGram().fit(docs, model.vocab_size if vocab_size is None else vocab_size) as rebuilt:
            rebuilt.save(path)
        dst = bytearray(path.read_bytes())
        dst[parameter_slice(dst)] = src[parameter_slice(src)]
        path.write_bytes(dst)
        with AnyGram.load(path) as fixed:
            yield fixed


def _fixed_deltas(model, rules, order, **opts):
    # Finite-order batches may approximate even beyond the longest document.
    return np.array([model.delta_bits([r], order=order, exact=False, **opts)[0] for r in rules])


def _shuffle_docs(docs, seed):
    rng = np.random.default_rng(seed)
    return [docs[i] for i in rng.permutation(len(docs))]


def _fork_worker(q):
    try:
        docs = _sample_docs(seed=77, n_docs=24, vocab=32, min_len=20, max_len=60)
        with AnyGram(n_threads=4).fit(docs, vocab_size=32) as m:
            b = m.train_bits(order='inf', loo=1)
            b2 = m.bits(docs[:5], order='inf', loo=-1)
            rules = [([w], [w % 6, (w + 1) % 6]) for w in range(6, 18)]
            d = m.delta_bits(rules, order='inf', exact=False)
            q.put(('ok', float(b), int(m.total_tokens), float(b2), bool(np.all(np.isfinite(d)))))
    except BaseException as exc:
        q.put(('err', repr(exc)))


class TestReference(unittest.TestCase):

    def test_random_folds(self):
        if __package__:
            from . import reference
        else:
            import reference

        rng = np.random.default_rng(408)
        random_docs = [rng.integers(4, size=n).tolist() for n in (9, 14, 21, 25)]
        block = rng.permutation(20).tolist()
        cases = [
            (1, [[0] * 17, [0] * 10]),
            (3, [[0, 1] * 7]),
            (8, [[], [6], [0] * 15, *random_docs, random_docs[0]]),
            (24, [block * 2, block + [21], block[:12]]),
            (24, [[0] + block, [1] + block]),
        ]
        center = reference.prior(Path(any_gram.__file__).with_name('_core.cpp'))
        for case, (vocab, docs) in enumerate(cases):
            with AnyGram(1).fit(docs, vocab_size=vocab) as lm:
                gates = reference.public_gates(lm.base_params, lm.cache_params)
                expected = reference.calibrate(docs, vocab, center)
                with self.subTest(case=case, check='calibration'):
                    self.assertLess(np.max(np.abs(np.subtract(gates, expected))), 1e-11)
                for order in (1, 2, 4, 8, 18, 'inf'):
                    for cache in (False, True):
                        for loo in (-1, 1):
                            with self.subTest(case=case, order=order, cache=cache, loo=loo):
                                costs = reference.bits(docs, vocab, gates, order, cache, loo == 1)
                                actual = lm.bits(docs, order=order, cache=cache, loo=loo,
                                                 token_wise=True)
                                error = np.abs(np.concatenate(actual) - costs)
                                self.assertLess(error.max(), 1e-11)


class TestCoreAPI(unittest.TestCase):
    def test_version_and_model_properties(self):
        self.assertEqual(any_gram.__version__, '0.2.0')
        self.assertEqual(set(any_gram.__all__), {'AnyGram', 'MAX_VOCAB', '__version__'})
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

    def test_public_api_signatures(self):
        methods = {
            'bits': 'docs order loo cache token_wise',
            'train_bits': 'order loo cache',
            'bpb': 'docs byte_lens order loo cache',
            'train_bpb': 'byte_lens order loo cache',
            'ppl': 'docs order loo cache',
            'delta_bits': 'rules order cache exact',
            'delta_bpb': 'rules byte_lens order cache exact',
            'ntp': 'prefix order cache',
            'gen': 'prefix max_tokens order temperature eos_token seed cache',
            'save': 'path',
        }
        public = {name for name in vars(AnyGram) if not name.startswith('_')}
        self.assertEqual(public, set(methods) | {
            'fit', 'replace', 'load', 'free', 'n_threads', 'vocab_size', 'total_tokens', 'base_params', 'cache_params',
        })
        for name, arguments in methods.items():
            with self.subTest(method=name):
                params = inspect.signature(getattr(AnyGram, name)).parameters
                self.assertEqual(list(params), ['self', *arguments.split()])
                if 'cache' in params:
                    self.assertIs(params['cache'].default, False)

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

        def interrupt_after(fn):
            def interrupted(*args):
                fn(*args)
                raise KeyboardInterrupt
            return interrupted

        lib = m._lib
        m.fit([[0]])
        original = m._handle
        with tempfile.TemporaryDirectory() as td, mock.patch.object(lib, 'ag_free', wraps=lib.ag_free) as free:
            path = Path(td) / 'model.agm'
            m.save(path)
            with mock.patch.object(lib, 'ag_new', side_effect=ValueError):
                self.assertRaises(ValueError, m.fit, [[1]])
            with mock.patch.object(lib, 'ag_new', return_value=None):
                self.assertRaises(RuntimeError, m.fit, [[1]])
            free.assert_not_called()
            for name, create, arg in (('ag_new', m.fit, [[1]]), ('ag_load', AnyGram.load, path)):
                with mock.patch.object(lib, name, interrupt_after(getattr(lib, name))):
                    self.assertRaises(KeyboardInterrupt, create, arg)
                free.assert_called_once()
                released = free.call_args[0][0]
                self.assertTrue(released)
                self.assertNotEqual(released.value, original.value)
                free.reset_mock()
                self.assertIs(m._handle, original)
                self.assertEqual(m.train_bits(), 0.0)
            with mock.patch.object(lib, 'ag_replace', interrupt_after(lib.ag_replace)):
                self.assertRaises(KeyboardInterrupt, m.replace, [0], [1, 1])
            self.assertEqual((m.vocab_size, m.total_tokens), (2, 2))
            m.save(path)
            with AnyGram.load(path, verify=True) as restored:
                self.assertEqual((restored.vocab_size, restored.total_tokens), (2, 2))

        with mock.patch.object(lib, 'ag_free', interrupt_after(lib.ag_free)):
            m.fit([[0]])
            self.assertRaises(KeyboardInterrupt, m.fit, [[1]])
        self.assertEqual((m.vocab_size, m.total_tokens), (2, 1))
        self.assertRaises(KeyboardInterrupt, m.free)
        assert_all_raise_runtime(m)
        m.free()

    def test_model_rejects_copy(self):
        with AnyGram().fit([[0, 1, 0]]) as m:
            for clone in (copy.copy, copy.deepcopy):
                with self.assertRaisesRegex(TypeError, 'AnyGram'):
                    clone(m)
            self.assertEqual(m.replace([0], [1]), 2)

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
            self.assertAlmostEqual(m1.train_bits(order='inf', loo=1), 0.0, places=12)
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
            self.assertEqual(mr.replace([3], [11]), 0)
            self.assertEqual(mr.replace([5, 2], [11]), 0)
            self.assertEqual(mr.replace([6, 7], [7, 6]), 2)
            h3 = mr.replace([6], [6])
            self.assertEqual(h3, 2)
            self.assertEqual(mr.vocab_size, 8)
            self.assertEqual(mr.total_tokens, 11)
            b = mr.train_bits(order='inf', loo=1)
            self.assertTrue(math.isfinite(b) and b > 0.0)
            with AnyGram().fit([[7, 6, 5, 7, 6, 5], docs[1]], 8) as ref:
                self.assertAlmostEqual(b, ref.train_bits(), places=10)

    def test_matrix_inputs_and_alignment(self):
        x = np.arange(24, dtype=np.int32).reshape(6, 4)
        unaligned = np.ndarray(x.shape, dtype=np.uint32, buffer=bytearray(x.nbytes + 1), offset=1)
        unaligned[:] = x
        for docs in (x, x.view(np.uint32), x.T, x[:, ::-1], x.astype('>i4'), unaligned, x[:, :0]):
            flat, lens = _pack(docs)
            self.assertTrue(flat.flags.aligned and flat.flags.c_contiguous)
            np.testing.assert_array_equal(flat, docs.ravel())
            np.testing.assert_array_equal(lens, np.full(len(docs), docs.shape[1]))
            if docs.size and docs.flags.c_contiguous and docs.dtype.isnative:
                self.assertEqual(np.shares_memory(flat, docs), docs.flags.aligned)
            with AnyGram().fit(docs, 24) as model:
                self.assertEqual(model.bits(docs.tolist()), model.bits(docs))
        with self.assertRaises(ValueError):
            _pack(np.array([[0, -1]], dtype=np.int32))

    def test_validation_before_consuming_inputs(self):
        with AnyGram().fit([[0, 1, 2]]) as model:
            rows = iter([[0, 1]])
            for fn in (model.bits, model.ppl, lambda docs, **kw: model.bpb(docs, 2, **kw)):
                for opts in (dict(loo=False), dict(cache=1), dict(order=iter([2, 0]))):
                    with self.assertRaises(ValueError):
                        fn(rows, **opts)
            self.assertEqual(next(rows), [0, 1])
            rules = iter([([0], [1])])
            with self.assertRaises(ValueError):
                model.delta_bpb(rules, 3, exact=0)
            self.assertEqual(next(rules), ([0], [1]))
            for key, value in (('order', np.timedelta64(1, 'ns')), ('seed', np.timedelta64(1, 'ns')),
                               ('temperature', np.complex64(1 + 2j))):
                with self.assertRaises(ValueError):
                    model.gen(**{key: value})
            for ids in ([1, False], [np.bool_(False), 1], [np.uint64(1), 0.0],
                        [np.uint64(1), -1], [np.uint64(2**63), 0]):
                with self.assertRaises(ValueError):
                    model.bits([ids])
                with self.assertRaises(ValueError):
                    model.delta_bits([([0], ids)])
            for ids in ([np.uint64(1), 0], (np.int64(1), np.uint64(0))):
                self.assertEqual(model.bits([ids]), model.bits([[1, 0]]))
                np.testing.assert_array_equal(model.ntp(ids), model.ntp([1, 0]))
                np.testing.assert_array_equal(model.delta_bits([([2], ids)]), model.delta_bits([([2], [1, 0])]))
                with AnyGram().fit([ids]) as mixed:
                    self.assertEqual(mixed.replace(ids, [2]), 1)

    def test_pack_snapshots_reused_arrays(self):
        def docs(dtype):
            buf = np.empty(2, dtype=dtype)
            for i in range(3):
                buf[:] = i, i + 1
                yield buf

        for dtype in (np.int32, np.uint32):
            flat, lens = _pack(docs(dtype))
            self.assertEqual(flat.tolist(), [0, 1, 1, 2, 2, 3])
            self.assertEqual(lens.tolist(), [2, 2, 2])
            with AnyGram().fit(docs(dtype)) as m:
                self.assertEqual(m.replace([0, 1], [2]), 1)

    def test_iterators_can_resize_reused_buffers(self):
        def growing():
            buf = array('I', [0])
            yield buf
            buf.append(1)
            yield buf

        flat, lens = _pack(growing())
        self.assertEqual(flat.tolist(), [0, 0, 1])
        self.assertEqual(lens.tolist(), [1, 2])
        with AnyGram().fit((flat, lens)) as m:
            rules = (([1], rhs) for rhs in growing())
            expected = m.delta_bits([([1], [0]), ([1], [0, 1])])
            np.testing.assert_array_equal(m.delta_bits(rules), expected)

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
            for bad_loo in (True, False, np.bool_(True), 1.01, math.nan, math.inf, -math.inf, 'yes'):
                with self.assertRaises(ValueError):
                    m_i32.bits(docs[:2], loo=bad_loo)
            val_list = m_i32.bpb([[1, 2, 3], [1, 2]], [3, 2])
            val_gen = m_i32.bpb([[1, 2, 3], [1, 2]], (n for n in (3, 2)))
            self.assertAlmostEqual(val_list, val_gen, places=12)
            for bad_bl in (True, [True, False], [True, 2], np.array([True, True])):
                with self.assertRaises(ValueError):
                    m_i32.bpb([[1, 2, 3], [1, 2]], bad_bl)


class TestScoring(unittest.TestCase):
    def test_long_skewed_suffixes(self):
        rng = np.random.default_rng(4242)
        block = rng.integers(1, 16, size=270_000, dtype=np.uint32)
        block[rng.random(block.size) < 0.85] = 0
        docs = [np.append(block, np.uint32(i)) for i in (1, 2)]
        docs.extend([[i] + [0] * 5000 for i in (3, 4)])
        probes = [d[-1024:] for d in docs] + [block[:512]]
        with AnyGram(1).fit(docs, 16) as serial, AnyGram(6).fit(docs, 16) as parallel:
            for order in (1, 6, 'inf'):
                a = np.concatenate(serial.bits(probes, order=order, token_wise=True))
                b = np.concatenate(parallel.bits(probes, order=order, token_wise=True))
                self.assertTrue(np.isfinite(a).all())
                np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)

    def test_numeric_loo_contract(self):
        docs = [[0, 1, 2], [1, 0, 2], [2, 0]]
        rules = [([0, 1], [3]), ([2], [0, 1])]
        with AnyGram().fit(docs) as model:
            methods = [
                (model.bits, (docs,), -1), (model.bpb, (docs, 8), -1), (model.ppl, (docs,), -1),
                (model.train_bits, (), 1), (model.train_bpb, (8,), 1),
            ]
            for fn, args, default in methods:
                with self.subTest(method=fn.__name__):
                    param = inspect.signature(fn).parameters['loo']
                    self.assertNotIsInstance(param.default, bool)
                    self.assertEqual(param.default, default)
                    np.testing.assert_array_equal(fn(*args), fn(*args, loo=default))
                    for bad in (True, False, np.bool_(True), '1', None, 1.01, math.inf, -math.inf, math.nan):
                        with self.assertRaises(ValueError):
                            fn(*args, loo=bad)
                    for t in (0, np.float32(0.5), np.int64(1), -0.5):
                        np.testing.assert_allclose(fn(*args, loo=t), fn(*args, loo=1 if t >= 0 else -1))
            for fn, args in ((model.delta_bits, (rules,)), (model.delta_bpb, (rules, 8))):
                with self.assertRaises(TypeError):
                    fn(*args, loo=-1)
                for cache in (False, True):
                    for exact in (False, True):
                        np.testing.assert_allclose(fn(*args, 2, cache, exact),
                                                   fn(*args, order=2, cache=cache, exact=exact))

    def test_overlap_coverage_and_ties(self):
        docs = [[0, 1, 2, 3, 4], [], [5, 6, 7], [3, 4], [3, 4]]
        cases = [
            ([3, 4], 1, 3), ([3], 0, None), ([8], 0, None), ([1], 1, 0),
            ([1, 2, 3], 1, 0), ([0, 1, 2, 8], 0.75, 0),
            ([0, 1, 2, 8], np.nextafter(0.75, 1), None),
            ([5, 6, 0, 1], 0.5, 0), ([5, 6, 0, 1], 0.51, None),
            ([0, 8, 5, 6], 0.5, 2), ([1, 8, 2, 8], 0.5, 0),
            ([0, 1, 2, 3, 8], 1, None), ([0, 1, 2, 3, 8], -0.1, None),
        ]
        with AnyGram(2).fit(docs, 9) as lm:
            for q, t, owner in cases:
                with self.subTest(query=q, threshold=t):
                    counts = Counter(w for i, row in enumerate(docs) if i != owner for w in row)
                    z = sum(counts.values()) + 9e-4
                    expected = [-math.log2((counts[w] + 1e-4) / z) for w in q]
                    opts = dict(order=1, loo=t)
                    np.testing.assert_allclose(lm.bits([q], token_wise=True, **opts)[0], expected)
                    self.assertAlmostEqual(lm.bits([q], **opts), sum(expected))
                    self.assertAlmostEqual(lm.bpb([q], len(q), **opts), sum(expected) / len(q))
                    self.assertAlmostEqual(lm.ppl([q], **opts), 2 ** (sum(expected) / len(q)), places=8)

    def test_excerpt_excludes_source_at_all_orders(self):
        queries = [[1, 2, 1], [1, 2, 1, 9], [9, 1, 2, 1], [1], [9], []]
        train = [[0, 1, 2, 1, 3], [0, 4, 2, 5], [7, 6, 0]]
        for wide in ('0', '1'):
            with mock.patch.dict(os.environ, ANY_GRAM_FORCE_64=wide), tempfile.TemporaryDirectory() as td:
                full = Path(td) / 'full.agm'
                with AnyGram().fit(train, 10) as lm:
                    lm.save(full)
                with AnyGram.load(full, 2, verify=True) as lm, _fixed_gates(lm, train[1:]) as other:
                    for order in (1, 2, 3, 'inf'):
                        for cache in (False, True):
                            opts = dict(order=order, cache=cache, token_wise=True)
                            base = lm.bits(queries, **opts)
                            removed = other.bits(queries, **opts)
                            for t in (0, 0.75, 1):
                                rows = lm.bits(queries, loo=t, **opts)
                                for i, row in enumerate(rows):
                                    exclude = i == 0 or (i in (1, 2) and t <= 0.75)
                                    np.testing.assert_allclose(row, (removed if exclude else base)[i],
                                                               rtol=0, atol=1e-12)

    def test_high_branching_and_shared_source_excerpts(self):
        doc = [w for k in range(1, 81) for w in (0, k)]
        train = [doc, [0, 4, 0, 4, 0], [], [1, 0, 2, 0, 1]]
        queries = [doc[i:i + 19] for i in range(6, 24)]
        with AnyGram().fit(train) as model, _fixed_gates(model, train[1:]) as fold:
            for order in (1, 2, 3, 'inf'):
                for cache in (False, True):
                    opts = dict(order=order, cache=cache, token_wise=True)
                    got = model.bits(queries, loo=1, **opts)
                    expected = fold.bits(queries, **opts)
                    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)

    def test_bits_train_bits_bpb_ppl_and_multi_order(self):
        docs = _sample_docs(seed=11, n_docs=30, vocab=48)
        docs.extend([np.empty(0, np.uint32), np.array([3], np.uint32), np.full(120, 5, np.uint32)])
        byte_lens = [max(1, len(d) * 3) for d in docs]
        tot_bytes = float(sum(byte_lens))
        with AnyGram(n_threads=4).fit(docs, vocab_size=48) as m:
            self.assertEqual(m.base_params.shape, (7, 4, 3))
            self.assertTrue(np.all(np.isfinite(m.base_params)))
            lib = _binding.library()
            self.assertEqual(m.cache_params.shape, (int(lib.ag_num_cache_params()),))
            self.assertTrue(np.all(np.isfinite(m.cache_params)))

            for cache in (False, True):
                for order in (1, 2, 5, 'inf'):
                    for loo in (-1, 1):
                        tot = m.bits(docs, order=order, loo=loo, cache=cache)
                        per = m.bits(
                            docs, order=order, loo=loo,
                            cache=cache, token_wise=True,
                        )
                        self.assertIsInstance(tot, float)
                        self.assertEqual(len(per), len(docs))
                        self.assertLess(abs(sum(float(a.sum()) for a in per) - tot), 1e-9)
                        self.assertTrue(np.isfinite(tot) and tot >= 0.0)

            orders = [1, 2, 4, 'inf', 2]
            arr_b = m.bits(docs, order=orders, loo=-1, cache=True)
            self.assertIsInstance(arr_b, np.ndarray)
            self.assertEqual(arr_b.dtype, np.float64)
            self.assertEqual(arr_b.shape, (len(orders),))
            for idx, k in enumerate(orders):
                ref = m.bits(docs, order=k, loo=-1, cache=True)
                self.assertAlmostEqual(float(arr_b[idx]), ref, places=11)

            short = [[], [1], [2, 3], [3, 4, 5, 6, 7]]
            for loo in (-1, 1):
                opts = dict(loo=loo, cache=True)
                boundary = [5, 6, 64, 'inf', 6]
                expected = [m.bits(short, order=k, **opts) for k in boundary]
                with mock.patch.object(m._lib, 'ag_bits', wraps=m._lib.ag_bits) as score:
                    np.testing.assert_array_equal(m.bits(short, order=iter(boundary), **opts), expected)
                    self.assertEqual(score.call_count, 2)
                longest = max(map(len, docs))
                high = [longest, longest + 1, longest + 2, 'inf']
                np.testing.assert_allclose(
                    m.train_bits(order=high, **opts), [m.bits(docs, order=k, **opts) for k in high],
                    rtol=1e-13, atol=1e-9,
                )

            arr_tr = m.train_bits(order=orders, loo=1, cache=True)
            self.assertEqual(arr_tr.shape, (len(orders),))
            for idx, k in enumerate(orders):
                ref = m.bits(docs, order=k, loo=1, cache=True)
                self.assertAlmostEqual(float(arr_tr[idx]), ref, places=9)

            arr_bpb = m.bpb(docs, byte_lens, order=orders, loo=-1, cache=True)
            np.testing.assert_allclose(arr_bpb, arr_b / tot_bytes, rtol=0.0, atol=1e-12)
            arr_tr_bpb = m.train_bpb(byte_lens, order=orders, loo=1, cache=True)
            np.testing.assert_allclose(arr_tr_bpb, arr_tr / tot_bytes, rtol=0.0, atol=1e-12)

            p_val = m.ppl(docs, order='inf', loo=-1, cache=True)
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
                expected = m.bits(docs, cache=True, loo=1)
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
                    for loo in (-1, 1):
                        costs = m.bits(docs, order=order, loo=loo, token_wise=True)
                        for y, bits in zip(ends, costs):
                            row = counts.copy()
                            row[y] -= int(loo >= 0)
                            seen = row > 0
                            n = int(seen.sum())
                            p = (1 - 1e-4) * int(seen[y]) / (n + 2) + 1e-4 / V
                            if order == 3:
                                d = params[0, int(n > 4), 0]
                                p = (1 - d) * int(seen[y]) / n + d * p
                            z = total - int(loo >= 0)
                            rbin = int(z > 4) + int(z > 32) + int(z > 256)
                            discounts = np.r_[0.0, params[order - 2, rbin]]
                            removed = discounts[np.minimum(row, 3)]
                            p = (row[y] - removed[y] + removed.sum() * p) / z
                            self.assertAlmostEqual(float(bits[-1]), -np.log2(p), places=10)

    def test_prefix_cache_wide_branch_split(self):
        docs = [[0, 1, 2, 3, 2], [3, 1, 4]]
        prefix = [w for i in range(4, 44) for w in (1, 2, i)]
        prefix += [3, 2, 9, 1, 2, 6, 3, 2]
        with AnyGram(1).fit(docs, vocab_size=44) as m:
            for order in (2, 3, 'inf'):
                p = m.ntp(prefix, order=order, cache=True)
                batch = [prefix + [i] for i in range(44)]
                bits = m.bits(batch, order=order, cache=True, token_wise=True)
                np.testing.assert_allclose(p, np.exp2([-v[-1] for v in bits]), rtol=1e-12)
                self.assertAlmostEqual(p.sum(), 1.0, places=12)

        stem = [0, 1, 2, 3, 4]
        docs = [[45 + i] + stem + [w] for w in range(5, 45) for i in range(1 + w % 3)]
        with AnyGram(1).fit(docs, vocab_size=48) as m:
            for cache in (False, True):
                for order in (2, 4, 'inf', 6, 2):
                    p = m.ntp(stem, order=order, cache=cache)
                    bits = m.bits([stem + [w] for w in range(48)], order=order, cache=cache, token_wise=True)
                    np.testing.assert_allclose(p, np.exp2([-v[-1] for v in bits]), rtol=1e-12)

    def test_prefix_cache_deep_suffix_disambiguation(self):
        with AnyGram(1).fit([[0, 1]], vocab_size=272) as lm:
            keep = lm.cache_params[29 + 4 * 56]
            for n in (64, 95, 128, 256):
                h = list(range(10, n + 10))
                prefix = [2] + h + [4, 3] + h + [5, 2] + h
                # Both 4 and 5 follow h; only 4 follows [2] + h.
                short = lm.ntp(prefix, order=n + 1, cache=True)
                expected = keep * short
                expected[4] += 1 - keep
                self.assertGreater(expected[4], short[4])
                for order in (n + 2, 'inf'):
                    p = lm.ntp(prefix, order=order, cache=True)
                    np.testing.assert_allclose(p, expected, rtol=1e-12)
                    docs = [prefix + [w] for w in (4, 5, 6)]
                    bits = lm.bits(docs, order=order, cache=True, token_wise=True)
                    np.testing.assert_allclose(np.exp2([-v[-1] for v in bits]), p[4:7], rtol=1e-12)
                seq = list(prefix)
                for _ in range(3):
                    seq.append(int(lm.ntp(seq, cache=True).argmax()))
                self.assertEqual(list(lm.gen(prefix, max_tokens=3, temperature=0, cache=True)), seq[-3:])

    def test_probability_distribution_normalization(self):
        V = 24
        docs = _sample_docs(seed=23, n_docs=25, vocab=V, min_len=15, max_len=45)
        probe_prefix = list(docs[0][:12])
        with AnyGram(n_threads=2).fit(docs, vocab_size=V) as m:
            for cache in (False, True):
                for order in (1, 2, 4, 'inf'):
                    batch = [np.asarray(probe_prefix + [w], dtype=np.uint32) for w in range(V)]
                    per = m.bits(
                        batch, order=order, loo=-1,
                        cache=cache, token_wise=True,
                    )
                    last_probs = np.array(
                        [2.0 ** (-float(a[-1])) for a in per], dtype=np.float64,
                    )
                    self.assertLess(abs(float(last_probs.sum()) - 1.0), 1e-12)

    def test_document_order_invariance(self):
        V = 40
        docs = _sample_docs(seed=31, n_docs=60, vocab=V, min_len=25, max_len=70)
        ev = _sample_docs(seed=99, n_docs=10, vocab=V, min_len=20, max_len=50)
        with AnyGram(n_threads=4).fit(docs, vocab_size=V) as m0:
            d0 = m0.base_params
            c0 = m0.cache_params
            ref = {
                cache: m0.bits(ev, order='inf', loo=-1, cache=cache)
                for cache in (False, True)
            }

        for seed in (101, 202, 303):
            shuf = _shuffle_docs(docs, seed)
            with AnyGram(n_threads=4).fit(shuf, vocab_size=V) as m1:
                self.assertLess(float(np.max(np.abs(m1.base_params - d0))), 1e-13)
                self.assertLess(float(np.max(np.abs(m1.cache_params - c0))), 1e-12)
                for cache in (False, True):
                    b1 = m1.bits(ev, order='inf', loo=-1, cache=cache)
                    self.assertLess(abs(b1 - ref[cache]), 1e-10)


class TestPerturbation(unittest.TestCase):
    def test_bigram_delta_matches_fixed_gate_rebuild(self):
        docs = [[0, 1, 0, 1], [], [0, 1, 3], [2, 1], [0, 3], [1, 2, 2, 2]]
        rules = [([0, 1], [2]), ([2], [0, 1]), ([2, 2], [1, 3, 0]), ([0], [3])]
        all_pairs = [w for x in range(16) for y in range(16) for w in (x, y)]
        for corpus, vocab, threads in [(docs, 4, 2), ([all_pairs] + docs, 16, 1)]:
            with AnyGram(threads).fit(corpus, vocab) as lm:
                for cache in (False, True):
                    opts = dict(order=2, cache=cache)
                    before = lm.train_bits(**opts)
                    deltas = lm.delta_bits(rules, **opts)
                    for (old, new), delta in zip(rules, deltas):
                        edited = [list(bytes(doc).replace(bytes(old), bytes(new))) for doc in corpus]
                        with self.subTest(vocab=vocab, old=old, new=new, **opts), _fixed_gates(lm, edited) as rebuilt:
                            self.assertAlmostEqual(delta, rebuilt.train_bits(**opts) - before, delta=1e-10)

    def test_finite_single_vocab_growth_fixed_gates(self):
        docs = [[0, 1, 2] * 3, [0, 1, 2, 0, 1, 3], [0, 1, 2], [2, 1]]
        rule = ([0, 1], [7])
        padded = [rule, ([0], [0]), ([3, 3], [8]), rule]
        edited = [[7, 2] * 3, [7, 2, 7, 3], [7, 2], [2, 1]]
        with AnyGram().fit(docs) as m, _fixed_gates(m, edited, vocab_size=8) as fixed:
            np.testing.assert_array_equal(fixed.base_params, m.base_params)
            np.testing.assert_array_equal(fixed.cache_params, m.cache_params)
            for order in (2, 6):
                for cache in (False, True):
                    opts = dict(order=order, cache=cache)
                    with self.subTest(**opts):
                        expected = fixed.train_bits(**opts) - m.train_bits(**opts)
                        single = m.delta_bits([rule], exact=False, **opts)[0]
                        batch = m.delta_bits(padded, **opts)
                        np.testing.assert_array_equal(batch, [single, 0, 0, single])
                        self.assertAlmostEqual(single, expected, delta=1e-10)

    def test_finite_batch_implicit_suffixes(self):
        # The second hit shares a long history. Trimming its top row must retain
        # the shorter continuation layers compressed into the same state.
        words = range(8, 72)
        docs = [[0, 1, 2, 3, 4, w] * 2 for w in words] * 3
        rules = [([w], [5, 6]) for w in words]
        edited = [[0, 1, 2, 3, 4, 5, 6] * 2 if d[-1] == words[0] else d for d in docs]
        for wide in ('0', '1'):
            with self.subTest(wide=wide), mock.patch.dict(os.environ, ANY_GRAM_FORCE_64=wide), \
                    AnyGram(1).fit(docs) as m, _fixed_gates(m, edited) as fixed:
                expected = fixed.train_bits(order=6) - m.train_bits(order=6)
                np.testing.assert_allclose(m.delta_bits(rules, order=6), expected, rtol=0, atol=1e-6)

        # A 23-token unary history overflows the 16-entry left path.
        docs = [([0] * 40 + [w]) * 2 for w in words] * 3
        with AnyGram(1).fit(docs) as m:
            fixed = m.delta_bits(rules[:1], order=24)[0]
            np.testing.assert_allclose(m.delta_bits(rules, order=24), fixed, rtol=0, atol=1e-6)

    def test_finite_implicit_top_and_long_rule_fallback(self):
        # The five-token top row inside the state for h gains a 2 in the first document's LOO fold.
        h = list(range(10, 16))
        docs = [[4] + h + [2], [5] + h + [0], [6] + h + [1]]
        split, other = ([0], [2, 3]), ([1], [3, 2])
        long_rule = ([1], [2, 3] * 128 + [16])
        edited = [docs[0], [5] + h + split[1], docs[2]]
        grown = docs[:2] + [[6] + h + long_rule[1]]
        # Empty documents put two distinct rules over the shared-scan threshold without adding tokens.
        with AnyGram(1).fit(docs + [[]] * 8192, 16) as m, _fixed_gates(m, edited) as fixed, \
                _fixed_gates(m, grown, vocab_size=17) as expanded:
            for cache in (False, True):
                opts = dict(order=6, cache=cache)
                with self.subTest(**opts):
                    before = m.train_bits(**opts)
                    expected = fixed.train_bits(**opts) - before
                    a, b = m.delta_bits([split, other], **opts)
                    self.assertLess(expected, 0.0)
                    self.assertLess(a, 0.0)
                    self.assertAlmostEqual(a, expected, delta=1.0)
                    # A full recount of the entire batch would erase this approximation gap.
                    self.assertNotAlmostEqual(a, expected, places=6)
                    mixed = m.delta_bits([long_rule, split, other, split, long_rule], **opts)
                    np.testing.assert_array_equal(mixed[[1, 2, 3]], [a, b, a])
                    np.testing.assert_allclose(mixed[[0, 4]], expanded.train_bits(**opts) - before, rtol=0, atol=1e-10)

    def test_finite_batch_top_after_expansion(self):
        # All 64 markers are interchangeable. Both rule forms grow five documents
        # from six to nine tokens; only the edited corpus reaches the order-nine raw row.
        words = range(8, 72)
        docs = [[]] + [[w, 0, 1, 0, 1, y] for w in words for y in (0, 0, 0, 1, 2)]
        pieces = [3, 4, 5, 6]
        rules = [([w], pieces) for w in words] + [([w, 0], pieces + [0]) for w in words]
        edited = [pieces + d[1:] if d and d[0] == words[0] else d for d in docs]
        with AnyGram(2).fit(docs) as m, _fixed_gates(m, edited) as fixed, AnyGram().fit(edited) as refit:
            for cache in (False, True):
                for order in (2, 3, 6, 9, 2**31 - 1):
                    opts = dict(cache=cache)
                    with self.subTest(order=order, **opts):
                        ref_order = 'inf' if order > 9 else order
                        before = m.train_bits(order=ref_order, **opts)
                        expected = fixed.train_bits(order=ref_order, **opts) - before
                        actual = m.delta_bits(rules, order=order, **opts)
                        np.testing.assert_allclose(actual, expected, rtol=0, atol=0.05)
                        if order == 9:
                            exact = m.delta_bits(rules, order=order, exact=True, **opts)
                            change = refit.train_bits(order=order, **opts) - before
                            np.testing.assert_allclose(exact, change, rtol=0, atol=1e-9)

    def test_finite_batch_nonoverlapping_empty_fold(self):
        # With only one nonempty document the LOO base is uniform. Five copies
        # yield two disjoint pairs; a new ID changes the cost of every token.
        words = range(64)
        doc = [w for w in words for _ in range(5)]
        rules = [([w, w], [64]) for w in words] + [([w], [w, 64]) for w in words]
        rules += [([w, w], [255]) for w in words]
        rules += [rules[0], ([64], [255]), ([0], [0])]
        expected = np.repeat([-2 * 7, 5 * 7, (len(doc) - 2) * 8 - len(doc) * 7], len(words))
        with AnyGram(1).fit([[], doc], 128) as m:
            for order in (2, 6, 12, 2**31 - 1, 'inf'):
                with self.subTest(order=order):
                    actual = m.delta_bits(rules, order=order)
                    np.testing.assert_allclose(actual[:-3], expected, rtol=0, atol=1e-10)
                    np.testing.assert_array_equal(actual[-3:], [actual[0], 0.0, 0.0])

    def test_order1_closed_form_analytical_exactness(self):
        # With 1/10000 added per type, counts 0, 1, 2 have weights 1, 10001, 20001.
        expected = -math.log2(20001 * 20003 / 9)
        with AnyGram(2).fit([[0, 2], [0, 1]], vocab_size=3) as m:
            np.testing.assert_allclose(m.ntp([], order=1), np.array([20001, 10001, 10001]) / 40003,
                                       rtol=1e-15, atol=0)
            for exact in (False, True):
                d = m.delta_bits([([2], [0, 1])], order=1, exact=exact)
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
            opts = dict(order=1)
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

        n = 1 << 13
        expansion = np.ones((1 << 32) // n, dtype=np.uint32)
        with AnyGram(2).fit([np.zeros(n, dtype=np.uint32)], 2) as m:
            # Counting overlapping matches would overflow, but disjoint matches fit.
            valid = m.delta_bits([([0, 0], np.ones(expansion.size + n, dtype=np.uint32))], order=1)
            self.assertTrue(np.isfinite(valid[0]))
            for order, exact in [(1, False), (1, True), (2, False)]:
                with self.assertRaisesRegex(ValueError, 'rewritten document length'):
                    m.delta_bits([([0], expansion)], order=order, exact=exact)
            with self.assertRaisesRegex(ValueError, 'rewritten document length'):
                m.replace([0], expansion)
            self.assertEqual(m.replace([0], [1]), n)
            with self.assertRaisesRegex(ValueError, 'rewritten document length'):
                m.replace([1], expansion)
            self.assertEqual(m.replace([1], [1]), n)

    def test_unigram_loo_across_batches(self):
        def loo_bits(docs, vocab):
            words = [w for doc in docs for w in doc]
            return math.fsum(math.log2(len(words) - len(doc) + vocab * 1e-4)
                             - math.log2(words.count(w) - doc.count(w) + 1e-4)
                             for doc in docs for w in doc)

        docs = [[], [0] * 5, [0, 0, 1], [1, 0], [0] * 5]
        before = loo_bits(docs, 2)
        rules, ref = [], []
        for k in range(2, 2 + 1025):
            rules.append(([0, 0], [k]))
            after = [[], [k, k, 0], [k, 1], [1, 0], [k, k, 0]]
            ref.append(loo_bits(after, k + 1) - before)
        rules.extend([([1], [0, 1]), rules[0]])
        split = [[], [0] * 5, [0, 0, 0, 1], [0, 1, 0], [0] * 5]
        ref.extend([loo_bits(split, 2) - before, ref[0]])
        with AnyGram(3).fit(docs, 2) as m:
            for exact in (False, True):
                actual = m.delta_bits(rules, order=1, exact=exact)
                np.testing.assert_allclose(actual, ref, rtol=0, atol=1e-11)

    def test_delta_bits_sign_and_refit_agreement(self):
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
            with AnyGram(1).fit(docs, V) as m_copy, AnyGram(4).fit(docs, V) as m4:
                m_copy.replace(*r_check[0])
                for cache in (False, True):
                    opts = dict(order='inf', cache=cache)
                    change = m_copy.train_bits(**opts) - m.train_bits(**opts)
                    d_ex = m.delta_bits(r_check, exact=True, **opts)
                    self.assertAlmostEqual(float(d_ex[0]), change, delta=1e-8,
                                           msg=f'refit mismatch for cache={cache}')

                    d_fast = m.delta_bits(rules, **opts)
                    d_fast_explicit = m.delta_bits(rules, exact=False, **opts)
                    np.testing.assert_allclose(d_fast, d_fast_explicit, rtol=0.0, atol=1e-12)
                    d_bpb = m.delta_bpb(rules, byte_lens, **opts)
                    np.testing.assert_allclose(d_bpb, d_fast / tot_bytes, rtol=0.0, atol=1e-12 / tot_bytes)
                    d_mt = m4.delta_bits(rules, exact=False, **opts)
                    np.testing.assert_allclose(d_mt, d_fast, rtol=0.0, atol=1e-3)
                    self.assertTrue(np.all(np.isfinite(d_fast)))
                    d_fix = _fixed_deltas(m, rules, order=364, cache=cache)
                    self.assertGreater(float(np.corrcoef(d_fix, d_fast)[0, 1]), 0.95)
                    self.assertGreaterEqual(float(np.mean((d_fix < 0) == (d_fast < 0))), 0.85)
                    d_ex = m.delta_bits(rules, exact=True, **opts)
                    self.assertGreater(float(np.corrcoef(d_ex, d_fast)[0, 1]), 0.85)
                    self.assertGreaterEqual(float(np.mean((d_ex < 0) == (d_fast < 0))),
                                            0.75 if cache else 0.85)

            for ex in (False, True):
                opts = dict(order=1, exact=ex)
                base = m.delta_bits(rules[:4], cache=False, **opts)
                np.testing.assert_array_equal(base, m.delta_bits(rules[:4], **opts))
                cached = m.delta_bits(rules[:4], cache=True, **opts)
                singles = [m.delta_bits([r], cache=True, **opts)[0] for r in rules[:4]]
                self.assertLess(float(np.max(np.abs(cached - singles))), 1e-11)

            self.assertEqual(m.delta_bits([]).shape, (0,))
            self.assertEqual(m.delta_bpb([], byte_lens).shape, (0,))
            with self.assertRaises(ValueError):
                m.delta_bpb([], 0)
            with self.assertRaises(ValueError):
                m.delta_bits(rules[:2], cache='yes')
            with self.assertRaises(ValueError):
                m.delta_bits(rules[:2], exact=1)

            cp_before = m.cache_params
            hits = m.replace([20], [1, 2])
            self.assertGreater(hits, 0)
            cp_after = m.cache_params
            self.assertTrue(np.all(np.isfinite(cp_after)))
            self.assertFalse(np.allclose(cp_before, cp_after))
            for cache in (False, True):
                after = m.bits(docs[:4], cache=cache)
                self.assertTrue(math.isfinite(after) and after > 0.0)

    def test_perturb_single_batch_and_shuffle(self):
        V = 48
        docs = _sample_docs(seed=131, n_docs=36, vocab=V, min_len=20, max_len=65)
        docs.extend([
            np.empty(0, np.uint32),
            np.array([7], np.uint32),
            np.array([10, 10, 10, 1, 2, 10, 3, 10], np.uint32),
            np.array([11, 2, 3, 11, 2, 3, 11, 2, 3], np.uint32),
        ])
        rset = [
            ([10], [1, 2]),
            ([11], [2, 3]),
            ([12], [4, 4]),
            ([13], [1, 2, 3]),
            ([14], [1, 2, 3, 4]),
            ([7], [0, 1]),
            ([15], [15, 1]),
            ([16], [1, 16]),
        ]

        for cache in (False, True):
            for order in ('inf', 1):
                opts = dict(order=order, cache=cache, exact=False)
                with AnyGram(1).fit(docs, V) as m:
                    batch = m.delta_bits(rset, **opts)
                    singles = np.array([m.delta_bits([r], **opts)[0] for r in rset])
                    self.assertTrue(np.all(np.isfinite(batch)))
                    self.assertEqual(float(np.max(np.abs(batch - singles))), 0.0,
                                     msg=f'single vs batch {opts}')
                    if order == 1:
                        before = m.train_bits(order, cache=cache)
                for seed in (101, 202, 303):
                    with AnyGram(1).fit(_shuffle_docs(docs, seed), V) as ms:
                        d_sh = ms.delta_bits(rset, **opts)
                        if order == 1:
                            sh_before = ms.train_bits(order, cache=cache)
                            np.testing.assert_array_max_ulp(sh_before, before, maxulp=1)
                            np.testing.assert_array_max_ulp(sh_before + d_sh, before + batch, maxulp=1)
                        else:
                            self.assertLess(float(np.max(np.abs(d_sh - batch))), 1e-12,
                                            msg=f'shuffle {opts} seed={seed}')

        # A two-occurrence context with different followers competes for one cached hit.
        first, second = list(b'tnance| '), list(b't|e||et| anct||')
        split = [([ord('e')], list(b'at'))]
        reference = None
        for corpus in ([first, second], [second, first], [[], first, second], [[], second, [], first]):
            with AnyGram(1).fit(corpus, vocab_size=256) as m:
                delta = [m.delta_bits(split, cache=cache)[0] for cache in (False, True)]
                if reference is None:
                    reference = delta
                else:
                    np.testing.assert_allclose(delta, reference, rtol=0, atol=1e-12)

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

    def test_private_predecessor_thread_stability(self):
        rules = [([2, 3], [5])]
        a = [1, 0, 5, 3, 1, 0, 0] * 2 + [5, 3, 0, 1, 6, 1, 2]
        b = [0, 0, 1, 1, 0, 5, 1, 1, 5, 0, 3, 3, 5, 0, 5, 3, 5, 1, 3,
             0, 5, 5, 0, 5, 5, 3, 3, 5, 1, 3, 0, 5, 5, 3, 1, 6, 1, 2]
        for doc, hit, vocab in ((a, [4, 1, 2, 3], 32), (b, [1, 2, 3], 64)):
            docs = [doc, doc, hit, [3, 1, 2, 4], [7, 1, 1]]
            with self.subTest(vocab=vocab), tempfile.TemporaryDirectory() as td:
                path = Path(td) / 'model.agm'
                with AnyGram(1).fit(docs, vocab) as m:
                    m.save(path)
                    single = m.delta_bits(rules)[0]
                    fixed = m.delta_bits(rules, order=64)[0]
                with AnyGram.load(path, n_threads=2) as m:
                    multi = m.delta_bits(rules)[0]
                self.assertEqual(multi < 0, fixed < 0)
                self.assertAlmostEqual(multi, single, delta=1e-4)

    def test_general_sparse_boundary_rows(self):
        vocab = 128
        filler = np.random.default_rng(404).integers(10, vocab, size=5000, dtype=np.uint32)
        docs = [[0, 1, 0, 1, 4, 0, 1, 5], [0, 1, 4, 0, 1]]
        docs += [[6, 3, 2], [7, 3, 2], [8, 3, 5], [2, 1, 4], [9, 1, 5], [7, 1, 4],
                 [8, 1, 2], [9, 1, 2], [3, 4, 0], [5, 4, 0], [7, 4, 6]] * 3
        pad = [([j], [j + 1]) for j in range(10, 16)]
        with AnyGram(1).fit(docs + [filler] * 3, vocab) as m:
            for dst in ([2, 3], [2, 1], [0, 3], [0, 2, 1], [1]):
                rule = [([0, 1], dst)]
                for cache in (False, True):
                    opts = dict(cache=cache)
                    with self.subTest(dst=dst, **opts):
                        sparse = m.delta_bits(rule, **opts)[0]
                        dense = m.delta_bits(rule + pad, **opts)[0]
                        self.assertAlmostEqual(sparse, dense, delta=1e-5)

    def test_wide_cross_document_depth(self):
        filler = np.random.default_rng(77).integers(13, 64, size=65536, dtype=np.uint32)
        boundary = 1 << 32
        cases = [
            ([[1, 2, 3], [1, 2, 4, 5], [1, 2, 6]], [], ([3], [4, 7]), boundary + 2),
            ([[2]] * 3, [[3, 3], [7, 7]], ([3], [7, 7, 7, 2]), boundary + 1),
            ([[1, 2, 3], [1, 2, 4, 7, 8, 5], [1, 2, 4, 7, 6]], [], ([3], [4, 7, 8, 9]), boundary - 3),
            ([[2, 3, 4, 5]] * 2 + [[2, 3, 4, 6]], [], ([3, 4, 5], [3, 7]), boundary + 1),
        ]
        with mock.patch.dict(os.environ, ANY_GRAM_FORCE_64='1'), tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'wide.agm'
            for tails, extra, rule, depth in cases:
                docs = [doc for i, tail in enumerate(tails) for doc in ([10 + i], filler, tail)]
                with AnyGram(1).fit(docs + extra, 64) as m:
                    m.save(path)
                # The state ending at 2 already spans a separator. Extending its physical
                # length must not create or suppress any within-document layer.
                data = bytearray(path.read_bytes())
                sections = {tag: (n, off) for tag, _, n, off in _sections(data)}

                def table(tag):
                    return np.frombuffer(data, dtype='<u8', count=sections[tag][0], offset=sections[tag][1])

                node = int(table(7)[2])
                index, = np.flatnonzero(table(2) == (node << 3))
                table(3)[index] = depth
                with AnyGram.load(path) as original:
                    expected = original.delta_bits([rule])
                path.write_bytes(data)
                with self.subTest(rule=rule, depth=depth), AnyGram.load(path) as wide:
                    np.testing.assert_array_equal(wide.delta_bits([rule]), expected)

    def test_long_chain_adjoint_capture(self):
        def corpus(n):
            return [[0] * n + [1, 2], [3] + [0] * (n + 1) + [2, 0], [0] * n + [3]] + [[x, 0, 0] for x in range(5)]

        rule = [([4], [0, 2])]
        # Full per-layer replay, excluding the empirical costs for untouched starts.
        reference = np.array([0.43550094720853066, -15.309322765215676])
        docs = corpus(151)
        for doc in docs:
            if doc[0] == 4:
                continue
            fold = [d for d in docs if d is not doc]
            reference += math.log2(1 + 1 / (sum(map(len, fold)) + 6e-4))
            if doc[0] in (0, 2):
                count = sum(d.count(doc[0]) for d in fold)
                reference -= math.log2(1 + 1 / (count + 1e-4))
        with AnyGram(1).fit(docs, 6) as m:
            actual = [m.delta_bits(rule, cache=cache)[0] for cache in (False, True)]
            np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-6)

        # Only the dense scan emits every frame. Both must replay all layers for the same rule.
        filler = np.random.default_rng(404).integers(10, 128, size=5000, dtype=np.uint32)
        pad = [([j], [j + 1]) for j in range(10, 16)]
        for wide in ('0', '1'):
            for n in (96, 301):
                with mock.patch.dict(os.environ, ANY_GRAM_FORCE_64=wide), AnyGram(1).fit(corpus(n) + [filler] * 3, 128) as m:
                    for cache in (False, True):
                        with self.subTest(wide=wide, n=n, cache=cache):
                            sparse = m.delta_bits(rule, cache=cache)[0]
                            dense = m.delta_bits(rule + pad, cache=cache)[0]
                            self.assertAlmostEqual(sparse, dense, delta=1e-6)

    def test_rounded_unit_probability_keeps_row_credit(self):
        common = list(range(20, 1044))
        docs = [[10 + i] + common + ([1, 4] if i < 2 else [2, 5]) for i in range(5)]
        shorter = [d[:512] + [d[0]] + d[513:] for d in docs]
        rules = [([1], [2, 3])]
        with AnyGram(1).fit(docs, 2048) as m, _fixed_gates(m, shorter) as other:
            self.assertLess(m.bits(docs[-1:], loo=1, token_wise=True)[0][-1], 1e-15)
            self.assertGreater(other.bits(shorter[-1:], loo=1, token_wise=True)[0][-1], 1e-14)
            self.assertAlmostEqual(m.delta_bits(rules)[0], other.delta_bits(rules)[0], delta=1e-8)

    def test_split_overlapping_row_feedback(self):
        docs = [[0, 1, 2, i] for i in range(6, 17)]
        docs[0].insert(0, 19)
        docs += [[1, 2, 17], [2, 18], [4, 3, 5]] + [[4]] * 5
        rule = ([3], [0, 1, 2])
        with AnyGram(1).fit(docs, 48) as m:
            fixed = m.delta_bits([rule], order=8)[0]
            for threads in (1, 4):
                m.n_threads = threads
                for batch in ([rule], [rule, ([1], [3, 4])]):
                    self.assertAlmostEqual(m.delta_bits(batch)[0], fixed, delta=1e-9)

        # Both expansions have just SEP->0 and 0->0. A second source token
        # already supplies 0->0 at the boundary, so the net support change is zero.
        rules = [([2], [0] * k) for k in (2, 3)]
        for count in (1, 2):
            with AnyGram(1).fit([[2] * count] * 4, 4) as m:
                for cache in (False, True):
                    expected = _fixed_deltas(m, rules, 8, cache=cache)
                    np.testing.assert_allclose(m.delta_bits(rules, cache=cache), expected, rtol=0, atol=1e-3)

        split = ([2], [0, 0])
        other = [([4], [0, 2]), ([3, 0], [4])]
        filler = np.random.default_rng(11).integers(5, 127, (500, 200), dtype=np.uint32)
        for block, n, pad in (([0], 180, []), ([0, 5, 6], 60, []), ([0], 256, filler.tolist())):
            docs = [block * n + [1, 2], [3] + block * (n + 1) + [2, 0], block * n + [3]]
            if len(block) > 1:
                docs[1][77] = 4
            docs += [[x, 0, 0] for x in range(5)] + pad
            edited = [list(bytes(doc).replace(b'\x02', b'\x00\x00')) for doc in docs]
            with AnyGram(1).fit(docs, 127 if pad else max(6, max(block) + 1)) as m, _fixed_gates(m, edited) as rebuilt:
                for cache in (False, True):
                    with self.subTest(block=block, n=n, cache=cache):
                        fixed = rebuilt.train_bits(cache=cache) - m.train_bits(cache=cache)
                        batch = m.delta_bits([split, *other, split], cache=cache)
                        np.testing.assert_allclose(batch[[0, 3]], fixed, rtol=0, atol=1e-8)
                        np.testing.assert_allclose(batch[1:3], m.delta_bits(other, cache=cache), rtol=0, atol=1e-8)

        # Only the first split gives the tiny-probability follower a new predecessor in its fold.
        split = ([0], [2, 3])
        other = [([0], [3, 2]), ([4, 10], [4, 7])]
        for n, repeats in ((2048, 1), (4096, 2)):
            h = list(range(10, n + 10))
            docs = [([4] + h + [2]) * repeats, [5] + h + [0], [6] + h + [1]]
            edited = [docs[0], [5] + h + split[1], docs[2]]
            control = [docs[0], [5] + h + other[0][1], docs[2]]
            with AnyGram(1).fit(docs) as m, _fixed_gates(m, edited) as rebuilt, _fixed_gates(m, control) as ref:
                for cache in (False, True):
                    with self.subTest(n=n, repeats=repeats, cache=cache):
                        before = m.train_bits(cache=cache)
                        expected = rebuilt.train_bits(cache=cache) - before
                        single = m.delta_bits(other, cache=cache)
                        batch = m.delta_bits([split, *other, split], cache=cache)
                        np.testing.assert_allclose(batch[[0, 3]], expected, rtol=0, atol=1e-8)
                        np.testing.assert_allclose(batch[1:3], single, rtol=0, atol=1e-8)
                        self.assertGreater(abs(single[0] - (ref.train_bits(cache=cache) - before)), 1e-6)

        # Two source documents feed one zero birth, with alpha = 1 / (3 P) at the top.
        # These vocabulary sizes cross one log-tail bin; a full recount moves by only ~0.007 bits.
        for n, sizes in ((2048, (2080, 2090)), (4096, (4160, 4180))):
            h = list(range(10, n + 10))
            docs = [[x] + h + [y] for x, y in ((4, 2), (5, 0), (6, 1), (7, 0))]
            levels, estimates = [], []
            for v in sizes:
                with AnyGram(1).fit(docs, v) as m:
                    bits = m.bits(docs[:1], order=n + 1, loo=1, token_wise=True)[0][-1]
                    levels.append(round(32 * (bits - math.log2(3))))
                    fixed = m.delta_bits([split], order=n + 1)[0]
                    estimates.append([m.delta_bits([split, other[0]], order=k)[0] for k in (n + 1, 'inf')])
                    np.testing.assert_allclose(estimates[-1], fixed, rtol=0, atol=0.125)
            self.assertGreater(levels[0], 128 * 32)
            self.assertEqual(levels[1] - levels[0], 1)
            np.testing.assert_allclose(np.diff(estimates, axis=0), -1 / 32, rtol=0, atol=1e-6)

        docs = [[0, 3, 3, 2], [3, 1, 2, 3, 2, 2, 0, 1, 0, 2], [2, 2, 2, 2]]
        rule = [([2], [3] * 5)]
        with AnyGram(1).fit(docs) as a, AnyGram(1).fit(docs[::-1]) as b:
            opts = dict(cache=True)
            np.testing.assert_allclose(a.delta_bits(rule, **opts), b.delta_bits(rule, **opts), rtol=0, atol=1e-10)

        # The two copies of 0 (or 0,2) belong to different documents. Only the first
        # supplies the branch that could activate its own held-out edge or layer.
        rules = [([0], [4, 1]), ([1], [0, 0])]
        for docs in ([[1, 1, 0, 1], [1, 0]], [[1, 2, 3, 0, 2, 3], [0]],
                     [[1, 2, 3, 0, 2, 3], [1, 2, 1, 2, 0, 2, 0]]):
            # Keep both orders on the shared scan with the same effective depth.
            with AnyGram(1).fit(docs + [[]] * 8192, 5) as m:
                for cache in (False, True):
                    bounded = m.delta_bits(rules, order=64, cache=cache)[0]
                    self.assertAlmostEqual(m.delta_bits(rules, cache=cache)[0], bounded, delta=1e-10)

    def test_sparse_dense_frequent_row_parity(self):
        rng = np.random.default_rng(709)
        vocab = 4096
        n_docs, doc_len = 500, 1024
        lens = np.full(n_docs, doc_len, dtype=np.uint32)
        tokens = rng.integers(0, vocab, size=(n_docs, doc_len), dtype=np.uint32)
        tokens[:, ::2] = 0
        tokens[:, 1::7] = 1
        tokens[:, 3::13] = 2
        rules_sparse = [([w], [0, int(2 + (w % 12))]) for w in range(20, 32)]
        rules_pad = [([w], [1, 2]) for w in range(32, 200)]
        rules_dense = rules_sparse + rules_pad
        k = len(rules_sparse)
        self.assertLess(k * 24, vocab)
        self.assertGreaterEqual(len(rules_dense) * 24, vocab)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'sp_dn_parity.agm'
            with AnyGram(n_threads=4).fit((tokens.ravel(), lens), vocab) as model:
                model.save(path)
            with AnyGram.load(path, n_threads=1) as m1, AnyGram.load(path, n_threads=4) as m4:
                for cache in (False, True):
                    sp1 = m1.delta_bits(rules_sparse, order='inf', cache=cache)
                    dn1 = m1.delta_bits(rules_dense, order='inf', cache=cache)[:k]
                    sp4 = m4.delta_bits(rules_sparse, order='inf', cache=cache)
                    dn4 = m4.delta_bits(rules_dense, order='inf', cache=cache)[:k]
                    np.testing.assert_allclose(dn1, sp1, rtol=1e-6, atol=1e-4)
                    np.testing.assert_allclose(dn4, sp4, rtol=1e-6, atol=1e-4)
                    np.testing.assert_allclose(sp4, sp1, rtol=1e-6, atol=1e-4)
                    np.testing.assert_allclose(dn4, dn1, rtol=1e-6, atol=1e-4)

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
        with AnyGram(n_threads=1).fit(docs, vocab_size=V) as m:
            self_rules = [([w], [w, (w + 1) % 8]) for w in range(10, 20)]
            d_self_ex = m.delta_bits(self_rules, order='inf', exact=True)
            d_self_fa = m.delta_bits(self_rules, order='inf', exact=False)
            self.assertTrue(np.all(np.isfinite(d_self_fa)))
            self.assertGreater(float(np.corrcoef(d_self_ex, d_self_fa)[0, 1]), 0.90)

            dup_rules = [([w], [w % 6, w % 6]) for w in range(12, 24)]
            d_dup_ex = m.delta_bits(dup_rules, order='inf', exact=True)
            d_dup_fa = m.delta_bits(dup_rules, order='inf', exact=False)
            self.assertTrue(np.all(np.isfinite(d_dup_fa)))
            self.assertGreater(float(np.corrcoef(d_dup_ex, d_dup_fa)[0, 1]), 0.90)

            normal = [([w], [w % 5, (w + 1) % 5]) for w in range(10, 19)]
            normal += [self_rules[0], dup_rules[0], ([20], [i % 6 for i in range(256)])]
            long_rule = ([19], [i % 6 for i in range(256)] + [V])
            miss = ([47] * 257, [1])
            mixed = [long_rule, miss, normal[0], long_rule] + normal + [miss, long_rule]
            old, new = map(bytes, long_rule)
            edited = [list(doc.astype(np.uint8).tobytes().replace(old, new)) for doc in docs]
            with _fixed_gates(m, edited, V + 1) as fixed, AnyGram().fit(edited, V + 1) as refit:
                for order, cache in [('inf', False), ('inf', True), (3, False)]:
                    with self.subTest(order=order, cache=cache):
                        opts = dict(order=order, cache=cache)
                        before = m.train_bits(**opts)
                        ref = m.delta_bits(normal, **opts)
                        single = fixed.train_bits(**opts) - before
                        self.assertAlmostEqual(m.delta_bits([long_rule], **opts)[0], single, delta=1e-8)
                        exact = m.delta_bits([long_rule], exact=True, **opts)[0]
                        self.assertAlmostEqual(exact, refit.train_bits(**opts) - before, delta=1e-8)
                        expected = np.r_[single, 0., ref[0], single, ref, 0., single]
                        np.testing.assert_allclose(m.delta_bits(mixed, **opts), expected,
                                                   rtol=0, atol=1e-8, equal_nan=False)

            med_rhs = [i % 5 for i in range(64)]
            med_rules = [([w], [w % 5, (w + 1) % 5]) for w in range(10, 19)] + [([19], med_rhs)]
            d_med_fa = m.delta_bits(med_rules, order='inf', exact=False)
            self.assertTrue(np.all(np.isfinite(d_med_fa)))

    def test_order1_independent_cache_and_fixed_perturb(self):
        rng = np.random.default_rng(2027)
        V = 96
        docs = []
        for d in range(80):
            topic = rng.choice(V, size=10, replace=False)
            seq = np.where(
                rng.random(90) < 0.72,
                rng.choice(topic, size=90),
                rng.integers(0, V, size=90),
            ).astype(np.uint32)
            docs.append(seq)
        with AnyGram(n_threads=4).fit(docs, vocab_size=V) as m:
            cp = m.cache_params
            self.assertEqual(cp.shape, (int(_binding.library().ag_num_cache_params()),))
            self.assertTrue(np.all(np.isfinite(cp)))
            self.assertTrue(np.all((cp > 0.0) & (cp < 1.0)))
            ord1_pi0 = cp[-11:-5]
            ord1_phi0 = cp[-5:]
            inf_pi0 = cp[0:6]
            inf_phi0 = cp[24:29]
            self.assertFalse(np.allclose(ord1_pi0, inf_pi0))
            self.assertFalse(np.allclose(ord1_phi0, inf_phi0))

            # Exact ntp <-> bits parity at order=1, cache=True
            eval_doc = docs[0][:35]
            tw = m.bits([eval_doc], order=1, loo=-1, cache=True, token_wise=True)[0]
            ntp_bits = np.empty(len(eval_doc), dtype=np.float64)
            for i in range(len(eval_doc)):
                probs = m.ntp(eval_doc[:i], order=1, cache=True)
                self.assertAlmostEqual(float(probs.sum()), 1.0, places=12)
                self.assertTrue(np.all(probs >= 0.0))
                ntp_bits[i] = -math.log2(float(probs[int(eval_doc[i])]))
            self.assertLess(float(np.max(np.abs(tw - ntp_bits))), 1e-12)

            # order=1 cache=True improves over cache=False on bursty docs
            b_o1_nc = m.train_bits(order=1, loo=1, cache=False)
            b_o1_c = m.train_bits(order=1, loo=1, cache=True)
            self.assertLess(b_o1_c, b_o1_nc)

            # order >= 2 isolation: order=2 and order='inf' ntp/bits parity
            for ord_hi in (2, 'inf'):
                tw_hi = m.bits([eval_doc], order=ord_hi, loo=-1, cache=True, token_wise=True)[0]
                ntp_hi = np.array([
                    -math.log2(float(m.ntp(eval_doc[:i], order=ord_hi, cache=True)[int(eval_doc[i])]))
                    for i in range(len(eval_doc))
                ])
                self.assertLess(float(np.max(np.abs(tw_hi - ntp_hi))), 1e-12)

            rules = [([w], [w % 12, (w + 3) % 12]) for w in range(12, 32)]
            opts = dict(order=1, cache=True)
            fixed = m.delta_bits(rules, exact=False, **opts)
            refit = m.delta_bits(rules, exact=True, **opts)
            self.assertLess(float(np.max(np.abs(fixed - m.delta_bits(rules, **opts)))), 1e-11)
            self.assertGreater(float(np.corrcoef(fixed, refit)[0, 1]), 0.99)
            self.assertGreaterEqual(float(np.mean((fixed < 0) == (refit < 0))), 0.95)

        # With a uniform training fold and one prefix type, only the unigram gate varies.
        with AnyGram(1).fit([[0, 0]], 4) as m:
            gates = m.cache_params[-11:-5]
            expected = 0.0
            for z in range(2, 512):
                band = 1 + sum((z - 1) / 5 >= t for t in (0.25, 1, 4, 16))
                expected -= math.log2(gates[band] / 4 + (1 - gates[band]))
            rules = [([0], [0] * 256), ([0], [1] * 256)]
            np.testing.assert_allclose(m.delta_bits(rules, order=1, cache=True), expected, rtol=0, atol=1e-10)

    def test_general_vocab_growth_continuation_prior(self):
        cases = [
            ([[2], [0, 1]], 3, ([2], [3])),
            ([[2], [0, 1], [3, 1]], 4, ([2], [4])),
            ([list(range(13)), [13]], 14, ([1, 2], [14, 15])),
        ]
        for docs, vocab, rule in cases:
            with AnyGram(n_threads=1).fit(docs, vocab_size=vocab) as m:
                for cache in (False, True):
                    opts = dict(cache=cache)
                    fast = m.delta_bits([rule], **opts)[0]
                    exact = m.delta_bits([rule], exact=True, **opts)[0]
                    self.assertAlmostEqual(fast, exact, delta=5e-8)
        with AnyGram(n_threads=1).fit([[2], [0, 1]], vocab_size=3) as m:
            eps = 1e-4
            for cache in (False, True):
                far = m.delta_bits([([2], [119])], cache=cache)[0]
                first = sum(math.log2((n + 120 * eps) / (n + 3 * eps)) for n in (1, 2))
                self.assertAlmostEqual(far - first, math.log2(120 / 3), delta=1e-10)

    def test_general_vocab_growth_sparse_dense_prior(self):
        vocab = 128
        rng = np.random.default_rng(404)
        repeated = rng.integers(0, vocab - 3, size=6000, dtype=np.uint32)
        docs = [[vocab - 1], [vocab - 2, vocab - 3]] + [repeated] * 3
        rule = ([vocab - 1], [vocab])
        padded = [rule] + [([j], [j + 1]) for j in range(6)]
        with AnyGram(n_threads=2).fit(docs, vocab_size=vocab) as m:
            for cache in (False, True):
                opts = dict(cache=cache)
                sparse = m.delta_bits([rule], **opts)[0]
                dense = m.delta_bits(padded, **opts)[0]
                self.assertAlmostEqual(sparse, dense, delta=1e-10)
                self.assertAlmostEqual(sparse, math.log2((vocab + 1) / vocab), delta=2e-5)

    def test_nonoverlapping_window_coverage(self):
        src = [0, 3, 0]
        rules = [(src, [7, 1, 2, 10]), (src, [7, 2, 1, 10])]
        for wide in ('0', '1'):
            for cache, horizon in ((False, 6), (True, 8)):
                for repeats in (1, 5):
                    prefix = src + [3, 0] * repeats + list(range(11, 11 + horizon - 2))
                    gaps = []
                    # Only the skipped match would extend the window as far as [1, 2].
                    for tail in ([1, 2, 20, 21], [20, 21, 1, 2]):
                        docs = [prefix + tail + [22, 23], [8, 1, 2], [9, 1, 8], src]
                        with mock.patch.dict(os.environ, ANY_GRAM_FORCE_64=wide), AnyGram(1).fit(docs, 24) as m:
                            a, b = m.delta_bits(rules, cache=cache)
                            gaps.append(a - b)
                    self.assertAlmostEqual(gaps[0], gaps[1], delta=1e-10)

    def test_document_start_coverage(self):
        rename = ([0, 1], [2, 3])
        for wide in ('0', '1'):
            for hits, extra in ((2, []), (1, [[0]]), (2, [[0], [0]]), (2, [[1]]), (1, [])):
                docs = [[0, 1]] * hits + extra
                rules = [rename] if extra else [rename, ([0, 1], [2]), ([0, 1], [4])]
                with mock.patch.dict(os.environ, ANY_GRAM_FORCE_64=wide), AnyGram(1).fit(docs, 4) as m:
                    for cache in (False, True):
                        with self.subTest(wide=wide, docs=docs, cache=cache):
                            fast = m.delta_bits(rules, cache=cache)
                            fixed = _fixed_deltas(m, rules, order=8, cache=cache)
                            np.testing.assert_allclose(fast, fixed, rtol=0, atol=1e-10)
                            if not extra:
                                self.assertAlmostEqual(fast[0], 0.0, delta=1e-10)
                                self.assertLess(fast[1], 0.0)

            src = [1, 2, 1]
            rules = [(src, [1])]
            for docs in ([[0] + src], [[x] + src for x in range(6, 36)] + [[], [6]]):
                with mock.patch.dict(os.environ, ANY_GRAM_FORCE_64=wide), AnyGram(1).fit(docs) as m:
                    for cache in (False, True):
                        opts = dict(cache=cache)
                        self.assertAlmostEqual(m.delta_bits(rules, **opts)[0], m.delta_bits(rules, order=8, **opts)[0],
                                               delta=1e-10)

    def test_general_internal_support(self):
        for wide in ('0', '1'):
            with mock.patch.dict(os.environ, ANY_GRAM_FORCE_64=wide):
                for src in ([0, 1], [0, 0, 0], [0, 1, 1, 1], [0, 1, 0, 1]):
                    for vocab in (2, 4):
                        with AnyGram(1).fit([src, src], vocab) as m:
                            lengths = (2, 3, 4, 16, 256)
                            rules = [(src, [2] * k) for k in lengths]
                            costs = m.train_bits() + m.delta_bits(rules)
                            # Each fold has only SEP -> 2 and 2 -> 2. All higher rows predict 2.
                            eps, v = 1e-4, max(vocab, 3)
                            for k, bits in zip(lengths, costs):
                                first = -math.log2((k + eps) / (k + v * eps))
                                base = -math.log2(1 - eps + eps / v)
                                self.assertGreaterEqual(bits, 2 * first - 1e-10)
                                self.assertLessEqual(bits, 2 * (first + (k - 1) * base) + 1e-10)
                rules = [([0, 1], dst) for dst in ([1, 0], [0, 1, 1], [0, 1, 2])]
                with AnyGram(1).fit([[0, 1]] * 2, 4) as m:
                    for cache in (False, True):
                        opts = dict(cache=cache)
                        np.testing.assert_allclose(m.delta_bits(rules, **opts), _fixed_deltas(m, rules, order=8, **opts),
                                                   rtol=0, atol=1e-10)

    def test_general_empty_training_fold(self):
        rules = [([0, 1], [3]), ([0, 1], [3, 2]), ([1, 2], [3])]
        with AnyGram(n_threads=1).fit([[0, 1, 2]], vocab_size=4) as lm:
            delta = lm.delta_bits(rules, order='inf', cache=False, exact=False)
            np.testing.assert_allclose(delta, [-2.0, 0.0, -2.0], rtol=0, atol=1e-12)

    def test_general_prefix_and_source_support(self):
        cases = [
            ([[x, 1, 2, 3] for x in range(4, 34)], ([1, 2], [1]), -1),
            ([[x, 0, 1] for x in range(3, 8)], ([0], [1, 0]), 1),
        ]
        for wide in ('0', '1'):
            for docs, rule, sign in cases:
                with mock.patch.dict(os.environ, ANY_GRAM_FORCE_64=wide), AnyGram(1).fit(docs) as m:
                    for cache in (False, True):
                        with self.subTest(wide=wide, rule=rule, cache=cache):
                            fixed = m.delta_bits([rule], order=10, cache=cache)[0]
                            refit = m.delta_bits([rule], exact=True, cache=cache)[0]
                            fast = m.delta_bits([rule], cache=cache)[0]
                            self.assertGreater(sign * fixed, 0)
                            self.assertGreater(sign * refit, 0)
                            self.assertGreater(sign * fast, 0)

        with AnyGram(1).fit([[0]] * 8, 3) as m:
            rules = [([0], [0, 0]), ([0], [0, 1, 0])]
            np.testing.assert_allclose(m.delta_bits(rules), _fixed_deltas(m, rules, order=4), rtol=0, atol=1e-9)

    def test_general_prefix_followers(self):
        for p in (3, 4):
            rules = [([0] * p, [0] * q) for q in range(2, p)]
            with self.subTest(p=p), AnyGram(1).fit([[0] * (p + 2) + [1]] * 2) as m:
                np.testing.assert_allclose(m.delta_bits(rules), _fixed_deltas(m, rules, order=8), rtol=0, atol=1e-10)

    def test_general_right_count_coverage(self):
        expand = [([0], [1, 0]), ([0], [0, 1])]
        merge = [([0, 1], [3]), ([0, 1], [1])]
        for doc, rules in (([0, 1], expand), ([0, 2, 1], expand), ([0, 1, 2], merge)):
            for other in (doc, doc[:-1]):
                with AnyGram(1).fit([doc, other], 4) as m:
                    for cache in (False, True):
                        opts = dict(cache=cache)
                        with self.subTest(doc=doc, other=other, **opts):
                            np.testing.assert_allclose(m.delta_bits(rules, **opts), _fixed_deltas(m, rules, order=8, **opts),
                                                       rtol=0, atol=1e-10)

    def test_general_full_target_right_context(self):
        for src, suffix, extra in [
            ([1, 2], [2, 3], [1, 2, 4]),
            ([1, 2], [3, 4], [1, 3, 2]),
            ([1, 2, 1], [3, 4], None),
        ]:
            docs = [[x] + src + suffix for x in range(6, 36)]
            if extra:
                docs.extend([x] + extra for x in range(36, 66))
            with self.subTest(src=src, suffix=suffix), AnyGram(1).fit(docs) as m:
                rules = [(src, [1])]
                self.assertAlmostEqual(m.delta_bits(rules)[0], m.delta_bits(rules, order=10)[0], delta=3.0)

        history = [[3, 2, 6], [4, 2, 5]]
        for suffix in ([], [2]):
            rules = [([0, 1], [w] + suffix) for w in (3, 4)]
            query = [0, 1] + ([] if suffix else [2]) + [6]
            for docs, cache in ((history + [query], False), (history + [query, query], False),
                                ([history[0] + history[1] + [7] + query], True)):
                with AnyGram(n_threads=1).fit(docs, vocab_size=8) as lm:
                    hit, miss = lm.delta_bits(rules, order='inf', cache=cache, exact=False)
                    self.assertLess(hit, miss)

    def test_general_replacement_perturbation(self):
        V = 80
        rng = np.random.default_rng(123)
        probs = np.array([1.0 / (i + 2.0) for i in range(V)], dtype=np.float64)
        probs /= probs.sum()
        docs = []
        for _ in range(120):
            arr = rng.choice(np.arange(V, dtype=np.uint32), size=150, p=probs)
            arr[20:23] = [10, 11, 12]
            arr[60:63] = [10, 11, 12]
            arr[90:92] = [15, 16]
            arr[110:112] = [15, 16]
            docs.append(arr)
        general_rules = [
            ([0, 1], [V]),
            ([15, 16], [V]),
            ([0, 1], [75]),
            ([10, 11, 12], [V]),
            ([10, 11, 12], [70]),
            ([0, 1], [2, 3]),
            ([15, 16], [V, V + 1]),
            ([15, 16], [3, 4, 5]),
            ([0, 1], [V, 2, 3]),
            ([5], [6]),
            ([5], [V]),
            ([8], [1, V]),
            ([0, 0], [V]),
        ]
        with AnyGram(n_threads=1).fit(docs, vocab_size=V) as m1, AnyGram(n_threads=4).fit(docs, vocab_size=V) as m4:
            for cache in (False, True):
                opts = dict(order='inf', cache=cache)
                df1 = m1.delta_bits(general_rules, exact=False, **opts)
                df4 = m4.delta_bits(general_rules, exact=False, **opts)
                de = m1.delta_bits(general_rules, exact=True, **opts)
                singles = np.array([m1.delta_bits([r], exact=False, **opts)[0] for r in general_rules])
                self.assertTrue(np.all(np.isfinite(df1)) and np.all(np.isfinite(df4)))
                np.testing.assert_allclose(df1, singles, rtol=0.0, atol=1e-11)
                np.testing.assert_allclose(df4, df1, rtol=0.0, atol=1e-3)
                self.assertGreater(float(np.corrcoef(df1, de)[0, 1]), 0.90)
                self.assertLess(abs(float(df1[10])), 1.0)

    def test_split_cache_boundaries(self):
        cases = [
            ([[1, 0]], [[1, 2], [1, 1], [1, 2, 1]]),
            ([[0, 1]], [[1, 1], [2, 2], [1, 2], [1, 1, 2]]),
            ([[1, 1, 0]], [[1, 1], [1, 2]]),
            ([[0, 0]], [[1, 2], [1, 1, 2], [1, 2, 1]]),
            ([[0], [], [0]], [[1, 2], [2, 1], [1, 1]]),
            ([[2, 1, 2, 0, 2, 2, 0]], [[1, 1]]),
        ]
        for wide in ('0', '1'):
            for docs, targets in cases:
                rules = [([0], target) for target in targets]
                with mock.patch.dict(os.environ, ANY_GRAM_FORCE_64=wide), AnyGram(1).fit(docs, 4) as m:
                    fast = m.delta_bits(rules, cache=True)
                    fixed = _fixed_deltas(m, rules, order=16, cache=True)
                    np.testing.assert_allclose(fast, fixed, rtol=0, atol=1e-10, err_msg=str(docs))

        # Pair 1 -> 3 occurs twice in the first target but only at the end of the original document.
        doc = [0, 0, 0, 1, 1, 1, 0, 1, 2, 1, 0, 2, 0, 1, 1, 3]
        targets = [[2, 1, 3, 1, 3, 1], [1, 2, 3, 2], [1] * 256, [1] * 255 + [2]]
        rules = [([0], target) for target in targets]
        with AnyGram(1).fit([doc] + [[]] * 8192, 4) as m:
            fixed = _fixed_deltas(m, rules, order=2, cache=True)
            np.testing.assert_allclose(m.delta_bits(rules, order=2, cache=True), fixed, rtol=0, atol=1e-10)

    def test_cache_replay_changed_suffix_rows(self):
        cases = [
            ([0, 1, 2] * 2, [0, 1, 2], [0, 1, 3, 1, 3]),
            ([0, 1, 2, 3] * 2, [0, 1], [0]),
            ([1, 0] * 3, [0], [1, 0]),
            ([0, 2] + [3] * 9 + [1, 2], [0], [0, 1]),
        ]
        for doc, old, new in cases:
            with self.subTest(old=old, new=new), AnyGram(1).fit([doc], 4) as m:
                rule = [(old, new)]
                fixed = m.delta_bits(rule, order=16, cache=True)[0]
                fast = m.delta_bits(rule, cache=True)[0]
                self.assertAlmostEqual(fast, fixed, delta=0.2)

        with AnyGram(1).fit([[0, 1, 1] * 2], 4) as m:
            rule = [([0, 1, 1], [0, 1, 0])]
            fixed = m.delta_bits(rule, order=16, cache=True)[0]
            self.assertGreater(fixed, 0.0)
            self.assertAlmostEqual(m.delta_bits(rule, cache=True)[0], fixed, delta=1e-10)

        # The merge removes the last token's only prior occurrence. The split retains a suffix hit.
        h = list(range(4, 804))
        merges = [([0, 1], [2]), ([0, 1], [3])]
        splits = [([0], [1, 2]), ([0], [1, 3])]
        for docs, rules, tol in (
            ([[0, 1] + h + [0], h + [3]], merges, 2e-6),
            ([h[-10:] + [3, 0, 1] + h + [0], h + [3]], merges, 2e-6),
            ([[2] + h[-10:] + [2, 0] + h[-100:] + [2]], splits, 1e-10),
        ):
            # Keep the finite-order batch on the shared scan, but recount a single rule.
            with AnyGram(1).fit(docs + [[]] * 8192) as m:
                for order in (2, 6, 'inf'):
                    with self.subTest(length=len(docs[0]), order=order):
                        fast = m.delta_bits(rules, order=order, cache=True)[0]
                        fixed = m.delta_bits(rules[:1], order=2048 if order == 'inf' else order, cache=True)[0]
                        self.assertAlmostEqual(fast, fixed, delta=tol)

    def test_general_adjacent_matches_have_one_boundary(self):
        for gap in ([], [1], [1, 2]):
            source = [0] + gap + [0]
            target = [1, 2, 3][len(gap):] + [0]
            docs = [source, [5, 1, 2, 4], [6, 1, 2, 3], [7, 1, 2, 3]]
            rules = [([0], target), (source, target + gap + target)]
            with self.subTest(gap=gap), AnyGram(1).fit(docs, 8) as m:
                a, b = m.delta_bits(rules)
                self.assertAlmostEqual(a, b, delta=1e-10)

        for src in ([0, 1], [0, 1, 0, 1]):
            docs = [src * 2, [1, 2], [4, 3], [5, 6], [7, 6]]
            # Only 2 has an existing edge from the old tail 1. Both replacements
            # create a self-edge, with no new edge from 1.
            rules = [(src, [2]), (src, [3])]
            with AnyGram(n_threads=2).fit(docs, vocab_size=8) as m:
                for cache in (False, True):
                    opts = dict(order='inf', cache=cache)
                    a, b = m.delta_bits(rules, **opts)
                    self.assertAlmostEqual(a, b, places=10)
                    self.assertAlmostEqual(a, m.delta_bits([rules[0]], **opts)[0], places=10)

    def test_general_distinct_new_successors(self):
        docs = [[0]] + [[i, 2, j] for i in range(3, 7) for j in range(1, 7)]
        # 7 is unused in the model. 9 fixes the effective vocabulary size, so
        # using 8 or 7 as the second new successor of 2 must give the same gain.
        rules = [([0], [2, 9, 2, y]) for y in (8, 7, 9)]
        with AnyGram(n_threads=1).fit(docs, vocab_size=8) as m:
            for cache in (False, True):
                opts = dict(order='inf', cache=cache)
                a, b, repeated = m.delta_bits(rules, **opts)
                self.assertAlmostEqual(a, b, places=10)
                self.assertNotAlmostEqual(a, repeated, places=6)
                self.assertAlmostEqual(a, m.delta_bits([rules[0]], **opts)[0], places=10)

    def test_mixed_split_and_general_batch_invariance(self):
        V = 80
        rng = np.random.default_rng(123)
        probs = np.array([1.0 / (i + 2.0) for i in range(V)], dtype=np.float64)
        probs /= probs.sum()
        docs = []
        for _ in range(100):
            arr = rng.choice(np.arange(V, dtype=np.uint32), size=120, p=probs)
            arr[15:18] = [10, 11, 12]
            arr[55:57] = [15, 16]
            docs.append(arr)
        splits = [([w], [w % 5, (w + 1) % 5]) for w in range(20, 30)]
        splits += [([0], [1, 2, 3]), ([0], [1, 2, 2]), ([0], [1, 2, 1, 2, 3])]
        generals = [
            ([0, 1], [V]),
            ([15, 16], [V]),
            ([10, 11, 12], [V]),
            ([0, 1], [2, 3]),
            ([15, 16], [3, 4, 5]),
            ([5], [6]),
            ([0, 0], [V]),
        ]
        mixed = splits + generals
        order = rng.permutation(len(mixed))
        with AnyGram(n_threads=1).fit(docs, vocab_size=V) as m1, AnyGram(n_threads=4).fit(docs, vocab_size=V) as m4:
            for cache in (False, True):
                opts = dict(order='inf', cache=cache, exact=False)
                d_mix1 = m1.delta_bits(mixed, **opts)
                d_sp1 = m1.delta_bits(splits, **opts)
                d_gn1 = m1.delta_bits(generals, **opts)
                np.testing.assert_allclose(d_mix1[:len(splits)], d_sp1, rtol=0.0, atol=1e-11)
                np.testing.assert_allclose(d_mix1[len(splits):], d_gn1, rtol=0.0, atol=1e-11)
                shuffled = m1.delta_bits([mixed[i] for i in order], **opts)
                np.testing.assert_allclose(shuffled, d_mix1[order], rtol=0.0, atol=1e-11)
                d_mix4 = m4.delta_bits(mixed, **opts)
                np.testing.assert_allclose(d_mix4, d_mix1, rtol=0.0, atol=1e-3)


class TestNtpGen(unittest.TestCase):
    def test_ntp_exactness(self):
        V = 220
        docs = _patterned_docs(seed=151, n_docs=90)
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
            for cache in (False, True):
                for order in (1, 2, 3, 5, 'inf'):
                    for pref in prefixes:
                        probs = m.ntp(pref, order=order, cache=cache)
                        self.assertEqual(probs.dtype, np.float64)
                        self.assertEqual(probs.shape, (V,))
                        self.assertTrue(np.all(np.isfinite(probs)) and np.all(probs >= 0.0))
                        self.assertLessEqual(abs(float(probs.sum()) - 1.0), 1e-13)
                        sc = m.bits(
                            [list(pref) + [w] for w in range(V)],
                            order=order, loo=-1, cache=cache,
                            token_wise=True,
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
                        p1 = m.ntp(prefixes[-3], order='inf', cache=cache)
                        p2 = ml.ntp(prefixes[-3], order='inf', cache=cache)
                        self.assertLessEqual(float(np.max(np.abs(p1 - p2))), 1e-15)
                        g1 = m.gen(prefixes[-3], max_tokens=16, seed=77, cache=cache)
                        g2 = ml.gen(prefixes[-3], max_tokens=16, seed=77, cache=cache)
                        self.assertEqual(g1, g2)

    def test_gen_sampling_and_validation(self):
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
                for order in (1, 2, 3, 5, 'inf'):
                    for pref in ([], list(docs[0][:6])):
                        gen = m.gen(
                            pref, max_tokens=32, order=order, temperature=0.0,
                            cache=cache,
                        )
                        self.assertEqual(len(gen), 32)
                        cur = list(pref)
                        for tok in gen:
                            p = m.ntp(cur, order=order, cache=cache)
                            self.assertEqual(tok, int(np.argmax(p)))
                            cur.append(tok)

                opts = dict(max_tokens=20, temperature=1.0, cache=cache)
                a = m.gen(docs[0][:5], seed=12345, **opts)
                b = m.gen(docs[0][:5], seed=12345, **opts)
                d = m.gen(docs[0][:5], seed=54321, **opts)
                self.assertEqual(a, b)
                self.assertNotEqual(a, d)

            full_seq = m.gen([], max_tokens=20, order='inf', temperature=0.0, cache=True)
            eos_tok = full_seq[4]
            first_pos = full_seq.index(eos_tok)
            cut_seq = m.gen(
                [], max_tokens=20, order='inf', temperature=0.0,
                eos_token=eos_tok, cache=True,
            )
            self.assertEqual(cut_seq, full_seq[:first_pos + 1])
            self.assertEqual(m.gen([], max_tokens=0, cache=True), [])

            pref = list(docs[0][:10])
            for cache in (False, True):
                p_true = m.ntp(pref, order='inf', cache=cache)
                n_draws = 10000
                counts = np.zeros(V, dtype=np.int64)
                for s in range(n_draws):
                    tok = m.gen(
                        pref, max_tokens=1, temperature=1.0,
                        seed=70000 + s, cache=cache,
                    )[0]
                    counts[tok] += 1
                tv = 0.5 * float(np.abs(counts / n_draws - p_true).sum())
                self.assertLess(tv, 0.03)

            for bad_pref in ([-1], [V], [[0, 1]], [1.5], [True], 'abc', '', b'', b'\x01'):
                with self.assertRaises(ValueError):
                    m.ntp(bad_pref)
                with self.assertRaises(ValueError):
                    m.gen(bad_pref, max_tokens=0)
            for bad_mt in (-1, True, 1.5, '5'):
                with self.assertRaises(ValueError):
                    m.gen([], max_tokens=bad_mt)
            with mock.patch('any_gram.core.np.empty', side_effect=AssertionError('allocated output')):
                with self.assertRaisesRegex(ValueError, 'sequence length'):
                    m.gen([0], max_tokens=2**32 - 2)
            for bad_t in (-0.1, float('nan'), float('inf'), True, '1.0'):
                with self.assertRaises(ValueError):
                    m.gen([], max_tokens=2, temperature=bad_t)
            for bad_eos in (-1, V, True, 1.5):
                with self.assertRaises(ValueError):
                    m.gen([], max_tokens=2, eos_token=bad_eos)
            with self.assertRaises(ValueError):
                m.ntp([], cache='yes')
            with self.assertRaises(ValueError):
                m.gen([], max_tokens=2, cache='yes')


class TestPersistence(unittest.TestCase):
    def test_mapped_resave_token_widths(self):
        with tempfile.TemporaryDirectory() as td:
            src, dst = Path(td) / 'src.agm', Path(td) / 'dst.agm'
            for vocab in (255, 256, 65535, 65536, 65537, 131073):
                docs = [[0, vocab - 1, 1, 0] * 20, [1, vocab - 1, 0]]
                if vocab == 256:
                    docs.append(list(range(256)))
                with AnyGram(2).fit(docs, vocab) as m:
                    expected = m.bits(docs, order=[1, 3, 'inf'])
                    m.save(src)
                with AnyGram.load(src, 2, verify=True) as mapped:
                    mapped.save(dst)
                src.unlink()
                with AnyGram.load(dst, 2, verify=True) as restored:
                    np.testing.assert_array_equal(restored.bits(docs, order=[1, 3, 'inf']), expected)
                dst.unlink()

    def assert_parameter_section(self, raw):
        self.assertEqual(struct.unpack_from('<8sH', raw), (b'ANYGRAM2', 2))
        self.assertEqual(raw[15] & 0xf8, 0)
        self.assertEqual(struct.unpack_from('<Q', raw, 104)[0], (0x46343038 << 32) | (84 << 16) | 324)
        sections = _sections(raw)
        self.assertEqual([s[:3] for s in sections if s[0] >= 0x200], [(0x200, 8, 408)])
        start = sections[-1][3]
        self.assertEqual(start % 64, 0)
        self.assertEqual(start + 408 * 8, len(raw))
        return start

    def test_parameter_section_and_recalibration(self):
        docs = _patterned_docs(seed=171, n_docs=90)
        with tempfile.TemporaryDirectory() as td, AnyGram(4).fit(docs, 220) as model:
            path = Path(td) / 'cache.agm'
            model.save(path)
            raw = path.read_bytes()
            start = self.assert_parameter_section(raw)
            base = np.frombuffer(raw, '<f8', 84, start).reshape(7, 4, 3)
            offset = start + 84 * 8
            scale = np.arange(1, 4)
            np.testing.assert_array_equal(np.clip(base * scale, 1e-4, scale - 1e-4), model.base_params)
            edge = bytearray(raw)
            np.frombuffer(edge, '<f8', 84, start)[2] = 1 - 1e-4 / 3
            path.write_bytes(edge)
            with AnyGram.load(path) as loaded:
                self.assertEqual(loaded.base_params[0, 0, 2], 3 - 1e-4)
            path.write_bytes(raw)
            cache_params = np.frombuffer(raw, '<f8', 324, offset)
            np.testing.assert_array_equal(cache_params, model.cache_params)
            with AnyGram.load(path, n_threads=2, verify=True) as loaded:
                np.testing.assert_array_equal(loaded.base_params, model.base_params)
                np.testing.assert_array_equal(loaded.cache_params, cache_params)
                for cache in (False, True):
                    opts = dict(order='inf', loo=1, cache=cache)
                    total = model.train_bits(**opts)
                    per_doc = model.bits(docs, token_wise=True, **opts)
                    self.assertAlmostEqual(total, model.bits(docs, **opts), places=10)
                    self.assertAlmostEqual(total, sum(float(a.sum()) for a in per_doc), places=9)
                    self.assertEqual(loaded.bits(docs[:8], cache=cache), model.bits(docs[:8], cache=cache))

            orders = [1, 2, 'inf']
            reference = model.bits(docs, order=orders, cache=True)
            for start, stop, affected in ((0, 313, [False, True, True]), (313, 324, [True, False, False])):
                altered = bytearray(raw)
                np.frombuffer(altered, '<f8', 324, offset)[start:stop] = 0.25
                path.write_bytes(altered)
                with AnyGram.load(path, n_threads=4) as loaded:
                    scores = loaded.bits(docs, order=orders, cache=True)
                    self.assertTrue(np.all(np.isfinite(scores)))
                    np.testing.assert_array_equal(np.abs(scores - reference) > 1e-8, affected)

            self.assertGreater(model.replace(docs[-1][:2], [219]), 0)
            for cache in (False, True):
                after = model.bits(docs[:4], cache=cache)
                self.assertTrue(math.isfinite(after) and after > 0.0)
            self.assertFalse(np.allclose(cache_params, model.cache_params))

    def test_pack17_external_and_inline_edges(self):
        high = 65536
        docs = [[i, 1, 2, high, 4, 5, i] for i in range(10, 18)] + [[4, 5, high], [9, 4, 4]]
        with tempfile.TemporaryDirectory() as td, AnyGram(1).fit(docs, high + 1) as model:
            path = Path(td) / 'packed.agm'
            model.save(path)
            raw = bytearray(path.read_bytes())
            self.assertEqual(raw[13:15], bytes([6, 1]))
            # Repack 20:28 as 17:31 without constructing a 2**28-position corpus.
            raw[14] = 8
            offsets = []
            for tag, width, size, start in _sections(raw):
                if tag == 1:
                    offsets.extend(range(start, start + size - 2, 6))
                elif raw[11] == 4 and tag in (0, 256):
                    pos, flag = (16, 64) if tag == 0 else (4, 128)
                    inline = [p + pos for p in range(start, start + size * width, width) if raw[p + 11] & flag]
                    self.assertTrue(inline)
                    offsets.extend(inline)
            for p in offsets:
                token, dst = divmod(int.from_bytes(raw[p:p + 6], 'little'), 1 << 28)
                raw[p:p + 6] = ((token << 31) | dst).to_bytes(6, 'little')
            path.write_bytes(raw)
            with AnyGram.load(path) as packed:
                packed.save(path)
            with AnyGram.load(path, verify=True) as loaded:
                np.testing.assert_array_equal(loaded.ntp([1, 2]), model.ntp([1, 2]))
                opts = dict(loo=1, token_wise=True, cache=True)
                for a, b in zip(loaded.bits(docs, **opts), model.bits(docs, **opts)):
                    np.testing.assert_array_equal(a, b)

    def test_joint_training_and_save_after_replace(self):
        docs = [[], [1], [1, 2, 3, 1, 2, 3], [1, 2, 3], [1, 2, 4]]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'model.agm'
            with AnyGram().fit(docs, 8) as m:
                m.save(path)
            with AnyGram.load(path, verify=True) as m:
                np.testing.assert_array_equal(m.ntp([], order=4, cache=True), m.ntp())
                self.assertEqual(m.gen([], max_tokens=1, seed=5, cache=True), m.gen([], max_tokens=1, seed=5))
                first = [[], [1], [3]]
                for loo in (-1, 1):
                    self.assertAlmostEqual(m.bits(first, loo=loo, cache=True), m.bits(first, loo=loo))
                    self.assertAlmostEqual(m.bits(docs, order=1, loo=loo, cache=False),
                                           m.bits(docs, order=1, loo=loo))
                    self.assertAlmostEqual(m.train_bits(order=1, loo=loo, cache=False),
                                           m.train_bits(order=1, loo=loo))
                np.testing.assert_array_equal(m.ntp([1], order=1, cache=False), m.ntp())
                self.assertEqual(m.gen([1], max_tokens=4, order=1, cache=False, seed=7),
                                 m.gen([1], max_tokens=4, order=1, seed=7))
                for order in (6, 7):
                    self.assertAlmostEqual(m.train_bits(order=order, cache=True),
                                           m.bits(docs, order=order, loo=1, cache=True), places=10)
                raw = path.read_bytes()
                m.save(path)
                self.assertEqual(path.read_bytes(), raw)
            with AnyGram().fit(first, 8) as m:
                self.assertAlmostEqual(m.train_bits(cache=True), m.train_bits())
                m.save(path)
                self.assert_parameter_section(path.read_bytes())
            with AnyGram.load(path) as m:
                self.assertEqual(m.replace([3], [1, 1]), 1)
                m.save(path)
            with AnyGram.load(path, verify=True) as m, AnyGram().fit([[], [1], [1, 1]], 8) as ref:
                self.assertEqual(m.total_tokens, 3)
                np.testing.assert_array_equal(m.base_params, ref.base_params)
                np.testing.assert_array_equal(m.cache_params, ref.cache_params)
                for cache in (False, True):
                    self.assertEqual(m.train_bits(cache=cache), ref.train_bits(cache=cache))

    def test_save_load_roundtrip(self):
        V = 48
        docs = _sample_docs(seed=41, n_docs=40, vocab=V, min_len=20, max_len=60)
        ev = _sample_docs(seed=42, n_docs=8, vocab=V, min_len=20, max_len=50)
        with AnyGram(n_threads=4).fit(docs, vocab_size=V) as m:
            rules = [([1], [2, 3]), ([2, 3], [4])]
            ref_ev = {
                cache: m.bits(ev, cache=cache)
                for cache in (False, True)
            }
            ref_tr = {
                cache: m.train_bits(order='inf', loo=1, cache=cache)
                for cache in (False, True)
            }

            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / ('模型' + 'x' * 240 + '.agm')
                for value in (None, False, True):
                    with self.assertRaises(TypeError):
                        m.save(path, cache=value)
                    with self.assertRaises(TypeError):
                        m.save(path, value)
                bad = str(path) + '\0suffix'
                path.write_bytes(b'keep')
                with self.assertRaises(ValueError):
                    m.save(bad)
                self.assertEqual(path.read_bytes(), b'keep')
                m.save(path)
                with self.assertRaises(ValueError):
                    AnyGram.load(bad)
                blocked = Path(td) / 'blocked'
                blocked.mkdir()
                with self.assertRaises(ValueError):
                    m.save(blocked)
                self.assertCountEqual(Path(td).iterdir(), [path, blocked])
                for ver in (False, True):
                    with AnyGram.load(path, n_threads=4, verify=ver) as ml:
                        self.assertEqual(ml.vocab_size, V)
                        self.assertEqual(ml.total_tokens, m.total_tokens)
                        np.testing.assert_array_equal(ml.base_params, m.base_params)
                        np.testing.assert_array_equal(ml.cache_params, m.cache_params)
                        for cache in (False, True):
                            b_ev = ml.bits(ev, cache=cache)
                            b_tr = ml.train_bits(order='inf', loo=1, cache=cache)
                            self.assertLess(abs(b_ev - ref_ev[cache]), 1e-11)
                            self.assertLess(abs(b_tr - ref_tr[cache]), 1e-10)
                            np.testing.assert_array_equal(ml.ntp([1, 2], cache=cache), m.ntp([1, 2], cache=cache))
                            opts = dict(max_tokens=12, seed=71, cache=cache)
                            self.assertEqual(ml.gen([1, 2], **opts), m.gen([1, 2], **opts))
                            for order, exact in ((1, False), (2, False), ('inf', False), ('inf', True)):
                                opts = dict(order=order, cache=cache, exact=exact)
                                tol = 1e-5 if order == 'inf' and not exact else 1e-10
                                np.testing.assert_allclose(ml.delta_bits(rules, **opts), m.delta_bits(rules, **opts),
                                                           rtol=0, atol=tol)

    def test_schema_and_required_parameters(self):
        with tempfile.TemporaryDirectory() as td, AnyGram().fit([[1, 2, 1], [2, 1]]) as m:
            path = Path(td) / 'params.agm'
            m.save(path)
            raw = path.read_bytes()
            start = self.assert_parameter_section(raw)
            entry = 128 + 24 * (len(_sections(raw)) - 1)
            self.assertEqual(raw[80:88], bytes(8))
            path.write_bytes(raw[:80] + b'\xff' * 8 + raw[88:])
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                AnyGram.load(path, verify=True)
            with AnyGram.load(path) as loaded:
                loaded.save(path)
            self.assertEqual(path.read_bytes(), raw)

            def reject(name, data):
                path.write_bytes(data)
                for verify in (False, True):
                    with self.subTest(field=name, verify=verify), self.assertRaises(ValueError):
                        AnyGram.load(path, verify=verify)

            with AnyGram().fit([[1, 2, 1], [2, 1]], 65537) as wide_vocab:
                wide_vocab.save(path)
            data = path.read_bytes()
            sections = _sections(data)
            self.assertEqual(len(sections), 10)
            missing = bytearray(data[:self.assert_parameter_section(data)])
            struct.pack_into('<Q', missing, 96, 9)
            missing[128 + 9 * 24:sections[0][3]] = bytes(40)
            reject('missing parameters', missing)

            for offset in (10, 15, 104, 106, 108, 112, 127):
                bad = bytearray(raw)
                bad[offset] ^= 0x80
                reject(f'header {offset}', bad)
            for tag, width, count in ((0x80000200, 8, 408), (0x200, 4, 816), (0x200, 8, 407), (0x200, 8, 409)):
                bad = bytearray(raw)
                struct.pack_into('<IIQ', bad, entry, tag, width, count)
                reject((tag, width, count), bad)
            for i in (0, 1, 2, 83, 84, 396, 397, 407):
                eps = 1e-4 / (1 + i % 3) if i < 84 else 1e-6
                for value in (math.nan, math.inf, 0.0, 1.0, eps / 2, 1 - eps / 2):
                    bad = bytearray(raw)
                    struct.pack_into('<d', bad, start + i * 8, value)
                    reject((i, value), bad)
                for value in (eps, 1 - eps):
                    valid = bytearray(raw)
                    struct.pack_into('<d', valid, start + i * 8, value)
                    path.write_bytes(valid)
                    with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                        AnyGram.load(path, verify=True)
                    with AnyGram.load(path) as loaded:
                        loaded.save(path)
                    self.assertEqual(path.read_bytes()[start:], valid[start:])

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
                    'schema_tag_zero': raw[:104] + bytes(8) + raw[112:],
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

                hdr_sz = 128
                n_sec_off = 96
                self.assertEqual(bytes(raw[:8]), b'ANYGRAM2')
                ver = struct.unpack_from('<H', raw, 8)[0]
                self.assertEqual(ver, 2)
                n_sec = struct.unpack_from('<Q', raw, n_sec_off)[0]
                self.assertGreaterEqual(n_sec, 9)
                self.assertLessEqual(n_sec, 256)

                secs = _sections(raw)
                sec0_off = secs[0][3]

                p2 = next(i for i, s in enumerate(secs) if s[0] == 4)
                self.assertEqual(secs[p2][1], 8)
                self.assertGreater(secs[p2][2], 0)
                for label, off, val in (
                    ('edge_mode', 14, 8), ('edge_width', 13, 7 if raw[13] != 7 else 6),
                    ('pair_width', hdr_sz + 24 * p2 + 4, 11),
                ):
                    damaged = bytearray(raw)
                    damaged[off] = val
                    bad = Path(td) / f'{label}.agm'
                    bad.write_bytes(damaged)
                    with self.assertRaises(ValueError, msg=label):
                        AnyGram.load(bad, verify=False)

                no_ck = bytearray(raw)
                no_ck[15] &= ~(1 << 1)
                p_nock = Path(td) / 'no_ck.agm'
                p_nock.write_bytes(bytes(no_ck))
                with self.assertRaises(ValueError):
                    AnyGram.load(p_nock, n_threads=2, verify=True)
                with AnyGram.load(p_nock, n_threads=2, verify=False) as ml_ok:
                    self.assertEqual(ml_ok.vocab_size, 32)

                for old_v in (0, 1, 3, 5):
                    downgraded = bytearray(raw)
                    struct.pack_into('<H', downgraded, 8, old_v)
                    downgraded[15] &= ~(1 << 1)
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

                idx_b, flat_b, layout = raw[11], raw[18], raw[19]
                self.assertIn((idx_b, flat_b, layout), ((4, 24, 0), (8, 32, 1)))
                self.assertEqual(secs[0][1], flat_b)
                for name, offset, mask in [('layout', 19, 1), ('cold_flag', 15, 1 << 2)]:
                    bad = bytearray(raw)
                    bad[offset] ^= mask
                    path = Path(td) / f'{name}.agm'
                    path.write_bytes(bad)
                    for verify in (False, True):
                        with self.assertRaises(ValueError, msg=name):
                            AnyGram.load(path, n_threads=2, verify=verify)

                cyc = bytearray(raw)
                if idx_b == 4:
                    lk_off, lk_fmt, lk_self = sec0_off + flat_b + 4, '<i', 1
                else:
                    lk_off, lk_fmt, lk_self = sec0_off + flat_b + 8, '<I', 2
                old_lk = struct.unpack_from(lk_fmt, cyc, lk_off)[0]
                self.assertNotEqual(old_lk, lk_self)
                struct.pack_into(lk_fmt, cyc, lk_off, lk_self)
                p_cyc = Path(td) / 'cycle.agm'
                p_cyc.write_bytes(bytes(cyc))
                with self.assertRaises(ValueError):
                    AnyGram.load(p_cyc, n_threads=2, verify=False)

                for label, edits in (
                    ('order', [('<Q', hdr_sz + 16, secs[1][3]), ('<Q', hdr_sz + 40, secs[0][3])]),
                    ('overlap', [('<Q', hdr_sz + 40, secs[0][3])]),
                    ('duplicate tag', [('<I', hdr_sz + 24, secs[0][0])]),
                    ('unaligned', [('<Q', hdr_sz + 40, secs[1][3] + 8)]),
                    *((f'count={n}', [('<Q', n_sec_off, n)]) for n in (0, 257, 100000)),
                ):
                    damaged = bytearray(raw)
                    for fmt, offset, value in edits:
                        struct.pack_into(fmt, damaged, offset, value)
                    bad = Path(td) / 'bad_sections.agm'
                    bad.write_bytes(damaged)
                    with self.assertRaises(ValueError, msg=label):
                        AnyGram.load(bad, n_threads=2, verify=False)

                def with_extra_sec(tag_val):
                    new_n = n_sec + 1
                    old_tab_end = sec0_off
                    new_tab_end = hdr_sz + ((new_n * 24 + 63) // 64) * 64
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

    def test_convert_v1(self):
        spec = importlib.util.spec_from_file_location(
            'convert_v1', ROOT / 'tools' / 'convert_v1.py'
        )
        conv = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(conv)

        def build_v1(docs, vocab, order=0, flags=0, reserved=0, link=4, root=4, edge=6,
                     padding=0, token=None, extra_tail=b'', bad_blocks=False):
            tok_w = (2 if vocab < 65535 else 4) if token is None else token
            buf = bytearray(b'ANYGRAM1')
            buf.extend(struct.pack('<Ii2d24xII', vocab, order, 1.0, 1e-4, flags, reserved))
            buf.extend(struct.pack('<Q4BI', 8, link, root, edge, tok_w, padding))
            for _ in range(1, 23):
                buf.extend(struct.pack('<Q', 0))
            if docs:
                stream_list = [vocab]
                for d in docs:
                    stream_list.extend(int(t) for t in d)
                    stream_list.append(vocab)
                stream = np.asarray(stream_list, dtype=f'<u{tok_w}')
            else:
                stream = np.empty(0, dtype=f'<u{tok_w}')
            raw_stream = stream.tobytes()
            pad = (-len(raw_stream)) & 7
            buf.extend(struct.pack('<Q', len(stream)))
            buf.extend(raw_stream)
            buf.extend(b'\x00' * pad)
            c24 = vocab - 1 if bad_blocks else vocab
            buf.extend(struct.pack('<Q', c24) + b'\x00' * (8 * c24))
            buf.extend(struct.pack('<Q', vocab) + b'\x00' * (8 * vocab))
            buf.extend(struct.pack('<Q', 1) + b'\x00' * 24)
            buf.extend(extra_tail)
            return bytes(buf)

        flat, lens = conv._documents(np.empty(0, dtype=np.uint16), 10)
        self.assertEqual((len(flat), len(lens)), (0, 0))
        flat, lens = conv._documents(np.array([10, 10], dtype=np.uint16), 10)
        self.assertEqual((len(flat), lens.tolist()), (0, [0]))
        s_mix = np.array([10, 1, 2, 10, 10, 3, 4, 5, 10], dtype=np.uint16)
        flat, lens = conv._documents(s_mix, 10, chunk_size=3)
        self.assertEqual((flat.tolist(), lens.tolist()), ([1, 2, 3, 4, 5], [2, 0, 3]))
        for bad_stream in ([10], [1, 10], [10, 1]):
            with self.assertRaises(ValueError):
                conv._documents(np.array(bad_stream, dtype=np.uint16), 10)

        docs = [[], [1, 2, 3, 1, 2, 3], [2, 3, 4, 2, 3, 1], [1, 2, 3, 4, 5], [5, 4, 3, 2, 1]]
        ev = [[1, 2, 3, 4], [2, 3, 1, 2, 5]]
        V = 16
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            v1_path = td / 'model_v1.agm'
            v1_path.write_bytes(build_v1(docs, V))

            for ver in (False, True):
                with self.assertRaises(ValueError):
                    AnyGram.load(v1_path, n_threads=2, verify=ver)

            v2_path = td / 'model_v2.agm'
            conv.convert(v1_path, v2_path, n_threads=2)
            self.assert_parameter_section(v2_path.read_bytes())
            self.assertEqual(list(inspect.signature(conv.convert).parameters), ['source', 'target', 'n_threads'])

            with self.assertRaises(FileExistsError):
                conv.convert(v1_path, v2_path, n_threads=2)
            link = td / 'link.agm'
            try:
                link.symlink_to(td / 'missing.agm')
            except OSError as error:
                if os.name != 'nt' or error.winerror not in (5, 31, 1314):
                    raise
                with mock.patch.object(os.path, 'lexists', return_value=True), self.assertRaises(FileExistsError):
                    conv.convert(v1_path, link, n_threads=2)
            else:
                with self.assertRaises(FileExistsError):
                    conv.convert(v1_path, link, n_threads=2)
                self.assertTrue(link.is_symlink())

            race = td / 'race.agm'
            save = AnyGram.save

            def concurrent_save(model, path):
                race.write_bytes(b'other writer')
                save(model, path)

            with mock.patch.object(AnyGram, 'save', concurrent_save), self.assertRaises(FileExistsError):
                conv.convert(v1_path, race, n_threads=2)
            self.assertEqual(race.read_bytes(), b'other writer')

            with AnyGram(n_threads=2).fit(docs, vocab_size=V) as ref, \
                 AnyGram.load(v2_path, n_threads=2, verify=True) as got:
                self.assertEqual(got.vocab_size, ref.vocab_size)
                self.assertEqual(got.total_tokens, ref.total_tokens)
                np.testing.assert_array_equal(got.base_params, ref.base_params)
                np.testing.assert_array_equal(got.cache_params, ref.cache_params)
                for cache in (False, True):
                    self.assertEqual(got.bits(ev, cache=cache),
                                     ref.bits(ev, cache=cache))
                    self.assertEqual(got.train_bits(loo=1, cache=cache),
                                     ref.train_bits(loo=1, cache=cache))
                    np.testing.assert_array_equal(
                        got.ntp([1, 2, 3], cache=cache),
                        ref.ntp([1, 2, 3], cache=cache),
                    )

            v1_64 = td / 'model_v1_64.agm'
            v1_64.write_bytes(build_v1(docs, V, flags=1, link=8, root=8, edge=8))
            v2_64 = td / 'model_v2_64.agm'
            conv.convert(v1_64, v2_64, n_threads=2)
            self.assert_parameter_section(v2_64.read_bytes())
            with AnyGram.load(v2_64, n_threads=2, verify=True) as converted:
                self.assertEqual(converted.vocab_size, V)

            v1_bigv = td / 'model_v1_bigv.agm'
            v1_bigv.write_bytes(build_v1([[1, 65536, 2]], 70000))
            (bf, bl), bv = conv._read_v1(v1_bigv)
            self.assertEqual((bv, bf.tolist(), bl.tolist()), (70000, [1, 65536, 2], [3]))

            uni = td / 'unigram.agm'
            uni.write_bytes(build_v1(docs, V, order=1))
            with self.assertRaisesRegex(ValueError, 'unigram-only'):
                conv.convert(uni, td / 'out_uni.agm', n_threads=2)

            invalid_payloads = {
                'bad_magic': b'NOTVALID' + b'\x00' * 128,
                'reserved': build_v1(docs, V, reserved=1),
                'bad_flags': build_v1(docs, V, flags=2),
                'bad_padding': build_v1(docs, V, padding=1),
                'bad_token_w': build_v1(docs, V, token=4),
                'truncated': build_v1(docs, V)[:-16],
                'trailing': build_v1(docs, V, extra_tail=b'\x00' * 8),
                'bad_blocks': build_v1(docs, V, bad_blocks=True),
            }
            for name, payload in invalid_payloads.items():
                p_bad = td / f'bad_{name}.agm'
                p_bad.write_bytes(payload)
                with self.assertRaises(ValueError, msg=name):
                    conv.convert(p_bad, td / f'out_{name}.agm', n_threads=2)


class TestConcurrency(unittest.TestCase):
    def test_dynamic_threads(self):
        docs = [[0, 1, 2, 1]] * 64
        with tempfile.TemporaryDirectory() as td, AnyGram(2**32 - 1) as model:
            self.assertEqual(model.n_threads, 256)
            model.n_threads = 1
            model.fit(docs)
            expected = model.bits(docs)
            with mock.patch.object(model._lib, 'ag_set_threads', side_effect=RuntimeError):
                with self.assertRaises(RuntimeError):
                    model.n_threads = 4
            self.assertEqual(model.n_threads, 1)
            model.n_threads = np.uint32(3)
            for bad in (0, -1, True, 1.5, 2**32):
                with self.assertRaises(ValueError):
                    model.n_threads = bad
                self.assertEqual(model.n_threads, 3)
            self.assertAlmostEqual(model.bits(docs), expected)
            model.replace([0, 1], [2])
            model.n_threads = 2
            path = Path(td) / 'threads.agm'
            model.save(path)
            with AnyGram.load(path) as loaded:
                loaded.n_threads = 2**32 - 1
                self.assertEqual(loaded.n_threads, 256)
                loaded.n_threads = 2
                self.assertAlmostEqual(loaded.bits(docs), model.bits(docs))
            model.free()
            model.n_threads = 1
            model.fit(docs)
            self.assertAlmostEqual(model.bits(docs), expected)

    def test_atomic_cabi_save_same_path_across_index_widths(self):
        with tempfile.TemporaryDirectory() as td, AnyGram() as narrow, AnyGram() as wide:
            with mock.patch.dict(os.environ, ANY_GRAM_FORCE_64='0'):
                narrow.fit([[0, 1, 0]])
            with mock.patch.dict(os.environ, ANY_GRAM_FORCE_64='1'):
                wide.fit([[1, 2, 3, 1]])
            path = Path(td) / 'shared.agm'
            start = threading.Barrier(2)

            def save(model):
                start.wait(timeout=10)
                model._lib.ag_save(model._handle, os.fsencode(path))

            with ThreadPoolExecutor(2) as pool:
                for _ in range(3):
                    list(pool.map(save, (narrow, wide)))
                    with AnyGram.load(path, verify=True) as loaded:
                        self.assertIn((loaded.vocab_size, loaded.total_tokens), ((2, 3), (4, 4)))
            self.assertEqual(list(Path(td).iterdir()), [path])

    def test_fork_after_pool_warmup_does_not_deadlock(self):
        if sys.platform == 'win32':
            self.skipTest('fork not available on Windows')
        docs = _sample_docs(seed=71, n_docs=32, vocab=32, min_len=20, max_len=60)
        with AnyGram(n_threads=4).fit(docs, vocab_size=32) as parent_m:
            parent_b = parent_m.train_bits(order='inf', loo=1)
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

    def test_concurrent_parameters_save_and_bits(self):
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
                                _ = m.base_params
                            elif kind == 1:
                                out_p = td_p / f'py_{tid}_{rep}.agm'
                                m.save(out_p)
                                with saved_lock:
                                    saved_paths.append(out_p)
                            elif kind == 2:
                                ord_val = (2, 3, 'inf')[rep % 3]
                                b = m.bits(
                                    ev, order=ord_val, loo=-1,
                                    cache=(rep % 2 == 1),
                                )
                                if not (np.isfinite(b) and b > 0.0):
                                    raise AssertionError(f'invalid bits: {b}')
                            else:
                                d = m.delta_bits(
                                    rules, order='inf',
                                    cache=(rep % 2 == 1), exact=False,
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
                                buf = np.empty(lib.ag_num_cache_params(), dtype=np.float64)
                                lib.ag_cache_params(h, buf.ctypes.data)
                            elif tid % 3 == 1:
                                out_p = td_p / f'c_{tid}_{rep}.agm'
                                lib.ag_save(h, os.fsencode(out_p))
                                with saved_lock:
                                    saved_paths.append(out_p)
                            else:
                                tot = c.c_double()
                                ord_val = (2, 4, 0)[rep % 3]
                                lib.ag_bits(
                                    h, x_ev.ctypes.data, l_ev.ctypes.data,
                                    len(l_ev), ord_val, -1,
                                    rep % 2 == 1, None, c.byref(tot),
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
                        b = ml.bits(ev, order='inf', loo=-1)
                        self.assertTrue(np.isfinite(b) and b > 0.0)


class TestBindingAndCABI(unittest.TestCase):
    def test_binding_readonly_fallback_flock_and_shlex_cxx(self):
        real_so = Path(_binding.library()._name).resolve()

        with tempfile.TemporaryDirectory() as td:
            ro_dir = Path(td) / 'ro_pkg'
            cache_dir = Path(td) / 'xdg_cache'
            ro_dir.mkdir()
            src_cpp = ro_dir / '_core.cpp'
            win = os.name == 'nt'
            export = '__declspec(dllexport)' if win else '__attribute__((visibility("default")))'
            src_cpp.write_text(f'extern "C" {export} int ag_stub_add(int a, int b) {{ return a + b; }}\n')
            compiler = os.environ.get('CXX', '').strip() or ('cl' if win else 'c++')
            writable = _binding._is_writable_dir
            if not win:
                os.chmod(ro_dir, stat.S_IRUSR | stat.S_IXUSR)
            # Root and Windows can still pass write probes, so simulate the denied probe there.
            denied = win or writable(ro_dir)
            try:
                env_patch = {
                    'XDG_CACHE_HOME': str(cache_dir),
                    'CXX': compiler + (' /O2' if win else ' -O3'),
                    'ANY_GRAM_QUIET': '1',
                }
                def probe(path):
                    return False if denied and path == ro_dir else writable(path)

                with mock.patch.dict(os.environ, env_patch), mock.patch.object(_binding, '_is_writable_dir', probe):
                    target, need_build = _binding._resolve_target(src_cpp)
                    self.assertTrue(need_build)
                    self.assertEqual(target.parent, cache_dir / 'any-gram')
                    self.assertIn(sys.platform, target.name)
                    _binding._compile_core(src_cpp, target)
                    self.assertTrue(target.exists())
                    check = 'import ctypes, sys; print(ctypes.CDLL(sys.argv[1]).ag_stub_add(20, 22))'
                    result = subprocess.check_output([sys.executable, '-IB', '-c', check, str(target)])
                    self.assertEqual(int(result), 42)
                    target2, need_build2 = _binding._resolve_target(src_cpp)
                    self.assertEqual(target2, target)
                    self.assertFalse(need_build2)
            finally:
                if not win:
                    os.chmod(ro_dir, stat.S_IRWXU)

        if _binding.fcntl is not None:
            with tempfile.TemporaryDirectory() as td:
                tmp_target = Path(td) / '_core.flock_test.so'

                def fake_compile(_src, dst):
                    dst.symlink_to(real_so)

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

    def test_bytepiece_trainer_callbacks(self):
        lib = _binding.get_lib()
        ptr = c.c_void_p
        common = [ptr, ptr, c.c_size_t, c.c_uint32, c.c_int, c.c_uint32]
        for fn, tail in ((lib.ag_bp_probe_v1, [ptr]),
                         (lib.ag_bp_splits_v1, [c.c_int, ptr, ptr, ptr, c.c_size_t, ptr])):
            self.assertEqual(fn.argtypes, common + tail, fn.__name__)
            self.assertIs(fn.restype, c.c_char_p, fn.__name__)

        docs = _sample_docs(seed=32, n_docs=19, vocab=16)
        flat, lens = _pack(docs)
        corpus = flat.ctypes.data, lens.ctypes.data, len(lens)
        rules = [([4], [1, 3]), ([7], [1, 2, 3]), ([16], [2, 3]), ([4], [1, 3])]
        words = np.array([4, 7, 16, 4], dtype=np.uint32)
        pieces = np.array([1, 3, 1, 2, 3, 2, 3, 1, 3], dtype=np.uint32)
        offsets = np.array([0, 2, 5, 7, 9], dtype=np.uint32)
        batch = words.ctypes.data, pieces.ctypes.data, offsets.ctypes.data, len(words)
        score = np.zeros(1)
        delta = np.zeros(len(words))
        self.assertTrue(lib.ag_bp_probe_v1(*corpus, 1, 1, 0, score.ctypes.data))
        with AnyGram(1).fit(docs, vocab_size=17) as model:
            for order in (3, 0):
                args = *corpus, 17, 1, order
                self.assertIsNone(lib.ag_bp_probe_v1(*args, score.ctypes.data))
                opts = dict(order=order or 'inf')
                self.assertAlmostEqual(score[0], model.train_bits(cache=False, **opts), places=8)
                for cache in (0, 1):
                    self.assertIsNone(lib.ag_bp_splits_v1(*args, cache, *batch, delta.ctypes.data))
                    expected = model.delta_bits(rules, cache=bool(cache), **opts)
                    np.testing.assert_allclose(delta, expected, atol=1e-9)
        self.assertIn(b'null pointer', lib.ag_bp_probe_v1(*args, None))
        self.assertIn(b'invalid split batch', lib.ag_bp_splits_v1(*args, 1, *batch, None))
        self.assertIn(b'invalid split batch', lib.ag_bp_splits_v1(*args, 2, *batch, delta.ctypes.data))
        for length in (0, 1):
            offsets[1] = length
            self.assertIn(b'invalid vocabulary split', lib.ag_bp_splits_v1(*args, 1, *batch, delta.ctypes.data))

    def test_c_abi_null_pointers_and_exports(self):
        lib = _binding.library()
        if _binding._prebuilt_path() is not None:
            from any_gram import _core
            self.assertTrue(Path(_core.__file__).samefile(lib._name))
        arities = {
            'ag_new': 6, 'ag_load': 6, 'ag_save': 2, 'ag_free': 1, 'ag_set_threads': 2,
            'ag_num_base_params': 0, 'ag_num_cache_params': 0,
            'ag_base_params': 2, 'ag_cache_params': 2,
            'ag_bits': 9, 'ag_delta_bits': 8, 'ag_replace': 6,
            'ag_next_probs': 6, 'ag_generate': 11,
            'ag_bp_probe_v1': 7, 'ag_bp_splits_v1': 12,
        }
        self.assertEqual({name for name in dir(lib) if name.startswith('ag_')}, set(arities))
        for name, arity in arities.items():
            self.assertEqual(len(getattr(lib, name).argtypes), arity, msg=name)

        source = Path(_binding.__file__).with_name('_core.cpp').read_text(encoding='utf-8')
        exports = re.findall(r'^AG_API .*?\b(ag_\w+)\(', source, re.M)
        self.assertCountEqual(exports, arities)

        n_base = int(lib.ag_num_base_params())
        n_cache = int(lib.ag_num_cache_params())
        self.assertEqual(n_base, 84)
        self.assertEqual(n_cache, 324)
        self.assertEqual(n_base + n_cache, 408)
        self.assertEqual(n_base + n_cache - 11, 397)
        self.assertEqual(n_cache, any_gram.core._CACHE_PARAMS)

        with self.assertRaises(ValueError):
            lib.ag_new(None, None, 1, 8, 1, None)
        with self.assertRaises(ValueError):
            lib.ag_bits(None, None, None, 0, 0, -1, False, None, None)
        with self.assertRaises(ValueError):
            lib.ag_next_probs(None, None, 0, 0, False, None)
        with self.assertRaises(ValueError):
            lib.ag_generate(None, None, 0, 1, 0, 1.0, -1, 0, False, None, None)
        with self.assertRaises(ValueError):
            lib.ag_base_params(None, None)
        with self.assertRaises(ValueError):
            lib.ag_cache_params(None, None)
        with self.assertRaises(ValueError):
            lib.ag_replace(None, None, 1, None, 1, None)
        with self.assertRaises(ValueError):
            lib.ag_delta_bits(None, None, None, 1, 0, False, False, None)
        with self.assertRaises(ValueError):
            lib.ag_set_threads(None, 1)
        with self.assertRaises(ValueError):
            lib.ag_save(None, b'/tmp/never.agm')
        with self.assertRaises(ValueError):
            lib.ag_load(None, 1, False, None, None, None)

        docs = _sample_docs(seed=121, n_docs=8, vocab=16)
        with AnyGram(n_threads=2).fit(docs, vocab_size=16) as m:
            before = m.train_bits(order='inf', loo=1)
            a = np.array([int(docs[0][0])], dtype=np.uint32)
            b_bad = np.array([MAX_VOCAB], dtype=np.uint32)
            hits = c.c_size_t()
            with self.assertRaises(ValueError):
                m._lib.ag_replace(
                    m._handle, a.ctypes.data, 1, b_bad.ctypes.data, 1, c.byref(hits),
                )
            ids = np.array([16, 1], np.uint32)
            offsets = np.array([0, 1, 2], np.uint32)
            out = c.c_double()
            with self.assertRaises(ValueError):
                lib.ag_replace(m._handle, ids.ctypes.data, 1, a.ctypes.data, 1, c.byref(hits))
            with self.assertRaises(ValueError):
                lib.ag_delta_bits(m._handle, ids.ctypes.data, offsets.ctypes.data, 1, 0,
                                  False, False, c.byref(out))
            with self.assertRaises(ValueError):
                lib.ag_bits(m._handle, a.ctypes.data, None, 1, 0, -1, False, None, c.byref(out))
            after = m.train_bits(order='inf', loo=1)
            self.assertAlmostEqual(before, after, places=12)


class TestNumericalStability(unittest.TestCase):
    def test_meta_init_one_step_and_pullback(self):
        spec = importlib.util.spec_from_file_location('meta_init', ROOT / 'tools' / 'meta_init.py')
        meta = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(meta)
        engine = meta.Engine.build()
        assets = ROOT / 'tools' / 'meta'
        recipe = json.loads((assets / 'recipe.json').read_text(encoding='utf-8'))
        seed = np.load(assets / 'seed.npy', allow_pickle=False)
        self.assertEqual(seed.shape, engine.table.shape)
        for name, table in (('seed', seed), ('result', engine.table)):
            digest = hashlib.sha256(table.astype('<u2').tobytes()).hexdigest()
            self.assertEqual(digest, recipe[name + '_sha256'])
        for name, expected in recipe['tokenizers'].items():
            data = gzip.decompress((assets / f'{name}.tsv.gz').read_bytes())
            self.assertEqual(hashlib.sha256(data).hexdigest(), expected)
        for domain in range(1, 4):
            spans = sorted(row[domain] for row in recipe['tasks'].values() if row[domain])
            end = 0
            for a, b, c in spans:
                self.assertTrue(end <= a < b < c)
                end = c
        h = list(range(3, 103))
        docs = [[], [1], h + [1], h + [2], h[3:] + [2], [0, 1] * 42, [0, 1, 0, 2] * 26]
        valid = [h + [2], [0, 1, 2, 0] * 20, [2] * 90]
        orders = [2, 3, 4, 5, 6, 7, 'inf']
        with tempfile.TemporaryDirectory() as td, AnyGram(1).fit(docs) as lm:
            path = Path(td) / 'task.npz'
            x, lens = _pack(docs)
            y, sizes = _pack(valid)
            np.savez(path, train=x, lengths=lens, valid=y, valid_lengths=sizes, vocab_size=lm.vocab_size)
            task = meta.Task(engine, path, 1)
            self.addCleanup(task.close)
            p = engine.start
            losses, grad, fitted = task.evaluate(p, True)
            expected = np.r_[(lm.base_params / np.arange(1, 4)).ravel(), lm.cache_params]
            np.testing.assert_allclose(fitted, expected, atol=1e-12, rtol=0)
            costs = [lm.bits(valid, order=orders, cache=c).mean() for c in (False, True)]
            costs.append(lm.bits(valid, order=1, cache=True))
            np.testing.assert_allclose(losses, np.array(costs) / len(y), atol=1e-11, rtol=0)
            for lo, hi in ((0, 84), (84, 397), (397, 408)):
                direction = np.zeros_like(p)
                direction[lo:hi] = np.cos(np.arange(lo, hi)) * p[lo:hi] * (1 - p[lo:hi])
                step = 1e-5
                a, b = (task.evaluate(p + sign * step * direction, False)[0] for sign in (-1, 1))
                self.assertAlmostEqual((b - a).sum() / (2 * step), grad @ direction, delta=1e-7)

            # At a sign change, use the one-sided derivative selected by calibration.
            for train, valid, vocab, j in (([[0, 1, 1, 2, 0], [1, 2, 1, 0]], [1, 1, 2], 3, 108),
                                            ([[1, 1, 0, 0]], [1, 1, 0], 481, 403)):
                x, lens = _pack(train)
                np.savez(path, train=x, lengths=lens, valid=valid, valid_lengths=[3], vocab_size=vocab)
                branch = meta.Task(engine, path, 1)
                self.addCleanup(branch.close)
                center = np.full_like(p, 0.5)
                if vocab == 3:
                    center[[0, 12, j]] = 0.41, 0.43, 0.8677705925
                    incoming = (0.9999 / 4 + 1e-4 / 3) * (0.41 * 0.43)
                    local = (1 - center[j]) * (1 / 3)
                else:
                    center[j] = 1 - 2 / vocab
                    incoming = 1e-4 * (1 / (vocab * 1e-4))
                    local = (1 - center[j]) / 2
                h = -1e-7 if incoming < local else 1e-7
                loss, grad, _ = branch.evaluate(center, True)
                change = np.zeros_like(p)
                change[j] = h
                near, far = (branch.evaluate(center + scale * change, False)[0] for scale in (0.5, 1))
                slope = (4 * (near - loss) - (far - loss)).sum() / h
                self.assertAlmostEqual(grad[j], slope, delta=2e-6)

            data = dict(train=[0, 1, 0, 1, 1, 3, 1, 2], lengths=[2] * 4, valid=[0, 1, 3],
                        valid_lengths=[3], vocab_size=4)
            for bad in (True, '3', 1.5, 1e-320):
                np.savez(path, **data, valid_bytes=bad)
                with self.assertRaisesRegex(ValueError, 'valid_bytes'):
                    meta.Task(engine, path, 1)
            np.savez(path, **data, valid_bytes=3)
            small = meta.Task(engine, path, 1)
            self.addCleanup(small.close)
            initial = engine.table.copy()
            initial[:3] = 65535, 0, 0
            with mock.patch('builtins.print'):
                _, table = meta.learn(engine, [small], [small], initial, 0, 0.035)
                np.testing.assert_array_equal(table, initial)
                step, table = meta.learn(engine, [small], [small], initial, 8, 0.035)
            self.assertGreater(step, 0)
            self.assertLess(meta.decode(table, engine.eps)[0], 1 - engine.eps[0])
            np.testing.assert_array_equal(table[1:3], initial[1:3])

    def test_tiny_loo_miss_keeps_base_and_cache_credit(self):
        with AnyGram(n_threads=1).fit([[0]], vocab_size=2) as lm:
            pi0 = lm.cache_params[23]
        for n in (1440, 1600):
            docs = [[0] * n + [1], [0] * (n + 2)]
            with AnyGram(n_threads=1).fit(docs, vocab_size=2) as lm:
                self.assertGreater(lm.base_params[-1, 0, 1], 1.998)
                self.assertGreater(lm.cache_params[23], pi0)

    def test_implicit_tail_full_length_and_geometric_credit(self):
        n = 128
        h = list(range(n))
        docs = [h + [n], h + [n + 1]]
        with AnyGram(n_threads=1).fit(docs[:1], vocab_size=n + 2) as lm:
            prior = lm.base_params[:, 0, 0]
        x = prior[-1]
        # Each fold hits the shared prefix and misses the last token at all n depths.
        d = prior[:-1].prod() * (1 - 0.9999 / (n + 1) - 0.0001 / (n + 2))
        k = np.arange(1, n - 6)
        powers = x ** k
        scale = d / (1 - d * powers)
        a = (scale * (1 - powers)).sum()
        b = n - 6 + (scale * (1 - x) * (np.cumsum(k * powers) - k * powers)).sum()
        with AnyGram(n_threads=1).fit(docs, vocab_size=n + 2) as lm:
            gate = lm.base_params[-1, 0, 0]
            self.assertAlmostEqual(gate, (b + x) / (a + b + 1), places=12)
            ratio = lm.ntp(h)[0] / lm.ntp(h[-64:])[0]
            self.assertAlmostEqual(ratio, gate ** (n - 64), places=12)
            full, short = lm.bits([h + [0], h[-64:] + [0]], token_wise=True)
            self.assertAlmostEqual(full[-1] - short[-1], -math.log2(ratio), places=10)

    def test_detect_own_corpus_oob_token_equals_vocab_raises(self):
        with AnyGram(n_threads=2).fit([[], [1, 2]], vocab_size=10) as lm:
            with self.assertRaises(ValueError):
                lm.bits([[10, 1, 2]], loo=1)
        with AnyGram(n_threads=2).fit([[1], [2]], vocab_size=10) as lm:
            with self.assertRaises(ValueError):
                lm.bits([[1, 10, 2]], loo=1)

    def test_reconstruct_p2_sep_prefix_duplicate_doc_loo_parity(self):
        cases = [
            [[1, 2], [1, 2], [3, 1], [1, 4, 5], [1, 4, 6], [7, 1, 4, 8]],
            [[0, 0, 0], [0, 0, 0], [1, 2]] * 3,
            [[0, 1], [2, 3], [0, 1], [2, 3], [0, 1], [2, 4]],
            _sample_docs(seed=93, n_docs=12, vocab=10, min_len=5, max_len=24),
            [list(range(10, 10 + n)) + [0] for n in (63, 64, 65, 128, 128)],
            [[x for k in range(24) for x in [24 + k, *range(k, 24)]], [1, 2, 1, 2], [2, 3]],
        ]
        for docs in cases:
            with AnyGram(n_threads=1).fit(docs) as lm:
                for cache in (False, True):
                    opts = dict(order='inf', cache=cache, loo=1)
                    fast = lm.bits(docs, token_wise=True, **opts)
                    # One extra empty document bypasses the whole-training-corpus shortcut.
                    slow = lm.bits(docs + [[]], token_wise=True, **opts)
                    np.testing.assert_allclose(np.concatenate(fast), np.concatenate(slow), rtol=0, atol=1e-10)
                    self.assertAlmostEqual(lm.train_bits(**opts), np.concatenate(slow).sum(), places=10)

    def test_loo_repeated_pair_blocks_across_sep(self):
        a, b = list(range(512)), list(range(512, 1024))
        docs = [a, b, a, b]
        with AnyGram(n_threads=1).fit(docs, vocab_size=1024) as lm:
            for order in (2, 5, 'inf'):
                fast = lm.bits(docs, order=order, loo=1, token_wise=True)
                slow = lm.bits([a, b], order=order, loo=1, token_wise=True)
                np.testing.assert_allclose(np.concatenate(fast), np.concatenate(slow * 2), rtol=0, atol=1e-10)

    def test_loo_dead_suffix_chain_and_node_index_reuse(self):
        for docs in ([[0] * 4096, [1]], [[0] * 1800, [1] * 4096, [0] * 2, [1]]):
            with AnyGram(n_threads=1).fit(docs, vocab_size=2) as lm:
                fast = lm.bits(docs, loo=1, token_wise=True)
                slow = lm.bits(docs + [[]], loo=1, token_wise=True)
                np.testing.assert_allclose(np.concatenate(fast), np.concatenate(slow), rtol=0, atol=1e-10)
                self.assertAlmostEqual(lm.train_bits(), np.concatenate(slow).sum(), delta=1e-7)

    def test_loo_lightweight_rename(self):
        docs = [[1, 2], [1, 2], [3, 1], [1, 4, 5], [1, 4, 6], [7, 1, 4, 8]]
        with AnyGram(1).fit(docs, vocab_size=10) as lm:
            for cache in (False, True):
                delta = lm.delta_bits([([1], [9]), ([2], [9])], order=3, cache=cache)
                np.testing.assert_allclose(delta, 0.0, atol=1e-10)

    def test_unigram_cache_loo_numerator_and_zero_owner_accuracy(self):
        cases = [
            ([[0] * 100 + [1], [1, 2]], 3, [([0], [1, 2])]),
            ([[0] * 100 + [2], [0, 1]], 3, [([0], [2, 1])]),
        ]
        for docs, V, rules in cases:
            with AnyGram(n_threads=1).fit(docs, vocab_size=V) as lm:
                fast = lm.delta_bits(rules, order=1, cache=True, exact=False)[0]
                exact = lm.delta_bits(rules, order=1, cache=True, exact=True)[0]
                self.assertTrue(np.isfinite(fast) and np.isfinite(exact))
                self.assertEqual(fast < 0.0, exact < 0.0)
                self.assertLess(abs(fast - exact), 15.0)

        docs = [[0], list(range(1, 101))]
        rules = [([0], [0, 1]), ([1], [0, 1])]
        opts = dict(order=1, cache=True)
        with AnyGram(1).fit(docs, 101) as single, AnyGram(2).fit(docs, 101) as multi:
            fast = single.delta_bits(rules, **opts)
            self.assertGreater(fast[0], 0.0)
            np.testing.assert_allclose(fast, single.delta_bits(rules, exact=True, **opts), atol=0.05)
            np.testing.assert_allclose(fast, multi.delta_bits(rules, **opts), rtol=0, atol=1e-10)

    def test_cache_match_history_and_split_octaves(self):
        rare = [0, 5, 3, 0, 1] + [4, 0, 1] * 512 + [3, 0, 1]
        # The second 3 gives the depth-one row two followers; the pure-hit formula below no longer applies.
        with AnyGram(1).fit([[0, 1, 0, 1]], vocab_size=10) as m:
            rules = [([1], [1, 2, 3, 4, 3, 5]), ([1], [1, 2, 4, 3, 3, 5])]
            np.testing.assert_allclose(m.delta_bits(rules, cache=True), _fixed_deltas(m, rules, order=16, cache=True),
                                       atol=1e-10, rtol=0)

        cases = [
            (rare, [0, 1], [2, 6, 7, 2, 8, 9], 0),
            (rare, [0, 1], [2, 6, 7, 8, 7, 9], 2),
        ]
        for doc, src, dst, j in cases:
            # Swapping two fresh symbols cancels every cost except these two predictions.
            other = dst.copy()
            other[j], other[j + 1] = dst[j + 1], dst[j]
            with AnyGram(1).fit([doc], vocab_size=10) as m:
                a, b = m.delta_bits([(src, dst), (src, other)], cache=True, exact=False)
                gates = m.cache_params

            base = 1.0 / 10
            history, prefix = Counter(), Counter()
            buf = bytes(doc)
            expected = 0.0
            i = 0
            while i < len(doc):
                if doc[i:i + len(src)] != src:
                    prefix[doc[i]] += 1
                    i += 1
                    continue
                for k in (j, j + 1):
                    # All nonempty suffix rows are pure hits. Gate once per support and octave.
                    keep, previous = 1.0, None
                    for depth in range(1, i + k + 1):
                        count = history[buf[i - max(0, depth - k):i]]
                        if not count:
                            break
                        band = (depth - 1).bit_length()
                        if (count, band) != previous:
                            bucket = sum(count > limit for limit in (1, 2, 5))
                            keep *= gates[29 + min(4, band) * 56 + bucket]
                            previous = (count, band)
                    for seq, sign in ((dst, 1), (other, -1)):
                        counts = prefix.copy()
                        counts.update(seq[:k])
                        z, u, c = sum(counts.values()), len(counts), counts[seq[k]]
                        ratio = (z - u) / (u + 4)
                        ub = int(z > u) + sum(ratio >= limit for limit in (0.25, 1, 4, 16))
                        local = (c > 0) / u
                        if ub:
                            local += gates[23 + ub] * (max(c - 1, 0) / (z - u) - local)
                        p = gates[ub] * base + (1 - gates[ub]) * local
                        expected -= sign * math.log2(keep * p + (1 - keep))
                for d in range(i + 1):
                    history[buf[i - d:i]] += 1
                prefix.update(dst)
                i += len(src)
            self.assertAlmostEqual(a - b, expected, places=9, msg=(src, dst))

    def test_cache_bridge_self_containing_rule_finite_and_stable(self):
        docs = [
            [1, 2, 3, 1, 2, 3, 4, 1, 2, 3, 5, 1, 2, 3],
            [2, 3, 1, 2, 3, 4, 2, 3, 1, 2, 3, 5],
            [1, 3, 2, 1, 3, 2, 4, 5, 1, 2, 3],
        ]
        rules = [([1], [2, 1]), ([1], [1, 3]), ([2], [3, 2, 4])]
        with AnyGram(n_threads=2).fit(docs, vocab_size=8) as lm:
            g1 = lm.delta_bits(rules, order='inf', cache=True, exact=False)
            self.assertTrue(np.all(np.isfinite(g1)))
            for i, r in enumerate(rules):
                gs = lm.delta_bits([r], order='inf', cache=True, exact=False)[0]
                self.assertAlmostEqual(g1[i], gs, places=10)

    def test_repetitive_corpus_and_long_prefix_sampling(self):
        docs = [[0] * 200 for _ in range(50)] + [[0] * 199 + [1] for _ in range(50)]
        with AnyGram(n_threads=2).fit(docs, vocab_size=4) as lm:
            bp = lm.base_params
            cp = lm.cache_params
            self.assertTrue(np.all(np.isfinite(bp)) and np.all((bp > 0) & (bp < 3)))
            self.assertTrue(np.all(np.isfinite(cp)) and np.all((cp > 0) & (cp < 1)))
            for cache in (False, True):
                probs = lm.ntp([0] * 40, order='inf', cache=cache)
                self.assertAlmostEqual(float(probs.sum()), 1.0, places=12)
                self.assertTrue(np.all(probs > 0.0))

        prefix = [0] * 4000
        with AnyGram(n_threads=1).fit([prefix + [0] * 3], vocab_size=2) as lm:
            short = prefix[:512]
            log_p = math.log(lm.ntp(short)[1])
            log_keep = math.log(lm.base_params[-1, 0, 1] / 2)
            normal = len(short) + int((math.log(np.finfo(float).tiny) - log_p) / log_keep)
            self.assertLess(len(short), normal)
            self.assertLess(normal, len(prefix))
            expected = math.exp(log_p + (normal - len(short)) * log_keep)
            self.assertAlmostEqual(lm.ntp(prefix[:normal])[1] / expected, 1.0, places=8)
            floor = np.nextafter(0.0, 1.0)
            for n in (normal + 1, 1500, len(prefix)):
                expected = max(floor, math.exp(log_p + (n - len(short)) * log_keep))
                self.assertAlmostEqual(lm.ntp(prefix[:n])[1] / expected, 1.0, places=8)
            self.assertEqual(lm.ntp(prefix)[1], floor)

            def draws(ctx, temp):
                return [lm.gen(ctx, max_tokens=1, temperature=temp, seed=s)[0] for s in range(32)]

            long_log_p = log_p + (len(prefix) - len(short)) * log_keep
            hot = draws(prefix, 1000.0)
            self.assertEqual(set(hot), {0, 1})
            self.assertEqual(hot, draws(short, 1000.0 * log_p / long_log_p))


if __name__ == '__main__':
    unittest.main(verbosity=2)
