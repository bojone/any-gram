"""All-order LOO-MLE language model on an editable corpus."""

from array import array
from collections.abc import Iterable
import ctypes as c
import math
import os
from pathlib import Path
import secrets
import tempfile
import threading
import weakref

import numpy as np

from ._binding import Handle, Index, Real, Size, library

MAX_VOCAB = 2**23 - 1
_UINT32_MAX = 2**32 - 1
_BASE_PARAMS_SHAPE = (7, 4, 3)
_CACHE_PARAMS = 16
_CLS_PARAMS = 24


def _verified_library():
    lib = library()
    n_base = int(lib.ag_num_base_params())
    n_cache = int(lib.ag_num_cache_params())
    n_cls = int(lib.ag_num_cls_params())
    expected_base = math.prod(_BASE_PARAMS_SHAPE)
    if n_base != expected_base or n_cache != _CACHE_PARAMS or n_cls != _CLS_PARAMS:
        raise RuntimeError(
            f'ABI parameter mismatch: C++ ({n_base}, {n_cache}, {n_cls}) '
            f'!= Python ({expected_base}, {_CACHE_PARAMS}, {_CLS_PARAMS})'
        )
    return lib


def _bool_flag(value, name):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise ValueError(f'{name} must be a bool, got {value!r}')


def _positive(value, name, maximum):
    if (
        isinstance(value, (int, np.integer))
        and not isinstance(value, (bool, np.bool_))
        and 1 <= int(value) <= maximum
    ):
        return int(value)
    raise ValueError(f'{name} must be an integer in [1, {maximum}], got {value!r}')


def _is_order_seq(order):
    return isinstance(order, Iterable) and not isinstance(order, (str, bytes))


def _order(n):
    if (
        n is None
        or (isinstance(n, str) and n.lower() in ('inf', 'infinity'))
        or (isinstance(n, (float, np.floating)) and n == math.inf)
    ):
        return 0
    if (
        isinstance(n, (int, np.integer))
        and not isinstance(n, (bool, np.bool_))
        and 1 <= int(n) <= 2**31 - 1
    ):
        return int(n)
    raise ValueError(
        f"order must be an integer in [1, {2**31 - 1}], 'inf', or None, got {n!r}"
    )


def _single_order(order, caller):
    if _is_order_seq(order):
        raise ValueError(f'{caller} requires a single order, not a sequence')
    return _order(order)


def _loo(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise ValueError(
        f'loo must be True (exact document exclusion) or False (full corpus), got {value!r}'
    )


def _ids(values, limit=MAX_VOCAB, max_len=None):
    a = np.asarray(values)
    if a.ndim != 1 or (max_len is not None and a.size > max_len):
        suffix = '' if max_len is None else f' with at most {max_len} entries'
        raise ValueError(f'expected a flat 1D sequence{suffix}')
    if a.size:
        if a.dtype.kind not in 'iu' or int(a.min()) < 0 or int(a.max()) >= limit:
            raise ValueError(f'token ids must be integers in [0, {limit})')
        if a.flags.c_contiguous:
            if a.dtype == np.uint32:
                return a
            if a.dtype == np.int32:
                return a.view(np.uint32)
    return np.ascontiguousarray(a, dtype=np.uint32).reshape(-1)


def _pack(docs):
    """Pack documents into contiguous ``(flat, lens)`` uint32 arrays.

    A 2-tuple of 1D NumPy arrays ``(flat, lens)`` is treated directly as a
    pre-packed corpus representation (using zero-copy views for contiguous
    ``uint32`` / non-negative ``int32`` inputs).
    """
    if (
        isinstance(docs, tuple)
        and len(docs) == 2
        and isinstance(docs[0], np.ndarray)
        and isinstance(docs[1], np.ndarray)
    ):
        x, lens = _ids(docs[0]), _ids(docs[1], _UINT32_MAX + 1)
        if len(x) != int(lens.sum(dtype=np.uint64)):
            raise ValueError('token count must equal the sum of document lengths')
        return x, lens
    if isinstance(docs, (list, tuple)):
        n = len(docs)
        if not n:
            return np.empty(0, np.uint32), np.empty(0, np.uint32)
        if all(isinstance(d, (list, tuple, np.ndarray)) for d in docs):
            lens = np.empty(n, dtype=np.uint32)
            tot = 0
            for i, d in enumerate(docs):
                if isinstance(d, np.ndarray) and d.ndim != 1:
                    raise ValueError('expected a flat 1D sequence')
                ln = len(d)
                if ln > _UINT32_MAX:
                    raise ValueError(
                        'expected a flat sequence with at most 2**32 - 1 entries'
                    )
                lens[i] = ln
                tot += ln
            out = np.empty(tot, dtype=np.uint32)
            pos = 0
            for i, d in enumerate(docs):
                ln = int(lens[i])
                if ln:
                    out[pos:pos + ln] = _ids(d, MAX_VOCAB, _UINT32_MAX)
                    pos += ln
            return out, lens
    flat, lens = bytearray(), array('I')
    for doc in docs:
        ids = _ids(doc, MAX_VOCAB, _UINT32_MAX)
        flat.extend(ids.view(np.uint8))
        lens.append(len(ids))
        # Release views before the iterator reuses or resizes its buffer.
        del ids, doc
    return np.frombuffer(flat, dtype=np.uint32), np.asarray(lens, dtype=np.uint32)


def _prefix(values, vocab):
    if isinstance(values, (str, bytes)):
        raise ValueError('expected a flat 1D sequence of token ids')
    if not isinstance(values, (list, tuple, np.ndarray, range)) and isinstance(values, Iterable):
        values = list(values)
    return _ids(values, vocab, _UINT32_MAX)


def _rule(old, new, vocab):
    a, b = _ids(old, vocab, _UINT32_MAX), _ids(new, MAX_VOCAB, _UINT32_MAX)
    if not len(a) or not len(b):
        raise ValueError('both sides must be nonempty')
    return a, b


def _pack_rules(rules, vocab):
    """Store alternating source and replacement spans in two native buffers."""
    ids, offsets = array('I'), array('I', [0])
    for old, new in rules:
        for part, limit in ((old, vocab), (new, MAX_VOCAB)):
            if (type(part) is np.ndarray and part.ndim == 1
                    and part.dtype.kind in 'iu' and part.size <= 256):
                part = part.tolist()
            if type(part) is list or type(part) is tuple:
                for w in part:
                    if type(w) is not int or not 0 <= w < limit:
                        part = _ids(part, limit, _UINT32_MAX)
                        break
            else:
                part = _ids(part, limit, _UINT32_MAX)
            if not len(part):
                raise ValueError('both sides must be nonempty')
            if len(ids) + len(part) > _UINT32_MAX:
                raise ValueError('packed rules exceed uint32 offset range')
            if isinstance(part, np.ndarray) and ids.itemsize == part.itemsize:
                ids.frombytes(part.view(np.uint8))
            else:
                ids.extend(part)
            offsets.append(len(ids))
    return np.asarray(ids, dtype=np.uint32), np.asarray(offsets, dtype=np.uint32)


def _total_bytes(byte_lens, n_tokens):
    if isinstance(byte_lens, (bool, np.bool_)):
        raise ValueError('invalid original byte count')
    if isinstance(byte_lens, np.ndarray):
        raw = byte_lens
    elif isinstance(byte_lens, Iterable) and not isinstance(byte_lens, (str, bytes)):
        items = list(byte_lens)
        if any(isinstance(v, (bool, np.bool_)) for v in items):
            raise ValueError('invalid original byte count')
        raw = np.asarray(items)
    else:
        raw = np.asarray(byte_lens)
    if raw.dtype == np.bool_ or raw.dtype.kind not in 'iuf':
        raise ValueError('invalid original byte count')
    sizes = np.asarray(raw, dtype=np.float64)
    if np.any(~np.isfinite(sizes)) or np.any(sizes < 0):
        raise ValueError('invalid original byte count')
    size = float(sizes.sum())
    if not math.isfinite(size) or (n_tokens and size == 0.0):
        raise ValueError('invalid original byte count')
    return size


class AnyGram:
    """All-order interpolated LOO-MLE language model over uint32 token IDs.

    Supports any query order from ``1`` up to ``'inf'`` (unbounded context),
    optional online document-prefix cache (``cache=True``), hierarchical
    word-class smoothing (``cls=True``), corpus editing (``replace``),
    deterministic perturbation scoring (``delta_bits`` / ``delta_bpb``),
    next-token distributions (``ntp``), autoregressive generation (``gen``),
    and zero-copy mmap persistence (``save`` / ``load``).

    Parameters
    ----------
    n_threads : int, default 1
        Number of worker threads used for fitting, scoring, and perturbation.
    """

    def __init__(self, n_threads=1):
        self.n_threads = _positive(n_threads, 'n_threads', _UINT32_MAX)
        self._lock = threading.RLock()
        self._lib = _verified_library()
        self._handle = None
        self._release = None
        self._tokens = 0
        self._vocab_size = None

    @property
    def vocab_size(self):
        """Active vocabulary size, or ``None`` before fitting."""
        return self._vocab_size

    @property
    def total_tokens(self):
        """Total number of tokens in the stored training corpus."""
        return self._tokens

    def fit(self, docs, vocab_size=None):
        """Build the suffix index and fit the 84 global LOO-MLE discount parameters.

        ``docs`` may be an iterable of 1D integer sequences or a 2-tuple
        ``(flat, lens)`` of 1D NumPy arrays representing pre-packed documents.
        """
        x, lengths = _pack(docs)
        required = int(x.max()) + 1 if x.size else 0
        if vocab_size is None:
            if not required:
                raise ValueError('vocab_size must be specified when fitting on an empty corpus')
            v = required
        else:
            v = _positive(vocab_size, 'vocab_size', MAX_VOCAB)
            if v < required:
                raise ValueError(
                    f'vocab_size ({v}) must be greater than the maximum token id ({required - 1})'
                )
        with self._lock:
            handle = Handle()
            self._lib.ag_new(
                x.ctypes.data, lengths.ctypes.data, len(lengths), v,
                self.n_threads, c.byref(handle),
            )
            try:
                release = weakref.finalize(self, self._lib.ag_free, handle)
                try:
                    self.free()
                except BaseException:
                    release.detach()
                    raise
                self._handle = handle
                self._release = release
                self._vocab_size, self._tokens = v, len(x)
            except BaseException:
                self._lib.ag_free(handle)
                raise
        return self

    def replace(self, old, new):
        """Apply all left-to-right non-overlapping matches once and return the hit count."""
        with self._lock:
            self._require_model()
            a, b = _rule(old, new, self._vocab_size)
            hits = Size()
            self._lib.ag_replace(
                self._handle, a.ctypes.data, len(a), b.ctypes.data, len(b), c.byref(hits),
            )
            if hits.value:
                self._vocab_size = max(self._vocab_size, int(b.max()) + 1)
                self._tokens += hits.value * (len(b) - len(a))
            return int(hits.value)

    def save(self, path, cache=None, cls=None):
        """Serialize the fitted model atomically to disk in AGMLE1 v4 SectionTable format.

        ``cache`` / ``cls`` control optional sections:
        ``None`` saves each section if already fitted in memory (no extra work),
        ``True`` ensures it is fitted before saving, and ``False`` omits it.
        """
        c_mode = -1 if cache is None else (1 if _bool_flag(cache, 'cache') else 0)
        g_mode = -1 if cls is None else (1 if _bool_flag(cls, 'cls') else 0)
        with self._lock:
            self._require_model()
            dst = Path(path)
            dst.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dst.parent) as folder:
                tmp = Path(folder) / 'model.agm'
                self._lib.ag_save(self._handle, os.fsencode(tmp), c_mode, g_mode)
                tmp.replace(dst)

    @classmethod
    def load(cls, path, n_threads=1, *, verify=False):
        """Zero-copy mmap-load a saved AGMLE1 model (``verify=True`` checks xxHash64)."""
        nt = _positive(n_threads, 'n_threads', _UINT32_MAX)
        verify_flag = _bool_flag(verify, 'verify')
        lib = _verified_library()
        handle = Handle()
        vocab, tokens = Index(), Size()
        lib.ag_load(
            os.fsencode(Path(path)), nt, verify_flag,
            c.byref(handle), c.byref(vocab), c.byref(tokens),
        )
        try:
            obj = cls.__new__(cls)
            obj._lock = threading.RLock()
            obj._lib = lib
            obj._handle = handle
            obj._vocab_size = int(vocab.value)
            obj._tokens = int(tokens.value)
            obj.n_threads = nt
            obj._release = weakref.finalize(obj, lib.ag_free, handle)
            return obj
        except BaseException:
            lib.ag_free(handle)
            raise

    def free(self):
        """Release all native memory and mmap resources held by this model."""
        with self._lock:
            if self._handle:
                self._release()
                self._handle = None
                self._release = None
                self._vocab_size = None
                self._tokens = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.free()

    def __repr__(self):
        with self._lock:
            if self._handle:
                state = f'vocab_size={self._vocab_size}, total_tokens={self._tokens}'
            else:
                state = 'unfitted'
            return f'AnyGram({state})'

    def _require_model(self):
        if not self._handle:
            raise RuntimeError('fit the model first')

    @property
    def base_params(self):
        """Learned 84-parameter LOO-MLE base discounts with shape ``(7, 4, 3)``."""
        with self._lock:
            self._require_model()
            out = np.empty(_BASE_PARAMS_SHAPE, dtype=np.float64)
            self._lib.ag_base_params(self._handle, out.ctypes.data)
            return out

    @property
    def cache_params(self):
        """Learned 16-parameter LOO-MLE prefix-cache weights (lazily fitted on first access)."""
        with self._lock:
            self._require_model()
            out = np.empty(_CACHE_PARAMS, dtype=np.float64)
            self._lib.ag_cache_params(self._handle, out.ctypes.data)
            return out

    @property
    def cls_params(self):
        """Learned 24-parameter LOO-MLE word-class weights (lazily fitted on first access)."""
        with self._lock:
            self._require_model()
            out = np.empty(_CLS_PARAMS, dtype=np.float64)
            self._lib.ag_cls_params(self._handle, out.ctypes.data)
            return out

    @property
    def cls_labels(self):
        """Deterministic hierarchical 256->64 word-class label per token ID (lazily fitted)."""
        with self._lock:
            self._require_model()
            out = np.empty(self._vocab_size, dtype=np.uint8)
            self._lib.ag_cls_labels(self._handle, out.ctypes.data)
            return out

    def _eval_bits(self, packed, order, loo, cache, cls, output=None):
        drop = _loo(loo)
        use_cache = _bool_flag(cache, 'cache')
        use_cls = _bool_flag(cls, 'cls')
        multi = _is_order_seq(order)
        if output is not None and multi:
            raise ValueError('token_wise=True requires a single order, not a sequence')
        if multi:
            orders = [_order(k) for k in order]
            if not orders:
                raise ValueError('at least one order is required')
        else:
            single_k = _order(order)
        with self._lock:
            self._require_model()
            words, lengths, n = None, None, 0
            if packed is not None:
                x, sizes = packed
                if not len(x):
                    return np.zeros(len(orders), dtype=np.float64) if multi else 0.0
                words, lengths, n = x.ctypes.data, sizes.ctypes.data, len(sizes)
                if multi:
                    longest = int(sizes.max())
                    orders = [k if k <= longest else 0 for k in orders]

            def run_k(k):
                total = Real()
                out_ptr = None if output is None else output.ctypes.data
                self._lib.ag_bits(
                    self._handle, words, lengths, n, k, drop,
                    use_cache, use_cls, out_ptr, c.byref(total),
                )
                return float(total.value)

            if multi:
                by_order = {k: run_k(k) for k in dict.fromkeys(orders)}
                return np.asarray([by_order[k] for k in orders], dtype=np.float64)
            return run_k(single_k)

    def bits(self, docs, order='inf', loo=False, cache=False, cls=False, token_wise=False):
        """Total bits (float or 1D array for order sequences), or per-token bits if ``token_wise``.

        ``docs`` may be an iterable of 1D sequences or a packed ``(flat, lens)`` 2-tuple.
        """
        tw = _bool_flag(token_wise, 'token_wise')
        x, lens = _pack(docs)
        if tw:
            values = np.empty(len(x), dtype=np.float64)
            self._eval_bits((x, lens), order, loo, cache, cls, output=values)
            return np.split(values, lens.cumsum()[:-1].astype(np.intp)) if len(lens) else []
        return self._eval_bits((x, lens), order, loo, cache, cls)

    def train_bits(self, order='inf', loo=True, cache=False, cls=False):
        """Total bits on the stored training corpus (excluding each document by default)."""
        return self._eval_bits(None, order, loo, cache, cls)

    def bpb(self, docs, byte_lens, order='inf', loo=False, cache=False, cls=False):
        """Bits per byte on ``docs`` (float or 1D array matching order sequences)."""
        x, lens = _pack(docs)
        size = _total_bytes(byte_lens, len(x))
        b = self._eval_bits((x, lens), order, loo, cache, cls)
        if not size:
            return b
        return (b / size) if isinstance(b, np.ndarray) else float(b / size)

    def train_bpb(self, byte_lens, order='inf', loo=True, cache=False, cls=False):
        """Training bits per byte (float or 1D array matching order sequences)."""
        with self._lock:
            self._require_model()
            size = _total_bytes(byte_lens, self._tokens)
            b = self._eval_bits(None, order, loo, cache, cls)
        if not size:
            return b
        return (b / size) if isinstance(b, np.ndarray) else float(b / size)

    def ppl(self, docs, order='inf', loo=False, cache=False, cls=False):
        """Perplexity per token: ``2 ** (total_bits / max(n_tokens, 1))``."""
        _single_order(order, 'ppl')
        x, lens = _pack(docs)
        b = self._eval_bits((x, lens), order, loo, cache, cls)
        return float(2.0 ** (b / max(len(x), 1)))

    def delta_bits(self, rules, order='inf', loo=True, cache=False, cls=False, exact=False):
        """Independent bit delta (``after - before``) per rule; negative means fewer bits.

        ``exact=False`` uses a fast estimate for eligible batches and otherwise
        falls back to the warm-start refits requested by ``exact=True``.
        At order one without caching, both modes use the count formula.
        """
        ex_flag = _bool_flag(exact, 'exact')
        use_cache = _bool_flag(cache, 'cache')
        use_cls = _bool_flag(cls, 'cls')
        n = _single_order(order, 'delta_bits')
        drop = _loo(loo)
        with self._lock:
            self._require_model()
            ids, offsets = _pack_rules(rules, self._vocab_size)
            deltas = np.empty(len(offsets) // 2, dtype=np.float64)
            if len(deltas):
                self._lib.ag_delta_bits(
                    self._handle, ids.ctypes.data, offsets.ctypes.data,
                    len(deltas), n, drop, use_cache, use_cls, ex_flag, deltas.ctypes.data,
                )
            return deltas

    def delta_bpb(self, rules, byte_lens, order='inf', loo=True, cache=False, cls=False,
                  exact=False):
        """Independent bits-per-byte delta (``after - before``) per rule; negative is better."""
        _single_order(order, 'delta_bpb')
        with self._lock:
            self._require_model()
            size = _total_bytes(byte_lens, self._tokens)
            db = self.delta_bits(
                rules, order=order, loo=loo, cache=cache, cls=cls, exact=exact,
            )
        return db / size if size else db

    def ntp(self, prefix=(), order='inf', cache=False, cls=False):
        """Return the exact next-token probability distribution ``P(. | prefix)`` as float64[V]."""
        k = _single_order(order, 'ntp')
        use_cache = _bool_flag(cache, 'cache')
        use_cls = _bool_flag(cls, 'cls')
        with self._lock:
            self._require_model()
            pref = _prefix(prefix, self._vocab_size)
            out = np.empty(self._vocab_size, dtype=np.float64)
            pref_ptr = pref.ctypes.data if pref.size else None
            self._lib.ag_next_probs(
                self._handle, pref_ptr, len(pref), k, use_cache, use_cls, out.ctypes.data,
            )
            return out

    def gen(self, prefix=(), max_tokens=64, order='inf', temperature=1.0,
            eos_token=None, seed=None, cache=False, cls=False):
        """Autoregressively sample up to ``max_tokens`` new token IDs given an optional prefix.

        ``temperature=0.0`` selects deterministic greedy decoding (smallest ID on ties).
        Returns only the newly generated token IDs (including ``eos_token`` if encountered).
        """
        k = _single_order(order, 'gen')
        use_cache = _bool_flag(cache, 'cache')
        use_cls = _bool_flag(cls, 'cls')
        if (
            isinstance(max_tokens, (bool, np.bool_))
            or not isinstance(max_tokens, (int, np.integer))
        ):
            raise ValueError(f'max_tokens must be a non-negative integer, got {max_tokens!r}')
        max_tokens = int(max_tokens)
        if max_tokens < 0 or max_tokens > _UINT32_MAX:
            raise ValueError(f'max_tokens must be in [0, {_UINT32_MAX}], got {max_tokens}')
        if (
            isinstance(temperature, (bool, np.bool_))
            or not isinstance(temperature, (int, float, np.number))
        ):
            raise ValueError(
                f'temperature must be a non-negative finite number, got {temperature!r}'
            )
        temp = float(temperature)
        if not (math.isfinite(temp) and temp >= 0.0):
            raise ValueError(
                f'temperature must be a non-negative finite number, got {temperature!r}'
            )
        if eos_token is not None:
            if (
                isinstance(eos_token, (bool, np.bool_))
                or not isinstance(eos_token, (int, np.integer))
            ):
                raise ValueError(f'eos_token must be an integer or None, got {eos_token!r}')
            eos = int(eos_token)
        else:
            eos = -1
        if seed is None:
            seed_u64 = secrets.randbits(64)
        else:
            if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
                raise ValueError(f'seed must be an integer or None, got {seed!r}')
            seed_u64 = int(seed) & ((1 << 64) - 1)
        with self._lock:
            self._require_model()
            if eos_token is not None and not (0 <= eos < self._vocab_size):
                raise ValueError(
                    f'eos_token must be in [0, {self._vocab_size - 1}], got {eos}'
                )
            pref = _prefix(prefix, self._vocab_size)
            if max_tokens == 0:
                return []
            out = np.empty(max_tokens, dtype=np.uint32)
            out_len = Size()
            pref_ptr = pref.ctypes.data if pref.size else None
            self._lib.ag_generate(
                self._handle, pref_ptr, len(pref), max_tokens, k, temp,
                eos, seed_u64, use_cache, use_cls, out.ctypes.data, c.byref(out_len),
            )
            return out[:int(out_len.value)].tolist()
