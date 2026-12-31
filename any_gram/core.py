"""All-order hierarchical gated LOO-MLE language model on an editable corpus."""

from array import array
from collections.abc import Iterable
from contextlib import contextmanager
import ctypes as c
import math
import os
from pathlib import Path
import secrets
import threading
import weakref

import numpy as np

from ._binding import Handle, Index, Real, Size, library

MAX_VOCAB = 2**23 - 1
_UINT32_MAX = 2**32 - 1
_BASE_PARAMS_SHAPE = (7, 4, 3)
_CACHE_PARAMS = 324


def _verified_library():
    lib = library()
    n_base = int(lib.ag_num_base_params())
    n_cache = int(lib.ag_num_cache_params())
    expected_base = math.prod(_BASE_PARAMS_SHAPE)
    if n_base != expected_base or n_cache != _CACHE_PARAMS:
        raise RuntimeError(
            f'ABI parameter mismatch: C++ ({n_base}, {n_cache}) '
            f'!= Python ({expected_base}, {_CACHE_PARAMS})'
        )
    return lib


def _encode_path(path):
    encoded = str(path).encode('utf-8') if os.name == 'nt' else os.fsencode(path)
    if b'\0' in encoded:
        raise ValueError('embedded null byte')
    return encoded


def _bool_flag(value, name):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise ValueError(f'{name} must be a bool, got {value!r}')


def _is_int(value):
    return (isinstance(value, int) and not isinstance(value, bool)) or (
        isinstance(value, np.integer) and value.dtype.kind in 'iu'
    )


def _is_real(value):
    return _is_int(value) or isinstance(value, (float, np.floating))


def _int_arg(value, name, lo=None, hi=None):
    if not _is_int(value):
        raise ValueError(f'{name} must be an integer, got {value!r}')
    v = int(value)
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ValueError(f'{name} must be in [{lo}, {hi}], got {v}')
    return v


def _is_order_seq(order):
    if isinstance(order, np.ndarray):
        return order.ndim > 0
    return isinstance(order, Iterable) and not isinstance(order, (str, bytes))


def _order(n):
    if (
        n is None
        or (isinstance(n, str) and n.lower() in ('inf', 'infinity'))
        or (isinstance(n, (float, np.floating)) and n == math.inf)
    ):
        return 0
    if _is_int(n):
        k = int(n)
        if 1 <= k <= 2**31 - 1:
            return k
    raise ValueError(
        f"order must be an integer in [1, {2**31 - 1}], 'inf', or None, got {n!r}"
    )


def _single_order(order, caller):
    if _is_order_seq(order):
        raise ValueError(f'{caller} requires a single order, not a sequence')
    return _order(order)


def _loo(value):
    if _is_real(value) and -math.inf < value <= 1:
        return -1.0 if value < 0 else float(value)
    raise ValueError(f'loo must be a finite number <= 1, got {value!r}')


def _score_args(order, loo, cache, single=None):
    threshold = _loo(loo)
    use_cache = _bool_flag(cache, 'cache')
    if single is not None:
        order = _single_order(order, single)
    elif _is_order_seq(order):
        order = [_order(k) for k in order]
        if not order:
            raise ValueError('at least one order is required')
    else:
        order = _order(order)
    return order, threshold, use_cache


def _ids(values, limit=MAX_VOCAB, max_len=None):
    if isinstance(values, (list, tuple)):
        types = set(map(type, values))
        if bool in types or np.bool_ in types:
            raise ValueError(f'token ids must be integers in [0, {limit})')
        if types == {int} or (len(types) > 1 and all(map(_is_int, values))):
            try:
                values = array('I', values)
            except OverflowError:
                raise ValueError(f'token ids must be integers in [0, {limit})') from None
    a = np.asarray(values)
    if a.ndim != 1 or (max_len is not None and a.size > max_len):
        suffix = '' if max_len is None else f' with at most {max_len} entries'
        raise ValueError(f'expected a flat 1D sequence{suffix}')
    if a.size and (
        a.dtype.kind not in 'iu'
        or (a.dtype.kind == 'i' and int(a.min()) < 0)
        or int(a.max()) >= limit
    ):
        raise ValueError(f'token ids must be integers in [0, {limit})')
    if a.dtype == np.int32:
        a = a.view(np.uint32)
    a = np.ascontiguousarray(a, dtype=np.uint32)
    return a if a.flags.aligned else a.copy()


def _pack(docs):
    """Pack documents into contiguous ``(flat, lens)`` uint32 arrays.

    A 2-tuple of 1D NumPy arrays ``(flat, lens)`` is treated directly as a
    pre-packed corpus representation. Aligned, C-contiguous ``uint32`` and
    non-negative ``int32`` inputs can be reused, including 2D batches.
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
    if isinstance(docs, np.ndarray) and docs.ndim == 2 and docs.dtype.kind in 'iu':
        n, width = docs.shape
        if width > _UINT32_MAX:
            raise ValueError('expected a flat sequence with at most 2**32 - 1 entries')
        return _ids(np.asarray(docs).reshape(-1)), np.full(n, width, dtype=np.uint32)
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
    flat, lengths = bytearray(), array('I')
    for doc in docs:
        part = _ids(doc, MAX_VOCAB, _UINT32_MAX)
        flat.extend(part.view(np.uint8))
        lengths.append(len(part))
        del doc, part  # Allow the iterator to resize its buffer on the next yield.
    return np.frombuffer(flat, dtype=np.uint32), np.asarray(lengths, dtype=np.uint32)


def _prefix(values, vocab):
    if not isinstance(values, (list, tuple, np.ndarray, range, str, bytes)) and isinstance(values, Iterable):
        values = list(values)
    return _ids(values, vocab, _UINT32_MAX)


def _rule(old, new, vocab):
    return _ids(old, vocab, _UINT32_MAX), _ids(new, MAX_VOCAB, _UINT32_MAX)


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
        del old, new, part  # Release borrowed buffers before advancing the iterator.
    return np.asarray(ids, dtype=np.uint32), np.asarray(offsets, dtype=np.uint32)


def _total_bytes(byte_lens, n_tokens):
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
    optional online document-prefix caching (``cache=True``), corpus editing (``replace``),
    sampling-free perturbation scoring (``delta_bits`` / ``delta_bpb``),
    next-token distributions (``ntp``), autoregressive generation (``gen``),
    and zero-copy mmap persistence (``save`` / ``load``).

    Parameters
    ----------
    n_threads : int, default 1
        Number of worker threads used for fitting, scoring, and perturbation.
    """

    def __init__(self, n_threads=1):
        self._lock = threading.RLock()
        self._handle = None
        self.n_threads = n_threads
        self._lib = _verified_library()
        self._release = None
        self._tokens = 0
        self._vocab_size = None

    @property
    def n_threads(self):
        """Worker limit for subsequent operations, capped at 256."""
        with self._lock:
            return self._n_threads

    @n_threads.setter
    def n_threads(self, value):
        value = min(_int_arg(value, 'n_threads', 1, _UINT32_MAX), 256)
        with self._lock:
            if self._handle:
                self._lib.ag_set_threads(self._handle, value)
            self._n_threads = value

    @property
    def vocab_size(self):
        """Active vocabulary size, or ``None`` before fitting."""
        return self._vocab_size

    @property
    def total_tokens(self):
        """Total number of tokens in the stored training corpus."""
        return self._tokens

    @contextmanager
    def _new_model(self, vocab=0, tokens=0):
        handle, vocab, tokens = Handle(), Index(vocab), Size(tokens)
        release = weakref.finalize(self, self._lib.ag_free, handle)
        try:
            yield handle, vocab, tokens
            if not handle:
                raise RuntimeError('native call returned a null model handle')
        except BaseException:
            if handle:
                release()
            else:
                release.detach()
            raise
        previous = self._release
        self._handle, self._release = handle, release
        self._vocab_size, self._tokens = vocab.value, tokens.value
        if previous is not None:
            previous()

    def fit(self, docs, vocab_size=None):
        """Build the suffix index and calibrate 408 gates in one leave-one-document-out pass.

        The 84 base discounts and 313 higher-order cache gates share the unbounded-order
        objective. The 11 unigram cache gates use the order-one objective.
        ``docs`` may be an iterable of 1D integer sequences or a 2-tuple
        ``(flat, lens)`` of 1D NumPy arrays representing pre-packed documents.
        """
        v = None if vocab_size is None else _int_arg(vocab_size, 'vocab_size', 1, MAX_VOCAB)
        x, lengths = _pack(docs)
        required = int(x.max()) + 1 if x.size else 0
        if v is None:
            if not required:
                raise ValueError('vocab_size must be specified when fitting on an empty corpus')
            v = required
        elif v < required:
            raise ValueError(
                f'vocab_size ({v}) must be greater than the maximum token id ({required - 1})'
            )
        with self._lock, self._new_model(v, len(x)) as (handle, _, _):
            self._lib.ag_new(
                x.ctypes.data, lengths.ctypes.data, len(lengths), v,
                self.n_threads, c.byref(handle),
            )
        return self

    def replace(self, old, new):
        """Apply all left-to-right non-overlapping matches once and return the hit count."""
        with self._lock:
            self._require_model()
            a, b = _rule(old, new, self._vocab_size)
            vocab = max(self._vocab_size, int(b.max(initial=0)) + 1)
            delta = len(b) - len(a)
            hits = Size()
            try:
                self._lib.ag_replace(
                    self._handle, a.ctypes.data, len(a), b.ctypes.data, len(b), c.byref(hits),
                )
            finally:
                if hits.value:
                    self._vocab_size = vocab
                    self._tokens += hits.value * delta
            return int(hits.value)

    def save(self, path):
        """Atomically save the index, training corpus and all 408 calibrated gates in ANYGRAM2 format."""
        with self._lock:
            self._require_model()
            dst = Path(path)
            encoded = _encode_path(dst)
            dst.parent.mkdir(parents=True, exist_ok=True)
            self._lib.ag_save(self._handle, encoded)

    @classmethod
    def load(cls, path, n_threads=1, *, verify=False):
        """Zero-copy mmap-load a saved ANYGRAM2 model (``verify=True`` checks xxHash64)."""
        verify_flag = _bool_flag(verify, 'verify')
        encoded = _encode_path(Path(path))
        obj = cls.__new__(cls)
        AnyGram.__init__(obj, n_threads)
        with obj._new_model() as (handle, vocab, tokens):
            obj._lib.ag_load(
                encoded, obj.n_threads, verify_flag,
                c.byref(handle), c.byref(vocab), c.byref(tokens),
            )
        return obj

    def free(self):
        """Release all native memory and mmap resources held by this model."""
        with self._lock:
            release = self._release
            if release is not None:
                self._handle = None
                self._release = None
                self._vocab_size = None
                self._tokens = 0
                release()

    def __copy__(self):
        raise TypeError('AnyGram instances cannot be copied')

    def __deepcopy__(self, memo):
        raise TypeError('AnyGram instances cannot be copied')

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

    def _read_array(self, c_fn, shape):
        with self._lock:
            self._require_model()
            out = np.empty(shape, dtype=np.float64)
            c_fn(self._handle, out.ctypes.data)
            return out

    @property
    def base_params(self):
        """Calibrated 84-parameter base discounts with shape ``(7, 4, 3)``."""
        return self._read_array(self._lib.ag_base_params, _BASE_PARAMS_SHAPE)

    @property
    def cache_params(self):
        """Calibrated 324-parameter prefix-cache gate probabilities (313 higher-order + 11 order-1)."""
        return self._read_array(self._lib.ag_cache_params, _CACHE_PARAMS)

    def _eval_bits(self, packed, orders, threshold, use_cache, output=None):
        multi = isinstance(orders, list)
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
                    self._handle, words, lengths, n, k, threshold,
                    use_cache, out_ptr, c.byref(total),
                )
                return float(total.value)

            if multi:
                by_order = {k: run_k(k) for k in dict.fromkeys(orders)}
                return np.asarray([by_order[k] for k in orders], dtype=np.float64)
            return run_k(orders)

    def bits(self, docs, order='inf', loo=-1, cache=False, token_wise=False):
        """Total bits (float or 1D array for order sequences), or per-token bits if ``token_wise``.

        ``docs`` may be an iterable of 1D sequences or a packed ``(flat, lens)`` 2-tuple.
        Negative ``loo`` uses all counts. A threshold in [0, 1] excludes one exact training
        copy or, failing that, the best document with positive unique-span coverage
        at least ``loo``. Ties go to the earliest training document.
        """
        tw = _bool_flag(token_wise, 'token_wise')
        args = _score_args(order, loo, cache, 'token_wise=True' if tw else None)
        x, lens = _pack(docs)
        if tw:
            values = np.empty(len(x), dtype=np.float64)
            self._eval_bits((x, lens), *args, output=values)
            return np.split(values, lens.cumsum()[:-1].astype(np.intp)) if len(lens) else []
        return self._eval_bits((x, lens), *args)

    def train_bits(self, order='inf', loo=1, cache=False):
        """Total bits on the stored corpus. All nonnegative thresholds exclude each document in turn."""
        return self._eval_bits(None, *_score_args(order, loo, cache))

    @staticmethod
    def _scale_bpb(bits_val, size):
        if not size:
            return bits_val
        return (bits_val / size) if isinstance(bits_val, np.ndarray) else float(bits_val / size)

    def bpb(self, docs, byte_lens, order='inf', loo=-1, cache=False):
        """Bits per byte on ``docs`` (float or 1D array matching order sequences)."""
        args = _score_args(order, loo, cache)
        x, lens = _pack(docs)
        size = _total_bytes(byte_lens, len(x))
        return self._scale_bpb(self._eval_bits((x, lens), *args), size)

    def train_bpb(self, byte_lens, order='inf', loo=1, cache=False):
        """Training bits per byte (float or 1D array matching order sequences)."""
        args = _score_args(order, loo, cache)
        with self._lock:
            self._require_model()
            size = _total_bytes(byte_lens, self._tokens)
            return self._scale_bpb(self._eval_bits(None, *args), size)

    def ppl(self, docs, order='inf', loo=-1, cache=False):
        """Perplexity per token: ``2 ** (total_bits / max(n_tokens, 1))``."""
        args = _score_args(order, loo, cache, 'ppl')
        x, lens = _pack(docs)
        b = self._eval_bits((x, lens), *args)
        return float(2.0 ** (b / max(len(x), 1)))

    def delta_bits(self, rules, order='inf', cache=False, exact=False):
        """Leave-one-document-out bit delta (``after - before``) per independent rule.

        Each side excludes the document being scored from its own training counts.
        Negative values mean fewer bits.

        ``exact=False`` keeps the original gates at every order, even when a
        rule adds new IDs. Eligible rules share a scan to estimate their deltas;
        ineligible or flagged rules get a full recount. At finite orders a single
        rule or a small batch also gets a full recount. At unbounded order even
        a single rule can yield an estimate.

        ``exact=True`` refits from the built-in prior modes on each edited corpus.
        Order one always uses a full count. Without caching, its smoothed empirical
        distribution gives the same delta in both modes.

        Parallel reductions can introduce small floating-point differences.
        """
        with self._lock:
            self._require_model()
            return self._delta_bits(rules, order, cache, exact, 'delta_bits')

    def _delta_bits(self, rules, order, cache, exact, caller):
        order = _single_order(order, caller)
        use_cache = _bool_flag(cache, 'cache')
        exact = _bool_flag(exact, 'exact')
        ids, offsets = _pack_rules(rules, self._vocab_size)
        deltas = np.empty(len(offsets) // 2, dtype=np.float64)
        if len(deltas):
            self._lib.ag_delta_bits(
                self._handle, ids.ctypes.data, offsets.ctypes.data,
                len(deltas), order, use_cache, exact, deltas.ctypes.data,
            )
        return deltas

    def delta_bpb(self, rules, byte_lens, order='inf', cache=False, exact=False):
        """Leave-one-document-out bit delta per rule divided by the original byte count."""
        with self._lock:
            self._require_model()
            size = _total_bytes(byte_lens, self._tokens)
            db = self._delta_bits(rules, order, cache, exact, 'delta_bpb')
        return self._scale_bpb(db, size)

    def ntp(self, prefix=(), order='inf', cache=False):
        """Return the exact next-token probability distribution ``P(. | prefix)`` as float64[V]."""
        k = _single_order(order, 'ntp')
        use_cache = _bool_flag(cache, 'cache')
        with self._lock:
            self._require_model()
            pref = _prefix(prefix, self._vocab_size)
            out = np.empty(self._vocab_size, dtype=np.float64)
            pref_ptr = pref.ctypes.data if pref.size else None
            self._lib.ag_next_probs(
                self._handle, pref_ptr, len(pref), k, use_cache, out.ctypes.data,
            )
            return out

    def gen(self, prefix=(), max_tokens=64, order='inf', temperature=1.0,
            eos_token=None, seed=None, cache=False):
        """Autoregressively sample up to ``max_tokens`` new token IDs given an optional prefix.

        ``temperature=0.0`` selects deterministic greedy decoding (smallest ID on ties).
        Returns only the newly generated token IDs (including ``eos_token`` if encountered).
        """
        k = _single_order(order, 'gen')
        use_cache = _bool_flag(cache, 'cache')
        max_tokens = _int_arg(max_tokens, 'max_tokens', 0, _UINT32_MAX)
        try:
            temp = float(temperature) if _is_real(temperature) and temperature >= 0 else math.nan
        except OverflowError:
            temp = math.inf
        if not math.isfinite(temp):
            raise ValueError(
                f'temperature must be a non-negative finite number, got {temperature!r}'
            )
        eos = -1 if eos_token is None else _int_arg(eos_token, 'eos_token')
        seed_u64 = secrets.randbits(64) if seed is None else (_int_arg(seed, 'seed') & ((1 << 64) - 1))
        with self._lock:
            self._require_model()
            if eos_token is not None and not (0 <= eos < self._vocab_size):
                raise ValueError(
                    f'eos_token must be in [0, {self._vocab_size - 1}], got {eos}'
                )
            pref = _prefix(prefix, self._vocab_size)
            if max_tokens == 0:
                return []
            if len(pref) + max_tokens >= _UINT32_MAX:
                raise ValueError('sequence length exceeds uint32_t limit')
            out = np.empty(max_tokens, dtype=np.uint32)
            out_len = Size()
            pref_ptr = pref.ctypes.data if pref.size else None
            self._lib.ag_generate(
                self._handle, pref_ptr, len(pref), max_tokens, k, temp,
                eos, seed_u64, use_cache, out.ctypes.data, c.byref(out_len),
            )
            return out[:int(out_len.value)].tolist()
