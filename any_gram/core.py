"""AnyGram: unified any-order Modified Kneser-Ney language model (orders 1..infinity)."""

from __future__ import annotations

import ctypes
import math
import secrets
from pathlib import Path

import numpy as np

from ._binding import get_lib


def _normalize_order(order) -> int:
    if order is None:
        return 0
    if isinstance(order, str):
        if order.lower() in ('inf', 'infinity'):
            return 0
        raise ValueError(f"order must be a positive integer or 'inf', got {order!r}")
    if isinstance(order, bool):
        raise ValueError(f"order must be a positive integer or 'inf', got {order!r}")
    if isinstance(order, float):
        if math.isinf(order) and order > 0:
            return 0
        if not order.is_integer():
            raise ValueError(f"order must be a positive integer or 'inf', got {order!r}")
    order = int(order)
    if order < 1:
        raise ValueError(f"order must be a positive integer or 'inf', got {order}")
    return order


MAX_VOCAB_SIZE = (1 << 23) - 1


def _to_u32(arr, name: str = 'token IDs') -> np.ndarray:
    raw = np.asarray(arr)
    if raw.size:
        if not np.issubdtype(raw.dtype, np.integer):
            raise ValueError(f'{name} must be non-negative integers, got dtype={raw.dtype}.')
        if raw.dtype == np.int32 and raw.flags.c_contiguous and name == 'token IDs':
            return raw.view(np.uint32).ravel()
        if raw.dtype != np.uint32 and (int(raw.min()) < 0 or int(raw.max()) > 0xFFFFFFFF):
            raise ValueError(f'{name} must be integers in [0, 2^32 - 1].')
    return np.asarray(raw, dtype=np.uint32).ravel()


def _pack_docs(docs) -> tuple[np.ndarray, np.ndarray]:
    """Pack an iterable of 1D token-ID sequences (or a (flat, lens) pair) into contiguous buffers."""
    if isinstance(docs, tuple) and len(docs) == 2:
        flat_raw, lens_raw = docs
        flat = np.ascontiguousarray(_to_u32(flat_raw, 'token IDs'))
        lens = np.ascontiguousarray(_to_u32(lens_raw, 'document lengths'))
        if int(lens.sum(dtype=np.int64)) != len(flat):
            raise ValueError(f'sum(lens) ({int(lens.sum(dtype=np.int64))}) must equal '
                             f'len(flat) ({len(flat)}).')
        return flat, lens
    if isinstance(docs, np.ndarray) and docs.ndim == 2:
        lens = np.full(docs.shape[0], docs.shape[1], dtype=np.uint32)
        return np.ascontiguousarray(_to_u32(docs)), lens
    chunks, lens = [], []
    for doc in docs:
        arr = _to_u32(doc)
        chunks.append(arr)
        lens.append(len(arr))
    lens_arr = np.asarray(lens, dtype=np.uint32)
    flat = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint32)
    return np.ascontiguousarray(flat), lens_arr


class AnyGram:
    """Any-order interpolated Modified Kneser-Ney LM over uint32 token IDs.

    Parameters
    ----------
    order : int | str | float | None
        N-gram order ``n >= 1``. Use ``'inf'`` (default; also accepts ``math.inf`` or ``None``) for
        the exact unbounded limit. Finite ``n`` and ``'inf'`` share the same shrinkage-MKN
        definition; ``AnyGram(n)`` converges exactly to ``AnyGram('inf')`` once ``n - 1`` exceeds
        the longest matched history.
    m_prior : float
        Empirical-Bayes prior strength for shrinking per-order Chen & Goodman discounts toward
        the corpus-wide pooled prior (default ``1e5``).
    eps : float
        Additive smoothing for unseen tokens at the unigram base level (default ``1e-4``).
    n_threads : int
        Number of worker threads for fitting and scoring (default ``32``).
    verbose : bool
        Print per-stage fit timings to stderr (default ``False``).
    """

    def __init__(self,
                 order='inf',
                 m_prior: float = 1e5,
                 eps: float = 1e-4,
                 n_threads: int = 32,
                 verbose: bool = False):
        self._order_code = _normalize_order(order)
        self.m_prior = float(m_prior)
        self.eps = float(eps)
        self.n_threads = int(n_threads)
        if not (math.isfinite(self.m_prior) and self.m_prior > 0.0):
            raise ValueError(f'm_prior must be a positive finite number, got {m_prior}')
        if not (math.isfinite(self.eps) and self.eps > 0.0):
            raise ValueError(f'eps must be a positive finite number, got {eps}')
        if self.n_threads < 1:
            raise ValueError(f'n_threads must be >= 1, got {n_threads}')
        self.verbose = bool(verbose)
        self.vocab_size: int | None = None
        self._lib = get_lib()
        self._handle = None

    @property
    def order(self) -> int | str:
        return 'inf' if self._order_code == 0 else self._order_code

    @property
    def global_discount(self) -> tuple[float, float, float]:
        self._check_fitted()
        out = (ctypes.c_double * 3)()
        self._lib.ag_get_global_discount(self._handle, out)
        return (out[0], out[1], out[2])

    def _check_fitted(self):
        if not self._handle:
            raise RuntimeError('AnyGram model is not fitted yet. Call fit() or AnyGram.load().')

    def fit(self, docs, vocab_size: int | None = None, compact: bool = True) -> 'AnyGram':
        flat, lens = _pack_docs(docs)
        if vocab_size is None:
            if len(flat) == 0:
                raise ValueError('vocab_size must be specified when fitting on empty documents.')
            vocab_size = int(flat.max()) + 1
        vocab_size = int(vocab_size)
        if vocab_size < 1 or vocab_size > MAX_VOCAB_SIZE:
            raise ValueError(f'vocab_size must be in [1, {MAX_VOCAB_SIZE}], got {vocab_size}')
        if len(flat) and int(flat.max()) >= vocab_size:
            raise ValueError('token ID exceeds vocab_size - 1')
        self.free()
        fn = self._lib.ag_fit if compact else self._lib.ag_fit_trainer
        self._handle = fn(flat, lens, len(lens), vocab_size, self._order_code, self.m_prior,
                          self.eps, self.n_threads, int(self.verbose))
        if not self._handle:
            raise RuntimeError('ag_fit failed (invalid arguments or token IDs out of range).')
        self.vocab_size = vocab_size
        return self

    def _resolve_query_order(self, order) -> int:
        self._check_fitted()
        q_order = _normalize_order(order)
        if self._order_code >= 1 and ((order is not None and q_order == 0)
                                      or q_order > self._order_code):
            q_label = "'inf'" if q_order == 0 else q_order
            raise ValueError(f"cannot query order={q_label} from a model fitted with "
                             f"order={self.order}; fit with order='inf' to query any order.")
        return q_order

    @staticmethod
    def _check_unit_bound(val: float, name: str, hint: str) -> float:
        if (isinstance(val, bool) or not isinstance(val, (int, float)) or not (-1e308 <= val <= 1.0)
                or (isinstance(val, float) and not math.isfinite(val))):
            raise ValueError(f'{name} must be a finite number <= 1 ({hint}), got {val!r}')
        return float(val)

    @staticmethod
    def _normalize_loo(loo: float) -> float:
        return AnyGram._check_unit_bound(loo, 'loo', 'negative disables LOO, [0, 1] sets threshold')

    @staticmethod
    def _normalize_cache(cache: float) -> float:
        return AnyGram._check_unit_bound(cache, 'cache',
                                         'negative disables cache, [0, 1] sets decay')

    def _score_bits(self,
                    flat: np.ndarray,
                    lens: np.ndarray,
                    order,
                    out: np.ndarray | None,
                    loo: float = -1.0,
                    cache: float = -1.0) -> float:
        q_order = self._resolve_query_order(order)
        loo_thr = self._normalize_loo(loo)
        cache_beta = self._normalize_cache(cache)
        if loo_thr >= 0.0 and self._order_code == 1:
            raise ValueError("loo requires a model fitted with order >= 2 or 'inf'.")
        if len(flat) == 0:
            return 0.0
        out_ptr = out.ctypes.data if out is not None else None
        if cache_beta >= 0.0:
            bits = self._lib.ag_score_cache(self._handle, flat, lens, len(lens), q_order, loo_thr,
                                            cache_beta, self.n_threads, out_ptr)
        elif loo_thr < 0.0:
            bits = self._lib.ag_score(self._handle, flat, lens, len(lens), q_order, self.n_threads,
                                      out_ptr)
        else:
            bits = self._lib.ag_score_loo(self._handle, flat, lens, len(lens), q_order, loo_thr,
                                          self.n_threads, out_ptr)
        if bits < 0:
            raise ValueError('invalid query order or token ID out of vocabulary range.')
        return float(bits)

    def next_probs(self, prefix=(), order=None, cache: float = -1.0) -> np.ndarray:
        """Return the exact next-token probability distribution P(. | prefix) as float64[V]."""
        q_order = self._resolve_query_order(order)
        cache_beta = self._normalize_cache(cache)
        pref = np.ascontiguousarray(_to_u32(prefix, 'prefix token IDs'))
        if pref.size and int(pref.max()) >= self.vocab_size:
            raise ValueError('prefix token ID exceeds vocab_size - 1')
        out = np.empty(self.vocab_size, dtype=np.float64)
        if cache_beta >= 0.0:
            rc = self._lib.ag_next_probs_cache(self._handle, pref, len(pref), q_order, cache_beta,
                                               self.n_threads, out.ctypes.data)
        else:
            rc = self._lib.ag_next_probs(self._handle, pref, len(pref), q_order, self.n_threads,
                                         out.ctypes.data)
        if rc != 0:
            raise ValueError('invalid query order or prefix token ID out of vocabulary range.')
        return out

    def generate(self,
                 prefix=(),
                 max_tokens: int = 64,
                 order=None,
                 temperature: float = 1.0,
                 eos_token: int | None = None,
                 seed: int | None = None,
                 cache: float = -1.0) -> list[int]:
        """Autoregressively sample up to ``max_tokens`` new token IDs given an optional ``prefix``.

        ``temperature=0.0`` selects greedy decoding; returns only the newly generated token IDs
        (including ``eos_token`` if encountered).
        """
        q_order = self._resolve_query_order(order)
        cache_beta = self._normalize_cache(cache)
        max_tokens = int(max_tokens)
        if max_tokens < 0:
            raise ValueError(f'max_tokens must be >= 0, got {max_tokens}')
        temperature = float(temperature)
        if not (math.isfinite(temperature) and temperature >= 0.0):
            raise ValueError(f'temperature must be a non-negative finite number, got {temperature}')
        eos = -1 if eos_token is None else int(eos_token)
        if eos_token is not None and not (0 <= eos < self.vocab_size):
            raise ValueError(f'eos_token must be in [0, {self.vocab_size - 1}], got {eos_token}')
        pref = np.ascontiguousarray(_to_u32(prefix, 'prefix token IDs'))
        if pref.size and int(pref.max()) >= self.vocab_size:
            raise ValueError('prefix token ID exceeds vocab_size - 1')
        if max_tokens == 0:
            return []
        seed_u64 = secrets.randbits(64) if seed is None else (int(seed) & ((1 << 64) - 1))
        out = np.empty(max_tokens, dtype=np.uint32)
        if cache_beta >= 0.0:
            n = self._lib.ag_generate_cache(self._handle, pref, len(pref), max_tokens, q_order,
                                            temperature, eos, seed_u64, cache_beta, self.n_threads,
                                            out)
        else:
            n = self._lib.ag_generate(self._handle, pref, len(pref), max_tokens, q_order,
                                      temperature, eos, seed_u64, self.n_threads, out)
        if n < 0:
            raise RuntimeError('ag_generate failed (invalid arguments or token ID out of range).')
        return out[:n].tolist()

    def scores(self, docs, order=None, loo: float = -1.0, cache: float = -1.0) -> list[np.ndarray]:
        """Return per-token bits (-log2 P) as float64 arrays, one per document (sums to score()[0]).

        Negative ``loo`` (default ``-1.0``) disables LOO. A threshold in ``[0, 1]`` enables
        zero-retrain document-level LOO, deducting the closest training document whenever its
        unique-span coverage reaches ``loo`` (``1`` deducts only 100%-matched training documents;
        ``0`` always deducts the closest matching training document).
        Negative ``cache`` (default ``-1.0``) disables the full-prefix geometric cache; ``cache``
        in ``[0, 1]`` sets its geometric decay factor ``beta`` (``0`` = 1-step recency cache,
        e.g. ``0.995`` recommended, ``1`` = uniform full-prefix cache).
        """
        flat, lens = _pack_docs(docs)
        out = np.zeros(len(flat), dtype=np.float64)
        self._score_bits(flat, lens, order, out, loo=loo, cache=cache)
        offsets = np.concatenate([[0], np.cumsum(lens, dtype=np.int64)])
        return [out[offsets[i]:offsets[i + 1]] for i in range(len(lens))]

    def score(self, docs, order=None, loo: float = -1.0, cache: float = -1.0) -> tuple[float, int]:
        """Return (total_bits, total_tokens) = (-sum log2 p, N_tokens)."""
        flat, lens = _pack_docs(docs)
        return self._score_bits(flat, lens, order, None, loo=loo, cache=cache), int(len(flat))

    def ppl(self, docs, order=None, loo: float = -1.0, cache: float = -1.0) -> float:
        """Perplexity per token: 2 ** (total_bits / total_tokens)."""
        bits, n_tokens = self.score(docs, order=order, loo=loo, cache=cache)
        return float(2.0**(bits / max(n_tokens, 1)))

    def bpb(self, docs, byte_lens, order=None, loo: float = -1.0, cache: float = -1.0) -> float:
        """Bits per byte: total_bits / sum(byte_lens), where byte_lens[i] is doc i's UTF-8 byte length."""
        bits, _ = self.score(docs, order=order, loo=loo, cache=cache)
        return float(bits / max(float(np.sum(byte_lens)), 1.0))

    def score_delete_words(self, docs, splits, order=None, loo: float = 1.0, cache: float = -1.0):
        """First-order perturbation of LOO n-gram NLL when replacing w -> (a_0, ..., a_{k-1}).

        ``splits`` is either an (M, 3) array of ``(w, u, v)`` triples or a sequence of
        ``(w, (a_0, ..., a_{k-1}))`` pairs with ``k >= 2``.
        ``loo`` and ``cache`` follow the same numeric convention as ``score()``: negative disables,
        and ``[0, 1]`` enables (LOO overlap threshold, default ``1.0``; cache decay, default
        ``-1.0``).
        Returns (left_gain, right_gain, counts); total deletion loss is -(left_gain + right_gain).
        """
        flat, lens = _pack_docs(docs)
        q_order = self._resolve_query_order(order)
        loo_thr = self._normalize_loo(loo)
        cache_beta = self._normalize_cache(cache)
        if self._order_code == 1:
            raise ValueError("score_delete_words requires a model fitted with order >= 2 or 'inf'.")
        if isinstance(splits, np.ndarray):
            if splits.ndim != 2 or splits.shape[1] != 3:
                raise ValueError('2D array splits must have shape (M, 3) of (w, u, v) token IDs.')
            if not np.issubdtype(splits.dtype, np.integer):
                raise ValueError('split token IDs must be non-negative integers.')
            arr = _to_u32(splits, 'splits').reshape(-1, 3)
            if arr.size and int(arr.max()) >= self.vocab_size:
                raise ValueError('split token ID exceeds vocab_size - 1')
            n = len(arr)
            cw = np.ascontiguousarray(arr[:, 0])
            stoks = np.ascontiguousarray(arr[:, 1:].ravel())
            soffs = np.arange(0, 2 * n + 1, 2, dtype=np.uint32)
        else:

            def _tok_id(x) -> int:
                if isinstance(x, bool) or not isinstance(x, (int, np.integer)):
                    raise ValueError(f'split token IDs must be non-negative integers, got {x!r}')
                xi = int(x)
                if xi < 0 or xi >= self.vocab_size:
                    raise ValueError(
                        f'split token ID must be in [0, {self.vocab_size - 1}], got {xi}')
                return xi

            cw_list, toks_list, offs_list = [], [], [0]
            for item in splits:
                if len(item) == 3 and not hasattr(item[1], '__len__'):
                    w, seq = _tok_id(item[0]), (_tok_id(item[1]), _tok_id(item[2]))
                elif len(item) == 2 and hasattr(item[1], '__len__'):
                    w, seq = _tok_id(item[0]), tuple(_tok_id(x) for x in item[1])
                else:
                    raise ValueError('each split must be (w, u, v) or (w, (a_0, ..., a_{k-1})).')
                if len(seq) < 2:
                    raise ValueError('each replacement split must have at least 2 tokens.')
                cw_list.append(w)
                toks_list.extend(seq)
                offs_list.append(len(toks_list))
            n = len(cw_list)
            cw = np.asarray(cw_list, dtype=np.uint32)
            stoks = np.asarray(toks_list, dtype=np.uint32)
            soffs = np.asarray(offs_list, dtype=np.uint32)
        lg = np.zeros(n, dtype=np.float64)
        rg = np.zeros(n, dtype=np.float64)
        cc = np.zeros(n, dtype=np.uint64)
        if n == 0:
            return lg, rg, cc
        if cache_beta >= 0.0:
            rc = self._lib.ag_score_delete_words_cache(self._handle, flat, lens, len(lens), cw,
                                                       stoks, soffs, n, q_order, loo_thr,
                                                       cache_beta, self.n_threads, lg, rg, cc)
        else:
            rc = self._lib.ag_score_delete_words(self._handle, flat, lens, len(lens), cw, stoks,
                                                 soffs, n, q_order, loo_thr, self.n_threads, lg, rg,
                                                 cc)
        if rc != 0:
            raise ValueError('ag_score_delete_words failed.')
        return lg, rg, cc

    def save(self, path: str | Path):
        self._check_fitted()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        if self._lib.ag_save(self._handle, str(path).encode('utf-8')) != 0:
            raise IOError(f'failed to save model to {path}')

    @classmethod
    def load(cls, path: str | Path, n_threads: int = 32, unpack: bool = False) -> 'AnyGram':
        """Load an .agm model.

        By default the succinct arrays are mapped read-only via zero-copy ``mmap`` (instant load,
        works even when the model exceeds RAM). Pass ``unpack=True`` to expand them into flat
        arrays in memory for maximum scoring throughput when RAM is ample.
        """
        lib = get_lib()
        handle = lib.ag_load(str(path).encode('utf-8'))
        if not handle:
            raise IOError(f'failed to load any-gram model from {path}')
        if unpack:
            lib.ag_unpack(handle, int(n_threads))
        obj = cls.__new__(cls)
        obj._lib = lib
        obj._handle = handle
        obj._order_code = int(lib.ag_get_order(handle))
        obj.vocab_size = int(lib.ag_get_vocab_size(handle))
        obj.m_prior = float(lib.ag_get_m_prior(handle))
        obj.eps = float(lib.ag_get_eps(handle))
        obj.n_threads = int(n_threads)
        obj.verbose = False
        return obj

    def free(self):
        if getattr(self, '_handle', None):
            self._lib.ag_free(self._handle)
            self._handle = None

    def __enter__(self) -> 'AnyGram':
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.free()

    def __del__(self):
        self.free()

    def __repr__(self):
        ord_s = "'inf'" if self._order_code == 0 else str(self._order_code)
        state = f'vocab_size={self.vocab_size}' if self._handle else 'unfitted'
        return f'AnyGram(order={ord_s}, {state})'
