"""Minimal ctypes binding for the C++17 any-gram engine.

Prefers the prebuilt ``any_gram._core`` extension (installed via pip / setup.py);
falls back to compiling ``_core.cpp`` on the fly when running from a source checkout.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

import numpy as np

SRC_PATH = Path(__file__).resolve().parent / '_core.cpp'
U32P = np.ctypeslib.ndpointer(dtype=np.uint32, flags='C_CONTIGUOUS')


def _prebuilt_path() -> Path | None:
    pkg_dir = SRC_PATH.parent
    ext_suffix = sysconfig.get_config_var('EXT_SUFFIX')
    candidates = [pkg_dir / f'_core{ext_suffix}'] if ext_suffix else []
    candidates += sorted(pkg_dir.glob('_core*.so')) + sorted(pkg_dir.glob('_core*.pyd'))
    # pip refreshes mtimes in extraction order on wheel install; only rebuild on mtime in git checkouts.
    in_source_tree = (pkg_dir.parent / '.git').exists()
    for p in candidates:
        if p.exists() and (not in_source_tree or p.stat().st_mtime >= SRC_PATH.stat().st_mtime):
            return p
    return None


def _compile_fallback() -> Path:
    pkg_dir = SRC_PATH.parent
    ext = '.pyd' if sys.platform == 'win32' else '.so'
    target_dir = pkg_dir if os.access(pkg_dir, os.W_OK) else Path(tempfile.gettempdir())
    uid = os.getuid() if hasattr(os, 'getuid') else 0
    target = target_dir / f'_any_gram_core_{uid}{ext}'
    if target.exists() and target.stat().st_mtime >= SRC_PATH.stat().st_mtime:
        return target
    tmp = target.with_name(f'{target.stem}_{os.getpid()}{ext}')
    try:
        if sys.platform == 'win32':
            subprocess.run(['cl', '/O2', '/std:c++17', '/EHsc', '/LD',
                            str(SRC_PATH), f'/Fe:{tmp}'],
                           check=True)
        else:
            cxx = os.environ.get('CXX') or shutil.which('g++') or shutil.which('clang++')
            if not cxx:
                raise RuntimeError(
                    'No C++17 compiler found. Install g++/clang++ or run `pip install any-gram`.')
            subprocess.run([
                cxx, '-O3', '-std=c++17', '-Wall', '-shared', '-fPIC', '-pthread',
                str(SRC_PATH), '-o',
                str(tmp)
            ],
                           check=True)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()
    return target


def load_lib() -> ctypes.CDLL:
    so_path = _prebuilt_path() or _compile_fallback()
    lib = ctypes.CDLL(str(so_path))
    lib.ag_fit.argtypes = [
        U32P, U32P, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int32, ctypes.c_double,
        ctypes.c_double, ctypes.c_int, ctypes.c_int
    ]
    lib.ag_fit.restype = ctypes.c_void_p
    lib.ag_fit_trainer.argtypes = [
        U32P, U32P, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int32, ctypes.c_double,
        ctypes.c_double, ctypes.c_int, ctypes.c_int
    ]
    lib.ag_fit_trainer.restype = ctypes.c_void_p
    lib.ag_score_delete_words.argtypes = [
        ctypes.c_void_p,
        U32P,
        U32P,
        ctypes.c_size_t,
        U32P,
        U32P,
        U32P,
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_int,
        np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(dtype=np.uint64, flags='C_CONTIGUOUS'),
    ]
    lib.ag_score_delete_words.restype = ctypes.c_int
    lib.ag_score_delete_words_cache.argtypes = [
        ctypes.c_void_p,
        U32P,
        U32P,
        ctypes.c_size_t,
        U32P,
        U32P,
        U32P,
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(dtype=np.uint64, flags='C_CONTIGUOUS'),
    ]
    lib.ag_score_delete_words_cache.restype = ctypes.c_int
    lib.ag_free.argtypes = [ctypes.c_void_p]
    lib.ag_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.ag_save.restype = ctypes.c_int
    lib.ag_load.argtypes = [ctypes.c_char_p]
    lib.ag_load.restype = ctypes.c_void_p
    lib.ag_unpack.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.ag_unpack.restype = None
    lib.ag_get_order.argtypes = [ctypes.c_void_p]
    lib.ag_get_order.restype = ctypes.c_int
    lib.ag_get_vocab_size.argtypes = [ctypes.c_void_p]
    lib.ag_get_vocab_size.restype = ctypes.c_uint32
    lib.ag_get_m_prior.argtypes = [ctypes.c_void_p]
    lib.ag_get_m_prior.restype = ctypes.c_double
    lib.ag_get_eps.argtypes = [ctypes.c_void_p]
    lib.ag_get_eps.restype = ctypes.c_double
    lib.ag_get_global_discount.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
    lib.ag_score.argtypes = [
        ctypes.c_void_p, U32P, U32P, ctypes.c_size_t, ctypes.c_int32, ctypes.c_int, ctypes.c_void_p
    ]
    lib.ag_score.restype = ctypes.c_double
    lib.ag_score_loo.argtypes = [
        ctypes.c_void_p, U32P, U32P, ctypes.c_size_t, ctypes.c_int32, ctypes.c_double, ctypes.c_int,
        ctypes.c_void_p
    ]
    lib.ag_score_loo.restype = ctypes.c_double
    lib.ag_score_cache.argtypes = [
        ctypes.c_void_p, U32P, U32P, ctypes.c_size_t, ctypes.c_int32, ctypes.c_double,
        ctypes.c_double, ctypes.c_int, ctypes.c_void_p
    ]
    lib.ag_score_cache.restype = ctypes.c_double
    lib.ag_next_probs.argtypes = [
        ctypes.c_void_p, U32P, ctypes.c_size_t, ctypes.c_int32, ctypes.c_int, ctypes.c_void_p
    ]
    lib.ag_next_probs.restype = ctypes.c_int
    lib.ag_next_probs_cache.argtypes = [
        ctypes.c_void_p, U32P, ctypes.c_size_t, ctypes.c_int32, ctypes.c_double, ctypes.c_int,
        ctypes.c_void_p
    ]
    lib.ag_next_probs_cache.restype = ctypes.c_int
    lib.ag_generate.argtypes = [
        ctypes.c_void_p, U32P, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int32, ctypes.c_double,
        ctypes.c_int64, ctypes.c_uint64, ctypes.c_int, U32P
    ]
    lib.ag_generate.restype = ctypes.c_int64
    lib.ag_generate_cache.argtypes = [
        ctypes.c_void_p, U32P, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int32, ctypes.c_double,
        ctypes.c_int64, ctypes.c_uint64, ctypes.c_double, ctypes.c_int, U32P
    ]
    lib.ag_generate_cache.restype = ctypes.c_int64
    return lib


_LIB = None


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = load_lib()
    return _LIB
