"""Python 3.8+ ctypes bindings for the C++17 any-gram engine."""

from concurrent.futures import ThreadPoolExecutor
import ctypes as c
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile

try:
    import fcntl
except ImportError:
    fcntl = None

Handle = c.c_void_p
Index = c.c_uint32
Size = c.c_size_t
Real = c.c_double


@lru_cache(maxsize=4)
def _source_meta(path_str, mtime_ns, size):
    data = Path(path_str).read_bytes()
    return hashlib.sha256(data).hexdigest()[:12], (b'#ifdef AG_PART' in data)


def _source_info(source):
    st = source.stat()
    return _source_meta(str(source), st.st_mtime_ns, st.st_size)


def _so_name(source):
    h12, _ = _source_info(source)
    plat = re.sub(r'[^A-Za-z0-9_.-]+', '_', f'{sys.platform}-{platform.machine()}')
    return f'_core.{plat}.{h12}.so'


def _prebuilt_path(source):
    pkg_dir = source.parent
    ext_suffix = sysconfig.get_config_var('EXT_SUFFIX')
    candidates = [pkg_dir / f'_core{ext_suffix}'] if ext_suffix else []
    candidates += [pkg_dir / '_core.so', pkg_dir / '_core.pyd']
    src_mtime = source.stat().st_mtime
    for candidate in candidates:
        if candidate.exists() and candidate.stat().st_mtime >= src_mtime:
            return candidate
    return None


def _cache_dirs(source_dir):
    dirs = [source_dir]
    xdg = os.environ.get('XDG_CACHE_HOME', '').strip()
    if xdg:
        dirs.append(Path(xdg) / 'any-gram')
    try:
        dirs.append(Path.home() / '.cache' / 'any-gram')
    except RuntimeError:
        pass
    uid = os.getuid() if hasattr(os, 'getuid') else 'cache'
    dirs.append(Path(tempfile.gettempdir()) / f'any-gram-{uid}')
    return dirs


def _is_writable_dir(path):
    try:
        path.mkdir(parents=True, exist_ok=True)
        fd, probe = tempfile.mkstemp(prefix='.ag_probe_', dir=str(path))
        os.close(fd)
        os.unlink(probe)
        return True
    except OSError:
        return False


def _resolve_target(source):
    prebuilt = _prebuilt_path(source)
    if prebuilt is not None:
        return prebuilt, False
    so_name = _so_name(source)
    candidates = _cache_dirs(source.parent)
    for directory in candidates:
        candidate = directory / so_name
        if candidate.exists():
            return candidate, False
    for directory in candidates:
        if _is_writable_dir(directory):
            return directory / so_name, True
    raise PermissionError(f'no writable directory available to compile {so_name}')


def _compile_core(source, target):
    cxx = os.environ.get('CXX', '').strip()
    if cxx:
        cxx_cmd = shlex.split(cxx)
    else:
        found = shutil.which('g++') or shutil.which('clang++')
        if not found:
            raise RuntimeError(
                'no C++17 compiler found; install g++ or clang++, or set CXX'
            )
        cxx = found
        cxx_cmd = [found]
    if os.environ.get('ANY_GRAM_QUIET') != '1':
        print(
            f'[any-gram] compiling {source.name} with {cxx} ...',
            file=sys.stderr,
            flush=True,
        )
    compile_flags = [
        '-std=c++17',
        '-O3',
        '-fPIC',
        '-pthread',
        '-fvisibility=hidden',
        '-fvisibility-inlines-hidden',
    ]
    link_flags = ['-shared', '-pthread', '-fvisibility=hidden']
    if any(tok.startswith('-flto') for tok in cxx_cmd):
        link_flags.append('-O3')
    if sys.platform != 'darwin':
        link_flags.append('-Wl,-s')
    n_cpu = os.cpu_count() or 1
    _, has_parts = _source_info(source)
    use_parallel = (
        n_cpu >= 2
        and os.environ.get('ANY_GRAM_SINGLE_TU') != '1'
        and not any(tok in ('-c', '-S', '-E', '-shared') for tok in cxx_cmd)
        and has_parts
    )
    with tempfile.TemporaryDirectory(dir=str(target.parent)) as folder:
        build = Path(folder) / target.name
        if use_parallel:
            n_parts = 4
            objs = [Path(folder) / f'_core_p{k}.o' for k in range(1, n_parts + 1)]

            def _compile_part(idx):
                part = idx + 1
                subprocess.run(
                    cxx_cmd + compile_flags + [f'-DAG_PART={part}', '-c', str(source), '-o', str(objs[idx])],
                    check=True,
                )

            with ThreadPoolExecutor(max_workers=min(n_parts, n_cpu)) as pool:
                list(pool.map(_compile_part, range(n_parts)))
            subprocess.run(
                cxx_cmd + link_flags + [str(o) for o in objs] + ['-o', str(build)],
                check=True,
            )
        else:
            subprocess.run(
                cxx_cmd + compile_flags + link_flags + [str(source), '-o', str(build)],
                check=True,
            )
        build.replace(target)


def _check(message, fn, args):
    if message is not None:
        raise ValueError(message.decode('utf-8', 'replace'))


_CHECKED_SIGS = {
    'ag_new': [Handle, Handle, Size, Index, Index, c.POINTER(Handle)],
    'ag_bits': [Handle, Handle, Handle, Size, Index, c.c_bool, c.c_bool, Handle, c.POINTER(Real)],
    'ag_next_probs': [Handle, Handle, Size, Index, c.c_bool, Handle],
    'ag_generate': [Handle, Handle, Size, Size, Index, Real, c.c_int64, c.c_uint64, c.c_bool, Handle, c.POINTER(Size)],
    'ag_base_params': [Handle, Handle],
    'ag_cache_params': [Handle, Handle],
    'ag_replace': [Handle, Handle, Size, Handle, Size, c.POINTER(Size)],
    'ag_delta_bits': [Handle, Handle, Handle, Size, Index, c.c_bool, c.c_bool, c.c_bool, Handle],
    'ag_save': [Handle, c.c_char_p, c.c_int32],
    'ag_load': [c.c_char_p, Index, c.c_bool, c.POINTER(Handle), c.POINTER(Index), c.POINTER(Size)],
}

_SCORE_ARGS = [Handle, Handle, Handle, Size, c.c_int32, Real, c.c_int, Handle]
_DELETE_ARGS = [
    Handle, Handle, Handle, Size, Handle, Handle, Handle, Size, c.c_int32, Real,
    c.c_int, Handle, Handle, Handle,
]
_RAW_SIGS = {
    'ag_num_base_params': ([], Size),
    'ag_num_cache_params': ([], Size),
    'ag_free': ([Handle], None),
    # BytePiece obtains these function pointers directly from get_lib().
    'ag_fit_trainer': ([Handle, Handle, Size, Index, c.c_int32, Real, Real, c.c_int, c.c_int], Handle),
    'ag_score_loo': (_SCORE_ARGS, Real),
    'ag_score_delete_words': (_DELETE_ARGS, c.c_int),
    'ag_score_ex': (_SCORE_ARGS + [c.c_int], Real),
    'ag_score_delete_words_ex': (_DELETE_ARGS + [c.c_int], c.c_int),
}


@lru_cache(maxsize=1)
def library():
    """Load (compiling on first use if needed) and bind the native C ABI library."""
    source = Path(__file__).with_name('_core.cpp')
    target, need_build = _resolve_target(source)
    if need_build and not target.exists():
        lock_path = target.parent / f'.{target.name}.lock'
        if fcntl is not None:
            with open(lock_path, 'a+') as lf:
                locked = False
                try:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                    locked = True
                except OSError:
                    locked = False
                try:
                    if not target.exists():
                        _compile_core(source, target)
                finally:
                    if locked:
                        try:
                            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
                        except OSError:
                            pass
        elif not target.exists():
            _compile_core(source, target)

    lib = c.CDLL(str(target))
    for name, argtypes in _CHECKED_SIGS.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = c.c_char_p
        fn.errcheck = _check
    for name, (argtypes, restype) in _RAW_SIGS.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    return lib


get_lib = library
