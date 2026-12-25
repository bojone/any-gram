"""Python 3.8+ ctypes bindings for the C++17 any-gram engine."""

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


def _so_name(source):
    h12 = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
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
    cmd = cxx_cmd + [
        '-std=c++17',
        '-O3',
        '-fPIC',
        '-shared',
        '-pthread',
        '-fvisibility=hidden',
        '-fvisibility-inlines-hidden',
    ]
    if sys.platform != 'darwin':
        cmd.append('-Wl,-s')
    with tempfile.TemporaryDirectory(dir=str(target.parent)) as folder:
        build = Path(folder) / target.name
        subprocess.run(cmd + [str(source), '-o', str(build)], check=True)
        build.replace(target)


def _check(message, fn, args):
    if message is not None:
        raise ValueError(message.decode('utf-8', 'replace'))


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
    lib.ag_new.argtypes = [Handle, Handle, Size, Index, Index, c.POINTER(Handle)]
    lib.ag_bits.argtypes = [
        Handle, Handle, Handle, Size, Index, c.c_bool, c.c_bool, c.c_bool, Handle, c.POINTER(Real),
    ]
    lib.ag_next_probs.argtypes = [Handle, Handle, Size, Index, c.c_bool, c.c_bool, Handle]
    lib.ag_generate.argtypes = [
        Handle, Handle, Size, Size, Index, Real, c.c_int64, c.c_uint64,
        c.c_bool, c.c_bool, Handle, c.POINTER(Size),
    ]
    lib.ag_base_params.argtypes = [Handle, Handle]
    lib.ag_cache_params.argtypes = [Handle, Handle]
    lib.ag_cls_params.argtypes = [Handle, Handle]
    lib.ag_cls_labels.argtypes = [Handle, Handle]
    lib.ag_replace.argtypes = [Handle, Handle, Size, Handle, Size, c.POINTER(Size)]
    lib.ag_delta_bits.argtypes = [
        Handle, Handle, Handle, Size, Index, c.c_bool, c.c_bool, c.c_bool, c.c_bool, Handle,
    ]
    lib.ag_save.argtypes = [Handle, c.c_char_p, c.c_int32, c.c_int32]
    lib.ag_load.argtypes = [
        c.c_char_p, Index, c.c_bool, c.POINTER(Handle),
        c.POINTER(Index), c.POINTER(Size),
    ]

    for fn in (
        lib.ag_new,
        lib.ag_bits,
        lib.ag_next_probs,
        lib.ag_generate,
        lib.ag_base_params,
        lib.ag_cache_params,
        lib.ag_cls_params,
        lib.ag_cls_labels,
        lib.ag_replace,
        lib.ag_delta_bits,
        lib.ag_save,
        lib.ag_load,
    ):
        fn.restype = c.c_char_p
        fn.errcheck = _check

    lib.ag_num_base_params.argtypes = []
    lib.ag_num_base_params.restype = Size
    lib.ag_num_cache_params.argtypes = []
    lib.ag_num_cache_params.restype = Size
    lib.ag_num_cls_params.argtypes = []
    lib.ag_num_cls_params.restype = Size
    lib.ag_free.argtypes = [Handle]
    lib.ag_free.restype = None
    return lib
