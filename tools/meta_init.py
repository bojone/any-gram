"""Learn a shared starting point for one-pass calibration on independent document tasks."""

import argparse
import ctypes as ct
import hashlib
import os
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np


class Engine:
    def __init__(self, path):
        self.lib = ct.CDLL(str(Path(path).resolve()))
        ptr = ct.c_void_p
        self.lib.meta_defaults.argtypes = [ptr, ptr]
        self.lib.meta_defaults.restype = None
        self.lib.meta_open.argtypes = [ptr, ptr, ct.c_size_t, ct.c_uint32, ct.c_int, ct.POINTER(ptr)]
        self.lib.meta_close.argtypes = [ptr]
        self.lib.meta_close.restype = None
        self.lib.meta_step.argtypes = [ptr, ptr, ptr, ct.c_size_t, ptr, ptr, ptr, ptr]
        for fn in (self.lib.meta_open, self.lib.meta_step):
            fn.restype = ct.c_char_p
            fn.errcheck = self.check
        self.lib.meta_size.argtypes = []
        self.lib.meta_size.restype = ct.c_size_t
        self.table = np.empty(self.lib.meta_size(), np.uint16)
        self.eps = np.empty(self.table.shape, np.float64)
        self.lib.meta_defaults(self.table.ctypes.data, self.eps.ctypes.data)
        self.start = decode(self.table, self.eps)

    @staticmethod
    def check(error, fn, args):
        if error:
            raise ValueError(error.decode('utf-8', 'replace'))

    @classmethod
    def build(cls):
        source = Path(__file__).resolve().with_suffix('.cpp')
        root = source.parents[1]
        if (root / 'any_gram' / '_core.cpp').is_file() and str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from any_gram import _binding
        include = Path(_binding.__file__).parent
        if os.name == 'nt':
            digest = hashlib.sha256(source.read_bytes() + (include / '_core.cpp').read_bytes()).hexdigest()[:12]
            cache = Path(tempfile.gettempdir()) / 'any-gram'
            cache.mkdir(exist_ok=True)
            library = cache / f'meta_init.{digest}.dll'
            if not library.exists():
                _binding._compile_core(source, library, include)
            return cls(library)
        with tempfile.NamedTemporaryFile(suffix='.so', delete=False) as tmp:
            library = Path(tmp.name)
        try:
            _binding._compile_core(source, library, include)
            return cls(library)
        finally:
            library.unlink(missing_ok=True)


def packed(data, tokens, lengths, vocab):
    x, lens = data[tokens], data[lengths]
    for a, limit in ((x, vocab), (lens, 2**32)):
        if (a.ndim != 1 or a.dtype.kind not in 'iu' or not a.size
                or int(a.min()) < 0 or int(a.max()) >= limit):
            raise ValueError(f'invalid {tokens} or {lengths}')
    if int(lens.sum(dtype=np.uint64)) != len(x):
        raise ValueError(f'{lengths} do not cover {tokens}')
    return np.ascontiguousarray(x, np.uint32), np.ascontiguousarray(lens, np.uint32)


class Task:
    def __init__(self, engine, path, threads):
        self.engine = engine
        self.name = path.stem
        with np.load(path, allow_pickle=False) as data:
            vocab = data['vocab_size'].item()
            if type(vocab) is not int or not 0 < vocab < 2**23:
                raise ValueError('invalid vocab_size')
            x, lens = packed(data, 'train', 'lengths', vocab)
            self.x, self.lens = packed(data, 'valid', 'valid_lengths', vocab)
            units = data['valid_bytes'].item() if 'valid_bytes' in data else len(self.x)
            if type(units) not in (int, float) or units <= 0 or not float(units).is_integer():
                raise ValueError('invalid valid_bytes')
            self.units = float(units)
        self.handle = ct.c_void_p()
        try:
            engine.lib.meta_open(x.ctypes.data, lens.ctypes.data, len(lens), vocab, threads, ct.byref(self.handle))
        except BaseException:
            self.close()
            raise

    def close(self):
        self.engine.lib.meta_close(self.handle)
        self.handle = None

    def evaluate(self, center, backward):
        scores = np.zeros(3)
        grad = np.zeros_like(self.engine.start)
        fitted = np.empty_like(grad)
        center = np.ascontiguousarray(center, np.float64)
        if center.shape != grad.shape or not np.isfinite(center).all():
            raise ValueError('invalid center')
        self.engine.lib.meta_step(self.handle, self.x.ctypes.data, self.lens.ctypes.data, len(self.lens),
                                  center.ctypes.data, scores.ctypes.data, fitted.ctypes.data,
                                  grad.ctypes.data if backward else None)
        if not np.isfinite(grad).all() or not np.isfinite(scores).all():
            raise ArithmeticError(f'nonfinite result on {self.name}')
        return scores / self.units, grad / self.units, fitted


def quantize(p):
    return np.clip(np.floor(p * 65536), 0, 65535).astype(np.uint16)


def decode(table, eps):
    if not isinstance(table, np.ndarray) or table.shape != eps.shape or table.dtype != np.uint16:
        raise ValueError(f'expected a {eps.size}-element uint16 table')
    return np.clip((table.astype(np.float64) + 0.5) / 65536, eps, 1 - eps)


def objective(tasks, center, backward):
    scores = np.zeros(3)
    grad = np.zeros_like(center)
    for task in tasks:
        loss, g, _ = task.evaluate(center, backward)
        scores += loss
        grad += g
    return scores / len(tasks), grad / len(tasks)


def learn(engine, train, dev, seed, steps, rate):
    start = np.full_like(engine.start, 0.5) if seed is None else decode(seed, engine.eps)
    initial = np.log(start) - np.log1p(-start)
    logits = initial.copy()
    first, second = np.zeros_like(start), np.zeros_like(start)
    best_loss, best = float('inf'), None
    print('step    base       cache      order1     dev_base   dev_cache  dev_order1', flush=True)
    for step in range(steps + 1):
        raw = 1 / (1 + np.exp(-logits))
        # A logit round trip can put a boundary seed one ulp outside its box.
        unmoved = logits == initial
        raw[unmoved] = start[unmoved]
        center = np.clip(raw, engine.eps, 1 - engine.eps)
        loss, g = objective(train, center, step < steps)
        table = quantize(center)
        if seed is not None:
            table[unmoved] = seed[unmoved]
        score, _ = objective(dev, decode(table, engine.eps), False)
        print(f'{step:4d}', *(f'{n:.8f}' for n in (*loss, *score)), flush=True)
        if score.sum() < best_loss:
            best_loss, best = score.sum(), (step, table)
        if step == steps:
            break
        grad = g * raw * (1 - raw) * (raw == center)
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * grad**2
        update = first / (1 - 0.9**(step + 1)) / (np.sqrt(second / (1 - 0.999**(step + 1))) + 1e-8)
        logits -= rate * update
    return best


def search(engine, train, dev, seed, steps, rate, threads):
    with ExitStack() as stack:
        def load(directory):
            tasks = []
            for path in sorted(directory.glob('*.npz')):
                task = Task(engine, path, threads)
                stack.callback(task.close)
                tasks.append(task)
            if not tasks:
                raise ValueError(f'no tasks in {directory}')
            return tasks

        return learn(engine, load(train), load(dev), seed, steps, rate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('train', type=Path)
    parser.add_argument('dev', type=Path)
    parser.add_argument('output', type=Path)
    init = parser.add_mutually_exclusive_group()
    init.add_argument('--start', type=Path, help='uint16 .npy seed (default: built-in table)')
    init.add_argument('--neutral', action='store_true', help='start all coordinates at 0.5')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--rate', type=float, default=0.035)
    args = parser.parse_args()
    if args.train.resolve() == args.dev.resolve():
        parser.error('train and dev must be separate task directories')
    if not 1 <= args.threads <= 256 or args.steps < 1 or not np.isfinite(args.rate) or args.rate <= 0:
        parser.error('expected 1..256 threads, positive steps and a positive finite learning rate')
    if args.output.exists() or args.output.suffix != '.npy':
        parser.error('output must be a new .npy file')
    engine = Engine.build()
    seed = None if args.neutral else engine.table
    if args.start is not None:
        seed = np.load(args.start, allow_pickle=False)
    step, table = search(engine, args.train, args.dev, seed, args.steps, args.rate, args.threads)
    with args.output.open('xb') as f:
        np.save(f, table, allow_pickle=False)
    print(f'Best step: {step}; saved {args.output}')
    print('static constexpr uint16_t kInitU16[] = {')
    for i in range(0, table.size, 16):
        print('  ' + ', '.join(f'{n:5d}' for n in table[i:i + 16]) + (',' if i + 16 < table.size else ''))
    print('};')


if __name__ == '__main__':
    main()
