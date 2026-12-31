"""Benchmark an installed any-gram on packed documents. See README_en.md."""

import argparse
import json
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from any_gram import AnyGram, __version__


ORDERS = [1, 6, 'inf']


def peak_bytes():
    if sys.platform.startswith(('linux', 'darwin')):
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss if sys.platform == 'darwin' else rss * 1024
    return None


def timed(fn, *args, **kwargs):
    start = perf_counter()
    result = fn(*args, **kwargs)
    return result, perf_counter() - start


def inference(lm, prefix, cache):
    lm.ntp(prefix, cache=cache)
    lm.gen(prefix, max_tokens=128, seed=42, cache=cache)
    latency, throughput = [], []
    for _ in range(5):
        start = perf_counter()
        for _ in range(200):
            lm.ntp(prefix, cache=cache)
        latency.append((perf_counter() - start) * 1e6 / 200)
        start = perf_counter()
        count = sum(len(lm.gen(prefix, max_tokens=128, seed=i, cache=cache))
                    for i in range(10))
        throughput.append(count / (perf_counter() - start))
    return median(latency), median(throughput)


def benchmark(data, rules, threads, path):
    train = data['train_ids'], data['train_lens']
    test = data['test_ids'], data['test_lens']
    train_bytes, test_bytes = data['train_bytes'].item(), data['test_bytes'].item()
    vocab = data['vocab_size'].item()
    if not train[0].size or not test[0].size:
        raise ValueError('train and test must both contain tokens')
    prefix = train[0][:min(32, int(train[1][0]))].tolist()
    out = dict(version=__version__, vocab_size=vocab,
               train_tokens=train[0].size, test_tokens=test[0].size,
               train_bytes=train_bytes, test_bytes=test_bytes,
               prefix_tokens=len(prefix), orders=ORDERS, results=[])
    with AnyGram(n_threads=threads) as lm:
        out['threads'] = lm.n_threads
        _, out['fit_s'] = timed(lm.fit, train, vocab_size=vocab)
        out['fit_peak_rss_bytes'] = peak_bytes()
        _, out['save_s'] = timed(lm.save, path)
        out['model_bytes'] = path.stat().st_size

    for verify in (False, True):
        times = []
        for _ in range(3):
            lm, elapsed = timed(AnyGram.load, path, n_threads=threads, verify=verify)
            times.append(elapsed)
            lm.free()
        out['verified_load_s' if verify else 'load_s'] = median(times)

    for cache in (False, True):
        row = dict(cache=cache)
        with AnyGram.load(path, n_threads=threads) as lm:
            scores, row['test_s'] = timed(lm.bpb, test, test_bytes, order=ORDERS, cache=cache)
            row['test_bpb'] = scores.tolist()
            scores, row['loo_s'] = timed(lm.train_bpb, train_bytes, order=ORDERS, loo=1, cache=cache)
            row['train_loo_bpb'] = scores.tolist()
        with AnyGram.load(path, n_threads=1) as lm:
            row['ntp_us'], row['gen_tokens_per_s'] = inference(lm, prefix, cache)
        if rules:
            row['delta_bits'] = {}
            for order in (6, 'inf'):
                with AnyGram.load(path, n_threads=threads) as lm:
                    values, elapsed = timed(lm.delta_bits, rules, order=order, cache=cache)
                    row['delta_bits'][str(order)] = dict(seconds=elapsed, values=values.tolist())
        out['results'].append(row)
    out['peak_rss_bytes'] = peak_bytes()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus', type=Path, help='packed .npz or directory of .npy files')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--rules', type=Path, help='JSON list of [old_ids, new_ids] pairs')
    args = parser.parse_args()
    rules = json.loads(args.rules.read_text(encoding='utf-8')) if args.rules else []
    with TemporaryDirectory() as folder:
        path = Path(folder) / 'model.agm'
        if args.corpus.is_dir():
            names = ('train_ids', 'train_lens', 'test_ids', 'test_lens',
                     'train_bytes', 'test_bytes', 'vocab_size')
            data = {key: np.load(args.corpus / (key + '.npy'), mmap_mode='r', allow_pickle=False)
                    for key in names}
            result = benchmark(data, rules, args.threads, path)
        else:
            with np.load(args.corpus, allow_pickle=False) as data:
                result = benchmark(data, rules, args.threads, path)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
