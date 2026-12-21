"""Fit one Any-Gram index per tokenizer and measure BPB on complete held-out documents.

Run against an installed package. Under --data-dir, each SUITE/MODEL directory
contains train.npz (vocab_size, train_flat, train_lens) and eval.npz (vocab_size,
eval_{domain}_{flat,lens,bytes} for each domain). Bytes count the original UTF-8
input. An optional extra.npz supplies a second evaluation set for the same model.
For memory-mapped training, replace train.npz with train.bin (little-endian uint64
document count, uint32 lengths, uint32 token IDs) and train.json (n_docs, n_tokens,
n_bytes, vocab_size).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import resource
import sys
import time
from pathlib import Path

import numpy as np

from any_gram import AnyGram, __version__

ORDERS = (1, 2, 3, 4, 5, 6, 8, 12, 'inf')
DOMAINS = ('zh', 'en', 'code')
MODES = {
    'word': {},
    'cls': {
        'cls': True
    },
    'cache': {
        'cache': True
    },
    'both': {
        'cache': True,
        'cls': True
    }
}


def read_stream(data, prefix):
    flat, lens = data[f'{prefix}_flat'], data[f'{prefix}_lens']
    if flat.ndim != 1 or lens.ndim != 1 or int(lens.sum()) != len(flat):
        raise ValueError(f'{prefix}: inconsistent token and document lengths')
    return flat, lens


def describe(stream):
    flat, lens = stream
    return dict(tokens=len(flat),
                docs=len(lens),
                ids_sha256=hashlib.sha256(flat).hexdigest(),
                lens_sha256=hashlib.sha256(lens).hexdigest())


def training_input(root):
    if (root / 'train.npz').exists():
        with np.load(root / 'train.npz') as data:
            return read_stream(data, 'train'), int(data['vocab_size']), {}

    meta = json.loads((root / 'train.json').read_text())
    raw = np.memmap(root / 'train.bin', mode='r', dtype='<u4')
    n = int(raw[:2].view('<u8')[0])
    lens, flat = raw[2:2 + n], raw[2 + n:]
    if n != meta['n_docs'] or len(flat) != meta['n_tokens'] or lens.sum(
            dtype=np.uint64) != len(flat):
        raise ValueError('train.bin: header, document lengths and token count must agree')
    return (flat, lens), meta['vocab_size'], {'bytes': meta['n_bytes']}


def build(root, model_path, args):
    train, vocab, extra = training_input(root)
    result = dict(version=__version__,
                  vocab_size=vocab,
                  train={
                      **describe(train),
                      **extra
                  },
                  threads=args.threads,
                  score_threads=args.score_threads,
                  m_prior=args.m_prior)
    with AnyGram(m_prior=args.m_prior, n_threads=args.threads) as lm:
        start = time.perf_counter()
        lm.fit(train, vocab_size=vocab)
        fitted = time.perf_counter()
        lm.save(model_path)
        saved = time.perf_counter()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result.update(fit_s=fitted - start,
                      save_s=saved - fitted,
                      build_s=saved - start,
                      peak_rss_bytes=rss if sys.platform == 'darwin' else rss * 1024,
                      model_bytes=model_path.stat().st_size,
                      global_discount=lm.global_discount)
    with model_path.open('rb') as f:
        result['model_format'] = f.read(8).decode('ascii')
    return result


def evaluate(lm, eval_path, modes):
    domains = {}
    with np.load(eval_path) as data:
        if int(data['vocab_size']) != lm.vocab_size:
            raise ValueError('Training and evaluation vocabularies differ')
        available = [d for d in DOMAINS if f'eval_{d}_flat' in data.files]
        if not available:
            raise ValueError('Expected one or more of the zh, en and code evaluation streams')
        for domain in available:
            prefix = f'eval_{domain}'
            stream = read_stream(data, prefix)
            nbytes = int(data[f'{prefix}_bytes'])
            if nbytes <= 0 or not len(stream[0]):
                raise ValueError(f'{domain}: expected a nonempty evaluation set')
            row = dict(**describe(stream), bytes=nbytes, bits={}, score_s={})
            for name in modes:
                bits, times = {}, {}
                for order in ORDERS:
                    start = time.perf_counter()
                    total, _ = lm.score(stream, order=order, **MODES[name])
                    times[str(order)] = time.perf_counter() - start
                    bits[str(order)] = total
                row['bits'][name], row['score_s'][name] = bits, times
            domains[domain] = row
            del stream

    # Sum the original bit counts before dividing, including for uneven domain sizes.
    nbytes = sum(row['bytes'] for row in domains.values())
    tokens = sum(row['tokens'] for row in domains.values())
    mixed = dict(bytes=nbytes, tokens=tokens, btok=nbytes / tokens, bpb={}, score_s={})
    for name in modes:
        mixed['bpb'][name] = {}
        mixed['score_s'][name] = {}
        for order in map(str, ORDERS):
            bits = sum(row['bits'][name][order] for row in domains.values())
            mixed['bpb'][name][order] = bits / nbytes
            mixed['score_s'][name][order] = sum(row['score_s'][name][order]
                                                for row in domains.values())
    return domains, mixed


def measure(args, name):
    root = args.data_dir / args.suite / name
    stem = f'{args.suite}__{name}'
    output = args.out_dir / f'{stem}.json'
    path = args.out_dir / f'{stem}.agm'
    if not args.force and (path.exists() or output.exists()):
        raise FileExistsError(f'{stem}: pass --force to replace an existing run')
    result = build(root, path, args)
    result.update(suite=args.suite, model=name)
    modes = tuple(MODES) if args.features else ('word', )
    print(f'[{stem}] fit={result["fit_s"]:.2f}s save={result["save_s"]:.2f}s', flush=True)
    with AnyGram.load(path, n_threads=args.score_threads, unpack=True) as lm:
        result['domains'], result['mixed'] = evaluate(lm, root / 'eval.npz', modes)
        if (root / 'extra.npz').is_file():
            domains, mixed = evaluate(lm, root / 'extra.npz', modes)
            result['extra'] = dict(domains=domains, mixed=mixed)
    tmp = output.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    tmp.replace(output)
    scores = result['mixed']['bpb']
    summary = ' '.join(f'{k}={v["inf"]:.5f}' for k, v in scores.items())
    print(f'[{stem}] any-gram {__version__} build={result["build_s"]:.2f}s BPB-inf {summary}',
          flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--suite', required=True)
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--data-dir', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--threads', type=int, default=48)
    ap.add_argument('--score-threads', type=int, default=32)
    ap.add_argument('--m-prior', type=float, default=1e5)
    ap.add_argument('--features', action='store_true', help='score all cache and cls combinations')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Each tokenizer needs its own process high-water mark; run them sequentially.
    for name in args.models:
        worker = multiprocessing.get_context('spawn').Process(target=measure, args=(args, name))
        worker.start()
        worker.join()
        if worker.exitcode:
            raise SystemExit(f'{name}: measurement failed (exit {worker.exitcode})')


if __name__ == '__main__':
    main()
