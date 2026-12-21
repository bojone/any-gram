"""Compare steady-state scoring on identical, complete documents.

Use --raw-dir to point to the held-out eval_{zh,en,code}.jsonl files in token
stream order. Keep whole documents through the byte threshold in each domain.
Use --domain-mb 0 for full evaluation without the raw files. Both engines warm
up in memory before timing; times exclude input file reads and model loading.
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from any_gram import AnyGram, __version__
from run_bpb import MODES
from run_lm_compare import (FORMATS, check_training, eval_streams, read_result, score_kenlm,
                            write_bin)


def prefix(path, limit):
    size = docs = 0
    with path.open(encoding='utf-8') as f:
        for line in f:
            size += len(json.loads(line)['text'].encode('utf-8'))
            docs += 1
            if size >= limit:
                return docs, size
    return docs, size


def sample(args, run):
    path = args.data_dir / args.suite / args.model / 'eval.npz'
    limit = args.domain_mb * 10**6
    counts, parts, lengths = {}, [], []
    for name, (flat, lens), nbytes in eval_streams(path, run):
        n = len(lens)
        if 0 < limit < nbytes:
            n, size = prefix(args.raw_dir / f'eval_{name}.jsonl', limit)
            if n > len(lens) or not limit <= size <= nbytes:
                raise ValueError(f'{name}: raw input does not match tokenized data')
            nbytes = size
        nt = int(lens[:n].sum())
        counts[name] = dict(bytes=nbytes, tokens=nt, docs=n)
        parts.append(flat[:nt].copy())
        lengths.append(lens[:n].astype(np.uint32))
    return (np.concatenate(parts), np.concatenate(lengths)), counts


def summarize(load_ms, times, bits, nbytes, tokens):
    elapsed = statistics.median(times)
    return dict(load_ms=load_ms,
                score_s=times,
                mb_s=nbytes / elapsed / 1e6,
                mtok_s=tokens / elapsed / 1e6,
                bpb=bits / nbytes)


def run_anygram(path, data, nbytes, args):
    results = {}
    for layout in (['flat', 'mapped'] if args.mapped else ['flat']):
        start = time.perf_counter()
        with AnyGram.load(path, n_threads=max(args.threads), unpack=layout == 'flat') as lm:
            load_ms = (time.perf_counter() - start) * 1000
            queries = [(3, 'word'), (6, 'word'), ('inf', 'word')]
            if layout == 'mapped':
                queries = [('inf', 'word')]
            elif args.features:
                queries.extend(('inf', mode) for mode in MODES if mode != 'word')
            for order, mode in queries:
                timings = {}
                for threads in args.threads:
                    lm.n_threads = threads
                    query = dict(order=order, **MODES[mode])
                    bits, count = lm.score(data, **query)
                    times = []
                    for _ in range(args.repeats):
                        start = time.perf_counter()
                        check = lm.score(data, **query)
                        times.append(time.perf_counter() - start)
                        if check != (bits, count):
                            raise ValueError('Inconsistent scores across runs')
                    timings[str(threads)] = summarize(load_ms, times, bits, nbytes, count)
                results[f'{layout}-{order}-{mode}'] = timings
    return results


def run_kenlm(stem, run, data, nbytes, args):
    check_training(args.kenlm_dir / 'data' / stem / 'train.bin', run)
    results = {}
    with tempfile.TemporaryDirectory(dir=args.out_dir) as tmp:
        path = Path(tmp) / 'eval.bin'
        write_bin(path, *data)
        for n in (3, 6):
            for fmt in FORMATS:
                klm = args.kenlm_dir / 'kenlm' / stem / f'o{n}' / f'model.{fmt}.klm'
                timings = {}
                for threads in args.threads:
                    nt = len(data[0])
                    bits, load_ms, times = score_kenlm(args.scorer, klm, run['vocab_size'], threads,
                                                       path, nt, args.repeats)
                    timings[str(threads)] = summarize(load_ms, times, bits, nbytes, nt)
                results[f'{n}-{fmt}'] = timings
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--suite', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--data-dir', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--raw-dir', type=Path)
    ap.add_argument('--domain-mb', type=int, default=8)
    ap.add_argument('--threads', type=int, nargs='+', default=[1, 32])
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--features',
                    action='store_true',
                    help='include cache and classes at order inf')
    ap.add_argument('--mapped',
                    action='store_true',
                    help='also time mapped word scoring at order inf')
    ap.add_argument('--kenlm-dir', type=Path)
    ap.add_argument('--scorer', type=Path)
    args = ap.parse_args()
    if args.domain_mb < 0 or (args.domain_mb and not args.raw_dir):
        ap.error('supply --raw-dir for prefix measurements, or use --domain-mb 0')
    if args.repeats < 1 or min(args.threads) < 1:
        ap.error('expected positive thread counts and repeats')
    if bool(args.scorer) != bool(args.kenlm_dir):
        ap.error('pass --scorer and --kenlm-dir together')
    stem, run = read_result(args)
    data, counts = sample(args, run)
    nbytes = sum(d['bytes'] for d in counts.values())
    result = dict(version=__version__,
                  suite=args.suite,
                  model=args.model,
                  domains=counts,
                  repeats=args.repeats,
                  eval_bytes=nbytes,
                  eval_tokens=len(data[0]))
    result['any_gram'] = run_anygram(args.out_dir / f'{stem}.agm', data, nbytes, args)
    if args.kenlm_dir:
        result['kenlm'] = run_kenlm(stem, run, data, nbytes, args)
    out = args.out_dir / 'inference'
    out.mkdir(exist_ok=True)
    (out / f'{stem}.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f'{stem} · {nbytes:,} bytes, {len(data[0]):,} tokens · MB/s by thread count')
    for engine in ('any_gram', 'kenlm'):
        for mode, speeds in result.get(engine, {}).items():
            print(engine, mode, {k: round(v['mb_s'], 2) for k, v in speeds.items()})


if __name__ == '__main__':
    main()
