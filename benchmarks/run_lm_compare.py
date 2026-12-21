"""Re-score KenLM binaries on the complete held-out streams used by run_bpb.py.

Run run_bpb.py first. Supply --kenlm-bin to build new binaries, or point
--kenlm-dir at existing builds with their input train.bin files. The input
and result directories have the same layout as those in run_bpb.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from any_gram import __version__
from run_bpb import DOMAINS, describe, read_stream, training_input

FORMATS = {'probing': [], 'trie_q8': ['trie', '-q', '8', '-b', '8', '-a', '64']}


def write_bin(path, flat, lens):
    with path.open('wb') as out:
        np.asarray([len(lens)], dtype=np.uint32).tofile(out)
        np.asarray(lens, dtype=np.uint32).tofile(out)
        np.asarray(flat, dtype=np.uint32).tofile(out)


def check_training(path, run):
    raw = np.memmap(path, dtype=np.uint32, mode='r')
    n = int(raw[0])
    lens, tokens = raw[1:1 + n], raw[1 + n:]
    train = run['train']
    if n != train['docs'] or len(tokens) != train['tokens'] or hashlib.sha256(
            tokens).hexdigest() != train['ids_sha256']:
        raise ValueError(f'{path}: different training tokens')
    if not any(
            hashlib.sha256(lens.astype(dtype, copy=False)).hexdigest() == train['lens_sha256']
            for dtype in (np.uint32, np.int64)):
        raise ValueError(f'{path}: different document boundaries')


def read_result(args):
    stem = f'{args.suite}__{args.model}'
    run = json.loads((args.out_dir / f'{stem}.json').read_text())
    if run['version'] != __version__ or run['model_format'] != 'ANYGRAM2':
        raise ValueError('Need results from run_bpb.py for the installed version')
    if (run['suite'], run['model']) != (args.suite, args.model):
        raise ValueError('Wrong corpus or tokenizer')
    return stem, run


def eval_streams(path, run):
    with np.load(path) as data:
        if int(data['vocab_size']) != run['vocab_size']:
            raise ValueError('Wrong evaluation vocabulary')
        for domain in DOMAINS:
            stream = read_stream(data, f'eval_{domain}')
            stats = run['domains'][domain]
            if any(stats[k] != v for k, v in describe(stream).items()):
                raise ValueError(f'{domain}: different evaluation tokens or document boundaries')
            nbytes = int(data[f'eval_{domain}_bytes'])
            if nbytes != stats['bytes']:
                raise ValueError(f'{domain}: mismatched byte count')
            yield domain, stream, nbytes


def score_kenlm(scorer, model, vocab_size, threads, path, tokens, repeats=0):
    cmd = [str(scorer), str(model), str(vocab_size), str(threads), str(repeats), str(path)]
    proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
    bits, count, load_ms, *times = proc.stdout.split()
    if int(count) != tokens or len(times) != repeats:
        raise ValueError(f'{model}: inconsistent token or measurement count')
    return float(bits), float(load_ms), list(map(float, times))


def build_kenlm(root, train, model_dir, orders, bin_dir):
    flat, lens = train
    root.mkdir(parents=True, exist_ok=False)
    model_dir.mkdir(parents=True, exist_ok=False)
    write_bin(root / 'train.bin', flat, lens)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        text, arpa = Path(tmp) / 'train.txt', Path(tmp) / 'model.arpa'
        with text.open('w', encoding='ascii') as f:
            pos = 0
            for n in lens.tolist():
                if n:
                    f.write(' '.join(map(str, flat[pos:pos + n].tolist())) + '\n')
                    pos += n
        for order in orders:
            target = model_dir / f'o{order}'
            target.mkdir()
            subprocess.run([
                bin_dir / 'lmplz', '-o',
                str(order), '-S', '8G', '-T', tmp + '/', '--discount_fallback', '--text', text,
                '--arpa', arpa
            ],
                           check=True)
            for layout, options in FORMATS.items():
                subprocess.run(
                    [bin_dir / 'build_binary', *options, arpa, target / f'model.{layout}.klm'],
                    check=True)
            arpa.unlink()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--suite', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--data-dir', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--kenlm-dir', type=Path, required=True)
    ap.add_argument('--kenlm-bin', type=Path, help='Build from scratch with lmplz and build_binary')
    ap.add_argument('--scorer', type=Path, required=True, help='Compiled kenlm_scorer.cpp')
    ap.add_argument('--kenlm-orders', type=int, nargs='+', default=[3, 6])
    ap.add_argument('--threads', type=int, default=32)
    args = ap.parse_args()
    stem, run = read_result(args)
    root = args.data_dir / args.suite / args.model
    train_dir = args.kenlm_dir / 'data' / stem
    model_dir = args.kenlm_dir / 'kenlm' / stem
    if args.kenlm_bin:
        train, vocab, _ = training_input(root)
        if vocab != run['vocab_size'] or any(run['train'][k] != v
                                             for k, v in describe(train).items()):
            raise ValueError('Need the same training data as run_bpb.py')
        build_kenlm(train_dir, train, model_dir, args.kenlm_orders, args.kenlm_bin)
    check_training(train_dir / 'train.bin', run)
    results = {}
    with tempfile.TemporaryDirectory(dir=args.out_dir) as tmp:
        for domain, (flat, lens), nbytes in eval_streams(root / 'eval.npz', run):
            path = Path(tmp) / 'eval.bin'
            write_bin(path, flat, lens)
            for n in args.kenlm_orders:
                for layout in FORMATS:
                    model = model_dir / f'o{n}' / f'model.{layout}.klm'
                    bits, _, _ = score_kenlm(args.scorer, model, run['vocab_size'], args.threads,
                                             path, len(flat))
                    row = results.setdefault(f'{n}-{layout}', {
                        'model_bytes': model.stat().st_size,
                        'bits': {},
                        'bpb': {}
                    })
                    row['bits'][domain] = bits
                    row['bpb'][domain] = bits / nbytes
    for key, row in results.items():
        row['bpb']['mixed'] = sum(row['bits'].values()) / run['mixed']['bytes']
        print(f'{stem} KenLM-{key} BPB={row["bpb"]["mixed"]:.6f}', flush=True)
    out = args.out_dir / 'kenlm'
    out.mkdir(exist_ok=True)
    (out / f'{stem}.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
