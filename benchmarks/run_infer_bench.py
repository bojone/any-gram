"""Steady-state inference (scoring) throughput and model load latency: any-gram vs KenLM.

Protocol (aligned with BytePiece benchmarks):
  - Mixed heldout set (ZH + EN + Code, SHA256-disjoint from train), up to the first 32 MB per domain
    (full heldout set at the 96M scale; identical document prefixes for every engine).
  - One warm-up pass (also initializes any-gram's per-order top-level cache), then best of
    2 timed runs (1T) or 3 timed runs (32T).
  - Reports 1-thread (1T) and 32-thread (32T) throughput in MB/s (10^6 bytes/s) and M tokens/s,
    plus cold model load latency in milliseconds measured in a fresh process.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, '/data/tokenizer/tmp/bpb2')
sys.path.insert(0, '/data/tokenizer/bytepiece/docs')

from any_gram import AnyGram  # noqa: E402
from eval_bpb2 import tokenize_cached, DATA_ROOT, SCALES  # noqa: E402
from eval_large_driver import tokenize_large_eval  # noqa: E402
from eval_inf_limit import load_model_path  # noqa: E402
from run_lm_compare import WORK, RESULTS_DIR, KENLM, KENLM_ENV, DOMS  # noqa: E402

SCORER = Path('/data/tokenizer/tmp/kenlm_scorer')
DOMAIN_MB_CAP = 32


def ensure_scorer() -> None:
    src = REPO / 'benchmarks/kenlm_scorer.cpp'
    if SCORER.exists() and SCORER.stat().st_mtime >= src.stat().st_mtime:
        return
    deps = Path('/data/tokenizer/tmp/kenlm_deps')
    lib_dir, inc_dir = KENLM / 'build/lib', deps / 'include'
    rpath = f'-Wl,-rpath,{lib_dir}:{deps / "lib"}'
    src_s, out_s = str(src), str(SCORER)
    cmd = [
        'g++', '-O3', '-std=c++17', '-DKENLM_MAX_ORDER=6', src_s, '-o', out_s, f'-I{KENLM}',
        f'-I{inc_dir}', f'-I{inc_dir / "eigen3"}', f'-L{lib_dir}', f'-L{deps / "lib"}', rpath,
        '-lkenlm', '-lpthread'
    ]
    subprocess.run(cmd, env=KENLM_ENV, check=True)


def rebuild_kenlm_if_missing(suite: str, model: str, order: int) -> dict:
    data_dir = WORK / 'data' / f'{suite}__{model}'
    kdir = WORK / 'kenlm' / f'{suite}__{model}' / f'o{order}'
    kdir.mkdir(parents=True, exist_ok=True)
    arpa = kdir / 'model.arpa'
    tmp_sort = WORK / 'sort_tmp'
    tmp_sort.mkdir(exist_ok=True)
    paths = {'probing': kdir / 'model.probing.klm', 'trie_q8': kdir / 'model.trie_q8.klm'}
    if all(p.exists() for p in paths.values()):
        return paths
    lmplz = str(KENLM / 'build/bin/lmplz')
    build_bin = str(KENLM / 'build/bin/build_binary')
    train_txt, arpa_txt, sort_dir = str(data_dir / 'train.txt'), str(arpa), str(tmp_sort) + '/'
    quiet = dict(env=KENLM_ENV, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ord_str = str(order)
    lmplz_cmd = [
        lmplz, '-o', ord_str, '-S', '8G', '-T', sort_dir, '--discount_fallback', '--text',
        train_txt, '--arpa', arpa_txt
    ]
    subprocess.run(lmplz_cmd, **quiet)
    for fmt, extra in [('probing', []), ('trie_q8', ['trie', '-q', '8', '-b', '8', '-a', '64'])]:
        if not paths[fmt].exists():
            subprocess.run([build_bin] + extra + [arpa_txt, str(paths[fmt])], **quiet)
    arpa.unlink(missing_ok=True)
    return paths


def cold_load_anygram_ms(ag_path: Path, threads: int) -> float:
    code = '\n'.join([
        'import sys, time', 'from any_gram import AnyGram', 't0 = time.perf_counter()',
        'lm = AnyGram.load(sys.argv[1], n_threads=int(sys.argv[2]))',
        'print((time.perf_counter() - t0) * 1000.0)', 'lm.free()'
    ])
    cmd = [sys.executable, '-c', code, str(ag_path), str(threads)]
    p = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, check=True)
    return float(p.stdout.strip())


def bench_kenlm(klm: Path, vocab_size: int, eval_bins: list[Path], max_docs: int, tot_bytes: int,
                tot_tokens: int, threads: int) -> dict:
    load_ms = None
    best_dt = float('inf')
    cmd = [str(SCORER), str(klm), str(vocab_size), str(threads), str(max_docs)]
    cmd += [str(b) for b in eval_bins]
    for _ in range(3 if threads == 1 else 4):  # 1 warm-up + timed runs
        t0 = time.perf_counter()
        p = subprocess.run(cmd, env=KENLM_ENV, capture_output=True, text=True, check=True)
        dt = time.perf_counter() - t0
        if load_ms is None:
            load_ms = float(p.stdout.split()[2])
        best_dt = min(best_dt, dt)
    return {
        'load_ms': round(load_ms, 1),
        'mb_per_s': round(tot_bytes / best_dt / 1e6, 1),
        'mtok_per_s': round(tot_tokens / best_dt / 1e6, 1),
    }


def bench_anygram(ag_path: Path, order, eval_data, tot_bytes: int, tot_tokens: int,
                  threads: int) -> dict:
    load_ms = cold_load_anygram_ms(ag_path, threads)
    # Steady-state throughput uses unpack=True (flat query arrays) when RAM is ample;
    # load_ms above still measures the default zero-copy succinct mmap load.
    lm = AnyGram.load(ag_path, n_threads=threads, unpack=True)
    best_dt = float('inf')
    for _ in range(3 if threads == 1 else 4):
        t0 = time.perf_counter()
        for flat, lens in eval_data:
            lm.score((flat, lens), order=order)
        best_dt = min(best_dt, time.perf_counter() - t0)
    lm.free()
    return {
        'load_ms': round(load_ms, 1),
        'mb_per_s': round(tot_bytes / best_dt / 1e6, 1),
        'mtok_per_s': round(tot_tokens / best_dt / 1e6, 1),
    }


def slice_eval(ev: dict, max_docs: int):
    eval_data, tot_bytes, tot_tokens = [], 0, 0
    for d in DOMS:
        flat = ev[f'eval_{d}_flat']
        lens = np.asarray(ev[f'eval_{d}_lens'], dtype=np.uint32)
        n_docs = min(len(lens), max_docs) if max_docs > 0 else len(lens)
        lens = lens[:n_docs]
        flat = flat[:int(lens.sum())]
        bpt = int(ev[f'eval_{d}_bytes']) / max(1, len(ev[f'eval_{d}_flat']))
        tot_bytes += int(round(len(flat) * bpt))
        tot_tokens += len(flat)
        eval_data.append((flat, lens))
    return eval_data, tot_bytes, tot_tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite', required=True)
    ap.add_argument('--model', required=True)
    args = ap.parse_args()
    ensure_scorer()

    lib, path = load_model_path(args.suite, args.model)
    tr = tokenize_cached(args.model, lib, path, DATA_ROOT / SCALES[args.suite][0])
    ev = tokenize_large_eval(args.suite, args.model, lib, path)
    vocab_size = int(tr['vocab_size'])
    eval_dir = WORK / 'data' / f'{args.suite}__{args.model}' / 'eval'
    eval_bins = [eval_dir / f'{d}.bin' for d in DOMS]

    docs_for_cap = []
    for d in DOMS:
        lens = np.asarray(ev[f'eval_{d}_lens'], dtype=np.uint32)
        bpt = int(ev[f'eval_{d}_bytes']) / max(1, len(ev[f'eval_{d}_flat']))
        docs_for_cap.append(int(np.searchsorted(np.cumsum(lens) * bpt, DOMAIN_MB_CAP * 1e6)) + 1)
    max_docs = min(min(docs_for_cap), min(len(ev[f'eval_{d}_lens']) for d in DOMS))
    eval_data, tot_bytes, tot_tokens = slice_eval(ev, max_docs)

    res = {
        'suite': args.suite,
        'tokenizer': args.model,
        'vocab_size': vocab_size,
        'eval_mb': round(tot_bytes / 1e6, 1),
        'eval_mtok': round(tot_tokens / 1e6, 2),
        'kenlm': {},
        'any_gram': {},
    }
    for n in (3, 6):
        paths = rebuild_kenlm_if_missing(args.suite, args.model, n)
        res['kenlm'][str(n)] = {}
        for fmt, klm in paths.items():
            res['kenlm'][str(n)][fmt] = {
                '1T': bench_kenlm(klm, vocab_size, eval_bins, max_docs, tot_bytes, tot_tokens, 1),
                '32T': bench_kenlm(klm, vocab_size, eval_bins, max_docs, tot_bytes, tot_tokens, 32),
            }
            print(f'[infer KenLM-{n} {fmt} {args.suite}/{args.model}] {res["kenlm"][str(n)][fmt]}',
                  flush=True)

    ag_path = WORK / 'ag' / f'{args.suite}__{args.model}' / 'model.agm'
    with ag_path.open('rb') as f:
        res['any_gram_format'] = f.read(8).decode('ascii')
    for o in (3, 6, 'inf'):
        res['any_gram'][str(o)] = {
            '1T': bench_anygram(ag_path, o, eval_data, tot_bytes, tot_tokens, 1),
            '32T': bench_anygram(ag_path, o, eval_data, tot_bytes, tot_tokens, 32),
        }
        print(f'[infer any-gram n={o} {args.suite}/{args.model}] {res["any_gram"][str(o)]}',
              flush=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f'infer_{args.suite}__{args.model}.json').write_text(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
