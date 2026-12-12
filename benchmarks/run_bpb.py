"""Benchmark AnyGram (BPB-1 .. BPB-inf) on open Chinese / English / code corpora.

Fits ONE unbounded AnyGram model per tokenizer, then evaluates every finite order n and n=inf
from the same index. Results are written one JSON per (suite, tokenizer).
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, '/data/tokenizer/tmp/bpb2')
sys.path.insert(0, '/data/tokenizer/bytepiece/docs')

from any_gram import AnyGram  # noqa: E402
from eval_bpb2 import tokenize_cached, DATA_ROOT, SCALES  # noqa: E402
from eval_large_driver import tokenize_large_eval  # noqa: E402
from eval_inf_limit import load_model_path  # noqa: E402

OUT_DIR = Path('/data/tokenizer/tmp/any_gram_bench')
ORDERS = [1, 2, 3, 4, 5, 6, 8, 12, 'inf']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite', required=True, choices=['96m', '300m', '900m'])
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--threads', type=int, default=48)
    ap.add_argument('--m-prior', type=float, default=1e5)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    slice_dir = DATA_ROOT / SCALES[args.suite][0]

    for name in args.models:
        out_file = OUT_DIR / f'{args.suite}__{name}.json'
        if out_file.exists() and not args.force:
            continue
        lib, path = load_model_path(args.suite, name)
        t0 = time.perf_counter()
        tr = tokenize_cached(name, lib, path, slice_dir)
        ev = tokenize_large_eval(args.suite, name, lib, path)
        V = int(tr['vocab_size'])

        t_fit = time.perf_counter()
        lm = AnyGram(order='inf', m_prior=args.m_prior, n_threads=args.threads).fit(
            (tr['train_flat'], tr['train_lens']), vocab_size=V)
        fit_s = time.perf_counter() - t_fit

        tot_bytes = tot_tokens = 0
        tot_bits = {o: 0.0 for o in ORDERS}
        res = {
            'model_format': 'ANYGRAM1',
            'rss_unit': 'GB',
            'vocab_size': V,
            'train_tokens': int(len(tr['train_flat'])),
            'm_prior': args.m_prior,
            'fit_s': round(fit_s, 2),
            'global_discount': [round(x, 6) for x in lm.global_discount],
            'domains': {},
            'mixed': {},
        }

        for dom in ('zh', 'en', 'code'):
            flat, lens, nb = ev[f'eval_{dom}_flat'], ev[f'eval_{dom}_lens'], int(
                ev[f'eval_{dom}_bytes'])
            nt = len(flat)
            tot_bytes += nb
            tot_tokens += nt
            dom_entry = {'eval_bytes': nb, 'eval_tokens': nt, 'bpb': {}}
            for o in ORDERS:
                t_sc = time.perf_counter()
                bits, _ = lm.score((flat, lens), order=o)
                sc_s = time.perf_counter() - t_sc
                tot_bits[o] += bits
                dom_entry['bpb'][str(o)] = round(bits / nb, 4)
                if dom == 'code':
                    res.setdefault('score_mtok_per_s',
                                   {})[str(o)] = round(nt / max(sc_s, 1e-9) / 1e6, 1)
            res['domains'][dom] = dom_entry

        res['mixed']['btok'] = round(tot_bytes / tot_tokens, 3)
        res['mixed']['bpb'] = {str(o): round(tot_bits[o] / tot_bytes, 4) for o in ORDERS}
        res['peak_rss_gb'] = round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9, 2)
        res['total_s'] = round(time.perf_counter() - t0, 2)
        lm.free()

        tmp = out_file.with_suffix('.tmp')
        tmp.write_text(json.dumps(res, ensure_ascii=False, indent=2))
        tmp.replace(out_file)
        m = res['mixed']['bpb']
        print(
            f'[ANY-GRAM {args.suite}/{name}] fit={fit_s:.1f}s B/Tok={res["mixed"]["btok"]:.3f} '
            f'BPB1={m["1"]:.4f} BPB3={m["3"]:.4f} BPB6={m["6"]:.4f} BPB12={m["12"]:.4f} '
            f'BPB-inf={m["inf"]:.4f} (total={res["total_s"]:.1f}s)',
            flush=True)


if __name__ == '__main__':
    main()
