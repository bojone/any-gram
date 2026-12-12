"""Fair head-to-head benchmark: any-gram vs KenLM 0.3.0 (probing & quantized trie) vs infini-gram.

Every engine is trained in its own subprocess under `/usr/bin/time -v` to record wall time and
peak physical RSS without cross-library memory high-water contamination. All engines consume the
exact same tokenized stream and are scored on the same strictly disjoint heldout documents.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import resource
import shutil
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

WORK = Path(os.environ.get('ANY_GRAM_WORK', '/data/tokenizer/tmp/lm_compare_work'))
RESULTS_DIR = Path('/data/tokenizer/tmp/lm_compare_results')
KENLM = Path('/data/tokenizer/tmp/kenlm_src/kenlm-0.3.0')
KENLM_ENV = {
    **os.environ,
    'LD_LIBRARY_PATH': f'/data/tokenizer/tmp/kenlm_deps/lib:{KENLM}/build/lib',
    'OMP_NUM_THREADS': '48',
}
AG_ORDERS = [1, 2, 3, 4, 5, 6, 8, 12, 'inf']
DOMS = ('zh', 'en', 'code')


def write_bin(path: Path, flat: np.ndarray, lens: np.ndarray):
    lens = np.asarray(lens, dtype=np.uint32)
    flat = np.asarray(flat, dtype=np.uint32)
    with open(path, 'wb') as f:
        f.write(np.uint32(len(lens)).tobytes())
        f.write(lens.tobytes())
        f.write(flat.tobytes())


def write_txt(bin_path: Path, txt_path: Path, flat: np.ndarray, lens: np.ndarray):
    helper = Path('/data/tokenizer/tmp/bin2txt')
    if helper.exists():
        subprocess.run([str(helper), str(bin_path), str(txt_path)], check=True)
        return
    off = 0
    with open(txt_path, 'w') as f:
        for n in lens.tolist():
            if n > 0:
                f.write(' '.join(map(str, flat[off:off + n].tolist())) + '\n')
            off += n


def run_timed(cmd: list[str], env=None, cwd=None) -> dict:
    """Run cmd in a fresh wrapper process and read the kernel-tracked peak RSS of its children."""
    wrapper = (
        'import json, resource, subprocess, sys, time\n'
        't0 = time.perf_counter()\n'
        'p = subprocess.run(sys.argv[2:], capture_output=True, text=True)\n'
        'if p.returncode != 0:\n'
        '    sys.stderr.write(p.stderr)\n'
        '    sys.exit(p.returncode)\n'
        'rss_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss\n'
        'with open(sys.argv[1], "w") as f:\n'
        '    json.dump({"wall_s": time.perf_counter() - t0, "rss_kb": rss_kb, "stdout": p.stdout}, f)\n'
    )
    meta_path = WORK / f'timed_{os.getpid()}_{time.time_ns()}.json'
    t0 = time.perf_counter()
    subprocess.run([sys.executable, '-c', wrapper, str(meta_path)] + cmd,
                   env=env,
                   cwd=cwd,
                   check=True)
    meta = json.loads(meta_path.read_text())
    meta_path.unlink(missing_ok=True)
    return {
        'wall_s': round(time.perf_counter() - t0, 2),
        'peak_rss_gb': round(meta['rss_kb'] * 1024 / 1e9, 2),
        'stdout': meta['stdout'].strip(),
    }


def worker_anygram(args):
    V = int(args.vocab_size)
    flat = np.memmap(args.train_bin, dtype=np.uint32, mode='r', offset=0)
    n_docs = int(flat[0])
    lens = np.asarray(flat[1:1 + n_docs])
    toks = np.asarray(flat[1 + n_docs:])
    t0 = time.perf_counter()
    lm = AnyGram(order='inf', n_threads=args.threads).fit((toks, lens), vocab_size=V)
    fit_only_s = time.perf_counter() - t0
    lm.save(args.model_out)
    fit_s = time.perf_counter() - t0
    peak_rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9
    if args.res_out is None:
        return
    res = {
        'model_format': 'ANYGRAM1',
        'rss_unit': 'GB',
        'fit_s': round(fit_s, 2),
        'fit_only_s': round(fit_only_s, 2),
        'save_s': round(fit_s - fit_only_s, 2),
        'peak_rss_gb': round(peak_rss_gb, 2),
        'global_discount': list(lm.global_discount),
        'bpb': {},
        'domains': {},
        'score_mtok_s': {}
    }
    total_bits = {str(o): 0.0 for o in AG_ORDERS}
    total_bytes = 0
    for dom in DOMS:
        fbin = args.eval_dir / f'{dom}.bin'
        ef = np.memmap(fbin, dtype=np.uint32, mode='r', offset=0)
        nd = int(ef[0])
        el = np.asarray(ef[1:1 + nd])
        et = np.asarray(ef[1 + nd:])
        nb = int((args.eval_dir / f'{dom}.bytes').read_text())
        total_bytes += nb
        res['domains'][dom] = {}
        for o in AG_ORDERS:
            t0 = time.perf_counter()
            bits, nt = lm.score((et, el), order=o)
            total_bits[str(o)] += bits
            dt = time.perf_counter() - t0
            res['domains'][dom][str(o)] = round(bits / nb, 4)
            if dom == 'code':
                res['score_mtok_s'][str(o)] = round(nt / dt / 1e6, 1)
    res['bpb'] = {o: round(bits / total_bytes, 4) for o, bits in total_bits.items()}
    Path(args.res_out).write_text(json.dumps(res))


def run_infini_gram_bench(train_flat: np.ndarray, train_lens: np.ndarray, work: Path) -> dict:
    ig_dir = work / 'infini_gram_idx'
    ig_dir.mkdir(parents=True, exist_ok=True)
    tok_path = ig_dir / 'tokens.u32'
    len_path = ig_dir / 'lens.u64'
    out_dir = ig_dir / 'index'
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / 'table.0').exists():
        train_flat.astype('<u4').tofile(tok_path)
        train_lens.astype('<u8').tofile(len_path)
        timed = run_timed(
            ['/data/tokenizer/tmp/bpb2/sa_build',
             str(tok_path),
             str(len_path),
             str(out_dir)])
    else:
        timed = {'wall_s': None, 'peak_rss_gb': None}
    idx_bytes = sum(p.stat().st_size for p in out_dir.glob('*') if p.is_file())
    return {
        'index_mb': round(idx_bytes / 1e6, 1),
        'build_s': timed['wall_s'],
        'peak_rss_gb': timed['peak_rss_gb'],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite', default='96m')
    ap.add_argument('--model', default='bp_0.9.3_small_16k')
    ap.add_argument('--kenlm-orders', type=int, nargs='+', default=[3, 6])
    ap.add_argument('--threads', type=int, default=48)
    ap.add_argument('--worker-anygram', action='store_true')
    ap.add_argument('--train-bin', type=Path)
    ap.add_argument('--eval-dir', type=Path)
    ap.add_argument('--vocab-size', type=int)
    ap.add_argument('--model-out', type=Path)
    ap.add_argument('--res-out', type=Path)
    ap.add_argument(
        '--prepare-only',
        action='store_true',
        help='Write tokenized data, fit any-gram, and build KenLM binaries without scoring')
    ap.add_argument('--retime-anygram',
                    action='store_true',
                    help='Re-run only the any-gram worker and update its entry in the result JSON')
    args = ap.parse_args()

    if args.worker_anygram:
        worker_anygram(args)
        return

    WORK.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / f'{args.suite}__{args.model}.json'
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if out_file.exists() and not (args.prepare_only or args.retime_anygram):
        print(f'[skip] {out_file} exists')
        return

    lib, path = load_model_path(args.suite, args.model)
    tr = tokenize_cached(args.model, lib, path, DATA_ROOT / SCALES[args.suite][0])
    ev = tokenize_large_eval(args.suite, args.model, lib, path)
    V = int(tr['vocab_size'])

    data_dir = WORK / 'data' / f'{args.suite}__{args.model}'
    eval_dir = data_dir / 'eval'
    eval_dir.mkdir(parents=True, exist_ok=True)
    train_bin = data_dir / 'train.bin'
    train_txt = data_dir / 'train.txt'
    if not train_bin.exists():
        write_bin(train_bin, tr['train_flat'], tr['train_lens'])
    if not train_txt.exists():
        write_txt(train_bin, train_txt, tr['train_flat'], tr['train_lens'])
    for dom in DOMS:
        ebin = eval_dir / f'{dom}.bin'
        if not ebin.exists():
            write_bin(ebin, ev[f'eval_{dom}_flat'], ev[f'eval_{dom}_lens'])
            (eval_dir / f'{dom}.bytes').write_text(str(int(ev[f'eval_{dom}_bytes'])))
    tot_bytes = {dom: int(ev[f'eval_{dom}_bytes']) for dom in DOMS}
    all_bytes = sum(tot_bytes.values())

    res = json.loads(out_file.read_text()) if args.retime_anygram else {
        'suite': args.suite,
        'tokenizer': args.model,
        'vocab_size': V,
        'train_tokens': int(len(tr['train_flat'])),
        'kenlm': {}
    }

    # 1. any-gram (fresh subprocess recording fit+save wall time and kernel peak RSS)
    ag_dir = WORK / 'ag' / f'{args.suite}__{args.model}'
    ag_dir.mkdir(parents=True, exist_ok=True)
    ag_model = ag_dir / 'model.agm'
    if args.prepare_only and ag_model.exists():
        print(f'[skip ag] {ag_model} exists', flush=True)
    else:
        ag_res = None if args.prepare_only else ag_dir / 'res.json'
        ag_cmd = [
            sys.executable,
            str(Path(__file__).resolve()), '--worker-anygram', '--train-bin',
            str(train_bin), '--eval-dir',
            str(eval_dir), '--vocab-size',
            str(V), '--model-out',
            str(ag_model), '--threads',
            str(args.threads)
        ]
        if ag_res is not None:
            ag_cmd += ['--res-out', str(ag_res)]
        run_timed(ag_cmd)
        if not args.prepare_only:
            res['any_gram'] = {
                'model_mb': round(ag_model.stat().st_size / 1e6, 1),
                **json.loads(ag_res.read_text()),
            }
            ag = res['any_gram']
            print(
                f'[any-gram {args.suite}/{args.model}] fit+save={ag["fit_s"]}s '
                f'rss={ag["peak_rss_gb"]}GB BPB6={ag["bpb"]["6"]} BPBinf={ag["bpb"]["inf"]}',
                flush=True)
    if args.retime_anygram:
        out_file.write_text(json.dumps(res, indent=2))
        return

    # 2. KenLM (probing + quantized trie)
    tmp_sort = WORK / 'sort_tmp'
    tmp_sort.mkdir(exist_ok=True)
    for n in args.kenlm_orders:
        kdir = WORK / 'kenlm' / f'{args.suite}__{args.model}' / f'o{n}'
        kdir.mkdir(parents=True, exist_ok=True)
        arpa = kdir / 'model.arpa'
        klms = {fmt: kdir / f'model.{fmt}.klm' for fmt in ('probing', 'trie_q8')}
        if not (args.prepare_only or out_file.exists()):
            for p in klms.values():
                p.unlink(missing_ok=True)
        conv_stats = {}
        if not all(p.exists() for p in klms.values()):
            t_lmplz = run_timed([
                str(KENLM / 'build/bin/lmplz'), '-o',
                str(n), '-S', '8G', '-T',
                str(tmp_sort) + '/', '--discount_fallback', '--text',
                str(train_txt), '--arpa',
                str(arpa)
            ],
                                env=KENLM_ENV)
            for fmt, extra in [('probing', []),
                               ('trie_q8', ['trie', '-q', '8', '-b', '8', '-a', '64'])]:
                if not klms[fmt].exists():
                    conv_stats[fmt] = run_timed([str(KENLM / 'build/bin/build_binary')] + extra +
                                                [str(arpa), str(klms[fmt])],
                                                env=KENLM_ENV)
            arpa.unlink()  # free disk after both binaries are built
            print(f'[KenLM-{n} {args.suite}/{args.model}] lmplz+binary={t_lmplz["wall_s"]}s',
                  flush=True)
        if args.prepare_only:
            continue

        entry = {
            'lmplz_s': t_lmplz['wall_s'],
            'lmplz_rss_gb': t_lmplz['peak_rss_gb'],
            'formats': {}
        }
        for fmt, klm in klms.items():
            t_bin = conv_stats[fmt]
            dom_bpb, dom_speed, tot_b = {}, {}, 0.0
            for dom in DOMS:
                nt = len(ev[f'eval_{dom}_flat'])
                t_sc = time.perf_counter()
                sc = run_timed([
                    '/data/tokenizer/tmp/kenlm_scorer',
                    str(klm),
                    str(V),
                    str(args.threads), '0',
                    str(eval_dir / f'{dom}.bin')
                ],
                               env=KENLM_ENV)
                dt = time.perf_counter() - t_sc
                bits = float(sc['stdout'].split()[0])
                tot_b += bits
                dom_bpb[dom] = round(bits / tot_bytes[dom], 4)
                if dom == 'code':
                    dom_speed['code'] = round(nt / dt / 1e6, 1)
            entry['formats'][fmt] = {
                'convert_s': t_bin['wall_s'],
                'convert_rss_gb': t_bin['peak_rss_gb'],
                'model_mb': round(klm.stat().st_size / 1e6, 1),
                'bpb': round(tot_b / all_bytes, 4),
                'domains': dom_bpb,
                'score_mtok_s': dom_speed,
            }
        res['kenlm'][str(n)] = entry

    if args.prepare_only:
        return

    # 3. Official infini-gram index size & build time
    out_file.write_text(json.dumps(res, indent=2))
    res['infini_gram'] = run_infini_gram_bench(tr['train_flat'], tr['train_lens'], data_dir)
    out_file.write_text(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
