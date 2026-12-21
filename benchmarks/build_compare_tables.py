"""Validate run_bpb.py results and export data tables without rewriting the guides."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from any_gram import __version__
from run_bpb import MODES, ORDERS


def build_row(run):
    if run['version'] != __version__ or run['model_format'] != 'ANYGRAM2':
        raise ValueError(f'expected any-gram {__version__} and ANYGRAM2')
    train = run['train']
    times = (run['fit_s'], run['save_s'], run['build_s'])
    if not all(math.isfinite(x) and x > 0
               for x in times) or not math.isclose(sum(times[:2]), times[2]):
        raise ValueError('inconsistent fit, save and build times')
    if min(train['docs'], train['tokens'], run['peak_rss_bytes'], run['model_bytes']) <= 0:
        raise ValueError('invalid training dimensions or footprint')
    return dict(version=run['version'],
                model_format=run['model_format'],
                suite=run['suite'],
                model=run['model'],
                vocab_size=run['vocab_size'],
                threads=run['threads'],
                score_threads=run['score_threads'],
                m_prior=run['m_prior'],
                train_docs=train['docs'],
                train_tokens=train['tokens'],
                fit_s=f'{times[0]:.6f}',
                save_s=f'{times[1]:.6f}',
                build_s=f'{times[2]:.6f}',
                peak_rss_bytes=run['peak_rss_bytes'],
                model_bytes=run['model_bytes'],
                ids_sha256=train['ids_sha256'],
                lens_sha256=train['lens_sha256'])


def score_rows(run, split, data):
    domains = data['domains']
    total = data['mixed']
    docs = sum(d['docs'] for d in domains.values())
    for key in ('bytes', 'tokens'):
        if total[key] <= 0 or total[key] != sum(d[key] for d in domains.values()):
            raise ValueError(f'{split}: inconsistent {key}')
    modes = total['bpb']
    if set(modes) not in ({'word'}, set(MODES)):
        raise ValueError(f'{split}: incomplete query modes')
    for mode, summary in modes.items():
        for domain, counts in [*domains.items(), ('mixed', total)]:
            row = dict(version=run['version'],
                       suite=run['suite'],
                       model=run['model'],
                       vocab_size=run['vocab_size'],
                       split=split,
                       mode=mode,
                       domain=domain,
                       docs=counts.get('docs', docs),
                       tokens=counts['tokens'],
                       bytes=counts['bytes'])
            for order in map(str, ORDERS):
                if domain == 'mixed':
                    bits = sum(d['bits'][mode][order] for d in domains.values())
                    if not math.isclose(bits / total['bytes'], summary[order], rel_tol=1e-12):
                        raise ValueError(f'{split}/{mode}: inconsistent mixed BPB-{order}')
                else:
                    bits = counts['bits'][mode][order]
                if not math.isfinite(bits) or bits < 0:
                    raise ValueError(f'{split}/{domain}: invalid bit count')
                row['bpb_' + order] = f'{bits / counts["bytes"]:.10f}'
            yield row


def comparison_rows(path, run):
    timing_path = path.parent / 'inference' / path.name
    if not timing_path.is_file():
        return
    timed = json.loads(timing_path.read_text())
    if any(run[k] != timed[k] for k in ('version', 'model', 'suite')):
        raise ValueError(f'{path}: scoring and timing runs differ')
    kenlm = {}
    if 'kenlm' in timed:
        kenlm = json.loads((path.parent / 'kenlm' / path.name).read_text())
    for engine in ('any_gram', 'kenlm'):
        for key, results in timed.get(engine, {}).items():
            if engine == 'any_gram':
                layout, order, mode = key.split('-')
                size = run['model_bytes']
                bpb = run['mixed']['bpb'][mode][order]
            else:
                order, layout = key.split('-')
                mode = 'word'
                size = kenlm[key]['model_bytes']
                bpb = sum(kenlm[key]['bits'].values()) / run['mixed']['bytes']
            for threads, row in results.items():
                times = row['score_s']
                if len(times) != timed['repeats'] or not all(
                        math.isfinite(t) and t > 0 for t in times):
                    raise ValueError(f'{path}: invalid timings')
                elapsed = statistics.median(times)
                yield dict(version=run['version'],
                           suite=run['suite'],
                           model=run['model'],
                           vocab_size=run['vocab_size'],
                           engine=engine,
                           layout=layout,
                           order=order,
                           mode=mode,
                           model_bytes=size,
                           full_bpb=f'{bpb:.10f}',
                           threads=threads,
                           load_ms=f'{row["load_ms"]:.4f}',
                           repeats=len(times),
                           timed_bytes=timed['eval_bytes'],
                           timed_tokens=timed['eval_tokens'],
                           median_s=f'{elapsed:.9f}',
                           mb_s=f'{timed["eval_bytes"] / elapsed / 1e6:.4f}',
                           mtok_s=f'{timed["eval_tokens"] / elapsed / 1e6:.4f}')


def write_table(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'{path}: {len(rows)} rows')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, help='Directory of run_bpb.py JSON results')
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    models, scores, comparisons, sizes = [], [], [], {}
    for path in sorted(args.results.glob('*__*.json')):
        run = json.loads(path.read_text(encoding='utf-8'))
        if path.stem != f'{run["suite"]}__{run["model"]}':
            raise ValueError(f'{path}: result name and model disagree')
        models.append(build_row(run))
        for split in ('main', 'extra'):
            if split == 'extra' and split not in run:
                continue
            data = run if split == 'main' else run[split]
            key = run['suite'], split
            sizes_by_domain = {k: (d['docs'], d['bytes']) for k, d in data['domains'].items()}
            if sizes.setdefault(key, sizes_by_domain) != sizes_by_domain:
                raise ValueError(f'{path}: document or byte count differs within {key}')
            scores.extend(score_rows(run, split, data))
        comparisons.extend(comparison_rows(path, run))
    if not models:
        parser.error('no benchmark results found')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_table(args.out_dir / 'build.csv', models)
    write_table(args.out_dir / 'bpb.csv', scores)
    if comparisons:
        write_table(args.out_dir / 'comparison.csv', comparisons)


if __name__ == '__main__':
    main()
