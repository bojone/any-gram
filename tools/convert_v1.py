"""Rebuild an ANYGRAM2 model from the token stream stored in an ANYGRAM1 file."""

import argparse
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from any_gram import AnyGram


def _documents(stream, sep, chunk_size=1 << 22):
    """Decode SEP doc_0 SEP ... SEP, keeping empty documents and bounding scratch space."""
    if not len(stream):
        return np.empty(0, np.uint32), np.empty(0, np.uint32)
    if len(stream) < 2 or stream[0] != sep or stream[-1] != sep:
        raise ValueError('invalid ANYGRAM1 document boundaries')
    flat = np.empty(len(stream), np.uint32)
    lengths = []
    used = last = 0
    for start in range(1, len(stream), chunk_size):
        block = stream[start:start + chunk_size]
        boundary = block == sep
        tokens = block[~boundary]
        flat[used:used + len(tokens)] = tokens
        used += len(tokens)
        ends = start + np.flatnonzero(boundary)
        if len(ends):
            sizes = np.diff(ends, prepend=last) - 1
            if sizes.max() > 0xffffffff:
                raise ValueError('document length exceeds uint32')
            lengths.append(sizes.astype(np.uint32))
            last = ends[-1]
    return flat[:used], np.concatenate(lengths)


def _read_v1(path):
    data = np.memmap(path, mode='r', dtype=np.uint8)
    if len(data) < 80 or data[:8].tobytes() != b'ANYGRAM1':
        raise ValueError('expected an ANYGRAM1 model')
    vocab, order, _prior, _eps, flags, reserved = struct.unpack_from('<Ii2d24xII', data, 8)
    if order == 1:
        raise ValueError('unigram-only model: refit from the original corpus')
    if not 0 < vocab < 1 << 23 or order < 0 or flags not in (0, 1) or reserved:
        raise ValueError('invalid ANYGRAM1 header')
    w = 8 if flags else 4
    size, link, root, edge, token, padding = struct.unpack_from('<Q4BI', data, 64)
    if (size != 8 or padding or link not in (4, w) or root not in (4, w) or edge not in (6, 8)
            or token != (2 if vocab < 65535 else 4)):
        raise ValueError('invalid ANYGRAM1 layout')

    # Packed six-byte edges are counted in bytes. All blocks have an aligned uint64 count.
    widths = (1, link, 1, 8, w, root, 1, 8, w, 8, 2, 8, 8, 1 if edge == 6 else 8, 1, 8, 4, 1, 8, w,
              8, 24, 8, token, 8, 8, 24)
    pos = 64
    counts = []
    for i, width in enumerate(widths):
        if pos + 8 > len(data):
            raise ValueError('truncated ANYGRAM1 model')
        count, = struct.unpack_from('<Q', data, pos)
        counts.append(count)
        if i == 23:
            offset = pos + 8
        pos += 8 + ((count * width + 7) & ~7)
    if pos != len(data) or counts[24:26] != [vocab, vocab] or not counts[26]:
        raise ValueError('invalid ANYGRAM1 block lengths')
    stream = np.frombuffer(data, dtype=f'<u{token}', count=counts[23], offset=offset)
    return _documents(stream, vocab), vocab


def convert(source, target, n_threads=32, cache=None):
    target = Path(target)
    if os.path.lexists(target):
        raise FileExistsError(f'refusing to overwrite {target}')
    docs, vocab = _read_v1(source)
    with AnyGram(n_threads=n_threads) as lm:
        lm.fit(docs, vocab_size=vocab)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as folder:
            tmp = Path(folder) / 'model.agm'
            lm.save(tmp, cache=cache)
            os.link(tmp, target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', help='input ANYGRAM1 file')
    parser.add_argument('target', help='new ANYGRAM2 file')
    parser.add_argument('--threads', type=int, default=32)
    parser.add_argument('--no-cache', action='store_true', help='omit the prefix-cache section on disk')
    args = parser.parse_args()
    try:
        convert(
            args.source,
            args.target,
            n_threads=args.threads,
            cache=False if args.no_cache else None,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
