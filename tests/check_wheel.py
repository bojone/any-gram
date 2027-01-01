"""Check the installed wheel from the sdist's tests, tools and benchmarks."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from sysconfig import get_path
import tempfile
import unittest

import numpy as np

import any_gram
import any_gram._core as extension


def msvc_env():
    if sys.platform != 'win32' or (os.environ.get('INCLUDE') and os.environ.get('LIB')):
        return
    programs = os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)')
    vswhere = Path(programs) / 'Microsoft Visual Studio/Installer/vswhere.exe'
    root = subprocess.check_output(
        [str(vswhere), '-latest', '-products', '*', '-requires',
         'Microsoft.VisualStudio.Component.VC.Tools.x86.x64', '-property', 'installationPath'],
        text=True).strip()
    script = Path(root) / 'Common7/Tools/VsDevCmd.bat'
    dump = subprocess.check_output(f'"{script}" -arch=x64 -host_arch=x64 >nul && set',
                                   shell=True, text=True)
    keys = {k.upper(): (k, v) for k, v in os.environ.items()}
    for line in dump.splitlines():
        key, sep, value = line.partition('=')
        if not sep or key.startswith('='):
            continue
        old = keys.get(key.upper())
        name = old[0] if old else key
        if old is None or old[1] != value:
            os.environ[name] = value


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bytepiece', action='store_true', help='exercise the installed BytePiece trainer')
    args = parser.parse_args()
    msvc_env()
    package = Path(get_path('platlib')) / 'any_gram'
    assert (package / '__init__.py').samefile(any_gram.__file__), any_gram.__file__
    assert any_gram.__version__ == version('any-gram')
    assert any_gram._binding._prebuilt_path() is not None, 'prebuilt extension missing'
    with any_gram.AnyGram(2).fit([[0, 1, 2, 0, 1], [1, 2, 3]], 4) as model:
        assert Path(model._lib._name).samefile(extension.__file__), model._lib._name
        for order in (2, 'inf'):
            assert len(model.gen([0, 1], order=order, cache=True, max_tokens=8, seed=42)) == 8
        assert len(model.delta_bits([([1], [2, 3])], order=6, cache=True)) == 1
    if args.bytepiece:
        from bytepiece import Trainer
        docs = ['hello world', 'hello 世界', 'world hello'] * 20
        tok = Trainer(max_vocab_size=264, order='inf').train(docs, workers=2, verbose=False)
        assert tok.decode(tok.encode(docs[1])) == docs[1]
    with tempfile.TemporaryDirectory() as folder:
        corpus = Path(folder) / 'corpus.npz'
        rules = Path(folder) / 'rules.json'
        np.savez(corpus, vocab_size=4, train_ids=np.array([3, 2, 3, 0, 1], np.uint32),
                 train_lens=np.array([3, 2], np.uint32), train_bytes=7,
                 test_ids=np.array([3, 2], np.uint32), test_lens=np.array([2], np.uint32), test_bytes=3)
        rules.write_text('[[[3], [0, 1]]]', encoding='utf-8')
        output = subprocess.check_output([sys.executable, '-IB', 'benchmarks/benchmark.py',
                                          str(corpus), '--rules', str(rules)])
        result = json.loads(output)
        assert [row['cache'] for row in result['results']] == [False, True]
        for row in result['results']:
            assert len(row['delta_bits']['inf']['values']) == 1
    suite = unittest.defaultTestLoader.discover('tests')
    assert suite.countTestCases(), 'no tests discovered'
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
