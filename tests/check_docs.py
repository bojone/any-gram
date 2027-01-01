"""Documentation, GitHub MathJax, and source-navigation linter.

Zero third-party dependencies; compatible with Python 3.8+.
Run directly from the repository root:
    python3 tests/check_docs.py
    python3 tests/check_docs.py --sync-links  # refresh implementation source links first

Enforced checks:
  1. Balanced ``$$ ... $$`` display math fences on dedicated start/end lines.
  2. No bare inline ``$...$`` math (require ``$`...`$``) and balanced inline delimiters.
  3. No raw ``<`` or ``>`` inside display or inline math (require ``\\lt`` / ``\\gt``).
  4. No GitHub CommonMark unescaping hazards inside ``$$ ... $$`` (``\\,``, ``\\;``,
     ``\\!``, ``\\{``, ``\\}``, mid-line ``\\\\``, ``\\thickspace``, ``\\operatorname``,
     raw ``_``/``^`` inside ``\\text{...}``, paired emphasis underscores, or list markers).
  5. No unescaped ``|`` inside inline math on Markdown table rows.
  6. All relative Markdown links/images and HTML ``<a href>`` / ``<img src>`` paths
     and ``#anchor`` targets exist (GitHub-compatible Chinese + English slugs).
  7. Bilingual file pairs and matching Python and C++ examples.
  8. ``any_gram/_core.cpp`` top Section Map matches body chapter banners with zero
     line-range drift, and section citations in docs refer to valid sections.
  9. Global version consistency across ``pyproject.toml``, ``any_gram/__init__.py``,
     ``README.md``, ``README_en.md``, and ``docs/CHANGELOG.md``.
 10. Internal development codename guard across all ``*.md`` and ``tests/test_any_gram.py``.
 11. Unit-test count sync, parameter layouts and native function names.
 12. Bilingual benchmark tables and selected results recomputed from CSV.
"""

from __future__ import annotations

import csv
import re
import sys
import unicodedata
from itertools import zip_longest
from math import isclose
from pathlib import Path
from statistics import mean, median
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parent.parent
_CM_PUNCT_RE = re.compile(r'\\([!"#$%&\'()*+,\-./:;<=>?@\[\\\]^_`{|}~])')

_FORBIDDEN_PATTERNS = [
    (re.compile(r'any-gram-mle|\bAGMLE1\b', re.I), 'internal codename'),
    (re.compile(r'旧\s*0\.2\.0|\bold\s+0\.2\.0\b', re.I), 'internal historical-version reference'),
    (re.compile(r'(?<![A-Za-z0-9_])V[78](?![A-Za-z0-9_])|\bRC\d+\b'), 'internal milestone'),
    (re.compile(r'预发布|\bprerelease\b', re.I), 'internal prerelease reference'),
]


def _strip_fenced_code(text: str) -> str:
    """Replace fenced code blocks with equivalent newlines to preserve line numbers."""
    return re.sub(
        r'^[ \t]*```.*?^[ \t]*```[ \t]*$',
        lambda m: '\n' * m.group(0).count('\n'),
        text,
        flags=re.S | re.M,
    )


def _emphasis_start(block: str) -> int | None:
    """Return index of first pair of isolated underscores that trigger CommonMark emphasis."""
    def boundary(ch: str) -> bool:
        return ch.isspace() or unicodedata.category(ch)[0] in 'PS'

    start: int | None = None
    for match in re.finditer(r'(?<![\\_])_(?!_)', block):
        i = match.start()
        left = block[i - 1] if i else ' '
        right = block[i + 1] if i + 1 < len(block) else ' '
        if start is not None and not left.isspace() and boundary(right):
            return start
        if boundary(left) and not right.isspace():
            start = i
    return None


def _github_slug(heading: str) -> str:
    """Approximate GitHub heading anchor slugification for English and CJK titles."""
    s = re.sub(r'\$`([^`]*)`\$', r'\1', heading)
    s = re.sub(r'`([^`]*)`', r'\1', s)
    s = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', s)
    s = re.sub(r'<[^>]+>', '', s)
    s = s.strip().lower()
    out: list[str] = []
    for ch in s:
        if ch == ' ':
            out.append('-')
        elif ch == '-' or unicodedata.category(ch)[0] in ('L', 'N'):
            out.append(ch)
    return ''.join(out)


def _collect_anchors(text: str) -> set[str]:
    no_code = _strip_fenced_code(text)
    anchors: set[str] = set()
    seen: dict[str, int] = {}
    for m in re.finditer(r'^#{1,6}\s+(.+?)\s*$', no_code, flags=re.M):
        base = _github_slug(m.group(1))
        idx = seen.get(base, 0)
        seen[base] = idx + 1
        anchors.add(base if idx == 0 else f'{base}-{idx}')
    return anchors


def _check_link_target(
    path: Path,
    rel: Path,
    line_no: int,
    href: str,
    anchor_cache: dict[Path, set[str]],
    errs: list[str],
) -> None:
    href = href.strip()
    if not href or href.startswith(('http://', 'https://', 'mailto:', 'data:')):
        return
    if href.startswith('<') and href.endswith('>'):
        href = href[1:-1].strip()
    # Drop optional Markdown link title: path "title"
    if ' ' in href and not (path.parent / href).exists():
        href = href.split()[0]
    target_s, _, frag = href.partition('#')
    target = (path.parent / target_s).resolve() if target_s else path.resolve()
    if not target.exists():
        errs.append(f'{rel}:{line_no}: broken link or asset target {href!r}')
        return
    if frag and target.suffix == '.md':
        if target not in anchor_cache:
            anchor_cache[target] = _collect_anchors(target.read_text(encoding='utf-8'))
        if frag not in anchor_cache[target]:
            errs.append(f'{rel}:{line_no}: broken anchor #{frag} in {target.name}')


def check_markdown_file(path: Path, anchor_cache: dict[Path, set[str]]) -> list[str]:
    rel = path.relative_to(ROOT)
    txt = path.read_text(encoding='utf-8')
    errs: list[str] = []

    no_code = _strip_fenced_code(txt)
    lines = no_code.splitlines()

    # Rule 1: Balanced $$ display blocks on dedicated start/end lines.
    fence_lines: list[int] = []
    for idx, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped == '$$':
            fence_lines.append(idx)
        else:
            clean_line = re.sub(r'\$`[^`]*`\$', '', line)
            clean_line = re.sub(r'`[^`]*`', '', clean_line)
            if re.search(r'(?<!\\)\$\$', clean_line):
                errs.append(
                    f'{rel}:{idx}: $$ display math delimiter must occupy its own line'
                )
    if len(fence_lines) % 2 != 0:
        errs.append(
            f'{rel}:{fence_lines[-1]}: unbalanced $$ display math fence (count={len(fence_lines)})'
        )

    # Extract only valid line-delimited $$ ... $$ display blocks for display-math checks.
    disp_spans: list[tuple[int, int]] = []
    if len(fence_lines) >= 2:
        line_offsets = [0]
        for raw_ln in no_code.splitlines(keepends=True):
            line_offsets.append(line_offsets[-1] + len(raw_ln))
        for k in range(0, len(fence_lines) - 1, 2):
            l_start = fence_lines[k]
            l_end = fence_lines[k + 1]
            c_start = line_offsets[l_start]  # char right after opening $$ line
            c_end = line_offsets[l_end - 1]  # char at start of closing $$ line
            disp_spans.append((c_start, c_end))

            blk = no_code[c_start:c_end]
            line0 = l_start + 1

            # Rule 4: CommonMark hazards inside $$ blocks.
            for i, line in enumerate(blk.splitlines(), line0):
                if re.match(r' {0,3}(?:[-+*]|1[.)])[ \t]+', line):
                    errs.append(f'{rel}:{i}: list marker splits $$ block; move the operator to the preceding line')
            emp = _emphasis_start(blk)
            if emp is not None:
                ln = line0 + blk[:emp].count('\n')
                errs.append(
                    f'{rel}:{ln}: paired underscores inside $$ can trigger CommonMark emphasis'
                )
            for pm in _CM_PUNCT_RE.finditer(blk):
                ch = pm.group(1)
                if ch == '\\' and re.match(r'[ \t]*(?:\n|$)', blk[pm.end():]):
                    continue
                ln = line0 + blk[:pm.start()].count('\n')
                if ch == '\\':
                    errs.append(
                        f'{rel}:{ln}: mid-line \\\\ inside $$ (put a newline after \\\\)'
                    )
                else:
                    errs.append(
                        f'{rel}:{ln}: \\{ch} inside $$ is unescaped by GitHub CommonMark '
                        '(use \\thinspace / \\quad / \\lbrace / \\rbrace)'
                    )
            for arg in re.finditer(r'\\(?:text[a-z]*|mbox|hbox)\s*\{[^{}$]*?(?<!\\)([_^])', blk):
                ln = line0 + blk[:arg.start(1)].count('\n')
                errs.append(
                    f'{rel}:{ln}: raw {arg.group(1)!r} inside text macro in $$'
                )
            for macro, hint in (
                (r'\thickspace', r'\thinspace or \quad'),
                (r'\operatorname', r'\mathrm'),
            ):
                pos = blk.find(macro)
                if pos != -1:
                    ln = line0 + blk[:pos].count('\n')
                    errs.append(f'{rel}:{ln}: unsupported {macro} inside $$ (use {hint})')
            # Rule 3 (display): no raw < or >.
            for cm in re.finditer(r'[<>]', blk):
                ln = line0 + blk[:cm.start()].count('\n')
                errs.append(f'{rel}:{ln}: raw {cm.group(0)!r} inside $$ (use \\lt / \\gt)')

    # Mask out display blocks while preserving line numbers.
    chars = list(no_code)
    for c_start, c_end in disp_spans:
        for i in range(c_start, c_end):
            if chars[i] != '\n':
                chars[i] = ' '
    no_disp_lines = ''.join(chars).splitlines()
    for ln in fence_lines:
        if 1 <= ln <= len(no_disp_lines):
            no_disp_lines[ln - 1] = ''
    no_disp = '\n'.join(no_disp_lines)

    # Rules 2, 3, 4 (inline): inspect $`...`$ inline math.
    for m in re.finditer(r'\$`(.*?)`\$', no_disp, flags=re.S):
        ln = no_disp[:m.start()].count('\n') + 1
        body = m.group(1)
        if r'\!' in body:
            errs.append(f'{rel}:{ln}: forbidden \\! inside inline math')
        if r'\\' in body:
            errs.append(f'{rel}:{ln}: forbidden \\\\ inside inline math')
        if '<' in body or '>' in body:
            errs.append(
                f'{rel}:{ln}: raw </> inside $`...`$ is double-escaped by GitHub '
                '(use \\lt / \\gt)'
            )
        for macro, hint in (
            (r'\thickspace', r'\thinspace or \quad'),
            (r'\operatorname', r'\mathrm'),
        ):
            if macro in body:
                errs.append(f'{rel}:{ln}: unsupported {macro} inside inline math (use {hint})')
        for arg in re.finditer(r'\\(?:text[a-z]*|mbox|hbox)\s*\{[^{}$]*?(?<!\\)([_^])', body):
            errs.append(f'{rel}:{ln}: raw {arg.group(1)!r} inside text macro in inline math')

    # Rule 5: no unescaped raw | inside inline math on Markdown table rows.
    for idx, line in enumerate(no_disp.splitlines(), 1):
        if not line.lstrip().startswith('|'):
            continue
        for m in re.finditer(r'\$`([^`]*)`\$', line):
            if re.search(r'(?<!\\)\|', m.group(1)):
                errs.append(
                    f'{rel}:{idx}: unescaped | inside table math (use \\mid or \\vert)'
                )

    # Rule 2: no unclosed $` / `$ and no bare $...$ inline math.
    no_inline = re.sub(r'\$`.*?`\$', lambda m: '\n' * m.group(0).count('\n'), no_disp, flags=re.S)
    for idx, line in enumerate(no_inline.splitlines(), 1):
        clean = re.sub(r'`[^`]*`', '', line)
        if '$`' in clean or '`$' in clean:
            errs.append(f'{rel}:{idx}: unclosed inline math delimiter ($` / `$)')
        if re.search(r'(?<!\\)\$[^$\s][^$]*\$', clean):
            errs.append(f'{rel}:{idx}: bare $...$ inline math (use $`...`$)')

    # Rule 6: relative Markdown links/images and HTML <a href> / <img src>.
    for idx, line in enumerate(no_inline.splitlines(), 1):
        clean = re.sub(r'`[^`]*`', '', line)
        for m in re.finditer(r'!?\[[^\]]*\]\(([^)]+)\)', clean):
            _check_link_target(path, rel, idx, m.group(1), anchor_cache, errs)
        for m in re.finditer(r'<a\b[^>]*\bhref\s*=\s*["\']([^"\']+)["\']', clean, flags=re.I):
            _check_link_target(path, rel, idx, m.group(1), anchor_cache, errs)
        for m in re.finditer(r'<img\b[^>]*\bsrc\s*=\s*["\']([^"\']+)["\']', clean, flags=re.I):
            _check_link_target(path, rel, idx, m.group(1), anchor_cache, errs)

    return errs


def check_bilingual_symmetry(md_files: list[Path]) -> list[str]:
    """Rule 7: pair the documents and compare their runnable examples."""
    def examples(path):
        return re.findall(r'^```(python|cpp)\n(.*?)\n```', path.read_text(encoding='utf-8'), re.M | re.S)

    errs = []
    for p in md_files:
        english = p.stem.endswith('_en')
        peer = p.with_name(p.stem[:-3] + '.md' if english else p.stem + '_en.md')
        if not peer.is_file():
            errs.append(f'{p.relative_to(ROOT)}:1: missing translation {peer.name}')
        elif not english and examples(p) != examples(peer):
            errs.append(f'{p.relative_to(ROOT)}:1: Python or C++ examples differ from {peer.name}')
    return errs


def check_core_navigation() -> list[str]:
    """Rule 8: verify the section map and citations against the source."""
    core_path = ROOT / 'any_gram' / '_core.cpp'
    rel = core_path.relative_to(ROOT)
    src = core_path.read_text(encoding='utf-8')
    lines = src.splitlines()
    errs: list[str] = []

    sections = []
    toc = []
    valid_labels = {}
    for idx, line in enumerate(lines, 1):
        entry = re.match(r'^//\s+\[(\d+[a-z]?)\]\s+L(\d+)-(\d+)\s+(.+)$', line)
        if entry:
            toc.append((idx, entry[1], int(entry[2]), int(entry[3]), entry[4]))
            continue
        banner = re.match(r'^\s*// (?:---- )?\[(\d+[a-z]?(?:\.\d+)?)\] (.+)$', line)
        if not banner:
            continue
        label, title = banner.groups()
        if label in valid_labels:
            errs.append(f'{rel}:{idx}: duplicate section [{label}]')
        valid_labels[label] = idx
        if '.' not in label:
            start = idx - 1 if idx >= 2 and lines[idx - 2].startswith('// ===') else idx
            sections.append((label, start, title))

    if not toc or len(toc) != len(sections):
        errs.append(f'{rel}:1: expected {len(sections)} entries in the Section Map, got {len(toc)}')
    sync = sys.argv[1:] == ['--sync-links']
    for i, (entry, section) in enumerate(zip(toc, sections)):
        label, start, title = section
        end = sections[i + 1][1] - 1 if i + 1 < len(sections) else len(lines)
        if sync and not errs and entry[1] == label:
            heading, span = f'[{label}]', f'L{start}-{end}'
            lines[entry[0] - 1] = f'//   {heading:<6}{span:<13}{title}'
        elif entry[1:] != (label, start, end, title):
            errs.append(f'{rel}:{entry[0]}: expected Section Map entry [{label}] L{start}-{end} {title}')
    if sync and not errs and lines != src.splitlines():
        core_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')

    for topic in ('implementation', 'perturbation'):
        for suffix in ('', '_en'):
            doc = ROOT / 'docs' / f'{topic}{suffix}.md'
            if not doc.exists():
                continue
            doc_rel = doc.relative_to(ROOT)
            text = doc.read_text(encoding='utf-8')
            if topic == 'implementation':
                link = re.compile(r'(\[`\[([\da-z.]+)\]`\]\(\.\./any_gram/_core\.cpp#L)(\d+)\)')
                if sync:
                    updated = link.sub(lambda m: f'{m[1]}{valid_labels.get(m[2], m[3])})', text)
                    if updated != text:
                        doc.write_text(updated, encoding='utf-8')
                        text = updated
                linked = []
                for m in link.finditer(text):
                    linked.append(m[2])
                    expected = valid_labels.get(m[2])
                    if expected != int(m[3]):
                        ln = text.count('\n', 0, m.start()) + 1
                        errs.append(f'{doc_rel}:{ln}: [{m[2]}] expected #L{expected}, got #L{m[3]}')
                if linked != list(valid_labels):
                    errs.append(f'{doc_rel}: expected one link per source heading in source order')
            doc_txt = _strip_fenced_code(text)
            for m in re.finditer(r'`(?:// )?\[(\d+[a-z]?(?:\.\d+)?)\]`', doc_txt):
                sec = m.group(1)
                if sec not in valid_labels:
                    ln = doc_txt[:m.start()].count('\n') + 1
                    errs.append(f'{doc_rel}:{ln}: unknown _core.cpp section [{sec}]')
    return errs


def check_version_consistency() -> list[str]:
    """Rule 9: version matches across pyproject.toml, __init__.py, READMEs, and CHANGELOG."""
    errs: list[str] = []
    found: dict[str, tuple[str, int]] = {}

    def record(rel_path: str, pattern: str) -> None:
        p = ROOT / rel_path
        if not p.exists():
            errs.append(f'{rel_path}:1: required version source file missing')
            return
        text = p.read_text(encoding='utf-8')
        m = re.search(pattern, text, flags=re.M)
        if not m:
            errs.append(f'{rel_path}:1: could not locate version string')
            return
        ln = text[:m.start()].count('\n') + 1
        found[rel_path] = (m.group(1), ln)

    record('pyproject.toml', r'^version\s*=\s*"(\d+\.\d+\.\d+[^"]*)"')
    record('any_gram/__init__.py', r'^__version__\s*=\s*[\'"](\d+\.\d+\.\d+[^\'"]*)[\'"]')
    record('any_gram/_core.cpp', r'^// .* for any-gram (\S+)')
    record('README.md', r'any--gram-(\d+\.\d+\.\d+(?:\.[A-Za-z0-9]+)?)')
    record('README_en.md', r'any--gram-(\d+\.\d+\.\d+(?:\.[A-Za-z0-9]+)?)')
    record('docs/CHANGELOG.md', r'^##\s+\[(\d+\.\d+\.\d+[^\]]*)\](?!\s*-\s*(?:开发中|In Development)\b)')
    if (ROOT / 'docs' / 'CHANGELOG_en.md').exists():
        record('docs/CHANGELOG_en.md', r'^##\s+\[(\d+\.\d+\.\d+[^\]]*)\](?!\s*-\s*(?:开发中|In Development)\b)')

    versions = {v for v, _ in found.values()}
    if len(versions) > 1:
        ref_ver = found.get('pyproject.toml', next(iter(found.values())))[0]
        for rel_path, (ver, ln) in sorted(found.items()):
            if ver != ref_ver:
                errs.append(
                    f'{rel_path}:{ln}: version {ver!r} disagrees with pyproject.toml {ref_ver!r}'
                )
    return errs


def check_forbidden_terms(md_files: list[Path]) -> list[str]:
    """Rule 10: reject internal development codenames in all *.md and tests/test_any_gram.py."""
    errs: list[str] = []
    targets = list(md_files)
    test_py = ROOT / 'tests' / 'test_any_gram.py'
    if test_py.exists():
        targets.append(test_py)

    for path in targets:
        rel = path.relative_to(ROOT)
        for idx, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            for rx, desc in _FORBIDDEN_PATTERNS:
                m = rx.search(line)
                if m:
                    errs.append(
                        f'{rel}:{idx}: forbidden {desc} {m.group(0)!r}'
                    )
    return errs


def check_test_and_param_sync(md_files: list[Path]) -> list[str]:
    """Rule 11: check the test count and the public gate arrays in both guides."""
    errs: list[str] = []
    test_py = ROOT / 'tests' / 'test_any_gram.py'
    if test_py.exists():
        n_tests = len(re.findall(r'^    def test_', test_py.read_text(encoding='utf-8'), flags=re.M))
        for name in ('README.md', 'README_en.md'):
            p = ROOT / 'tests' / name
            if not p.exists():
                continue
            txt = p.read_text(encoding='utf-8')
            m = re.search(r'Ran (\d+) tests', txt)
            if m and int(m.group(1)) != n_tests:
                ln = txt[:m.start()].count('\n') + 1
                errs.append(f'tests/{name}:{ln}: Ran {m.group(1)} tests disagrees with {n_tests} tests in test_any_gram.py')
    expected = {'base_params': 'float64[7, 4, 3]', 'cache_params': 'float64[324]'}
    native = (ROOT / 'any_gram' / '_core.cpp').read_text(encoding='utf-8')
    names = set(re.findall(r'\b(ag_\w+)\(', native))
    row = re.compile(r'^\|\s*`(\w+_params)`\s*\|\s*`([^`]+)`', re.M)
    for p in md_files:
        rel = p.relative_to(ROOT)
        text = p.read_text(encoding='utf-8')
        if not p.name.startswith('CHANGELOG'):
            for fn in set(re.findall(r'`(ag_\w+)\b', text)) - names:
                errs.append(f'{rel}: unknown native function {fn}')
        if p.name in ('guide.md', 'guide_en.md'):
            actual = dict(row.findall(text))
            if actual != expected:
                errs.append(f'{rel}:1: expected parameter shapes {expected}, got {actual}')
        for idx, line in enumerate(text.splitlines(), 1):
            for name in re.findall(r'`((?!ag_)\w+_params)`', line):
                if name not in expected:
                    errs.append(f'{rel}:{idx}: unknown parameter array {name}')
                elif 'float64[' in line and expected[name] not in line:
                    errs.append(f'{rel}:{idx}: expected {expected[name]} for {name}')
    return errs


def check_benchmarks() -> list[str]:
    """Rule 12: compare numeric cells and recompute selected rows from the published data."""
    docs = ROOT / 'docs'
    errs = []

    def rows(name):
        lines = (docs / name).read_text(encoding='utf-8').splitlines()
        return [tuple(c.strip(' *') for c in line.split('|')[1:-1])
                for prev, line in zip(lines, lines[1:])
                if prev.startswith('|') and line.startswith('|')]

    def numbers(row):
        def values(cell):
            items = re.findall(r'[+−-]?\d+(?:[.,]\d+)*%?', cell)
            return items if re.fullmatch(r'[\d.,/+−% -]+', cell) else sorted(items)
        return [values(cell) for cell in row]

    for name in ('benchmarks', 'distinction'):
        for cn, en in zip_longest(rows(name + '.md'), rows(name + '_en.md'), fillvalue=()):
            if numbers(cn) != numbers(en):
                errs.append(f'docs/{name}.md: table numbers differ from {name}_en.md: {cn} vs {en}')
                break

    def check_labels(name, pattern, expected):
        svg = ElementTree.parse(docs / 'assets' / name)
        labels = [e.text for e in svg.iter('{http://www.w3.org/2000/svg}text')
                  if re.fullmatch(pattern, e.text or '')]
        if labels != expected:
            errs.append(f'{name}: numeric labels differ from the benchmark data')

    engines = {}
    with (docs / 'assets/engine_comparison.csv').open(encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            label = f"{r['scale_mb']} MB · {int(r['vocab_size']) // 1000}k"
            group = engines.setdefault(label, {})
            key = r['layout'], r['order']
            if key in group:
                errs.append(f'engine_comparison.csv: duplicate {label} {key}')
            size = sum(int(r[d + '_bytes']) for d in ('zh', 'en', 'code'))
            bits = sum(float(r[d + '_bits']) for d in ('zh', 'en', 'code'))
            if size <= 0 or size != int(r['eval_bytes']) or not isclose(bits / size, float(r['bpb']), rel_tol=1e-12):
                errs.append(f'engine_comparison.csv: inconsistent byte count or BPB for {label} {key}')
            group[key] = r
    modes = [('probing', '6'), ('trie_q8', '6'), ('base', '6'), ('base', 'inf'), ('cache', 'inf')]
    table = rows('distinction.md')
    if len(engines) != 6:
        errs.append('engine_comparison.csv: expected six groups')
    for label, group in engines.items():
        if set(group) != set(modes):
            errs.append(f'engine_comparison.csv: expected five modes for {label}')
            continue
        scores = [float(group[mode]['bpb']) for mode in modes]
        if label == '900 MB · 100k':
            bars = []
            for mode in modes:
                r = group[mode]
                for domain in ('zh', 'en', 'code'):
                    bars.append(format(float(r[domain + '_bits']) / int(r[domain + '_bytes']), '.4f'))
                bars.append(format(int(r['file_bytes']) / 1e9, '.3f'))
            check_labels('engine_comparison.svg', r'\d+\.\d+', bars)
        reduction = 1 - scores[-1] / scores[-2]
        if (label, *(f'{score:.4f}' for score in scores), f'{reduction:.2%}') not in table:
            errs.append(f'docs/distinction.md: expected engine_comparison.csv results for {label}')

    with (docs / 'assets/perturbation_48.csv').open(encoding='utf-8', newline='') as f:
        rules = list(csv.DictReader(f))
    table = rows('benchmarks.md')
    keys = {(r['rule'], r['cache']) for r in rules}
    metadata = {(r['rule'], r['source_id'], r['target_ids'], r['occurrences']) for r in rules}
    if (len(rules) != 96 or keys != {(str(i), c) for i in range(1, 49) for c in ('0', '1')}
            or len(metadata) != 48 or any(int(r['occurrences']) <= 0 for r in rules)):
        errs.append('perturbation_48.csv: expected the same 48 rules with positive counts in both modes')
        return errs
    labels = []
    for row in table:
        if len(row) == 7 and row[2] == '∞':
            labels.extend([f'{row[0]} / {row[1]}', row[3], row[4]])
    for ref, label in (('fixed_bits', '固定门控'), ('refit_bits', '重拟合')):
        for cache, mode in (('0', 'Base'), ('1', 'Base + Cache')):
            pairs = [(float(r['fast_bits']), float(r[ref]), int(r['occurrences']))
                     for r in rules if r['cache'] == cache]
            errors = [abs(a - b) / n for a, b, n in pairs]
            agree = sum((a < 0) == (b < 0) for a, b, _ in pairs)
            key = mode, label, f'{mean(errors):.3f}', f'{median(errors):.3f}'
            agreement = f'{agree} / {len(pairs)}'
            labels.extend([key[2], agreement])
            if not any(len(row) >= 7 and row[:4] == key and row[6] == agreement for row in table):
                errs.append(f'docs/benchmarks.md: expected perturbation_48.csv results for {mode}, {ref}')
    check_labels('perf_perturbation_overview.svg', r'\d+(?:\.\d+|M? / [\d,]+)', labels)

    orders = [r for r in table if len(r) == 7 and (r[0].isdigit() or r[0] == '∞')]
    chart = ElementTree.parse(docs / 'assets/bpb_order_curves.svg')
    curves = list(chart.iter('{http://www.w3.org/2000/svg}polyline'))
    if len(curves) != 12 or len(orders) != 9:
        errs.append('bpb_order_curves.svg: expected four panels of three series and nine query orders')
        return errs
    for i, curve in enumerate(curves):
        panel, series = divmod(i, 3)
        bpb = [float(r[1 + 2 * series + panel // 2]) for r in orders]
        values = [v - bpb[-1] for v in bpb[3:]] if panel % 2 else bpb
        y = [float(point.split(',')[1]) for point in curve.get('points', '').split()]
        # Each axis is linear. Allow two units of the last printed decimal in the SVG coordinates.
        if len(y) != len(values) or y[0] >= y[-1] or values[0] <= values[-1]:
            errs.append(f'bpb_order_curves.svg: invalid curve {i + 1}')
            continue
        slope = (y[-1] - y[0]) / (values[-1] - values[0])
        if any(abs(py - y[0] - (v - values[0]) * slope) > 0.02 for py, v in zip(y, values)):
            errs.append(f'bpb_order_curves.svg: curve {i + 1} differs from the BPB table')
    return errs


def main() -> int:
    md_files = sorted(ROOT.glob('*.md'))
    for folder in ('docs', 'tests', 'tools', 'benchmarks'):
        md_files.extend(sorted((ROOT / folder).rglob('*.md')))
    anchor_cache: dict[Path, set[str]] = {}
    errs: list[str] = []

    errs.extend(check_bilingual_symmetry(md_files))
    errs.extend(check_core_navigation())
    errs.extend(check_version_consistency())
    errs.extend(check_forbidden_terms(md_files))
    errs.extend(check_test_and_param_sync(md_files))
    errs.extend(check_benchmarks())

    for p in md_files:
        errs.extend(check_markdown_file(p, anchor_cache))

    if errs:
        for e in errs:
            print(e, file=sys.stderr)
        print(f'FAILED: {len(errs)} documentation issue(s) found.', file=sys.stderr)
        return 1
    print(f'OK: checked {len(md_files)} Markdown files with 0 issues.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
