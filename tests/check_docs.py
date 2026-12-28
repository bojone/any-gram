"""Automated 11-rule documentation, GitHub MathJax, and source-navigation linter.

Zero third-party dependencies; compatible with Python 3.8+.
Run directly from the repository root:
    python3 tests/check_docs.py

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
  7. Strict 1:1 bilingual file symmetry (``*.md`` <-> ``*_en.md``).
  8. ``any_gram/_core.cpp`` top Section Map matches body chapter banners with zero
     start-line drift, and section citations in docs refer to valid sections.
  9. Global version consistency across ``pyproject.toml``, ``any_gram/__init__.py``,
     ``README.md``, ``README_en.md``, and ``docs/CHANGELOG.md``.
 10. Internal development codename guard across all ``*.md`` and ``tests/test_any_gram.py``.
 11. Unit-test count sync in ``tests/README*.md`` and stale parameter-layout guard.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_CM_PUNCT_RE = re.compile(r'\\([!"#$%&\'()*+,\-./:;<=>?@\[\\\]^_`{|}~])')

# Constructed via concatenation so this linter never self-matches its own rules.
_FORBIDDEN_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r'any-gram-' + r'mle', re.IGNORECASE), 'internal package codename'),
    (re.compile('旧' + r'\s*0\.2\.0'), 'internal historical-version reference'),
    (re.compile(r'(?<![A-Za-z0-9_])V' + '7' + r'(?![A-Za-z0-9_])'), 'internal dev milestone tag'),
    (re.compile(r'(?<![A-Za-z0-9_])V' + '8' + r'(?![A-Za-z0-9_])'), 'internal dev milestone tag'),
    (re.compile(r'\bold' + r'\s+0\.2\.0\b', re.IGNORECASE), 'internal historical-version reference'),
    (re.compile(r'\bR' + r'C\d+\b'), 'internal release-candidate tag'),
    (re.compile('预' + '发布|' + r'\bpre' + r'release\b', re.IGNORECASE), 'internal prerelease reference'),
    (re.compile(r'\bAG' + r'MLE1\b'), 'internal format magic codename'),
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
    """Rule 7: every *.md must have a matching *_en.md partner."""
    errs: list[str] = []
    rel_set = {p.relative_to(ROOT) for p in md_files}
    for rel in sorted(rel_set):
        if rel.name.endswith('_en.md'):
            zh = rel.with_name(rel.name[:-6] + '.md')
            if zh not in rel_set:
                errs.append(f'{rel}:1: missing Chinese partner {zh}')
        else:
            en = rel.with_name(rel.stem + '_en.md')
            if en not in rel_set:
                errs.append(f'{rel}:1: missing English partner {en}')
    return errs


def check_core_navigation() -> list[str]:
    """Rule 8: _core.cpp top Section Map matches body banners with zero start-line drift."""
    core_path = ROOT / 'any_gram' / '_core.cpp'
    rel = core_path.relative_to(ROOT)
    src = core_path.read_text(encoding='utf-8')
    lines = src.splitlines()
    errs: list[str] = []

    header_end = 0
    for i, line in enumerate(lines):
        if line.startswith('#include') or line.startswith('#ifndef'):
            header_end = i
            break
    header_lines = lines[:header_end]

    toc_entries: list[tuple[str, int, int]] = []  # (id, listed_start, toc_line)
    for idx, line in enumerate(header_lines, 1):
        m = re.match(r'^//\s+\[(\d+[a-z]?)\]\s+L(\d+)(?:-(\d+|end))?\b', line)
        if m:
            toc_entries.append((m.group(1), int(m.group(2)), idx))

    body_chapters: list[tuple[str, int]] = []  # (id, banner_start_line)
    valid_labels: set[str] = set()
    for idx, line in enumerate(lines, 1):
        m_ch = re.match(r'^// \[(\d+[a-z]?)\] .+$', line)
        if m_ch:
            sec_id = m_ch.group(1)
            prev_is_rule = idx >= 2 and lines[idx - 2].startswith('// ===')
            start_ln = idx - 1 if prev_is_rule else idx
            body_chapters.append((sec_id, start_ln))
            valid_labels.add(sec_id)
            continue
        m_sub = re.match(r'^\s*// (?:---- )?\[(\d+[a-z]?\.\d+)\] .+$', line)
        if m_sub:
            valid_labels.add(m_sub.group(1))

    if not toc_entries:
        errs.append(f'{rel}:1: missing top Section Map in _core.cpp')
        return errs

    toc_ids = [item[0] for item in toc_entries]
    body_ids = [item[0] for item in body_chapters]
    if len(set(toc_ids)) != len(toc_ids):
        errs.append(f'{rel}:1: duplicate section id in top Section Map')
    if len(set(body_ids)) != len(body_ids):
        errs.append(f'{rel}:1: duplicate section banner in _core.cpp body')
    if toc_ids != body_ids:
        errs.append(
            f'{rel}:1: Section Map ids {toc_ids} disagree with body banners {body_ids}'
        )
    else:
        for (sec_id, listed_start, toc_ln), (_, actual_start) in zip(toc_entries, body_chapters):
            if listed_start != actual_start:
                errs.append(
                    f'{rel}:{toc_ln}: Section Map [{sec_id}] lists L{listed_start}, '
                    f'actual banner starts at L{actual_start}'
                )

    for topic in ('implementation', 'perturbation'):
        for suffix in ('', '_en'):
            doc = ROOT / 'docs' / f'{topic}{suffix}.md'
            if not doc.exists():
                continue
            doc_rel = doc.relative_to(ROOT)
            doc_txt = _strip_fenced_code(doc.read_text(encoding='utf-8'))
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
    record('README.md', r'any--gram-(\d+\.\d+\.\d+(?:\.[A-Za-z0-9]+)?)')
    record('README_en.md', r'any--gram-(\d+\.\d+\.\d+(?:\.[A-Za-z0-9]+)?)')
    record('docs/CHANGELOG.md', r'^##\s+\[(\d+\.\d+\.\d+[^\]]*)\]')
    if (ROOT / 'docs' / 'CHANGELOG_en.md').exists():
        record('docs/CHANGELOG_en.md', r'^##\s+\[(\d+\.\d+\.\d+[^\]]*)\]')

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
    row = re.compile(r'^\|\s*`(\w+_params)`\s*\|\s*`([^`]+)`', re.M)
    for p in md_files:
        rel = p.relative_to(ROOT)
        text = p.read_text(encoding='utf-8')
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


def main() -> int:
    md_files = sorted(p for p in ROOT.rglob('*.md') if '.git' not in p.parts)
    anchor_cache: dict[Path, set[str]] = {}
    errs: list[str] = []

    errs.extend(check_bilingual_symmetry(md_files))
    errs.extend(check_core_navigation())
    errs.extend(check_version_consistency())
    errs.extend(check_forbidden_terms(md_files))
    errs.extend(check_test_and_param_sync(md_files))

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
