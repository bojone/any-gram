"""Lint Markdown & GitHub MathJax formatting across all project documentation.

Enforces GitHub Flavored Markdown + MathJax safety rules:
  1. Inside ``$$ ... $$`` display math: no ``\\`` + ASCII punctuation except ``\\\\`` immediately
     followed by a newline (GitHub's CommonMark parser unescapes ``\\,`` -> ``,``, ``\\;`` -> ``;``,
     ``\\{`` -> ``{``, ``\\}`` -> ``}``, ``\\!`` -> ``!``, and mid-line ``\\\\`` -> ``\\``; use
     ``\\thinspace``, ``\\quad``, ``\\lbrace``, ``\\rbrace``, and put a newline after ``\\\\``).
  2. Inside both ``$$ ... $$`` and ``$`...`$`` math: no ``\\thickspace`` or ``\\operatorname``
     (unsupported on GitHub) or raw ``<`` or ``>`` (GitHub's
     ``<math-renderer>`` double-escapes inline ``<``/``>`` to ``&amp;lt;``/``&amp;gt;``, causing
     MathJax ``Extra open brace or missing close brace``; always use ``\\lt`` / ``\\gt``).
  3. Inside ``$`...`$`` inline math: no ``\\!``, no ``\\\\``, and no unescaped ``|`` in tables.
  4. No bare inline ``$...$`` math, and balanced ``$$`` and ``$`...`$`` delimiters.
  5. All relative Markdown links and ``#anchor`` targets exist.
  6. Bilingual symmetry: every doc file has a matching ``*_en.md`` pair.
  7. Single underscores in display math must not pair as CommonMark emphasis.
  8. The C++ contents list matches the chapter headings and both reading guides reference valid sections.
  9. No unescaped subscripts or superscripts in MathJax text arguments.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_CM_PUNCT_RE = re.compile(r'\\([!"#$%&\'()*+,\-./:;<=>?@\[\\\]^_`{|}~])')


def _emphasis_start(block: str) -> int | None:
    """First pair of isolated underscores that can delimit emphasis in display math."""
    def boundary(ch: str) -> bool:
        return ch.isspace() or unicodedata.category(ch)[0] in 'PS'

    start = None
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
    s = re.sub(r'`([^`]*)`', r'\1', heading)
    s = re.sub(r'\$`([^`]*)`\$', r'\1', s)
    s = re.sub(r'<[^>]+>', '', s)
    s = s.strip().lower()
    out = []
    for ch in s:
        if ch == ' ':
            out.append('-')
        elif ch == '-' or unicodedata.category(ch)[0] in ('L', 'N'):
            out.append(ch)
    return ''.join(out)


def _collect_anchors(text: str) -> set[str]:
    no_code = re.sub(r'```.*?```', '', text, flags=re.S)
    anchors, seen = set(), {}
    for m in re.finditer(r'^#{1,6}\s+(.+?)\s*$', no_code, flags=re.M):
        base = _github_slug(m.group(1))
        idx = seen.get(base, 0)
        seen[base] = idx + 1
        anchors.add(base if idx == 0 else f'{base}-{idx}')
    return anchors


def check_file(path: Path, anchor_cache: dict[Path, set[str]]) -> list[str]:
    rel = path.relative_to(ROOT)
    txt = path.read_text(encoding='utf-8')
    errs: list[str] = []

    no_code = re.sub(r'```.*?```', lambda m: '\n' * m.group(0).count('\n'), txt, flags=re.S)

    for m in re.finditer(r'\$\$(.*?)\$\$|\$`(.*?)`\$', no_code, flags=re.S):
        for arg in re.finditer(r'\\(?:text[a-z]*|mbox|hbox)\s*\{[^{}$]*?(?<!\\)([_^])', m[0]):
            ln = no_code[:m.start() + arg.start(1)].count('\n') + 1
            errs.append(f'{rel}:{ln}: {arg[1]!r} allowed only in math mode; '
                        'move the subscript or superscript outside the text argument')
        for macro, hint in ((r'\thickspace', r'\thinspace or \quad'), (r'\operatorname', r'\mathrm')):
            if macro in m[0]:
                ln = no_code[:m.start()].count('\n') + 1
                errs.append(f'{rel}:{ln}: unsupported {macro} (use {hint})')

    # 1. Balanced $$ display blocks.
    fence_lines = [i + 1 for i, l in enumerate(no_code.splitlines()) if l.strip() == '$$']
    if len(fence_lines) % 2 != 0:
        errs.append(f'{rel}: unbalanced $$ fence (count={len(fence_lines)})')

    # 2. Display math: check CommonMark escaping, emphasis and raw angle brackets.
    for m in re.finditer(r'\$\$(.*?)\$\$', no_code, flags=re.S):
        blk = m.group(1)
        line0 = no_code[:m.start()].count('\n') + 1
        start = _emphasis_start(blk)
        if start is not None:
            ln = line0 + blk[:start].count('\n')
            errs.append(f'{rel}:{ln}: paired underscores inside $$ can become CommonMark emphasis '
                        "(use x_i' instead of x'_i or put spaces around the subscript marker)")
        for pm in _CM_PUNCT_RE.finditer(blk):
            ch = pm.group(1)
            if ch == '\\' and re.match(r'\s*(?:\n|$)', blk[pm.end():]):
                continue
            ln = line0 + blk[:pm.start()].count('\n')
            if ch == '\\':
                errs.append(f'{rel}:{ln}: mid-line \\\\ inside $$ (put a newline after \\\\)')
            else:
                errs.append(f'{rel}:{ln}: \\{ch} inside $$ is unescaped by GitHub CommonMark '
                            f'(use \\thinspace / \\quad / \\lbrace / \\rbrace instead)')
        for cm in re.finditer(r'[<>]', blk):
            ln = line0 + blk[:cm.start()].count('\n')
            errs.append(f'{rel}:{ln}: raw {cm.group(0)!r} inside $$ (use \\lt / \\gt)')

    # 3. Inline $`...`$ checks: no \!, no \\, no raw < / >, and balanced delimiters.
    no_disp = re.sub(r'\$\$.*?\$\$', lambda m: '\n' * m.group(0).count('\n'), no_code, flags=re.S)
    for m in re.finditer(r'\$`(.*?)`\$', no_disp, flags=re.S):
        ln = no_disp[:m.start()].count('\n') + 1
        body = m.group(1)
        if r'\!' in body:
            errs.append(f'{rel}:{ln}: forbidden \\! inside inline math')
        if r'\\' in body:
            errs.append(f'{rel}:{ln}: \\\\ inside inline math')
        if '<' in body or '>' in body:
            errs.append(
                f'{rel}:{ln}: raw </> inside $`...`$ is double-escaped by GitHub (use \\lt / \\gt)')

    no_inline = re.sub(r'\$`.*?`\$', lambda m: '\n' * m.group(0).count('\n'), no_disp, flags=re.S)
    for i, line in enumerate(no_inline.splitlines(), 1):
        if '$`' in line or '`$' in line:
            errs.append(f'{rel}:{i}: unclosed inline math delimiter ($` / `$)')
        clean = re.sub(r'`[^`]*`', '', line)
        if re.search(r'(?<!\\)\$[^$\s][^$]*\$', clean):
            errs.append(f'{rel}:{i}: bare $...$ inline math (use $`...`$)')

    # 4. Unescaped pipe inside inline math on Markdown table rows.
    for i, line in enumerate(no_disp.splitlines(), 1):
        if not line.lstrip().startswith('|'):
            continue
        for m in re.finditer(r'\$`([^`]*)`\$', line):
            if re.search(r'(?<!\\)\|', m.group(1)):
                errs.append(f'{rel}:{i}: unescaped | inside table math (use \\vert or \\mid)')

    # 5. Relative links and #anchor targets.
    for i, line in enumerate(no_inline.splitlines(), 1):
        clean = re.sub(r'`[^`]*`', '', line)
        for m in re.finditer(r'\[[^\]]*\]\(([^)]+)\)', clean):
            href = m.group(1).strip()
            if href.startswith(('http://', 'https://', 'mailto:')):
                continue
            target_s, _, frag = href.partition('#')
            target = (path.parent / target_s).resolve() if target_s else path.resolve()
            if not target.exists():
                errs.append(f'{rel}:{i}: broken link target {href!r}')
                continue
            if frag and target.suffix == '.md':
                if target not in anchor_cache:
                    anchor_cache[target] = _collect_anchors(target.read_text(encoding='utf-8'))
                if frag not in anchor_cache[target]:
                    errs.append(f'{rel}:{i}: broken anchor #{frag} in {target.name}')

    return errs


def check_core_navigation() -> list[str]:
    src = (ROOT / 'any_gram' / '_core.cpp').read_text(encoding='utf-8')
    toc = re.findall(r'^// +(\d+)\. (.+?) {2,}', src.partition('#include')[0], re.M)
    headings = re.findall(r'^ *// \[(\d+(?:\.\d+)?)\] (.+)$', src, re.M)
    chapters = [(n, title) for n, title in headings if '.' not in n]
    errors = []
    if not toc or toc != chapters:
        errors.append('_core.cpp: contents and chapter headings disagree')
    labels = {n for n, _ in headings}
    if len(labels) != len(headings):
        errors.append('_core.cpp: duplicate chapter or section number')
    for topic in ('implementation', 'perturbation'):
        for suffix in ('', '_en'):
            path = ROOT / 'docs' / f'{topic}{suffix}.md'
            text = path.read_text(encoding='utf-8')
            for n in re.findall(r'`(?:// )?\[(\d+(?:\.\d+)?)\]`', text):
                if n not in labels:
                    errors.append(f'{path.name}: missing _core.cpp section [{n}]')
    return errors


def main() -> int:
    md_files = sorted(p for p in ROOT.rglob('*.md') if '.git' not in p.parts)
    anchor_cache: dict[Path, set[str]] = {}
    errs = check_core_navigation()

    rel_set = {p.relative_to(ROOT) for p in md_files}
    for rel in sorted(rel_set):
        if rel.name.endswith('_en.md'):
            zh = rel.with_name(rel.name[:-6] + '.md')
            if zh not in rel_set:
                errs.append(f'{rel}: missing Chinese partner {zh}')
        else:
            en = rel.with_name(rel.stem + '_en.md')
            if en not in rel_set:
                errs.append(f'{rel}: missing English partner {en}')

    for p in md_files:
        errs.extend(check_file(p, anchor_cache))

    if errs:
        for e in errs:
            print(e, file=sys.stderr)
        print(f'FAILED: {len(errs)} documentation issue(s) found.', file=sys.stderr)
        return 1
    print(f'OK: checked {len(md_files)} Markdown files with 0 issues.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
