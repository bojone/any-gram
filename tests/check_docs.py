"""Lint Markdown & GitHub MathJax formatting across all project documentation.

Checks:
  1. No mid-line ``\\\\`` inside ``$$ ... $$`` display math (GitHub MathJax requires a newline
     after ``\\\\`` for line breaks in ``cases`` / ``aligned`` / ``array`` environments).
  2. No ``\\!`` negative thin-space command inside math (rendered literally by GitHub in some cases).
  3. No bare inline ``$...$`` math (GitHub requires ``$`...`$``).
  4. Balanced ``$$`` display blocks and ``$`...`$`` inline math delimiters.
  5. No unescaped ``|`` inside inline math within Markdown table rows.
  6. All relative Markdown links and ``#anchor`` targets exist.
  7. Bilingual symmetry: every doc file has a matching ``*_en.md`` pair.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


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

    # 1. Balanced $$ display blocks.
    fence_lines = [i + 1 for i, l in enumerate(no_code.splitlines()) if l.strip() == '$$']
    if len(fence_lines) % 2 != 0:
        errs.append(f'{rel}: unbalanced $$ fence (count={len(fence_lines)})')

    # 2. Display math: no mid-line \\ and no \!.
    for m in re.finditer(r'\$\$(.*?)\$\$', no_code, flags=re.S):
        blk = m.group(1)
        line0 = no_code[:m.start()].count('\n') + 1
        for bm in re.finditer(r'\\\\(?!\s*(?:\n|$))', blk):
            ln = line0 + blk[:bm.start()].count('\n')
            errs.append(f'{rel}:{ln}: mid-line \\\\ inside $$ (put a newline after \\\\)')
        if r'\!' in blk:
            errs.append(f'{rel}:{line0}: forbidden \\! inside display math')

    # 3. Inline $`...`$ checks: no \!, no \\, and balanced delimiters.
    no_disp = re.sub(r'\$\$.*?\$\$', lambda m: '\n' * m.group(0).count('\n'), no_code, flags=re.S)
    for m in re.finditer(r'\$`(.*?)`\$', no_disp, flags=re.S):
        ln = no_disp[:m.start()].count('\n') + 1
        body = m.group(1)
        if r'\!' in body:
            errs.append(f'{rel}:{ln}: forbidden \\! inside inline math')
        if r'\\' in body:
            errs.append(f'{rel}:{ln}: \\\\ inside inline math')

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


def main() -> int:
    md_files = sorted(p for p in ROOT.rglob('*.md') if '.git' not in p.parts)
    anchor_cache: dict[Path, set[str]] = {}
    errs: list[str] = []

    # Bilingual pairing check.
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
