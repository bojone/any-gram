"""Generate bilingual docs/distinction*.md (vs baselines) and docs/benchmarks*.md (any-gram only)."""

from __future__ import annotations

import json
from pathlib import Path

BENCH_DIR = Path('/data/tokenizer/tmp/any_gram_bench')
CMP_DIR = Path('/data/tokenizer/tmp/lm_compare_results')
DOCS = Path(__file__).resolve().parent.parent / 'docs'

SUITES = [
    ('96M', '96m', ['bp_0.9.3_l2r', 'bp_0.9.3_small_16k', 'hf_bpe', 'tiktoken_o200k']),
    ('300M', '300m', ['bp_0.9.3_l2r', 'bp_0.9.3_small_16k', 'hf_bpe', 'tiktoken_o200k']),
    ('900M', '900m',
     ['bp_0.9.3_l2r', 'bp_0.9.3_small_16k', 'bp_0.9.3_ladder_8k', 'hf_bpe', 'tiktoken_o200k']),
]
CMP_CASES = [('96m', 'bp_0.9.3_small_16k'), ('96m', 'bp_0.9.3_l2r'), ('300m', 'bp_0.9.3_l2r'),
             ('300m', 'bp_0.9.3_small_16k'), ('900m', 'bp_0.9.3_l2r'),
             ('900m', 'bp_0.9.3_small_16k')]
ORDERS = ['1', '2', '3', '4', '5', '6', '8', '12', 'inf']


def tok_label(mname: str, vocab_size: int | None = None) -> str:
    """Human-readable tokenizer name; vocab_size (when given) disambiguates vocab tiers."""
    if mname.startswith('bp_0.9.3'):
        if vocab_size:
            return f'BytePiece 0.9.3 (L2R, {vocab_size // 1000}k)'
        return 'BytePiece 0.9.3 (L2R)'
    if mname == 'hf_bpe':
        return f'HF Tokenizers BPE ({vocab_size // 1000}k)' if vocab_size else 'HF Tokenizers BPE'
    return 'tiktoken o200k_base'


def load(d: Path, suite: str, name: str) -> dict:
    p = d / f'{suite}__{name}.json'
    if not p.exists():
        raise FileNotFoundError(p)
    result = json.loads(p.read_text())
    model = result.get('any_gram', result)
    if model.get('model_format') != 'ANYGRAM1':
        raise ValueError(f'{p}: full-order ANYGRAM1 results required')
    return result


def load_infer(suite: str, name: str) -> dict | None:
    p = CMP_DIR / f'infer_{suite}__{name}.json'
    if not p.exists():
        return None
    result = json.loads(p.read_text())
    if result.get('any_gram_format') != 'ANYGRAM1':
        raise ValueError(f'{p}: full-order ANYGRAM1 timings required')
    return result


def kenlm_total_s(e: dict, fmt: str) -> float:
    return e['lmplz_s'] + e['formats'][fmt]['convert_s']


def kenlm_peak_rss(e: dict, fmt: str) -> float:
    return max(e['lmplz_rss_gb'], e['formats'][fmt]['convert_rss_gb'])


def setup_lines(en: bool) -> list[str]:
    if en:
        return [
            'The 96M / 300M / 900M experiments use **publicly available open corpora** (Chinese Wikipedia, English '
            'Wikipedia, and permissively licensed GitHub code), mixed 1:1:1 by bytes at '
            '**96 MB / 300 MB / 900 MB**. Heldout test sets have **zero document-level SHA256 '
            'overlap** with training and match the training size per domain (32 / 100 / 300 MB '
            'each).',
            '',
            '- **Hardware**: Intel Xeon Platinum 8575C (192 vCPU), Python 3.12, Linux x86_64.',
            '- **Model**: any-gram uses the sole full-order Shrinkage-MKN algorithm (with the '
            'global prior as an upper bound on continuation discounts) and `ANYGRAM1` repeat-only '
            'storage. The other engines retain their recorded versions/configurations. '
            'Memory is in decimal GB; kernel KiB values are converted using 1024 bytes per KiB.',
            '- **Protocol**: Training runs in an isolated subprocess with kernel-tracked peak RSS. '
            'All engines consume the **exact same tokenized stream** (one document per line, `<s>` '
            'at start, `</s>` never charged during scoring).',
            '- **BPB (bits per byte, lower is better)**: '
            '$`-\\frac{1}{N_{\\mathrm{bytes}}} \\sum_i \\log_2 P(w_i \\mid w_{ < i })`$, where $`w_i`$ is '
            'the $`i`$-th test token, $`w_{ < i }`$ its within-document prefix, and '
            '$`N_{\\mathrm{bytes}}`$ the total UTF-8 byte length of the test set.',
        ]
    return [
        '96M / 300M / 900M 实验基于**公开开源语料**（中文维基、英文维基、宽松许可 GitHub 代码），按字节 1:1:1 混合为 '
        '**96 MB / 300 MB / 900 MB** 三档规模；留出测试集与训练集**整篇文档 SHA256 严格零重叠**，'
        '每个领域测试集大小与训练切片一致（各 32 / 100 / 300 MB）。',
        '',
        '- **硬件环境**：Intel Xeon Platinum 8575C（192 vCPU），Python 3.12，Linux x86_64。',
        '- **模型版本**：any-gram 使用唯一的全阶收缩 MKN（以全局先验为各阶回退折扣上界）与 `ANYGRAM1` '
        '重复状态存储；其他引擎沿用记录中的版本和配置。内存统一为十进制 GB，内核 KiB 按 1024 字节换算。',
        '- **公平性协议**：训练在**独立子进程**中进行并读取内核记录的峰值物理内存；'
        '各引擎输入**完全相同的 token 流**（每篇文档一行，句首 `<s>`，打分均不对句尾 `</s>` 计费）。',
        '- **BPB（每字节比特数，越低越好）**：'
        '$`-\\frac{1}{N_{\\mathrm{bytes}}} \\sum_i \\log_2 P(w_i \\mid w_{ < i })`$，'
        '其中 $`w_i`$ 为测试集第 $`i`$ 个 token，$`w_{ < i }`$ 为其文档内上文，'
        '$`N_{\\mathrm{bytes}}`$ 为测试集 UTF-8 总字节数。',
    ]


def generate_distinction(en: bool) -> str:
    L = []
    a = L.append

    def r(*cells):
        a('| ' + ' | '.join(str(c) for c in cells) + ' |')

    a('[[中文](distinction.md)|English]' if en else '[中文|[English](distinction_en.md)]')
    a('')
    a('# How any-gram Differs from Existing Tools' if en else '# any-gram 与主流实现的区别')
    a('')
    if en:
        a('## 1. Positioning: Not Reinventing the Wheel')
        a('')
        a('`any-gram` started from a concrete evaluation question: **as context order $`n`$ grows '
          'from $`1`$ to $`\\infty`$, how does language-model cross-entropy (BPB) change across '
          'tokenizers, vocab sizes, and domains?** Answering this requires an $`n`$-gram model '
          'that is *simultaneously* unbounded in order, strictly smoothed, and defined by one '
          'consistent formula across all orders. Existing tools each cover part of this space:')
        a('')
        a('- **KenLM** (Heafield, 2011/2013) is the industry standard for large **fixed-order** '
          'MKN models, but: (1) it is capped at order 6 unless recompiled with a larger '
          '`KENLM_MAX_ORDER`; (2) every order requires a separate training + ARPA conversion pass; '
          '(3) naively extending per-order Good-Turing discounts to high orders degenerates '
          '($`D_{k,1} \\to 1`$ as almost all long $`k`$-grams become singletons, zeroing out their '
          'probability mass); and (4) its Python API is read-only—training goes through on-disk '
          'text and large ARPA intermediate files.')
        a('- **Official infini-gram** (Liu et al., COLM 2024) builds an unsmoothed suffix-array '
          'index for exact unbounded substring retrieval at trillion-token scale. Without neural '
          'interpolation, however, **56–59% of positions in a deduplicated heldout set receive '
          'zero probability**, so standalone perplexity / BPB is $`+\\infty`$.')
        a('')
        a('`any-gram` fills the remaining gap—a **strictly unified, smoothed any-order MKN model '
          'served by a single index**:')
        a('')
        a('1. **One mathematical definition from $`n=1`$ to $`n=\\infty`$**: Shrinkage-MKN shrinks '
          'per-order Chen & Goodman discounts toward a corpus-wide prior by effective sample size, '
          'eliminating high-order Good-Turing degeneration while preserving classic MKN at low '
          'orders.')
        a('2. **Fit once, query every order**: The global prior, continuation discounts, and '
          'repeat-only suffix automaton depend only on the corpus, not on $`n`$. One '
          "`AnyGram(order='inf')` fit answers any $`1 \\le n \\le \\infty`$ query—bit-identical to "
          'fitting order $`n`$ separately.')
        a('3. **Exact $`c^\\ast`$ in linear space, parallel build & fast scoring**: Suffix-automaton / '
          'suffix-tree duality constructs the repeat-only SAM and exact $`c^\\ast`$ directly in '
          'parallel via reversed suffix array + virtual-tree Weiner links in $`O(N)`$ space, and '
          'telescoping products skip entire non-maximal suffix intervals in $`O(1)`$.')
        a('4. **Minimal engineering surface**: Pure C++17 + `numpy`, one-line in-memory Python '
          '`fit()`, and single-file `.agm` with millisecond zero-copy `mmap` loading.')
        a('')
        a('In short, the three tools are **complementary**: KenLM targets fixed low-order '
          'production LMs, infini-gram targets exact corpus-scale substring retrieval, and '
          '`any-gram` targets consistent any-order (up to $`\\infty`$) smoothed modeling and '
          'tokenizer evaluation.')
        a('')
        a('## 2. Setup & Metrics')
        a('')
        for ln in setup_lines(en):
            a(ln)
        a('- **Baselines**: **KenLM 0.3.0** (`lmplz` + `build_binary`, Modified Kneser-Ney with '
          '`--discount_fallback`, default `KENLM_MAX_ORDER=6`; both **probing** hash-table and '
          '**8-bit quantized array-trie** formats) and **official infini-gram** '
          '(unsmoothed suffix-array index).')
        a('')
        a('## 3. Accuracy, Training Cost & Model Size')
        a('')
        r('Scale / Tokenizer (Vocab)', 'Engine & Order', 'Train + Convert (s) ↓', 'Peak RSS (GB) ↓',
          'Model Size (MB) ↓', 'Mixed BPB ↓', 'Code BPB ↓')
        r(':---', ':---', '---:', '---:', '---:', '---:', '---:')
    else:
        a('## 1. 定位与初衷：不是重复造轮子')
        a('')
        a('`any-gram` 源于一个非常具体的评测需求：**当上下文阶数 $`n`$ 从 $`1`$ 增大到 $`\\infty`$ 时，'
          '不同分词器、不同词表大小、不同领域的语言模型交叉熵（BPB）究竟如何变化？** '
          '要严谨回答这个问题，需要一个同时满足“**任意阶（直至无穷）、严格平滑、全阶共用同一个数学定义**”的 '
          '$`n`$-gram 模型。现有主流工具各自覆盖了其中一部分，但都没有同时满足这三点：')
        a('')
        a('- **KenLM**（Heafield, 2011/2013）是大规模**固定低阶** MKN 模型的工业标准，但：'
          '(1) 默认编译上限为 6 阶，超过需修改 `KENLM_MAX_ORDER` 重编译；'
          '(2) 每换一个阶数都要重新训练并生成 ARPA 中间文件；'
          '(3) 若把逐阶独立的 Good-Turing 折扣直接照搬到高阶，几乎所有长 $`k`$-gram 都是单例，'
          '导致 $`D_{k,1} \\to 1`$、单例概率质量归零，高阶退化为低阶；'
          '(4) Python 接口只读，训练必须走磁盘文本与大体积 ARPA 文件。')
        a('- **官方 infini-gram**（Liu et al., COLM 2024）用后缀数组实现了万亿 token 级的无界精确子串检索，'
          '但它是**无平滑计数索引**：在去重留出集上有 **56%～59%** 的位置概率为 0，'
          '不与神经模型插值时，单独的困惑度 / BPB 为 $`+\\infty`$。')
        a('')
        a('`any-gram` 补上的正是这块空白——**用同一个平滑数学定义、同一个索引支持 $`1`$ 到 $`\\infty`$ 全阶建模**：')
        a('')
        a('1. **全阶统一的数学定义**：Shrinkage-MKN 将各阶 Chen & Goodman 折扣按有效样本量向全语料共享先验收缩，'
          '既保留低阶经典 MKN 的行为，又消除了高阶 Good-Turing 退化，使 $`n \\to \\infty`$ 有严格、不退化的极限。')
        a('2. **一次训练，任意阶评测**：全局先验、逐阶回退折扣与重复状态后缀自动机只依赖语料、与 $`n`$ 无关。'
          "只需训练一次 `AnyGram(order='inf')`，即可直接评测任意 $`1 \\le n \\le \\infty`$，"
          '结果与单独训练 $`n`$ 阶模型逐位一致。')
        a('3. **线性空间精确 $`c^\\ast`$、全核并行构建与极速打分**：借助后缀自动机–后缀树对偶定理，'
          '通过反转后缀数组与并行虚树 Weiner 链接在 $`O(N)`$ 空间内直接构建重复状态 SAM 与精确 $`c^\\ast`$，'
          '并通过望远镜级数将整段非最长后缀回退压缩为 $`O(1)`$ 跳跃。')
        a('4. **极轻量的工程闭环**：仅依赖 C++17 与 `numpy`，Python 一行 `fit()` 直接读取内存数组，'
          '单文件 `.agm` 支持 `mmap` 毫秒级零拷贝加载。')
        a('')
        a('简言之，三者是**互补关系**而非替代关系：KenLM 面向固定低阶生产级语言模型，'
          'infini-gram 面向语料级精确子串检索与神经插值，`any-gram` 则面向**任意阶（直至无穷）严格统一的平滑建模与分词器评测**。')
        a('')
        a('## 2. 评测环境与指标口径')
        a('')
        for ln in setup_lines(en):
            a(ln)
        a('- **对比基线**：**KenLM 0.3.0**（`lmplz` + `build_binary`，Modified Kneser-Ney 配 '
          '`--discount_fallback`，按官方默认 `KENLM_MAX_ORDER=6` 编译；同时评测 **probing 哈希表**与 '
          '**8-bit 量化 array-trie** 两种格式）与 **官方 infini-gram**（无平滑后缀数组索引）。')
        a('')
        a('## 3. 精度、训练成本与模型体积对比')
        a('')
        r('规模 / 分词器（词表）', '引擎与阶数', '训练+转二进制 (s) ↓', '峰值内存 (GB) ↓', '模型体积 (MB) ↓', '混合 BPB ↓',
          '代码 BPB ↓')
        r(':---', ':---', '---:', '---:', '---:', '---:', '---:')

    once_s = ' (single fit)' if en else '（一次训练）'
    unsmoothed = '$`+\\infty`$ (unsmoothed)' if en else '$`+\\infty`$（无平滑）'
    code_gains, mix_gains = [], []
    for suite, mname in CMP_CASES:
        res = load(CMP_DIR, suite, mname)
        label = f'{suite.upper()} / {tok_label(mname, res["vocab_size"])}'
        ag = res['any_gram']
        k6 = res['kenlm']['6']['formats']['probing']
        code_gains.append(
            (k6['domains']['code'] - ag['domains']['code']['inf']) / k6['domains']['code'] * 100)
        mix_gains.append((k6['bpb'] - ag['bpb']['inf']) / k6['bpb'] * 100)
        for n, ke in res['kenlm'].items():
            for fmt, fname in [('probing', 'probing'), ('trie_q8', 'trie-q8')]:
                fe = ke['formats'][fmt]
                r(label, f'KenLM-{n} ({fname})', f'{kenlm_total_s(ke, fmt):.1f}',
                  f'{kenlm_peak_rss(ke, fmt):.2f}', f'{fe["model_mb"]:.0f}', f'{fe["bpb"]:.4f}',
                  f'{fe["domains"]["code"]:.4f}')
        for o, oname in [('6', '6'), ('inf', '\\infty')]:
            bpb, code = f'{ag["bpb"][o]:.4f}', f'{ag["domains"]["code"][o]:.4f}'
            if o == 'inf':
                bpb, code = f'**{bpb}**', f'**{code}**'
            r(label, f'**any-gram** ($`n={oname}`$)', f'**{ag["fit_s"]:.1f}**{once_s}',
              f'{ag["peak_rss_gb"]:.2f}', f'{ag["model_mb"]:.0f}', bpb, code)
        ig = res.get('infini_gram')
        if ig:
            ig_name = 'infini-gram (index only)' if en else 'infini-gram（仅后缀数组索引）'
            bs = f'{ig["build_s"]:.1f}' if ig.get('build_s') else '—'
            rss = f'{ig["peak_rss_gb"]:.2f}' if ig.get('peak_rss_gb') else '—'
            r(label, ig_name, bs, rss, f'{ig["index_mb"]:.0f}', unsmoothed, '—')

    a('')
    cg_rng = f'{min(code_gains):.1f}–{max(code_gains):.1f}%'
    mg_rng = f'{min(mix_gains):.2f}–{max(mix_gains):.2f}%'
    tp_x, tt_x = [], []
    for suite, mname in CMP_CASES:
        res = load(CMP_DIR, suite, mname)
        ag_s = res['any_gram']['fit_s']
        tp_x.append(kenlm_total_s(res['kenlm']['6'], 'probing') / ag_s)
        tt_x.append(kenlm_total_s(res['kenlm']['6'], 'trie_q8') / ag_s)
    tp_rng = f'{min(tp_x):.0f}–{max(tp_x):.0f}×'
    tt_rng = f'{min(tt_x):.0f}–{max(tt_x):.0f}×'
    b6_diffs = [(load(CMP_DIR, s, m)['any_gram']['bpb']['6'] -
                 load(CMP_DIR, s, m)['kenlm']['6']['formats']['probing']['bpb']) /
                load(CMP_DIR, s, m)['kenlm']['6']['formats']['probing']['bpb'] * 100
                for s, m in CMP_CASES]
    b6_rng = f'{min(b6_diffs):.2f}–{max(b6_diffs):.2f}%'
    if en:
        a(f'- **Low-order parity**: `any-gram` BPB-6 is within {b6_rng} of KenLM-6; the models '
          'differ in discount shrinkage and single-`<s>` boundary truncation vs KenLM padding.')
        a(f'- **Unbounded gain**: On the **same** index, $`n=\\infty`$ lowers BPB below KenLM-6 by '
          f'**{mg_rng}** on mixed text and **{cg_rng}** on code across all six settings.')
        a(f'- **Build time & all orders in one file**: `any-gram` fit + save is **{tp_rng}** faster '
          f'than building a single KenLM-6 `probing` model (**{tt_rng}** faster than `trie-q8`), '
          f'yet one `.agm` file serves **every order $`1..\\infty`$** while each KenLM file stores '
          f'only one order. (Note: KenLM `lmplz` uses bounded-RAM on-disk sorting, and official '
          f'`infini-gram` uses an out-of-core Rust merger engineered for trillion-token corpora; '
          f'their fixed disk I/O overhead is more visible at 96–900 MB than at trillion scale.)')
    else:
        a(f'- **低阶精度对齐**：`any-gram` 的 6 阶 BPB 与 KenLM-6 差距仅 {b6_rng}；两者在折扣收缩及'
          '句首处理上不同（单 `<s>` 边界截断，对比 KenLM 的句首填充）。')
        a(f'- **无界阶收益**：在**同一个索引**上，$`n=\\infty`$ 在全部 6 组设置下都比 KenLM-6 更低——'
          f'混合 BPB 下降 **{mg_rng}**，代码 BPB 下降 **{cg_rng}**。')
        a(f'- **构建耗时与全阶共享**：`any-gram` 训练 + 保存比单独构建一个 KenLM-6 `probing` 模型快 '
          f'**{tp_rng}**（比 `trie-q8` 快 **{tt_rng}**），且单个 `.agm` 文件即支持**全阶数 $`1..\\infty`$** '
          f'查询，而 KenLM 每个文件仅对应一个阶数。（注：KenLM `lmplz` 采用可控内存的磁盘外排，'
          f'官方 `infini-gram` 的 Rust 索引器面向万亿 token 外存归并设计，二者在 96–900 MB 中小规模下'
          f'的固定磁盘 I/O 与进程开销占比偏高，不能直接按小规模耗时外推其万亿级吞吐。）')
    a('')

    sec4 = 'Inference (Scoring) Throughput & Load Latency' if en else '推理（打分）吞吐与模型加载延迟'
    a('## 4. ' + sec4)
    a('')
    if en:
        a('Steady-state throughput on **mixed heldout document prefixes** (ZH + EN + Code; '
          'a shared document-count cap targeting at most 32 MB per domain, identical token streams '
          'for all engines), best of 2 (`1T`) or 3 (`32T`) timed runs after one warm-up pass '
          '(`any-gram` scored with `unpack=True` flat arrays). MB/s uses each full domain’s '
          'average bytes/token to estimate prefix bytes; M tok/s uses exact token counts. '
          '`1T` = single thread; `32T` = 32 threads. Load latency measures only opening and mapping '
          'the file in a fresh process, not faulting every model page into RAM.')
        a('')
        r('Scale / Tokenizer', 'Engine & Order', 'Load (ms) ↓', '1T (MB/s) ↑', '32T (MB/s) ↑',
          '32T (M tok/s) ↑')
    else:
        a('在**混合留出集的文档前缀**（中文 + 英文 + 代码；以每域约 32 MB 为上限确定共同文档数，'
          '所有引擎使用完全相同的 token 流）上预热 1 轮后，分别取 2 轮（`1T`）或 3 轮（`32T`）最优的稳态吞吐'
          '（`any-gram` 以 `unpack=True` 平铺数组测稳态吞吐）。MB/s 用完整领域的平均 bytes/token '
          '估计切片字节数，M tok/s 使用精确 token 数。`1T` 为单线程，`32T` 为 32 线程；'
          '加载耗时在全新子进程中测量，仅包括打开和映射文件，不包括将全部模型页面读入内存。')
        a('')
        r('规模 / 分词器', '引擎与阶数', '加载耗时 (ms) ↓', '单线程 (MB/s) ↑', '32 线程 (MB/s) ↑', '32 线程 (M tok/s) ↑')
    r(':---', ':---', '---:', '---:', '---:', '---:')
    infer_rows = [(s, m, ir) for s, m in CMP_CASES if (ir := load_infer(s, m)) is not None]

    def fmt_b(val: float, best: bool) -> str:
        return f'**{val:.1f}**' if best else f'{val:.1f}'

    for suite, mname, ir in infer_rows:
        label = f'{suite.upper()} / {tok_label(mname, ir["vocab_size"])}'
        best_load = ir['any_gram']['inf']['32T']['load_ms']
        for n in ('3', '6'):
            best_32 = max(ir['kenlm'][n][f]['32T']['mb_per_s'] for f in ('probing', 'trie_q8'))
            best_32 = max(best_32, ir['any_gram'][n]['32T']['mb_per_s'])
            if n == '6':
                best_32 = max(best_32, ir['any_gram']['inf']['32T']['mb_per_s'])
            for fmt, fname in [('probing', 'probing'), ('trie_q8', 'trie-q8')]:
                fe = ir['kenlm'][n][fmt]
                r(label, f'KenLM-{n} ({fname})', f'{fe["32T"]["load_ms"]:.1f}',
                  f'{fe["1T"]["mb_per_s"]:.1f}',
                  fmt_b(fe['32T']['mb_per_s'],
                        fe['32T']['mb_per_s'] == best_32), f'{fe["32T"]["mtok_per_s"]:.1f}')
        for o, oname in [('3', '3'), ('6', '6'), ('inf', '\\infty')]:
            fe = ir['any_gram'][o]
            ref_n = '3' if o == '3' else '6'
            best_32 = max(ir['kenlm'][ref_n][f]['32T']['mb_per_s'] for f in ('probing', 'trie_q8'))
            best_32 = max(best_32, ir['any_gram'][ref_n]['32T']['mb_per_s'],
                          ir['any_gram']['inf']['32T']['mb_per_s'])
            r(label, f'**any-gram** ($`n={oname}`$)',
              fmt_b(fe['32T']['load_ms'],
                    fe['32T']['load_ms'] == best_load), f'{fe["1T"]["mb_per_s"]:.1f}',
              fmt_b(fe['32T']['mb_per_s'], fe['32T']['mb_per_s'] == best_32),
              f'{fe["32T"]["mtok_per_s"]:.1f}')
    a('')
    if infer_rows:
        sp = [
            ir['any_gram']['inf']['32T']['mb_per_s'] /
            ir['kenlm']['6']['probing']['32T']['mb_per_s'] for _, _, ir in infer_rows
        ]
        st = [
            ir['any_gram']['inf']['32T']['mb_per_s'] /
            ir['kenlm']['6']['trie_q8']['32T']['mb_per_s'] for _, _, ir in infer_rows
        ]
        ld = [
            ir['kenlm']['6']['probing']['32T']['load_ms'] / ir['any_gram']['inf']['32T']['load_ms']
            for _, _, ir in infer_rows
        ]
        ag_loads = [ir['any_gram']['inf']['32T']['load_ms'] for _, _, ir in infer_rows]
        k6_loads = [ir['kenlm']['6']['probing']['32T']['load_ms'] for _, _, ir in infer_rows]
        s1_ratios = [
            ir['any_gram']['inf']['1T']['mb_per_s'] /
            ir['kenlm']['6']['probing']['1T']['mb_per_s'] * 100 for _, _, ir in infer_rows
        ]
        rows_900 = [ir for s, _, ir in infer_rows if s == '900m']
        k6_900 = [ir['kenlm']['6']['probing']['32T']['mb_per_s'] for ir in rows_900]
        ag_900 = [ir['any_gram']['inf']['32T']['mb_per_s'] for ir in rows_900]
        max_gb = max(load(CMP_DIR, s, m)['any_gram']['model_mb'] for s, m, _ in infer_rows) / 1000
        p_rng = f'{min(sp):.1f}–{max(sp):.1f}×'
        t_rng = f'{min(st):.1f}–{max(st):.1f}×'
        l_rng = f'{min(ld):.0f}–{max(ld):.0f}×'
        ms_rng = f'{min(ag_loads):.1f}–{max(ag_loads):.1f} ms'
        k6_ms_rng = f'{min(k6_loads):.0f}–{max(k6_loads):.0f} ms'
        s1_rng = f'{min(s1_ratios):.0f}–{max(s1_ratios):.0f}%'
        tp900_rng = f'{min(ag_900):.0f}–{max(ag_900):.0f} MB/s'
        k6_900_rng = f'{min(k6_900):.0f}–{max(k6_900):.0f} MB/s'
        if en:
            a(f'- **Single-thread**: KenLM `probing` is fastest (direct hash lookup per order); '
              f'`any-gram` runs at ~{s1_rng} of KenLM-6 `probing` and edges out KenLM-6 `trie-q8`.')
            a(f'- **Multi-thread (32T)**: `any-gram` at $`n=\\infty`$ beats KenLM-6 across all six '
              f'settings—**{p_rng}** faster than `probing` and **{t_rng}** faster than `trie-q8`. '
              f'The gap widens with scale: at 900M, KenLM-6 `probing` drops to {k6_900_rng} as its '
              f'hash table far exceeds LLC, while `any-gram` sustains {tp900_rng} via compact '
              f'transitions and $`O(1)`$ telescoping suffix jumps.')
            a(f'- **Load latency**: `any-gram` cold-loads in **{ms_rng}** across all six models '
              f'(up to {max_gb:.1f} GB) via zero-copy `mmap`—**{l_rng}** faster than KenLM-6 `probing` '
              f'({k6_ms_rng}, which populates its hash table into RAM).')
        else:
            a(f'- **单线程**：KenLM `probing` 直接哈希查找最快（`any-gram` 约为其 {s1_rng}），'
              '`any-gram` 在全部 6 组中均略快于同阶 KenLM-6 `trie-q8`。')
            a(f'- **多线程（32T）**：`any-gram`（$`n=\\infty`$）在全部 6 组中均超过 KenLM-6——'
              f'比 `probing` 快 **{p_rng}**，比 `trie-q8` 快 **{t_rng}**，且规模越大优势越明显：'
              f'900M 下 KenLM-6 `probing` 因哈希表远超 LLC 降至 {k6_900_rng}，'
              f'`any-gram` 凭借紧凑转移与非最长后缀 $`O(1)`$ 望远镜跳跃仍保持 {tp900_rng}。')
            a(f'- **加载耗时**：`any-gram` 全部 6 组模型（最大 {max_gb:.1f} GB）冷加载均在 **{ms_rng}**，'
              f'比需将哈希表读入内存的 KenLM-6 `probing`（{k6_ms_rng}）快 **{l_rng}**。')
        a('')

    a('## 5. ' + ('Usability & Engineering Integration' if en else '易用性与工程集成对比'))
    a('')
    if en:
        r('Dimension', 'any-gram', 'KenLM 0.3.0', 'Official infini-gram')
        r(':---', ':---', ':---', ':---')
        r('Dependencies & install', '`pip install any-gram` (`numpy` + C++17 only)',
          'CMake + Boost + Eigen + zlib/lzma', 'Rust (`cargo`) indexer + C++ engine + pybind11')
        r('Training interface', 'One-line Python `AnyGram().fit(docs)`',
          'CLI `lmplz` → text ARPA → `build_binary` (Python API is read-only)',
          'Rust CLI indexer → C++ query engine')
        r('Data input', 'In-memory `uint32` / NumPy / `memmap` (zero-copy)',
          'Space-delimited text file on disk + large ARPA temp files',
          'Raw binary token file + suffix array on disk')
        r('Multi-order support', '**Fit once, query any $`1 \\le n \\le \\infty`$**',
          'Retrain per order; recompile to exceed order 6', 'Unbounded raw counts only')
        r('Smoothed PPL / BPB', 'Built-in `ppl()` / `bpb()` (exact $`\\log_2`$)',
          'Returns $`\\log_{10}`$ with `</s>` charged by default',
          'Not provided ($`P=0`$ on 56–59% of tokens)')
        r('Model loading', '`AnyGram.load()` (`mmap`, milliseconds)',
          '`kenlm.Model()` (default `POPULATE_OR_READ` into RAM; C++ supports `LAZY` `mmap`)',
          'Memory-mapped suffix array')
        a('')
        a('## 6. Other Related Libraries & Ecosystem Landscape')
        a('')
        a('Beyond KenLM and official `infini-gram`, the broader statistical LM and corpus-indexing '
          'ecosystem includes several notable tools—none of which occupy the same "unbounded '
          'smoothed MKN" niche, so KenLM (fixed-order MKN ceiling) and `infini-gram` (unbounded '
          'SA benchmark) remain the two most directly relevant baselines:')
        a('')
        a('- **Classic fixed-order $`n`$-gram toolkits**: **SRILM** (Stolcke, 2002) covers a wide '
          'array of smoothing methods but uses a non-open commercial-restricted license and '
          'in-memory hash tables that are much larger and slower than KenLM (KenLM `trie` uses '
          '~21% of SRILM compact RAM). **IRSTLM**, **MITLM**, and **OpenGrm NGram** are older '
          'fixed-order ($`n \\le 6`$) C++ toolkits with lower maintenance activity and slower '
          'pipelines than KenLM.')
        a('- **Recent unbounded corpus-search indices (2024–2026)**: **infini-gram mini** '
          '(Xu et al., 2025, `arXiv:2506.12229`) uses an **FM-index** to shrink internet-scale '
          'search indices to ~0.44× raw text size (scaling to 83 TB for exact match and benchmark '
          'contamination analysis). **Rusty-DAWG** (Merrill et al., 2024/2025) uses a compacted '
          'suffix automaton (DAWG) for corpus-size-independent $`n`$-gram novelty search. Newer '
          'systems such as **SoftMatcha 2** (2026) and **Cascade** (2026) target trillion-scale '
          'soft pattern search and GPU-accelerated out-of-core suffix-array construction. Like '
          'official `infini-gram`, all of these are **unsmoothed search/counting indices** rather '
          'than standalone smoothed language models.')
        a('- **Other families**: Variable-order compressors (**PPM / CTW**) target small-alphabet '
          '(byte-level) lossless compression rather than 16k–200k token MKN LMs; pure-Python '
          'implementations such as **`nltk.lm`** are educational and orders of magnitude slower.')
        a('')
        a('## 7. Which Tool Should You Choose?')
        a('')
        a('- **KenLM**: You need a fixed 3–6 order LM in a C++ serving stack with the lowest '
          'single-thread latency (`probing`) or smallest quantized footprint (`trie-q8`).')
        a('- **infini-gram / infini-gram mini / Rusty-DAWG**: You need trillion-token exact '
          'substring search, contamination checking, attribution, or neural-LM interpolation.')
        a('- **any-gram**: You want smoothed probabilities from a single model across **any order '
          '$`1 \\le n \\le \\infty`$**—such as comparing tokenizers on full-order BPB curves—or a '
          'lightweight, self-contained Python workflow for unbounded MKN modeling.')
    else:
        r('维度', 'any-gram', 'KenLM 0.3.0', '官方 infini-gram')
        r(':---', ':---', ':---', ':---')
        r('安装与依赖', '`pip install any-gram`（仅 `numpy` + C++17）', 'CMake + Boost + Eigen + zlib/lzma',
          'Rust (`cargo`) 索引器 + C++ 引擎 + pybind11')
        r('训练接口', 'Python `AnyGram().fit(docs)` 一行完成',
          '命令行 `lmplz` → 文本 ARPA → `build_binary`（Python 接口只读）', 'Rust 命令行建索引 → C++ 查询引擎')
        r('数据输入', '内存 `uint32` / NumPy / `memmap` 零拷贝', '磁盘空格分隔文本 + 大体积 ARPA 中间文件',
          '二进制 token 文件 + 磁盘后缀数组')
        r('多阶支持', '**一次训练，任意阶 $`1 \\le n \\le \\infty`$ 查询**', '每阶需单独训练；超 6 阶需改宏重编译', '仅无界原始频次')
        r('平滑 PPL / BPB', '内置 `ppl()` / `bpb()`（精确 $`\\log_2`$）',
          '返回 $`\\log_{10}`$ 且默认对 `</s>` 计费，需手动换算', '不提供（56%～59% 位置概率为 0）')
        r('模型加载', '`AnyGram.load()`（`mmap` 毫秒级零拷贝）',
          '`kenlm.Model()`（默认 `POPULATE_OR_READ` 预读入内存，C++ 可配 `LAZY` 惰性 `mmap`）', '`mmap` 后缀数组')
        a('')
        a('## 6. 其他相关开源库与生态定位')
        a('')
        a('除 KenLM 与官方 `infini-gram` 外，统计语言模型与语料索引生态中还有若干经典与新兴工具，'
          '但均不直接落在“任意阶严格平滑 MKN”象限，因此基准聚焦 KenLM（固定低阶 MKN 工业天花板）'
          '与 `infini-gram`（无界后缀数组标杆）作为核心参照：')
        a('')
        a('- **经典固定低阶 $`n`$-gram 工具**：**SRILM**（Stolcke, 2002）平滑算法最全，但采用非开源商用限制许可，'
          '且全内存哈希表在速度与内存上显著弱于 KenLM（KenLM 官方基准显示其 `trie` 内存仅为 SRILM 紧凑版的约 21%）；'
          '**IRSTLM**、**MITLM**、**OpenGrm NGram** 均为较早期的固定低阶（$`n \\le 6`$）C++ 工具，'
          '维护活跃度较低且工程性能不及 KenLM。')
        a('- **近年新兴无界语料检索引擎（2024–2026）**：**infini-gram mini**（Xu et al., 2025, '
          '`arXiv:2506.12229`）基于 **FM-index** 将互联网级索引压缩至原文本的约 0.44×（支持 83 TB 语料精确检索'
          '与基准污染检测）；**Rusty-DAWG**（Merrill et al., 2024/2025）用压缩后缀自动机（DAWG）实现与语料规模无关的'
          '常数时间无界 $`n`$-gram 新颖度检索；近期如 **SoftMatcha 2**（2026）与 **Cascade**（2026）则分别面向万亿语料'
          '软模式匹配与 GPU 外存后缀数组构建。与官方 `infini-gram` 相同，这些工具均属于**无平滑子串计数/检索索引**，'
          '不作为独立平滑语言模型输出有限 PPL / BPB。')
        a('- **其他技术路线**：可变阶压缩模型（**PPM / CTW**）主要面向 256 字节小字母表无损压缩，'
          '缺乏面向 16k～200k 大词表的高并发语言模型实现；**`nltk.lm`** 等纯 Python 实现主要用于教学，'
          '性能不在同一工程量级。')
        a('')
        a('## 7. 如何选择？')
        a('')
        a('- **选 KenLM**：只需要固定 3～6 阶模型，部署在 C++ 线上服务中，追求极致单线程延迟（`probing`）'
          '或最小量化体积（`trie-q8`）。')
        a('- **选 infini-gram / infini-gram mini / Rusty-DAWG**：需要在万亿级语料上做精确子串检索、'
          '数据污染检测、归因分析或与神经模型插值。')
        a('- **选 any-gram**：希望在**同一个模型上评测任意阶 $`1 \\le n \\le \\infty`$** 的平滑概率与 '
          'BPB/PPL（如分词器的全阶上下文建模对比），或需要轻量、无重依赖的 Python 无界 MKN 训练与推理闭环。')
    a('')
    return '\n'.join(L)


def generate_benchmarks(en: bool) -> str:
    L = []
    a = L.append

    def r(*cells):
        a('| ' + ' | '.join(str(c) for c in cells) + ' |')

    a('[[中文](benchmarks.md)|English]' if en else '[中文|[English](benchmarks_en.md)]')
    a('')
    a('# Benchmarks & Reproducible Evaluation' if en else '# 性能数据与可复现基准')
    a('')
    a('## 1. ' + ('Setup & Metrics' if en else '评测环境与指标口径'))
    a('')
    for ln in setup_lines(en):
        a(ln)
    if en:
        a('')
        a('> For how `any-gram` differs from KenLM and official infini-gram (with head-to-head '
          'comparisons), see [Distinction](distinction_en.md).')
    else:
        a('')
        a('> 与 KenLM、官方 infini-gram 的本质区别及同场对比请参阅 [与主流实现的区别](distinction.md)。')
    a('')

    sec2 = ("Build Cost, Model Size & Scoring Throughput (single `order='inf'` fit per tokenizer)"
            if en else "构建开销、模型体积与打分吞吐（每个分词器仅训练一次 `order='inf'`）")
    a('## 2. ' + sec2)
    a('')
    if en:
        r('Scale / Tokenizer', 'Fit + Save (s) ↓', 'Peak RSS (GB) ↓', 'Model Size (MB) ↓',
          'Load (ms) ↓', '1T (MB/s) ↑', '32T $`n=6`$ (MB/s) ↑', '32T $`n=\\infty`$ (MB/s) ↑')
    else:
        r('规模 / 分词器', '训练+保存 (s) ↓', '峰值内存 (GB) ↓', '模型体积 (MB) ↓', '加载耗时 (ms) ↓', '单线程 (MB/s) ↑',
          '32 线程 $`n=6`$ (MB/s) ↑', '32 线程 $`n=\\infty`$ (MB/s) ↑')
    r(':---', '---:', '---:', '---:', '---:', '---:', '---:', '---:')
    for suite, mname in CMP_CASES:
        res = load(CMP_DIR, suite, mname)
        ag = res['any_gram']
        ir = load_infer(suite, mname)
        label = f'{suite.upper()} / {tok_label(mname, res["vocab_size"])}'
        if ir is not None:
            ag_i = ir['any_gram']
            load_ms = f'{ag_i["inf"]["32T"]["load_ms"]:.1f}'
            mb_1t = f'{ag_i["inf"]["1T"]["mb_per_s"]:.1f}'
            mb_6 = f'{ag_i["6"]["32T"]["mb_per_s"]:.1f}'
            mb_inf = f'{ag_i["inf"]["32T"]["mb_per_s"]:.1f}'
        else:
            load_ms = mb_1t = mb_6 = mb_inf = '—'
        r(label, f'{ag["fit_s"]:.1f}', f'{ag["peak_rss_gb"]:.2f}', f'{ag["model_mb"]:.0f}', load_ms,
          mb_1t, mb_6, mb_inf)
    a('')

    sec3 = ('Full-order BPB across Tokenizers (all orders from one index per tokenizer)'
            if en else '不同分词器的全阶 BPB 对比（每个分词器仅用同一个索引评测全阶）')
    a('## 3. ' + sec3)
    a('')
    for title, suite, models in SUITES:
        a(f'### {title}')
        a('')
        r('Tokenizer' if en else '分词器', 'Vocab' if en else '词表', 'B/Tok ↑',
          *(f'BPB-{o}' for o in ORDERS))
        r(':---', '---:', '---:', *(['---:'] * len(ORDERS)))
        rows = [(m, load(BENCH_DIR, suite, m)) for m in models]
        best = {o: min(res['mixed']['bpb'][o] for _, res in rows) for o in ORDERS}
        for m, res in rows:
            mm = res['mixed']
            cells = [
                f'**{mm["bpb"][o]:.4f}**' if mm['bpb'][o] == best[o] else f'{mm["bpb"][o]:.4f}'
                for o in ORDERS
            ]
            r(tok_label(m), f'{res["vocab_size"]:,}', f'{mm["btok"]:.3f}', *cells)
        a('')

    LARGE_DIR = Path('/data/tokenizer/tmp/large_lm_data')
    has_v2 = (LARGE_DIR / '10gb_50k_v2_results.json').exists()
    r10 = '10gb_50k_v2_results.json' if has_v2 else '10gb_50k_results.json'
    large_files = [
        ('10GB_open_mix', 'ZH/EN/code 1:1:1 (9.92 GB)', 'BytePiece 0.8.2 (50k)', r10),
        ('30GB_WuDao', 'WuDao (30.0 GB)', 'BytePiece 0.9.2 (L2R, 20k)', '30gb_20k_results.json'),
    ]
    large_rows = [(corpus, tk, json.loads((LARGE_DIR / fn).read_text()))
                  for _, corpus, tk, fn in large_files if (LARGE_DIR / fn).exists()]
    clean_path = LARGE_DIR / 'clean_eval_10gb/results_v8.json'
    clean = json.loads(clean_path.read_text()) if clean_path.exists() else None
    for result in [res for _, _, res in large_rows] + ([clean] if clean else []):
        if result.get('model_format') != 'ANYGRAM1':
            raise ValueError('Large-model BPB must be refreshed with ANYGRAM1')
    agm10_path = LARGE_DIR / '10gb_50k_inf.agm'
    agm30_path = LARGE_DIR / '30gb_20k_inf.agm'
    gb10 = agm10_path.stat().st_size / 1e9 if agm10_path.exists() else None
    gb30 = agm30_path.stat().st_size / 1e9 if agm30_path.exists() else None
    if large_rows:
        a('## 4. ' + ("Large-scale Corpora (`order='inf'`, 64-bit index)"
                      if en else "大规模语料实测（`order='inf'`，64 位索引）"))
        a('')
        if en:
            r('Corpus / Tokenizer', 'Tokens', 'Fit (min)', 'Peak RSS (GB)', 'Model (GB)', 'BPB-1',
              'BPB-3', 'BPB-6', 'BPB-12', 'BPB-inf')
        else:
            r('语料 / 分词器', 'Token 数', '构建耗时 (min)', '峰值内存 (GB)', '模型体积 (GB)', 'BPB-1', 'BPB-3',
              'BPB-6', 'BPB-12', 'BPB-inf')
        r(':---', '---:', '---:', '---:', '---:', '---:', '---:', '---:', '---:', '---:')
        for corpus, tk, res in large_rows:
            bp = res['bpb']
            mgb = res['model_gb']
            if gb10 and corpus.startswith('ZH/EN'):
                mgb = gb10
            elif gb30 and corpus.startswith('WuDao'):
                mgb = gb30
            r(f'{corpus} / {tk}', f'{res["train_tokens"] / 1e9:.2f}B', f'{res["fit_s"] / 60:.1f}',
              f'{res["peak_rss_gb"]:.1f}', f'{mgb:.1f}', f'{bp["1"]:.4f}', f'{bp["3"]:.4f}',
              f'{bp["6"]:.4f}', f'{bp["12"]:.4f}', f'**{bp["inf"]:.4f}**')
        a('')
        if en:
            a('Both large-scale runs were freshly measured end-to-end on the current parallel '
              '64-bit engine (`ANYGRAM1`, 64 threads; table shows pure fit time; saving to disk '
              'takes 28.6 s for 10 GB and 254.3 s for 30 GB). Compared with the earlier serial '
              'bidirectional-SAM engine (47.0 min / 389.9 GB on 10 GB; 251.7 min / 1,255.5 GB on '
              '30 GB), pure build time drops by **22–33×** and peak RSS drops by **~69%** '
              '(56–57 B/token in 64-bit mode), while repeat-only `ANYGRAM1` shrinks file size by '
              '58–67% vs the earlier full-state compact format. '
              'The 10 GB result uses the original 8 MB/domain slices immediately before training; '
              'nearby GitHub files share boilerplate and Wikipedia shards cluster topics. '
              'The 30 GB WuDao result uses 206 MB of disjoint heldout articles. WuDao is private '
              'and serves only as a scaling test, not an openly reproducible cross-engine benchmark.'
              )
        else:
            a('表中 10 GB 与 30 GB 均为现版全并行 64 位引擎（`ANYGRAM1`，64 线程）的完整端到端实测'
              '（构建耗时列为纯构建时间；另写盘耗时分别为 28.6 s 与 254.3 s）。对比早期串行双向 SAM 引擎'
              '（10 GB：47.0 min / 389.9 GB；30 GB：251.7 min / 1,255.5 GB），纯构建提速 **22～33×**、'
              '峰值内存直降 **~69%**（64 位仅 56～57 B/token），且重复状态 `ANYGRAM1` 体积较早期全状态紧凑格式缩小 58%～67%。'
              '10 GB 主表沿用紧邻训练流之前的每域 8 MB 切片；相邻 GitHub 文件共享模板，维基分片也有主题聚类。'
              '30 GB 悟道使用 206 MB 不重叠留出文档；悟道非公开，仅用于规模验证，不作为开源可复现的跨引擎比较。')
        if clean:
            code = ' / '.join(f'{clean["domains"]["code"][n]:.4f}' for n in ('3', '6', 'inf'))
            english = ' / '.join(f'{clean["domains"]["en"][n]:.4f}' for n in ('3', '6', 'inf'))
            a('')
            if en:
                a(f'On post-train 16 MB SHA256-disjoint slices, the 10 GB model has BPB-3/6/inf '
                  f'of **{code}** on code and **{english}** on English. Chinese retains the '
                  'original heldout slice because the full Chinese Wikipedia pool was used.')
            else:
                a(f'10 GB 模型在训练流之后另取的每域 16 MB、文档 SHA256 零重叠切片上，'
                  f'代码域 BPB-3/6/inf 为 **{code}**，英文域为 **{english}**；'
                  '中文维基全集已用于训练，沿用原留出集。')
        a('')

    history = Path('/data/tokenizer/tmp/ag_full_order/results_v7_backup')
    ablation = Path('/data/tokenizer/tmp/ag_math_next')
    ablation_tags = [('96M / 50k', '96m_50k', '96m__bp_0.9.3_l2r'),
                     ('300M / 50k', '300m_50k', '300m__bp_0.9.3_l2r'),
                     ('900M / 100k', '900m_100k', '900m__bp_0.9.3_l2r'),
                     ('900M / 16k', '900m_16k', '900m__bp_0.9.3_small_16k')]
    if history.exists() and (ablation / 'results_30gb_20k.json').exists() and large_rows:
        a('### ' + ('Evolution of the Discount Estimator' if en else '折扣估计的演进对照'))
        a('')
        if en:
            r('Corpus / Vocab', 'Order-96 bucket (old)', 'Full-order shrinkage only',
              'Full-order + prior cap (current)')
        else:
            r('语料 / 词表', '旧 96 阶分桶', '全阶（仅收缩）', '全阶 + 先验上界（当前）')
        r(':---', '---:', '---:', '---:')
        for label, tag, key in ablation_tags:
            v7 = json.loads((history / 'lm_compare_results' / f'{key}.json').read_text())
            ab = json.loads((ablation / f'results_{tag}.json').read_text())['variants']
            r(label, f'{v7["any_gram"]["bpb"]["inf"]:.4f}', f'{ab["base_m1e5"]["bpb"]["inf"]:.4f}',
              f'{ab["suffix_min_all"]["bpb"]["inf"]:.4f}')
        for label, tag, filename in [('10GB / 50k', '10gb_50k', '10gb_50k_v2_results.json'),
                                     ('30GB / 20k', '30gb_20k', '30gb_20k_results.json')]:
            v7 = json.loads((history / 'large_lm_data' / filename).read_text())
            ab = json.loads((ablation / f'results_{tag}.json').read_text())['variants']
            r(label, f'{v7["bpb"]["inf"]:.4f}', f'{ab["base_m1e5"]["bpb"]["inf"]:.4f}',
              f'{ab["suffix_min_all"]["bpb"]["inf"]:.4f}')
        a('')
        if en:
            a('All rows report BPB-inf on identical ablation indices and heldout sets (the 10 GB '
              'and 30 GB rows reflect the pre-boundary-fix ablation indices and therefore differ by '
              '0.0001–0.0003 from the freshly refitted Section 4 main table); only the current '
              'rightmost column is implemented. Shrinkage alone left a non-monotone discount hump '
              'on large corpora: Good-Turing kept pushing $`D_{k,1}`$ toward $`1`$ at orders where '
              '$`n_{k,2}`$ was still large (causing the initial 0.51% dip at 30 GB). Capping '
              'continuation discounts at the global prior via a suffix minimum removes that hump '
              'with zero extra hyperparameters, lowering BPB-inf by **0.04%–2.02%** over '
              'shrinkage-only across scales. Applying the same prior cap to finite-order top-level '
              'discounts further lowers 30 GB BPB-6 from 1.3292 to **1.3249** (BPB-12: 1.3056 → '
              '**1.3017** on the same ablation index).')
        else:
            a('表中每行均在同一消融索引、同一留出集上对比 BPB-inf（10 GB 与 30 GB 沿用早期消融索引，'
              '故与第 4 节修正文档边界后重训的主表存在 0.0001～0.0003 的微小差异）；当前仅实现最右列方案。'
              '仅做收缩时，大语料上 $`n_{k,2}`$ 在很高阶仍很大，Good-Turing 依旧把 $`D_{k,1}`$ 推向 $`1`$，'
              '形成非单调驼峰（这也是全阶化初期 30 GB 出现 0.51% 退步的原因）。'
              '在此基础上取后缀最小值、以全局先验为上界，无需任何新增超参数即可消除驼峰，'
              '使各规模 BPB-inf 进一步下降 **0.04%～2.02%**。将同样的先验上界应用于有限阶顶层折扣后，'
              '同一 30 GB 消融索引上的 BPB-6 由 1.3292 进一步降至 **1.3249**，BPB-12 由 1.3056 降至 **1.3017**。')
        a('')

    a('### ' + ('Engineering Optimizations & Explored Directions' if en else '工程优化与探索记录'))
    a('')
    if en:
        a('- **Parallel SA + Parallel Reversed Suffix Tree + Direct-Climb Virtual-Tree Weiner Links '
          '(replacing serial bidirectional SAM)**: Exploiting Suffix-Automaton / Suffix-Tree duality '
          '($`S_{\\mathrm{rep}} \\cong \\mathrm{ST}(T^R)`$ internal nodes; forward transitions == '
          'Weiner links of $`\\mathrm{ST}(T^R)`$) eliminates the serial SAM bottleneck and never '
          'materializes the ~77% unique-prefix states during training. `uint16_t` 5-token bucketed '
          'SA (for $`V < 65535`$) + lock-free batched prefix doubling + parallel Kasai LCP + '
          'zero-coupling `lcp == 0` parallel suffix tree + zero-memory 3-line direct-climb LCA '
          '(automatic HLD fallback above depth 512) + destination-free Pass-1 Weiner counting cut '
          '900 MB (100k) fit + save from **85.5 s to 7.2 s (~11.8× faster; 82× faster than KenLM-6 '
          'probing, 117× faster than KenLM-6 trie-q8, and 29× faster than official infini-gram)**, '
          '32-bit peak RSS from **16.04 GB to 6.69 GB (-58.3%, ~40 B/token)**, 900 MB (16k) from '
          '**120.7 s / 23.24 GB to 13.9 s / 9.13 GB**, and forced 64-bit 900 MB pure build to '
          '**6.4 s / 10.13 GB (-48.7%)**, with **0.000e+00** bit-exact parity across all orders.')
        a('- **Repeat-only SAM + closed-form `gamma` + AoS `FlatNode` scoring (`ANYGRAM1`)**: '
          'Separating the ~23% repeated states (`occ >= 2`) from the ~77% unique corpus prefixes '
          '(followed directly along the raw `uint16`/`uint32` token stream via a shadow repeat '
          'state), encoding repeated lengths with `SparseU8`, recovering ~84% of continuation '
          'backoff weights from closed-form $`D_1`$ / $`D(c)/c`$, fusing transition lookup into '
          'the single-pass scoring walk, and packing `unpack=True` states into 32/64-byte AoS '
          '`FlatNode` structs with suffix-link prefetching shrinks `.agm` size by **53–67%** '
          'vs the earlier full-state compact format (300 MB: 1.89 → **0.75 GB**, ~1.39× empirical '
          'Shannon entropy lower bound while remaining zero-copy `mmap`-able; 10 GB: 67.6 → '
          '**28.4 GB**; 30 GB: 332.1 → **109.8 GB**) with **0.000e+00** bit-exact parity and up '
          'to ~2× higher scoring throughput.')
        a('- **Finite-order scoring at scale**: with the prior cap, `D_cont` is constant above '
          'order 6 on 10 GB; trimming trailing prior rows keeps high-order lookups in L1 cache '
          '(+12.3% `mmap` BPB-inf throughput on 96 MB). Indexing finite-order top weights '
          '(`top_vals`) with a Poppy rank bitvector instead of a dense per-state array cut '
          'first-time 30 GB BPB-3 scoring from **420.8 s to 14.5 s (~29×)**.')
        a('- **Model variants tested and not adopted**: (1) jointly optimizing the prior with '
          'per-order discounts raises $`\\bar D_1`$ and degrades BPB-inf across scales, and naive '
          'recursive probability-flow propagation conflicts with shared lower-order distributions; '
          '(2) variance-weighted empirical-Bayes shrinkage (DerSimonian–Laird over Poisson '
          'count-of-count variances) underestimates variance because thousands of high-order '
          'singletons come from the same passage, driving $`\\tau_1^2 \\to 0`$ and degrading BPB; '
          '(3) sweeping prior strength $`m`$ or scaling the tail prior has a corpus-dependent '
          'sweet spot ($`10^5`$ at 96 MB vs $`10^7`$ at 30 GB); (4) isotonic (PAVA) curves or '
          'fixed starting-order cutoffs (`from4`/`from5`) reintroduce arbitrary order boundaries '
          'for ~0.01% differences; (5) pooling the prior by singleton traffic $`n_{k,1}`$ pushes '
          '$`\\bar D_1 \\to 1`$ (10 GB BPB-inf 1.1538 → 1.1801); (6) degree-specific high-order '
          'escape rates for `deg == 1` intervals change BPB-inf by less than 0.01%; (7) '
          '**mathematical audit**: with the prior cap in '
          'place, sweeping $`m_{\\mathrm{prior}}`$ across four orders of magnitude ($`10^2\\dots10^5`$) '
          'changes 300M BPB-inf by only 0.00005 (0.00012 on 96M), confirming high robustness, and '
          'conditioning document-initial tokens on `SEP` was rejected because `SEP` inherits spurious '
          'cross-document left neighbors in the concatenated stream.')
        a('- **Theoretical limits & bottleneck audit**: See [Implementation §7](implementation_en.md#7-theoretical-limits--bottleneck-profile) '
          'for the full four-dimensional breakdown: `ANYGRAM1` disk size sits at **~1.39×** the '
          'empirical Shannon entropy floor (12.54 vs ~8.5–9.0 B/token on 300M), `unpack=True` '
          'scoring latency sits within **1.15–1.5×** of DRAM random-access latency, and 900M pure '
          'build now takes only **5.43 s** (41% SA/LCP, 9% parallel suffix tree, 37% Weiner links, '
          '13% discounts & compaction) at **~40 B/token** peak RSS—already pushing into the '
          'practical hardware bandwidth floor.')
        a('- **Storage/layout prototypes and trade-offs**: (1) rank-coded primary-state lengths '
          '(`LenRank`) and 3-byte delta-coded degree-1 edges (`EdgeDelta`) are bit-identical and '
          'shrink model size by **13.9%** and **31.4%** combined (300 MB: 1.889 → 1.296 GB), but '
          'cost ~10% and ~25% `mmap` scoring speed respectively (`unpack` throughput is nearly '
          'unchanged), so they remain candidate compact-format options rather than defaults; '
          '(2) fusing `cstar` into `ContTable` and recomputing `gamma` from bucket counts was '
          'rejected because `cstar == 0` and `tot_cs == 0` differ on document-final states and '
          'recomputation slowed scoring by ~35%; (3) 64-bit bitfield build nodes slowed SAM '
          'construction by ~30% and were replaced by plain-integer 24/40-byte nodes; (4) suffix-tree '
          'DFS state renumbering leaves 0.0% of 256-state blocks with suffix-link span below 64k '
          'and reduces per-state edge locality (89.5% → 86.5%), confirming that the natural '
          'creation order is already near-optimal; (5) `MADV_RANDOM` on `mmap` showed no gain.')
    else:
        a('- **全并行 SA + 并行反转后缀树 + 直爬虚树 Weiner 链接（替代串行双向 SAM）**：借助后缀自动机–后缀树对偶定理'
          '（$`S_{\\mathrm{rep}} \\cong \\mathrm{ST}(T^R)`$ 内部节点，正向出边严格等于 $`\\mathrm{ST}(T^R)`$ '
          '的 Weiner 链接），彻底消除双向串行 SAM 瓶颈，训练全程不再物化占 77% 的唯一前缀状态。'
          '叠加 `uint16_t` 5-token 精排（$`V < 65535`$）、分批无争用前缀倍增、按 `lcp == 0` 边界全并行后缀树、'
          '免 HLD 的 3 行直爬 LCA（深度超 512 自动 HLD 兜底）以及 Pass 1 跳过目标计算的虚树 Weiner 链接，'
          '将 900 MB（100k）训练加保存由 **85.5 秒降至 7.2 秒（提速 ~11.8×，比 KenLM-6 probing 快 82×、'
          '比 KenLM-6 trie-q8 快 117×、比官方 infini-gram 快 29×）**，32 位峰值内存由 **16.04 GB 降至 '
          '6.69 GB（-58.3%，约 40 B/token）**，900 MB（16k）由 **120.7 秒 / 23.24 GB 降至 13.9 秒 / '
          '9.13 GB**，强制 64 位 900 MB 纯构建降至 **6.4 秒 / 10.13 GB（-48.7%）**，全阶概率保持 '
          '**`0.000e+00`** 逐位等价。')
        a('- **重复状态 SAM、闭式回退权重与 AoS `FlatNode` 单遍打分（`ANYGRAM1`）**：将约 23% 重复状态'
          '（`occ >= 2`）与约 77% 唯一语料前缀分离（后者直接沿 `uint16`/`uint32` 原始语料流推进），'
          '叠加 `SparseU8` 长度编码、~84% 闭式还原回退权重 $`D_1`$ / $`D(c)/c`$、单遍查表融合打分以及 '
          '`unpack=True` 的 32／64 字节缓存行对齐 AoS 结构体 `FlatNode` 与后缀链预取，'
          '在保持概率**逐比特零误差（`0.000e+00`）**的前提下，`.agm` 体积较早期全状态紧凑格式降 **53%～67%**'
          '（300 MB：1.89 → **0.75 GB**，已达经验香农熵理论下界的 ~1.39× 且免解压可随机 `mmap`；'
          '10 GB：67.6 → **28.4 GB**；30 GB：332.1 → **109.8 GB**），'
          '单线程与多线程打分吞吐累计提升至约 1.5×～2×。')
        a('- **大规模有限阶评分**：加帽后 10 GB 模型的 `D_cont` 在 6 阶以上恒为先验，裁去常数尾部使高阶查询'
          '常驻 L1 缓存（96 MB `mmap` 无穷阶吞吐提升 12.3%）；有限阶顶层权重改用 Poppy 位图稀疏索引后，'
          '30 GB 模型首次 BPB-3 评分耗时由 **420.8 秒降至 14.5 秒（约 29 倍）**。')
        a('- **已验证但未采用的模型方向**：(1) 将全局先验与各阶折扣联合优化会抬高 $`\\bar D_1`$ 并使各规模 '
          'BPB-inf 退步；朴素的递归概率质量传递则与共享低阶分布的插值结构冲突；(2) 基于 Poisson 计数方差的'
          '经验贝叶斯收缩（DerSimonian–Laird）忽略了同一篇长文档贡献的上万个高阶单例之间的强相关性，'
          '把阶间方差估为 0，导致全面退步；(3) 扫描先验强度 $`m`$ 或缩放尾部先验的甜点随规模漂移'
          '（96 MB 偏好 $`10^5`$，30 GB 偏好 $`10^7`$）；(4) PAVA 单调回归或固定起始阶数截断（`from4`/`from5`）'
          '为约 0.01% 的差异重新引入了人为阶数边界；(5) 改用单例流量 $`n_{k,1}`$ 汇总先验会把 $`\\bar D_1`$ '
          '推向 $`1`$（10 GB BPB-inf 由 1.1538 恶化至 1.1801）；(6) 对确定性（`deg == 1`）区间单独调整高阶'
          '回退率，BPB-inf 变化不足 0.01%；(7) **数学稳健性复核**：加入先验上界后，将 $`m_{\\mathrm{prior}}`$ '
          '在 $`10^2 \\sim 10^5`$ 跨越四个数量级扫描，300M BPB-inf 仅波动 0.00005（96M 仅 0.00012），'
          '表明模型已高度稳健；同时否决了把句首词条件化到 `SEP` 的方案（单串拼接下 `SEP` 会继承跨文档伪左邻）。')
        a('- **四维理论极限核算与瓶颈剖析**：详见[代码实现解析 §7](implementation.md#7-四维理论极限核算与瓶颈剖析)——'
          '`ANYGRAM1` 存盘体积已达经验香农熵下界的 **~1.39×**（300M：12.54 vs ~8.5–9.0 B/token），'
          '`unpack=True` 打分延迟距单核 DRAM 随机访存物理下界仅 **1.15–1.5×**；900M 纯构建已压缩至 '
          '**5.43 s**（SA+LCP 41%、并行后缀树 9%、Weiner 链接 37%、折扣与紧凑化 13%）与 **~40 B/token** '
          '峰值内存，整体已逼近多核内存带宽与信息论的双重前沿。')
        a('- **存储与布局原型及取舍**：(1) 主链长度秩编码（`LenRank`）与单边 3 字节差分编码（`EdgeDelta`）'
          '均逐位无损，单独及叠加分别缩减体积 **13.9%** 与 **31.4%**（300 MB 由 1.889 GB 降至 1.296 GB），'
          '但 `mmap` 打分分别慢约 10% 与 25%（`unpack` 吞吐基本持平），留作可选紧凑格式候选而非默认；'
          '(2) 将 `cstar` 融合进 `ContTable` 并按需重算 `gamma` 的方案被否决，因为末文档状态上 `cstar == 0` '
          '与 `tot_cs == 0` 不完全等价，且重算使打分慢约 35%；(3) 64 位位域构建节点曾使 SAM 构建慢约 30%，'
          '已改用普通整数字段的 24／40 字节节点；(4) 后缀树 DFS 重排状态编号后，256 状态块的后缀链接跨度小于 '
          '64k 的比例为 0.0%，单状态边局部性也由 89.5% 降至 86.5%，说明在线创建顺序已接近最优；'
          '(5) `mmap` 加 `MADV_RANDOM` 未观察到收益。')
    a('')

    a('## 5. ' + ('Reproduce' if en else '复现方式'))
    a('')
    if en:
        a('Registry keys used by the scripts: `bp_0.9.3_l2r` = BytePiece 0.9.3 L2R main tier '
          '(50k at 96M/300M, 100k at 900M); `bp_0.9.3_small_16k` and `bp_0.9.3_ladder_8k` = '
          'BytePiece 0.9.3 L2R at 16k and 8k vocab.')
    else:
        a('复现脚本中的模型注册名对照：`bp_0.9.3_l2r` 为 BytePiece 0.9.3 L2R 主档词表'
          '（96M/300M 为 50k，900M 为 100k）；`bp_0.9.3_small_16k`、`bp_0.9.3_ladder_8k` 分别为 '
          'BytePiece 0.9.3 L2R 的 16k、8k 词表。')
    a('')
    a('```bash')
    a('python3 benchmarks/run_bpb.py --suite 900m \\')
    a('    --models bp_0.9.3_l2r bp_0.9.3_small_16k bp_0.9.3_ladder_8k hf_bpe tiktoken_o200k '
      '--threads 48')
    a('python3 benchmarks/run_lm_compare.py --suite 900m --model bp_0.9.3_l2r '
      '--kenlm-orders 3 6 --threads 48')
    a('python3 benchmarks/run_infer_bench.py --suite 900m --model bp_0.9.3_l2r')
    a('python3 benchmarks/build_compare_tables.py')
    a('```')
    a('')
    return '\n'.join(L)


def main():
    (DOCS / 'distinction.md').write_text(generate_distinction(en=False))
    (DOCS / 'distinction_en.md').write_text(generate_distinction(en=True))
    (DOCS / 'benchmarks.md').write_text(generate_benchmarks(en=False))
    (DOCS / 'benchmarks_en.md').write_text(generate_benchmarks(en=True))
    print('Wrote docs/{distinction,benchmarks}{,_en}.md')


if __name__ == '__main__':
    main()
