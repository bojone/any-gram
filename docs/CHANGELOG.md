[首页](../README.md) · [指南](guide.md) · [原理](algorithm.md) · [微扰](perturbation.md) · [实现](implementation.md) · [基准](benchmarks.md) · [对比](distinction.md) · **日志** · [测试](../tests/README.md) &nbsp;|&nbsp; [English](CHANGELOG_en.md)

# 更新日志

## [0.2.0]

**每套分词结果只需拟合一次。** `fit()` 统一构建全阶词索引和词类统计。打分、预测、生成和删词微扰都可以在同一个模型上选择阶数、词类和文档缓存。

### 从 0.1.x 升级

| 变化 | 迁移方法 |
| :--- | :--- |
| 阶数改为查询参数 | 将 `AnyGram(order=6).fit(docs).score(test)` 改为 `AnyGram().fit(docs).score(test, order=6)`。省略阶数即使用无穷阶。 |
| 构造参数按名称传递 | 例如 `AnyGram(n_threads=32, verbose=True)`。 |
| 单文件格式 `ANYGRAM2` | `load()` 要求完整的词索引、类别统计和查询目录。用 `python tools/convert_v1.py old.agm new.agm` 从 `ANYGRAM1` 中的 token 流重建索引。旧版一阶专用文件仅含词频，需从原语料重训。 |
| C 接口增加打分选项 | `ag_score_ex`、`ag_score_delete_words_ex` 和 `ag_sample_ex` 的末参数为选项位：文档缓存为 1，词类为 2，两者合用为 3。 |

### 预测与评测

- **词类学习**：模型按后继词集合自动学习最多 64 个词类。`cls=True` 让具有相似搭配的词在回退时共享证据。文档留一固定分组和已选行，扣除随文档消失的票。
- **在线文档缓存**：`cache=True` 在每篇文档内先预测、再更新，使用半计数折扣。缓存与词类默认关闭，可分别启用，也可与 `loo` 配合使用。
- **删词微扰**：`score_delete_words` 支持上述四种预测设置。每个候选独立估计，损失增量为 `-(left + right)`，单位为 bit。
- **验证**：在 900 MB 独立留出集上，固定 BytePiece 100k 分词流，BPB-inf 从纯词模型的 1.7110 降到双开的 1.3106。大规模评测重新核对了文档边界，悟道主表使用去重后的 60,000 篇文档。

[使用与迁移](guide.md) · [删词微扰](perturbation.md) · [实测数据](benchmarks.md) · [测试协议](../tests/README.md)

## 历史版本

| 版本 | 日期 | 主要变化 |
| :--- | :--- | :--- |
| 0.1.3 | 2026-12-16 | 大数组由操作系统直接分配，连续 `int32` token 数组可零拷贝输入。 |
| 0.1.2 | 2026-12-15 | 增加平铺训练视图和多段删词微扰，按字段选择索引位宽。 |
| 0.1.1 | 2026-12-13 | 引入文档级留一法和按覆盖率识别近重复文档的打分方式。 |
| 0.1.0 | 2026-12-12 | 首次发布任意阶 Shrinkage-MKN、文本生成和 `ANYGRAM1` 存储格式。 |
