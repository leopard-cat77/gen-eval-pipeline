# 生成内容评测与可复用评估 Pipeline（含真实大模型）

针对"技术问答生成"任务，自建 52 条测试集，做出一套自动打分、可反复运行的评测流水线。**生成环节同时包含本地基线与真实 DeepSeek 大模型**，对比不同模型与不同 temperature 的效果。

## 1. 任务与目录

- 任务：给定问题 + 参考语料，生成技术问答，评其要点覆盖、语义相似、格式合规。
- 目录：

```
eval_pipeline/
├── README.md              本说明
├── requirements.txt       依赖（numpy/pandas/matplotlib）
├── config.json            基线/DeepSeek/温度/权重配置
├── data/
│   ├── testset_qa.jsonl   52 条测试集（JSONL，每行一题）
│   ├── testset_meta.json  测试集元信息（来源/构成/标注）
│   └── human_scores.json  30 条人工评分（基线+DeepSeek，单标注者试点）
├── src/
│   ├── metrics.py         自研指标（不依赖第三方 NLP 库）
│   ├── generators.py      本地基线生成器
│   ├── runner.py          运行器：基线 + 真实 DeepSeek 调用、逐样本打分
│   └── analyze.py         汇总、相关性、不一致分析、出图
├── scripts/
│   └── run_all.py         一键：基线 + DeepSeek + 分析
└── outputs/               结果数据表、对比图、报告
```

## 2. 测试集（52 条）

- 规模与构成：52 条，覆盖 5 类——Python 编程(10)、数据结构与算法(10)、计算机网络(10)、数据库(10)、机器学习基础(12)。
- 难度：easy 4 / medium 27 / hard 21。
- 来源：自建，基于公开教材与技术资料整理，题目为作者原创改写，非复制任何题库。
- 标注方式：每题含 `question`、`context`（含答案句与干扰句）、`reference_answer`（规范作答）、`key_points`（2–5 个必须覆盖的要点短语）。

## 3. 指标（4 个，均为自研/改造，非库函数）

| 指标 | 定义 | 类型 |
|---|---|---|
| `keypoint_coverage` | 归一化后，要点短语字符二元组重叠≥0.7 或精确子串命中即覆盖 | 自研 |
| `rougel_f1` | 字符级最长公共子序列 LCS 的 F1（手写动态规划） | 自研（ROUGE-L 改造） |
| `tfidf_cosine` | 字符二元组 TF-IDF 向量余弦，IDF 由参考语料统计 | 自研 |
| `format_compliance` | 长度约束 + 拒答/占位符惩罚 + 结尾标点 | 自研 |

- 综合分 `composite` = 0.35·keypoint + 0.30·rougel + 0.20·tfidf + 0.15·format。

## 4. 生成器（本地基线 + 真实大模型）

- 本地基线：`extractive` 抽取式、`template` 模板、`noisy-0.1/0.3/0.5` 噪声扰动。
- 真实大模型：`deepseek@T0.0 / T0.7 / T1.3` —— 通过 OpenAI 兼容接口调用 DeepSeek，对比不同 temperature。
- **API key 只从环境变量 `DEEPSEEK_API_KEY` 读取，仅放入请求头，不写入代码、日志或结果文件**；未设置时自动跳过 LLM，仅跑基线。

## 5. 可复现性

- 基线：确定性，固定种子 13/42/2027 取均值；已校验跨 `PYTHONHASHSEED` 哈希一致。
- DeepSeek：temperature>0 存在运行间随机性，故每档重复 2 次取均值；temperature=0 接近确定。
- 一键运行：`python scripts/run_all.py`；或分步 `python src/runner.py --mode baseline --reset` → `python src/runner.py --mode llm` → `python src/analyze.py`。

## 6. 结果摘要（8 个配置）

| 模型/配置 | composite | keypoint | rougeL | tfidf | format |
|---|---|---|---|---|---|
| template | 0.191±0.003 | 0.010 | 0.072 | 0.081 | 1.000 |
| noisy-0.5 | 0.303±0.013 | 0.079 | 0.298 | 0.270 | 0.877 |
| noisy-0.3 | 0.388±0.084 | 0.196 | 0.364 | 0.367 | 0.914 |
| noisy-0.1 | 0.519±0.014 | 0.397 | 0.453 | 0.481 | 0.983 |
| extractive | 0.575±0.000 | 0.486 | 0.492 | 0.536 | 1.000 |
| **deepseek@T0.0** | **0.878±0.003** | 0.917 | 0.798 | 0.839 | 1.000 |
| deepseek@T0.7 | 0.870±0.001 | 0.907 | 0.788 | 0.831 | 1.000 |
| deepseek@T1.3 | 0.864±0.014 | 0.910 | 0.772 | 0.820 | 1.000 |

- 趋势：真实 DeepSeek 显著优于本地基线（≈0.86–0.88 vs 0.19–0.58）；temperature 越高综合分仅微降（0.878→0.864）。

## 7. 人工一致性与不一致样例

- 人工评分：单标注者按 1–5 分制对 30 个 item×model（含基线+DeepSeek）打分；正式使用建议 ≥3 人独立标注取均值。
- 自动 vs 人工：**Spearman = 0.891，Pearson = 0.933**，排序一致性好。
- 不一致样例（指标失灵，三类）：
  - **A 高估乱码**：`NW08 / noisy-0.5`，自动 ≈0.38，人工 1。字符仍与参考大量重叠，字面指标虚高，但句子不可读。
  - **B 低估正确完整**：`PY02 / deepseek@T0.0`，自动 0.797，人工 5。回答完整正确，但参考答较长，ROUGE-L/TF-IDF 被压低。
  - **C 低估正确简洁**：`PY02 / extractive`，自动 0.577，人工 5。答案正确但只覆盖参考一小部分。
- 结论：自动综合分可用于**模型间相对排序**，但**绝对分不能等同人工分**；建议增加语义嵌入相似度、同义词扩展与困惑度惩罚。

## 8. 局限

- 测试集规模小（52 条），用于流水线演示与相对比较。
- 字面类指标对同义改写、语序调整不敏感；人工评分仅单标注者试点。
- 噪声基线为合成扰动，非真实弱模型输出；DeepSeek 结果受 API 返回波动影响，已用重复取均值缓解。

> AI生成
