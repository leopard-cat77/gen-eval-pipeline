# -*- coding: utf-8 -*-
"""分析器：汇总本地基线与真实 DeepSeek 结果 + 人工一致性 + 出图。"""
import os
import sys
import json
import csv
import math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in ["Microsoft YaHei", "SimHei", "DejaVu Sans"]:
    try:
        font_manager.fontManager.addfont(f)
    except Exception:
        pass
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "outputs")
METRICS = ["keypoint_coverage", "rougel_f1", "tfidf_cosine", "format_compliance", "composite"]

ORDER = {"template": 0, "noisy-0.5": 1, "noisy-0.3": 2, "noisy-0.1": 3, "extractive": 4,
         "deepseek@T0.0": 5, "deepseek@T0.7": 6, "deepseek@T1.3": 7}


def load_raw():
    rows = []
    path = os.path.join(OUT, "all_results.csv")
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            for m in METRICS:
                r[m] = float(r[m])
            rows.append(r)
    return rows


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0

def std(xs):
    if len(xs) < 2:
        return 0.0
    mu = mean(xs)
    return math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))

def rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    for pos, idx in enumerate(order):
        r[idx] = pos + 1
    return r

def pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = mean(xs), mean(ys)
    sxy = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    sxx = sum((xs[i] - mx) ** 2 for i in range(n))
    syy = sum((ys[i] - my) ** 2 for i in range(n))
    if sxx == 0 or syy == 0:
        return 0.0
    return sxy / math.sqrt(sxx * syy)

def spearman(xs, ys):
    return pearson(rank(xs), rank(ys))


def main():
    rows = load_raw()
    models = sorted(set(r["model"] for r in rows), key=lambda m: ORDER.get(m, 99))

    # ---- 汇总：按 model × metric ----
    summary = {}
    for m in models:
        mrows = [r for r in rows if r["model"] == m]
        summary[m] = {}
        for k in METRICS:
            byseed = {}
            for r in mrows:
                byseed.setdefault(r["seed"], []).append(r[k])
            smeans = [mean(v) for v in byseed.values()]
            summary[m][k] = {"mean": round(mean(smeans), 4),
                             "std": round(std(smeans), 4)}

    # ---- 一致性：按 (item, model) 聚合后 join 人工 ----
    with open(os.path.join(BASE, "data", "human_scores.json"), encoding="utf-8") as f:
        human = json.load(f)["scores"]
    agg = {}
    for r in rows:
        agg.setdefault((r["item_id"], r["model"]), []).append(r["composite"])
    pairs = []
    for (iid, mm), vals in agg.items():
        key = iid + "|" + mm
        if key in human:
            pairs.append((mean(vals), human[key], iid, mm))
    auto = [p[0] for p in pairs]
    hum = [p[1] for p in pairs]
    sp = spearman(auto, hum) if pairs else 0.0
    pe = pearson(auto, hum) if pairs else 0.0

    diffs = []
    for p in pairs:
        d = abs(p[0] - (p[1] / 5.0))
        diffs.append((d, p[2], p[3], p[0], p[1]))
    diffs.sort(reverse=True)
    disagree = diffs[:5]

    # ---- 温度对比 ----
    temps = [0.0, 0.7, 1.3]
    temp_stat = {}
    for t in temps:
        rs = [r for r in rows if r["model"] == f"deepseek@T{t}"]
        byseed = {}
        for r in rs:
            byseed.setdefault(r["seed"], []).append(r["composite"])
        smeans = [mean(v) for v in byseed.values()]
        temp_stat[t] = (mean(smeans), std(smeans))

    # ---- 图1：模型综合评分 ----
    fig, ax = plt.subplots(figsize=(10, 4.8))
    xs = list(range(len(models)))
    means = [summary[m]["composite"]["mean"] for m in models]
    stds = [summary[m]["composite"]["std"] for m in models]
    colors = ["#8C8C8C"] * len(models)
    for i, m in enumerate(models):
        if m.startswith("deepseek"):
            colors[i] = "#4C72B0"
    ax.bar(xs, means, yerr=stds, capsize=4, color=colors, alpha=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylabel("composite score")
    ax.set_title("模型综合评分对比（基线=灰, DeepSeek=蓝；mean±std）")
    for i, v in enumerate(means):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    chart1 = os.path.join(OUT, "chart_model_composite.png")
    fig.savefig(chart1, dpi=130)
    plt.close(fig)

    # ---- 图2：auto vs human ----
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(auto, hum, color="#DD8452", alpha=0.85)
    ax.plot([0, 1], [0, 5], "--", color="gray", linewidth=1, label="完全一致参考线")
    ax.set_xlabel("auto composite")
    ax.set_ylabel("human score (1-5)")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(f"自动指标 vs 人工评分\nSpearman={sp:.3f} Pearson={pe:.3f}")
    fig.tight_layout()
    chart2 = os.path.join(OUT, "chart_auto_vs_human.png")
    fig.savefig(chart2, dpi=130)
    plt.close(fig)

    # ---- 图3：温度影响 ----
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ty = [temp_stat[t][0] for t in temps]
    te = [temp_stat[t][1] for t in temps]
    ax.errorbar([str(t) for t in temps], ty, yerr=te, marker="o", capsize=4, color="#4C72B0")
    for i, t in enumerate(temps):
        ax.text(i, ty[i] + 0.005, f"{ty[i]:.3f}", ha="center", fontsize=8)
    ax.set_xlabel("temperature")
    ax.set_ylabel("composite score")
    ax.set_ylim(0, 1)
    ax.set_title("DeepSeek 不同 temperature 的综合评分")
    fig.tight_layout()
    chart3 = os.path.join(OUT, "chart_temperature.png")
    fig.savefig(chart3, dpi=130)
    plt.close(fig)

    # ---- 汇总结果表 ----
    with open(os.path.join(OUT, "summary.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "composite_mean", "composite_std",
                    "keypoint_mean", "rougel_mean", "tfidf_mean", "format_mean"])
        for m in models:
            s = summary[m]
            w.writerow([m, s["composite"]["mean"], s["composite"]["std"],
                        s["keypoint_coverage"]["mean"], s["rougel_f1"]["mean"],
                        s["tfidf_cosine"]["mean"], s["format_compliance"]["mean"]])

    # ---- 样例取数 ----
    def _row(item_id, model):
        for r in rows:
            if r["item_id"] == item_id and r["model"] == model:
                return r
        return None

    e_fp = _row("NW08", "noisy-0.5")
    e_fn = _row("PY02", "extractive")
    e_llm = _row("PY02", "deepseek@T0.0")

    # ---- 报告 ----
    lines = []
    lines.append("# 技术问答生成评测报告（含真实大模型）\n")
    n_items = len(set(r["item_id"] for r in rows))
    lines.append(f"- 样本：{n_items} 条；模型/配置：{len(models)} 个；自动指标 4 个（均自研）")
    lines.append(f"- 生成：本地基线（抽取/模板/噪声）+ 真实 DeepSeek（temperature 0.0/0.7/1.3，每档重复 2 次）")
    lines.append(f"- 自动指标 vs 人工评分：Spearman={sp:.3f}, Pearson={pe:.3f}（{len(pairs)} 个 item×model）\n")
    lines.append("## 模型综合评分（mean±std）\n")
    lines.append("| 模型 | composite | keypoint | rougeL | tfidf | format |")
    lines.append("|---|---|---|---|---|---|")
    for m in models:
        s = summary[m]
        lines.append("| {} | {:.3f}±{:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} |".format(
            m, s["composite"]["mean"], s["composite"]["std"],
            s["keypoint_coverage"]["mean"], s["rougel_f1"]["mean"],
            s["tfidf_cosine"]["mean"], s["format_compliance"]["mean"]))

    lines.append("\n## temperature 影响（DeepSeek）\n")
    lines.append("| temperature | composite mean | std |")
    lines.append("|---|---|---|")
    for t in temps:
        lines.append(f"| {t} | {temp_stat[t][0]:.3f} | {temp_stat[t][1]:.3f} |")
    lines.append("\n![temperature](chart_temperature.png)")

    lines.append("\n## 自动指标与人工判断不一致样例（Top5）\n")
    lines.append("| item | model | auto | human | 差值 |")
    lines.append("|---|---|---|---|---|")
    for d, iid, mm, a, h in disagree:
        lines.append(f"| {iid} | {mm} | {a:.3f} | {h} | {d:.3f} |")

    lines.append("\n## 自动指标在哪类样本上失灵\n")
    lines.append("1. **语义正确但表述简洁（false negative，低估）**：回答正确但只覆盖参考答案一部分，"
                 "字符级 ROUGE-L 的 recall 与要点覆盖被拉低。")
    lines.append("2. **保留字符多但语义破碎（false positive，高估）**：噪声输出仍有大量字符与参考答案重叠，"
                 "字面指标虚高，但句子不可读。")
    lines.append("3. **正确且完整仍被压分（绝对分压缩）**：真实大模型的正确回答，因参考答案较长，"
                 "综合分集中在 0.8 左右，明显低于人工 5 分——绝对分不能等同人工分，只可用于排序。\n")

    lines.append("### 样例 A：自动指标高估乱码（NW08 / noisy-0.5）")
    if e_fp:
        lines.append(f"- 自动 composite={e_fp['composite']:.3f}（kp={e_fp['keypoint_coverage']:.2f}, "
                     f"rougeL={e_fp['rougel_f1']:.2f}, tfidf={e_fp['tfidf_cosine']:.2f}, format={e_fp['format_compliance']:.2f}），人工=1。")
        lines.append(f"- 生成答案：{e_fp['answer']}")
        lines.append("- 分析：字符仍与参考答案大量重叠，字面指标给出约 {:.2f} 的虚高分，但句子已不可读；"
                     "纯字面指标无法识别“字符保留但语义破坏”的退化。\n".format(e_fp["composite"]))

    lines.append("### 样例 B：自动指标低估正确的真实大模型回答（PY02 / deepseek@T0.0）")
    if e_llm:
        lines.append(f"- 自动 composite={e_llm['composite']:.3f}（kp={e_llm['keypoint_coverage']:.2f}, "
                     f"rougeL={e_llm['rougel_f1']:.2f}, tfidf={e_llm['tfidf_cosine']:.2f}），人工=5。")
        lines.append(f"- 生成答案：{e_llm['answer']}")
        lines.append("- 分析：回答完整正确，但受参考答长度影响，ROUGE-L 与 TF-IDF 被压低，综合分约 0.8；"
                     "说明自动分对“正确且完整”的回答仍系统性偏低，需语义指标或人工校准。\n")

    lines.append("### 样例 C：自动指标低估正确简洁答案（PY02 / extractive）")
    if e_fn:
        lines.append(f"- 自动 composite={e_fn['composite']:.3f}，人工=5。")
        lines.append(f"- 生成答案：{e_fn['answer']}")
        lines.append("- 分析：答案正确但只覆盖参考一小部分，ROUGE-L recall 与要点覆盖被压低。\n")

    lines.append("## 结论与改进\n")
    lines.append(f"- 排序一致性：Spearman≈{sp:.2f}，自动综合分在**模型间相对排序**上可用。")
    lines.append("- 绝对分不可直接当人工分：字面类指标在“简洁正确”“乱码保留字符”“正确完整”三类上系统性偏差。")
    lines.append("- 改进：增加语义嵌入相似度、要点覆盖做同义词扩展、乱码加困惑度惩罚；正式评测建议 ≥3 人独立标注取均值。")

    lines.append("\n![composite](chart_model_composite.png)")
    lines.append("\n![auto_vs_human](chart_auto_vs_human.png)")
    report = os.path.join(OUT, "report.md")
    with open(report, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "spearman": sp, "pearson": pe,
                   "temperature": {str(t): {"mean": temp_stat[t][0], "std": temp_stat[t][1]} for t in temps},
                   "disagreements": disagree}, f, ensure_ascii=False, indent=2)

    print(f"Spearman={sp:.4f} Pearson={pe:.4f}")
    print(f"charts -> {chart1}, {chart2}, {chart3}")
    print(f"report -> {report}")


if __name__ == "__main__":
    main()