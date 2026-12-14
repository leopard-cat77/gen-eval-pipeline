# -*- coding: utf-8 -*-
"""自研评测指标模块（不依赖任何第三方 NLP 库）。

指标:
  - keypoint_coverage : 要点覆盖率（归一化后字符二元组重叠 >= 阈值 或 精确子串）
  - rougel_f1         : 字符级最长公共子序列 (LCS) 的 F1，手写动态规划
  - tfidf_cosine      : 字符二元组 TF-IDF 向量余弦（IDF 由参考语料统计）
  - format_compliance : 长度约束 + 拒答/占位符惩罚 + 结尾标点
  - composite         : 加权综合分
"""
import re
import math
from collections import Counter

# ---------- 归一化 ----------
_PUNCT = re.compile(r'[^\w\u4e00-\u9fff]+', re.UNICODE)

def _norm(s):
    """小写 + 去空白/标点，仅保留字母数字与汉字。"""
    if not s:
        return ""
    s = s.lower()
    s = _PUNCT.sub('', s)
    return s

def char_ngrams(s, n=2):
    s = _norm(s)
    if len(s) < n:
        return set()
    return set(s[i:i + n] for i in range(len(s) - n + 1))


# ---------- 1) 要点覆盖率 ----------
def keypoint_coverage(candidate, key_points, threshold=0.7):
    if not key_points:
        return 0.0
    c = _norm(candidate)
    if not c:
        return 0.0
    c_grams = char_ngrams(c, 2)
    covered = 0
    for kp in key_points:
        k = _norm(kp)
        if not k:
            continue
        # 精确子串
        if k in c:
            covered += 1
            continue
        # 字符二元组模糊覆盖
        k_grams = char_ngrams(k, 2)
        if not k_grams:
            continue
        hit = len(k_grams & c_grams) / len(k_grams)
        if hit >= threshold:
            covered += 1
    return covered / len(key_points)


# ---------- 2) 字符级 LCS-ROUGE F1（手写） ----------
def _lcs_len(a, b):
    if not a or not b:
        return 0
    m, n = len(a), len(b)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        cur = [0] * (n + 1)
        ai = a[i - 1]
        for j in range(1, n + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = cur[j - 1] if cur[j - 1] > prev[j] else prev[j]
        prev = cur
    return prev[n]

def rougel_f1(candidate, reference):
    c = _norm(candidate)
    r = _norm(reference)
    if not c or not r:
        return 0.0
    lcs = _lcs_len(c, r)
    prec = lcs / len(c)
    rec = lcs / len(r)
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


# ---------- 3) TF-IDF 余弦（自研） ----------
def _tf(grams):
    tf = Counter(grams)
    total = sum(tf.values()) or 1
    return {g: cnt / total for g, cnt in tf.items()}

def build_idf(corpus_texts):
    """由参考语料统计 IDF。"""
    df = Counter()
    n = len(corpus_texts)
    for text in corpus_texts:
        for g in char_ngrams(text, 2):
            df[g] += 1
    idf = {}
    for g, d in df.items():
        idf[g] = math.log((1 + n) / (1 + d)) + 1.0
    return idf

def tfidf_cosine(candidate, reference, idf):
    c_grams = char_ngrams(candidate, 2)
    r_grams = char_ngrams(reference, 2)
    if not c_grams or not r_grams:
        return 0.0
    tf_c = _tf(c_grams)
    tf_r = _tf(r_grams)
    vec_c = {g: tf_c[g] * idf.get(g, 1.0) for g in tf_c}
    vec_r = {g: tf_r[g] * idf.get(g, 1.0) for g in tf_r}
    common = set(vec_c) & set(vec_r)
    if not common:
        return 0.0
    num = sum(vec_c[g] * vec_r[g] for g in common)
    den_c = math.sqrt(sum(v * v for v in vec_c.values()))
    den_r = math.sqrt(sum(v * v for v in vec_r.values()))
    if den_c == 0 or den_r == 0:
        return 0.0
    return num / (den_c * den_r)


# ---------- 4) 格式合规 ----------
_REFUSAL = ['我不知道', '无法回答', '无法确定', '抱歉', '不能回答', '作为ai']

def format_compliance(candidate, min_len=10, max_len=300):
    if not candidate or not candidate.strip():
        return 0.0
    t = candidate.strip()
    score = 1.0
    if len(t) < min_len:
        score -= 0.3
    if len(t) > max_len:
        score -= 0.3
    low = t.lower()
    if any(w in low for w in _REFUSAL):
        score -= 0.5
    if t[-1] not in '。！？.!?；;':
        score -= 0.2
    return max(0.0, round(score, 4))


# ---------- 综合分 ----------
WEIGHTS = {
    "keypoint_coverage": 0.35,
    "rougel_f1": 0.30,
    "tfidf_cosine": 0.20,
    "format_compliance": 0.15,
}

def composite_score(m):
    s = 0.0
    for k, w in WEIGHTS.items():
        s += w * m.get(k, 0.0)
    return round(s, 4)