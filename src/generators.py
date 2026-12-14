# -*- coding: utf-8 -*-
"""可插拔生成器模块：抽取式基线 / 模板基线 / 噪声基线 / LLM 适配器。

全部为确定性可复现（固定随机种子），LLM 适配器为 OpenAI 兼容 stub，
缺 api_key 时标记为 skipped，不影响其余基线运行。
"""
import re
import random

# ---------- 基础 ----------
def _sents(text):
    parts = re.split(r'(?<=[。！？；!?;])', text)
    return [p.strip() for p in parts if p.strip()]

def _char_bigrams(s):
    s = re.sub(r'\s+', '', s.lower())
    if len(s) < 2:
        return set()
    return set(s[i:i + 2] for i in range(len(s) - 1))

def _overlap(a, b):
    ba, bb = _char_bigrams(a), _char_bigrams(b)
    if not ba or not bb:
        return 0.0
    return len(ba & bb) / len(ba)


class GenBase:
    """生成器基类。"""
    name = "base"

    def generate(self, item, seed):
        raise NotImplementedError

    def _rng(self, seed):
        return random.Random(seed)


class ExtractiveGenerator(GenBase):
    """抽取式基线：从 context 中选取与 question 重叠最高的句子。"""
    name = "extractive"

    def generate(self, item, seed):
        question = item["question"]
        context = item.get("context", "")
        sents = _sents(context)
        if not sents:
            return ""
        scored = [(s, _overlap(s, question)) for s in sents]
        scored.sort(key=lambda x: x[1], reverse=True)
        best = scored[0][0]
        # 选前二句拼接（若第二句也有一定重叠）
        if len(scored) > 1 and scored[1][1] >= 0.3:
            best = best + scored[1][0]
        return best


class TemplateGenerator(GenBase):
    """模板基线：用 question 关键词套用固定句式（弱基线，用于对照）。"""
    name = "template"

    def generate(self, item, seed):
        q = item["question"]
        kw = _char_bigrams(q)
        topic = "、".join(sorted(kw)[:3]) if kw else q
        rng = self._rng(seed)
        opens = ["关于「{}」这一问题，", "就「{}」而言，", "针对「{}」，"]
        bodies = ["需要结合具体概念来理解。", "答案涉及若干相关概念。", "可以从前述资料中找到线索。"]
        return rng.choice(opens).format(topic) + rng.choice(bodies)


class NoisyGenerator(GenBase):
    """噪声基线：对抽取式输出加入字符级扰动，模拟较弱模型的生成质量。"""
    name = "noisy"

    def __init__(self, strength=0.3):
        self.strength = strength
        self.base = ExtractiveGenerator()

    def generate(self, item, seed):
        text = self.base.generate(item, seed)
        rng = self._rng(seed + 101)
        chars = list(text)
        out = []
        for ch in chars:
            r = rng.random()
            if r < self.strength * 0.5:
                continue  # 丢字
            if r < self.strength:
                out.append(rng.choice("的一是在不了有和人这"))
                continue
            out.append(ch)
        return "".join(out)


class LLMAdapter(GenBase):
    """LLM 适配器：OpenAI 兼容接口 stub。缺 api_key 时 skipped。"""
    name = "llm_api"

    def __init__(self, config=None):
        self.config = config or {}
        self.api_key = self.config.get("api_key", "")
        self.base_url = self.config.get("base_url", "")
        self.model = self.config.get("model", "")

    def available(self):
        return bool(self.api_key and self.base_url and self.model)

    def generate(self, item, seed):
        if not self.available():
            return None  # skipped
        # 真实场景：调用 OpenAI 兼容 /v1/chat/completions
        return None


def build_generators(config=None):
    """构造生成器集合。"""
    gens = {
        "extractive": ExtractiveGenerator(),
        "template": TemplateGenerator(),
        "noisy-0.1": NoisyGenerator(0.1),
        "noisy-0.3": NoisyGenerator(0.3),
        "noisy-0.5": NoisyGenerator(0.5),
    }
    llm = LLMAdapter(config)
    if llm.available():
        gens["llm_api"] = llm
    return gens