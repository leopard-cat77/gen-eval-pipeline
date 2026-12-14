# -*- coding: utf-8 -*-
"""编排脚本：本地基线 + 真实 DeepSeek（若配置了 API key）→ 分析出图。

真实 LLM 需要环境变量 DEEPSEEK_API_KEY；未设置时自动跳过 LLM，仅跑基线。
"""
import os
import sys
import subprocess

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


def run(cmd):
    print(">>", " ".join(cmd))
    subprocess.run(cmd, cwd=BASE, check=False)


def main():
    # 1) 本地基线（确定性，可复现）
    run([PY, os.path.join(BASE, "src", "runner.py"), "--mode", "baseline", "--reset"])
    # 2) 真实 DeepSeek：全部 temperature × repeats（无 key 自动跳过）
    run([PY, os.path.join(BASE, "src", "runner.py"), "--mode", "llm"])
    # 3) 汇总 + 分析 + 出图
    run([PY, os.path.join(BASE, "src", "analyze.py")])


if __name__ == "__main__":
    main()