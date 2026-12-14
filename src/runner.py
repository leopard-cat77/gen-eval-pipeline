# -*- coding: utf-8 -*-
"""评测运行器：本地基线 + 真实 DeepSeek 生成，逐样本打分，输出结果 CSV。

用法:
  python src/runner.py --mode baseline --reset
  python src/runner.py --mode llm --temperature 0.7
  python src/runner.py --mode llm            # 跑全部 temperature 与 repeats
"""
import json
import os
import sys
import csv
import time
import hashlib
import argparse
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import (
    keypoint_coverage, rougel_f1, tfidf_cosine, build_idf,
    format_compliance, composite_score,
)
from generators import build_generators

FIELDS = ["model", "seed", "temperature", "prompt_id", "item_id", "category",
          "difficulty", "keypoint_coverage", "rougel_f1", "tfidf_cosine",
          "format_compliance", "composite", "answer"]


def load_testset(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def config_hash(cfg):
    s = json.dumps(cfg, sort_keys=True, ensure_ascii=False)
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:10]


def make_messages(item):
    system = ("你是一个严谨的技术问答助手。请仅依据给定的参考材料，用简洁的中文直接回答问题，"
              "不要展开无关内容，不要编造材料之外的事实。")
    user = f"问题：{item['question']}\n\n参考材料：{item['context']}\n\n请给出答案："
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]


def call_llm(base_url, key, model, messages, temperature, max_tokens, timeout):
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    last_err = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                url, data=data,
                headers={"Content-Type": "application/json",
                         "Authorization": "Bearer " + key})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
            obj = json.loads(raw)
            content = obj["choices"][0]["message"]["content"]
            return content.strip() if content else ""
        except Exception as e:  # noqa
            last_err = e
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
    raise last_err


def score(answer, item, idf):
    kp = keypoint_coverage(answer, item["key_points"])
    rg = rougel_f1(answer, item["reference_answer"])
    tf = tfidf_cosine(answer, item["reference_answer"], idf)
    fc = format_compliance(answer)
    comp = composite_score({
        "keypoint_coverage": kp, "rougel_f1": rg,
        "tfidf_cosine": tf, "format_compliance": fc})
    return {
        "item_id": item["id"], "category": item["category"],
        "difficulty": item["difficulty"],
        "keypoint_coverage": round(kp, 4), "rougel_f1": round(rg, 4),
        "tfidf_cosine": round(tf, 4), "format_compliance": round(fc, 4),
        "composite": comp, "answer": answer,
    }


def append_rows(path, rows):
    exists = os.path.exists(path)
    with open(path, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def run_baseline(cfg, items, idf, out):
    rows = []
    for seed in cfg["seeds"]:
        mcfg = dict(cfg)
        gens = build_generators(mcfg)
        for mname in cfg["baseline_models"]:
            gen = gens.get(mname)
            if gen is None:
                continue
            for it in items:
                ans = gen.generate(it, seed)
                if ans is None:
                    continue
                row = score(ans, it, idf)
                row.update({"model": mname, "seed": seed,
                            "temperature": "", "prompt_id": ""})
                rows.append(row)
    append_rows(out, rows)
    print(f"baseline rows={len(rows)}")


def run_llm(cfg, items, idf, out, temp_filter=None, repeat_filter=None):
    llm = cfg["llm"]
    key = os.environ.get(llm["api_key_env"], "")
    if not key:
        print("LLM skipped: 环境变量 %s 未设置" % llm["api_key_env"])
        return
    temps = llm["temperatures"]
    if temp_filter is not None:
        temps = [t for t in temps if abs(t - temp_filter) < 1e-9]
    repeats = list(range(llm["repeats"]))
    if repeat_filter is not None:
        repeats = [repeat_filter]

    for temp in temps:
        for r in repeats:
            model_name = f"deepseek@T{temp}"
            prompt_id = f"zero-shot@T{temp}"
            results = []
            order = {it["id"]: i for i, it in enumerate(items)}
            with ThreadPoolExecutor(max_workers=llm["max_workers"]) as ex:
                futs = {}
                for it in items:
                    futs[ex.submit(call_llm, llm["base_url"], key, llm["model"],
                                   make_messages(it), temp,
                                   llm["max_tokens"], llm["timeout"])] = it
                for fut in as_completed(futs):
                    it = futs[fut]
                    try:
                        ans = fut.result()
                    except Exception as e:  # noqa
                        print("  [error]", it["id"], repr(e)[:120])
                        continue
                    if not ans:
                        print("  [empty]", it["id"])
                        continue
                    row = score(ans, it, idf)
                    row.update({"model": model_name, "seed": r,
                                "temperature": temp, "prompt_id": prompt_id})
                    results.append(row)
            results.sort(key=lambda x: order[x["item_id"]])
            append_rows(out, results)
            print(f"llm temp={temp} repeat={r} rows={len(results)} -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--mode", choices=["baseline", "llm"], required=True)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--repeat", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(base, args.config), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    items = load_testset(os.path.join(base, "data", "testset_qa.jsonl"))
    if args.limit:
        items = items[:args.limit]
    idf = build_idf([it["reference_answer"] for it in items])

    outdir = os.path.join(base, "outputs")
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "all_results.csv")
    if args.reset and os.path.exists(out):
        os.remove(out)

    t0 = time.time()
    if args.mode == "baseline":
        run_baseline(cfg, items, idf, out)
    else:
        run_llm(cfg, items, idf, out, args.temperature, args.repeat)
    print(f"config_hash={config_hash(cfg)} dt={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()