#!/usr/bin/env python3
# test_runner.py
"""
批量测试脚本（调用 main.py 的 detect 函数）
读取 data/test_data 下的 testset.jsonl 或 testset.json 文件，输出 results.jsonl 与 summary.csv
"""
import argparse
import json
import os
from pathlib import Path
from collections import Counter, defaultdict
from tqdm import tqdm
import csv

import main as core

def load_dataset_from_dir(data_dir: Path):
    items = []
    preferred = [data_dir / "testset.jsonl", data_dir / "testset.json"]
    for p in preferred:
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                txt = f.read().strip()
                if p.suffix == ".jsonl":
                    for line in txt.splitlines():
                        if not line.strip(): continue
                        items.append(json.loads(line))
                    return items
                else:
                    parsed = json.loads(txt)
                    return parsed if isinstance(parsed, list) else [parsed]
    for p in sorted(data_dir.glob("*.jsonl")):
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line=line.strip()
                if not line: continue
                items.append(json.loads(line))
    for p in sorted(data_dir.glob("*.json")):
        with open(p, "r", encoding="utf-8") as f:
            parsed = json.load(f)
            if isinstance(parsed, list):
                items.extend(parsed)
            else:
                items.append(parsed)
    return items

def run_batch(dataset, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    summary_path = out_dir / "summary.csv"

    print("Loading models...")
    tokenizer, model, device, sent_model, corrector = core.load_models()

    stats_count = Counter()
    stats_conf_sum = defaultdict(float)
    total_preds = 0

    with open(results_path, "w", encoding="utf-8") as fout:
        for idx, item in enumerate(tqdm(dataset)):
            sid = item.get("id", f"auto_{idx}")
            mods = item.get("modifications","")
            shorts = item.get("shortcomings","")
            try:
                preds = core.analyze_review(mods, shorts,
                                            nli_tokenizer=tokenizer,
                                            nli_model=model,
                                            nli_device=device,
                                            sent_model=sent_model,
                                            corrector=corrector)
            except Exception as e:
                print(f"[WARN] analyze_review failed for id={sid}: {e}")
                preds = []
            for p in preds:
                t = p.get("type","unknown")
                stats_count[t] += 1
                stats_conf_sum[t] += float(p.get("confidence",0.0) or 0.0)
                total_preds += 1
            fout.write(json.dumps({"id":sid,"modifications":mods,"shortcomings":shorts,"preds":preds}, ensure_ascii=False) + "\n")

    rows = []
    for t,cnt in stats_count.items():
        avg_conf = stats_conf_sum[t] / cnt if cnt>0 else 0.0
        rows.append({"type": t, "count": cnt, "avg_confidence": avg_conf})
    rows.append({"type":"total_preds", "count": total_preds, "avg_confidence": ""})

    with open(summary_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["type","count","avg_confidence"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print("Saved results to:", results_path)
    print("Saved summary to:", summary_path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="./data/test_data", help="测试数据目录")
    parser.add_argument("--out_dir", default="./data/test_data/output", help="输出目录")
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    dataset = load_dataset_from_dir(data_dir)
    if not dataset:
        print("No dataset found in", data_dir)
        return
    for i,it in enumerate(dataset):
        it.setdefault("id", f"auto_{i}")
        it.setdefault("modifications","")
        it.setdefault("shortcomings","")
    run_batch(dataset, out_dir)

if __name__ == "__main__":
    main()