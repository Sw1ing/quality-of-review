#!/usr/bin/env python3
"""
批量测试脚本（基于你提供的 main.py 实现）

功能：
- 从 data/test_data 目录读取测试数据（支持 .jsonl 或 .json 数组文件）
- 只加载一次 NLI 与句向量模型以加速批量测试
- 对每条样本运行 typo / logic / completeness 检测（调用 main.py 中的函数）
- 将每条样本的预测结果保存到 output/results.jsonl
- 生成一个简单的 summary.csv（按 type 统计数量与平均置信度）

使用方法（在项目根目录，并已激活虚拟环境）：
  python test_runner.py --data_dir ./data/test_data --out_dir ./data/test_data/output

注意：
- 首次运行可能会较慢并下载模型文件（NLI + sentence-transformers）。
- 测试数据格式详见 testset_example.jsonl（示例已随脚本一起提供）。
"""
import argparse
import json
import os
from pathlib import Path
from collections import defaultdict, Counter
from tqdm import tqdm
import csv

# 尝试使用 pandas 写 summary（可选）
try:
    import pandas as pd
    HAS_PANDAS = True
except Exception:
    HAS_PANDAS = False

# 导入用户提供的实现
# 确保 main.py 在同级目录且包含 detect_typos, detect_logical_issues, detect_completeness, load_models
import main as review_mod

def load_dataset_from_dir(data_dir: Path):
    """
    支持两种格式：
    - 一个或多个 .jsonl 文件（每行 JSON）
    - 一个 .json 文件包含 JSON 数组
    返回列表，每个元素为 dict，至少应包含 'id','modifications','shortcomings'（如果没有 id 会自动索引）
    """
    items = []
    if not data_dir.exists():
        raise RuntimeError(f"data dir not found: {data_dir}")
    # 优先读取 testset.jsonl / testset.json，如果存在
    preferred = [data_dir / "testset.jsonl", data_dir / "testset.json"]
    for p in preferred:
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                txt = f.read().strip()
                if not txt:
                    return []
                if p.suffix == ".jsonl":
                    for line in txt.splitlines():
                        if not line.strip():
                            continue
                        items.append(json.loads(line))
                    return items
                else:
                    parsed = json.loads(txt)
                    if isinstance(parsed, list):
                        return parsed
                    else:
                        return [parsed]
    # 否则读取该目录下所有 .jsonl 文件
    for p in sorted(data_dir.glob("*.jsonl")):
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line=line.strip()
                if not line:
                    continue
                items.append(json.loads(line))
    # 也尝试 *.json files
    if not items:
        for p in sorted(data_dir.glob("*.json")):
            with open(p, "r", encoding="utf-8") as f:
                parsed = json.load(f)
                if isinstance(parsed, list):
                    items.extend(parsed)
                elif isinstance(parsed, dict):
                    items.append(parsed)
    return items

def run_batch(dataset, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    summary_path = out_dir / "summary.csv"

    # 只加载一次模型（load_models 返回 nli_pipeline, sent_model）
    print("Loading models (this may take a while)...")
    try:
        nli_pipeline, sent_model = review_mod.load_models()
    except Exception as e:
        raise RuntimeError(f"调用 main.load_models() 失败: {e}")

    stats_count = Counter()
    stats_conf_sum = defaultdict(float)
    total_preds = 0

    with open(results_path, "w", encoding="utf-8") as fout:
        for idx, item in enumerate(tqdm(dataset, desc="Running samples")):
            sample_id = item.get("id", f"auto_{idx}")
            mods = item.get("modifications", "")
            shorts = item.get("shortcomings", "")
            # typo（detect_typos 会新建 Corrector）：传入全文
            try:
                typos = review_mod.detect_typos((mods + "\n" + shorts))
            except Exception as e:
                print(f"[WARN] detect_typos failed for id={sample_id}: {e}")
                typos = []
            # logic：传入两部分与 nli_pipeline（pipeline expects combined string in main implementation)
            try:
                logic = review_mod.detect_logical_issues(mods, shorts, nli_pipeline)
            except Exception as e:
                print(f"[WARN] detect_logical_issues failed for id={sample_id}: {e}")
                logic = []
            # completeness：传入 full_text 与 sent_model
            try:
                completeness = review_mod.detect_completeness((mods + "\n" + shorts), None, sent_model)
            except Exception as e:
                print(f"[WARN] detect_completeness failed for id={sample_id}: {e}")
                completeness = []

            preds = typos + logic + completeness
            # accumulate stats
            for p in preds:
                t = p.get("type","unknown")
                stats_count[t] += 1
                stats_conf_sum[t] += float(p.get("confidence", 0.0) or 0.0)
                total_preds += 1

            out_obj = {
                "id": sample_id,
                "modifications": mods,
                "shortcomings": shorts,
                "preds": preds
            }
            fout.write(json.dumps(out_obj, ensure_ascii=False) + "\n")

    # write summary
    rows = []
    for t, cnt in stats_count.items():
        avg_conf = stats_conf_sum[t] / cnt if cnt > 0 else 0.0
        rows.append({"type": t, "count": cnt, "avg_confidence": avg_conf})
    rows.append({"type": "total_preds", "count": total_preds, "avg_confidence": ""})

    if HAS_PANDAS:
        pd.DataFrame(rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    else:
        with open(summary_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["type","count","avg_confidence"])
            writer.writeheader()
            for r in rows:
                writer.writerow(r)

    print(f"Done. Results saved to: {results_path}")
    print(f"Summary saved to: {summary_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="./data/test_data", help="测试数据目录（默认 ./data/test_data）")
    parser.add_argument("--out_dir", default="./data/test_data/output", help="输出目录（默认 ./data/test_data/output）")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)

    dataset = load_dataset_from_dir(data_dir)
    if not dataset:
        print("未找到任何测试数据，请检查 data_dir 内是否有 testset.jsonl 或 .json 文件。")
        return
    # ensure each item has required fields
    for i, it in enumerate(dataset):
        if "modifications" not in it or "shortcomings" not in it:
            print(f"[WARN] 第 {i} 条样本缺少 modifications/shortcomings 字段，已用空字符串替代。")
            it.setdefault("modifications","")
            it.setdefault("shortcomings","")
        if "id" not in it:
            it["id"] = f"auto_{i}"

    run_batch(dataset, out_dir)

if __name__ == "__main__":
    main()