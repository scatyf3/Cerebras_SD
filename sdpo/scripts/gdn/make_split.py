"""Merge the GDN regen shards and split them like the gpt-oss data (seed 0):
val80 (held out, also the ShareGPT eval column), smoke200, train (the rest).
Also builds the eval data dir: the 5 public benches as symlinks plus
sharegpt_gdn_val80 (first user turn of val80).

  python sdpo/scripts/gdn/make_split.py [--raw DIR] [--out DIR] [--eval-data DIR]
"""

import argparse
import glob
import json
import os
import random

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="/scratch/yf3005/gto_data/gdn13b/raw")
ap.add_argument("--out", default="/scratch/yf3005/gto_data/gdn13b/split")
ap.add_argument("--eval-data", default="/scratch/yf3005/tmp/gdn/eval_data")
ap.add_argument("--bench-src", default="/scratch/yf3005/Cerebras_SD_llama/data")
ap.add_argument("--min-answer-chars", type=int, default=16)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--sg-name", default="sharegpt_gdn_val80", help="eval dir name of the val80 bench")
args = ap.parse_args()

rows, seen, stats = [], set(), {"dup": 0, "short": 0}
fin = {}
for path in sorted(glob.glob(os.path.join(args.raw, "shard*.jsonl"))):
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r["id"] in seen:
                stats["dup"] += 1
                continue
            seen.add(r["id"])
            a = r["conversations"][1]
            if len(a["value"].strip()) < args.min_answer_chars:
                stats["short"] += 1
                continue
            fin[a.get("finish")] = fin.get(a.get("finish"), 0) + 1
            rows.append(r)
rows.sort(key=lambda r: r["id"])
random.Random(args.seed).shuffle(rows)
splits = {"val80": rows[:80], "smoke200": rows[80:280], "train": rows[280:]}
os.makedirs(args.out, exist_ok=True)
for name, part in splits.items():
    with open(os.path.join(args.out, f"{name}.jsonl"), "w") as f:
        for r in part:
            f.write(json.dumps(r) + "\n")
print(f"kept {len(rows)} ({stats}); finish {fin}; "
      + ", ".join(f"{k}={len(v)}" for k, v in splits.items()) + f" -> {args.out}")

os.makedirs(args.eval_data, exist_ok=True)
for b in ("mt_bench", "gsm8k", "humaneval", "math500", "mbpp"):
    dst = os.path.join(args.eval_data, b)
    if not os.path.exists(dst):
        os.symlink(os.path.join(args.bench_src, b), dst)
sg = os.path.join(args.eval_data, args.sg_name)
os.makedirs(sg, exist_ok=True)
with open(os.path.join(sg, "question.jsonl"), "w") as f:
    for i, r in enumerate(splits["val80"]):
        f.write(json.dumps({"question_id": i, "category": "sharegpt",
                            "turns": [r["conversations"][0]["value"]]}) + "\n")
print(f"eval data -> {args.eval_data}: {sorted(os.listdir(args.eval_data))}")
