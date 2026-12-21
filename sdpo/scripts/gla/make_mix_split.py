"""GLA-pair data on the Qwen3-0.6B+8B protocol: the same prompts, answers by gla-2.7B.

Inputs (sdpo/slurm/gla_regen.slurm writes the raw files):
  prompts   mix_sg_gsm_he_mt_math_mbpp_prompts.jsonl: the 42226 prompts of the Qwen
            mix (ShareGPT 40000, GSM8K 600, HumanEval 82, MT-Bench 80, MATH-500 500,
            MBPP 964), answers dropped, with their source
  raw       <raw>/shard*.jsonl: gla-2.7B answers to those prompts
  raw_val   <raw_val>/val80.jsonl: gla-2.7B answers to mixed_val_80's prompts
Outputs:
  <out>/train.jsonl (every regenerated mix row), <out>/val80.jsonl (--testpath)
  <eval-data>/test/<bench>  -> repo data/<bench>  (eval reads the first 40)
  <eval-data>/train/<bench> -> repo data/mix_train_questions/<bench> (the 40 train-mix
                               prompts per bench the Qwen runs evaluate on)

  python sdpo/scripts/gla/make_mix_split.py --raw $GLA_DATA/raw --raw-val $GLA_DATA/raw_val \
      --prompts $GLA_DATA/prompts/mix_sg_gsm_he_mt_math_mbpp_prompts.jsonl \
      --out $GLA_DATA/split --eval-data $EVAL_DATA
"""

import argparse
import glob
import json
import os
import random

BENCHES = ("mt_bench", "gsm8k", "humaneval", "math500", "mbpp")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--raw-val", required=True)
ap.add_argument("--prompts", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--eval-data", required=True)
ap.add_argument("--bench-src", default=os.path.join(REPO, "data"))
ap.add_argument("--min-answer-chars", type=int, default=16)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

source = {}
with open(args.prompts) as f:
    for line in f:
        if line.strip():
            r = json.loads(line)
            source[str(r["id"])] = r.get("source", "?")


def read(paths):
    rows, seen, stats, fin = [], set(), {"dup": 0, "short": 0, "torn": 0}, {}
    for path in paths:
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    stats["torn"] += 1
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
    return rows, stats, fin


train, st, fin = read(sorted(glob.glob(os.path.join(args.raw, "shard*.jsonl"))))
val, vst, vfin = read([os.path.join(args.raw_val, "val80.jsonl")])
train.sort(key=lambda r: str(r["id"]))
random.Random(args.seed).shuffle(train)
by_src = {}
for r in train:
    s = source.get(str(r["id"]), "?")
    by_src[s] = by_src.get(s, 0) + 1
missing = len(source) - len(train)
os.makedirs(args.out, exist_ok=True)
for name, part in (("train", train), ("val80", val)):
    with open(os.path.join(args.out, f"{name}.jsonl"), "w") as f:
        for r in part:
            f.write(json.dumps(r) + "\n")
print(f"train {len(train)} of {len(source)} prompts ({missing} not kept; {st}); finish {fin}; "
      f"by source {by_src}")
print(f"val80 {len(val)} ({vst}); finish {vfin} -> {args.out}")

for split, src in (("test", args.bench_src), ("train", os.path.join(args.bench_src, "mix_train_questions"))):
    d = os.path.join(args.eval_data, split)
    os.makedirs(d, exist_ok=True)
    for b in BENCHES:
        dst = os.path.join(d, b)
        if not os.path.exists(dst):
            os.symlink(os.path.join(src, b), dst)
print(f"eval data -> {args.eval_data}/{{test,train}}/{{{','.join(BENCHES)}}}")
