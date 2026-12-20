"""MT-Bench turn-1 answers from Qwen3.5-9B, exactly as lls's Qwen3-8B mix did them.

Runs regen_mt_bench() from sdpo/scripts/tree_eal/build_mix_sg_gsm_he_mt.py unchanged
(HF generate, greedy, thinking on, max_new_tokens 512, skip_special_tokens). The only
change is how the model is loaded: AutoModelForCausalLM maps qwen3_5 to
Qwen3_5ForCausalLM, but the Qwen3.5 checkpoints are ConditionalGeneration ones with a
nested text_config, so the weights are loaded with qwen35_pair.load_qwen35 (the loader
the Qwen3.5 tree eval and gpu_check use).

  python sdpo/scripts/qwen35/regen_mt_bench_q35.py --model Qwen/Qwen3.5-9B \
      --questions data/mt_bench/question.jsonl --out $OUT/mt_bench_qwen35_9b_regen.jsonl
"""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import torch
import transformers

SDPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, SDPO)
from qwen35_pair import load_qwen35  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--questions", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max-new-tokens", type=int, default=512)  # build_mix_sg_gsm_he_mt.py default
ap.add_argument("--limit", type=int, default=0, help="smoke: first N questions only")
args = ap.parse_args()

spec = importlib.util.spec_from_file_location(
    "build_mix_sg_gsm_he_mt", os.path.join(SDPO, "scripts", "tree_eal", "build_mix_sg_gsm_he_mt.py"))
bm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bm)


class _Qwen35Loader:
    @staticmethod
    def from_pretrained(path, **_kw):
        return load_qwen35(path, dtype=torch.bfloat16, device="cuda")


transformers.AutoModelForCausalLM = _Qwen35Loader  # regen_mt_bench imports it at call time

questions = args.questions
if args.limit:
    questions = args.out + ".questions_limit.jsonl"
    with open(args.questions) as f, open(questions, "w") as g:
        for i, line in enumerate(f):
            if i >= args.limit:
                break
            g.write(line)

rows = bm.regen_mt_bench(questions, args.model, Path(args.out), args.max_new_tokens)
closed = sum("</think>" in r["conversations"][1]["value"] for r in rows)
print(json.dumps({"mt_rows": len(rows), "think_closed": closed}), flush=True)
