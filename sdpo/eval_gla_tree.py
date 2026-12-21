"""Tree speculative-decoding eval for a standalone GLA draft (e.g. fla-hub/gla-340M-15B
or a main_small_lm.py checkpoint of it) and a GLA target (e.g. fla-hub/gla-2.7B-100B).

Decoding is eval_qwen35_tree.decode_batch on gla_lm.GLALM, i.e. SpecLA: tree-masked
verification from the committed recurrent state, factor-gather commit of the
accepted path, delayed update of the correction token. Same protocol as the
Qwen3.5 / GDN evals: argmax top-k tree (default 4,3,2,1,1,1,1), budget 128, union
of the path_topk best root-to-leaf paths, EAGLE verify at --temperature (0 =
greedy). alpha = accepted draft tokens per round.

Prompts: the base models have no chat template; the first user turn goes into
data_gdn.PROMPT_TEMPLATE ("User: {q}\\nAssistant:"), the format of the regen data.
"""

import argparse
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_gdn import PROMPT_TEMPLATE  # noqa: E402
from eval_gdn_eagle_tree import first_turn, load_questions  # noqa: E402
from eval_qwen35_tree import run_bench  # noqa: E402
from gla_lm import GLALM, resolve_path  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model-path", required=True)
    ap.add_argument("--draft-model-path", required=True)
    ap.add_argument("--bench-name", default="mt_bench,gsm8k,humaneval")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--num-samples", type=int, default=80)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--draft-mode", choices=["argmax", "sample"], default="argmax")
    ap.add_argument("--verify-mode", choices=["eagle", "rsd"], default="eagle")
    ap.add_argument("--top-k", default="4,3,2,1,1,1,1")
    ap.add_argument("--budget", type=int, default=128)
    ap.add_argument("--path-topk", type=int, default=4, help="0 = verify the full tree")
    ap.add_argument("--chain-baseline", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--print-samples", type=int, default=1)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()
    top_k = [int(x) for x in str(args.top_k).split(",") if x.strip()]
    dtype = getattr(torch, args.dtype)

    print(f"[GLA-EVAL] target={args.base_model_path} draft={args.draft_model_path}", flush=True)
    pair = SimpleNamespace(target=GLALM.from_pretrained(args.base_model_path, dtype, args.device).eval(),
                           draft=GLALM.from_pretrained(args.draft_model_path, dtype, args.device).eval())
    for m in (pair.target, pair.draft):
        m.requires_grad_(False)
    print(f"[GLA-EVAL] tree top_k={top_k} budget={args.budget} path_topk={args.path_topk} "
          f"T={args.temperature} draft={args.draft_mode} verify={args.verify_mode} "
          f"batch={args.batch_size}", flush=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(resolve_path(args.base_model_path))
    eos_ids = {tok.eos_token_id}

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"{args.tag}.json")
    results = {}
    if os.path.isfile(out_path):
        with open(out_path) as f:
            results = json.load(f).get("results", {})
    for bench in [b.strip() for b in args.bench_name.split(",") if b.strip()]:
        need_chain = args.chain_baseline and "baseline_chain" not in results.get(bench, {})
        if bench in results and "tree" in results[bench] and not need_chain:
            print(f"[GLA-EVAL] {bench}: already done, skipping", flush=True)
            continue
        qs = load_questions(bench, args.data_dir)[:args.num_samples]
        if not qs:
            continue
        prompts = [tok(PROMPT_TEMPLATE.format(q=first_turn(q))).input_ids for q in qs]
        print(f"[GLA-EVAL] {bench}: {len(prompts)} prompts, prompt len mean "
              f"{np.mean([len(p) for p in prompts]):.0f} max {max(len(p) for p in prompts)}",
              flush=True)
        res = results.setdefault(bench, {})
        if "tree" not in res:
            res["tree"] = run_bench(pair, tok, prompts, args, top_k, args.path_topk, eos_ids,
                                    f"{bench}/tree")
            print(f"[GLA-EVAL] {bench}: tree alpha={res['tree']['mean_alpha']:.3f}", flush=True)
        if need_chain:
            res["baseline_chain"] = run_bench(pair, tok, prompts, args, [1] * len(top_k), 1,
                                              eos_ids, f"{bench}/chain")
            print(f"[GLA-EVAL] {bench}: chain alpha={res['baseline_chain']['mean_alpha']:.3f}",
                  flush=True)
        with open(out_path, "w") as f:
            json.dump({"tag": args.tag, "target": args.base_model_path,
                       "draft": args.draft_model_path,
                       "protocol": f"{args.draft_mode} tree"
                                   + (f" + path_topk {args.path_topk} union" if args.path_topk > 0 else " (full)")
                                   + f" + {args.verify_mode} verify, T={args.temperature}, "
                                   + "User/Assistant plain prompt (eval_gla_tree.py, SpecLA state)",
                       "results": results}, f, indent=2)
    print("=" * 60)
    for bench, m in results.items():
        line = f"  {bench:22s} tree={m['tree']['mean_alpha']:.4f}"
        if "baseline_chain" in m:
            line += f" chain={m['baseline_chain']['mean_alpha']:.4f}"
        print(line)
    print(f"[GLA-EVAL] saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
